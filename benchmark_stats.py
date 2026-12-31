#!/usr/bin/env python
"""
Publication-grade statistical benchmark suite for LocVec vs FAISS GPU.

Features:
  - Identical shared IVF centroids & inverted lists across all SQ8 engines
  - Multi-seed clustering & paired repeated trials (mean +/- 95% CI, p50/p95/p99)
  - Paired two-sided t-test (+ Wilcoxon signed-rank if SciPy is installed)
  - Real GPU VRAM delta via torch.cuda.mem_get_info()
  - Multi-dataset: real SIFT1M (1M x 128D) + clustered unit-normalized 384D & 768D
  - Batch sweep Q in {1, 64, 1000, 10000} & nprobe in {4, 8, 16, 32, 64}
  - Exact iso-recall QPS interpolation (R@10 = 70%, 80%, 90%, 95%, 97%)
  - Integrity & error metrics: duplicate IDs, OOB IDs, mean/p95/max rel L2 error
  - Exports full results to CSV

Usage:
    python benchmark_stats.py --download                      # full suite
    python benchmark_stats.py --datasets sift1m --seeds 3     # SIFT1M only
    python benchmark_stats.py --datasets emb384,emb768        # 384D & 768D only
"""
import argparse
import csv
import ctypes
import math
import os
import sys
import tarfile
import time
import urllib.request
import numpy as np
import faiss

try:
    import torch
    HAS_TORCH_CUDA = torch.cuda.is_available()
except Exception:
    HAS_TORCH_CUDA = False

try:
    from scipy import stats as scipy_stats
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False

SIFT_URL = "ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz"
SIFT_DIR = os.path.join("data", "sift", "sift")


def load_locvec():
    ext = ".dll" if sys.platform == "win32" else (".dylib" if sys.platform == "darwin" else ".so")
    local_path = os.path.abspath(os.path.join("src", "locvec", f"liblocalvec{ext}"))
    if os.path.exists(local_path):
        lib_path = local_path
    else:
        import locvec
        lib_path = os.path.join(os.path.dirname(locvec.__file__), f"liblocalvec{ext}")
    lib = ctypes.CDLL(lib_path)
    f32p = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    i32p = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    lib.init_ivfsq8_memory.argtypes = [f32p, f32p, i32p, i32p, i32p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.init_ivfsq8_memory.restype = ctypes.c_int
    lib.ivfsq8_search_batch_api.argtypes = [f32p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, i32p, f32p]
    lib.ivfsq8_search_batch_api.restype = ctypes.c_int
    lib.ivfsq8_vram_bytes_api.restype = ctypes.c_size_t
    lib.cleanup_engine.restype = None
    return lib


def ensure_sift1m(download=False):
    if os.path.exists(os.path.join(SIFT_DIR, "sift_base.fvecs")):
        return
    if not download:
        raise FileNotFoundError(f"SIFT1M not found at {SIFT_DIR}. Re-run with --download.")
    os.makedirs(os.path.join("data", "sift"), exist_ok=True)
    tgz = os.path.join("data", "sift", "sift.tar.gz")
    print(f"Downloading SIFT1M from {SIFT_URL} ...")
    urllib.request.urlretrieve(SIFT_URL, tgz)
    with tarfile.open(tgz, "r:gz") as tf:
        if sys.version_info >= (3, 12):
            tf.extractall(os.path.join("data", "sift"), filter="data")
        else:
            tf.extractall(os.path.join("data", "sift"))
    os.remove(tgz)


def read_fvecs(path):
    r = np.fromfile(path, dtype=np.int32)
    d = r[0]
    return np.ascontiguousarray(r.reshape(-1, d + 1)[:, 1:].view(np.float32).copy())


def read_ivecs(path):
    r = np.fromfile(path, dtype=np.int32)
    d = r[0]
    return r.reshape(-1, d + 1)[:, 1:].copy()


def make_clustered_normalized(n, dims, nq, n_topics=256, spread=None, seed=123):
    """Generates unit-normalized clustered vectors (embedding-like, exact FP32 GT)."""
    if spread is None:
        # Scale spread inversely with sqrt(dims) so clusters stay realistic across 384D/768D
        spread = 0.85 / math.sqrt(dims)
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((n_topics, dims)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True) + 1e-12
    c_db = rng.integers(0, n_topics, size=n)
    db = centers[c_db] + spread * rng.standard_normal((n, dims)).astype(np.float32)
    db /= np.linalg.norm(db, axis=1, keepdims=True) + 1e-12
    c_q = rng.integers(0, n_topics, size=nq)
    qs = centers[c_q] + spread * rng.standard_normal((nq, dims)).astype(np.float32)
    qs /= np.linalg.norm(qs, axis=1, keepdims=True) + 1e-12
    db = np.ascontiguousarray(db, dtype=np.float32)
    qs = np.ascontiguousarray(qs, dtype=np.float32)
    # Exact FP32 ground truth via FAISS FlatL2
    idx_flat = faiss.IndexFlatL2(dims)
    if faiss.get_num_gpus() > 0:
        res = faiss.StandardGpuResources()
        g_flat = faiss.index_cpu_to_gpu(res, 0, idx_flat)
        g_flat.add(db)
        _, gt = g_flat.search(qs, 10)
        del g_flat, res
    else:
        idx_flat.add(db)
        _, gt = idx_flat.search(qs, 10)
    return db, qs, gt.astype(np.int32)


def paired_stats(lv_ms, fa_ms):
    """Returns dict of timing stats & paired significance tests (FAISS vs LocVec)."""
    a = np.asarray(lv_ms, dtype=np.float64)
    b = np.asarray(fa_ms, dtype=np.float64)
    n = len(a)
    diff = b - a  # positive means LocVec is faster
    mean_d = float(diff.mean())
    std_d = float(diff.std(ddof=1)) if n > 1 else 0.0
    se = std_d / math.sqrt(n) if n > 1 else 0.0
    t_crit = 1.96 if n >= 30 else 2.064
    ci_half = t_crit * se
    speedup = float(np.median(b) / np.median(a)) if np.median(a) > 0 else float("nan")
    if HAS_SCIPY and n >= 5 and std_d > 0:
        _, p_t = scipy_stats.ttest_rel(b, a)
        try:
            _, p_w = scipy_stats.wilcoxon(b, a)
        except Exception:
            p_w = float("nan")
    elif std_d > 0:
        t_stat = abs(mean_d / se)
        p_t = math.erfc(t_stat / math.sqrt(2.0))
        p_w = float("nan")
    else:
        p_t = 0.0 if mean_d != 0 else 1.0
        p_w = p_t
    return {
        "lv_p50": float(np.median(a)),
        "lv_p95": float(np.percentile(a, 95)),
        "lv_p99": float(np.percentile(a, 99)),
        "lv_mean": float(a.mean()),
        "fa_p50": float(np.median(b)),
        "fa_p95": float(np.percentile(b, 95)),
        "fa_p99": float(np.percentile(b, 99)),
        "fa_mean": float(b.mean()),
        "diff_mean": mean_d,
        "diff_ci95": ci_half,
        "speedup_p50": speedup,
        "p_ttest": float(p_t),
        "p_wilcoxon": float(p_w),
    }


def bench_paired(fn_lv, fn_fa, warmup=5, repeats=25):
    for _ in range(warmup):
        fn_lv()
        fn_fa()
    t_lv, t_fa = [], []
    out_lv = out_fa = None
    for i in range(repeats):
        # Alternate execution order to eliminate ordering/thermal bias
        if i % 2 == 0:
            t0 = time.perf_counter(); out_lv = fn_lv(); t_lv.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter(); out_fa = fn_fa(); t_fa.append((time.perf_counter() - t0) * 1000.0)
        else:
            t0 = time.perf_counter(); out_fa = fn_fa(); t_fa.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter(); out_lv = fn_lv(); t_lv.append((time.perf_counter() - t0) * 1000.0)
    return t_lv, t_fa, out_lv, out_fa


def recall_and_integrity(pred, gt, n_db, k=10):
    dups = sum(len(set(r[:k].tolist())) < k for r in pred)
    oob = int(((pred[:, :k] < 0) | (pred[:, :k] >= n_db)).sum())
    hits = sum(len(set(pred[i, :k].tolist()) & set(gt[i, :k].tolist())) for i in range(gt.shape[0]))
    return hits / (gt.shape[0] * k), dups, oob


def interp_iso_recall(points, targets=(0.70, 0.80, 0.90, 0.95, 0.97)):
    """points: list of (recall, qps) sorted by recall ascending."""
    pts = sorted(points, key=lambda x: x[0])
    rs = [p[0] for p in pts]
    qs = [p[1] for p in pts]
    out = {}
    for t in targets:
        if t < rs[0] or t > rs[-1]:
            out[t] = None
        else:
            out[t] = float(np.interp(t, rs, qs))
    return out


def vram_free_mb():
    if HAS_TORCH_CUDA:
        torch.cuda.empty_cache()
        free_b, _ = torch.cuda.mem_get_info()
        return free_b / (1024.0 * 1024.0)
    return float("nan")


def main():
    parser = argparse.ArgumentParser(description="Statistical benchmark suite: LocVec vs FAISS GPU")
    parser.add_argument("--download", action="store_true", help="Download SIFT1M if missing")
    parser.add_argument("--datasets", type=str, default="sift1m,emb384,emb768", help="Comma-separated list")
    parser.add_argument("--seeds", type=int, default=3, help="Number of clustering seeds (default: 3)")
    parser.add_argument("--repeats", type=int, default=25, help="Paired repeats per config (default: 25)")
    parser.add_argument("--csv", type=str, default="results_stats.csv", help="Output CSV path")
    args = parser.parse_args()

    has_gpu = hasattr(faiss, "get_num_gpus") and faiss.get_num_gpus() > 0
    if not has_gpu:
        raise RuntimeError("faiss-gpu is required for this benchmark suite.")

    lib = load_locvec()
    try:
        import locvec
        lv_ver = locvec.__version__
    except Exception:
        lv_ver = "local"
    print(f"LocVec {lv_ver} | FAISS {faiss.__version__} | SciPy={HAS_SCIPY} | TorchCUDA={HAS_TORCH_CUDA}", flush=True)
    if HAS_TORCH_CUDA:
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"Config: seeds={args.seeds}, repeats={args.repeats}, datasets={args.datasets}\n", flush=True)

    ds_list = [x.strip() for x in args.datasets.split(",") if x.strip()]
    rows = []
    nprobes = [4, 8, 16, 32, 64]
    total_configs = 0
    sig_wins = 0

    for ds_name in ds_list:
        if ds_name == "sift1m":
            ensure_sift1m(download=args.download)
            db = read_fvecs(os.path.join(SIFT_DIR, "sift_base.fvecs"))
            qs_all = read_fvecs(os.path.join(SIFT_DIR, "sift_query.fvecs"))
            gt_all = read_ivecs(os.path.join(SIFT_DIR, "sift_groundtruth.ivecs"))[:, :10]
            nlist = 1024
            q_sizes = [1, 64, 1000, 10000]
            tag = "REAL SIFT1M (1M x 128D)"
        elif ds_name == "emb384":
            db, qs_all, gt_all = make_clustered_normalized(200_000, 384, 2000, n_topics=256, seed=101)
            nlist = 512
            q_sizes = [1, 64, 1000]
            tag = "CLUSTERED NORM EMB384 (200K x 384D)"
        elif ds_name == "emb768":
            db, qs_all, gt_all = make_clustered_normalized(100_000, 768, 2000, n_topics=256, seed=202)
            nlist = 256
            q_sizes = [1, 64, 1000]
            tag = "CLUSTERED NORM EMB768 (100K x 768D)"
        else:
            raise ValueError(f"Unknown dataset: {ds_name}")

        n, dims = db.shape
        print("=" * 96)
        print(f"DATASET: {tag} | nlist={nlist}")
        print("=" * 96)

        for seed_idx in range(args.seeds):
            seed = 42 + seed_idx * 17
            km = faiss.Kmeans(dims, nlist, niter=20, verbose=False, seed=seed, gpu=True)
            train_n = min(n, 100_000)
            km.train(db[:train_n])
            centroids = np.ascontiguousarray(km.centroids, dtype=np.float32)
            _, assign = km.index.search(db, 1)
            assign = assign.reshape(-1)
            order = np.argsort(assign, kind="stable")
            counts = np.bincount(assign[order], minlength=nlist).astype(np.int32)
            offsets = np.zeros(nlist, dtype=np.int32)
            offsets[1:] = np.cumsum(counts[:-1])
            db_ivf = np.ascontiguousarray(db[order], dtype=np.float32)
            id_map = np.ascontiguousarray(order, dtype=np.int32)

            # Build LocVec
            v0 = vram_free_mb()
            assert lib.init_ivfsq8_memory(db_ivf, centroids, offsets, counts, id_map, n, nlist, dims) == 0
            lv_vram_init = v0 - vram_free_mb()

            # Build FAISS GPU SQ8 (same exact centroids & lists, encodeResidual=True default)
            qc = faiss.IndexFlatL2(dims)
            qc.add(centroids)
            f_cpu = faiss.IndexIVFScalarQuantizer(qc, dims, nlist, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_L2, True)
            f_cpu.is_trained = True
            _, tr_a = km.index.search(db[:train_n], 1)
            f_cpu.sq.train(db[:train_n] - centroids[tr_a.reshape(-1)])
            f_cpu.add(db)
            res = faiss.StandardGpuResources()
            res.setTempMemory(256 * 1024 * 1024)
            v1 = vram_free_mb()
            fg_sq = faiss.index_cpu_to_gpu(res, 0, f_cpu)
            fa_vram_init = v1 - vram_free_mb()
            del f_cpu

            # Spot-check distance error on first seed
            if seed_idx == 0:
                qs_e = np.ascontiguousarray(qs_all[:20])
                oi_e = np.zeros((20, 10), np.int32); od_e = np.zeros((20, 10), np.float32)
                lib.ivfsq8_search_batch_api(qs_e, 20, dims, min(64, nlist), 10, oi_e, od_e)
                ex_e = np.sum((db[oi_e] - qs_e[:, None, :]) ** 2, axis=-1)
                rel_e = np.abs(od_e - ex_e) / (ex_e + 1e-6)
                print(
                    f"[seed={seed}] Real VRAM init: LocVec={lv_vram_init:.1f} MB | "
                    f"FAISS(+256MB pool)={fa_vram_init:.1f} MB | "
                    f"L2 err mean/p95/max = {rel_e.mean():.3%}/{np.percentile(rel_e,95):.3%}/{rel_e.max():.3%}"
                )

            iso_lv, iso_fa = [], []
            for Q in q_sizes:
                if Q > qs_all.shape[0]:
                    continue
                qs = np.ascontiguousarray(qs_all[:Q])
                gt = gt_all[:Q]
                out_i = np.zeros((Q, 10), np.int32)
                out_d = np.zeros((Q, 10), np.float32)

                for npv in [p for p in nprobes if p <= nlist]:
                    fg_sq.nprobe = npv
                    t_lv, t_fa, _, (_, idx_fa) = bench_paired(
                        lambda p=npv: lib.ivfsq8_search_batch_api(qs, Q, dims, p, 10, out_i, out_d),
                        lambda: fg_sq.search(qs, 10),
                        warmup=5, repeats=args.repeats,
                    )
                    st = paired_stats(t_lv, t_fa)
                    r_lv, dups_lv, oob_lv = recall_and_integrity(out_i, gt, n, 10)
                    r_fa, dups_fa, oob_fa = recall_and_integrity(idx_fa, gt, n, 10)
                    assert dups_lv == 0 and oob_lv == 0, f"LocVec integrity failure: dups={dups_lv} oob={oob_lv}"
                    qps_lv = Q * 1000.0 / st["lv_p50"]
                    qps_fa = Q * 1000.0 / st["fa_p50"]
                    if Q == 1000:
                        iso_lv.append((r_lv, qps_lv))
                        iso_fa.append((r_fa, qps_fa))
                    total_configs += 1
                    is_sig = (st["speedup_p50"] > 1.0 and st["p_ttest"] < 0.001)
                    if is_sig:
                        sig_wins += 1
                    rows.append({
                        "dataset": ds_name, "seed": seed, "Q": Q, "nprobe": npv,
                        "lv_r10": round(r_lv, 5), "fa_r10": round(r_fa, 5),
                        "lv_qps_p50": round(qps_lv, 1), "fa_qps_p50": round(qps_fa, 1),
                        "speedup_p50": round(st["speedup_p50"], 4),
                        "lv_p50_ms": round(st["lv_p50"], 4), "lv_p95_ms": round(st["lv_p95"], 4), "lv_p99_ms": round(st["lv_p99"], 4),
                        "fa_p50_ms": round(st["fa_p50"], 4), "fa_p95_ms": round(st["fa_p95"], 4), "fa_p99_ms": round(st["fa_p99"], 4),
                        "diff_mean_ms": round(st["diff_mean"], 4), "diff_ci95_ms": round(st["diff_ci95"], 4),
                        "p_ttest": f"{st['p_ttest']:.2e}", "p_wilcoxon": f"{st['p_wilcoxon']:.2e}",
                        "lv_vram_init_mb": round(lv_vram_init, 1), "fa_vram_init_mb": round(fa_vram_init, 1),
                    })
                    if seed_idx == 0 and Q in (1, 1000, 10000):
                        print(
                            f"  Q={Q:>5} p={npv:>2} | LV {r_lv:>6.2%} {st['lv_p50']:>7.2f}ms (p95={st['lv_p95']:>6.2f}) | "
                            f"FA {r_fa:>6.2%} {st['fa_p50']:>7.2f}ms | {st['speedup_p50']:.2f}x | p={st['p_ttest']:.1e}",
                            flush=True,
                        )

            if seed_idx == 0 and iso_lv:
                il = interp_iso_recall(iso_lv)
                ifa = interp_iso_recall(iso_fa)
                print(f"  Iso-recall QPS @Q=1000 (seed={seed}):")
                for tgt in sorted(il.keys()):
                    if il[tgt] is not None and ifa[tgt] is not None:
                        print(f"    R@10={tgt:.0%}: LocVec={il[tgt]:>9,.0f} QPS | FAISS={ifa[tgt]:>9,.0f} QPS | {il[tgt]/ifa[tgt]:.2f}x")

            del fg_sq, res
            lv_vram_after = v0 - vram_free_mb() if HAS_TORCH_CUDA else float("nan")
            if seed_idx == 0:
                print(f"  Peak real VRAM delta (LocVec after max Q, FAISS freed): {lv_vram_after:.1f} MB\n")

            lib.cleanup_engine()

    with open(args.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("=" * 96)
    print(f"SUMMARY: Statistically significant LocVec wins (p < 0.001, paired t-test): {sig_wins} / {total_configs} configs")
    print(f"Full raw summary saved to: {args.csv}")
    print("=" * 96)


if __name__ == "__main__":
    main()
