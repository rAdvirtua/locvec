#!/usr/bin/env python
"""
Fair, shared-cluster iso-recall benchmark on REAL SIFT1M (1,000,000 x 128D).

Usage:
    python benchmark_sift1m.py --download                 # downloads SIFT1M (~168 MB) if missing
    python benchmark_sift1m.py                            # Q=1000, shared IVF centroids (p50 QPS)
    python benchmark_sift1m.py --queries 10000            # Q=10000 batch sweep
    python benchmark_sift1m.py --no-encode-residual       # compare against FAISS encodeResidual=False

Compares:
  1. LocVec IVF-SQ8 (affine uint8 __dp4a)  -- zero rerank
  2. FAISS GPU IVF-SQ8                     -- EXACT same IVF centroids & inverted lists
  3. FAISS GPU IVF-PQ8 (M=32)              -- reference PQ8 (1/4 code size, lower recall ceiling)
"""
import argparse
import ctypes
import os
import sys
import tarfile
import time
import urllib.request
import numpy as np
import faiss

SIFT_URL = "ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz"
SIFT_DIR = os.path.join("data", "sift", "sift")


def load_locvec():
    if sys.platform == "win32":
        ext = ".dll"
    elif sys.platform == "darwin":
        ext = ".dylib"
    else:
        ext = ".so"
    local_path = os.path.abspath(os.path.join("src", "locvec", f"liblocalvec{ext}"))
    if os.path.exists(local_path):
        lib_path = local_path
    else:
        try:
            import locvec
            pkg_path = os.path.join(os.path.dirname(locvec.__file__), f"liblocalvec{ext}")
            if not os.path.exists(pkg_path):
                raise FileNotFoundError(
                    f"CUDA library not found at {local_path} or {pkg_path}. "
                    "Install on a CUDA machine or build from source (see README.md)."
                )
            lib_path = pkg_path
        except ImportError as exc:
            raise FileNotFoundError(
                f"Compiled library not found at {local_path} and locvec is not installed."
            ) from exc
    lib = ctypes.CDLL(lib_path)
    f32p = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    i32p = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")

    lib.init_ivfsq8_memory.argtypes = [
        f32p, f32p, i32p, i32p, i32p, ctypes.c_int, ctypes.c_int, ctypes.c_int
    ]
    lib.init_ivfsq8_memory.restype = ctypes.c_int
    lib.ivfsq8_search_batch_api.argtypes = [
        f32p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, i32p, f32p
    ]
    lib.ivfsq8_search_batch_api.restype = ctypes.c_int
    lib.ivfsq8_vram_bytes_api.restype = ctypes.c_size_t
    lib.cleanup_engine.restype = None
    return lib


def ensure_sift1m(download=False):
    base_file = os.path.join(SIFT_DIR, "sift_base.fvecs")
    if os.path.exists(base_file):
        return
    if not download:
        raise FileNotFoundError(
            f"SIFT1M not found at {SIFT_DIR}. Re-run with: python benchmark_sift1m.py --download"
        )
    target_root = os.path.join("data", "sift")
    os.makedirs(target_root, exist_ok=True)
    tgz_path = os.path.join(target_root, "sift.tar.gz")
    print(f"Downloading SIFT1M (~168 MB) from {SIFT_URL} ...")
    urllib.request.urlretrieve(SIFT_URL, tgz_path)
    print("Extracting sift.tar.gz ...")
    with tarfile.open(tgz_path, "r:gz") as tf:
        if sys.version_info >= (3, 12):
            tf.extractall(target_root, filter="data")
        else:
            tf.extractall(target_root)
    os.remove(tgz_path)
    print("SIFT1M ready.\n")


def read_fvecs(path):
    raw = np.fromfile(path, dtype=np.int32)
    d = raw[0]
    return raw.reshape(-1, d + 1)[:, 1:].view(np.float32).copy()


def read_ivecs(path):
    raw = np.fromfile(path, dtype=np.int32)
    d = raw[0]
    return raw.reshape(-1, d + 1)[:, 1:].copy()


def recall_at_k(pred, gt, k=10):
    hits = 0
    for i in range(gt.shape[0]):
        hits += len(set(pred[i, :k].tolist()) & set(gt[i, :k].tolist()))
    return hits / (gt.shape[0] * k)


def time_fn(fn, n_queries, warmup=5, repeats=15):
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        res = fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    median_ms = float(np.median(samples))
    return median_ms / n_queries, res


def main():
    parser = argparse.ArgumentParser(description="LocVec vs FAISS GPU SIFT1M iso-recall benchmark")
    parser.add_argument("--download", action="store_true", help="Download SIFT1M if missing (~168 MB)")
    parser.add_argument("--queries", type=int, default=1000, help="Number of query vectors (default: 1000)")
    parser.add_argument("--nlist", type=int, default=1024, help="Number of IVF clusters (default: 1024)")
    parser.add_argument(
        "--no-encode-residual",
        action="store_true",
        help="Disable FAISS SQ8 residual encoding (default: True, matching FAISS default)",
    )
    args = parser.parse_args()
    enc_res = not args.no_encode_residual

    ensure_sift1m(download=args.download)
    lib = load_locvec()

    db = np.ascontiguousarray(read_fvecs(os.path.join(SIFT_DIR, "sift_base.fvecs")), dtype=np.float32)
    qs = np.ascontiguousarray(read_fvecs(os.path.join(SIFT_DIR, "sift_query.fvecs"))[: args.queries], dtype=np.float32)
    gt = read_ivecs(os.path.join(SIFT_DIR, "sift_groundtruth.ivecs"))[: args.queries, :10]
    n, dims = db.shape
    nq, top_k = qs.shape[0], 10
    nlist = args.nlist
    nprobes = [4, 8, 16, 32, 64]
    has_faiss_gpu = hasattr(faiss, "get_num_gpus") and faiss.get_num_gpus() > 0

    print(f"Dataset: REAL SIFT1M | N={n:,}, D={dims}, Q={nq}, nlist={nlist}, top_k={top_k}")
    print(f"FAISS {faiss.__version__} (gpus={faiss.get_num_gpus() if hasattr(faiss, 'get_num_gpus') else 0})")
    if not has_faiss_gpu:
        print("  [note] faiss-gpu not detected; falling back to FAISS CPU for comparison.\n")

    # Build shared IVF clustering (same clusters for LocVec & reference)
    t0 = time.perf_counter()
    km = faiss.Kmeans(dims, nlist, niter=20, verbose=False, seed=42, gpu=has_faiss_gpu)
    km.train(db[:100_000])
    centroids = np.ascontiguousarray(km.centroids, dtype=np.float32)
    _, assign = km.index.search(db, 1)
    assign = assign.reshape(-1)
    order = np.argsort(assign, kind="stable")
    counts = np.bincount(assign[order], minlength=nlist).astype(np.int32)
    offsets = np.zeros(nlist, dtype=np.int32)
    offsets[1:] = np.cumsum(counts[:-1])
    db_ivf = np.ascontiguousarray(db[order], dtype=np.float32)
    id_map = np.ascontiguousarray(order, dtype=np.int32)
    _, probe_ids = km.index.search(qs[: min(nq, 1000)], max(nprobes))
    avg_scanned = counts[probe_ids].sum(axis=1).mean()
    print(f"Shared IVF trained & built in {(time.perf_counter() - t0) * 1000:.0f} ms")
    print(f"Avg vectors scanned @nprobe={max(nprobes)}: {avg_scanned:,.0f} ({avg_scanned / n:.2%} of DB)\n")

    # 1. LocVec IVF-SQ8 (affine uint8 __dp4a)
    assert lib.init_ivfsq8_memory(db_ivf, centroids, offsets, counts, id_map, n, nlist, dims) == 0
    lv_vram_mb = lib.ivfsq8_vram_bytes_api() / (1024.0 * 1024.0)
    out_i = np.zeros((nq, top_k), dtype=np.int32)
    out_d = np.zeros((nq, top_k), dtype=np.float32)
    out_i1 = np.zeros((1, top_k), dtype=np.int32)
    out_d1 = np.zeros((1, top_k), dtype=np.float32)
    q1 = np.ascontiguousarray(qs[:1])

    lv_results = []
    for npv in nprobes:
        mb, _ = time_fn(lambda p=npv: lib.ivfsq8_search_batch_api(qs, nq, dims, p, top_k, out_i, out_d), nq)
        m1, _ = time_fn(lambda p=npv: lib.ivfsq8_search_batch_api(q1, 1, dims, p, top_k, out_i1, out_d1), 1, warmup=5, repeats=15)
        lv_results.append((npv, recall_at_k(out_i, gt, top_k), 1000.0 / mb, m1))
    lib.cleanup_engine()

    # 2. FAISS IVF-SQ8 (EXACT SAME centroids & lists) & 3. FAISS IVF-PQ8 (GPU if available, else CPU)
    fsq_idx_mb = (n * (dims + 8) + nlist * dims * 4) / (1024.0 * 1024.0)
    fpq_idx_mb = (n * (32 + 8) + nlist * dims * 4) / (1024.0 * 1024.0)
    fsq_results, fpq_results = [], []

    q_cpu_sq = faiss.IndexFlatL2(dims)
    q_cpu_sq.add(centroids)
    f_sq_cpu = faiss.IndexIVFScalarQuantizer(
        q_cpu_sq, dims, nlist, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_L2, enc_res
    )
    f_sq_cpu.is_trained = True
    if enc_res:
        _, tr_assign = km.index.search(db[:100_000], 1)
        f_sq_cpu.sq.train(db[:100_000] - centroids[tr_assign.reshape(-1)])
    else:
        f_sq_cpu.sq.train(db[:100_000])
    f_sq_cpu.add(db)

    if has_faiss_gpu:
        res = faiss.StandardGpuResources()
        res.setTempMemory(256 * 1024 * 1024)
        fg_sq = faiss.index_cpu_to_gpu(res, 0, f_sq_cpu)
        del f_sq_cpu
        for npv in nprobes:
            fg_sq.nprobe = npv
            mb, (_, idx) = time_fn(lambda: fg_sq.search(qs, top_k), nq)
            m1, _ = time_fn(lambda: fg_sq.search(q1, top_k), 1, warmup=5, repeats=15)
            fsq_results.append((npv, recall_at_k(idx, gt, top_k), 1000.0 / mb, m1))
        del fg_sq

        cfg_pq = faiss.GpuIndexIVFPQConfig()
        cfg_pq.useFloat16LookupTables = True
        fg_pq = faiss.GpuIndexIVFPQ(res, dims, nlist, 32, 8, faiss.METRIC_L2, cfg_pq)
        fg_pq.train(db[:100_000])
        fg_pq.add(db)
        for npv in nprobes:
            fg_pq.nprobe = npv
            mb, (_, idx) = time_fn(lambda: fg_pq.search(qs, top_k), nq)
            m1, _ = time_fn(lambda: fg_pq.search(q1, top_k), 1, warmup=5, repeats=15)
            fpq_results.append((npv, recall_at_k(idx, gt, top_k), 1000.0 / mb, m1))
        del fg_pq, res
        label_sq, label_pq = f"FAISS GPU SQ8 ({'res' if enc_res else 'raw'})", "FAISS GPU PQ8"
    else:
        for npv in nprobes:
            f_sq_cpu.nprobe = npv
            mb, (_, idx) = time_fn(lambda: f_sq_cpu.search(qs, top_k), nq, warmup=1, repeats=2)
            m1, _ = time_fn(lambda: f_sq_cpu.search(q1, top_k), 1, warmup=2, repeats=5)
            fsq_results.append((npv, recall_at_k(idx, gt, top_k), 1000.0 / mb, m1))

        q_cpu2 = faiss.IndexFlatL2(dims)
        f_pq = faiss.IndexIVFPQ(q_cpu2, dims, nlist, 32, 8)
        f_pq.train(db[:100_000])
        f_pq.add(db)
        for npv in nprobes:
            f_pq.nprobe = npv
            mb, (_, idx) = time_fn(lambda: f_pq.search(qs, top_k), nq, warmup=1, repeats=2)
            m1, _ = time_fn(lambda: f_pq.search(q1, top_k), 1, warmup=2, repeats=5)
            fpq_results.append((npv, recall_at_k(idx, gt, top_k), 1000.0 / mb, m1))
        label_sq, label_pq = f"FAISS CPU SQ8 ({'res' if enc_res else 'raw'})", "FAISS CPU PQ8"

    print("=" * 76)
    print(f"REAL SIFT1M (N={n:,} x {dims}D, Q={nq}) -- SHARED-CLUSTER p50 SWEEP")
    print("=" * 76)
    print("Estimated Index + Scratch VRAM (use torch.cuda.mem_get_info for exact delta):")
    print(f"  LocVec IVF-SQ8 (uint8): {lv_vram_mb:.1f} MB total (incl. batch scratch)")
    print(f"  {label_sq:<22} {fsq_idx_mb:.1f} MB index" + (" (+256 MB temp pool)" if has_faiss_gpu else ""))
    print(f"  {label_pq:<22} {fpq_idx_mb:.1f} MB index" + (" (+256 MB temp pool)" if has_faiss_gpu else ""))
    print()
    print(f"{'nprobe':>6} | {'LocVec SQ8':^20} | {label_sq:^20} | {label_pq:^20}")
    print(f"{'':>6} | {'R@10    QPS   1Q(ms)':^20} | {'R@10    QPS   1Q(ms)':^20} | {'R@10    QPS   1Q(ms)':^20}")
    print("-" * 76)
    for (p, lr, lq, l1), (_, sr, sq, s1), (_, pr, pq, p1) in zip(lv_results, fsq_results, fpq_results):
        print(f"{p:>6} | {lr:>5.1%} {lq:>6,.0f} {l1:>6.2f} | {sr:>5.1%} {sq:>6,.0f} {s1:>6.2f} | {pr:>5.1%} {pq:>6,.0f} {p1:>6.2f}")


if __name__ == "__main__":
    main()
