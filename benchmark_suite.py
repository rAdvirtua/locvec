#!/usr/bin/env python
"""
LocVec Multi-Scale GPU Benchmark Suite
Compares (in conda env `tf` with PyTorch CUDA + FAISS CPU):
  - FAISS CPU Exact (IndexFlatL2)
  - FAISS CPU IVF-PQ (M=96, 8-bit)
  - FAISS CPU IVF-PQ FastScan (M=96, 4-bit, if available)
  - FAISS CPU HNSW (IndexHNSWFlat)
  - PyTorch CUDA Exact (FP16 Tensor Core matmul on RTX 3050)
  - LocVec Exact CUDA (zero-spill + FP16 Tensor Core GEMM)
  - LocVec IVF-PQ8 CUDA (zero-spill, SoA coalesced codes, single-pass smem LUT, FP16 rerank)
  - LocVec IVF-SQ8 CUDA (__dp4a int8 dot product, zero LUT, int4 coalesced)
  - LocVec IVF-RaBitQ CUDA (rotated 1-bit + 4-bit query __popcll + optional FP16 rerank)
"""
import os
import sys
import time
import ctypes
import numpy as np
import torch
import faiss

LIB_PATH = os.path.abspath(os.path.join("src", "locvec", "liblocalvec.dll"))
lib = ctypes.CDLL(LIB_PATH)

F32P = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
I32P = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
U8P = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
U64P = np.ctypeslib.ndpointer(dtype=np.uint64, flags="C_CONTIGUOUS")

lib.init_engine.argtypes = [ctypes.c_int, ctypes.c_char_p]
lib.init_engine.restype = ctypes.c_int
lib.cleanup_engine.restype = None

lib.init_vram_pool_memory.argtypes = [F32P, I32P, ctypes.c_int, ctypes.c_int]
lib.init_vram_pool_memory.restype = ctypes.c_int
lib.exact_search_batch_wrapper.argtypes = [F32P, ctypes.c_int, ctypes.c_int, ctypes.c_int, I32P, F32P]
lib.exact_search_batch_wrapper.restype = ctypes.c_int

lib.init_ivfpq_memory.argtypes = [
    U8P, F32P, F32P, I32P, I32P, I32P, F32P,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
]
lib.init_ivfpq_memory.restype = ctypes.c_int
lib.vector_search_batch.argtypes = [F32P, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, I32P, F32P]
lib.vector_search_batch.restype = ctypes.c_int

lib.init_ivfsq8_memory.argtypes = [
    F32P, F32P, I32P, I32P, I32P,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
]
lib.init_ivfsq8_memory.restype = ctypes.c_int
lib.ivfsq8_search_batch_api.argtypes = [F32P, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, I32P, F32P]
lib.ivfsq8_search_batch_api.restype = ctypes.c_int

lib.init_ivfrabitq_memory.argtypes = [
    U64P, F32P, F32P, F32P, F32P, F32P, I32P, I32P, I32P, F32P,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
]
lib.init_ivfrabitq_memory.restype = ctypes.c_int
lib.ivfrabitq_search_batch_api.argtypes = [
    F32P, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, I32P, F32P
]
lib.ivfrabitq_search_batch_api.restype = ctypes.c_int


def recall_at_k(pred, gt, k):
    hits = 0
    for i in range(gt.shape[0]):
        p = set(pred[i, :k].tolist())
        p.discard(-1)
        g = set(gt[i, :k].tolist())
        hits += len(p & g)
    return hits / (gt.shape[0] * k)


def make_clustered_normalized(n, dims=384, n_topics=256, n_queries=256, seed=123):
    """Generate realistic SentenceTransformer-like clustered unit-norm embeddings."""
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((n_topics, dims)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    # Zipf-ish cluster assignment + isotropic noise around topic
    labels = rng.integers(0, n_topics, size=n)
    noise = rng.standard_normal((n, dims)).astype(np.float32) * 0.10
    db = centers[labels] + noise
    db /= np.linalg.norm(db, axis=1, keepdims=True)

    q_labels = rng.integers(0, n_topics, size=n_queries)
    q_noise = rng.standard_normal((n_queries, dims)).astype(np.float32) * 0.12
    qs = centers[q_labels] + q_noise
    qs /= np.linalg.norm(qs, axis=1, keepdims=True)
    return np.ascontiguousarray(db), np.ascontiguousarray(qs)


def build_ivf_and_codes_gpu(db, nlist, dims=384, M=96, ks=256):
    """Train IVF centroids via FAISS kmeans, build reordered IVF layout + PQ8 + RaBitQ codes on GPU."""
    n = db.shape[0]
    t0 = time.perf_counter()
    km = faiss.Kmeans(dims, nlist, niter=20, verbose=False, seed=42)
    km.train(db)
    centroids = np.ascontiguousarray(km.centroids, dtype=np.float32)
    _, assign = km.index.search(db, 1)
    assign = assign.reshape(-1)

    order = np.argsort(assign, kind="stable")
    sorted_labels = assign[order]
    counts = np.bincount(sorted_labels, minlength=nlist).astype(np.int32)
    offsets = np.zeros(nlist, dtype=np.int32)
    if nlist > 1:
        offsets[1:] = np.cumsum(counts[:-1])
    db_ivf = np.ascontiguousarray(db[order], dtype=np.float32)
    id_map = np.ascontiguousarray(order, dtype=np.int32)
    t_ivf = (time.perf_counter() - t0) * 1000

    # --- Train PQ8 on residuals using PyTorch CUDA (super fast!) ---
    t0 = time.perf_counter()
    sub_dim = dims // M
    device = torch.device("cuda")
    residuals = db_ivf - centroids[sorted_labels]
    res_t = torch.from_numpy(residuals.reshape(n, M, sub_dim).transpose(1, 0, 2)).to(device)
    max_train = min(n, 16384)
    torch.manual_seed(42)
    if n > max_train:
        perm = torch.randperm(n, device=device)[:max_train]
        tr = res_t[:, perm, :]
    else:
        tr = res_t
    cb = tr[:, :ks, :].clone()
    chunk = 4096
    for _ in range(12):
        new_cb = torch.zeros_like(cb)
        cnt_t = torch.zeros((M, ks, 1), device=device, dtype=torch.float32)
        for s in range(0, max_train, chunk):
            e = min(s + chunk, max_train)
            sub = tr[:, s:e, :]
            d = torch.cdist(sub, cb, p=2.0)
            a = torch.argmin(d, dim=2)
            new_cb.scatter_add_(1, a.unsqueeze(-1).expand(-1, -1, sub_dim), sub)
            cnt_t.scatter_add_(1, a.unsqueeze(-1), torch.ones((M, e - s, 1), device=device))
        cb = torch.where(cnt_t > 0, new_cb / cnt_t.clamp(min=1.0), cb)
    pq_codes = np.empty((n, M), dtype=np.uint8)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        d = torch.cdist(res_t[:, s:e, :], cb, p=2.0)
        pq_codes[s:e] = torch.argmin(d, dim=2).T.to(torch.uint8).cpu().numpy()
    codebooks = np.ascontiguousarray(cb.cpu().numpy(), dtype=np.float32)
    pq_codes = np.ascontiguousarray(pq_codes, dtype=np.uint8)
    t_pq = (time.perf_counter() - t0) * 1000

    # --- Build RaBitQ 1-bit rotated residual codes on GPU ---
    t0 = time.perf_counter()
    gen = torch.Generator(device=device).manual_seed(42)
    G = torch.randn((dims, dims), generator=gen, device=device, dtype=torch.float32)
    Q_mat, R_mat = torch.linalg.qr(G)
    diag = torch.sign(torch.diag(R_mat))
    diag[diag == 0] = 1.0
    P = (Q_mat * diag.unsqueeze(0)).contiguous()  # Orthogonal [D, D]
    c_t = torch.from_numpy(centroids).to(device)
    rot_centroids = (c_t @ P.T).contiguous()

    n_words = (dims + 63) // 64
    rbq_codes = np.zeros((n, n_words), dtype=np.uint64)
    r_norms2 = np.zeros(n, dtype=np.float32)
    r_factors = np.zeros(n, dtype=np.float32)
    bit_weights = (1 << torch.arange(64, device=device, dtype=torch.int64))
    inv_sqrt_d = 1.0 / np.sqrt(dims)
    chunk_r = 8192
    for s in range(0, n, chunk_r):
        e = min(s + chunk_r, n)
        rr = torch.from_numpy(residuals[s:e]).to(device)
        rrot = rr @ P.T
        n2 = (rrot * rrot).sum(dim=1)
        norm = torch.sqrt(n2.clamp(min=1e-12))
        abs_sum = rrot.abs().sum(dim=1)
        o_bar_o = (abs_sum / norm) * inv_sqrt_d
        fac = (norm / o_bar_o.clamp(min=1e-6)) * inv_sqrt_d
        r_norms2[s:e] = n2.cpu().numpy()
        r_factors[s:e] = fac.cpu().numpy()
        bits = (rrot >= 0).to(torch.int64)
        for w in range(n_words):
            bw = bits[:, w * 64 : min((w + 1) * 64, dims)]
            if bw.shape[1] < 64:
                bw = torch.nn.functional.pad(bw, (0, 64 - bw.shape[1]))
            # Pack via uint8/int64 bitwise shift in chunks (signed int64 -> view uint64)
            packed = torch.zeros(e - s, device=device, dtype=torch.int64)
            for b in range(64):
                packed |= (bw[:, b] << b)
            rbq_codes[s:e, w] = packed.cpu().numpy().view(np.uint64)

    rot_mat_np = np.ascontiguousarray(P.cpu().numpy(), dtype=np.float32)
    rot_cent_np = np.ascontiguousarray(rot_centroids.cpu().numpy(), dtype=np.float32)
    t_rbq = (time.perf_counter() - t0) * 1000
    print(f"  Build times: IVF={t_ivf:.0f}ms, PQ8={t_pq:.0f}ms, RaBitQ={t_rbq:.0f}ms")

    return dict(
        db_ivf=db_ivf, centroids=centroids, offsets=offsets, counts=counts, id_map=id_map,
        pq_codes=pq_codes, codebooks=codebooks,
        rbq_codes=rbq_codes, r_norms2=r_norms2, r_factors=r_factors,
        rot_mat=rot_mat_np, rot_centroids=rot_cent_np,
    )


def time_fn(fn, n_queries, warmup=2, repeats=5):
    for _ in range(warmup):
        fn()
    best = 1e30
    for _ in range(repeats):
        t0 = time.perf_counter()
        res = fn()
        dt = (time.perf_counter() - t0) * 1000.0
        if dt < best:
            best = dt
    return best / n_queries, res


def run_scale_benchmark(label, db, qs, nlist, nprobe, top_k=10, rerank_k=24):
    n, dims = db.shape
    nq = qs.shape[0]
    print("\n" + "=" * 86)
    print(f"{label}: N={n:,}, D={dims}, Q={nq}, nlist={nlist}, nprobe={nprobe}, top_k={top_k}")
    print("=" * 86)

    # Exact Ground Truth (FAISS CPU Exact)
    fi_flat = faiss.IndexFlatL2(dims)
    fi_flat.add(db)
    ms_flat_b, (_, gt_idx) = time_fn(lambda: fi_flat.search(qs, top_k), nq, warmup=1, repeats=2)
    ms_flat_1, _ = time_fn(lambda: fi_flat.search(qs[:1], top_k), 1, warmup=2, repeats=10)

    # Build shared IVF + PQ8 + RaBitQ index
    idx_data = build_ivf_and_codes_gpu(db, nlist, dims=dims, M=dims // 4, ks=256)

    # Check real FAISS GPU availability
    gpu_rows = []
    n_gpus = faiss.get_num_gpus() if hasattr(faiss, "get_num_gpus") else 0
    if n_gpus > 0:
        try:
            res = faiss.StandardGpuResources()
            res.setTempMemory(256 * 1024 * 1024)

            # 1. FAISS GPU Exact (FP16)
            cfg_flat16 = faiss.GpuIndexFlatConfig()
            cfg_flat16.useFloat16 = True
            fg_flat = faiss.GpuIndexFlatL2(res, dims, cfg_flat16)
            fg_flat.add(db)
            ms_gf_b, (_, gf_idx) = time_fn(lambda: fg_flat.search(qs, top_k), nq, warmup=3, repeats=5)
            ms_gf_1, _ = time_fn(lambda: fg_flat.search(qs[:1], top_k), 1, warmup=5, repeats=20)
            gpu_rows.append(("FAISS GPU Exact (FP16)", ms_gf_1, ms_gf_b, recall_at_k(gf_idx, gt_idx, top_k), n * dims * 2 / 1e6))
            del fg_flat

            # 2. FAISS GPU IVF-PQ8 (M=96, 8-bit)
            try:
                cfg_pq = faiss.GpuIndexIVFPQConfig()
                cfg_pq.useFloat16LookupTables = True
                fg_pq = faiss.GpuIndexIVFPQ(res, dims, nlist, dims // 4, 8, faiss.METRIC_L2, cfg_pq)
                fg_pq.train(db[:min(n, 32768)])
                fg_pq.add(db)
                fg_pq.nprobe = nprobe
                ms_gpq_b, (_, gpq_idx) = time_fn(lambda: fg_pq.search(qs, top_k), nq, warmup=3, repeats=5)
                ms_gpq_1, _ = time_fn(lambda: fg_pq.search(qs[:1], top_k), 1, warmup=5, repeats=20)
                gpu_rows.append(("FAISS GPU IVF-PQ8 (M=96)", ms_gpq_1, ms_gpq_b, recall_at_k(gpq_idx, gt_idx, top_k), n * (dims // 4) / 1e6))
                del fg_pq
            except Exception as e:
                print(f"  [warn] FAISS GPU IVF-PQ8 M=96 skipped: {e}")

            # 3. FAISS GPU IVF-SQ8
            try:
                cfg_sq = faiss.GpuIndexIVFScalarQuantizerConfig()
                fg_sq = faiss.GpuIndexIVFScalarQuantizer(
                    res, dims, nlist, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_L2, True, cfg_sq
                )
                fg_sq.train(db[:min(n, 32768)])
                fg_sq.add(db)
                fg_sq.nprobe = nprobe
                ms_gsq_b, (_, gsq_idx) = time_fn(lambda: fg_sq.search(qs, top_k), nq, warmup=3, repeats=5)
                ms_gsq_1, _ = time_fn(lambda: fg_sq.search(qs[:1], top_k), 1, warmup=5, repeats=20)
                gpu_rows.append(("FAISS GPU IVF-SQ8", ms_gsq_1, ms_gsq_b, recall_at_k(gsq_idx, gt_idx, top_k), n * (dims + 8) / 1e6))
                del fg_sq
            except Exception as e:
                print(f"  [warn] FAISS GPU IVF-SQ8 skipped: {e}")

            del res
        except Exception as e:
            print(f"  [warn] FAISS GPU benchmark error: {e}")

    # FAISS CPU IVF-PQ8
    q_pq = faiss.IndexFlatL2(dims)
    f_ivfpq = faiss.IndexIVFPQ(q_pq, dims, nlist, dims // 4, 8)
    f_ivfpq.train(db[:min(n, 32768)])
    f_ivfpq.add(db)
    f_ivfpq.nprobe = nprobe
    ms_fpq_b, (_, fpq_idx) = time_fn(lambda: f_ivfpq.search(qs, top_k), nq, warmup=1, repeats=3)
    ms_fpq_1, _ = time_fn(lambda: f_ivfpq.search(qs[:1], top_k), 1, warmup=2, repeats=10)
    rec_fpq = recall_at_k(fpq_idx, gt_idx, top_k)

    # FAISS CPU IVF-PQ FastScan (4-bit SIMD!)
    has_fs = hasattr(faiss, "IndexIVFPQFastScan")
    if has_fs:
        q_fs = faiss.IndexFlatL2(dims)
        f_fs = faiss.IndexIVFPQFastScan(q_fs, dims, nlist, dims // 4, 4)
        f_fs.train(db[:min(n, 32768)])
        f_fs.add(db)
        f_fs.nprobe = nprobe
        ms_fs_b, (_, fs_idx) = time_fn(lambda: f_fs.search(qs, top_k), nq, warmup=1, repeats=3)
        ms_fs_1, _ = time_fn(lambda: f_fs.search(qs[:1], top_k), 1, warmup=2, repeats=10)
        rec_fs = recall_at_k(fs_idx, gt_idx, top_k)

    # FAISS CPU HNSW (M=32, efSearch=64)
    f_hnsw = faiss.IndexHNSWFlat(dims, 32)
    f_hnsw.hnsw.efConstruction = 64
    f_hnsw.hnsw.efSearch = 64
    f_hnsw.add(db)
    ms_hnsw_b, (_, hnsw_idx) = time_fn(lambda: f_hnsw.search(qs, top_k), nq, warmup=1, repeats=3)
    ms_hnsw_1, _ = time_fn(lambda: f_hnsw.search(qs[:1], top_k), 1, warmup=2, repeats=10)
    rec_hnsw = recall_at_k(hnsw_idx, gt_idx, top_k)

    # PyTorch CUDA Exact (FP16 Tensor Core matmul)
    db_t16 = torch.from_numpy(db).to("cuda", dtype=torch.float16)
    db_n2 = (db_t16.float() ** 2).sum(dim=1)
    def pt_exact(q_np):
        q_t = torch.from_numpy(q_np).to("cuda", dtype=torch.float16)
        qn2 = (q_t.float() ** 2).sum(dim=1, keepdim=True)
        dots = (q_t @ db_t16.T).float()
        dists = qn2 + db_n2.unsqueeze(0) - 2.0 * dots
        _, top = torch.topk(dists, top_k, dim=1, largest=False)
        res = top.cpu().numpy()
        torch.cuda.synchronize()
        return res
    torch.cuda.synchronize()
    ms_pt_b, pt_idx = time_fn(lambda: pt_exact(qs), nq, warmup=3, repeats=5)
    ms_pt_1, _ = time_fn(lambda: pt_exact(qs[:1]), 1, warmup=5, repeats=15)
    rec_pt = recall_at_k(pt_idx, gt_idx, top_k)
    del db_t16, db_n2
    torch.cuda.empty_cache()

    # Load LocVec pools
    out_i = np.zeros((nq, top_k), dtype=np.int32)
    out_d = np.zeros((nq, top_k), dtype=np.float32)
    out_i1 = np.zeros((1, top_k), dtype=np.int32)
    out_d1 = np.zeros((1, top_k), dtype=np.float32)
    q1 = np.ascontiguousarray(qs[:1])

    # LocVec Exact CUDA (cleanup immediately after to keep VRAM clean)
    assert lib.init_vram_pool_memory(idx_data["db_ivf"], idx_data["id_map"], n, dims) == 0
    ms_lvex_b, _ = time_fn(lambda: lib.exact_search_batch_wrapper(qs, nq, dims, top_k, out_i, out_d), nq, warmup=3, repeats=5)
    rec_lvex = recall_at_k(out_i, gt_idx, top_k)
    ms_lvex_1, _ = time_fn(lambda: lib.exact_search_batch_wrapper(q1, 1, dims, top_k, out_i1, out_d1), 1, warmup=5, repeats=20)
    lib.cleanup_engine()

    # LocVec IVF-PQ8 CUDA (zero-sync SoA)
    assert lib.init_ivfpq_memory(
        idx_data["pq_codes"], idx_data["codebooks"], idx_data["centroids"],
        idx_data["offsets"], idx_data["counts"], idx_data["id_map"], idx_data["db_ivf"],
        n, nlist, dims, dims // (dims // 4), 256
    ) == 0
    ms_lvpq_b, _ = time_fn(lambda: lib.vector_search_batch(qs, nq, dims, nprobe, top_k, out_i, out_d), nq, warmup=3, repeats=5)
    rec_lvpq = recall_at_k(out_i, gt_idx, top_k)
    ms_lvpq_1, _ = time_fn(lambda: lib.vector_search_batch(q1, 1, dims, nprobe, top_k, out_i1, out_d1), 1, warmup=5, repeats=20)
    lib.cleanup_engine()

    # LocVec IVF-SQ8 CUDA (__dp4a, zero-sync)
    assert lib.init_ivfsq8_memory(
        idx_data["db_ivf"], idx_data["centroids"],
        idx_data["offsets"], idx_data["counts"], idx_data["id_map"],
        n, nlist, dims
    ) == 0
    ms_sq8_b, _ = time_fn(lambda: lib.ivfsq8_search_batch_api(qs, nq, dims, nprobe, top_k, out_i, out_d), nq, warmup=3, repeats=5)
    rec_sq8 = recall_at_k(out_i, gt_idx, top_k)
    ms_sq8_1, _ = time_fn(lambda: lib.ivfsq8_search_batch_api(q1, 1, dims, nprobe, top_k, out_i1, out_d1), 1, warmup=5, repeats=20)
    lib.cleanup_engine()

    # LocVec IVF-RaBitQ CUDA (__popcll, zero-sync, no rerank & FP16 rerank)
    assert lib.init_ivfrabitq_memory(
        idx_data["rbq_codes"], idx_data["r_norms2"], idx_data["r_factors"],
        idx_data["rot_mat"], idx_data["centroids"], idx_data["rot_centroids"],
        idx_data["offsets"], idx_data["counts"], idx_data["id_map"], idx_data["db_ivf"],
        n, nlist, dims
    ) == 0
    ms_rbq0_b, _ = time_fn(lambda: lib.ivfrabitq_search_batch_api(qs, nq, dims, nprobe, top_k, 0, out_i, out_d), nq, warmup=3, repeats=5)
    rec_rbq0 = recall_at_k(out_i, gt_idx, top_k)
    ms_rbq0_1, _ = time_fn(lambda: lib.ivfrabitq_search_batch_api(q1, 1, dims, nprobe, top_k, 0, out_i1, out_d1), 1, warmup=5, repeats=20)

    ms_rbqr_b, _ = time_fn(lambda: lib.ivfrabitq_search_batch_api(qs, nq, dims, nprobe, top_k, rerank_k, out_i, out_d), nq, warmup=3, repeats=5)
    rec_rbqr = recall_at_k(out_i, gt_idx, top_k)
    ms_rbqr_1, _ = time_fn(lambda: lib.ivfrabitq_search_batch_api(q1, 1, dims, nprobe, top_k, rerank_k, out_i1, out_d1), 1, warmup=5, repeats=20)

    ms_rbq64_b, _ = time_fn(lambda: lib.ivfrabitq_search_batch_api(qs, nq, dims, nprobe, top_k, 64, out_i, out_d), nq, warmup=3, repeats=5)
    rec_rbq64 = recall_at_k(out_i, gt_idx, top_k)
    ms_rbq64_1, _ = time_fn(lambda: lib.ivfrabitq_search_batch_api(q1, 1, dims, nprobe, top_k, 64, out_i1, out_d1), 1, warmup=5, repeats=20)

    lib.cleanup_engine()

    rows = [
        ("FAISS CPU Exact", ms_flat_1, ms_flat_b, 1.0, n * dims * 4 / 1e6),
        ("FAISS CPU IVF-PQ8", ms_fpq_1, ms_fpq_b, rec_fpq, n * (dims // 4) / 1e6),
    ]
    if has_fs:
        rows.append(("FAISS CPU IVF-PQ4 FastScan", ms_fs_1, ms_fs_b, rec_fs, n * (dims // 8) / 1e6))
    rows += gpu_rows
    rows += [
        ("FAISS CPU HNSW (M=32)", ms_hnsw_1, ms_hnsw_b, rec_hnsw, n * (dims * 4 + 256) / 1e6),
        ("PyTorch CUDA Exact (FP16)", ms_pt_1, ms_pt_b, rec_pt, n * dims * 2 / 1e6),
        ("LocVec Exact CUDA (FP16)", ms_lvex_1, ms_lvex_b, rec_lvex, n * dims * 2 / 1e6),
        ("LocVec IVF-PQ8 (SoA+RR)", ms_lvpq_1, ms_lvpq_b, rec_lvpq, n * (dims // 4) / 1e6),
        ("LocVec IVF-SQ8 (dp4a)", ms_sq8_1, ms_sq8_b, rec_sq8, n * (dims + 8) / 1e6),
        ("LocVec IVF-RaBitQ (no RR)", ms_rbq0_1, ms_rbq0_b, rec_rbq0, n * ((dims + 63) // 64 * 8 + 8) / 1e6),
        (f"LocVec IVF-RaBitQ (+RR{rerank_k})", ms_rbqr_1, ms_rbqr_b, rec_rbqr, n * ((dims + 63) // 64 * 8 + 8) / 1e6),
        ("LocVec IVF-RaBitQ (+RR64)", ms_rbq64_1, ms_rbq64_b, rec_rbq64, n * ((dims + 63) // 64 * 8 + 8) / 1e6),
    ]
    print(f"\n{'Method':<28} {'1-Q (ms)':>10} {'Batch(ms/q)':>12} {'Batch QPS':>11} {'Recall@10':>10} {'Code MB':>9}")
    print("-" * 86)
    for name, m1, mb, rec, mem in rows:
        qps = 1000.0 / mb if mb > 0 else 0.0
        print(f"{name:<28} {m1:>10.4f} {mb:>12.4f} {qps:>11,.0f} {rec:>9.1%} {mem:>8.1f}M")


if __name__ == "__main__":
    n_gpus_top = faiss.get_num_gpus() if hasattr(faiss, "get_num_gpus") else 0
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__} | FAISS {faiss.__version__} (gpus={n_gpus_top})")
    # 1. Backward-compat check on test_db (2K random Gaussian, original MT19937 seed 42)
    dims = 384
    db2k = np.fromfile("test_db_offline_embeddings.bin", dtype=np.float32).reshape(-1, dims)
    np.random.seed(42)
    qs2k = np.random.randn(50, dims).astype(np.float32)
    assert lib.init_engine(dims, b"test_db") == 0
    oi = np.zeros((50, 10), dtype=np.int32)
    od = np.zeros((50, 10), dtype=np.float32)
    assert lib.vector_search_batch(np.ascontiguousarray(qs2k), 50, dims, 4, 10, oi, od) == 0
    fi = faiss.IndexFlatL2(dims); fi.add(db2k)
    _, gt = fi.search(qs2k, 10)
    print(f"\n[test_db 2K compat] LocVec IVF-PQ8 batch recall@10 = {recall_at_k(oi, gt, 10):.1%}")
    lib.cleanup_engine()

    # 2. 50K realistic clustered unit-norm 384D embeddings
    db50, qs50 = make_clustered_normalized(50_000, dims=384, n_topics=256, n_queries=256, seed=1)
    run_scale_benchmark("50K Realistic Normalized 384D", db50, qs50, nlist=256, nprobe=16, top_k=10, rerank_k=32)

    # 3. 100K realistic clustered unit-norm 384D embeddings
    db100, qs100 = make_clustered_normalized(100_000, dims=384, n_topics=512, n_queries=256, seed=2)
    run_scale_benchmark("100K Realistic Normalized 384D", db100, qs100, nlist=256, nprobe=16, top_k=10, rerank_k=32)

    # 4. 250K realistic clustered unit-norm 384D embeddings
    db250, qs250 = make_clustered_normalized(250_000, dims=384, n_topics=512, n_queries=256, seed=3)
    run_scale_benchmark("250K Realistic Normalized 384D", db250, qs250, nlist=512, nprobe=24, top_k=10, rerank_k=32)
