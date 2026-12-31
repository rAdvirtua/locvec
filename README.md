# LocVec

**LocVec** is a lightweight, local, GPU-accelerated vector search and RAG (Retrieval-Augmented Generation) library written from scratch in CUDA and C with a simple Python + SQLite interface.

Drop in your documents, ask questions in plain English, and retrieve the most relevant passages directly on your own NVIDIA GPU — **no cloud, no vector database server, no API keys**.

---

## What Is Vector Search (in Plain English)?

Traditional search looks for **exact words**. If your notes say *"how to fix a leaking pipe"* and you search for *"my sink is dripping"*, keyword search can miss it.

Modern AI **embedding models** solve this by turning every sentence, paragraph, or image into a list of numbers (a **vector**) that captures its *meaning*. Similar meanings end up close together in space. Searching then becomes a geometry problem:

> Given a query vector, find the `k` closest vectors out of millions as fast as possible.

That's easy for 1,000 documents, slow for 1,000,000 documents on a CPU, and crucial for fast **RAG**, semantic note/code search, and local AI assistants.

---

## What Does FAISS Do — and Where Does LocVec Come In?

**FAISS** (built by Meta) is the industry-standard open-source library for fast vector similarity search. If you search millions or billions of vectors today, FAISS is the benchmark everyone measures against.

**LocVec** is designed for a focused, practical goal: **running fast, high-accuracy semantic search directly on a consumer or laptop NVIDIA GPU inside a single Python library.**

- **Easy install, zero CUDA setup:** Install with `pip install locvec` — prebuilt Linux and Windows wheels ship with CUDA kernels (`sm_75`/`sm_80`/`sm_86`/`sm_89` + PTX) and an automatic CPU fallback for macOS or systems without an NVIDIA GPU.
- **Self-contained:** Raw text chunks live in a single local **SQLite** file right beside the index — no Docker containers, no external vector DB server.
- **Built for local GPUs:** Custom CUDA kernels using hardware INT8 dot-product instructions (`__dp4a`), coalesced memory reads, and batched cuBLAS operations.
- **Fast and accurate at small memory:** Compresses vectors 4× into 8-bit unsigned integers (`uint8`) and reaches **~98% Recall@10** on real 1M-vector data **without** a separate full-precision reranking copy in VRAM.
- **Competitive with Meta's latest `FAISS GPU 1.14.1`:** On **real SIFT1M (1,000,000 × 128D)** on a Google Colab **Tesla T4** with identical shared IVF clusters, `LocVec 1.1.0` runs **+5% to +22% faster** than `FAISS GPU 1.14.1` at `Q=10,000` (within `0.1%–0.4%` Recall@10) and uses **less than half the VRAM** at normal batch sizes (`197.1 MB` vs `415.2 MB`). On a laptop **RTX 3050 (4 GB VRAM)**, the latest `main` build runs **2.0×–2.4× faster** than `FAISS GPU 1.7.4` on shared clusters (`18,015 QPS` at `98.1%` Recall@10, `177.6 GB/s` effective payload throughput).

---

## How It Works (Simple Version)

Searching 1,000,000 vectors directly is like reading every single page of a 1,000-chapter book just to answer one question. LocVec uses **three simple ideas** to skip almost all the work:

1. **Group similar items into chapters (`IVF` — Inverted File)**  
   At index time, LocVec clusters your vectors into `nlist` groups. When a query comes in, it only checks the closest `nprobe` chapters (for example, `16` out of `1,024` — skipping **98.4%** of the database).

2. **Shrink each number to 1 byte (`SQ8` — 8-bit Scalar Quantization)**  
   Instead of storing every coordinate as a 4-byte decimal (`float32`), LocVec maps each vector cleanly into 1-byte integers (`0–255`). This cuts memory by ~4× so **millions of vectors fit comfortably on a laptop GPU** while preserving ~98% accuracy.

3. **Do 4 multiplies per GPU clock tick (`__dp4a`)**  
   NVIDIA GPUs include a dedicated hardware instruction (`__dp4a`) that multiplies and adds **four pairs of 8-bit integers in a single instruction**. Because 32 threads in a warp read adjacent bytes together, the GPU streams through clusters near memory-bandwidth speed.

---

## Under the Hood (Technical Details)

```text
Query text
   │
   ▼  SentenceTransformer (default: all-MiniLM-L6-v2, 384D)
Query vector (float32)
   │
   ├── 1. Affine uint8 quantization [0..255] on GPU
   ├── 2. Top-`nprobe` IVF centroid selection (cuBLAS GEMM for batches)
   ├── 3. Warp-cooperative coalesced scan with native unsigned `__dp4a`
   │      and packed `float4` metadata (norm2, scale, min, sum_u)
   └── 4. Zero-spill compile-time `RegTopK<4>` merge + global ID mapping
   │
   ▼  Top-k IDs + local SQLite chunk lookup
Retrieved context chunks
```

### Core Kernel Design
- **Zero register spilling:** Every CUDA kernel compiles with `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads` on `sm_86` (verified via `ptxas -v`), using compile-time unrolled `RegTopK<4>` structures instead of dynamic per-thread arrays.
- **No inner-loop synchronization:** Vector scan loops run independently without `__syncthreads()` or `atomicAdd` contention; candidates are merged once at the end of each cluster.
- **Coalesced memory access:** `IVF-SQ8` and FP16 reranking assign **1 warp (32 threads) per vector** so lanes issue contiguous 128-byte cache-line loads. `IVF-PQ8` stores codes in cluster-local Structure-of-Arrays (`[M, count]`) layout.
- **Packed `float4` metadata:** Each `IVF-SQ8` vector stores `(norm2, scale, min, sum_u)` in a single 16-byte load for exact affine distance reconstruction with full 8-bit `[0..255]` dynamic range.
- **Low-overhead batching:** Persistent CUDA streams, pinned host staging buffers, and cuBLAS batched centroid GEMMs amortize PCIe and launch costs across multi-query batches.

### Included GPU Backends
| Mode | Source File | Algorithm | Best For |
|---|---|---|---|
| **`ivfsq8`** *(default)* | `src/cuda/ivf_fast_backends.cu` | IVF + affine `uint8` `__dp4a` | Best all-around: 90–98% recall, zero rerank memory, no codebook training |
| **`exact`** | `src/cuda/ivf_cuda_backend.cu` | Brute-force FP16 Tensor Core GEMM (`cublasGemmEx`) | ≤100K vectors needing exact **100%** recall in batched mode |
| **`ivfpq`** | `src/cuda/ivfpq_backend.cu` | Cluster-local SoA IVF-PQ8 + FP16 smem LUT + FP16 rerank | Ultra-compact PQ8 codes with exact FP16 reranking |
| *`ivfrabitq` (C API)* | `src/cuda/ivf_fast_backends.cu` | Rotated 1-bit residual codes + 4-bit query `__popcll` + optional FP16 rerank | Experimental ultra-compact binary codes (`56 B/vec` at 384D) |

---

## Benchmarks

### 1. Real SIFT1M — Shared-Cluster Head-to-Head vs `FAISS GPU 1.14.1` (Colab Tesla T4)

Evaluated on the standard **SIFT1M** dataset (`1,000,000` real 128D vectors, `nlist = 1024`, `top_k = 10`) on a **Google Colab Tesla T4 (15 GB VRAM)** comparing **`locvec 1.1.0`** (from PyPI) against **`FAISS GPU 1.14.1`** (`faiss-gpu-cu12`).

To ensure a strictly apples-to-apples test, **both engines search the exact same 1,024 IVF centroids and inverted lists** (scanning an average of `68,449` vectors/query at `nprobe=64`, verified `0` duplicate IDs and `0` out-of-bounds IDs). Throughput is reported from **median (`p50`)** latency across 20 runs after 5 warmups.

**Measured GPU Memory (`torch.cuda.mem_get_info` delta):**
- `LocVec IVF-SQ8 (uint8)`: **197.1 MB total** (index + `max_batch=512` scratch) *(see caveat below for `Q=10,000`)*
- `FAISS GPU 1.14.1 IVF-SQ8`: **415.2 MB total** (~159.2 MB index + 256 MB temp pool)

| Batch (`Q`) | `nprobe` | `LocVec 1.1.0 SQ8` (`p50` QPS · R@10) | `FAISS 1.14.1` `encRes=True` (`p50` QPS · R@10) | `FAISS 1.14.1` `encRes=False` (`p50` QPS · R@10) | Speedup vs FAISS (`encRes=T` · `F`) |
|---:|---:|---:|---:|---:|---:|
| **1,000** | 4 | **166,795** · 68.02% | 140,503 · 68.12% | 119,131 · 68.08% | **+18.7%** · **+40.0%** |
| **1,000** | 16 | **44,417** · 91.42% | 41,550 · 91.57% | 44,416 · 91.61% | **+6.9%** · Tie |
| **1,000** | 64 | **12,013** · 98.08% | 10,670 · 98.14% | 11,236 · 98.33% | **+12.6%** · **+6.9%** |
| **10,000** | 4 | **169,164** · 68.52% | 150,579 · 68.61% | 161,455 · 68.64% | **+12.3%** · **+4.8%** |
| **10,000** | 16 | **44,843** · 91.66% | 39,463 · 91.83% | 41,287 · 91.94% | **+13.6%** · **+8.6%** |
| **10,000** | 64 | **11,496** · 97.99% | 9,506 · 98.19% | 9,451 · 98.38% | **+20.9%** · **+21.6%** |

*(Max relative L2 distance error vs exact FP32 on 10 sample queries × top-10 at `nprobe=64`: `1.856%`.)*

#### Reading These Results Honestly
- **Same-cluster batch speed:** When forced onto identical IVF lists, `LocVec 1.1.0` beats `FAISS GPU 1.14.1` by **+4.8% to +21.6%** across every tested `Q=10,000` setting (with tight `p50` ≈ `p95`), and **+6.9% to +40.0%** at `Q=1,000` (tied on `p50` at `nprobe=16, encRes=False`; faster on `min` at `20.05 ms` vs `21.69 ms`).
- **Same-cluster recall:** FAISS's per-dimension `QT_8bit` quantizer is slightly sharper on identical clusters (**+0.06% to +0.39% Recall@10** vs LocVec's per-vector `uint8`).
- **Single-query (`1-Q`) & `PQ8` note (T4, separate clusterings):** In a separate `Q=1,000` sweep where FAISS trained its own clusters, `FAISS 1.14.1 SQ8` had lower single-query latency (`0.21–0.36 ms` vs LocVec's `0.26–0.64 ms`). `FAISS GPU PQ8 (M=32)` is faster below `~65%` recall and uses smaller codes (`38.6 MB`), but plateaus at `71.4%` Recall@10 — above `~68%` recall, `LocVec IVF-SQ8` is both faster and substantially more accurate.
- **Large-batch VRAM caveat:** The PyPI `1.1.0` release above reserved worst-case `128 × 64` candidate scratch buffers (~`713 MB` extra at `Q=10,000`). This is **fixed on `main`** via demand-sized scratch buffers (real VRAM delta dropped to **165.7 MB** at init and **272.6 MB** after `Q=10,000, nprobe=64, top_k=10` on RTX 3050).
- **Scope note:** Benchmarked on `SIFT1M` (`128D`). GPU graph-based indexes (such as NVIDIA cuVS/CAGRA) remain faster than IVF-SQ8 at high recall on datacenter GPUs.

---

### 2. Laptop GPU Check — `LocVec` (`main` build) vs `FAISS GPU 1.7.4` (RTX 3050 4 GB)

Evaluated on an **NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)** using **identical shared IVF clusters** (`N=1,000,000`, `D=128`, `Q=1,000`, `nlist=1024`, `top_k=10`, median `p50` timing):

- **`LocVec IVF-SQ8 (uint8)`:** **148.2 MB** estimated (`165.7 MB` real `cudaMemGetInfo` delta at init; **`272.6 MB`** after `Q=10,000, nprobe=64, top_k=10`)
- **`FAISS GPU 1.7.4 SQ8 (res)`:** **130.2 MB** index (+ 256 MB temp pool)

| `nprobe` | `LocVec IVF-SQ8` (R@10 · QPS · 1-Q) | `FAISS GPU 1.7.4 SQ8` (R@10 · QPS · 1-Q) | Speedup (QPS · 1-Q) | `FAISS GPU 1.7.4 PQ8` (R@10 · QPS · 1-Q) |
|---:|---:|---:|---:|---:|
| **4** | 68.0% · **225,693** · **0.26 ms** | 68.1% · 95,234 · 0.47 ms | **2.37×** · **1.81×** | 56.9% · 304,692 · 0.43 ms |
| **8** | 82.2% · **130,438** · **0.31 ms** | 82.3% · 61,051 · 0.51 ms | **2.14×** · **1.65×** | 64.5% · 176,460 · 0.53 ms |
| **16** | 91.4% · **68,063** · **0.30 ms** | 91.6% · 32,791 · 0.69 ms | **2.08×** · **2.30×** | 69.1% · 102,548 · 0.36 ms |
| **32** | 96.4% · **34,094** · **0.36 ms** | 96.5% · 17,026 · 0.54 ms | **2.00×** · **1.50×** | 70.8% · 55,327 · 0.39 ms |
| **64** | 98.1% · **18,015** · **0.35 ms** | 98.1% · 8,528 · 0.83 ms | **2.11×** · **2.37×** | 71.4% · 26,441 · 0.42 ms |

*(On `Q=10,000` on the same RTX 3050: `249,682` QPS @ `nprobe=4`, `69,991` QPS @ `nprobe=16`, `18,411` QPS @ `nprobe=64` — `177.6 GB/s` effective payload throughput on a `192 GB/s` card. Note: `FAISS 1.7.4` is older than Linux `FAISS 1.14.1`; re-running on Colab T4 after publishing the next wheel will measure these kernel gains against `1.14.1`.)*

---

## Installation

### Option 1: `pip install` (Recommended — No `nvcc` Required)
```bash
pip install locvec
```
Prebuilt wheels include:
- **Linux (`x86_64`) & Windows (`x64`):** CUDA kernels (`sm_75`, `sm_80`, `sm_86`, `sm_89` + PTX fallback) **plus** automatic CPU fallback if no NVIDIA GPU/driver is present.
- **macOS (`arm64` / `x86_64`):** Automatic CPU fallback.

### Option 2: Build from Source

#### Prerequisites
- **NVIDIA GPU** (Turing, Ampere, Ada, or Hopper; tested on Tesla T4 `sm_75` and RTX 3050 Laptop `sm_86`)
- **CUDA Toolkit** (tested with CUDA 12.6)
- **C/C++ Compiler:**
  - Windows: Visual Studio 2022 Community (with the C++ Desktop workload)
  - Linux: `gcc` / `g++`
- **Python 3.9+**

### 1. Clone the Repository
```bash
git clone https://github.com/rAdvirtua/locvec.git
cd locvec
```

### 2. Install Python Dependencies
```bash
pip install numpy torch sentence-transformers
```

*(Optional — install `faiss-gpu` to run the head-to-head GPU benchmarks on Windows without WSL:)*
```bash
# Conda env with CUDA 12.6+ (Python 3.10+):
conda install -c conda-forge faiss-gpu

# Conda env pinned to cudatoolkit=11.2 (e.g. Python 3.9):
conda install -c conda-forge faiss-gpu=1.7.4 faiss=1.7.4=*cuda112* --no-update-deps
```

### 3. Build the CUDA Core (`liblocalvec.dll` / `liblocalvec.so`)

**Windows (direct `nvcc` build with `ptxas` register/spill output):**
```cmd
compile_debug.bat
```
*(If your GPU isn't Ampere `sm_86`, update `-arch=sm_86` in `compile_debug.bat` — e.g. `sm_75` for RTX 20xx, `sm_89` for RTX 40xx.)*

**Cross-platform via `pip` (portable `sm_75 / sm_80 / sm_86` + PTX fallback):**
```bash
pip install -e . --no-build-isolation
```
*(To target a single architecture: `LOCVEC_CUDA_ARCH=sm_89 pip install -e . --no-build-isolation`.)*

**Via CMake:**
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

---

## Quick Start (30-Second Test)

```python
from locvec import LocalVec

texts = [
    "Using __dp4a performs four 8-bit integer multiply-accumulate operations per cycle.",
    "Shared memory on NVIDIA Ampere GPUs enables fast thread-block communication.",
    "Sourdough bread relies on wild yeast and lactobacilli fermenting flour and water.",
    "The James Webb Space Telescope observes infrared light from early galaxies.",
    "TLS 1.3 encrypts HTTPS traffic with a single round-trip handshake.",
    "A minor pentatonic scale uses five notes per octave for blues and rock solos.",
    "SQLite stores document chunks locally in a single file with zero setup.",
    "Inverted file indexes partition vectors into clusters so queries scan only nprobe lists.",
    "Scalar quantization compresses 32-bit floats into 8-bit integers accurately.",
    "Scalar quantization runs fast on GPUs without lookup tables.",
] * 4  # 40 sample chunks

# Defaults to mode="auto" -> IVF-SQ8 (affine uint8 __dp4a)
db = LocalVec(db_name="quickstart", storage_dir="./tmp_demo")
db.build_full_index(texts)

# 1. Single query
best_id, context = db.search("How do GPUs multiply 8-bit integers fast?", top_k=3, nprobe=4)
print("Best ID:", best_id)
print(context)

# 2. Batched queries (one GPU pass)
queries = [
    "baking bread with wild yeast",
    "infrared telescope observing galaxies",
    "fast encrypted HTTPS handshake",
]
results = db.search_batch(queries, top_k=3, nprobe=4)
for q, hits in zip(queries, results):
    top_id, dist, chunk = hits[0]
    print(f"Q: {q!r} -> id={top_id} (dist={dist:.4f}) | {chunk}")

# 3. Reload later without rebuilding
db_reloaded = LocalVec(db_name="quickstart", storage_dir="./tmp_demo")
print("Reloaded mode:", db_reloaded.active_mode)
```

### Choosing an Embedding Model
LocVec works with any `sentence-transformers` model whose dimension is a multiple of 4 and `<= 1024`:

| Model | Dims | Notes |
|---|---:|---|
| `all-MiniLM-L6-v2` *(default)* | 384 | Fastest encoding & smallest VRAM |
| `BAAI/bge-small-en-v1.5` | 384 | Higher retrieval quality at the same memory footprint |
| `BAAI/bge-base-en-v1.5` | 768 | Strong balance for local RAG pipelines |
| `BAAI/bge-large-en-v1.5` | 1024 | Highest quality within default `FAST_MAX_DIMS=1024` |

On a 4 GB laptop GPU, call `db.offload_encoder()` after `build_full_index(...)` to free the embedding model's VRAM for larger vector indexes.

---

## Reproducing the Benchmarks

### 1. Real SIFT1M Shared-Cluster Benchmark
Downloads SIFT1M (~168 MB into gitignored `data/sift/`) and benchmarks `LocVec IVF-SQ8` against `FAISS GPU` on the **exact same IVF centroids and inverted lists** (falling back automatically to `FAISS CPU` if `faiss-gpu` is not installed). Works with both `pip install locvec` and source builds:

```bash
python benchmark_sift1m.py --download
```
After the first download (or test larger batches / `encodeResidual=False`):
```bash
python benchmark_sift1m.py --queries 10000
python benchmark_sift1m.py --queries 10000 --no-encode-residual
```

### 2. Multi-Scale Synthetic Suite (50K / 100K / 250K, 384D)
Compares `Exact FP16`, `IVF-PQ8`, `IVF-SQ8`, and `IVF-RaBitQ` without downloading external data:
```bash
# On Windows, if both PyTorch and FAISS load OpenMP DLLs:
set KMP_DUPLICATE_LIB_OK=TRUE
python benchmark_suite.py
```

---

## Project Structure

```text
locvec/
├── src/
│   ├── cuda/
│   │   ├── ivf_fast_backends.cu   # IVF-SQ8 (affine uint8 __dp4a) & IVF-RaBitQ (__popcll)
│   │   ├── ivfpq_backend.cu       # SoA IVF-PQ8 + FP16 smem LUT & FP16 rerank
│   │   ├── ivf_cuda_backend.cu    # Exact CUDA + batched FP16 Tensor Core GEMM
│   │   ├── train_index.cu         # GPU k-means training & IVF builder
│   │   └── kmeans_trainer.cu      # K-means helper kernel
│   ├── bridge/
│   │   ├── ivf_wrapper.c          # Exported C API (DLL / SO)
│   │   └── ivf_allocator.c        # CPU fallback IVF builder
│   └── locvec/
│       ├── __init__.py
│       └── localvec.py            # Python LocalVec class + SQLite store
├── benchmark_sift1m.py            # Real SIFT1M iso-recall benchmark (--download)
├── benchmark_suite.py             # Multi-scale 384D backend comparison
├── compile_debug.bat              # Windows nvcc build with -Xptxas=-v
├── CMakeLists.txt
├── setup.py
└── pyproject.toml
```

---

## Current Limitations
- **Static index:** Incremental `add()` / `delete()` is not yet supported — call `build_full_index(...)` when documents change.
- **Parameter bounds:** `dims` must be a multiple of 4 and `<= 1024`; `nprobe <= 128`; `top_k <= 64`.
- **Cold-start loading:** `IVF-SQ8` reads `*_ivf_database.bin` (FP32) once on load, quantizes to `uint8` on GPU, and immediately frees the FP32 copy.
- **Single-GPU only:** No multi-GPU sharding or metadata filtering yet.

---

## License
See [LICENSE](LICENSE).
