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

- **Self-contained:** Raw text chunks live in a single local **SQLite** file right beside the index — no Docker containers, no external vector DB server.
- **Built for local GPUs:** Custom CUDA kernels tailored for modern NVIDIA GPUs using hardware INT8 dot-product instructions (`__dp4a`), coalesced memory reads, and batched cuBLAS operations.
- **High accuracy with small memory:** Compresses vectors 4× into 8-bit unsigned integers (`uint8`) and achieves **up to 98.1% Recall@10** on real 1M-vector data **without** needing a separate full-precision reranking copy in VRAM.
- **Fast on real workloads:** On **real SIFT1M (1,000,000 × 128D vectors)** on a laptop **RTX 3050 (4 GB VRAM)**, LocVec's default **`IVF-SQ8`** engine beats **`FAISS GPU 1.9.0 IVF-SQ8`** (both on CUDA 12.6) on **Recall@10, batch throughput (1.04×–1.13×), and single-query latency (1.05×–1.63×)** across every tested setting.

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

### Real SIFT1M — Head-to-Head vs `FAISS GPU`

Evaluated on the standard **SIFT1M** dataset (`1,000,000` real 128D vectors, `1,000` real queries, `nlist = 1024`, `top_k = 10`) on an **NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)** — **both `LocVec` and `FAISS GPU 1.9.0` running on CUDA 12.6**.

- **Recall@10** — fraction of the true 10 closest neighbors found *(higher is better)*.
- **QPS** — queries per second in a batch of 1,000 *(higher is better)*.
- **1-Q (ms)** — single-query latency *(lower is better)*.

**Total VRAM Used:**
- `LocVec IVF-SQ8 (uint8)`: **137.8 MB index** / **176.5 MB total** (including batch scratch)
- `FAISS GPU 1.9.0 IVF-SQ8`: **130.2 MB index** (+ 256 MB temp pool)
- `FAISS GPU 1.9.0 IVF-PQ8 (M=32)`: **38.6 MB index** (+ 256 MB temp pool)

| `nprobe` | `LocVec IVF-SQ8` (R@10 · QPS · 1-Q) | `FAISS GPU 1.9.0 SQ8` (R@10 · QPS · 1-Q) | Speedup (QPS · 1-Q) | `FAISS GPU 1.9.0 PQ8` (R@10 · QPS · 1-Q) |
|---:|---:|---:|---:|---:|
| **4** | **68.0%** · **144,638** · **0.28 ms** | 67.6% · 136,775 · 0.34 ms | **1.06×** · **1.21×** | 56.9% · 294,221 · 0.39 ms |
| **8** | **82.2%** · **77,987** · **0.35 ms** | 81.4% · 69,036 · 0.57 ms | **1.13×** · **1.63×** | 64.5% · 177,866 · 0.31 ms |
| **16** | **91.4%** · **41,009** · **0.52 ms** | 91.2% · 36,461 · 0.62 ms | **1.12×** · **1.19×** | 69.1% · 105,252 · 0.30 ms |
| **32** | **96.4%** · **20,366** · **0.56 ms** | 96.1% · 18,710 · 0.70 ms | **1.09×** · **1.25×** | 70.8% · 55,922 · 0.35 ms |
| **64** | **98.1%** · **10,372** · **0.55 ms** | 98.0% · 9,983 · 0.58 ms | **1.04×** · **1.05×** | 71.4% · 28,428 · 0.41 ms |

#### Reading These Results Honestly
- **Apples-to-apples (`LocVec IVF-SQ8` vs `FAISS GPU 1.9.0 IVF-SQ8`):** LocVec wins **15 out of 15 metrics** — higher Recall@10 (`+0.1%` to `+0.8%`), faster batch QPS (**1.04×–1.13×**), and lower single-query latency (**1.05×–1.63×**) at every tested `nprobe`.
- **vs `FAISS GPU 1.9.0 IVF-PQ8 (M=32)`:** Because PQ8 reads 4× fewer bytes per vector, it is ~2.5× faster below ~71% recall. However, PQ8 hits an accuracy ceiling at **71.4%**, while `LocVec IVF-SQ8` scales cleanly up to **98.1% Recall@10**.
- **Environment note:** Tested on `faiss-gpu 1.9.0` (CUDA 12.6, the latest Windows `conda-forge` build compatible with driver `566.07` / CUDA `12.7`). Newer Linux `faiss-gpu` releases or GPU graph-based engines (such as NVIDIA cuVS/CAGRA) offer stronger performance at high recall on datacenter GPUs.

---

## Step-by-Step Setup & Build

### Prerequisites
- **NVIDIA GPU** (Turing, Ampere, Ada, or Hopper; tested on RTX 3050 Laptop `sm_86`)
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
import sys
sys.path.insert(0, "src")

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

### 1. Real SIFT1M Iso-Recall Benchmark
Downloads SIFT1M (~168 MB into gitignored `data/sift/`) and benchmarks `LocVec IVF-SQ8` against `FAISS GPU` (falling back automatically to `FAISS CPU` if `faiss-gpu` is not installed):

```bash
python benchmark_sift1m.py --download
```
After the first download:
```bash
python benchmark_sift1m.py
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
