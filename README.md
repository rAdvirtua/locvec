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
- **Statistically proven faster & more accurate than `FAISS GPU 1.14.1`:** Across **150 configurations** (3 clustering seeds × 25 paired alternating trials × `128D`/`384D`/`768D`, `Q ∈ {1, 64, 1000, 10000}`, identical shared IVF clusters on a Google Colab **Tesla T4**), **`locvec 1.1.2`** wins **150/150 on speed** (**`p < 0.001`**, Wilcoxon signed-rank; **149/150** paired t-test, median **`2.10×`**, up to **`4.44×`**), uses **`2.5×–3.6×` less real VRAM**, and on **real SIFT1M** also beats `FAISS GPU 1.14.1` on **Recall@10 (`+0.06%` to `+0.48%`, up to `98.74%`)**.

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
- **Coalesced memory access:** For any dimension divisible by 16 (`128D`, `384D`, `768D`, `1024D`, ...), `IVF-SQ8` splits each 32-thread warp into **4 sub-warps of 8 lanes** issuing 128-byte coalesced `uint4` loads (4 vectors in flight per warp, 3 shuffle steps instead of 5). `IVF-PQ8` stores codes in cluster-local Structure-of-Arrays (`[M, count]`) layout.
- **2-barrier merge & fused `1Q` launch:** Parallel warp-winner reductions cut `__syncthreads()` barriers by 33% (`3k` → `2k`), and single-query mode fuses query quantization directly into centroid search.
- **Packed `float4` metadata:** Each `IVF-SQ8` vector stores `(||x̂||², scale, min, sum_u)` in a single 16-byte load so the inner loop runs pure integer `__dp4a` and reconstructs exact squared quantized distance `||q̂ - x̂||²` once per vector (`0.137%` mean / `0.490%` max rel L2 error on SIFT1M).
- **Low-overhead batching & dynamic scratchpad:** Persistent CUDA streams, pinned host staging buffers, demand-sized scratch buffers, and cuBLAS batched centroid GEMMs keep VRAM small even at `Q=10,000`.

### Included GPU Backends
| Mode | Source File | Algorithm | Best For |
|---|---|---|---|
| **`ivfsq8`** *(default)* | `src/cuda/ivf_fast_backends.cu` | IVF + affine `uint8` `__dp4a` | Best all-around: 90–98% recall, zero rerank memory, no codebook training |
| **`exact`** | `src/cuda/ivf_cuda_backend.cu` | Brute-force FP16 Tensor Core GEMM (`cublasGemmEx`) | ≤100K vectors needing exact **100%** recall in batched mode |
| **`ivfpq`** | `src/cuda/ivfpq_backend.cu` | Cluster-local SoA IVF-PQ8 + FP16 smem LUT + FP16 rerank | Ultra-compact PQ8 codes with exact FP16 reranking |
| *`ivfrabitq` (C API)* | `src/cuda/ivf_fast_backends.cu` | Rotated 1-bit residual codes + 4-bit query `__popcll` + optional FP16 rerank | Experimental ultra-compact binary codes (`56 B/vec` at 384D) |

---

## Benchmarks

### 1. Multi-Seed Statistical Suite — `locvec 1.1.2` vs `FAISS GPU 1.14.1` (Colab Tesla T4)

Evaluated via `benchmark_stats.py` on a **Google Colab Tesla T4 (15 GB VRAM)** comparing **`locvec 1.1.2`** (from PyPI) against **`FAISS GPU 1.14.1`** (`faiss-gpu-cu12`, default `encodeResidual=True`).

- **Protocol:** **3 random clustering seeds × 25 paired alternating trials** per config (`150` configs total across `Q ∈ {1, 64, 1000, 10000}`, `nprobe ∈ {4, 8, 16, 32, 64}`), **exact same IVF centroids and inverted lists**, `0` duplicate / out-of-bounds IDs verified across every run.
- **Overall Result:** **`150 / 150`** faster for LocVec (**`150 / 150`** Wilcoxon `p < 0.001`; **`149 / 150`** paired t-test `p < 0.001`), speedup **min / median / max = `1.10×` / `2.10×` / `4.44×`**.

#### Real `SIFT1M` (`1,000,000 × 128D`, `nlist=1024`, 3-seed mean)
- **Measured VRAM (`torch.cuda.mem_get_info` delta):** LocVec **`158.0 MB`** init / **`258.0 MB`** after `Q=10,000` vs FAISS **`398.0 MB`** (incl. `256 MB` temp pool).
- **L2 distance error (`mean / p95 / max`):** **`0.137% / 0.361% / 0.490%`**.

| Batch (`Q`) | `nprobe` | `LocVec 1.1.2` (R@10 · `p50` QPS) | `FAISS 1.14.1` (R@10 · `p50` QPS) | Speedup | Recall Δ |
|---:|---:|---:|---:|---:|---:|
| **1,000** | 4 | **68.16%** · **300,095** | 68.10% · 158,489 | **1.90×** | **+0.06%** |
| **1,000** | 8 | **82.48%** · **162,948** | 82.25% · 82,030 | **1.99×** | **+0.23%** |
| **1,000** | 16 | **92.09%** · **85,568** | 91.76% · 42,500 | **2.02×** | **+0.33%** |
| **1,000** | 32 | **97.04%** · **44,095** | 96.60% · 21,798 | **2.03×** | **+0.44%** |
| **1,000** | 64 | **98.74%** · **22,656** | 98.26% · 11,030 | **2.06×** | **+0.48%** |
| **10,000** | 4 | **69.01%** · **309,969** | 68.92% · 154,168 | **2.02×** | **+0.09%** |
| **10,000** | 8 | **82.87%** · **164,441** | 82.69% · 78,914 | **2.09×** | **+0.17%** |
| **10,000** | 16 | **92.22%** · **84,532** | 91.94% · 40,311 | **2.10×** | **+0.28%** |
| **10,000** | 32 | **96.99%** · **43,490** | 96.61% · 20,801 | **2.09×** | **+0.38%** |
| **10,000** | 64 | **98.64%** · **22,077** | 98.21% · 10,604 | **2.08×** | **+0.44%** |

**Exact Iso-Recall Throughput (`SIFT1M`, `Q=1,000`, seed=42):**
| Target Recall@10 | `LocVec 1.1.2` QPS | `FAISS 1.14.1` QPS | Speedup |
|---:|---:|---:|---:|
| **70%** | **287,840** | 160,218 | **1.80×** |
| **80%** | **194,480** | 103,764 | **1.87×** |
| **90%** | **105,960** | 53,904 | **1.97×** |
| **95%** | **62,727** | 30,742 | **2.04×** |
| **97%** | **45,314** | 20,264 | **2.24×** |

#### Higher-Dimensional Unit-Normalized Embeddings (`384D` & `768D`, 3-seed mean, `Q=1,000`)
| Dataset | Real VRAM (LocVec vs FAISS) | L2 Error (`mean / max`) | `QPS` Speedup (`nprobe=4..64`) | Recall@10 |
|---|---:|---:|---:|---:|
| **200K × `384D`** | **86.0 / 98.0 MB** vs 342.0 MB | `0.092% / 0.351%` | **2.11× – 2.42×** (`p < 1e-38`) | 98.04% vs 98.29% |
| **100K × `768D`** | **84.0 / 96.0 MB** vs 346.0 MB | `0.065% / 0.209%` | **2.49× – 4.21×** (`p < 1e-42`) | 98.13% vs 98.33% |

*(Single-query `Q=1` latencies on T4: **`0.26–0.47 ms`** on SIFT1M (`1.10×–1.24×` faster), **`0.25–0.39 ms`** on `384D` (`1.23×–1.39×`), **`0.31–0.44 ms`** on `768D` (`1.96×–2.38×`). Raw 150-row CSV produced by `python benchmark_stats.py --download --datasets sift1m,emb384,emb768 --seeds 3 --repeats 25`.)*

#### Reading These Results Honestly
- **Real SIFT1M:** `LocVec 1.1.2` wins on **both speed (`1.90×–2.10×`) AND recall (`+0.06%` to `+0.48%`)** across every batch row, and wins **`1.80×–2.24×`** at every exact iso-recall target (`70%–97%`).
- **Higher-D synthetic embeddings (`384D` / `768D`):** `LocVec` is **`2.1×–4.2×` faster** with **`3.5×–3.6×` less VRAM**, and recall sits **`0.20%–0.26%` below** FAISS (`98.04%–98.13%` vs `98.29%–98.33%`) because identically distributed Gaussian coordinates slightly favor FAISS's unquantized query.
- **vs `FAISS GPU IVF-PQ8 (M=32)`:** PQ8 has smaller codes (`38.6 MB`) and leads at low recall (`≤65%`), but plateaus at `~72%` Recall@10; above `~70%` recall, `LocVec IVF-SQ8` is both faster and far more accurate.
- **Scope note:** GPU graph-based indexes (such as NVIDIA cuVS/CAGRA) remain a separate algorithmic class with higher speed at high recall on datacenter GPUs.

---

### 2. Laptop GPU Check — `LocVec 1.1.1` vs `FAISS GPU 1.7.4` (RTX 3050 4 GB)

Evaluated on an **NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)** using **identical shared IVF clusters** (`N=1,000,000`, `D=128`, `Q=1,000`, `nlist=1024`, `top_k=10`, median `p50` timing):

- **`LocVec 1.1.1 IVF-SQ8 (uint8)`:** **148.2 MB** estimated (`165.7 MB` real `cudaMemGetInfo` delta at init; **`272.6 MB`** after `Q=10,000, nprobe=64, top_k=10`)
- **`FAISS GPU 1.7.4 SQ8 (res)`:** **130.2 MB** est. index (+ 256 MB temp pool)

| `nprobe` | `LocVec 1.1.1 SQ8` (R@10 · QPS · 1-Q) | `FAISS GPU 1.7.4 SQ8` (R@10 · QPS · 1-Q) | Speedup (QPS · 1-Q) | `FAISS GPU 1.7.4 PQ8` (R@10 · QPS · 1-Q) |
|---:|---:|---:|---:|---:|
| **4** | 68.0% · **196,194** · **0.18 ms** | 68.1% · 97,616 · 0.65 ms | **2.01×** · **3.61×** | 56.9% · 300,942 · 0.40 ms |
| **8** | 82.2% · **128,381** · **0.29 ms** | 82.3% · 62,471 · 0.79 ms | **2.06×** · **2.72×** | 64.5% · 174,563 · 0.46 ms |
| **16** | 91.4% · **67,746** · **0.37 ms** | 91.6% · 33,176 · 0.79 ms | **2.04×** · **2.14×** | 69.1% · 94,808 · 0.45 ms |
| **32** | 96.4% · **35,009** · **0.39 ms** | 96.5% · 17,265 · 0.60 ms | **2.03×** · **1.54×** | 70.8% · 55,024 · 0.68 ms |
| **64** | 98.1% · **17,847** · **0.42 ms** | 98.1% · 8,779 · 0.61 ms | **2.03×** · **1.45×** | 71.4% · 27,942 · 0.52 ms |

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
