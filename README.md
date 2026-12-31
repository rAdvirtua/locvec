# LocVec

**LocVec** is a CUDA-accelerated local vector search and RAG retrieval library written from scratch in CUDA/C with a lightweight Python + SQLite API.

On **real SIFT1M (1,000,000 × 128D vectors)** running on a laptop **NVIDIA RTX 3050 (4 GB VRAM)**, LocVec's default **`IVF-SQ8` (affine `uint8` + native unsigned `__dp4a`)** engine beats **`FAISS GPU 1.7.4 IVF-SQ8`** by **1.17×–1.21× on batch throughput** and achieves **higher Recall@10** at every tested `nprobe` — with zero hidden reranking memory and zero server/cloud dependency.

---

## Real SIFT1M Benchmark (RTX 3050 Laptop 4 GB)

`N = 1,000,000` vectors · `D = 128` · `Q = 1,000` queries · `nlist = 1024` · `top_k = 10` · CUDA 12.6 (`LocVec`) vs `faiss-gpu 1.7.4` (`conda-forge`, CUDA 11.2)

**Memory Footprint:**
- `LocVec IVF-SQ8 (uint8)`: **137.8 MB index** / **176.5 MB total** (including batch scratch)
- `FAISS GPU IVF-SQ8`: **130.2 MB index** (+ 256 MB temp pool)
- `FAISS GPU IVF-PQ8 (M=32)`: **38.6 MB index** (+ 256 MB temp pool)

| `nprobe` | `LocVec IVF-SQ8` (R@10 · QPS · 1-Q) | `FAISS GPU IVF-SQ8` (R@10 · QPS · 1-Q) | Speedup vs FAISS SQ8 | `FAISS GPU IVF-PQ8` (R@10 · QPS · 1-Q) |
|---:|---:|---:|---:|---:|
| **4** | **68.0%** · **146,098** · **0.28 ms** | 67.6% · 121,561 · 0.40 ms | **1.20×** | 56.9% · 293,505 · 0.41 ms |
| **8** | **82.2%** · **76,859** · **0.39 ms** | 81.4% · 65,316 · 0.61 ms | **1.18×** | 64.5% · 170,993 · 0.39 ms |
| **16** | **91.4%** · **39,728** · **0.53 ms** | 91.2% · 34,045 · 0.58 ms | **1.17×** | 69.1% · 101,480 · 0.38 ms |
| **32** | **96.4%** · **20,557** · 0.53 ms | 96.1% · 17,050 · **0.52 ms** | **1.21×** | 70.8% · 55,950 · 0.43 ms |
| **64** | **98.1%** · **10,467** · **0.57 ms** | 98.0% · 8,756 · 0.72 ms | **1.20×** | 71.4% · 28,365 · 0.42 ms |

### Honest Takeaways
- **vs `FAISS GPU IVF-SQ8` (apples-to-apples):** LocVec wins on **both** recall (`+0.1%` to `+0.8%`) and batch QPS (`1.17×–1.21×`) at every `nprobe`, and beats 1-query latency at `nprobe=4, 8, 16, 64`.
- **vs `FAISS GPU IVF-PQ8 (M=32)`:** PQ8 reads 4× fewer bytes/vector, so below ~71% recall it is ~2.5× faster. Above **71.4% recall**, PQ8 hits a hard accuracy ceiling, while `LocVec IVF-SQ8` scales cleanly up to **98.1% recall@10**.
- **Caveat:** Local Windows `conda-forge` `faiss-gpu` is `1.7.4` (CUDA 11.2, due to `cudatoolkit=11.2` environments); newer Linux `faiss-gpu` releases or graph-based GPU indexes (NVIDIA cuVS/CAGRA) will be faster at high recall.

---

## How It Works (From Scratch)

LocVec stores raw text chunks in a local **SQLite** file and runs vector search entirely on your GPU with **zero register spills** (`0 bytes stack frame, 0 spills` verified via `ptxas -v` on `sm_86`):

```text
Query text
   │
   ▼  SentenceTransformer (default: all-MiniLM-L6-v2, 384D)
Query vector (float32)
   │
   ├── 1. Quantize to affine uint8 [0..255] on GPU
   ├── 2. Find closest `nprobe` IVF centroids (cuBLAS GEMM for batches)
   ├── 3. Warp-cooperative coalesced scan using native unsigned `__dp4a`
   │      (4× uint8 multiply-accumulate per clock cycle, packed float4 metadata)
   └── 4. Zero-sync compile-time `RegTopK<4>` merge + global ID map
   │
   ▼  Top-k IDs + exact SQLite chunk lookup
Retrieved context chunks
```

### Included GPU Backends
| Mode | File | Algorithm | Best For |
|---|---|---|---|
| **`ivfsq8`** *(default)* | `src/cuda/ivf_fast_backends.cu` | IVF + affine `uint8` `__dp4a` | Best all-around: 90–98% recall, zero rerank memory, zero codebook training |
| **`exact`** | `src/cuda/ivf_cuda_backend.cu` | Brute-force FP16 Tensor Core GEMM (`cublasGemmEx`) | ≤100K vectors when you want exact **100%** recall in batched mode |
| **`ivfpq`** | `src/cuda/ivfpq_backend.cu` | Cluster-local SoA IVF-PQ8 + single-pass FP16 smem LUT + FP16 rerank | Legacy PQ8 index compatibility (50–85× faster than the original LocVec kernel) |
| *`ivfrabitq` (C API)* | `src/cuda/ivf_fast_backends.cu` | Rotated 1-bit residual codes + 4-bit query `__popcll` + optional FP16 rerank | Research/benchmarking ultra-compact codes (`56 B/vec` at 384D) |

### Key Optimizations Over the Original Implementation
1. **Eliminated DRAM register spilling:** Replaced runtime-indexed `float[64]` arrays (previously **1,280–2,944 bytes stack frame/thread**) with compile-time unrolled `RegTopK<4>`.
2. **Removed inner-loop synchronization:** Dropped per-tile `__syncthreads()` and `atomicAdd` compaction from vector scan loops.
3. **Coalesced memory layouts:** Switched `IVF-SQ8` and FP16 rerank to **1 warp per vector** (contiguous 128B cache-line loads) and transposed `IVF-PQ8` codes to cluster-local **SoA `[M, count]`**.
4. **Packed `float4` metadata in `IVF-SQ8`:** Stores `(norm2, scale, min, sum_u)` in one 16-byte load and uses full 8-bit unsigned `[0..255]` quantization (fixes the 7-bit loss on non-negative descriptors like SIFT1M).
5. **Batched cuBLAS + pinned staging buffers:** Added persistent CUDA streams, pinned host transfers, and fixed a `cudaStreamNonBlocking` vs default-stream `cudaMemcpy` init race.

---

## Step-by-Step Setup & Build

### Prerequisites
- **NVIDIA GPU** (Turing/Ampere/Ada/Hopper; tested on RTX 3050 Laptop `sm_86`)
- **CUDA Toolkit** (tested with CUDA 12.6)
- **Compiler:**
  - Windows: Visual Studio 2022 Community (C++ Desktop workload)
  - Linux: `gcc` / `g++`
- **Python 3.9+** (Conda recommended on Windows if you also want `faiss-gpu`)

### 1. Clone the Repo
```bash
git clone https://github.com/rAdvirtua/locvec.git
cd locvec
```

### 2. Install Python Dependencies
```bash
pip install numpy torch sentence-transformers
```
*(Optional — to also install `faiss` for running benchmarks on Windows without WSL:)*
```bash
# If your conda env uses CUDA 12.6+ (Python 3.10+):
conda install -c conda-forge faiss-gpu

# If your conda env pins cudatoolkit=11.2 (e.g. Python 3.9 + old TensorFlow):
conda install -c conda-forge faiss-gpu=1.7.4 faiss=1.7.4=*cuda112* --no-update-deps
```

### 3. Build the CUDA Library (`liblocalvec.dll` / `liblocalvec.so`)

**Windows (quickest — targets `sm_86` and prints `ptxas` spill stats):**
```cmd
compile_debug.bat
```
*(Update `-arch=sm_86` in `compile_debug.bat` if you have a different GPU architecture, e.g. `sm_75` for RTX 20xx or `sm_89` for RTX 40xx.)*

**Cross-platform via `pip` / `setup.py` (portable `sm_75/80/86` + PTX):**
```bash
pip install -e . --no-build-isolation
```
*(Override architecture if desired: `LOCVEC_CUDA_ARCH=sm_89 pip install -e . --no-build-isolation`.)*

**Via CMake:**
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

---

## Quick Start (Test It Out in 30 Seconds)

Run this in Python after building:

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

db = LocalVec(db_name="quickstart", storage_dir="./tmp_demo")  # defaults to IVF-SQ8
db.build_full_index(texts)

# 1. Single query
best_id, context = db.search("How do GPUs multiply 8-bit integers fast?", top_k=3, nprobe=4)
print("Best ID:", best_id)
print(context)

# 2. Batched queries (one GPU pass!)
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

### Using Other Embedding Models
`LocalVec` is model-agnostic — pass any `sentence-transformers` model whose dimension is a multiple of 4 and `<= 1024`:
- `all-MiniLM-L6-v2` (384D, default — fastest)
- `BAAI/bge-small-en-v1.5` (384D — better retrieval quality, same VRAM)
- `BAAI/bge-base-en-v1.5` (768D — stronger RAG quality)
- `BAAI/bge-large-en-v1.5` (1024D — largest supported without editing `FAST_MAX_DIMS`)

On a 4 GB laptop GPU, call `db.offload_encoder()` after `build_full_index(...)` if you want to free the embedding model's VRAM for larger indexes.

---

## Running Benchmarks Easily

### 1. Real SIFT1M Iso-Recall Benchmark (Recommended)
Downloads SIFT1M (~168 MB, gitignored under `data/sift/`) and compares `LocVec IVF-SQ8` vs `FAISS GPU` (or `FAISS CPU` if `faiss-gpu` isn't installed) across `nprobe = 4, 8, 16, 32, 64` with true VRAM accounting:

```bash
python benchmark_sift1m.py --download
```
Subsequent runs don't need `--download`:
```bash
python benchmark_sift1m.py
```

### 2. Multi-Scale Synthetic Suite (50K / 100K / 250K, 384D)
Tests all backends (`Exact FP16`, `IVF-PQ8`, `IVF-SQ8`, `IVF-RaBitQ`) without downloading SIFT1M:
```bash
# Windows note: if both PyTorch and FAISS load OpenMP DLLs, set KMP_DUPLICATE_LIB_OK=TRUE
set KMP_DUPLICATE_LIB_OK=TRUE
python benchmark_suite.py
```

---

## Project Structure

```text
locvec/
├── src/
│   ├── cuda/
│   │   ├── ivf_fast_backends.cu   # IVF-SQ8 (affine uint8 __dp4a) + IVF-RaBitQ (__popcll)
│   │   ├── ivfpq_backend.cu       # Optimized SoA IVF-PQ8 + FP16 rerank
│   │   ├── ivf_cuda_backend.cu    # Exact CUDA + batched FP16 Tensor Core GEMM
│   │   ├── train_index.cu         # GPU k-means training & IVF builder
│   │   └── kmeans_trainer.cu      # Legacy trainer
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
- **Static index:** No incremental `add()` / `delete()` yet — re-run `build_full_index(...)` when documents change.
- **Dimensions / parameters:** `dims` must be a multiple of 4 and `<= 1024`; `nprobe <= 128`; `top_k <= 64`.
- **Cold-start loading:** `IVF-SQ8` reads `*_ivf_database.bin` (FP32) once on load, quantizes to `uint8` on GPU, and frees the FP32 copy.
- **Single-GPU only:** No multi-GPU sharding or metadata filtering yet.

---

## License
See [LICENSE](LICENSE).
