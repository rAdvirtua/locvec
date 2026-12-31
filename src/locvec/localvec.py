import ctypes
import numpy as np
import urllib.request
import os
import sys
import torch
import gc
import sqlite3
import json
import platform
from sentence_transformers import SentenceTransformer

class LocalVec:
    def __init__(self, db_name="default_db", model_name='all-MiniLM-L6-v2', storage_dir=".", device="auto", mode="auto"):
        """
        Args:
            mode: Search backend - "auto" (prefers IVF-SQ8, falls back to IVF-PQ8/Exact),
                  "ivfsq8" (affine uint8 __dp4a, highest recall & speed, no hidden VRAM),
                  "ivfpq" (SoA IVF-PQ8 with FP16 rerank),
                  "exact" (FP16 Tensor Core GEMM).
        """
        os.makedirs(storage_dir, exist_ok=True)
        self.db_prefix = os.path.join(storage_dir, db_name)
        self.c_prefix = self.db_prefix.encode('utf-8')
        self.requested_mode = mode.lower()
        self.active_mode = None

        base_path = os.path.dirname(__file__)
        if sys.platform == "win32":
            ext = ".dll"
        elif sys.platform == "darwin":
            ext = ".dylib"
        else:
            ext = ".so"
        self.is_cuda_backend = False
        self.lib = self._load_native_library(base_path, ext)

        # Setup function signatures
        self.lib.init_engine.argtypes = [ctypes.c_int, ctypes.c_char_p]
        self.lib.init_engine.restype = ctypes.c_int
        self.lib.cleanup_engine.restype = None
        self.lib.vector_search.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.float32, ndim=1),
            ctypes.c_int,
            ctypes.c_char_p
        ]
        self.lib.vector_search.restype = ctypes.c_int

        # New multi-probe search function
        self.lib.vector_search_multi.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.float32, ndim=1),
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,  # nprobe
            ctypes.c_int,  # top_k
            np.ctypeslib.ndpointer(dtype=np.int32, ndim=1),  # out_indices
            np.ctypeslib.ndpointer(dtype=np.float32, ndim=1)  # out_dists
        ]
        self.lib.vector_search_multi.restype = ctypes.c_int

        self.lib.train_index.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        self.lib.train_index.restype = ctypes.c_int
        self.lib.build_index.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p]
        self.lib.build_index.restype = ctypes.c_int

        # Fast batched & IVF-SQ8 / Exact CUDA entry points
        f32p = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')
        i32p = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
        for fn_name, args, res in [
            ("vector_search_batch", [f32p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, i32p, f32p], ctypes.c_int),
            ("init_ivfsq8_engine", [ctypes.c_int, ctypes.c_char_p], ctypes.c_int),
            ("ivfsq8_search_batch_api", [f32p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, i32p, f32p], ctypes.c_int),
            ("init_exact_engine", [ctypes.c_int, ctypes.c_char_p], ctypes.c_int),
            ("exact_search_batch_wrapper", [f32p, ctypes.c_int, ctypes.c_int, ctypes.c_int, i32p, f32p], ctypes.c_int),
            ("ivfsq8_vram_bytes_api", [], ctypes.c_size_t),
        ]:
            if hasattr(self.lib, fn_name):
                fn = getattr(self.lib, fn_name)
                fn.argtypes = args
                fn.restype = res

        # Detect device and set up encoder
        self.device = self._resolve_device(device)
        self.encoder = SentenceTransformer(model_name, device=self.device)
        self.dims = self.encoder.get_sentence_embedding_dimension()

        self.sql_path = f"{self.db_prefix}_text.sqlite"
        self.conn = sqlite3.connect(self.sql_path, check_same_thread=False)
        self.cursor = self.conn.cursor()

        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS corpus (
                id INTEGER PRIMARY KEY,
                chunk TEXT
            )
        ''')
        self.conn.commit()

        if os.path.exists(f"{self.db_prefix}_ivf_database.bin"):
            self._init_active_backend()

    def _preload_torch_cuda_libs(self):
        """Make PyTorch's bundled CUDA/cuBLAS runtime visible so users don't need a system CUDA install."""
        try:
            torch_dir = os.path.dirname(torch.__file__)
            search_dirs = [os.path.join(torch_dir, "lib")]
            site_dir = os.path.dirname(torch_dir)
            for sub in ("cublas", "cuda_runtime"):
                candidate = os.path.join(site_dir, "nvidia", sub, "lib")
                if os.path.isdir(candidate):
                    search_dirs.append(candidate)
            if sys.platform == "win32":
                for d in search_dirs:
                    if os.path.isdir(d) and hasattr(os, "add_dll_directory"):
                        os.add_dll_directory(d)
            elif sys.platform.startswith("linux"):
                for lib_name in ("libcudart.so.12", "libcublasLt.so.12", "libcublas.so.12"):
                    for d in search_dirs:
                        p = os.path.join(d, lib_name)
                        if os.path.isfile(p):
                            try:
                                ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)
                                break
                            except OSError:
                                pass
        except Exception:
            pass

    def _load_native_library(self, base_path, ext):
        """Load CUDA library when an NVIDIA GPU is available, otherwise fall back cleanly to CPU."""
        cuda_path = os.path.join(base_path, f"liblocalvec{ext}")
        cpu_path = os.path.join(base_path, f"liblocalvec_cpu{ext}")

        want_cuda = (
            self.requested_mode != "cpu"
            and sys.platform != "darwin"
            and torch.cuda.is_available()
            and os.path.exists(cuda_path)
        )
        if want_cuda:
            self._preload_torch_cuda_libs()
            try:
                lib = ctypes.CDLL(cuda_path)
                self.lib_path = cuda_path
                self.is_cuda_backend = True
                return lib
            except OSError as e:
                print(f"[LocVec] Could not load CUDA core ({e}); falling back to CPU engine.")

        if os.path.exists(cpu_path):
            self.lib_path = cpu_path
            self.is_cuda_backend = False
            return ctypes.CDLL(cpu_path)
        if os.path.exists(cuda_path):
            # Fallback if only single lib exists (e.g. local dev build)
            self.lib_path = cuda_path
            self.is_cuda_backend = False
            return ctypes.CDLL(cuda_path)
        raise FileNotFoundError(f"LocVec native core not found in {base_path}")

    def _init_active_backend(self):
        """Initialize the requested (or best available) backend (GPU or CPU fallback)."""
        if not self.is_cuda_backend:
            if self.lib.init_engine(self.dims, self.c_prefix) == 0:
                self.active_mode = "cpu"
                return True
            return False

        m = self.requested_mode
        if m in ("auto", "ivfsq8") and hasattr(self.lib, "init_ivfsq8_engine"):
            if self.lib.init_ivfsq8_engine(self.dims, self.c_prefix) == 0:
                self.active_mode = "ivfsq8"
                return True
            if m == "ivfsq8":
                return False
        if m == "exact" and hasattr(self.lib, "init_exact_engine"):
            if self.lib.init_exact_engine(self.dims, self.c_prefix) == 0:
                self.active_mode = "exact"
                return True
            return False
        if self.lib.init_engine(self.dims, self.c_prefix) == 0:
            self.active_mode = "ivfpq" if os.path.exists(f"{self.db_prefix}_pq_codes.bin") else "cpu"
            return True
        return False

    def _resolve_device(self, device):
        """Resolve device string to actual device, with CPU fallback for Apple Silicon/non-NVIDIA"""
        if device != "auto":
            return device

        # Auto-detect
        system = platform.system().lower()
        machine = platform.machine().lower()

        # Check for Apple Silicon
        if system == "darwin" and machine in ("arm64", "aarch64"):
            print("[LocVec] Apple Silicon detected, using CPU for embeddings")
            return "cpu"

        # Check for CUDA availability
        if torch.cuda.is_available():
            print(f"[LocVec] CUDA available, using GPU: {torch.cuda.get_device_name(0)}")
            return "cuda"

        # Check for MPS (Apple Silicon GPU) - but we prefer CPU for embeddings
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            print("[LocVec] MPS available, but using CPU for embeddings (better compatibility)")
            return "cpu"

        print("[LocVec] No GPU detected, using CPU")
        return "cpu"

    def _train_pq_residuals(self, embeddings, k, ks=256, sub_dim=4, n_iters=15):
        """Train residual PQ codebooks and encode vectors using vectorized PyTorch k-means."""
        n, dims = embeddings.shape
        M = dims // sub_dim

        centroids = np.fromfile(f"{self.db_prefix}_ivf_centroids.bin", dtype=np.float32).reshape(k, dims)
        labels = np.fromfile(f"{self.db_prefix}_ivf_labels.bin", dtype=np.int32)
        id_map = np.fromfile(f"{self.db_prefix}_ivf_id_map.bin", dtype=np.int32)

        residuals = embeddings - centroids[labels]
        # Reshape to [M, n, sub_dim] for batched k-means across all M subvectors
        device = torch.device("cuda" if (self.device == "cuda" and torch.cuda.is_available()) else "cpu")
        sub_res = torch.from_numpy(residuals.reshape(n, M, sub_dim).transpose(1, 0, 2)).to(device)

        # Subsample for PQ codebook training (FAISS trains on up to ~16k points per 256-centroid subquantizer)
        max_train = min(n, 16384)
        torch.manual_seed(42)
        if n > max_train:
            train_idx = torch.randperm(n, device=device)[:max_train]
            train_res = sub_res[:, train_idx, :]
        else:
            train_res = sub_res

        codebooks = train_res[:, :ks, :].clone()  # [M, ks, sub_dim]

        chunk_size = 4096
        for _ in range(n_iters):
            new_cb = torch.zeros_like(codebooks)
            counts = torch.zeros((M, ks, 1), device=device, dtype=sub_res.dtype)
            for start in range(0, max_train, chunk_size):
                end = min(start + chunk_size, max_train)
                sub_chunk = train_res[:, start:end, :]
                dists = torch.cdist(sub_chunk, codebooks, p=2.0)  # [M, chunk, ks]
                assign = torch.argmin(dists, dim=2)               # [M, chunk]
                new_cb.scatter_add_(1, assign.unsqueeze(-1).expand(-1, -1, sub_dim), sub_chunk)
                counts.scatter_add_(1, assign.unsqueeze(-1), torch.ones((M, end - start, 1), device=device, dtype=sub_res.dtype))

            non_empty = counts > 0
            codebooks = torch.where(non_empty, new_cb / counts.clamp(min=1.0), codebooks)

        # Encode residuals in chunks to limit peak VRAM
        pq_codes = np.empty((n, M), dtype=np.uint8)
        chunk_size = 4096
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            dists = torch.cdist(sub_res[:, start:end, :], codebooks, p=2.0)
            codes_chunk = torch.argmin(dists, dim=2).T.to(torch.uint8).cpu().numpy()
            pq_codes[start:end] = codes_chunk

        reordered_pq_codes = pq_codes[id_map]
        codebooks.cpu().numpy().astype(np.float32).tofile(f"{self.db_prefix}_pq_codebooks.bin")
        reordered_pq_codes.tofile(f"{self.db_prefix}_pq_codes.bin")

    def build_full_index(self, texts, max_iter=100, use_pq=True):
        if not texts: return False
        n = len(texts)
        k = max(1, int(np.sqrt(n)))

        self.cursor.execute("DELETE FROM corpus")
        for idx, text in enumerate(texts):
            self.cursor.execute("INSERT INTO corpus (id, chunk) VALUES (?, ?)", (idx, text))
        self.conn.commit()

        # Encode in batches to manage memory
        batch_size = 256
        all_embeddings = []
        for i in range(0, n, batch_size):
            batch = texts[i:i+batch_size]
            embeddings = self.encoder.encode(batch, show_progress_bar=True, convert_to_numpy=True).astype(np.float32)
            all_embeddings.append(embeddings)

        embeddings = np.vstack(all_embeddings)
        embeddings.tofile(f"{self.db_prefix}_offline_embeddings.bin")

        if self.lib.train_index(k, self.dims, self.c_prefix, max_iter) != 0: return False
        if self.lib.build_index(k, self.dims, self.c_prefix) != 0: return False

        if use_pq and self.dims % 4 == 0 and n >= 256 and self.requested_mode == "ivfpq":
            self._train_pq_residuals(embeddings, k)

        return self._init_active_backend()

    def search_vectors_batch(self, query_vectors, top_k=10, nprobe=16):
        """
        Ultra-fast batched vector search using the active CUDA engine.
        Args:
            query_vectors: float32 array of shape [Q, dims] (or [dims])
        Returns:
            (indices [Q, top_k], distances [Q, top_k])
        """
        q = np.ascontiguousarray(query_vectors, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        nq = q.shape[0]
        out_indices = np.zeros((nq, top_k), dtype=np.int32)
        out_dists = np.zeros((nq, top_k), dtype=np.float32)

        if self.active_mode == "ivfsq8":
            rc = self.lib.ivfsq8_search_batch_api(q, nq, self.dims, nprobe, top_k, out_indices, out_dists)
        elif self.active_mode == "exact":
            rc = self.lib.exact_search_batch_wrapper(q, nq, self.dims, top_k, out_indices, out_dists)
        elif self.active_mode == "ivfpq" and hasattr(self.lib, "vector_search_batch"):
            rc = self.lib.vector_search_batch(q, nq, self.dims, nprobe, top_k, out_indices, out_dists)
        else:
            rc = 0
            for i in range(nq):
                r = self.lib.vector_search_multi(q[i], self.dims, self.c_prefix, nprobe, top_k, out_indices[i], out_dists[i])
                if r != 0:
                    rc = r
                    break
        if rc != 0:
            raise RuntimeError(f"LocVec search failed with code {rc} (mode={self.active_mode})")
        return out_indices, out_dists

    def search_batch(self, query_texts, top_k=10, nprobe=16):
        """Encode and search a batch of text queries in one GPU pass."""
        if not query_texts:
            return []
        q_vecs = self.encoder.encode(query_texts, convert_to_numpy=True).astype(np.float32)
        indices, dists = self.search_vectors_batch(q_vecs, top_k=top_k, nprobe=nprobe)
        results = []
        for qi in range(len(query_texts)):
            row_res = []
            for j in range(top_k):
                idx = int(indices[qi, j])
                if idx >= 0:
                    self.cursor.execute("SELECT chunk FROM corpus WHERE id = ?", (idx,))
                    row = self.cursor.fetchone()
                    if row:
                        row_res.append((idx, float(dists[qi, j]), row[0]))
            results.append(row_res)
        return results

    def search(self, query_text, top_k=10, nprobe=16):
        """
        Search with multi-probe support using the active CUDA engine (default: IVF-SQ8).
        """
        if not query_text or not query_text.strip():
            return -1, "Empty Query"

        query_vector = self.encoder.encode(query_text).astype(np.float32)
        try:
            indices, dists = self.search_vectors_batch(query_vector, top_k=top_k, nprobe=nprobe)
        except RuntimeError as e:
            return -1, str(e)
        out_indices = indices[0]
        out_dists = dists[0]

        # Retrieve text chunks for all valid results
        valid_results = []
        for i in range(top_k):
            idx = int(out_indices[i])
            if idx >= 0:
                self.cursor.execute("SELECT chunk FROM corpus WHERE id = ?", (idx,))
                row = self.cursor.fetchone()
                if row:
                    valid_results.append((idx, float(out_dists[i]), row[0]))

        if not valid_results:
            return -1, "No results found in SQLite"

        # Format context
        context_chunks = [f"[Source Chunk {r[0]}] (dist={r[1]:.4f}): {r[2]}" for r in valid_results]
        return valid_results[0][0], "\n\n".join(context_chunks)

    def query_llm_stream(self, model, query, context, api_url="http://localhost:11434/api/generate", **kwargs):
        prompt = (
            f"### SYSTEM INSTRUCTIONS\n"
            f"You are a specialized technical assistant. Use the provided context "
            f"to answer the query accurately.\n"
            f"If the context is insufficient, state that clearly. Do not hallucinate details.\n\n"
            f"### CONTEXT\n{context}\n\n"
            f"### USER QUERY\n{query}\n\n"
            f"### TECHNICAL RESPONSE:"
        )

        options = {"temperature": 0.1, "num_predict": 512}
        options.update(kwargs)

        payload = {"model": model, "prompt": prompt, "stream": True, "options": options}
        req = urllib.request.Request(
            api_url, data=json.dumps(payload).encode('utf-8'), headers={'Content-Type': 'application/json'}
        )

        try:
            with urllib.request.urlopen(req) as response:
                for line in response:
                    if line:
                        chunk = json.loads(line.decode('utf-8'))
                        yield chunk.get('response', '')
                        if chunk.get('done'): break
        except Exception as e:
            yield f"\n[Inference Error]: {str(e)}"

    def offload_encoder(self):
        """Move encoder to CPU and clear GPU memory"""
        self.encoder.to('cpu')
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    def __del__(self):
        try:
            if hasattr(self, 'cursor'): self.cursor.close()
            if hasattr(self, 'conn'): self.conn.close()
            if hasattr(self, 'lib'): self.lib.cleanup_engine()
        except:
            pass