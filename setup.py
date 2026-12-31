import os
import sys
import shutil
import subprocess
from setuptools import setup, Distribution
from setuptools.command.build_py import build_py
from setuptools.command.develop import develop


class BinaryDistribution(Distribution):
    """Forces the wheel to be hardware-specific (platlib) instead of pure Python (purelib)."""
    def has_ext_modules(self):
        return True


def _lib_ext():
    if sys.platform == "win32":
        return ".dll"
    elif sys.platform == "darwin":
        return ".dylib"
    return ".so"


def _find_nvcc():
    nvcc = shutil.which("nvcc")
    if nvcc:
        return nvcc
    for candidate in (
        "/usr/local/cuda/bin/nvcc",
        "/usr/local/cuda-12.6/bin/nvcc",
        "/usr/local/cuda-12/bin/nvcc",
    ):
        if os.path.isfile(candidate):
            return candidate
    return None


def compile_cpu_engine(base_dir, target_dir):
    """Always build the zero-dependency CPU fallback library (works on macOS, AMD, Intel, no-GPU)."""
    output_path = os.path.join(target_dir, "liblocalvec_cpu" + _lib_ext())
    sources = [
        "src/bridge/ivf_wrapper.c",
        "src/bridge/ivf_allocator.c",
    ]
    if sys.platform == "win32":
        cmd = ["cl.exe", "/O2", "/LD", "/Fe:" + output_path] + sources
    else:
        compiler = os.environ.get("CC", "gcc")
        cmd = [compiler, "-fPIC", "-shared", "-O3", "-o", output_path] + sources + ["-lm"]
    print(f"[LocVec Build] Building CPU fallback engine: {' '.join(cmd)}")
    subprocess.check_call(cmd, cwd=base_dir)


def compile_cuda_engine(base_dir, target_dir, nvcc):
    """Build the CUDA engine (bundled alongside CPU fallback in Linux/Windows wheels)."""
    output_path = os.path.join(target_dir, "liblocalvec" + _lib_ext())
    sources = [
        "src/cuda/ivfpq_backend.cu",
        "src/cuda/ivf_fast_backends.cu",
        "src/cuda/ivf_cuda_backend.cu",
        "src/cuda/train_index.cu",
        "src/bridge/ivf_wrapper.c",
    ]
    arch_env = os.environ.get("LOCVEC_CUDA_ARCH")
    if arch_env:
        arch_flags = [f"-arch={arch_env}"]
    else:
        # Portable across T4 (75), A100 (80), RTX 30xx (86), RTX 40xx/L4 (89) + PTX fallback
        arch_flags = [
            "-gencode", "arch=compute_75,code=sm_75",
            "-gencode", "arch=compute_80,code=sm_80",
            "-gencode", "arch=compute_86,code=sm_86",
            "-gencode", "arch=compute_89,code=sm_89",
            "-gencode", "arch=compute_89,code=compute_89",
        ]

    if sys.platform == "win32":
        cmd = [
            nvcc, "-std=c++17", "-O3", *arch_flags, "-DUSE_CUDA",
            "-I", "src/cuda", "-I", "src/bridge",
            "-shared", "-o", output_path,
        ] + sources + ["-lcudart", "-lcublas"]
    else:
        cmd = [
            nvcc, "-std=c++17", "-O3", *arch_flags, "-Xcompiler", "-fPIC",
            "-DUSE_CUDA", "-I", "src/cuda", "-I", "src/bridge",
            "-shared", "-o", output_path,
        ] + sources + ["-lcudart_static", "-lcublas"]

    print(f"[LocVec Build] Building CUDA engine: {' '.join(cmd)}")
    subprocess.check_call(cmd, cwd=base_dir)


def compile_engine():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    target_dir = os.path.join(base_dir, "src", "locvec")
    os.makedirs(target_dir, exist_ok=True)

    # Always build the portable CPU fallback library
    compile_cpu_engine(base_dir, target_dir)

    # Also build CUDA engine whenever nvcc is present (non-macOS)
    force_cpu = os.environ.get("LOCVEC_CPU_ONLY", "0") == "1"
    nvcc = None if (sys.platform == "darwin" or force_cpu) else _find_nvcc()
    if nvcc:
        print(f"[LocVec Build] CUDA Toolkit detected ({nvcc}). Building CUDA engine alongside CPU fallback.")
        try:
            compile_cuda_engine(base_dir, target_dir, nvcc)
        except subprocess.CalledProcessError as e:
            if os.environ.get("LOCVEC_REQUIRE_CUDA", "0") == "1":
                raise
            print(f"[LocVec Build] WARNING: CUDA build failed ({e}); keeping CPU fallback library.")
    else:
        print("[LocVec Build] No CUDA Toolkit detected (or CPU-only requested). Shipping CPU fallback only.")


class CustomBuildPy(build_py):
    def run(self):
        compile_engine()
        super().run()


class CustomDevelop(develop):
    def run(self):
        compile_engine()
        super().run()


setup(
    name="locvec",
    version="1.1.2",
    packages=["locvec"],
    package_dir={"": "src"},
    package_data={"locvec": ["*.so", "*.dll", "*.dylib"]},
    distclass=BinaryDistribution,
    cmdclass={
        "build_py": CustomBuildPy,
        "develop": CustomDevelop,
    },
)
