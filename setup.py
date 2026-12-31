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


def compile_engine():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    target_dir = os.path.join(base_dir, "src", "locvec")
    if sys.platform == "win32":
        ext = ".dll"
    elif sys.platform == "darwin":
        ext = ".dylib"
    else:
        ext = ".so"
    output_path = os.path.join(target_dir, "liblocalvec" + ext)
    os.makedirs(target_dir, exist_ok=True)

    has_cuda = shutil.which("nvcc") is not None and sys.platform != "darwin"

    if has_cuda:
        print("[LocVec Build] NVIDIA CUDA Toolkit detected. Building CUDA engine.")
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
            # Portable Turing/Ampere + PTX fallback (safe on headless CI runners without a GPU)
            arch_flags = [
                "-gencode", "arch=compute_75,code=sm_75",
                "-gencode", "arch=compute_80,code=sm_80",
                "-gencode", "arch=compute_86,code=sm_86",
                "-gencode", "arch=compute_86,code=compute_86",
            ]
        if sys.platform == "win32":
            cmd = [
                "nvcc", "-std=c++17", "-O3", *arch_flags, "-DUSE_CUDA",
                "-I", "src/cuda", "-I", "src/bridge",
                "-shared", "-o", output_path,
            ] + sources + ["-lcudart", "-lcublas"]
        else:
            cmd = [
                "nvcc", "-std=c++17", "-O3", *arch_flags, "-Xcompiler", "-fPIC",
                "-DUSE_CUDA", "-I", "src/cuda", "-I", "src/bridge",
                "-shared", "-o", output_path,
            ] + sources + ["-lcudart_static", "-lcublas"]
    else:
        print("[LocVec Build] Building CPU fallback engine.")
        sources = [
            "src/bridge/ivf_wrapper.c",
            "src/bridge/ivf_allocator.c",
        ]
        if sys.platform == "win32":
            cmd = ["cl.exe", "/O2", "/LD", "/Fe:" + output_path] + sources
        else:
            compiler = os.environ.get("CC", "gcc")
            cmd = [compiler, "-fPIC", "-shared", "-O3", "-o", output_path] + sources

    print(f"Executing Build Command: {' '.join(cmd)}")
    subprocess.check_call(cmd, cwd=base_dir)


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
    version="1.0.7",
    packages=["locvec"],
    package_dir={"": "src"},
    package_data={"locvec": ["*.so", "*.dll", "*.dylib"]},
    distclass=BinaryDistribution,
    cmdclass={
        "build_py": CustomBuildPy,
        "develop": CustomDevelop,
    },
)