import os
import sys
import subprocess
import shutil
from setuptools import setup, Distribution
from setuptools.command.build_py import build_py
from setuptools.command.develop import develop


class BinaryDistribution(Distribution):
    """Forces the wheel to be strictly hardware-specific (platlib) instead of pure Python (purelib)"""
    def has_ext_modules(self):
        return True

def compile_engine():
    base_dir = os.path.dirname(__file__)
    target_dir = os.path.join(base_dir, "src", "locvec")
    ext = ".dll" if sys.platform == "win32" else ".so"
    output_path = os.path.join(target_dir, "liblocalvec" + ext)
    
    os.makedirs(target_dir, exist_ok=True)

    has_cuda = shutil.which("nvcc") is not None

    if has_cuda:
        print("[LocVec Build] NVIDIA GPU detected. Building with CUDA support.")
        sources = [
            "src/cuda/ivf_cuda_backend.cu",
            "src/cuda/kmeans_trainer.cu",
            "src/bridge/ivf_wrapper.c",
            "src/bridge/ivf_allocator.c"
        ]
        if sys.platform == "win32":
            cmd = [
                "nvcc", "-shared", "-DUSE_CUDA", "-o", output_path
            ] + sources
        else:
            cmd = [
                "nvcc", "-Xcompiler", "-fPIC", "-shared", 
                "-DUSE_CUDA", "-o", output_path
            ] + sources + ["-lcudart_static", "-lculibos"]
    else:
        print("[LocVec Build] No NVIDIA GPU detected. Building Universal CPU fallback engine.")
        sources = [
            "src/bridge/ivf_wrapper.c",
            "src/bridge/ivf_allocator.c"
        ]
        if sys.platform == "win32":
            cmd = ["cl.exe", "/O2", "/LD", "/Fe:" + output_path] + sources
        else:
           compiler = os.environ.get("CC", "gcc")
           cmd = [compiler, "-fPIC", "-shared", "-O3","-o", output_path] + sources

    print(f"Executing Build Command: {' '.join(cmd)}")
    
    try:
        subprocess.check_call(cmd)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"Compilation failed during setup. Error: {e}")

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
    version="1.0.6",
    packages=["locvec"],
    package_dir={"": "src"},
    package_data={"locvec": ["*.so", "*.dll"]},
    distclass=BinaryDistribution,  
    cmdclass={
        'build_py': CustomBuildPy,
        'develop': CustomDevelop,
    },
)
