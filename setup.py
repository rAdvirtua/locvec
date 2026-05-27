import os
import sys
import subprocess
import shutil
from setuptools import setup
from setuptools.command.build_py import build_py
from setuptools.command.develop import develop


try:
    from wheel.bdist_wheel import bdist_wheel as _bdist_wheel
    class bdist_wheel(_bdist_wheel):
        def finalize_options(self):
            _bdist_wheel.finalize_options(self)
            self.root_is_pure = False
except ImportError:
    bdist_wheel = None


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
        compiler = os.environ.get("CC", "gcc")
        cmd = [
            compiler, "-fPIC", "-shared", "-O3", 
            "-o", output_path
        ] + sources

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
    version="1.0.3",  
    packages=["locvec"],
    package_dir={"": "src"},
    package_data={"locvec": ["*.so", "*.dll"]},
    cmdclass={
        'build_py': CustomBuildPy,
        'develop': CustomDevelop,
        'bdist_wheel': bdist_wheel,  
    },
)
