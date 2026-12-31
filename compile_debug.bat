@echo off
echo Starting compilation...
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
echo vcvarsall done, ERRORLEVEL=%ERRORLEVEL%
echo PATH=%PATH%
echo Running nvcc...
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin\nvcc.exe" -std=c++17 -O3 -arch=sm_86 -Xptxas=-v -DUSE_CUDA -I src/cuda -I src/bridge -shared -o src/locvec/liblocalvec.dll src/cuda/ivfpq_backend.cu src/cuda/ivf_fast_backends.cu src/cuda/ivf_cuda_backend.cu src/cuda/train_index.cu src/bridge/ivf_wrapper.c -lcudart -lcublas
echo nvcc done, ERRORLEVEL=%ERRORLEVEL%
if exist src\locvec\liblocalvec.dll (
    echo DLL created successfully
    dir src\locvec\liblocalvec.dll
) else (
    echo DLL NOT created
)
rem pause