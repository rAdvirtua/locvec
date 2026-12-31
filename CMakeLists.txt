cmake_minimum_required(VERSION 3.18)

project(locvec LANGUAGES CUDA C)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

find_package(CUDAToolkit REQUIRED)

set(LOCVEC_LIB_NAME localvec)

add_library(${LOCVEC_LIB_NAME} SHARED
    src/cuda/ivfpq_backend.cu
    src/cuda/ivf_fast_backends.cu
    src/cuda/ivf_cuda_backend.cu
    src/cuda/train_index.cu
    src/bridge/ivf_wrapper.c
)

target_include_directories(${LOCVEC_LIB_NAME} PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src/cuda>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src/bridge>
    $<INSTALL_INTERFACE:include>
)

target_compile_definitions(${LOCVEC_LIB_NAME} PRIVATE USE_CUDA)

target_link_libraries(${LOCVEC_LIB_NAME} PUBLIC
    CUDA::cudart
    CUDA::cublas
)

target_compile_options(${LOCVEC_LIB_NAME} PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Xcompiler=-fPIC>
    $<$<AND:$<COMPILE_LANGUAGE:C>,$<NOT:$<C_COMPILER_ID:MSVC>>>:-fPIC>
)

if(WIN32)
    set_target_properties(${LOCVEC_LIB_NAME} PROPERTIES
        PREFIX "lib"
        OUTPUT_NAME "localvec"
        SUFFIX ".dll"
    )
elseif(APPLE)
    set_target_properties(${LOCVEC_LIB_NAME} PROPERTIES
        PREFIX "lib"
        SUFFIX ".dylib"
    )
else()
    set_target_properties(${LOCVEC_LIB_NAME} PROPERTIES
        PREFIX "lib"
        SUFFIX ".so"
    )
endif()

install(TARGETS ${LOCVEC_LIB_NAME}
    LIBRARY DESTINATION locvec
    RUNTIME DESTINATION locvec
)