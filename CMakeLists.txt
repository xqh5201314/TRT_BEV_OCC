cmake_minimum_required(VERSION 3.18)

# Default GPU architectures: RTX 30 series (sm_86) + Jetson Orin (sm_87).
# Override via -DCMAKE_CUDA_ARCHITECTURES=86 or "86;87;89"
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "86;87" CACHE STRING "Target CUDA SM architectures")
endif()

project(TRT_BEV_OCC VERSION 2.0.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(ZLIB REQUIRED)
find_package(JPEG REQUIRED)

# Portable TensorRT discovery: CMake var -> env TENSORRT_ROOT / TRT_ROOT -> standard system paths
set(TENSORRT_ROOT "" CACHE PATH "Path to TensorRT root directory")
set(_TRT_HINTS "")
if(TENSORRT_ROOT)
  list(APPEND _TRT_HINTS "${TENSORRT_ROOT}")
endif()
if(DEFINED ENV{TENSORRT_ROOT})
  list(APPEND _TRT_HINTS "$ENV{TENSORRT_ROOT}")
endif()
if(DEFINED ENV{TRT_ROOT})
  list(APPEND _TRT_HINTS "$ENV{TRT_ROOT}")
endif()

find_path(TENSORRT_INCLUDE_DIR NvInfer.h
  HINTS ${_TRT_HINTS}
  PATH_SUFFIXES include include/x86_64-linux-gnu include/aarch64-linux-gnu
  PATHS /usr/include /usr/local/include
)
find_library(TENSORRT_LIB nvinfer
  HINTS ${_TRT_HINTS}
  PATH_SUFFIXES lib lib64 lib/x86_64-linux-gnu lib/aarch64-linux-gnu
  PATHS /usr/lib /usr/local/lib
)
find_library(TENSORRT_ONNXPARSER_LIB nvonnxparser
  HINTS ${_TRT_HINTS}
  PATH_SUFFIXES lib lib64 lib/x86_64-linux-gnu lib/aarch64-linux-gnu
  PATHS /usr/lib /usr/local/lib
)
find_library(TENSORRT_PLUGIN_LIB nvinfer_plugin
  HINTS ${_TRT_HINTS}
  PATH_SUFFIXES lib lib64 lib/x86_64-linux-gnu lib/aarch64-linux-gnu
  PATHS /usr/lib /usr/local/lib
)

if(NOT TENSORRT_INCLUDE_DIR OR NOT TENSORRT_LIB OR NOT TENSORRT_ONNXPARSER_LIB)
  message(FATAL_ERROR
    "TensorRT not found. Set -DTENSORRT_ROOT=/path/to/TensorRT or source your TRT env script.\n"
    "  TENSORRT_INCLUDE_DIR=${TENSORRT_INCLUDE_DIR}\n"
    "  TENSORRT_LIB=${TENSORRT_LIB}\n"
    "  TENSORRT_ONNXPARSER_LIB=${TENSORRT_ONNXPARSER_LIB}")
endif()

message(STATUS "CUDA Toolkit : ${CUDAToolkit_VERSION} (${CUDAToolkit_INCLUDE_DIRS})")
message(STATUS "CUDA Archs   : ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "TensorRT Inc : ${TENSORRT_INCLUDE_DIR}")
message(STATUS "TensorRT Lib : ${TENSORRT_LIB}")

# Optional nvJPEG (included in CUDAToolkit)
set(_NVJPEG_LIBS "")
if(TARGET CUDA::nvjpeg)
  list(APPEND _NVJPEG_LIBS CUDA::nvjpeg)
  add_compile_definitions(__HAVE_NVJPEG__)
  message(STATUS "nvJPEG       : enabled (CUDA::nvjpeg)")
else()
  message(STATUS "nvJPEG       : disabled (CPU libjpeg-turbo fallback)")
endif()

# ============================================================================
# Shared Production SDK Library: libtrt_bev_occ.so
# ============================================================================
set(TRT_BEV_OCC_PLUGIN_SRCS
  src/preprocess_plugin.cpp
  src/preprocess_plugin.cu
  src/bevpool_plugin.cpp
  src/bevpool_plugin.cu
  src/bevpoolv2_plugin.cpp
  src/bevpoolv2_plugin.cu
  src/alignbev_plugin.cpp
  src/alignbev_plugin.cu
  src/gatherbev_plugin.cpp
  src/gatherbev_plugin.cu
  src/occhead_plugin.cpp
  src/occhead_plugin.cu
  src/stereo_cost_volume_plugin.cpp
  src/stereo_cost_volume_plugin.cu
)

set(TRT_BEV_OCC_CORE_SRCS
  src/bevdet.cpp
  src/sdk_runtime.cpp
  src/preprocess.cu
  src/iou3d_nms.cu
  src/postprocess.cu
  src/panoptic_postprocess.cu
  src/pipeline.cpp
  src/data.cpp
  src/cpu_jpegdecoder.cpp
  src/nvjpegdecoder.cpp
  src/visualizer.cpp
  src/debug.cpp
  ${TRT_BEV_OCC_PLUGIN_SRCS}
)

add_library(trt_bev_occ SHARED ${TRT_BEV_OCC_CORE_SRCS})
add_library(TRT_BEV_OCC::trt_bev_occ ALIAS trt_bev_occ)

target_include_directories(trt_bev_occ
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
    ${TENSORRT_INCLUDE_DIR}
    ${CUDAToolkit_INCLUDE_DIRS}
    ${EIGEN3_INCLUDE_DIRS}
)

target_compile_options(trt_bev_occ PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wno-deprecated-declarations -Wno-unused-parameter>
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -Xptxas=-O3 -Wno-deprecated-gpu-targets -Xcompiler=-Wno-deprecated-declarations>
)

target_link_libraries(trt_bev_occ
  PUBLIC
    CUDA::cudart
    ${TENSORRT_LIB}
    yaml-cpp
    JPEG::JPEG
    ZLIB::ZLIB
    Threads::Threads
    ${_NVJPEG_LIBS}
)
if(TENSORRT_PLUGIN_LIB)
  target_link_libraries(trt_bev_occ PUBLIC ${TENSORRT_PLUGIN_LIB})
endif()

set_target_properties(trt_bev_occ PROPERTIES
  VERSION ${PROJECT_VERSION}
  SOVERSION 2
  CUDA_SEPARABLE_COMPILATION OFF
)

# ============================================================================
# Executables: bevdemo (Inference/Bench/Eval/C++ Vis) & export (TRT10 Builder)
# ============================================================================
add_executable(bevdemo demo_bevdet.cpp)
target_link_libraries(bevdemo PRIVATE trt_bev_occ)
target_compile_options(bevdemo PRIVATE -O3 -Wno-deprecated-declarations)

add_executable(export tools/export_engine.cpp)
target_link_libraries(export PRIVATE trt_bev_occ ${TENSORRT_ONNXPARSER_LIB})
target_compile_options(export PRIVATE -O3 -Wno-deprecated-declarations)

# ============================================================================
# Unit & Numerical Parity Tests (CTest)
# ============================================================================
option(BUILD_TESTING "Build CTest unit and plugin numerical parity tests" ON)
if(BUILD_TESTING)
  enable_testing()
  add_executable(test_trt_bev_occ tests/test_framework.cpp)
  target_link_libraries(test_trt_bev_occ PRIVATE trt_bev_occ)
  target_compile_options(test_trt_bev_occ PRIVATE -O3 -Wno-deprecated-declarations)
  add_test(NAME trt_bev_occ_unit_tests COMMAND test_trt_bev_occ)
endif()

# ============================================================================
# CMake Install & Package Export
# ============================================================================
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

install(TARGETS trt_bev_occ bevdemo export
  EXPORT TRT_BEV_OCCTargets
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/trt_bev_occ)

install(EXPORT TRT_BEV_OCCTargets
  FILE TRT_BEV_OCCTargets.cmake
  NAMESPACE TRT_BEV_OCC::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/TRT_BEV_OCC
)

write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/TRT_BEV_OCCConfigVersion.cmake"
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion
)
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/TRT_BEV_OCCConfig.cmake"
  "include(CMakeFindDependencyMacro)\n"
  "find_dependency(CUDAToolkit)\n"
  "find_dependency(yaml-cpp)\n"
  "find_dependency(ZLIB)\n"
  "include(\"\${CMAKE_CURRENT_LIST_DIR}/TRT_BEV_OCCTargets.cmake\")\n"
)
install(FILES
  "${CMAKE_CURRENT_BINARY_DIR}/TRT_BEV_OCCConfig.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/TRT_BEV_OCCConfigVersion.cmake"
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/TRT_BEV_OCC
)
