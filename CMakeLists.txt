cmake_minimum_required(VERSION 3.18)

# Default GPU architectures: RTX 30 series (sm_86) + Jetson Orin (sm_87).
# Override via -DCMAKE_CUDA_ARCHITECTURES=86 or "86;87;89"
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "86;87" CACHE STRING "Target CUDA SM architectures")
endif()

project(TRT_BEV_OCC VERSION 2.1.0 LANGUAGES CXX CUDA)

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

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

# ============================================================================
# Shared Production SDK Library: libtrt_bev_occ.so
# Clean Pure-C++17 Public ABI: ZERO CUDA/TensorRT/yaml-cpp/JPEG leaked to SDK consumers!
# ============================================================================
set(TRT_BEV_OCC_PLUGIN_SRCS
  src/plugins/bevpoolv2_plugin.cpp
  src/plugins/bevpoolv2_plugin.cu
  src/plugins/alignbev_plugin.cpp
  src/plugins/alignbev_plugin.cu
  src/plugins/gatherbev_plugin.cpp
  src/plugins/gatherbev_plugin.cu
  src/plugins/occhead_plugin.cpp
  src/plugins/occhead_plugin.cu
  src/plugins/stereo_cost_volume_plugin.cpp
  src/plugins/stereo_cost_volume_plugin.cu
  src/plugins/dfa_plugin.cpp
  src/plugins/dfa_plugin.cu
  src/plugins/dcnv2_plugin.cpp
  src/plugins/dcnv2_plugin.cu
)

set(TRT_BEV_OCC_FAST_MATH_CU_SRCS
  src/preprocess.cu
  src/postprocess.cu
  src/panoptic_postprocess.cu
  src/plugins/bevpoolv2_plugin.cu
  src/plugins/alignbev_plugin.cu
  src/plugins/gatherbev_plugin.cu
  src/plugins/occhead_plugin.cu
  src/plugins/stereo_cost_volume_plugin.cu
)
# Keep IEEE-754 exact floating-point math in src/iou3d_nms.cu, dfa_plugin.cu, and dcnv2_plugin.cu
set_source_files_properties(${TRT_BEV_OCC_FAST_MATH_CU_SRCS} PROPERTIES
  COMPILE_OPTIONS "--use_fast_math"
)

set(TRT_BEV_OCC_CORE_SRCS
  src/bevdet.cpp
  src/bevdet_temporal.cpp
  src/bevdet_sparse4d.cpp
  src/bevdet_benchmark.cpp
  src/sdk_runtime.cpp
  src/sparse4d_instance_bank.cpp
  src/preprocess.cu
  src/iou3d_nms.cu
  src/postprocess.cu
  src/panoptic_postprocess.cu
  src/pipeline.cpp
  src/data.cpp
  src/cpu_jpegdecoder.cpp
  src/nvjpegdecoder.cpp
  src/visualizer.cpp
  ${TRT_BEV_OCC_PLUGIN_SRCS}
)

add_library(trt_bev_occ SHARED ${TRT_BEV_OCC_CORE_SRCS})
add_library(TRT_BEV_OCC::trt_bev_occ ALIAS trt_bev_occ)

target_include_directories(trt_bev_occ
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE
    ${TENSORRT_INCLUDE_DIR}
    ${CUDAToolkit_INCLUDE_DIRS}
    ${EIGEN3_INCLUDE_DIRS}
)

target_compile_options(trt_bev_occ PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:$<$<CONFIG:Release>:-O3> -Wall -Wno-deprecated-declarations -Wno-unused-parameter>
  $<$<COMPILE_LANGUAGE:CUDA>:$<$<CONFIG:Release>:-O3> -Xptxas=-O3 -Wno-deprecated-gpu-targets -Xcompiler=-Wno-deprecated-declarations>
)

target_link_libraries(trt_bev_occ
  PRIVATE
    CUDA::cudart
    CUDA::cublas
    ${TENSORRT_LIB}
    yaml-cpp
    JPEG::JPEG
    ZLIB::ZLIB
    Threads::Threads
    ${_NVJPEG_LIBS}
)
if(TENSORRT_PLUGIN_LIB)
  target_link_libraries(trt_bev_occ PRIVATE ${TENSORRT_PLUGIN_LIB})
endif()

set_target_properties(trt_bev_occ PROPERTIES
  VERSION ${PROJECT_VERSION}
  SOVERSION 2
  CUDA_SEPARABLE_COMPILATION OFF
  VISIBILITY_INLINES_HIDDEN ON
  INSTALL_RPATH "$ORIGIN"
)

# ============================================================================
# In-tree Executables: bevdemo (Inference/Bench/Eval/C++ Vis) & export (TRT10 Builder)
# ============================================================================
add_executable(bevdemo demo_bevdet.cpp)
target_include_directories(bevdemo PRIVATE
  ${TENSORRT_INCLUDE_DIR}
  ${CUDAToolkit_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIRS}
)
target_link_libraries(bevdemo PRIVATE trt_bev_occ CUDA::cudart ${TENSORRT_LIB} yaml-cpp)
target_compile_options(bevdemo PRIVATE $<$<CONFIG:Release>:-O3> -Wall -Wno-deprecated-declarations)
set_target_properties(bevdemo PROPERTIES INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")

add_executable(export tools/export_engine.cpp)
target_include_directories(export PRIVATE
  ${TENSORRT_INCLUDE_DIR}
  ${CUDAToolkit_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIRS}
)
target_link_libraries(export PRIVATE trt_bev_occ ${TENSORRT_ONNXPARSER_LIB} CUDA::cudart ${TENSORRT_LIB} yaml-cpp)
target_compile_options(export PRIVATE $<$<CONFIG:Release>:-O3> -Wall -Wno-deprecated-declarations)
set_target_properties(export PROPERTIES INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")

# ============================================================================
# Unit, Plugin Parity, & Live SDK Integration Tests (CTest)
# ============================================================================
option(BUILD_TESTING "Build CTest unit, plugin numerical parity, and SDK tests" ON)
if(BUILD_TESTING)
  enable_testing()
  add_executable(test_trt_bev_occ tests/test_framework.cpp)
  target_include_directories(test_trt_bev_occ PRIVATE
    ${TENSORRT_INCLUDE_DIR}
    ${CUDAToolkit_INCLUDE_DIRS}
    ${EIGEN3_INCLUDE_DIRS}
  )
  target_link_libraries(test_trt_bev_occ PRIVATE trt_bev_occ CUDA::cudart ${TENSORRT_LIB} yaml-cpp)
  target_compile_definitions(test_trt_bev_occ PRIVATE
    TRT_BEV_OCC_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
  )
  target_compile_options(test_trt_bev_occ PRIVATE $<$<CONFIG:Release>:-O3> -Wall -Wno-deprecated-declarations)
  add_test(NAME trt_bev_occ_unit_tests COMMAND test_trt_bev_occ)
endif()

# ============================================================================
# Clean CMake Install & Zero-Dependency Public SDK Package Export
# ============================================================================
install(TARGETS trt_bev_occ
  EXPORT TRT_BEV_OCCTargets
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(TARGETS bevdemo export
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

# Install ONLY pure-C++17 public SDK headers (ZERO CUDA/TRT/yaml-cpp/internal headers!)
install(FILES
  include/trt_bev_occ_sdk.h
  include/status.h
  include/visualizer.h
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/trt_bev_occ
)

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
  "# TRT_BEV_OCC Pure-C++17 SDK Package Config (zero transitive CUDA/TRT/yaml/JPEG deps)\n"
  "include(\"\${CMAKE_CURRENT_LIST_DIR}/TRT_BEV_OCCTargets.cmake\")\n"
)
install(FILES
  "${CMAKE_CURRENT_BINARY_DIR}/TRT_BEV_OCCConfig.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/TRT_BEV_OCCConfigVersion.cmake"
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/TRT_BEV_OCC
)
