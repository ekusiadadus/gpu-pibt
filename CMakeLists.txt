cmake_minimum_required(VERSION 3.24)

# Keep explicit -DCMAKE_CUDA_ARCHITECTURES and CUDAARCHS overrides intact.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
  set(CMAKE_CUDA_ARCHITECTURES "75-real;80-real;86-real;89-real;89-virtual")
endif()

project(gpu_pibt VERSION 0.1.0 LANGUAGES CXX CUDA)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "gpu_pibt supports Linux builds only")
endif()

find_package(CUDAToolkit 12.4 REQUIRED)
if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.4)
  message(FATAL_ERROR "gpu_pibt requires CUDA nvcc 12.4 or newer")
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

add_library(gpu_pibt SHARED gpu_pibt/kernels.cu)
add_library(gpu_pibt::gpu_pibt ALIAS gpu_pibt)
target_compile_features(gpu_pibt PRIVATE cxx_std_17)
set_target_properties(gpu_pibt PROPERTIES
  CUDA_STANDARD 17
  CUDA_STANDARD_REQUIRED ON
  CUDA_RUNTIME_LIBRARY Static
  POSITION_INDEPENDENT_CODE ON
)
target_compile_options(gpu_pibt PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>")
target_include_directories(gpu_pibt PUBLIC
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)

if(SKBUILD)
  # The Python loader resolves the library next to gpu_pibt/__init__.py.
  install(TARGETS gpu_pibt LIBRARY DESTINATION gpu_pibt)
else()
  install(TARGETS gpu_pibt EXPORT gpu_pibtTargets
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
  )
  install(FILES include/gpu_pibt/gpu_pibt.h
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/gpu_pibt")
  install(FILES LICENSE NOTICE.md
    DESTINATION "${CMAKE_INSTALL_DATADIR}/doc/gpu_pibt")

  set(gpu_pibt_config_dir "${CMAKE_INSTALL_LIBDIR}/cmake/gpu_pibt")
  configure_package_config_file(
    cmake/gpu_pibtConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/gpu_pibtConfig.cmake"
    INSTALL_DESTINATION "${gpu_pibt_config_dir}"
  )
  write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/gpu_pibtConfigVersion.cmake"
    VERSION "${PROJECT_VERSION}"
    COMPATIBILITY SameMajorVersion
  )
  install(EXPORT gpu_pibtTargets
    FILE gpu_pibtTargets.cmake
    NAMESPACE gpu_pibt::
    DESTINATION "${gpu_pibt_config_dir}"
  )
  install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/gpu_pibtConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/gpu_pibtConfigVersion.cmake"
    DESTINATION "${gpu_pibt_config_dir}"
  )
endif()
