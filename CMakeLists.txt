cmake_minimum_required(VERSION 3.16)
project(FlomfyDenoise CXX)

option(FD_CUDA "Build the CUDA path (falls back to the CPU at run time when there is no GPU)" ON)
if(FD_CUDA)
  enable_language(CUDA)
  # Turing (RTX 20xx) .. Blackwell, plus PTX for newer cards
  set(CMAKE_CUDA_ARCHITECTURES 75-real 80-real 86-real 89-real 90-real 100-real 120)
  set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(OFX ${CMAKE_SOURCE_DIR}/external/openfx)
set(SUPPORT_SOURCES
  ${OFX}/Support/Library/ofxsCore.cpp
  ${OFX}/Support/Library/ofxsImageEffect.cpp
  ${OFX}/Support/Library/ofxsInteract.cpp
  ${OFX}/Support/Library/ofxsLog.cpp
  ${OFX}/Support/Library/ofxsMultiThread.cpp
  ${OFX}/Support/Library/ofxsParams.cpp
  ${OFX}/Support/Library/ofxsProperty.cpp
  ${OFX}/Support/Library/ofxsPropertyValidation.cpp)

# the denoise core, also used by the test driver
add_library(fd_core STATIC src/fd_core.cpp)
set_target_properties(fd_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_options(fd_core PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=x86-64-v2 -mtune=generic>)
if(FD_CUDA)
  target_sources(fd_core PRIVATE src/fd_cuda.cu)
  target_compile_options(fd_core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
else()
  target_sources(fd_core PRIVATE src/fd_nocuda.cpp)
endif()

add_executable(fd_cli tools/fd_cli.cpp)
target_link_libraries(fd_cli fd_core pthread)

# the plugin: FlomfyDenoise.ofx.bundle/Contents/Linux-x86-64/FlomfyDenoise.ofx
add_library(FlomfyDenoise MODULE src/plugin.cpp ${SUPPORT_SOURCES})
target_include_directories(FlomfyDenoise PRIVATE ${OFX}/include ${OFX}/Support/include ${OFX}/Support/Library)
target_link_libraries(FlomfyDenoise fd_core pthread)
set_target_properties(FlomfyDenoise PROPERTIES
  PREFIX "" SUFFIX ".ofx"
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/FlomfyDenoise.ofx.bundle/Contents/Linux-x86-64)
# gcc 11 (Rocky / RHEL 9) is the VFX Reference Platform 2024-2025 compiler, as Nuke 16-17 and Flame 2025-2026
# are built with, so the system libstdc++ is linked dynamically.
target_link_options(FlomfyDenoise PRIVATE -Wl,--no-undefined -Wl,--exclude-libs,ALL)
