cmake_minimum_required(VERSION 3.18)

# Linux (gcc), Windows (MSVC) and macOS (clang). GPU: CUDA on Linux and Windows, Metal on macOS.
if(APPLE)
  set(CMAKE_OSX_DEPLOYMENT_TARGET "11.0" CACHE STRING "")
  if(NOT CMAKE_OSX_ARCHITECTURES)
    set(CMAKE_OSX_ARCHITECTURES "arm64;x86_64" CACHE STRING "")  # universal: Apple silicon and Intel
  endif()
endif()
# Windows: the C++ runtime linked in (/MT), so the plugin needs nothing installed beside it
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
cmake_policy(SET CMP0091 NEW)

project(FlomfyDenoise CXX)

if(APPLE)
  set(FD_CUDA_DEFAULT OFF)
else()
  set(FD_CUDA_DEFAULT ON)
endif()
option(FD_CUDA "Build the CUDA path (falls back to the CPU at run time when there is no GPU)" ${FD_CUDA_DEFAULT})
# macOS: the Metal path (Apple silicon and Intel Macs with a Metal GPU; falls back to the CPU likewise)
include(CMakeDependentOption)
cmake_dependent_option(FD_METAL "Build the Metal path (macOS)" ON "APPLE" OFF)
if(FD_METAL)
  enable_language(OBJCXX)
endif()
if(FD_CUDA)
  # Turing (RTX 20xx) .. Blackwell, plus PTX for newer cards
  set(CMAKE_CUDA_ARCHITECTURES 75-real 80-real 86-real 89-real 90-real 100-real 120)
  set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
  enable_language(CUDA)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
find_package(Threads REQUIRED)

# the bundle's platform folder (OpenFX: Linux-x86-64, Win64, MacOS)
if(WIN32)
  set(FD_ARCH Win64)
elseif(APPLE)
  set(FD_ARCH MacOS)
else()
  set(FD_ARCH Linux-x86-64)
endif()

if(MSVC)
  set(FD_OPT /O2)
  add_compile_definitions(NOMINMAX _CRT_SECURE_NO_WARNINGS _USE_MATH_DEFINES)
else()
  set(FD_OPT -O3)
  if(NOT APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    list(APPEND FD_OPT -march=x86-64-v2 -mtune=generic)
  endif()
  if(APPLE)
    # clang fuses a * b + c on arm64 by default, which rounds differently from the other platforms (x86-64-v2
    # has no FMA): off, arm64 lands within 1e-5 of the reference like the rest, at no cost in speed
    list(APPEND FD_OPT -ffp-contract=off)
  endif()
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
target_compile_options(fd_core PRIVATE $<$<COMPILE_LANGUAGE:CXX,OBJCXX>:${FD_OPT}>)
target_link_libraries(fd_core PUBLIC Threads::Threads)
if(FD_CUDA)
  target_sources(fd_core PRIVATE src/fd_cuda.cu)
  target_compile_options(fd_core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
elseif(FD_METAL)
  # the kernels go in as text, compiled by the Metal framework at run time: no Metal compiler (Xcode) needed
  set(FD_METAL_SRC ${CMAKE_BINARY_DIR}/fd_metal_source.cpp)
  add_custom_command(OUTPUT ${FD_METAL_SRC}
    COMMAND ${CMAKE_COMMAND} -DIN=${CMAKE_SOURCE_DIR}/src/fd_metal.metal -DOUT=${FD_METAL_SRC} -DNAME=metal_source
            -P ${CMAKE_SOURCE_DIR}/cmake/embed_text.cmake
    DEPENDS ${CMAKE_SOURCE_DIR}/src/fd_metal.metal ${CMAKE_SOURCE_DIR}/cmake/embed_text.cmake
    COMMENT "Embedding the Metal kernels")
  target_sources(fd_core PRIVATE src/fd_metal.mm ${FD_METAL_SRC})
  set_source_files_properties(src/fd_metal.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
  target_link_libraries(fd_core PUBLIC "-framework Metal" "-framework Foundation")
else()
  target_sources(fd_core PRIVATE src/fd_nogpu.cpp)
endif()

add_executable(fd_cli tools/fd_cli.cpp)
target_link_libraries(fd_cli fd_core)

# the plugin: FlomfyDenoise.ofx.bundle/Contents/<platform>/FlomfyDenoise.ofx
add_library(FlomfyDenoise MODULE src/plugin.cpp ${SUPPORT_SOURCES})
target_include_directories(FlomfyDenoise PRIVATE ${OFX}/include ${OFX}/Support/include ${OFX}/Support/Library)
target_compile_options(FlomfyDenoise PRIVATE ${FD_OPT})
target_link_libraries(FlomfyDenoise fd_core)
set(FD_BUNDLE ${CMAKE_BINARY_DIR}/FlomfyDenoise.ofx.bundle)
set_target_properties(FlomfyDenoise PROPERTIES
  PREFIX "" SUFFIX ".ofx"
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
  LIBRARY_OUTPUT_DIRECTORY ${FD_BUNDLE}/Contents/${FD_ARCH})
foreach(cfg Debug Release RelWithDebInfo MinSizeRel)  # multi-config generators (Visual Studio): no config subfolder
  string(TOUPPER ${cfg} CFG)
  set_target_properties(FlomfyDenoise PROPERTIES LIBRARY_OUTPUT_DIRECTORY_${CFG} ${FD_BUNDLE}/Contents/${FD_ARCH})
endforeach()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # gcc 11 (Rocky / RHEL 9) is the VFX Reference Platform 2024-2025 compiler, as Nuke 16-17 and Flame 2025-2026
  # are built with, so the system libstdc++ is linked dynamically.
  target_link_options(FlomfyDenoise PRIVATE -Wl,--no-undefined -Wl,--exclude-libs,ALL)
elseif(APPLE)
  target_link_options(FlomfyDenoise PRIVATE -Wl,-undefined,error)
  configure_file(${CMAKE_SOURCE_DIR}/tools/Info.plist.in ${FD_BUNDLE}/Contents/Info.plist @ONLY)
endif()

# notices for the third-party code inside the bundle
file(COPY ${CMAKE_SOURCE_DIR}/licenses/LICENSE.txt ${CMAKE_SOURCE_DIR}/licenses/THIRD_PARTY_NOTICES.txt DESTINATION ${FD_BUNDLE}/Contents/Resources)

# After Effects / Premiere Pro plugin: -DAE_SDK=<AfterEffectsSDK/Examples> (Windows, macOS)
set(AE_SDK "" CACHE PATH "After Effects SDK: its Examples folder (empty: no After Effects plugin)")
if(AE_SDK)
  include(cmake/ae.cmake)
endif()
