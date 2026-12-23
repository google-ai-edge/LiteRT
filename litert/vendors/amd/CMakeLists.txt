# Copyright 2026 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

cmake_minimum_required(VERSION 3.20)

# Builds libLiteRtDispatch_AMD.so and libLiteRtCompilerPlugin_AMD.so. MIGraphX is loaded with dlopen,
# so neither library links ROCm or libLiteRt.so. Two ways to build this directory:
#   in-tree:    vendors/CMakeLists.txt adds it when LITERT_ENABLE_AMD=ON
#   standalone: cmake -S litert/vendors/amd -B <build> -G Ninja   (needs only the LiteRT C headers)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(litert_vendor_amd LANGUAGES C CXX)
  set(AMD_STANDALONE ON)
else()
  set(AMD_STANDALONE OFF)
endif()

get_filename_component(AMD_LITERT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
get_filename_component(AMD_EXPORT_LDS
  "${CMAKE_CURRENT_SOURCE_DIR}/../../build_common/export_litert_only_linux.lds" ABSOLUTE)

if(AMD_STANDALONE)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(AMD_OUT_DIR "${CMAKE_BINARY_DIR}/out")
  # The vendor headers only need absl::string_view and an empty build_config.h; stand-ins avoid
  # building LiteRT or abseil.
  set(AMD_INCLUDES "${AMD_LITERT_ROOT}" "${CMAKE_CURRENT_SOURCE_DIR}/standalone_shims")
  set(AMD_ABSL_LIBS "")
  set(AMD_WARNINGS -Wall -Wextra)
  option(AMD_BUILD_TESTS "Build the per-stage Linux test apps and the mock MIGraphX" ON)
else()
  # The LiteRT top-level CMake already puts the generated build_config.h on the include path.
  set(AMD_OUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/out")
  set(AMD_INCLUDES "${AMD_LITERT_ROOT}" "${CMAKE_SOURCE_DIR}")
  set(AMD_ABSL_LIBS absl::string_view)
  set(AMD_WARNINGS "")
  option(AMD_BUILD_TESTS "Build the per-stage Linux test apps and the mock MIGraphX" OFF)
endif()

# Tests locate the libraries next to the test executables.
function(_amd_set_out_dir target)
  set_target_properties(${target} PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${AMD_OUT_DIR}"
    LIBRARY_OUTPUT_DIRECTORY "${AMD_OUT_DIR}")
endfunction()

add_library(litert_amd_hal STATIC migraphx_api.cc amd_bytecode.cc amd_custom_op_util.cc amd_int4_gemv_op.cc amd_kv_ops.cc)
target_include_directories(litert_amd_hal PUBLIC ${AMD_INCLUDES})
# Optional GPU code objects of the custom operators (LITERT_AMD_INT4_GEMV and the other opt-in flags in
# README.md). They are not in this repository; without them the generic MIGraphX lowering is used.
set(AMD_KERNEL_DIR "" CACHE PATH
  "Directory with amd_int4_gemv_hsaco.inc and amd_kv_ops_hsaco.inc (optional)")
if(AMD_KERNEL_DIR)
  foreach(_inc IN ITEMS amd_int4_gemv_hsaco.inc amd_kv_ops_hsaco.inc)
    if(NOT EXISTS "${AMD_KERNEL_DIR}/${_inc}")
      message(FATAL_ERROR "AMD_KERNEL_DIR is set but ${AMD_KERNEL_DIR}/${_inc} does not exist")
    endif()
  endforeach()
  target_include_directories(litert_amd_hal PRIVATE "${AMD_KERNEL_DIR}")
  target_compile_definitions(litert_amd_hal PRIVATE AMD_HAS_CUSTOM_KERNELS)
endif()
target_link_libraries(litert_amd_hal PUBLIC ${AMD_ABSL_LIBS} ${CMAKE_DL_LIBS})
target_compile_options(litert_amd_hal PRIVATE ${AMD_WARNINGS})
set_target_properties(litert_amd_hal PROPERTIES
  POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)

# LiteRT's logger and the helpers that take the host's minimum log severity. As in the other
# vendors, each library carries its own copy; the export script below keeps the symbols private.
add_library(litert_amd_logging STATIC
  "${AMD_LITERT_ROOT}/litert/c/internal/litert_logging.cc"
  "${AMD_LITERT_ROOT}/litert/c/internal/litert_logging_helper_with_compiler_context.cc"
  "${AMD_LITERT_ROOT}/litert/c/internal/litert_logging_helper_with_runtime_context.cc")
target_include_directories(litert_amd_logging PUBLIC ${AMD_INCLUDES})
target_link_libraries(litert_amd_logging PUBLIC ${AMD_ABSL_LIBS})
if(ANDROID)
  target_link_libraries(litert_amd_logging PUBLIC log)
endif()
set_target_properties(litert_amd_logging PROPERTIES
  POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)

function(_amd_vendor_dso target output_name)
  target_link_libraries(${target} PRIVATE litert_amd_hal litert_amd_logging)
  target_compile_options(${target} PRIVATE ${AMD_WARNINGS})
  set_target_properties(${target} PROPERTIES
    OUTPUT_NAME ${output_name}
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)
  _amd_set_out_dir(${target})
  if(UNIX AND NOT APPLE)
    # Same script Bazel applies with export_litert_only: only the QueryInterface symbols stay visible.
    target_link_options(${target} PRIVATE
      "-Wl,--version-script=${AMD_EXPORT_LDS}" "-Wl,-soname,lib${output_name}.so")
  endif()
  if(ANDROID)
    target_link_options(${target} PRIVATE
      "-Wl,-z,max-page-size=16384" "-Wl,-z,common-page-size=16384")
  endif()
endfunction()

add_library(dispatch_api_AMD_so SHARED dispatch/dispatch_api.cc)
_amd_vendor_dso(dispatch_api_AMD_so LiteRtDispatch_AMD)

add_library(compiler_plugin_AMD_so SHARED
  compiler/compiler_plugin.cc compiler/amd_lowering.cc)
_amd_vendor_dso(compiler_plugin_AMD_so LiteRtCompilerPlugin_AMD)
# The plugin uses LITERT_RETURN_IF_ERROR / LITERT_ASSIGN_OR_RETURN; the Abseil-free flavour of
# those headers keeps this target free of Abseil's status libraries.
target_compile_definitions(compiler_plugin_AMD_so PRIVATE LITERT_NO_ABSL)

if(AMD_BUILD_TESTS)
  if(AMD_STANDALONE)
    enable_testing()
  endif()
  add_subdirectory(tests)
endif()
