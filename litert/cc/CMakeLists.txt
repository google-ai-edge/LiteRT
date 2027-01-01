# Copyright 2025 Google LLC.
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
#
# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
#

# LiteRT C++ API
cmake_minimum_required(VERSION 3.20)

set(LITERT_CC_PUBLIC_HEADERS
    litert_any.h
    litert_api_types.h
    litert_buffer_ref.h
    litert_common.h
    litert_compiled_model.h
    litert_custom_op_kernel.h
    litert_element_type.h
    litert_environment_options.h
    litert_environment.h
    litert_event.h
    litert_expected.h
    litert_layout.h
    litert_macros.h
    litert_model_types.h
    litert_opaque_options.h
    litert_options.h
    litert_profiler.h
    litert_ranked_tensor_type.h
    litert_string_util.h
    litert_tensor_buffer_requirements.h
    litert_tensor_buffer_types.h
    litert_tensor_buffer.h
    options/litert_apple_coreai_options.h
    options/litert_arm_vulkan_ml_options.h
    options/litert_compiler_options.h
    options/litert_concrete_options_base.h
    options/litert_cpu_options.h
    options/litert_google_tensor_options.h
    options/litert_gpu_options.h
    options/litert_intel_openvino_options.h
    options/litert_magic_number_options.h
    options/litert_mediatek_options.h
    options/litert_qualcomm_options.h
    options/litert_runtime_options.h
    options/litert_samsung_options.h
    options/litert_webnn_options.h
    options/litert_weight_streaming_options.h
)

set(LITERT_CC_REQUIRED_INTERNAL_HEADERS
    internal/litert_c_types_printing.h
    internal/litert_consts.h
    internal/litert_detail.h
    internal/litert_handle.h
    internal/litert_logging.h
    internal/litert_numerics.h
    internal/litert_op_options.h
    internal/litert_platform_support.h
    internal/litert_rng.h
    internal/litert_runtime_proxy.h
    internal/litert_shared_library.h
    internal/litert_source_location.h
    internal/litert_tensor_buffer_utils.h
    internal/litert_tfl_types.h
    internal/litert_tflite_error_status_builder.h
    internal/scoped_file.h
    internal/scoped_weight_source.h
)

file(GLOB LITERT_CC_DISCOVERED_PUBLIC_HEADERS
    RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
    CONFIGURE_DEPENDS
    "*.h"
    "options/*.h"
)
# litert_model.h is a transitional forwarding header to internal/litert_model.h.
list(REMOVE_ITEM LITERT_CC_DISCOVERED_PUBLIC_HEADERS "litert_model.h")
list(SORT LITERT_CC_DISCOVERED_PUBLIC_HEADERS)
set(_litert_cc_expected_public_headers ${LITERT_CC_PUBLIC_HEADERS})
list(SORT _litert_cc_expected_public_headers)
if(NOT LITERT_CC_DISCOVERED_PUBLIC_HEADERS STREQUAL _litert_cc_expected_public_headers)
    message(FATAL_ERROR
        "litert/cc public header manifest is out of sync.\n"
        "Discovered:\n  ${LITERT_CC_DISCOVERED_PUBLIC_HEADERS}\n"
        "Expected:\n  ${_litert_cc_expected_public_headers}\n"
        "Update litert/cc/CMakeLists.txt.")
endif()

file(GLOB LITERT_CC_DISCOVERED_PUBLIC_SOURCES
    RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
    CONFIGURE_DEPENDS
    "*.cc"
    "options/*.cc"
)
list(FILTER LITERT_CC_DISCOVERED_PUBLIC_SOURCES EXCLUDE REGEX "_test\\.cc$")
if(LITERT_CC_DISCOVERED_PUBLIC_SOURCES)
    message(FATAL_ERROR
        "litert/cc wrapper sources should be header-only.\n"
        "Discovered implementation sources:\n  ${LITERT_CC_DISCOVERED_PUBLIC_SOURCES}\n"
        "Update litert/cc/CMakeLists.txt.")
endif()

set(LITERT_CC_HEADERS
    ${LITERT_CC_REQUIRED_INTERNAL_HEADERS}
    ${LITERT_CC_PUBLIC_HEADERS}
)

# Core C++ API library
# Kept as a STATIC library over an empty source file: the LiteRT-LM CMake build
# links cc/liblitert_cc_api.a by path. Header-only consumers can use
# litert_cc_api_headers.
add_library(litert_cc_api STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/../c/empty.cc
)

target_include_directories(litert_cc_api
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/..>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../..>
        $<BUILD_INTERFACE:${TFLITE_SOURCE_DIR}>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(litert_cc_api
    PUBLIC
        absl::status
        absl::statusor
        absl::span
        absl::strings
        absl::log
        absl::die_if_null
    PRIVATE
        litert_c_api
        litert_c_options
)

# Set PUBLIC_HEADER property for proper installation
set_target_properties(litert_cc_api PROPERTIES
    PUBLIC_HEADER "${LITERT_CC_HEADERS}"
)

# Header-only C++ API usage requirements for consumers that want to compile
# against the C++ wrappers while resolving symbols from the LiteRT runtime
# shared library.
add_library(litert_cc_api_headers INTERFACE)

set(_LITERT_CC_API_HEADER_INCLUDE_DIRS
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/..>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../..>
    $<BUILD_INTERFACE:${LITERT_GENERATED_INCLUDE_DIR}>
    $<BUILD_INTERFACE:${TFLITE_SOURCE_DIR}>
    $<BUILD_INTERFACE:${CMAKE_BINARY_DIR}/opencl_headers>
)

target_include_directories(litert_cc_api_headers
    INTERFACE
        ${_LITERT_CC_API_HEADER_INCLUDE_DIRS}
)

target_compile_features(litert_cc_api_headers INTERFACE cxx_std_20)

target_link_libraries(litert_cc_api_headers
    INTERFACE
        absl::any_invocable
        absl::cleanup
        absl::flat_hash_map
        absl::status
        absl::statusor
        absl::span
        absl::str_format
        absl::strings
        absl::log
        absl::die_if_null
)

add_library(litert_cc_api_no_absl_headers INTERFACE)

target_include_directories(litert_cc_api_no_absl_headers
    INTERFACE
        ${_LITERT_CC_API_HEADER_INCLUDE_DIRS}
)

target_compile_definitions(litert_cc_api_no_absl_headers
    INTERFACE
        LITERT_NO_ABSL
)

target_compile_features(litert_cc_api_no_absl_headers INTERFACE cxx_std_20)

# C helpers that the C++ API calls but libLiteRt.so doesn't export (logging,
# status string, API version and layout). See
# litert/build_common/export_litert_runtime_cmake_linux.lds. As in the Bazel
# and cc_sdk builds, consumers of the dynamic runtime link these statically.
#
# Keep this library Abseil-free at link time: it's also used by the no-Abseil
# C++ API. Abseil headers are only needed to compile litert_logging.cc, which
# uses absl::string_view (an alias of std::string_view).
add_library(litert_c_api_dynamic_runtime_helpers STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/../c/litert_common.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/../c/litert_layout.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/../c/internal/litert_logging.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/../c/internal/litert_runtime_builtin.cc
)

set_target_properties(litert_c_api_dynamic_runtime_helpers PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(litert_c_api_dynamic_runtime_helpers
    PRIVATE
        ${_LITERT_CC_API_HEADER_INCLUDE_DIRS}
        $<TARGET_PROPERTY:absl::strings,INTERFACE_INCLUDE_DIRECTORIES>
)

target_compile_features(litert_c_api_dynamic_runtime_helpers PRIVATE cxx_std_20)

if(LITERT_PLATFORM_ANDROID)
    target_link_libraries(litert_c_api_dynamic_runtime_helpers PUBLIC ${LOG_LIB})
endif()

add_library(litert_cc_api_with_dynamic_runtime INTERFACE)

target_link_libraries(litert_cc_api_with_dynamic_runtime
    INTERFACE
        litert_cc_api_headers
        litert_c_api_dynamic_runtime_helpers
        litert_runtime_c_api_shared_lib
)

add_library(litert_cc_api_no_absl_with_dynamic_runtime INTERFACE)

target_link_libraries(litert_cc_api_no_absl_with_dynamic_runtime
    INTERFACE
        litert_cc_api_no_absl_headers
        litert_c_api_dynamic_runtime_helpers
        litert_runtime_c_api_shared_lib
)

# Also copy headers to build directory for local testing convenience
foreach(header ${LITERT_CC_HEADERS})
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${header})
        configure_file(${header} ${CMAKE_CURRENT_BINARY_DIR}/include/litert/cc/${header} COPYONLY)
    endif()
endforeach()

# Add subdirectories
add_subdirectory(internal)
add_subdirectory(options)
