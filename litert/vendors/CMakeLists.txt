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

cmake_minimum_required(VERSION 3.20)
include(CheckIncludeFileCXX)
include(FetchContent)

set(NEUROPILOT_HEADERS_DIR "" CACHE PATH "Path to pre-downloaded NeuroPilot headers (root containing neuron/api)")
set(QAIRT_HEADERS_DIR "" CACHE PATH "Path to pre-downloaded QAIRT/QNN headers (root containing Qnn*.h)")
set(LITECORE_HEADERS_DIR "" CACHE PATH "Path to Samsung AI LiteCore headers (root containing graph_wrapper_api.h)")
set(ARM_VULKAN_ML_VULKAN_HEADERS_DIR "" CACHE PATH "Path to Vulkan-Headers >= 1.4.349 include directory (containing vulkan/vulkan_core.h)")

option(LITERT_ENABLE_ALL_VENDORS "Enable all available NPU vendors by default" ON)
option(LITERT_ENABLE_GOOGLE_TENSOR "Enable Google Tensor dispatch build" ${LITERT_ENABLE_ALL_VENDORS})
option(LITERT_ENABLE_MEDIATEK "Enable MediaTek NPU build" ${LITERT_ENABLE_ALL_VENDORS})
option(LITERT_ENABLE_OPENVINO "Enable Intel OpenVINO dispatch build" ${LITERT_ENABLE_ALL_VENDORS})
option(LITERT_ENABLE_ARM_VULKAN_ML "Enable Arm ML extensions for Vulkan dispatch build" ${LITERT_ENABLE_ALL_VENDORS})
option(LITERT_ENABLE_QUALCOMM "Enable Qualcomm dispatch build (requires QNN SDK headers/libs)" ${LITERT_ENABLE_ALL_VENDORS})
option(LITERT_ENABLE_SAMSUNG "Enable Samsung NPU build" ${LITERT_ENABLE_ALL_VENDORS})
option(LITERT_ENABLE_BROADCOM "Enable Broadcom BNE build" ${LITERT_ENABLE_ALL_VENDORS})
option(LITERT_ENABLE_AMD "Enable AMD (MIGraphX) dispatch and compiler plugin build" OFF)

if(LITERT_ENABLE_MEDIATEK AND NOT NEUROPILOT_HEADERS_DIR)
  if(NOT NEUROPILOT_HEADERS_URL AND NOT NEUROPILOT_GIT_REPO)
    set(NEUROPILOT_HEADERS_URL "https://s3.ap-southeast-1.amazonaws.com/mediatek.neuropilot.com/66f2c33a-2005-4f0b-afef-2053c8654e4f.gz")
  endif()
  if(NEUROPILOT_HEADERS_URL OR NEUROPILOT_GIT_REPO)
    if(NEUROPILOT_HEADERS_URL)
      FetchContent_Declare(neuro_pilot
        URL ${NEUROPILOT_HEADERS_URL}
      )
    else()
      FetchContent_Declare(neuro_pilot
        GIT_REPOSITORY ${NEUROPILOT_GIT_REPO}
        GIT_TAG        ${NEUROPILOT_GIT_TAG}
      )
    endif()
    FetchContent_MakeAvailable(neuro_pilot)
    set(NEUROPILOT_HEADERS_DIR ${neuro_pilot_SOURCE_DIR})
    set(_np_candidates)
    list(APPEND _np_candidates
      "${NEUROPILOT_HEADERS_DIR}/${NEUROPILOT_HEADERS_SUBDIR}"
      "${NEUROPILOT_HEADERS_DIR}/v8_latest/host/include"
      "${NEUROPILOT_HEADERS_DIR}/v9_latest/host/include"
      "${NEUROPILOT_HEADERS_DIR}/v7_latest/host/include"
      "${NEUROPILOT_HEADERS_DIR}/v8_0_8/host/include"
      "${NEUROPILOT_HEADERS_DIR}/host/include"
      "${NEUROPILOT_HEADERS_DIR}/include"
    )
    foreach(_cand IN LISTS _np_candidates)
      if(_cand AND EXISTS "${_cand}/neuron/api/NeuronAdapter.h")
        set(NEUROPILOT_HEADERS_DIR "${_cand}")
        break()
      endif()
    endforeach()
    message(STATUS "NeuroPilot headers at: ${NEUROPILOT_HEADERS_DIR}")
  endif()
endif()

# LINT.IfChange(qairt_headers_dir)
if(LITERT_ENABLE_QUALCOMM AND NOT QAIRT_HEADERS_DIR)
  if(NOT QAIRT_HEADERS_URL AND NOT QAIRT_GIT_REPO)
    set(QAIRT_HEADERS_URL "https://softwarecenter.qualcomm.com/api/download/software/sdks/Qualcomm_AI_Runtime_Community/All/2.53.0.261127/v2.53.0.261127.zip")
    set(QAIRT_HEADERS_SUBDIR "qairt/2.53.0.261127")
  endif()
  if(QAIRT_HEADERS_URL)
    set(_qnn_archive "${CMAKE_BINARY_DIR}/_deps/qnn_headers.zip")
    file(DOWNLOAD "${QAIRT_HEADERS_URL}" "${_qnn_archive}" SHOW_PROGRESS)
    set(_qnn_extract_dir "${CMAKE_BINARY_DIR}/_deps/qnn_headers")
    file(MAKE_DIRECTORY "${_qnn_extract_dir}")
    file(ARCHIVE_EXTRACT INPUT "${_qnn_archive}" DESTINATION "${_qnn_extract_dir}")
    set(QAIRT_HEADERS_DIR "${_qnn_extract_dir}")
  elseif(QAIRT_GIT_REPO)
    FetchContent_Declare(qairt_headers GIT_REPOSITORY ${QAIRT_GIT_REPO} GIT_TAG ${QAIRT_GIT_TAG})
    FetchContent_MakeAvailable(qairt_headers)
    set(QAIRT_HEADERS_DIR ${qairt_headers_SOURCE_DIR})
  endif()
  if(QAIRT_HEADERS_SUBDIR)
    set(QAIRT_HEADERS_DIR ${QAIRT_HEADERS_DIR}/${QAIRT_HEADERS_SUBDIR})
  endif()
  set(_qnn_candidates)
  list(APPEND _qnn_candidates
    "${QAIRT_HEADERS_DIR}/include"
    "${QAIRT_HEADERS_DIR}"
  )
  foreach(_cand IN LISTS _qnn_candidates)
    if(_cand AND EXISTS "${_cand}/QnnCommon.h")
      set(QAIRT_HEADERS_DIR "${_cand}")
      break()
    elseif(_cand AND EXISTS "${_cand}/QNN/QnnCommon.h")
      set(QAIRT_HEADERS_DIR "${_cand}/QNN")
      break()
    endif()
  endforeach()
  message(STATUS "QAIRT/QNN headers at: ${QAIRT_HEADERS_DIR}")
endif()

# LINT.ThenChange(
#     ../../opensource_only/ci/tools/python/vendor_sdk/qualcomm/setup.py:wheel_qairt_sdk_version,
#     ../google/npu_runtime_libraries/fetch_qualcomm_library.sh:fetch_qairt_sdk_version,
#     ../google/npu_runtime_libraries/fetch_qualcomm_library_jit.sh:fetch_qairt_sdk_version,
# )

# LINT.IfChange(litecore_headers_dir)
if(LITERT_ENABLE_SAMSUNG AND NOT LITECORE_HEADERS_DIR)
  # Check if local headers exist in the repository
  set(_local_exynos_headers "${CMAKE_CURRENT_SOURCE_DIR}/../../exynos/v1_1_0/include")
  if(EXISTS "${_local_exynos_headers}/graph_wrapper_api.h")
    set(LITECORE_HEADERS_DIR "${_local_exynos_headers}")
    message(STATUS "Using local Samsung AI LiteCore headers: ${LITECORE_HEADERS_DIR}")
  endif()
endif()

if(LITERT_ENABLE_SAMSUNG AND NOT LITECORE_HEADERS_DIR)
  if(NOT LITECORE_HEADERS_URL AND NOT LITECORE_GIT_REPO)
    set(LITECORE_HEADERS_URL "https://soc-developer.semiconductor.samsung.com/api/v1/resource/download-file/ai-litecore-ubuntu2404-v1.2.0.tar.gz")
  endif()
  if(LITECORE_HEADERS_URL)
    set(_litecore_archive "${CMAKE_BINARY_DIR}/_deps/litecore_headers.tar.gz")
    file(DOWNLOAD "${LITECORE_HEADERS_URL}" "${_litecore_archive}" SHOW_PROGRESS STATUS _litecore_dl_status)
    list(GET _litecore_dl_status 0 _litecore_dl_code)
    set(_litecore_extract_dir "${CMAKE_BINARY_DIR}/_deps/litecore_headers")
    file(MAKE_DIRECTORY "${_litecore_extract_dir}")
    set(_litecore_extract_res 1)
    if(_litecore_dl_code EQUAL 0)
      execute_process(
        COMMAND "${CMAKE_COMMAND}" -E tar xzf "${_litecore_archive}"
        WORKING_DIRECTORY "${_litecore_extract_dir}"
        RESULT_VARIABLE _litecore_extract_res
        OUTPUT_QUIET ERROR_QUIET
      )
    endif()
    if(_litecore_extract_res EQUAL 0)
      set(LITECORE_HEADERS_DIR "${_litecore_extract_dir}")
    else()
      message(WARNING "Failed to download or extract Samsung AI LiteCore headers from ${LITECORE_HEADERS_URL}; skipping Samsung NPU build.")
    endif()
  elseif(LITECORE_GIT_REPO)
    FetchContent_Declare(litecore_headers GIT_REPOSITORY ${LITECORE_GIT_REPO} GIT_TAG ${LITECORE_GIT_TAG})
    FetchContent_MakeAvailable(litecore_headers)
    set(LITECORE_HEADERS_DIR ${litecore_headers_SOURCE_DIR})
  endif()
  if(LITECORE_HEADERS_DIR AND LITECORE_HEADERS_SUBDIR)
    set(LITECORE_HEADERS_DIR ${LITECORE_HEADERS_DIR}/${LITECORE_HEADERS_SUBDIR})
  endif()
  set(_litecore_candidates)
  list(APPEND _litecore_candidates
    "${LITECORE_HEADERS_DIR}/exynos-ai-litecore-v1.2.0/include"
    "${LITECORE_HEADERS_DIR}/exynos-ai-litecore-v1.1.0/include"
    "${LITECORE_HEADERS_DIR}/include"
    "${LITECORE_HEADERS_DIR}"
  )
  foreach(_cand IN LISTS _litecore_candidates)
    if(_cand AND EXISTS "${_cand}/graph_wrapper_api.h")
      set(LITECORE_HEADERS_DIR "${_cand}")
      break()
    endif()
  endforeach()
  if(LITECORE_HEADERS_DIR AND EXISTS "${LITECORE_HEADERS_DIR}/graph_wrapper_api.h")
    message(STATUS "Samsung AI LiteCore headers at: ${LITECORE_HEADERS_DIR}")
  else()
    set(LITECORE_HEADERS_DIR "")
  endif()
endif()


if(NEUROPILOT_HEADERS_DIR)
  list(APPEND CMAKE_REQUIRED_INCLUDES ${NEUROPILOT_HEADERS_DIR})
endif()
if(QAIRT_HEADERS_DIR)
  list(APPEND CMAKE_REQUIRED_INCLUDES ${QAIRT_HEADERS_DIR})
endif()
if(LITECORE_HEADERS_DIR)
  list(APPEND CMAKE_REQUIRED_INCLUDES ${LITECORE_HEADERS_DIR})
endif()


function(_litert_add_dispatch_so VENDOR DIR OUTPUT_BASENAME)
  set(SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/${DIR}")
  if(NOT EXISTS "${SRC_DIR}/dispatch_api.cc")
    message(STATUS "Skipping ${VENDOR} dispatch: ${SRC_DIR}/dispatch_api.cc not found")
    return()
  endif()

  file(GLOB DISPATCH_SRCS
    "${SRC_DIR}/dispatch_api.cc"
    "${SRC_DIR}/*dispatch_device_context.cc"
    "${SRC_DIR}/*dispatch_graph.cc"
    "${SRC_DIR}/*dispatch_invocation_context.cc"
    "${SRC_DIR}/sb_api_late_binding.cc"
    "${SRC_DIR}/device_context.cc"
    "${SRC_DIR}/invocation_context.cc"
  )

  if(VENDOR STREQUAL "GoogleTensor")
    list(APPEND DISPATCH_SRCS
      "${SRC_DIR}/dispatch_api_config.cc"
      "${SRC_DIR}/dispatch_api_utils.cc"
    )
  endif()

  if(VENDOR STREQUAL "MediaTek")
    set(FLATC_EXECUTABLE "")

    if(TFLITE_HOST_TOOLS_DIR AND EXISTS "${TFLITE_HOST_TOOLS_DIR}/flatc")
      set(FLATC_EXECUTABLE "${TFLITE_HOST_TOOLS_DIR}/flatc")
    elseif(TFLITE_BUILD_DIR AND EXISTS "${TFLITE_BUILD_DIR}/host_flatc/_deps/flatbuffers-build/flatc")
      set(FLATC_EXECUTABLE "${TFLITE_BUILD_DIR}/host_flatc/_deps/flatbuffers-build/flatc")
    endif()

    if(NOT FLATC_EXECUTABLE)
      find_program(FLATC_EXECUTABLE NAMES flatc)
    endif()
    if(NOT FLATC_EXECUTABLE)
      message(STATUS "flatc not found in PATH; fetching FlatBuffers to build flatc")
      FetchContent_Declare(flatbuffers
        GIT_REPOSITORY https://github.com/google/flatbuffers.git
        GIT_TAG v25.9.23
      )
      set(FLATBUFFERS_BUILD_TESTS OFF CACHE BOOL "" FORCE)
      FetchContent_MakeAvailable(flatbuffers)
      if(NOT TARGET flatc)
        message(FATAL_ERROR "FlatBuffers 'flatc' target not available after fetch")
      endif()
      set(FLATC_EXECUTABLE $<TARGET_FILE:flatc>)
    endif()
    set(_mtk_gen_dir "${CMAKE_CURRENT_BINARY_DIR}/generated/include/litert/vendors/mediatek/schema")
    file(MAKE_DIRECTORY "${_mtk_gen_dir}")
    set(_mtk_schema "${CMAKE_CURRENT_SOURCE_DIR}/mediatek/schema/neuron_schema.fbs")
    set(_mtk_gen_hdr "${_mtk_gen_dir}/neuron_schema_generated.h")
    add_custom_command(
      OUTPUT "${_mtk_gen_hdr}"
      COMMAND ${FLATC_EXECUTABLE} --cpp -o "${_mtk_gen_dir}" "${_mtk_schema}"
      DEPENDS "${_mtk_schema}"
      COMMENT "Generating MediaTek neuron_schema_generated.h with flatc"
      VERBATIM)
    add_custom_target(mediatek_schema_gen DEPENDS "${_mtk_gen_hdr}")
    list(APPEND DISPATCH_SRCS
      "${CMAKE_CURRENT_SOURCE_DIR}/mediatek/neuron_adapter_api.cc"
      "${SRC_DIR}/file_backed_pages.cc"
    )
  endif()

  if(VENDOR STREQUAL "Qualcomm")
    list(APPEND DISPATCH_SRCS
      "${CMAKE_CURRENT_SOURCE_DIR}/qualcomm/qnn_manager.cc"
      "${CMAKE_CURRENT_SOURCE_DIR}/qualcomm/context_binary_info.cc"
      "${CMAKE_CURRENT_SOURCE_DIR}/qualcomm/core/common.cc"
      "${CMAKE_CURRENT_SOURCE_DIR}/qualcomm/core/utils/miscs.cc"
      "${CMAKE_CURRENT_SOURCE_DIR}/qualcomm/core/backends/backend_factory.cc"
      "${CMAKE_CURRENT_SOURCE_DIR}/qualcomm/core/backends/qnn_backend.cc"
      "${CMAKE_CURRENT_SOURCE_DIR}/qualcomm/core/backends/gpu_backend.cc"
      "${CMAKE_CURRENT_SOURCE_DIR}/qualcomm/core/backends/dsp_backend.cc"
      "${CMAKE_CURRENT_SOURCE_DIR}/qualcomm/core/backends/htp_backend.cc"
      "${CMAKE_CURRENT_SOURCE_DIR}/qualcomm/core/backends/ir_backend.cc"
      "${CMAKE_CURRENT_SOURCE_DIR}/qualcomm/core/wrappers/quantize_params_wrapper.cc"
      "${CMAKE_CURRENT_SOURCE_DIR}/qualcomm/core/wrappers/tensor_wrapper.cc"
      "${CMAKE_CURRENT_SOURCE_DIR}/qualcomm/core/wrappers/param_wrapper.cc"
      "${CMAKE_CURRENT_SOURCE_DIR}/qualcomm/core/wrappers/op_wrapper.cc"
    )
    if(CMAKE_SYSTEM_NAME STREQUAL "Android")
      list(APPEND DISPATCH_SRCS "${CMAKE_CURRENT_SOURCE_DIR}/qualcomm/core/utils/log_android.cc")
    else()
      list(APPEND DISPATCH_SRCS "${CMAKE_CURRENT_SOURCE_DIR}/qualcomm/core/utils/log_default.cc")
    endif()
  endif()

  if(VENDOR STREQUAL "Samsung")
    list(APPEND DISPATCH_SRCS
      "${CMAKE_CURRENT_SOURCE_DIR}/samsung/ai_litecore_manager.cc"
      "${CMAKE_CURRENT_SOURCE_DIR}/samsung/soc_model.cc"
    )
  endif()

  if(VENDOR STREQUAL "ArmVulkanML")
    list(APPEND DISPATCH_SRCS
      "${SRC_DIR}/device_capabilities.cc"
      "${SRC_DIR}/external_buffer.cc"
      "${SRC_DIR}/tensor_capabilities.cc"
      "${SRC_DIR}/vulkan_invocation.cc"
      "${SRC_DIR}/vulkan_validation.cc"
    )
  endif()

  set(TGT "dispatch_api_${VENDOR}_so")
  add_library(${TGT} SHARED ${DISPATCH_SRCS})
  if(VENDOR STREQUAL "ArmVulkanML")
    if(ARM_VULKAN_ML_VULKAN_HEADERS_DIR)
      target_include_directories(${TGT} BEFORE PRIVATE "${ARM_VULKAN_ML_VULKAN_HEADERS_DIR}")
    endif()
    target_compile_options(${TGT} PRIVATE -fno-exceptions)
    target_link_libraries(${TGT} PRIVATE absl::synchronization absl::time ${CMAKE_DL_LIBS})
    if(CMAKE_SYSTEM_NAME STREQUAL "Android")
      target_link_libraries(${TGT} PRIVATE android)
    endif()
  endif()
  if(VENDOR STREQUAL "MediaTek")
    add_dependencies(${TGT} mediatek_schema_gen)
    target_include_directories(${TGT} PUBLIC "${CMAKE_CURRENT_BINARY_DIR}/generated/include")
  endif()
  target_include_directories(${TGT}
    PUBLIC
      $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}>
      $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/..>
      $<BUILD_INTERFACE:${TFLITE_SOURCE_DIR}>
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/${DIR}>
      $<$<BOOL:${NEUROPILOT_HEADERS_DIR}>:${NEUROPILOT_HEADERS_DIR}>
      $<$<BOOL:${QAIRT_HEADERS_DIR}>:${QAIRT_HEADERS_DIR}>
      $<$<BOOL:${LITECORE_HEADERS_DIR}>:${LITECORE_HEADERS_DIR}>
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/qualcomm>
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/qualcomm/core>
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/qualcomm/core/utils>
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/qualcomm/core/wrappers>
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/qualcomm/core/backends>
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/qualcomm/core/schema>
  )
  target_link_libraries(${TGT}
    PUBLIC
      litert_runtime_c_api_static
      absl::algorithm
      absl::base
      absl::cleanup
      absl::flat_hash_map
      absl::flat_hash_set
      absl::str_format
      absl::strings
      absl::string_view
      absl::span
      absl::status
      absl::statusor)
  if(CMAKE_SYSTEM_NAME STREQUAL "Android")
    target_link_libraries(${TGT} PRIVATE log)
  endif()
  set_target_properties(${TGT} PROPERTIES
    OUTPUT_NAME "LiteRtDispatch_${OUTPUT_BASENAME}"
    POSITION_INDEPENDENT_CODE ON
  )

  if(UNIX AND NOT APPLE)
    target_link_options(${TGT} PRIVATE "-Wl,-soname=libLiteRtDispatch_${OUTPUT_BASENAME}.so")
  endif()
endfunction()

# Google Tensor
if(LITERT_ENABLE_GOOGLE_TENSOR)
  set(GOOGLE_TENSOR_SB_API_HEADER "${CMAKE_CURRENT_SOURCE_DIR}/google_tensor/dispatch/sb_api.h")
  if(EXISTS "${GOOGLE_TENSOR_SB_API_HEADER}")
    _litert_add_dispatch_so(GoogleTensor "google_tensor/dispatch" "GoogleTensor")
  else()
    message(STATUS "Skipping Google Tensor dispatch: sb_api.h not found")
  endif()
else()
  message(STATUS "Skipping Google Tensor dispatch: LITERT_ENABLE_GOOGLE_TENSOR is OFF")
endif()
# MediaTek
if(LITERT_ENABLE_MEDIATEK)
  check_include_file_cxx("neuron/api/NeuronAdapter.h" HAVE_MEDIATEK_NEURON_HDR)
  if(NEUROPILOT_HEADERS_DIR AND EXISTS "${NEUROPILOT_HEADERS_DIR}/neuron/api/NeuronAdapter.h")
    set(HAVE_MEDIATEK_NEURON_HDR TRUE)
  endif()
  if(HAVE_MEDIATEK_NEURON_HDR)
    _litert_add_dispatch_so(MediaTek "mediatek/dispatch" "MediaTek")
  else()
    message(STATUS "Skipping MediaTek dispatch: neuron/api/NeuronAdapter.h not found")
  endif()
else()
  message(STATUS "Skipping MediaTek dispatch: LITERT_ENABLE_MEDIATEK is OFF")
endif()
# Intel OpenVINO
if(LITERT_ENABLE_OPENVINO)
  check_include_file_cxx("openvino/openvino.hpp" HAVE_OPENVINO_HDR)
  if(HAVE_OPENVINO_HDR)
    _litert_add_dispatch_so(OpenVINO "intel_openvino/dispatch" "OpenVINO")
  else()
    message(STATUS "Skipping OpenVINO dispatch: openvino/openvino.hpp not found")
  endif()
else()
  message(STATUS "Skipping OpenVINO dispatch: LITERT_ENABLE_OPENVINO is OFF")
endif()

# Arm ML extensions for Vulkan
if(LITERT_ENABLE_ARM_VULKAN_ML)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/arm_vulkan_ml/dispatch/dispatch_api.cc")
    if(NOT ARM_VULKAN_ML_VULKAN_HEADERS_DIR)
      set(_arm_vk_headers_url "https://github.com/KhronosGroup/Vulkan-Headers/archive/refs/tags/v1.4.349.tar.gz")
      set(_arm_vk_headers_sha256 "d7b84712f8469657baa37a436d1a23efbf0a6354fc8835b6758ef036e15dcc14")
      set(_arm_vk_extract_dir "${CMAKE_BINARY_DIR}/_deps/arm_vulkan_ml_vulkan_headers")
      set(_arm_vk_inc_dir "${_arm_vk_extract_dir}/Vulkan-Headers-1.4.349/include")
      if(NOT EXISTS "${_arm_vk_inc_dir}/vulkan/vulkan_core.h")
        set(_arm_vk_archive "${CMAKE_BINARY_DIR}/_deps/arm_vulkan_ml_vulkan_headers-v1.4.349.tar.gz")
        file(DOWNLOAD "${_arm_vk_headers_url}" "${_arm_vk_archive}"
          EXPECTED_HASH SHA256=${_arm_vk_headers_sha256}
          SHOW_PROGRESS
          STATUS _arm_vk_dl_status
        )
        list(GET _arm_vk_dl_status 0 _arm_vk_dl_code)
        if(_arm_vk_dl_code EQUAL 0)
          file(MAKE_DIRECTORY "${_arm_vk_extract_dir}")
          file(ARCHIVE_EXTRACT INPUT "${_arm_vk_archive}" DESTINATION "${_arm_vk_extract_dir}")
        else()
          message(WARNING "Failed to download Vulkan-Headers v1.4.349 from ${_arm_vk_headers_url}; skipping Arm Vulkan ML dispatch build.")
        endif()
      endif()
      if(EXISTS "${_arm_vk_inc_dir}/vulkan/vulkan_core.h")
        set(ARM_VULKAN_ML_VULKAN_HEADERS_DIR "${_arm_vk_inc_dir}")
      endif()
    elseif(EXISTS "${ARM_VULKAN_ML_VULKAN_HEADERS_DIR}/include/vulkan/vulkan_core.h")
      set(ARM_VULKAN_ML_VULKAN_HEADERS_DIR "${ARM_VULKAN_ML_VULKAN_HEADERS_DIR}/include")
    endif()
    if(ARM_VULKAN_ML_VULKAN_HEADERS_DIR AND EXISTS "${ARM_VULKAN_ML_VULKAN_HEADERS_DIR}/vulkan/vulkan_core.h")
      message(STATUS "Arm Vulkan ML headers at: ${ARM_VULKAN_ML_VULKAN_HEADERS_DIR}")
      _litert_add_dispatch_so(ArmVulkanML "arm_vulkan_ml/dispatch" "ArmVulkanML")
    else()
      message(STATUS "Skipping Arm ML extensions for Vulkan dispatch: Vulkan-Headers >= 1.4.349 not available")
    endif()
  else()
    message(STATUS "Skipping Arm ML extensions for Vulkan dispatch: arm_vulkan_ml/dispatch/dispatch_api.cc not found")
  endif()
else()
  message(STATUS "Skipping Arm ML extensions for Vulkan dispatch: LITERT_ENABLE_ARM_VULKAN_ML is OFF")
endif()

# Qualcomm
if(LITERT_ENABLE_QUALCOMM AND QAIRT_HEADERS_DIR)
  # Use modular CMake structure for Qualcomm
  add_subdirectory(qualcomm)
else()
  message(STATUS "Skipping Qualcomm dispatch: LITERT_ENABLE_QUALCOMM is OFF or QAIRT_HEADERS_DIR not set")
endif()

# Samsung
if(LITERT_ENABLE_SAMSUNG AND LITECORE_HEADERS_DIR)
  # Use modular CMake structure for Samsung
  add_subdirectory(samsung)
else()
  message(STATUS "Skipping Samsung dispatch: LITERT_ENABLE_SAMSUNG is OFF or LITECORE_HEADERS_DIR not set")
endif()

# Broadcom
if(LITERT_ENABLE_BROADCOM)
  if(NOT BSTORM_CORE_SOURCE_DIR)
    set(_BSTORM_CORE_CHECK "${CMAKE_CURRENT_SOURCE_DIR}/../../../bstorm/core")
  else()
    set(_BSTORM_CORE_CHECK "${BSTORM_CORE_SOURCE_DIR}")
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/broadcom/CMakeLists.txt" AND EXISTS "${_BSTORM_CORE_CHECK}/CMakeLists.txt")
    add_subdirectory(broadcom)
  else()
    message(STATUS "Skipping Broadcom dispatch: BSTORM core source not found at ${_BSTORM_CORE_CHECK}")
  endif()
endif()

# AMD: MIGraphX is loaded at run time, so no SDK is needed at build time.
if(LITERT_ENABLE_AMD)
  add_subdirectory(amd)
else()
  message(STATUS "Skipping AMD dispatch and compiler plugin: LITERT_ENABLE_AMD is OFF")
endif()
