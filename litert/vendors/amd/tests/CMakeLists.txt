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

find_package(Threads REQUIRED)

# Stand-in for libmigraphx_c on hosts without ROCm; the test apps select it via LITERT_AMD_MIGRAPHX_LIB.
add_library(migraphx_c_mock SHARED mock/mock_migraphx_c.cc)
set_target_properties(migraphx_c_mock PROPERTIES
  CXX_VISIBILITY_PRESET default OUTPUT_NAME migraphx_c_mock)
_amd_set_out_dir(migraphx_c_mock)
target_compile_options(migraphx_c_mock PRIVATE ${AMD_WARNINGS})

add_library(litert_amd_test_host STATIC host/fake_host.cc)
target_include_directories(litert_amd_test_host PUBLIC ${AMD_INCLUDES})
target_link_libraries(litert_amd_test_host PUBLIC ${CMAKE_DL_LIBS} ${AMD_ABSL_LIBS})
target_compile_options(litert_amd_test_host PRIVATE ${AMD_WARNINGS})

# One app per bring-up stage from BUILD_YOUR_OWN_BACKEND.md section 1.
foreach(stage IN ITEMS stage1_dispatch stage2_aot stage3_jit stage4_ops)
  add_executable(amd_${stage}_test ${stage}_test.cc)
  target_link_libraries(amd_${stage}_test PRIVATE
    litert_amd_test_host litert_amd_hal Threads::Threads)
  target_compile_options(amd_${stage}_test PRIVATE ${AMD_WARNINGS})
  _amd_set_out_dir(amd_${stage}_test)
  add_dependencies(amd_${stage}_test dispatch_api_AMD_so compiler_plugin_AMD_so migraphx_c_mock)
  if(NOT ANDROID)
    add_test(NAME amd_${stage} COMMAND amd_${stage}_test)
  endif()
endforeach()

# The operator cases of stage 4, including the int32/int64/bool ones that the mock cannot evaluate,
# on a real MIGraphX's CPU reference target when the host has one.
# Opt-in only (default OFF): it loads the host's real libmigraphx_c, which must never happen on the
# shared workstation (ROCm 7.x) or on a board without an explicit request.
option(AMD_RUN_REAL_MIGRAPHX_TESTS "Run stage 4 against the host's real MIGraphX CPU reference" OFF)
if(NOT ANDROID AND AMD_RUN_REAL_MIGRAPHX_TESTS)
  find_library(AMD_REAL_MIGRAPHX NAMES migraphx_c PATHS /opt/rocm/lib NO_DEFAULT_PATH)
  if(AMD_REAL_MIGRAPHX)
    add_test(NAME amd_stage4_ops_ref
      COMMAND amd_stage4_ops_test --migraphx_lib=${AMD_REAL_MIGRAPHX} --soc_model=AmdRef)
  endif()
endif()

if(NOT ANDROID)
  add_test(NAME amd_exports
    COMMAND sh ${CMAKE_CURRENT_SOURCE_DIR}/check_exports.sh
            $<TARGET_FILE:dispatch_api_AMD_so> $<TARGET_FILE:compiler_plugin_AMD_so>)
endif()

# Stage 5: a whole model through a real libLiteRt.so (the repo ships prebuilt ones).
if(ANDROID)
  set(_amd_abi_dirs arm64-v8a android_arm64 armeabi-v7a android_arm32 x86_64 android_x86_64)
  list(FIND _amd_abi_dirs "${ANDROID_ABI}" _amd_abi_idx)
  if(NOT _amd_abi_idx EQUAL -1)
    math(EXPR _amd_abi_idx "${_amd_abi_idx} + 1")
    list(GET _amd_abi_dirs ${_amd_abi_idx} _amd_prebuilt_dir)
  endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  set(_amd_prebuilt_dir linux_x86_64)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  set(_amd_prebuilt_dir linux_arm64)
endif()
if(_amd_prebuilt_dir)
  set(_amd_default_lib "${AMD_LITERT_ROOT}/litert/prebuilt/${_amd_prebuilt_dir}/libLiteRt.so")
endif()
set(AMD_LITERT_LIB "${_amd_default_lib}" CACHE FILEPATH "libLiteRt.so for the stage 5 model test")
set(AMD_TEST_MODEL "${AMD_LITERT_ROOT}/litert/test/testdata/mobilenet_v2_1.0_224.tflite"
    CACHE FILEPATH "float32 .tflite for the stage 5 model test")
if(AMD_LITERT_LIB AND EXISTS "${AMD_LITERT_LIB}" AND EXISTS "${AMD_TEST_MODEL}")
  add_executable(amd_stage5_model_test stage5_model_test.cc)
  target_include_directories(amd_stage5_model_test PRIVATE ${AMD_INCLUDES})
  target_link_libraries(amd_stage5_model_test PRIVATE "${AMD_LITERT_LIB}" ${CMAKE_DL_LIBS})
  target_compile_options(amd_stage5_model_test PRIVATE ${AMD_WARNINGS})
  _amd_set_out_dir(amd_stage5_model_test)
  add_dependencies(amd_stage5_model_test dispatch_api_AMD_so compiler_plugin_AMD_so migraphx_c_mock)

  # Prefill/decode benchmark for LLM models; it is a tool, not a ctest test.
  add_executable(amd_llm_bench llm_bench.cc)
  target_include_directories(amd_llm_bench PRIVATE ${AMD_INCLUDES})
  target_link_libraries(amd_llm_bench PRIVATE "${AMD_LITERT_LIB}" ${CMAKE_DL_LIBS})
  target_compile_options(amd_llm_bench PRIVATE ${AMD_WARNINGS})
  _amd_set_out_dir(amd_llm_bench)

  # Optional CPU reference kernels for the Qwen3.5 custom ops (gated_delta_update, gdn_tril_inv), so
  # that `amd_llm_bench --accelerator=cpu` can run such a model. Needs Eigen headers only.
  #   cmake -DAMD_BENCH_GDN_CPU_OPS=ON [-DAMD_EIGEN_INCLUDE_DIR=/usr/include/eigen3] ...
  option(AMD_BENCH_GDN_CPU_OPS "Link the gated-delta-net CPU reference kernels into amd_llm_bench" OFF)
  if(AMD_BENCH_GDN_CPU_OPS)
    set(AMD_EIGEN_INCLUDE_DIR "/usr/include/eigen3" CACHE PATH "Directory containing Eigen/Core")
    add_library(amd_gdn_cpu_ops STATIC gdn_cpu_ops.cc
      "${AMD_LITERT_ROOT}/litert/experimental/custom_ops/gated_delta_net/gated_delta_update_impl.cc")
    target_include_directories(amd_gdn_cpu_ops PRIVATE ${AMD_INCLUDES} "${AMD_EIGEN_INCLUDE_DIR}")
    target_compile_options(amd_gdn_cpu_ops PRIVATE -O2)
    target_link_libraries(amd_llm_bench PRIVATE amd_gdn_cpu_ops)
    target_compile_definitions(amd_llm_bench PRIVATE AMD_BENCH_GDN_CPU_OPS=1)
  endif()
  add_dependencies(amd_llm_bench dispatch_api_AMD_so compiler_plugin_AMD_so migraphx_c_mock)
  if(NOT ANDROID)
    add_test(NAME amd_stage5_model COMMAND amd_stage5_model_test --model=${AMD_TEST_MODEL})
  endif()
else()
  message(STATUS "AMD stage 5 model test skipped: set AMD_LITERT_LIB and AMD_TEST_MODEL")
endif()

# Optional: check the HAL's dlopen declarations against a real MIGraphX header.
#   cmake -DMIGRAPHX_INCLUDE_DIR=/opt/rocm/include ...
set(MIGRAPHX_INCLUDE_DIR "" CACHE PATH "Directory containing migraphx/migraphx.h (optional)")
if(MIGRAPHX_INCLUDE_DIR)
  add_library(amd_mgx_header_check OBJECT mgx_header_check.cc)
  target_include_directories(amd_mgx_header_check PRIVATE ${AMD_INCLUDES} "${MIGRAPHX_INCLUDE_DIR}")
endif()

# Unit test of the bytecode container; Bazel runs it as //litert/vendors/amd:amd_bytecode_test.
find_package(GTest QUIET)
if(GTest_FOUND AND NOT ANDROID)
  add_executable(amd_bytecode_test ../amd_bytecode_test.cc)
  target_include_directories(amd_bytecode_test PRIVATE ${AMD_INCLUDES})
  target_link_libraries(amd_bytecode_test PRIVATE litert_amd_hal GTest::gtest_main)
  _amd_set_out_dir(amd_bytecode_test)
  add_test(NAME amd_bytecode COMMAND amd_bytecode_test)
endif()
