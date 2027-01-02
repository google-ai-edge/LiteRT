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

# Tensor API models on the CPU (XNNPACK). The YNNPACK and ML Drift (GPU)
# backends are Bazel-only.
#
# To add a model, call litert_tensor_add_model() at the end of this file.

if(NOT TARGET litert_sentencepiece_processor)
    message(FATAL_ERROR
        "LITERT_TENSOR_BUILD_MODELS needs SentencePiece, which is not "
        "available. See the messages from tensor/examples/gemma3.")
endif()
if(NOT TARGET XNNPACK)
    message(FATAL_ERROR
        "LITERT_TENSOR_BUILD_MODELS needs TFLITE_ENABLE_XNNPACK=ON.")
endif()

include(FetchContent)
find_package(Threads REQUIRED)

# Both archives are only unpacked; SOURCE_SUBDIR names a directory without a
# CMakeLists.txt so that their own builds are not added. Keep the versions in
# sync with litert_workspace.bzl.
set(_litert_llama_cpp_commit b1b770d90d94cad9e9ea5b993bdbc383a522fb28)
FetchContent_Declare(
    litert_llama_cpp
    URL https://github.com/ggml-org/llama.cpp/archive/${_litert_llama_cpp_commit}.tar.gz
    URL_HASH SHA256=ae8556670b17c25931cd39eb7c95617650eaf6091bbcff206750583ddde1acb4
    SOURCE_SUBDIR unpack_only
)
FetchContent_Declare(
    litert_nlohmann_json
    URL https://github.com/nlohmann/json/archive/v3.12.0.zip
    URL_HASH SHA256=34660b5e9a407195d55e8da705ed26cc6d175ce5a6b1fb957e701fb4d5b04022
    SOURCE_SUBDIR unpack_only
)
FetchContent_MakeAvailable(litert_llama_cpp litert_nlohmann_json)

# The models only use ggml to read GGUF files and convert their weights, so its
# compute backends are left out.
set(_litert_ggml_dir "${litert_llama_cpp_SOURCE_DIR}/ggml")
set(_litert_ggml_generated_dir "${CMAKE_CURRENT_BINARY_DIR}/ggml_generated")
file(WRITE "${_litert_ggml_generated_dir}/ggml-version.h"
    "#define GGML_VERSION \"1.0.0\"\n"
    "#define GGML_COMMIT \"${_litert_llama_cpp_commit}\"\n"
)
add_library(litert_tensor_ggml_base STATIC EXCLUDE_FROM_ALL
    "${_litert_ggml_dir}/src/ggml-alloc.c"
    "${_litert_ggml_dir}/src/ggml-backend-meta.cpp"
    "${_litert_ggml_dir}/src/ggml-backend.cpp"
    "${_litert_ggml_dir}/src/ggml-opt.cpp"
    "${_litert_ggml_dir}/src/ggml-quants.c"
    "${_litert_ggml_dir}/src/ggml-threading.cpp"
    "${_litert_ggml_dir}/src/ggml.c"
    "${_litert_ggml_dir}/src/ggml.cpp"
    "${_litert_ggml_dir}/src/gguf.cpp"
)
target_include_directories(litert_tensor_ggml_base
    PUBLIC
        "${_litert_ggml_dir}/include"
    PRIVATE
        "${_litert_ggml_dir}/src"
        "${_litert_ggml_generated_dir}"
)
target_compile_definitions(litert_tensor_ggml_base PRIVATE _GNU_SOURCE)
target_compile_features(litert_tensor_ggml_base PRIVATE cxx_std_17)
target_link_libraries(litert_tensor_ggml_base PUBLIC Threads::Threads)
if(UNIX)
    target_link_libraries(litert_tensor_ggml_base PUBLIC m)
endif()

add_library(litert_tensor_api_xnnpack_backend STATIC EXCLUDE_FROM_ALL
    ../backends/common_nnpack/conversion.cc
    ../backends/common_nnpack/graph.cc
    ../backends/common_nnpack/utils.cc
    ../backends/xnnpack/arithmetic.cc
    ../backends/xnnpack/conversion.cc
    ../backends/xnnpack/dequantize.cc
    ../examples/ops/transformer/transformer_ops_common.cc
    ../examples/ops/transformer/transformer_ops_nnpack.cc
    ../examples/ops/transformer/transformer_ops_xnnpack.cc
    ../runners/common_nnpack/runner.cc
    ../runners/xnnpack/runner.cc
    ../utils/anonymous_memory.cc
    ../utils/mapped_file.cc
)
target_link_libraries(litert_tensor_api_xnnpack_backend
    PUBLIC
        litert_tensor_api_core
        litert_tensor_api_internal
        litert_tensor_api_utils
        XNNPACK
        absl::any_invocable
        absl::cleanup
        absl::flat_hash_map
        absl::flat_hash_set
        absl::function_ref
        absl::str_format
        absl::synchronization
        absl::time
)

add_library(litert_tensor_api_models_common STATIC EXCLUDE_FROM_ALL
    ../examples/gguf/gguf_header_reader.cc
    ../examples/gguf/gguf_loader.cc
    ../examples/gguf/gguf_parser.cc
    ../examples/utils/initialization.cc
    ../examples/utils/minijson.cc
    ../examples/utils/safetensor_loader.cc
    ../examples/utils/safetensors.cc
    ../examples/utils/tensor_mapping.cc
    common/decoder_forward_pass.cc
    common/gguf_metadata.cc
    common/hf_config.cc
    common/sampler.cc
    common/text_decoder_cli.cc
    common/text_decoder_runtime.cc
    common/tflite_weight_source.cc
    common/transformer_blocks.cc
    common/weight_cache_hash.cc
    common/weight_hooks.cc
    common/weight_map.cc
    common/xnnpack_runtime_backend.cc
)
# experimental.h of XNNPACK includes "include/xnnpack.h".
FetchContent_GetProperties(xnnpack SOURCE_DIR _litert_xnnpack_dir)
target_include_directories(litert_tensor_api_models_common
    PRIVATE
        "${_litert_xnnpack_dir}"
        "${litert_nlohmann_json_SOURCE_DIR}/include"
)
target_link_libraries(litert_tensor_api_models_common
    PUBLIC
        litert_tensor_api_xnnpack_backend
        litert_tensor_ggml_base
        absl::absl_check
        absl::absl_log
        absl::btree
        absl::flags
        absl::flags_config
        absl::flags_parse
        absl::flags_usage
        absl::no_destructor
        flatbuffers::flatbuffers
    PRIVATE
        litert_sentencepiece_processor
)

# Adds <name>_main from the files that every model has, plus any extra sources.
function(litert_tensor_add_model name)
    add_executable(${name}_main EXCLUDE_FROM_ALL
        ${name}/${name}_config.cc
        ${name}/${name}_forward_pass.cc
        ${name}/${name}_main.cc
        ${name}/${name}_runtime.cc
        ${name}/${name}_weights.cc
        ${ARGN}
    )
    # Leaves the YNNPACK and ML Drift backends out of <name>_main.cc.
    target_compile_definitions(${name}_main
        PRIVATE LITERT_TENSOR_XNNPACK_ONLY
    )
    target_link_libraries(${name}_main PRIVATE litert_tensor_api_models_common)
endfunction()

litert_tensor_add_model(gemma4
    gemma4/gemma4_tflite.cc
    gemma4/mobile_quality.cc
)
litert_tensor_add_model(lfm2)
litert_tensor_add_model(qwen3)
litert_tensor_add_model(qwen3_5)
