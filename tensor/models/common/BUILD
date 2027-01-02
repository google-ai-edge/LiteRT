# Copyright 2026 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Model-agnostic building blocks shared by the text decoders under
# `tensor/models/`: checkpoint weight hooks and load-time quantization, the
# backend-neutral decoder forward pass (per-layer state layout, host <-> graph
# I/O mapping, mask / RoPE tables), the generic text-decoder runtime, the
# Hugging Face config reader and the declarative weight map, and the generic
# XNNPACK runtime backend.

load("@bazel_skylib//rules:common_settings.bzl", "bool_flag")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("@rules_cc//cc:objc_library.bzl", "objc_library")
load("//litert/build_common:litert_build_defs.bzl", "if_oss")

package(
    # copybara:uncomment default_applicable_licenses = ["//third_party/odml:license"],
    default_visibility = ["//visibility:public"],
)

# Enables standalone Hugging Face / SentencePiece tokenization via
# `tokenizers_cpp` (Rust-backed). Defaults to True internally; defaults to
# False in OSS LiteRT so `tensor/models/...` builds in pure C++ without a
# Rust toolchain (`LiteRT-LM` supplies its own tokenizer with
# `RuntimeOptions::load_tokenizer = false`).
bool_flag(
    name = "enable_tokenizers_cpp",
    build_setting_default = False,  # copybara:comment_replace build_setting_default = True,
)

config_setting(
    name = "tokenizers_cpp_enabled",
    flag_values = {":enable_tokenizers_cpp": "true"},
)

# copybara:uncomment_begin(google-only)
# cc_library(
#     name = "execution_plan_utils",
#     srcs = ["execution_plan_utils.cc"],
#     hdrs = ["execution_plan_utils.h"],
#     deps = [
#         ":weight_hooks",
#         "@com_google_absl//absl/container:flat_hash_map",
#         "@com_google_absl//absl/status",
#         "@com_google_absl//absl/status:statusor",
#         "@com_google_absl//absl/strings",
#         "@com_google_absl//absl/strings:string_view",
#         "@com_google_absl//absl/types:span",
#         "//third_party/odml/litert/agent/runner:model_metadata",
#         "//third_party/odml/litert/agent/runner:weight_loader",
#         "//third_party/odml/litert/agent/runner/core:loaded_weight_tensor",
#         "//third_party/odml/litert/agent/runner/core:quant_utils",
#         "//tensor",
#         "//tensor:buffer",
#         "//tensor:datatypes",
#         "//tensor/backends/execution_plan:execution_plan_conversion",
#         "//tensor/examples/utils:tensor_mapping",
#         "//tensor/internal:graph",
#         "//tensor/utils:macros",
#     ],
# )
# copybara:uncomment_end

cc_library(
    name = "weight_hooks",
    srcs = ["weight_hooks.cc"],
    hdrs = ["weight_hooks.h"],
    deps = [
        "//tensor",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/utils:macros",
        "//tensor/utils:parallel",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "decoder_forward_pass",
    srcs = ["decoder_forward_pass.cc"],
    hdrs = ["decoder_forward_pass.h"],
    deps = [
        "//tensor",
        "//tensor:datatypes",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/internal:graph",
        "//tensor/utils:macros",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "transformer_ops_graph",
    hdrs = ["transformer_ops_graph.h"],
    deps = [
        "//tensor/internal:graph",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "transformer_blocks",
    srcs = ["transformer_blocks.cc"],
    hdrs = ["transformer_blocks.h"],
    deps = [
        ":transformer_ops_graph",
        "//tensor",
        "//tensor:arithmetic",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/examples/ops/transformer:transformer_ops",
        "//tensor/internal:arithmetic_helpers",
        "//tensor/internal:graph",
        "//tensor/internal:type_id",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:source_location",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "transformer_ops_ml_drift",
    srcs = ["transformer_ops_ml_drift.cc"],
    hdrs = ["transformer_ops_ml_drift.h"],
    deps = [
        ":transformer_ops_graph",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/backends/ml_drift:arithmetic_ml_drift",
        "//tensor/backends/ml_drift:ml_drift_helpers",
        "//tensor/examples/ops/transformer:transformer_ops_ml_drift",
        "//tensor/internal:graph",
        "//tensor/internal:mixin",
        "//tensor/utils:macros",
        "//tensor/utils:memory_utils",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:kernel_info",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:types",
        "@ml_drift//ml_drift/common:util",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:tuning_type",
        "@ml_drift//ml_drift/common/task:weights_layout",
    ],
)

cc_library(
    name = "gguf_metadata",
    srcs = ["gguf_metadata.cc"],
    hdrs = ["gguf_metadata.h"],
    deps = [
        "//tensor/examples/gguf:gguf_header_reader",
        "//tensor/utils:macros",
        "//tensor/utils:mapped_file",
        "@com_github_nlohmann_json//:json",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@llama_cpp//:ggml",
        "@sentencepiece//:sentencepiece_model_cc_proto",
    ],
)

cc_library(
    name = "hf_config",
    srcs = ["hf_config.cc"],
    hdrs = ["hf_config.h"],
    deps = [
        "//tensor/examples/utils:minijson",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "weight_map",
    srcs = ["weight_map.cc"],
    hdrs = ["weight_map.h"],
    deps = [
        "//tensor",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/internal:type_id",
        "//tensor/utils:parallel",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "sampler",
    srcs = ["sampler.cc"],
    hdrs = ["sampler.h"],
    deps = [
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "tflite_weight_source",
    srcs = ["tflite_weight_source.cc"],
    hdrs = ["tflite_weight_source.h"],
    deps = [
        "//tensor",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/internal:fp16",
        "//tensor/internal:graph",
        "//tensor/internal:type_id",
        "//tensor/utils:macros",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@flatbuffers//:runtime_cc",
    ],
)

cc_library(
    name = "text_decoder_runtime",
    srcs = ["text_decoder_runtime.cc"],
    hdrs = ["text_decoder_runtime.h"],
    defines = select({
        ":tokenizers_cpp_enabled": ["LITERT_TENSOR_ENABLE_TOKENIZERS_CPP"],
        "//conditions:default": [],
    }),
    deps = [
        ":decoder_forward_pass",
        ":gguf_metadata",
        ":sampler",
        ":tflite_weight_source",
        ":weight_hooks",
        ":weight_map",
        "//tensor",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/examples/gguf:gguf_loader",
        "//tensor/examples/utils:minijson",
        "//tensor/examples/utils:safetensor_loader",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/utils:macros",
        "//tensor/utils:parallel",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@sentencepiece//:sentencepiece_processor",
    ] + select({
        ":tokenizers_cpp_enabled": [
            # Defines `tokenizers::Tokenizer::FromBlobSentencePiece`.
            "@tokenizers_cpp//:sentencepiece_tokenizer",  # buildcleaner: keep
            "@tokenizers_cpp//:huggingface_tokenizer",
        ],
        "//conditions:default": [],
    }),
)

cc_test(
    name = "text_decoder_runtime_test",
    srcs = ["text_decoder_runtime_test.cc"],
    data = [
        # copybara:uncomment "//third_party/odml/litert_lm/support/tokenizer/testdata",
    ],
    deps = [
        ":decoder_forward_pass",
        ":sampler",
        ":text_decoder_cli",
        ":text_decoder_runtime",
        ":tflite_weight_source",
        ":weight_hooks",
        ":weight_map",
        "//tensor",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/examples/gguf:gguf_loader",
        "//tensor/examples/utils:minijson",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/internal:type_id",
        "//tensor/models/common/testing:test_file_util",
        "//tensor/utils:macros",
        "//tensor/utils:matchers",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:log_severity",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:reflection",
        "@com_google_absl//absl/log:scoped_mock_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers//:runtime_cc",
    ] + select({
        ":tokenizers_cpp_enabled": ["@tokenizers_cpp//:huggingface_tokenizer"],
        "//conditions:default": [],
    }),
)

cc_library(
    name = "text_decoder_cli",
    srcs = ["text_decoder_cli.cc"],
    hdrs = ["text_decoder_cli.h"],
    deps = [
        ":sampler",
        ":text_decoder_runtime",
        ":weight_hooks",
        "//tensor/utils:macros",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
    ],
)

# Type-erased `TensorApiDecoder` and the `DecoderRegistry` keyed by
# `model_type`; model packages register their decoders (`<model>_decoder`).
cc_library(
    name = "tensor_api_decoder",
    srcs = ["tensor_api_decoder.cc"],
    hdrs = ["tensor_api_decoder.h"],
    deps = [
        ":hf_config",
        ":text_decoder_runtime",
        ":weight_hooks",
        "//tensor/utils:macros",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
    ],
)

# `TensorApiDecoder` over a `TextDecoderRuntime<ModelTraits>`.
cc_library(
    name = "traits_based_decoder",
    hdrs = ["traits_based_decoder.h"],
    deps = [
        ":decoder_forward_pass",
        ":tensor_api_decoder",
        ":text_decoder_runtime",
        "//tensor/utils:macros",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "weight_cache_hash",
    srcs = ["weight_cache_hash.cc"],
    hdrs = ["weight_cache_hash.h"],
    deps = [
        ":decoder_forward_pass",
        "//tensor",
        "//tensor:arithmetic_graph",
        "//tensor/internal:graph",
        "//tensor/internal:tensor_hash",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "xnnpack_runtime_backend",
    srcs = ["xnnpack_runtime_backend.cc"],
    hdrs = ["xnnpack_runtime_backend.h"],
    deps = [
        ":decoder_forward_pass",
        ":transformer_blocks",
        ":weight_cache_hash",
        "//tensor",
        "//tensor:arithmetic",
        "//tensor:arithmetic_graph",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/backends/xnnpack:arithmetic",
        "//tensor/backends/xnnpack:conversion",
        "//tensor/backends/xnnpack:graph",
        "//tensor/backends/xnnpack:utils",
        "//tensor/examples/ops/transformer:transformer_ops_xnnpack",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/internal:graph",
        "//tensor/internal:tensor_hash",
        "//tensor/runners/xnnpack:runner",
        "//tensor/utils:anonymous_memory",
        "//tensor/utils:macros",
        "@XNNPACK",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@pthreadpool",
    ],
)

cc_library(
    name = "ynnpack_runtime_backend",
    srcs = [
        "ynnpack_partitioned_runner.cc",
        "ynnpack_runtime_backend.cc",
    ],
    hdrs = [
        "ynnpack_partitioned_runner.h",
        "ynnpack_runtime_backend.h",
    ],
    deps = [
        ":decoder_forward_pass",
        "//tensor",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/backends/common_nnpack:graph",
        "//tensor/backends/ynnpack:arithmetic",
        "//tensor/backends/ynnpack:utils",
        "//tensor/examples/ops/transformer:transformer_ops_ynnpack",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/internal:graph",
        "//tensor/runners/ynnpack:runner",
        "//tensor/utils:macros",
        "@XNNPACK//ynnpack",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@slinky//slinky/base:thread_pool",
        "@slinky//slinky/base:thread_pool_impl",
    ],
)

# ML Drift GPU runtime backend: Metal on Apple platforms
# (`ml_drift_runtime_backend_metal`), OpenCL everywhere else.
cc_library(
    name = "ml_drift_profile",
    srcs = ["ml_drift_profile.cc"],
    hdrs = ["ml_drift_profile.h"],
    visibility = ["//visibility:private"],
    deps = [
        ":decoder_forward_pass",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:types",
        "@ml_drift//ml_drift/common/task:profiling_info",
    ],
)

cc_test(
    name = "ml_drift_profile_test",
    srcs = ["ml_drift_profile_test.cc"],
    deps = [
        ":decoder_forward_pass",
        ":ml_drift_profile",
        "@com_google_absl//absl/base:log_severity",
        "@com_google_absl//absl/log:scoped_mock_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/common/task:profiling_info",
    ],
)

# OpenCL implementation (ml_drift_runtime_backend.cc).
_ML_DRIFT_OPENCL_DEPS = [
    "@com_google_absl//absl/algorithm:container",
    "@com_google_absl//absl/base:core_headers",
    "@com_google_absl//absl/container:flat_hash_map",
    "@com_google_absl//absl/container:flat_hash_set",
    "@com_google_absl//absl/strings",
    "@ml_drift//ml_drift/cl:buffer",
    "@ml_drift//ml_drift/cl:cl_command_queue",
    "@ml_drift//ml_drift/cl:cl_event",
    "@ml_drift//ml_drift/cl:cl_kernel",
    "@ml_drift//ml_drift/cl:environment",
    "@ml_drift//ml_drift/cl:opencl_wrapper",
    "@ml_drift//ml_drift/cl:tensor",
    "@ml_drift//ml_drift/cl:util",
    "@ml_drift//ml_drift/common:data_type",
    "@ml_drift//ml_drift/common:gpu_info",
    "@ml_drift//ml_drift/common:gpu_model",
    "@ml_drift//ml_drift/common:model",
    "@ml_drift//ml_drift/common:precision",
    "@ml_drift//ml_drift/common:shape",
    "@ml_drift//ml_drift/common:tensor",
    "@ml_drift//ml_drift/common:types",
    "@ml_drift//ml_drift/common:util",
    "@ml_drift//ml_drift/common/task:profiling_info",
    "@ml_drift//ml_drift/common/task:tensor_desc",
    "//tensor",
    "//tensor:datatypes",
    "//tensor/backends/ml_drift:ml_drift_helpers",
    "//tensor/runners/ml_drift:compiled_ml_drift_model_runner",
    "//tensor/runners/ml_drift:kernel_tuning_cache",
    "//tensor/runners/ml_drift:ml_drift_cl_model_runner",
    "//tensor/runners/ml_drift:persistent_weight_cache",
]

# WebGPU implementation (ml_drift_runtime_backend_webgpu.cc; Dawn is built on
# Windows and Linux), on top of `_ML_DRIFT_OPENCL_DEPS`.
_ML_DRIFT_WEBGPU_EXTRA_DEPS = [
    ":ml_drift_webgpu_buffers",
    "@com_google_absl//absl/strings:str_format",
    "@ml_drift//ml_drift/webgpu:environment",
    "@ml_drift//ml_drift/webgpu:instance",
    "@ml_drift//ml_drift/webgpu:spatial_tensor",
    "@ml_drift//ml_drift/webgpu:webgpu_api_util",
    "@ml_drift//ml_drift/webgpu:webgpu_headers",
    "//tensor/runners/ml_drift:ml_drift_webgpu_model_runner",
]

# Checked buffer / bind group creation of the WebGPU runtime backend.
cc_library(
    name = "ml_drift_webgpu_buffers",
    srcs = ["ml_drift_webgpu_buffers.cc"],
    hdrs = ["ml_drift_webgpu_buffers.h"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/webgpu:environment",
        "@ml_drift//ml_drift/webgpu:webgpu_headers",
    ],
)

# Internal only: headless Dawn Null backend requires static Dawn, which is
# header-only on OSS Linux.
# copybara:uncomment_begin(google-only)
# cc_test(
#     name = "ml_drift_webgpu_buffers_test",
#     srcs = ["ml_drift_webgpu_buffers_test.cc"],
#     deps = [
#         ":ml_drift_webgpu_buffers",
#         "@com_google_googletest//:gtest_main",
#         "@com_google_absl//absl/status",
#         "@com_google_absl//absl/status:status_matchers",
#         "@com_google_absl//absl/status:statusor",
#         "@dawn//:webgpu_headers",
#         "@ml_drift//ml_drift/webgpu:environment",
#         "@ml_drift//ml_drift/webgpu:webgpu_api_util",
#         "@ml_drift//ml_drift/webgpu:webgpu_headers",
#     ],
# )
# copybara:uncomment_end

cc_library(
    name = "ml_drift_persistent_weight_cache",
    srcs = ["ml_drift_persistent_weight_cache.cc"],
    hdrs = ["ml_drift_persistent_weight_cache.h"],
    deps = [
        ":decoder_forward_pass",
        ":weight_cache_hash",
        "//tensor",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
    ],
)

cc_test(
    name = "ml_drift_runtime_backend_test",
    srcs = ["ml_drift_runtime_backend_test.cc"],
    tags = ["no_oss"],
    deps = [
        ":decoder_forward_pass",
        ":ml_drift_runtime_backend",
        ":tensor_api_decoder",
        "//tensor/examples/utils:tensor_mapping",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "ml_drift_persistent_weight_cache_test",
    srcs = ["ml_drift_persistent_weight_cache_test.cc"],
    deps = [
        ":decoder_forward_pass",
        ":ml_drift_persistent_weight_cache",
        "//tensor",
        "//tensor:arithmetic",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/internal:graph",
        "//tensor/internal:type_id",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
    ],
)

cc_library(
    name = "ml_drift_runtime_backend",
    srcs = select({
        "//litert:ios": [
            "ml_drift_runtime_backend_webgpu_stub.cc",
        ],
        "//litert:macos": [
            "ml_drift_runtime_backend_webgpu_stub.cc",
        ],
        # ML Drift over WebGPU (`MlDriftBackendOptions::gpu_api`).
        # In OSS on Linux, @dawn//:webgpu_dawn is header-only, so fall back to
        # the WebGPU stub (OpenCL remains enabled).
        "//litert:linux": if_oss(
            [
                "ml_drift_runtime_backend.cc",
                "ml_drift_runtime_backend_webgpu_stub.cc",
            ],
            [
                "ml_drift_runtime_backend.cc",
                "ml_drift_runtime_backend_webgpu.cc",
            ],
        ),
        "//litert:windows": [
            "ml_drift_runtime_backend.cc",
            "ml_drift_runtime_backend_webgpu.cc",
        ],
        "//conditions:default": [
            "ml_drift_runtime_backend.cc",
            "ml_drift_runtime_backend_webgpu_stub.cc",
        ],
    }),
    hdrs = ["ml_drift_runtime_backend.h"],
    deps = [
        ":decoder_forward_pass",
        ":gpu_logits",
        ":ml_drift_persistent_weight_cache",
        ":ml_drift_profile",
        ":tensor_api_decoder",
        ":transformer_blocks",
        ":transformer_ops_ml_drift",
        "//tensor:buffer",
        "//tensor/backends/ml_drift:arithmetic_ml_drift",
        "//tensor/examples/ops/transformer:transformer_ops_ml_drift",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/internal:graph",
        "//tensor/runners/ml_drift:cache_file_util",
        "//tensor/utils:macros",
        "//tensor/utils:parallel",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@flatbuffers//:runtime_cc",
        "@ml_drift//ml_drift/cl:compiled_program_cache_cc_fbs",
    ] + select({
        "//litert:ios": [
            ":ml_drift_runtime_backend_metal",
            "//tensor",
            "@com_google_absl//absl/strings",
        ],
        "//litert:macos": [
            ":ml_drift_runtime_backend_metal",
            "//tensor",
            "@com_google_absl//absl/strings",
        ],
        "//litert:linux": if_oss(
            _ML_DRIFT_OPENCL_DEPS,
            _ML_DRIFT_OPENCL_DEPS + _ML_DRIFT_WEBGPU_EXTRA_DEPS,
        ),
        "//litert:windows": _ML_DRIFT_OPENCL_DEPS + _ML_DRIFT_WEBGPU_EXTRA_DEPS,
        "//conditions:default": _ML_DRIFT_OPENCL_DEPS,
    }),
)

# Metal implementation of `ml_drift_runtime_backend.h` (Apple platforms only;
# depend on `ml_drift_runtime_backend`, which selects it).
objc_library(
    name = "ml_drift_runtime_backend_metal",
    srcs = ["ml_drift_runtime_backend_metal.mm"],
    hdrs = ["ml_drift_runtime_backend.h"],
    # copybara:uncomment aspect_hints = ["//tools/build_defs/swift:no_module"],
    target_compatible_with = select({
        "@platforms//os:ios": [],
        "@platforms//os:macos": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    visibility = ["//visibility:private"],
    deps = [
        ":decoder_forward_pass",
        ":gpu_logits",
        ":ml_drift_persistent_weight_cache",
        ":ml_drift_profile",
        ":tensor_api_decoder",
        ":transformer_blocks",
        ":transformer_ops_ml_drift",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        # Dependency placeholder: apple_frameworks Foundation,
        # Dependency placeholder: apple_frameworks Metal,
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common:types",
        "@ml_drift//ml_drift/common:util",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/metal:common",
        "@ml_drift//ml_drift/metal:metal_spatial_tensor",
        "//tensor",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/backends/ml_drift:arithmetic_ml_drift",
        "//tensor/backends/ml_drift:ml_drift_helpers",
        "//tensor/examples/ops/transformer:transformer_ops_ml_drift",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/internal:graph",
        "//tensor/runners/ml_drift:compiled_ml_drift_model_runner",
        "//tensor/runners/ml_drift:kernel_tuning_cache",
        "//tensor/runners/ml_drift:ml_drift_metal_model_runner",
        "//tensor/runners/ml_drift:persistent_weight_cache",
        "//tensor/utils:macros",
        "//tensor/utils:parallel",
    ],
)

cc_test(
    name = "gguf_metadata_test",
    srcs = ["gguf_metadata_test.cc"],
    data = [
        "//tensor/models/lfm2:testdata/lfm2_5_1_2b_config.json",
        "//tensor/models/qwen3_5:testdata/qwen3_5_0_8b_config.json",
    ],
    deps = [
        ":gguf_metadata",
        ":tensor_api_decoder",
        ":text_decoder_runtime",
        "//tensor/models/common/testing:test_file_util",
        "//tensor/models/lfm2:lfm2_config",
        "//tensor/models/qwen3_5:qwen3_5_config",
        "//tensor/utils:matchers",
        "@com_github_nlohmann_json//:json",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@llama_cpp//:ggml",
        "@sentencepiece//:sentencepiece_processor",
    ] + select({
        ":tokenizers_cpp_enabled": ["@tokenizers_cpp//:huggingface_tokenizer"],
        "//conditions:default": [],
    }),
)

cc_test(
    name = "hf_config_test",
    srcs = ["hf_config_test.cc"],
    deps = [
        ":hf_config",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

# Host-side selection of the logits a GPU forward pass returns.
cc_library(
    name = "gpu_logits",
    hdrs = ["gpu_logits.h"],
    deps = [":decoder_forward_pass"],
)

cc_test(
    name = "gpu_logits_test",
    srcs = ["gpu_logits_test.cc"],
    deps = [
        ":decoder_forward_pass",
        ":gpu_logits",
        "@com_google_googletest//:gtest_main",
    ],
)

# copybara:uncomment_begin(google-only)
# cc_test(
#     name = "execution_plan_utils_test",
#     srcs = ["execution_plan_utils_test.cc"],
#     deps = [
#         ":execution_plan_utils",
#         "@com_google_googletest//:gtest_main",
#         "@com_google_absl//absl/strings:string_view",
#         "//tensor",
#         "//tensor:datatypes",
#     ],
# )
# copybara:uncomment_end

cc_test(
    name = "tflite_weight_source_test",
    srcs = ["tflite_weight_source_test.cc"],
    deps = [
        ":tflite_weight_source",
        "//tensor",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/internal:graph",
        "//tensor/utils:matchers",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
    ],
)

cc_test(
    name = "weight_map_test",
    srcs = ["weight_map_test.cc"],
    deps = [
        ":weight_map",
        "//tensor",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "tensor_api_decoder_test",
    srcs = ["tensor_api_decoder_test.cc"],
    deps = [
        ":tensor_api_decoder",
        ":text_decoder_runtime",
        ":weight_hooks",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "decoder_forward_pass_test",
    srcs = ["decoder_forward_pass_test.cc"],
    deps = [
        ":decoder_forward_pass",
        ":text_decoder_runtime",
        ":weight_cache_hash",
        ":weight_hooks",
        ":weight_map",
        ":xnnpack_runtime_backend",
        "//tensor",
        "//tensor:arithmetic",
        "//tensor/backends/xnnpack:arithmetic",
        "//tensor/examples/gemma4/helpers:rope",
        "//tensor/examples/ops/transformer:transformer_ops",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/utils:macros",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "sampler_test",
    srcs = ["sampler_test.cc"],
    deps = [
        ":sampler",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

# Runtime gates of a synthetic decoder mixing local sliding-window and global
# attention layers (`DecoderLayout` local attention inputs) on XNNPACK.
cc_test(
    name = "local_global_attention_test",
    srcs = ["local_global_attention_test.cc"],
    deps = [
        ":decoder_forward_pass",
        ":text_decoder_runtime",
        ":xnnpack_runtime_backend",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/models/common/testing:local_global_test_model",
        "//tensor/models/common/testing:text_decoder_runtime_test_suite",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

# GPU: the same synthetic local / global decoder on ML Drift.
cc_test(
    name = "local_global_attention_ml_drift_test",
    srcs = ["local_global_attention_ml_drift_test.cc"],
    # The KV-copy kernel is on by default on Mali only; cover it here too.
    env = {"LRT_KV_COPY_KERNEL": "1"},
    tags = ["requires-gpu-sm90"],  # OpenCL/MIG-compatible
    deps = [
        ":decoder_forward_pass",
        ":ml_drift_runtime_backend",
        ":sampler",
        ":text_decoder_runtime",
        ":weight_map",
        ":xnnpack_runtime_backend",
        "//tensor",
        "//tensor:datatypes",
        "//tensor/backends/ml_drift:arithmetic_ml_drift",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/models/common/testing:local_global_test_model",
        "//tensor/models/common/testing:test_file_util",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

# The same test on ML Drift over WebGPU (Dawn Vulkan).
cc_test(
    name = "local_global_attention_ml_drift_webgpu_test",
    srcs = ["local_global_attention_ml_drift_test.cc"],
    env = {"LRT_GPU_API": "webgpu"},
    tags = ["requires-gpu-sm90-full"],  # Vulkan
    deps = [
        ":decoder_forward_pass",
        ":ml_drift_runtime_backend",
        ":sampler",
        ":text_decoder_runtime",
        ":weight_map",
        ":xnnpack_runtime_backend",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "//tensor",
        "//tensor:datatypes",
        "//tensor/backends/ml_drift:arithmetic_ml_drift",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/models/common/testing:local_global_test_model",
        "//tensor/models/common/testing:test_file_util",
        "//tensor/utils:matchers",
        # copybara:uncomment "//third_party/vulkan_loader",
    ],
)

# The same test on the Metal backend (Apple silicon):
#   bazel test --config=darwin_arm64 :local_global_attention_ml_drift_test_mac
cc_test(
    name = "local_global_attention_ml_drift_test_mac",
    srcs = ["local_global_attention_ml_drift_test.cc"],
    tags = [
        "mac",
        "manual",
        "nobuilder",
        "notap",
        "nozapfhahn",
    ],
    target_compatible_with = ["@platforms//os:macos"],
    deps = [
        ":decoder_forward_pass",
        ":ml_drift_runtime_backend",
        ":sampler",
        ":text_decoder_runtime",
        ":weight_map",
        ":xnnpack_runtime_backend",
        "//tensor",
        "//tensor:datatypes",
        "//tensor/backends/ml_drift:arithmetic_ml_drift",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/models/common/testing:local_global_test_model",
        "//tensor/models/common/testing:test_file_util",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "xnnpack_runtime_backend_test",
    srcs = ["xnnpack_runtime_backend_test.cc"],
    deps = [
        ":decoder_forward_pass",
        ":transformer_blocks",
        ":weight_hooks",
        ":xnnpack_runtime_backend",
        "//tensor",
        "//tensor:arithmetic",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/backends/xnnpack:arithmetic",
        "//tensor/backends/xnnpack:conversion",
        "//tensor/backends/xnnpack:graph",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/internal:graph",
        "//tensor/internal:type_id",
        "//tensor/runners/xnnpack:runner",
        "//tensor/utils:macros",
        "//tensor/utils:matchers",
        "@XNNPACK",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@pthreadpool",
    ],
)

cc_test(
    name = "ynnpack_runtime_backend_test",
    srcs = ["ynnpack_runtime_backend_test.cc"],
    deps = [
        ":decoder_forward_pass",
        ":transformer_blocks",
        ":ynnpack_runtime_backend",
        "//tensor",
        "//tensor:arithmetic",
        "//tensor:datatypes",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/utils:macros",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "transformer_blocks_test",
    srcs = ["transformer_blocks_test.cc"],
    deps = [
        ":decoder_forward_pass",
        ":text_decoder_runtime",
        ":transformer_blocks",
        ":transformer_ops_graph",
        ":weight_hooks",
        ":weight_map",
        ":xnnpack_runtime_backend",
        "//tensor",
        "//tensor:arithmetic",
        "//tensor:arithmetic_graph",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/backends/xnnpack:arithmetic",
        "//tensor/backends/ynnpack:arithmetic",
        "//tensor/examples/ops/transformer:transformer_ops",
        "//tensor/examples/ops/transformer:transformer_ops_xnnpack",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/internal:graph",
        "//tensor/internal:type_id",
        "//tensor/runners/xnnpack:runner",
        "//tensor/runners/ynnpack:runner",
        "//tensor/utils:macros",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "swiglu_mlp_gate_up_ml_drift_test",
    srcs = ["swiglu_mlp_gate_up_ml_drift_test.cc"],
    tags = ["requires-gpu-sm90"],  # OpenCL/MIG-compatible
    deps = [
        ":transformer_blocks",
        ":transformer_ops_graph",
        ":transformer_ops_ml_drift",
        ":weight_map",
        "//tensor",
        "//tensor:datatypes",
        "//tensor/backends/ml_drift:arithmetic_ml_drift",
        "//tensor/backends/ml_drift:ml_drift_conversion",
        "//tensor/backends/ml_drift:ml_drift_helpers",
        "//tensor/examples/ops/transformer:transformer_ops",
        "//tensor/internal:arithmetic_helpers",
        "//tensor/internal:graph",
        "//tensor/runners/ml_drift:compiled_ml_drift_model_runner",
        "//tensor/runners/ml_drift:ml_drift_cl_model_runner",
        "//tensor/utils:macros",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:source_location",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common/task:tensor_desc",
    ],
)

cc_test(
    name = "quantize_dequantize_ml_drift_test",
    srcs = ["quantize_dequantize_ml_drift_test.cc"],
    tags = ["requires-gpu-sm90"],  # OpenCL/MIG-compatible
    deps = [
        ":transformer_blocks",
        "//tensor",
        "//tensor:datatypes",
        "//tensor/backends/ml_drift:arithmetic_ml_drift",
        "//tensor/runners/ml_drift:compiled_ml_drift_model_runner",
        "//tensor/runners/ml_drift:ml_drift_cl_model_runner",
        "//tensor/utils:macros",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/common:precision",
    ],
)

cc_test(
    name = "rms_norm_residual_ml_drift_test",
    srcs = ["rms_norm_residual_ml_drift_test.cc"],
    tags = ["requires-gpu-sm90"],  # OpenCL/MIG-compatible
    deps = [
        ":transformer_blocks",
        ":transformer_ops_graph",
        ":transformer_ops_ml_drift",
        "//tensor",
        "//tensor:datatypes",
        "//tensor/backends/ml_drift:ml_drift_conversion",
        "//tensor/backends/ml_drift:ml_drift_helpers",
        "//tensor/internal:arithmetic_helpers",
        "//tensor/internal:graph",
        "//tensor/runners/ml_drift:compiled_ml_drift_model_runner",
        "//tensor/runners/ml_drift:ml_drift_cl_model_runner",
        "//tensor/utils:macros",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:source_location",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:model_hints",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common/task:tensor_desc",
    ],
)

cc_test(
    name = "ynnpack_partitioned_runner_test",
    srcs = ["ynnpack_partitioned_runner_test.cc"],
    deps = [
        ":ynnpack_runtime_backend",
        "//tensor",
        "//tensor:arithmetic",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/backends/ynnpack:arithmetic",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

# Device-free lowering checks (synthetic ML Drift `GpuInfo`).
cc_test(
    name = "transformer_ops_ml_drift_lowering_test",
    srcs = ["transformer_ops_ml_drift_lowering_test.cc"],
    tags = ["no_oss"],
    deps = [
        ":transformer_blocks",
        ":transformer_ops_graph",
        ":transformer_ops_ml_drift",
        "//tensor",
        "//tensor:arithmetic",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/backends/ml_drift:arithmetic_ml_drift",
        "//tensor/backends/ml_drift:ml_drift_conversion",
        "//tensor/backends/ml_drift:ml_drift_helpers",
        "//tensor/internal:arithmetic_helpers",
        "//tensor/internal:graph",
        "//tensor/utils:macros",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:source_location",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:model_hints",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common/task:tensor_desc",
    ],
)
