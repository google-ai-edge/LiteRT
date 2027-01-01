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

load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("@rules_cc//cc:objc_library.bzl", "objc_library")

package(
    # copybara:uncomment default_applicable_licenses = ["//third_party/odml:license"],
    default_visibility = ["//visibility:public"],
)

cc_library(
    name = "ml_drift_cl_model_runner",
    hdrs = ["ml_drift_cl_model_runner.h"],
    deps = [
        ":ml_drift_model_runner_base",
        "//tensor:buffer",
        "//tensor/backends/ml_drift:ml_drift_buffer",
        "//tensor/backends/ml_drift:ml_drift_helpers",
        "//tensor/runners/litert:litert_buffer",
        "//tensor/utils:macros",
        "//tensor/utils:parallel",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@ml_drift//ml_drift/cl:environment",
        "@ml_drift//ml_drift/cl:inference_context",
        "@ml_drift//ml_drift/cl:opencl_wrapper",
        "@ml_drift//ml_drift/cl:tensor",
        "@ml_drift//ml_drift/cl:util",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common/task:profiling_info",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@opencl_headers",
    ],
)

cc_library(
    name = "ml_drift_dummy_weight_creator",
    srcs = ["ml_drift_dummy_weight_creator.cc"],
    hdrs = ["ml_drift_dummy_weight_creator.h"],
    deps = [
        "//tensor",
        "//tensor:datatypes",
        "//tensor/backends/ml_drift:arithmetic_ml_drift",
        "//tensor/backends/ml_drift:ml_drift_helpers",
        "//tensor/internal:graph",
        "//tensor/utils:macros",
        "//tensor/utils:parallel",
        "@XNNPACK",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common:types",
        "@ml_drift//ml_drift/common:util",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:weights_conversion",
        "@ml_drift//ml_drift/common/task:weights_layout",
    ],
)

cc_test(
    name = "ml_drift_cl_model_runner_test",
    srcs = ["ml_drift_cl_model_runner_test.cc"],
    tags = ["requires-gpu-sm90"],  # OpenCL/MIG-compatible
    deps = [
        ":ml_drift_cl_model_runner",
        "//tensor",
        "//tensor:arithmetic",
        "//tensor:datatypes",
        "//tensor/backends/ml_drift:arithmetic_ml_drift",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/cl:environment",
        "@ml_drift//ml_drift/cl:tensor",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common/task:tensor_desc",
    ],
)

cc_library(
    name = "ml_drift_model_runner_base",
    hdrs = ["ml_drift_model_runner_base.h"],
    deps = [
        ":ml_drift_dummy_weight_creator",
        "//tensor",
        "//tensor:arithmetic",
        "//tensor:datatypes",
        "//tensor/backends/ml_drift:arithmetic_ml_drift",
        "//tensor/backends/ml_drift:ml_drift_conversion",
        "//tensor/backends/ml_drift:ml_drift_helpers",
        "//tensor/internal:graph",
        "//tensor/internal:graph_probe",
        "//tensor/internal:graph_traversal",
        "//tensor/utils:macros",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:types",
        "@ml_drift//ml_drift/common/task:tensor_desc",
    ],
)

cc_library(
    name = "ml_drift_webgpu_model_runner",
    srcs = ["ml_drift_webgpu_model_runner.cc"],
    hdrs = ["ml_drift_webgpu_model_runner.h"],
    deps = [
        ":cache_file_util",
        ":ml_drift_model_runner_base",
        "//litert/cc:litert_tensor_buffer",
        "//litert/cc:litert_tensor_buffer_types",
        "//tensor:buffer",
        "//tensor/runners/litert:litert_buffer",
        "//tensor/utils:macros",
        "//tensor/utils:parallel",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/crc:crc32c",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@dawn//:webgpu_headers",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:executor",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:profiling_info",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/webgpu:compute_pipeline_cache",
        "@ml_drift//ml_drift/webgpu:environment",
        "@ml_drift//ml_drift/webgpu:execution_environment",
        "@ml_drift//ml_drift/webgpu:inference_context",
        "@ml_drift//ml_drift/webgpu:spatial_tensor",
        "@ml_drift//ml_drift/webgpu:webgpu_api_util",
        "@ml_drift//ml_drift/webgpu:webgpu_headers",
    ],
)

# Internal only: links the Vulkan loader for Dawn, which is not open source.
# copybara:uncomment_begin(google-only)
# cc_test(
#     name = "ml_drift_webgpu_model_runner_test",
#     srcs = ["ml_drift_webgpu_model_runner_test.cc"],
#     tags = ["requires-gpu-sm90-full"],  # Vulkan
#     deps = [
#         ":compiled_ml_drift_model_runner",
#         ":ml_drift_webgpu_model_runner",
#         "@com_google_googletest//:gtest_main",
#         "@com_google_absl//absl/status",
#         "@com_google_absl//absl/status:status_matchers",
#         "@com_google_absl//absl/status:statusor",
#         "@com_google_absl//absl/strings",
#         "@com_google_absl//absl/strings:string_view",
#         "@com_google_absl//absl/types:span",
#         "@ml_drift//ml_drift/common:precision",
#         "@ml_drift//ml_drift/webgpu:webgpu_headers",
#         "//litert/cc:litert_element_type",
#         "//litert/cc:litert_environment",
#         "//tensor",
#         "//tensor:arithmetic",
#         "//tensor:datatypes",
#         "//tensor/backends/ml_drift:arithmetic_ml_drift",
#         "//tensor/runners/litert:litert_buffer",
#         "//tensor/utils:matchers",
#         "//third_party/vulkan_loader",
#     ],
# )
# copybara:uncomment_end

cc_library(
    name = "compiled_ml_drift_model_runner_util",
    srcs = ["compiled_ml_drift_model_runner_util.cc"],
    hdrs = ["compiled_ml_drift_model_runner_util.h"],
    deps = [
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/backends/ml_drift:ml_drift_helpers",
        "//tensor/internal:graph",
        "//tensor/utils:macros",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common/task:profiling_info",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:weights_conversion",
        "@ml_drift//ml_drift/common/task:weights_layout",
    ],
)

cc_test(
    name = "compiled_ml_drift_model_runner_util_test",
    srcs = ["compiled_ml_drift_model_runner_util_test.cc"],
    # ml_drift/common headers fail to compile under OSS Linux's libstdc++ 8
    # sysroot.
    tags = ["no_oss"],
    deps = [
        ":compiled_ml_drift_model_runner_util",
        "//tensor",
        "//tensor:arithmetic",
        "//tensor:datatypes",
        "//tensor/backends/ml_drift:arithmetic_ml_drift",
        "//tensor/backends/ml_drift:ml_drift_helpers",
        "//tensor/internal:graph",
        "//tensor/internal:graph_traversal",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common/task:profiling_info",
        "@ml_drift//ml_drift/common/task:tensor_desc",
    ],
)

cc_library(
    name = "compiled_ml_drift_model_runner",
    hdrs = ["compiled_ml_drift_model_runner.h"],
    deps = [
        ":compiled_ml_drift_model_runner_util",
        ":ml_drift_dummy_weight_creator",
        "//tensor",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/backends/ml_drift:arithmetic_ml_drift",
        "//tensor/backends/ml_drift:ml_drift_conversion",
        "//tensor/backends/ml_drift:ml_drift_helpers",
        "//tensor/internal:graph",
        "//tensor/internal:graph_traversal",
        "//tensor/utils:macros",
        "//tensor/utils:parallel",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/container:node_hash_map",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:model_hints",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common:types",
        "@ml_drift//ml_drift/common:util",
        "@ml_drift//ml_drift/common/task:profiling_info",
        "@ml_drift//ml_drift/common/task:quant_params_conversion",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:weights_conversion",
        "@ml_drift//ml_drift/common/task:weights_layout",
    ],
)

# Host-only (no GPU) checks of the INT4 FullyConnected weight preparation.
cc_test(
    name = "compiled_ml_drift_model_runner_int4_test",
    srcs = ["compiled_ml_drift_model_runner_int4_test.cc"],
    # ml_drift/common/op_attrs.h fails to compile under OSS Linux's libstdc++ 8 sysroot.
    tags = ["no_oss"],
    deps = [
        ":compiled_ml_drift_model_runner",
        ":ml_drift_dummy_weight_creator",
        "//tensor/backends/ml_drift:ml_drift_helpers",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common:util",
        "@ml_drift//ml_drift/common/task:quant_params_conversion",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:weights_conversion",
        "@ml_drift//ml_drift/common/task:weights_layout",
    ],
)

cc_test(
    name = "compiled_ml_drift_model_runner_gpu_conversion_test",
    srcs = ["compiled_ml_drift_model_runner_gpu_conversion_test.cc"],
    tags = ["requires-gpu-sm90"],  # OpenCL/MIG-compatible
    deps = [
        ":compiled_ml_drift_model_runner",
        ":ml_drift_cl_model_runner",
        "//tensor",
        "//tensor:arithmetic",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/backends/ml_drift:arithmetic_ml_drift",
        "//tensor/utils:macros",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common/task:tensor_desc",
    ],
)

cc_test(
    name = "compiled_ml_drift_model_runner_test",
    srcs = ["compiled_ml_drift_model_runner_test.cc"],
    tags = ["requires-gpu-sm90"],  # OpenCL/MIG-compatible
    deps = [
        ":compiled_ml_drift_model_runner",
        ":ml_drift_cl_model_runner",
        "//tensor",
        "//tensor:arithmetic",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/backends/ml_drift:arithmetic_ml_drift",
        "//tensor/backends/ml_drift:ml_drift_helpers",
        "//tensor/examples/utils:minijson",
        "//tensor/internal:compile",
        "//tensor/internal:graph",
        "//tensor/internal:type_id",
        "//tensor/utils:macros",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common/task:profiling_info",
        "@ml_drift//ml_drift/common/task:tensor_desc",
    ],
)

# ML Drift over Metal (macOS / iOS). Apple platforms only; the header needs
# Objective-C++ (use `compiled_ml_drift_metal_model_runner` from C++).
objc_library(
    name = "ml_drift_metal_model_runner",
    srcs = ["ml_drift_metal_model_runner.mm"],
    hdrs = ["ml_drift_metal_model_runner.h"],
    # Required to prevent build errors when this target is reachable from the
    # deps of a Swift target.
    aspect_hints = ["//tools/build_defs/swift:no_module"],
    target_compatible_with = select({
        "@platforms//os:ios": [],
        "@platforms//os:macos": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        # Dependency placeholder: apple_frameworks Foundation,
        # Dependency placeholder: apple_frameworks Metal,
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common/task:profiling_info",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/metal:environment",
        "@ml_drift//ml_drift/metal:inference_context",
        "@ml_drift//ml_drift/metal:metal_spatial_tensor",
        "//tensor:buffer",
        "//tensor/utils:macros",
    ],
)

# C++ facade over `CompiledMlDriftModelRunner<MlDriftMetalBackend>` (Apple
# platforms only).
objc_library(
    name = "compiled_ml_drift_metal_model_runner",
    srcs = ["compiled_ml_drift_metal_model_runner.mm"],
    hdrs = ["compiled_ml_drift_metal_model_runner.h"],
    aspect_hints = ["//tools/build_defs/swift:no_module"],
    target_compatible_with = select({
        "@platforms//os:ios": [],
        "@platforms//os:macos": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":compiled_ml_drift_model_runner",
        ":ml_drift_metal_model_runner",
        "//tensor",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/time",
        "@ml_drift//ml_drift/common:precision",
    ],
)

# Validated opening of on-disk cache files and directories.
cc_library(
    name = "cache_file_util",
    srcs = ["cache_file_util.cc"],
    hdrs = ["cache_file_util.h"],
    deps = [
        "@com_google_absl//absl/random",
        "@com_google_absl//absl/random:distributions",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_test(
    name = "cache_file_util_test",
    srcs = ["cache_file_util_test.cc"],
    deps = [
        ":cache_file_util",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "kernel_tuning_cache",
    srcs = ["kernel_tuning_cache.cc"],
    hdrs = ["kernel_tuning_cache.h"],
    deps = [
        ":cache_file_util",
        ":persistent_weight_cache",
        "//tensor/backends/ml_drift:ml_drift_tuning_config",
        "//tensor/utils:macros",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/crc:crc32c",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_test(
    name = "kernel_tuning_cache_test",
    srcs = ["kernel_tuning_cache_test.cc"],
    # persistent_weight_cache pulls in ml_drift headers, which fail to compile
    # under OSS Linux's libstdc++ 8 sysroot.
    tags = ["no_oss"],
    deps = [
        ":kernel_tuning_cache",
        ":persistent_weight_cache",
        "//tensor/backends/ml_drift:ml_drift_tuning_config",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/crc:crc32c",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)

# Packed GPU weights persisted across runs (`SharedWeightsCache` warm start).
cc_library(
    name = "persistent_weight_cache",
    srcs = ["persistent_weight_cache.cc"],
    hdrs = ["persistent_weight_cache.h"],
    deps = [
        ":cache_file_util",
        "//ml_drift_delegate/delegate/serialization_weight_cache",
        "//ml_drift_delegate/delegate/serialization_weight_cache:cache_builder",
        "//ml_drift_delegate/delegate/serialization_weight_cache:file_util",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/crc:crc32c",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@farmhash_archive//:farmhash",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common/task:tensor_desc",
    ],
)

cc_test(
    name = "persistent_weight_cache_test",
    srcs = ["persistent_weight_cache_test.cc"],
    # ml_drift headers fail to compile under OSS Linux's libstdc++ 8 sysroot.
    tags = ["no_oss"],
    deps = [
        ":persistent_weight_cache",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common/task:tensor_desc",
    ],
)

cc_library(
    name = "ml_drift_model_stage",
    hdrs = ["ml_drift_model_stage.h"],
    deps = [
        ":compiled_ml_drift_model_runner",
        ":ml_drift_cl_model_runner",
        "//litert/cc:litert_element_type",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_tensor_buffer_types",
        "//tensor",
        "//tensor:datatypes",
        "//tensor/runners:model_chain",
        "//tensor/runners/litert:litert_buffer",
        "//tensor/utils:macros",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@ml_drift//ml_drift/cl:environment",
        "@ml_drift//ml_drift/common:precision",
    ],
)

cc_test(
    name = "ml_drift_model_stage_test",
    srcs = ["ml_drift_model_stage_test.cc"],
    data = [
        "//litert/test:tflite_test_data",
    ],
    tags = ["requires-gpu-sm90"],  # OpenCL/MIG-compatible
    deps = [
        ":compiled_ml_drift_model_runner",
        ":ml_drift_cl_model_runner",
        ":ml_drift_model_stage",
        "//litert/cc:litert_common",
        "//litert/cc:litert_element_type",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_options",
        "//litert/cc:litert_tensor_buffer_types",
        "//litert/test:common",
        "//litert/test:simple_model",
        "//tensor",
        "//tensor:arithmetic",
        "//tensor:datatypes",
        "//tensor/backends/ml_drift:arithmetic_ml_drift",
        "//tensor/runners:model_chain",
        "//tensor/runners/litert:litert_buffer",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/common:precision",
    ],
)
