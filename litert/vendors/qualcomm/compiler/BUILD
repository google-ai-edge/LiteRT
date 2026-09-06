# Copyright 2024 Google LLC.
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
# Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

load("@rules_shell//shell:sh_test.bzl", "sh_test")
load(
    "//litert/build_common:litert_build_defs.bzl",
    "gtest_main_no_heapcheck_deps",
    "litert_bin",
    "litert_dynamic_lib",
    "litert_lib",
    "litert_test",
)
load("//litert/build_common:special_rule.bzl", "litert_android_linkopts")
load("//litert/integration_test:litert_device.bzl", "litert_device_exec")

package(
    # copybara:uncomment default_applicable_licenses = ["@org_tensorflow//tensorflow:license"],
    default_visibility = [
        "//visibility:private",
    ],
    features = ["-layering_check"],  # buildifier: disable=no-layering-check
)

litert_dynamic_lib(
    name = "qnn_compiler_plugin",
    srcs = ["qnn_compiler_plugin.cc"],
    hdrs = ["//litert/vendors/c:litert_compiler_plugin.h"],
    copts = [
        "-Os",
        "-fno-exceptions",
        "-fno-unwind-tables",
        "-fno-asynchronous-unwind-tables",
        "-ffunction-sections",
        "-fdata-sections",
    ],
    export_litert_only = True,
    linkopts = litert_android_linkopts() + [
        "-Wl,-soname=libLiteRtCompilerPlugin_Qualcomm.so",
        # Wheel package places the shared library in the root directory.
        "-Wl,-rpath,$$ORIGIN/../../..",
    ],
    shared_lib_name = "qnn_compiler_plugin_so",
    so_name = "libLiteRtCompilerPlugin_Qualcomm.so",
    ungrte = True,
    visibility = [
        "//ci/tools/python/wheel:__subpackages__",
        "//litert:__subpackages__",
        "//litert:litert_friends",
    ],
    deps = [
        ":qnn_compose_graph",
        "//litert/c:litert_any",
        "//litert/c:litert_builder_header",
        "//litert/c:litert_common",
        "//litert/c:litert_environment_options_header",
        "//litert/c:litert_model_header",
        "//litert/c:litert_opaque_options_header",
        "//litert/c:litert_options_header",
        "//litert/c/internal:litert_logging",
        "//litert/c/internal:litert_logging_helper_with_compiler_context",
        "//litert/c/options:litert_qualcomm_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc/internal:litert_context_wrapper",
        "//litert/cc/internal:litert_handle",
        "//litert/cc/internal:litert_options_wrapper",
        "//litert/cc/options:litert_qualcomm_options",
        "//litert/compiler/cc:litert_model",
        "//litert/vendors/c:litert_compiler_plugin_api",
        "//litert/vendors/qualcomm:common",
        "//litert/vendors/qualcomm:qnn_manager",
        "//litert/vendors/qualcomm/compiler/transformations:attention_chunk_transformation",
        "//litert/vendors/qualcomm/compiler/transformations:entry_embedding_transformation",
        "//litert/vendors/qualcomm/compiler/transformations:fold_const_dequantize",
        "//litert/vendors/qualcomm/compiler/transformations:gqa_transformation",
        "//litert/vendors/qualcomm/compiler/transformations:legalize_int32_ops_transformation",
        "//litert/vendors/qualcomm/compiler/transformations:mlp_quant_transformation",
        "//litert/vendors/qualcomm/compiler/transformations:orphan_cleanup_transformation",
        "//litert/vendors/qualcomm/compiler/transformations:rope_transformation",
        "//litert/vendors/qualcomm/core:common",
        "//litert/vendors/qualcomm/core:tensor_pool",
        "//litert/vendors/qualcomm/core/backends:backend_factory",
        "//litert/vendors/qualcomm/core/backends:qnn_backend",
        "//litert/vendors/qualcomm/core/schema:soc_table",
        "//litert/vendors/qualcomm/core/utils:miscs",
        "//litert/vendors/qualcomm/core/wrappers:op_wrapper",
        "//litert/vendors/qualcomm/core/wrappers:tensor_wrapper",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@qairt//:qnn_lib_headers",
    ] + select({
        "//litert:linux_x86_64": [
            "@qairt//:libQnnHtp.so",
            "@qairt//:libQnnIr.so",
            "@qairt//:libQnnLpai.so",
            "@qairt//:libQnnSaver.so",
            "@qairt//:libQnnSystem.so",
            # copybara:uncomment_begin(google-only)
            # "@qairt//:linux_deps",
            # copybara:uncomment_end
        ],
        "//conditions:default": [],
    }),
)

litert_bin(
    name = "LiteRtCompilerPlugin_Qualcomm",
    srcs = [
        "qnn_compiler_plugin.cc",
        "//litert/vendors/c:litert_compiler_plugin.h",
    ],
    copts = select({
        "//litert/runtime/dispatch:windows_msvc": [
            "/DLITERT_COMPILE_LIBRARY",
            "/wd4018",  # -Wno-sign-compare
        ],
        "//litert/runtime/dispatch:windows_lexan": [
            "-DLITERT_COMPILE_LIBRARY",
            "-Wno-sign-compare",
        ],
        "//conditions:default": [],
    }),
    linkshared = 1,
    linkstatic = 1,
    tags = [
        "nobuilder",
        "notap",
        "windows",
    ],
    target_compatible_with = select({
        "//litert:windows": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    visibility = ["//visibility:public"],
    deps = [
        ":qnn_compose_graph",
        "//litert/c:litert_any",
        "//litert/c:litert_builder_header",
        "//litert/c:litert_common",
        "//litert/c:litert_environment_options",
        "//litert/c:litert_model_header",
        "//litert/c:litert_opaque_options_header",
        "//litert/c:litert_options_header",
        "//litert/c/internal:litert_logging",
        "//litert/c/internal:litert_logging_helper_with_compiler_context",
        "//litert/c/options:litert_qualcomm_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc/internal:litert_context_wrapper",
        "//litert/cc/internal:litert_handle",
        "//litert/cc/internal:litert_options_wrapper",
        "//litert/cc/options:litert_qualcomm_options",
        "//litert/compiler/cc:litert_model",
        "//litert/vendors/c:litert_compiler_plugin_api",
        "//litert/vendors/cc:namespace_heuristics",
        "//litert/vendors/qualcomm:common",
        "//litert/vendors/qualcomm:qnn_manager",
        "//litert/vendors/qualcomm/compiler/transformations:attention_chunk_transformation",
        "//litert/vendors/qualcomm/compiler/transformations:entry_embedding_transformation",
        "//litert/vendors/qualcomm/compiler/transformations:fold_const_dequantize",
        "//litert/vendors/qualcomm/compiler/transformations:gqa_transformation",
        "//litert/vendors/qualcomm/compiler/transformations:legalize_int32_ops_transformation",
        "//litert/vendors/qualcomm/compiler/transformations:mlp_quant_transformation",
        "//litert/vendors/qualcomm/compiler/transformations:orphan_cleanup_transformation",
        "//litert/vendors/qualcomm/compiler/transformations:rope_transformation",
        "//litert/vendors/qualcomm/core:common",
        "//litert/vendors/qualcomm/core:tensor_pool",
        "//litert/vendors/qualcomm/core/backends:backend_factory",
        "//litert/vendors/qualcomm/core/schema:soc_table",
        "//litert/vendors/qualcomm/core/utils:miscs",
        "//litert/vendors/qualcomm/core/wrappers:op_wrapper",
        "//litert/vendors/qualcomm/core/wrappers:tensor_wrapper",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@qairt//:qnn_lib_headers",
    ],
)

litert_test(
    name = "qnn_compiler_plugin_test",
    srcs = ["qnn_compiler_plugin_test.cc"],
    copts = ["-DGOOGLE_COMMANDLINEFLAGS_FULL_API=1"],
    data = [
        "//litert/test:mlir_test_data",
        "//litert/test:tflite_test_data",
    ],
    linkstatic = True,
    no_main = True,
    tags = [
        "noasan",
        "nomsan",
        "nosan",
        "notsan",
    ],
    # This test can be run only on Android and Linux.
    target_compatible_with = select({
        "//litert:android": [],
        "//litert:linux_x86_64": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    ungrte = True,
    use_sys_malloc = True,
    deps = [
        ":qnn_compiler_plugin",  # buildcleaner: keep
        "//litert/c:litert_any",
        "//litert/c:litert_common",
        "//litert/c:litert_environment_options_header",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_abi_header",
        "//litert/c/internal:litert_compiler_context",
        "//litert/c/internal:litert_logging",
        "//litert/c/options:litert_qualcomm_options",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_options",
        "//litert/cc/internal:litert_extended_model",
        "//litert/cc/internal:litert_model_predicates",
        "//litert/cc/options:litert_qualcomm_options",
        "//litert/compiler/cc:litert_model",
        "//litert/core:environment_options",
        "//litert/core/model:model_testonly",
        "//litert/test:common",
        "//litert/test:load_test_model",
        "//litert/test:matchers",
        "//litert/test:test_models",
        "//litert/vendors/c:litert_compiler_plugin",
        "//litert/vendors/c:litert_compiler_plugin_api",
        "//litert/vendors/cc:litert_compiler_plugin",
        "//litert/vendors/qualcomm/core/schema:soc_table",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/strings:string_view",
        "@qairt//:qnn_lib_headers",
    ] + select({
        "//litert:linux_x86_64": [
            # copybara:uncomment_begin(google-only)
            # "@qairt//:linux_deps",
            # copybara:uncomment_end
        ],
        "//conditions:default": [],
    }) + gtest_main_no_heapcheck_deps(),
)

litert_device_exec(
    name = "qnn_compiler_plugin_device_test",
    backend_id = "qualcomm",
    data = ["//litert/test:testdata"],
    target = ":qnn_compiler_plugin_test",
)

litert_lib(
    name = "quant_override_loader",
    srcs = ["quant_override_loader.cc"],
    hdrs = ["quant_override_loader.h"],
    deps = [
        "//litert/c/internal:litert_logging",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/strings:string_view",
        "@com_github_nlohmann_json//:json",
        "@qairt//:qnn_lib_headers",
    ],
)

litert_test(
    name = "quant_override_loader_test",
    srcs = ["quant_override_loader_test.cc"],
    linkstatic = True,
    no_main = True,
    tags = [
        "noasan",
        "nomsan",
        "nosan",
        "notsan",
    ],
    target_compatible_with = select({
        "@platforms//os:android": [],
        "@platforms//os:linux": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    ungrte = True,
    deps = [
        ":quant_override_loader",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_googletest//:gtest_main",
        "@com_github_nlohmann_json//:json",
        "@qairt//:qnn_lib_headers",
    ],
)

litert_lib(
    name = "quant_apply",
    srcs = ["quant_apply.cc"],
    hdrs = ["quant_apply.h"],
    deps = [
        ":quant_override_loader",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_logging",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "//litert/vendors/qualcomm/core/wrappers:tensor_wrapper",
        "@qairt//:qnn_lib_headers",
    ],
)

litert_test(
    name = "quant_apply_test",
    srcs = ["quant_apply_test.cc"],
    linkstatic = True,
    no_main = True,
    tags = [
        "noasan",
        "nomsan",
        "nosan",
        "notsan",
    ],
    target_compatible_with = select({
        "@platforms//os:android": [],
        "@platforms//os:linux": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    ungrte = True,
    deps = [
        ":quant_apply",
        ":quant_override_loader",
        "//litert/vendors/qualcomm/core:tensor_pool",
        "//litert/vendors/qualcomm/core/wrappers:tensor_wrapper",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@qairt//:qnn_lib_headers",
    ],
)

litert_lib(
    name = "qnn_compose_graph",
    srcs = ["qnn_compose_graph.cc"],
    hdrs = ["qnn_compose_graph.h"],
    features = ["-layering_check"],  # buildifier: disable=no-layering-check
    deps = [
        ":graph_mapper",
        ":quant_apply",
        ":quant_override_loader",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c:litert_op_options_header",
        "//litert/c/internal:litert_compiler_context_header",
        "//litert/c/internal:litert_logging",
        "//litert/cc:litert_element_type",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/compiler/cc:litert_model",
        "//litert/compiler/cc:litert_op_options",
        "//litert/vendors/cc:namespace_heuristics",
        "//litert/vendors/qualcomm:common",
        "//litert/vendors/qualcomm:qnn_manager",
        "//litert/vendors/qualcomm/core:common",
        "//litert/vendors/qualcomm/core:op_code",
        "//litert/vendors/qualcomm/core:tensor_pool",
        "//litert/vendors/qualcomm/core/backends:qnn_backend",
        "//litert/vendors/qualcomm/core/builders:addn_op_builder",
        "//litert/vendors/qualcomm/core/builders:arg_min_max_op_builder",
        "//litert/vendors/qualcomm/core/builders:broadcast_to_op_builder",
        "//litert/vendors/qualcomm/core/builders:cast_op_builder",
        "//litert/vendors/qualcomm/core/builders:concatenation_op_builder",
        "//litert/vendors/qualcomm/core/builders:conv2d_op_builder",
        "//litert/vendors/qualcomm/core/builders:conv3d_op_builder",
        "//litert/vendors/qualcomm/core/builders:cumsum_op_builder",
        "//litert/vendors/qualcomm/core/builders:custom_op_builder",
        "//litert/vendors/qualcomm/core/builders:depthwise_conv2d_op_builder",
        "//litert/vendors/qualcomm/core/builders:detection_postprocess_op_builder",
        "//litert/vendors/qualcomm/core/builders:dynamic_update_slice_op_builder",
        "//litert/vendors/qualcomm/core/builders:elementwise_op_builder",
        "//litert/vendors/qualcomm/core/builders:embedding_lookup_op_builder",
        "//litert/vendors/qualcomm/core/builders:fully_connected_op_builder",
        "//litert/vendors/qualcomm/core/builders:gather_op_builder",
        "//litert/vendors/qualcomm/core/builders:gathernd_op_builder",
        "//litert/vendors/qualcomm/core/builders:gelu_op_builder",
        "//litert/vendors/qualcomm/core/builders:group_norm_op_builder",
        "//litert/vendors/qualcomm/core/builders:l2_norm_op_builder",
        "//litert/vendors/qualcomm/core/builders:layer_norm_op_builder",
        "//litert/vendors/qualcomm/core/builders:leaky_relu_op_builder",
        "//litert/vendors/qualcomm/core/builders:local_response_norm_op_builder",
        "//litert/vendors/qualcomm/core/builders:log_softmax_op_builder",
        "//litert/vendors/qualcomm/core/builders:logistic_op_builder",
        "//litert/vendors/qualcomm/core/builders:matmul_op_builder",
        "//litert/vendors/qualcomm/core/builders:onehot_op_builder",
        "//litert/vendors/qualcomm/core/builders:op_builder",
        "//litert/vendors/qualcomm/core/builders:pack_op_builder",
        "//litert/vendors/qualcomm/core/builders:pad_op_builder",
        "//litert/vendors/qualcomm/core/builders:pool2d_op_builder",
        "//litert/vendors/qualcomm/core/builders:prelu_op_builder",
        "//litert/vendors/qualcomm/core/builders:quantize_op_builder",
        "//litert/vendors/qualcomm/core/builders:reduce_op_builder",
        "//litert/vendors/qualcomm/core/builders:relu6_op_builder",
        "//litert/vendors/qualcomm/core/builders:relu_0to1_op_builder",
        "//litert/vendors/qualcomm/core/builders:relu_n1to1_op_builder",
        "//litert/vendors/qualcomm/core/builders:relu_op_builder",
        "//litert/vendors/qualcomm/core/builders:reshape_op_builder",
        "//litert/vendors/qualcomm/core/builders:resize_op_builder",
        "//litert/vendors/qualcomm/core/builders:reverse_op_builder",
        "//litert/vendors/qualcomm/core/builders:rms_norm_op_builder",
        "//litert/vendors/qualcomm/core/builders:scatter_nd_op_builder",
        "//litert/vendors/qualcomm/core/builders:select_op_builder",
        "//litert/vendors/qualcomm/core/builders:slice_op_builder",
        "//litert/vendors/qualcomm/core/builders:softmax_op_builder",
        "//litert/vendors/qualcomm/core/builders:spatial_transform_nd_op_builder",
        "//litert/vendors/qualcomm/core/builders:spatial_transform_op_builder",
        "//litert/vendors/qualcomm/core/builders:split_op_builder",
        "//litert/vendors/qualcomm/core/builders:splitv_op_builder",
        "//litert/vendors/qualcomm/core/builders:squeeze_op_builder",
        "//litert/vendors/qualcomm/core/builders:strided_slice_op_builder",
        "//litert/vendors/qualcomm/core/builders:tanh_op_builder",
        "//litert/vendors/qualcomm/core/builders:tile_op_builder",
        "//litert/vendors/qualcomm/core/builders:topk_op_builder",
        "//litert/vendors/qualcomm/core/builders:transpose_conv3d_op_builder",
        "//litert/vendors/qualcomm/core/builders:transpose_conv_op_builder",
        "//litert/vendors/qualcomm/core/builders:transpose_op_builder",
        "//litert/vendors/qualcomm/core/builders:unpack_op_builder",
        "//litert/vendors/qualcomm/core/dump:dump_graph",
        "//litert/vendors/qualcomm/core/schema:soc_table",
        "//litert/vendors/qualcomm/core/transformation:graph_to_graph",
        "//litert/vendors/qualcomm/core/utils:flexbuffer_helpers",
        "//litert/vendors/qualcomm/core/utils:log",
        "//litert/vendors/qualcomm/core/utils:miscs",
        "//litert/vendors/qualcomm/core/wrappers:op_wrapper",
        "//litert/vendors/qualcomm/core/wrappers:quantize_params_wrapper",
        "//litert/vendors/qualcomm/core/wrappers:tensor_wrapper",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@flatbuffers",
        "@qairt//:qnn_lib_headers",
    ],
)

litert_test(
    name = "qnn_compose_graph_test",
    srcs = ["qnn_compose_graph_test.cc"],
    linkstatic = True,
    no_main = True,
    tags = [
        "noasan",
        "nomsan",
        "nosan",
        "notsan",
    ],
    target_compatible_with = select({
        "@platforms//os:android": [],
        "@platforms//os:linux": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    ungrte = True,
    deps = [
        ":qnn_compose_graph",
        "//litert/vendors/qualcomm/core:tensor_pool",
        "//litert/vendors/qualcomm/core/wrappers:op_wrapper",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
        "@qairt//:qnn_lib_headers",
    ],
)

litert_lib(
    name = "graph_mapper",
    srcs = ["graph_mapper.cc"],
    hdrs = ["graph_mapper.h"],
    features = ["-layering_check"],  # buildifier: disable=no-layering-check
    visibility = ["//litert:__subpackages__"],
    deps = [
        "//litert/c:litert_common",
        "//litert/cc:litert_element_type",
        "//litert/cc:litert_macros",
        "//litert/compiler/cc:litert_model",
        "//litert/vendors/qualcomm:common",
        "//litert/vendors/qualcomm:qnn_manager",
        "//litert/vendors/qualcomm/core:common",
        "//litert/vendors/qualcomm/core/backends:graph_config_builder",
        "//litert/vendors/qualcomm/core/backends:qnn_backend",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@qairt//:qnn_lib_headers",
    ],
)

sh_test(
    name = "qualcomm_compiler_plugin_so_symbol_test",
    srcs = ["//litert/test:litert_compiler_plugin_symbol_test.sh"],
    args = [
        "$(rootpath :qnn_compiler_plugin_so)",
    ],
    data = [
        ":qnn_compiler_plugin_so",
    ],
)
