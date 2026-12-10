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

load("@rules_shell//shell:sh_test.bzl", "sh_test")
load("//litert/build_common:litert_build_defs.bzl", "litert_bin", "litert_dynamic_lib", "litert_lib", "litert_test")

package(
    # copybara:uncomment default_applicable_licenses = ["@org_tensorflow//tensorflow:license"],
    default_visibility = ["//litert:__subpackages__"],
)

# copybara:uncomment_begin(google-only)
# # End-to-end NPU compilation only works on Linux x86_64 for now; the default
# # branch is kept for Android/Windows build compatibility and will not work e2e.
# _OPENVINO_DEPS = select({
#     "//litert:linux_x86_64": [
#         "@intel_openvino//:openvino_headers",
#         "//third_party/openvino_npu_compiler:openvino_runtime",
#     ],
#     "//conditions:default": [
#         "@intel_openvino//:openvino",
#     ],
# })
# copybara:uncomment_end
# copybara:comment_begin(oss-only)
_OPENVINO_DEPS = ["@intel_openvino//:openvino"]
# copybara:comment_end

# MSVC-style compilers (cl.exe, clang-cl) enable C++ exceptions with /EHsc;
# -fexceptions is not an MSVC flag.
_EXCEPTIONS_COPTS = select({
    "//litert/runtime/dispatch:windows_msvc": ["/EHsc"],
    "//conditions:default": ["-fexceptions"],
})

litert_lib(
    name = "openvino_soc_config",
    srcs = ["openvino_soc_config.cc"],
    hdrs = ["openvino_soc_config.h"],
    copts = _EXCEPTIONS_COPTS,
    features = ["-use_header_modules"],  # Incompatible with -fexceptions.
    deps = [
        "//litert/c:litert_common",
        "//litert/c/internal:litert_logging",
        "//litert/cc:litert_macros",
        "@com_google_absl//absl/strings:string_view",
    ] + _OPENVINO_DEPS,
)

litert_lib(
    name = "npu_optimizer",
    srcs = ["npu_optimizer.cc"],
    hdrs = ["npu_optimizer.h"],
    copts = _EXCEPTIONS_COPTS,
    features = ["-use_header_modules"],  # Incompatible with -fexceptions.
    deps = [
        ":weight_bank_attributes",
        "//litert/c/internal:litert_logging",
        "//litert/vendors/intel_openvino:hfa_history",
    ] + _OPENVINO_DEPS,
)

litert_test(
    name = "npu_optimizer_test",
    srcs = ["npu_optimizer_test.cc"],
    copts = ["-fexceptions"],
    features = ["-use_header_modules"],  # Incompatible with -fexceptions.
    tags = [
        "manual",
        "nobuilder",
        "notap",
    ],
    deps = [
        ":npu_optimizer",
        "//litert/vendors/intel_openvino:hfa_history",
    ] + _OPENVINO_DEPS,
)

litert_lib(
    name = "encoded_weights_store",
    srcs = ["encoded_weights_store.cc"],
    hdrs = ["encoded_weights_store.h"],
    copts = ["-fexceptions"],
    features = ["-use_header_modules"],  # Incompatible with -fexceptions.
    deps = [
        "//litert/c:litert_model_types",
        "//litert/compiler/cc:litert_model",
        "@com_google_absl//absl/types:span",
    ],
)

litert_lib(
    name = "weight_bank",
    srcs = ["weight_bank.cc"],
    hdrs = ["weight_bank.h"],
    copts = _EXCEPTIONS_COPTS,
    features = ["-use_header_modules"],  # Incompatible with -fexceptions.
    deps = [
        ":encoded_weights_store",
        "//litert/c:litert_common",
        "//litert/c/internal:litert_logging",
        "//litert/compiler/cc:litert_model",
        "@com_google_absl//absl/types:span",
    ],
)

litert_test(
    name = "weight_bank_test",
    srcs = ["weight_bank_test.cc"],
    copts = ["-fexceptions"],
    data = [
        "//litert/test:mlir_test_data",
        "//litert/test:tflite_test_data",
    ],
    features = ["-use_header_modules"],  # Incompatible with -fexceptions.
    tags = [
        "manual",
        "nobuilder",
        "notap",
    ],
    deps = [
        ":encoded_weights_store",
        ":weight_bank",
        "//litert/c:litert_common",
        "//litert/c:litert_model",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/cc:litert_buffer_ref",
        "//litert/cc/internal:litert_extended_model",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/test:common",
        "//litert/test:load_test_model",
        "//litert/test:test_models",
    ] + _OPENVINO_DEPS,
)

litert_lib(
    name = "global_graph",
    srcs = ["global_graph.cc"],
    hdrs = ["global_graph.h"],
    copts = _EXCEPTIONS_COPTS,
    features = ["-use_header_modules"],  # Incompatible with -fexceptions.
    visibility = ["//litert/vendors/intel_openvino:__subpackages__"],
    deps = [
        "//litert/c:litert_common",
        "//litert/cc:litert_expected",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/types:span",
    ],
)

litert_test(
    name = "global_graph_test",
    srcs = ["global_graph_test.cc"],
    copts = ["-fexceptions"],
    features = ["-use_header_modules"],  # Incompatible with -fexceptions.
    # No OpenVINO runtime dependency (pure container serialize/parse logic), so
    # this builds and runs in CI on plain CPU -- unlike the other intel_openvino
    # tests, which link @intel_openvino and need the OV runtime/hardware.
    deps = [
        ":global_graph",
        "@com_google_absl//absl/types:span",
    ],
)

litert_lib(
    name = "weights_to_parameters",
    srcs = ["weights_to_parameters.cc"],
    hdrs = ["weights_to_parameters.h"],
    copts = _EXCEPTIONS_COPTS,
    features = ["-use_header_modules"],  # Incompatible with -fexceptions.
    deps = [
        ":weight_bank",
    ] + _OPENVINO_DEPS,
)

litert_test(
    name = "weights_to_parameters_test",
    srcs = ["weights_to_parameters_test.cc"],
    copts = ["-fexceptions"],
    data = [
        "//litert/test:mlir_test_data",
        "//litert/test:tflite_test_data",
    ],
    features = ["-use_header_modules"],  # Incompatible with -fexceptions.
    tags = [
        "manual",
        "nobuilder",
        "notap",
    ],
    deps = [
        ":graph_iterator",
        ":weight_bank",
        ":weights_to_parameters",
        "//litert/c:litert_model",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/cc/internal:litert_extended_model",
        "//litert/compiler/cc:litert_model",
        "//litert/test:common",
        "//litert/test:load_test_model",
        "//litert/test:test_models",
    ] + _OPENVINO_DEPS,
)

litert_lib(
    name = "weight_bank_attributes",
    hdrs = ["weight_bank_attributes.h"],
    copts = _EXCEPTIONS_COPTS,
    features = ["-use_header_modules"],  # Incompatible with -fexceptions.
    deps = _OPENVINO_DEPS,
)

litert_lib(
    name = "alias_shared_constants",
    srcs = [
        "alias_shared_constants.cc",
        # Vendored OpenVINO dev_api header (not in the runtime SDK; symbols
        # exported by libopenvino.so). Tags weight Constants with
        # WeightlessCacheAttribute on the NPU shared path.
        "weightless_caching_attributes.hpp",
    ],
    hdrs = ["alias_shared_constants.h"],
    copts = _EXCEPTIONS_COPTS,
    features = ["-use_header_modules"],  # Incompatible with -fexceptions.
    deps = [
        ":weight_bank",
        ":weight_bank_attributes",
        "//litert/c/internal:litert_logging",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/types:span",
        "@farmhash_archive//:farmhash",
    ] + _OPENVINO_DEPS,
)

litert_test(
    name = "alias_shared_constants_test",
    srcs = [
        "alias_shared_constants_test.cc",
        "weightless_caching_attributes.hpp",
    ],
    copts = ["-fexceptions"],
    data = [
        "//litert/test:mlir_test_data",
        "//litert/test:tflite_test_data",
    ],
    features = ["-use_header_modules"],  # Incompatible with -fexceptions.
    tags = [
        "manual",
        "nobuilder",
        "notap",
    ],
    deps = [
        ":alias_shared_constants",
        ":graph_iterator",
        ":weight_bank",
        ":weight_bank_attributes",
        "//litert/c:litert_runtime_c_api_shared_lib",
        "//litert/c/internal:litert_compiler_context",
        "//litert/cc/internal:litert_extended_model",
        "//litert/compiler/cc:litert_model",
        "//litert/test:common",
        "//litert/test:load_test_model",
        "//litert/test:test_models",
        "@com_google_absl//absl/types:span",
    ] + _OPENVINO_DEPS,
)

litert_lib(
    name = "openvino_compile_context",
    srcs = ["openvino_compile_context.cc"],
    hdrs = ["openvino_compile_context.h"],
    copts = _EXCEPTIONS_COPTS,
    features = ["-use_header_modules"],  # Incompatible with -fexceptions.
    deps = [
        ":npu_optimizer",
        ":openvino_soc_config",
        "//litert/c:litert_common",
        "//litert/c/internal:litert_logging",
        "//litert/c/options:litert_intel_openvino_options",
        "//litert/cc:litert_expected",
        "//litert/cc/options:litert_intel_openvino_options",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ] + _OPENVINO_DEPS,
)

litert_test(
    name = "openvino_compile_context_test",
    srcs = ["openvino_compile_context_test.cc"],
    copts = ["-fexceptions"],
    features = ["-use_header_modules"],  # Incompatible with -fexceptions.
    tags = [
        "manual",
        "nobuilder",
        "notap",
    ],
    deps = [
        ":openvino_compile_context",
        "//litert/c:litert_common",
        "//litert/c/options:litert_intel_openvino_options",
        "//litert/cc:litert_expected",
        "//litert/cc/options:litert_intel_openvino_options",
    ] + _OPENVINO_DEPS,
)

litert_lib(
    name = "npudsl_compiler",
    srcs = ["npudsl_compiler.cc"],
    hdrs = ["npudsl_compiler.h"],
    copts = _EXCEPTIONS_COPTS,
    features = ["-use_header_modules"],  # Incompatible with -fexceptions.
    deps = [
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_logging",
        "//litert/cc:litert_element_type",
        "//litert/cc:litert_expected",
        "//litert/compiler/cc:litert_model",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

litert_test(
    name = "npudsl_compiler_test",
    srcs = ["npudsl_compiler_test.cc"],
    copts = _EXCEPTIONS_COPTS,
    features = ["-use_header_modules"],  # Incompatible with -fexceptions.
    # No OpenVINO runtime dependency (pure subgraph matching & bundle packing).
    deps = [
        ":npudsl_compiler",
        "//litert/c:litert_common",
        "@com_google_absl//absl/strings:string_view",
    ],
)

litert_dynamic_lib(
    name = "openvino_compiler_plugin",
    srcs = [
        "openvino_compiler_plugin.cc",
    ],
    hdrs = [
        "//litert/vendors/c:litert_compiler_plugin.h",
    ],
    copts = ["-fexceptions"] + select({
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
    export_litert_only = True,
    features = ["-use_header_modules"],  # Incompatible with -fexceptions.
    shared_lib_name = "intel_openvino_compiler_plugin_so",
    so_name = "libLiteRtCompilerPlugin_IntelOpenvino.so",
    ungrte = True,
    visibility = [
        "//ci/tools/python/wheel:__subpackages__",
        "//litert:__subpackages__",
    ],
    deps = [
        ":alias_shared_constants",
        ":encoded_weights_store",
        ":global_graph",
        ":graph_iterator",
        ":npudsl_compiler",
        ":openvino_compile_context",
        ":openvino_soc_config",
        ":weight_bank",
        ":weights_to_parameters",
        "//litert/c:litert_builder_header",
        "//litert/c:litert_common",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_logging",
        "//litert/c/internal:litert_logging_helper_with_compiler_context",
        "//litert/c/options:litert_intel_openvino_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc/internal:litert_context_wrapper",
        "//litert/cc/internal:litert_handle",
        "//litert/cc/internal:litert_opaque_options_wrapper",
        "//litert/cc/internal:litert_options_wrapper",
        "//litert/cc/options:litert_intel_openvino_options",
        "//litert/compiler/cc:litert_model",
        "//litert/compiler/cc:litert_op_options",
        "//litert/vendors/c:litert_compiler_plugin_api",
        "//litert/vendors/intel_openvino:bytecode_header",
        "//litert/vendors/intel_openvino:openvino_version_info",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@flatbuffers",  # keep
    ] + _OPENVINO_DEPS,
)

litert_bin(
    name = "LiteRtCompilerPlugin_IntelOpenvino",
    srcs = [
        "openvino_compiler_plugin.cc",
    ],
    copts = _EXCEPTIONS_COPTS + select({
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
    features = ["-use_header_modules"],  # Incompatible with -fexceptions.
    linkshared = 1,
    tags = [
        "nobuilder",
        "notap",
        "windows",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":alias_shared_constants",
        ":encoded_weights_store",
        ":global_graph",
        ":graph_iterator",
        ":npudsl_compiler",
        ":litert_compiler_plugin_c_api",
        ":openvino_compile_context",
        ":openvino_soc_config",
        ":weight_bank",
        ":weights_to_parameters",
        "//litert/c:litert_common",
        "//litert/c:litert_op_code",
        "//litert/c:litert_op_options_header",
        "//litert/c/internal:litert_logging",
        "//litert/c/internal:litert_logging_helper_with_compiler_context",
        "//litert/c/options:litert_compiler_options",
        "//litert/c/options:litert_intel_openvino_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc/internal:litert_context_wrapper",
        "//litert/cc/internal:litert_handle",
        "//litert/cc/internal:litert_opaque_options_wrapper",
        "//litert/cc/internal:litert_options_wrapper",
        "//litert/cc/options:litert_intel_openvino_options",
        "//litert/compiler/cc:litert_model",
        "//litert/compiler/cc:litert_op_options",
        "//litert/vendors/c:litert_compiler_plugin_api",
        "//litert/vendors/intel_openvino:bytecode_header",
        "//litert/vendors/intel_openvino:openvino_version_info",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/types:span",
        "@flatbuffers",
    ] + _OPENVINO_DEPS,
)

alias(
    name = "LiteRtCompilerPlugin",
    actual = ":LiteRtCompilerPlugin_IntelOpenvino",
    visibility = ["//visibility:public"],
)

litert_lib(
    name = "litert_compiler_plugin_c_api",
    hdrs = [
        "//litert/vendors/c:litert_compiler_plugin.h",
    ],
    copts = _EXCEPTIONS_COPTS,
    features = ["-use_header_modules"],  # Incompatible with -fexceptions.
    deps = [
        "//litert/c:litert_builder_header",
        "//litert/c:litert_common",
    ],
)

litert_lib(
    name = "graph_iterator",
    srcs = ["graph_iterator.cc"],
    hdrs = [
        "graph_iterator.h",
    ],
    copts = _EXCEPTIONS_COPTS + select({
        "//litert:windows": [],
        "//conditions:default": ["-Wno-unused-variable"],
    }),
    features = ["-use_header_modules"],  # Incompatible with -fexceptions.
    deps = [
        ":decoder",
        ":encoded_weights_store",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context_header",
        "//litert/c/internal:litert_logging",
        "//litert/cc:litert_element_type",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_ranked_tensor_type",
        "//litert/compiler/cc:litert_model",
        "//litert/vendors/intel_openvino:ov_utils",
        "@com_google_absl//absl/types:span",
    ] + _OPENVINO_DEPS,
)

litert_lib(
    name = "decoder",
    srcs = ["decoder.cc"],
    hdrs = ["decoder.h"],
    copts = _EXCEPTIONS_COPTS,
    features = ["-use_header_modules"],  # Incompatible with -fexceptions.
    deps = [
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
        "//litert/vendors/intel_openvino:ov_utils",
        "//tflite/schema:schema_fbs",
    ] + _OPENVINO_DEPS,
)

litert_test(
    name = "decoder_test",
    srcs = [
        "decoder_test.cc",
    ],
    copts = ["-fexceptions"],
    data = [
        "//litert/test:mlir_test_data",
        "//litert/test:tflite_test_data",
    ],
    features = ["-use_header_modules"],  # Incompatible with -fexceptions.
    tags = [
        "manual",
        "nobuilder",
        "notap",
    ],
    deps = [
        ":decoder",
        ":graph_iterator",
        "//litert/c:litert_common",
        "//litert/c:litert_model",
        "//litert/c:litert_op_code",
        "//litert/c:litert_runtime_c_api_shared_lib",
        "//litert/c/internal:litert_compiler_context",
        "//litert/c/internal:litert_logging",
        "//litert/cc/internal:litert_extended_model",
        "//litert/compiler/cc:litert_model",
        "//litert/test:common",
        "//litert/test:load_test_model",
        "//litert/test:matchers_oss",
        "//litert/test:test_models",
        "//litert/vendors/cc:litert_compiler_plugin",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/strings:string_view",
    ] + _OPENVINO_DEPS,
)

litert_test(
    name = "graph_iterator_test",
    srcs = ["graph_iterator_test.cc"],
    copts = select({
        "//litert:windows": [],
        "//conditions:default": ["-fexceptions"],
    }),
    data = ["//litert/test:tflite_test_data"],
    features = ["-use_header_modules"],  # Incompatible with -fexceptions.
    tags = [
        "manual",
        "nobuilder",
        "notap",
    ],
    deps = [
        ":graph_iterator",
        "//litert/c:litert_common",
        "//litert/c:litert_model",
        "//litert/c/internal:litert_compiler_context",
        "//litert/cc:litert_element_type",
        "//litert/cc/internal:litert_extended_model",
        "//litert/compiler/cc:litert_model",
        "//litert/test:load_test_model",
    ] + _OPENVINO_DEPS,
)

litert_test(
    name = "openvino_compiler_plugin_test",
    srcs = [
        "openvino_compiler_plugin_test.cc",
    ],
    copts = ["-fexceptions"] + select({
        "//litert:windows": ["/DLITERT_COMPILE_LIBRARY"],
        "//conditions:default": [],
    }),
    data = [
        "//litert/test:mlir_test_data",
        "//litert/test:tflite_test_data",
    ],
    features = ["-use_header_modules"],  # Incompatible with -fexceptions.
    linkstatic = 1,
    tags = [
        # Tests with ungrte deps do not currently work on forge.
        "no-remote-exec",
        "notap",
        "no_oss",
        "manual",
        "nobuilder",
    ],
    target_compatible_with = select({
        "//litert:android": [],
        "//litert:linux": [],
        "//litert:windows": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    ungrte = True,
    use_sys_malloc = True,
    deps = [
        ":openvino_compiler_plugin",  # buildcleaner: keep
        ":openvino_soc_config",
        "//litert/c:litert_common",
        "//litert/c:litert_model",
        "//litert/c:litert_op_code",
        "//litert/c/internal:litert_compiler_context",
        "//litert/c/internal:litert_logging",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_options",
        "//litert/cc/internal:litert_extended_model",
        "//litert/cc/internal:litert_model_predicates",
        "//litert/cc/options:litert_intel_openvino_options",
        "//litert/test:common",
        "//litert/test:load_test_model",
        "//litert/test:matchers_oss",
        "//litert/test:test_models",
        "//litert/vendors/c:litert_compiler_plugin_api",
        "//litert/vendors/cc:litert_compiler_plugin",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/strings:string_view",
    ] + _OPENVINO_DEPS,
)

sh_test(
    name = "intel_openvino_compiler_plugin_so_symbol_test",
    srcs = ["//litert/test:litert_compiler_plugin_symbol_test.sh"],
    args = [
        "$(rootpath :intel_openvino_compiler_plugin_so)",
    ],
    data = [
        ":intel_openvino_compiler_plugin_so",
    ],
)
