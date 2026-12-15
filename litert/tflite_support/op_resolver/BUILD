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

load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load(
    "//litert/build_common:litert_build_defs.bzl",
    "litert_cc_library",
    "litert_cc_test",
)
load("//tflite:build_def.bzl", "gen_selected_ops")

package(
    # copybara:uncomment default_applicable_licenses = ["//third_party/odml:license"],
    default_visibility = [
        # copybara:uncomment_begin(oss litert_lm)
        # "//litert:litert_public",
        # copybara:uncomment_end_and_comment_begin
        "//visibility:public",
        # copybara:comment_end
    ],
    features = ["allow_starlark_transitions"],
)

cc_library(
    name = "selected_ops_registry",
    srcs = ["selected_ops_registry.cc"],
    hdrs = ["selected_ops_registry.h"],
)

cc_library(
    name = "op_resolver",
    srcs = ["op_resolver.cc"],
    hdrs = ["op_resolver.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c/internal:litert_logging",
        "//litert/cc:litert_common",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_options",
        "//litert/cc/internal:litert_runtime_proxy_api",
        "//litert/core:options",
        "//tflite:mutable_op_resolver",
        "//tflite/c:common",
        "//tflite/core/api:op_resolver",
        "//tflite/schema:schema_fbs",
    ],
)

config_setting(
    name = "windows_litert_runtime_link_mode_dynamic",
    constraint_values = ["@platforms//os:windows"],
    values = {"define": "litert_runtime_link_mode=dynamic"},
)

# ABI-safe TFLite Opaque C API (`TfLiteOperator`, `TfLiteOpaque*`,
# `TfLiteIntArray*`) for implementing custom ops registered via
# `SetOpaqueOpResolver` / `LiteRtSetOpResolverOption`.
#
# Under `--define=litert_runtime_link_mode=dynamic`, all `TfLiteOperator*`,
# `TfLiteOpaque*`, and `TfLiteIntArray*` symbols resolve dynamically from
# `libLiteRt.so` / `libLiteRt.dylib` without statically compiling `c_api_opaque`
# into the caller. Windows dynamic mode is not yet supported because
# `libLiteRt.dll` (`windows_exported_symbols.def`) does not export `TfLite*`
# symbols.
cc_library(
    name = "tflite_opaque_c_api",
    hdrs = [
        "//tflite:builtin_ops.h",
        "//tflite/c:tensorflowlite_c_api_hdrs_filegroup",
        "//tflite/core/c:headers_filegroup",
    ],
    target_compatible_with = select({
        ":windows_litert_runtime_link_mode_dynamic": [
            "@platforms//:incompatible",
        ],
        "//conditions:default": [],
    }),
    deps = select({
        "//litert:litert_runtime_link_mode_dynamic": [
            "//litert/c:litert_runtime_c_api_shared_lib",
        ],
        "//litert:litert_runtime_link_mode_none": [],
        "//conditions:default": [
            "//tflite:builtin_ops",
            "//tflite/c:common",
            "//tflite/core/c:private_c_api_opaque_without_op_resolver",
        ],
    }),
)

gen_selected_ops(
    name = "simple_model_selected_ops",
    model = [
        "//litert/test:testdata/simple_model.tflite",
    ],
)

cc_test(
    name = "op_resolver_test",
    srcs = [
        "op_resolver_test.cc",
        ":simple_model_selected_ops",
    ],
    copts = select({
        "//litert/build_common:litert_disable_cpu": ["-DLITERT_DISABLE_CPU"],
        "//conditions:default": [],
    }) + select({
        "//litert:litert_runtime_link_mode_dynamic": ["-DLITERT_DYNAMIC_RUNTIME"],
        "//conditions:default": [],
    }),
    data = [
        "//litert/test:testdata/simple_model.tflite",
        "//litert/test:testdata/simple_model_custom_op.tflite",
    ],
    deps = [
        ":op_resolver",
        "//litert/c/options:litert_cpu_options",
        "//litert/cc:litert_common",
        "//litert/cc:litert_compiled_model",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_options",
        "//litert/cc:litert_tensor_buffer",
        "//litert/test:common",
        "//litert/test:matchers",
        "//litert/test:simple_model",
        "//tflite:framework",
        "//tflite:mutable_op_resolver",
        "//tflite/kernels:builtin_ops",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ] + select({
        "//litert/build_common:litert_disable_cpu": [
            "//litert/c:litert_common",
        ],
        "//conditions:default": [
            ":tflite_opaque_c_api",
            "//litert/cc:litert_buffer_ref",
            "//litert/cc:litert_element_type",
            "//litert/cc:litert_expected",
            "//litert/cc:litert_layout",
            "//litert/cc:litert_ranked_tensor_type",
            "//litert/cc:litert_string_util",
            "//litert/cc:litert_tensor_buffer_types",
            "//tflite/converter/schema:schema_fbs",
            "@com_google_absl//absl/cleanup",
            "@flatbuffers",
        ],
    }),
)

litert_cc_test(
    name = "op_resolver_selective_test",
    srcs = [
        "op_resolver_test.cc",
        ":simple_model_selected_ops",
    ],
    build_include = "cpu_only",
    copts = select({
        "//litert/build_common:litert_disable_cpu": ["-DLITERT_DISABLE_CPU"],
        "//conditions:default": [],
    }) + select({
        "//litert:litert_runtime_link_mode_dynamic": ["-DLITERT_DYNAMIC_RUNTIME"],
        "//conditions:default": [],
    }),
    cpu_backend = "selective",
    data = [
        "//litert/test:testdata/simple_model.tflite",
        "//litert/test:testdata/simple_model_custom_op.tflite",
    ],
    tags = [
        "noios",
        "nomacos",
        "nowindows",
    ],
    deps = [
        ":op_resolver",
        "//litert/c/options:litert_cpu_options",
        "//litert/cc:litert_common",
        "//litert/cc:litert_compiled_model",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_options",
        "//litert/cc:litert_tensor_buffer",
        "//litert/test:common",
        "//litert/test:matchers",
        "//litert/test:simple_model",
        "//tflite:framework",
        "//tflite:mutable_op_resolver",
        "//tflite/kernels:builtin_ops",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ] + select({
        "//litert/build_common:litert_disable_cpu": [
            "//litert/c:litert_common",
        ],
        "//conditions:default": [
            ":tflite_opaque_c_api",
            "//litert/cc:litert_buffer_ref",
            "//litert/cc:litert_element_type",
            "//litert/cc:litert_expected",
            "//litert/cc:litert_layout",
            "//litert/cc:litert_ranked_tensor_type",
            "//litert/cc:litert_string_util",
            "//litert/cc:litert_tensor_buffer_types",
            "//tflite/converter/schema:schema_fbs",
            "@com_google_absl//absl/cleanup",
            "@flatbuffers",
        ],
    }),
)

litert_cc_library(
    name = "simple_model_auto_selected_ops_lib",
    testonly = True,
    models = [
        "//litert/test:testdata/simple_model.tflite",
    ],
)

litert_cc_test(
    name = "selected_ops_auto_register_test",
    srcs = ["selected_ops_auto_register_test.cc"],
    build_include = "cpu_only",
    cpu_backend = "selective",
    data = [
        "//litert/test:testdata/simple_model.tflite",
        "//litert/test:testdata/transformer.tflite",
    ],
    models = [
        "//litert/test:testdata/transformer.tflite",
    ],
    tags = [
        "noios",
        "nomacos",
        "nowindows",
    ],
    deps = [
        ":op_resolver",
        ":simple_model_auto_selected_ops_lib",
        "//litert/cc:litert_common",
        "//litert/cc:litert_compiled_model",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_options",
        "//litert/cc:litert_tensor_buffer",
        "//litert/test:common",
        "//litert/test:matchers",
        "//litert/test:simple_model",
        "//tflite:mutable_op_resolver",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)
