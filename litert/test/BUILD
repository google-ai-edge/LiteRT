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

load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("@rules_cc//cc:objc_library.bzl", "objc_library")
load("@rules_shell//shell:sh_test.bzl", "sh_test")
load("//litert/build_common:litert_build_defs.bzl", "litert_cc_binary", "litert_configured_target", "litert_size_tracking_target")
load("//litert/build_common:special_rule.bzl", "litert_linkopts", "litert_linkopts_unstripped")
load("//litert/build_common:symlink_files.bzl", "symlink_files")  # @unused
load("//litert/build_common:tfl_model_gen.bzl", "tfl_model_gen")  # @unused
load("//tflite:build_def.bzl", "gen_selected_ops")

package(
    # copybara:uncomment default_applicable_licenses = ["@org_tensorflow//tensorflow:license"],
    default_visibility = [
        "//visibility:public",  # copybara:comment_replace "//litert:litert_public",
    ],
)

filegroup(
    name = "mlir_test_data",
    srcs = glob(["testdata/*.tflite"]),
)

filegroup(
    name = "mlir_test_data_stablehlo",
    srcs = glob(["testdata/stablehlo/*.tflite"]),
)

# copybara:uncomment_begin(internal)
# filegroup(name = "ats_test_data")
# copybara:uncomment_end

# copybara:comment_begin(external)
symlink_files(
    name = "ats_test_data",
    srcs = ["@ats_models"],
    dst = "testdata",
    exclude_files = glob(["testdata/*.tflite"]),
    flatten = True,
)
# copybara:comment_end

filegroup(
    name = "tflite_test_data",
    srcs = glob([
        "testdata/*.tflite",
        "testdata/stablehlo/*.tflite",
    ]),
)

filegroup(
    name = "testdata",
    srcs = glob([
        "testdata/*.tflite",
        "testdata/stablehlo/*.tflite",
        "testdata/*.bin",
    ]),
)

filegroup(
    name = "extern_weight_test_data",
    srcs = glob([
        "testdata/sample_output/*",
    ]),
)

filegroup(
    name = "extern_weight_model_file",
    srcs = ["testdata/sample_output/model.tflite"],
)

filegroup(
    name = "extern_weight_test_data_single_weight",
    srcs = [
        "testdata/sample_output_single_weight/weights.bin",
    ],
)

filegroup(
    name = "extern_weight_model_file_single_weight",
    srcs = ["testdata/sample_output_single_weight/model.tflite"],
)

cc_library(
    name = "common",
    testonly = 1,
    srcs = ["common.cc"],
    hdrs = ["common.h"],
    copts = select({
        # TODO (b/449178556): Add different build configuration in TAP for continuous integration test.
        "//litert:without_builtin_ops": ["-DLITERT_NO_BUILTIN_OPS"],
        "//conditions:default": [],
    }),
    deps = [
        "//litert/c:litert_common",
        "//litert/c/internal:litert_logging",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/core:filesystem",
        "//litert/core/model:model_buffer",
        "//litert/core/util:flatbuffer_tools",
        "//tflite:framework",
        "//tflite/c:c_api_opaque",
        "//tflite/c:common",
        "//tflite/core:private_cc_api_stable",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
    ] + select({
        "//litert:without_builtin_ops": [],
        "//conditions:default": ["//tflite/kernels:builtin_ops"],
    }),
)

cc_test(
    name = "common_test",
    srcs = ["common_test.cc"],
    data = ["testdata/simple_model.tflite"],
    deps = [
        ":common",
        ":matchers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "load_test_model",
    testonly = 1,
    srcs = ["load_test_model.cc"],
    hdrs = ["load_test_model.h"],
    deps = [
        ":common",
        "//litert/cc:litert_macros",
        "//litert/cc/internal:litert_extended_model",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "simple_model",
    testonly = 1,
    hdrs = ["testdata/simple_model_test_vectors.h"],
    data = ["testdata/simple_model.tflite"],
    deps = [
        "//litert/c:litert_model_header",
        "//litert/cc:litert_layout",
    ],
)

cc_library(
    name = "simple_model_custom_op",
    testonly = 1,
    srcs = [],
    hdrs = ["testdata/simple_model_custom_op_test_vectors.h"],
    data = ["testdata/simple_model_custom_op.tflite"],
    deps = [
        "//litert/c:litert_model_header",
        "//litert/cc:litert_layout",
    ],
)

cc_library(
    name = "simple_model_npu",
    testonly = 1,
    srcs = [],
    hdrs = ["testdata/simple_model_test_vectors.h"],
    data = [
        "testdata/simple_add_uint16_qualcomm.bin",
        "testdata/simple_model_google_tensor.bin",
        "testdata/simple_model_mtk.bin",
        "testdata/simple_model_npu.tflite",
        "testdata/simple_model_qualcomm.bin",
    ],
    deps = [
        "//litert/c:litert_model_header",
        "//litert/cc:litert_layout",
    ],
)

cc_library(
    name = "simple_cascade_model_npu",
    testonly = 1,
    srcs = [],
    hdrs = ["testdata/simple_cascade_model_test_vectors.h"],
    data = [
        "testdata/simple_cascade_model_npu.tflite",
        "testdata/simple_model_google_tensor.bin",
        "testdata/simple_model_mtk.bin",
    ],
    deps = [
        "//litert/c:litert_model",
        "//litert/cc:litert_layout",
    ],
)

cc_library(
    name = "simple_mixed_cascade_model_npu",
    testonly = 1,
    srcs = [],
    hdrs = ["testdata/simple_mixed_cascade_model_test_vectors.h"],
    data = [
        "testdata/simple_mixed_cascade_model_npu.tflite",
        "testdata/simple_model_google_tensor.bin",
        "testdata/simple_model_mtk.bin",
    ],
    deps = [
        "//litert/c:litert_model",
        "//litert/cc:litert_layout",
    ],
)

cc_library(
    name = "test_models",
    hdrs = ["test_models.h"],
    deps = [
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "matchers",
    testonly = True,
    hdrs = ["matchers.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/cc:litert_common",
        "//litert/cc:litert_element_type",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_ranked_tensor_type",
        "//litert/cc/internal:litert_c_types_printing",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest",
    ],
)

cc_library(
    name = "rng_fixture",
    testonly = True,
    hdrs = ["rng_fixture.h"],
    deps = [
        ":fuzz",
        "//litert/c/internal:litert_logging",
        "//litert/cc/internal:litert_rng",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_googletest//:gtest",
    ],
)

cc_library(
    name = "rng_fixture_oss",
    testonly = True,
    hdrs = ["rng_fixture.h"],
    deps = [
        ":fuzz",
        "//litert/c/internal:litert_logging",
        "//litert/cc/internal:litert_rng",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_googletest//:gtest",
    ],
)

cc_test(
    name = "matchers_test",
    srcs = ["matchers_test.cc"],
    deps = [
        ":matchers",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/cc:litert_element_type",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_model",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

# Use this library if you want to enforce an OSS environment for your test.
cc_library(
    name = "matchers_oss",
    testonly = True,
    hdrs = ["matchers.h"],
    defines = ["LITERT_DEFINE_GTEST_STATUS_PRINTER"],
    tags = ["avoid_dep"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/cc:litert_common",
        "//litert/cc:litert_element_type",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_ranked_tensor_type",
        "//litert/cc/internal:litert_c_types_printing",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest",
    ],
)

cc_library(
    name = "fuzz",
    hdrs = ["fuzz.h"],
)

cc_library(
    name = "tflite_half_traits",
    testonly = True,
    hdrs = ["tflite_half_traits.h"],
    deps = [
        "//litert/cc:litert_element_type",
        "//litert/cc/internal:litert_detail",
        "//litert/cc/internal:litert_numerics",
        "//litert/cc/internal:litert_rng",
        "//litert/core/model:ops_reference_numeric_utils",
        "//tensor:datatypes",
        "//tensor/internal:fp16",
        "//tflite/types:half",
    ],
)

cc_library(
    name = "simple_buffer",
    testonly = True,
    hdrs = ["simple_buffer.h"],
    deps = [
        ":tflite_half_traits",
        "//litert/c:litert_common",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/cc:litert_buffer_ref",
        "//litert/cc:litert_element_type",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_layout",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_ranked_tensor_type",
        "//litert/cc:litert_tensor_buffer",
        "//litert/cc/internal:litert_extended_model",
        "//litert/cc/internal:litert_handle",
        "//litert/cc/internal:litert_rng",
        "//tflite/types:half",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "simple_buffer_test",
    srcs = ["simple_buffer_test.cc"],
    deps = [
        ":matchers",
        ":rng_fixture",
        ":simple_buffer",
        "//litert/cc:litert_element_type",
        "//litert/cc:litert_ranked_tensor_type",
        "//litert/cc/internal:litert_rng",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

objc_library(
    name = "metal_test_helper",
    testonly = True,
    srcs = ["metal_test_helper.mm"],
    hdrs = ["metal_test_helper.h"],
    tags = ["objc"],
    deps = [
        ":common",
        ":matchers",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_tensor_buffer",
        # Dependency placeholder: apple_frameworks Metal,
        # Dependency placeholder: apple_frameworks XCTest,
        "@com_google_absl//absl/types:span",
    ],
)

gen_selected_ops(
    name = "minimal_compiled_model_selected_ops",
    model = [
        "testdata/transformer.tflite",
    ],
)

# A minimal CompiledModel program for CPU. Used to track the size of a minimal
# LiteRT CPU runtime. See docs/instructions/MINIMAL_BUILD.md.
cc_binary(
    name = "minimal_compiled_model",
    srcs = ["minimal_compiled_model.cc"] + select({
        "//litert/build_common:cpu_backend_selective": [
            ":minimal_compiled_model_selected_ops",
        ],
        "//conditions:default": [],
    }),
    copts = select({
        "//litert/build_common:cpu_backend_selective": [
            "-DLITERT_SELECTIVE_OPS",
        ],
        "//conditions:default": [],
    }),
    # LiteRT size-oriented link flags.
    linkopts = litert_linkopts(),
    linkstatic = 1,
    # copybara:uncomment malloc = "//base:system_malloc",
    deps = [
        "//litert/cc:litert_common",
        "//litert/cc:litert_compiled_model",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_tensor_buffer",
    ] + select({
        "//litert/build_common:cpu_backend_selective": [
            "//litert/cc:litert_options",
            "//litert/tflite_support/op_resolver",
            "//tflite:framework",
            "//tflite:mutable_op_resolver",
            "//tflite/kernels:builtin_ops",
        ],
        "//conditions:default": [],
    }),
)

# Size-tracking variant of minimal_compiled_model for WeightWatcher
# (litert.android.arm.mini and litert.android.arm.mini.selective in
# litert.blueprint). See litert_size_tracking_target.
litert_size_tracking_target(
    name = "minimal_compiled_model_ww",
    target = ":minimal_compiled_model",
)

# Unstripped variant of minimal_compiled_model used for symbol leak testing.
litert_cc_binary(
    name = "minimal_compiled_model_cpu_only",
    testonly = True,
    srcs = ["minimal_compiled_model.cc"],
    build_include = "cpu_only",
    cpu_backend = "selective",
    linkopts = litert_linkopts_unstripped(),
    linkstatic = 1,
    # copybara:uncomment malloc = "//base:system_malloc",
    deps = [
        "//litert/cc:litert_common",
        "//litert/cc:litert_compiled_model",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_tensor_buffer",
    ],
)

litert_configured_target(
    name = "minimal_compiled_model_selective",
    testonly = True,
    build_include = "cpu_only",
    cpu_backend = "selective",
    target = ":minimal_compiled_model",
)

sh_test(
    name = "minimal_compiled_model_test",
    srcs = ["minimal_compiled_model_test.sh"],
    args = [
        "$(rootpath :minimal_compiled_model)",
        "$(rootpath testdata/transformer.tflite)",
    ],
    data = [
        "testdata/transformer.tflite",
        ":minimal_compiled_model",
    ],
    tags = [
        "noios",
        "nomacos",
        "nowindows",
    ],
)

sh_test(
    name = "minimal_compiled_model_selective_test",
    srcs = ["minimal_compiled_model_test.sh"],
    args = [
        "$(rootpath :minimal_compiled_model_selective)",
        "$(rootpath testdata/transformer.tflite)",
    ],
    data = [
        "testdata/transformer.tflite",
        ":minimal_compiled_model_selective",
    ],
    tags = [
        "noios",
        "nomacos",
        "nowindows",
    ],
)

sh_test(
    name = "minimal_compiled_model_symbol_test",
    srcs = ["minimal_compiled_model_symbol_test.sh"],
    args = [
        "$(rootpath :minimal_compiled_model_cpu_only)",
    ],
    data = [
        ":minimal_compiled_model_cpu_only",
    ],
    tags = [
        "noios",
        "nomacos",
        "nowindows",
    ],
)

exports_files(
    srcs = [
        "litert_c_api_dependency_test.sh",
        "litert_compiler_plugin_symbol_test.sh",
        "litert_jni_symbol_test.sh",
        "litert_runtime_symbol_test.sh",
        "minimal_compiled_model_symbol_test.sh",
    ] + glob([
        "testdata/**",
    ]),
)
