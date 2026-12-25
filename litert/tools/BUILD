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

# copybara:uncomment load("@rules_python//python:py_binary.bzl", "py_binary")
# copybara:uncomment load("@rules_python//python:py_library.bzl", "py_library")
# copybara:uncomment load("@rules_python//python:py_test.bzl", "py_test")
load("@bazel_skylib//lib:selects.bzl", "selects")
load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("//litert/build_common:litert_build_defs.bzl", "commandline_flag_copts", "gtest_main_no_heapcheck_deps", "litert_bin", "symbol_opts")
load("//litert/build_common:special_rule.bzl", "litert_gpu_accelerator_deps", "litert_gpu_accelerator_prebuilts")
load("//litert/integration_test:litert_device.bzl", "litert_device_exec", "litert_device_test")
load("//litert/integration_test:litert_device_common.bzl", "dispatch_device_rlocation", "plugin_device_rlocation")
load(
    "//litert/tools:tool_test.bzl",
    "NUMERICS_CHECK_DEPS",
    "RUN_MODEL_DEPS",
    "runfile_path",
    "tool_test",
)

package(
    # copybara:uncomment default_applicable_licenses = ["@org_tensorflow//tensorflow:license"],
    default_visibility = ["//litert:litert_internal_users"],
)

exports_files([
    "run_model.cc",
    "gpu_numerics_check.cc",
    "vision_eval_main.cc",
])

selects.config_setting_group(
    name = "windows_or_build_for_3p",
    match_any = [
        "//litert:windows",
        "//litert:build_for_3p",
    ],
)

# copybara:uncomment_begin(google-only)
# py_binary(
#     name = "externalize_tflite_flatbuffer",
#     srcs = ["externalize_tflite_flatbuffer.py"],
#     # copybara:uncomment type_checking = True,
#     deps = [
#         "//third_party/py/flatbuffers",
#         "//tflite/python:schema_py",
#     ] + select({
#         "@platforms//os:macos": [],
#         "//conditions:default": [
#             "//third_party/py/numpy",
#         ],
#     }),
# )
#
# py_library(
#     name = "externalize_tflite_flatbuffer_lib",
#     srcs = ["externalize_tflite_flatbuffer.py"],
#     # copybara:uncomment type_checking = True,
#     deps = [
#         "//third_party/py/flatbuffers",
#         "//tflite/python:schema_py",
#     ] + select({
#         "@platforms//os:macos": [],
#         "//conditions:default": [
#             "//third_party/py/numpy",
#         ],
#     }),
# )
#
# py_test(
#     name = "externalize_tflite_flatbuffer_test",
#     srcs = ["externalize_tflite_flatbuffer_test.py"],
#     # copybara:uncomment type_checking = False,
#     deps = [
#         ":externalize_tflite_flatbuffer_lib",
#         "@absl_py//absl/testing:absltest",
#         "//third_party/py/flatbuffers",
#         "//third_party/py/numpy",
#         "//tflite/python:schema_py",
#     ],
# )
#
# py_library(
#     name = "externalize_litertlm_sections_lib",
#     srcs = ["externalize_litertlm_sections.py"],
#     # copybara:uncomment type_checking = False,
# )
#
# py_test(
#     name = "externalize_litertlm_sections_test",
#     srcs = ["externalize_litertlm_sections_test.py"],
#     # copybara:uncomment type_checking = False,
#     deps = [
#         ":externalize_litertlm_sections_lib",
#     ],
# )
#
# copybara:uncomment_end

# This user library should depend on libLiteRt.so to allow
# CompilerPlugin to use the same libLiteRt.so
cc_library(
    name = "apply_plugin_runtimecapi",
    srcs = ["apply_plugin.cc"],
    hdrs = ["apply_plugin.h"],
    deps = [
        ":dump",
        ":outstream",
        ":strip_quantization",
        ":tool_display",
        "//litert/c:litert_common",
        "//litert/c:litert_environment",
        "//litert/c/internal:litert_logging",
        "//litert/cc:litert_buffer_ref",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_model",
        "//litert/cc:litert_options",
        "//litert/compiler/plugin:compiler_plugin",
        "//litert/core/model",
        "//litert/core/model:model_serialize",
        "//litert/core/util:flatbuffer_tools",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "apply_plugin_test",
    srcs = ["apply_plugin_test.cc"],
    data = [
        "//litert/test:mlir_test_data",
        "//litert/vendors/examples:example_plugin_so_data",
    ],
    features = select({
        "//litert:windows": ["-static_link_msvcrt"],
        "//conditions:default": [],
    }),
    # Workaround to disable mismatched-size-delete.
    # This test uses`libLiteRt.so` with some system components.
    # So mixing of the two will cause mismatched-size-delete error.
    # copybara:uncomment malloc = "//base:system_malloc",
    tags = [
        "noasan",
        "nomsan",
        "nosan",
        "notsan",
    ],
    deps = [
        ":apply_plugin_runtimecapi",
        ":outstream",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/cc:litert_buffer_ref",
        "//litert/cc:litert_model",
        "//litert/cc:litert_options",
        "//litert/core:build_stamp",
        "//litert/core:dispatch_op_schema",
        "//litert/core/model",
        "//litert/core/util:flatbuffer_tools",
        "//litert/test:common",
        "//litert/test:matchers",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/strings:string_view",
    ] + gtest_main_no_heapcheck_deps(),
)

cc_library(
    name = "strip_quantization",
    srcs = ["strip_quantization.cc"],
    hdrs = ["strip_quantization.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/cc:litert_buffer_ref",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/core/model",
        "//litert/core/model:buffer_manager",
        "//litert/core/model:litert_to_flatbuffer",
        "//litert/core/util:flatbuffer_tools",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "strip_quantization_test",
    srcs = ["strip_quantization_test.cc"],
    deps = [
        ":strip_quantization",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/cc:litert_buffer_ref",
        "//litert/core/model",
        "//litert/core/model:model_load",
        "//litert/core/model:model_serialize",
        "//litert/core/util:flatbuffer_tools",
        "//litert/test:matchers",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

litert_bin(
    name = "apply_plugin_main",
    srcs = ["apply_plugin_main.cc"],
    data = select({
        ":windows_or_build_for_3p": [],
        "//conditions:default": [
            # copybara:uncomment_begin(google-only)
            # "//platforms/darwinn/compiler/external:litert_plugin_compiler",
            # copybara:uncomment_end
        ],
    }) + select({
        "//litert:windows": [],
        "//conditions:default": [
            "@neuro_pilot//:v10_libneuron_adapter_so",
            "@neuro_pilot//:v7_libneuron_adapter_so",
            "@neuro_pilot//:v8_libneuron_adapter_so",
            "@neuro_pilot//:v9_libneuron_adapter_so",
            "//litert/vendors/examples:example_plugin_so_data",
            "//litert/vendors/google_tensor/compiler:google_tensor_compiler_plugin_so",
            "//litert/vendors/mediatek/compiler:compiler_plugin_so",
            "//litert/vendors/qualcomm/compiler:qnn_compiler_plugin_so",
            "@qairt//:libQnnHtp.so",
            "@qairt//:libQnnIr.so",
            "@qairt//:libQnnSaver.so",
            "@qairt//:libQnnSystem.so",
            # copybara:uncomment_begin(google-only)
            # # Temporarily excluded from OSS while the external Exynos AI
            # # LiteCore download URL returns HTTP 403 Forbidden (b/595988330).
            # "@exynos_ai_litecore//:lib/x86_64-linux/libgraph_wrapper.so",
            # "@exynos_ai_litecore//:lib/x86_64-linux/libgraphgen.so",
            # "@exynos_ai_litecore//:lib/x86_64-linux/libgraphgen_api.so",
            # "//litert/vendors/samsung/compiler:compiler_plugin_so",
            # copybara:uncomment_end
        ],
    }) + select({
        "//litert:linux_x86_64": [
            "//litert/vendors/intel_openvino/compiler:intel_openvino_compiler_plugin_so",
            # copybara:uncomment_begin(google-only)
            # # Host libraries that libQnnLpai.so dlopen()s by name to prepare an LPAI graph
            # # (libQnnLpaiPrepare_v<N>.so, libQnnLpaiSim_v<N>.so).
            # "@qairt//:qnn_lpai_x86_64_host_libs",
            # copybara:uncomment_end
        ],
        "//conditions:default": [],
    }),
    export_litert_only = 1,
    features = select({
        "//litert:windows": ["-static_link_msvcrt"],
        "//conditions:default": [],
    }),
    linkstatic = 1,
    # copybara:uncomment malloc = "//base:system_malloc",
    tags = [
        "noasan",
        "nomsan",
        "nosan",
    ],
    target_compatible_with = select({
        "//litert:linux": [],
        "//litert:windows": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    ungrte = True,
    visibility = ["//litert:litert_public"],
    deps = [
        ":apply_plugin_runtimecapi",
        ":outstream",
        "//litert/c:litert_common",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_options",
        "//litert/cc/options:litert_google_tensor_options",
        "//litert/cc/options:litert_intel_openvino_options",
        "//litert/cc/options:litert_mediatek_options",
        "//litert/cc/options:litert_qualcomm_options",
        "//litert/cc/options:litert_samsung_options",
        "//litert/core:build_stamp",
        "//litert/tools/flags:apply_plugin_flags",
        "//litert/tools/flags:common_flags",
        "//litert/tools/flags:flag_types",
        "//litert/tools/flags/vendors:google_tensor_flags",
        "//litert/tools/flags/vendors:intel_openvino_flags",
        "//litert/tools/flags/vendors:mediatek_flags",
        "//litert/tools/flags/vendors:qualcomm_flags",
        "//litert/tools/flags/vendors:samsung_flags",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:parse",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
    ],
)

litert_bin(
    name = "apply_plugin_main_mtk",
    srcs = ["apply_plugin_main.cc"],
    data = select({
        "//litert:windows": [],
        "//conditions:default": [
            "//litert/vendors/mediatek/compiler:compiler_plugin_so",
            "@neuro_pilot//:common_host_libs",
            "@neuro_pilot//:v10_host_libs",
            "@neuro_pilot//:v7_host_libs",
            "@neuro_pilot//:v8_host_libs",
            "@neuro_pilot//:v9_host_libs",
        ],
    }),
    features = select({
        "//litert:windows": ["-static_link_msvcrt"],
        "//conditions:default": [],
    }),
    linkstatic = 1,
    # copybara:uncomment malloc = "//base:system_malloc",
    tags = [
        "noasan",
        "nomsan",
        "nosan",
    ],
    target_compatible_with = select({
        "//litert:linux": [],
        "//litert:windows": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    ungrte = False,
    visibility = ["//litert:litert_public"],
    deps = [
        ":apply_plugin_runtimecapi",
        ":outstream",
        "//litert/c:litert_common",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_options",
        "//litert/cc/options:litert_google_tensor_options",
        "//litert/cc/options:litert_intel_openvino_options",
        "//litert/cc/options:litert_mediatek_options",
        "//litert/cc/options:litert_qualcomm_options",
        "//litert/cc/options:litert_samsung_options",
        "//litert/core:build_stamp",
        "//litert/tools/flags:apply_plugin_flags",
        "//litert/tools/flags:common_flags",
        "//litert/tools/flags:flag_types",
        "//litert/tools/flags/vendors:google_tensor_flags",
        "//litert/tools/flags/vendors:intel_openvino_flags",
        "//litert/tools/flags/vendors:mediatek_flags",
        "//litert/tools/flags/vendors:qualcomm_flags",
        "//litert/tools/flags/vendors:samsung_flags",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:parse",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
    ],
)

litert_bin(
    name = "apply_plugin_main_for_google_tensor",
    srcs = ["apply_plugin_main.cc"],
    data = select({
        "//litert:build_for_3p": [],
        "//conditions:default": [
            # copybara:uncomment_begin(google-only)
            # "//platforms/darwinn/compiler/external:litert_plugin_compiler",
            # copybara:uncomment_end
        ],
    }) + [
        "//litert/vendors/google_tensor/compiler:google_tensor_compiler_plugin_so",
    ],
    # copybara:uncomment malloc = "//base:system_malloc",
    tags = [
        "noasan",
        "nomsan",
        "nosan",
    ],
    target_compatible_with = select({
        "//litert:linux": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    visibility = [
        "//litert:litert_public",
        "//platforms/darwinn/tests/sdk_3p/litert_tools:__subpackages__",
    ],
    deps = [
        ":apply_plugin_runtimecapi",
        ":outstream",
        "//litert/c:litert_common",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_options",
        "//litert/cc/options:litert_google_tensor_options",
        "//litert/cc/options:litert_intel_openvino_options",
        "//litert/cc/options:litert_mediatek_options",
        "//litert/cc/options:litert_qualcomm_options",
        "//litert/cc/options:litert_samsung_options",
        "//litert/core:build_stamp",
        "//litert/tools/flags:apply_plugin_flags",
        "//litert/tools/flags:common_flags",
        "//litert/tools/flags:flag_types",
        "//litert/tools/flags/vendors:google_tensor_flags",
        "//litert/tools/flags/vendors:intel_openvino_flags",
        "//litert/tools/flags/vendors:mediatek_flags",
        "//litert/tools/flags/vendors:qualcomm_flags",
        "//litert/tools/flags/vendors:samsung_flags",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:parse",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
    ],
)

tool_test(
    name = "apply_plugin_main_for_google_tensor_test",
    data = ["//litert/test:testdata/simple_quantized_ops.tflite"],
    tool = ":apply_plugin_main_for_google_tensor",
    tool_args = [
        "--soc_model=Tensor_G5",
        "--soc_manufacturer=Google",
        "--model={}".format(
            runfile_path("//litert/test:testdata/simple_quantized_ops.tflite"),
        ),
        "--cmd=apply",
        "--o=$$(mktemp)",
    ],
)

# Apply plugin test tests the core logic of the tool (with a dummy plugin impl), while the
# following tests the actual plugins will function correctly.
[
    tool_test(
        name = "apply_vendor_plugin_test_{}_{}".format(
            manufacturer.lower(),
            soc_model,
        ),
        data = ["//litert/test:testdata/simple_quantized_ops.tflite"],
        tool = ":apply_plugin_main",
        tool_args = [
            "--soc_model={}".format(soc_model),
            "--soc_manufacturer={}".format(manufacturer),
            "--model={}".format(
                runfile_path("//litert/test:testdata/simple_quantized_ops.tflite"),
            ),
            "--libs={}".format(lib_dir),
            "--cmd=apply",
            "--o=$$(mktemp)",
        ],
    )
    for soc_model, manufacturer, lib_dir in [
        [
            "SA8295",
            "Qualcomm",
            # copybara:uncomment_begin(google-only)
            # "third_party/odml/litert/litert/vendors/qualcomm/compiler",
            # copybara:uncomment_end_and_comment_begin
            "litert/vendors/qualcomm/compiler",
            # copybara:comment_end
        ],
        [
            "mt6991",
            "MediaTek",
            # copybara:uncomment_begin(google-only)
            # "third_party/odml/litert/litert/vendors/mediatek/compiler",
            # copybara:uncomment_end_and_comment_begin
            "litert/vendors/mediatek/compiler",
            # copybara:comment_end
        ],
    ]
]

test_suite(
    name = "apply_vendor_plugin_tests",
    tests = [
        ":apply_vendor_plugin_test_mediatek_mt6991",
        ":apply_vendor_plugin_test_qualcomm_SA8295",
    ],
)

# Fork of "apply_plugin_main" without the "ungrte" so this tool can be used as part of larger
# integration test pipelines with example_plugin.
cc_binary(
    name = "apply_plugin_main_for_test",
    testonly = 1,
    srcs = ["apply_plugin_main.cc"],
    data = ["//litert/vendors/examples:example_plugin_so_data"],
    linkstatic = 1,
    tags = [
        "noasan",
        "nomsan",
        "nosan",
    ],
    deps = [
        ":apply_plugin_runtimecapi",
        ":outstream",
        "//litert/c:litert_common",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_options",
        "//litert/cc/options:litert_google_tensor_options",
        "//litert/cc/options:litert_intel_openvino_options",
        "//litert/cc/options:litert_mediatek_options",
        "//litert/cc/options:litert_qualcomm_options",
        "//litert/cc/options:litert_samsung_options",
        "//litert/tools/flags:apply_plugin_flags",
        "//litert/tools/flags:common_flags",
        "//litert/tools/flags:flag_types",
        "//litert/tools/flags/vendors:google_tensor_flags",
        "//litert/tools/flags/vendors:intel_openvino_flags",
        "//litert/tools/flags/vendors:mediatek_flags",
        "//litert/tools/flags/vendors:qualcomm_flags",
        "//litert/tools/flags/vendors:samsung_flags",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:parse",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "tool_display",
    srcs = ["tool_display.cc"],
    hdrs = ["tool_display.h"],
    deps = [
        ":outstream",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_test(
    name = "tool_display_test",
    srcs = ["tool_display_test.cc"],
    data = ["//litert/test:mlir_test_data"],
    deps = [
        ":tool_display",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "dump",
    srcs = ["dump.cc"],
    hdrs = ["dump.h"],
    # TODO: Either refactor this code to be in cc/ or setup to only build in debug mode.
    # Then, we can remove this visibility.
    visibility = ["//litert:litert_public"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c:litert_model",
        "//litert/c:litert_op_code",
        "//litert/cc/internal:litert_c_types_printing",
        "//litert/compiler/plugin:compiler_plugin",
        "//litert/core/model",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_test(
    name = "dump_test",
    srcs = ["dump_test.cc"],
    data = ["//litert/test:mlir_test_data"],
    deps = [
        ":dump",
        "//litert/c:litert_environment",  # buildcleaner: keep
        "//litert/c:litert_tensor_buffer",
        "//litert/core/model",
        "//litert/test:common",
        "//litert/test:load_test_model",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "outstream",
    hdrs = ["outstream.h"],
    deps = [
        "//litert/c/internal:litert_logging",
        "//litert/core:filesystem",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "partition_report",
    srcs = ["partition_report.cc"],
    hdrs = ["partition_report.h"],
    deps = [
        "//tflite:framework",
        "//tflite:kernel_api",
        "//tflite:util",
        "//tflite/c:c_api",
        "//tflite/c:common",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/strings",
    ],
)

cc_test(
    name = "partition_report_test",
    srcs = ["partition_report_test.cc"],
    deps = [
        ":partition_report",
        "//tflite:framework",
        "//tflite:kernel_api",
        "//tflite/c:common",
        "//tflite/delegates/xnnpack:xnnpack_delegate",
        "//tflite/kernels:builtin_ops",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "benchmark_litert_model",
    srcs = ["benchmark_litert_model.cc"],
    hdrs = ["benchmark_litert_model.h"],
    deps = [
        ":partition_report",
        "//litert/c:litert_common",
        "//litert/c/internal:litert_logging",
        "//litert/c/options:litert_mediatek_options",
        "//litert/c/options:litert_qualcomm_options",
        "//litert/c/options:litert_samsung_options",
        "//litert/cc:litert_common",
        "//litert/cc:litert_compiled_model",
        "//litert/cc:litert_element_type",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_environment_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_model",
        "//litert/cc:litert_options",
        "//litert/cc:litert_profiler",
        "//litert/cc:litert_tensor_buffer",
        "//litert/cc/internal:litert_compiled_model_next",
        "//litert/cc/internal:litert_tflite_error_status_builder",
        "//litert/cc/options:litert_cpu_options",
        "//litert/cc/options:litert_google_tensor_options",
        "//litert/cc/options:litert_gpu_options",
        "//litert/cc/options:litert_mediatek_options",
        "//litert/cc/options:litert_qualcomm_options",
        "//litert/cc/options:litert_runtime_options",
        "//litert/cc/options:litert_samsung_options",
        "//litert/core/util:perfetto_profiling",
        "//litert/runtime:compiled_model",
        "//litert/tools/flags:options_parser_registry",
        "//litert/tools/flags/vendors:apple_coreai_flags",
        "//litert/tools/flags/vendors:arm_vulkan_ml_flags",
        "//litert/tools/flags/vendors:google_tensor_flags",
        "//litert/tools/flags/vendors:intel_openvino_flags",
        "//litert/tools/flags/vendors:mediatek_flags",
        "//litert/tools/flags/vendors:qualcomm_flags",
        "//litert/tools/flags/vendors:samsung_flags",
        "//tflite:framework_stable",
        "//tflite/c:c_api_types",
        "//tflite/c:common",
        "//tflite/profiling:model_runtime_info",
        "//tflite/profiling:profile_buffer",
        "//tflite/tools:command_line_flags",
        "//tflite/tools:utils",
        "//tflite/tools/benchmark:benchmark_model_lib",
        "//tflite/tools/benchmark:benchmark_params",
        "//tflite/tools/benchmark/proto:benchmark_result_cc",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "benchmark_litert_model_test",
    srcs = [
        "benchmark_litert_model_main.cc",
        "benchmark_litert_model_test.cc",
    ],
    data = ["//litert/test:testdata/mobilenet_v2_1.0_224.tflite"],
    defines = ["BENCHMARK_MODEL_NO_MAIN"],
    deps = [
        ":benchmark_litert_model",
        "//litert/c:litert_common",
        "//litert/c/options:litert_gpu_options",
        "//litert/cc:litert_options",
        "//litert/cc:litert_tensor_buffer",
        "//litert/cc/options:litert_google_tensor_options",
        "//litert/cc/options:litert_gpu_options",
        "//litert/cc/options:litert_mediatek_options",
        "//litert/cc/options:litert_qualcomm_options",
        "//litert/tools/flags/vendors:apple_coreai_flags",
        "//litert/tools/flags/vendors:arm_vulkan_ml_flags",
        "//litert/tools/flags/vendors:google_tensor_flags",
        "//litert/tools/flags/vendors:intel_openvino_flags",
        "//litert/tools/flags/vendors:mediatek_flags",
        "//litert/tools/flags/vendors:qualcomm_flags",
        "//litert/tools/flags/vendors:samsung_flags",
        "//tflite/c:c_api_types",
        "//tflite/core/c:private_c_api_types",
        "//tflite/tools:command_line_flags",
        "//tflite/tools:logging",
        "//tflite/tools/benchmark:benchmark_model_lib",
        "//tflite/tools/benchmark:benchmark_params",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:parse",
        "@com_google_absl//absl/flags:reflection",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

# copybara:uncomment_begin(google-only)
# cc_test(
#     name = "benchmark_litert_model_gpu_test",
#     srcs = ["benchmark_litert_model_gpu_test.cc"],
#     data = ["//litert/test:testdata/mobilenet_v2_1.0_224.tflite"],
#     tags = ["requires-gpu-sm90"],  # OpenCL/MIG-compatible
#     deps = [
#         ":benchmark_litert_model",
#         "@com_google_googletest//:gtest_main",
#         "//litert/runtime/accelerators/gpu:ml_drift_cl_accelerator",  # buildcleaner: keep
#         "//tflite/core/c:private_c_api_types",
#         "//tflite/tools/benchmark:benchmark_model_lib",
#         "//tflite/tools/benchmark:benchmark_params",
#     ],
# )
# copybara:uncomment_end

cc_library(
    name = "tensor_utils",
    srcs = ["tensor_utils.cc"],
    hdrs = ["tensor_utils.h"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/cc:litert_compiled_model",
        "//litert/cc:litert_element_type",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_model_types",
        "//litert/cc:litert_tensor_buffer",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "tensor_utils_test",
    srcs = ["tensor_utils_test.cc"],
    data = ["//litert/test:testdata/simple_quantized_ops.tflite"],
    deps = [
        ":tensor_utils",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/cc:litert_common",
        "//litert/cc:litert_compiled_model",
        "//litert/cc:litert_element_type",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_layout",
        "//litert/cc:litert_ranked_tensor_type",
        "//litert/cc:litert_tensor_buffer",
        "//litert/cc:litert_tensor_buffer_types",
        "//litert/test:common",
        "//litert/test:matchers",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

litert_bin(
    name = "run_model",
    srcs = ["run_model.cc"],
    copts = [
        "-DGOOGLE_COMMANDLINEFLAGS_FULL_API=1",
    ],
    data = litert_gpu_accelerator_prebuilts(),
    linkopts = symbol_opts(),
    ungrte = True,
    deps = RUN_MODEL_DEPS + litert_gpu_accelerator_deps(),
)

[
    litert_device_exec(
        name = "run_model_device_{}".format(backend),
        backend_id = backend,
        exec_args = [
            "--dispatch_library_dir={}".format(dispatch_device_rlocation(backend)),
            "--compiler_plugin_library_dir={}".format(plugin_device_rlocation(backend)),
            "--accelerator=npu",
        ],
        local_suffix = "",
        remote_suffix = None,
        target = ":run_model",
    )
    for backend in [
        "qualcomm",
        "qualcomm_v79",
        "mediatek",
        "cpu",
        "example",
        "google_tensor",
    ]
]

# Simpler (single source file) version of run_model that only requires the C++ API.
cc_binary(
    name = "run_model_simple",
    srcs = ["run_model_simple.cc"],
    copts = [
        "-DGOOGLE_COMMANDLINEFLAGS_FULL_API=1",
    ],
    deps = [
        "//litert/c:litert_common",
        "//litert/cc:litert_common",
        "//litert/cc:litert_compiled_model",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_options",
        "//litert/cc:litert_tensor_buffer",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:parse",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

# Simple dump_model that only requires the C++ API.
cc_binary(
    name = "dump_model_simple",
    srcs = ["dump_model_simple.cc"],
    deps = [
        "//litert/c:litert_model_types",
        "//litert/cc:litert_element_type",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_layout",
        "//litert/cc:litert_model",
        "//litert/cc:litert_model_types",
        "//litert/cc:litert_ranked_tensor_type",
    ],
)

cc_library(
    name = "gpu_numerics_threshold",
    srcs = ["gpu_numerics_threshold.cc"],
    hdrs = ["gpu_numerics_threshold.h"],
    deps = [
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "gpu_numerics_threshold_test",
    srcs = ["gpu_numerics_threshold_test.cc"],
    deps = [
        ":gpu_numerics_threshold",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_binary(
    name = "npu_numerics_check",
    srcs = ["npu_numerics_check.cc"],
    copts = commandline_flag_copts(),
    linkopts = symbol_opts(),
    deps = NUMERICS_CHECK_DEPS + [
        ":tensor_utils",
        "//litert/cc:litert_common",
        "//litert/tools/flags:options_parser_registry",
        "//litert/tools/flags/vendors:apple_coreai_flags",
        "//litert/tools/flags/vendors:arm_vulkan_ml_flags",
        "//litert/tools/flags/vendors:google_tensor_flags",
        "//litert/tools/flags/vendors:intel_openvino_flags",
        "//litert/tools/flags/vendors:mediatek_flags",
        "//litert/tools/flags/vendors:qualcomm_flags",
        "//litert/tools/flags/vendors:samsung_flags",
        "@com_google_absl//absl/flags:config",
        "@com_google_absl//absl/strings",
    ] + select({
        "//litert:android_build_for_3p": [],
        "//litert:android": [
            # copybara:uncomment_begin(google-only)
            # "//litert/runtime/accelerators/gpu:ml_drift_cl_accelerator",  # buildcleaner: keep
            # copybara:uncomment_end
        ],
        "//conditions:default": [],
    }),
)

litert_bin(
    name = "gpu_numerics_check",
    srcs = ["gpu_numerics_check.cc"],
    copts = [
        "-DGOOGLE_COMMANDLINEFLAGS_FULL_API=1",
    ],
    data = litert_gpu_accelerator_prebuilts(),
    linkopts = symbol_opts(),
    ungrte = True,
    deps = NUMERICS_CHECK_DEPS + [
        ":gpu_numerics_threshold",
        "//litert/cc:litert_common",
        "//litert/cc/internal:scoped_file",
        "//litert/cc/internal:scoped_weight_source",
        "//litert/cc/options:litert_gpu_options",
        "//litert/core:filesystem",
        "//tflite/c:c_api_types",
        "//tflite/tools:utils",
        "@com_google_absl//absl/strings",
    ] + litert_gpu_accelerator_deps(),
)

cc_binary(
    name = "gpu_numerics_check_cl_gl",
    srcs = ["gpu_numerics_check.cc"],
    copts = [
        "-DGOOGLE_COMMANDLINEFLAGS_FULL_API=1",
    ],
    deps = NUMERICS_CHECK_DEPS + [
        ":gpu_numerics_threshold",
        "@com_google_absl//absl/strings",
        "//litert/cc/internal:scoped_file",
        "//litert/cc/internal:scoped_weight_source",
        "//litert/cc/options:litert_gpu_options",
        "//litert/cc:litert_common",
        "//litert/core:filesystem",
        # copybara:uncomment_begin(google-only)
        # "//litert/runtime/accelerators/gpu:ml_drift_cl_gl_accelerator",  # buildcleaner: keep
        # copybara:uncomment_end
        "//tflite/c:c_api_types",
        "//tflite/tools:utils",
    ],
)

cc_binary(
    name = "gpu_numerics_check_vulkan",
    srcs = ["gpu_numerics_check.cc"],
    copts = [
        "-DGOOGLE_COMMANDLINEFLAGS_FULL_API=1",
    ],
    tags = ["requires-gpu-sm90"],  # OpenCL/MIG-compatible
    deps = NUMERICS_CHECK_DEPS + [
        ":gpu_numerics_threshold",
        "@com_google_absl//absl/strings",
        "//litert/cc/internal:scoped_file",
        "//litert/cc/internal:scoped_weight_source",
        "//litert/cc/options:litert_gpu_options",
        "//litert/cc:litert_common",
        "//litert/core:filesystem",
        # copybara:uncomment_begin(google-only)
        # "//litert/runtime/accelerators/gpu:ml_drift_vulkan_accelerator",  # buildcleaner: keep
        # copybara:uncomment_end
        "//tflite/c:c_api_types",
        "//tflite/tools:utils",
        # copybara:uncomment_begin(google-only)
        # "//third_party/vulkan_loader",
        # copybara:uncomment_end
    ],
)

cc_binary(
    name = "gpu_numerics_check_jet",
    srcs = ["gpu_numerics_check.cc"],
    copts = [
        "-DGOOGLE_COMMANDLINEFLAGS_FULL_API=1",
    ],
    tags = [
        "manual",
        "nofastbuild",
        "noios",
        "nolinux",
        "nomacos",
        "nowindows",
        "requires-gpu-sm90",  # OpenCL/MIG-compatible
    ],
    deps = NUMERICS_CHECK_DEPS + [
        ":gpu_numerics_threshold",
        "@com_google_absl//absl/strings",
        "//litert/cc/internal:scoped_file",
        "//litert/cc/internal:scoped_weight_source",
        "//litert/cc/options:litert_gpu_options",
        "//litert/cc:litert_common",
        "//litert/core:filesystem",
        # copybara:uncomment_begin(google-only)
        # "//litert/runtime/accelerators/gpu/google:jet_gpu_accelerator",  # buildcleaner: keep
        # copybara:uncomment_end
        "//tflite/c:c_api_types",
        "//tflite/tools:utils",
    ],
)

cc_binary(
    name = "analyze_model_main",
    srcs = ["analyze_model_main.cc"],
    linkopts = symbol_opts(),
    visibility = [
        "//litert:litert_internal_users",
        "//platforms/darwinn/tests/sdk_3p/litert_tools:__pkg__",
    ],
    deps = [
        ":dump",
        ":tool_display",
        "//litert/c:litert_common",
        "//litert/c:litert_op_code",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_model",
        "//litert/cc/internal:litert_logging",
        "//litert/core/model",
        "//litert/core/model:shape_inference",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:parse",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
    ],
)

# We create a library for benchmark_main.cc to faciliate the creation of a
# customized benchmark model binary that only needs linking with extra
# dependency, e.g., enabling creating of benchmark binaries with a custom
# delegate provider.
cc_library(
    name = "benchmark_model_main",
    srcs = ["benchmark_litert_model_main.cc"],
    deps = [
        ":benchmark_litert_model",
        "//litert/tools/flags/vendors:apple_coreai_flags",
        "//litert/tools/flags/vendors:arm_vulkan_ml_flags",
        "//litert/tools/flags/vendors:google_tensor_flags",
        "//litert/tools/flags/vendors:intel_openvino_flags",
        "//litert/tools/flags/vendors:mediatek_flags",
        "//litert/tools/flags/vendors:qualcomm_flags",
        "//litert/tools/flags/vendors:samsung_flags",
        "//tflite/c:c_api_types",
        "//tflite/tools:command_line_flags",
        "//tflite/tools:logging",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/flags:parse",
        "@com_google_absl//absl/flags:reflection",
        "@com_google_absl//absl/strings",
    ],
)

litert_bin(
    name = "benchmark_model",
    data = litert_gpu_accelerator_prebuilts(),
    export_litert_only = True,
    ungrte = True,
    deps = [":benchmark_model_main"] + litert_gpu_accelerator_deps(),
)

[
    litert_device_exec(
        name = "benchmark_model_device_{}".format(backend),
        backend_id = backend,
        exec_args = [
            "--dispatch_library_path={}".format(dispatch_device_rlocation(backend)),
            "--compiler_plugin_library_path={}".format(plugin_device_rlocation(backend)),
            "--use_npu=true",
        ] if backend in [
            "qualcomm",
            "qualcomm_v79",
            "mediatek",
            "google_tensor",
        ] else (
            ["--use_gpu=true"] if backend == "gpu" else ["--use_cpu=true"]
        ),
        local_suffix = "",
        remote_suffix = None,
        target = ":benchmark_model",
    )
    for backend in [
        "qualcomm",
        "qualcomm_v79",
        "mediatek",
        "cpu",
        "gpu",
        "google_tensor",
    ]
]

cc_binary(
    name = "benchmark_model_allgpu",
    deps = [
        ":benchmark_model_main",
        # copybara:uncomment_begin(google-only)
        # "//litert/runtime/accelerators/gpu:ml_drift_allgpu_accelerator",  # buildcleaner: keep
        # "//litert/runtime/accelerators/gpu:ml_drift_delegate_create",
        # copybara:uncomment_end
    ],
)

cc_binary(
    name = "benchmark_model_vulkan",
    tags = ["requires-gpu-sm90"],  # OpenCL/MIG-compatible
    deps = [
        ":benchmark_model_main",
        # copybara:uncomment_begin(google-only)
        # "//litert/runtime/accelerators/gpu:ml_drift_vulkan_accelerator",  # buildcleaner: keep
        # "//third_party/vulkan_loader",
        # copybara:uncomment_end
    ],
)

cc_binary(
    name = "benchmark_model_jet",
    tags = [
        "manual",
        "nofastbuild",
        "noios",
        "nolinux",
        "nomacos",
        "nowindows",
        "requires-gpu-sm90",  # OpenCL/MIG-compatible
    ],
    deps = [
        ":benchmark_model_main",
        # copybara:uncomment_begin(google-only)
        # "//litert/runtime/accelerators/gpu/google:jet_gpu_accelerator",  # buildcleaner: keep
        # copybara:uncomment_end
    ],
)

cc_library(
    name = "benchmark_stripped_litert_model",
    srcs = ["benchmark_stripped_litert_model.cc"],
    hdrs = ["benchmark_stripped_litert_model.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":benchmark_litert_model",
        "@flatbuffers//:runtime_cc",
        "//litert/cc:litert_buffer_ref",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_model",
        "//tflite:model_builder",
        "//tflite/c:c_api_types",
        "//tflite/c:common",
        "//tflite/tools:logging",
        "//tflite/tools/benchmark:benchmark_params",
        "//tflite/tools/strip_buffers:stripping_lib",
        # copybara:uncomment_begin(google-only)
        # "//litert/runtime/accelerators/gpu:ml_drift_allgpu_accelerator",  # buildcleaner: keep
        # copybara:uncomment_end
    ],
)

litert_device_test(
    name = "benchmark_litert_model_qualcomm_test",
    srcs = ["benchmark_litert_model_qualcomm_test.cc"],
    backend_id = "qualcomm",
    data = [
        "//litert/test:testdata/simple_add_op.tflite",
        "//litert/test:testdata/simple_add_op_qc_v75_precompiled.tflite",
    ],
    deps = [
        ":benchmark_litert_model",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_binary(
    name = "extract_bytecode",
    srcs = ["extract_bytecode.cc"],
    visibility = ["//litert:litert_public"],
    deps = [
        ":tool_display",
        "//litert/c:litert_common",
        "//litert/c:litert_op_code",
        "//litert/cc:litert_buffer_ref",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc/internal:litert_extended_model",
        "//litert/core:dispatch_op_schema",
        "//litert/core/model",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:parse",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
    ],
)

cc_binary(
    name = "apply_input_shapes_main",
    srcs = ["apply_input_shapes_main.cc"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/cc:litert_expected",
        "//litert/core/model",
        "//litert/core/model:model_load",
        "//litert/core/model:model_serialize",
        "//litert/core/model:shape_inference",
        "//litert/core/model:shape_inference_types",
        "//litert/core/util:flatbuffer_tools",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:parse",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_library(
    name = "dump_ops_util",
    srcs = ["dump_ops_util.cc"],
    hdrs = ["dump_ops_util.h"],
    deps = [
        ":dump",
        "//litert/c:litert_op_code",
        "//litert/cc:litert_buffer_ref",
        "//litert/core/model",
        "//litert/core/model:model_serialize",
        "//litert/core/util:flatbuffer_tools",
        "//tflite/converter/schema:schema_fbs",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "dump_ops_util_test",
    srcs = ["dump_ops_util_test.cc"],
    deps = [
        ":dump_ops_util",
        "//litert/c:litert_op_code",
        "//litert/core/model",
        "//litert/core/util:flatbuffer_tools_testonly",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_binary(
    name = "dump_ops",
    srcs = ["dump_ops_main.cc"],
    deps = [
        ":dump_ops_util",
        "//litert/core/model:model_load",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:parse",
        "@com_google_absl//absl/log:absl_log",
    ],
)

cc_binary(
    name = "metadata_util_main",
    srcs = ["metadata_util_main.cc"],
    deps = [
        ":tool_display",
        "//litert/c:litert_model_types",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc/internal:litert_extended_model",
        "//litert/core/model",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:parse",
    ],
)

litert_bin(
    name = "litert_vision_eval",
    srcs = ["vision_eval_main.cc"],
    copts = ["-fno-exceptions"],
    export_litert_only = True,
    ungrte = True,
    deps = ["//litert/tools/vision_eval:runner"] + litert_gpu_accelerator_deps(),
)

# Build with --define=litert_runtime_link_mode=dynamic.
litert_bin(
    name = "litert_vision_eval_dynamic_runtime",
    srcs = ["vision_eval_main.cc"],
    copts = ["-fno-exceptions"],
    data = ["//litert/c:libLiteRt.so"] + litert_gpu_accelerator_prebuilts(),
    # Allow LD_LIBRARY_PATH to select a pinned runtime.
    enable_new_dtags = True,
    linkopts = ["-lm"],
    ungrte = True,
    deps = ["//litert/tools/vision_eval:runner"],
)
