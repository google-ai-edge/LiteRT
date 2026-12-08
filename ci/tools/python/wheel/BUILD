load("@bazel_skylib//rules:common_settings.bzl", "string_flag")
load("//ci/tools/python/wheel/utils:platforms.bzl", "get_wheel_platform_name")
load("//ci/tools/python/wheel/utils:py_manylinux_compliance_test.bzl", "verify_manylinux_compliance_test")
load("//ci/tools/python/wheel/utils:py_wheel.bzl", "py_wheel")
load("//litert:litert.bzl", "MANYLINUX_LEVEL")
load("//litert:version.bzl", "LITERT_COMPILER_VERSION", "LITERT_CONVERTER_VERSION", "LITERT_EXPERIMENTAL_VERSION")
load("//litert/build_common:special_rule.bzl", "litert_gpu_accelerator_prebuilts")

package(
    default_visibility = ["//ci/tools/python:__subpackages__"],
)

exports_files(
    ["export_litert_compiler.lds"],
    visibility = ["//visibility:public"],
)

string_flag(
    name = "nightly_iso_date",
    build_setting_default = "",
)

genrule(
    name = "setup_py",
    srcs = ["//ci/tools/python/wheel:setup_with_binary.py"],
    outs = ["setup.py"],
    cmd = "cat $< > $@",
)

genrule(
    name = "converter_setup_py",
    srcs = ["//ci/tools/python/wheel:converter_setup_with_binary.py"],
    outs = ["converter_setup.py"],
    cmd = "cat $< > $@",
)

genrule(
    name = "compiler_setup_py",
    srcs = ["//ci/tools/python/wheel:compiler_setup_with_binary.py"],
    outs = ["compiler_setup.py"],
    cmd = "cat $< > $@",
)

genrule(
    name = "fixed_pydeps",
    srcs = [
        "//tflite/python/metrics:metrics_portable.py",
        "//tflite/python:interpreter",
    ],
    outs = [
        "metrics_portable.py",
        "interpreter.py",
    ],
    cmd = "for f in $(SRCS); do sed -e 's/tflite_runtime/ai_edge_litert/g' $$f > $(RULEDIR)/$$(basename $$f); done",
)

# Rename the namespace in the generated proto files to ai_edge_litert.
# This is required to maintain dependency between the two protos.
genrule(
    name = "fixed_protos",
    srcs = ["//tflite/profiling/proto:model_runtime_info_py"],
    outs = ["model_runtime_info_pb2.py"],
    cmd = "for f in $(SRCS); do sed -e 's/tflite\\.profiling\\.proto/ai_edge_litert/g' $$f > $(RULEDIR)/$$(basename $$f); done",
)

genrule(
    name = "relocated_tflite_protos",
    srcs = [
        "//tflite/converter:converter_flags_proto_py",
        "//tflite/converter:model_flags_proto_py",
        "//tflite/converter:types_proto_py",
        "//tflite/converter/debug:debug_options_proto_py",
    ],
    outs = [
        "ai_edge_litert/tflite/converter/converter_flags_pb2.py",
        "ai_edge_litert/tflite/converter/model_flags_pb2.py",
        "ai_edge_litert/tflite/converter/types_pb2.py",
        "ai_edge_litert/tflite/converter/debug/debug_options_pb2.py",
    ],
    cmd = select({
        "@bazel_tools//src/conditions:windows": """powershell -Command "
            \\$$srcs = '$(SRCS)'.Split(' ');
            \\$$base_out = '$(RULEDIR)/ai_edge_litert/tflite/converter';
            New-Item -Path \\$$base_out/debug -ItemType Directory -Force | Out-Null;
            foreach (\\$$f in \\$$srcs) {
                \\$$fname = Split-Path \\$$f -Leaf;
                if (\\$$fname -eq 'debug_options_pb2.py') {
                    \\$$out_dir = Join-Path \\$$base_out 'debug'
                } else {
                    \\$$out_dir = \\$$base_out
                };
                \\$$out_path = Join-Path \\$$out_dir \\$$fname;
                (Get-Content \\$$f -Raw).Replace('tflite.converter', 'ai_edge_litert.tflite.converter') | Set-Content \\$$out_path -Encoding UTF8
            }
        " """,
        "//conditions:default": """
            mkdir -p $(RULEDIR)/ai_edge_litert/tflite/converter/debug
            for f in $(SRCS); do
                fname=$$(basename $$f)
                if [ "$$fname" == "debug_options_pb2.py" ]; then
                    out_dir=$(RULEDIR)/ai_edge_litert/tflite/converter/debug
                else
                    out_dir=$(RULEDIR)/ai_edge_litert/tflite/converter
                fi
                sed 's/tflite\\.converter/ai_edge_litert.tflite.converter/g' $$f > $$out_dir/$$fname
            done
        """,
    }),
)

py_library(
    name = "tflite_converter_protos",
    srcs = [":relocated_tflite_protos"],
    imports = ["."],
    # copybara:uncomment strict_deps = False,
    visibility = ["//visibility:public"],
    deps = ["@com_google_protobuf//:protobuf_python"],
)

# This includes the dependencies that lives in litert/python/
# TODO(weiyiw): Walk the dependencies and pull in related files.
# TODO(weiyiw): Support data files.
ALL_PY_SRC_MODULES = [
    "//litert/python/aot:prepare_for_npu",
    "//litert/python/aot:aot_compile",
    "//litert/python/aot/ai_pack:export_lib",
    "//litert/python/aot/core:common",
    "//litert/python/aot/core:aot_types",
    "//litert/python/aot/core:apply_plugin",
    "//litert/python/aot/core:mlir_transforms",
    "//litert/python/aot/core:components",
    "//litert/python/aot/core:tflxx_util",
    "//litert/python/aot/vendors:import_vendor",
    "//litert/python/aot/vendors",
    "//litert/python/aot/vendors:fallback_backend",
    "//litert/python/aot/vendors/example:example_backend",
    "//litert/python/aot/vendors/google_tensor:google_tensor_backend",
    "//litert/python/aot/vendors/google_tensor:target",
    "//litert/python/aot/vendors/mediatek:mediatek_backend",
    "//litert/python/aot/vendors/mediatek:target",
    "//litert/python/aot/vendors/qualcomm:qualcomm_backend",
    "//litert/python/aot/vendors/qualcomm:target",
    "//litert/python/aot/vendors/samsung:samsung_backend",
    "//litert/python/aot/vendors/samsung:target",
    "//litert/python/aot/vendors/intel_openvino:intel_openvino_backend",
    "//litert/python/aot/vendors/intel_openvino:target",
    "//litert/python/litert_model",
    "//litert/python/tools:flatbuffer_utils",
    "//litert/python/tools:benchmark_litert_model",
]

# The Apple CoreAI AOT backend (opt-in), including the compiler's modules outside
# litert/python/, which the wheel packages as ai_edge_litert.vendors.apple_coreai.
# Not on Windows, which the CoreAI compiler does not support.
APPLE_COREAI_PY_SRC_MODULES = select({
    "//litert:windows": [],
    "//conditions:default": [
        "//litert/python/aot/vendors/apple_coreai:apple_coreai_backend",
        "//litert/python/aot/vendors/apple_coreai:target",
        "//litert/vendors/apple_coreai/schema:lcai_manifest_schema_py",
        "//litert/vendors/apple_coreai/tools:aimodel_device_compiler",
        "//litert/vendors/apple_coreai/tools:aimodel_manifest",
        "//litert/vendors/apple_coreai/tools:lcai_writer",
    ],
})

# This includes the dependencies that lives outside of litert/python/. e.g. litert/tools/
PACKAGE_DATA = select({
    "//litert:linux_x86_64": [
        "//litert/tools:apply_plugin_main",
    ],
    "//litert:linux_aarch64": [
        "//litert/tools:apply_plugin_main",
    ],
    "//litert:windows": [
        "//litert/tools:apply_plugin_main",
    ],
    "//conditions:default": [],
})

WHEEL_PLATFORM_NAME = get_wheel_platform_name()

LITERT_RUNTIME_SHARED_LIB = select({
    "@bazel_tools//src/conditions:windows": [
        "//litert/c:litert_runtime_c_api_dll",
    ],
    "//litert:macos": [
        "//litert/c:litert_runtime_c_api_dylib",
    ],
    "//conditions:default": ["//litert/c:libLiteRt.so"],
})

py_wheel(
    name = "litert_wheel",
    srcs = [
        ":fixed_protos",
        ":fixed_pydeps",
    ] + LITERT_RUNTIME_SHARED_LIB + [
        "//litert/python/litert_wrapper/compiled_model_wrapper:compiled_model",
        "//litert/python/litert_wrapper/environment_wrapper:environment",
        "//litert/python/litert_wrapper/tensor_buffer_wrapper:tensor_buffer",
        "//tflite/profiling/proto:profiling_info_py",
        "//tflite/python:schema_py",
        "//tflite/python/metrics:metrics_interface",
    ] + litert_gpu_accelerator_prebuilts() + [
        "//litert/python:pywrap_litert_binaries",
    ],
    license_file = "//:LICENSE",
    nightly_suffix = ":nightly_iso_date",
    package_data = PACKAGE_DATA,
    platform_name = WHEEL_PLATFORM_NAME,
    project_name = "ai_edge_litert",
    py_srcs = ALL_PY_SRC_MODULES + APPLE_COREAI_PY_SRC_MODULES + [
        ":relocated_tflite_protos",
    ],
    setup_py = ":setup_py",
    structured_deps = [],
    # NOTE: There is no plan to release more 1.x versions. But if that's needed in the future,
    # LITERT_FULL_VERSION should be used here instead.
    version = LITERT_EXPERIMENTAL_VERSION,
)

py_wheel(
    name = "litert_converter_wheel",
    srcs = [
        "//litert/python:pywrap_litert_with_converter_binaries",
        "//litert/python/mlir/_mlir_libs:libLiteRTCompilerMLIR.so",
        "//tflite/python:schema_py",
    ],
    append_nightly_to_project_name = False,
    license_file = "//:LICENSE",
    nightly_suffix = ":nightly_iso_date",
    platform_name = WHEEL_PLATFORM_NAME,
    project_name = "litert_converter",
    py_srcs = [
        "//litert/python/mlir",
        "//litert/python/tools/model_utils",
        "//litert/python/tools/model_utils:testing",
    ],
    setup_py = ":converter_setup_py",
    structured_deps = [],
    version = LITERT_CONVERTER_VERSION,
)

py_wheel(
    name = "litert_compiler_wheel",
    srcs = [
        "//litert_compiler/python:_litert_compiler.so",
    ],
    append_nightly_to_project_name = True,
    license_file = "//:LICENSE",
    nightly_suffix = ":nightly_iso_date",
    platform_name = WHEEL_PLATFORM_NAME,
    project_name = "litert_compiler",
    py_srcs = [],
    setup_py = ":compiler_setup_py",
    structured_deps = [],
    version = LITERT_COMPILER_VERSION,
)

verify_manylinux_compliance_test(
    name = "manylinux_compliance_test",
    aarch64_compliance_tag = MANYLINUX_LEVEL + "_aarch64",
    ppc64le_compliance_tag = MANYLINUX_LEVEL + "_ppc64le",
    wheel = ":litert_wheel",
    x86_64_compliance_tag = MANYLINUX_LEVEL + "_x86_64",
)

verify_manylinux_compliance_test(
    name = "manylinux_compliance_test_converter",
    aarch64_compliance_tag = MANYLINUX_LEVEL + "_aarch64",
    ppc64le_compliance_tag = MANYLINUX_LEVEL + "_ppc64le",
    wheel = ":litert_converter_wheel",
    x86_64_compliance_tag = MANYLINUX_LEVEL + "_x86_64",
)

verify_manylinux_compliance_test(
    name = "manylinux_compliance_test_compiler",
    aarch64_compliance_tag = MANYLINUX_LEVEL + "_aarch64",
    ppc64le_compliance_tag = MANYLINUX_LEVEL + "_ppc64le",
    wheel = ":litert_compiler_wheel",
    x86_64_compliance_tag = MANYLINUX_LEVEL + "_x86_64",
)
