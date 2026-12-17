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

load("@com_google_protobuf//bazel:cc_proto_library.bzl", "cc_proto_library")
load("@com_google_protobuf//bazel:proto_library.bzl", "proto_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("@rules_shell//shell:sh_test.bzl", "sh_test")
load("//litert/build_common:litert_build_defs.bzl", "if_oss", "litert_dynamic_lib")
load("//litert/build_common:special_rule.bzl", "friends_of_google_tensor_compiler_plugin")

package(
    # copybara:uncomment default_applicable_licenses = ["@org_tensorflow//tensorflow:license"],
    default_visibility = ["//visibility:private"],
)

litert_dynamic_lib(
    name = "compiler_plugin",
    srcs = ["compiler_plugin.cc"],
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
    linkopts = if_oss(select({
        "//litert:linux": [
            # Statically link the GNU C++ and unwind runtimes in OSS Linux
            # builds (@rules_ml_toolchain passes -nostdlib/-nodefaultlibs and
            # appends -lstdc++/-lgcc_s) so the prebuilt plugin loads in minimal
            # containers such as GRTE that omit libstdc++.so.6 and libgcc_s.so.1.
            "-Wl,-l:libstdc++.a",
            "-Wl,-l:libgcc_eh.a",
            "-Wl,-l:libgcc.a",
            "-Wl,--as-needed",
        ],
        "//conditions:default": [],
    })),
    linkstatic = 1,
    local_defines = select({
        "//litert:build_for_3p": ["BUILD_FOR_3P"],
        "//conditions:default": [],
    }),
    shared_lib_name = "google_tensor_compiler_plugin_so",
    so_name = "libLiteRtCompilerPlugin_google_tensor.so",
    tags = [
        # Don't build/test in OS until google tensor is available.
        "nobuilder",
        "no_oss",
        "notap",
    ],
    target_compatible_with = select({
        "//litert:linux": [],
        "//litert:android": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    ungrte = True,
    visibility = [
        "//litert:__subpackages__",
    ] + friends_of_google_tensor_compiler_plugin(),
    deps = [
        "//litert/c:litert_builder_header",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c:litert_op_options_header",
        "//litert/c/internal:litert_abi_header",
        "//litert/c/internal:litert_logging",
        "//litert/c/internal:litert_logging_helper_with_compiler_context",
        "//litert/c/options:litert_google_tensor_options",
        "//litert/c/options:litert_google_tensor_options_type",
        "//litert/cc:litert_buffer_ref",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc/internal:litert_c_types_printing",
        "//litert/cc/internal:litert_context_wrapper",
        "//litert/cc/internal:litert_handle",
        "//litert/cc/internal:litert_opaque_options_wrapper",
        "//litert/cc/internal:litert_options_wrapper",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/core/model:model_serialize",
        "//litert/core/util:flatbuffer_tools",
        "//litert/vendors/c:litert_compiler_plugin_api",
        "//litert/vendors/google_tensor:adapter",
        "//tflite/converter/schema:schema_fbs",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_protobuf//:protobuf",
        "@com_googlesource_code_re2//:re2",
    ] + select({
        # copybara:uncomment_begin(google-only)
        # "//litert:build_for_3p": [":google_tensor_options_3p_cc_proto"],
        # copybara:uncomment_end
        "//conditions:default": [":google_tensor_options_cc_proto"],
    }),
)

cc_test(
    name = "compiler_plugin_test",
    srcs = [
        "compiler_plugin_test.cc",
    ],
    data = [
        "//litert/test:mlir_test_data",
        "//litert/test:mlir_test_data_stablehlo",
        "//litert/test:tflite_test_data",
    ],
    linkstatic = True,
    local_defines = select({
        "//litert:build_for_3p": ["BUILD_FOR_3P"],
        "//conditions:default": [],
    }),
    tags = [
        # Tests with ungrte deps do not currently work on forge.
        "no-remote-exec",
        "notap",
        # Don't build/test in OS until google tensor is available.
        "nobuilder",
        "no_oss",
        # Sanitizer runtime doesn't work with anything that loads a shared library.
        "nosan",
        "manual",
        "noheapcheck",
    ],
    # This test can only be run on Android and Linux.
    target_compatible_with = select({
        "//litert:linux": [],
        "//litert:android": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":compiler_plugin",  # buildcleaner: keep
        "//litert/c:litert_common",
        "//litert/c:litert_model",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c:litert_op_options",
        "//litert/c/internal:litert_abi_header",
        "//litert/c/internal:litert_compiler_context_testonly",
        "//litert/c/options:litert_google_tensor_options",
        "//litert/c/options:litert_google_tensor_options_type",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_options",
        "//litert/cc/internal:litert_extended_model",
        "//litert/cc/options:litert_google_tensor_options",
        "//litert/compiler/cc:litert_model",
        "//litert/core/model",
        "//litert/core/util:flatbuffer_tools",
        "//litert/test:common",
        "//litert/test:load_test_model",
        "//litert/test:matchers",
        "//litert/vendors/c:litert_compiler_plugin_api",
        "//litert/vendors/cc:litert_compiler_plugin",
        "//litert/vendors/google_tensor:adapter",  # buildcleaner: keep
        "//tflite/converter/schema:schema_fbs",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main_no_heapcheck",
    ] + select({
        # copybara:uncomment_begin(google-only)
        # "//litert:build_for_3p": [":google_tensor_options_3p_cc_proto"],
        # copybara:uncomment_end
        "//conditions:default": [":google_tensor_options_cc_proto"],
    }),
)

proto_library(
    name = "google_tensor_options_proto",
    srcs = ["google_tensor_options.proto"],
    visibility = ["//litert/vendors/google_tensor:__subpackages__"],
)

cc_proto_library(
    name = "google_tensor_options_cc_proto",
    visibility = [
        "//litert/vendors/google_tensor:__subpackages__",
        "//platforms/darwinn/compiler:__subpackages__",
    ],
    deps = [":google_tensor_options_proto"],
)

# copybara:uncomment_begin(google-only)
# # Scrub google-only blocks (e.g., unreleased hardware enum values and internal
# # experimental fields) from the proto before protoc compiles it for 3P builds so
# # they are excluded from the embedded FileDescriptorProto.
# genrule(
#     name = "google_tensor_options_3p_proto_file",
#     srcs = ["google_tensor_options.proto"],
#     outs = ["google_tensor_options_3p.proto"],
#     cmd = "perl -0777 -pe 's{^[ \\t]*//[ \\t]*copybara:comment_begin\\(google-only\\).*?^[ \\t]*//[ \\t]*copybara:comment_end[^\\n]*\\n?}{}gms;' $< > $@ && if grep -qi 'copybara:' $@; then echo 'ERROR: unhandled copybara directive in $@' >&2; exit 1; fi",
# )
#
# proto_library(
#     name = "google_tensor_options_3p_proto",
#     srcs = [":google_tensor_options_3p_proto_file"],
# )
#
# cc_proto_library(
#     name = "google_tensor_options_3p_cc_proto",
#     visibility = ["//litert/vendors/google_tensor:__subpackages__"],
#     deps = [":google_tensor_options_3p_proto"],
# )
# copybara:uncomment_end

sh_test(
    name = "google_tensor_compiler_plugin_so_symbol_test",
    srcs = ["//litert/test:litert_compiler_plugin_symbol_test.sh"],
    args = [
        "$(rootpath :google_tensor_compiler_plugin_so)",
    ],
    data = [
        ":google_tensor_compiler_plugin_so",
    ],
)
