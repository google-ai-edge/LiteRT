load("@com_google_protobuf//bazel:cc_proto_library.bzl", "cc_proto_library")
load("@com_google_protobuf//bazel:proto_library.bzl", "proto_library")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")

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
load("//litert/build_common:litert_build_defs.bzl", "litert_lib", "make_rpaths")

package(
    # copybara:uncomment default_applicable_licenses = ["@org_tensorflow//tensorflow:license"],
    default_visibility = ["//litert:__subpackages__"],
)

litert_lib(
    name = "adapter_aot",
    srcs = [
        "adapter_aot.cc",
        "adapter_aot.h",
    ],
    hdrs = ["adapter.h"],
    data = select({
        "//litert:build_for_3p": [],
        "//conditions:default": [
            # copybara:uncomment_begin(google-only)
            # "//platforms/darwinn/compiler/external:litert_plugin_compiler",
            # copybara:uncomment_end
        ],
    }),
    linkopts = select({
        "//litert:build_for_3p": [],
        "//conditions:default": [
            # TODO(abhirs): Make this work for OS.
            #copybara:comment_begin(google-only)
            make_rpaths(["platforms/darwinn/compiler/external"]),
            # copybara:uncomment_end
        ],
    }),
    tags = [
        # Don't build/test in OS until liblitert_plugin_compiler.so is available.
        "nobuilder",
        "no_oss",
    ],
    ungrte = False,
    deps = [
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c/internal:litert_logging",
        "//litert/cc:litert_expected",
        "//litert/core:dynamic_loading",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
    ],
)

proto_library(
    name = "edgetpu_compiler_options_proto",
    srcs = ["edgetpu_compiler_options.proto"],
)

cc_proto_library(
    name = "edgetpu_compiler_options_cc_proto",
    visibility = [
        # copybara:uncomment_begin(google-only)
        # "//third_party/darwinn/litert:__subpackages__",
        # copybara:uncomment_end
    ],
    deps = [
        ":edgetpu_compiler_options_proto",
    ],
)

cc_library(
    name = "edgetpu_compiler_api",
    hdrs = ["edgetpu_compiler_api.h"],
    visibility = [
        # copybara:uncomment_begin(google-only)
        # "//third_party/darwinn/litert:__subpackages__",
        # copybara:uncomment_end
    ],
)

litert_lib(
    name = "adapter_odc",
    srcs = [
        "adapter_odc.cc",
    ],
    hdrs = [
        "adapter.h",
        "adapter_odc.h",
    ],
    defines = ["LITERT_GOOGLE_TENSOR_ODC=1"],
    local_defines = select({
        "//litert:build_for_3p": ["BUILD_FOR_3P"],
        "//conditions:default": [],
    }),
    deps = [
        ":edgetpu_compiler_api",
        ":edgetpu_compiler_options_cc_proto",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c/internal:litert_logging",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc/internal:litert_shared_library",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ] + select({
        # copybara:uncomment_begin(google-only)
        # "//litert:build_for_3p": [
        # "//litert/vendors/google_tensor/compiler:google_tensor_options_3p_cc_proto",
        # ],
        # copybara:uncomment_end
        "//conditions:default": [
            "//litert/vendors/google_tensor/compiler:google_tensor_options_cc_proto",
        ],
    }),
)

cc_test(
    name = "adapter_odc_test",
    srcs = ["adapter_odc_test.cc"],
    target_compatible_with = select({
        "//litert:android": [],
        "//litert:linux": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":adapter_odc",
        ":edgetpu_compiler_options_cc_proto",
        "//litert/c:litert_common",
        "//litert/cc:litert_expected",
        "//litert/test:matchers",
        "//litert/vendors/google_tensor/compiler:google_tensor_options_cc_proto",
        "@com_google_googletest//:gtest_main",
    ],
)

litert_lib(
    name = "adapter",
    hdrs = ["adapter.h"],
    visibility = [
        "//litert:__subpackages__",
        "//litert:litert_friends",
    ],
    deps = [
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/cc:litert_expected",
        "@com_google_absl//absl/types:span",
    ] + select({
        "//litert:android": [":adapter_odc"],
        "//conditions:default": [":adapter_aot"],
    }),
)

cc_test(
    name = "adapter_test",
    srcs = ["adapter_test.cc"],
    data = [
        "//litert/test:mlir_test_data",
        "//litert/test:tflite_test_data",
    ],
    linkstatic = 1,
    local_defines = select({
        "//litert:build_for_3p": ["BUILD_FOR_3P"],
        "//conditions:default": [],
    }),
    tags = [
        # Tests with ungrte deps do not currently work on forge.
        "no-remote-exec",
        "notap",
        #Don't build/test in OS until liblitert_plugin_compiler.so is available.
        "nobuilder",
        "no_oss",
        # Sanitizer runtime doesn't work with anything that uses dlopen.
        "nosan",
        "manual",
        "noheapcheck",
    ],
    # This test can only be run on Android and Linux.
    target_compatible_with = select({
        "//litert:android": [],
        "//litert:linux": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":adapter",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_runtime_c_api_shared_lib",
        "//litert/c/internal:litert_logging",
        "//litert/cc:litert_buffer_ref",
        "//litert/core/model:model_serialize",
        "//litert/test:common",
        "//litert/test:load_test_model",
        "//litert/test:matchers",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main_no_heapcheck",
    ] + select({
        # copybara:uncomment_begin(google-only)
        # "//litert:build_for_3p": [
        # "//litert/vendors/google_tensor/compiler:google_tensor_options_3p_cc_proto",
        # ],
        # copybara:uncomment_end
        "//conditions:default": [
            "//litert/vendors/google_tensor/compiler:google_tensor_options_cc_proto",
        ],
    }),
)
