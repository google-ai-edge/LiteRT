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
# ==============================================================================

load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")

package(
    # copybara:uncomment default_applicable_licenses = ["//third_party/odml:license"],
    default_visibility = ["//visibility:public"],
)

cc_library(
    name = "initialization",
    srcs = ["initialization.cc"],
    hdrs = ["initialization.h"],
    deps = [
        "@com_google_absl//absl/flags:config",
        "@com_google_absl//absl/flags:parse",
        "@com_google_absl//absl/flags:usage",
    ],
)

cc_library(
    name = "minijson",
    srcs = ["minijson.cc"],
    hdrs = ["minijson.h"],
)

cc_library(
    name = "ring_buffer",
    srcs = ["ring_buffer.cc"],
    hdrs = ["ring_buffer.h"],
    deps = [
        "//tensor/utils:macros",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "ring_buffer_test",
    srcs = ["ring_buffer_test.cc"],
    deps = [
        ":ring_buffer",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "safetensors",
    srcs = ["safetensors.cc"],
    hdrs = ["safetensors.h"],
    deps = [
        ":minijson",
        "//tensor:datatypes",
        "//tensor/internal:fp16",
    ],
)

cc_library(
    name = "perfetto_session",
    srcs = ["perfetto_session.cc"],
    hdrs = ["perfetto_session.h"],
    deps = [
        "//tensor/utils:macros",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@perfetto//:libperfetto_client_experimental",
    ],
)

cc_test(
    name = "perfetto_session_test",
    srcs = ["perfetto_session_test.cc"],
    deps = [
        ":perfetto_session",
        "//tensor/utils:matchers",
        "@com_google_googletest//:gtest_main",
        "@perfetto//:libperfetto_client_experimental",
    ],
)

cc_library(
    name = "tensor_mapping",
    srcs = ["tensor_mapping.cc"],
    hdrs = ["tensor_mapping.h"],
    deps = [
        ":safetensor_loader",
        "//tensor",
        "//tensor/utils:macros",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_test(
    name = "tensor_mapping_test",
    srcs = ["tensor_mapping_test.cc"],
    deps = [
        ":safetensor_loader",
        ":safetensor_test_util",
        ":tensor_mapping",
        "//tensor",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/utils:macros",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "safetensor_loader",
    srcs = ["safetensor_loader.cc"],
    hdrs = ["safetensor_loader.h"],
    # Perfetto v53.0 passes `-Wno-pragma-system-header-outside-header`, which
    # MSVC `cl.exe` rejects; `safetensor_loader.cc` stubs `TRACE_EVENT` when
    # `LITERT_TENSOR_ENABLE_PERFETTO` is unset.
    local_defines = select({
        "//litert:windows": [],
        "//conditions:default": ["LITERT_TENSOR_ENABLE_PERFETTO"],
    }),
    deps = [
        ":minijson",
        ":safetensors",
        "//tensor",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/internal:type_id",
        "//tensor/utils:macros",
        "//tensor/utils:mapped_file",
        "//tensor/utils:parallel",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ] + select({
        "//litert:windows": [],
        "//conditions:default": [
            ":perfetto_session",
            "@perfetto//:libperfetto_client_experimental",
        ],
    }),
)

cc_library(
    name = "safetensor_test_util",
    testonly = True,
    srcs = ["safetensor_test_util.cc"],
    hdrs = ["safetensor_test_util.h"],
    deps = [
        ":safetensors",
        "//tensor",
        "//tensor:buffer",
        "//tensor:datatypes",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest",
    ],
)

cc_test(
    name = "safetensor_loader_test",
    srcs = ["safetensor_loader_test.cc"],
    deps = [
        ":safetensor_loader",
        ":safetensor_test_util",
        ":safetensors",
        "//tensor",
        "//tensor:buffer",
        "//tensor:datatypes",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)
