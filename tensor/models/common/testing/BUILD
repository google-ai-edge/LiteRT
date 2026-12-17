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

# Reusable test suites for the text decoders under `tensor/models/`: a model
# instantiates them with a fixture (`TYPED_TEST_P`) instead of copying the
# tests of the previous bring-up.

load("@com_google_protobuf//bazel:cc_proto_library.bzl", "cc_proto_library")
load("@com_google_protobuf//bazel:proto_library.bzl", "proto_library")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")

package(
    # copybara:uncomment default_applicable_licenses = ["//third_party/odml:license"],
    default_visibility = ["//visibility:public"],
)

cc_library(
    name = "text_decoder_runtime_test_suite",
    testonly = True,
    hdrs = ["text_decoder_runtime_test_suite.h"],
    deps = [
        "//tensor/models/common:sampler",
        "//tensor/models/common:text_decoder_runtime",
        "//tensor/models/common:weight_hooks",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest",
    ],
)

cc_library(
    name = "text_decoder_perf_smoke_test_suite",
    testonly = True,
    hdrs = ["text_decoder_perf_smoke_test_suite.h"],
    deps = [
        "//tensor/examples/utils:minijson",
        "//tensor/models/common:decoder_forward_pass",
        "//tensor/models/common:text_decoder_runtime",
        "//tensor/models/common:weight_hooks",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest",
    ],
)

# Element-wise logit closeness checks with a uniform mismatch report.
cc_library(
    name = "logit_matchers",
    testonly = True,
    srcs = ["logit_matchers.cc"],
    hdrs = ["logit_matchers.h"],
    deps = [
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest",
    ],
)

cc_test(
    name = "logit_matchers_test",
    srcs = ["logit_matchers_test.cc"],
    deps = [
        ":logit_matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

# Checked-in teacher-forced logit goldens: schema, textproto I/O, comparison
# and the `--teacher_forced_golden_output` regeneration flag.
proto_library(
    name = "teacher_forced_golden_proto",
    testonly = True,
    srcs = ["teacher_forced_golden.proto"],
)

cc_proto_library(
    name = "teacher_forced_golden_cc_proto",
    testonly = True,
    deps = [":teacher_forced_golden_proto"],
)

cc_library(
    name = "test_file_util",
    testonly = True,
    srcs = ["test_file_util.cc"],
    hdrs = ["test_file_util.h"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_test(
    name = "test_file_util_test",
    srcs = ["test_file_util_test.cc"],
    deps = [
        ":test_file_util",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "teacher_forced_golden",
    testonly = True,
    srcs = ["teacher_forced_golden.cc"],
    hdrs = ["teacher_forced_golden.h"],
    deps = [
        ":logit_matchers",
        ":teacher_forced_golden_cc_proto",
        ":test_file_util",
        "//tensor/models/common:text_decoder_runtime",
        "//tensor/utils:macros",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest",
        "@com_google_protobuf//:protobuf",
    ],
)

cc_test(
    name = "teacher_forced_golden_test",
    srcs = ["teacher_forced_golden_test.cc"],
    deps = [
        ":teacher_forced_golden",
        ":teacher_forced_golden_cc_proto",
        ":test_file_util",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_googletest//:gtest_main",
    ],
)

# Regression gate of a `TextDecoderRuntime<ModelTraits>` against its
# checked-in teacher-forced goldens, over the fixture contract of
# `text_decoder_runtime_test_suite` plus `kGoldenPath`.
cc_library(
    name = "text_decoder_golden_test_suite",
    testonly = True,
    hdrs = ["text_decoder_golden_test_suite.h"],
    deps = [
        ":logit_matchers",
        ":teacher_forced_golden",
        ":teacher_forced_golden_cc_proto",
        ":test_file_util",
        "//tensor/models/common:text_decoder_runtime",
        "//tensor/models/common:traits_based_decoder",
        "//tensor/models/common:weight_hooks",
        "//tensor/utils:macros",
        "//tensor/utils:matchers",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest",
    ],
)

# A tiny synthetic decoder mixing local sliding-window and global attention
# layers through the local attention inputs of `DecoderLayout`, as a
# `TextDecoderRuntime` traits type for backend-independent tests.
cc_library(
    name = "local_global_test_model",
    testonly = True,
    hdrs = ["local_global_test_model.h"],
    deps = [
        "//tensor",
        "//tensor:datatypes",
        "//tensor/examples/ops/transformer:transformer_ops",
        "//tensor/examples/utils:tensor_mapping",
        "//tensor/models/common:decoder_forward_pass",
        "//tensor/models/common:transformer_blocks",
        "//tensor/models/common:weight_hooks",
        "//tensor/models/common:weight_map",
        "//tensor/utils:macros",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)
