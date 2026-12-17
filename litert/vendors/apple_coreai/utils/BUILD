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

package(
    # copybara:uncomment default_applicable_licenses = ["@org_tensorflow//tensorflow:license"],
    default_visibility = ["//litert:__subpackages__"],
)

# The extraction utility materializes files with POSIX primitives (open(2)
# with O_EXCL | O_NOFOLLOW, mkdir(2), mkdtemp(3)); it targets Linux (tests)
# and macOS (dispatch runtime) only.
_POSIX_ONLY = select({
    "//litert:windows": ["@platforms//:incompatible"],
    "//conditions:default": [],
})

cc_library(
    name = "lcai_extraction_util",
    srcs = ["lcai_extraction_util.cc"],
    hdrs = ["lcai_extraction_util.h"],
    target_compatible_with = _POSIX_ONLY,
    deps = [
        "//litert/c/internal:litert_logging",
        "//litert/cc:litert_common",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/vendors/apple_coreai/schema:lcai_manifest_schema",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@flatbuffers//:runtime_cc",
    ],
)

cc_test(
    name = "lcai_extraction_util_test",
    srcs = ["lcai_extraction_util_test.cc"],
    target_compatible_with = _POSIX_ONLY,
    deps = [
        ":lcai_extraction_util",
        "//litert/c:litert_common",
        "//litert/cc:litert_expected",
        "//litert/test:matchers",
        "//litert/vendors/apple_coreai/schema:lcai_manifest_schema",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers//:runtime_cc",
    ],
)
