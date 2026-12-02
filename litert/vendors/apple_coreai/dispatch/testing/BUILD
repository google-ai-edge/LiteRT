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
load("//litert/build_common:litert_build_defs.bzl", "litert_dynamic_lib")

package(
    # copybara:uncomment default_applicable_licenses = ["@org_tensorflow//tensorflow:license"],
    default_visibility = [
        "//litert:litert_internal_users",
        "//litert:litert_python_internal_users",
    ],
)

# In-process stand-in for the Swift CoreAI runtime wrapper: implements the C ABI
# of `coreai_runtime_wrapper.h` so that `dispatch_api_cc` can be exercised end
# to end on hosts without the CoreAI framework. Must not be linked together with
# the real wrapper (`coreai_runtime_wrapper_swift`).
cc_library(
    name = "fake_coreai_runtime",
    testonly = True,
    srcs = ["fake_coreai_runtime.cc"],
    hdrs = ["fake_coreai_runtime.h"],
    deps = [
        "//litert/vendors/apple_coreai/dispatch:dispatch_api_cc",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
    ],
    alwayslink = True,
)

# Dynamically loadable test dispatch library pairing `dispatch_api_cc` with
# `fake_coreai_runtime`, discoverable via `FindLiteRtDispatchSharedLibs`.
#
# Like the production dispatch libraries, it exports only the LiteRT vendor
# entry points (`export_litert_only`) and keeps everything it links statically
# (absl, LiteRT internals, the fake's `CoreAi*` ABI) local. Exporting those
# symbols would interpose them with the copies already loaded in the host
# process, which AddressSanitizer reports as an ODR violation (b/586566985).
litert_dynamic_lib(
    name = "fake_dispatch_lib",
    testonly = True,
    export_litert_only = True,
    linkstatic = 1,
    shared_lib_name = "fake_dispatch_so",
    so_name = "libLiteRtDispatch_AppleCoreAI_Test.so",
    deps = [
        ":fake_coreai_runtime",
        "//litert/vendors/apple_coreai/dispatch:dispatch_api_cc",
    ],
)

# Checks the symbol visibility of the test dispatch library above.
cc_test(
    name = "fake_dispatch_lib_test",
    srcs = ["fake_dispatch_lib_test.cc"],
    data = [":libLiteRtDispatch_AppleCoreAI_Test.so"],
    target_compatible_with = select({
        "//litert:windows": ["@platforms//:incompatible"],
        "//conditions:default": [],
    }),
    deps = [
        "//litert/c:litert_common",
        "//litert/test:common",
        "//litert/vendors/c:litert_dispatch_c_api",
        "@com_google_googletest//:gtest_main",
    ],
)
