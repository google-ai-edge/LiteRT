# Copyright 2026 The LiteRT Authors. All Rights Reserved.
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
#
# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
#

load("@rules_cc//cc:cc_test.bzl", "cc_test")

# copybara:uncomment_begin(google-only)
# package(
#     default_applicable_licenses = ["@org_tensorflow//tensorflow:license"],
# )
# copybara:uncomment_end

cc_test(
    name = "lifecycle_test",
    srcs = ["lifecycle_test.cc"],
    copts = ["-fno-exceptions"],
    data = [
        "//litert/vendors/arm_vulkan_ml/compiler:compiler_plugin_so",
        "//litert/vendors/arm_vulkan_ml/dispatch:dispatch_api_so",
    ],
    env = {
        "ARM_TEST_COMPILER": "$(rootpath //litert/vendors/arm_vulkan_ml/compiler:compiler_plugin_so)",
        "ARM_TEST_DISPATCH": "$(rootpath //litert/vendors/arm_vulkan_ml/dispatch:dispatch_api_so)",
    },
    tags = ["manual"],
    deps = [
        "//litert/cc:litert_api_types",
        "//litert/cc:litert_buffer_ref",
        "//litert/cc:litert_common",
        "//litert/cc:litert_compiled_model",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_environment_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_options",
        "//litert/cc:litert_tensor_buffer",
        "//litert/cc:litert_tensor_buffer_types",
        "//litert/cc/options:litert_arm_vulkan_ml_options",
        "//litert/cc/options:litert_cpu_options",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
    ],
)
