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

load("@bazel_skylib//lib:selects.bzl", "selects")
load("@bazel_skylib//rules:common_settings.bzl", "bool_flag")
load("//litert/build_common:litert_build_defs.bzl", "if_google", "if_oss")
load("//litert/build_common:special_rule.bzl", "litert_friends")

package(
    # copybara:uncomment default_applicable_licenses = ["//third_party/odml:license"],
    default_visibility = [
        "//litert:__subpackages__",
    ],
)

# Referred from //third_party/tensorflow/BUILD
config_setting(
    name = "android",
    constraint_values = if_google(
        ["@platforms//os:android"],
        [],
    ),
    values = if_oss(
        {"crosstool_top": "//external:android/crosstool"},
        {},
    ),
    visibility = ["//visibility:public"],
)

config_setting(
    name = "android_x86",
    constraint_values = [
        "@platforms//cpu:x86_32",
        "@platforms//os:android",
    ],
    values = if_oss(
        {"crosstool_top": "//external:android/crosstool"},
        {},
    ),
    visibility = ["//visibility:public"],
)

config_setting(
    name = "android_x86_64",
    constraint_values = [
        "@platforms//cpu:x86_64",
        "@platforms//os:android",
    ],
    values = if_oss(
        {"crosstool_top": "//external:android/crosstool"},
        {},
    ),
    visibility = ["//visibility:public"],
)

config_setting(
    name = "android_arm",
    constraint_values = [
        "@platforms//cpu:armv7",
        "@platforms//os:android",
    ],
    values = if_oss(
        {"crosstool_top": "//external:android/crosstool"},
        {},
    ),
    visibility = ["//visibility:public"],
)

config_setting(
    name = "android_arm64",
    constraint_values = [
        "@platforms//cpu:aarch64",
        "@platforms//os:android",
    ],
    values = if_oss(
        {"crosstool_top": "//external:android/crosstool"},
        {},
    ),
    visibility = ["//visibility:public"],
)

config_setting(
    name = "android_mips64",
    constraint_values = [
        "@platforms//cpu:mips64",
        "@platforms//os:android",
    ],
    values = if_oss(
        {"crosstool_top": "//external:android/crosstool"},
        {},
    ),
    visibility = ["//visibility:public"],
)

config_setting(
    name = "chromiumos",
    constraint_values = ["@platforms//os:chromiumos"],
    visibility = ["//visibility:public"],
)

config_setting(
    name = "ios",
    constraint_values = ["@platforms//os:ios"],
    visibility = ["//visibility:public"],
)

config_setting(
    name = "ios_arm64",
    # copybara:uncomment_begin(google-only)
    # constraint_values = [
    # "@platforms//os:ios",
    # "@platforms//cpu:arm64",
    # ],
    # copybara:uncomment_end_and_comment_begin
    values = {
        "apple_platform_type": "ios",
        "cpu": "ios_arm64",
    },
    # copybara:comment_end
)

config_setting(
    name = "ios_sim_arm64",
    # copybara:uncomment_begin(google-only)
    # constraint_values = [
    # "@platforms//os:ios",
    # "@platforms//cpu:arm64",
    # "//third_party/bazel_rules/apple_support/constraints:simulator",
    # ],
    # copybara:uncomment_end_and_comment_begin
    values = {
        "apple_platform_type": "ios",
        "cpu": "ios_sim_arm64",
    },
    # copybara:comment_end
)

config_setting(
    name = "ios_x86_64",
    constraint_values = [
        "@platforms//cpu:x86_64",
        "@platforms//os:ios",
    ],
    values = if_oss(
        {"crosstool_top": "//tools/osx/crosstool:crosstool"},
        {},
    ),
    visibility = ["//visibility:public"],
)

config_setting(
    name = "macos",
    constraint_values = ["@platforms//os:macos"],
    visibility = ["//visibility:public"],
)

config_setting(
    name = "macos_x86_64",
    constraint_values = [
        "@platforms//cpu:x86_64",
        "@platforms//os:macos",
    ],
    values = {
        "apple_platform_type": "macos",
    },
    visibility = ["//visibility:public"],
)

config_setting(
    name = "macos_arm64",
    constraint_values = [
        "@platforms//cpu:aarch64",
        "@platforms//os:macos",
    ],
    values = {
        "apple_platform_type": "macos",
    },
    visibility = ["//visibility:public"],
)

config_setting(
    name = "linux",
    constraint_values = ["@platforms//os:linux"],
    visibility = ["//visibility:public"],
)

config_setting(
    name = "linux_x86_64",
    constraint_values = [
        "@platforms//cpu:x86_64",
        "@platforms//os:linux",
    ],
    visibility = ["//visibility:public"],
)

config_setting(
    name = "linux_aarch64",
    constraint_values = [
        "@platforms//cpu:aarch64",
        "@platforms//os:linux",
    ],
    visibility = ["//visibility:public"],
)

config_setting(
    name = "linux_armhf",
    constraint_values = [
        "@platforms//cpu:armv7e-mf",
        "@platforms//os:linux",
    ],
    visibility = ["//visibility:public"],
)

config_setting(
    name = "windows",
    constraint_values = ["@platforms//os:windows"],
    visibility = ["//visibility:public"],
)

config_setting(
    name = "windows_arm64",
    constraint_values = [
        "@platforms//cpu:aarch64",
        "@platforms//os:windows",
    ],
    visibility = ["//visibility:public"],
)

config_setting(
    name = "emscripten",
    constraint_values = ["@platforms//os:emscripten"],
    visibility = ["//visibility:public"],
)

config_setting(
    name = "debug",
    values = {
        "compilation_mode": "dbg",
    },
    visibility = ["//visibility:public"],
)

config_setting(
    name = "optimized",
    values = {
        "compilation_mode": "opt",
    },
    visibility = ["//visibility:public"],
)

# Controls visibility into LiteRT C++ and C APIs.
# Access to LiteRT C++ API is controlled by :litert_cc_users_static_link.
# Access to LiteRT C API is controlled by :litert_c_users.

# Users with access to the LiteRT C++ API linked statically (i.e. litert/cc/).
# This is public for now.
package_group(
    name = "litert_cc_users_static_link",
    packages = ["//..."],
)

# All packages with visibility to the internal APIs
# such as litert/cc/internal and litert/c/internal.
package_group(
    name = "litert_internal_users",
    packages = [
        "//ci/tools/...",
        "//litert/ats/...",
        "//litert/c/...",
        "//litert/cc/...",
        "//litert/compiler/...",
        "//litert/core/...",
        "//litert/google/...",
        "//litert/integration_test/...",
        "//litert/kotlin/...",
        "//litert/python/...",
        "//litert/runtime/...",
        "//litert/sdk_util/...",
        "//litert/test/...",
        "//litert/tflite_support/...",
        "//litert/tools/...",
        "//litert/vendors/...",
        "//ml_drift_delegate/...",
        "//third_party/odml/generative/fabric/adapters/litert/...",
        "//third_party/odml/infra/fabric/...",
        "//third_party/odml/infra/northbound/...",
        "//third_party/odml/infra/southbound/...",
        "//third_party/odml/litert/support/...",
        "//third_party/odml/litert/weight_loader/...",
        "//third_party/odml/litert_lm/...",
    ] + litert_friends(),
)

# All packages with visibility to the internal APIs
# such as litert/cc/internal and litert/c/internal.
package_group(
    name = "litert_friends",
    packages = litert_friends(),
)

# Users with access to the LiteRT C API.
package_group(
    name = "litert_c_users",
    includes = [
        ":litert_internal_users",
    ],
    packages = [
        "//litert/kotlin/...",
        "//litert/objc/...",
        "//litert/rust/...",
        "//litert/swift/...",
        "//litert/vendors/...",
        "//tensor/...",
    ],
)

# All litert users, least restrictive option.
package_group(
    name = "litert_public",
    packages = ["//..."],
)

package_group(
    name = "litert_python_internal_users",
    packages = [
        # copybara:uncomment "//litert/ats/google/...",
        "//litert/python/...",
        "//ci/tools/...",
        # copybara:uncomment "//third_party/py/litert_torch/...",
    ],
)

package_group(
    name = "litert_python_users",
    includes = [
        ":litert_internal_users",
    ],
    packages = [],
)

exports_files(
    glob(["*.gwsq"]) + ["METADATA"],
    visibility = ["//visibility:public"],
)

# If litert_link_capi_so is not defined, each target links LiteRT C API either statically or
# dynamically based on its own requirements.
#
# DEPRECATED: Use :litert_runtime_link_mode_dynamic instead.
config_setting(
    name = "litert_link_capi_so",
    values = {"define": "litert_link_capi_so=true"},
)

# DEPRECATED: Use :litert_runtime_link_mode_static instead.
config_setting(
    name = "litert_link_capi_static",
    values = {"define": "litert_link_capi_so=false"},
)

# LiteRT runtime will be linked dynamically.
config_setting(
    name = "litert_runtime_link_mode_dynamic",
    values = {"define": "litert_runtime_link_mode=dynamic"},
    visibility = ["//visibility:public"],
)

# LiteRT runtime will be linked statically. (This is the default behavior.)
config_setting(
    name = "litert_runtime_link_mode_static",
    values = {"define": "litert_runtime_link_mode=static"},
    visibility = ["//visibility:public"],
)

# LiteRT runtime will not be linked in the binary.
config_setting(
    name = "litert_runtime_link_mode_none",
    values = {"define": "litert_runtime_link_mode=none"},
    visibility = ["//visibility:public"],
)

config_setting(
    name = "litert_webgpu_dawn_dynamic_loader_define",
    define_values = {"litert_webgpu_dawn_dynamic_loader": "true"},
)

# Dynamically loads WebGPU Dawn (libwebgpu_dawn.so / .dylib / .dll) at runtime
# via libdawn_proc instead of linking Dawn at build or load time. Evaluates to
# false on Emscripten (:linux cannot match when :emscripten matches) so select()
# blocks never hit ambiguous-match errors when combined with :emscripten.
alias(
    name = "litert_webgpu_dawn_dynamic_loader",
    actual = select({
        ":emscripten": ":linux",
        "//conditions:default": ":litert_webgpu_dawn_dynamic_loader_define",
    }),
    visibility = ["//visibility:public"],
)

config_setting(
    name = "litert_webgpu_dawn_dynamic_loader_disabled",
    define_values = {"litert_webgpu_dawn_dynamic_loader": "false"},
    visibility = ["//visibility:public"],
)

# Configuration for building with built-in kernels (default)
config_setting(
    name = "with_builtin_ops",
    values = {"define": "litert_builtin_ops=true"},
)

# Configuration for building without built-in kernels
config_setting(
    name = "without_builtin_ops_define",
    values = {"define": "litert_builtin_ops=false"},
)

selects.config_setting_group(
    name = "without_builtin_ops",
    match_any = [
        ":without_builtin_ops_define",
        "//litert/build_common:cpu_backend_selective",
    ],
)

# Configuration for building Android builds that can't depend on libandroid.so
config_setting(
    name = "litert_android_no_jni",
    constraint_values = ["@platforms//os:android"],
    values = {
        "define": "litert_android_no_jni=true",
        "crosstool_top": "//external:android/crosstool",  # copybara:comment
    },
)

# Configuration to keep symbols even in optimized builds, useful for profiling
config_setting(
    name = "litert_keep_symbols",
    define_values = {"litert_keep_symbols": "true"},
    visibility = ["//visibility:public"],
)

# Set by Starlark transitions that build a Microdroid guest payload inside a
# regular Android app build, where `--define=microdroid=1` cannot be set.
bool_flag(
    name = "microdroid_flag",
    build_setting_default = False,
    # copybara:uncomment scope = "project",
    visibility = ["//visibility:public"],
)

config_setting(
    name = "microdroid_define",
    constraint_values = ["@platforms//os:android"],
    values = {
        "define": "microdroid=1",
    },
)

config_setting(
    name = "microdroid_flag_setting",
    constraint_values = ["@platforms//os:android"],
    flag_values = {":microdroid_flag": "true"},
)

# Configuration for Microdroid guest VM builds. Matches either
# `--define=microdroid=1` or `--//litert:microdroid_flag`.
selects.config_setting_group(
    name = "microdroid",
    match_any = [
        ":microdroid_define",
        ":microdroid_flag_setting",
    ],
    visibility = ["//visibility:public"],
)

# Configuration for 3P external releases, excluding Google-internal features
# and unreleased hardware references (aligned with
# //third_party/mediapipe/tasks:build_for_3p).
config_setting(
    name = "build_for_3p_define",
    define_values = {"BUILD_FOR_3P": "1"},
)

config_setting(
    name = "build_for_3p_flag",
    flag_values = {
        "//litert/build_common:build_for_3p": "true",
    },
)

# Matches when 3P release mode is enabled via either `--define=BUILD_FOR_3P=1`
# or `--//litert/build_common:build_for_3p=true`.
selects.config_setting_group(
    name = "build_for_3p",
    match_any = [
        ":build_for_3p_define",
        ":build_for_3p_flag",
    ],
    visibility = ["//visibility:public"],
)

# Strictly specializes :android so select() blocks can combine :android and
# :build_for_3p without ambiguity.
config_setting(
    name = "android_build_for_3p_define",
    constraint_values = if_google(
        ["@platforms//os:android"],
        [],
    ),
    define_values = {"BUILD_FOR_3P": "1"},
    values = if_oss(
        {"crosstool_top": "//external:android/crosstool"},
        {},
    ),
)

config_setting(
    name = "android_build_for_3p_flag",
    constraint_values = if_google(
        ["@platforms//os:android"],
        [],
    ),
    flag_values = {
        "//litert/build_common:build_for_3p": "true",
    },
    values = if_oss(
        {"crosstool_top": "//external:android/crosstool"},
        {},
    ),
)

selects.config_setting_group(
    name = "android_build_for_3p",
    match_any = [
        ":android_build_for_3p_define",
        ":android_build_for_3p_flag",
    ],
    visibility = ["//visibility:public"],
)
