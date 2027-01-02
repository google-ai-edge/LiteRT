# Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("//litert/build_common:litert_build_defs.bzl", "litert_test", "make_rpaths")

package(
    # copybara:uncomment default_applicable_licenses = ["@org_tensorflow//tensorflow:license"],
    default_visibility = ["//litert:__subpackages__"],
)

litert_test(
    name = "htp_platform_info_test",
    srcs = [
        "htp_platform_info_test.cc",
    ],
    linkopts = select({
        "//litert:android": [],
        "//conditions:default": [
            make_rpaths([
                "//litert/c:litert_runtime_c_api_so",
            ]),
        ],
    }),
    linkstatic = True,
    no_main = True,
    tags = [
        "manual",
        # Don't build/test in OS until qnn is available.
        "no-remote-exec",
        "nobuilder",
        "notap",
    ],
    target_compatible_with = select({
        "@platforms//os:android": [],
        "@platforms//os:linux": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    ungrte = True,
    use_sys_malloc = True,
    deps = [
        "//litert/vendors/qualcomm:qnn_manager",
        "//litert/vendors/qualcomm:common",
        "//litert/vendors/qualcomm/core:common",
        "//litert/vendors/qualcomm/core/schema:soc_table",
        "//litert/vendors/qualcomm/core/utils:test_main",
        "//litert/vendors/qualcomm/core/utils:test_utils",
        "@com_google_googletest//:gtest",
        "@qairt//:qnn_lib_headers",
    ],
)

litert_test(
    name = "qnn_model_test",
    srcs = [
        "qnn_model_test.cc",
    ],
    linkopts = select({
        "//litert:android": [],
        "//conditions:default": [
            make_rpaths([
                "//litert/c:litert_runtime_c_api_so",
            ]),
        ],
    }),
    linkstatic = True,
    no_main = True,
    tags = [
        "manual",
        # Don't build/test in OS until qnn is available.
        "no-remote-exec",
        "nobuilder",
        "notap",
    ],
    target_compatible_with = select({
        "@platforms//os:android": [],
        "@platforms//os:linux": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    ungrte = True,
    use_sys_malloc = True,
    deps = [
        ":qnn_model_test_instantiation",
        ":test_utils",
        "//litert/vendors/qualcomm/core:common",
        "//litert/vendors/qualcomm/core/utils:test_main",
        "@com_google_googletest//:gtest",
    ],
)

cc_library(
    name = "qnn_model_test_instantiation",
    testonly = True,
    srcs = ["qnn_model_test_instantiation.cc"],
    deps = [
        ":test_utils",
        "@com_google_googletest//:gtest",
    ],
    # The source only contributes GoogleTest registration through a static
    # initializer. Keep it when linking each standalone test executable.
    alwayslink = True,
)

cc_library(
    name = "test_utils",
    testonly = True,
    srcs = ["test_utils.cc"],
    hdrs = ["test_utils.h"],
    deps = [
        "//litert/vendors/qualcomm:qnn_manager",
        "//litert/vendors/qualcomm/core:common",
        "//litert/vendors/qualcomm/core:context_config_builder",
        "//litert/vendors/qualcomm/core:tensor_pool",
        "//litert/vendors/qualcomm/core/backends:backend_factory",
        "//litert/vendors/qualcomm/core/backends:qnn_backend",
        "//litert/vendors/qualcomm/core/schema:soc_table",
        "//litert/vendors/qualcomm/core/utils:qnn_model",
        "//litert/vendors/qualcomm/core/utils:test_utils",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_googletest//:gtest",
    ],
)
