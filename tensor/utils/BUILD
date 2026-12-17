load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")

package(
    # copybara:uncomment default_applicable_licenses = ["//third_party/odml:license"],
    default_visibility = ["//visibility:public"],
)

cc_library(
    name = "macros",
    hdrs = ["macros.h"],
    includes = ["../utils"],  # copybara:comment
    deps = [
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_builder",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:source_location",
    ],
)

cc_library(
    name = "anonymous_memory",
    srcs = ["anonymous_memory.cc"],
    hdrs = ["anonymous_memory.h"],
)

cc_test(
    name = "anonymous_memory_test",
    srcs = ["anonymous_memory_test.cc"],
    deps = [
        ":anonymous_memory",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "mapped_file",
    srcs = ["mapped_file.cc"],
    hdrs = ["mapped_file.h"],
    deps = [
        ":anonymous_memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "mapped_file_test",
    srcs = ["mapped_file_test.cc"],
    deps = [
        ":mapped_file",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "parallel",
    srcs = ["parallel.cc"],
    hdrs = ["parallel.h"],
    linkopts = select({
        "@platforms//os:android": ["-llog"],
        "//conditions:default": [],
    }),
    deps = ["@pthreadpool"],
)

cc_library(
    name = "memory_utils",
    srcs = ["memory_utils.cc"],
    hdrs = ["memory_utils.h"],
    deps = [":parallel"],
)

cc_test(
    name = "memory_utils_test",
    srcs = ["memory_utils_test.cc"],
    deps = [
        ":memory_utils",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "parallel_test",
    srcs = ["parallel_test.cc"],
    deps = [
        ":parallel",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "macros_test",
    srcs = ["macros_test.cc"],
    deps = [
        ":macros",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_builder",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:cord",
        "@com_google_absl//absl/types:source_location",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "matchers",
    testonly = True,
    hdrs = ["matchers.h"],
    deps = [
        ":macros",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_googletest//:gtest",
    ],
)

# This should mirror the :matchers target and is provided for compatibility
# with internal targets that are built exclusively for OSS.
cc_library(
    name = "matchers_no_g3",
    testonly = True,
    hdrs = ["matchers.h"],
    deps = [
        ":macros",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_googletest//:gtest",
    ],
)
