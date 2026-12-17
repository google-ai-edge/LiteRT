load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("//litert_compiler:build_defs.bzl", "litert_compiler_copts")

package(
    # copybara:uncomment default_applicable_licenses = ["//third_party/odml:license"],
    default_visibility = ["//litert_compiler:__subpackages__"],
)

cc_library(
    name = "flatbuffer_conversions",
    srcs = ["flatbuffer_conversions.cc"],
    hdrs = [
        "flatbuffer_conversions.h",
    ],
    copts = litert_compiler_copts(),
    deps = [
        "//litert_compiler/core/c:tflite_common",
        "//litert_compiler/kernels/internal:compatibility_macros",
        "//tflite/converter/schema:schema_fbs",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings:str_format",
        "@flatbuffers//:runtime_cc",
    ],
)

cc_test(
    name = "flatbuffer_conversions_test",
    size = "small",
    srcs = ["flatbuffer_conversions_test.cc"],
    deps = [
        ":flatbuffer_conversions",
        "//litert_compiler/core/c:tflite_common",
        "//tflite/converter/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers//:runtime_cc",
    ],
)
