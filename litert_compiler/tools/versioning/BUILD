load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")

package(
    # copybara:uncomment default_applicable_licenses = ["//third_party/odml:license"],
    default_visibility = ["//litert_compiler:__subpackages__"],
)

cc_library(
    name = "op_signature",
    srcs = [
        "op_signature.cc",
    ],
    hdrs = [
        "op_signature.h",
    ],
    deps = [
        "//litert_compiler/core/api:flatbuffer_conversions",
        "//litert_compiler/core/c:tflite_common",
        "//tflite/converter/schema:schema_fbs",
        "//tflite/converter/schema:schema_fbs_with_mutable",
        "//tflite/converter/schema:schema_utils",
        "@flatbuffers//:runtime_cc",
    ],
)

cc_library(
    name = "versioning",
    srcs = [
        "op_version.cc",
        "runtime_version.cc",
    ],
    hdrs = [
        "op_version.h",
        "runtime_version.h",
    ],
    deps = [
        ":op_signature",
        "//litert_compiler/core/c:tflite_common",
        "//litert_compiler/kernels/internal:compatibility_macros",
        "//tflite/converter/schema:schema_fbs",
        "//tflite/converter/schema:schema_fbs_with_mutable",
        "//tflite/converter/schema:schema_utils",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/strings",
        "@flatbuffers",
    ],
)

cc_test(
    name = "op_version_test",
    srcs = ["op_version_test.cc"],
    deps = [
        ":op_signature",
        ":versioning",
        "//litert_compiler/core/c:tflite_common",
        "//tflite/converter/schema:schema_fbs",
        "//tflite/converter/schema:schema_fbs_with_mutable",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers//include/flatbuffers:flatbuffer_builder",
    ],
)

cc_test(
    name = "runtime_version_test",
    srcs = ["runtime_version_test.cc"],
    deps = [
        ":versioning",
        "//tflite/converter/schema:schema_fbs_with_mutable",
        "@com_google_googletest//:gtest_main",
    ],
)
