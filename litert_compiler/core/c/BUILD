load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("//litert_compiler:build_defs.bzl", "litert_compiler_copts")

package(
    # copybara:uncomment default_applicable_licenses = ["//third_party/odml:license"],
    default_visibility = ["//litert_compiler:__subpackages__"],
)

cc_library(
    name = "tflite_common",
    srcs = [],
    hdrs = [
        "builtin_op_data.h",
        "tflite_types.h",
    ],
    copts = litert_compiler_copts(),
)
