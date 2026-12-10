load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("//litert/build_common:special_rule.bzl", "get_compatible_with_portable")
load("//litert_compiler:build_defs.bzl", "litert_compiler_copts")

package(
    # copybara:uncomment default_applicable_licenses = ["//third_party/odml:license"],
    default_visibility = ["//litert_compiler:__subpackages__"],
)

cc_library(
    name = "compatibility_macros",
    hdrs = ["compatibility_macros.h"],
    compatible_with = get_compatible_with_portable(),
    copts = litert_compiler_copts(),
)
