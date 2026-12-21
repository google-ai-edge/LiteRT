load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load(
    "//litert/build_common:litert_build_defs.bzl",
    "make_rpaths",
)

package(
    # copybara:uncomment default_applicable_licenses = ["//third_party/odml:license"],
    default_visibility = ["//visibility:public"],
)

cc_library(
    name = "hooks",
    srcs = [
        "hooks_utils.cc",
        "power_trace_hook.cc",
        "tpu_tile_hook.cc",
    ],
    hdrs = [
        "hooks_utils.h",
        "power_trace_hook.h",
        "tpu_tile_hook.h",
    ],
    linkopts = select({
        "//litert:windows": [],
        "//conditions:default": ["-ldl"],
    }),
    deps = [
        "//litert/c:litert_any",
        "//litert/c:litert_common",
        "//litert/c:litert_metrics_header",
        "//litert/c/internal:litert_logging",
        "//litert/vendors/c:litert_dispatch_c_api",
        "//litert/vendors/google_tensor/dispatch:dispatch_api_headers",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
    ],
)

_LINUX_ONLY = select({
    "//litert:linux": [],
    "//conditions:default": ["@platforms//:incompatible"],
})

cc_binary(
    name = "libperfetto_android_internal.so",
    testonly = 1,
    srcs = ["testdata/libperfetto_android_internal.cc"],
    linkshared = 1,
    target_compatible_with = _LINUX_ONLY,
)

cc_test(
    name = "power_trace_hook_test",
    srcs = ["power_trace_hook_test.cc"],
    data = [":libperfetto_android_internal.so"],
    linkopts = [
        make_rpaths([
            "//litert/vendors/google_tensor/hooks:libperfetto_android_internal.so",
        ]),
    ],
    linkstatic = True,
    target_compatible_with = _LINUX_ONLY,
    deps = [
        ":hooks",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "power_trace_hook_missing_hal_test",
    srcs = ["power_trace_hook_missing_hal_test.cc"],
    linkstatic = True,
    target_compatible_with = _LINUX_ONLY,
    deps = [
        ":hooks",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)
