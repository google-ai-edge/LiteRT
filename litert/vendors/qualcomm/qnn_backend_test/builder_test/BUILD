# Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

load("//litert/build_common:litert_build_defs.bzl", "litert_test", "make_rpaths")

package(
    # copybara:uncomment default_applicable_licenses = ["@org_tensorflow//tensorflow:license"],
    default_visibility = ["//litert:__subpackages__"],
    features = ["-layering_check"],  # buildifier: disable=no-layering-check
)

_COMPATIBLE_OS = select({
    "//litert:android": [],
    "//litert:linux": [],
    "//litert:windows": [],
    "//conditions:default": ["@platforms//:incompatible"],
})

_QNN_DEPS = select({
    "//litert:linux_x86_64": [
        # copybara:uncomment_begin(google-only)
        # "@qairt//:linux_deps",
        # copybara:uncomment_end
    ],
    "//conditions:default": [],
})

litert_test(
    name = "conv2d_test",
    srcs = ["conv2d_test.cc"],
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
        "noasan",
        "nomsan",
        "nosan",
        "notsan",
    ],
    target_compatible_with = _COMPATIBLE_OS,
    ungrte = True,
    use_sys_malloc = True,
    deps = [
        "//litert/vendors/qualcomm/core:common",
        "//litert/vendors/qualcomm/core:tensor_pool",
        "//litert/vendors/qualcomm/core/builders:conv2d_op_builder",
        "//litert/vendors/qualcomm/core/utils:test_main",
        "//litert/vendors/qualcomm/core/wrappers:op_wrapper",
        "//litert/vendors/qualcomm/core/wrappers:quantize_params_wrapper",
        "//litert/vendors/qualcomm/core/wrappers:tensor_wrapper",
        "//litert/vendors/qualcomm/qnn_backend_test:test_utils",
        "@qairt//:qnn_lib_headers",
    ] + _QNN_DEPS,
)

litert_test(
    name = "depthwise_conv2d_test",
    srcs = [
        "depthwise_conv2d_test.cc",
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
        "noasan",
        "nomsan",
        "nosan",
        "notsan",
    ],
    target_compatible_with = _COMPATIBLE_OS,
    ungrte = True,
    use_sys_malloc = True,
    deps = [
        "//litert/vendors/qualcomm/core:common",
        "//litert/vendors/qualcomm/core:op_code",
        "//litert/vendors/qualcomm/core:tensor_pool",
        "//litert/vendors/qualcomm/core/builders:depthwise_conv2d_op_builder",
        "//litert/vendors/qualcomm/core/utils:miscs",
        "//litert/vendors/qualcomm/core/utils:test_main",
        "//litert/vendors/qualcomm/core/wrappers:op_wrapper",
        "//litert/vendors/qualcomm/core/wrappers:quantize_params_wrapper",
        "//litert/vendors/qualcomm/core/wrappers:tensor_wrapper",
        "//litert/vendors/qualcomm/qnn_backend_test:qnn_model_test_instantiation",
        "//litert/vendors/qualcomm/qnn_backend_test:test_utils",
        "@qairt//:qnn_lib_headers",
    ] + _QNN_DEPS,
)

litert_test(
    name = "relu_test",
    srcs = [
        "relu_test.cc",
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
        "noasan",
        "nomsan",
        "nosan",
        "notsan",
    ],
    target_compatible_with = _COMPATIBLE_OS,
    ungrte = True,
    use_sys_malloc = True,
    deps = [
        "//litert/vendors/qualcomm/core/builders:relu_op_builder",
        "//litert/vendors/qualcomm/core/utils:test_main",
        "//litert/vendors/qualcomm/core/wrappers:op_wrapper",
        "//litert/vendors/qualcomm/qnn_backend_test:qnn_model_test_instantiation",
        "@qairt//:qnn_lib_headers",
    ] + _QNN_DEPS,
)

litert_test(
    name = "quantize_test",
    srcs = ["quantize_test.cc"],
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
        "noasan",
        "nomsan",
        "nosan",
        "notsan",
    ],
    target_compatible_with = _COMPATIBLE_OS,
    ungrte = True,
    use_sys_malloc = True,
    deps = [
        "//litert/vendors/qualcomm/core:common",
        "//litert/vendors/qualcomm/core:tensor_pool",
        "//litert/vendors/qualcomm/core/builders:quantize_op_builder",
        "//litert/vendors/qualcomm/core/utils:test_main",
        "//litert/vendors/qualcomm/core/wrappers:op_wrapper",
        "//litert/vendors/qualcomm/core/wrappers:quantize_params_wrapper",
        "@qairt//:qnn_lib_headers",
    ] + _QNN_DEPS,
)

litert_test(
    name = "topk_test",
    srcs = [
        "topk_test.cc",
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
        "noasan",
        "nomsan",
        "nosan",
        "notsan",
    ],
    target_compatible_with = _COMPATIBLE_OS,
    ungrte = True,
    use_sys_malloc = True,
    deps = [
        "//litert/vendors/qualcomm/core/builders:topk_op_builder",
        "//litert/vendors/qualcomm/core/utils:test_main",
        "//litert/vendors/qualcomm/core/wrappers:op_wrapper",
        "//litert/vendors/qualcomm/qnn_backend_test:qnn_model_test_instantiation",
        "@qairt//:qnn_lib_headers",
    ] + _QNN_DEPS,
)

litert_test(
    name = "elementwise_test",
    srcs = [
        "elementwise_test.cc",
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
        "noasan",
        "nomsan",
        "nosan",
        "notsan",
    ],
    target_compatible_with = _COMPATIBLE_OS,
    ungrte = True,
    use_sys_malloc = True,
    deps = [
        "//litert/vendors/qualcomm/core:op_code",
        "//litert/vendors/qualcomm/core/builders:elementwise_op_builder",
        "//litert/vendors/qualcomm/core/builders:gelu_op_builder",
        "//litert/vendors/qualcomm/core/builders:logistic_op_builder",
        "//litert/vendors/qualcomm/core/builders:relu6_op_builder",
        "//litert/vendors/qualcomm/core/builders:relu_0to1_op_builder",
        "//litert/vendors/qualcomm/core/builders:relu_n1to1_op_builder",
        "//litert/vendors/qualcomm/core/builders:tanh_op_builder",
        "//litert/vendors/qualcomm/core/utils:miscs",
        "//litert/vendors/qualcomm/core/utils:test_main",
        "//litert/vendors/qualcomm/core/wrappers:op_wrapper",
        "//litert/vendors/qualcomm/core/wrappers:quantize_params_wrapper",
        "//litert/vendors/qualcomm/qnn_backend_test:qnn_model_test_instantiation",
        "@qairt//:qnn_lib_headers",
    ] + _QNN_DEPS,
)

litert_test(
    name = "embedding_lookup_test",
    srcs = [
        "embedding_lookup_test.cc",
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
        "noasan",
        "nomsan",
        "nosan",
        "notsan",
    ],
    target_compatible_with = _COMPATIBLE_OS,
    ungrte = True,
    use_sys_malloc = True,
    deps = [
        "//litert/vendors/qualcomm/core:common",
        "//litert/vendors/qualcomm/core:tensor_pool",
        "//litert/vendors/qualcomm/core/builders:embedding_lookup_op_builder",
        "//litert/vendors/qualcomm/core/utils:miscs",
        "//litert/vendors/qualcomm/core/utils:test_main",
        "//litert/vendors/qualcomm/core/wrappers:op_wrapper",
        "//litert/vendors/qualcomm/core/wrappers:quantize_params_wrapper",
        "//litert/vendors/qualcomm/qnn_backend_test:qnn_model_test_instantiation",
        "@qairt//:qnn_lib_headers",
    ] + _QNN_DEPS,
)

litert_test(
    name = "onehot_test",
    srcs = [
        "onehot_test.cc",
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
        "noasan",
        "nomsan",
        "nosan",
        "notsan",
    ],
    target_compatible_with = _COMPATIBLE_OS,
    ungrte = True,
    use_sys_malloc = True,
    deps = [
        "//litert/vendors/qualcomm/core/builders:onehot_op_builder",
        "//litert/vendors/qualcomm/core/utils:test_main",
        "//litert/vendors/qualcomm/qnn_backend_test:qnn_model_test_instantiation",
        "@qairt//:qnn_lib_headers",
    ] + _QNN_DEPS,
)

litert_test(
    name = "pack_test",
    srcs = [
        "pack_test.cc",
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
        "noasan",
        "nomsan",
        "nosan",
        "notsan",
    ],
    target_compatible_with = _COMPATIBLE_OS,
    ungrte = True,
    use_sys_malloc = True,
    deps = [
        "//litert/vendors/qualcomm/core/builders:pack_op_builder",
        "//litert/vendors/qualcomm/core/utils:test_main",
        "//litert/vendors/qualcomm/core/wrappers:op_wrapper",
        "//litert/vendors/qualcomm/qnn_backend_test:qnn_model_test_instantiation",
        "@qairt//:qnn_lib_headers",
    ] + _QNN_DEPS,
)

litert_test(
    name = "pad_test",
    srcs = [
        "pad_test.cc",
    ],
    data = select({
        "//litert:linux_x86_64": [
            # copybara:uncomment_begin(google-only)
            # "@qairt//:qnn_lpai_x86_64_host_libs",
            # copybara:uncomment_end
        ],
        "//conditions:default": [],
    }),
    env = select({
        "//litert:linux_x86_64": {
            # copybara:uncomment_begin(google-only)
            # "LD_LIBRARY_PATH": "third_party/qairt/latest/lib/x86_64-linux-clang",
            # copybara:uncomment_end
        },
        "//conditions:default": {},
    }),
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
        # Don't build/test in OS until qnn is available.
        "no-remote-exec",
        "nobuilder",
        "notap",
        "manual",
    ],
    target_compatible_with = select({
        "@platforms//os:android": [],
        "@platforms//os:linux": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    ungrte = True,
    use_sys_malloc = True,
    deps = [
        "//litert/vendors/qualcomm/core:common",
        "//litert/vendors/qualcomm/core:op_code",
        "//litert/vendors/qualcomm/core:tensor_pool",
        "//litert/vendors/qualcomm/core/builders:pad_op_builder",
        "//litert/vendors/qualcomm/core/utils:test_main",
        "//litert/vendors/qualcomm/core/wrappers:op_wrapper",
        "//litert/vendors/qualcomm/core/wrappers:quantize_params_wrapper",
        "//litert/vendors/qualcomm/core/wrappers:tensor_wrapper",
        "//litert/vendors/qualcomm/qnn_backend_test:test_utils",
        "@qairt//:qnn_lib_headers",
    ] + select({
        "//litert:linux_x86_64": [
            "@qairt//:libQnnLpai.so",
        ],
        "//conditions:default": [],
    }) + _QNN_DEPS,
)

litert_test(
    name = "squeeze_test",
    srcs = [
        "squeeze_test.cc",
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
        "noasan",
        "nomsan",
        "nosan",
        "notsan",
    ],
    target_compatible_with = _COMPATIBLE_OS,
    ungrte = True,
    use_sys_malloc = True,
    deps = [
        "//litert/vendors/qualcomm/core/builders:squeeze_op_builder",
        "//litert/vendors/qualcomm/core/utils:test_main",
        "//litert/vendors/qualcomm/core/wrappers:quantize_params_wrapper",
        "//litert/vendors/qualcomm/qnn_backend_test:qnn_model_test_instantiation",
        "@qairt//:qnn_lib_headers",
    ] + _QNN_DEPS,
)

litert_test(
    name = "splitv_test",
    srcs = [
        "splitv_test.cc",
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
        "noasan",
        "nomsan",
        "nosan",
        "notsan",
    ],
    target_compatible_with = _COMPATIBLE_OS,
    ungrte = True,
    use_sys_malloc = True,
    deps = [
        "//litert/vendors/qualcomm/core:op_code",
        "//litert/vendors/qualcomm/core/builders:splitv_op_builder",
        "//litert/vendors/qualcomm/core/utils:test_main",
        "//litert/vendors/qualcomm/qnn_backend_test:qnn_model_test_instantiation",
        "@qairt//:qnn_lib_headers",
    ] + _QNN_DEPS,
)

litert_test(
    name = "transpose_conv3d_test",
    srcs = [
        "transpose_conv3d_test.cc",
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
        "noasan",
        "nomsan",
        "nosan",
        "notsan",
    ],
    target_compatible_with = _COMPATIBLE_OS,
    ungrte = True,
    use_sys_malloc = True,
    deps = [
        "//litert/vendors/qualcomm/core:op_code",
        "//litert/vendors/qualcomm/core/builders:op_builder",
        "//litert/vendors/qualcomm/core/builders:transpose_conv3d_op_builder",
        "//litert/vendors/qualcomm/core/utils:test_main",
        "//litert/vendors/qualcomm/core/wrappers:quantize_params_wrapper",
        "//litert/vendors/qualcomm/qnn_backend_test:qnn_model_test_instantiation",
        "@qairt//:qnn_lib_headers",
    ] + _QNN_DEPS,
)

litert_test(
    name = "spatial_transform_nd_test",
    srcs = [
        "spatial_transform_nd_test.cc",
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
        "noasan",
        "nomsan",
        "nosan",
        "notsan",
    ],
    target_compatible_with = _COMPATIBLE_OS,
    ungrte = True,
    use_sys_malloc = True,
    deps = [
        "//litert/vendors/qualcomm/core:op_code",
        "//litert/vendors/qualcomm/core/builders:spatial_transform_nd_op_builder",
        "//litert/vendors/qualcomm/core/utils:test_main",
        "//litert/vendors/qualcomm/core/wrappers:quantize_params_wrapper",
        "//litert/vendors/qualcomm/qnn_backend_test:qnn_model_test_instantiation",
        "@qairt//:qnn_lib_headers",
    ] + _QNN_DEPS,
)

litert_test(
    name = "fully_connected_test",
    srcs = [
        "fully_connected_test.cc",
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
        "noasan",
        "nomsan",
        "nosan",
        "notsan",
    ],
    target_compatible_with = _COMPATIBLE_OS,
    ungrte = True,
    use_sys_malloc = True,
    deps = [
        "//litert/vendors/qualcomm/core:op_code",
        "//litert/vendors/qualcomm/core/builders:fully_connected_op_builder",
        "//litert/vendors/qualcomm/core/utils:miscs",
        "//litert/vendors/qualcomm/core/utils:test_main",
        "//litert/vendors/qualcomm/core/wrappers:op_wrapper",
        "//litert/vendors/qualcomm/core/wrappers:quantize_params_wrapper",
        "//litert/vendors/qualcomm/qnn_backend_test:qnn_model_test_instantiation",
        "@qairt//:qnn_lib_headers",
    ] + _QNN_DEPS,
)

litert_test(
    name = "fully_connected_int2_test",
    srcs = [
        "fully_connected_int2_test.cc",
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
        "noasan",
        "nomsan",
        "nosan",
        "notsan",
    ],
    target_compatible_with = _COMPATIBLE_OS,
    ungrte = True,
    use_sys_malloc = True,
    deps = [
        "//litert/vendors/qualcomm/core/builders:fully_connected_op_builder",
        "//litert/vendors/qualcomm/core/utils:miscs",
        "//litert/vendors/qualcomm/core/utils:test_main",
        "//litert/vendors/qualcomm/core/wrappers:op_wrapper",
        "//litert/vendors/qualcomm/core/wrappers:quantize_params_wrapper",
        "//litert/vendors/qualcomm/qnn_backend_test:qnn_model_test_instantiation",
        "@qairt//:qnn_lib_headers",
    ] + _QNN_DEPS,
)

litert_test(
    name = "spatial_transform_test",
    srcs = [
        "spatial_transform_test.cc",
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
        "noasan",
        "nomsan",
        "nosan",
        "notsan",
    ],
    target_compatible_with = _COMPATIBLE_OS,
    ungrte = True,
    use_sys_malloc = True,
    deps = [
        "//litert/vendors/qualcomm/core/builders:spatial_transform_op_builder",
        "//litert/vendors/qualcomm/core/utils:test_main",
        "//litert/vendors/qualcomm/core/wrappers:quantize_params_wrapper",
        "//litert/vendors/qualcomm/qnn_backend_test:qnn_model_test_instantiation",
        "@qairt//:qnn_lib_headers",
    ] + _QNN_DEPS,
)

litert_test(
    name = "hadamard_transform_test",
    srcs = [
        "hadamard_transform_test.cc",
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
    tags = [
        "noasan",
        "nomsan",
        "nosan",
        "notsan",
    ],
    target_compatible_with = _COMPATIBLE_OS,
    ungrte = True,
    use_sys_malloc = True,
    deps = [
        "//litert/vendors/qualcomm/core:common",
        "//litert/vendors/qualcomm/core:tensor_pool",
        "//litert/vendors/qualcomm/core/builders:hadamard_transform_op_builder",
        "//litert/vendors/qualcomm/core/wrappers:op_wrapper",
        "//litert/vendors/qualcomm/core/wrappers:quantize_params_wrapper",
        "//litert/vendors/qualcomm/qnn_backend_test:qnn_model_test_instantiation",
        "@com_google_absl//absl/numeric:bits",
        "@qairt//:qnn_lib_headers",
    ] + _QNN_DEPS,
)

litert_test(
    name = "transpose_conv_test",
    srcs = [
        "transpose_conv_test.cc",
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
        "noasan",
        "nomsan",
        "nosan",
        "notsan",
    ],
    target_compatible_with = _COMPATIBLE_OS,
    ungrte = True,
    use_sys_malloc = True,
    deps = [
        "//litert/vendors/qualcomm/core:common",
        "//litert/vendors/qualcomm/core:tensor_pool",
        "//litert/vendors/qualcomm/core/builders:op_builder",
        "//litert/vendors/qualcomm/core/builders:transpose_conv_op_builder",
        "//litert/vendors/qualcomm/core/utils:miscs",
        "//litert/vendors/qualcomm/core/utils:test_main",
        "//litert/vendors/qualcomm/core/wrappers:op_wrapper",
        "//litert/vendors/qualcomm/core/wrappers:quantize_params_wrapper",
        "//litert/vendors/qualcomm/core/wrappers:tensor_wrapper",
        "//litert/vendors/qualcomm/qnn_backend_test:qnn_model_test_instantiation",
        "//litert/vendors/qualcomm/qnn_backend_test:test_utils",
        "@com_google_absl//absl/types:span",
        "@qairt//:qnn_lib_headers",
    ] + _QNN_DEPS,
)

litert_test(
    name = "detection_postprocess_test",
    srcs = [
        "detection_postprocess_test.cc",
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
        "noasan",
        "nomsan",
        "nosan",
        "notsan",
    ],
    target_compatible_with = _COMPATIBLE_OS,
    ungrte = True,
    use_sys_malloc = True,
    deps = [
        "//litert/c:litert_common",
        "//litert/vendors/qualcomm/core/builders:detection_postprocess_op_builder",
        "//litert/vendors/qualcomm/core/utils:test_main",
        "//litert/vendors/qualcomm/core/wrappers:op_wrapper",
        "//litert/vendors/qualcomm/core/wrappers:tensor_wrapper",
        "//litert/vendors/qualcomm/qnn_backend_test:qnn_model_test_instantiation",
        "@flatbuffers",
        "@qairt//:qnn_lib_headers",
    ] + _QNN_DEPS,
)

litert_test(
    name = "addn_test",
    srcs = [
        "addn_test.cc",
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
        "noasan",
        "nomsan",
        "nosan",
        "notsan",
    ],
    target_compatible_with = _COMPATIBLE_OS,
    ungrte = True,
    use_sys_malloc = True,
    deps = [
        "//litert/vendors/qualcomm/core:op_code",
        "//litert/vendors/qualcomm/core/builders:addn_op_builder",
        "//litert/vendors/qualcomm/core/utils:test_main",
        "//litert/vendors/qualcomm/qnn_backend_test:qnn_model_test_instantiation",
        "@qairt//:qnn_lib_headers",
    ] + _QNN_DEPS,
)

litert_test(
    name = "local_response_norm_test",
    srcs = [
        "local_response_norm_test.cc",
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
        "noasan",
        "nomsan",
        "nosan",
        "notsan",
    ],
    target_compatible_with = _COMPATIBLE_OS,
    ungrte = True,
    use_sys_malloc = True,
    deps = [
        "//litert/vendors/qualcomm/core/builders:local_response_norm_op_builder",
        "//litert/vendors/qualcomm/core/utils:test_main",
        "//litert/vendors/qualcomm/core/wrappers:op_wrapper",
        "//litert/vendors/qualcomm/qnn_backend_test:qnn_model_test_instantiation",
        "@qairt//:qnn_lib_headers",
    ] + _QNN_DEPS,
)

litert_test(
    name = "broadcast_to_test",
    srcs = [
        "broadcast_to_test.cc",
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
        "noasan",
        "nomsan",
        "nosan",
        "notsan",
    ],
    target_compatible_with = _COMPATIBLE_OS,
    ungrte = True,
    use_sys_malloc = True,
    deps = [
        "//litert/vendors/qualcomm/core:op_code",
        "//litert/vendors/qualcomm/core/builders:broadcast_to_op_builder",
        "//litert/vendors/qualcomm/core/builders:cast_op_builder",
        "//litert/vendors/qualcomm/core/utils:test_main",
        "//litert/vendors/qualcomm/core/wrappers:op_wrapper",
        "//litert/vendors/qualcomm/core/wrappers:tensor_wrapper",
        "//litert/vendors/qualcomm/qnn_backend_test:qnn_model_test_instantiation",
        "//litert/vendors/qualcomm/qnn_backend_test:test_utils",
        "@com_google_absl//absl/types:span",
        "@qairt//:qnn_lib_headers",
    ] + _QNN_DEPS,
)

litert_test(
    name = "cast_test",
    srcs = [
        "cast_test.cc",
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
        "noasan",
        "nomsan",
        "nosan",
        "notsan",
    ],
    target_compatible_with = _COMPATIBLE_OS,
    ungrte = True,
    use_sys_malloc = True,
    deps = [
        "//litert/vendors/qualcomm/core:common",
        "//litert/vendors/qualcomm/core:op_code",
        "//litert/vendors/qualcomm/core:tensor_pool",
        "//litert/vendors/qualcomm/core/builders:cast_op_builder",
        "//litert/vendors/qualcomm/core/utils:qnn_model",
        "//litert/vendors/qualcomm/core/utils:test_main",
        "//litert/vendors/qualcomm/core/wrappers:tensor_wrapper",
        "//litert/vendors/qualcomm/qnn_backend_test:qnn_model_test_instantiation",
        "//litert/vendors/qualcomm/qnn_backend_test:test_utils",
        "@qairt//:qnn_lib_headers",
    ] + _QNN_DEPS,
)
