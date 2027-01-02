load("@bazel_skylib//lib:selects.bzl", "selects")
load("@build_bazel_rules_apple//apple:ios.bzl", "ios_unit_test")
load("@build_bazel_rules_apple//apple:macos.bzl", "macos_unit_test")
load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("@rules_cc//cc:objc_library.bzl", "objc_library")
load("@rules_python//python:py_binary.bzl", "py_binary")
load("//litert/build_common:litert_build_defs.bzl", "if_oss")
load("//litert/build_common:special_rule.bzl", "gles_deps", "litert_gpu_accelerator_deps", "litert_metal_opts")
load("//ml_drift_delegate/delegate:webgpu_dawn_loader.bzl", "generate_webgpu_dawn_loader_inc")

package(
    # copybara:uncomment default_applicable_licenses = ["//third_party/odml:license"],
    default_visibility = [
        "//litert:litert_internal_users",
    ],
)

cc_library(
    name = "gpu_backend",
    hdrs = ["gpu_backend.h"],
    deps = [
        ":delegate_data",
        ":unowned_tensor_desc",
        "//litert/c:litert_tensor_buffer_types",
        "//ml_drift_delegate/delegate/serialization_weight_cache",
        "//ml_drift_delegate/delegate/shared_memory_manager",
        "//tflite/c:common",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common/task:buffer_desc",
        "@ml_drift//ml_drift/common/task:gpu_tensor",
        "@ml_drift//ml_drift/common/task:profiling_info",
        "@ml_drift//ml_drift/common/task:tensor_desc",
    ],
)

cc_library(
    name = "gpu_backend_opencl",
    srcs = ["gpu_backend_opencl.cc"],
    hdrs = ["gpu_backend_opencl.h"],
    deps = [
        ":delegate_data",
        ":delegate_utils",
        ":gpu_backend",
        ":unowned_tensor_desc",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@ml_drift//ml_drift/cl:buffer",
        "@ml_drift//ml_drift/cl:converter",
        "@ml_drift//ml_drift/cl:environment",
        "@ml_drift//ml_drift/cl:inference_context",
        "@ml_drift//ml_drift/cl:memory_manager",
        "@ml_drift//ml_drift/cl:opencl_wrapper",
        "@ml_drift//ml_drift/cl:tensor",
        "@ml_drift//ml_drift/cl:util",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common/task:buffer_desc",
        "@ml_drift//ml_drift/common/task:gpu_tensor",
        "@ml_drift//ml_drift/common/task:profiling_info",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        # copybara:uncomment "//third_party/odml/infra/ml_drift_delegate:ml_drift_cl_benchmark_util",
        "//ml_drift_delegate/delegate/serialization_weight_cache",
        "//ml_drift_delegate/delegate/shared_memory_manager",
        "//ml_drift_delegate/delegate/shared_memory_manager:graph_adapter",
        "//ml_drift_delegate/delegate/shared_memory_manager:shared_memory_manager_cl",
        "@opencl_headers",
        "//tflite/c:common",
    ],
)

cc_library(
    name = "gpu_backend_opencl_litert",
    srcs = [
        "gpu_backend_opencl_litert.cc",
        "gpu_backend_opencl_litert_extweights.cc",
    ],
    hdrs = ["gpu_backend_opencl_litert.h"],
    deps = [
        ":delegate_data",
        ":delegate_utils",
        ":gpu_backend",
        ":gpu_backend_opencl",
        "//litert/c:litert_common",
        "//litert/c:litert_event_type",
        "//litert/c:litert_gl_types",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/c/internal:litert_logging",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/cc:litert_macros",
        "//litert/runtime:tensor_buffer_header",
        "//ml_drift_delegate/delegate/cache:simple_cache",
        "//ml_drift_delegate/delegate/serialization_weight_cache",
        "//ml_drift_delegate/delegate/serialization_weight_cache:mmap_handle",
        "//ml_drift_delegate/delegate/shared_memory_manager",
        "//ml_drift_delegate/delegate/shared_memory_manager:gf32_graph_adapter",
        "//ml_drift_delegate/delegate/shared_memory_manager:graph_adapter",
        "//ml_drift_delegate/delegate/shared_memory_manager:shared_memory_manager_cl_litert",
        "//tflite:framework",
        "//tflite/c:common",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/log:die_if_null",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@ml_drift//ml_drift/cl:cl_event",
        "@ml_drift//ml_drift/cl:environment",
        "@ml_drift//ml_drift/cl:memory_manager",
        "@ml_drift//ml_drift/cl:opencl_wrapper",
        "@ml_drift//ml_drift/cl:serialization_cc_fbs",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_cc_fbs",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:serialization_base_cc_fbs",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@opencl_headers",
    ] + select({
        "@org_tensorflow//tensorflow:android": ["@ml_drift//ml_drift/cl:gl_interop"],
        "//litert/build_common:linux_opengl_enabled": ["@ml_drift//ml_drift/cl:gl_interop"],
        "//conditions:default": [],
    }) + gles_deps(),
)

cc_test(
    name = "gpu_backend_opencl_litert_test",
    srcs = ["gpu_backend_opencl_litert_test.cc"],
    tags = [
        # `gpu_backend_opencl_litert` transitively links `libEGL.so.1` and
        # `libGLESv2.so.2` via `//third_party/ml_drift/pelong:portable`, which
        # are unavailable on CPU-only Forge executors.
        "requires-accel-or-fail-optout",
        "requires-gpu-sm90",  # OpenCL/MIG-compatible
    ],
    deps = [
        ":gpu_backend_opencl_litert",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:precision",
    ],
)

cc_library(
    name = "shared_webgpu_env",
    srcs = ["shared_webgpu_env.cc"],
    hdrs = ["shared_webgpu_env.h"],
    deps = [
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/synchronization",
        "@ml_drift//ml_drift/webgpu:execution_environment",
    ],
)

cc_library(
    name = "webgpu_util",
    hdrs = ["webgpu_util.h"],
    visibility = ["//ml_drift_delegate:__subpackages__"],
    deps = [
        "@ml_drift//ml_drift/webgpu:webgpu_headers",
    ],
)

cc_library(
    name = "webgpu_oom_check",
    srcs = ["webgpu_oom_check.cc"],
    hdrs = ["webgpu_oom_check.h"],
    visibility = ["//ml_drift_delegate:__subpackages__"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@ml_drift//ml_drift/webgpu:instance",
        "@ml_drift//ml_drift/webgpu:webgpu_headers",
    ],
)

cc_library(
    name = "gpu_backend_webgpu",
    srcs = ["gpu_backend_webgpu.cc"],
    hdrs = ["gpu_backend_webgpu.h"],
    deps = [
        ":delegate_data",
        ":delegate_utils",
        ":gpu_backend",
        ":shared_webgpu_env",
        ":unowned_tensor_desc",
        ":webgpu_oom_check",
        ":webgpu_util",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:util",
        "@ml_drift//ml_drift/common/task:buffer_desc",
        "@ml_drift//ml_drift/common/task:gpu_tensor",
        "@ml_drift//ml_drift/common/task:profiling_info",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/webgpu:buffer",
        "@ml_drift//ml_drift/webgpu:converter",
        "@ml_drift//ml_drift/webgpu:execution_environment",
        "@ml_drift//ml_drift/webgpu:inference_context",
        "@ml_drift//ml_drift/webgpu:memory_manager",
        "@ml_drift//ml_drift/webgpu:spatial_tensor",
        "@ml_drift//ml_drift/webgpu:webgpu_api_util",
        "@ml_drift//ml_drift/webgpu:webgpu_headers",
        "@ml_drift//ml_drift/webgpu:webgpu_weights_manager",
        # copybara:uncomment "//third_party/odml/infra/ml_drift_delegate:ml_drift_webgpu_benchmark_util",
        "//litert/c:litert_common",
        "//ml_drift_delegate/delegate/serialization_weight_cache",
        "//ml_drift_delegate/delegate/shared_memory_manager",
        "//ml_drift_delegate/delegate/shared_memory_manager:graph_adapter",
        "//ml_drift_delegate/delegate/shared_memory_manager:shared_memory_manager_webgpu",
        "//ml_drift_delegate/delegate/shared_memory_manager:shared_memory_manager_webgpu_common",
        "//weight_loader:external_weight_loader",
        "//tflite/c:common",
    ] + select({
        "//tools/cc_target_os:emscripten": [],
        "//conditions:default": [
            "@dawn//:dawn_headers",
        ],
    }),
)

cc_test(
    name = "gpu_backend_webgpu_oom_test",
    srcs = ["gpu_backend_webgpu_oom_test.cc"],
    deps = [
        ":gpu_backend",
        ":gpu_backend_webgpu",
        ":webgpu_oom_check",
        "//ml_drift_delegate/delegate/shared_memory_manager:shared_memory_manager_webgpu_common",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common/task:profiling_info",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/webgpu:execution_environment",
        "@ml_drift//ml_drift/webgpu:spatial_tensor",
        "@ml_drift//ml_drift/webgpu:webgpu_headers",
    ],
)

cc_test(
    name = "gpu_backend_webgpu_test",
    srcs = ["gpu_backend_webgpu_test.cc"],
    tags = ["requires-gpu-sm90-full"],  # Vulkan/WebGPU: no driver on MIG
    deps = [
        ":gpu_backend",
        ":gpu_backend_webgpu",
        ":shared_webgpu_env",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/types:span",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:model_hints",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/webgpu:execution_environment",
        "@ml_drift//ml_drift/webgpu:spatial_tensor",
        # copybara:uncomment "//third_party/vulkan_loader",
    ],
)

cc_library(
    name = "gpu_backend_webgpu_litert",
    srcs = [
        "gpu_backend_webgpu_litert.cc",
        "gpu_backend_webgpu_litert_extweights.cc",
    ],
    hdrs = ["gpu_backend_webgpu_litert.h"],
    deps = [
        ":delegate_data",
        ":delegate_utils",
        ":gpu_backend",
        ":gpu_backend_webgpu",
        "//litert/c:litert_common",
        "//litert/c:litert_event_type",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/c/internal:litert_logging",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/cc:litert_macros",
        "//litert/runtime:tensor_buffer_header",
        "//ml_drift_delegate/delegate/serialization_weight_cache",
        "//ml_drift_delegate/delegate/shared_memory_manager",
        "//ml_drift_delegate/delegate/shared_memory_manager:graph_adapter",
        "//ml_drift_delegate/delegate/shared_memory_manager:shared_memory_manager_webgpu_litert",
        "//tflite:framework",
        "//tflite/c:common",
        "@com_google_absl//absl/log:die_if_null",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/webgpu:buffer",
        "@ml_drift//ml_drift/webgpu:execution_environment",
        "@ml_drift//ml_drift/webgpu:memory_manager",
        "@ml_drift//ml_drift/webgpu:spatial_tensor",
        "@ml_drift//ml_drift/webgpu:webgpu_api_util",
    ],
)

cc_library(
    name = "gpu_backend_opengl",
    srcs = ["gpu_backend_opengl.cc"],
    hdrs = ["gpu_backend_opengl.h"],
    deps = [
        ":delegate_data",
        ":gpu_backend",
        ":unowned_tensor_desc",
        "//litert/c:litert_common",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/cc:litert_macros",
        "//ml_drift_delegate/delegate/serialization_weight_cache",
        "//ml_drift_delegate/delegate/shared_memory_manager:graph_adapter",
        "//tflite/c:common",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log:die_if_null",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common/task:buffer_desc",
        "@ml_drift//ml_drift/common/task:gpu_tensor",
        "@ml_drift//ml_drift/common/task:profiling_info",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/gl:converter",
        "@ml_drift//ml_drift/gl:egl_environment",
        "@ml_drift//ml_drift/gl:gl_buffer",
        "@ml_drift//ml_drift/gl:gl_inference_context",
        "@ml_drift//ml_drift/gl:gl_spatial_tensor",
        "@ml_drift//ml_drift/gl:gl_sync",
    ],
)

objc_library(
    name = "gpu_backend_metal",
    srcs = ["gpu_backend_metal.mm"],
    hdrs = ["gpu_backend_metal.h"],
    deps = [
        ":delegate_data",
        ":delegate_options",
        ":delegate_utils",
        ":gpu_backend",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        # Dependency placeholder: apple_frameworks Metal,
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:util",
        "@ml_drift//ml_drift/common/task:buffer_desc",
        "@ml_drift//ml_drift/common/task:gpu_tensor",
        "@ml_drift//ml_drift/common/task:profiling_info",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/metal:buffer",
        "@ml_drift//ml_drift/metal:converter",
        "@ml_drift//ml_drift/metal:gpu_object",
        "@ml_drift//ml_drift/metal:inference_context",
        "@ml_drift//ml_drift/metal:memory_manager",
        "@ml_drift//ml_drift/metal:metal_device",
        "@ml_drift//ml_drift/metal:metal_spatial_tensor",
        "@ml_drift//ml_drift/metal:metal_weights_manager",
        # copybara:uncomment "//third_party/odml/infra/ml_drift_delegate:ml_drift_metal_benchmark_util",
        "//ml_drift_delegate/delegate/serialization_weight_cache",
        "//ml_drift_delegate/delegate/shared_memory_manager",
        "//ml_drift_delegate/delegate/shared_memory_manager:graph_adapter",
        "//ml_drift_delegate/delegate/shared_memory_manager:shared_memory_manager_metal",
        "//tflite/c:common",
    ],
)

objc_library(
    name = "gpu_backend_metal_litert",
    srcs = ["gpu_backend_metal_litert.mm"],
    hdrs = ["gpu_backend_metal_litert.h"],
    # Required to prevent build errors when this target is reachable from the
    # deps of a Swift target.
    # copybara:uncomment(//tools/build_defs/swift:no_module is google-only) aspect_hints = ["//tools/build_defs/swift:no_module"],
    deps = [
        ":custom_event_metal",
        ":delegate_options",
        ":delegate_utils",
        ":gpu_backend",
        ":gpu_backend_metal",
        "@com_google_absl//absl/log:die_if_null",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        # Dependency placeholder: apple_frameworks Metal,
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/metal:metal_device",
        "@ml_drift//ml_drift/metal:metal_spatial_tensor",
        "//litert/c:litert_common",
        "//litert/c:litert_event_type",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/c/internal:litert_logging",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/cc:litert_macros",
        "//ml_drift_delegate/delegate/shared_memory_manager:graph_adapter",
        "//ml_drift_delegate/delegate/shared_memory_manager:shared_memory_manager_metal",
        "//tflite:framework",
    ],
)

# copybara:uncomment_begin(the ML Drift Vulkan backend needs syrtis, which is not open source)
# cc_library(
#     name = "shared_vulkan_env",
#     srcs = ["shared_vulkan_env.cc"],
#     hdrs = ["shared_vulkan_env.h"],
#     deps = [
#         "@com_google_absl//absl/base:core_headers",
#         "@com_google_absl//absl/functional:function_ref",
#         "@com_google_absl//absl/log:absl_log",
#         "@com_google_absl//absl/status",
#         "@com_google_absl//absl/status:status_macros",
#         "@com_google_absl//absl/status:statusor",
#         "@com_google_absl//absl/synchronization",
#         "@ml_drift//ml_drift/syrtis:command_buffer",
#         "@ml_drift//ml_drift/syrtis:environment",
#         "@ml_drift//ml_drift/syrtis:queue",
#         "@ml_drift//ml_drift/syrtis:vulkan_device",
#         "@ml_drift//ml_drift/syrtis:vulkan_wrapper",
#     ],
# )
#
# cc_test(
#     name = "shared_vulkan_env_test",
#     srcs = ["shared_vulkan_env_test.cc"],
#     tags = ["requires-gpu-sm90-full"],  # Vulkan/WebGPU: no driver on MIG
#     deps = [
#         ":shared_vulkan_env",
#         "@com_google_googletest//:gtest_main_no_heapcheck",
#         "@com_google_absl//absl/cleanup",
#         "@com_google_absl//absl/status",
#         "@com_google_absl//absl/status:status_matchers",
#         "@com_google_absl//absl/synchronization",
#         "@ml_drift//ml_drift/common:gpu_info",
#         "@ml_drift//ml_drift/syrtis:environment",
#         "@ml_drift//ml_drift/syrtis:vulkan_wrapper",
#         "@arm_vulkan_ml_dep_vulkan_headers//:vulkan_headers",
#         # copybara:uncomment "//third_party/vulkan_loader",
#     ],
# )
#
# cc_library(
#     name = "gpu_backend_vulkan",
#     srcs = ["gpu_backend_vulkan.cc"],
#     hdrs = ["gpu_backend_vulkan.h"],
#     deps = [
#         ":delegate_data",
#         ":delegate_utils",
#         ":gpu_backend",
#         ":shared_vulkan_env",
#         ":unowned_tensor_desc",
#         "@com_google_absl//absl/container:flat_hash_map",
#         "@com_google_absl//absl/log:absl_log",
#         "@com_google_absl//absl/log:die_if_null",
#         "@com_google_absl//absl/status",
#         "@com_google_absl//absl/status:status_macros",
#         "@com_google_absl//absl/status:statusor",
#         "@com_google_absl//absl/strings",
#         "@com_google_absl//absl/strings:string_view",
#         "@com_google_absl//absl/synchronization",
#         "@com_google_absl//absl/types:span",
#         "@ml_drift//ml_drift/common:data_type",
#         "@ml_drift//ml_drift/common:gpu_info",
#         "@ml_drift//ml_drift/common:gpu_model",
#         "@ml_drift//ml_drift/common:gpu_model_builder",
#         "@ml_drift//ml_drift/common:model",
#         "@ml_drift//ml_drift/common/task:buffer_desc",
#         "@ml_drift//ml_drift/common/task:gpu_tensor",
#         "@ml_drift//ml_drift/common/task:profiling_info",
#         "@ml_drift//ml_drift/common/task:tensor_desc",
#         "@ml_drift//ml_drift/common/task:tuning_type",
#         "@ml_drift//ml_drift/syrtis:buffer",
#         "@ml_drift//ml_drift/syrtis:command_buffer",
#         "@ml_drift//ml_drift/syrtis:converter",
#         "@ml_drift//ml_drift/syrtis:environment",
#         "@ml_drift//ml_drift/syrtis:vulkan_inference_context",
#         "@ml_drift//ml_drift/syrtis:vulkan_spatial_tensor",
#         "//litert/c:litert_common",
#         "//litert/c:litert_custom_tensor_buffer",
#         "//litert/c:litert_event_type",
#         "//litert/c:litert_tensor_buffer_types",
#         "//litert/c/internal:litert_runtime_context_header",
#         "//litert/cc:litert_macros",
#         "//ml_drift_delegate/delegate/serialization_weight_cache",
#         "//ml_drift_delegate/delegate/shared_memory_manager",
#         "//ml_drift_delegate/delegate/shared_memory_manager:graph_adapter",
#         "//ml_drift_delegate/delegate/shared_memory_manager:shared_memory_manager_vulkan",
#         "//tflite/c:common",
#     ],
# )
#
# cc_test(
#     name = "gpu_backend_vulkan_test",
#     srcs = ["gpu_backend_vulkan_test.cc"],
#     tags = ["requires-gpu-sm90-full"],  # Vulkan/WebGPU: no driver on MIG
#     deps = [
#         ":gpu_backend",
#         ":gpu_backend_vulkan",
#         ":shared_vulkan_env",
#         "@com_google_googletest//:gtest_main_no_heapcheck",
#         "@com_google_absl//absl/log:absl_check",
#         "@com_google_absl//absl/status",
#         "@com_google_absl//absl/status:status_matchers",
#         "@ml_drift//ml_drift/common:data_type",
#         "@ml_drift//ml_drift/common:gpu_model",
#         "@ml_drift//ml_drift/common:gpu_model_builder",
#         "@ml_drift//ml_drift/common:model",
#         "@ml_drift//ml_drift/common:model_hints",
#         "@ml_drift//ml_drift/common:precision",
#         "@ml_drift//ml_drift/common:shape",
#         "@ml_drift//ml_drift/common:tensor",
#         "@ml_drift//ml_drift/common/task:tensor_desc",
#         "@ml_drift//ml_drift/syrtis:vulkan_spatial_tensor",
#         "@ml_drift//ml_drift/syrtis/testing:vulkan_test",
#         "//litert/c/internal:litert_runtime_context_header",
#         # copybara:uncomment "//third_party/vulkan_loader",
#     ],
# )
# copybara:uncomment_end

cc_library(
    name = "ml_drift_custom_op_registry",
    hdrs = ["ml_drift_custom_op_registry.h"],
    visibility = ["//visibility:public"],
    deps = [
        "@com_google_absl//absl/container:node_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@ml_drift//ml_drift/common:op_attrs",
        "@ml_drift//ml_drift/common:op_base",
    ],
)

cc_test(
    name = "ml_drift_custom_op_registry_test",
    srcs = ["ml_drift_custom_op_registry_test.cc"],
    deps = [
        ":ml_drift_custom_op_registry",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_environment_options",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/common:op_api",
        "@ml_drift//ml_drift/common:tensor_handle",
    ],
)

cc_library(
    name = "ml_drift_custom_op_registry_bridge",
    srcs = ["ml_drift_custom_op_registry_bridge.cc"],
    hdrs = ["ml_drift_custom_op_registry_bridge.h"],
    deps = [
        ":ml_drift_custom_op_registry",
        "//ml_drift_delegate/tflite:custom_ir_operation_parser",
        "//ml_drift_delegate/tflite:ir_model_builder_helper",
        "//tflite/c:common",
        "//tflite/kernels:kernel_util",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:op_attrs",
        "@ml_drift//ml_drift/common:op_base",
        "@ml_drift//ml_drift/common:tensor_handle",
    ],
)

cc_test(
    name = "ml_drift_custom_op_registry_bridge_test",
    srcs = ["ml_drift_custom_op_registry_bridge_test.cc"],
    deps = [
        ":ml_drift_custom_op_registry",
        ":ml_drift_custom_op_registry_bridge",
        "//ml_drift_delegate/tflite:custom_ir_operation_parser",
        "//ml_drift_delegate/tflite:ir_model_builder_helper",
        "//tflite/c:common",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:op_api",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor_handle",
    ],
)

cc_test(
    name = "ml_drift_custom_op_registry_gpu_test",
    srcs = ["ml_drift_custom_op_registry_gpu_test.cc"],
    env = {
        "LITERT_DISABLE_OPENCL": "1",
    },
    tags = [
        "requires-gpu-sm90-full",  # Vulkan/WebGPU: no driver on MIG
    ],
    deps = [
        ":ml_drift_custom_op_registry",
        "//litert/cc:litert_buffer_ref",
        "//litert/cc:litert_common",
        "//litert/cc:litert_compiled_model",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_environment_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_options",
        "//litert/cc/options:litert_gpu_options",
        "//tflite:version",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:op_api",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor_handle",
    ] + litert_gpu_accelerator_deps(),
)

# The same test on the Vulkan delegate.
cc_test(
    name = "ml_drift_custom_op_registry_vulkan_test",
    srcs = ["ml_drift_custom_op_registry_gpu_test.cc"],
    tags = [
        "no_oss",
        "requires-gpu-sm90-full",  # Vulkan/WebGPU: no driver on MIG
    ],
    deps = [
        ":ml_drift_custom_op_registry",
        "//litert/cc:litert_buffer_ref",
        "//litert/cc:litert_common",
        "//litert/cc:litert_compiled_model",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_environment_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_options",
        "//litert/cc/options:litert_gpu_options",
        "//litert/runtime/accelerators/gpu:ml_drift_vulkan_accelerator",  # buildcleaner: keep
        "//tflite:version",
        "//tflite/schema:schema_fbs",
        "//third_party/vulkan_loader",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
        "@ml_drift//ml_drift/common:op_api",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor_handle",
    ],
)

cc_library(
    name = "delegate_options",
    hdrs = ["delegate_options.h"],
    deps = [
        ":precision",
    ] + select({
        "//tools/cc_target_os:emscripten": [
            "@ml_drift//ml_drift/webgpu:webgpu_headers",
        ],
        "//conditions:default": [],
    }),
)

cc_library(
    name = "delegate_data",
    hdrs = ["delegate_data.h"],
    deps = [
        ":delegate_options",
        ":incrementable_blocking_counter",
        "//ml_drift_delegate/delegate/serialization_weight_cache",
        "//ml_drift_delegate/delegate/shared_memory_manager",
        "//ml_drift_delegate/tflite:shared_const_tensor_map",
        "@ml_drift//ml_drift/common:executor",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common/task:gpu_tensor",
    ],
)

cc_library(
    name = "shared_tensor_maps",
    hdrs = ["shared_tensor_maps.h"],
    visibility = ["//visibility:public"],
    deps = ["//ml_drift_delegate/delegate/shared_memory_manager"],
)

cc_library(
    name = "incrementable_blocking_counter",
    srcs = ["incrementable_blocking_counter.cc"],
    hdrs = ["incrementable_blocking_counter.h"],
    deps = [
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/synchronization",
    ],
)

cc_test(
    name = "incrementable_blocking_counter_test",
    srcs = ["incrementable_blocking_counter_test.cc"],
    deps = [
        ":incrementable_blocking_counter",
        ":task_executor",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "delegate_kernel",
    srcs = ["delegate_kernel.cc"],
    hdrs = ["delegate_kernel.h"],
    deps = [
        ":delegate_data",
        ":delegate_options",
        ":delegate_utils",
        ":gpu_backend",
        ":incrementable_blocking_counter",
        ":ml_drift_custom_op_registry_bridge",
        ":precision",
        ":quantization_util",
        ":tflite_profile",
        ":unowned_tensor_desc",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        # copybara:uncomment "@mediapipe//mediapipe/framework/profiler:perfetto_profiling",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:gpu_model_util",
        "@ml_drift//ml_drift/common:ir_model",
        "@ml_drift//ml_drift/common:ir_model_util",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:model_hints",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common/task:gpu_tensor",
        "@ml_drift//ml_drift/common/task:profiling_info",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "//litert/c:litert_common",
        "//litert/c/internal:litert_runtime_context_header",
        "//ml_drift_delegate/delegate/composite:custom_parsers",
        "//ml_drift_delegate/delegate/composite:custom_transformations",
        "//ml_drift_delegate/delegate/composite:gated_delta_update_parser",
        "//ml_drift_delegate/delegate/composite:litert_op_selector",
        "//ml_drift_delegate/delegate/composite/ir:custom_parsers",
        "//ml_drift_delegate/delegate/composite/ir:litert_op_selector",
        "//ml_drift_delegate/delegate/serialization_program_cache",
        "//ml_drift_delegate/delegate/serialization_weight_cache",
        "//ml_drift_delegate/delegate/serialization_weight_cache:mmap_handle",
        "//ml_drift_delegate/delegate/shared_memory_manager",
        "//ml_drift_delegate/delegate/shared_memory_manager:gf32_graph_adapter",
        "//ml_drift_delegate/delegate/shared_memory_manager:graph_adapter",
        "//ml_drift_delegate/delegate/shared_memory_manager:ir_graph_adapter",
        "//ml_drift_delegate/tflite:ir_model_builder",
        "//ml_drift_delegate/tflite:ir_model_builder_helper",
        "//ml_drift_delegate/tflite:model_builder",
        "//ml_drift_delegate/tflite:object_reader",
        "//ml_drift_delegate/tflite:shared_const_tensor_map",
        "//weight_loader:external_weight_loader",
        "//tflite/c:c_api_types",
        "//tflite/core:framework",
        "//tflite/core/c:private_common",
        "//tflite/delegates:serialization",
        "//tflite/kernels:kernel_util",
        "//tflite/profiling:memory_latency_logger",
    ],
)

cc_library(
    name = "tflite_profile",
    srcs = ["tflite_profile.cc"],
    hdrs = ["tflite_profile.h"],
    visibility = [
        "//ml_drift_delegate:__subpackages__",
        "//third_party/odml/infra/ml_drift_delegate:__subpackages__",
    ],
    deps = [
        "//tflite:framework_stable",
        "//tflite/c:common",
        "//tflite/core:framework",
        "//tflite/core/api",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common/task:profiling_info",
    ],
)

cc_test(
    name = "tflite_profile_test",
    srcs = ["tflite_profile_test.cc"],
    deps = [
        ":tflite_profile",
        "//tflite/c:common",
        "//tflite/core/api",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:types",
        "@ml_drift//ml_drift/common/task:profiling_info",
    ],
)

cc_library(
    name = "delegate_kernel_litert",
    srcs = ["delegate_kernel_litert.cc"],
    hdrs = ["delegate_kernel_litert.h"],
    copts = litert_metal_opts(),
    deps = [
        ":delegate_kernel",
        ":delegate_options",
        ":gpu_backend",
        "//litert/c:litert_common",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/c/internal:litert_logging",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/c/options:litert_gpu_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//ml_drift_delegate/tflite:model_builder_helper",
        "//tflite/c:c_api_types",
        "//tflite/core/c:private_common",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common/task:buffer_desc",
        "@ml_drift//ml_drift/common/task:gpu_object_desc",
        "@ml_drift//ml_drift/common/task:tensor_desc",
    ],
)

cc_library(
    name = "delegate_types",
    hdrs = ["delegate_types.h"],
    deps = ["//tflite/core/c:private_common"],
)

cc_library(
    name = "precision",
    hdrs = ["precision.h"],
)

cc_library(
    name = "quantization_util",
    srcs = ["quantization_util.cc"],
    hdrs = ["quantization_util.h"],
    deps = [
        "//tflite/core/c:private_common",
        "//tflite/kernels/internal:optimized_base",
        "//tflite/kernels/internal:tensor",
        "//tflite/kernels/internal:types",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
    ],
)

cc_library(
    name = "unowned_tensor_desc",
    hdrs = ["unowned_tensor_desc.h"],
    visibility = ["//ml_drift_delegate:__subpackages__"],
    deps = [
        "@com_google_absl//absl/types:span",
        "@ml_drift//ml_drift/common/task:tensor_desc",
    ],
)

cc_library(
    name = "delegate_utils",
    srcs = ["delegate_utils.cc"],
    hdrs = ["delegate_utils.h"],
    deps = [
        ":delegate_data",
        ":delegate_options",
        ":ml_drift_custom_op_registry_bridge",
        ":precision",
        ":shared_tensor_maps",
        "//litert/c/internal:litert_runtime_context_header",
        "//ml_drift_delegate/delegate/composite/ir:custom_parsers",
        "//ml_drift_delegate/delegate/shared_memory_manager",
        "//ml_drift_delegate/tflite:ir_model_builder_helper",
        "//ml_drift_delegate/tflite/support",
        "//tflite/core/c:private_common",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:precision",
    ],
)

cc_test(
    name = "delegate_kernel_test",
    srcs = ["delegate_kernel_test.cc"],
    # SerializationWeightCache mmap is incompatible with MSAN.
    tags = ["nomsan"],
    deps = [
        ":delegate_data",
        ":delegate_kernel",
        ":delegate_options",
        ":delegate_utils",
        ":gpu_backend",
        ":precision",
        ":tflite_profile",
        ":unowned_tensor_desc",
        "//litert/c:litert_common",
        "//ml_drift_delegate/delegate/serialization_weight_cache",
        "//ml_drift_delegate/delegate/shared_memory_manager",
        "//ml_drift_delegate/delegate/shared_memory_manager:graph_adapter",
        "//tflite:framework",
        "//tflite:version",
        "//tflite/c:c_api_types",
        "//tflite/core:framework",
        "//tflite/core/api",
        "//tflite/core/c:private_common",
        "//tflite/delegates:serialization",
        "//tflite/kernels:builtin_ops",
        "//tflite/schema:schema_fbs",
        "//weight_loader:external_weight_loader",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers//:runtime_cc",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:gpu_model_cc_fbs",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common:types",
        "@ml_drift//ml_drift/common/task:buffer_desc",
        "@ml_drift//ml_drift/common/task:gpu_tensor",
        "@ml_drift//ml_drift/common/task:profiling_info",
        "@ml_drift//ml_drift/common/task:tensor_desc",
    ],
)

cc_test(
    name = "delegate_utils_test",
    srcs = ["delegate_utils_test.cc"],
    deps = [
        ":delegate_options",
        ":delegate_utils",
        ":precision",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:precision",
    ],
)

# MLD Delegate for LiteRt CompiledModel APIs.
cc_library(
    name = "delegate_opencl",
    srcs = ["delegate_opencl.cc"],
    hdrs = ["delegate_opencl.h"],
    visibility = ["//litert:__subpackages__"],
    deps = [
        ":delegate_data",
        ":delegate_kernel_litert",
        ":delegate_options",
        ":delegate_types",
        ":delegate_utils",
        ":gpu_backend_opencl_litert",
        ":precision",
        ":tflite_profile",
        "//litert/c:litert_any",
        "//litert/c:litert_common",
        "//litert/c:litert_environment_options_header",
        "//litert/c:litert_gl_types",
        "//litert/c/internal:litert_logging",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/cc:litert_any",
        "//litert/cc:litert_macros",
        "//ml_drift_delegate/delegate/cache:simple_cache",
        "//ml_drift_delegate/delegate/composite:custom_parsers",
        "//ml_drift_delegate/delegate/composite/ir:custom_parsers",
        "//ml_drift_delegate/delegate/serialization_weight_cache:file_util",
        "//ml_drift_delegate/tflite:ir_model_builder_helper",
        "//ml_drift_delegate/tflite:model_builder",
        "//ml_drift_delegate/tflite/support",
        "//tflite:builtin_ops",
        "//tflite/c:c_api_types",
        "//tflite/c:common",
        "//tflite/profiling:time",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@ml_drift//ml_drift/cl:cl_command_queue",
        "@ml_drift//ml_drift/cl:cl_context",
        "@ml_drift//ml_drift/cl:cl_device",
        "@ml_drift//ml_drift/cl:environment",
        "@ml_drift//ml_drift/cl:opencl_wrapper",
        "@ml_drift//ml_drift/cl:util_types",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:precision",
    ] + select({
        "@org_tensorflow//tensorflow:android": [
            "@ml_drift//ml_drift/cl:gl_interop",
            "@ml_drift//ml_drift/gl:egl_environment",
        ],
        "//litert/build_common:linux_opengl_enabled": [
            "@ml_drift//ml_drift/cl:gl_interop",
            "@ml_drift//ml_drift/gl:egl_environment",
        ],
        "//conditions:default": [],
    }),
)

cc_library(
    name = "gpu_environment_util",
    srcs = ["gpu_environment_util.cc"],
    hdrs = ["gpu_environment_util.h"],
    deps = [
        # copybara:uncomment ":shared_vulkan_env",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@ml_drift//ml_drift/cl:cl_device",
        "@ml_drift//ml_drift/cl:opencl_wrapper",
        "@ml_drift//ml_drift/common:gpu_info",
        # copybara:uncomment "@ml_drift//ml_drift/syrtis:environment",
        "@ml_drift//ml_drift/webgpu:environment",
        "@ml_drift//ml_drift/webgpu:webgpu_headers",
        "//litert/c:litert_common",
        "//litert/c:litert_environment_options_header",
        "//litert/cc:litert_any",
        "//litert/cc:litert_environment",
        "//litert/core:environment",
        "//litert/runtime:gpu_environment",
        "@opencl_headers",
    ] + select({
        "@platforms//os:ios": [":gpu_environment_util_metal"],
        "@platforms//os:macos": [":gpu_environment_util_metal"],
        "//conditions:default": [],
    }),
)

objc_library(
    name = "gpu_environment_util_metal",
    srcs = ["gpu_environment_util_metal.mm"],
    hdrs = ["gpu_environment_util.h"],
    deps = [
        "@com_google_absl//absl/status",
        # Dependency placeholder: apple_frameworks Metal,
        "@ml_drift//ml_drift/metal:environment",
        "//litert/c:litert_common",
        "//litert/c:litert_environment_options_header",
        "//litert/cc:litert_any",
        "//litert/core:environment",
        "//litert/runtime:gpu_environment",
    ],
)

py_binary(
    name = "webgpu_dawn_loader_gen",
    srcs = ["webgpu_dawn_loader_gen.py"],
    tags = ["notap"],
    # copybara:uncomment type_checking = True,
)

generate_webgpu_dawn_loader_inc(
    name = "webgpu_dawn_procs_inc",
    out = "webgpu_dawn_procs.inc",
    dawn_headers = "@dawn//:dawn_headers",
)

selects.config_setting_group(
    name = "webgpu_dawn_dynamic_loader_oss_disabled",
    match_any = [
        "@ml_drift//ml_drift/webgpu:ml_drift_use_dawn_proc",
        "//litert:emscripten",
        "//litert:litert_webgpu_dawn_dynamic_loader_disabled",
    ],
)

cc_library(
    name = "webgpu_dawn_loader",
    srcs = ["webgpu_dawn_loader.cc"],
    hdrs = ["webgpu_dawn_loader.h"],
    linkopts = select({
        "//litert:emscripten": [],
        "//litert:windows": [],
        "//conditions:default": ["-ldl"],
    }),
    linkstatic = 1,
    local_defines = if_oss(
        select({
            ":webgpu_dawn_dynamic_loader_oss_disabled": [],
            "//conditions:default": ["LITERT_WEBGPU_DAWN_DYNAMIC_LOADER"],
        }),
        select({
            "//litert:litert_webgpu_dawn_dynamic_loader": [
                "LITERT_WEBGPU_DAWN_DYNAMIC_LOADER",
            ],
            "//conditions:default": [],
        }),
    ),
    textual_hdrs = if_oss(
        select({
            ":webgpu_dawn_dynamic_loader_oss_disabled": [],
            "//conditions:default": [":webgpu_dawn_procs_inc"],
        }),
        select({
            "//litert:litert_webgpu_dawn_dynamic_loader": [
                ":webgpu_dawn_procs_inc",
            ],
            "//conditions:default": [],
        }),
    ),
    visibility = ["//visibility:public"],
    deps = [
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/debugging:leak_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
    ] + if_oss(
        select({
            ":webgpu_dawn_dynamic_loader_oss_disabled": [],
            "//conditions:default": [
                "@dawn//:dawn_headers",
                "@dawn//:libdawn_proc",
            ],
        }),
        select({
            "//litert:litert_webgpu_dawn_dynamic_loader": [
                "@dawn//:dawn_headers",
                "@dawn//:libdawn_proc",
            ],
            "//conditions:default": [],
        }),
    ),
    alwayslink = 1,
)

cc_binary(
    name = "libfake_webgpu_dawn.so",
    testonly = 1,
    srcs = ["fake_webgpu_dawn.cc"],
    linkshared = 1,
    tags = [
        "noandroid",
        "noios",
        "nomacos",
        "notap",
        "nowindows",
    ],
    visibility = ["//visibility:public"],
    deps = [
        "@com_google_absl//absl/base:core_headers",
        "@dawn//:dawn_headers",
    ],
)

cc_binary(
    name = "libincomplete_webgpu_dawn.so",
    testonly = 1,
    linkshared = 1,
    tags = [
        "noandroid",
        "noios",
        "nomacos",
        "notap",
        "nowindows",
    ],
)

cc_test(
    name = "webgpu_dawn_loader_test",
    srcs = [
        "webgpu_dawn_loader.cc",
        "webgpu_dawn_loader.h",
        "webgpu_dawn_loader_test.cc",
        ":webgpu_dawn_procs_inc",
    ],
    data = [
        ":libfake_webgpu_dawn.so",
        ":libincomplete_webgpu_dawn.so",
    ],
    linkopts = select({
        "//litert:emscripten": [],
        "//litert:windows": [],
        "//conditions:default": ["-ldl"],
    }),
    linkstatic = 1,
    local_defines = ["LITERT_WEBGPU_DAWN_DYNAMIC_LOADER"],
    tags = [
        "noandroid",
        "noios",
        "nomacos",
        "nowindows",
    ],
    deps = [
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/debugging:leak_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_googletest//:gtest_main",
        "@dawn//:dawn_headers",
        "@dawn//:libdawn_proc",
    ],
)

cc_library(
    name = "delegate_webgpu",
    srcs = ["delegate_webgpu.cc"],
    hdrs = ["delegate_webgpu.h"],
    defines = select({
        "@ml_drift//ml_drift/webgpu:ml_drift_use_dawn_proc": [
            "ML_DRIFT_USE_DAWN_PROC",
        ],
        "//conditions:default": [],
    }),
    visibility = ["//litert:__subpackages__"],
    deps = [
        ":delegate_data",
        ":delegate_kernel_litert",
        ":delegate_options",
        ":delegate_types",
        ":delegate_utils",
        ":gpu_backend_webgpu_litert",
        ":precision",
        ":task_executor",
        "//litert/c:litert_any",
        "//litert/c:litert_common",
        "//litert/c:litert_environment_options_header",
        "//litert/c/internal:litert_logging",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/cc:litert_any",
        "//litert/cc:litert_macros",
        "//ml_drift_delegate/delegate/cache:simple_cache",
        "//ml_drift_delegate/delegate/cache:webgpu_pipeline_cache",
        "//ml_drift_delegate/delegate/composite:custom_parsers",
        "//ml_drift_delegate/delegate/serialization_weight_cache:file_util",
        "//ml_drift_delegate/tflite:model_builder",
        "//tflite:builtin_ops",
        "//tflite/c:c_api_types",
        "//tflite/core/c:private_common",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
        "@farmhash_archive//:farmhash",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/webgpu:environment",
        "@ml_drift//ml_drift/webgpu:execution_environment",
        "@ml_drift//ml_drift/webgpu:instance",
        "@ml_drift//ml_drift/webgpu:webgpu_headers",
    ] + select({
        "//tools/cc_target_os:emscripten": [],
        "//litert:litert_runtime_link_mode_dynamic": [
            "@dawn//:dawn_headers",
        ],
        "@ml_drift//ml_drift/webgpu:ml_drift_use_dawn_proc": [
            "@dawn//:dawn_headers",
            "@dawn//:libdawn_proc",
        ],
        "//conditions:default": [
            "@dawn//:dawn_headers",
            "@dawn//:webgpu_dawn",
        ],
    }),
)

cc_test(
    name = "delegate_webgpu_test",
    srcs = ["delegate_webgpu_test.cc"],
    tags = ["requires-gpu-sm90-full"],  # Vulkan/WebGPU: no driver on MIG
    deps = [
        ":delegate_data",
        ":delegate_options",
        ":delegate_types",
        ":delegate_webgpu",
        ":gpu_backend_webgpu",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/debugging:leak_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@ml_drift//ml_drift/common:executor",
        "@ml_drift//ml_drift/webgpu:compute_pipeline_cache",
        "//litert/c:litert_common",
        "//litert/c:litert_environment",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/cc:litert_expected",
        "//litert/runtime:external_litert_buffer_context",
        "//litert/runtime:tensor_identifier",
        "//litert/runtime:tfl_utils",
        "//litert/runtime/accelerators/gpu:ml_drift_webgpu_accelerator",  # buildcleaner: keep
        "//tensor",
        "//tensor:arithmetic",
        "//tensor:datatypes",
        "//tensor/backends/tflite:arithmetic_tflite",
        "//tensor/backends/tflite:tflite_flatbuffer_conversion",
        "//tflite:framework",
        "//tflite/c:common",
        "//tflite/kernels:builtin_ops",
        # copybara:uncomment "//third_party/vulkan_loader",
    ],
)

# MLD Delegate for LiteRt CompiledModel APIs.
cc_library(
    name = "delegate_opengl",
    srcs = ["delegate_opengl.cc"],
    hdrs = ["delegate_opengl.h"],
    visibility = ["//litert:__subpackages__"],
    deps = [
        ":delegate_data",
        ":delegate_kernel_litert",
        ":delegate_options",
        ":delegate_types",
        ":delegate_utils",
        ":gpu_backend_opengl",
        ":precision",
        ":tflite_profile",
        "//litert/c:litert_any",
        "//litert/c:litert_common",
        "//litert/c:litert_environment_options_header",
        "//litert/c:litert_gl_types",
        "//litert/c/internal:litert_logging",
        "//litert/c/internal:litert_runtime_context_header",
        "//litert/cc:litert_any",
        "//litert/cc:litert_macros",
        "//ml_drift_delegate/delegate/composite:custom_parsers",
        "//ml_drift_delegate/tflite:model_builder",
        "//tflite:builtin_ops",
        "//tflite/c:c_api_types",
        "//tflite/c:common",
        "//tflite/profiling:time",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@ml_drift//ml_drift/gl:egl_environment",
    ],
)

cc_library(
    name = "delegate_metal_headers",
    hdrs = ["delegate_metal.h"],
    visibility = ["//litert:__subpackages__"],
    deps = [
        ":delegate_options",
        ":delegate_types",
        ":precision",
        "//litert/c:litert_common",
        "//tflite/core/c:private_common",
    ],
)

objc_library(
    name = "delegate_metal",
    srcs = ["delegate_metal.mm"],
    # Required to prevent build errors when this target is reachable from the
    # deps of a Swift target.
    # copybara:uncomment(//tools/build_defs/swift:no_module is google-only) aspect_hints = ["//tools/build_defs/swift:no_module"],
    visibility = ["//litert:__subpackages__"],
    deps = [
        ":delegate_data",
        ":delegate_kernel_litert",
        ":delegate_metal_headers",
        ":delegate_utils",
        ":gpu_backend_metal",
        ":gpu_backend_metal_litert",
        ":precision",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/synchronization",
        # Dependency placeholder: apple_frameworks Metal,
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/metal:converter",
        "@ml_drift//ml_drift/metal:inference_context",
        "@ml_drift//ml_drift/metal:metal_device",
        "@ml_drift//ml_drift/metal:metal_spatial_tensor",
        "//litert/c:litert_any",
        "//litert/c:litert_common",
        "//litert/c:litert_environment_options_header",
        "//litert/c/options:litert_gpu_options",
        "//litert/cc:litert_any",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//ml_drift_delegate/delegate/composite:custom_parsers",
        "//ml_drift_delegate/tflite:model_builder",
        "//tflite:kernel_api",
        "//tflite/c:common",
        "//tflite/core/c:private_common",
    ],
)

cc_library(
    name = "buffer_handler_metal_headers",
    hdrs = [
        "buffer_handler_metal.h",
        "kv_cache_metal.h",
    ],
    visibility = ["//litert:__subpackages__"],
    deps = [
        "//litert/c:litert_common",
        "//litert/c:litert_custom_tensor_buffer",
        "//litert/c:litert_model_types",
        "//litert/c:litert_tensor_buffer_types",
    ],
)

objc_library(
    name = "buffer_handler_metal",
    srcs = ["buffer_handler_metal.mm"],
    # Required to prevent build errors when this target is reachable from the deps of Swift targets.
    # copybara:uncomment(//tools/build_defs/swift:no_module is google-only) aspect_hints = ["//tools/build_defs/swift:no_module"],
    deps = [
        ":buffer_handler_metal_headers",
        ":buffer_handler_utils",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        # Dependency placeholder: apple_frameworks Metal,
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/metal:buffer",
        "@ml_drift//ml_drift/metal:common",
        "@ml_drift//ml_drift/metal:metal_device",
        "@ml_drift//ml_drift/metal:metal_spatial_tensor",
        "//litert/c:litert_any",
        "//litert/c:litert_common",
        "//litert/c:litert_custom_tensor_buffer",
        "//litert/c:litert_environment_header",
        "//litert/c:litert_environment_options_header",
        "//litert/c:litert_layout",
        "//litert/c:litert_model_types",
        "//litert/c:litert_tensor_buffer_header",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc/internal:litert_tensor_buffer_utils",
        "//litert/runtime:tensor_buffer_lockstate",
    ],
)

# copybara:uncomment_begin(the ML Drift Vulkan backend needs syrtis, which is not open source)
# cc_library(
#     name = "delegate_vulkan",
#     srcs = ["delegate_vulkan.cc"],
#     hdrs = ["delegate_vulkan.h"],
#     visibility = ["//litert:__subpackages__"],
#     deps = [
#         ":delegate_data",
#         ":delegate_kernel_litert",
#         ":delegate_options",
#         ":delegate_types",
#         ":delegate_utils",
#         ":gpu_backend_vulkan",
#         ":precision",
#         ":shared_vulkan_env",
#         "@com_google_absl//absl/base:core_headers",
#         "@com_google_absl//absl/container:flat_hash_set",
#         "@com_google_absl//absl/log:absl_check",
#         "@com_google_absl//absl/log:absl_log",
#         "@com_google_absl//absl/status",
#         "@com_google_absl//absl/synchronization",
#         "@ml_drift//ml_drift/common:precision",
#         "@ml_drift//ml_drift/syrtis:environment",
#         "@ml_drift//ml_drift/syrtis:vulkan_wrapper",
#         "//litert/c:litert_any",
#         "//litert/c:litert_common",
#         "//litert/c:litert_environment_options_header",
#         "//litert/c/internal:litert_runtime_context_header",
#         "//litert/cc:litert_any",
#         "//litert/cc:litert_expected",
#         "//litert/cc:litert_macros",
#         "//ml_drift_delegate/delegate/composite:custom_parsers",
#         "//ml_drift_delegate/tflite:model_builder",
#         "//tflite:builtin_ops",
#         "//tflite/c:c_api_types",
#         "//tflite/core/c:private_common",
#     ],
# )
# copybara:uncomment_end

cc_library(
    name = "buffer_handler_utils",
    srcs = ["buffer_handler_utils.cc"],
    hdrs = ["buffer_handler_utils.h"],
    deps = [
        "//litert/c:litert_model_types",
        "//litert/c:litert_tensor_buffer_types",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:types",
        "@ml_drift//ml_drift/common/task:tensor_desc",
    ],
)

cc_library(
    name = "buffer_handler_webgpu",
    srcs = ["buffer_handler_webgpu.cc"],
    hdrs = ["buffer_handler_webgpu.h"],
    deps = [
        ":buffer_handler_utils",
        ":webgpu_oom_check",
        ":webgpu_util",
        "//litert/c:litert_common",
        "//litert/c:litert_custom_tensor_buffer",
        "//litert/c:litert_layout",
        "//litert/c:litert_model_types",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/cc:litert_macros",
        "//litert/cc/internal:litert_tensor_buffer_utils",
        "//litert/runtime:tensor_buffer_lockstate",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@dawn//:webgpu_headers",
        "@ml_drift//ml_drift/common:util",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/webgpu:buffer",
        "@ml_drift//ml_drift/webgpu:spatial_tensor",
        "@ml_drift//ml_drift/webgpu:webgpu_api_util",
        "@ml_drift//ml_drift/webgpu:webgpu_headers",
    ],
)

cc_test(
    name = "buffer_handler_webgpu_test",
    srcs = ["buffer_handler_webgpu_test.cc"],
    deps = [
        ":buffer_handler_webgpu",
        "//litert/c:litert_common",
        "//litert/c:litert_custom_tensor_buffer",
        "//litert/c:litert_layout",
        "//litert/c:litert_model_types",
        "//litert/c:litert_tensor_buffer_types",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/webgpu:environment",
        "@ml_drift//ml_drift/webgpu:webgpu_headers",
    ],
)

# copybara:uncomment_begin(the ML Drift Vulkan backend needs syrtis, which is not open source)
# cc_library(
#     name = "buffer_handler_vulkan",
#     srcs = ["buffer_handler_vulkan.cc"],
#     hdrs = ["buffer_handler_vulkan.h"],
#     deps = [
#         ":buffer_handler_utils",
#         ":shared_vulkan_env",
#         "@com_google_absl//absl/cleanup",
#         "@com_google_absl//absl/log:absl_log",
#         "@ml_drift//ml_drift/common/task:tensor_desc",
#         "@ml_drift//ml_drift/syrtis:buffer",
#         "@ml_drift//ml_drift/syrtis:command_buffer",
#         "@ml_drift//ml_drift/syrtis:environment",
#         "@ml_drift//ml_drift/syrtis:memory",
#         "@ml_drift//ml_drift/syrtis:vulkan_spatial_tensor",
#         "@ml_drift//ml_drift/syrtis:vulkan_wrapper",
#         "//litert/c:litert_common",
#         "//litert/c:litert_custom_tensor_buffer",
#         "//litert/c:litert_layout",
#         "//litert/c:litert_model_types",
#         "//litert/c:litert_tensor_buffer_types",
#         "//litert/cc:litert_macros",
#         "//litert/runtime:tensor_buffer_lockstate",
#     ],
# )
#
# cc_test(
#     name = "delegate_vulkan_test",
#     srcs = ["delegate_vulkan_test.cc"],
#     tags = ["requires-gpu-sm90-full"],  # Vulkan/WebGPU: no driver on MIG
#     deps = [
#         ":delegate_options",
#         ":delegate_types",
#         ":delegate_vulkan",
#         ":precision",
#         ":shared_vulkan_env",
#         "@com_google_googletest//:gtest_main_no_heapcheck",
#         "@com_google_absl//absl/cleanup",
#         "@com_google_absl//absl/status",
#         "@com_google_absl//absl/status:status_matchers",
#         "@com_google_absl//absl/types:span",
#         "@ml_drift//ml_drift/syrtis:environment",
#         "@ml_drift//ml_drift/syrtis:vulkan_wrapper",
#         "//third_party/odml/infra/ml_drift_delegate/testdata:simple_add",
#         "//litert/c:litert_any",
#         "//litert/c:litert_common",
#         "//litert/c:litert_environment",
#         "//litert/c:litert_environment_options",
#         "//litert/c/internal:litert_runtime_context_header",
#         "//litert/cc:litert_expected",
#         "//litert/runtime:external_litert_buffer_context",
#         "//litert/runtime:tensor_identifier",
#         "//litert/runtime:tfl_utils",
#         "//litert/runtime/accelerators/gpu:ml_drift_vulkan_accelerator",
#         "//tflite:framework",
#         "//tflite/c:common",
#         "//tflite/kernels:builtin_ops",
#         "@arm_vulkan_ml_dep_vulkan_headers//:vulkan_headers",
#         "//third_party/vulkan_loader",
#     ],
# )
# copybara:uncomment_end

cc_library(
    name = "task_executor",
    srcs = ["task_executor.cc"],
    hdrs = ["task_executor.h"],
    deps = [
        "//litert/c/internal:litert_logging",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@ml_drift//ml_drift/common:executor",
    ],
)

cc_library(
    name = "buffer_handler_opencl",
    srcs = ["buffer_handler_opencl.cc"],
    hdrs = ["buffer_handler_opencl.h"],
    deps = [
        ":buffer_handler_utils",
        "//litert/c:litert_common",
        "//litert/c:litert_custom_tensor_buffer",
        "//litert/c:litert_layout",
        "//litert/c:litert_model_types",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/cc:litert_macros",
        "//litert/cc/internal:litert_tensor_buffer_utils",
        "//litert/runtime:tensor_buffer_lockstate",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@ml_drift//ml_drift/cl:cl_command_queue",
        "@ml_drift//ml_drift/cl:cl_context",
        "@ml_drift//ml_drift/cl:cl_memory",
        "@ml_drift//ml_drift/cl:opencl_wrapper",
        "@ml_drift//ml_drift/cl:tensor",
        "@ml_drift//ml_drift/common:access_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@opencl_headers",
    ] + select({
        "@org_tensorflow//tensorflow:android": [
            "@ml_drift//ml_drift/cl:gl_interop",
        ],
        "//litert/build_common:linux_opengl_enabled": [
            "@ml_drift//ml_drift/cl:gl_interop",
        ],
        "//conditions:default": [],
    }),
)

cc_test(
    name = "buffer_handler_opencl_test",
    srcs = ["buffer_handler_opencl_test.cc"],
    tags = [
        "requires-gpu-sm90",  # OpenCL/MIG-compatible
    ],
    deps = [
        ":buffer_handler_opencl",
        "//litert/c:litert_any",
        "//litert/c:litert_common",
        "//litert/c:litert_custom_tensor_buffer",
        "//litert/c:litert_environment",
        "//litert/c:litert_environment_options",
        "//litert/c:litert_model_types",
        "//litert/c:litert_tensor_buffer_types",
        "//litert/cc:litert_any",
        "//litert/test:matchers",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/status",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/cl:buffer",
        "@ml_drift//ml_drift/cl:cl_command_queue",
        "@ml_drift//ml_drift/cl:cl_context",
        "@ml_drift//ml_drift/cl:cl_device",
        "@ml_drift//ml_drift/cl:environment",
        "@ml_drift//ml_drift/cl:opencl_wrapper",
        "@ml_drift//ml_drift/common:gpu_info",
        "@opencl_headers",
    ],
)

objc_library(
    name = "custom_event_metal",
    srcs = ["custom_event_metal.mm"],
    hdrs = ["custom_event_metal.h"],
    # Required to prevent build errors when this target is reachable from the deps of Swift targets.
    # copybara:uncomment(//tools/build_defs/swift:no_module is google-only) aspect_hints = ["//tools/build_defs/swift:no_module"],
    copts = ["-ObjC++"],
    deps = [
        # Dependency placeholder: apple_frameworks Metal,
        "//litert/c:litert_event_header",
    ],
)

# copybara:uncomment_begin(google-only)
# cc_test(
#     name = "delegate_opencl_test",
#     srcs = ["delegate_opencl_test.cc"],
#     tags = [
#         "requires-gpu-sm90",  # OpenCL/MIG-compatible
#     ],
#     deps = [
#         ":delegate_opencl",
#         ":gpu_backend_opencl",
#         "@com_google_googletest//:gtest_main",
#         "@com_google_absl//absl/cleanup",
#         "@com_google_absl//absl/status",
#         "@com_google_absl//absl/strings",
#         "@com_google_absl//absl/types:span",
#         "@flatbuffers",
#         "@ml_drift//ml_drift/cl:environment",
#         "@ml_drift//ml_drift/cl:opencl_wrapper",
#         "@ml_drift//ml_drift/common:data_type",
#         "//third_party/odml/infra/ml_drift_delegate/testdata:simple_add",
#         "//litert/c:litert_common",
#         "//litert/c:litert_environment",
#         "//litert/c/internal:litert_runtime_context_header",
#         "//litert/cc:litert_buffer_ref",
#         "//litert/cc:litert_common",
#         "//litert/cc:litert_compiled_model",
#         "//litert/cc:litert_environment",
#         "//litert/cc:litert_expected",
#         "//litert/cc:litert_options",
#         "//litert/cc/options:litert_gpu_options",
#         "//litert/runtime:external_litert_buffer_context",
#         "//litert/runtime:tensor_identifier",
#         "//litert/runtime:tfl_utils",
#         "//litert/runtime/accelerators/gpu:ml_drift_cl_accelerator",
#         "//tflite:framework",
#         "//tflite:version",
#         "//tflite/c:common",
#         "//tflite/kernels:builtin_ops",
#         "//tflite/schema:schema_fbs",
#     ],
# )
# copybara:uncomment_end(google-only)

# Has no GPU requirement on purpose: a partition-only delegate needs no GPU.
cc_test(
    name = "delegate_partition_only_test",
    srcs = ["delegate_partition_only_test.cc"],
    data = [
        "//litert/test:testdata/simple_add_op.tflite",
        "//litert/test:testdata/simple_cast_and_add_op.tflite",
    ],
    deps = [
        ":delegate_options",
        ":delegate_types",
        ":delegate_webgpu",
        "//litert/c:litert_common",
        "//litert/cc:litert_common",
        "//litert/cc:litert_compiled_model",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_options",
        "//litert/cc/options:litert_gpu_options",
        "//litert/runtime/accelerators/gpu:ml_drift_webgpu_accelerator",  # buildcleaner: keep
        "//litert/test:common",
        "//tflite:builtin_ops",
        "//tflite:framework",
        "//tflite/c:common",
        "//tflite/kernels:builtin_ops",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "task_executor_test",
    srcs = ["task_executor_test.cc"],
    deps = [
        ":task_executor",
        "//litert/c/internal:litert_logging",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "buffer_handler_utils_test",
    srcs = ["buffer_handler_utils_test.cc"],
    deps = [
        ":buffer_handler_utils",
        "//litert/c:litert_model_types",
        "//litert/c:litert_tensor_buffer_types",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common/task:tensor_desc",
    ],
)

objc_library(
    name = "buffer_handler_metal_test_lib",
    testonly = 1,
    srcs = ["buffer_handler_metal_test.mm"],
    deps = [
        ":buffer_handler_metal",
        ":buffer_handler_metal_headers",
        ":custom_event_metal",
        # Dependency placeholder: apple_frameworks Metal,
        # Dependency placeholder: apple_frameworks XCTest,
        "//litert/c:litert_environment",
        "//litert/c:litert_environment_options",
        "//litert/c:litert_model_types",
        "//litert/c:litert_tensor_buffer_types",
    ],
)

ios_unit_test(
    name = "buffer_handler_metal_test",
    minimum_os_version = "15.0",
    # copybara:uncomment requires_booted_simulator = True,
    runner = "@build_bazel_rules_apple//apple/testing/default_runner:ios_default_runner",
    deps = [":buffer_handler_metal_test_lib"],
)

macos_unit_test(
    name = "buffer_handler_metal_test_macos",
    # Metal API validation turns invalid blits (e.g. out-of-bounds buffer
    # reads, which otherwise go unnoticed) into test failures.
    env = {"MTL_DEBUG_LAYER": "1"},
    minimum_os_version = "12.0",
    deps = [":buffer_handler_metal_test_lib"],
)

objc_library(
    name = "gpu_backend_metal_residency_test_lib",
    testonly = 1,
    srcs = ["gpu_backend_metal_residency_test.mm"],
    deps = [
        ":delegate_options",
        ":gpu_backend_metal",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/synchronization",
        # Dependency placeholder: apple_frameworks Foundation,
        # Dependency placeholder: apple_frameworks Metal,
        # Dependency placeholder: apple_frameworks XCTest,
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/metal:inference_context",
        "@ml_drift//ml_drift/metal:metal_device",
        "@ml_drift//ml_drift/metal:metal_spatial_tensor",
    ],
)

macos_unit_test(
    name = "gpu_backend_metal_residency_test_macos",
    minimum_os_version = "12.0",
    deps = [":gpu_backend_metal_residency_test_lib"],
)

objc_library(
    name = "gpu_backend_metal_test_lib",
    testonly = 1,
    srcs = ["gpu_backend_metal_test.mm"],
    deps = [
        ":delegate_options",
        ":gpu_backend",
        ":gpu_backend_metal",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        # Dependency placeholder: apple_frameworks Foundation,
        # Dependency placeholder: apple_frameworks Metal,
        # Dependency placeholder: apple_frameworks XCTest,
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:model",
        "@ml_drift//ml_drift/common:model_hints",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common/task:gpu_object_desc",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/metal:gpu_object",
        "@ml_drift//ml_drift/metal:metal_device",
        "@ml_drift//ml_drift/metal:metal_spatial_tensor",
    ],
)

macos_unit_test(
    name = "gpu_backend_metal_test_macos",
    # Metal API validation turns the misuse of a command buffer, e.g. committing
    # it twice, into a test failure.
    env = {"MTL_DEBUG_LAYER": "1"},
    minimum_os_version = "12.0",
    deps = [":gpu_backend_metal_test_lib"],
)

# For MLD Android package.
exports_files(srcs = ["delegate_options.h"])

cc_library(
    name = "gated_delta_update_test_util",
    testonly = 1,
    hdrs = ["gated_delta_update_test_util.h"],
    deps = [
        "//tflite:version",
        "//tflite/schema:schema_fbs",
        "@flatbuffers",
    ],
)

cc_test(
    name = "gated_delta_update_gpu_test",
    srcs = ["gated_delta_update_gpu_test.cc"],
    env = {
        "LITERT_DISABLE_OPENCL": "1",
    },
    tags = [
        "requires-gpu-sm90-full",  # Vulkan/WebGPU: no driver on MIG
    ],
    deps = [
        ":gated_delta_update_test_util",
        "//litert/c:litert_common",
        "//litert/cc:litert_buffer_ref",
        "//litert/cc:litert_common",
        "//litert/cc:litert_compiled_model",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_options",
        "//litert/cc/options:litert_gpu_options",
        "//litert/core:options",
        "//litert/experimental/custom_ops/gated_delta_net:gated_delta_update_tflite_op",
        "//tflite/c:common",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ] + litert_gpu_accelerator_deps(),
)

cc_test(
    name = "gated_delta_update_gpu_benchmark",
    srcs = ["gated_delta_update_gpu_benchmark.cc"],
    env = {
        "LITERT_DISABLE_OPENCL": "1",
    },
    tags = [
        "requires-gpu-sm90-full",  # Vulkan/WebGPU: no driver on MIG
    ],
    deps = [
        ":gated_delta_update_test_util",
        "//litert/c:litert_common",
        "//litert/cc:litert_buffer_ref",
        "//litert/cc:litert_common",
        "//litert/cc:litert_compiled_model",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_options",
        "//litert/cc:litert_tensor_buffer",
        "//litert/cc/options:litert_gpu_options",
        "//litert/core:options",
        "//litert/experimental/custom_ops/gated_delta_net:gated_delta_update_tflite_op",
        "//tflite/c:common",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ] + litert_gpu_accelerator_deps(),
)
