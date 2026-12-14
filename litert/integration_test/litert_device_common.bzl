# Copyright 2025 Google LLC.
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

"""Utilities for generating device scripts with starlark."""

load("@rules_cc//cc/common:cc_info.bzl", "CcInfo")
load("@rules_platform//platform_data:defs.bzl", "platform_data")
load("//litert/build_common:litert_build_defs.bzl", "absolute_label")
load("//litert/build_common:ynnpack_platform_data.bzl", _windows_dlls = "windows_dlls")

windows_dlls = _windows_dlls

# DEVICE PATHS #####################################################################################

DEVICE_RLOCATION_ROOT = "/data/local/tmp/runfiles"

def device_rlocation(label = None, get_parent = False):
    """Get the path on device for a given label.

    Args:
        label: The label to get the path for. If None, returns the root path.
        get_parent: If true, get the parent directory of the resolved path.

    Returns:
        The path on device for the given label.
    """
    if not label:
        return DEVICE_RLOCATION_ROOT
    abs_label = absolute_label(label)
    if "exynos_ai_litecore" in abs_label:
        abs_label = abs_label.replace(":lib_arm64_v8a", ":lib/arm64-v8a/")
        abs_label = abs_label.replace(":lib_x86_64_linux", ":lib/x86_64-linux/")
    res = DEVICE_RLOCATION_ROOT + "/" + abs_label.replace("@", "external/").replace("//", "").replace(":", "/")
    if get_parent:
        return res[:res.rfind("/")]
    return res

def host_rlocation(label, get_parent = False):
    """Get the host runfiles relative path for a given label.

    Args:
        label: The label to get the path for.
        get_parent: If true, get the parent directory of the resolved path.

    Returns:
        The host runfiles relative path for the given label.
    """
    abs_label = absolute_label(label)
    res = abs_label.replace("@", "external/").replace("//", "").replace(":", "/")
    if get_parent:
        return res[:res.rfind("/")]
    return res

def make_path_args(spec):
    """Formats shell path-like variable assignment exprs from common directories in given labels

    Useful for making things like LD_LIBRARY_PATH=... for paths on device.

    An entry of the spec contains a key, and a list of labels. Unique leaf directories paths are
    extracted from the labels and joined into a colon-separated string.

    Example:
    ```
    make_path_args({
        "LD_LIBRARY_PATH": [
            "// foo : bar",
        ],
        "ADSP_LIBRARY_PATH": [
            "// foo : baz",
            "// foo : bat"
        ],
    })
    ```
    will return:
    ```
    LD_LIBRARY_PATH=/data/local/tmp/runfiles/foo/bar
    ADSP_LIBRARY_PATH=/data/local/tmp/runfiles/foo/baz:/data/local/tmp/runfiles/foo/bat
    ```

    Args:
        spec: A dict of path variable names to lists of labels.

    Returns:
        A list of shell variable assignment expressions.
    """

    res = []
    for path_var, values in spec.items():
        # TODO: Figure out why OSS doesn't have `set` core datatype.
        dirs = []
        for v in values:
            parent = device_rlocation(v, True)
            if parent not in dirs:
                dirs.append(parent)
        res.append("{path_var}={paths}".format(
            path_var = path_var,
            paths = ":".join(dirs),
        ))
    return res

# DYNAMIC LIBRARY DEPENDENCIES #####################################################################

# COMMON

def BackendSpec(id, libs = [], mh_devices = [], soc_mh_devices = {}, dispatch = None, plugin = None, mh_user = None, host_libs = [], version_target_suffix = "", platform = "android", python_aot_compiler = None):
    """
    Defines a backend specification.

    Args:
        id: The backend id.
        libs: A list of tuples of (library target, environment variable). Path to the target
            will be added to the environment variable.
        mh_devices: A list of mobile harness device specifications.
        soc_mh_devices: Optional dictionary mapping a short SoC key to its Mobile Harness device dimensions.
        dispatch: The dispatch library target name.
        plugin: The compiler plugin library target name.
        mh_user: The "run_as" arg to use in device cloud if it is enabled.
        host_libs: A list of pre-built libraries for the host platform.
        version_target_suffix: Optional version suffix for generated target names.
        platform: Target OS platform ("android", "macos", or "windows").
        python_aot_compiler: Optional executable label of a Python batch AOT compiler binary for
            backends without a C++ compiler plugin.

    Returns:
        A struct representing the backend specification.
    """
    if mh_user == None:
        mh_user = "odml-eval-users" if platform in ("macos", "windows") else "odml-device-lab"
    if platform == "android":
        libs = libs + [
            ("//litert/c:libLiteRt.so", "LD_LIBRARY_PATH"),
        ]
    libs_agg = []
    env_paths = {}
    for lib in libs:
        lib_targ = lib[0]
        libs_agg.append(lib_targ)
        if dispatch and lib_targ.endswith(dispatch):
            dispatch = lib_targ
        if plugin and lib_targ.endswith(plugin):
            plugin = lib_targ
        paths = []
        if len(lib) > 1:
            paths = lib[1]
        if "append" not in dir(paths):
            paths = [paths]
        for p in paths:
            if p not in env_paths:
                env_paths[p] = []
            env_paths[p].append(lib_targ)
    if not mh_devices:
        mh_devices = [{}]
    return struct(
        id = id,
        platform = platform,
        libs = libs_agg,
        env_paths = make_path_args(env_paths) if platform == "android" else [],
        mh_devices = mh_devices,
        default_mh_device = mh_devices[0],
        soc_mh_devices = soc_mh_devices,
        dispatch = dispatch,
        plugin = plugin,
        mh_user = mh_user,
        host_libs = host_libs,
        version_target_suffix = version_target_suffix,
        python_aot_compiler = python_aot_compiler,
    )

# QUALCOMM

def _QualcommSpec(version = "V75"):
    # copybara:uncomment_begin(google-only)
    # htp_versions = ["V69", "V73", "V75", "V79", "V81"] if version == "V75" else [version]
    # stub_libs = [
    # ("//litert/integration_test:libQnnHtp%sStub.so" % v, "LD_LIBRARY_PATH")
    # for v in htp_versions
    # ]
    # skel_libs = [
    # ("//litert/integration_test:libQnnHtp%sSkel.so" % v, "ADSP_LIBRARY_PATH")
    # for v in htp_versions
    # ]
    #
    # copybara:uncomment_end
    # copybara:comment_begin
    stub_libs = [("@qairt//:libQnnHtp%sStub.so" % version, "LD_LIBRARY_PATH")]
    skel_libs = [("@qairt//:libQnnHtp%sSkel.so" % version, "ADSP_LIBRARY_PATH")]

    # copybara:comment_end
    version_suffix = version.lower()
    id = "qualcomm_%s" % version_suffix

    mh = {}
    soc_mh = {}

    if version == "V75":
        # No suffix will be used for V75 by default as to not break existing scripts.
        id = "qualcomm"
        version_suffix = ""
        mh = {
            "model": "regex:sm-s928b|sm-s928u1",
            "pool": "shared",
        }
        soc_mh = {
            "sm8450": {
                "model": "regex:sm-s901u|sm-s901u1|sm-s906u1|sm-s908u1",
                "pool": "shared",
            },
            "sm8550": {
                "model": "regex:sm-s911u|sm-s911u1|sm-s916u1|sm-s918u1|sm-s918b",
                "pool": "shared",
            },
            "sm8650": {
                "model": "regex:sm-s928b|sm-s928u1",
                "pool": "shared",
            },
            "sm8750": {
                "model": "regex:sm-s938*",
                "pool": "shared",
            },
            "sm8850": {
                "model": "regex:sm-s942u1|sm-s947u1|sm-s948u1",
                "pool": "shared",
            },
        }
    elif version == "V79":
        mh = {
            "model": "regex:sm-s938*",
            "pool": "shared",
        }

    return {
        id: BackendSpec(
            id = id,
            libs = [
                # copybara:uncomment_begin(google-only)
                # ("//litert/integration_test:libQnnHtp.so", "LD_LIBRARY_PATH"),
                # ("//litert/integration_test:libQnnSystem.so", "LD_LIBRARY_PATH"),
                # ("//litert/integration_test:libQnnHtpPrepare.so", "LD_LIBRARY_PATH"),
                # ("//litert/integration_test:libQnnIr.so", "LD_LIBRARY_PATH"),
                # ("//litert/integration_test:libQnnSaver.so", "LD_LIBRARY_PATH"),
                # copybara:uncomment_end_and_comment_begin
                ("@qairt//:libQnnHtp.so", "LD_LIBRARY_PATH"),
                ("@qairt//:libQnnSystem.so", "LD_LIBRARY_PATH"),
                ("@qairt//:libQnnHtpPrepare.so", "LD_LIBRARY_PATH"),
                ("@qairt//:libQnnIr.so", "LD_LIBRARY_PATH"),
                ("@qairt//:libQnnSaver.so", "LD_LIBRARY_PATH"),
                # copybara:comment_end
            ] + stub_libs + skel_libs + [
                ("//litert/vendors/qualcomm/dispatch:libLiteRtDispatch_Qualcomm.so", "LD_LIBRARY_PATH"),
                ("//litert/vendors/qualcomm/compiler:libLiteRtCompilerPlugin_Qualcomm.so", "LD_LIBRARY_PATH"),
            ],
            mh_devices = [mh],
            soc_mh_devices = soc_mh,
            plugin = "libLiteRtCompilerPlugin_Qualcomm.so",
            dispatch = "libLiteRtDispatch_Qualcomm.so",
            host_libs = [
                # copybara:uncomment_begin(google-only)
                # "//litert/integration_test:libQnnHtp.so",
                # "//litert/integration_test:libQnnSystem.so",
                # "//litert/integration_test:libQnnIr.so",
                # "//litert/integration_test:libQnnSaver.so",
                # "@qairt//:libatomic",
                # "@qairt//:libc++",
                # "@qairt//:libc++abi",
                # "@qairt//:libgcc-s1",
                # "@qairt//:libunwind",
                # copybara:uncomment_end_and_comment_begin
                "@qairt//:libQnnHtp.so",
                "@qairt//:libQnnSystem.so",
                "@qairt//:libQnnIr.so",
                "@qairt//:libQnnSaver.so",
                # copybara:comment_end
            ],
            version_target_suffix = version_suffix,
        ),
    }

# MEDIATEK

def _MediatekSpec():
    return {
        "mediatek": BackendSpec(
            id = "mediatek",
            libs = [
                ("//litert/vendors/mediatek/dispatch:libLiteRtDispatch_MediaTek.so", "LD_LIBRARY_PATH"),
                ("//litert/vendors/mediatek/compiler:libLiteRtCompilerPlugin_MediaTek.so", "LD_LIBRARY_PATH"),
            ],
            mh_devices = [{
                "hardware": "mt6989",
                "label": "odml-test",
            }],
            soc_mh_devices = {
                "mt6877": {
                    "hardware": "mt6877",
                    "pool": "shared",
                },
                "mt6985": {
                    "hardware": "mt6985",
                    "pool": "shared",
                },
                "mt6989": {
                    "hardware": "mt6989",
                    "pool": "shared",
                },
                "mt6991": {
                    "hardware": "mt6991",
                    "pool": "shared",
                },
            },
            dispatch = "libLiteRtDispatch_MediaTek.so",
            plugin = "libLiteRtCompilerPlugin_MediaTek.so",
            # Prebuilt libneuron_adapter.so dynamically links against C++/GCC
            # runtime libraries not present in the hermetic GRTE sysroot on
            # remote test runners; bundle them from neuro_pilot for hermeticity.
            host_libs = [
                "@neuro_pilot//:common_host_libs",
                "@neuro_pilot//:neuron_host_libs",
            ],
        ),
    }

# Intel OpenVino

def _IntelOpenVinoSpec(platform = "android"):
    if platform == "windows":
        return {
            "intel_openvino": BackendSpec(
                id = "intel_openvino",
                platform = platform,
                libs = [
                    ("//litert/vendors/intel_openvino/dispatch:LiteRtDispatch", "PATH"),
                    ("//litert/vendors/intel_openvino/compiler:LiteRtCompilerPlugin", "PATH"),
                    # copybara:uncomment_begin(oss openvino)
                    # ("@intel_openvino//:libopenvino_so", "PATH"),
                    # ("@intel_openvino//:libopenvino_ir_frontend_so", "PATH"),
                    # ("@intel_openvino//:libopenvino_tensorflow_lite_frontend_so", "PATH"),
                    # ("@intel_openvino//:libopenvino_intel_npu_plugin_so", "PATH"),
                    # ("//third_party/tbb:libtbb_so", "PATH"),
                    # copybara:uncomment_end
                ],
                mh_devices = [{
                    "model": "XPS 14 DA14260",
                }],
                soc_mh_devices = {
                    "ptl": {
                        "model": "XPS 14 DA14260",
                    },
                },
                dispatch = "LiteRtDispatch",
                plugin = "LiteRtCompilerPlugin",
            ),
        }
    return {
        "intel_openvino": BackendSpec(
            id = "intel_openvino",
            libs = [
                ("//litert/vendors/intel_openvino/dispatch:libLiteRtDispatch_IntelOpenvino.so", "LD_LIBRARY_PATH"),
                ("//litert/vendors/intel_openvino/compiler:libLiteRtCompilerPlugin_IntelOpenvino.so", "LD_LIBRARY_PATH"),
                # copybara:uncomment_begin(oss openvino)
                # ("@intel_openvino//:libopenvino_so", "LD_LIBRARY_PATH"),
                # ("@intel_openvino//:libopenvino_ir_frontend_so", "LD_LIBRARY_PATH"),
                # ("@intel_openvino//:libopenvino_tensorflow_lite_frontend_so", "LD_LIBRARY_PATH"),
                # ("@intel_openvino//:libopenvino_intel_cpu_plugin_so", "LD_LIBRARY_PATH"),
                # ("@intel_openvino//:libopenvino_intel_npu_plugin_so", "LD_LIBRARY_PATH"),
                # ("@intel_openvino//:libtbb_so_file", "LD_LIBRARY_PATH"),
                # copybara:uncomment_end_and_comment_begin
                ("@intel_openvino//:openvino_android/runtime/lib/intel64/libopenvino.so", "LD_LIBRARY_PATH"),
                ("@intel_openvino//:openvino_android/runtime/lib/intel64/libopenvino_ir_frontend.so", "LD_LIBRARY_PATH"),
                ("@intel_openvino//:openvino_android/runtime/lib/intel64/libopenvino_tensorflow_lite_frontend.so", "LD_LIBRARY_PATH"),
                ("@intel_openvino//:openvino_android/runtime/lib/intel64/libopenvino_intel_cpu_plugin.so", "LD_LIBRARY_PATH"),
                ("@intel_openvino//:openvino_android/runtime/lib/intel64/libopenvino_intel_npu_plugin.so", "LD_LIBRARY_PATH"),
                # copybara:comment_end
            ],
            mh_devices = [{
                "abi": "x86_64",
                "device": "regex:ruby|moonstone|lapis",
                "label": "litert-test-intel-ptl",
            }],
            mh_user = "litert-eng-ptl-acl",
            dispatch = "libLiteRtDispatch_IntelOpenvino.so",
            plugin = "libLiteRtCompilerPlugin_IntelOpenvino.so",
            host_libs = [
                # copybara:uncomment_begin(oss openvino)
                # "//third_party/openvino_npu_compiler:openvino_runtime",
                # copybara:uncomment_end_and_comment_begin
                "@intel_openvino//:openvino/runtime/lib/intel64/libopenvino.so",
                "@intel_openvino//:openvino/runtime/lib/intel64/libopenvino_ir_frontend.so",
                "@intel_openvino//:openvino/runtime/lib/intel64/libopenvino_tensorflow_lite_frontend.so",
                "@intel_openvino//:openvino/runtime/lib/intel64/libopenvino_intel_cpu_plugin.so",
                "@intel_openvino//:openvino/runtime/lib/intel64/libopenvino_intel_npu_plugin.so",
                "@intel_openvino//:openvino/runtime/lib/intel64/libopenvino_intel_npu_compiler_loader.so",
                "@intel_openvino//:openvino/runtime/lib/intel64/libopenvino_intel_npu_compiler.so",
                # copybara:comment_end
            ],
        ),
    }

# GOOGLE TENSOR

def _GoogleTensorSpec():
    return {
        "google_tensor": BackendSpec(
            id = "google_tensor",
            libs = [
                ("//litert/vendors/google_tensor/dispatch:libLiteRtDispatch_GoogleTensor.so", "LD_LIBRARY_PATH"),
                ("//litert/vendors/google_tensor/compiler:libLiteRtCompilerPlugin_google_tensor.so", "LD_LIBRARY_PATH"),
            ],
            mh_devices = [{
                "label": "odml-test",
                "model": "pixel 9",
            }],
            soc_mh_devices = {
                "g4": {
                    "build_type": "userdebug",
                    "model": "pixel 9",
                    "pool": "shared",
                },
                "g5": {
                    "build_type": "userdebug",
                    "model": "pixel 10",
                    "pool": "shared",
                },
                "g6": {
                    "build_type": "userdebug",
                    "model": "pixel 11",
                    "pool": "shared",
                },
            },
            mh_user = "odml-team",
            dispatch = "libLiteRtDispatch_GoogleTensor.so",
            plugin = "libLiteRtCompilerPlugin_google_tensor.so",
            # copybara:uncomment_begin(google-only)
            # host_libs = [
            # "//platforms/darwinn/compiler/external:litert_plugin_compiler",
            # ],
            # copybara:uncomment_end
        ),
    }

# SAMSUNG

def _SamsungSpec():
    return {
        "samsung": BackendSpec(
            id = "samsung",
            libs = [
                ("//litert/vendors/samsung/dispatch:libLiteRtDispatch_Samsung.so", "LD_LIBRARY_PATH"),
                ("//litert/vendors/samsung/compiler:libLiteRtCompilerPlugin_Samsung.so", "LD_LIBRARY_PATH"),
                # copybara:uncomment_begin(google-only)
                # ("//third_party/odml/litert/opensource_only/third_party/exynos_ai_litecore:lib_arm64_v8a", "LD_LIBRARY_PATH"),
                # copybara:uncomment_end(google-only)
                # copybara:comment_begin(oss samsung)
                ("@exynos_ai_litecore//:lib_arm64_v8a", "LD_LIBRARY_PATH"),
                # copybara:comment_end
            ],
            plugin = "libLiteRtCompilerPlugin_Samsung.so",
            dispatch = "libLiteRtDispatch_Samsung.so",
            mh_devices = [{
                "hardware": "E9965",
                "pool": "shared",
            }],
            soc_mh_devices = {
                "e9955": {
                    "hardware": "s5e9955",
                    "pool": "shared",
                },
                "e9965": {
                    "hardware": "s5e9965",
                    "pool": "shared",
                },
            },
            host_libs = [
                # copybara:uncomment_begin(google-only)
                # "//third_party/odml/litert/opensource_only/third_party/exynos_ai_litecore:lib_x86_64_linux",
                # copybara:uncomment_end(google-only)
                # copybara:comment_begin(oss samsung)
                "@exynos_ai_litecore//:lib_x86_64_linux",
                # copybara:comment_end
            ],
        ),
    }

# EXAMPLE

def _ExampleSpec():
    return {
        "example": BackendSpec(
            id = "example",
            libs = [
                ("//litert/vendors/examples:libLiteRtDispatch_Example.so", "LD_LIBRARY_PATH"),
                ("//litert/vendors/examples:libLiteRtCompilerPlugin_Example.so", "LD_LIBRARY_PATH"),
            ],
            mh_devices = [{
                "pool": "shared",
            }],
            plugin = "libLiteRtCompilerPlugin_Example.so",
            dispatch = "libLiteRtDispatch_Example.so",
        ),
    }

# CPU

def _CpuSpec(platform = "android"):
    return {
        "cpu": BackendSpec(
            id = "cpu",
            platform = platform,
        ),
    }

# GPU

def _GpuSpec(accelerator = "cl_gl", platform = "android"):
    if accelerator == "cl_gl":
        # Default to "gpu" so existing callers are not broken.
        id = "gpu"
        libs = [
            ("//litert/runtime/accelerators/gpu:ml_drift_cl_gl_accelerator_so", "LD_LIBRARY_PATH"),
        ]
    elif accelerator == "metal":
        id = "metal"
        libs = [
            ("//litert/runtime/accelerators/gpu:ml_drift_metal_accelerator_dylib", "DYLD_LIBRARY_PATH"),
        ]
    elif accelerator == "webgpu":
        id = "webgpu"
        if platform == "macos":
            libs = [
                ("//litert/runtime/accelerators/gpu:ml_drift_webgpu_accelerator_dylib", "DYLD_LIBRARY_PATH"),
            ]
        elif platform == "windows":
            libs = [
                ("//litert/runtime/accelerators/gpu:ml_drift_webgpu_accelerator_dll", "PATH"),
                # copybara:uncomment_begin(google-only)
                # ("//third_party/odml/litert_lm/runtime/e2e_tests:dxc_dlls", "PATH"),
                # copybara:uncomment_end
            ]
        else:
            libs = [
                ("//litert/runtime/accelerators/gpu:ml_drift_webgpu_accelerator_so", "LD_LIBRARY_PATH"),
            ]
    else:
        fail("Unsupported GPU accelerator: {}".format(accelerator))

    return {
        id: BackendSpec(
            id = id,
            platform = platform,
            libs = libs,
        ),
    }

# copybara:uncomment_begin(google-only)
# # APPLE COREAI
#
# def _AppleCoreAiSpec():
#     return {
#         "apple_coreai": BackendSpec(
#             id = "apple_coreai",
#             platform = "macos",
#             libs = [
#                 ("//litert/vendors/apple_coreai/dispatch:libLiteRtDispatch_AppleCoreAI_dylib", "DYLD_LIBRARY_PATH"),
#             ],
#             mh_devices = [{
#                 "host_os_version": "regex:(2[7-9]|[3-9][0-9])(\\..*)?",
#             }],
#             dispatch = "libLiteRtDispatch_AppleCoreAI_dylib",
#             python_aot_compiler = "//litert/ats/google:apple_coreai_aot_compile",
#         ),
#     }
#
# copybara:uncomment_end

# COMMON

def _Specs(name, platform = "android"):
    specs = (
        _QualcommSpec() |
        _QualcommSpec("V79") |
        _GoogleTensorSpec() |
        _MediatekSpec() |
        _IntelOpenVinoSpec(platform = platform) |
        _SamsungSpec() |
        _CpuSpec(platform = platform) |
        _GpuSpec() |
        _GpuSpec("metal", platform = "macos") |
        _GpuSpec("webgpu", platform = platform) |
        _ExampleSpec()
    )

    # copybara:uncomment_begin(google-only)
    # specs = specs | _AppleCoreAiSpec()
    #
    # copybara:uncomment_end
    return specs[name]

# Check if the backend maps to an NPU backend.
def is_npu_backend(name):
    return "qualcomm" in name or name in ["mediatek", "google_tensor", "intel_openvino", "samsung", "apple_coreai", "example"]

# Check if the backend maps to a GPU backend.
def is_gpu_backend(name):
    return name in ["gpu", "metal", "webgpu"]

# Get the libs for the given backend.
def get_libs(name, platform = "android"):
    return _Specs(name, platform = platform).libs

# Get the spec for the given backend.
def get_spec(name, platform = "android"):
    return _Specs(name, platform = platform)

def get_mh_device(name, soc_key = None, platform = "android"):
    """Gets the Mobile Harness device specification for a backend and optional SoC key.

    Args:
        name: Backend name (e.g. "qualcomm", "google_tensor", "mediatek").
        soc_key: Optional short SoC key (e.g. "sm8650", "g6", "mt6989").
        platform: Target OS platform (defaults to "android").

    Returns:
        A Mobile Harness device dimensions dict for the requested backend/SoC.
    """
    spec = _Specs(name, platform = platform)
    if soc_key != None and spec.soc_mh_devices:
        if soc_key not in spec.soc_mh_devices:
            fail("Unknown soc_key %r for backend %r; add it to soc_mh_devices (known: %s)" % (
                soc_key,
                name,
                sorted(spec.soc_mh_devices.keys()),
            ))
        return spec.soc_mh_devices[soc_key]
    return spec.default_mh_device

# Get the host libs for the given backend.
def get_host_libs(name, platform = "android"):
    return _Specs(name, platform = platform).host_libs

def dispatch_device_rlocation(backend_id, platform = "android"):
    """Returns the on-device dispatch library directory for a backend.

    Args:
        backend_id: Backend identifier (e.g. "qualcomm", "intel_openvino").
        platform: Target OS platform (defaults to "android").

    Returns:
        Directory path string suitable for `--dispatch_dir`.
    """
    spec = _Specs(backend_id, platform = platform)
    if platform == "windows":
        if spec.platform != "windows" or not spec.dispatch:
            fail("Backend %r does not define a Windows dispatch library." % backend_id)
        return "."
    return device_rlocation(spec.dispatch, True)

def plugin_device_rlocation(backend_id, platform = "android"):
    """Returns the on-device compiler plugin library directory for a backend.

    Args:
        backend_id: Backend identifier (e.g. "qualcomm", "intel_openvino").
        platform: Target OS platform (defaults to "android").

    Returns:
        Directory path string suitable for `--plugin_dir`.
    """
    spec = _Specs(backend_id, platform = platform)
    if platform == "windows":
        if spec.platform != "windows" or not spec.plugin:
            fail("Backend %r does not define a Windows plugin library." % backend_id)
        return "."
    return device_rlocation(spec.plugin, True)

# Get backend version suffix for target naming.
def version_target_suffix(backend_id):
    spec = _Specs(backend_id)
    return spec.version_target_suffix

# buildifier: disable=unnamed-macro
def split_dep_platform(
        prefix,
        targets,
        testonly,
        host_suffix = "_for_host",
        device_suffix = "_for_device",
        no_host = False,
        no_device = True,
        backend_id = "cpu"):
    """Forks the configuration of "targets" into builds for both the host and device.

    This function creates `platform_data` targets for both host (linux) and device (android)
    platforms, agnostic to the top-level config. For example, it can be used to build a
    `.so` library for both android & linux.

    Args:
        prefix: A prefix for the generated target names.
        targets: A single label or a list of labels to build for both platforms.
        testonly: Whether the generated targets are testonly.
        host_suffix: Suffix to append to host target names.
        device_suffix: Suffix to append to device target names.
        no_host: If True, do not generate host targets.
        no_device: If True, do not generate device targets.
        backend_id: The backend id, used to differentiate between different device platforms.

    Returns:
        A struct with two fields:
        - host: A list of labels for the generated host targets.
        - device: A list of labels for the generated device targets.
    """
    if "append" not in dir(targets):
        targets = [targets]

    host = []
    device = []

    for targ in targets:
        lab = Label(targ)
        host_name = prefix + "_" + lab.name + host_suffix
        device_name = prefix + "_" + lab.name + device_suffix

        if not no_host:
            host_platform = "//litert/integration_test:host"

            # copybara:uncomment_begin(google-only)
            # # Prebuilt QAIRT host libraries require GLIBC >= 2.34 rather than GRTE v5 (glibc 2.27).
            # host_platform = (
            # "//litert/integration_test:host_cots_linux" if "qualcomm" in backend_id else select({
            # "//litert:linux_aarch64": "//litert/integration_test:host_arm64",
            # "//conditions:default": host_platform,
            # })
            # )
            #
            # copybara:uncomment_end
            platform_data(
                name = host_name,
                target = targ,
                platform = host_platform,
                testonly = testonly,
            )
            host.append(":" + host_name)

        if not no_device:
            # Workaround to make sure we select the device_x86_64 platform for intel_openvino.
            device_platform = "//litert/integration_test:device_aarch64"
            if backend_id == "intel_openvino":
                device_platform = "//litert/integration_test:device_x86_64"
            else:
                # If bazel is invoked with '--config=android_x86_64' we need to build for x86_64
                # instead of aarch64.
                device_platform = select({
                    "//litert/integration_test:android_x86_64": "//litert/integration_test:device_x86_64",
                    "//conditions:default": "//litert/integration_test:device_aarch64",
                })
            platform_data(
                name = device_name,
                target = targ,
                platform = device_platform,
                testonly = testonly,
            )
            device.append(":" + device_name)

    return struct(host = host, device = device)

def _cc_import_files_impl(ctx):
    cc_info = ctx.attr.target[CcInfo]
    libs = []
    for linker_input in cc_info.linking_context.linker_inputs.to_list():
        for library in linker_input.libraries:
            if library.dynamic_library:
                libs.append(library.dynamic_library)
            elif library.interface_library:
                libs.append(library.interface_library)

    out_files = []
    for f in libs:
        out = ctx.actions.declare_file(f.basename)
        ctx.actions.run_shell(
            outputs = [out],
            inputs = [f],
            command = "cp -f '{}' '{}'".format(f.path, out.path),
            mnemonic = "CopyCcImportFile",
        )
        out_files.append(out)

    return [DefaultInfo(
        files = depset(out_files),
        runfiles = ctx.runfiles(files = out_files),
    )]

cc_import_files = rule(
    implementation = _cc_import_files_impl,
    attrs = {
        "target": attr.label(providers = [CcInfo]),
    },
)

# Extracts the Windows PE32+ binary from a cross-compiled cc_test target
# (whose DefaultInfo.files_to_run.executable is a Linux *_on_windows wrapper script).
def _windows_bin_only_impl(ctx):
    src_info = ctx.attr.src[DefaultInfo]
    src_exec = src_info.files_to_run.executable
    bins = [f for f in src_info.files.to_list() if f != src_exec]
    target_bin = bins[0] if bins else src_exec
    out = ctx.actions.declare_file(ctx.attr.name)
    ctx.actions.symlink(
        output = out,
        target_file = target_bin,
        is_executable = True,
    )
    return [DefaultInfo(files = depset([out]), runfiles = ctx.runfiles(files = [out]))]

windows_bin_only = rule(
    implementation = _windows_bin_only_impl,
    attrs = {
        "src": attr.label(mandatory = True),
    },
)
