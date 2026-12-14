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

"""External versions of LiteRT build rules that differ outside of Google."""

load("@rules_cc//cc:cc_test.bzl", "cc_test")

def litert_friends():
    """Internal visibility for packages outside of LiteRT code location.

    Return the package group declaration for internal code locations that need
    visibility to all LiteRT APIs"""

    return ["public"]

def friends_of_litert_runtime_builtin_static():
    """Targets with access to litert_runtime_builtin_static target.

    Return the targets outside of the LiteRT code location that nevertheless have
    visibility into the internal `litert_runtime_builtin_static` target."""
    return []

def friends_of_google_tensor_compiler_plugin():
    """Targets with access to the google_tensor compiler_plugin target.

    Return the targets outside of the LiteRT code location that nevertheless have
    visibility into the internal `compiler_plugin` target."""
    return ["//ci/tools/python/wheel:__subpackages__"]

def gl_native_deps():
    """This is a no-op outside of Google."""
    return []

def gles_deps():
    """This is a no-op outside of Google."""
    return []

def gles_headers():
    """This is a no-op outside of Google."""
    return []

def gles_linkopts():
    return select({
        "//litert:android": [
            "-lGLESv3",
            "-lEGL",
        ],
        "//conditions:default": [],
    })

def litert_android_linkopts():
    return select({
        "//litert:litert_android_no_jni": ["-lnativewindow"],
        "//litert:android": ["-landroid"],
        "//conditions:default": [],
    })

def litert_platform_defines():
    """This is a no-op outside of Google."""
    return []

def litert_linkopts_unstripped():
    """Defines linker flags to reduce size of LiteRT binary without stripping symbols."""
    return select({
        "//litert:android": [
            "-latomic",
            "-Wl,--gc-sections",
            "-Wl,--as-needed",
            "-Wl,-z,max-page-size=16384",
        ],
        "//litert:macos": [],
        "//litert:ios": [],
        "//litert:windows": [],
        "//conditions:default": [
            "-Wl,--gc-sections",
            "-Wl,--as-needed",
        ],
    })

def litert_linkopts():
    """Defines linker flags to reduce size of LiteRT binary."""
    return select({
        "//litert:android": [
            "-Wl,-s",
            "-latomic",
            "-Wl,--gc-sections",
            "-Wl,--as-needed",
            "-Wl,-z,max-page-size=16384",
        ],
        "//litert:macos": [],
        "//litert:ios": [],
        "//litert:windows": [],
        "//conditions:default": [
            "-Wl,-s",
            "-Wl,--gc-sections",
            "-Wl,--as-needed",
        ],
    })

def litert_jni_linkopts():
    return select({
        "//litert:android": [
            "-Wl,-s",
            "-latomic",
            "-Wl,--gc-sections",
            "-Wl,--as-needed",
            "-Wl,-z,max-page-size=16384",
        ],
        "//conditions:default": [
            "-Wl,-s",
        ],
    })

def litert_linkopts_no_undefined():
    return select({
        "//litert:macos": ["-Wl,-undefined,error"],
        "//conditions:default": ["-Wl,--no-undefined"],
    })

def litert_metal_opts():
    return select({
        "//litert:ios": ["-ObjC++", "-fobjc-arc"],
        "//litert:macos": ["-ObjC++", "-fobjc-arc"],
        "//conditions:default": [],
    })

def litert_metal_linkopts():
    return select({
        "//litert:ios": ["-framework Metal"],
        "//litert:macos": ["-framework Metal"],
        "//conditions:default": [],
    })

def litert_metal_deps_without_gpu_environment():
    return []

def litert_metal_deps():
    return litert_metal_deps_without_gpu_environment() + select({
        "//litert:ios": ["//litert/runtime:metal_info"],
        "//litert:macos": ["//litert/runtime:metal_info"],
        "//conditions:default": [],
    })

# Dependencies for GPU accelerators for each platform.
def litert_gpu_accelerator_deps():
    return select({
        "//litert/build_common:android_gpu_enabled": [
            "//litert/runtime/accelerators/gpu:ml_drift_cl_gl_accelerator",
        ],
        "//conditions:default": [],
    })

# Prebuilt dependencies for GPU accelerators for each platform.
def litert_gpu_accelerator_prebuilts():
    return select({
        "//litert:linux_x86_64": [
            "@litert_prebuilts//:linux_x86_64/libLiteRtWebGpuAccelerator.so",  # copybara:comment
        ],
        "//litert:linux_aarch64": [
            "@litert_prebuilts//:linux_arm64/libLiteRtWebGpuAccelerator.so",  # copybara:comment
        ],
        "//litert:macos_arm64": [
            "@litert_prebuilts//:macos_arm64/libLiteRtMetalAccelerator.dylib",  # copybara:comment
        ],
        "//litert:ios_arm64": [
            "@litert_prebuilts//:ios_arm64/libLiteRtMetalAccelerator.dylib",  # copybara:comment
        ],
        "//litert:ios_sim_arm64": [
            "@litert_prebuilts//:ios_sim_arm64/libLiteRtMetalAccelerator.dylib",  # copybara:comment
        ],
        # `:windows_arm64` is a specialization of `:windows`, so it wins on ARM64.
        # Windows ARM64 builds the accelerator from source (with the same MSVC
        # toolchain as the rest of the build) instead of using a prebuilt.
        "//litert:windows_arm64": [
            "//litert/runtime/accelerators/gpu:ml_drift_webgpu_accelerator_dll",
        ],
        "//litert:windows": [
            "@litert_prebuilts//:windows_x86_64/libLiteRtWebGpuAccelerator.dll",  # copybara:comment
        ],
        "//litert:android_arm64": [
            "@litert_prebuilts//:android_arm64/libLiteRtClGlAccelerator.so",  # copybara:comment
        ],
        "//conditions:default": [],
    })

# `compatible_with` value to use for annotating certain build targets, specifically those that might
# form part of the header dependencies of litert_runtime_c_api.h.  In the internal build environment,
# whenever `compatible_with = get_compatible_with_portable()` is used on a build target, it MUST
# also be applied to ALL other targets that that target depends on.  However, this restriction is
# currently not enforced in the OSS build environment.  To minimize maintainence effort, this
# annotation should be used as sparingly as possible.
def get_compatible_with_portable():
    return None

def exclude_windows_target_compatible_with():
    """Target compatibility to mark shared libraries that conflict with cc_binary on Windows as incompatible.

    Return the target_compatible_with select block that excludes Windows."""
    return select({
        "//litert:windows": ["@platforms//:incompatible"],
        "//conditions:default": [],
    })

def exclude_wasm_target_compatible_with():
    """Target compatibility to mark shared libraries as incompatible with Emscripten/wasm.

    The Emscripten toolchain links through a wrapper that only knows how to emit
    `.js`/`.wasm` bundles, so it cannot produce a shared library. Wasm clients
    link the LiteRT runtime statically instead.

    Return the target_compatible_with select block that excludes Emscripten."""
    return select({
        "//litert:emscripten": ["@platforms//:incompatible"],
        "//conditions:default": [],
    })

def litert_jni_friends():
    """Internal visibility for direct clients of LiteRT JNI libraries.

    Return the package group declaration for internal code locations that use
    "litert/kotlin:litert_api_no_jni" and "litert/kotlin:litert_api_jni" libraries directly."""

    return []

def litert_sdk_friends():
    """Internal visibility for direct clients of LiteRT SDK files."""

    return []

def gms_litert_cc_test(
        name,
        deps,
        gms_deps = [],  # @unused
        requires_full_emulation = False,  # @unused
        **kwargs):
    """Alternative to cc_test for tests that could also be run against the LiteRT-in-Play-services native code.

    Generates a cc_test target with the specified <name>, that uses the default LiteRT runtime;
    may also generate additional test targets that test against different LiteRT environments.
    It also generates a <name_all> test_suite target that includes <name> plus all additional
    test targets that it generates.

    Args:
      name: (str) Name to use for the test.
      deps: (list of build targets) Dependencies. The deps provided should include,
        or depend on (perhaps indirectly), "//litert/cc:litert_environment_api".
        The deps provided should NOT include, or depend on (even indirectly),
        "//litert/cc:litert_environment"; this rule will add the appropriate
        environment implementation target automatically.
      gms_deps: (list of build targets) Dependencies needed only for LiteRT-in-Play-services tests (unused in OSS).
      requires_full_emulation: (Boolean) If set, it will force the test on fully emulated environment.
        Otherwise it will run under QEMU user mode emulation.
        This argument may be passed on to android_cc_test, but note the different default.
        (Unused in OSS.)
      **kwargs: other parameters are passed through to cc_test.
    """
    cc_test(
        name = name,
        deps = deps + [
            "//litert/cc:litert_environment",
        ],
        **kwargs
    )
    native.test_suite(
        name = name + "_all",
        tags = ["manual"],
        tests = [name],
    )

def litert_compiled_model_test_gms_deps():
    """Returns an empty list outside of Google."""
    return []
