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

"""
This module defines various macros which helps to execute a binary target on a device.
"""

# copybara:uncomment_begin(google-only)
# load("//devtools/build_cleaner/skylark:build_defs.bzl", "register_extension_info")
# load("//devtools/deviceinfra/api/builddefs/test:mobile_test.bzl", "mobile_test")
#
# copybara:uncomment_end
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("@rules_platform//platform_data:defs.bzl", "platform_data")
load("@rules_shell//shell:sh_test.bzl", "sh_test")
load("//litert/build_common:litert_build_defs.bzl", "absolute_label")
load("//litert/build_common:special_rule.bzl", "litert_android_linkopts")
load("//litert/build_common:ynnpack_platform_data.bzl", "ynnpack_platform_data")
load("//litert/integration_test:litert_device_common.bzl", "device_rlocation", "get_spec", "host_rlocation", "windows_bin_only", "windows_dlls")
load("//litert/integration_test:litert_device_script.bzl", "litert_device_script")

# copybara:uncomment_begin(google-only)
# load("//litert/integration_test/google:mobile_gtest.bzl", "android_device_gtest", "zip_flat_dir")
# load("//litert/vendors/apple_coreai/build_defs:xcode27_platform_data.bzl", "xcode27_platform_data")
# copybara:uncomment_end

# MISCELLANEOUS ####################################################################################

def hidden_test_tags():
    """
    Get tags to disable a test that is not expected to work on Forge.

    Returns:
        A list of tags to hide a test from various tools.
    """
    return [
        "no-remote-exec",
        "manual",
        "notap",
        "nobuilder",
        "no_oss",
        "local",
    ]

# MOBILE HARNESS WRAPPER ###########################################################################

# copybara:uncomment_begin(google-only)
#
# def _macos_dylib_collector_impl(ctx):
#     dylibs = [f for f in ctx.files.libs if f.basename.endswith(".dylib")]
#     out_files = []
#     for lib in dylibs:
#         out = ctx.actions.declare_file(ctx.attr.name + "/" + lib.basename)
#         args = ctx.actions.args()
#         args.add(lib)
#         args.add(out)
#         ctx.actions.run_shell(
#             outputs = [out],
#             inputs = [lib],
#             command = 'cp -fL "$1" "$2"',
#             arguments = [args],
#             mnemonic = "CopyMacosDylib",
#         )
#         out_files.append(out)
#
#     # platform_data requires an executable target.
#     executable = ctx.actions.declare_file(ctx.attr.name + ".sh")
#     ctx.actions.write(
#         output = executable,
#         content = "#!/bin/sh\n",
#         is_executable = True,
#     )
#     return [DefaultInfo(files = depset(out_files), executable = executable)]
#
# _macos_dylib_collector = rule(
#     implementation = _macos_dylib_collector_impl,
#     attrs = {
#         "libs": attr.label_list(allow_files = True),
#     },
#     executable = True,
# )
#
# def _macos_dylib_only_impl(ctx):
#     dylibs = [f for f in ctx.attr.src[DefaultInfo].files.to_list() if f.basename.endswith(".dylib")]
#     if not dylibs:
#         fail("No .dylib files produced by {}".format(ctx.attr.src.label))
#     return [DefaultInfo(files = depset(dylibs), runfiles = ctx.runfiles(files = dylibs))]
#
# _macos_dylib_only = rule(
#     implementation = _macos_dylib_only_impl,
#     attrs = {
#         "src": attr.label(mandatory = True),
#     },
# )
#
# def _litert_mh_exec(
#         name,
#         target,
#         run_as = "odml-device-lab",
#         data = [],
#         libs = [],
#         exec_args = [],
#         exec_env_vars = [],
#         dimensions = {},
#         platform = "android",
#         enable_ynnpack = False,
#         extra_models = [],
#         runtime_aot_models = False,
#         test_timeout_sec = None,
#         aot_models = None,
#         backend_id = "cpu"):
#     """Wraps the mobile harness "mobile_test" macro"""
#
#     effective_test_timeout_sec = (
#         test_timeout_sec if test_timeout_sec != None else (1800 if platform == "macos" else 3600)
#     )
#     if effective_test_timeout_sec <= 0:
#         fail("test_timeout_sec must be positive, got {}".format(effective_test_timeout_sec))
#
#     # Preserve the legacy 3600s job timeout for existing targets whose Guitar
#     # per_target_time_limit_secs defaults to 3600s; add the 1800s start timeout
#     # headroom when callers explicitly raise test_timeout_sec above 3600s.
#     effective_job_timeout_sec = (
#         effective_test_timeout_sec + 1800 if effective_test_timeout_sec > 3600 else 3600
#     )
#
#     if platform == "macos":
#         mac_bin_name = name + "_mac_bin"
#         mac_platform_data_rule = xcode27_platform_data if backend_id == "apple_coreai" else platform_data
#         mac_platform_data_rule(
#             name = mac_bin_name,
#             testonly = True,
#             platform = "@bazel_tools//tools:host_platform",
#             tags = hidden_test_tags(),
#             target = target,
#         )
#         mac_files = {
#             "client_plugin_jar": [
#                 "//litert/integration_test/google:extra_options_client_plugin_host_deploy.jar",
#             ],
#             "mac_bin": [":" + mac_bin_name],
#         }
#         mac_exec_args = list(exec_args)
#         if aot_models:
#             mac_files["aot_models"] = [aot_models]
#             mac_exec_args.append("--aot_models_dir=$$(aot_models)")
#         mac_extra_model_tags = []
#         for i, m in enumerate(data + extra_models):
#             tag = "extra_model_{}".format(i)
#             mac_files[tag] = [m]
#             mac_extra_model_tags.append("$$({})".format(tag))
#         if mac_extra_model_tags:
#             mac_exec_args.append("--extra_models={}".format(",".join(mac_extra_model_tags)))
#         mac_params = {
#             "options": " ".join(mac_exec_args).replace("\\'", "'"),
#         }
#         if libs:
#             mac_dylib_target = libs[0]
#             if backend_id == "apple_coreai":
#                 mac_dylib_name = name + "_mac_dylib"
#                 _macos_dylib_collector(
#                     name = mac_dylib_name + "_collector",
#                     testonly = True,
#                     libs = libs,
#                     tags = hidden_test_tags(),
#                 )
#                 xcode27_platform_data(
#                     name = mac_dylib_name + "_mac",
#                     testonly = True,
#                     platform = "@bazel_tools//tools:host_platform",
#                     tags = hidden_test_tags(),
#                     target = ":" + mac_dylib_name + "_collector",
#                 )
#                 _macos_dylib_only(
#                     name = mac_dylib_name,
#                     testonly = True,
#                     src = ":" + mac_dylib_name + "_mac",
#                     tags = hidden_test_tags(),
#                 )
#                 mac_dylib_target = ":" + mac_dylib_name
#             mac_files["accelerator_dylib"] = [mac_dylib_target]
#             mac_params["dyld_library_path"] = "$$(accelerator_dylib)"
#         mobile_test(
#             tags = hidden_test_tags(),
#             name = name,
#             size = "enormous",
#             dimensions = dimensions,
#             files = mac_files,
#             params = mac_params,
#             args = [
#                 "--run_as={}".format(run_as),
#                 "--allocation_exit_strategy=FAIL_FAST_NO_MATCH",
#                 "--test_timeout_sec={}".format(effective_test_timeout_sec),
#                 "--start_timeout_sec=1800",
#                 "--job_timeout_sec={}".format(effective_job_timeout_sec),
#             ],
#             device = "Mac",
#             driver = "AiEdgeMacModelEval",
#             visibility = [
#                 "//litert/integration_test:__subpackages__",
#                 "//litert/google:__subpackages__",
#             ],
#         )
#         return
#
#     if platform == "windows":
#         windows_bin_name = "{}_windows_bin.exe".format(name)
#         platform_data_rule = ynnpack_platform_data if enable_ynnpack else platform_data
#         platform_data_rule(
#             name = windows_bin_name + "_platform",
#             testonly = True,
#             platform = "INTERNAL_WINDOWS_PLATFORM",
#             tags = hidden_test_tags(),
#             target = target,
#         )
#         windows_bin_only(
#             name = windows_bin_name,
#             testonly = True,
#             tags = hidden_test_tags(),
#             src = ":" + windows_bin_name + "_platform",
#         )
#         windows_files = {
#             "client_plugin_jar": [
#                 "//litert/integration_test/google:extra_options_client_plugin_host_deploy.jar",
#             ],
#             "windows_bin": [":" + windows_bin_name],
#         }
#         if libs:
#             windows_libs_name = "{}_windows_libs".format(name)
#             windows_dlls(
#                 name = windows_libs_name,
#                 testonly = True,
#                 platform = "INTERNAL_WINDOWS_PLATFORM",
#                 tags = hidden_test_tags(),
#                 deps = libs,
#             )
#             windows_files["extra_files"] = [":" + windows_libs_name]
#
#         if aot_models and runtime_aot_models:
#             fail("aot_models and runtime_aot_models cannot both be set.")
#         if aot_models:
#             # Zip build-time AOT directories (e.g. 5k+ SingleOps .tflite files) so
#             # AiEdgeWindowsModelEval transfers one archive and extracts it into
#             # staged_dirs\aot_models via dir_tags.
#             aot_zip_name = "{}_aot_models_zip".format(name)
#             zip_flat_dir(
#                 name = aot_zip_name,
#                 testonly = True,
#                 src = aot_models,
#                 tags = hidden_test_tags(),
#             )
#             windows_files["aot_models"] = [":" + aot_zip_name]
#
#         # Strip bash quotes and caret-escape cmd.exe metacharacters for AiEdgeWindowsModelEval's cmd.exe /s /c "..." wrapper.
#         windows_exec_args = []
#         for arg in exec_args:
#             arg = arg.replace("\\'", "").replace("\"", "").replace("^", "^^")
#             for ch in ("&", "|", "<", ">", "(", ")"):
#                 arg = arg.replace(ch, "^" + ch)
#             windows_exec_args.append(arg)
#         if aot_models or runtime_aot_models:
#             windows_exec_args.append("--aot_models_dir=$$(aot_models)")
#         windows_extra_model_tags = []
#         for i, m in enumerate(data + extra_models):
#             tag = "extra_model_{}".format(i)
#             windows_files[tag] = [m]
#             windows_extra_model_tags.append("$$({})".format(tag))
#         if windows_extra_model_tags:
#             windows_exec_args.append("--extra_models={}".format(",".join(windows_extra_model_tags)))
#         windows_exec_args.append("2>&1")
#         windows_params = {
#             "options": " ".join(windows_exec_args),
#         }
#         if aot_models or runtime_aot_models:
#             windows_params["dir_tags"] = "aot_models"
#         mobile_test(
#             tags = hidden_test_tags(),
#             name = name,
#             size = "enormous",
#             dimensions = dimensions,
#             files = windows_files,
#             params = windows_params,
#             args = [
#                 "--run_as={}".format(run_as),
#                 "--allocation_exit_strategy=FAIL_FAST_NO_MATCH",
#                 "--test_timeout_sec={}".format(effective_test_timeout_sec),
#                 "--start_timeout_sec=1800",
#                 "--job_timeout_sec={}".format(effective_job_timeout_sec),
#             ],
#             device = "WindowsDevice",
#             driver = "AiEdgeWindowsModelEval",
#             visibility = [
#                 "//litert/integration_test:__subpackages__",
#                 "//litert/google:__subpackages__",
#             ],
#         )
#         return
#
#     android_device_gtest(
#         name = name,
#         bin = target,
#         device = dimensions,
#         data = data,
#         runfiles_prefix = None,
#         libs = libs,
#         extra_models = extra_models,
#         runtime_aot_models = runtime_aot_models,
#         exec_args = exec_args,
#         exec_env_vars = exec_env_vars,
#         run_as = run_as,
#         mh_args = [
#             "--allocation_exit_strategy=FAIL_FAST_NO_MATCH",
#             "--test_timeout_sec={}".format(effective_test_timeout_sec),
#             "--start_timeout_sec=1800",
#             "--job_timeout_sec={}".format(effective_job_timeout_sec),
#         ],
#         decorators = ["AndroidFilePusherDecorator"],
#         default_shared_pool = False,
#         tags = hidden_test_tags(),
#         visibility = [
#             "//litert/integration_test:__subpackages__",
#             "//litert/google:__subpackages__",
#         ],
#     )
#
# copybara:uncomment_end

# copybara:comment_begin(oss-only)

def _litert_mh_exec(**unused_kwargs):
    pass

# copybara:comment_end

# RUN ON DEVICE MACRO ##############################################################################

def litert_device_exec(
        name,
        target,
        backend_id = "cpu",
        platform = "android",
        enable_ynnpack = False,
        data = [],
        exec_args = [],
        remote_suffix = "",
        local_suffix = "_adb",
        model_providers = [],
        extra_models = [],
        runtime_aot_models = False,
        aot_models = None,
        dimensions = None,
        test_timeout_sec = None,
        testonly = True,
        tags = [],
        visibility = None):
    """
    Macro to execute a binary target on a device through adb.

    The output of this macro is an executable shell script that pushes all the necessary files to
    the device and executes the target with the given arguments and environment variables.

    Args:
        name: Name of the target.
        backend_id: The backend id to use for the test (e.g. QUALCOMM_ID, GOOGLE_TENSOR_ID).
        platform: Target OS platform ("android", "macos", or "windows").
        enable_ynnpack: Whether to cross-compile the Windows binary with YNNPACK enabled.
        target: The binary target to execute on device.
        data: List of data files to push to the device.
        exec_args: List of arguments to pass to the executable.
        remote_suffix: Suffix for the target runnin on device cloud if enabled.
        local_suffix: Suffix for the target that runs locally on physical device through adb.
        model_providers: A list of tools dependencies that return tflite models when called.
        extra_models: A list of extra .tflite model paths or targets to push to the device.
        runtime_aot_models: If True, configures the Mobile Harness target to push runtime-supplied
            `aot_models` files (e.g., via `--file_aot_models=...`) to the device.
        aot_models: Optional build-time compiled AOT model directory target passed via
            `--aot_models_dir` on non-Android platforms (e.g. macOS, Windows).
        dimensions: Optional Mobile Harness device dimensions dict or device target label string
            overriding backend default.
        test_timeout_sec: Optional per-test execution timeout in seconds for remote device runs
            (defaults to 1800 on macOS, 3600 otherwise). Values > 3600 also require --test_timeout
            for manual test runs (since size = "enormous" caps test execution at 3600s) or
            per_target_time_limit_secs in Guitar.
        testonly: Whether the target is testonly.
        tags: List of tags to apply to the generated targets.
        visibility: Target visibility for generated local targets.
    """
    backend = get_spec(backend_id, platform = platform)

    if local_suffix != None:
        local_name = name + local_suffix
        if platform == "macos":
            local_env = {}
            if backend.libs:
                lib_dir = host_rlocation(backend.libs[0], get_parent = True)
                local_env = {
                    "DYLD_LIBRARY_PATH": lib_dir,
                    "LITERT_RUNTIME_LIB_DIR": lib_dir,
                }
            local_args = ["./" + host_rlocation(target)] + [a.replace("\\'", "").replace("\"", "") for a in exec_args]
            local_data = [target] + backend.libs + data
            if aot_models:
                local_args.append("--aot_models_dir=./" + host_rlocation(aot_models))
                local_data.append(aot_models)
            sh_test(
                name = local_name,
                srcs = ["//litert/integration_test:host_exec.sh"],
                args = local_args,
                data = local_data,
                env = local_env,
                tags = [
                    "local",
                    "manual",
                ] + tags,
                target_compatible_with = [
                    "@platforms//os:macos",
                ],
                testonly = testonly,
                visibility = visibility,
            )
        elif platform != "windows":
            litert_device_script(
                name = local_name,
                data = data,
                bin = target,
                script = "//litert/integration_test:mobile_install.sh",
                exec_args = exec_args,
                model_providers = model_providers,
                testonly = testonly,
                backend_id = backend_id,
                tags = hidden_test_tags() + tags,
                visibility = visibility,
            )

    if remote_suffix != None:
        # Note model providers are not compatible with mobile harness.
        _litert_mh_exec(
            name = name + remote_suffix,
            target = target,
            run_as = backend.mh_user,
            data = data,
            libs = backend.libs,
            exec_args = exec_args,
            exec_env_vars = backend.env_paths,
            dimensions = dimensions if dimensions != None else backend.default_mh_device,
            platform = platform,
            enable_ynnpack = enable_ynnpack,
            extra_models = extra_models,
            runtime_aot_models = runtime_aot_models,
            test_timeout_sec = test_timeout_sec,
            aot_models = aot_models,
            backend_id = backend_id,
        )

def litert_device_test(
        name,
        srcs,
        deps,
        features = [],
        rule = cc_test,
        backend_id = "",
        data = [],
        exec_args = [],
        tags = [],
        linkopts = [],
        copts = [],
        **kwargs):
    """
    Syntactic sugar for the litert_device_exec macro.

    Creates a target to run internally given the srcs and deps (default cc_test).

    Args:
        name: Name of the target.
        srcs: The source files for the target to be generated.
        deps: The dependencies for the target to be generated.
        features: List of features to enable on the target to be generated.
        rule: The rule to use for the target to be generated.
        backend_id: The backend id to use for the test (e.g. QUALCOMM_ID, GOOGLE_TENSOR_ID).
        data: List of data files to push to the device and for the target to be generated.
        exec_args: List of arguments to pass to the executable.
        tags: List of tags to apply to the target to be generated.
        linkopts: List of linkopts to apply to the target to be generated.
        copts: List of copts to apply to the target to be generated.
        **kwargs: Additional keyword arguments forwarded to `rule`.
    """

    target = "_{}".format(name)

    rule(
        name = target,
        srcs = srcs,
        deps = deps,
        features = features,
        data = data,
        linkopts = litert_android_linkopts() + linkopts,
        copts = copts,
        tags = hidden_test_tags() + tags,
        **kwargs
    )

    litert_device_exec(
        name = name,
        target = absolute_label(":{}".format(target)),
        backend_id = backend_id,
        data = data,
        exec_args = exec_args,
        tags = tags,
    )

# copybara:uncomment_begin(google-only)
# register_extension_info(
#     extension = litert_device_test,
#     label_regex_map = {
#         "deps": "deps:_{extension_name}",
#     },
# )
# copybara:uncomment_end

def litert_integration_test(
        name,
        models,
        backend_id = "cpu",
        skips = [],
        tags = []):
    """
    Higher level macro that configures run_on_device or a mobile test to run with gen_device_test.

    Args:
        name: Name of the target.
        models: A single target that may contain model or many models in the same directory.
        backend_id: The backend to test against (see gen_device_test).
        skips: List of substrings of models to skip.
        tags: List of tags to apply to the generated targets.
    """

    backend = get_spec(backend_id)

    req_hardware = backend.id != "cpu" and backend.id != "gpu"

    # Accelerator option to pass to the compiled model api on device.
    hw_cfg = "npu" if req_hardware else backend.id

    skips_str = ",".join(skips)

    # Create CLI args for the gen_device_test binary on device.
    cli_args = [
        "--model_path={}".format(device_rlocation(models)),
        "--hw={}".format(hw_cfg),
        "--skips={}".format(skips_str),
    ]
    if backend.dispatch:
        cli_args.append("--dispatch_library_dir={}".format(device_rlocation(backend.dispatch, True)))
    if backend.plugin:
        cli_args.append("--compiler_library_dir={}".format(device_rlocation(backend.plugin, True)))

    data = [models]
    target = "//litert/integration_test:gen_device_test"

    litert_device_exec(
        name = name,
        target = target,
        backend_id = backend_id,
        data = data,
        exec_args = cli_args,
        tags = tags,
    )
