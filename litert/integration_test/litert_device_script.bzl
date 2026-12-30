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

"""Template expansion that supports bazel variable resolution.."""

load("@rules_shell//shell:sh_binary.bzl", "sh_binary")
load("@rules_shell//shell:sh_library.bzl", "sh_library")
load("@rules_shell//shell:sh_test.bzl", "sh_test")
load("//litert/integration_test:litert_device_common.bzl", "get_spec", "split_dep_platform")

# copybara:uncomment_begin(google-only)
# load(
#     "//litert/integration_test/google:mobile_gtest.bzl",
#     "default_debian_sysroot",
#     "resolve_debian_sysroot",
# )
# copybara:uncomment_end

def _extract_binary(target):
    # cc_test case
    if RunEnvironmentInfo in target:
        environment = target[RunEnvironmentInfo].environment
        cc_test_binary = environment.get("CC_TEST_BINARY", None)
        if cc_test_binary:
            return cc_test_binary

    # cc_binary case
    file_to_run = target.files_to_run.executable
    if file_to_run:
        return file_to_run.short_path

    fail("Could not locate an executable file provided by the target, excpected cc_test or cc_binary.")

def _fmt_location(files):
    return "\"{}\"".format(" ".join([f.short_path for f in files]))

def _device_script_lib_impl(ctx):
    # TODO: The "for_{device/host}" ones are just a shell script that calls the actual thing with
    # "run_under", make the resolution here more robust. We have to grab the actual file
    # for the device case since that indirection won't work.

    forwarded_runfiles = []
    subs = ctx.actions.template_dict()

    for k, v in ctx.attr.subs.items():
        subs.add(k, v)

    if ctx.attr.host_bin:
        files = [f for f in ctx.attr.host_bin.files.to_list() if "for_host" in f.short_path]
        if len(files) != 1:
            fail("Should be only one output for single host_bin target built with platform data.")
        binary = _extract_binary(ctx.attr.host_bin)
        forwarded_runfiles.extend(ctx.attr.host_bin.files.to_list())
        subs.add("@@host_bin@@", "\"{}\"".format(binary))

    if ctx.attr.device_bin:
        files = [f for f in ctx.attr.device_bin.files.to_list() if "for_device" not in f.short_path]
        if len(files) != 1:
            fail("Should be only one output for single device_bin target built with platform data.")
        binary = files[0].short_path
        forwarded_runfiles.append(files[0])
        subs.add("@@device_bin@@", "\"{}\"".format(binary))

    host_libs = []
    for v in ctx.attr.host_libs:
        files = [f for f in v.files.to_list() if "for_host" not in f.short_path]
        if len(files) != 1:
            fail("Should be only one output for single host_lib target built with platform data.")
        forwarded_runfiles.extend(files)
        host_libs.extend(files)
    for v in ctx.attr.extra_host_libs:
        files = v.files.to_list()
        forwarded_runfiles.extend(files)
        host_libs.extend(files)
    subs.add("@@host_libs@@", _fmt_location(host_libs))

    device_libs = []
    for v in ctx.attr.device_libs:
        files = [f for f in v.files.to_list() if "for_device" not in f.short_path]
        if len(files) != 1:
            fail("Should be only one output for single device_lib target built with platform data.")
        forwarded_runfiles.extend(files)
        device_libs.extend(files)
    for v in ctx.attr.extra_device_libs:
        files = v.files.to_list()
        forwarded_runfiles.extend(files)
        device_libs.extend(files)
    subs.add("@@device_libs@@", _fmt_location(device_libs))

    model_providers = []
    for v in ctx.attr.model_providers:
        forwarded_runfiles.extend(v.files.to_list() + [v.files_to_run.executable])
        model_providers.append(_extract_binary(v))
    subs.add("@@model_providers@@", "\"{}\"".format(" ".join(model_providers)))

    data_files = []
    for v in ctx.attr.data:
        files = v.files.to_list()
        forwarded_runfiles.extend(files)
        data_files.extend(files)
    subs.add("@@data@@", _fmt_location(data_files))

    for v in ctx.attr.host_tools:
        forwarded_runfiles.extend(v.files.to_list())
        if v.files_to_run.executable:
            forwarded_runfiles.append(v.files_to_run.executable)

    if ctx.attr.python_aot_compiler:
        py_compiler = ctx.executable.python_aot_compiler
        forwarded_runfiles.extend(ctx.attr.python_aot_compiler.files.to_list())
        forwarded_runfiles.append(py_compiler)
        subs.add("@@python_aot_compiler@@", "\"{}\"".format(py_compiler.short_path))

    sysroot_files, loader = resolve_debian_sysroot(ctx)
    forwarded_runfiles.extend(sysroot_files)
    loader_short_path = loader.short_path if loader else ""
    loader_lib_dirs = depset([
        f.short_path.rsplit("/", 1)[0]
        for f in sysroot_files
        if "/" in f.short_path
    ]).to_list()
    subs.add("@@host_loader@@", "\"{}\"".format(loader_short_path))
    subs.add("@@host_loader_lib_dirs@@", "\"{}\"".format(":".join(loader_lib_dirs)))

    subs.add("@@exec_env_vars@@", "\"{}\"".format(" ".join(ctx.attr.exec_env_vars)))

    runfiles = ctx.runfiles(files = forwarded_runfiles)
    for target in (
        ([ctx.attr.host_bin] if ctx.attr.host_bin else []) +
        ([ctx.attr.python_aot_compiler] if ctx.attr.python_aot_compiler else []) +
        ctx.attr.host_libs +
        ctx.attr.extra_host_libs +
        ctx.attr.host_tools +
        ctx.attr.data +
        ctx.attr.model_providers
    ):
        runfiles = runfiles.merge(target[DefaultInfo].default_runfiles)

    ctx.actions.expand_template(
        template = ctx.file.template,
        output = ctx.outputs.out,
        computed_substitutions = subs,
        is_executable = ctx.attr.executable,
    )

    return [DefaultInfo(runfiles = runfiles)]

_device_script_lib = rule(
    implementation = _device_script_lib_impl,
    doc = """
    Expands a template shell script, substituting placeholders for host/device binaries,
    libraries, data files, and execution environment variables.

    This rule collects all necessary files (host/device binaries, libraries, and data)
    and makes them available in the runfiles of the generated target. The template
    can use placeholders like `@@host_bin@@`, `@@device_bin@@`, `@@host_libs@@`,
    `@@device_libs@@`, `@@data@@`, and `@@exec_env_vars@@`, which will be replaced
    with the appropriate paths or values.
    """,
    attrs = {
        "template": attr.label(
            mandatory = True,
            allow_single_file = True,
            doc = "The template shell file to expand.",
        ),
        "out": attr.output(
            mandatory = True,
            doc = "The destination of the expanded file.",
        ),
        "host_bin": attr.label(
            mandatory = False,
            default = None,
            executable = True,
            cfg = "target",
            doc = "The binary for host to package with the script.",
        ),
        "device_bin": attr.label(
            mandatory = False,
            default = None,
            executable = True,
            cfg = "target",
            doc = "The binary for device to package with the script.",
        ),
        "data": attr.label_list(
            mandatory = False,
            default = [],
            allow_files = True,
            doc = "The data files to package with the script.",
        ),
        "host_libs": attr.label_list(
            mandatory = False,
            default = [],
            allow_files = True,
            doc = "The buildable host shared libraries to package with the script (e.g. compiler plugins, dispatch libraries, etc.).",
        ),
        "extra_host_libs": attr.label_list(
            mandatory = False,
            default = [],
            allow_files = True,
            # copybara:uncomment_begin(google-only)
            # cfg = "exec",
            # copybara:uncomment_end
            doc = "The pre-compiled host shared libraries to package with the script (e.g. vendor sdk).",
        ),
        "host_tools": attr.label_list(
            mandatory = False,
            default = [],
            allow_files = True,
            # copybara:uncomment_begin(google-only)
            # cfg = "exec",
            # copybara:uncomment_end
            doc = "Additional host tool binaries to package with the script.",
        ),
        "debian_sysroot": attr.label(
            default = None,
            # copybara:uncomment_begin(google-only)
            # cfg = "exec",
            # copybara:uncomment_end
            doc = "Optional Debian glibc runtime sysroot for prebuilt COTS host libraries.",
        ),
        "device_libs": attr.label_list(
            mandatory = False,
            default = [],
            allow_files = True,
            doc = "The buildable device shared libraries to package with the script (e.g. compiler plugins, dispatch libraries, etc.).",
        ),
        "extra_device_libs": attr.label_list(
            mandatory = False,
            default = [],
            allow_files = True,
            doc = "The pre-compiled device shared libraries to package with the script (e.g. vendor sdk).",
        ),
        "exec_env_vars": attr.string_list(
            mandatory = False,
            default = [],
            doc = "The environment variables to set before executing the target.",
        ),
        "subs": attr.string_dict(
            mandatory = False,
            default = {},
            doc = "Other basic string substitutions to make in the template.",
        ),
        "executable": attr.bool(
            mandatory = False,
            default = False,
            doc = "Whether the output is executable.",
        ),
        "model_providers": attr.label_list(
            mandatory = False,
            default = [],
            allow_files = True,
            doc = "The model providers to call to get models.",
        ),
        "python_aot_compiler": attr.label(
            mandatory = False,
            default = None,
            executable = True,
            cfg = "exec",
            doc = "Optional Python batch AOT compiler executable for backends without a C++ compiler plugin.",
        ),
    },
)

def litert_device_script(
        name,
        script = None,
        bin = None,
        model_providers = [],
        data = [],
        testonly = True,
        exec_args = [],
        backend_id = "cpu",
        build_for_host = False,
        build_for_device = True,
        is_test = False,
        shard_count = None,
        size = None,
        tags = [],
        visibility = None):
    """Generates a shell script and runfiles for executing a binary on a device.

    This macro sets up a build environment to run a specified binary (`bin`) on a target device,
    potentially requiring different versions of the binary and libraries for the host and device.
    It packages necessary data, host-specific libraries, and device-specific libraries based on
    the provided `backend_id`.

    Args:
      name: The name of the generated sh_binary/sh_test target.
      script: The main shell script file to be executed.
      bin: The label of the binary target to be run. This binary will be built for both the host
           and the device platforms.
      model_providers: A list of tools dependencies that return tflite models when called.
      data: A list of additional data dependencies required by the script or binary.
      testonly: If True, the generated targets are marked as testonly.
      exec_args: A list of arguments to be passed to the final sh_binary/sh_test.
      backend_id: The identifier for the backend configuration (e.g., "cpu", "gpu").
                  Used to fetch backend-specific libraries and environment variables.
      build_for_host: If True, build the packaged deps for the host platform.
      build_for_device: If True, build the packaged deps for the device platform.
      is_test: If True, emit a sh_test instead of sh_binary.
      shard_count: Optional shard_count passed to sh_test when is_test is True.
      size: Optional test size (e.g. "large") passed to sh_test when is_test is True.
      tags: Additional Bazel tags for the generated rules.
      visibility: Target visibility.
    """

    if build_for_host and build_for_device:
        fail("Double split config not yet supported.")

    split_dep_kwargs = {"prefix": name, "testonly": testonly, "no_host": not build_for_host, "no_device": not build_for_device, "backend_id": backend_id}

    backend = get_spec(backend_id)
    bins = split_dep_platform(targets = bin, **split_dep_kwargs)

    buildable_libs = []
    extra_device_libs = []
    extra_host_libs = []
    python_aot_compiler = backend.python_aot_compiler if build_for_host else None

    if not python_aot_compiler:
        for lib in backend.libs:
            if backend.plugin and backend.plugin in lib:
                # Build the OpenVINO compiler plugin in the same exec configuration
                # as openvino_runtime in extra_host_libs so both sides of the C++
                # frontend/model ABI share one runtime build.
                target_libs = buildable_libs

                # copybara:uncomment_begin(google-only)
                # target_libs = extra_host_libs if (build_for_host and backend_id == "intel_openvino") else buildable_libs
                #
                # copybara:uncomment_end
                target_libs.append(lib)
            elif backend.dispatch and backend.dispatch in lib:
                buildable_libs.append(lib)
            elif "libLiteRt.so" in lib:
                buildable_libs.append(lib)
            else:
                extra_device_libs.append(lib)

    for lib in backend.host_libs:
        extra_host_libs.append(lib)

    libs = split_dep_platform(targets = buildable_libs, **split_dep_kwargs)

    _device_script_lib(
        name = name + "_lib_expanded",
        template = "//litert/integration_test:device_script_template.sh",
        out = name + "_lib.sh",
        host_bin = bins.host[0] if bins.host else None,
        device_bin = bins.device[0] if bins.device else None,
        data = data,
        host_libs = libs.host,
        device_libs = libs.device,
        extra_host_libs = extra_host_libs,
        extra_device_libs = extra_device_libs,
        host_tools = _default_host_tools(build_for_host),
        debian_sysroot = default_debian_sysroot(backend_id) if (build_for_host and not python_aot_compiler) else None,
        python_aot_compiler = python_aot_compiler,
        subs = {
            "@@remote_path_helper@@": "\"{}\"".format(_default_remote_path_helper()),
        },
        testonly = testonly,
        exec_env_vars = backend.env_paths,
        model_providers = model_providers,
        tags = tags,
        visibility = visibility,
    )

    sh_library(
        name = name + "_lib",
        srcs = [":" + name + "_lib_expanded"],
        deps = [
            "//litert/integration_test:device_script_common",
            # copybara:uncomment_begin(google-only)
            # "//litert/integration_test/google:remote_path_helper",
            # copybara:uncomment_end
        ],
        testonly = testonly,
        tags = tags,
        visibility = visibility,
    )

    script_rule = sh_test if is_test else sh_binary
    script_kwargs = {}
    if is_test and shard_count != None:
        script_kwargs["shard_count"] = shard_count
    if is_test and size != None:
        script_kwargs["size"] = size
    script_rule(
        name = name,
        srcs = [script],
        deps = [":" + name + "_lib"],
        testonly = testonly,
        args = exec_args,
        tags = tags,
        visibility = visibility,
        **script_kwargs
    )

# copybara:uncomment_begin(google-only)
# def _default_host_tools(build_for_host):
#     if build_for_host:
#         return ["//litert/integration_test/google:cns_models_helper"]
#     return []
#
# def _default_remote_path_helper():
#     return "third_party/odml/litert/litert/integration_test/google/remote_path_helper.sh"
#
# copybara:uncomment_end

# copybara:comment_begin(oss-only)
def _default_host_tools(_build_for_host):
    return []

def _default_remote_path_helper():
    return ""

def resolve_debian_sysroot(_ctx):
    return [], None

def default_debian_sysroot(_backend_id):
    return None

# copybara:comment_end

# Runs sharded host AOT compilation during the build to produce a directory of
# pre-compiled .tflite models that can be pushed to a device by mobile_test.
def _litert_aot_compile_impl(ctx):
    compile_bin = ctx.executable.host_bin
    out_dir = ctx.actions.declare_directory(ctx.label.name)
    num_shards = max(1, ctx.attr.shard_count)
    shard_dirs = [out_dir] if num_shards == 1 else [
        ctx.actions.declare_directory("{}_shard_{}".format(ctx.label.name, i))
        for i in range(num_shards)
    ]

    if ctx.attr.python_aot_compiler:
        py_compiler = ctx.executable.python_aot_compiler
        ats_args = []
        py_args = []
        for raw_arg in ctx.attr.exec_args:
            cleaned = raw_arg.replace("\\'", "").replace("\"", "").replace("'", "")
            if cleaned.startswith("--backend_option="):
                py_args.append("'{}'".format(cleaned))
            else:
                ats_args.append("'{}'".format(cleaned))
                if cleaned.startswith("--soc_model="):
                    py_args.append("'{}'".format(cleaned))
        ats_args_str = " ".join(ats_args)
        py_args_str = " ".join(py_args)
        inputs = depset(
            direct = ctx.files.data,
            transitive = [v[DefaultInfo].default_runfiles.files for v in ctx.attr.data],
        )
        tools = [
            ctx.attr.host_bin[DefaultInfo].files_to_run,
            ctx.attr.python_aot_compiler[DefaultInfo].files_to_run,
        ]
        for shard_idx, shard_dir in enumerate(shard_dirs):
            ctx.actions.run_shell(
                inputs = inputs,
                tools = tools,
                outputs = [shard_dir],
                command = """
                    set -e
                    raw_dir="$(mktemp -d)"
                    trap 'rm -rf "${{raw_dir}}"' EXIT
                    mkdir -p "{models_out}"
                    export TEST_TOTAL_SHARDS={total_shards}
                    export TEST_SHARD_INDEX={shard_idx}
                    "{compile_bin}" --dump_models_only=true --models_out="${{raw_dir}}" {ats_args_str}
                    "{py_compiler}" --input_dir="${{raw_dir}}" --output_dir="{models_out}" {py_args_str}
                """.format(
                    models_out = shard_dir.path,
                    total_shards = num_shards,
                    shard_idx = shard_idx,
                    compile_bin = compile_bin.path,
                    ats_args_str = ats_args_str,
                    py_compiler = py_compiler.path,
                    py_args_str = py_args_str,
                ),
                mnemonic = "LiteRtAotCompileShard",
                progress_message = "Compiling LiteRT AOT models ({} shard {}/{})".format(
                    ctx.label.name,
                    shard_idx + 1,
                    num_shards,
                ),
            )
    else:
        host_libs = ctx.files.host_libs
        plugin_dirs = [lib.dirname for lib in host_libs if "libLiteRtCompilerPlugin" in lib.basename]
        if not plugin_dirs:
            fail("No compiler plugin library found in host_libs.")

        sysroot_files, loader = resolve_debian_sysroot(ctx)
        runner_prefix = (
            "\"{}\" \"{}\"".format(loader.path, compile_bin.path) if loader else "\"{}\"".format(compile_bin.path)
        )

        inputs = depset(
            direct = [compile_bin] + host_libs + ctx.files.data + sysroot_files,
            transitive = [
                v[DefaultInfo].default_runfiles.files
                for v in [ctx.attr.host_bin] + ctx.attr.host_libs + ctx.attr.data
            ],
        )
        args_str = " ".join(["'{}'".format(a.replace("\\'", "").replace("\"", "").replace("'", "")) for a in ctx.attr.exec_args])
        link_path = ":".join(depset([f.dirname for f in host_libs + sysroot_files]).to_list())

        for shard_idx, shard_dir in enumerate(shard_dirs):
            # Note: `cp -rsf` symlinks generated exec-config outputs (e.g. LLVM/DIVE tools)
            # from `bazel-out/.../bin/<path>` to `./<path>` so subprocesses using
            # `GetRunfilesDir()` can locate them inside a non-test build action.
            ctx.actions.run_shell(
                inputs = inputs,
                outputs = [shard_dir],
                command = """
                    set -e
                    cp -rsf "$(pwd)/{exec_root}/." .
                    mkdir -p "{models_out}"
                    export LD_LIBRARY_PATH="{link_path}:${{LD_LIBRARY_PATH:-}}"
                    export TEST_TOTAL_SHARDS={total_shards}
                    export TEST_SHARD_INDEX={shard_idx}
                    {runner_prefix} --plugin_dir="{plugin_dir}" --models_out="{models_out}" {args_str}
                """.format(
                    exec_root = compile_bin.root.path,
                    models_out = shard_dir.path,
                    link_path = link_path,
                    total_shards = num_shards,
                    shard_idx = shard_idx,
                    runner_prefix = runner_prefix,
                    plugin_dir = plugin_dirs[0],
                    args_str = args_str,
                ),
                mnemonic = "LiteRtAotCompileShard",
                progress_message = "Compiling LiteRT AOT models ({} shard {}/{})".format(
                    ctx.label.name,
                    shard_idx + 1,
                    num_shards,
                ),
            )
    if num_shards > 1:
        ctx.actions.run_shell(
            inputs = shard_dirs,
            outputs = [out_dir],
            command = "mkdir -p '{out}' {dirs} && find {dirs} -maxdepth 1 -name '*.tflite' -exec sh -c 'out=\"$1\"; shift; cp \"$@\" \"$out/\"' _ '{out}' {{}} +".format(
                out = out_dir.path,
                dirs = " ".join(["'{}'".format(d.path) for d in shard_dirs]),
            ),
            mnemonic = "LiteRtAotMerge",
        )

    return [
        DefaultInfo(
            files = depset([out_dir]),
            runfiles = ctx.runfiles(files = [out_dir]),
        ),
    ]

_litert_aot_compile_rule = rule(
    implementation = _litert_aot_compile_impl,
    attrs = {
        "host_bin": attr.label(mandatory = True, executable = True, cfg = "exec"),
        "data": attr.label_list(default = [], allow_files = True),
        "host_libs": attr.label_list(default = [], allow_files = True, cfg = "exec"),
        "exec_args": attr.string_list(default = []),
        "shard_count": attr.int(default = 1),
        "python_aot_compiler": attr.label(default = None, executable = True, cfg = "exec"),
        "debian_sysroot": attr.label(
            default = None,
            # copybara:uncomment_begin(google-only)
            # cfg = "exec",
            # copybara:uncomment_end
        ),
    },
)

def litert_aot_compile(
        name,
        bin,
        backend_id,
        exec_args = [],
        data = [],
        shard_count = 1,
        testonly = True,
        tags = []):
    """Compiles ATS models AOT on the host during the build into an output directory.

    Args:
      name: Name of the generated directory output target.
      bin: Label of the host ATS compiler binary target.
      backend_id: Backend configuration identifier (e.g., "qualcomm", "google_tensor").
      exec_args: Command-line arguments passed to the host compiler binary.
      data: Additional data dependencies (such as input .tflite models).
      shard_count: Number of parallel build shards used to compile models.
      testonly: If True, marks the generated target as testonly.
      tags: Additional Bazel tags applied to the generated target.
    """
    backend = get_spec(backend_id)
    if backend.python_aot_compiler:
        host_libs = []
        debian_sysroot = None
    else:
        plugin_libs = [
            lib
            for lib in backend.libs
            if (backend.plugin and backend.plugin in lib) or
               (backend.dispatch and backend.dispatch in lib) or
               ("libLiteRt.so" in lib)
        ]
        host_libs = plugin_libs + list(backend.host_libs)
        debian_sysroot = default_debian_sysroot(backend_id)

    _litert_aot_compile_rule(
        name = name,
        host_bin = bin,
        host_libs = host_libs,
        data = data,
        exec_args = exec_args,
        shard_count = shard_count if shard_count != None else 1,
        python_aot_compiler = backend.python_aot_compiler,
        debian_sysroot = debian_sysroot,
        testonly = testonly,
        tags = tags,
    )

def make_model_provider_script(
        name,
        template,
        subs = {},
        host_tools = [],
        testonly = True,
        tags = [],
        visibility = None):
    """Generates a shell script and runfiles for providing models to litert_device_scripts.

    Args:
      name: The name of the generated sh_binary target.
      template: Label of the shell script template to expand.
      subs: Dictionary of template substitutions.
      host_tools: Additional host tool binaries to package with the provider script.
      testonly: If True, the generated targets are marked as testonly.
      tags: Optional list of Bazel tags applied to the generated targets.
      visibility: Target visibility.
    """
    _device_script_lib(
        name = name + "_expanded",
        template = template,
        out = name + ".sh",
        host_tools = host_tools,
        subs = subs,
        executable = True,
        tags = tags,
        visibility = visibility,
    )

    sh_binary(
        name = name,
        srcs = [":" + name + "_expanded"],
        data = [":" + name + "_expanded"],
        deps = ["//litert/integration_test:device_script_common"],
        testonly = testonly,
        tags = tags,
        visibility = visibility,
    )

def make_download_model_provider(name, url, testonly = True):
    """Generates a shell script and runfiles for downloading a model from a URL.

    This can be depended on by litert_device_scripts to add more models to the data dependencies.
    """
    make_model_provider_script(
        name = name,
        template = "//litert/integration_test:download_model_provider.sh",
        subs = {
            "@@url@@": url,
        },
        testonly = testonly,
    )

# copybara:uncomment_begin(google-only)
# def make_cns_pull_model_provider(name, cns_path, testonly = True):
#     """Generates a shell script and runfiles for downloading a model(s) from a CNS path.
#
#     This can be depended on by litert_device_scripts to add more models to the data dependencies.
#     Args:
#       name: The name of the generated sh_binary target.
#       cns_path: The CNS path to download the model(s) from. Can be a file or a directory. If a
#                 directory, all .tflite files in the directory will be downloaded.
#       testonly: If True, the generated targets are marked as testonly.
#     """
#
#     _device_script_lib(
#         name = name + "_expanded",
#         template = "//litert/integration_test:cns_pull_model_provider.sh",
#         out = name + ".sh",
#         subs = {
#             "@@cns_path@@": cns_path,
#         },
#         executable = True,
#     )
#
#     sh_binary(
#         name = name,
#         srcs = [":" + name + "_expanded"],
#         testonly = testonly,
#     )
#
# copybara:uncomment_end
