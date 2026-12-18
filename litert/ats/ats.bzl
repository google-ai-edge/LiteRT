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
Macros to define pre-configured ATS test suites and run through the litert_device* macros.
"""

load("//litert/integration_test:litert_device.bzl", "hidden_test_tags", "litert_device_exec")
load("//litert/integration_test:litert_device_common.bzl", "device_rlocation", "dispatch_device_rlocation", "get_mh_device", "host_rlocation", "is_gpu_backend", "is_npu_backend", "plugin_device_rlocation", "version_target_suffix")
load(
    "//litert/integration_test:litert_device_script.bzl",
    "litert_aot_compile",
    "litert_device_script",
    "make_download_model_provider",
)

# copybara:uncomment_begin(google-only)
# load("//litert/integration_test/google:cns_models.bzl", "make_cns_pull_model_provider")
# copybara:uncomment_end

def _make_ats_args(init = [], **kwargs):
    def _fmt_re(re):
        if len(re) == 1:
            return re[0]
        return "\\'({})\\'".format("|".join(re))

    extra_flags = kwargs.get("extra_flags", [])
    exec_args = [
        "--quiet=false",
    ] + extra_flags + init

    backend = kwargs.get("backend", "cpu")
    if is_npu_backend(backend):
        backend_flag = "npu"
    elif is_gpu_backend(backend):
        backend_flag = "gpu"
    else:
        backend_flag = backend
    exec_args.append("--backend={}".format(backend_flag))

    dont_register = kwargs.get("dont_register", [])
    if dont_register:
        exec_args.append(
            "--dont_register={}".format(_fmt_re(dont_register)),
        )

    do_register = kwargs.get("do_register", [])
    if do_register:
        exec_args.append(
            "--do_register={}".format(_fmt_re(do_register)),
        )

    param_seeds = kwargs.get("param_seeds", {})
    if param_seeds:
        exec_args.append(
            "--seeds=\"{}\"".format(",".join(["{}:{}".format(k, v) for k, v in param_seeds.items()])),
        )
    return exec_args

# copybara:uncomment_begin(google-only)
# def _make_cns_provider(name, cns_models, tags = []):
#     make_cns_pull_model_provider(name = name, cns_paths = cns_models, tags = tags)
#     return ":" + name
#
# copybara:uncomment_end

# copybara:comment_begin(oss-only)
def _make_cns_provider(*_args, **_kwargs):
    return None

# copybara:comment_end

def _filter_cns_models(cns_models, dont_register):
    """Conservatively pre-filters exact-basename excluded .tflite models from a CNS list.

    This avoids staging or pushing models known to be excluded; `--dont_register`
    remains the runtime regex source of truth for pattern-based exclusions.
    """
    if not cns_models or not dont_register:
        return cns_models
    excluded_files = {pattern + ".tflite": True for pattern in dont_register}
    return [
        m
        for m in cns_models
        if not (m.endswith(".tflite") and m.rsplit("/", 1)[-1] in excluded_files)
    ]

def _resolve_extra_models(name, extra_models, create_cns_provider = True):
    """Resolves `extra_models` into data deps, model providers, and runtime paths."""
    model_providers = []
    data = []
    cns_models = []

    # Resolved runtime filesystem paths passed via `--extra_models=...` to the `ats`
    # binary on the target device (JIT) or host workstation (AOT), whereas `extra_models`
    # holds the input Bazel labels, CNS source paths, or `.tar.gz` download URLs.
    device_paths = []
    host_paths = []

    if extra_models:
        cns_models = [m for m in extra_models if m.startswith("/") and not m.startswith("//")]
        url_models = [m for m in extra_models if m.startswith("http://") or m.startswith("https://")]
        label_models = [m for m in extra_models if m not in cns_models and m not in url_models]

        num_source_types = (1 if cns_models else 0) + (1 if url_models else 0) + (1 if label_models else 0)
        if num_source_types > 1:
            fail("extra_models cannot mix CNS paths, download URLs (http(s)://...), and Bazel labels in the same target.")

        # Resolve Bazel target labels (e.g. `//path/to:model.tflite` or filegroups) to their
        # staged runfiles paths on the device and host (using the exact file path for
        # `.tflite` targets and the parent directory for filegroups), deduplicating paths.
        if label_models:
            data = label_models
            for m in label_models:
                get_parent = not m.endswith(".tflite")
                dev_loc = device_rlocation(m, get_parent = get_parent)
                if dev_loc not in device_paths:
                    device_paths.append(dev_loc)
                host_loc = host_rlocation(m, get_parent = get_parent)
                if host_loc not in host_paths:
                    host_paths.append(host_loc)

        for i, url in enumerate(url_models):
            url_provider_name = "{}_download_models_provider_{}".format(name, i)
            make_download_model_provider(
                name = url_provider_name,
                url = url,
            )
            model_providers.append(":" + url_provider_name)

        if cns_models:
            if create_cns_provider:
                cns_provider = _make_cns_provider(
                    name = name + "_cns_models_provider",
                    cns_models = cns_models,
                )
                if cns_provider:
                    model_providers.append(cns_provider)
            for m in cns_models:
                if not m.endswith(".tflite"):
                    cns_dir_name = m.rstrip("/").rsplit("/", 1)[-1]
                    dev_dir = "/data/local/tmp/runfiles/user/tmp/litert_extras/" + cns_dir_name
                    if dev_dir not in device_paths:
                        device_paths.append(dev_dir)

    if model_providers or cns_models:
        device_paths.append("/data/local/tmp/runfiles/user/tmp/litert_extras")

    return struct(
        data = data,
        model_providers = model_providers,
        cns_models = cns_models,
        device_paths = device_paths,
        host_paths = host_paths,
    )

def litert_define_ats(
        backend,
        name,
        mode = "jit",
        dont_register = [],
        do_register = [],
        param_seeds = {},
        extra_flags = [],
        extra_models = [],
        soc_models = {},
        soc_dont_register = {},
        platform = "android",
        aot_shard_count = None,
        aot_tags = [],
        test_timeout_sec = None):
    """Defines a pre-configured ATS test suite.

    Args:
      name: The name of the test suite.
      backend: The backend to use for the test suite.
      mode: Execution mode ("jit", "compile_only", or "aot").
      dont_register: A list of regular expressions for tests that should not be
          registered.
      do_register: A list of regular expressions for tests that should be registered
          (non-matching tests are omitted from registration entirely).
      param_seeds: A dictionary of parameter seeds for the test suite.
      extra_flags: A list of extra flags to pass to the test suite.
      extra_models: A list of labels to directories or files containing .tflite models,
          CNS paths to .tflite models, or .tar.gz URLs (https://...) to
          download .tflite models from. Cannot mix source types.
      soc_models: Optional dictionary mapping a short SoC key (e.g. "g4") to its
          `--soc_model` value (e.g. "Tensor_G4") for multi-SoC target generation.
      soc_dont_register: Optional dictionary mapping a short SoC key to a list of
          extra regular expressions to exclude on that SoC across all modes.
      platform: Target OS platform ("android", "macos", or "windows").
      aot_shard_count: Optional shard_count for the host compile-only sh_test target
          or host AOT compilation shards.
      aot_tags: Additional tags for the host compile-only sh_test target.
      test_timeout_sec: Optional per-test execution timeout in seconds for remote
          device runs (defaults to 1800 on macOS, 3600 otherwise). Values > 3600
          also require --test_timeout for manual test runs or
          per_target_time_limit_secs in Guitar.
    """
    if mode not in ("jit", "compile_only", "aot"):
        fail("Unsupported mode: {}".format(mode))

    for f in extra_flags:
        if f.startswith("--soc_model="):
            fail("Use soc_models = {...} instead of passing --soc_model in extra_flags.")

    if "append" not in dir(backend):
        backend = [backend]

    mode_tail = ""
    prefix = name
    for suffix in ("_compile_ats", "_jit_ats", "_aot_ats", "_ats"):
        if name.endswith(suffix):
            prefix = name[:-len(suffix)]
            mode_tail = suffix
            break

    resolved_models = _resolve_extra_models(
        name,
        extra_models,
        create_cns_provider = (mode == "jit"),
    )

    for b in backend:
        if mode == "jit" and b == "apple_coreai":
            fail("apple_coreai does not support on-device JIT compilation; use mode = 'compile_only' or 'aot'.")

        # TODO: Unify local workdir paths for scripting.
        version_suffix = "_" + version_target_suffix(b) if version_target_suffix(b) else ""

        init_run_args = []
        if platform not in ("macos", "windows") and resolved_models.device_paths:
            init_run_args.append("--extra_models={}".format(",".join(resolved_models.device_paths)))

        if is_npu_backend(b) and platform != "macos":
            init_run_args += [
                "--dispatch_dir=\"{}\"".format(dispatch_device_rlocation(b, platform = platform)),
                "--plugin_dir=\"{}\"".format(plugin_device_rlocation(b, platform = platform)),
            ]

        init_compile_args = ["--compile_mode=true"]
        if resolved_models.host_paths:
            init_compile_args.append("--extra_models={}".format(",".join(resolved_models.host_paths)))

        compile_only_tags = [
            "noasan",
            "nomsan",
            "nosan",
            "notsan",
        ] + aot_tags

        soc_entries = soc_models.items() if soc_models else [(None, None)]

        for soc_key, soc_val in soc_entries:
            target_name = ("{}_{}{}".format(prefix, soc_key, mode_tail) if soc_key != None else name) + version_suffix
            effective_dont_register = dont_register + (soc_dont_register.get(soc_key, []) if soc_key != None else [])
            soc_extra_flags = (
                extra_flags + ["--soc_model={}".format(soc_val)] if soc_val != None else extra_flags
            )

            if mode == "jit":
                run_args = _make_ats_args(
                    init = init_run_args,
                    backend = b,
                    dont_register = effective_dont_register,
                    do_register = do_register,
                    param_seeds = param_seeds,
                    extra_flags = soc_extra_flags,
                )
                litert_device_exec(
                    name = target_name,
                    target = "//litert/ats:ats",
                    remote_suffix = "_remote",
                    local_suffix = "",
                    exec_args = run_args,
                    backend_id = b,
                    platform = platform,
                    enable_ynnpack = "--enable_ynnpack=true" in extra_flags,
                    model_providers = resolved_models.model_providers,
                    extra_models = resolved_models.cns_models,
                    data = resolved_models.data,
                    dimensions = get_mh_device(b, soc_key, platform = platform),
                    test_timeout_sec = test_timeout_sec,
                )
            elif mode == "compile_only":
                compile_model_providers = list(resolved_models.model_providers)
                filtered_cns_models = _filter_cns_models(resolved_models.cns_models, effective_dont_register)
                if filtered_cns_models:
                    cns_provider = _make_cns_provider(
                        name = target_name + "_cns_models_provider",
                        cns_models = filtered_cns_models,
                        tags = compile_only_tags,
                    )
                    if cns_provider:
                        compile_model_providers.append(cns_provider)
                compile_args = _make_ats_args(
                    init = init_compile_args,
                    backend = b,
                    dont_register = effective_dont_register,
                    do_register = do_register,
                    param_seeds = param_seeds,
                    extra_flags = soc_extra_flags,
                )
                litert_device_script(
                    name = target_name,
                    script = "//litert/ats:ats_aot.sh",
                    bin = "//litert/ats:ats",
                    backend_id = b,
                    exec_args = compile_args,
                    build_for_host = True,
                    build_for_device = False,
                    model_providers = compile_model_providers,
                    data = resolved_models.data,
                    is_test = True,
                    shard_count = aot_shard_count,
                    size = "large",
                    tags = compile_only_tags,
                )
            elif mode == "aot":
                if not is_npu_backend(b):
                    fail("mode = 'aot' is only supported for NPU backends.")
                if resolved_models.model_providers:
                    fail("mode = 'aot' does not support URL model providers in extra_models.")
                aot_models = None
                if resolved_models.cns_models:
                    if platform == "macos":
                        fail("mode = 'aot' on macOS does not yet support CNS extra_models.")
                    aot_models_dir = None if platform == "windows" else "/data/local/tmp/runfiles/user/tmp/litert_aot_models"
                    aot_extra_models = _filter_cns_models(resolved_models.cns_models, effective_dont_register)
                    aot_data = resolved_models.data
                    aot_local_suffix = None
                    runtime_aot_models = True
                else:
                    compile_args = _make_ats_args(
                        init = init_compile_args,
                        backend = b,
                        dont_register = effective_dont_register,
                        do_register = do_register,
                        param_seeds = param_seeds,
                        extra_flags = soc_extra_flags,
                    )
                    aot_models_target = target_name + "_models"
                    litert_aot_compile(
                        name = aot_models_target,
                        bin = "//litert/ats:ats",
                        backend_id = b,
                        exec_args = compile_args,
                        data = resolved_models.data,
                        shard_count = aot_shard_count if aot_shard_count != None else 1,
                        tags = hidden_test_tags() + compile_only_tags,
                    )
                    aot_extra_models = []
                    aot_local_suffix = None if platform == "windows" else ""
                    runtime_aot_models = False
                    if platform in ("macos", "windows"):
                        aot_models_dir = None
                        aot_models = ":" + aot_models_target
                        aot_data = resolved_models.data
                    else:
                        aot_models_dir = device_rlocation(":" + aot_models_target)
                        aot_data = resolved_models.data + [":" + aot_models_target]

                init_aot_run_args = []
                if platform != "macos":
                    init_aot_run_args.append(
                        "--dispatch_dir=\"{}\"".format(dispatch_device_rlocation(b, platform = platform)),
                    )
                if aot_models_dir != None:
                    init_aot_run_args.append("--aot_models_dir=\"{}\"".format(aot_models_dir))
                if platform not in ("macos", "windows") and resolved_models.device_paths:
                    init_aot_run_args.append("--extra_models={}".format(",".join(resolved_models.device_paths)))

                aot_run_extra_flags = [
                    f
                    for f in soc_extra_flags
                    if not f.startswith("--backend_option=")
                ]
                aot_run_args = _make_ats_args(
                    init = init_aot_run_args,
                    backend = b,
                    dont_register = effective_dont_register,
                    do_register = do_register,
                    param_seeds = param_seeds,
                    extra_flags = aot_run_extra_flags,
                )

                litert_device_exec(
                    name = target_name,
                    target = "//litert/ats:ats",
                    remote_suffix = "_remote",
                    local_suffix = aot_local_suffix,
                    exec_args = aot_run_args,
                    backend_id = b,
                    platform = platform,
                    enable_ynnpack = "--enable_ynnpack=true" in extra_flags,
                    model_providers = resolved_models.model_providers,
                    extra_models = aot_extra_models,
                    runtime_aot_models = runtime_aot_models,
                    aot_models = aot_models,
                    data = aot_data,
                    dimensions = get_mh_device(b, soc_key, platform = platform),
                    test_timeout_sec = test_timeout_sec,
                )

        if mode == "compile_only" and soc_models:
            native.test_suite(
                name = name + version_suffix,
                tests = [
                    ":{}_{}{}{}".format(prefix, soc_key, mode_tail, version_suffix)
                    for soc_key in soc_models
                ],
                tags = compile_only_tags,
            )
