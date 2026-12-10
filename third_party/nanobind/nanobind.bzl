# Copyright 2026 Google LLC.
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

"""WORKSPACE-compatible nanobind_extension macro for LiteRT OSS builds."""

load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_python//python:py_library.bzl", "py_library")

def nanobind_extension(
        name,
        srcs,
        deps = [],
        copts = [],
        linkopts = [],
        features = [],
        module_name = None,
        visibility = None,
        **kwargs):
    """Builds a statically-linked nanobind Python extension (.so).

    Exports only `PyInit_*` so dead MLIR/LLVM/StableHLO code can be stripped
    by the linker (`--gc-sections` on Linux, `-dead_strip` on macOS). Currently
    targets Linux and macOS (`.so` extension naming).

    Args:
      name: Name of the extension target (emits `<name>.so` and a `py_library`).
      srcs: C++ source files implementing the nanobind module.
      deps: Additional Bazel library dependencies.
      copts: Additional C++ compiler options.
      linkopts: Additional linker options.
      features: Bazel C++ toolchain features passed to `cc_binary`.
      module_name: Optional Python module name (defaults to `name`).
      visibility: Bazel visibility for the generated targets.
      **kwargs: Additional keyword arguments forwarded to `cc_binary`.
    """
    export_name = module_name or name
    so_name = name + ".so"
    lds = "//ci/tools/python/wheel:export_litert_compiler.lds"

    cc_binary(
        name = so_name,
        srcs = srcs,
        copts = select({
            "@platforms//os:windows": ["/EHsc"],
            "//conditions:default": [
                "-fexceptions",
                "-fvisibility=hidden",
            ],
        }) + copts,
        features = features,
        linkopts = select({
            "@platforms//os:macos": [
                "-Wl,-undefined,dynamic_lookup",
                "-Wl,-exported_symbol,_PyInit_" + export_name,
                "-Wl,-dead_strip",
            ],
            "@platforms//os:windows": [],
            "//conditions:default": [
                "-Wl,--version-script,$(execpath " + lds + ")",
                "-Wl,--gc-sections",
                "-Wl,--exclude-libs,ALL",
            ],
        }) + linkopts,
        linkshared = True,
        additional_linker_inputs = select({
            "@platforms//os:macos": [],
            "@platforms//os:windows": [],
            "//conditions:default": [lds],
        }),
        visibility = visibility,
        deps = deps + [
            "@local_config_python//:python_headers",
            "@nanobind//:nanobind",
        ],
        **kwargs
    )

    py_library(
        name = name,
        data = [":" + so_name],
        visibility = visibility,
    )
