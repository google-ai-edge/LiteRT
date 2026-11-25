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

"""Open-source CUDA build rules backed by a local CUDA toolkit."""

# The GPUs that the kernels are compiled for. The archive holds one copy of
# every kernel per target, so each platform lists only the GPUs it runs on:
# sm_86 for the RTX 30 series and, with no target of their own here, the RTX 40
# series, sm_120 for the RTX 50 series, and sm_121 for the GPU of Windows ARM64
# PCs. There is no PTX copy for the driver to compile: it needs a driver as new
# as the toolkit, and it leaves out the code that is written for compute
# capability 9.0 and later.
_SM_86_GENCODE = "-gencode=arch=compute_80,code=sm_86"
_SM_120_GENCODE = "-gencode=arch=compute_120,code=sm_120"
_SM_121_GENCODE = "-gencode=arch=compute_121,code=sm_121"

# Linux ARM64 keeps the Jetson Orin target and the PTX copy.
_LINUX_ARM64_GENCODE = "-gencode=arch=compute_80,code=sm_87 -gencode=arch=compute_80,code=compute_80"

def cuda_library(name, srcs, hdrs = [], deps = [], linkstatic = True, **kwargs):
    """Builds CUDA sources into one static archive.

    Args:
      name: Bazel target name.
      srcs: CUDA source labels.
      hdrs: Header labels needed while compiling the sources.
      deps: Additional tool dependencies for the CUDA action.
      linkstatic: Must be true because the output is a static archive.
      **kwargs: Additional attributes forwarded to the generated rule.
    """
    if not linkstatic:
        fail("cuda_library only supports linkstatic = True")
    archive = "lib%s.a" % name
    source_locations = " ".join(["$(location %s)" % src for src in srcs])
    native.genrule(
        name = name,
        srcs = srcs + hdrs,
        outs = [archive],
        # nvcc compiles the host side of each source with the C++ compiler of
        # the target platform, and sets up the environment of that compiler
        # itself. So a Windows ARM64 archive comes out of the x86_64 nvcc when
        # the build cross-compiles.
        cmd_bat = " ".join([
            "$(execpath @local_cuda//:bin/nvcc.exe) --lib -std=c++17 -O3 -Xcompiler=/MD -Xcompiler=/EHsc",
            "-ccbin \"$(CC)\"",
        ]) + " " + select({
            "@local_cuda//:windows_arm64": _SM_121_GENCODE,
            "//conditions:default": _SM_86_GENCODE + " " + _SM_120_GENCODE,
        }) + " " + " ".join([
            "-I. -Iexternal/litert -Iexternal/local_cuda/include",
            source_locations,
            '-o "$@"',
        ]),
        cmd = "NVCC=\"$$(readlink -f $(execpath @local_cuda//:bin/nvcc))\"; ARCH_FLAGS=\"" + select({
            "@platforms//cpu:x86_64": _SM_86_GENCODE,
            "//conditions:default": _LINUX_ARM64_GENCODE,
        }) + "\"; " + " ".join([
            # An older toolkit does not know sm_120.
            "case \"$$($$NVCC --list-gpu-code)\" in *sm_120*) ARCH_FLAGS=\"$$ARCH_FLAGS " + _SM_120_GENCODE + "\" ;; esac;",
            "\"$$NVCC\" --lib -std=c++17 -O3 -Xcompiler=-fPIC $$ARCH_FLAGS",
            "-I. -Iexternal/local_cuda/include",
            source_locations,
            "-o $@",
        ]),
        toolchains = ["@bazel_tools//tools/cpp:current_cc_toolchain"],
        tools = deps + [
            "@local_cuda//:headers",
            "@local_cuda//:nvcc_tools",
        ] + select({"@platforms//os:windows": ["@local_cuda//:bin/nvcc.exe"], "//conditions:default": ["@local_cuda//:bin/nvcc"]}),
        **kwargs
    )
