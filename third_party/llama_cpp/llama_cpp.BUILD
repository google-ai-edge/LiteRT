# Copyright 2026 The Google AI Edge Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Bazel build rules for ggml/GGUF from upstream llama.cpp (CPU-only).

load("@rules_cc//cc:cc_library.bzl", "cc_library")

package(default_visibility = ["//visibility:public"])

licenses(["notice"])

exports_files(["LICENSE"])

genrule(
    name = "ggml_version_h",
    outs = ["ggml/src/ggml-version.h"],
    cmd = """cat > $@ <<'EOF'
#ifndef GGML_VERSION_H
#define GGML_VERSION_H
#define GGML_VERSION "1.0.0"
#define GGML_COMMIT "b1b770d90d94cad9e9ea5b993bdbc383a522fb28"
#endif
EOF""",
)

_COPTS = select({
    "@platforms//os:windows": [],
    "//conditions:default": [
        "-fexceptions",
        "-include",
        "errno.h",
        "-include",
        "stdlib.h",
        "-Wno-non-virtual-dtor",
        "-Wno-implicit-fallthrough",
        "-Wno-vla",
    ],
}) + select({
    "@platforms//cpu:armv7": ["-U__ARM_NEON"],
    "//conditions:default": [],
})

cc_library(
    name = "ggml",
    srcs = glob([
        "ggml/src/*.c",
        "ggml/src/*.cpp",
        "ggml/src/ggml-cpu/*.c",
        "ggml/src/ggml-cpu/*.cpp",
        "ggml/src/ggml-cpu/amx/*.cpp",
        "ggml/src/ggml-cpu/llamafile/*.cpp",
        "ggml/src/ggml-cpu/tiled/*.cpp",
    ]) + select({
        "@platforms//cpu:x86_64": glob([
            "ggml/src/ggml-cpu/arch/x86/*.c",
            "ggml/src/ggml-cpu/arch/x86/*.cpp",
        ]),
        "@platforms//cpu:x86_32": glob([
            "ggml/src/ggml-cpu/arch/x86/*.c",
            "ggml/src/ggml-cpu/arch/x86/*.cpp",
        ]),
        "@platforms//cpu:aarch64": glob([
            "ggml/src/ggml-cpu/arch/arm/*.c",
            "ggml/src/ggml-cpu/arch/arm/*.cpp",
        ]),
        "@platforms//cpu:armv7": glob([
            "ggml/src/ggml-cpu/arch/arm/*.c",
            "ggml/src/ggml-cpu/arch/arm/*.cpp",
        ]),
        "//conditions:default": [],
    }),
    hdrs = [":ggml_version_h"] + glob([
        "ggml/include/*.h",
        "ggml/src/*.h",
        "ggml/src/ggml-cpu/*.h",
        "ggml/src/ggml-cpu/amx/*.h",
        "ggml/src/ggml-cpu/llamafile/*.h",
        "ggml/src/ggml-cpu/tiled/*.h",
    ]),
    copts = _COPTS,
    defines = [
        "GGML_USE_CPU",
        "GGML_USE_CPU_REPACK",
        "GGML_USE_LLAMAFILE",
    ] + select({
        "@platforms//os:windows": [],
        "//conditions:default": ["_GNU_SOURCE"],
    }),
    includes = [
        "ggml/include",
        "ggml/src",
        "ggml/src/ggml-cpu",
    ],
    linkopts = select({
        "@platforms//os:linux": [
            "-lpthread",
            "-lm",
        ],
        "@platforms//os:macos": [
            "-lpthread",
            "-lm",
        ],
        "//conditions:default": [],
    }),
)
