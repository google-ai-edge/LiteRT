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

load("@python_version_repo//:py_version.bzl", "HERMETIC_PYTHON_VERSION", "HERMETIC_PYTHON_VERSION_KIND")
load("@rules_python//python:py_library.bzl", "py_library")

package(default_visibility = ["//visibility:public"])

licenses(["notice"])

# Apple's CoreAI Python SDK, coreai-core (https://pypi.org/project/coreai-core/).
#
# Only the (non-freethreaded) Python 3.14 lock file has it: its 1.0.0 wheels need
# numpy >= 2.3, and it has no free-threaded wheels. It is used on Linux x86_64,
# the platform CI tests (its macOS arm64 wheels need macOS 26+). Elsewhere this
# is an empty target: the Apple CoreAI backend imports `coreai` lazily, only when
# a model is compiled for Apple CoreAI, so the rest of LiteRT builds without it.
alias(
    name = "coreai",
    actual = select({
        "//litert:linux_x86_64": "@pypi_coreai_core//:pkg",
        "//conditions:default": ":coreai_unavailable",
    }) if HERMETIC_PYTHON_VERSION == "3.14" and not HERMETIC_PYTHON_VERSION_KIND else ":coreai_unavailable",
)

py_library(name = "coreai_unavailable")
