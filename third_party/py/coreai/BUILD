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

load("@rules_python//python:py_library.bzl", "py_library")

package(default_visibility = ["//visibility:public"])

licenses(["notice"])

# Apple's CoreAI Python SDK, coreai-core (https://pypi.org/project/coreai-core/).
#
# Apple only publishes prebuilt cp314 wheels for macOS arm64 and Linux x86_64,
# so the SDK is not part of the hermetic pip requirements. This empty target
# stands in for it: the Apple CoreAI backend imports `coreai` lazily, only when
# a model is compiled for Apple CoreAI, so the rest of LiteRT builds and runs
# without it. To compile for Apple CoreAI, run the compiler with a Python
# environment that has `coreai-core` installed.
py_library(name = "coreai")
