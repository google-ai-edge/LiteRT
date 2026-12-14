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

load("@flatbuffers//:build_defs.bzl", "flatbuffer_cc_library", "flatbuffer_py_library")

package(
    # copybara:uncomment default_applicable_licenses = ["@org_tensorflow//tensorflow:license"],
    default_visibility = [
        "//litert:__subpackages__",
        # The ai-edge-litert wheel packages the Python bindings.
        "//ci/tools/python/wheel:__pkg__",
    ],
)

# Manifest of the LCAI container that carries a compiled CoreAI `.aimodel`
# bundle inside a `.tflite` model. See README.md for the format description.
#
# C++ bindings, used by the dispatch runtime to read containers.
flatbuffer_cc_library(
    name = "lcai_manifest_schema",
    srcs = ["lcai_manifest.fbs"],
)

# Python bindings, used by the AOT compiler to write containers.
flatbuffer_py_library(
    name = "lcai_manifest_schema_py",
    srcs = ["lcai_manifest.fbs"],
)
