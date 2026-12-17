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

"""Build helpers for litert_compiler."""

def litert_compiler_copts():
    """Common copts for litert_compiler C++ libraries.

    Replaces TF's `tflite_copts()` / `tflite_copts_warnings()`, which depend on
    TF platform config_settings.
    """
    return [
        "-DFARMHASH_NO_CXX_STRING",
        "-Wno-sign-compare",
    ]
