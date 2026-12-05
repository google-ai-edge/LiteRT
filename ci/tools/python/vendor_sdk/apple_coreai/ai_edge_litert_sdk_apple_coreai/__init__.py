# Copyright 2026 The AI Edge LiteRT Authors.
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
# ==============================================================================

"""Apple Core AI SDK for AI Edge LiteRT.

Holds LiteRT's Apple Core AI dispatch library on macOS arm64, which setup.py
fetches at install time, and requires Apple's `coreai-core` Python SDK, which
LiteRT's Core AI AOT compiler uses.
"""

import pathlib

__version__ = "{{ PACKAGE_VERSION }}"

# Under `vendors/<vendor>/dispatch/`, where `ai_edge_litert` looks for the
# dispatch libraries of the installed SDK packages.
_DISPATCH_SUBDIR = "vendors/apple_coreai/dispatch"


def get_dispatch_lib_dir() -> pathlib.Path | None:
  """Returns the directory of LiteRT's Apple Core AI dispatch library, or None.

  None on hosts other than macOS arm64, where setup.py installs no library.
  """
  lib_dir = pathlib.Path(__file__).parent.resolve() / _DISPATCH_SUBDIR
  return lib_dir if lib_dir.is_dir() else None
