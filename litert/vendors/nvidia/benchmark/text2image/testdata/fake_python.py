#!/usr/bin/env python3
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
"""Stand-in for a Python interpreter in tests of env_report.py.

  fake_python [ARG]... -c CODE

runs CODE as a Python interpreter started with `-c` would: as the `__main__`
module, with an uncaught exception printing a traceback and giving exit status
1. Arguments in front of `-c` are accepted and ignored, so a test can pass an
interpreter command of several words.

It exists because a test under Bazel may have no interpreter path to start
(`sys.executable` is None then); built as a binary it can be started like
one. With FAKE_PYTHON_FAIL_MARKER set, any CODE that contains that text is not
run and the program exits with status 7, which is how a test makes one chosen
child fail. With FAKE_PYTHON_PATH set, stub `.py` modules in that directory
are resolved ahead of installed packages via an `importlib` finder.

Standard library only; imports nothing from the benchmark.
"""

from collections.abc import Sequence
import importlib.abc
import importlib.machinery
import importlib.util
import os
import runpy
import sys
import tempfile

_FAIL_STATUS = 7


class _StubFinder(importlib.abc.MetaPathFinder):
  """Resolves top-level stub `.py` files from a test directory."""

  def __init__(self, directory: str):
    self._directory = directory

  def find_spec(
      self,
      fullname: str,
      path: Sequence[str] | None,
      target: object | None = None,
  ) -> importlib.machinery.ModuleSpec | None:
    """Finds a module spec for a top-level stub file in the stub directory.

    Args:
      fullname: Fully qualified module name to resolve.
      path: Unused parent package search paths.
      target: Unused reload target module.

    Returns:
      The ModuleSpec for `<fullname>.py`, or None if `fullname` is a dotted
      name or no matching stub file exists.
    """
    del path, target
    if '.' in fullname:
      return None
    candidate = os.path.join(self._directory, f'{fullname}.py')
    if not os.path.isfile(candidate):
      return None
    return importlib.util.spec_from_file_location(fullname, candidate)


def main(argv: list[str]) -> int:
  if len(argv) < 2 or argv[-2] != '-c':
    print('usage: fake_python [ARG]... -c CODE', file=sys.stderr)
    return 2
  code = argv[-1]
  marker = os.environ.get('FAKE_PYTHON_FAIL_MARKER')
  if marker and marker in code:
    print(
        f'fake_python: refusing code that contains {marker!r}', file=sys.stderr
    )
    return _FAIL_STATUS
  stub_directory = os.environ.get('FAKE_PYTHON_PATH')
  if stub_directory:
    sys.meta_path.insert(0, _StubFinder(stub_directory))
  sys.argv = ['-c']
  with tempfile.TemporaryDirectory() as tmp_dir:
    script_path = os.path.join(tmp_dir, 'code.py')
    with open(script_path, 'w', encoding='utf-8') as f:
      f.write(code)
    runpy.run_path(script_path, run_name='__main__')
  return 0


if __name__ == '__main__':
  sys.exit(main(sys.argv[1:]))
