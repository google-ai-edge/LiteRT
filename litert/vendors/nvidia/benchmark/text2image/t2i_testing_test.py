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

import os
import subprocess
import sys
import unittest
from unittest import mock

from litert.vendors.nvidia.benchmark.text2image import t2i_testing

_PACKAGE_DIR = os.path.dirname(os.path.abspath(t2i_testing.__file__))
_BINARY = os.path.join(_PACKAGE_DIR, 'fake_nvidia_smi')
_SCRIPT = os.path.join(_PACKAGE_DIR, 'testdata', 'fake_nvidia_smi.py')


class ProgramArgvTest(unittest.TestCase):

  def test_built_binary_is_preferred(self):
    with mock.patch.object(
        os.path, 'isfile', autospec=True, side_effect=lambda p: p == _BINARY
    ):
      with mock.patch.object(sys, 'executable', '/some/python3'):
        self.assertEqual([_BINARY], t2i_testing.program_argv('fake_nvidia_smi'))

  def test_interpreter_runs_the_script_without_a_binary(self):
    with mock.patch.object(
        os.path, 'isfile', autospec=True, return_value=False
    ):
      with mock.patch.object(sys, 'executable', '/some/python3'):
        self.assertEqual(
            ['/some/python3', _SCRIPT],
            t2i_testing.program_argv('fake_nvidia_smi'),
        )

  def test_neither_binary_nor_interpreter_is_an_error(self):
    with mock.patch.object(
        os.path, 'isfile', autospec=True, return_value=False
    ):
      for executable in (None, ''):
        with self.subTest(executable=executable):
          with mock.patch.object(sys, 'executable', executable):
            with self.assertRaisesRegex(
                RuntimeError, 'no built binary at .*fake_nvidia_smi and no'
            ):
              t2i_testing.program_argv('fake_nvidia_smi')

  def test_the_returned_command_really_runs_the_program(self):
    argv = t2i_testing.program_argv('fake_nvidia_smi')
    completed = subprocess.run(
        argv
        + ['--query-gpu=name,memory.total', '--format=csv,noheader,nounits'],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    self.assertEqual(0, completed.returncode, completed.stderr)
    self.assertEqual('Fake GPU 9000, 24564\n', completed.stdout)


if __name__ == '__main__':
  unittest.main()
