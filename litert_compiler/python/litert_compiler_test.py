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
"""Tests for the litert_compiler Python bindings."""

import json
import pathlib
import textwrap

from absl.testing import absltest
from absl.testing import parameterized

from litert_compiler.python import _litert_compiler

# A VHLO module adding two f32[2] tensors.
_ADD_MODULE = textwrap.dedent("""\
    module {
      vhlo.func_v1 @main(%arg0: !vhlo.tensor_v1<2x!vhlo.f32_v1>,
                         %arg1: !vhlo.tensor_v1<2x!vhlo.f32_v1>)
          -> (!vhlo.tensor_v1<2x!vhlo.f32_v1>) {
        %0 = "vhlo.add_v1"(%arg0, %arg1)
            : (!vhlo.tensor_v1<2x!vhlo.f32_v1>, !vhlo.tensor_v1<2x!vhlo.f32_v1>)
            -> !vhlo.tensor_v1<2x!vhlo.f32_v1>
        "vhlo.return_v1"(%0) : (!vhlo.tensor_v1<2x!vhlo.f32_v1>) -> ()
      } {arg_attrs = #vhlo.array_v1<[]>, res_attrs = #vhlo.array_v1<[]>,
         sym_visibility = #vhlo.string_v1<"">}
    }
    """)


class LitertCompilerTest(parameterized.TestCase):

  def _write_add_model(self) -> str:
    model_dir = self.create_tempdir()
    model_dir.create_file(
        "weights_metadata.json",
        content=json.dumps({"signatures": {"serve": []}}),
    )
    # LoadSlimModel parses text as well as bytecode.
    model_dir.create_file("serve.mlirbc", content=_ADD_MODULE)
    return model_dir.full_path

  def _output_path(self) -> str:
    return str(pathlib.Path(self.create_tempdir().full_path) / "model.tflite")

  def test_convert_writes_tflite_flatbuffer(self):
    model_dir = self._write_add_model()
    output_path = self._output_path()

    _litert_compiler.convert(model_dir, output_path)

    model = pathlib.Path(output_path).read_bytes()
    # Flatbuffer file identifier of the TFLite schema.
    self.assertEqual(model[4:8], b"TFL3")
    self.assertIn(b"serve", model)  # The signature name.

  def test_convert_with_non_default_options(self):
    model_dir = self._write_add_model()
    output_path = self._output_path()

    _litert_compiler.convert(
        model_dir, output_path, unfold_batchmatmul=True, enable_x64=False
    )

    self.assertEqual(pathlib.Path(output_path).read_bytes()[4:8], b"TFL3")

  def test_convert_adds_metadata(self):
    model_dir = self._write_add_model()
    output_path = self._output_path()

    _litert_compiler.convert(
        model_dir,
        output_path,
        metadata={"my_bytes_key": b"my_bytes_value", "my_str_key": "my_str"},
    )

    model = pathlib.Path(output_path).read_bytes()
    self.assertIn(b"my_bytes_key", model)
    self.assertIn(b"my_bytes_value", model)
    self.assertIn(b"my_str_key", model)
    self.assertIn(b"my_str", model)

  def test_convert_with_debug_options(self):
    model_dir = self._write_add_model()
    output_path = self._output_path()
    debug_dir = self.create_tempdir().full_path

    _litert_compiler.convert(
        model_dir,
        output_path,
        enable_debug=True,
        debug_dir=debug_dir,
        elide_elementsattrs_if_larger=16,
    )

    self.assertEqual(pathlib.Path(output_path).read_bytes()[4:8], b"TFL3")
    self.assertNotEmpty(list(pathlib.Path(debug_dir).iterdir()))

  def test_convert_reserved_metadata_raises(self):
    with self.assertRaisesRegex(RuntimeError, "reserved"):
      _litert_compiler.convert(
          self._write_add_model(),
          self._output_path(),
          metadata={"buffer_location": b"x"},
      )

  def test_convert_names_tensors_after_signature(self):
    model_dir = self._write_add_model()
    output_path = self._output_path()

    _litert_compiler.convert(model_dir, output_path)

    model = pathlib.Path(output_path).read_bytes()
    self.assertIn(b"serve_args_0\x00", model)
    self.assertNotIn(b"StatefulPartitionedCall", model)

  def test_convert_with_tf_tensor_names(self):
    model_dir = self._write_add_model()
    output_path = self._output_path()

    _litert_compiler.convert(model_dir, output_path, tf_tensor_names=True)

    model = pathlib.Path(output_path).read_bytes()
    self.assertIn(b"serve_args_0:0", model)
    self.assertIn(b"StatefulPartitionedCall:0", model)

  def test_convert_missing_model_raises(self):
    missing_dir = str(pathlib.Path(self.create_tempdir().full_path) / "missing")
    with self.assertRaisesRegex(RuntimeError, "weights_metadata.json"):
      _litert_compiler.convert(missing_dir, self._output_path())

  def test_convert_invalid_metadata_value_raises(self):
    with self.assertRaisesRegex(TypeError, "bytes or str"):
      _litert_compiler.convert(
          self._write_add_model(),
          self._output_path(),
          metadata={"k": 123},
      )

  def test_convert_invalid_metadata_key_raises(self):
    with self.assertRaisesRegex(TypeError, "keys must be str"):
      _litert_compiler.convert(
          self._write_add_model(),
          self._output_path(),
          metadata={123: b"val"},
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="empty_model_dir",
          model_dir_empty=True,
          expected_regex="model_dir",
      ),
      dict(
          testcase_name="empty_output_path",
          model_dir_empty=False,
          expected_regex="output_file_path",
      ),
  )
  def test_convert_empty_path_raises(self, model_dir_empty, expected_regex):
    model_dir = "" if model_dir_empty else self._write_add_model()
    output_path = self._output_path() if model_dir_empty else ""
    with self.assertRaisesRegex(ValueError, expected_regex):
      _litert_compiler.convert(model_dir, output_path)

if __name__ == "__main__":
  absltest.main()
