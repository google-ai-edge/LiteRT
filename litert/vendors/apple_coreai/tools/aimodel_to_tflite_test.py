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

"""End-to-end test of the tools: `.aimodel` -> `.lcai` -> `.tflite`.

A bundle compiled with the CoreAI SDK goes through the `aimodel_to_lcai` and
`lcai_to_tflite` binaries; the resulting model is inspected with
the TFLite schema and its embedded container with `lcai_writer`.
"""

from collections.abc import Sequence
import os
import pathlib
import subprocess

from flatbuffers import flexbuffers

from absl.testing import absltest as googletest
from litert.python.aot.core import common
from litert.vendors.apple_coreai.schema import lcai_manifest_schema_py_generated as lcai_fb
from litert.vendors.apple_coreai.tools import aimodel_manifest
from litert.vendors.apple_coreai.tools import aimodel_test_util
from litert.vendors.apple_coreai.tools import lcai_writer
from tflite.python import schema_py_generated as schema_fb  # pylint: disable=g-direct-tensorflow-import

Function = aimodel_test_util.Function
Port = aimodel_test_util.Port

_AIMODEL_TO_LCAI = pathlib.Path("vendors/apple_coreai/tools/aimodel_to_lcai")
_LCAI_TO_TFLITE = pathlib.Path("vendors/apple_coreai/tools/lcai_to_tflite")
_DISPATCH_OP_CUSTOM_CODE = "DISPATCH_OP"
_BUILD_STAMP_KEY = "LiteRtStamp"
_BUILD_STAMP_FIELD_SIZE = 125  # kSocManufacturerMaxLen / kSocModelMaxLen + 1.

_FUNCTIONS = (
    Function(
        "main",
        [
            Port("serving_default_x:0", (1, 4), "float32"),
            Port("ids", (2, 3), "int8"),
            Port("scale", (), "float16"),
        ],
        outputs=[("logits", 0), ("ids_out", 1)],
    ),
    Function("decode", [Port("tokens", (1, 8), "int32")]),
)


def _text(value: bytes | str | None) -> str:
  if value is None:
    return ""
  return value.decode("utf-8") if isinstance(value, bytes) else value


class AimodelToTfliteTest(googletest.TestCase):

  def setUp(self):
    super().setUp()
    self._work = pathlib.Path(self.create_tempdir().full_path)
    self._aimodel = self._work / "model.aimodel"
    aimodel_test_util.build_aimodel(self._aimodel, _FUNCTIONS)

  def _aimodel_to_lcai(
      self,
      aimodel: pathlib.Path,
      output: pathlib.Path,
      functions: Sequence[str] | None = None,
  ) -> subprocess.CompletedProcess[str]:
    command = [
        str(common.get_resource(_AIMODEL_TO_LCAI)),
        f"--aimodel={aimodel}",
        f"--output={output}",
    ]
    if functions is not None:
      command.append(f"--functions={','.join(functions)}")
    return subprocess.run(command, check=False, capture_output=True, text=True)

  def _lcai_to_tflite(
      self, lcai: pathlib.Path, output: pathlib.Path
  ) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            str(common.get_resource(_LCAI_TO_TFLITE)),
            f"--lcai={lcai}",
            f"--output={output}",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

  def test_lcai_to_tflite_replaces_output_atomically(self):
    lcai_path = self._work / "model.lcai"
    self._aimodel_to_lcai(self._aimodel, lcai_path).check_returncode()
    output_dir = self._work / "out"
    output_dir.mkdir()
    tflite_path = output_dir / "model.tflite"
    tflite_path.write_bytes(b"stale")
    self.addCleanup(os.umask, os.umask(0o027))
    result = self._lcai_to_tflite(lcai_path, tflite_path)
    self.assertEqual(result.returncode, 0, result.stderr)
    self.assertNotEqual(tflite_path.read_bytes(), b"stale")
    self.assertEqual(tflite_path.stat().st_mode & 0o777, 0o640)
    self.assertEqual(list(output_dir.iterdir()), [tflite_path])

  def test_aimodel_to_dispatch_model(self):
    lcai_path = self._work / "model.lcai"
    result = self._aimodel_to_lcai(self._aimodel, lcai_path)
    self.assertEqual(result.returncode, 0, result.stderr)
    summary = result.stdout
    self.assertIn(f"Wrote {lcai_path}:", summary)
    self.assertIn(
        "decode(tokens: Int32[1,8]) -> (out_tokens: Int32[1,8])", summary
    )
    self.assertIn(
        "main(serving_default_x:0: Float32[1,4], ids: Int8[2,3], scale:"
        " Float16[]) -> (logits: Float32[1,4], ids_out: Int8[2,3])",
        summary,
    )
    lcai = lcai_path.read_bytes()

    # The container packs the bundle and the manifest of every function.
    expected_functions = tuple(
        aimodel_manifest.manifest_from_asset(self._aimodel)
    )
    parsed_lcai = lcai_writer.parse_lcai_container(lcai)
    self.assertEqual(parsed_lcai.functions, expected_functions)
    self.assertEqual(
        {entry.path for entry in parsed_lcai.files},
        {
            path.relative_to(self._aimodel).as_posix()
            for path in self._aimodel.rglob("*")
            if path.is_file()
        },
    )
    self.assertEqual(
        lcai,
        lcai_writer.write_lcai_container(self._aimodel, expected_functions),
    )

    tflite_path = self._work / "model.tflite"
    result = self._lcai_to_tflite(lcai_path, tflite_path)
    self.assertEqual(result.returncode, 0, result.stderr)
    self.assertIn(f"Wrote {tflite_path}", result.stdout)
    data = tflite_path.read_bytes()
    self.assertTrue(schema_fb.Model.ModelBufferHasIdentifier(data, 0))
    model = schema_fb.ModelT.InitFromObj(schema_fb.Model.GetRootAs(data, 0))

    # One CUSTOM "DISPATCH_OP" operator code.
    self.assertLen(model.operatorCodes, 1)
    op_code = model.operatorCodes[0]
    self.assertEqual(
        max(op_code.builtinCode, op_code.deprecatedBuiltinCode),
        schema_fb.BuiltinOperator.CUSTOM,
    )
    self.assertEqual(_text(op_code.customCode), _DISPATCH_OP_CUSTOM_CODE)

    # One subgraph and one signature per function, in manifest order.
    self.assertLen(model.subgraphs, len(expected_functions))
    self.assertLen(model.signatureDefs, len(expected_functions))
    offsets = set()
    for index, function in enumerate(expected_functions):
      signature = model.signatureDefs[index]
      subgraph = model.subgraphs[signature.subgraphIndex]
      self.assertEqual(signature.subgraphIndex, index)
      self.assertEqual(_text(signature.signatureKey), function.name)
      self.assertEqual(_text(subgraph.name), function.name)
      for direction, ports, tensor_maps, io in (
          ("input", function.inputs, signature.inputs, subgraph.inputs),
          ("output", function.outputs, signature.outputs, subgraph.outputs),
      ):
        self.assertEqual(
            [_text(tensor_map.name) for tensor_map in tensor_maps],
            [port.name for port in ports],
            direction,
        )
        self.assertEqual(
            [tensor_map.tensorIndex for tensor_map in tensor_maps], list(io)
        )
        for port, tensor_index in zip(ports, io, strict=True):
          tensor = subgraph.tensors[tensor_index]
          self.assertEqual(_text(tensor.name), port.name)
          self.assertEqual(tensor.type, port.element_type)
          self.assertEqual(
              tuple(tensor.shape) if tensor.shape is not None else (),
              port.shape,
          )

      # A single dispatch op wires the subgraph inputs to its outputs.
      self.assertLen(subgraph.operators, 1)
      op = subgraph.operators[0]
      self.assertEqual(op.opcodeIndex, 0)
      self.assertEqual(list(op.inputs), list(subgraph.inputs))
      self.assertEqual(list(op.outputs), list(subgraph.outputs))
      options = flexbuffers.Loads(bytes(op.customOptions))
      self.assertEqual(options["name"], function.name)
      self.assertLen(lcai, options["bytecode_size"])
      self.assertEqual(options["bytecode_offset"] % lcai_writer.ALIGNMENT, 0)
      offsets.add(options["bytecode_offset"])

    # All dispatch ops share one byte-identical copy of the container.
    self.assertLen(offsets, 1)
    offset = next(iter(offsets))
    embedded = data[offset : offset + len(lcai)]
    self.assertEqual(embedded, lcai)
    self.assertEqual(
        lcai_writer.parse_lcai_container(embedded).functions,
        expected_functions,
    )

    # Build stamp: "Apple" / "APPLE_SILICON".
    (stamp,) = [
        metadata
        for metadata in model.metadata
        if _text(metadata.name) == _BUILD_STAMP_KEY
    ]
    stamp_bytes = bytes(model.buffers[stamp.buffer].data)
    self.assertLen(stamp_bytes, 2 * _BUILD_STAMP_FIELD_SIZE)
    self.assertEqual(
        stamp_bytes[:_BUILD_STAMP_FIELD_SIZE].rstrip(b"\0"), b"Apple"
    )
    self.assertEqual(
        stamp_bytes[_BUILD_STAMP_FIELD_SIZE:].rstrip(b"\0"), b"APPLE_SILICON"
    )

  def test_function_selection(self):
    lcai_path = self._work / "decode.lcai"
    result = self._aimodel_to_lcai(self._aimodel, lcai_path, ["decode"])
    self.assertEqual(result.returncode, 0, result.stderr)
    parsed = lcai_writer.parse_lcai_container(lcai_path.read_bytes())
    self.assertEqual(
        parsed.functions,
        (
            lcai_writer.LcaiFunction(
                "decode",
                [
                    lcai_writer.LcaiPort(
                        "tokens", (1, 8), lcai_fb.LcaiElementType.INT32
                    )
                ],
                [
                    lcai_writer.LcaiPort(
                        "out_tokens", (1, 8), lcai_fb.LcaiElementType.INT32
                    )
                ],
            ),
        ),
    )
    tflite_path = self._work / "decode.tflite"
    result = self._lcai_to_tflite(lcai_path, tflite_path)
    self.assertEqual(result.returncode, 0, result.stderr)
    model = schema_fb.ModelT.InitFromObj(
        schema_fb.Model.GetRootAs(tflite_path.read_bytes(), 0)
    )
    self.assertEqual(
        [_text(signature.signatureKey) for signature in model.signatureDefs],
        ["decode"],
    )

  def test_aimodel_to_lcai_reports_errors_without_writing(self):
    dynamic = self._work / "dynamic.aimodel"
    aimodel_test_util.build_aimodel(
        dynamic, [Function("main", [Port("x", (-1, 4))])]
    )
    output = self._work / "dynamic.lcai"
    result = self._aimodel_to_lcai(dynamic, output)
    self.assertEqual(result.returncode, 1)
    self.assertIn("aimodel_to_lcai: error:", result.stderr)
    self.assertIn("dynamic dimension 0", result.stderr)
    self.assertFalse(output.exists())
    self.assertEqual(list(self._work.glob(".dynamic.lcai.*")), [])

    result = self._aimodel_to_lcai(self._aimodel, output, ["nope"])
    self.assertEqual(result.returncode, 1)
    self.assertIn("no function named 'nope'", result.stderr)
    self.assertFalse(output.exists())

  def test_lcai_to_tflite_reports_errors_without_writing(self):
    garbage = self._work / "garbage.lcai"
    garbage.write_bytes(b"\xab" * 64)
    output = self._work / "garbage.tflite"
    result = self._lcai_to_tflite(garbage, output)
    self.assertEqual(result.returncode, 1)
    self.assertIn("lcai_to_tflite: error:", result.stderr)
    self.assertFalse(output.exists())

    result = self._lcai_to_tflite(self._work / "missing.lcai", output)
    self.assertEqual(result.returncode, 1)
    self.assertIn("Cannot open", result.stderr)

    result = subprocess.run(
        [str(common.get_resource(_LCAI_TO_TFLITE))],
        check=False,
        capture_output=True,
        text=True,
    )
    self.assertEqual(result.returncode, 2)
    self.assertIn("--lcai and --output are required", result.stderr)


if __name__ == "__main__":
  googletest.main()
