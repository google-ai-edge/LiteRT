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

"""Tests for aimodel_manifest, on bundles compiled with the CoreAI SDK."""

from collections.abc import Sequence
import pathlib

from absl.testing import parameterized

from absl.testing import absltest as googletest
from litert.python.aot.core import common
from litert.vendors.apple_coreai.schema import lcai_manifest_schema_py_generated as lcai_fb
from litert.vendors.apple_coreai.tools import aimodel_manifest
from litert.vendors.apple_coreai.tools import aimodel_test_util
from litert.vendors.apple_coreai.tools import lcai_writer

ElementType = lcai_fb.LcaiElementType
Function = aimodel_test_util.Function
LcaiFunction = lcai_writer.LcaiFunction
LcaiPort = lcai_writer.LcaiPort
Port = aimodel_test_util.Port
AimodelManifestError = aimodel_manifest.AimodelManifestError

_TIMES = "\u00d7"
_DISPATCH_ELEMENT_TYPES = pathlib.Path(
    "vendors/apple_coreai/tools/dispatch_element_types.txt"
)
_ELEMENT_TYPE_NAMES = {
    value: name
    for name, value in vars(ElementType).items()
    if isinstance(value, int) and not name.startswith("_")
}

# CoreAI dtype singleton name -> expected LCAI element type.
_SUPPORTED_DTYPES = {
    "float32": ElementType.FLOAT32,
    "float16": ElementType.FLOAT16,
    "int32": ElementType.INT32,
    "uint8": ElementType.UINT8,
    "int64": ElementType.INT64,
    "int16": ElementType.INT16,
    "int8": ElementType.INT8,
    "uint64": ElementType.UINT64,
    "uint32": ElementType.UINT32,
    "uint16": ElementType.UINT16,
    "bool_": ElementType.BOOL,
}


class _FakeSummary:
  """Stands in for `AIModelAssetSummary` with arbitrary port descriptors."""

  def __init__(
      self,
      functions: dict[
          str, tuple[Sequence[tuple[str, str]], Sequence[tuple[str, str]]]
      ],
  ):
    self._functions = functions

  @property
  def function_names(self) -> list[str]:
    return list(self._functions)

  def function_inputs(self, function_name: str) -> list[tuple[str, str]]:
    return list(self._functions[function_name][0])

  def function_outputs(self, function_name: str) -> list[tuple[str, str]]:
    return list(self._functions[function_name][1])


class AimodelManifestTest(parameterized.TestCase):

  def _aimodel(
      self, functions: Sequence[Function], name: str = "model.aimodel"
  ) -> pathlib.Path:
    path = pathlib.Path(self.create_tempdir().full_path) / name
    aimodel_test_util.build_aimodel(path, functions)
    return path

  def test_multi_function_manifest_is_exact_and_ordered(self):
    path = self._aimodel([
        Function(
            "zeta",
            [
                Port("x", (1, 2, 3, 4), "float32"),
                Port("mask", (7,), "uint16"),
                Port("scalar", (), "int32"),
            ],
            outputs=[("y", 0), ("s", 2), ("mask_out", 1)],
        ),
        Function(
            "alpha",
            [Port("tokens", (2, 3), "int8"), Port("h", (1, 1, 5), "float16")],
        ),
        Function("empty_dim", [Port("e", (0, 3), "uint8")]),
    ])

    manifest = aimodel_manifest.manifest_from_asset(path)

    # Functions keep the module order (not sorted); ports keep declaration
    # order.
    self.assertEqual(
        manifest,
        [
            LcaiFunction(
                "zeta",
                inputs=[
                    LcaiPort("x", (1, 2, 3, 4), ElementType.FLOAT32),
                    LcaiPort("mask", (7,), ElementType.UINT16),
                    LcaiPort("scalar", (), ElementType.INT32),
                ],
                outputs=[
                    LcaiPort("y", (1, 2, 3, 4), ElementType.FLOAT32),
                    LcaiPort("s", (), ElementType.INT32),
                    LcaiPort("mask_out", (7,), ElementType.UINT16),
                ],
            ),
            LcaiFunction(
                "alpha",
                inputs=[
                    LcaiPort("tokens", (2, 3), ElementType.INT8),
                    LcaiPort("h", (1, 1, 5), ElementType.FLOAT16),
                ],
                outputs=[
                    LcaiPort("out_tokens", (2, 3), ElementType.INT8),
                    LcaiPort("out_h", (1, 1, 5), ElementType.FLOAT16),
                ],
            ),
            LcaiFunction(
                "empty_dim",
                inputs=[LcaiPort("e", (0, 3), ElementType.UINT8)],
                outputs=[LcaiPort("out_e", (0, 3), ElementType.UINT8)],
            ),
        ],
    )

  def test_every_supported_element_type(self):
    path = self._aimodel([
        Function(f"f_{dtype}", [Port("x", (2,), dtype)])
        for dtype in _SUPPORTED_DTYPES
    ])
    manifest = aimodel_manifest.manifest_from_asset(path)
    self.assertEqual(
        {
            function.name: function.inputs[0].element_type
            for function in manifest
        },
        {f"f_{dtype}": value for dtype, value in _SUPPORTED_DTYPES.items()},
    )
    self.assertCountEqual(
        aimodel_manifest.ELEMENT_TYPES.values(),
        _SUPPORTED_DTYPES.values(),
    )

  def test_element_types_match_the_dispatch_runtime_table(self):
    # `dispatch_element_types.txt` lists the types the dispatch runtime binds;
    # `lcai_dispatch_model_e2e_test` pins the same file to the runtime.
    path = common.get_resource(_DISPATCH_ELEMENT_TYPES)
    with open(path, encoding="utf-8") as table:
      names = {
          line.strip()
          for line in table
          if line.strip() and not line.startswith("#")
      }
    self.assertEqual(
        {
            _ELEMENT_TYPE_NAMES[value]
            for value in aimodel_manifest.ELEMENT_TYPES.values()
        },
        names,
    )

  @parameterized.parameters(("int4", "Int4"), ("int2", "Int2"))
  def test_rejects_element_types_the_runtime_cannot_bind(
      self, dtype, coreai_name
  ):
    path = self._aimodel([Function("main", [Port("x", (2,), dtype)])])
    with self.assertRaisesRegex(
        AimodelManifestError,
        f"function 'main' input 'x': type 'NDArray \\({coreai_name}, 2\\)'"
        f" has element type '{coreai_name}', which the Apple CoreAI dispatch"
        " runtime cannot bind to tensors; supported element types are Float32,",
    ):
      aimodel_manifest.manifest_from_asset(path)

  def test_ranks_zero_to_eight(self):
    shapes = [(), (3,), (2, 3), (1, 2, 3), (1, 2, 3, 4), (1,) * 8]
    path = self._aimodel(
        [Function(f"rank{len(shape)}", [Port("x", shape)]) for shape in shapes]
    )
    manifest = aimodel_manifest.manifest_from_asset(path)
    self.assertEqual(
        [function.inputs[0].shape for function in manifest], shapes
    )

  def test_names_are_passed_through_verbatim(self):
    path = self._aimodel([
        Function(
            "my.fn-1",
            [Port("serving_default_x:0", (1,)), Port("a b", (2,), "int32")],
            outputs=[("serving_default_x:0", 0), ("StatefulPartitioned:1", 1)],
        )
    ])
    (function,) = aimodel_manifest.manifest_from_asset(path)
    self.assertEqual(function.name, "my.fn-1")
    self.assertEqual(
        [port.name for port in function.inputs], ["serving_default_x:0", "a b"]
    )
    # An input and an output may share a name.
    self.assertEqual(
        [port.name for port in function.outputs],
        ["serving_default_x:0", "StatefulPartitioned:1"],
    )

  def test_function_selection_keeps_requested_order(self):
    path = self._aimodel([
        Function("a", [Port("x", (1,))]),
        Function("b", [Port("x", (2,))]),
        Function("c", [Port("x", (3,))]),
    ])
    manifest = aimodel_manifest.manifest_from_asset(path, ["c", "a"])
    self.assertEqual([function.name for function in manifest], ["c", "a"])
    self.assertEqual(manifest[0].inputs[0].shape, (3,))

  @parameterized.named_parameters(
      ("missing", ["a", "nope"], "no function named 'nope'.*available.*'a'"),
      ("duplicate", ["a", "a"], "more than once: a"),
      ("empty", [], "no functions were requested"),
  )
  def test_function_selection_errors(self, names, message):
    path = self._aimodel([Function("a", [Port("x", (1,))])])
    with self.assertRaisesRegex(AimodelManifestError, message):
      aimodel_manifest.manifest_from_asset(path, names)

  @parameterized.parameters(
      ("bfloat16", "BFloat16"),
      ("float64", "Float64"),
      ("uint4", "UInt4"),
      ("uint2", "UInt2"),
      ("complex64", "ComplexFloat32"),
      ("float8_e4m3fn", "Float8E4M3FN"),
      ("float8_e5m2", "Float8E5M2"),
      ("float4_e2m1fn", "Float4E2M1FN"),
  )
  def test_rejects_unsupported_element_types(self, dtype, coreai_name):
    path = self._aimodel([Function("main", [Port("x", (2, 3), dtype)])])
    with self.assertRaisesRegex(
        AimodelManifestError,
        f"function 'main' input 'x': type 'NDArray \\({coreai_name}, 2 .* 3\\)'"
        f" has element type '{coreai_name}', which LCAI cannot represent",
    ):
      aimodel_manifest.manifest_from_asset(path)

  def test_rejects_dynamic_dimensions(self):
    path = self._aimodel([Function("main", [Port("x", (2, -1))])])
    with self.assertRaisesRegex(
        AimodelManifestError,
        "function 'main' input 'x': .* has a dynamic dimension 1",
    ):
      aimodel_manifest.manifest_from_asset(path)

  def test_rejects_dynamic_output_of_another_function(self):
    path = self._aimodel([
        Function("ok", [Port("x", (1,))]),
        Function("dyn", [Port("x", (-1, -1))], outputs=[("y", 0)]),
    ])
    self.assertLen(aimodel_manifest.manifest_from_asset(path, ["ok"]), 1)
    with self.assertRaisesRegex(
        AimodelManifestError, "function 'dyn' input 'x'.*dynamic dimension 0"
    ):
      aimodel_manifest.manifest_from_asset(path)

  def test_rejects_stateful_functions(self):
    path = pathlib.Path(self.create_tempdir().full_path) / "state.aimodel"
    aimodel_test_util.build_stateful_aimodel(path, "step")
    with self.assertRaisesRegex(
        AimodelManifestError, "function 'step' is stateful \\(states: h\\)"
    ):
      aimodel_manifest.manifest_from_asset(path)

  def test_rejects_image_ports(self):
    path = pathlib.Path(self.create_tempdir().full_path) / "image.aimodel"
    aimodel_test_util.build_image_aimodel(path, "main")
    with self.assertRaisesRegex(
        AimodelManifestError,
        "function 'main' input 'img': type 'Image \\(6 .* 4, 32BGRA\\)' is not"
        " a tensor \\(Image ports are not supported\\)",
    ):
      aimodel_manifest.manifest_from_asset(path)

  def test_rejects_missing_and_non_asset_directories(self):
    root = pathlib.Path(self.create_tempdir().full_path)
    with self.assertRaisesRegex(AimodelManifestError, "is not a directory"):
      aimodel_manifest.manifest_from_asset(root / "missing.aimodel")
    (root / "file.aimodel").write_bytes(b"")
    with self.assertRaisesRegex(AimodelManifestError, "is not a directory"):
      aimodel_manifest.manifest_from_asset(root / "file.aimodel")
    (root / "empty.aimodel").mkdir()
    with self.assertRaisesRegex(AimodelManifestError, "no CoreAI source"):
      aimodel_manifest.manifest_from_asset(root / "empty.aimodel")

  def test_summary_with_invalid_port_names_is_rejected(self):
    summary = _FakeSummary({
        "f": ([("n" * 256, "NDArray (Float32, 1)")], []),
    })
    with self.assertRaisesRegex(
        AimodelManifestError, "function 'f': .* limited to 255 bytes"
    ):
      aimodel_manifest.manifest_from_summary(summary)
    summary = _FakeSummary({
        "f": (
            [("x", "NDArray (Float32, 1)"), ("x", "NDArray (Float32, 2)")],
            [],
        ),
    })
    with self.assertRaisesRegex(
        AimodelManifestError, "function 'f': .* duplicate input names"
    ):
      aimodel_manifest.manifest_from_summary(summary)

  def test_summary_without_functions_is_rejected(self):
    with self.assertRaisesRegex(AimodelManifestError, "declares no functions"):
      aimodel_manifest.manifest_from_summary(_FakeSummary({}))

  def test_summary_without_function_states_is_accepted(self):
    summary = _FakeSummary({"f": ([], [("y", "NDArray (Int16, 4)")])})
    self.assertEqual(
        aimodel_manifest.manifest_from_summary(summary),
        [LcaiFunction("f", [], [LcaiPort("y", (4,), ElementType.INT16)])],
    )


class _StatefulFakeSummary(_FakeSummary):
  """A fake summary that also reports `function_states`, like the SDK's."""

  def __init__(self, functions, states):
    super().__init__(functions)
    self._states = states

  def function_states(self, function_name: str) -> list[tuple[str, str]]:
    return list(self._states.get(function_name, ()))


class FunctionStatesTest(googletest.TestCase):

  def test_summary_without_function_states_reports_no_states(self):
    summary = _FakeSummary({"f": ([], [("y", "NDArray (Int8, 1)")])})
    self.assertEqual(aimodel_manifest.function_state_names(summary, "f"), [])

  def test_states_are_reported_and_rejected(self):
    summary = _StatefulFakeSummary(
        {
            "step": (
                [("x", "NDArray (Float32, 2)")],
                [("y", "NDArray (Float32, 2)")],
            ),
            "plain": ([], [("y", "NDArray (Float32, 2)")]),
        },
        {"step": [("k_cache", "NDArray (Float16, 4)"), ("v_cache", "x")]},
    )
    self.assertEqual(
        aimodel_manifest.function_state_names(summary, "step"),
        ["k_cache", "v_cache"],
    )
    self.assertEqual(
        aimodel_manifest.function_state_names(summary, "plain"), []
    )
    self.assertLen(
        aimodel_manifest.manifest_from_summary(summary, ["plain"]), 1
    )
    with self.assertRaisesRegex(
        AimodelManifestError,
        "function 'step' is stateful \\(states: k_cache, v_cache\\)",
    ):
      aimodel_manifest.manifest_from_summary(summary)

  def test_real_summary_reports_states(self):
    path = pathlib.Path(self.create_tempdir().full_path) / "state.aimodel"
    aimodel_test_util.build_stateful_aimodel(path, "step")
    summary = aimodel_test_util.load_summary(path)
    self.assertEqual(
        aimodel_manifest.function_state_names(summary, "step"), ["h"]
    )


class ParseTensorTypeTest(parameterized.TestCase):

  @parameterized.parameters(
      ("NDArray (Float32)", (), ElementType.FLOAT32),
      ("NDArray (Int8, 0)", (0,), ElementType.INT8),
      (f"NDArray (UInt16, 2 {_TIMES} 3)", (2, 3), ElementType.UINT16),
      (
          f"NDArray (UInt32, 1 {_TIMES} 2 {_TIMES} 3 {_TIMES} 4)",
          (1, 2, 3, 4),
          ElementType.UINT32,
      ),
      (f"NDArray (Int64, 100000 {_TIMES} 2)", (100000, 2), ElementType.INT64),
      ("NDArray (Bool, 2)", (2,), ElementType.BOOL),
  )
  def test_parses(self, type_string, shape, element_type):
    self.assertEqual(
        aimodel_manifest.parse_tensor_type(type_string), (shape, element_type)
    )

  @parameterized.named_parameters(
      ("dynamic", f"NDArray (Float32, ? {_TIMES} 3)", "dynamic dimension 0"),
      ("negative", "NDArray (Float32, -1)", "malformed dimension 0: '-1'"),
      ("empty_dim", f"NDArray (Float32, 2 {_TIMES} )", "malformed dimension 1"),
      ("ascii_x", "NDArray (Float32, 2 x 3)", "malformed dimension 0"),
      ("too_large", f"NDArray (Float32, {1 << 63})", "64-bit range"),
      ("unknown_type", "NDArray (Float128, 2)", "'Float128', which LCAI"),
      ("int4", "NDArray (Int4, 2)", "'Int4', which the Apple CoreAI dispatch"),
      ("image", f"Image (6 {_TIMES} 4, 32BGRA)", "not a tensor \\(Image ports"),
      (
          "handle",
          "Handle (NDArray (Float32, 2))",
          "not a tensor \\(Handle ports",
      ),
      ("garbage", "tensor<2x3xf32>", "not a CoreAI tensor type"),
      ("empty", "", "not a CoreAI tensor type"),
  )
  def test_rejects(self, type_string, message):
    with self.assertRaisesRegex(AimodelManifestError, message):
      aimodel_manifest.parse_tensor_type(type_string)


if __name__ == "__main__":
  googletest.main()
