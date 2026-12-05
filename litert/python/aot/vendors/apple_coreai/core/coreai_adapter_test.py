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

import json
import pathlib

from absl import flags
import numpy as np

from absl.testing import absltest as googletest
from litert.python.aot.vendors.apple_coreai.core import coreai_adapter

_COREAI_CORE_VERSION = flags.DEFINE_string(
    "coreai_core_version",
    None,
    "The coreai-core version that the Apple CoreAI SDK pip package requires"
    " (COREAI_CORE_VERSION in litert/version.bzl).",
)

ca = coreai_adapter.ca


class SdkVersionTest(googletest.TestCase):

  def test_supported_version_passes(self):
    coreai_adapter.check_sdk_version(coreai_adapter.SUPPORTED_SDK_VERSION)

  def test_pip_package_requires_the_supported_version(self):
    self.assertEqual(
        _COREAI_CORE_VERSION.value, coreai_adapter.SUPPORTED_SDK_VERSION
    )

  def test_other_version_raises(self):
    with self.assertRaisesRegex(
        coreai_adapter.UnsupportedSdkVersionError, "9.9.9"
    ):
      coreai_adapter.check_sdk_version("9.9.9")

  def test_error_is_an_import_error(self):
    self.assertTrue(
        issubclass(coreai_adapter.UnsupportedSdkVersionError, ImportError)
    )


class PortSpecTest(googletest.TestCase):

  def test_rejects_empty_name(self):
    with self.assertRaisesRegex(ValueError, "named"):
      coreai_adapter.PortSpec("", (1,), ca.float32)

  def test_rejects_dynamic_shape(self):
    with self.assertRaisesRegex(ValueError, "static shape"):
      coreai_adapter.PortSpec("x", (-1, 2), ca.float32)


class AuthoringTest(googletest.TestCase):

  def test_value_introspection(self):
    with coreai_adapter.module_scope() as scope:
      graph = scope.new_graph(
          "main",
          [coreai_adapter.PortSpec("x", (2, 3), ca.float16)],
      )
      (x,) = graph.arguments
      self.assertEqual(coreai_adapter.shape_of(x), (2, 3))
      self.assertEqual(coreai_adapter.dtype_of(x), ca.float16)
      self.assertTrue(coreai_adapter.is_value(x))
      self.assertFalse(coreai_adapter.is_value(np.zeros(2)))
      with graph.block():
        constant = coreai_adapter.constant(np.arange(6, dtype=np.int32))
        self.assertEqual(coreai_adapter.shape_of(constant), (6,))
        self.assertEqual(coreai_adapter.dtype_of(constant), ca.int32)
        scalar = coreai_adapter.constant(np.float32(0.5))
        self.assertEqual(coreai_adapter.shape_of(scalar), ())
        self.assertEqual(coreai_adapter.dtype_of(scalar), ca.float32)
        transposed = coreai_adapter.constant(
            np.arange(6, dtype=np.float32).reshape(2, 3).T
        )
        self.assertEqual(coreai_adapter.shape_of(transposed), (3, 2))
        sub_byte = coreai_adapter.constant(
            np.array([-8, 7], dtype=np.int8), dtype=ca.int4
        )
        self.assertEqual(coreai_adapter.dtype_of(sub_byte), ca.int4)
        graph.set_outputs({"y": ca.cast(x, ca.float32)})

  def test_duplicate_graph_name_rejected(self):
    spec = coreai_adapter.PortSpec("x", (1,), ca.float32)
    with coreai_adapter.module_scope() as scope:
      graph = scope.new_graph("main", [spec])
      with graph.block():
        graph.set_outputs({"y": graph.arguments[0]})
      with self.assertRaisesRegex(ValueError, "main"):
        scope.new_graph("main", [spec])

  def test_graph_requires_outputs(self):
    with coreai_adapter.module_scope() as scope:
      graph = scope.new_graph(
          "main", [coreai_adapter.PortSpec("x", (1,), ca.float32)]
      )
      with self.assertRaisesRegex(ValueError, "at least one output"):
        graph.set_outputs({})
      with graph.block():
        graph.set_outputs({"y": graph.arguments[0]})

  def test_discard_graph_releases_name_and_keeps_module_valid(self):
    spec = coreai_adapter.PortSpec("x", (1,), ca.float32)
    with coreai_adapter.module_scope() as scope:
      abandoned = scope.new_graph("main", [spec])
      with abandoned.block():
        ca.relu(abandoned.arguments[0])  # Never terminated.
      scope.discard_graph(abandoned)
      self.assertNotIn("@main", coreai_adapter.module_text(scope.module))
      graph = scope.new_graph("main", [spec])
      with graph.block():
        graph.set_outputs({"y": graph.arguments[0]})
    coreai_adapter.verify(scope.module)
    path = pathlib.Path(self.create_tempdir().full_path) / "model.aimodel"
    coreai_adapter.compile_to_asset(scope.module, path)
    self.assertEqual(coreai_adapter.function_names(path), ["main"])

  def test_public_graph_names_must_be_unique(self):
    spec = coreai_adapter.PortSpec("x", (1,), ca.float32)
    with coreai_adapter.module_scope() as scope:
      graph = scope.new_graph("main", [spec])
      with graph.block():
        graph.set_outputs({"y": graph.arguments[0]})
      with self.assertRaisesRegex(ValueError, "already contains .* 'main'"):
        scope.new_graph("main", [spec])
      with self.assertRaisesRegex(ValueError, "must not be empty"):
        scope.new_graph("", [spec])
      with self.assertRaisesRegex(ValueError, "already contains .* 'main'"):
        scope.reserve_names(["main"])
      with self.assertRaisesRegex(ValueError, "must not be empty"):
        scope.reserve_names([""])

  def test_private_graphs_are_renamed_away_from_taken_and_reserved_names(self):
    spec = coreai_adapter.PortSpec("x", (1,), ca.float32)
    with coreai_adapter.module_scope() as scope:
      scope.reserve_names(["helper_0", "helper_0_1"])
      # Taken by an existing public graph.
      public = scope.new_graph("main", [spec])
      with public.block():
        public.set_outputs({"y": public.arguments[0]})
      renamed = scope.new_graph("main", [spec], private=True)
      self.assertEqual(renamed.name, "main_1")
      with renamed.block():
        renamed.set_outputs({"y": renamed.arguments[0]})
      # Reserved for a public graph; the first free variant is used.
      helper = scope.new_graph("helper_0", [spec], private=True)
      self.assertEqual(helper.name, "helper_0_2")
      with helper.block():
        helper.set_outputs({"y": helper.arguments[0]})
      # The reserved names are still available to their public graphs.
      for name in ("helper_0", "helper_0_1"):
        graph = scope.new_graph(name, [spec])
        with graph.block():
          graph.set_outputs({"y": graph.arguments[0]})
      # Discarding a private graph frees its name, not the reservation.
      scope.discard_graph(renamed)
      again = scope.new_graph("main", [spec], private=True)
      self.assertEqual(again.name, "main_1")
      with again.block():
        again.set_outputs({"y": again.arguments[0]})
      third = scope.new_graph("helper_0", [spec], private=True)
      self.assertEqual(third.name, "helper_0_3")
      with third.block():
        third.set_outputs({"y": third.arguments[0]})
      # Checked before the scope exits: the SDK's exit-time rewrite drops
      # private graphs that nothing invokes.
      text = coreai_adapter.module_text(scope.module)
      for symbol in (
          "@main(",
          "@main_1(",
          "@helper_0(",
          "@helper_0_1(",
          "@helper_0_2(",
          "@helper_0_3(",
      ):
        self.assertIn(symbol, text)

  def test_op_location_is_recorded(self):
    with coreai_adapter.module_scope() as scope:
      graph = scope.new_graph(
          "main", [coreai_adapter.PortSpec("x", (2,), ca.float32)]
      )
      with graph.block():
        with coreai_adapter.op_location("main", 7):
          y = ca.relu(graph.arguments[0])
        self.assertEqual(y.defining_op.debug_info.filename, "main")
        self.assertEqual(y.defining_op.debug_info.line, 7)
        graph.set_outputs({"y": y})

  def test_parse_attribute_round_trips(self):
    with coreai_adapter.module_scope():
      attribute = coreai_adapter.parse_attribute("42 : si64")
      self.assertEqual(str(attribute), "42 : si64")

  def test_composite_graph_precedes_main_in_module(self):
    spec = coreai_adapter.PortSpec("x", (2,), ca.float32)
    with coreai_adapter.module_scope() as scope:
      main = scope.new_graph("main", [spec])
      with main.block():
        decl = coreai_adapter.parse_attribute(
            '#coreai.composite_declaration<"test_op" = {input_names = ["x"],'
            ' op_attrs = {version = 1 : si64}, output_names = ["y"]}>'
        )
        helper = scope.new_graph(
            "test_op_0", [spec], private=True, composite_decl=decl
        )
        with helper.block():
          helper.set_outputs({"y": ca.relu(helper.arguments[0])})
        (res,) = helper.invoke(main.arguments[0])
        main.set_outputs({"y": res})
      text = coreai_adapter.module_text(scope.module)
      self.assertLess(text.index("@test_op_0("), text.index("@main("))

  def test_compile_to_asset_requires_suffix(self):
    with coreai_adapter.module_scope() as scope:
      graph = scope.new_graph(
          "main", [coreai_adapter.PortSpec("x", (1,), ca.float32)]
      )
      with graph.block():
        graph.set_outputs({"y": graph.arguments[0]})
    path = pathlib.Path(self.create_tempdir().full_path) / "model.bin"
    with self.assertRaisesRegex(ValueError, ".aimodel"):
      coreai_adapter.compile_to_asset(scope.module, path)


class CompileAndRunTest(googletest.TestCase):

  def test_named_ports_private_helper_and_cpu_execution(self):
    x_spec = coreai_adapter.PortSpec("serving_default_x:0", (2, 3), ca.float32)
    y_spec = coreai_adapter.PortSpec("serving_default_y:0", (2, 3), ca.float32)
    with coreai_adapter.module_scope() as scope:
      main = scope.new_graph("main", [x_spec, y_spec])
      x, y = main.arguments
      with main.block():
        total = ca.broadcasting_add(x, y)
        # A private helper graph created while `main`'s block is active.
        helper = scope.new_graph(
            "helper_0",
            [coreai_adapter.PortSpec("input", (2, 3), ca.float32)],
            private=True,
            no_inline=True,
        )
        with helper.block():
          (value,) = helper.arguments
          doubled = ca.broadcasting_mul(
              value, coreai_adapter.constant(np.float32(2.0))
          )
          helper.set_outputs({"output": doubled})
        (result,) = helper.invoke(total)
        main.set_outputs({
            "StatefulPartitionedCall:0": result,
            "StatefulPartitionedCall:1": total,
        })
    text = coreai_adapter.module_text(scope.module)
    self.assertIn("serving_default_x:0", text)
    self.assertIn("StatefulPartitionedCall:1", text)

    path = pathlib.Path(self.create_tempdir().full_path) / "model.aimodel"
    coreai_adapter.compile_to_asset(scope.module, path)
    self.assertTrue(path.is_dir())
    # Private helper graphs are omitted by OS CoreAI.framework's public
    # function list on macOS, while the stub CPU runtime lists both.
    names = coreai_adapter.function_names(path)
    self.assertIn("main", names)
    self.assertLessEqual(set(names), {"main", "helper_0"})

    x_data = np.arange(6, dtype=np.float32).reshape(2, 3)
    y_data = np.full((2, 3), -2.0, dtype=np.float32)
    outputs = coreai_adapter.run_asset(
        path,
        "main",
        {"serving_default_x:0": x_data, "serving_default_y:0": y_data},
    )
    self.assertCountEqual(
        outputs, ["StatefulPartitionedCall:0", "StatefulPartitionedCall:1"]
    )
    np.testing.assert_allclose(
        outputs["StatefulPartitionedCall:1"], x_data + y_data
    )
    np.testing.assert_allclose(
        outputs["StatefulPartitionedCall:0"], 2 * (x_data + y_data)
    )

  def test_compile_to_asset_is_deterministic(self):
    def build() -> coreai_adapter.Module:
      with coreai_adapter.module_scope() as scope:
        graph = scope.new_graph(
            "main", [coreai_adapter.PortSpec("x", (2,), ca.float32)]
        )
        with graph.block():
          graph.set_outputs({"y": ca.relu(graph.arguments[0])})
      return scope.module

    root = pathlib.Path(self.create_tempdir().full_path)
    paths = [root / f"bundle_{index}.aimodel" for index in range(3)]
    for path in paths:
      asset = coreai_adapter.compile_to_asset(build(), path)
      self.assertIsNone(asset.metadata.creation_date)
    bundles = [
        {
            file.relative_to(path).as_posix(): file.read_bytes()
            for file in path.rglob("*")
            if file.is_file()
        }
        for path in paths
    ]
    self.assertIn("main.mlirb", bundles[0])
    self.assertIn("metadata.json", bundles[0])
    for bundle in bundles[1:]:
      self.assertEqual(bundle, bundles[0])
    metadata = json.loads(bundles[0]["metadata.json"])
    self.assertEqual(list(metadata), sorted(metadata))
    self.assertNotIn("creation_date", metadata)

  def test_run_asset_functions_shares_one_load(self):
    with coreai_adapter.module_scope() as scope:
      for name, scale in (("double", 2.0), ("triple", 3.0)):
        graph = scope.new_graph(
            name, [coreai_adapter.PortSpec("x", (2,), ca.float32)]
        )
        with graph.block():
          graph.set_outputs({
              "y": ca.broadcasting_mul(
                  graph.arguments[0], coreai_adapter.constant(np.float32(scale))
              )
          })
    path = pathlib.Path(self.create_tempdir().full_path) / "model.aimodel"
    coreai_adapter.compile_to_asset(scope.module, path)
    x = np.array([1.0, -4.0], dtype=np.float32)
    outputs = coreai_adapter.run_asset_functions(
        path, {"double": {"x": x}, "triple": {"x": x}}
    )
    self.assertEqual(set(outputs), {"double", "triple"})
    np.testing.assert_allclose(outputs["double"]["y"], 2 * x)
    np.testing.assert_allclose(outputs["triple"]["y"], 3 * x)

  def test_run_asset_rejects_unknown_function(self):
    with coreai_adapter.module_scope() as scope:
      graph = scope.new_graph(
          "main", [coreai_adapter.PortSpec("x", (1,), ca.float32)]
      )
      with graph.block():
        graph.set_outputs({"y": graph.arguments[0]})
    path = pathlib.Path(self.create_tempdir().full_path) / "model.aimodel"
    coreai_adapter.compile_to_asset(scope.module, path)
    with self.assertRaises(KeyError):
      coreai_adapter.run_asset(
          path, "missing", {"x": np.zeros(1, dtype=np.float32)}
      )


if __name__ == "__main__":
  googletest.main()
