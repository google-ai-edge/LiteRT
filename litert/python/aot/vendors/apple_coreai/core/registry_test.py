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

import types
from typing import Any

from flatbuffers import flexbuffers

from absl.testing import absltest as googletest
from litert.python.aot.vendors.apple_coreai.core import registry
from litert.python.litert_model import litert_model as ir
from tflite.python import schema_py_generated as schema_fb  # pylint: disable=g-direct-tensorflow-import

LayoutClass = registry.LayoutClass
OpRegistration = registry.OpRegistration


def _translate(ctx, op):
  del ctx, op
  return None


class _Graph:
  """A subgraph to which operators with `n` float inputs are added."""

  def __init__(self):
    self.model = ir.Model.create()
    self.subgraph = self.model.add_subgraph("main")

  def tensor(self) -> ir.Tensor:
    return self.subgraph.add_tensor(
        shape=(2,), element_type=ir.ElementType.FLOAT32
    )

  def op(
      self,
      code: ir.OpCode,
      inputs: list[ir.Tensor | None],
      custom_code: str | None = None,
  ) -> ir.Op:
    return self.subgraph.add_op(
        code, inputs, [self.tensor()], custom_code=custom_code
    )


class OpRegistrationTest(googletest.TestCase):

  def test_defaults(self):
    registration = OpRegistration(_translate)
    self.assertIs(registration.layout_class, LayoutClass.OPAQUE)
    self.assertEqual(registration.parameter_inputs, ())
    self.assertFalse(registration.handles_fused_activation)
    self.assertEqual(registration.name, "_translate")

  def test_traits(self):
    registration = OpRegistration(
        _translate,
        layout_class=LayoutClass.SPATIAL,
        parameter_inputs=(1, 2),
        handles_fused_activation=True,
    )
    self.assertIs(registration.layout_class, LayoutClass.SPATIAL)
    self.assertEqual(registration.parameter_inputs, (1, 2))
    self.assertTrue(registration.handles_fused_activation)

  def test_is_frozen_and_hashable(self):
    registration = OpRegistration(_translate, parameter_inputs=(1,))
    self.assertEqual(
        hash(registration),
        hash(OpRegistration(_translate, parameter_inputs=(1,))),
    )

  def test_rejects_bad_positions(self):
    with self.assertRaisesRegex(ValueError, "non-negative"):
      OpRegistration(_translate, parameter_inputs=(0, -2))
    with self.assertRaisesRegex(ValueError, "unique"):
      OpRegistration(_translate, parameter_inputs=(1, 1))
    not_ints: Any = ("1",)
    with self.assertRaisesRegex(TypeError, "integer positions"):
      OpRegistration(_translate, parameter_inputs=not_ints)

  def test_rejects_non_callable(self):
    not_callable: Any = "ADD"
    with self.assertRaisesRegex(TypeError, "callable"):
      OpRegistration(not_callable)

  def test_rejects_non_enum_layout_class(self):
    layout_class: Any = "spatial"
    with self.assertRaisesRegex(TypeError, "layout_class must be a"):
      OpRegistration(_translate, layout_class=layout_class)

  def test_pass_trait_defaults(self):
    registration = OpRegistration(_translate)
    self.assertIsNone(registration.data_inputs)
    self.assertIsNone(registration.axis_remap)
    self.assertEqual(registration.precision_sensitive_inputs, ())
    self.assertEqual(registration.narrowable_inputs, ())
    self.assertFalse(registration.natively_quantized)

  def test_pass_traits(self):
    remap = registry.AxisRemap(check=lambda op: None, apply=lambda op, p: None)
    registration = OpRegistration(
        _translate,
        layout_class=LayoutClass.AXIS,
        parameter_inputs=(2,),
        data_inputs=(0, 1),
        axis_remap=remap,
        precision_sensitive_inputs=(0,),
        narrowable_inputs=(1,),
        natively_quantized=True,
    )
    self.assertEqual(registration.parameter_inputs, (2,))
    self.assertEqual(registration.data_inputs, (0, 1))
    self.assertIs(registration.axis_remap, remap)
    self.assertEqual(registration.precision_sensitive_inputs, (0,))
    self.assertEqual(registration.narrowable_inputs, (1,))
    self.assertTrue(registration.natively_quantized)
    hash(registration)

  def test_rejects_bad_trait_positions(self):
    for name in (
        "data_inputs",
        "precision_sensitive_inputs",
        "narrowable_inputs",
    ):
      with self.subTest(name):
        negative: dict[str, Any] = {name: (-1,)}
        with self.assertRaisesRegex(ValueError, f"{name} positions"):
          OpRegistration(_translate, **negative)
        repeated: dict[str, Any] = {name: (1, 1)}
        with self.assertRaisesRegex(ValueError, "unique"):
          OpRegistration(_translate, **repeated)
        not_ints: dict[str, Any] = {name: ("0",)}
        with self.assertRaisesRegex(TypeError, "integer positions"):
          OpRegistration(_translate, **not_ints)

  def test_rejects_narrowable_parameters(self):
    with self.assertRaisesRegex(ValueError, "must not overlap"):
      OpRegistration(_translate, parameter_inputs=(1,), narrowable_inputs=(1,))

  def test_rejects_bad_axis_remap(self):
    not_a_remap: Any = lambda op, perm: None
    with self.assertRaisesRegex(TypeError, "axis_remap must be an AxisRemap"):
      OpRegistration(_translate, axis_remap=not_a_remap)


class AxisRemapTest(googletest.TestCase):

  def test_defaults(self):
    remap = registry.AxisRemap(check=lambda op: None, apply=lambda op, p: None)
    self.assertEqual(remap.data_inputs, (0,))
    self.assertIsNone(remap.dropped_axes)
    every_input = registry.AxisRemap(
        check=lambda op: None, apply=lambda op, p: None, data_inputs=None
    )
    self.assertIsNone(every_input.data_inputs)

  def test_validation(self):
    not_callable: Any = "check"
    with self.assertRaisesRegex(TypeError, "must be callable"):
      registry.AxisRemap(check=not_callable, apply=lambda op, p: None)
    with self.assertRaisesRegex(TypeError, "dropped_axes"):
      registry.AxisRemap(
          check=lambda op: None,
          apply=lambda op, p: None,
          dropped_axes=not_callable,
      )
    with self.assertRaisesRegex(ValueError, "data_inputs positions"):
      registry.AxisRemap(
          check=lambda op: None, apply=lambda op, p: None, data_inputs=(-1,)
      )


class OpNameTest(googletest.TestCase):

  def test_builtin_and_custom(self):
    graph = _Graph()
    x = graph.tensor()
    self.assertEqual(registry.op_name(graph.op(ir.OpCode.ADD, [x, x])), "ADD")
    self.assertEqual(
        registry.op_name(graph.op(ir.OpCode.CONV_2D, [x, x, None])), "CONV_2D"
    )
    custom = graph.op(ir.OpCode.CUSTOM, [x], custom_code="MyCustomOp")
    self.assertEqual(registry.op_name(custom), "MyCustomOp")

  def test_lookup(self):
    graph = _Graph()
    x = graph.tensor()
    add = OpRegistration(_translate)
    ops = registry.build_registry({"ADD": add})
    self.assertIs(registry.lookup(ops, graph.op(ir.OpCode.ADD, [x, x])), add)
    self.assertIsNone(registry.lookup(ops, graph.op(ir.OpCode.MUL, [x, x])))

  def test_stablehlo_composite_name_and_attributes(self):
    graph = _Graph()
    x = graph.tensor()
    unnamed = graph.op(ir.OpCode.STABLEHLO_COMPOSITE, [x])
    self.assertIsNone(registry.composite_name(unnamed))
    self.assertEqual(registry.op_name(unnamed), "STABLEHLO_COMPOSITE")
    self.assertEqual(registry.composite_attributes(unnamed), {})

    opts = schema_fb.StableHLOCompositeOptionsT()
    opts.name = "odml.rms_norm"
    opts.decompositionSubgraphIndex = 1
    opts.version = 1
    opts.compositeAttributes = list(flexbuffers.Dumps({"epsilon": 1e-6}))
    opts.compositeAttributesFormat = schema_fb.CustomOptionsFormat.FLEXBUFFERS
    named = graph.op(ir.OpCode.STABLEHLO_COMPOSITE, [x])
    named.set_builtin_options(opts)
    self.assertEqual(registry.composite_name(named), "odml.rms_norm")
    self.assertEqual(
        registry.op_name(named), "STABLEHLO_COMPOSITE:odml.rms_norm"
    )
    attrs = registry.composite_attributes(named)
    self.assertEqual(set(attrs), {"epsilon"})
    self.assertAlmostEqual(attrs["epsilon"], 1e-6, places=10)

    rms = OpRegistration(_translate)
    ops = registry.build_registry({"STABLEHLO_COMPOSITE:odml.rms_norm": rms})
    self.assertIs(registry.lookup(ops, named), rms)
    self.assertIsNone(registry.lookup(ops, unnamed))

    # Non-composite operators return None / empty attributes.
    add_op = graph.op(ir.OpCode.ADD, [x, x])
    self.assertIsNone(registry.composite_options(add_op))
    self.assertIsNone(registry.composite_name(add_op))
    self.assertEqual(registry.composite_attributes(add_op), {})

  def test_composite_attributes_rejects_non_map_flexbuffer(self):
    graph = _Graph()
    x = graph.tensor()
    opts = schema_fb.StableHLOCompositeOptionsT()
    opts.name = "odml.rms_norm"
    opts.compositeAttributes = list(flexbuffers.Dumps([1, 2, 3]))
    op = graph.op(ir.OpCode.STABLEHLO_COMPOSITE, [x])
    op.set_builtin_options(opts)
    with self.assertRaisesRegex(ValueError, "expected FlexBuffers map"):
      registry.composite_attributes(op)


class BuildRegistryTest(googletest.TestCase):

  def test_merges_groups(self):
    add = OpRegistration(_translate, layout_class=LayoutClass.AGNOSTIC)
    conv = OpRegistration(_translate, layout_class=LayoutClass.SPATIAL)
    merged = registry.build_registry({"ADD": add}, {"CONV_2D": conv})
    self.assertEqual(dict(merged), {"ADD": add, "CONV_2D": conv})
    self.assertIsInstance(merged, types.MappingProxyType)

  def test_empty(self):
    self.assertEmpty(registry.build_registry())

  def test_rejects_duplicates(self):
    add = OpRegistration(_translate)
    with self.assertRaisesRegex(ValueError, "'ADD' is registered twice"):
      registry.build_registry({"ADD": add}, {"ADD": add})

  def test_rejects_empty_names(self):
    with self.assertRaisesRegex(ValueError, "must not be empty"):
      registry.build_registry({"": OpRegistration(_translate)})

  def test_rejects_bare_callables(self):
    group: Any = {"ADD": _translate}
    with self.assertRaisesRegex(TypeError, "OpRegistration"):
      registry.build_registry(group)


if __name__ == "__main__":
  googletest.main()
