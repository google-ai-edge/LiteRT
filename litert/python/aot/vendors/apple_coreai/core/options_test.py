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

import dataclasses
import types
from typing import Any

from absl.testing import parameterized
import numpy as np

from absl.testing import absltest as googletest
from litert.python.aot.vendors.apple_coreai.core import layout
from litert.python.aot.vendors.apple_coreai.core import options

CompilerOptions = options.CompilerOptions
Layout = layout.Layout
LayoutPolicy = options.LayoutPolicy
PortKind = options.PortKind
Precision = options.Precision
IoDType = options.IoDType


class CompilerOptionsTest(parameterized.TestCase):

  def test_defaults(self):
    opts = CompilerOptions()
    self.assertIs(opts.precision, Precision.PRESERVE)
    self.assertIs(opts.io_dtype, IoDType.PRESERVE)
    self.assertIs(opts.io_layout, LayoutPolicy.PRESERVE)
    self.assertIs(opts.activation_layout, LayoutPolicy.NCHW)
    self.assertFalse(opts.fp16_activation)
    self.assertEqual(opts.quantized_compute_dtype, np.dtype(np.float32))
    self.assertIs(opts.target_activation_layout, Layout.NCHW)
    self.assertIs(opts.layout_planner, options.LayoutPlanner.COST)
    self.assertIs(opts.requantize, options.RequantizePolicy.PER_OP)
    self.assertIs(opts.effective_requantize, options.RequantizePolicy.PER_OP)
    self.assertEmpty(opts.lowerings)
    self.assertIs(opts.compute_unit, options.ComputeUnit.AUTO)

  def test_is_frozen(self):
    opts = CompilerOptions()
    with self.assertRaises(dataclasses.FrozenInstanceError):
      setattr(opts, "precision", Precision.FP16)

  def test_fp16(self):
    opts = CompilerOptions(precision=Precision.FP16, io_dtype=IoDType.FP16)
    self.assertTrue(opts.fp16_activation)
    self.assertEqual(opts.quantized_compute_dtype, np.dtype(np.float16))
    self.assertIs(opts.requantize, options.RequantizePolicy.PER_OP)
    self.assertIs(opts.effective_requantize, options.RequantizePolicy.BOUNDARY)

  def test_effective_requantize_respects_boundary_under_preserve(self):
    opts = CompilerOptions(requantize=options.RequantizePolicy.BOUNDARY)
    self.assertIs(opts.effective_requantize, options.RequantizePolicy.BOUNDARY)

  def test_fp16_io_requires_fp16_precision(self):
    with self.assertRaisesRegex(ValueError, "requires precision=fp16"):
      CompilerOptions(io_dtype=IoDType.FP16)

  def test_rejects_string_values_in_constructor(self):
    untyped: dict[str, Any] = {"precision": "fp16"}
    with self.assertRaisesRegex(TypeError, "precision must be a Precision"):
      CompilerOptions(**untyped)

  def test_default_lowerings(self):
    opts = CompilerOptions()
    for op, choices in options.LOWERING_CHOICES.items():
      self.assertEqual(opts.lowering(op), choices[0])

  def test_lowering_choices(self):
    self.assertEqual(
        dict(options.LOWERING_CHOICES),
        {
            "HARD_SWISH": ("composite", "primitive"),
            "SOFTMAX": ("guarded", "primitive"),
            "AVERAGE_POOL_2D": ("primitive", "composite"),
            "DEPTH_TO_SPACE": ("primitive", "composite"),
            "FULLY_CONNECTED": ("matmul", "conv"),
            "BATCH_MATMUL": ("matmul", "conv"),
            "DEQUANTIZE": (
                "dequantize",
                "blockwise_shift_scale",
                "materialize",
            ),
            "EMBEDDING_LOOKUP": ("auto", "gather", "one_hot"),
            "STABLEHLO_COMPOSITE:odml.rms_norm": (
                "composite",
                "primitive",
                "decomposition",
            ),
        },
    )

  def test_lowering_override(self):
    opts = CompilerOptions(lowerings={"HARD_SWISH": "primitive"})
    self.assertEqual(opts.lowering("HARD_SWISH"), "primitive")
    self.assertEqual(opts.lowering("DEPTH_TO_SPACE"), "primitive")
    self.assertIsInstance(opts.lowerings, types.MappingProxyType)
    mutable_view: Any = opts.lowerings
    with self.assertRaises(TypeError):
      mutable_view["HARD_SWISH"] = "composite"

  def test_lowering_unknown_operator(self):
    with self.assertRaisesRegex(ValueError, "No alternative lowerings"):
      CompilerOptions(lowerings={"ADD": "composite"})

  def test_lowering_unknown_choice(self):
    with self.assertRaisesRegex(ValueError, "Unsupported lowering"):
      CompilerOptions(lowerings={"FULLY_CONNECTED": "composite"})

  def test_embedding_lookup_lowering_choices(self):
    self.assertEqual(CompilerOptions().lowering("EMBEDDING_LOOKUP"), "auto")
    for choice in ("auto", "gather", "one_hot"):
      opts = CompilerOptions(lowerings={"EMBEDDING_LOOKUP": choice})
      self.assertEqual(opts.lowering("EMBEDDING_LOOKUP"), choice)
    with self.assertRaisesRegex(ValueError, "Unsupported lowering"):
      CompilerOptions(lowerings={"EMBEDDING_LOOKUP": "matmul"})

  def test_softmax_lowering_choices(self):
    self.assertEqual(CompilerOptions().lowering("SOFTMAX"), "guarded")
    for choice in ("guarded", "primitive"):
      opts = CompilerOptions(lowerings={"SOFTMAX": choice})
      self.assertEqual(opts.lowering("SOFTMAX"), choice)
    with self.assertRaisesRegex(ValueError, "Unsupported lowering"):
      CompilerOptions(lowerings={"SOFTMAX": "composite"})

  def test_lowering_of_unconfigurable_operator_raises(self):
    with self.assertRaises(KeyError):
      CompilerOptions().lowering("ADD")

  def test_source_layout_defaults_to_nhwc(self):
    opts = CompilerOptions()
    self.assertIs(opts.source_layout(), Layout.NHWC)
    self.assertIs(opts.source_layout(PortKind.INPUT), Layout.NHWC)
    self.assertIs(opts.source_layout(PortKind.OUTPUT), Layout.NHWC)

  def test_source_layout_declarations(self):
    opts = CompilerOptions(
        source_activation_layout=Layout.NCHW,
        source_output_layout=Layout.NHWC,
    )
    self.assertIs(opts.source_layout(), Layout.NCHW)
    self.assertIs(opts.source_layout(PortKind.INPUT), Layout.NCHW)
    self.assertIs(opts.source_layout(PortKind.OUTPUT), Layout.NHWC)

  def test_public_layout(self):
    preserve = CompilerOptions(source_input_layout=Layout.NCHW)
    self.assertIs(preserve.public_layout(PortKind.INPUT), Layout.NCHW)
    self.assertIs(preserve.public_layout(PortKind.OUTPUT), Layout.NHWC)
    nchw = CompilerOptions(io_layout=LayoutPolicy.NCHW)
    self.assertIs(nchw.public_layout(PortKind.INPUT), Layout.NCHW)
    self.assertIs(nchw.public_layout(PortKind.OUTPUT), Layout.NCHW)

  def test_target_activation_layout(self):
    opts = CompilerOptions(activation_layout=LayoutPolicy.NCHW)
    self.assertIs(opts.target_activation_layout, Layout.NCHW)

  def test_from_mapping_accepts_strings_and_enums(self):
    opts = CompilerOptions.from_mapping({
        "precision": "fp16",
        "io_dtype": IoDType.FP16,
        "io_layout": "nchw",
        "activation_layout": LayoutPolicy.NCHW,
        "source_input_layout": "nchw",
        "source_output_layout": None,
        "layout_planner": "greedy",
        "requantize": "boundary",
        "lowerings": {"DEQUANTIZE": "blockwise_shift_scale"},
        "compute_unit": "gpu",
    })
    self.assertEqual(
        opts,
        CompilerOptions(
            precision=Precision.FP16,
            io_dtype=IoDType.FP16,
            io_layout=LayoutPolicy.NCHW,
            activation_layout=LayoutPolicy.NCHW,
            source_input_layout=Layout.NCHW,
            layout_planner=options.LayoutPlanner.GREEDY,
            requantize=options.RequantizePolicy.BOUNDARY,
            lowerings={"DEQUANTIZE": "blockwise_shift_scale"},
            compute_unit=options.ComputeUnit.GPU,
        ),
    )

  def test_from_mapping_empty(self):
    self.assertEqual(CompilerOptions.from_mapping({}), CompilerOptions())

  def test_from_mapping_unknown_key(self):
    with self.assertRaisesRegex(
        ValueError, r"Unknown compiler options \['nchw_io'\]"
    ):
      CompilerOptions.from_mapping({"nchw_io": True})

  @parameterized.parameters(
      ("precision", "fp32"),
      ("io_layout", "nhcw"),
      ("source_activation_layout", "preserve"),
      ("layout_planner", "optimal"),
      ("requantize", "never"),
      ("compute_unit", "cpu"),
  )
  def test_from_mapping_unknown_value(self, name, value):
    with self.assertRaisesRegex(ValueError, f"{name} must be one of"):
      CompilerOptions.from_mapping({name: value})

  def test_partition_cpu_ops_default_and_validation(self):
    self.assertFalse(CompilerOptions().partition_cpu_ops)
    opts = CompilerOptions.from_mapping({"partition_cpu_ops": True})
    self.assertTrue(opts.partition_cpu_ops)
    with self.assertRaisesRegex(TypeError, "partition_cpu_ops must be a bool"):
      CompilerOptions(partition_cpu_ops="true")  # type: ignore[arg-type]
    with self.assertRaisesRegex(
        ValueError, "partition_cpu_ops=True requires io_dtype=preserve"
    ):
      CompilerOptions(
          precision=options.Precision.FP16,
          io_dtype=options.IoDType.FP16,
          partition_cpu_ops=True,
      )
    with self.assertRaisesRegex(
        ValueError, "partition_cpu_ops=True requires io_dtype=preserve"
    ):
      CompilerOptions(
          io_layout=options.LayoutPolicy.NCHW,
          partition_cpu_ops=True,
      )
    self.assertFalse(CompilerOptions().host_cast_fp32_inputs)
    self.assertTrue(
        CompilerOptions.from_mapping(
            {"host_cast_fp32_inputs": True}
        ).host_cast_fp32_inputs
    )
    with self.assertRaisesRegex(
        TypeError, "host_cast_fp32_inputs must be a bool"
    ):
      CompilerOptions(host_cast_fp32_inputs="true")  # type: ignore[arg-type]


if __name__ == "__main__":
  googletest.main()
