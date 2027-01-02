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

"""Pins the complete operator set of the default registry and its traits."""

import types

from absl.testing import absltest as googletest
from litert.python.aot.vendors.apple_coreai.core import options as options_lib
from litert.python.aot.vendors.apple_coreai.core import registry
from litert.python.aot.vendors.apple_coreai.core.ops import all_ops

AG = registry.LayoutClass.AGNOSTIC
AX = registry.LayoutClass.AXIS
OP = registry.LayoutClass.OPAQUE
SP = registry.LayoutClass.SPATIAL
_BINARY = (0, 1)
_SELECT = (1, 2)

# name: (family, layout class, parameter inputs, narrowable inputs,
#        precision-sensitive inputs, handles fused activation,
#        natively quantized)
_EXPECTED = {
    # elementwise
    "ADD": ("elementwise", AG, (), _BINARY, (), False, False),
    "SUB": ("elementwise", AG, (), _BINARY, (), False, False),
    "MUL": ("elementwise", AG, (), _BINARY, (), False, False),
    "DIV": ("elementwise", AG, (), _BINARY, (), False, False),
    "POW": ("elementwise", AG, (), (), (), False, False),
    "SQUARED_DIFFERENCE": ("elementwise", AG, (), _BINARY, (), False, False),
    "MAXIMUM": ("elementwise", AG, (), _BINARY, (), False, False),
    "MINIMUM": ("elementwise", AG, (), _BINARY, (), False, False),
    "FLOOR_DIV": ("elementwise", AG, (), _BINARY, (), False, False),
    "FLOOR_MOD": ("elementwise", AG, (), _BINARY, (), False, False),
    "RELU": ("elementwise", AG, (), (), (), False, False),
    "RELU_0_TO_1": ("elementwise", AG, (), (), (), False, False),
    "LEAKY_RELU": ("elementwise", AG, (), (), (), False, False),
    "ELU": ("elementwise", AG, (), (), (), False, False),
    "LOGISTIC": ("elementwise", AG, (), (), (), False, False),
    "TANH": ("elementwise", AG, (), (), (), False, False),
    "GELU": ("elementwise", AG, (), (), (), False, False),
    "HARD_SWISH": ("elementwise", AG, (), (), (), False, False),
    "EXP": ("elementwise", AG, (), (), (), False, False),
    "LOG": ("elementwise", AG, (), (), (), False, False),
    "SQRT": ("elementwise", AG, (), (), (), False, False),
    "ABS": ("elementwise", AG, (), (), (), False, False),
    "SIGN": ("elementwise", AG, (), (), (), False, False),
    "RSQRT": ("elementwise", AG, (), (), (0,), False, False),
    "COS": ("elementwise", AG, (), (), (0,), False, False),
    "SIN": ("elementwise", AG, (), (), (0,), False, False),
    "CAST": ("elementwise", AG, (), (), (), False, False),
    "EQUAL": ("elementwise", AG, (), _BINARY, (), False, False),
    "NOT_EQUAL": ("elementwise", AG, (), _BINARY, (), False, False),
    "GREATER": ("elementwise", AG, (), _BINARY, (), False, False),
    "LESS": ("elementwise", AG, (), _BINARY, (), False, False),
    "GREATER_EQUAL": ("elementwise", AG, (), _BINARY, (), False, False),
    "LESS_EQUAL": ("elementwise", AG, (), _BINARY, (), False, False),
    "LOGICAL_AND": ("elementwise", AG, (), (), (), False, False),
    "LOGICAL_OR": ("elementwise", AG, (), (), (), False, False),
    "LOGICAL_NOT": ("elementwise", AG, (), (), (), False, False),
    "SELECT_V2": ("elementwise", AG, (), _SELECT, (), False, False),
    "SELECT": ("elementwise", OP, (), _SELECT, (), False, False),
    "SOFTMAX": ("elementwise", OP, (), (), (), False, False),
    "L2_NORMALIZATION": ("elementwise", OP, (), (), (0,), True, False),
    # shape
    "RESHAPE": ("shape", OP, (), (), (), False, False),
    "TRANSPOSE": ("shape", OP, (1,), (), (), False, True),
    "SLICE": ("shape", AX, (2,), (1,), (), False, False),
    "STRIDED_SLICE": ("shape", AX, (1, 2, 3), (), (), False, False),
    "CONCATENATION": ("shape", AX, (), (), (), False, False),
    "PACK": ("shape", OP, (), (), (), False, False),
    "UNPACK": ("shape", OP, (), (), (), False, False),
    "PAD": ("shape", AX, (1,), (), (), False, False),
    "PADV2": ("shape", AX, (1, 2), (), (), False, False),
    "BROADCAST_TO": ("shape", OP, (1,), (), (), False, False),
    "GATHER": ("shape", AX, (), (1,), (), False, False),
    "GATHER_ND": ("shape", OP, (), (1,), (), False, False),
    "EMBEDDING_LOOKUP": ("shape", OP, (), (0,), (), False, False),
    "DYNAMIC_UPDATE_SLICE": ("shape", OP, (), (2,), (), False, False),
    "CUMSUM": ("shape", AX, (1,), (), (), False, False),
    "REVERSE_V2": ("shape", AX, (1,), (), (), False, False),
    "TILE": ("shape", AX, (1,), (), (), False, False),
    "ONE_HOT": ("shape", OP, (1,), (), (), False, False),
    # reduce
    "SUM": ("reduce", AX, (1,), (), (0,), False, False),
    "MEAN": ("reduce", AX, (1,), (), (0,), False, False),
    "REDUCE_MAX": ("reduce", AX, (1,), (), (), False, False),
    "REDUCE_MIN": ("reduce", AX, (1,), (), (), False, False),
    "REDUCE_PROD": ("reduce", AX, (1,), (), (), False, False),
    "REDUCE_ALL": ("reduce", AX, (1,), (), (), False, False),
    "REDUCE_ANY": ("reduce", AX, (1,), (), (), False, False),
    "ARG_MAX": ("reduce", AX, (1,), (), (), False, False),
    "TOPK_V2": ("reduce", OP, (1,), (), (), False, False),
    # quant
    "QUANTIZE": ("quant", AG, (), (), (), False, True),
    "DEQUANTIZE": ("quant", AG, (), (), (), False, True),
    # linalg
    "FULLY_CONNECTED": ("linalg", OP, (), (), (), False, False),
    "BATCH_MATMUL": ("linalg", OP, (), (), (), False, False),
    # conv
    "CONV_2D": ("conv", SP, (), (), (), False, False),
    "DEPTHWISE_CONV_2D": ("conv", SP, (), (), (), False, False),
    "TRANSPOSE_CONV": ("conv", SP, (0,), (), (), False, False),
    # pool_resize
    "MAX_POOL_2D": ("pool_resize", SP, (), (), (), False, False),
    "AVERAGE_POOL_2D": ("pool_resize", SP, (), (), (), False, False),
    "RESIZE_BILINEAR": ("pool_resize", SP, (1,), (), (), False, False),
    "RESIZE_NEAREST_NEIGHBOR": ("pool_resize", SP, (1,), (), (), False, False),
    # space_depth
    "SPACE_TO_DEPTH": ("space_depth", SP, (), (), (), False, False),
    "DEPTH_TO_SPACE": ("space_depth", SP, (), (), (), False, False),
    # composite
    "STABLEHLO_COMPOSITE:odml.rms_norm": (
        "composite",
        OP,
        (),
        (),
        (),
        False,
        False,
    ),
}


class AllOpsTest(googletest.TestCase):

  def test_complete_operator_set(self):
    self.assertEqual(set(all_ops.default_registry()), set(_EXPECTED))
    self.assertLen(all_ops.default_registry(), 81)

  def test_every_trait(self):
    families = {}
    for family, registrations in all_ops.FAMILIES.items():
      for name in registrations:
        families[name] = family
    for name, registration in all_ops.default_registry().items():
      with self.subTest(name):
        self.assertEqual(
            (
                families[name],
                registration.layout_class,
                registration.parameter_inputs,
                registration.narrowable_inputs,
                registration.precision_sensitive_inputs,
                registration.handles_fused_activation,
                registration.natively_quantized,
            ),
            _EXPECTED[name],
        )
        # The layout pass's builtin remaps and spatial table apply.
        self.assertIsNone(registration.data_inputs)
        self.assertIsNone(registration.axis_remap)
        expected_name = {
            "PADV2": "translate_pad",
            "STABLEHLO_COMPOSITE:odml.rms_norm": "translate_rms_norm",
        }.get(name, f"translate_{name.lower()}")
        self.assertEqual(registration.name, expected_name)

  def test_families_are_disjoint_and_read_only(self):
    total = sum(len(group) for group in all_ops.FAMILIES.values())
    self.assertLen(all_ops.default_registry(), total)
    self.assertIsInstance(all_ops.FAMILIES, types.MappingProxyType)
    self.assertIsInstance(all_ops.default_registry(), types.MappingProxyType)

  def test_configurable_operators_are_registered(self):
    self.assertLessEqual(
        set(options_lib.LOWERING_CHOICES), set(all_ops.default_registry())
    )


if __name__ == "__main__":
  googletest.main()
