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

import numpy as np

from absl.testing import absltest as googletest
from litert.python.aot.vendors.apple_coreai.core import options as options_lib
from litert.python.aot.vendors.apple_coreai.core import pipeline
from litert.python.aot.vendors.apple_coreai.core.testing import tflite_model_builder
from litert.python.aot.vendors.apple_coreai.core.transforms import composites
from litert.python.aot.vendors.apple_coreai.core.transforms import defaults
from litert.python.aot.vendors.apple_coreai.core.transforms import layout
from litert.python.aot.vendors.apple_coreai.core.transforms import patterns
from litert.python.aot.vendors.apple_coreai.core.transforms import precision
from litert.python.aot.vendors.apple_coreai.core.transforms import test_util
from litert.python.litert_model import litert_model as ir
from tflite.python import schema_py_generated as schema_fb  # pylint: disable=g-direct-tensorflow-import

ElementType = ir.ElementType
OpCode = ir.OpCode

_Q = tflite_model_builder.quantization


def _quantized_conv() -> ir.Model:
  """int8 x -> CONV_2D(int8 per-channel filter, int32 bias) -> int8 y."""
  builder = tflite_model_builder.ModelBuilder()
  x = builder.add_input(
      "x", (1, 4, 4, 2), ElementType.INT8, quantization_parameters=_Q(0.5, 0)
  )
  w = builder.add_constant(
      "w",
      np.arange(3 * 1 * 1 * 2, dtype=np.int8).reshape(3, 1, 1, 2),
      quantization_parameters=_Q([0.1, 0.2, 0.3], 0, 0),
  )
  b = builder.add_constant(
      "b",
      np.array([1, 2, 3], np.int32),
      quantization_parameters=_Q([0.05, 0.1, 0.15], 0, 0),
  )
  y = builder.add_output(
      "y", (1, 4, 4, 3), ElementType.INT8, quantization_parameters=_Q(0.25, 0)
  )
  options = schema_fb.Conv2DOptionsT()
  options.padding = schema_fb.Padding.VALID
  options.strideH = options.strideW = 1
  options.dilationHFactor = options.dilationWFactor = 1
  builder.add_operator("CONV_2D", [x, w, b], [y], options)
  return builder.build()


class DefaultTransformsTest(googletest.TestCase):

  def test_order(self):
    self.assertEqual(
        defaults.default_transforms(),
        (
            composites.composite_pass,
            patterns.pattern_pass,
            precision.precision_pass,
            layout.layout_pass,
        ),
    )

  def test_composite_inlining_and_pattern_rewrite_in_pipeline(self):
    """Unregistered composite containing ONE_HOT -> FC is inlined & rewritten."""
    builder = tflite_model_builder.ModelBuilder()
    idx = builder.add_input("idx", (1, 3), ElementType.INT32)
    out = builder.add_output("out", (1, 3, 4), ElementType.FLOAT32)

    decomp = builder.add_subgraph("decomp")
    d_idx = decomp.add_input("d_idx", (1, 3), ElementType.INT32)
    depth = decomp.add_constant("depth", np.array(8, dtype=np.int32))
    on_v = decomp.add_constant("on", np.array(1.0, dtype=np.float32))
    off_v = decomp.add_constant("off", np.array(0.0, dtype=np.float32))
    oh = decomp.add_tensor("oh", (1, 3, 8), ElementType.FLOAT32)
    oh_opts = schema_fb.OneHotOptionsT()
    oh_opts.axis = -1
    decomp.add_operator("ONE_HOT", [d_idx, depth, on_v, off_v], [oh], oh_opts)
    w = decomp.add_constant("w", np.arange(32, dtype=np.float32).reshape(4, 8))
    d_out = decomp.add_output("d_out", (1, 3, 4), ElementType.FLOAT32)
    fc_opts = schema_fb.FullyConnectedOptionsT()
    fc_opts.keepNumDims = True
    decomp.add_operator("FULLY_CONNECTED", [oh, w], [d_out], fc_opts)

    builder.add_operator(
        "STABLEHLO_COMPOSITE",
        [idx],
        [out],
        options2=tflite_model_builder.stablehlo_composite_options(
            "odml.custom_embed", decomp.index
        ),
    )
    model = builder.build()
    model.infer_shapes()
    pipeline.run_transforms(
        model,
        options_lib.CompilerOptions(precision=options_lib.Precision.FP16),
        test_util.make_registry(),
        defaults.default_transforms(),
    )
    model.validate()
    sg0 = model.subgraph(0)
    self.assertEqual(test_util.count_ops(sg0, OpCode.STABLEHLO_COMPOSITE), 0)
    self.assertEqual(test_util.count_ops(sg0, OpCode.ONE_HOT), 0)
    self.assertEqual(test_util.count_ops(sg0, OpCode.FULLY_CONNECTED), 0)
    self.assertEqual(test_util.count_ops(sg0, OpCode.EMBEDDING_LOOKUP), 1)
    emb = test_util.ops_of(sg0, OpCode.EMBEDDING_LOOKUP)[0]
    self.assertEqual(emb.inputs[1].element_type, ElementType.FLOAT16)
    self.assertEqual(emb.outputs[0].element_type, ElementType.FLOAT16)

  def test_quantized_convolution_end_to_end(self):
    model = _quantized_conv()
    model.infer_shapes()
    pipeline.run_transforms(
        model,
        options_lib.CompilerOptions(),
        test_util.make_registry(),
        defaults.default_transforms(),
    )
    model.validate()
    subgraph = model.subgraph(0)
    self.assertEqual(
        test_util.op_names(subgraph),
        [
            "DEQUANTIZE",  # filter (permuted at its constant)
            "TRANSPOSE",  # x (int8) to NCHW
            "DEQUANTIZE",  # bias
            "DEQUANTIZE",  # x
            "CONV_2D",
            "QUANTIZE",
            "TRANSPOSE",  # y back to NHWC (int8)
        ],
    )
    conv = test_util.ops_of(subgraph, OpCode.CONV_2D)[0]
    self.assertEqual(conv.inputs[0].shape, (1, 2, 4, 4))
    self.assertEqual(conv.inputs[0].element_type, ElementType.FLOAT32)
    filter_dq = test_util.producer(conv.inputs[1])
    self.assertEqual(filter_dq.code, OpCode.DEQUANTIZE)
    filter_constant = filter_dq.inputs[0]
    self.assertEqual(filter_constant.shape, (3, 2, 1, 1))
    self.assertEqual(filter_constant.element_type, ElementType.INT8)
    self.assertEqual(test_util.quantized_dimension(filter_constant), 0)
    self.assertEqual(conv.outputs[0].shape, (1, 3, 4, 4))
    self.assertEqual(conv.outputs[0].element_type, ElementType.FLOAT32)
    self.assertEqual(subgraph.outputs[0].element_type, ElementType.INT8)
    self.assertEqual(subgraph.outputs[0].shape, (1, 4, 4, 3))
    self.assertEqual(subgraph.inputs[0].shape, (1, 4, 4, 2))

  def test_pipeline_is_idempotent(self):
    model = _quantized_conv()
    model.infer_shapes()
    options = options_lib.CompilerOptions(precision=options_lib.Precision.FP16)
    registry = test_util.make_registry()
    transforms = defaults.default_transforms()
    pipeline.run_transforms(model, options, registry, transforms)
    once = test_util.fingerprint(model)
    pipeline.run_transforms(model, options, registry, transforms)
    self.assertEqual(test_util.fingerprint(model), once)


if __name__ == "__main__":
  googletest.main()
