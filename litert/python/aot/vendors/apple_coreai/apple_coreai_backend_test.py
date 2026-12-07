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

import pathlib
import sys
from typing import Any
from unittest import mock

from absl.testing import parameterized
import numpy as np

from absl.testing import absltest as googletest
from litert.python.aot import aot_compile as aot_compile_lib
from litert.python.aot.core import aot_types
from litert.python.aot.core import apply_plugin
from litert.python.aot.core import common
from litert.python.aot.core import components
from litert.python.aot.core import test_common
from litert.python.aot.vendors import import_vendor
from litert.python.aot.vendors.apple_coreai import apple_coreai_backend
from litert.python.aot.vendors.apple_coreai import target as target_lib
from litert.python.aot.vendors.apple_coreai.core import compiler
from litert.python.aot.vendors.apple_coreai.core import coreai_adapter
from litert.python.aot.vendors.apple_coreai.core import fused_activation
from litert.python.aot.vendors.apple_coreai.core import lowering
from litert.python.aot.vendors.apple_coreai.core import options as options_lib
from litert.python.aot.vendors.apple_coreai.core import quantization
from litert.python.aot.vendors.apple_coreai.core.testing import op_test_harness
from litert.python.aot.vendors.apple_coreai.core.testing import tflite_model_builder
from litert.python.litert_model import litert_model as ir
from litert.python.litert_wrapper.compiled_model_wrapper import compiled_model as compiled_model_lib
from litert.python.litert_wrapper.compiled_model_wrapper import options as wrapper_options_lib
from litert.python.litert_wrapper.environment_wrapper import environment as env_lib
from litert.vendors.apple_coreai.tools import aimodel_device_compiler
from litert.vendors.apple_coreai.tools import fake_coreai_build
from litert.vendors.apple_coreai.tools import lcai_writer

# A custom operator code no LiteRT shape inferer or translator will ever be
# registered for.
_UNREGISTERED_CUSTOM_OP = "TestOnlyUnregisteredCustomOp"
_TEST_DISPATCH_SO = pathlib.Path(
    "vendors/apple_coreai/dispatch/testing/libLiteRtDispatch_AppleCoreAI_Test.so"
)


class MockApplyPlugin(components.ApplyPluginT):

  def __init__(self):
    self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

  def __call__(self, *args, **kwargs):
    self.calls.append((args, kwargs))


class MockMlirTransforms(components.MlirTransformsT):

  def __init__(self):
    self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

  def __call__(self, *args, **kwargs):
    self.calls.append((args, kwargs))


class UnsupportedComponent(aot_types.Component):

  @property
  def component_name(self) -> str:
    return "unsupported_component"

  def __call__(self, *args, **kwargs):
    pass


class AppleCoreAiBackendTest(
    test_common.TestWithTfliteModels, parameterized.TestCase
):

  @property
  def basic_config(self) -> aot_types.Config:
    return {
        "backend_id": apple_coreai_backend.AppleCoreAiBackend.id(),
        "output_dir": self.output_dir(),
    }

  @property
  def output_model(self) -> aot_types.Model:
    return aot_types.Model.create_from_path(self.output_dir() / "output.tflite")

  def test_registration_and_python_plugin_hook(self):
    backend_class = import_vendor.import_vendor("apple_coreai")
    self.assertEqual(backend_class, apple_coreai_backend.AppleCoreAiBackend)
    self.assertIs(
        apply_plugin.find_python_plugin(target_lib.SocManufacturer.APPLE),
        apple_coreai_backend.apple_coreai_python_plugin,
    )

  def test_python_plugin_without_coreai_sdk_explains_how_to_install_it(self):
    core_package = sys.modules[compiler.__name__.rpartition(".")[0]]
    # A `None` entry makes `import coreai` fail.
    self.enter_context(mock.patch.dict(sys.modules, {"coreai": None}))
    self.enter_context(mock.patch.dict(core_package.__dict__))
    # Forget the modules that import `coreai` (`compiler` through
    # `coreai_adapter`), so that the plugin imports them again.
    for module in (compiler, coreai_adapter):
      del sys.modules[module.__name__]
      del core_package.__dict__[module.__name__.rpartition(".")[2]]

    with self.assertRaisesRegex(
        ModuleNotFoundError, r"pip install 'ai-edge-litert\[npu-apple-coreai\]'"
    ) as error:
      apple_coreai_backend.apple_coreai_python_plugin(
          aot_types.Model.create_from_bytes(b""),
          aot_types.Model.create_from_bytes(b""),
          "APPLE_SILICON",
      )
    self.assertEqual(error.exception.name, "coreai")
    self.assertIsInstance(error.exception.__cause__, ModuleNotFoundError)

  def test_create_invalid_backend_id_raises(self):
    with self.assertRaisesRegex(ValueError, "Invalid backend id"):
      apple_coreai_backend.AppleCoreAiBackend.create({"backend_id": "qualcomm"})

  def test_target_id_and_specialize(self):
    backend = apple_coreai_backend.AppleCoreAiBackend.create(self.basic_config)
    self.assertEqual(backend.target_id_suffix, "_Apple_ALL")

    specialized = list(backend.specialize())
    self.assertLen(specialized, 1)
    self.assertEqual(
        specialized[0].soc_model, target_lib.SocModel.APPLE_SILICON
    )
    self.assertEqual(specialized[0].target_id_suffix, "_Apple_APPLE_SILICON")

    # Specializing an already-concrete backend yields itself.
    self.assertEqual(list(specialized[0].specialize()), [specialized[0]])

  def test_specialize_without_backend_id_in_config(self):
    backend = apple_coreai_backend.AppleCoreAiBackend(
        {"output_dir": self.output_dir()}
    )
    (specialized,) = backend.specialize()
    self.assertEqual(specialized.soc_model, target_lib.SocModel.APPLE_SILICON)
    self.assertEqual(specialized.config["backend_id"], backend.id())

  def test_apply_plugin_dispatches_to_component_with_prefixed_flags(self):
    config = dict(self.basic_config)
    config["soc_model"] = target_lib.SocModel.APPLE_SILICON.value
    config["apple_coreai_precision"] = "fp16"
    config["apple_coreai_io_dtype"] = "fp16"
    config["compilation_config"] = {
        "apple_coreai_io_layout": "nchw",
        "qualcomm_htp_performance_mode": "burst",
    }
    config["intel_openvino_device_type"] = "NPU"

    backend = apple_coreai_backend.AppleCoreAiBackend.create(config)
    self.assertEqual(
        backend.compiler_options,
        options_lib.CompilerOptions(
            precision=options_lib.Precision.FP16,
            io_dtype=options_lib.IoDType.FP16,
            io_layout=options_lib.LayoutPolicy.NCHW,
        ),
    )

    input_model = aot_types.Model.create_from_path(
        self.get_model_path("add_simple.tflite")
    )
    output_model = self.output_model
    mock_apply_plugin = MockApplyPlugin()

    backend.call_component(input_model, output_model, mock_apply_plugin)
    self.assertLen(mock_apply_plugin.calls, 1)
    args, kwargs = mock_apply_plugin.calls[0]
    self.assertEqual(
        args,
        (
            input_model,
            output_model,
            target_lib.SocManufacturer.APPLE,
            target_lib.SocModel.APPLE_SILICON,
        ),
    )
    self.assertEqual(
        kwargs,
        {
            "apple_coreai_precision": "fp16",
            "apple_coreai_io_dtype": "fp16",
            "apple_coreai_io_layout": "nchw",
        },
    )

  def test_options_flag_accepts_compiler_options_and_mapping(self):
    explicit = options_lib.CompilerOptions(
        precision=options_lib.Precision.FP16,
        lowerings={"FULLY_CONNECTED": "conv"},
    )
    parsed = apple_coreai_backend.extract_compiler_options({
        "apple_coreai_options": explicit,
        "apple_coreai_io_dtype": "fp16",
    })
    self.assertEqual(parsed.precision, options_lib.Precision.FP16)
    self.assertEqual(parsed.io_dtype, options_lib.IoDType.FP16)
    self.assertEqual(parsed.lowering("FULLY_CONNECTED"), "conv")

    from_dict = apple_coreai_backend.extract_compiler_options({
        "apple_coreai_options": {"requantize": "boundary"},
    })
    self.assertEqual(
        from_dict.requantize, options_lib.RequantizePolicy.BOUNDARY
    )

  def test_invalid_compiler_options_raise(self):
    config = dict(self.basic_config)
    config["apple_coreai_unknown_option"] = True
    with self.assertRaisesRegex(ValueError, "Unknown compiler options"):
      apple_coreai_backend.AppleCoreAiBackend.create(config)

    with self.assertRaisesRegex(TypeError, "apple_coreai_options must be"):
      apple_coreai_backend.extract_compiler_options(
          {"apple_coreai_options": 123}
      )

    with self.assertRaisesRegex(TypeError, "compilation_config must be"):
      apple_coreai_backend.extract_compiler_options(
          {"compilation_config": "invalid"}
      )
    with self.assertRaisesRegex(TypeError, "compilation_config must be"):
      apple_coreai_backend.extract_plugin_kwargs(
          {"compilation_config": "invalid"}
      )

  def test_explicit_flags_override_compiler_options_values(self):
    # `CompilationConfig(apple_coreai_options=CompilerOptions(...)).to_dict()`
    # puts a full `CompilerOptions` (defaults included) in compilation_config;
    # its default `precision` must not mask the explicit top-level flag.
    config = dict(self.basic_config)
    config["apple_coreai_precision"] = "fp16"
    config["compilation_config"] = {
        "apple_coreai_options": options_lib.CompilerOptions(
            io_layout=options_lib.LayoutPolicy.NCHW
        ),
    }
    backend = apple_coreai_backend.AppleCoreAiBackend.create(config)
    self.assertEqual(
        backend.compiler_options,
        options_lib.CompilerOptions(
            precision=options_lib.Precision.FP16,
            io_layout=options_lib.LayoutPolicy.NCHW,
        ),
    )
    kwargs = apple_coreai_backend.extract_plugin_kwargs(config)
    self.assertEqual(kwargs["apple_coreai_precision"], "fp16")
    self.assertEqual(
        apple_coreai_backend.extract_compiler_options(kwargs),
        backend.compiler_options,
    )

    # At each level, compilation_config takes precedence over config.
    layered = {
        "apple_coreai_options": {"io_dtype": "fp16", "precision": "fp16"},
        "apple_coreai_requantize": "boundary",
        "compilation_config": {
            "apple_coreai_options": {"io_dtype": "preserve"},
            "apple_coreai_requantize": "per_op",
        },
    }
    parsed = apple_coreai_backend.extract_compiler_options(layered)
    self.assertEqual(parsed.io_dtype, options_lib.IoDType.PRESERVE)
    self.assertEqual(parsed.precision, options_lib.Precision.FP16)
    self.assertEqual(parsed.requantize, options_lib.RequantizePolicy.PER_OP)

  def test_mlir_transforms_and_unsupported_component(self):
    backend = apple_coreai_backend.AppleCoreAiBackend.create(self.basic_config)
    input_model = aot_types.Model.create_from_path(
        self.get_model_path("add_simple.tflite")
    )
    output_model = self.output_model
    mock_transforms = MockMlirTransforms()

    backend.call_component(input_model, output_model, mock_transforms)
    self.assertEqual(
        mock_transforms.calls,
        [((input_model, output_model, []), {})],
    )

    with self.assertRaisesRegex(
        NotImplementedError, "unsupported_component component"
    ):
      backend.call_component(input_model, output_model, UnsupportedComponent())

  def test_real_apply_plugin_compiles_and_executes_model(self):
    backend = apple_coreai_backend.AppleCoreAiBackend.create({
        "backend_id": apple_coreai_backend.AppleCoreAiBackend.id(),
        "output_dir": self.output_dir(),
        "soc_model": target_lib.SocModel.APPLE_SILICON.value,
    })
    input_model = aot_types.Model.create_from_path(
        self.get_model_path("add_simple.tflite")
    )
    output_model = self.output_model

    backend.call_component(
        input_model, output_model, apply_plugin.ApplyPlugin()
    )
    self.assertTrue(output_model.path.is_file())
    self.assertEqual(
        output_model.partition_stats,
        aot_types.PartitionStats(
            subgraph_stats=[
                aot_types.SubgraphPartitionStats(
                    subgraph_index=0,
                    num_ops_offloaded=1,
                    num_total_ops=1,
                    num_partitions_offloaded=1,
                )
            ]
        ),
    )

    compiled_bytes = output_model.path.read_bytes()
    compiled_ir = ir.Model.load_from_bytes(compiled_bytes)
    self.assertEqual(
        compiled_ir.build_stamp(),
        (compiler.SOC_MANUFACTURER, compiler.SOC_MODEL),
    )
    self.assertLen(compiled_ir.subgraphs[0].ops, 1)
    self.assertEqual(compiled_ir.subgraphs[0].ops[0].custom_code, "DISPATCH_OP")

    extracted = op_test_harness.extract_dispatch_model(
        compiled_bytes, self.output_dir() / "extracted.aimodel"
    )
    x = np.array([[1.5, -2.0], [3.25, 4.0]], dtype=np.float32)
    outputs = op_test_harness.run_dispatch_model(
        extracted, {"main": {"arg0": x}}
    )
    np.testing.assert_allclose(outputs["main"]["tfl.add"], x + x, rtol=1e-5)

  def test_end_to_end_aot_compile_in_memory_with_fp16_options(self):
    builder = tflite_model_builder.ModelBuilder()
    lhs = builder.add_input("a", (2, 4))
    rhs = builder.add_input("b", (2, 4))
    out = builder.add_output("y", (2, 4))
    builder.add_operator("ADD", [lhs, rhs], [out])
    source_model = aot_types.Model.create_from_bytes(
        builder.to_bytes(signature_key="serving_default")
    )

    result = aot_compile_lib.aot_compile(
        source_model,
        target=target_lib.Target(soc_model=target_lib.SocModel.APPLE_SILICON),
        apple_coreai_precision="fp16",
        apple_coreai_io_dtype="fp16",
    )
    self.assertLen(result.models_with_backend, 1)
    compiled_backend, compiled_model = result.models_with_backend[0]
    self.assertEqual(compiled_backend.target_id_suffix, "_Apple_APPLE_SILICON")
    self.assertTrue(compiled_model.in_memory)

    compiled_ir = ir.Model.load_from_bytes(compiled_model.model_bytes)
    for tensor in compiled_ir.subgraphs[0].inputs:
      self.assertEqual(tensor.element_type, ir.ElementType.FLOAT16)
    for tensor in compiled_ir.subgraphs[0].outputs:
      self.assertEqual(tensor.element_type, ir.ElementType.FLOAT16)

    extracted = op_test_harness.extract_dispatch_model(
        compiled_model.model_bytes, self.output_dir() / "extracted_fp16.aimodel"
    )
    a = np.array([[1.0, 2.0, 3.0, 4.0], [-1.0, 0.5, 2.5, -3.0]], np.float16)
    b = np.array([[0.5, -1.0, 1.5, 2.0], [3.0, 1.5, -0.5, 4.0]], np.float16)
    outputs = op_test_harness.run_dispatch_model(
        extracted, {"serving_default": {"a": a, "b": b}}
    )
    np.testing.assert_allclose(
        outputs["serving_default"]["y"], a + b, rtol=1e-3, atol=1e-3
    )

  def test_end_to_end_aot_compile_and_execute_via_dispatch_runtime(self):
    builder = tflite_model_builder.ModelBuilder(subgraph_name="main")
    x = builder.add_input("x", (2, 4))
    y = builder.add_output("y", (2, 4))
    builder.add_operator("ADD", [x, x], [y])

    sub_sg = builder.add_subgraph("sub_ports")
    a_lhs = sub_sg.add_input("a_lhs", (2, 4))
    z_rhs = sub_sg.add_input("z_rhs", (2, 4))
    diff = sub_sg.add_output("diff", (2, 4))
    sub_sg.add_operator("SUB", [a_lhs, z_rhs], [diff])

    mul_sg = builder.add_subgraph("aux_mul")
    lhs = mul_sg.add_input("lhs", (2, 4))
    rhs = mul_sg.add_input("rhs", (2, 4))
    prod = mul_sg.add_output("prod", (2, 4))
    mul_sg.add_operator("MUL", [lhs, rhs], [prod])

    ir_model = builder.build()
    ir_model.remove_signature(ir.DEFAULT_SIGNATURE_KEY)
    ir_model.add_signature(
        "main",
        ir_model.subgraph(0),
        [("x", ir_model.subgraph(0).inputs[0])],
        [("y", ir_model.subgraph(0).outputs[0])],
    )
    ir_model.add_signature(
        "sub_ports",
        ir_model.subgraph(1),
        [
            ("a_lhs", ir_model.subgraph(1).inputs[0]),
            ("z_rhs", ir_model.subgraph(1).inputs[1]),
        ],
        [("diff", ir_model.subgraph(1).outputs[0])],
    )
    ir_model.add_signature(
        "aux_mul",
        ir_model.subgraph(2),
        [
            ("lhs", ir_model.subgraph(2).inputs[0]),
            ("rhs", ir_model.subgraph(2).inputs[1]),
        ],
        [("prod", ir_model.subgraph(2).outputs[0])],
    )
    source_model = aot_types.Model.create_from_bytes(ir_model.serialize())

    result = aot_compile_lib.aot_compile(
        source_model,
        target=target_lib.Target(soc_model=target_lib.SocModel.APPLE_SILICON),
        apple_coreai_precision="preserve",
    )
    self.assertLen(result.models_with_backend, 1)
    _, compiled = result.models_with_backend[0]

    dispatch_so = common.get_resource(_TEST_DISPATCH_SO)
    cache_dir = self.output_dir() / "dispatch_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    env = env_lib.Environment.create(
        dispatch_library_path=str(dispatch_so.parent)
    )
    opts = wrapper_options_lib.Options(
        hardware_accelerators=wrapper_options_lib.HardwareAccelerator.NPU,
        apple_coreai_options=wrapper_options_lib.AppleCoreAiOptions(
            compute_unit=wrapper_options_lib.AppleCoreAiComputeUnit.NEURAL_ENGINE,
            model_cache_directory=cache_dir,
        ),
    )

    x_val = np.arange(8, dtype=np.float32).reshape(2, 4) - 2.5
    lhs_val = np.array(
        [[4.0, -1.0, 2.5, 0.0], [1.5, 3.0, -2.0, 5.0]], np.float32
    )
    rhs_val = np.array(
        [[1.5, 2.0, -0.5, 3.0], [-0.5, 1.0, 4.0, 2.0]], np.float32
    )

    with compiled_model_lib.CompiledModel.from_buffer(
        compiled.model_bytes, environment=env, options=opts
    ) as cm:
      self.assertEqual(cm.get_num_signatures(), 3)
      extracted_bundles = list(cache_dir.glob("litert_coreai_*/main.aimodel"))
      self.assertLen(extracted_bundles, 1)
      self.assertTrue((extracted_bundles[0] / "main.mlirb").is_file())
      for sig_idx, inputs, expected_out in (
          (0, [x_val], x_val + x_val),
          (1, [lhs_val, rhs_val], lhs_val - rhs_val),
          (2, [lhs_val, rhs_val], lhs_val * rhs_val),
      ):
        in_bufs = cm.create_input_buffers(sig_idx)
        out_bufs = cm.create_output_buffers(sig_idx)
        try:
          for buf, arr in zip(in_bufs, inputs, strict=True):
            buf.write(arr)
          cm.run_by_index(sig_idx, in_bufs, out_bufs)
          actual = (
              out_bufs[0]
              .read(expected_out.size, np.float32)
              .reshape(expected_out.shape)
          )
          np.testing.assert_allclose(actual, expected_out, rtol=1e-5, atol=1e-5)
        finally:
          for b in in_bufs:
            b.destroy()
          for b in out_bufs:
            b.destroy()

    self.assertEmpty(list(cache_dir.glob("litert_coreai_*")))

  def test_subgraphs_to_compile_and_keep_going_on_unsupported_op(self):
    builder = tflite_model_builder.ModelBuilder()
    x = builder.add_input("x", (2, 3))
    y = builder.add_output("y", (2, 3))
    builder.add_operator(_UNREGISTERED_CUSTOM_OP, [x], [y])
    unsupported_model = aot_types.Model.create_from_bytes(builder.to_bytes())

    result = aot_compile_lib.aot_compile(
        unsupported_model,
        output_dir=self.output_dir() / "unsupported_out",
        target=target_lib.Target(soc_model=target_lib.SocModel.APPLE_SILICON),
        subgraphs_to_compile=[0],
        keep_going=True,
    )
    self.assertLen(result.failed_backends, 1)
    self.assertIn("CUSTOM", result.failed_backends[0][1])

  @parameterized.named_parameters(
      (
          "shape_inference",
          ir.ShapeInferenceError("shape inference failed"),
      ),
      (
          "unsupported_op",
          lowering.UnsupportedOpError("FOO", 0, "main", [(0, "FOO")]),
      ),
      (
          "unsupported_configuration",
          lowering.UnsupportedConfigurationError("unsupported padding"),
      ),
      (
          "unsupported_quantization",
          quantization.UnsupportedQuantizationError("unsupported scheme"),
      ),
      (
          "unsupported_activation",
          fused_activation.UnsupportedActivationError("unsupported activation"),
      ),
      (
          "device_compilation",
          aimodel_device_compiler.DeviceCompilationError("coreai-build failed"),
      ),
  )
  def test_plugin_reports_unsupported_models_as_value_errors(self, error):
    with mock.patch.object(compiler, "compile_model", side_effect=error):
      with self.assertRaises(ValueError) as caught:
        apple_coreai_backend.apple_coreai_python_plugin(
            aot_types.Model.create_from_path(
                self.get_model_path("add_simple.tflite")
            ),
            aot_types.Model.create_from_bytes(b""),
            target_lib.SocModel.APPLE_SILICON.value,
        )
    self.assertEqual(str(caught.exception), str(error))
    self.assertIs(caught.exception.__cause__, error)

  @parameterized.named_parameters(
      ("manifest_mismatch", compiler.ManifestMismatchError("ports differ")),
      ("sdk_error", RuntimeError("failed to persist mlasset")),
  )
  def test_plugin_propagates_internal_errors(self, error):
    with mock.patch.object(compiler, "compile_model", side_effect=error):
      with self.assertRaises(type(error)) as caught:
        apple_coreai_backend.apple_coreai_python_plugin(
            aot_types.Model.create_from_path(
                self.get_model_path("add_simple.tflite")
            ),
            aot_types.Model.create_from_bytes(b""),
            target_lib.SocModel.APPLE_SILICON.value,
        )
    self.assertIs(caught.exception, error)

  def test_plugin_forwards_subgraphs_to_compile(self):
    input_model = aot_types.Model.create_from_path(
        self.get_model_path("add_simple.tflite")
    )
    output_model = aot_types.Model.create_from_bytes(b"")
    fake_report = compiler.CompileReport(
        subgraphs=(),
        warnings=(),
        soc_manufacturer=compiler.SOC_MANUFACTURER,
        soc_model=compiler.SOC_MODEL,
        bytecode_size=0,
        num_composites=0,
    )
    fake_result = compiler.CompileResult(
        model_bytes=b"compiled_bytes",
        report=fake_report,
        aimodel_path=self.output_dir() / "model.aimodel",
    )
    with mock.patch.object(
        compiler, "compile_model", return_value=fake_result
    ) as mock_compile:
      apple_coreai_backend.apple_coreai_python_plugin(
          input_model,
          output_model,
          target_lib.SocModel.APPLE_SILICON.value,
          subgraphs_to_compile=[0],
          apple_coreai_precision="fp16",
      )
    mock_compile.assert_called_once()
    self.assertEqual(mock_compile.call_args.kwargs["subgraph_indices"], [0])
    self.assertEqual(
        mock_compile.call_args.kwargs["options"].precision,
        options_lib.Precision.FP16,
    )
    self.assertEqual(output_model.model_bytes, b"compiled_bytes")


class DeviceSocTest(test_common.TestWithTfliteModels, parameterized.TestCase):
  """Device SoC targets, compiled with the fake `coreai-build`."""

  def setUp(self):
    super().setUp()
    self.fake = fake_coreai_build.write_fake_coreai_build(
        pathlib.Path(self.create_tempdir())
    )
    self.enter_context(fake_coreai_build.use_fake_coreai_build(self.fake))

  def test_one_soc_backend(self):
    backend = apple_coreai_backend.AppleCoreAiBackend.create({
        "backend_id": apple_coreai_backend.AppleCoreAiBackend.id(),
        "soc_model": "h18p",
        "apple_coreai_compute_unit": "gpu",
    })
    self.assertEqual(backend.target_id, "Apple_h18p")
    self.assertIs(
        backend.compiler_options.compute_unit, options_lib.ComputeUnit.GPU
    )
    self.assertEqual(list(backend.specialize()), [backend])

  def test_all_registered_target_keeps_a_compiler_options_object(self):
    options = options_lib.CompilerOptions(lowerings={"FULLY_CONNECTED": "conv"})
    backend = import_vendor.AllRegisteredBackend.create(
        {"backend_id": "all", "apple_coreai_options": options}
    )
    (apple,) = [
        specialized
        for specialized in backend.specialize()
        if isinstance(specialized, apple_coreai_backend.AppleCoreAiBackend)
    ]
    self.assertEqual(apple.soc_model, target_lib.SocModel.APPLE_SILICON)
    self.assertEqual(apple.compiler_options, options)

  def test_aot_compile_writes_one_model_per_soc(self):
    result = aot_compile_lib.aot_compile(
        str(self.get_model_path("add_simple.tflite")),
        output_dir=self.output_dir(),
        target=[
            target_lib.Target(target_lib.SocModel.H18P),
            target_lib.Target(target_lib.SocModel.H16S),
        ],
        keep_going=False,
    )
    self.assertLen(result.models_with_backend, 2)
    for backend, compiled in result.models_with_backend:
      soc = backend.config["soc_model"]
      self.assertEndsWith(
          compiled.path.name, f"_Apple_{soc}_apply_plugin.tflite"
      )
      model_bytes = compiled.path.read_bytes()
      model = ir.Model.load_from_bytes(model_bytes)
      self.assertEqual(model.build_stamp(), ("Apple", soc))
      options = model.subgraph(0).ops[0].dispatch_options()
      assert options is not None
      offset = options.bytecode_offset
      container = model_bytes[offset : offset + options.bytecode_size]
      parsed = lcai_writer.parse_lcai_container(container)
      self.assertIn(f"main-{soc}.mlirb", {entry.path for entry in parsed.files})
    self.assertLen(fake_coreai_build.compile_invocations(self.fake), 2)

  def test_unsupported_host_fails_only_the_device_targets(self):
    self.enter_context(fake_coreai_build.use_non_macos_host())
    result = aot_compile_lib.aot_compile(
        str(self.get_model_path("add_simple.tflite")),
        output_dir=self.output_dir(),
        target=[
            target_lib.Target(target_lib.SocModel.APPLE_SILICON),
            target_lib.Target(target_lib.SocModel.H18P),
        ],
        keep_going=True,
    )
    self.assertEqual(
        [backend.target_id for backend, _ in result.models_with_backend],
        ["Apple_APPLE_SILICON"],
    )
    ((failed, _),) = result.failed_backends
    self.assertEqual(failed.target_id, "Apple_h18p")

  @parameterized.parameters(
      ("APPLE_SILICON", None), ("ALL", None), ("h18p", "h18p")
  )
  def test_plugin_passes_the_device_soc_model(self, soc_model, expected):
    with mock.patch.object(
        compiler, "compile_model", autospec=True, side_effect=ValueError("stop")
    ) as compile_model:
      with self.assertRaisesRegex(ValueError, "stop"):
        apple_coreai_backend.apple_coreai_python_plugin(
            aot_types.Model.create_from_path(
                self.get_model_path("add_simple.tflite")
            ),
            aot_types.Model.create_from_bytes(b""),
            soc_model,
        )
    self.assertEqual(compile_model.call_args.kwargs["soc_model"], expected)


if __name__ == "__main__":
  googletest.main()
