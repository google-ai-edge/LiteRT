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

"""Tests for ANE/CPU subgraph partitioning."""

import pathlib

import numpy as np

from absl.testing import absltest as googletest
from litert.python.aot.core import aot_types
from litert.python.aot.vendors.apple_coreai.core import compiler
from litert.python.aot.vendors.apple_coreai.core import options as options_lib
from litert.python.aot.vendors.apple_coreai.core import partition
from litert.python.aot.vendors.apple_coreai.core.testing import op_test_harness
from litert.python.aot.vendors.apple_coreai.core.testing import tflite_model_builder
from litert.python.litert_model import litert_model as ir
from litert.python.litert_wrapper.compiled_model_wrapper import compiled_model as compiled_model_lib
from tflite.python import schema_py_generated as schema_fb  # pylint: disable=g-direct-tensorflow-import


def _read_model(model_bytes: bytes) -> schema_fb.ModelT:
  return schema_fb.ModelT.InitFromObj(schema_fb.Model.GetRootAs(model_bytes, 0))


def _run_on_litert_cpu(
    model_bytes: bytes,
    inputs: list[np.ndarray],
    output_specs: list[tuple[tuple[int, ...], np.dtype]],
) -> list[np.ndarray]:
  """Executes `model_bytes` on LiteRT CPU and returns the output arrays."""
  with compiled_model_lib.CompiledModel.from_buffer(model_bytes) as model:
    in_bufs, out_bufs = [], []
    try:
      in_bufs = model.create_input_buffers(0)
      out_bufs = model.create_output_buffers(0)
      for buf, arr in zip(in_bufs, inputs, strict=True):
        buf.write(arr)
      model.run_by_index(0, in_bufs, out_bufs)
      return [
          buf.read(int(np.prod(shape)), dtype).reshape(shape)
          for buf, (shape, dtype) in zip(out_bufs, output_specs, strict=True)
      ]
    finally:
      for buf in in_bufs + out_bufs:
        buf.destroy()


def _add_fc_chain(
    builder: tflite_model_builder.ModelBuilder,
    x: int,
    num_ops: int,
    dim: int,
    prefix: str,
    is_output: bool = False,
) -> int:
  """Appends a chain of `num_ops` FULLY_CONNECTED ops."""
  cur = x
  w = np.eye(dim, dtype=np.float32)
  b = np.zeros((dim,), dtype=np.float32)
  for i in range(num_ops):
    wt = builder.add_constant(f"{prefix}_w{i}", w)
    bt = builder.add_constant(f"{prefix}_b{i}", b)
    if is_output and i == num_ops - 1:
      out = builder.add_output(
          f"{prefix}_out{i}", (1, dim), ir.ElementType.FLOAT32
      )
    else:
      out = builder.add_tensor(
          f"{prefix}_out{i}", (1, dim), ir.ElementType.FLOAT32
      )
    builder.add_operator("FULLY_CONNECTED", [cur, wt, bt], [out])
    cur = out
  return cur


class PartitionTest(googletest.TestCase):

  def test_no_cpu_seed_ops_returns_none_and_compiles_normally(self):
    builder = tflite_model_builder.ModelBuilder()
    x = builder.add_input("x", (1, 8), ir.ElementType.FLOAT32)
    _add_fc_chain(builder, x, num_ops=12, dim=8, prefix="blk", is_output=True)
    model_bytes = builder.build().serialize()

    fb = _read_model(model_bytes)
    self.assertIsNone(partition.plan_ane_partitions(fb))

    work_dir = pathlib.Path(self.create_tempdir().full_path)
    result = compiler.compile_model(
        model_bytes,
        options=options_lib.CompilerOptions(
            precision=options_lib.Precision.FP16,
            partition_cpu_ops=True,
        ),
        work_dir=work_dir,
    )
    compiled = ir.Model.load_from_bytes(result.model_bytes)
    dispatch_ops = [op for op in compiled.subgraph(0).ops if op.is_dispatch_op]
    self.assertLen(dispatch_ops, 1)

  def test_demotes_small_clusters_below_min_ops_threshold(self):
    builder = tflite_model_builder.ModelBuilder()
    x = builder.add_input("x", (1, 8), ir.ElementType.FLOAT32)
    mid = _add_fc_chain(builder, x, num_ops=12, dim=8, prefix="big")

    k_const = builder.add_constant("k", np.array(8, dtype=np.int32))
    topk_vals = builder.add_tensor("topk_vals", (1, 8), ir.ElementType.FLOAT32)
    topk_idxs = builder.add_output("topk_idxs", (1, 8), ir.ElementType.INT32)
    builder.add_operator("TOPK_V2", [mid, k_const], [topk_vals, topk_idxs])

    _add_fc_chain(
        builder, topk_vals, num_ops=4, dim=8, prefix="small", is_output=True
    )
    model_bytes = builder.build().serialize()

    fb = _read_model(model_bytes)
    plan = partition.plan_ane_partitions(fb, min_ane_cluster_ops=10)
    self.assertIsNotNone(plan)
    assert plan is not None
    # Only the 12-op block becomes an ANE cluster; the 4-op block stays on CPU.
    self.assertLen(plan.ane_clusters, 1)
    self.assertEqual(plan.ane_clusters[0].function_name, "ane_part_0")
    self.assertLen(plan.ane_clusters[0].op_indices, 12)

  def test_partitions_around_topk_v2_and_compiles_shared_lcai(self):
    builder = tflite_model_builder.ModelBuilder()
    x = builder.add_input("x", (1, 8), ir.ElementType.FLOAT32)
    mid = _add_fc_chain(builder, x, num_ops=260, dim=8, prefix="pre")

    k_const = builder.add_constant("k", np.array(8, dtype=np.int32))
    topk_vals = builder.add_tensor("topk_vals", (1, 8), ir.ElementType.FLOAT32)
    topk_idxs = builder.add_output("topk_idxs", (1, 8), ir.ElementType.INT32)
    builder.add_operator("TOPK_V2", [mid, k_const], [topk_vals, topk_idxs])

    _add_fc_chain(
        builder, topk_vals, num_ops=260, dim=8, prefix="post", is_output=True
    )
    model_bytes = builder.build().serialize()

    fb = _read_model(model_bytes)
    plan = partition.plan_ane_partitions(fb)
    self.assertIsNotNone(plan)
    assert plan is not None
    self.assertLen(plan.ane_clusters, 2)
    self.assertEqual(
        [c.function_name for c in plan.ane_clusters],
        ["ane_part_0", "ane_part_1"],
    )

    work_dir = pathlib.Path(self.create_tempdir().full_path)
    result = compiler.compile_model(
        model_bytes,
        options=options_lib.CompilerOptions(
            precision=options_lib.Precision.FP16,
            partition_cpu_ops=True,
            host_cast_fp32_inputs=True,
        ),
        work_dir=work_dir,
    )
    compiled = ir.Model.load_from_bytes(result.model_bytes)
    sg = compiled.subgraph(0)
    dispatch_ops = [op for op in sg.ops if op.is_dispatch_op]
    topk_ops = [op for op in sg.ops if op.code == ir.OpCode.TOPK_V2]
    cast_ops = [op for op in sg.ops if op.code == ir.OpCode.CAST]
    self.assertLen(dispatch_ops, 2)
    self.assertLen(topk_ops, 1)
    # 2 FP32->FP16 input host CASTs + 2 FP16->FP32 output host CASTs.
    self.assertLen(cast_ops, 4)
    # Both DISPATCH_OPs share the same LCAI container buffer.
    opts0 = dispatch_ops[0].dispatch_options()
    opts1 = dispatch_ops[1].dispatch_options()
    self.assertIsNotNone(opts0)
    self.assertIsNotNone(opts1)
    assert opts0 is not None and opts1 is not None
    self.assertEqual(opts0.bytecode_offset, opts1.bytecode_offset)
    self.assertEqual(opts0.bytecode_size, opts1.bytecode_size)
    self.assertEqual(opts0.name, "ane_part_0")
    self.assertEqual(opts1.name, "ane_part_1")

    # Report reflects the stitched single-subgraph model, not temporary
    # multi-subgraph indices.
    self.assertLen(result.report.subgraphs, 1)
    self.assertEqual(result.report.function_names, ("ane_part_0", "ane_part_1"))
    self.assertEqual(
        result.report.partition_stats(),
        aot_types.PartitionStats(
            subgraph_stats=[
                aot_types.SubgraphPartitionStats(
                    subgraph_index=0,
                    num_ops_offloaded=520,
                    num_total_ops=525,
                    num_partitions_offloaded=2,
                )
            ]
        ),
    )

    # Execute both ANE partitions via CoreAI host runtime with the CPU TOPK_V2
    # and host FP32<->FP16 casts in between, and verify parity against LiteRT
    # CPU on the unpartitioned model.
    x_val = np.array(
        [[3.0, -1.0, 5.5, 0.25, -4.0, 2.0, 1.5, -0.5]], dtype=np.float32
    )
    dispatch = op_test_harness.extract_dispatch_model(
        result.model_bytes, work_dir / "restored.aimodel"
    )
    fn0, fn1 = dispatch.functions
    out0 = op_test_harness.run_dispatch_model(
        dispatch, {"ane_part_0": {fn0.inputs[0].name: x_val.astype(np.float16)}}
    )["ane_part_0"][fn0.outputs[0].name].astype(np.float32)
    # CPU TOPK_V2(k=8) sorts values descending along the last axis.
    topk_vals_np = np.sort(out0, axis=-1)[:, ::-1]
    out1 = op_test_harness.run_dispatch_model(
        dispatch,
        {"ane_part_1": {fn1.inputs[0].name: topk_vals_np.astype(np.float16)}},
    )["ane_part_1"][fn1.outputs[0].name].astype(np.float32)
    _, ref_post = _run_on_litert_cpu(
        model_bytes,
        [x_val],
        [((1, 8), np.dtype(np.int32)), ((1, 8), np.dtype(np.float32))],
    )
    np.testing.assert_allclose(out1, ref_post, rtol=5e-3, atol=5e-3)

  def test_cpu_seeds_cover_arg_max_large_embedding_and_dynamic_slice(self):
    # ARG_MAX splits two clusters.
    b = tflite_model_builder.ModelBuilder()
    x = b.add_input("x", (1, 8), ir.ElementType.FLOAT32)
    mid = _add_fc_chain(b, x, num_ops=10, dim=8, prefix="a")
    axis = b.add_constant("axis", np.array([1], dtype=np.int32))
    idx = b.add_output("idx", (1,), ir.ElementType.INT32)
    b.add_operator("ARG_MAX", [mid, axis], [idx])
    fb = _read_model(b.build().serialize())
    plan = partition.plan_ane_partitions(fb, min_ane_cluster_ops=10)
    self.assertIsNotNone(plan)
    assert plan is not None
    self.assertLen(plan.ane_clusters, 1)
    self.assertLen(plan.cpu_op_indices, 1)

    # Dynamic SLICE is a CPU seed; static SLICE is not.
    b_dyn = tflite_model_builder.ModelBuilder()
    xd = b_dyn.add_input("x", (1, 8), ir.ElementType.FLOAT32)
    beg_dyn = b_dyn.add_input("begin", (2,), ir.ElementType.INT32)
    size_const = b_dyn.add_constant("size", np.array([1, 4], dtype=np.int32))
    mid_d = _add_fc_chain(b_dyn, xd, num_ops=10, dim=8, prefix="d")
    out_d = b_dyn.add_output("out", (1, 4), ir.ElementType.FLOAT32)
    b_dyn.add_operator("SLICE", [mid_d, beg_dyn, size_const], [out_d])
    fb_dyn = _read_model(b_dyn.build().serialize())
    self.assertIsNotNone(
        partition.plan_ane_partitions(fb_dyn, min_ane_cluster_ops=10)
    )

    b_stat = tflite_model_builder.ModelBuilder()
    xs = b_stat.add_input("x", (1, 8), ir.ElementType.FLOAT32)
    beg_const = b_stat.add_constant("begin", np.array([0, 0], dtype=np.int32))
    size_c = b_stat.add_constant("size", np.array([1, 4], dtype=np.int32))
    mid_s = _add_fc_chain(b_stat, xs, num_ops=10, dim=8, prefix="s")
    out_s = b_stat.add_output("out", (1, 4), ir.ElementType.FLOAT32)
    b_stat.add_operator("SLICE", [mid_s, beg_const, size_c], [out_s])
    fb_stat = _read_model(b_stat.build().serialize())
    self.assertIsNone(
        partition.plan_ane_partitions(fb_stat, min_ane_cluster_ops=10)
    )

    # EMBEDDING_LOOKUP > 256 rows is a CPU seed; <= 256 rows is not.
    for rows, expect_seed in ((256, False), (512, True)):
      be = tflite_model_builder.ModelBuilder()
      ids = be.add_input("ids", (1,), ir.ElementType.INT32)
      tbl = be.add_constant("tbl", np.zeros((rows, 8), dtype=np.float32))
      emb = be.add_tensor("emb", (1, 8), ir.ElementType.FLOAT32)
      be.add_operator("EMBEDDING_LOOKUP", [ids, tbl], [emb])
      _add_fc_chain(be, emb, num_ops=10, dim=8, prefix="e", is_output=True)
      fb_e = _read_model(be.build().serialize())
      plan_e = partition.plan_ane_partitions(fb_e, min_ane_cluster_ops=10)
      if expect_seed:
        self.assertIsNotNone(plan_e)
      else:
        self.assertIsNone(plan_e)

  def test_unpack_folds_into_downstream_ane_cluster_via_alap(self):
    builder = tflite_model_builder.ModelBuilder()
    packed = builder.add_input("packed_kv", (2, 1, 8), ir.ElementType.FLOAT32)
    angle = builder.add_input("angle", (1, 8), ir.ElementType.FLOAT32)
    sin_out = builder.add_tensor("sin_out", (1, 8), ir.ElementType.FLOAT32)
    builder.add_operator("SIN", [angle], [sin_out])

    u0 = builder.add_tensor("u0", (1, 8), ir.ElementType.FLOAT32)
    u1 = builder.add_tensor("u1", (1, 8), ir.ElementType.FLOAT32)
    unpack_opts = schema_fb.UnpackOptionsT()
    unpack_opts.num = 2
    unpack_opts.axis = 0
    builder.add_operator("UNPACK", [packed], [u0, u1], options=unpack_opts)

    sum0 = builder.add_tensor("sum0", (1, 8), ir.ElementType.FLOAT32)
    sum1 = builder.add_tensor("sum1", (1, 8), ir.ElementType.FLOAT32)
    builder.add_operator("ADD", [sin_out, u0], [sum0])
    builder.add_operator("ADD", [sum0, u1], [sum1])
    _add_fc_chain(
        builder, sum1, num_ops=10, dim=8, prefix="dec", is_output=True
    )
    model_bytes = builder.build().serialize()

    fb = _read_model(model_bytes)
    plan = partition.plan_ane_partitions(fb, min_ane_cluster_ops=10)
    self.assertIsNotNone(plan)
    assert plan is not None
    self.assertLen(plan.ane_clusters, 1)
    # Only SIN stays on CPU; UNPACK folds into ane_part_0 with the packed input.
    self.assertLen(plan.cpu_op_indices, 1)
    self.assertIn(packed, plan.ane_clusters[0].input_tensors)
    self.assertNotIn(u0, plan.ane_clusters[0].input_tensors)
    self.assertNotIn(u1, plan.ane_clusters[0].input_tensors)

  def test_rank0_scalar_int32_boundary_op_demoted_to_cpu(self):
    builder = tflite_model_builder.ModelBuilder()
    step = builder.add_input("step", (), ir.ElementType.INT32)
    x = builder.add_input("x", (1, 8), ir.ElementType.FLOAT32)
    sin_out = builder.add_tensor("sin_out", (1, 8), ir.ElementType.FLOAT32)
    builder.add_operator("SIN", [x], [sin_out])

    step_vec = builder.add_tensor("step_vec", (1,), ir.ElementType.INT32)
    shape_1 = builder.add_constant("shape_1", np.array([1], dtype=np.int32))
    builder.add_operator("RESHAPE", [step, shape_1], [step_vec])
    step_f32 = builder.add_tensor("step_f32", (1,), ir.ElementType.FLOAT32)
    builder.add_operator("CAST", [step_vec], [step_f32])
    shifted = builder.add_tensor("shifted", (1, 8), ir.ElementType.FLOAT32)
    builder.add_operator("ADD", [sin_out, step_f32], [shifted])
    _add_fc_chain(
        builder, shifted, num_ops=10, dim=8, prefix="blk", is_output=True
    )
    model_bytes = builder.build().serialize()

    fb = _read_model(model_bytes)
    plan = partition.plan_ane_partitions(fb, min_ane_cluster_ops=10)
    self.assertIsNotNone(plan)
    assert plan is not None
    self.assertLen(plan.ane_clusters, 1)
    self.assertNotIn(step, plan.ane_clusters[0].input_tensors)

  def test_host_cast_fp32_inputs_detaches_transposed_nhwc_input(self):
    builder = tflite_model_builder.ModelBuilder()
    x = builder.add_input("x", (1, 4, 4, 8), ir.ElementType.FLOAT32)
    rng = np.random.default_rng(0)
    filt = builder.add_constant(
        "filt", rng.standard_normal((8, 3, 3, 8)).astype(np.float32) * 0.1
    )
    bias = builder.add_constant(
        "bias", np.linspace(-0.2, 0.2, 8, dtype=np.float32)
    )
    y = builder.add_output("y", (1, 4, 4, 8), ir.ElementType.FLOAT32)
    conv_opts = schema_fb.Conv2DOptionsT()
    conv_opts.padding = schema_fb.Padding.SAME
    conv_opts.strideW = 1
    conv_opts.strideH = 1
    builder.add_operator("CONV_2D", [x, filt, bias], [y], options=conv_opts)
    model_bytes = builder.build().serialize()

    work_dir = pathlib.Path(self.create_tempdir().full_path)
    result = compiler.compile_model(
        model_bytes,
        options=options_lib.CompilerOptions(
            precision=options_lib.Precision.FP16,
            host_cast_fp32_inputs=True,
        ),
        work_dir=work_dir,
    )
    compiled = ir.Model.load_from_bytes(result.model_bytes)
    sg = compiled.subgraph(0)
    dispatch_ops = [op for op in sg.ops if op.is_dispatch_op]
    self.assertLen(dispatch_ops, 1)
    self.assertEqual(
        dispatch_ops[0].inputs[0].element_type, ir.ElementType.FLOAT16
    )

    x_val = rng.standard_normal((1, 4, 4, 8)).astype(np.float32)
    dispatch = op_test_harness.extract_dispatch_model(
        result.model_bytes, work_dir / "restored.aimodel"
    )
    (fn,) = dispatch.functions
    actual = op_test_harness.run_dispatch_model(
        dispatch, {fn.name: {fn.inputs[0].name: x_val.astype(np.float16)}}
    )[fn.name][fn.outputs[0].name].astype(np.float32)
    (expected,) = _run_on_litert_cpu(
        model_bytes, [x_val], [((1, 4, 4, 8), np.dtype(np.float32))]
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-2, atol=1e-2)

  def test_host_cast_fp32_inputs_converts_bool_and_dus_int32_starts(self):
    builder = tflite_model_builder.ModelBuilder()
    cache = builder.add_input("cache", (2, 16, 8), ir.ElementType.FLOAT32)
    upd = builder.add_input("upd", (2, 1, 8), ir.ElementType.FLOAT32)
    start = builder.add_input("start", (3,), ir.ElementType.INT32)
    mask = builder.add_input("mask", (2, 16, 8), ir.ElementType.BOOL)
    updated = builder.add_tensor("updated", (2, 16, 8), ir.ElementType.FLOAT32)
    builder.add_operator("DYNAMIC_UPDATE_SLICE", [cache, upd, start], [updated])
    zeros = builder.add_constant(
        "zeros", np.zeros((2, 16, 8), dtype=np.float32)
    )
    out = builder.add_output("out", (2, 16, 8), ir.ElementType.FLOAT32)
    builder.add_operator("SELECT_V2", [mask, updated, zeros], [out])
    model_bytes = builder.build().serialize()

    work_dir = pathlib.Path(self.create_tempdir().full_path)
    result = compiler.compile_model(
        model_bytes,
        options=options_lib.CompilerOptions(
            precision=options_lib.Precision.FP16,
            host_cast_fp32_inputs=True,
        ),
        work_dir=work_dir,
    )
    compiled = ir.Model.load_from_bytes(result.model_bytes)
    sg = compiled.subgraph(0)
    dispatch_ops = [op for op in sg.ops if op.is_dispatch_op]
    self.assertLen(dispatch_ops, 1)
    # Every input to DISPATCH_OP (cache, upd, start, mask) is narrowed to FP16.
    self.assertEqual(
        [t.element_type for t in dispatch_ops[0].inputs],
        [ir.ElementType.FLOAT16] * 4,
    )
    # Outer graph restores original input dtypes (F32, F32, INT32, BOOL).
    self.assertEqual(
        [t.element_type for t in sg.inputs],
        [
            ir.ElementType.FLOAT32,
            ir.ElementType.FLOAT32,
            ir.ElementType.INT32,
            ir.ElementType.BOOL,
        ],
    )

    # Execute the compiled dispatch function with host-cast FP16 inputs to
    # verify BOOL -> GREATER(inp_f16, 0.5) and FP16 DYNAMIC_UPDATE_SLICE.
    rng = np.random.default_rng(1)
    cache_val = rng.standard_normal((2, 16, 8)).astype(np.float32)
    upd_val = (rng.standard_normal((2, 1, 8)) + 5.0).astype(np.float32)
    start_val = np.array([0, 7, 0], dtype=np.int32)
    mask_val = rng.integers(0, 2, size=(2, 16, 8)).astype(np.bool_)

    dispatch = op_test_harness.extract_dispatch_model(
        result.model_bytes, work_dir / "restored.aimodel"
    )
    (fn,) = dispatch.functions
    actual = op_test_harness.run_dispatch_model(
        dispatch,
        {
            fn.name: {
                fn.inputs[0].name: cache_val.astype(np.float16),
                fn.inputs[1].name: upd_val.astype(np.float16),
                fn.inputs[2].name: start_val.astype(np.float16),
                fn.inputs[3].name: mask_val.astype(np.float16),
            }
        },
    )[fn.name][fn.outputs[0].name].astype(np.float32)
    expected = cache_val.copy()
    expected[:, 7:8, :] = upd_val
    expected = np.where(mask_val, expected, 0.0)
    np.testing.assert_allclose(actual, expected, rtol=5e-3, atol=5e-3)

  def test_host_cast_fp32_inputs_keeps_int32_for_large_or_multi_slice_dus(self):
    for cache_dim, upd_dim in ((2049, 1), (16, 2)):
      builder = tflite_model_builder.ModelBuilder()
      cache = builder.add_input(
          "cache", (1, cache_dim, 4), ir.ElementType.FLOAT32
      )
      upd = builder.add_input("upd", (1, upd_dim, 4), ir.ElementType.FLOAT32)
      start = builder.add_input("start", (3,), ir.ElementType.INT32)
      out = builder.add_output("out", (1, cache_dim, 4), ir.ElementType.FLOAT32)
      builder.add_operator("DYNAMIC_UPDATE_SLICE", [cache, upd, start], [out])
      model_bytes = builder.build().serialize()

      work_dir = pathlib.Path(self.create_tempdir().full_path)
      result = compiler.compile_model(
          model_bytes,
          options=options_lib.CompilerOptions(
              precision=options_lib.Precision.FP16,
              host_cast_fp32_inputs=True,
          ),
          work_dir=work_dir,
      )
      compiled = ir.Model.load_from_bytes(result.model_bytes)
      dispatch_ops = [
          op for op in compiled.subgraph(0).ops if op.is_dispatch_op
      ]
      self.assertLen(dispatch_ops, 1)
      # `start` must stay INT32 when axis > 2048 or update slice > 1.
      self.assertEqual(
          dispatch_ops[0].inputs[2].element_type, ir.ElementType.INT32
      )

  def test_non_float_boundary_ports_demoted_except_int32_dus_start(self):
    builder = tflite_model_builder.ModelBuilder()
    ids = builder.add_input("ids", (1, 8), ir.ElementType.INT32)
    cache = builder.add_input("cache", (2, 16, 8), ir.ElementType.FLOAT32)
    upd_in = builder.add_input("upd_in", (2, 1, 8), ir.ElementType.FLOAT32)
    start = builder.add_input("start", (3,), ir.ElementType.INT32)
    sin_out = builder.add_tensor("sin_out", (1, 8), ir.ElementType.FLOAT32)
    x = builder.add_input("x", (1, 8), ir.ElementType.FLOAT32)
    builder.add_operator("SIN", [x], [sin_out])
    upd = builder.add_tensor("upd", (2, 1, 8), ir.ElementType.FLOAT32)
    builder.add_operator("ADD", [upd_in, sin_out], [upd])

    ids_f32 = builder.add_tensor("ids_f32", (1, 8), ir.ElementType.FLOAT32)
    builder.add_operator("CAST", [ids], [ids_f32])
    shifted = builder.add_tensor("shifted", (1, 8), ir.ElementType.FLOAT32)
    builder.add_operator("ADD", [sin_out, ids_f32], [shifted])
    updated = builder.add_output("updated", (2, 16, 8), ir.ElementType.FLOAT32)
    builder.add_operator("DYNAMIC_UPDATE_SLICE", [cache, upd, start], [updated])
    chain_out = _add_fc_chain(
        builder, shifted, num_ops=10, dim=8, prefix="blk", is_output=True
    )
    zero = builder.add_constant("zero", np.array(0.0, dtype=np.float32))
    flag = builder.add_output("flag", (1, 8), ir.ElementType.BOOL)
    builder.add_operator("GREATER", [chain_out, zero], [flag])

    fb = _read_model(builder.build().serialize())
    plan = partition.plan_ane_partitions(fb, min_ane_cluster_ops=10)
    self.assertIsNotNone(plan)
    assert plan is not None
    self.assertLen(plan.ane_clusters, 1)
    cluster = plan.ane_clusters[0]
    self.assertNotIn(ids, cluster.input_tensors)
    self.assertIn(ids_f32, cluster.input_tensors)
    self.assertIn(start, cluster.input_tensors)
    self.assertNotIn(flag, cluster.output_tensors)

  def test_int64_dus_start_demoted_to_cpu(self):
    builder = tflite_model_builder.ModelBuilder()
    cache = builder.add_input("cache", (2, 16, 8), ir.ElementType.FLOAT32)
    upd_in = builder.add_input("upd_in", (2, 1, 8), ir.ElementType.FLOAT32)
    start64 = builder.add_input("start64", (3,), ir.ElementType.INT64)
    x = builder.add_input("x", (1, 8), ir.ElementType.FLOAT32)
    sin_out = builder.add_tensor("sin_out", (1, 8), ir.ElementType.FLOAT32)
    builder.add_operator("SIN", [x], [sin_out])
    upd = builder.add_tensor("upd", (2, 1, 8), ir.ElementType.FLOAT32)
    builder.add_operator("ADD", [upd_in, sin_out], [upd])
    updated = builder.add_output("updated", (2, 16, 8), ir.ElementType.FLOAT32)
    builder.add_operator(
        "DYNAMIC_UPDATE_SLICE", [cache, upd, start64], [updated]
    )
    _add_fc_chain(
        builder, sin_out, num_ops=10, dim=8, prefix="blk", is_output=True
    )

    fb = _read_model(builder.build().serialize())
    plan = partition.plan_ane_partitions(fb, min_ane_cluster_ops=10)
    self.assertIsNotNone(plan)
    assert plan is not None
    self.assertLen(plan.ane_clusters, 1)
    self.assertNotIn(start64, plan.ane_clusters[0].input_tensors)

  def test_empty_model_and_empty_ops_return_none(self):
    empty_model = schema_fb.ModelT()
    self.assertIsNone(partition.plan_ane_partitions(empty_model))

    no_ops_model = schema_fb.ModelT()
    no_ops_model.subgraphs = [schema_fb.SubGraphT()]
    self.assertIsNone(partition.plan_ane_partitions(no_ops_model))

  def test_cpu_seeds_cover_cos_floor_mod_sign_and_div_types(self):
    # Unary CPU seed ops: COS, SIGN.
    for op_name in ("COS", "SIGN"):
      b = tflite_model_builder.ModelBuilder()
      x = b.add_input("x", (1, 8), ir.ElementType.FLOAT32)
      seed_out = b.add_tensor("seed_out", (1, 8), ir.ElementType.FLOAT32)
      b.add_operator(op_name, [x], [seed_out])
      _add_fc_chain(b, seed_out, num_ops=6, dim=8, prefix="blk", is_output=True)
      fb = _read_model(b.build().serialize())
      plan = partition.plan_ane_partitions(fb, min_ane_cluster_ops=6)
      self.assertIsNotNone(plan, msg=f"Expected {op_name} to be a CPU seed")
      assert plan is not None
      self.assertLen(plan.ane_clusters, 1)
      self.assertLen(plan.cpu_op_indices, 1)

    # Binary CPU seed op: FLOOR_MOD.
    b_mod = tflite_model_builder.ModelBuilder()
    xm = b_mod.add_input("x", (1, 8), ir.ElementType.FLOAT32)
    ym = b_mod.add_input("y", (1, 8), ir.ElementType.FLOAT32)
    mod_out = b_mod.add_tensor("mod_out", (1, 8), ir.ElementType.FLOAT32)
    b_mod.add_operator("FLOOR_MOD", [xm, ym], [mod_out])
    _add_fc_chain(
        b_mod, mod_out, num_ops=6, dim=8, prefix="mod", is_output=True
    )
    fb_mod = _read_model(b_mod.build().serialize())
    plan_mod = partition.plan_ane_partitions(fb_mod, min_ane_cluster_ops=6)
    self.assertIsNotNone(plan_mod)
    assert plan_mod is not None
    self.assertLen(plan_mod.ane_clusters, 1)
    self.assertLen(plan_mod.cpu_op_indices, 1)

    # Integer DIV (INT32, INT64) is a CPU seed; float DIV (FLOAT32) is not.
    for dtype, expect_seed in (
        (ir.ElementType.INT32, True),
        (ir.ElementType.INT64, True),
        (ir.ElementType.FLOAT32, False),
    ):
      bd = tflite_model_builder.ModelBuilder()
      a = bd.add_input("a", (1, 8), dtype)
      bv = bd.add_input("b", (1, 8), dtype)
      q = bd.add_tensor("q", (1, 8), dtype)
      bd.add_operator("DIV", [a, bv], [q])
      if dtype != ir.ElementType.FLOAT32:
        qf = bd.add_tensor("qf", (1, 8), ir.ElementType.FLOAT32)
        bd.add_operator("CAST", [q], [qf])
      else:
        qf = q
      _add_fc_chain(bd, qf, num_ops=6, dim=8, prefix="div", is_output=True)
      fb_d = _read_model(bd.build().serialize())
      plan_d = partition.plan_ane_partitions(fb_d, min_ane_cluster_ops=6)
      if expect_seed:
        self.assertIsNotNone(plan_d, msg=f"Expected {dtype} DIV to be CPU seed")
      else:
        self.assertIsNone(plan_d, msg="Expected FLOAT32 DIV not to be CPU seed")

  def test_non_heavy_and_portless_clusters_demoted_to_cpu(self):
    # Cluster with only lightweight ADD ops has no heavy ANE op -> demoted.
    b = tflite_model_builder.ModelBuilder()
    x = b.add_input("x", (1, 8), ir.ElementType.FLOAT32)
    cur = b.add_tensor("sin_out", (1, 8), ir.ElementType.FLOAT32)
    b.add_operator("SIN", [x], [cur])
    one = b.add_constant("one", np.ones((1, 8), dtype=np.float32))
    for i in range(6):
      nxt = (
          b.add_output(f"add_{i}", (1, 8), ir.ElementType.FLOAT32)
          if i == 5
          else b.add_tensor(f"add_{i}", (1, 8), ir.ElementType.FLOAT32)
      )
      b.add_operator("ADD", [cur, one], [nxt])
      cur = nxt
    fb = _read_model(b.build().serialize())
    self.assertIsNone(partition.plan_ane_partitions(fb, min_ane_cluster_ops=4))

    # Cluster fed solely by constant tensors has no non-constant inputs ->
    # demoted.
    bc = tflite_model_builder.ModelBuilder()
    xc = bc.add_input("x", (1, 8), ir.ElementType.FLOAT32)
    sin_c = bc.add_output("sin_c", (1, 8), ir.ElementType.FLOAT32)
    bc.add_operator("SIN", [xc], [sin_c])
    c_in = bc.add_constant("c_in", np.ones((1, 8), dtype=np.float32))
    _add_fc_chain(bc, c_in, num_ops=6, dim=8, prefix="const", is_output=True)
    fb_c = _read_model(bc.build().serialize())
    self.assertIsNone(
        partition.plan_ane_partitions(fb_c, min_ane_cluster_ops=4)
    )

  def test_unpack_subgraph_output_and_dead_unpack_skip_alap(self):
    b = tflite_model_builder.ModelBuilder()
    packed_out = b.add_input("packed_out", (2, 1, 8), ir.ElementType.FLOAT32)
    packed_dead = b.add_input("packed_dead", (2, 1, 8), ir.ElementType.FLOAT32)
    angle = b.add_input("angle", (1, 8), ir.ElementType.FLOAT32)
    sin_out = b.add_tensor("sin_out", (1, 8), ir.ElementType.FLOAT32)
    b.add_operator("SIN", [angle], [sin_out])

    # UNPACK whose output is a subgraph output should not fold via ALAP.
    uo0 = b.add_output("uo0", (1, 8), ir.ElementType.FLOAT32)
    uo1 = b.add_tensor("uo1", (1, 8), ir.ElementType.FLOAT32)
    opts = schema_fb.UnpackOptionsT()
    opts.num = 2
    opts.axis = 0
    b.add_operator("UNPACK", [packed_out], [uo0, uo1], options=opts)

    # UNPACK with no consumers should skip ALAP cleanly.
    ud0 = b.add_tensor("ud0", (1, 8), ir.ElementType.FLOAT32)
    ud1 = b.add_tensor("ud1", (1, 8), ir.ElementType.FLOAT32)
    b.add_operator("UNPACK", [packed_dead], [ud0, ud1], options=opts)

    sum0 = b.add_tensor("sum0", (1, 8), ir.ElementType.FLOAT32)
    b.add_operator("ADD", [sin_out, uo1], [sum0])
    _add_fc_chain(b, sum0, num_ops=6, dim=8, prefix="dec", is_output=True)

    fb = _read_model(b.build().serialize())
    plan = partition.plan_ane_partitions(fb, min_ane_cluster_ops=6)
    self.assertIsNotNone(plan)
    assert plan is not None
    self.assertLen(plan.ane_clusters, 1)
    # `uo1` remains an input to the downstream cluster because `UNPACK` stayed
    # at level 0 and got demoted to CPU.
    self.assertIn(uo1, plan.ane_clusters[0].input_tensors)

  def test_build_ane_subgraphs_model_single_multi_and_empty_clusters(self):
    # Multi-cluster model with shared buffer and optional -1 input tensor.
    b = tflite_model_builder.ModelBuilder()
    x = b.add_input("x", (1, 8), ir.ElementType.FLOAT32)
    mid = _add_fc_chain(b, x, num_ops=4, dim=8, prefix="pre")

    k_const = b.add_constant("k", np.array(8, dtype=np.int32))
    topk_vals = b.add_tensor("topk_vals", (1, 8), ir.ElementType.FLOAT32)
    topk_idxs = b.add_output("topk_idxs", (1, 8), ir.ElementType.INT32)
    b.add_operator("TOPK_V2", [mid, k_const], [topk_vals, topk_idxs])

    _add_fc_chain(b, topk_vals, num_ops=4, dim=8, prefix="post", is_output=True)
    fb = _read_model(b.build().serialize())

    # Replace the first op's bias with -1 (optional tensor) and share a weight
    # buffer between two tensors to verify remapping & deduplication.
    op0_inputs = list(fb.subgraphs[0].operators[0].inputs)
    op0_inputs[2] = -1
    fb.subgraphs[0].operators[0].inputs = op0_inputs
    w0_idx = int(fb.subgraphs[0].operators[0].inputs[1])
    w1_idx = int(fb.subgraphs[0].operators[1].inputs[1])
    shared_buf = int(fb.subgraphs[0].tensors[w0_idx].buffer)
    fb.subgraphs[0].tensors[w1_idx].buffer = shared_buf

    plan = partition.plan_ane_partitions(fb, min_ane_cluster_ops=4)
    self.assertIsNotNone(plan)
    assert plan is not None
    self.assertLen(plan.ane_clusters, 2)

    sub_bytes = partition.build_ane_subgraphs_model(fb, plan)
    sub_fb = _read_model(sub_bytes)

    self.assertLen(sub_fb.subgraphs, 2)
    self.assertLen(sub_fb.signatureDefs, 2)
    self.assertEqual(
        [sg.name for sg in sub_fb.subgraphs], [b"ane_part_0", b"ane_part_1"]
    )
    for idx, (sg, sig, cluster) in enumerate(
        zip(
            sub_fb.subgraphs,
            sub_fb.signatureDefs,
            plan.ane_clusters,
            strict=True,
        )
    ):
      self.assertEqual(sig.signatureKey, cluster.function_name.encode("utf-8"))
      self.assertEqual(sig.subgraphIndex, idx)
      self.assertLen(sg.operators, len(cluster.op_indices))
      self.assertLen(sg.inputs, len(cluster.input_tensors))
      self.assertLen(sg.outputs, len(cluster.output_tensors))
      self.assertEqual(
          [tm.name for tm in sig.inputs],
          [f"in_{p}".encode("utf-8") for p in range(len(sg.inputs))],
      )
      self.assertEqual([tm.tensorIndex for tm in sig.inputs], list(sg.inputs))
      self.assertEqual(
          [tm.name for tm in sig.outputs],
          [f"out_{p}".encode("utf-8") for p in range(len(sg.outputs))],
      )
      self.assertEqual([tm.tensorIndex for tm in sig.outputs], list(sg.outputs))

    # Optional -1 bias preserved; shared weight buffer deduplicated.
    sg0 = sub_fb.subgraphs[0]
    self.assertEqual(sg0.operators[0].inputs[2], -1)
    remapped_w0 = int(sg0.operators[0].inputs[1])
    remapped_w1 = int(sg0.operators[1].inputs[1])
    self.assertEqual(
        sg0.tensors[remapped_w0].buffer, sg0.tensors[remapped_w1].buffer
    )
    self.assertGreater(sg0.tensors[remapped_w0].buffer, 0)

    # Single-cluster plan produces exactly 1 subgraph and 1 SignatureDef.
    single_plan = partition.PartitionPlan(
        ane_clusters=(plan.ane_clusters[0],),
        cpu_op_indices=plan.cpu_op_indices,
        op_levels=plan.op_levels,
    )
    single_fb = _read_model(
        partition.build_ane_subgraphs_model(fb, single_plan)
    )
    self.assertLen(single_fb.subgraphs, 1)
    self.assertLen(single_fb.signatureDefs, 1)
    self.assertEqual(single_fb.signatureDefs[0].signatureKey, b"ane_part_0")

    # Empty clusters produces a valid flatbuffer with 0 subgraphs & signatures.
    empty_plan = partition.PartitionPlan(
        ane_clusters=(),
        cpu_op_indices=plan.cpu_op_indices,
        op_levels=plan.op_levels,
    )
    empty_fb = _read_model(partition.build_ane_subgraphs_model(fb, empty_plan))
    self.assertEmpty(empty_fb.subgraphs)
    self.assertEmpty(empty_fb.signatureDefs)

  def test_stitch_dispatched_model_multi_cluster_scheduling_and_dce(self):
    b = tflite_model_builder.ModelBuilder()
    x = b.add_input("x", (1, 8), ir.ElementType.FLOAT32)
    mid = _add_fc_chain(b, x, num_ops=4, dim=8, prefix="pre")

    k_const = b.add_constant("k", np.array(8, dtype=np.int32))
    topk_vals = b.add_tensor("topk_vals", (1, 8), ir.ElementType.FLOAT32)
    topk_idxs = b.add_output("topk_idxs", (1, 8), ir.ElementType.INT32)
    b.add_operator("TOPK_V2", [mid, k_const], [topk_vals, topk_idxs])

    _add_fc_chain(b, topk_vals, num_ops=4, dim=8, prefix="post", is_output=True)
    fb = _read_model(b.build().serialize())

    plan = partition.plan_ane_partitions(fb, min_ane_cluster_ops=4)
    self.assertIsNotNone(plan)
    assert plan is not None
    self.assertLen(plan.ane_clusters, 2)

    container = b"FAKE_LCAI_MULTI_CLUSTER_CONTAINER"
    stitched_bytes = partition.stitch_dispatched_model(
        fb,
        plan,
        container,
        host_cast_inputs=[[False], [False]],
        host_cast_outputs=[[False], [False]],
        soc_manufacturer="Apple",
        soc_model="A19",
        bytecode_alignment=64,
    )

    stitched_fb = _read_model(stitched_bytes)
    stitched_sg = stitched_fb.subgraphs[0]
    op_codes = [
        partition._op_code(op, stitched_fb.operatorCodes)
        for op in stitched_sg.operators
    ]
    self.assertEqual(
        op_codes,
        [
            schema_fb.BuiltinOperator.CUSTOM,
            schema_fb.BuiltinOperator.TOPK_V2,
            schema_fb.BuiltinOperator.CUSTOM,
        ],
    )
    # DCE pruned internal weights/activations from both offloaded clusters.
    self.assertLess(len(stitched_sg.tensors), len(fb.subgraphs[0].tensors))
    self.assertIn(container, stitched_bytes)

    # Verify LiteRT IR recognizes both DISPATCH_OPs.
    stitched_ir = ir.Model.load_from_bytes(stitched_bytes)
    ir_dispatch_ops = [
        op for op in stitched_ir.subgraph(0).ops if op.is_dispatch_op
    ]
    self.assertLen(ir_dispatch_ops, 2)

    # `_ensure_opcode` adds a new custom opcode once and reuses it on repeat.
    first_idx = partition._ensure_opcode(
        fb, schema_fb.BuiltinOperator.CUSTOM, custom_code="MY_CUSTOM_OP"
    )
    second_idx = partition._ensure_opcode(
        fb, schema_fb.BuiltinOperator.CUSTOM, custom_code="MY_CUSTOM_OP"
    )
    self.assertEqual(first_idx, second_idx)

  def test_stitch_dispatched_model_host_casts_preserve_output_dtype(self):
    # Build a model with an existing CAST opcode, a FLOAT32 cluster input, and
    # two cluster outputs: one FLOAT32 and one INT32 (non-FLOAT32).
    b = tflite_model_builder.ModelBuilder()
    x = b.add_input("x", (1, 8), ir.ElementType.FLOAT32)
    sin_out = b.add_tensor("sin_out", (1, 8), ir.ElementType.FLOAT32)
    b.add_operator("SIN", [x], [sin_out])

    fc_out = b.add_output("fc_out", (1, 8), ir.ElementType.FLOAT32)
    w = b.add_constant("w", np.eye(8, dtype=np.float32))
    bias = b.add_constant("b", np.zeros((8,), dtype=np.float32))
    b.add_operator("FULLY_CONNECTED", [sin_out, w, bias], [fc_out])

    int_out = b.add_output("int_out", (1, 8), ir.ElementType.INT32)
    b.add_operator("CAST", [fc_out], [int_out])
    fb = _read_model(b.build().serialize())

    # Synthetic plan offloading ops 1 and 2 into one cluster with 1 FLOAT32
    # input and 2 outputs (FLOAT32, INT32).
    plan = partition.PartitionPlan(
        ane_clusters=(
            partition.AneCluster(
                function_name="ane_part_0",
                level=2,
                op_indices=(1, 2),
                input_tensors=(sin_out,),
                output_tensors=(fc_out, int_out),
            ),
        ),
        cpu_op_indices=(0,),
        op_levels=(1, 2, 2),
    )

    stitched_bytes = partition.stitch_dispatched_model(
        fb,
        plan,
        b"FAKE_LCAI_CAST_CONTAINER",
        host_cast_inputs=[[True]],
        host_cast_outputs=[[True, True]],
        soc_manufacturer="Apple",
        soc_model="A19",
        bytecode_alignment=64,
    )
    stitched_fb = _read_model(stitched_bytes)
    sg = stitched_fb.subgraphs[0]
    op_codes = [
        partition._op_code(op, stitched_fb.operatorCodes) for op in sg.operators
    ]
    self.assertEqual(
        op_codes,
        [
            schema_fb.BuiltinOperator.SIN,
            schema_fb.BuiltinOperator.CAST,
            schema_fb.BuiltinOperator.CUSTOM,
            schema_fb.BuiltinOperator.CAST,
            schema_fb.BuiltinOperator.CAST,
        ],
    )

    in_cast = sg.operators[1]
    disp_op = sg.operators[2]
    out_cast_f32 = sg.operators[3]
    out_cast_i32 = sg.operators[4]

    # Input host cast: FLOAT32 -> FLOAT16 into DISPATCH_OP.
    self.assertEqual(
        in_cast.builtinOptions.inDataType, schema_fb.TensorType.FLOAT32
    )
    self.assertEqual(
        in_cast.builtinOptions.outDataType, schema_fb.TensorType.FLOAT16
    )
    self.assertEqual(disp_op.inputs[0], in_cast.outputs[0])
    self.assertEqual(
        sg.tensors[disp_op.inputs[0]].type, schema_fb.TensorType.FLOAT16
    )
    self.assertEqual(sg.tensors[disp_op.inputs[0]].name, b"ane_part_0_in_0_f16")

    # Output host casts: FLOAT16 -> orig_out.type (FLOAT32 and INT32).
    self.assertEqual(
        out_cast_f32.builtinOptions.inDataType, schema_fb.TensorType.FLOAT16
    )
    self.assertEqual(
        out_cast_f32.builtinOptions.outDataType, schema_fb.TensorType.FLOAT32
    )
    self.assertEqual(out_cast_f32.inputs[0], disp_op.outputs[0])
    self.assertEqual(
        sg.tensors[disp_op.outputs[0]].type, schema_fb.TensorType.FLOAT16
    )

    self.assertEqual(
        out_cast_i32.builtinOptions.inDataType, schema_fb.TensorType.FLOAT16
    )
    self.assertEqual(
        out_cast_i32.builtinOptions.outDataType, schema_fb.TensorType.INT32
    )
    self.assertEqual(out_cast_i32.inputs[0], disp_op.outputs[1])
    self.assertEqual(
        sg.tensors[disp_op.outputs[1]].type, schema_fb.TensorType.FLOAT16
    )

  def test_stitch_dispatched_model_mismatched_cast_flags_raises_value_error(
      self,
  ):
    b = tflite_model_builder.ModelBuilder()
    x = b.add_input("x", (1, 8), ir.ElementType.FLOAT32)
    sin_out = b.add_tensor("sin_out", (1, 8), ir.ElementType.FLOAT32)
    b.add_operator("SIN", [x], [sin_out])
    _add_fc_chain(b, sin_out, num_ops=4, dim=8, prefix="blk", is_output=True)
    fb = _read_model(b.build().serialize())

    plan = partition.plan_ane_partitions(fb, min_ane_cluster_ops=4)
    self.assertIsNotNone(plan)
    assert plan is not None

    # Outer cluster-count mismatch.
    with self.assertRaises(ValueError):
      partition.stitch_dispatched_model(
          fb,
          plan,
          b"CONTAINER",
          host_cast_inputs=[],
          host_cast_outputs=[[False]],
          soc_manufacturer="Apple",
          soc_model="A19",
          bytecode_alignment=64,
      )

    # Inner input port-count mismatch (expected 1 flag, got 2).
    with self.assertRaises(ValueError):
      partition.stitch_dispatched_model(
          fb,
          plan,
          b"CONTAINER",
          host_cast_inputs=[[False, False]],
          host_cast_outputs=[[False]],
          soc_manufacturer="Apple",
          soc_model="A19",
          bytecode_alignment=64,
      )

    # Inner output port-count mismatch (expected 1 flag, got 0).
    with self.assertRaises(ValueError):
      partition.stitch_dispatched_model(
          fb,
          plan,
          b"CONTAINER",
          host_cast_inputs=[[False]],
          host_cast_outputs=[[]],
          soc_manufacturer="Apple",
          soc_model="A19",
          bytecode_alignment=64,
      )

  def test_non_embedding_op_with_large_second_input_is_not_cpu_seed(self):
    b = tflite_model_builder.ModelBuilder()
    x = b.add_input("x", (1, 8), ir.ElementType.FLOAT32)
    w_big = b.add_constant("w_big", np.zeros((257, 8), dtype=np.float32))
    b_big = b.add_constant("b_big", np.zeros((257,), dtype=np.float32))
    hid = b.add_tensor("hid", (1, 257), ir.ElementType.FLOAT32)
    b.add_operator("FULLY_CONNECTED", [x, w_big, b_big], [hid])

    w_proj = b.add_constant("w_proj", np.zeros((8, 257), dtype=np.float32))
    b_proj = b.add_constant("b_proj", np.zeros((8,), dtype=np.float32))
    proj = b.add_tensor("proj", (1, 8), ir.ElementType.FLOAT32)
    b.add_operator("FULLY_CONNECTED", [hid, w_proj, b_proj], [proj])
    _add_fc_chain(b, proj, num_ops=4, dim=8, prefix="fc", is_output=True)

    fb = _read_model(b.build().serialize())
    self.assertIsNone(partition.plan_ane_partitions(fb, min_ane_cluster_ops=4))

  def test_non_unpack_op_does_not_fold_via_alap(self):
    b = tflite_model_builder.ModelBuilder()
    x = b.add_input("x", (1, 8), ir.ElementType.FLOAT32)
    angle = b.add_input("angle", (1, 8), ir.ElementType.FLOAT32)
    sin_out = b.add_tensor("sin_out", (1, 8), ir.ElementType.FLOAT32)
    b.add_operator("SIN", [angle], [sin_out])

    relu_out = b.add_tensor("relu_out", (1, 8), ir.ElementType.FLOAT32)
    b.add_operator("RELU", [x], [relu_out])

    sum0 = b.add_tensor("sum0", (1, 8), ir.ElementType.FLOAT32)
    b.add_operator("ADD", [sin_out, relu_out], [sum0])
    _add_fc_chain(b, sum0, num_ops=6, dim=8, prefix="dec", is_output=True)

    fb = _read_model(b.build().serialize())
    plan = partition.plan_ane_partitions(fb, min_ane_cluster_ops=6)
    self.assertIsNotNone(plan)
    assert plan is not None
    self.assertLen(plan.ane_clusters, 1)
    # Unlike UNPACK, RELU stays at level 0 and is demoted to CPU.
    self.assertIn(relu_out, plan.ane_clusters[0].input_tensors)
    self.assertNotIn(x, plan.ane_clusters[0].input_tensors)

  def test_is_constant_tensor_rejects_empty_buffer_data(self):
    empty_buf = schema_fb.BufferT()
    empty_buf.data = np.empty((0,), dtype=np.uint8)
    non_empty_buf = schema_fb.BufferT()
    non_empty_buf.data = np.array([1], dtype=np.uint8)
    buffers = [schema_fb.BufferT(), empty_buf, non_empty_buf]

    empty_tensor = schema_fb.TensorT()
    empty_tensor.buffer = 1
    non_empty_tensor = schema_fb.TensorT()
    non_empty_tensor.buffer = 2
    tensors = [empty_tensor, non_empty_tensor]

    self.assertFalse(partition._is_constant_tensor(0, tensors, buffers))
    self.assertTrue(partition._is_constant_tensor(1, tensors, buffers))

  def test_is_cpu_seed_op_slice_with_too_few_inputs_returns_false(self):
    opcode = schema_fb.OperatorCodeT()
    opcode.builtinCode = schema_fb.BuiltinOperator.SLICE
    op = schema_fb.OperatorT()
    op.opcodeIndex = 0
    op.inputs = [0]

    self.assertFalse(partition._is_cpu_seed_op(op, [opcode], [], []))

  def test_is_cpu_seed_op_embedding_lookup_with_too_few_inputs_returns_false(
      self,
  ):
    opcode = schema_fb.OperatorCodeT()
    opcode.builtinCode = schema_fb.BuiltinOperator.EMBEDDING_LOOKUP
    op = schema_fb.OperatorT()
    op.opcodeIndex = 0
    op.inputs = [0]

    self.assertFalse(partition._is_cpu_seed_op(op, [opcode], [], []))

  def test_is_cpu_seed_op_embedding_lookup_with_empty_table_shape_returns_false(
      self,
  ):
    opcode = schema_fb.OperatorCodeT()
    opcode.builtinCode = schema_fb.BuiltinOperator.EMBEDDING_LOOKUP
    op = schema_fb.OperatorT()
    op.opcodeIndex = 0
    op.inputs = [0, 1]

    ids_tensor = schema_fb.TensorT()
    ids_tensor.shape = [1]
    for table_shape in (None, []):
      table_tensor = schema_fb.TensorT()
      table_tensor.shape = table_shape
      self.assertFalse(
          partition._is_cpu_seed_op(
              op, [opcode], [ids_tensor, table_tensor], []
          )
      )

  def test_adjacent_unpacks_both_fold_into_downstream_ane_cluster_via_alap(
      self,
  ):
    builder = tflite_model_builder.ModelBuilder()
    packed_a = builder.add_input("packed_a", (2, 1, 8), ir.ElementType.FLOAT32)
    packed_b = builder.add_input("packed_b", (2, 1, 8), ir.ElementType.FLOAT32)
    angle = builder.add_input("angle", (1, 8), ir.ElementType.FLOAT32)
    sin_out = builder.add_tensor("sin_out", (1, 8), ir.ElementType.FLOAT32)
    builder.add_operator("SIN", [angle], [sin_out])

    unpack_opts = schema_fb.UnpackOptionsT()
    unpack_opts.num = 2
    unpack_opts.axis = 0

    a0 = builder.add_tensor("a0", (1, 8), ir.ElementType.FLOAT32)
    a1 = builder.add_tensor("a1", (1, 8), ir.ElementType.FLOAT32)
    builder.add_operator("UNPACK", [packed_a], [a0, a1], options=unpack_opts)

    b0 = builder.add_tensor("b0", (1, 8), ir.ElementType.FLOAT32)
    b1 = builder.add_tensor("b1", (1, 8), ir.ElementType.FLOAT32)
    builder.add_operator("UNPACK", [packed_b], [b0, b1], options=unpack_opts)

    s0 = builder.add_tensor("s0", (1, 8), ir.ElementType.FLOAT32)
    s1 = builder.add_tensor("s1", (1, 8), ir.ElementType.FLOAT32)
    s2 = builder.add_tensor("s2", (1, 8), ir.ElementType.FLOAT32)
    s3 = builder.add_tensor("s3", (1, 8), ir.ElementType.FLOAT32)
    builder.add_operator("ADD", [sin_out, a0], [s0])
    builder.add_operator("ADD", [s0, a1], [s1])
    builder.add_operator("ADD", [s1, b0], [s2])
    builder.add_operator("ADD", [s2, b1], [s3])
    _add_fc_chain(builder, s3, num_ops=10, dim=8, prefix="dec", is_output=True)

    fb = _read_model(builder.build().serialize())
    plan = partition.plan_ane_partitions(fb, min_ane_cluster_ops=10)
    self.assertIsNotNone(plan)
    assert plan is not None
    self.assertLen(plan.ane_clusters, 1)
    # Only SIN stays on CPU; both adjacent UNPACKs fold into ane_part_0.
    self.assertLen(plan.cpu_op_indices, 1)
    self.assertIn(packed_a, plan.ane_clusters[0].input_tensors)
    self.assertIn(packed_b, plan.ane_clusters[0].input_tensors)
    for unpacked in (a0, a1, b0, b1):
      self.assertNotIn(unpacked, plan.ane_clusters[0].input_tensors)

  def test_cpu_demoted_unpack_skips_alap_and_keeps_odd_level(self):
    b = tflite_model_builder.ModelBuilder()
    x = b.add_input("x", (1, 8), ir.ElementType.FLOAT32)
    cache = b.add_input("cache", (2, 16, 8), ir.ElementType.FLOAT32)
    upd_in = b.add_input("upd_in", (2, 1, 8), ir.ElementType.FLOAT32)
    packed_starts = b.add_input("packed_starts", (2, 3), ir.ElementType.INT32)

    sin_out = b.add_tensor("sin_out", (1, 8), ir.ElementType.FLOAT32)
    b.add_operator("SIN", [x], [sin_out])

    upd = b.add_tensor("upd", (2, 1, 8), ir.ElementType.FLOAT32)
    b.add_operator("ADD", [upd_in, sin_out], [upd])

    # UNPACK on INT32 is demoted to CPU (non-float boundary input), while its
    # consumers (DYNAMIC_UPDATE_SLICE start_indices) stay in the level-2 ANE
    # cluster. ALAP must skip CPU-demoted UNPACK so it retains an odd level.
    start0 = b.add_tensor("start0", (3,), ir.ElementType.INT32)
    start1 = b.add_tensor("start1", (3,), ir.ElementType.INT32)
    unpack_opts = schema_fb.UnpackOptionsT()
    unpack_opts.num = 2
    unpack_opts.axis = 0
    b.add_operator(
        "UNPACK", [packed_starts], [start0, start1], options=unpack_opts
    )

    updated0 = b.add_tensor("updated0", (2, 16, 8), ir.ElementType.FLOAT32)
    b.add_operator("DYNAMIC_UPDATE_SLICE", [cache, upd, start0], [updated0])
    updated1 = b.add_output("updated1", (2, 16, 8), ir.ElementType.FLOAT32)
    b.add_operator("DYNAMIC_UPDATE_SLICE", [updated0, upd, start1], [updated1])
    _add_fc_chain(b, sin_out, num_ops=6, dim=8, prefix="blk", is_output=True)

    fb = _read_model(b.build().serialize())
    plan = partition.plan_ane_partitions(fb, min_ane_cluster_ops=6)
    self.assertIsNotNone(plan)
    assert plan is not None
    self.assertLen(plan.ane_clusters, 1)
    unpack_idx = 2
    self.assertIn(unpack_idx, plan.cpu_op_indices)
    self.assertEqual(plan.op_levels[unpack_idx], 1)
    self.assertLess(plan.op_levels[unpack_idx], plan.ane_clusters[0].level)


if __name__ == "__main__":
  googletest.main()
