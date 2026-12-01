// Copyright 2026 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "ml_drift_delegate/delegate/composite/fuse_split_sdpa_cache_update.h"

#include <any>
#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_util.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/ir_model_util.h"  // from @ml_drift
#include "ml_drift/common/kernels/fully_connected.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/task/weights_layout.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/add_values_to_cache_parser.h"
#include "ml_drift_delegate/delegate/composite/custom_transformations.h"
#include "ml_drift_delegate/delegate/composite/fused_sdpa_cache_update_parser.h"
#include "ml_drift_delegate/delegate/composite/ir/litert_op_selector.h"
#include "ml_drift_delegate/delegate/composite/litert_op_selector.h"
#include "ml_drift_delegate/delegate/composite/runtime_batched_matmul_parser.h"
#include "ml_drift_delegate/delegate/delegate_options.h"

namespace litert::ml_drift {
namespace {

using ::ml_drift::Axis;
using ::ml_drift::BatchedMatMulAttributes;
using ::ml_drift::BHWC;
using ::ml_drift::BHWDC;
using ::ml_drift::CalculationsPrecision;
using ::ml_drift::ConcatAttributes;
using ::ml_drift::ConstTensorAttributes;
using ::ml_drift::CreateGpuModelInfo;
using ::ml_drift::DataType;
using ::ml_drift::ElementwiseAttributes;
using ::ml_drift::GetFullyConnectedWeightsDesc;
using ::ml_drift::GpuApi;
using ::ml_drift::GpuInfo;
using ::ml_drift::GpuModel;
using ::ml_drift::GraphFloat32;
using ::ml_drift::GraphToGpuModel;
using ::ml_drift::kMaxHalf;
using ::ml_drift::Node;
using ::ml_drift::OHWI;
using ::ml_drift::OperationType;
using ::ml_drift::SliceAttributes;
using ::ml_drift::SoftmaxAttributes;
using ::ml_drift::TensorDescriptor;
using ::ml_drift::TensorFloat32;
using ::ml_drift::TensorStorageType;
using ::ml_drift::TransposeAttributes;
using ::ml_drift::Value;
using ::ml_drift::WeightsLayout;
using ::ml_drift::ir::IrModel;
using ::ml_drift::ir::IrModelToGpuModel;
using ::ml_drift::ir::IrOp;
using ::ml_drift::ir::IrOpId;
using ::ml_drift::ir::IrQuantParams;
using ::ml_drift::ir::IrTensor;
using ::ml_drift::ir::IrTensorId;

struct SplitSdpaGraphOptions {
  int heads = 2;
  int g = 2;
  int new_len = 8;
  int cache_size = 16;
  int head_dim = 8;
  bool with_cache_update = true;
  bool value_new_transposed = false;
  // When true (with `with_cache_update && !value_new_transposed`), emits
  // `cu_v_in = Transpose(v_new, (0, 1, 3, 2))` before `add_out` and feeds it
  // to `add_values_to_cache` so the fused op can reuse it directly.
  bool pre_transpose_v_for_cache_update = false;
  // When true (with `with_cache_update && !value_new_transposed`), emits
  // `cu_v_in = Transpose(v_new, (0, 1, 3, 2))` AFTER `add_out` so it cannot be
  // reused before `fused_sdpa_cache_update` and must fall back to a fresh
  // transpose while pruning the post-add transpose cleanly.
  bool post_add_transpose_v_for_cache_update = false;
  // When true on `IrModel`, inserts a producer for `v_new` strictly between
  // `bmm_new_v` and `add_out` to isolate the `bmm_new_v` topological guard.
  bool place_v_new_prod_between_bmm_and_add = false;
  bool with_float_capping = false;
  float float_cap_value = kMaxHalf;
  std::optional<float> softcap;
  bool softcap_use_div = false;
  float mask_fill_value = -10000.0f;
  bool is_ring_buffer = true;
  int v_cache_ts_idx_override = 3;
  std::optional<int> kv_cache_batch_size_override;
  int num_layers = 1;
  // Optional overrides for negative / soundness tests.
  int k_bmm_dst_end_ch_index = 2;
  int v_bmm_src_end_ch_index = 2;
  bool v_bmm_also_set_dst_end_ch_index = false;
  DataType kv_weights_dtype = DataType::kFloat16;
  std::optional<WeightsLayout> k_weights_layout_override;
  std::optional<OHWI> k_weights_shape_override;
  bool set_new_bmm_runtime_check = false;
  bool use_wrong_mask_repeat_op = false;
  bool use_wrong_mask_outer_concat_axis = false;
  enum class ParamUpdRestMode {
    kDirectSlice,
    kRewrittenConcat,
    kRewrittenSliceOfConcat,
    kFlattened5Input,
    kReversedSub,
    kSingleChHeadConcatBadCh3,
  };
  ParamUpdRestMode param_upd_rest_mode = ParamUpdRestMode::kDirectSlice;
  bool use_unrelated_param_upd_rest = false;
  bool use_bad_param_upd_slot2_shape = false;
  bool wrap_param_src_in_2d_table = false;
  bool alias_k_and_v_cache = false;
  bool alias_k_and_v_new = false;
  // Optional downstream `Mul(attention, 2.0f)` consumer (used to verify
  // topological order in `IrModel`).
  bool add_downstream_mul = false;
};

RuntimeBatchedMatMulAttributes MakeRuntimeBmmAttr(
    const SplitSdpaGraphOptions& opts, bool is_src) {
  RuntimeBatchedMatMulAttributes attr;
  auto& ext = attr.external_weights.emplace();
  if (is_src) {
    ext.weights_shape = OHWI(opts.head_dim, opts.heads, 1, opts.cache_size);
    ext.desc =
        GetFullyConnectedWeightsDesc(opts.kv_weights_dtype, ext.weights_shape);
    ext.desc.layout = WeightsLayout::kOSpatialIOGroupI4O4;
    attr.runtime_check.src_end_ch_index = opts.v_bmm_src_end_ch_index;
    if (opts.v_bmm_also_set_dst_end_ch_index) {
      attr.runtime_check.dst_end_ch_index = 2;
    }
  } else {
    ext.weights_shape = opts.k_weights_shape_override.value_or(
        OHWI(opts.cache_size, opts.heads, 1, opts.head_dim));
    ext.desc =
        GetFullyConnectedWeightsDesc(opts.kv_weights_dtype, ext.weights_shape);
    ext.desc.layout = opts.k_weights_layout_override.value_or(
        WeightsLayout::kOSpatialIOGroupO4I4);
    attr.runtime_check.dst_end_ch_index = opts.k_bmm_dst_end_ch_index;
  }
  return attr;
}

GpuInfo GetTestGpuInfo(GpuApi api) {
  GpuInfo gpu_info;
  gpu_info.gpu_api = api;
  if (api == GpuApi::kMetal) {
    ::ml_drift::GetGpuInfoFromDeviceDescription("Apple A17 Pro", GpuApi::kMetal,
                                                &gpu_info);
    gpu_info.metal_info.buffer_max_size = 256 * 1024 * 1024;
    gpu_info.metal_info.image2d_max_width = 16384;
    gpu_info.metal_info.image2d_max_height = 16384;
    gpu_info.metal_info.image_array_max_layers = 2048;
    gpu_info.metal_info.image3d_max_width = 2048;
    gpu_info.metal_info.image3d_max_height = 2048;
    gpu_info.metal_info.image3d_max_depth = 2048;
    gpu_info.metal_info.max_work_group_size_x = 1024;
    gpu_info.metal_info.max_work_group_size_y = 1024;
    gpu_info.metal_info.max_work_group_size_z = 1024;
    gpu_info.metal_info.language_version =
        ::ml_drift::MetalLanguageVersion::kMetal3_0;
  }
  return gpu_info;
}

// ============================================================================
// GraphFloat32 builder
// ============================================================================

struct BuiltGraph {
  GraphFloat32 graph;
  Value* mask_raw = nullptr;
  Value* param_raw = nullptr;
  std::vector<Value*> queries;
  std::vector<Value*> k_caches;
  std::vector<Value*> v_caches;
  std::vector<Value*> k_news;
  std::vector<Value*> v_news;
  std::vector<Value*> pre_transposed_v_news;
  std::vector<Value*> attentions;
  std::vector<Value*> k_cache_outs;
  std::vector<Value*> v_cache_outs;
  std::vector<Value*> out_pasts;
  std::vector<Value*> probs_alls;
  std::vector<Value*> logits_alls;
};

Value* AddValue(GraphFloat32& graph, DataType dtype, const BHWC& shape,
                int ref = -1) {
  Value* v = graph.NewValue();
  v->tensor.type = dtype;
  v->tensor.shape = shape;
  v->tensor.ref = ref;
  return v;
}

Value* AddCopy(GraphFloat32& graph, Value* src) {
  Node* copy = graph.NewNode();
  copy->operation.type = ToString(OperationType::kCopy);
  graph.AddConsumer(copy->id, src->id);
  Value* dst = AddValue(graph, src->tensor.type, src->tensor.shape);
  graph.SetProducer(copy->id, dst->id);
  return dst;
}

Value* AddSlice(GraphFloat32& graph, Value* src, const BHWC& starts,
                const BHWC& ends) {
  Node* slice = graph.NewNode();
  slice->operation.type = ToString(OperationType::kSlice);
  SliceAttributes attr;
  attr.starts = starts;
  attr.ends = ends;
  attr.strides = BHWC(1, 1, 1, 1);
  slice->operation.attributes = attr;
  graph.AddConsumer(slice->id, src->id);
  Value* dst = AddValue(graph, src->tensor.type,
                        BHWC(ends.b - starts.b, ends.h - starts.h,
                             ends.w - starts.w, ends.c - starts.c));
  graph.SetProducer(slice->id, dst->id);
  return dst;
}

Value* AddConcat(GraphFloat32& graph, const std::vector<Value*>& raw_inputs,
                 Axis axis, const BHWC& out_shape) {
  std::vector<Value*> inputs = raw_inputs;
  for (size_t i = 0; i < inputs.size(); ++i) {
    for (size_t j = 0; j < i; ++j) {
      if (inputs[i] == inputs[j]) {
        inputs[i] = AddCopy(graph, inputs[j]);
        break;
      }
    }
  }
  Node* concat = graph.NewNode();
  concat->operation.type = ToString(OperationType::kConcat);
  ConcatAttributes attr;
  attr.axis = axis;
  concat->operation.attributes = attr;
  for (Value* in : inputs) {
    graph.AddConsumer(concat->id, in->id);
  }
  Value* dst = AddValue(graph, inputs[0]->tensor.type, out_shape);
  graph.SetProducer(concat->id, dst->id);
  return dst;
}

Value* AddElementwiseScalar(GraphFloat32& graph, OperationType op_type,
                            Value* src, const ::ml_drift::ScalarValue& param) {
  Node* node = graph.NewNode();
  node->operation.type = ToString(op_type);
  ElementwiseAttributes attr;
  attr.param = param;
  node->operation.attributes = attr;
  graph.AddConsumer(node->id, src->id);
  Value* dst = AddValue(graph, src->tensor.type, src->tensor.shape);
  graph.SetProducer(node->id, dst->id);
  return dst;
}

Value* AddSwapLastTwoTranspose(GraphFloat32& graph, Value* src) {
  Node* node = graph.NewNode();
  node->operation.type = ToString(OperationType::kTranspose);
  TransposeAttributes attr;
  attr.perm = BHWC(0, 1, 3, 2);
  node->operation.attributes = attr;
  graph.AddConsumer(node->id, src->id);
  const BHWC& s = src->tensor.shape;
  Value* dst = AddValue(graph, src->tensor.type, BHWC(s.b, s.h, s.c, s.w));
  graph.SetProducer(node->id, dst->id);
  return dst;
}

BuiltGraph BuildSplitSdpaGraph(const SplitSdpaGraphOptions& opts) {
  BuiltGraph built;
  GraphFloat32& g = built.graph;
  const int rows = opts.g * opts.new_len;
  const int w = opts.cache_size;
  const int t = opts.new_len;
  const int h = opts.heads;
  const int d = opts.head_dim;
  int next_ref = 10;

  built.mask_raw = AddValue(g, DataType::kBool, BHWC(1, 1, t, w + t), 1);
  Value* param_source = nullptr;
  if (opts.param_upd_rest_mode ==
      SplitSdpaGraphOptions::ParamUpdRestMode::kSingleChHeadConcatBadCh3) {
    Value* p0 = AddValue(g, DataType::kInt32, BHWC(1, 1, 1, 1), 2);
    Value* p1 = AddValue(g, DataType::kInt32, BHWC(1, 1, 1, 1), next_ref++);
    Value* p2 = AddValue(g, DataType::kInt32, BHWC(1, 1, 1, 1), next_ref++);
    Value* bad_ch3 =
        AddValue(g, DataType::kInt32, BHWC(1, 1, 1, 1), next_ref++);
    Value* tail = AddValue(g, DataType::kInt32, BHWC(1, 1, 1, 3), next_ref++);
    built.param_raw = AddConcat(g, {p0, p1, p2, bad_ch3, tail}, Axis::kChannels,
                                BHWC(1, 1, 1, 7));
    param_source = built.param_raw;
  } else if (opts.wrap_param_src_in_2d_table) {
    Value* table = AddValue(g, DataType::kInt32, BHWC(1, 2, 1, 7), 2);
    built.param_raw = AddSlice(g, table, BHWC(0, 0, 0, 0), BHWC(1, 1, 1, 7));
    param_source = built.param_raw;
  } else {
    built.param_raw = AddValue(g, DataType::kInt32, BHWC(1, 1, 1, 7), 2);
    param_source =
        AddSlice(g, built.param_raw, BHWC(0, 0, 0, 0), BHWC(1, 1, 1, 3));
  }

  Value* p_start =
      AddSlice(g, param_source, BHWC(0, 0, 0, 0), BHWC(1, 1, 1, 1));
  Value* p_rest =
      AddSlice(g, built.param_raw, BHWC(0, 0, 0, 3), BHWC(1, 1, 1, 7));

  Value* offset = AddElementwiseScalar(g, OperationType::kFloorMod, p_start, w);
  Value* active_past =
      AddElementwiseScalar(g, OperationType::kMinimum, p_start, w);

  Value* param_past = AddConcat(g, {offset, active_past, active_past, p_rest},
                                Axis::kChannels, BHWC(1, 1, 1, 7));
  Value* param_upd = nullptr;
  if (opts.with_cache_update) {
    Value* p_end =
        AddSlice(g, param_source, BHWC(0, 0, 0, 1), BHWC(1, 1, 1, 2));
    Value* p_aligned =
        AddSlice(g, param_source, BHWC(0, 0, 0, 2), BHWC(1, 1, 1, 3));
    Value* active_end =
        AddElementwiseScalar(g, OperationType::kMinimum, p_end, w);
    Value* slot2 =
        opts.use_bad_param_upd_slot2_shape
            ? AddValue(g, DataType::kInt32, BHWC(1, 1, 1, 2), next_ref++)
            : AddElementwiseScalar(g, OperationType::kMinimum, p_aligned, w);
    auto make_sub = [&](Value* lhs, Value* rhs) {
      Node* sub = g.NewNode();
      sub->operation.type = ToString(OperationType::kSub);
      g.AddConsumer(sub->id, lhs->id);
      g.AddConsumer(sub->id, rhs->id);
      Value* out = AddValue(g, DataType::kInt32, BHWC(1, 1, 1, 1));
      g.SetProducer(sub->id, out->id);
      return out;
    };
    if (opts.use_unrelated_param_upd_rest) {
      Value* upd_rest =
          AddValue(g, DataType::kInt32, BHWC(1, 1, 1, 4), next_ref++);
      param_upd = AddConcat(g, {offset, active_end, slot2, upd_rest},
                            Axis::kChannels, BHWC(1, 1, 1, 7));
    } else if (opts.param_upd_rest_mode ==
               SplitSdpaGraphOptions::ParamUpdRestMode::kRewrittenConcat) {
      Value* update_len = make_sub(p_end, p_start);
      Value* p_tail =
          AddSlice(g, built.param_raw, BHWC(0, 0, 0, 4), BHWC(1, 1, 1, 7));
      Value* upd_rest =
          AddConcat(g, {update_len, p_tail}, Axis::kChannels, BHWC(1, 1, 1, 4));
      param_upd = AddConcat(g, {offset, active_end, slot2, upd_rest},
                            Axis::kChannels, BHWC(1, 1, 1, 7));
    } else if (opts.param_upd_rest_mode ==
               SplitSdpaGraphOptions::ParamUpdRestMode::
                   kRewrittenSliceOfConcat) {
      Value* update_len = make_sub(p_end, p_start);
      Value* p_tail =
          AddSlice(g, built.param_raw, BHWC(0, 0, 0, 4), BHWC(1, 1, 1, 7));
      Value* rewritten = AddConcat(g, {param_source, update_len, p_tail},
                                   Axis::kChannels, BHWC(1, 1, 1, 7));
      Value* upd_rest =
          AddSlice(g, rewritten, BHWC(0, 0, 0, 3), BHWC(1, 1, 1, 7));
      param_upd = AddConcat(g, {offset, active_end, slot2, upd_rest},
                            Axis::kChannels, BHWC(1, 1, 1, 7));
    } else if (opts.param_upd_rest_mode ==
               SplitSdpaGraphOptions::ParamUpdRestMode::kFlattened5Input) {
      Value* update_len = make_sub(p_end, p_start);
      Value* p_tail =
          AddSlice(g, built.param_raw, BHWC(0, 0, 0, 4), BHWC(1, 1, 1, 7));
      param_upd = AddConcat(g, {offset, active_end, slot2, update_len, p_tail},
                            Axis::kChannels, BHWC(1, 1, 1, 7));
    } else if (opts.param_upd_rest_mode ==
               SplitSdpaGraphOptions::ParamUpdRestMode::kReversedSub) {
      Value* bad_len = make_sub(p_start, p_end);
      Value* p_tail =
          AddSlice(g, built.param_raw, BHWC(0, 0, 0, 4), BHWC(1, 1, 1, 7));
      Value* upd_rest =
          AddConcat(g, {bad_len, p_tail}, Axis::kChannels, BHWC(1, 1, 1, 4));
      param_upd = AddConcat(g, {offset, active_end, slot2, upd_rest},
                            Axis::kChannels, BHWC(1, 1, 1, 7));
    } else {
      param_upd = AddConcat(g, {offset, active_end, slot2, p_rest},
                            Axis::kChannels, BHWC(1, 1, 1, 7));
    }
  }

  Value* m_past =
      AddSlice(g, built.mask_raw, BHWC(0, 0, 0, 0), BHWC(1, 1, t, w));
  Value* m_new =
      AddSlice(g, built.mask_raw, BHWC(0, 0, 0, w), BHWC(1, 1, t, w + t));
  Value* m_past_rep = m_past;
  Value* m_new_rep = m_new;
  if (opts.g > 1) {
    if (opts.use_wrong_mask_repeat_op) {
      // Replace width concat with a non-concat op (Reshape) to test rejection.
      Node* fake_rep = g.NewNode();
      fake_rep->operation.type = ToString(OperationType::kReshape);
      g.AddConsumer(fake_rep->id, m_past->id);
      m_past_rep = AddValue(g, DataType::kBool, BHWC(1, 1, rows, w));
      g.SetProducer(fake_rep->id, m_past_rep->id);
      m_new_rep = AddConcat(g, std::vector<Value*>(opts.g, m_new), Axis::kWidth,
                            BHWC(1, 1, rows, t));
    } else {
      m_past_rep = AddConcat(g, std::vector<Value*>(opts.g, m_past),
                             Axis::kWidth, BHWC(1, 1, rows, w));
      m_new_rep = AddConcat(g, std::vector<Value*>(opts.g, m_new), Axis::kWidth,
                            BHWC(1, 1, rows, t));
    }
  }
  Value* mask_all = AddConcat(
      g, {m_past_rep, m_new_rep},
      opts.use_wrong_mask_outer_concat_axis ? Axis::kWidth : Axis::kChannels,
      BHWC(1, 1, rows, w + t));

  Node* fill_const_node = g.NewNode();
  fill_const_node->operation.type = ToString(OperationType::kConstant);
  ConstTensorAttributes fill_attr;
  TensorFloat32 fill_tensor;
  fill_tensor.shape = BHWC(1, 1, 1, 1);
  fill_tensor.data = {opts.mask_fill_value};
  fill_attr.tensor = std::move(fill_tensor);
  fill_const_node->operation.attributes = std::move(fill_attr);
  Value* fill_val = AddValue(g, DataType::kFloat32, BHWC(1, 1, 1, 1));
  g.SetProducer(fill_const_node->id, fill_val->id);

  for (int layer = 0; layer < opts.num_layers; ++layer) {
    Value* q = AddValue(g, DataType::kFloat32, BHWC(1, h, rows, d), next_ref++);
    Value* kc = AddValue(g, DataType::kFloat32, BHWC(1, h, w, d), next_ref++);
    Value* vc =
        opts.alias_k_and_v_cache
            ? kc
            : AddValue(g, DataType::kFloat32, BHWC(1, h, d, w), next_ref++);
    Value* kn = AddValue(g, DataType::kFloat32, BHWC(1, h, t, d), next_ref++);
    Value* vn = opts.alias_k_and_v_new
                    ? kn
                    : AddValue(g, DataType::kFloat32,
                               opts.value_new_transposed ? BHWC(1, h, d, t)
                                                         : BHWC(1, h, t, d),
                               next_ref++);
    Value* pre_tr_vn = nullptr;
    if (opts.pre_transpose_v_for_cache_update && opts.with_cache_update &&
        !opts.value_new_transposed) {
      pre_tr_vn = AddSwapLastTwoTranspose(g, vn);
    }

    Node* bmm_past_k = g.NewNode();
    bmm_past_k->operation.type = kRuntimeBatchedMatMulType;
    bmm_past_k->operation.attributes =
        MakeRuntimeBmmAttr(opts, /*is_src=*/false);
    g.AddConsumer(bmm_past_k->id, q->id);
    g.AddConsumer(bmm_past_k->id, kc->id);
    g.AddConsumer(bmm_past_k->id, param_past->id);
    Value* logits_past = AddValue(g, DataType::kFloat32, BHWC(1, h, rows, w));
    g.SetProducer(bmm_past_k->id, logits_past->id);

    Node* bmm_new_k = g.NewNode();
    bmm_new_k->operation.type = ToString(OperationType::kBatchedMatmul);
    BatchedMatMulAttributes nk_attr;
    nk_attr.transpose_left = false;
    nk_attr.transpose_right = true;
    if (opts.set_new_bmm_runtime_check) {
      nk_attr.runtime_check.dst_end_ch_index = 2;
    }
    bmm_new_k->operation.attributes = nk_attr;
    g.AddConsumer(bmm_new_k->id, q->id);
    g.AddConsumer(bmm_new_k->id, kn->id);
    Value* logits_new = AddValue(g, DataType::kFloat32, BHWC(1, h, rows, t));
    g.SetProducer(bmm_new_k->id, logits_new->id);

    Value* logits_all = AddConcat(g, {logits_past, logits_new}, Axis::kChannels,
                                  BHWC(1, h, rows, w + t));
    Value* logits_cur = logits_all;
    if (opts.softcap.has_value()) {
      const float cap = *opts.softcap;
      if (opts.softcap_use_div) {
        logits_cur =
            AddElementwiseScalar(g, OperationType::kDiv, logits_cur, cap);
      } else {
        logits_cur = AddElementwiseScalar(g, OperationType::kMul, logits_cur,
                                          1.0f / cap);
      }
      Node* tanh_node = g.NewNode();
      tanh_node->operation.type = ToString(OperationType::kTanh);
      g.AddConsumer(tanh_node->id, logits_cur->id);
      Value* tanh_out =
          AddValue(g, DataType::kFloat32, BHWC(1, h, rows, w + t));
      g.SetProducer(tanh_node->id, tanh_out->id);
      logits_cur = AddElementwiseScalar(g, OperationType::kMul, tanh_out, cap);
    }

    Node* select_node = g.NewNode();
    select_node->operation.type = ToString(OperationType::kSelectV2);
    g.AddConsumer(select_node->id, mask_all->id);
    g.AddConsumer(select_node->id, logits_cur->id);
    g.AddConsumer(select_node->id, fill_val->id);
    Value* masked = AddValue(g, DataType::kFloat32, BHWC(1, h, rows, w + t));
    g.SetProducer(select_node->id, masked->id);

    Value* softmax_in = masked;
    if (opts.with_float_capping) {
      Value* maxed = AddElementwiseScalar(g, OperationType::kMaximum,
                                          softmax_in, -opts.float_cap_value);
      softmax_in = AddElementwiseScalar(g, OperationType::kMinimum, maxed,
                                        opts.float_cap_value);
    }

    Node* softmax_node = g.NewNode();
    softmax_node->operation.type = ToString(OperationType::kSoftmax);
    SoftmaxAttributes sm_attr;
    sm_attr.axis = Axis::kChannels;
    softmax_node->operation.attributes = sm_attr;
    g.AddConsumer(softmax_node->id, softmax_in->id);
    Value* probs_all = AddValue(g, DataType::kFloat32, BHWC(1, h, rows, w + t));
    g.SetProducer(softmax_node->id, probs_all->id);

    Value* probs_past =
        AddSlice(g, probs_all, BHWC(0, 0, 0, 0), BHWC(1, h, rows, w));
    Value* probs_new =
        AddSlice(g, probs_all, BHWC(0, 0, 0, w), BHWC(1, h, rows, w + t));

    Node* bmm_past_v = g.NewNode();
    bmm_past_v->operation.type = kRuntimeBatchedMatMulType;
    bmm_past_v->operation.attributes =
        MakeRuntimeBmmAttr(opts, /*is_src=*/true);
    g.AddConsumer(bmm_past_v->id, probs_past->id);
    g.AddConsumer(bmm_past_v->id, vc->id);
    g.AddConsumer(bmm_past_v->id, param_past->id);
    Value* out_past = AddValue(g, DataType::kFloat32, BHWC(1, h, rows, d));
    g.SetProducer(bmm_past_v->id, out_past->id);

    Node* bmm_new_v = g.NewNode();
    bmm_new_v->operation.type = ToString(OperationType::kBatchedMatmul);
    BatchedMatMulAttributes nv_attr;
    nv_attr.transpose_left = false;
    nv_attr.transpose_right = opts.value_new_transposed;
    bmm_new_v->operation.attributes = nv_attr;
    g.AddConsumer(bmm_new_v->id, probs_new->id);
    g.AddConsumer(bmm_new_v->id, vn->id);
    Value* out_new = AddValue(g, DataType::kFloat32, BHWC(1, h, rows, d));
    g.SetProducer(bmm_new_v->id, out_new->id);

    Node* add_out = g.NewNode();
    add_out->operation.type = ToString(OperationType::kAdd);
    g.AddConsumer(add_out->id, out_past->id);
    g.AddConsumer(add_out->id, out_new->id);
    Value* attention = AddValue(g, DataType::kFloat32, BHWC(1, h, rows, d));
    g.SetProducer(add_out->id, attention->id);

    built.queries.push_back(q);
    built.k_caches.push_back(kc);
    built.v_caches.push_back(vc);
    built.k_news.push_back(kn);
    built.v_news.push_back(vn);
    built.pre_transposed_v_news.push_back(pre_tr_vn);
    built.attentions.push_back(attention);
    built.out_pasts.push_back(out_past);
    built.probs_alls.push_back(probs_all);
    built.logits_alls.push_back(logits_all);

    if (opts.with_cache_update) {
      Value* cu_v_in = pre_tr_vn;
      if (cu_v_in == nullptr && opts.post_add_transpose_v_for_cache_update &&
          !opts.value_new_transposed) {
        cu_v_in = AddSwapLastTwoTranspose(g, vn);
        built.pre_transposed_v_news.back() = cu_v_in;
      }
      Node* cu = g.NewNode();
      cu->operation.type = kAddValuesToCacheType;
      AddValuesToCacheAttributes cu_attr;
      cu_attr.kv_cache_batch_size =
          opts.kv_cache_batch_size_override.value_or(h);
      cu_attr.cache_size = w;
      cu_attr.head_size = d;
      cu_attr.is_ring_buffer = opts.is_ring_buffer;
      cu_attr.k_cache_ts_idx = 2;
      cu_attr.v_cache_ts_idx = opts.v_cache_ts_idx_override;
      cu_attr.k_update_ts_idx = 2;
      cu_attr.v_update_ts_idx =
          (opts.value_new_transposed || cu_v_in != nullptr) ? 3 : 2;
      cu->operation.attributes = cu_attr;
      g.AddConsumer(cu->id, kn->id);
      g.AddConsumer(cu->id, cu_v_in != nullptr ? cu_v_in->id : vn->id);
      g.AddConsumer(cu->id, param_upd->id);
      Value* kc_out =
          AddValue(g, DataType::kFloat32, BHWC(1, h, w, d), next_ref++);
      Value* vc_out =
          AddValue(g, DataType::kFloat32, BHWC(1, h, d, w), next_ref++);
      g.SetProducer(cu->id, kc_out->id);
      g.SetProducer(cu->id, vc_out->id);
      built.k_cache_outs.push_back(kc_out);
      built.v_cache_outs.push_back(vc_out);
    }
  }
  return built;
}

// ============================================================================
// IrModel builder
// ============================================================================

struct BuiltIrModel {
  IrModel model;
  IrTensorId mask_raw = 0;
  IrTensorId param_raw = 0;
  IrTensorId fill_id = 0;
  IrTensorId param_past = 0;
  std::vector<IrTensorId> queries;
  std::vector<IrTensorId> k_caches;
  std::vector<IrTensorId> v_caches;
  std::vector<IrTensorId> k_news;
  std::vector<IrTensorId> v_news;
  std::vector<IrTensorId> pre_transposed_v_news;
  std::vector<IrTensorId> attentions;
  std::vector<IrTensorId> final_outputs;
  std::vector<IrTensorId> k_cache_outs;
  std::vector<IrTensorId> v_cache_outs;
  std::vector<IrTensorId> out_pasts;
  std::vector<IrTensorId> probs_alls;
  std::vector<IrTensorId> logits_alls;
  std::vector<IrOpId> bmm_new_v_ops;
  std::vector<IrOpId> add_ops;
};

IrTensorId AddIrInputTensor(IrModel& model, DataType dtype, const BHWC& shape,
                            int tflite_id) {
  IrTensor* t = model.add_tensor(dtype, shape);
  t->buffer_source.tensor_id = tflite_id;
  model.add_input(t->id);
  return t->id;
}

IrTensorId AddCopyIr(IrModel& model, IrTensorId src) {
  IrOp* copy = model.add_op();
  copy->name = ToString(OperationType::kCopy);
  model.AddConsumer(src, copy->id);
  const IrTensor* src_t = model.tensor(src);
  IrTensor* dst =
      model.add_tensor(src_t->desc.GetDataType(), src_t->desc.GetBHWCShape());
  model.SetProducer(dst->id, copy->id);
  return dst->id;
}

IrTensorId AddSliceIr(IrModel& model, IrTensorId src, const BHWC& starts,
                      const BHWC& ends) {
  IrOp* slice = model.add_op();
  slice->name = ToString(OperationType::kSlice);
  SliceAttributes attr;
  attr.starts = starts;
  attr.ends = ends;
  attr.strides = BHWC(1, 1, 1, 1);
  slice->attr = attr;
  model.AddConsumer(src, slice->id);
  IrTensor* dst = model.add_tensor(model.tensor(src)->desc.GetDataType(),
                                   BHWC(ends.b - starts.b, ends.h - starts.h,
                                        ends.w - starts.w, ends.c - starts.c));
  model.SetProducer(dst->id, slice->id);
  return dst->id;
}

IrTensorId AddConcatIr(IrModel& model, std::vector<IrTensorId> inputs,
                       Axis axis, const BHWC& out_shape) {
  for (size_t i = 0; i < inputs.size(); ++i) {
    for (size_t j = 0; j < i; ++j) {
      if (inputs[i] == inputs[j]) {
        inputs[i] = AddCopyIr(model, inputs[j]);
        break;
      }
    }
  }
  IrOp* concat = model.add_op();
  concat->name = ToString(OperationType::kConcat);
  ConcatAttributes attr;
  attr.axis = axis;
  concat->attr = attr;
  for (IrTensorId in : inputs) {
    model.AddConsumer(in, concat->id);
  }
  IrTensor* dst =
      model.add_tensor(model.tensor(inputs[0])->desc.GetDataType(), out_shape);
  model.SetProducer(dst->id, concat->id);
  return dst->id;
}

IrTensorId AddElementwiseScalarIr(IrModel& model, OperationType op_type,
                                  IrTensorId src,
                                  const ::ml_drift::ScalarValue& param) {
  IrOp* op = model.add_op();
  op->name = ToString(op_type);
  ElementwiseAttributes attr;
  attr.param = param;
  op->attr = attr;
  model.AddConsumer(src, op->id);
  const IrTensor* src_t = model.tensor(src);
  IrTensor* dst =
      model.add_tensor(src_t->desc.GetDataType(), src_t->desc.GetBHWCShape());
  model.SetProducer(dst->id, op->id);
  return dst->id;
}

IrTensorId AddSwapLastTwoTransposeIr(IrModel& model, IrTensorId src) {
  IrOp* op = model.add_op();
  op->name = ToString(OperationType::kTranspose);
  TransposeAttributes attr;
  attr.perm = BHWC(0, 1, 3, 2);
  op->attr = attr;
  model.AddConsumer(src, op->id);
  const IrTensor* src_t = model.tensor(src);
  const BHWC s = src_t->desc.GetBHWCShape();
  IrTensor* dst =
      model.add_tensor(src_t->desc.GetDataType(), BHWC(s.b, s.h, s.c, s.w));
  model.SetProducer(dst->id, op->id);
  return dst->id;
}

BuiltIrModel BuildSplitSdpaIrModel(const SplitSdpaGraphOptions& opts) {
  BuiltIrModel built;
  IrModel& model = built.model;
  const int rows = opts.g * opts.new_len;
  const int w = opts.cache_size;
  const int t = opts.new_len;
  const int h = opts.heads;
  const int d = opts.head_dim;
  int next_ref = 10;

  built.mask_raw =
      AddIrInputTensor(model, DataType::kBool, BHWC(1, 1, t, w + t), 1);
  IrTensorId param_source = 0;
  if (opts.param_upd_rest_mode ==
      SplitSdpaGraphOptions::ParamUpdRestMode::kSingleChHeadConcatBadCh3) {
    IrTensorId p0 =
        AddIrInputTensor(model, DataType::kInt32, BHWC(1, 1, 1, 1), 2);
    IrTensorId p1 =
        AddIrInputTensor(model, DataType::kInt32, BHWC(1, 1, 1, 1), next_ref++);
    IrTensorId p2 =
        AddIrInputTensor(model, DataType::kInt32, BHWC(1, 1, 1, 1), next_ref++);
    IrTensorId bad_ch3 =
        AddIrInputTensor(model, DataType::kInt32, BHWC(1, 1, 1, 1), next_ref++);
    IrTensorId tail =
        AddIrInputTensor(model, DataType::kInt32, BHWC(1, 1, 1, 3), next_ref++);
    built.param_raw = AddConcatIr(model, {p0, p1, p2, bad_ch3, tail},
                                  Axis::kChannels, BHWC(1, 1, 1, 7));
    param_source = built.param_raw;
  } else if (opts.wrap_param_src_in_2d_table) {
    IrTensorId table =
        AddIrInputTensor(model, DataType::kInt32, BHWC(1, 2, 1, 7), 2);
    built.param_raw =
        AddSliceIr(model, table, BHWC(0, 0, 0, 0), BHWC(1, 1, 1, 7));
    param_source = built.param_raw;
  } else {
    built.param_raw =
        AddIrInputTensor(model, DataType::kInt32, BHWC(1, 1, 1, 7), 2);
    param_source =
        AddSliceIr(model, built.param_raw, BHWC(0, 0, 0, 0), BHWC(1, 1, 1, 3));
  }

  IrTensorId p_start =
      AddSliceIr(model, param_source, BHWC(0, 0, 0, 0), BHWC(1, 1, 1, 1));
  IrTensorId p_rest =
      AddSliceIr(model, built.param_raw, BHWC(0, 0, 0, 3), BHWC(1, 1, 1, 7));
  IrTensorId offset =
      AddElementwiseScalarIr(model, OperationType::kFloorMod, p_start, w);
  IrTensorId active_past =
      AddElementwiseScalarIr(model, OperationType::kMinimum, p_start, w);
  IrTensorId param_past =
      AddConcatIr(model, {offset, active_past, active_past, p_rest},
                  Axis::kChannels, BHWC(1, 1, 1, 7));
  built.param_past = param_past;

  IrTensorId param_upd = 0;
  if (opts.with_cache_update) {
    IrTensorId p_end =
        AddSliceIr(model, param_source, BHWC(0, 0, 0, 1), BHWC(1, 1, 1, 2));
    IrTensorId p_aligned =
        AddSliceIr(model, param_source, BHWC(0, 0, 0, 2), BHWC(1, 1, 1, 3));
    IrTensorId active_end =
        AddElementwiseScalarIr(model, OperationType::kMinimum, p_end, w);
    IrTensorId slot2 = opts.use_bad_param_upd_slot2_shape
                           ? AddIrInputTensor(model, DataType::kInt32,
                                              BHWC(1, 1, 1, 2), next_ref++)
                           : AddElementwiseScalarIr(
                                 model, OperationType::kMinimum, p_aligned, w);
    auto make_sub_ir = [&](IrTensorId lhs, IrTensorId rhs) {
      IrOp* sub = model.add_op();
      sub->name = ToString(OperationType::kSub);
      model.AddConsumer(lhs, sub->id);
      model.AddConsumer(rhs, sub->id);
      IrTensor* out = model.add_tensor(DataType::kInt32, BHWC(1, 1, 1, 1));
      model.SetProducer(out->id, sub->id);
      return out->id;
    };
    if (opts.use_unrelated_param_upd_rest) {
      IrTensorId upd_rest = AddIrInputTensor(model, DataType::kInt32,
                                             BHWC(1, 1, 1, 4), next_ref++);
      param_upd = AddConcatIr(model, {offset, active_end, slot2, upd_rest},
                              Axis::kChannels, BHWC(1, 1, 1, 7));
    } else if (opts.param_upd_rest_mode ==
               SplitSdpaGraphOptions::ParamUpdRestMode::kRewrittenConcat) {
      IrTensorId update_len = make_sub_ir(p_end, p_start);
      IrTensorId p_tail = AddSliceIr(model, built.param_raw, BHWC(0, 0, 0, 4),
                                     BHWC(1, 1, 1, 7));
      IrTensorId upd_rest = AddConcatIr(model, {update_len, p_tail},
                                        Axis::kChannels, BHWC(1, 1, 1, 4));
      param_upd = AddConcatIr(model, {offset, active_end, slot2, upd_rest},
                              Axis::kChannels, BHWC(1, 1, 1, 7));
    } else if (opts.param_upd_rest_mode ==
               SplitSdpaGraphOptions::ParamUpdRestMode::
                   kRewrittenSliceOfConcat) {
      IrTensorId update_len = make_sub_ir(p_end, p_start);
      IrTensorId p_tail = AddSliceIr(model, built.param_raw, BHWC(0, 0, 0, 4),
                                     BHWC(1, 1, 1, 7));
      IrTensorId rewritten =
          AddConcatIr(model, {param_source, update_len, p_tail},
                      Axis::kChannels, BHWC(1, 1, 1, 7));
      IrTensorId upd_rest =
          AddSliceIr(model, rewritten, BHWC(0, 0, 0, 3), BHWC(1, 1, 1, 7));
      param_upd = AddConcatIr(model, {offset, active_end, slot2, upd_rest},
                              Axis::kChannels, BHWC(1, 1, 1, 7));
    } else if (opts.param_upd_rest_mode ==
               SplitSdpaGraphOptions::ParamUpdRestMode::kFlattened5Input) {
      IrTensorId update_len = make_sub_ir(p_end, p_start);
      IrTensorId p_tail = AddSliceIr(model, built.param_raw, BHWC(0, 0, 0, 4),
                                     BHWC(1, 1, 1, 7));
      param_upd =
          AddConcatIr(model, {offset, active_end, slot2, update_len, p_tail},
                      Axis::kChannels, BHWC(1, 1, 1, 7));
    } else if (opts.param_upd_rest_mode ==
               SplitSdpaGraphOptions::ParamUpdRestMode::kReversedSub) {
      IrTensorId bad_len = make_sub_ir(p_start, p_end);
      IrTensorId p_tail = AddSliceIr(model, built.param_raw, BHWC(0, 0, 0, 4),
                                     BHWC(1, 1, 1, 7));
      IrTensorId upd_rest = AddConcatIr(model, {bad_len, p_tail},
                                        Axis::kChannels, BHWC(1, 1, 1, 4));
      param_upd = AddConcatIr(model, {offset, active_end, slot2, upd_rest},
                              Axis::kChannels, BHWC(1, 1, 1, 7));
    } else {
      param_upd = AddConcatIr(model, {offset, active_end, slot2, p_rest},
                              Axis::kChannels, BHWC(1, 1, 1, 7));
    }
  }

  IrTensorId m_past =
      AddSliceIr(model, built.mask_raw, BHWC(0, 0, 0, 0), BHWC(1, 1, t, w));
  IrTensorId m_new =
      AddSliceIr(model, built.mask_raw, BHWC(0, 0, 0, w), BHWC(1, 1, t, w + t));
  IrTensorId m_past_rep = m_past;
  IrTensorId m_new_rep = m_new;
  if (opts.g > 1) {
    if (opts.use_wrong_mask_repeat_op) {
      IrOp* fake_rep = model.add_op();
      fake_rep->name = ToString(OperationType::kReshape);
      model.AddConsumer(m_past, fake_rep->id);
      m_past_rep = model.add_tensor(DataType::kBool, BHWC(1, 1, rows, w))->id;
      model.SetProducer(m_past_rep, fake_rep->id);
      m_new_rep = AddConcatIr(model, std::vector<IrTensorId>(opts.g, m_new),
                              Axis::kWidth, BHWC(1, 1, rows, t));
    } else {
      m_past_rep = AddConcatIr(model, std::vector<IrTensorId>(opts.g, m_past),
                               Axis::kWidth, BHWC(1, 1, rows, w));
      m_new_rep = AddConcatIr(model, std::vector<IrTensorId>(opts.g, m_new),
                              Axis::kWidth, BHWC(1, 1, rows, t));
    }
  }
  IrTensorId mask_all = AddConcatIr(
      model, {m_past_rep, m_new_rep},
      opts.use_wrong_mask_outer_concat_axis ? Axis::kWidth : Axis::kChannels,
      BHWC(1, 1, rows, w + t));

  IrOp* fill_op = model.add_op();
  fill_op->name = ToString(OperationType::kConstant);
  ConstTensorAttributes fill_attr;
  TensorFloat32 fill_tensor;
  fill_tensor.shape = BHWC(1, 1, 1, 1);
  fill_tensor.data = {opts.mask_fill_value};
  fill_attr.tensor = std::move(fill_tensor);
  fill_op->attr = std::move(fill_attr);
  IrTensorId fill_id =
      model.add_tensor(DataType::kFloat32, BHWC(1, 1, 1, 1))->id;
  model.SetProducer(fill_id, fill_op->id);
  built.fill_id = fill_id;

  for (int layer = 0; layer < opts.num_layers; ++layer) {
    IrTensorId q = AddIrInputTensor(model, DataType::kFloat32,
                                    BHWC(1, h, rows, d), next_ref++);
    IrTensorId kc = AddIrInputTensor(model, DataType::kFloat32,
                                     BHWC(1, h, w, d), next_ref++);
    IrTensorId vc = opts.alias_k_and_v_cache
                        ? kc
                        : AddIrInputTensor(model, DataType::kFloat32,
                                           BHWC(1, h, d, w), next_ref++);
    IrTensorId kn = AddIrInputTensor(model, DataType::kFloat32,
                                     BHWC(1, h, t, d), next_ref++);
    IrTensorId vn =
        opts.alias_k_and_v_new
            ? kn
            : AddIrInputTensor(model, DataType::kFloat32,
                               opts.value_new_transposed ? BHWC(1, h, d, t)
                                                         : BHWC(1, h, t, d),
                               next_ref++);
    IrTensorId pre_tr_vn = 0;
    bool has_pre_tr_vn = false;
    if (opts.pre_transpose_v_for_cache_update && opts.with_cache_update &&
        !opts.value_new_transposed) {
      pre_tr_vn = AddSwapLastTwoTransposeIr(model, vn);
      has_pre_tr_vn = true;
    }

    IrOp* bmm_past_k = model.add_op();
    bmm_past_k->name = kRuntimeBatchedMatMulType;
    bmm_past_k->attr = MakeRuntimeBmmAttr(opts, /*is_src=*/false);
    model.AddConsumer(q, bmm_past_k->id);
    model.AddConsumer(kc, bmm_past_k->id);
    model.AddConsumer(param_past, bmm_past_k->id);
    IrTensorId logits_past =
        model.add_tensor(DataType::kFloat32, BHWC(1, h, rows, w))->id;
    model.SetProducer(logits_past, bmm_past_k->id);

    IrOp* bmm_new_k = model.add_op();
    bmm_new_k->name = ToString(OperationType::kBatchedMatmul);
    BatchedMatMulAttributes nk_attr;
    nk_attr.transpose_right = true;
    if (opts.set_new_bmm_runtime_check) {
      nk_attr.runtime_check.dst_end_ch_index = 2;
    }
    bmm_new_k->attr = nk_attr;
    model.AddConsumer(q, bmm_new_k->id);
    model.AddConsumer(kn, bmm_new_k->id);
    IrTensorId logits_new =
        model.add_tensor(DataType::kFloat32, BHWC(1, h, rows, t))->id;
    model.SetProducer(logits_new, bmm_new_k->id);

    IrTensorId logits_all =
        AddConcatIr(model, {logits_past, logits_new}, Axis::kChannels,
                    BHWC(1, h, rows, w + t));
    IrTensorId logits_cur = logits_all;
    if (opts.softcap.has_value()) {
      const float cap = *opts.softcap;
      if (opts.softcap_use_div) {
        logits_cur =
            AddElementwiseScalarIr(model, OperationType::kDiv, logits_cur, cap);
      } else {
        logits_cur = AddElementwiseScalarIr(model, OperationType::kMul,
                                            logits_cur, 1.0f / cap);
      }
      IrOp* tanh_op = model.add_op();
      tanh_op->name = ToString(OperationType::kTanh);
      model.AddConsumer(logits_cur, tanh_op->id);
      IrTensorId tanh_out =
          model.add_tensor(DataType::kFloat32, BHWC(1, h, rows, w + t))->id;
      model.SetProducer(tanh_out, tanh_op->id);
      logits_cur =
          AddElementwiseScalarIr(model, OperationType::kMul, tanh_out, cap);
    }

    IrOp* select_op = model.add_op();
    select_op->name = ToString(OperationType::kSelectV2);
    model.AddConsumer(mask_all, select_op->id);
    model.AddConsumer(logits_cur, select_op->id);
    model.AddConsumer(fill_id, select_op->id);
    IrTensorId masked =
        model.add_tensor(DataType::kFloat32, BHWC(1, h, rows, w + t))->id;
    model.SetProducer(masked, select_op->id);

    IrTensorId softmax_in = masked;
    if (opts.with_float_capping) {
      IrTensorId maxed = AddElementwiseScalarIr(
          model, OperationType::kMaximum, softmax_in, -opts.float_cap_value);
      softmax_in = AddElementwiseScalarIr(model, OperationType::kMinimum, maxed,
                                          opts.float_cap_value);
    }

    IrOp* softmax_op = model.add_op();
    softmax_op->name = ToString(OperationType::kSoftmax);
    SoftmaxAttributes sm_attr;
    sm_attr.axis = Axis::kChannels;
    softmax_op->attr = sm_attr;
    model.AddConsumer(softmax_in, softmax_op->id);
    IrTensorId probs_all =
        model.add_tensor(DataType::kFloat32, BHWC(1, h, rows, w + t))->id;
    model.SetProducer(probs_all, softmax_op->id);

    IrTensorId probs_past =
        AddSliceIr(model, probs_all, BHWC(0, 0, 0, 0), BHWC(1, h, rows, w));
    IrTensorId probs_new =
        AddSliceIr(model, probs_all, BHWC(0, 0, 0, w), BHWC(1, h, rows, w + t));

    IrOp* bmm_past_v = model.add_op();
    bmm_past_v->name = kRuntimeBatchedMatMulType;
    bmm_past_v->attr = MakeRuntimeBmmAttr(opts, /*is_src=*/true);
    model.AddConsumer(probs_past, bmm_past_v->id);
    model.AddConsumer(vc, bmm_past_v->id);
    model.AddConsumer(param_past, bmm_past_v->id);
    IrTensorId out_past =
        model.add_tensor(DataType::kFloat32, BHWC(1, h, rows, d))->id;
    model.SetProducer(out_past, bmm_past_v->id);

    IrOp* bmm_new_v = model.add_op();
    bmm_new_v->name = ToString(OperationType::kBatchedMatmul);
    BatchedMatMulAttributes nv_attr;
    nv_attr.transpose_right = opts.value_new_transposed;
    bmm_new_v->attr = nv_attr;
    model.AddConsumer(probs_new, bmm_new_v->id);
    model.AddConsumer(vn, bmm_new_v->id);
    IrTensorId out_new =
        model.add_tensor(DataType::kFloat32, BHWC(1, h, rows, d))->id;
    model.SetProducer(out_new, bmm_new_v->id);

    if (opts.place_v_new_prod_between_bmm_and_add) {
      IrOp* late_v_prod = model.add_op();
      late_v_prod->name = ToString(OperationType::kCopy);
      model.SetProducer(vn, late_v_prod->id);
    }

    IrOp* add_out = model.add_op();
    add_out->name = ToString(OperationType::kAdd);
    model.AddConsumer(out_past, add_out->id);
    model.AddConsumer(out_new, add_out->id);
    IrTensorId attention =
        model.add_tensor(DataType::kFloat32, BHWC(1, h, rows, d))->id;
    model.SetProducer(attention, add_out->id);

    IrTensorId final_out =
        opts.add_downstream_mul
            ? AddElementwiseScalarIr(model, OperationType::kMul, attention,
                                     2.0f)
            : attention;
    model.add_output(final_out);

    built.queries.push_back(q);
    built.k_caches.push_back(kc);
    built.v_caches.push_back(vc);
    built.k_news.push_back(kn);
    built.v_news.push_back(vn);
    built.pre_transposed_v_news.push_back(pre_tr_vn);
    built.attentions.push_back(attention);
    built.final_outputs.push_back(final_out);
    built.out_pasts.push_back(out_past);
    built.probs_alls.push_back(probs_all);
    built.logits_alls.push_back(logits_all);
    built.bmm_new_v_ops.push_back(bmm_new_v->id);
    built.add_ops.push_back(add_out->id);

    if (opts.with_cache_update) {
      IrTensorId cu_v_in = pre_tr_vn;
      bool has_cu_tr_vn = has_pre_tr_vn;
      if (!has_cu_tr_vn && opts.post_add_transpose_v_for_cache_update &&
          !opts.value_new_transposed) {
        cu_v_in = AddSwapLastTwoTransposeIr(model, vn);
        has_cu_tr_vn = true;
        built.pre_transposed_v_news.back() = cu_v_in;
      }
      IrOp* cu_op = model.add_op();
      cu_op->name = kAddValuesToCacheType;
      AddValuesToCacheAttributes cu_attr;
      cu_attr.kv_cache_batch_size =
          opts.kv_cache_batch_size_override.value_or(h);
      cu_attr.cache_size = w;
      cu_attr.head_size = d;
      cu_attr.is_ring_buffer = opts.is_ring_buffer;
      cu_attr.k_cache_ts_idx = 2;
      cu_attr.v_cache_ts_idx = opts.v_cache_ts_idx_override;
      cu_attr.k_update_ts_idx = 2;
      cu_attr.v_update_ts_idx =
          (opts.value_new_transposed || has_cu_tr_vn) ? 3 : 2;
      cu_op->attr = cu_attr;
      model.AddConsumer(kn, cu_op->id);
      model.AddConsumer(has_cu_tr_vn ? cu_v_in : vn, cu_op->id);
      model.AddConsumer(param_upd, cu_op->id);
      IrTensor* kc_out = model.add_tensor(DataType::kFloat32, BHWC(1, h, w, d));
      kc_out->buffer_source.tensor_id = next_ref++;
      IrTensor* vc_out = model.add_tensor(DataType::kFloat32, BHWC(1, h, d, w));
      vc_out->buffer_source.tensor_id = next_ref++;
      model.SetProducer(kc_out->id, cu_op->id);
      model.SetProducer(vc_out->id, cu_op->id);
      model.add_output(kc_out->id);
      model.add_output(vc_out->id);
      built.k_cache_outs.push_back(kc_out->id);
      built.v_cache_outs.push_back(vc_out->id);
    }
  }
  return built;
}

size_t CountLiveIrOps(const IrModel& model) {
  size_t count = 0;
  for (const auto& op : model.ops()) {
    if (op != nullptr) {
      ++count;
    }
  }
  return count;
}

int CountOrphanedIrTensors(const IrModel& model) {
  int orphans = 0;
  for (const auto& t : model.tensors()) {
    if (t != nullptr && !t->producer.has_value() && t->consumers.empty() &&
        !model.IsGraphInput(t->id) && !model.IsGraphOutput(t->id)) {
      ++orphans;
    }
  }
  return orphans;
}

// ============================================================================
// GraphFloat32 tests
// ============================================================================

TEST(FuseSplitSdpaCacheUpdateTest,
     FusesMultiLayerGqaBoolMaskWithFloatCappingAndCacheUpdate) {
  SplitSdpaGraphOptions opts;
  opts.num_layers = 2;
  opts.with_float_capping = true;
  opts.with_cache_update = true;
  opts.value_new_transposed = false;
  BuiltGraph built = BuildSplitSdpaGraph(opts);

  ASSERT_OK(FuseSplitSdpaCacheUpdate(&built.graph));

  int fused_count = 0;
  int transpose_count = 0;
  for (const Node* node : built.graph.nodes()) {
    if (node->operation.type == kFusedSdpaCacheUpdateType) {
      const int layer = fused_count++;
      const auto* attr = std::any_cast<FusedSdpaCacheUpdateAttributes>(
          &node->operation.attributes);
      ASSERT_NE(attr, nullptr);
      EXPECT_TRUE(attr->update_cache);
      EXPECT_FALSE(attr->softcap.has_value());

      std::vector<Value*> ins = built.graph.FindInputs(node->id);
      std::vector<Value*> outs = built.graph.FindOutputs(node->id);
      ASSERT_EQ(ins.size(), 7u);
      ASSERT_EQ(outs.size(), 3u);
      EXPECT_EQ(ins[0], built.queries[layer]);
      EXPECT_EQ(ins[1], built.k_caches[layer]);
      EXPECT_EQ(ins[2], built.v_caches[layer]);
      EXPECT_EQ(ins[3], built.k_news[layer]);
      EXPECT_EQ(ins[4]->tensor.shape,
                BHWC(1, opts.heads, opts.head_dim, opts.new_len));
      const Node* tr_prod = built.graph.FindProducer(ins[4]->id);
      ASSERT_NE(tr_prod, nullptr);
      EXPECT_EQ(tr_prod->operation.type, ToString(OperationType::kTranspose));
      std::vector<Value*> tr_ins = built.graph.FindInputs(tr_prod->id);
      ASSERT_EQ(tr_ins.size(), 1u);
      EXPECT_EQ(tr_ins[0], built.v_news[layer]);
      EXPECT_EQ(ins[5], built.mask_raw);
      EXPECT_EQ(ins[6], built.param_raw);
      EXPECT_EQ(outs[0], built.attentions[layer]);
      EXPECT_EQ(outs[1], built.k_cache_outs[layer]);
      EXPECT_EQ(outs[2], built.v_cache_outs[layer]);
    } else if (node->operation.type == ToString(OperationType::kTranspose)) {
      ++transpose_count;
      const auto* t_attr =
          std::any_cast<TransposeAttributes>(&node->operation.attributes);
      ASSERT_NE(t_attr, nullptr);
      EXPECT_EQ(t_attr->perm, BHWC(0, 1, 3, 2));
    } else {
      ADD_FAILURE() << "Unexpected leftover op: " << node->operation.type;
    }
  }
  EXPECT_EQ(fused_count, 2);
  EXPECT_EQ(transpose_count, 2);

  // Idempotency: a second pass must be a no-op.
  const size_t fused_nodes_count = built.graph.nodes().size();
  ASSERT_OK(FuseSplitSdpaCacheUpdate(&built.graph));
  EXPECT_EQ(built.graph.nodes().size(), fused_nodes_count);

  // Lower through LiteRtOpSelector to verify end-to-end GPU model build.
  GpuInfo gpu_info = GetTestGpuInfo(GpuApi::kMetal);
  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF16;
  create_info.storage_type = TensorStorageType::kTexture2D;
  auto set_buffer = [&](const Value* v) {
    TensorDescriptor desc(v->tensor.type, TensorStorageType::kBuffer,
                          ::ml_drift::Layout::kHWC);
    desc.SetBHWCShape(v->tensor.shape);
    create_info.predefined[v->id] = desc;
  };
  for (int i = 0; i < opts.num_layers; ++i) {
    set_buffer(built.k_caches[i]);
    set_buffer(built.v_caches[i]);
    set_buffer(built.k_cache_outs[i]);
    set_buffer(built.v_cache_outs[i]);
  }
  LiteRtOpSelector selector(&create_info, &gpu_info);
  GpuModel gpu_model;
  ASSERT_OK(GraphToGpuModel(built.graph, create_info, gpu_info, &gpu_model,
                            &selector));

  int masked_softmax_ops = 0;
  int ring_write_ops = 0;
  for (const auto& gpu_node : gpu_model.nodes) {
    if (gpu_node.name == "fused_sdpa_masked_softmax") {
      ++masked_softmax_ops;
    } else if (gpu_node.name == "fused_sdpa_ring_cache_write") {
      ++ring_write_ops;
    }
  }
  EXPECT_EQ(masked_softmax_ops, 2);
  EXPECT_EQ(ring_write_ops, 2);
}

TEST(FuseSplitSdpaCacheUpdateTest,
     FusesTransposedValueNewWithSoftcapMulAndDivAndNoCacheUpdate) {
  for (bool use_div : {false, true}) {
    SplitSdpaGraphOptions opts;
    opts.g = 1;
    opts.with_cache_update = false;
    opts.value_new_transposed = true;
    opts.softcap = 50.0f;
    opts.softcap_use_div = use_div;
    BuiltGraph built = BuildSplitSdpaGraph(opts);

    ASSERT_OK(FuseSplitSdpaCacheUpdate(&built.graph));

    ASSERT_EQ(built.graph.nodes().size(), 1u);
    const Node* fused = built.graph.nodes()[0];
    EXPECT_EQ(fused->operation.type, kFusedSdpaCacheUpdateType);
    const auto* attr = std::any_cast<FusedSdpaCacheUpdateAttributes>(
        &fused->operation.attributes);
    ASSERT_NE(attr, nullptr);
    EXPECT_FALSE(attr->update_cache);
    ASSERT_TRUE(attr->softcap.has_value());
    EXPECT_FLOAT_EQ(*attr->softcap, 50.0f);

    std::vector<Value*> ins = built.graph.FindInputs(fused->id);
    std::vector<Value*> outs = built.graph.FindOutputs(fused->id);
    ASSERT_EQ(ins.size(), 7u);
    ASSERT_EQ(outs.size(), 1u);
    EXPECT_EQ(ins[0], built.queries[0]);
    EXPECT_EQ(ins[1], built.k_caches[0]);
    EXPECT_EQ(ins[2], built.v_caches[0]);
    EXPECT_EQ(ins[3], built.k_news[0]);
    EXPECT_EQ(ins[4], built.v_news[0]);
    EXPECT_EQ(ins[5], built.mask_raw);
    EXPECT_EQ(ins[6], built.param_raw);
    EXPECT_EQ(outs[0], built.attentions[0]);
  }
}

TEST(FuseSplitSdpaCacheUpdateTest,
     ReusesExistingCacheUpdateTransposeWithoutDuplication) {
  SplitSdpaGraphOptions opts;
  opts.with_cache_update = true;
  opts.value_new_transposed = false;
  opts.pre_transpose_v_for_cache_update = true;
  BuiltGraph built = BuildSplitSdpaGraph(opts);

  ASSERT_OK(FuseSplitSdpaCacheUpdate(&built.graph));

  // Only the pre-existing `Transpose(v_new)` + `fused_sdpa_cache_update`
  // remain; no second Transpose is emitted.
  ASSERT_EQ(built.graph.nodes().size(), 2u);
  EXPECT_EQ(built.graph.nodes()[0]->operation.type,
            ToString(OperationType::kTranspose));
  EXPECT_EQ(built.graph.nodes()[1]->operation.type, kFusedSdpaCacheUpdateType);
  std::vector<Value*> ins = built.graph.FindInputs(built.graph.nodes()[1]->id);
  ASSERT_EQ(ins.size(), 7u);
  EXPECT_EQ(ins[4], built.pre_transposed_v_news[0]);
}

TEST(FuseSplitSdpaCacheUpdateTest,
     FallsBackToFreshTransposeWhenCacheUpdateTransposeIsAfterAdd) {
  SplitSdpaGraphOptions opts;
  opts.with_cache_update = true;
  opts.value_new_transposed = false;
  opts.post_add_transpose_v_for_cache_update = true;

  // GraphFloat32 path: post-add transpose is not reused (a fresh Transpose is
  // inserted before the fused op) and is pruned cleanly.
  {
    BuiltGraph built = BuildSplitSdpaGraph(opts);
    const ::ml_drift::ValueId post_tr_id = built.pre_transposed_v_news[0]->id;
    ASSERT_OK(FuseSplitSdpaCacheUpdate(&built.graph));

    ASSERT_EQ(built.graph.nodes().size(), 2u);
    const Node* tr_node = nullptr;
    const Node* fused_node = nullptr;
    for (const Node* n : built.graph.nodes()) {
      if (n->operation.type == ToString(OperationType::kTranspose)) {
        tr_node = n;
      } else if (n->operation.type == kFusedSdpaCacheUpdateType) {
        fused_node = n;
      }
    }
    ASSERT_NE(tr_node, nullptr);
    ASSERT_NE(fused_node, nullptr);
    std::vector<Value*> tr_ins = built.graph.FindInputs(tr_node->id);
    std::vector<Value*> tr_outs = built.graph.FindOutputs(tr_node->id);
    ASSERT_EQ(tr_ins.size(), 1u);
    ASSERT_EQ(tr_outs.size(), 1u);
    EXPECT_EQ(tr_ins[0], built.v_news[0]);
    EXPECT_NE(tr_outs[0]->id, post_tr_id);
    EXPECT_EQ(built.graph.GetValue(post_tr_id), nullptr);

    std::vector<Value*> fused_ins = built.graph.FindInputs(fused_node->id);
    std::vector<Value*> fused_outs = built.graph.FindOutputs(fused_node->id);
    ASSERT_EQ(fused_ins.size(), 7u);
    ASSERT_EQ(fused_outs.size(), 3u);
    EXPECT_EQ(fused_ins[4], tr_outs[0]);
  }

  // IrModel path: post-add transpose cannot be reused because its producer ID
  // is after `add_node`, so `bmm_new_v` is reused as a fresh Transpose before
  // `add_node` and the post-add transpose is pruned cleanly without leaking
  // into `model.outputs()`.
  {
    BuiltIrModel built = BuildSplitSdpaIrModel(opts);
    const IrTensorId post_tr_tid = built.pre_transposed_v_news[0];
    ASSERT_OK(ir::FuseSplitSdpaCacheUpdate(&built.model));

    ASSERT_EQ(CountLiveIrOps(built.model), 2u);
    EXPECT_EQ(CountOrphanedIrTensors(built.model), 0);
    EXPECT_EQ(built.model.outputs().size(), 3u);
    EXPECT_EQ(built.model.tensor(post_tr_tid), nullptr);

    const IrOp* fused = built.model.op(built.add_ops[0]);
    ASSERT_NE(fused, nullptr);
    EXPECT_EQ(fused->name, kFusedSdpaCacheUpdateType);
    ASSERT_EQ(fused->inputs.size(), 7u);
    ASSERT_EQ(fused->outputs.size(), 3u);
    EXPECT_NE(fused->inputs[4], post_tr_tid);

    const IrTensor* fresh_tr_out = built.model.tensor(fused->inputs[4]);
    ASSERT_NE(fresh_tr_out, nullptr);
    ASSERT_TRUE(fresh_tr_out->producer.has_value());
    EXPECT_LT(*fresh_tr_out->producer, built.add_ops[0]);
    const IrOp* fresh_tr = built.model.op(*fresh_tr_out->producer);
    ASSERT_NE(fresh_tr, nullptr);
    EXPECT_EQ(fresh_tr->name, ToString(OperationType::kTranspose));
    ASSERT_EQ(fresh_tr->inputs.size(), 1u);
    EXPECT_EQ(fresh_tr->inputs[0], built.v_news[0]);
  }
}

TEST(FuseSplitSdpaCacheUpdateTest, FusesWhenParamSrcSlicedFromNon1DOuterTable) {
  SplitSdpaGraphOptions opts;
  opts.wrap_param_src_in_2d_table = true;
  BuiltGraph built = BuildSplitSdpaGraph(opts);

  ASSERT_OK(FuseSplitSdpaCacheUpdate(&built.graph));

  int fused_count = 0;
  for (const Node* node : built.graph.nodes()) {
    if (node->operation.type == kFusedSdpaCacheUpdateType) {
      ++fused_count;
      std::vector<Value*> ins = built.graph.FindInputs(node->id);
      ASSERT_EQ(ins.size(), 7u);
      EXPECT_EQ(ins[6], built.param_raw);
    }
  }
  EXPECT_EQ(fused_count, 1);
}

TEST(FuseSplitSdpaCacheUpdateTest,
     PartialMultiLayerFusionPreservesSharedHelpersForUnfusedLayer) {
  SplitSdpaGraphOptions opts;
  opts.num_layers = 2;
  BuiltGraph built = BuildSplitSdpaGraph(opts);

  // Block layer 1 from fusing by adding an extra consumer on `v_caches[1]`.
  Node* extra_reader = built.graph.NewNode();
  extra_reader->operation.type = ToString(OperationType::kCopy);
  built.graph.AddConsumer(extra_reader->id, built.v_caches[1]->id);
  Value* extra_out = AddValue(built.graph, DataType::kFloat32,
                              built.v_caches[1]->tensor.shape);
  built.graph.SetProducer(extra_reader->id, extra_out->id);

  ASSERT_OK(FuseSplitSdpaCacheUpdate(&built.graph));

  int fused_count = 0;
  int runtime_bmm_count = 0;
  for (const Node* node : built.graph.nodes()) {
    if (node->operation.type == kFusedSdpaCacheUpdateType) {
      ++fused_count;
      std::vector<Value*> outs = built.graph.FindOutputs(node->id);
      ASSERT_EQ(outs.size(), 3u);
      EXPECT_EQ(outs[0], built.attentions[0]);
    } else if (node->operation.type == kRuntimeBatchedMatMulType) {
      ++runtime_bmm_count;
    }
  }
  EXPECT_EQ(fused_count, 1);
  // Layer 1's two runtime BMMs and shared mask/param/fill helpers stay alive.
  EXPECT_EQ(runtime_bmm_count, 2);
}

TEST(FuseSplitSdpaCacheUpdateTest, RejectsInvalidAttributesAndSubgraphs) {
  auto expect_skipped = [](const SplitSdpaGraphOptions& opts) {
    BuiltGraph built = BuildSplitSdpaGraph(opts);
    const size_t initial_node_count = built.graph.nodes().size();
    ASSERT_OK(FuseSplitSdpaCacheUpdate(&built.graph));
    EXPECT_EQ(built.graph.nodes().size(), initial_node_count);
    for (const Node* node : built.graph.nodes()) {
      EXPECT_NE(node->operation.type, kFusedSdpaCacheUpdateType);
    }
  };

  {
    SplitSdpaGraphOptions opts;
    opts.is_ring_buffer = false;
    expect_skipped(opts);
  }
  {
    SplitSdpaGraphOptions opts;
    opts.mask_fill_value = -1e9f;
    expect_skipped(opts);
  }
  {
    SplitSdpaGraphOptions opts;
    opts.heads = 8;
    opts.kv_cache_batch_size_override = 1;
    expect_skipped(opts);
  }
  {
    // Both src and dst end_ch_index set on V-cache runtime BMM.
    SplitSdpaGraphOptions opts;
    opts.v_bmm_also_set_dst_end_ch_index = true;
    expect_skipped(opts);
  }
  {
    // Wrong param index (not 2) on K-cache runtime BMM.
    SplitSdpaGraphOptions opts;
    opts.k_bmm_dst_end_ch_index = 0;
    expect_skipped(opts);
  }
  {
    // Quantized uint8 external weights in runtime BMM.
    SplitSdpaGraphOptions opts;
    opts.kv_weights_dtype = DataType::kUint8;
    expect_skipped(opts);
  }
  {
    // Wrong weights layout on K-cache runtime BMM.
    SplitSdpaGraphOptions opts;
    opts.k_weights_layout_override = WeightsLayout::kOSpatialIOGroupI4O4;
    expect_skipped(opts);
  }
  {
    // Wrong weights_shape on K-cache runtime BMM.
    SplitSdpaGraphOptions opts;
    opts.k_weights_shape_override = OHWI(8, 2, 1, 16);
    expect_skipped(opts);
  }
  {
    // Non-empty runtime_check on bmm_new_k.
    SplitSdpaGraphOptions opts;
    opts.set_new_bmm_runtime_check = true;
    expect_skipped(opts);
  }
  {
    // Wrong repeat op / outer concat axis in mask subgraph.
    SplitSdpaGraphOptions opts;
    opts.use_wrong_mask_repeat_op = true;
    expect_skipped(opts);
  }
  {
    SplitSdpaGraphOptions opts;
    opts.use_wrong_mask_outer_concat_axis = true;
    expect_skipped(opts);
  }
  {
    // Unrelated param_upd[3:7] or wrong slot2 channel count.
    SplitSdpaGraphOptions opts;
    opts.use_unrelated_param_upd_rest = true;
    expect_skipped(opts);
  }
  {
    SplitSdpaGraphOptions opts;
    opts.use_bad_param_upd_slot2_shape = true;
    expect_skipped(opts);
  }
  {
    // Aliased inputs (`key_cache == value_cache` when W == D, and
    // `key_new == value_new` when T == D & !value_new_needs_transpose).
    SplitSdpaGraphOptions opts;
    opts.cache_size = 8;
    opts.head_dim = 8;
    opts.with_cache_update = false;
    opts.alias_k_and_v_cache = true;
    expect_skipped(opts);
  }
  {
    SplitSdpaGraphOptions opts;
    opts.new_len = 8;
    opts.head_dim = 8;
    opts.with_cache_update = false;
    opts.value_new_transposed = true;
    opts.alias_k_and_v_new = true;
    expect_skipped(opts);
  }
  {
    // Single-token decode (`new_len == 1`) and unaligned dims must be skipped.
    SplitSdpaGraphOptions opts;
    opts.new_len = 1;
    expect_skipped(opts);
  }
  {
    SplitSdpaGraphOptions opts;
    opts.head_dim = 6;
    expect_skipped(opts);
  }
  {
    SplitSdpaGraphOptions opts;
    opts.cache_size = 10;
    expect_skipped(opts);
  }
  {
    // Non-FP16-range float-capping bounds (e.g., +/-10) must not be dropped.
    SplitSdpaGraphOptions opts;
    opts.with_float_capping = true;
    opts.float_cap_value = 10.0f;
    expect_skipped(opts);
  }
  {
    // Non-transposed V-cache axis (`v_cache_ts_idx != 3`) must be skipped.
    SplitSdpaGraphOptions opts;
    opts.v_cache_ts_idx_override = 2;
    expect_skipped(opts);
  }
  {
    // Quantized `quant_params` on a matched GraphFloat32 tensor must be
    // rejected.
    SplitSdpaGraphOptions opts;
    BuiltGraph built = BuildSplitSdpaGraph(opts);
    built.v_caches[0]->quant_params = ::ml_drift::QuantizationParams{
        .min = -1.0f, .max = 1.0f, .scale = 0.01f};
    const size_t initial_node_count = built.graph.nodes().size();
    ASSERT_OK(FuseSplitSdpaCacheUpdate(&built.graph));
    EXPECT_EQ(built.graph.nodes().size(), initial_node_count);
    for (const Node* node : built.graph.nodes()) {
      EXPECT_NE(node->operation.type, kFusedSdpaCacheUpdateType);
    }
  }
}

TEST(FuseSplitSdpaCacheUpdateTest, SkipsWhenIntermediatesHaveExtraConsumers) {
  for (int target : {0, 1, 2, 3, 4, 5}) {
    SplitSdpaGraphOptions opts;
    BuiltGraph built = BuildSplitSdpaGraph(opts);
    Value* tapped = nullptr;
    switch (target) {
      case 0:
        tapped = built.k_caches[0];
        break;
      case 1:
        tapped = built.v_caches[0];
        break;
      case 2:
        tapped = built.out_pasts[0];
        break;
      case 3:
        tapped = built.probs_alls[0];
        break;
      case 4:
        tapped = built.logits_alls[0];
        break;
      case 5:
        tapped = built.k_cache_outs[0];
        break;
    }
    Node* extra_reader = built.graph.NewNode();
    extra_reader->operation.type = ToString(OperationType::kCopy);
    built.graph.AddConsumer(extra_reader->id, tapped->id);
    Value* extra_out =
        AddValue(built.graph, tapped->tensor.type, tapped->tensor.shape);
    built.graph.SetProducer(extra_reader->id, extra_out->id);

    const size_t initial_node_count = built.graph.nodes().size();
    ASSERT_OK(FuseSplitSdpaCacheUpdate(&built.graph));
    EXPECT_EQ(built.graph.nodes().size(), initial_node_count);
  }
}

TEST(FuseSplitSdpaCacheUpdateTest,
     CustomTransformationsRespectsBackendAndBufferStorageGuards) {
  MlDriftDelegateOptions delegate_opts;

  // Unsupported backend (Vulkan / OpenGL): skip fusion.
  for (GpuApi api : {GpuApi::kVulkan, GpuApi::kOpenGl}) {
    SplitSdpaGraphOptions opts;
    BuiltGraph built = BuildSplitSdpaGraph(opts);
    const size_t initial_nodes = built.graph.nodes().size();
    GpuInfo gpu_info = GetTestGpuInfo(api);
    ASSERT_OK(ApplyCustomTransformations(
        &built.graph, delegate_opts,
        CustomTransformationsContext{.gpu_info = &gpu_info}));
    EXPECT_EQ(built.graph.nodes().size(), initial_nodes);
  }

  // Supported backend (Metal) with non-kBuffer KV cache: skip fusion.
  {
    SplitSdpaGraphOptions opts;
    BuiltGraph built = BuildSplitSdpaGraph(opts);
    const size_t initial_nodes = built.graph.nodes().size();
    GpuInfo metal_info = GetTestGpuInfo(GpuApi::kMetal);
    ASSERT_OK(ApplyCustomTransformations(
        &built.graph, delegate_opts,
        CustomTransformationsContext{
            .gpu_info = &metal_info,
            .is_buffer_storage_tensor = [](int) { return false; },
        }));
    EXPECT_EQ(built.graph.nodes().size(), initial_nodes);
  }

  // Supported backend (OpenCL / WebGPU) with kBuffer KV cache: fuse.
  for (GpuApi api : {GpuApi::kOpenCl, GpuApi::kWebGpu}) {
    SplitSdpaGraphOptions opts;
    BuiltGraph built = BuildSplitSdpaGraph(opts);
    GpuInfo gpu_info = GetTestGpuInfo(api);
    ASSERT_OK(ApplyCustomTransformations(
        &built.graph, delegate_opts,
        CustomTransformationsContext{
            .gpu_info = &gpu_info,
            .is_buffer_storage_tensor = [](int) { return true; },
        }));
    EXPECT_EQ(built.graph.nodes().size(), 2u);
  }
}

// ============================================================================
// IrModel tests (full parity with GraphFloat32 + IR-specific invariants)
// ============================================================================

TEST(FuseSplitSdpaCacheUpdateTest, FusesAndLowersIrModelInTopologicalOrder) {
  SplitSdpaGraphOptions opts;
  opts.with_float_capping = true;
  opts.with_cache_update = true;
  opts.value_new_transposed = false;
  opts.add_downstream_mul = true;
  BuiltIrModel built = BuildSplitSdpaIrModel(opts);

  ASSERT_OK(ir::FuseSplitSdpaCacheUpdate(&built.model));

  // Active ops must be: [Transpose(vn), fused_sdpa_cache_update, Mul(2.0f)]
  // in exact topological order, with zero orphaned IrTensors.
  std::vector<const IrOp*> live_ops;
  for (const auto& op_ptr : built.model.ops()) {
    if (op_ptr != nullptr) {
      live_ops.push_back(op_ptr.get());
    }
  }
  ASSERT_EQ(live_ops.size(), 3u);
  EXPECT_EQ(live_ops[0]->name, ToString(OperationType::kTranspose));
  EXPECT_EQ(live_ops[1]->name, kFusedSdpaCacheUpdateType);
  EXPECT_EQ(live_ops[2]->name, ToString(OperationType::kMul));
  EXPECT_EQ(built.model.outputs().size(), 3u);
  EXPECT_EQ(CountOrphanedIrTensors(built.model), 0);

  // Verify Transpose attributes and wiring.
  const auto* tr_attr = std::any_cast<TransposeAttributes>(&live_ops[0]->attr);
  ASSERT_NE(tr_attr, nullptr);
  EXPECT_EQ(tr_attr->perm, BHWC(0, 1, 3, 2));
  ASSERT_EQ(live_ops[0]->inputs.size(), 1u);
  ASSERT_EQ(live_ops[0]->outputs.size(), 1u);
  EXPECT_EQ(live_ops[0]->inputs[0], built.v_news[0]);
  const IrTensor* v_tr_t = built.model.tensor(live_ops[0]->outputs[0]);
  ASSERT_NE(v_tr_t, nullptr);
  EXPECT_EQ(v_tr_t->desc.GetDataType(), DataType::kFloat32);
  EXPECT_EQ(v_tr_t->desc.GetBHWCShape(),
            BHWC(1, opts.heads, opts.head_dim, opts.new_len));

  // Verify fused op attributes and full input/output wiring.
  const auto* fused_attr =
      std::any_cast<FusedSdpaCacheUpdateAttributes>(&live_ops[1]->attr);
  ASSERT_NE(fused_attr, nullptr);
  EXPECT_TRUE(fused_attr->update_cache);
  EXPECT_FALSE(fused_attr->softcap.has_value());
  ASSERT_EQ(live_ops[1]->inputs.size(), 7u);
  EXPECT_EQ(live_ops[1]->inputs[0], built.queries[0]);
  EXPECT_EQ(live_ops[1]->inputs[1], built.k_caches[0]);
  EXPECT_EQ(live_ops[1]->inputs[2], built.v_caches[0]);
  EXPECT_EQ(live_ops[1]->inputs[3], built.k_news[0]);
  EXPECT_EQ(live_ops[1]->inputs[4], live_ops[0]->outputs[0]);
  EXPECT_EQ(live_ops[1]->inputs[5], built.mask_raw);
  EXPECT_EQ(live_ops[1]->inputs[6], built.param_raw);
  ASSERT_EQ(live_ops[1]->outputs.size(), 3u);
  EXPECT_EQ(live_ops[1]->outputs[0], built.attentions[0]);
  EXPECT_EQ(live_ops[1]->outputs[1], built.k_cache_outs[0]);
  EXPECT_EQ(live_ops[1]->outputs[2], built.v_cache_outs[0]);

  // Lower through ir::LiteRtOpSelector to verify end-to-end GPU model build.
  GpuInfo gpu_info = GetTestGpuInfo(GpuApi::kMetal);
  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF16;
  create_info.storage_type = TensorStorageType::kTexture2D;
  auto set_buffer = [&](IrTensorId tid) {
    const IrTensor* t = built.model.tensor(tid);
    TensorDescriptor desc(t->desc.GetDataType(), TensorStorageType::kBuffer,
                          ::ml_drift::Layout::kHWC);
    desc.SetBHWCShape(t->desc.GetBHWCShape());
    create_info.predefined[tid] = desc;
  };
  for (IrTensorId tid : {built.k_caches[0], built.v_caches[0],
                         built.k_cache_outs[0], built.v_cache_outs[0]}) {
    set_buffer(tid);
  }
  ir::LiteRtOpSelector selector(&create_info, &gpu_info);
  GpuModel gpu_model;
  ASSERT_OK(IrModelToGpuModel(built.model, create_info, gpu_info, &gpu_model,
                              &selector));

  int masked_softmax_ops = 0;
  int ring_write_ops = 0;
  for (const auto& gpu_node : gpu_model.nodes) {
    if (gpu_node.name == "fused_sdpa_masked_softmax") {
      ++masked_softmax_ops;
    } else if (gpu_node.name == "fused_sdpa_ring_cache_write") {
      ++ring_write_ops;
    }
  }
  EXPECT_EQ(masked_softmax_ops, 1);
  EXPECT_EQ(ring_write_ops, 1);
}

TEST(FuseSplitSdpaCacheUpdateTest,
     IrModelFusesSoftcapMulAndDivNoCacheUpdateAndG1) {
  for (bool use_div : {false, true}) {
    SplitSdpaGraphOptions opts;
    opts.g = 1;
    opts.with_cache_update = false;
    opts.value_new_transposed = true;
    opts.softcap = 30.0f;
    opts.softcap_use_div = use_div;
    BuiltIrModel built = BuildSplitSdpaIrModel(opts);

    ASSERT_OK(ir::FuseSplitSdpaCacheUpdate(&built.model));
    ASSERT_EQ(CountLiveIrOps(built.model), 1u);
    EXPECT_EQ(CountOrphanedIrTensors(built.model), 0);

    const IrOp* fused = built.model.op(built.add_ops[0]);
    ASSERT_NE(fused, nullptr);
    EXPECT_EQ(fused->name, kFusedSdpaCacheUpdateType);
    const auto* attr =
        std::any_cast<FusedSdpaCacheUpdateAttributes>(&fused->attr);
    ASSERT_NE(attr, nullptr);
    EXPECT_FALSE(attr->update_cache);
    ASSERT_TRUE(attr->softcap.has_value());
    EXPECT_FLOAT_EQ(*attr->softcap, 30.0f);
    ASSERT_EQ(fused->inputs.size(), 7u);
    EXPECT_EQ(fused->inputs[4], built.v_news[0]);
    EXPECT_EQ(fused->inputs[5], built.mask_raw);
    EXPECT_EQ(fused->inputs[6], built.param_raw);
    ASSERT_EQ(fused->outputs.size(), 1u);
    EXPECT_EQ(fused->outputs[0], built.attentions[0]);
  }
}

TEST(FuseSplitSdpaCacheUpdateTest,
     IrModelReusesExistingCacheUpdateTransposeWithoutDuplication) {
  SplitSdpaGraphOptions opts;
  opts.with_cache_update = true;
  opts.value_new_transposed = false;
  opts.pre_transpose_v_for_cache_update = true;
  BuiltIrModel built = BuildSplitSdpaIrModel(opts);

  ASSERT_OK(ir::FuseSplitSdpaCacheUpdate(&built.model));

  ASSERT_EQ(CountLiveIrOps(built.model), 2u);
  EXPECT_EQ(CountOrphanedIrTensors(built.model), 0);
  const IrOp* fused = built.model.op(built.add_ops[0]);
  ASSERT_NE(fused, nullptr);
  EXPECT_EQ(fused->name, kFusedSdpaCacheUpdateType);
  ASSERT_EQ(fused->inputs.size(), 7u);
  EXPECT_EQ(fused->inputs[4], built.pre_transposed_v_news[0]);
}

TEST(FuseSplitSdpaCacheUpdateTest,
     IrModelPartialMultiLayerFusionPreservesSharedHelpersAndOutputs) {
  SplitSdpaGraphOptions opts;
  opts.num_layers = 2;
  BuiltIrModel built = BuildSplitSdpaIrModel(opts);

  // Add an extra reader on layer 1's k_cache so layer 0 fuses and layer 1 stays
  // unfused while sharing `fill_id`, `mask_all`, `param_past`, `param_upd`.
  IrTensorId extra = AddCopyIr(built.model, built.k_caches[1]);
  built.model.add_output(extra);
  const size_t expected_outputs = built.model.outputs().size();

  ASSERT_OK(ir::FuseSplitSdpaCacheUpdate(&built.model));

  int fused_count = 0;
  int runtime_bmm_count = 0;
  for (const auto& op : built.model.ops()) {
    if (op == nullptr) continue;
    if (op->name == kFusedSdpaCacheUpdateType) ++fused_count;
    if (op->name == kRuntimeBatchedMatMulType) ++runtime_bmm_count;
  }
  EXPECT_EQ(fused_count, 1);
  EXPECT_EQ(runtime_bmm_count, 2);
  EXPECT_EQ(built.model.outputs().size(), expected_outputs);
  EXPECT_EQ(CountOrphanedIrTensors(built.model), 0);
}

TEST(FuseSplitSdpaCacheUpdateTest,
     IrModelDoesNotLeakExternalInputsIntoOutputsWhenProducerStaysAlive) {
  SplitSdpaGraphOptions opts;
  opts.with_cache_update = true;
  opts.value_new_transposed = false;
  BuiltIrModel built = BuildSplitSdpaIrModel(opts);

  // Attach live sibling graph outputs onto `param_past`'s and `fill_id`'s
  // producers so `ir::PruneDeadOps` keeps both producers alive after matched
  // ops are deleted. Neither `param_past` nor `fill_id` may leak into
  // `model.outputs()`.
  IrOp* param_past_prod = built.model.FindProducer(built.param_past);
  ASSERT_NE(param_past_prod, nullptr);
  IrTensor* param_sibling =
      built.model.add_tensor(DataType::kInt32, BHWC(1, 1, 1, 1));
  built.model.SetProducer(param_sibling->id, param_past_prod->id);
  built.model.add_output(param_sibling->id);

  IrOp* fill_prod = built.model.FindProducer(built.fill_id);
  ASSERT_NE(fill_prod, nullptr);
  IrTensor* fill_sibling =
      built.model.add_tensor(DataType::kFloat32, BHWC(1, 1, 1, 1));
  built.model.SetProducer(fill_sibling->id, fill_prod->id);
  built.model.add_output(fill_sibling->id);

  const std::vector<IrTensorId> expected_outputs = built.model.outputs();

  ASSERT_OK(ir::FuseSplitSdpaCacheUpdate(&built.model));

  const IrOp* fused = built.model.op(built.add_ops[0]);
  ASSERT_NE(fused, nullptr);
  EXPECT_EQ(fused->name, kFusedSdpaCacheUpdateType);
  EXPECT_EQ(built.model.outputs(), expected_outputs);
  EXPECT_FALSE(built.model.IsGraphOutput(built.param_past));
  EXPECT_FALSE(built.model.IsGraphOutput(built.fill_id));
  EXPECT_EQ(CountOrphanedIrTensors(built.model), 0);
}

TEST(FuseSplitSdpaCacheUpdateTest,
     IrModelRejectsParityAndTopologicalViolations) {
  // 1. 5D tensor (`d > 1`) on query must be rejected.
  {
    SplitSdpaGraphOptions opts;
    BuiltIrModel built = BuildSplitSdpaIrModel(opts);
    IrTensor* q_t = built.model.GetMutableTensor(built.queries[0]);
    const BHWC s = q_t->desc.GetBHWCShape();
    q_t->desc.SetBHWDCShape(BHWDC(s.b, s.h, s.w, 2, s.c));
    const size_t initial_ops = CountLiveIrOps(built.model);
    ASSERT_OK(ir::FuseSplitSdpaCacheUpdate(&built.model));
    EXPECT_EQ(CountLiveIrOps(built.model), initial_ops);
  }

  // 2. Quantized `quant_params` on matched tensor must be rejected.
  {
    SplitSdpaGraphOptions opts;
    BuiltIrModel built = BuildSplitSdpaIrModel(opts);
    built.model.GetMutableTensor(built.v_caches[0])->quant_params =
        IrQuantParams{.min = -1.0f, .max = 1.0f, .scale = 0.01f};
    const size_t initial_ops = CountLiveIrOps(built.model);
    ASSERT_OK(ir::FuseSplitSdpaCacheUpdate(&built.model));
    EXPECT_EQ(CountLiveIrOps(built.model), initial_ops);
  }

  // 3. Non-graph-input KV cache (e.g., unlinked/shared tensor not in inputs)
  // must be rejected.
  {
    SplitSdpaGraphOptions opts;
    BuiltIrModel built = BuildSplitSdpaIrModel(opts);
    // Replace k_cache with a fresh tensor not registered via `add_input`.
    IrTensor* unlinked = built.model.add_tensor(
        DataType::kFloat32,
        BHWC(1, opts.heads, opts.cache_size, opts.head_dim));
    for (const auto& op : built.model.ops()) {
      if (op != nullptr && op->name == kRuntimeBatchedMatMulType &&
          op->inputs[1] == built.k_caches[0]) {
        ASSERT_OK(
            built.model.ReplaceInput(op->id, built.k_caches[0], unlinked->id));
      }
    }
    const size_t initial_ops = CountLiveIrOps(built.model);
    ASSERT_OK(ir::FuseSplitSdpaCacheUpdate(&built.model));
    EXPECT_EQ(CountLiveIrOps(built.model), initial_ops);
  }

  // 4. Topological guard: `value_new`'s producer op ID lies strictly between
  // `bmm_new_v->id` and `add_node->id` (isolating the `bmm_new_v` guard).
  {
    SplitSdpaGraphOptions opts;
    opts.place_v_new_prod_between_bmm_and_add = true;
    BuiltIrModel built = BuildSplitSdpaIrModel(opts);
    const IrTensor* vn_t = built.model.tensor(built.v_news[0]);
    ASSERT_NE(vn_t, nullptr);
    ASSERT_TRUE(vn_t->producer.has_value());
    ASSERT_GT(*vn_t->producer, built.bmm_new_v_ops[0]);
    ASSERT_LT(*vn_t->producer, built.add_ops[0]);
    const size_t initial_ops = CountLiveIrOps(built.model);
    ASSERT_OK(ir::FuseSplitSdpaCacheUpdate(&built.model));
    EXPECT_EQ(CountLiveIrOps(built.model), initial_ops);
  }

  // 5. Topological guard: `query`'s producer op ID >= `add_node->id`.
  {
    SplitSdpaGraphOptions opts;
    opts.value_new_transposed = true;
    BuiltIrModel built = BuildSplitSdpaIrModel(opts);
    IrOp* late_prod = built.model.add_op();
    late_prod->name = ToString(OperationType::kCopy);
    built.model.SetProducer(built.queries[0], late_prod->id);
    const size_t initial_ops = CountLiveIrOps(built.model);
    ASSERT_OK(ir::FuseSplitSdpaCacheUpdate(&built.model));
    EXPECT_EQ(CountLiveIrOps(built.model), initial_ops);
  }

  // 6. Backend + per-tensor buffer storage guards on IrModel
  // `ApplyCustomTransformations`.
  {
    MlDriftDelegateOptions delegate_opts;

    // Supported backends (Metal / OpenCL / WebGPU) with kBuffer KV caches fuse.
    for (GpuApi api : {GpuApi::kMetal, GpuApi::kOpenCl, GpuApi::kWebGpu}) {
      SplitSdpaGraphOptions opts;
      BuiltIrModel built = BuildSplitSdpaIrModel(opts);
      GpuInfo gpu_info = GetTestGpuInfo(api);
      ASSERT_OK(ApplyCustomTransformations(
          &built.model, delegate_opts,
          CustomTransformationsContext{
              .gpu_info = &gpu_info,
              .is_buffer_storage_tensor = [](int) { return true; },
          }));
      EXPECT_EQ(CountLiveIrOps(built.model), 2u);
      EXPECT_EQ(CountOrphanedIrTensors(built.model), 0);
    }

    // Unsupported backends (Vulkan / OpenGL) skip fusion.
    for (GpuApi api : {GpuApi::kVulkan, GpuApi::kOpenGl}) {
      SplitSdpaGraphOptions opts;
      BuiltIrModel built = BuildSplitSdpaIrModel(opts);
      const size_t initial_ops = CountLiveIrOps(built.model);
      GpuInfo gpu_info = GetTestGpuInfo(api);
      ASSERT_OK(ApplyCustomTransformations(
          &built.model, delegate_opts,
          CustomTransformationsContext{
              .gpu_info = &gpu_info,
              .is_buffer_storage_tensor = [](int) { return true; },
          }));
      EXPECT_EQ(CountLiveIrOps(built.model), initial_ops);
    }

    // Non-kBuffer storage on any individual KV cache input or output skips
    // fusion.
    for (int which : {0, 1, 2, 3}) {
      SplitSdpaGraphOptions opts;
      BuiltIrModel built = BuildSplitSdpaIrModel(opts);
      const IrTensorId non_buffer_tid = which == 0   ? built.k_caches[0]
                                        : which == 1 ? built.v_caches[0]
                                        : which == 2 ? built.k_cache_outs[0]
                                                     : built.v_cache_outs[0];
      const IrTensor* non_buffer_t = built.model.tensor(non_buffer_tid);
      ASSERT_NE(non_buffer_t, nullptr);
      const int rejected_tflite_id = non_buffer_t->buffer_source.tensor_id;
      const size_t initial_ops = CountLiveIrOps(built.model);
      GpuInfo metal_info = GetTestGpuInfo(GpuApi::kMetal);
      ASSERT_OK(ApplyCustomTransformations(
          &built.model, delegate_opts,
          CustomTransformationsContext{
              .gpu_info = &metal_info,
              .is_buffer_storage_tensor =
                  [rejected_tflite_id](int tflite_id) {
                    return tflite_id != rejected_tflite_id;
                  },
          }));
      EXPECT_EQ(CountLiveIrOps(built.model), initial_ops);
    }
  }
}

TEST(FuseSplitSdpaCacheUpdateTest,
     MatchesRewrittenUpdateLengthParamFormsAndRejectsInvalidForms) {
  auto count_fused_graph = [](const GraphFloat32& g) {
    int count = 0;
    for (const Node* n : g.nodes()) {
      if (n != nullptr && n->operation.type == kFusedSdpaCacheUpdateType) {
        ++count;
      }
    }
    return count;
  };
  for (const auto mode : {
           SplitSdpaGraphOptions::ParamUpdRestMode::kRewrittenConcat,
           SplitSdpaGraphOptions::ParamUpdRestMode::kRewrittenSliceOfConcat,
           SplitSdpaGraphOptions::ParamUpdRestMode::kFlattened5Input,
       }) {
    SplitSdpaGraphOptions opts;
    opts.param_upd_rest_mode = mode;

    BuiltGraph built_graph = BuildSplitSdpaGraph(opts);
    ASSERT_OK(FuseSplitSdpaCacheUpdate(&built_graph.graph));
    ASSERT_EQ(built_graph.graph.nodes().size(), 2u);
    const Node* fused_graph = nullptr;
    for (const Node* n : built_graph.graph.nodes()) {
      if (n->operation.type == kFusedSdpaCacheUpdateType) {
        fused_graph = n;
      }
    }
    ASSERT_NE(fused_graph, nullptr);
    const auto* graph_attr = std::any_cast<FusedSdpaCacheUpdateAttributes>(
        &fused_graph->operation.attributes);
    ASSERT_NE(graph_attr, nullptr);
    EXPECT_TRUE(graph_attr->update_cache);
    std::vector<Value*> graph_ins =
        built_graph.graph.FindInputs(fused_graph->id);
    std::vector<Value*> graph_outs =
        built_graph.graph.FindOutputs(fused_graph->id);
    ASSERT_EQ(graph_ins.size(), 7u);
    ASSERT_EQ(graph_outs.size(), 3u);
    EXPECT_EQ(graph_ins[6], built_graph.param_raw);

    BuiltIrModel built_ir = BuildSplitSdpaIrModel(opts);
    ASSERT_OK(ir::FuseSplitSdpaCacheUpdate(&built_ir.model));
    ASSERT_EQ(CountLiveIrOps(built_ir.model), 2u);
    const IrOp* fused_ir = built_ir.model.op(built_ir.add_ops[0]);
    ASSERT_NE(fused_ir, nullptr);
    EXPECT_EQ(fused_ir->name, kFusedSdpaCacheUpdateType);
    const auto* ir_attr =
        std::any_cast<FusedSdpaCacheUpdateAttributes>(&fused_ir->attr);
    ASSERT_NE(ir_attr, nullptr);
    EXPECT_TRUE(ir_attr->update_cache);
    ASSERT_EQ(fused_ir->inputs.size(), 7u);
    ASSERT_EQ(fused_ir->outputs.size(), 3u);
    EXPECT_EQ(fused_ir->inputs[6], built_ir.param_raw);
    EXPECT_EQ(CountOrphanedIrTensors(built_ir.model), 0);
  }

  // Reversed subtraction `param[0:1] - param[1:2]` and single-channel-head
  // concat with unverified channel 3 must both be rejected.
  for (const auto bad_mode : {
           SplitSdpaGraphOptions::ParamUpdRestMode::kReversedSub,
           SplitSdpaGraphOptions::ParamUpdRestMode::kSingleChHeadConcatBadCh3,
       }) {
    SplitSdpaGraphOptions opts;
    opts.param_upd_rest_mode = bad_mode;

    BuiltGraph built_graph = BuildSplitSdpaGraph(opts);
    const size_t initial_nodes = built_graph.graph.nodes().size();
    ASSERT_OK(FuseSplitSdpaCacheUpdate(&built_graph.graph));
    EXPECT_EQ(count_fused_graph(built_graph.graph), 0);
    EXPECT_EQ(built_graph.graph.nodes().size(), initial_nodes);

    BuiltIrModel built_ir = BuildSplitSdpaIrModel(opts);
    const size_t initial_ops = CountLiveIrOps(built_ir.model);
    ASSERT_OK(ir::FuseSplitSdpaCacheUpdate(&built_ir.model));
    EXPECT_EQ(CountLiveIrOps(built_ir.model), initial_ops);
  }
}

}  // namespace
}  // namespace litert::ml_drift
