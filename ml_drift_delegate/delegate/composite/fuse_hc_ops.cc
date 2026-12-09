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

#include "ml_drift_delegate/delegate/composite/fuse_hc_ops.h"

#include <any>
#include <set>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/hc_kernel.h"

namespace litert::ml_drift {
namespace {

bool IsFloatDataType(::ml_drift::DataType dtype) {
  return dtype == ::ml_drift::DataType::kFloat32 ||
         dtype == ::ml_drift::DataType::kFloat16;
}

bool ExtractScalarParam(const std::any& attr, float* value_out) {
  if (attr.type() != typeid(::ml_drift::ElementwiseAttributes)) {
    return false;
  }
  const auto& ew =
      std::any_cast<const ::ml_drift::ElementwiseAttributes&>(attr);
  if (const auto* scalar =
          std::get_if<std::variant<float, int, unsigned int>>(&ew.param)) {
    if (const float* val = std::get_if<float>(scalar)) {
      *value_out = *val;
      return true;
    }
  }
  return false;
}

bool ExtractChannelWeightParam(const std::any& attr, int expected_channels,
                               std::vector<float>* weights_out) {
  if (attr.type() != typeid(::ml_drift::ElementwiseAttributes)) {
    return false;
  }
  const auto& ew =
      std::any_cast<const ::ml_drift::ElementwiseAttributes&>(attr);
  if (const auto* linear = std::get_if<::ml_drift::Tensor<
          ::ml_drift::Linear, ::ml_drift::DataType::kFloat32>>(&ew.param)) {
    if (static_cast<int>(linear->data.size()) != expected_channels) {
      return false;
    }
    *weights_out = linear->data;
    return true;
  }
  if (const auto* bhwc = std::get_if<
          ::ml_drift::Tensor<::ml_drift::BHWC, ::ml_drift::DataType::kFloat32>>(
          &ew.param)) {
    if (bhwc->shape.b != 1 || bhwc->shape.h != 1 || bhwc->shape.w != 1 ||
        bhwc->shape.c != expected_channels ||
        static_cast<int>(bhwc->data.size()) != expected_channels) {
      return false;
    }
    *weights_out = bhwc->data;
    return true;
  }
  return false;
}

bool ExtractChannelSlice(const std::any& attr, const ::ml_drift::BHWC& in_shape,
                         int* start_c_out, int* size_c_out) {
  ::ml_drift::BHWC starts, ends, strides;
  if (attr.type() == typeid(::ml_drift::SliceAttributes)) {
    const auto& s = std::any_cast<const ::ml_drift::SliceAttributes&>(attr);
    starts = s.starts;
    ends = s.ends;
    strides = s.strides;
  } else if (attr.type() == typeid(::ml_drift::Slice3DAttributes)) {
    const auto& s = std::any_cast<const ::ml_drift::Slice3DAttributes&>(attr);
    if (s.starts.d != 0 || s.ends.d != 1 || s.strides.d != 1) {
      return false;
    }
    starts = ::ml_drift::BHWC(s.starts.b, s.starts.h, s.starts.w, s.starts.c);
    ends = ::ml_drift::BHWC(s.ends.b, s.ends.h, s.ends.w, s.ends.c);
    strides =
        ::ml_drift::BHWC(s.strides.b, s.strides.h, s.strides.w, s.strides.c);
  } else {
    return false;
  }
  if (strides.b != 1 || strides.h != 1 || strides.w != 1 || strides.c != 1) {
    return false;
  }
  if (starts.b != 0 || starts.h != 0 || starts.w != 0 || ends.b != in_shape.b ||
      ends.h != in_shape.h || ends.w != in_shape.w) {
    return false;
  }
  if (starts.c < 0 || ends.c <= starts.c || ends.c > in_shape.c) {
    return false;
  }
  *start_c_out = starts.c;
  *size_c_out = ends.c - starts.c;
  return true;
}

bool IsWidthReduce(const std::any& attr) {
  if (attr.type() != typeid(::ml_drift::ReduceAttributes)) {
    return false;
  }
  const auto& reduce = std::any_cast<const ::ml_drift::ReduceAttributes&>(attr);
  return reduce.dims.size() == 1 &&
         reduce.dims.count(::ml_drift::Axis::kWidth) == 1;
}

// ============================================================================
// GraphFloat32 fusion passes
// ============================================================================

absl::Status FuseHcNormGraph(::ml_drift::GraphFloat32* graph, int* count_out) {
  const std::string rms_op = ToString(::ml_drift::OperationType::kRmsNorm);
  const std::string reshape_op = ToString(::ml_drift::OperationType::kReshape);
  const std::string mul_op = ToString(::ml_drift::OperationType::kMul);

  std::vector<::ml_drift::NodeId> rms_ids;
  for (::ml_drift::Node* node : graph->nodes()) {
    if (node && node->operation.type == rms_op) {
      rms_ids.push_back(node->id);
    }
  }

  for (::ml_drift::NodeId rms_id : rms_ids) {
    ::ml_drift::Node* rms = graph->GetNode(rms_id);
    if (!rms || rms->operation.type != rms_op ||
        rms->operation.attributes.type() !=
            typeid(::ml_drift::RmsNormAttributes)) {
      continue;
    }
    const auto& rms_attr = std::any_cast<const ::ml_drift::RmsNormAttributes&>(
        rms->operation.attributes);
    if (rms_attr.bias.has_value()) continue;

    const auto rms_ins = graph->FindInputs(rms_id);
    const auto rms_outs = graph->FindOutputs(rms_id);
    if (rms_ins.size() != 1 || rms_outs.size() != 1) continue;
    ::ml_drift::Value* h_val = rms_ins[0];
    ::ml_drift::Value* h_rms_val = rms_outs[0];
    if (!h_val || !h_rms_val || !IsFloatDataType(h_val->tensor.type) ||
        h_rms_val->tensor.type != h_val->tensor.type) {
      continue;
    }
    const ::ml_drift::BHWC h_shape = h_val->tensor.shape;
    // Grouped residual streams: BHWC(S, 1, hc_count, D).
    const int seq_len = h_shape.b;
    const int hc_count = h_shape.w;
    const int d = h_shape.c;
    if (h_shape.h != 1 || hc_count <= 1 || d <= 0 || d % 4 != 0) continue;
    if (graph->IsGraphOutput(h_rms_val->id)) continue;

    const auto rms_cons = graph->FindConsumers(h_rms_val->id);
    if (rms_cons.size() != 1) continue;
    ::ml_drift::Node* r1 = rms_cons[0];
    if (!r1 || r1->operation.type != reshape_op) continue;
    const auto r1_outs = graph->FindOutputs(r1->id);
    if (r1_outs.size() != 1 || !r1_outs[0] ||
        r1_outs[0]->tensor.type != h_val->tensor.type ||
        r1_outs[0]->tensor.shape !=
            ::ml_drift::BHWC(seq_len, 1, 1, hc_count * d) ||
        graph->IsGraphOutput(r1_outs[0]->id)) {
      continue;
    }
    ::ml_drift::Value* r1_val = r1_outs[0];
    const auto r1_cons = graph->FindConsumers(r1_val->id);
    if (r1_cons.size() != 1) continue;

    ::ml_drift::Node* mul = r1_cons[0];
    if (!mul || mul->operation.type != mul_op) continue;
    const auto mul_ins = graph->FindInputs(mul->id);
    const auto mul_outs = graph->FindOutputs(mul->id);
    if (mul_ins.size() != 1 || mul_ins[0]->id != r1_val->id ||
        mul_outs.size() != 1 || !mul_outs[0] ||
        mul_outs[0]->tensor.type != h_val->tensor.type ||
        mul_outs[0]->tensor.shape !=
            ::ml_drift::BHWC(seq_len, 1, 1, hc_count * d)) {
      continue;
    }
    std::vector<float> mul_weights;
    if (!ExtractChannelWeightParam(mul->operation.attributes, hc_count * d,
                                   &mul_weights)) {
      continue;
    }
    ::ml_drift::Value* mul_val = mul_outs[0];
    ::ml_drift::Node* r2 = nullptr;
    ::ml_drift::Value* normed_val = mul_val;
    const ::ml_drift::BHWC target_shape(1, 1, seq_len, hc_count * d);
    if (mul_val->tensor.shape != target_shape) {
      if (graph->IsGraphOutput(mul_val->id)) continue;
      const auto mul_cons = graph->FindConsumers(mul_val->id);
      if (mul_cons.size() != 1) continue;
      r2 = mul_cons[0];
      if (!r2 || r2->operation.type != reshape_op) continue;
      const auto r2_outs = graph->FindOutputs(r2->id);
      if (r2_outs.size() != 1 || !r2_outs[0] ||
          r2_outs[0]->tensor.type != h_val->tensor.type ||
          r2_outs[0]->tensor.shape != target_shape) {
        continue;
      }
      normed_val = r2_outs[0];
    } else if (!graph->IsGraphOutput(mul_val->id)) {
      // When seq_len == 1, ML Drift may elide the trailing reshape
      // [1, hc*D] -> [1, 1, hc*D]; absorb it if still present.
      const auto mul_cons = graph->FindConsumers(mul_val->id);
      if (mul_cons.size() == 1 && mul_cons[0] &&
          mul_cons[0]->operation.type == reshape_op) {
        const auto r2_outs = graph->FindOutputs(mul_cons[0]->id);
        if (r2_outs.size() == 1 && r2_outs[0] &&
            r2_outs[0]->tensor.type == h_val->tensor.type &&
            r2_outs[0]->tensor.shape == target_shape) {
          r2 = mul_cons[0];
          normed_val = r2_outs[0];
        }
      }
    }

    // Combine rms_norm's per-channel scale (length D) with mul's per-stream
    // scale (length hc_count * D).
    std::vector<float> eff_weight(hc_count * d);
    if (rms_attr.scale.has_value()) {
      if (static_cast<int>(rms_attr.scale->data.size()) != d) continue;
      for (int c = 0; c < hc_count; ++c) {
        for (int i = 0; i < d; ++i) {
          eff_weight[c * d + i] =
              rms_attr.scale->data[i] * mul_weights[c * d + i];
        }
      }
    } else {
      eff_weight = std::move(mul_weights);
    }

    ::ml_drift::Node* fused = nullptr;
    ABSL_RETURN_IF_ERROR(graph->InsertNodeAfter(rms_id, &fused));
    fused->operation.type = kHcNormType;
    fused->operation.attributes = HcAttributes{
        .hc_count = hc_count,
        .epsilon = rms_attr.epsilon,
        .weight = std::move(eff_weight),
    };
    graph->AddConsumer(fused->id, h_val->id);
    graph->SetProducer(fused->id, normed_val->id);

    if (r2) {
      ABSL_RETURN_IF_ERROR(graph->DeleteNode(r2->id));
    }
    ABSL_RETURN_IF_ERROR(graph->DeleteNode(mul->id));
    if (r2) {
      ABSL_RETURN_IF_ERROR(graph->DeleteValue(mul_val->id));
    }
    ABSL_RETURN_IF_ERROR(graph->DeleteNode(r1->id));
    ABSL_RETURN_IF_ERROR(graph->DeleteValue(r1_val->id));
    ABSL_RETURN_IF_ERROR(graph->DeleteNode(rms->id));
    ABSL_RETURN_IF_ERROR(graph->DeleteValue(h_rms_val->id));
    ++(*count_out);
  }
  return absl::OkStatus();
}

absl::Status FuseHcScaledSwishSliceGraph(::ml_drift::GraphFloat32* graph,
                                         int* count_out) {
  const std::string slice_op = ToString(::ml_drift::OperationType::kSlice);
  const std::string sigmoid_op = ToString(::ml_drift::OperationType::kSigmoid);
  const std::string mul_op = ToString(::ml_drift::OperationType::kMul);

  std::vector<::ml_drift::NodeId> sig_ids;
  for (::ml_drift::Node* node : graph->nodes()) {
    if (node && node->operation.type == sigmoid_op) {
      sig_ids.push_back(node->id);
    }
  }

  for (::ml_drift::NodeId sig_id : sig_ids) {
    ::ml_drift::Node* sig = graph->GetNode(sig_id);
    if (!sig || sig->operation.type != sigmoid_op) continue;
    const auto sig_ins = graph->FindInputs(sig_id);
    const auto sig_outs = graph->FindOutputs(sig_id);
    if (sig_ins.size() != 1 || sig_outs.size() != 1) continue;
    ::ml_drift::Value* x_val = sig_ins[0];
    ::ml_drift::Value* sig_val = sig_outs[0];
    if (!x_val || !sig_val || !IsFloatDataType(x_val->tensor.type) ||
        sig_val->tensor.type != x_val->tensor.type ||
        graph->IsGraphOutput(sig_val->id)) {
      continue;
    }
    const ::ml_drift::BHWC x_shape = x_val->tensor.shape;
    if (x_shape.b != 1 || x_shape.h != 1 || x_shape.c <= 0 ||
        x_shape.c % 4 != 0) {
      continue;
    }

    const auto sig_cons = graph->FindConsumers(sig_val->id);
    if (sig_cons.size() != 1) continue;
    ::ml_drift::Node* mul = sig_cons[0];
    if (!mul || mul->operation.type != mul_op) continue;
    const auto mul_ins = graph->FindInputs(mul->id);
    const auto mul_outs = graph->FindOutputs(mul->id);
    if (mul_ins.size() != 2 || mul_outs.size() != 1 || !mul_outs[0] ||
        mul_outs[0]->tensor.type != x_val->tensor.type ||
        mul_outs[0]->tensor.shape != x_shape) {
      continue;
    }
    const bool is_silu =
        (mul_ins[0]->id == x_val->id && mul_ins[1]->id == sig_val->id) ||
        (mul_ins[1]->id == x_val->id && mul_ins[0]->id == sig_val->id);
    if (!is_silu) continue;
    ::ml_drift::Value* out_val = mul_outs[0];

    // Check optional preceding scalar scale and/or leading-channel slice,
    // only if `x_val` has no consumers outside `{sig, mul}` and is not a
    // graph output.
    ::ml_drift::Value* src_val = x_val;
    float scale = 1.0f;
    ::ml_drift::Node* scale_node = nullptr;
    ::ml_drift::Value* pre_scale_val = nullptr;
    ::ml_drift::Node* slice_node = nullptr;

    const auto x_cons = graph->FindConsumers(x_val->id);
    const bool x_only_silu =
        !graph->IsGraphOutput(x_val->id) && x_cons.size() == 2 &&
        ((x_cons[0]->id == sig->id && x_cons[1]->id == mul->id) ||
         (x_cons[1]->id == sig->id && x_cons[0]->id == mul->id));

    if (x_only_silu) {
      ::ml_drift::Value* cur = x_val;
      ::ml_drift::Node* prod = graph->FindProducer(cur->id);
      if (prod && prod->operation.type == mul_op) {
        const auto p_ins = graph->FindInputs(prod->id);
        float s_val = 1.0f;
        if (p_ins.size() == 1 && p_ins[0] &&
            p_ins[0]->tensor.type == x_val->tensor.type &&
            p_ins[0]->tensor.shape == x_shape &&
            ExtractScalarParam(prod->operation.attributes, &s_val)) {
          scale = s_val;
          scale_node = prod;
          pre_scale_val = p_ins[0];
          cur = p_ins[0];
          // Check if `cur` is only consumed by `scale_node` before absorbing
          // a preceding slice.
          if (!graph->IsGraphOutput(cur->id) &&
              graph->FindConsumers(cur->id).size() == 1) {
            prod = graph->FindProducer(cur->id);
          } else {
            prod = nullptr;
          }
        }
      }
      if (prod && prod->operation.type == slice_op) {
        const auto s_ins = graph->FindInputs(prod->id);
        int start_c = 0;
        int size_c = 0;
        if (s_ins.size() == 1 && s_ins[0] &&
            s_ins[0]->tensor.type == x_val->tensor.type &&
            s_ins[0]->tensor.shape.b == 1 && s_ins[0]->tensor.shape.h == 1 &&
            s_ins[0]->tensor.shape.w == x_shape.w &&
            ExtractChannelSlice(prod->operation.attributes,
                                s_ins[0]->tensor.shape, &start_c, &size_c) &&
            start_c == 0 && size_c == x_shape.c) {
          slice_node = prod;
          cur = s_ins[0];
        }
      }
      src_val = cur;
    }

    ::ml_drift::Node* fused = nullptr;
    ABSL_RETURN_IF_ERROR(graph->InsertNodeAfter(mul->id, &fused));
    fused->operation.type = kHcScaledSwishSliceType;
    fused->operation.attributes = HcAttributes{
        .size = x_shape.c,
        .scale = scale,
    };
    graph->AddConsumer(fused->id, src_val->id);
    graph->SetProducer(fused->id, out_val->id);

    ABSL_RETURN_IF_ERROR(graph->DeleteNode(mul->id));
    ABSL_RETURN_IF_ERROR(graph->DeleteNode(sig->id));
    ABSL_RETURN_IF_ERROR(graph->DeleteValue(sig_val->id));
    if (scale_node) {
      ABSL_RETURN_IF_ERROR(graph->DeleteNode(scale_node->id));
      ABSL_RETURN_IF_ERROR(graph->DeleteValue(x_val->id));
    }
    if (slice_node) {
      ABSL_RETURN_IF_ERROR(graph->DeleteNode(slice_node->id));
      ABSL_RETURN_IF_ERROR(
          graph->DeleteValue(scale_node ? pre_scale_val->id : x_val->id));
    }
    ++(*count_out);
  }
  return absl::OkStatus();
}

absl::Status FuseHcMixMeanGraph(::ml_drift::GraphFloat32* graph,
                                int* count_out) {
  const std::string mean_op = ToString(::ml_drift::OperationType::kMean);
  const std::string reshape_op = ToString(::ml_drift::OperationType::kReshape);
  const std::string mul_op = ToString(::ml_drift::OperationType::kMul);
  const std::string sigmoid_op = ToString(::ml_drift::OperationType::kSigmoid);

  std::vector<::ml_drift::NodeId> mean_ids;
  for (::ml_drift::Node* node : graph->nodes()) {
    if (node && node->operation.type == mean_op) {
      mean_ids.push_back(node->id);
    }
  }

  for (::ml_drift::NodeId mean_id : mean_ids) {
    ::ml_drift::Node* mean = graph->GetNode(mean_id);
    if (!mean || mean->operation.type != mean_op ||
        !IsWidthReduce(mean->operation.attributes)) {
      continue;
    }
    const auto mean_ins = graph->FindInputs(mean_id);
    const auto mean_outs = graph->FindOutputs(mean_id);
    if (mean_ins.size() != 1 || mean_outs.size() != 1) continue;
    ::ml_drift::Value* gated4d_val = mean_ins[0];
    ::ml_drift::Value* mean_out_val = mean_outs[0];
    if (!gated4d_val || !mean_out_val ||
        !IsFloatDataType(gated4d_val->tensor.type) ||
        mean_out_val->tensor.type != gated4d_val->tensor.type ||
        graph->IsGraphOutput(gated4d_val->id) ||
        graph->FindConsumers(gated4d_val->id).size() != 1) {
      continue;
    }
    const ::ml_drift::BHWC g4_shape = gated4d_val->tensor.shape;
    // BHWC(1, S, hc_count, D).
    const int seq_len = g4_shape.h;
    const int hc_count = g4_shape.w;
    const int d = g4_shape.c;
    if (g4_shape.b != 1 || hc_count <= 1 || d <= 0 || d % 4 != 0) continue;

    // Optional post-mean reshape from BHWC(1, S, 1, D) to BHWC(1, 1, S, D).
    ::ml_drift::Node* post_reshape = nullptr;
    ::ml_drift::Value* final_out = mean_out_val;
    const ::ml_drift::BHWC target_out_shape(1, 1, seq_len, d);
    if (mean_out_val->tensor.shape != target_out_shape) {
      if (mean_out_val->tensor.shape != ::ml_drift::BHWC(1, seq_len, 1, d) ||
          graph->IsGraphOutput(mean_out_val->id)) {
        continue;
      }
      const auto m_cons = graph->FindConsumers(mean_out_val->id);
      if (m_cons.size() != 1 || !m_cons[0] ||
          m_cons[0]->operation.type != reshape_op) {
        continue;
      }
      const auto pr_outs = graph->FindOutputs(m_cons[0]->id);
      if (pr_outs.size() != 1 || !pr_outs[0] ||
          pr_outs[0]->tensor.type != gated4d_val->tensor.type ||
          pr_outs[0]->tensor.shape != target_out_shape) {
        continue;
      }
      post_reshape = m_cons[0];
      final_out = pr_outs[0];
    } else if (!graph->IsGraphOutput(mean_out_val->id)) {
      // Even when seq_len == 1, ConvertReduce with keep_dims=false may append
      // a no-op reshape BHWC(1, 1, 1, D) -> BHWC(1, 1, 1, D). Absorb it.
      const auto m_cons = graph->FindConsumers(mean_out_val->id);
      if (m_cons.size() == 1 && m_cons[0] &&
          m_cons[0]->operation.type == reshape_op) {
        const auto pr_outs = graph->FindOutputs(m_cons[0]->id);
        if (pr_outs.size() == 1 && pr_outs[0] &&
            pr_outs[0]->tensor.type == gated4d_val->tensor.type &&
            pr_outs[0]->tensor.shape == target_out_shape) {
          post_reshape = m_cons[0];
          final_out = pr_outs[0];
        }
      }
    }

    ::ml_drift::Node* pre_reshape = graph->FindProducer(gated4d_val->id);
    if (!pre_reshape || pre_reshape->operation.type != reshape_op) continue;
    const auto pr_ins = graph->FindInputs(pre_reshape->id);
    if (pr_ins.size() != 1 || !pr_ins[0] ||
        pr_ins[0]->tensor.type != gated4d_val->tensor.type ||
        pr_ins[0]->tensor.shape !=
            ::ml_drift::BHWC(1, 1, seq_len, hc_count * d) ||
        graph->IsGraphOutput(pr_ins[0]->id) ||
        graph->FindConsumers(pr_ins[0]->id).size() != 1) {
      continue;
    }
    ::ml_drift::Value* gated_val = pr_ins[0];

    ::ml_drift::Node* mul = graph->FindProducer(gated_val->id);
    if (!mul || mul->operation.type != mul_op) continue;
    const auto mul_ins = graph->FindInputs(mul->id);
    if (mul_ins.size() != 2) continue;

    ::ml_drift::Node* sig = nullptr;
    ::ml_drift::Value* sig_val = nullptr;
    ::ml_drift::Value* up_val = nullptr;
    ::ml_drift::Value* normed_val = nullptr;
    for (int side = 0; side < 2; ++side) {
      ::ml_drift::Value* cand_sig_val = mul_ins[side];
      ::ml_drift::Value* other_val = mul_ins[1 - side];
      if (!cand_sig_val || !other_val ||
          graph->IsGraphOutput(cand_sig_val->id) ||
          graph->FindConsumers(cand_sig_val->id).size() != 1) {
        continue;
      }
      ::ml_drift::Node* cand_sig = graph->FindProducer(cand_sig_val->id);
      if (!cand_sig || cand_sig->operation.type != sigmoid_op) continue;
      const auto s_ins = graph->FindInputs(cand_sig->id);
      if (s_ins.size() != 1 || !s_ins[0] ||
          s_ins[0]->tensor.type != gated4d_val->tensor.type ||
          s_ins[0]->tensor.shape != gated_val->tensor.shape ||
          other_val->tensor.type != gated4d_val->tensor.type ||
          other_val->tensor.shape != gated_val->tensor.shape) {
        continue;
      }
      sig = cand_sig;
      sig_val = cand_sig_val;
      up_val = s_ins[0];
      normed_val = other_val;
      break;
    }
    if (!sig) continue;

    const ::ml_drift::NodeId insert_after =
        post_reshape ? post_reshape->id : mean->id;
    ::ml_drift::Node* fused = nullptr;
    ABSL_RETURN_IF_ERROR(graph->InsertNodeAfter(insert_after, &fused));
    fused->operation.type = kHcMixMeanType;
    fused->operation.attributes = HcAttributes{.hc_count = hc_count};
    graph->AddConsumer(fused->id, up_val->id);
    graph->AddConsumer(fused->id, normed_val->id);
    graph->SetProducer(fused->id, final_out->id);

    if (post_reshape) {
      ABSL_RETURN_IF_ERROR(graph->DeleteNode(post_reshape->id));
    }
    ABSL_RETURN_IF_ERROR(graph->DeleteNode(mean->id));
    if (post_reshape) {
      ABSL_RETURN_IF_ERROR(graph->DeleteValue(mean_out_val->id));
    }
    ABSL_RETURN_IF_ERROR(graph->DeleteNode(pre_reshape->id));
    ABSL_RETURN_IF_ERROR(graph->DeleteValue(gated4d_val->id));
    ABSL_RETURN_IF_ERROR(graph->DeleteNode(mul->id));
    ABSL_RETURN_IF_ERROR(graph->DeleteValue(gated_val->id));
    ABSL_RETURN_IF_ERROR(graph->DeleteNode(sig->id));
    ABSL_RETURN_IF_ERROR(graph->DeleteValue(sig_val->id));
    ++(*count_out);
  }
  return absl::OkStatus();
}

absl::Status FuseHcInjectAddGraph(::ml_drift::GraphFloat32* graph,
                                  int* count_out) {
  const std::string add_op = ToString(::ml_drift::OperationType::kAdd);
  const std::string mul_op = ToString(::ml_drift::OperationType::kMul);
  const std::string reshape_op = ToString(::ml_drift::OperationType::kReshape);
  const std::string sigmoid_op = ToString(::ml_drift::OperationType::kSigmoid);
  const std::string slice_op = ToString(::ml_drift::OperationType::kSlice);

  std::vector<::ml_drift::NodeId> add_ids;
  for (::ml_drift::Node* node : graph->nodes()) {
    if (node && node->operation.type == add_op) {
      add_ids.push_back(node->id);
    }
  }

  for (::ml_drift::NodeId add_id : add_ids) {
    ::ml_drift::Node* add = graph->GetNode(add_id);
    if (!add || add->operation.type != add_op) continue;
    const auto add_ins = graph->FindInputs(add_id);
    const auto add_outs = graph->FindOutputs(add_id);
    if (add_ins.size() != 2 || add_outs.size() != 1 || !add_outs[0]) continue;
    ::ml_drift::Value* h_next_val = add_outs[0];
    const ::ml_drift::DataType dtype = h_next_val->tensor.type;
    if (!IsFloatDataType(dtype)) continue;
    const ::ml_drift::BHWC h_shape = h_next_val->tensor.shape;
    const int seq_len = h_shape.b;
    const int hc_count = h_shape.w;
    const int d = h_shape.c;
    if (h_shape.h != 1 || hc_count <= 1 || d <= 0 || d % 4 != 0) continue;

    bool matched = false;
    for (int add_side = 0; add_side < 2 && !matched; ++add_side) {
      ::ml_drift::Value* h_val = add_ins[add_side];
      ::ml_drift::Value* scaled_val = add_ins[1 - add_side];
      if (!h_val || !scaled_val || h_val->tensor.type != dtype ||
          h_val->tensor.shape != h_shape || scaled_val->tensor.type != dtype ||
          scaled_val->tensor.shape != h_shape ||
          graph->IsGraphOutput(scaled_val->id) ||
          graph->FindConsumers(scaled_val->id).size() != 1) {
        continue;
      }
      ::ml_drift::Node* mul = graph->FindProducer(scaled_val->id);
      if (!mul || mul->operation.type != mul_op) continue;
      const auto mul_ins = graph->FindInputs(mul->id);
      if (mul_ins.size() != 2) continue;

      for (int mul_side = 0; mul_side < 2 && !matched; ++mul_side) {
        ::ml_drift::Value* sub_in_val = mul_ins[mul_side];
        ::ml_drift::Value* inj3d_val = mul_ins[1 - mul_side];
        if (!sub_in_val || !inj3d_val || sub_in_val->tensor.type != dtype ||
            inj3d_val->tensor.type != dtype ||
            sub_in_val->tensor.shape != ::ml_drift::BHWC(seq_len, 1, 1, d) ||
            inj3d_val->tensor.shape !=
                ::ml_drift::BHWC(seq_len, 1, hc_count, 1) ||
            graph->IsGraphOutput(inj3d_val->id) ||
            graph->FindConsumers(inj3d_val->id).size() != 1) {
          continue;
        }

        // Optional reshape on sub_out from BHWC(1, 1, S, D) -> BHWC(S, 1, 1, D)
        // (present in prefill when S > 1).
        ::ml_drift::Value* sub_val = sub_in_val;
        ::ml_drift::Node* sub_reshape = nullptr;
        if (seq_len > 1) {
          if (graph->IsGraphOutput(sub_in_val->id) ||
              graph->FindConsumers(sub_in_val->id).size() != 1) {
            continue;
          }
          sub_reshape = graph->FindProducer(sub_in_val->id);
          if (!sub_reshape || sub_reshape->operation.type != reshape_op) {
            continue;
          }
          const auto sr_ins = graph->FindInputs(sub_reshape->id);
          if (sr_ins.size() != 1 || !sr_ins[0] ||
              sr_ins[0]->tensor.type != dtype ||
              sr_ins[0]->tensor.shape != ::ml_drift::BHWC(1, 1, seq_len, d)) {
            continue;
          }
          sub_val = sr_ins[0];
        }

        // Backtrack inject gate:
        //   slice(di, off, hc) -> [scalar mul(scale)] -> sigmoid ->
        //   scalar mul(gate_scale) -> reshape(S, 1, hc, 1)
        ::ml_drift::Node* inj_reshape = graph->FindProducer(inj3d_val->id);
        if (!inj_reshape || inj_reshape->operation.type != reshape_op) continue;
        const auto ir_ins = graph->FindInputs(inj_reshape->id);
        if (ir_ins.size() != 1 || !ir_ins[0] ||
            ir_ins[0]->tensor.type != dtype ||
            ir_ins[0]->tensor.shape !=
                ::ml_drift::BHWC(1, 1, seq_len, hc_count) ||
            graph->IsGraphOutput(ir_ins[0]->id) ||
            graph->FindConsumers(ir_ins[0]->id).size() != 1) {
          continue;
        }
        ::ml_drift::Value* inj_w_val = ir_ins[0];

        ::ml_drift::Node* gate_mul = graph->FindProducer(inj_w_val->id);
        float gate_scale = 2.0f;
        if (!gate_mul || gate_mul->operation.type != mul_op ||
            !ExtractScalarParam(gate_mul->operation.attributes, &gate_scale)) {
          continue;
        }
        const auto gm_ins = graph->FindInputs(gate_mul->id);
        if (gm_ins.size() != 1 || !gm_ins[0] ||
            gm_ins[0]->tensor.type != dtype ||
            gm_ins[0]->tensor.shape != inj_w_val->tensor.shape ||
            graph->IsGraphOutput(gm_ins[0]->id) ||
            graph->FindConsumers(gm_ins[0]->id).size() != 1) {
          continue;
        }
        ::ml_drift::Value* inj_sig_val = gm_ins[0];

        ::ml_drift::Node* sig = graph->FindProducer(inj_sig_val->id);
        if (!sig || sig->operation.type != sigmoid_op) continue;
        const auto s_ins = graph->FindInputs(sig->id);
        if (s_ins.size() != 1 || !s_ins[0] || s_ins[0]->tensor.type != dtype ||
            s_ins[0]->tensor.shape != inj_w_val->tensor.shape) {
          continue;
        }
        ::ml_drift::Value* inj_logit_val = s_ins[0];

        // Optional scalar pre-sigmoid scale and/or slice from fused
        // down_inject.
        ::ml_drift::Value* inject_src_val = inj_logit_val;
        float logit_scale = 1.0f;
        int inject_offset = 0;
        ::ml_drift::Node* pre_scale_node = nullptr;
        ::ml_drift::Value* pre_scale_val = nullptr;
        ::ml_drift::Node* slice_node = nullptr;

        if (!graph->IsGraphOutput(inj_logit_val->id) &&
            graph->FindConsumers(inj_logit_val->id).size() == 1) {
          ::ml_drift::Node* prod = graph->FindProducer(inj_logit_val->id);
          if (prod && prod->operation.type == mul_op) {
            const auto p_ins = graph->FindInputs(prod->id);
            float ls = 1.0f;
            if (p_ins.size() == 1 && p_ins[0] &&
                p_ins[0]->tensor.type == dtype &&
                p_ins[0]->tensor.shape == inj_logit_val->tensor.shape &&
                ExtractScalarParam(prod->operation.attributes, &ls)) {
              logit_scale = ls;
              pre_scale_node = prod;
              pre_scale_val = p_ins[0];
              inject_src_val = p_ins[0];
              if (!graph->IsGraphOutput(inject_src_val->id) &&
                  graph->FindConsumers(inject_src_val->id).size() == 1) {
                prod = graph->FindProducer(inject_src_val->id);
              } else {
                prod = nullptr;
              }
            }
          }
          if (prod && prod->operation.type == slice_op) {
            const auto sl_ins = graph->FindInputs(prod->id);
            int start_c = 0;
            int size_c = 0;
            if (sl_ins.size() == 1 && sl_ins[0] &&
                sl_ins[0]->tensor.type == dtype &&
                sl_ins[0]->tensor.shape.b == 1 &&
                sl_ins[0]->tensor.shape.h == 1 &&
                sl_ins[0]->tensor.shape.w == seq_len &&
                ExtractChannelSlice(prod->operation.attributes,
                                    sl_ins[0]->tensor.shape, &start_c,
                                    &size_c) &&
                size_c == hc_count) {
              slice_node = prod;
              inject_offset = start_c;
              inject_src_val = sl_ins[0];
            }
          }
        }

        // Insert at `add`'s position so the fused op is strictly after `h`,
        // `sub_val`, and `inject_src_val`.
        ::ml_drift::Node* fused = nullptr;
        ABSL_RETURN_IF_ERROR(graph->InsertNodeAfter(add->id, &fused));
        fused->operation.type = kHcInjectAddType;
        fused->operation.attributes = HcAttributes{
            .hc_count = hc_count,
            .scale = logit_scale,
            .inject_offset = inject_offset,
            .gate_scale = gate_scale,
        };
        graph->AddConsumer(fused->id, h_val->id);
        graph->AddConsumer(fused->id, sub_val->id);
        graph->AddConsumer(fused->id, inject_src_val->id);
        graph->SetProducer(fused->id, h_next_val->id);

        ABSL_RETURN_IF_ERROR(graph->DeleteNode(add->id));
        ABSL_RETURN_IF_ERROR(graph->DeleteNode(mul->id));
        ABSL_RETURN_IF_ERROR(graph->DeleteValue(scaled_val->id));
        if (sub_reshape) {
          ABSL_RETURN_IF_ERROR(graph->DeleteNode(sub_reshape->id));
          ABSL_RETURN_IF_ERROR(graph->DeleteValue(sub_in_val->id));
        }
        ABSL_RETURN_IF_ERROR(graph->DeleteNode(inj_reshape->id));
        ABSL_RETURN_IF_ERROR(graph->DeleteValue(inj3d_val->id));
        ABSL_RETURN_IF_ERROR(graph->DeleteNode(gate_mul->id));
        ABSL_RETURN_IF_ERROR(graph->DeleteValue(inj_w_val->id));
        ABSL_RETURN_IF_ERROR(graph->DeleteNode(sig->id));
        ABSL_RETURN_IF_ERROR(graph->DeleteValue(inj_sig_val->id));
        if (pre_scale_node) {
          ABSL_RETURN_IF_ERROR(graph->DeleteNode(pre_scale_node->id));
          ABSL_RETURN_IF_ERROR(graph->DeleteValue(inj_logit_val->id));
        }
        if (slice_node) {
          ABSL_RETURN_IF_ERROR(graph->DeleteNode(slice_node->id));
          ABSL_RETURN_IF_ERROR(graph->DeleteValue(
              pre_scale_node ? pre_scale_val->id : inj_logit_val->id));
        }
        ++(*count_out);
        matched = true;
      }
    }
  }
  return absl::OkStatus();
}

absl::Status FuseHcInjectAddNormGraph(::ml_drift::GraphFloat32* graph,
                                      int* count_out) {
  std::vector<::ml_drift::NodeId> inject_ids;
  for (::ml_drift::Node* node : graph->nodes()) {
    if (node && node->operation.type == kHcInjectAddType) {
      inject_ids.push_back(node->id);
    }
  }

  for (::ml_drift::NodeId inj_id : inject_ids) {
    ::ml_drift::Node* inj = graph->GetNode(inj_id);
    if (!inj || inj->operation.type != kHcInjectAddType) continue;
    const auto inj_outs = graph->FindOutputs(inj_id);
    if (inj_outs.size() != 1 || !inj_outs[0]) continue;
    ::ml_drift::Value* h_next_val = inj_outs[0];

    ::ml_drift::Node* norm = nullptr;
    for (::ml_drift::Node* cons : graph->FindConsumers(h_next_val->id)) {
      if (cons && cons->operation.type == kHcNormType) {
        norm = cons;
        break;
      }
    }
    if (!norm) continue;
    const auto norm_ins = graph->FindInputs(norm->id);
    const auto norm_outs = graph->FindOutputs(norm->id);
    if (norm_ins.size() != 1 || norm_ins[0]->id != h_next_val->id ||
        norm_outs.size() != 1 || !norm_outs[0]) {
      continue;
    }
    const auto& inj_attr =
        std::any_cast<const HcAttributes&>(inj->operation.attributes);
    const auto& norm_attr =
        std::any_cast<const HcAttributes&>(norm->operation.attributes);
    if (inj_attr.hc_count != norm_attr.hc_count) continue;

    ::ml_drift::Value* normed_val = norm_outs[0];
    HcAttributes combined = inj_attr;
    combined.epsilon = norm_attr.epsilon;
    combined.weight = norm_attr.weight;

    // Update `inj` in-place to `odml.hc_inject_add_norm` producing
    // `{h_next_val, normed_val}` and delete `norm`.
    inj->operation.type = kHcInjectAddNormType;
    inj->operation.attributes = std::move(combined);
    graph->SetProducer(inj->id, normed_val->id);
    ABSL_RETURN_IF_ERROR(graph->DeleteNode(norm->id));
    ++(*count_out);
  }
  return absl::OkStatus();
}

// ============================================================================
// IrModel fusion passes
// ============================================================================

absl::Status FuseHcNormIr(::ml_drift::ir::IrModel* model, int* count_out) {
  const std::string rms_op = ToString(::ml_drift::OperationType::kRmsNorm);
  const std::string reshape_op = ToString(::ml_drift::OperationType::kReshape);
  const std::string mul_op = ToString(::ml_drift::OperationType::kMul);

  std::vector<::ml_drift::ir::IrOpId> rms_ids;
  for (const auto& op_ptr : model->ops()) {
    if (op_ptr && op_ptr->name == rms_op) {
      rms_ids.push_back(op_ptr->id);
    }
  }

  for (::ml_drift::ir::IrOpId rms_id : rms_ids) {
    const ::ml_drift::ir::IrOp* rms = model->op(rms_id);
    if (!rms || rms->name != rms_op ||
        rms->attr.type() != typeid(::ml_drift::RmsNormAttributes) ||
        rms->inputs.size() != 1 || rms->outputs.size() != 1) {
      continue;
    }
    const auto& rms_attr =
        std::any_cast<const ::ml_drift::RmsNormAttributes&>(rms->attr);
    if (rms_attr.bias.has_value()) continue;

    const ::ml_drift::ir::IrTensorId h_id = rms->inputs[0];
    const ::ml_drift::ir::IrTensorId h_rms_id = rms->outputs[0];
    const auto* h_t = model->tensor(h_id);
    const auto* h_rms_t = model->tensor(h_rms_id);
    if (!h_t || !h_rms_t || !IsFloatDataType(h_t->desc.GetDataType()) ||
        h_rms_t->desc.GetDataType() != h_t->desc.GetDataType()) {
      continue;
    }
    const ::ml_drift::DataType dtype = h_t->desc.GetDataType();
    const ::ml_drift::BHWC h_shape = h_t->desc.GetBHWCShape();
    const int seq_len = h_shape.b;
    const int hc_count = h_shape.w;
    const int d = h_shape.c;
    if (h_shape.h != 1 || hc_count <= 1 || d <= 0 || d % 4 != 0) continue;
    if (model->IsGraphOutput(h_rms_id)) continue;

    const auto rms_cons = model->FindConsumers(h_rms_id);
    if (rms_cons.size() != 1) continue;
    const ::ml_drift::ir::IrOp* r1 = rms_cons[0];
    if (!r1 || r1->name != reshape_op || r1->outputs.size() != 1) continue;
    const ::ml_drift::ir::IrTensorId r1_out_id = r1->outputs[0];
    const auto* r1_t = model->tensor(r1_out_id);
    if (!r1_t || r1_t->desc.GetDataType() != dtype ||
        r1_t->desc.GetBHWCShape() !=
            ::ml_drift::BHWC(seq_len, 1, 1, hc_count * d) ||
        model->IsGraphOutput(r1_out_id)) {
      continue;
    }

    const auto r1_cons = model->FindConsumers(r1_out_id);
    if (r1_cons.size() != 1) continue;
    const ::ml_drift::ir::IrOp* mul = r1_cons[0];
    if (!mul || mul->name != mul_op || mul->inputs.size() != 1 ||
        mul->inputs[0] != r1_out_id || mul->outputs.size() != 1) {
      continue;
    }
    const ::ml_drift::ir::IrTensorId mul_out_id = mul->outputs[0];
    const auto* mul_t = model->tensor(mul_out_id);
    if (!mul_t || mul_t->desc.GetDataType() != dtype ||
        mul_t->desc.GetBHWCShape() !=
            ::ml_drift::BHWC(seq_len, 1, 1, hc_count * d)) {
      continue;
    }
    std::vector<float> mul_weights;
    if (!ExtractChannelWeightParam(mul->attr, hc_count * d, &mul_weights)) {
      continue;
    }

    bool has_r2 = false;
    ::ml_drift::ir::IrOpId r2_id = 0;
    ::ml_drift::ir::IrTensorId normed_id = mul_out_id;
    const ::ml_drift::BHWC target_shape(1, 1, seq_len, hc_count * d);
    if (mul_t->desc.GetBHWCShape() != target_shape) {
      if (model->IsGraphOutput(mul_out_id)) continue;
      const auto mul_cons = model->FindConsumers(mul_out_id);
      if (mul_cons.size() != 1) continue;
      const ::ml_drift::ir::IrOp* r2 = mul_cons[0];
      if (!r2 || r2->name != reshape_op || r2->outputs.size() != 1) continue;
      const auto* normed_t = model->tensor(r2->outputs[0]);
      if (!normed_t || normed_t->desc.GetDataType() != dtype ||
          normed_t->desc.GetBHWCShape() != target_shape) {
        continue;
      }
      has_r2 = true;
      r2_id = r2->id;
      normed_id = r2->outputs[0];
    } else if (!model->IsGraphOutput(mul_out_id)) {
      const auto mul_cons = model->FindConsumers(mul_out_id);
      if (mul_cons.size() == 1 && mul_cons[0] &&
          mul_cons[0]->name == reshape_op && mul_cons[0]->outputs.size() == 1) {
        const auto* normed_t = model->tensor(mul_cons[0]->outputs[0]);
        if (normed_t && normed_t->desc.GetDataType() == dtype &&
            normed_t->desc.GetBHWCShape() == target_shape) {
          has_r2 = true;
          r2_id = mul_cons[0]->id;
          normed_id = mul_cons[0]->outputs[0];
        }
      }
    }

    std::vector<float> eff_weight(hc_count * d);
    if (rms_attr.scale.has_value()) {
      if (static_cast<int>(rms_attr.scale->data.size()) != d) continue;
      for (int c = 0; c < hc_count; ++c) {
        for (int i = 0; i < d; ++i) {
          eff_weight[c * d + i] =
              rms_attr.scale->data[i] * mul_weights[c * d + i];
        }
      }
    } else {
      eff_weight = std::move(mul_weights);
    }

    const ::ml_drift::ir::IrOpId r1_id = r1->id;
    const ::ml_drift::ir::IrOpId mul_id = mul->id;

    // Reuse `rms` in-place.
    ::ml_drift::ir::IrOp* fused = model->ops()[rms_id].get();
    fused->name = kHcNormType;
    fused->attr = HcAttributes{
        .hc_count = hc_count,
        .epsilon = rms_attr.epsilon,
        .weight = std::move(eff_weight),
    };
    fused->outputs.clear();
    if (auto* t_mut = model->GetMutableTensor(h_rms_id)) {
      t_mut->producer.reset();
    }
    model->SetProducer(normed_id, rms_id);

    if (has_r2) {
      ABSL_RETURN_IF_ERROR(model->RemoveOp(r2_id));
    }
    ABSL_RETURN_IF_ERROR(model->RemoveOp(mul_id));
    ABSL_RETURN_IF_ERROR(model->RemoveOp(r1_id));
    ++(*count_out);
  }
  return absl::OkStatus();
}

absl::Status FuseHcScaledSwishSliceIr(::ml_drift::ir::IrModel* model,
                                      int* count_out) {
  const std::string slice_op = ToString(::ml_drift::OperationType::kSlice);
  const std::string sigmoid_op = ToString(::ml_drift::OperationType::kSigmoid);
  const std::string mul_op = ToString(::ml_drift::OperationType::kMul);

  std::vector<::ml_drift::ir::IrOpId> sig_ids;
  for (const auto& op_ptr : model->ops()) {
    if (op_ptr && op_ptr->name == sigmoid_op) {
      sig_ids.push_back(op_ptr->id);
    }
  }

  for (::ml_drift::ir::IrOpId sig_id : sig_ids) {
    const ::ml_drift::ir::IrOp* sig = model->op(sig_id);
    if (!sig || sig->name != sigmoid_op || sig->inputs.size() != 1 ||
        sig->outputs.size() != 1) {
      continue;
    }
    const ::ml_drift::ir::IrTensorId x_id = sig->inputs[0];
    const ::ml_drift::ir::IrTensorId sig_out_id = sig->outputs[0];
    const auto* x_t = model->tensor(x_id);
    const auto* sig_t = model->tensor(sig_out_id);
    if (!x_t || !sig_t || !IsFloatDataType(x_t->desc.GetDataType()) ||
        sig_t->desc.GetDataType() != x_t->desc.GetDataType() ||
        model->IsGraphOutput(sig_out_id)) {
      continue;
    }
    const ::ml_drift::DataType dtype = x_t->desc.GetDataType();
    const ::ml_drift::BHWC x_shape = x_t->desc.GetBHWCShape();
    if (x_shape.b != 1 || x_shape.h != 1 || x_shape.c <= 0 ||
        x_shape.c % 4 != 0) {
      continue;
    }

    const auto sig_cons = model->FindConsumers(sig_out_id);
    if (sig_cons.size() != 1) continue;
    const ::ml_drift::ir::IrOp* mul = sig_cons[0];
    if (!mul || mul->name != mul_op || mul->inputs.size() != 2 ||
        mul->outputs.size() != 1) {
      continue;
    }
    const bool is_silu =
        (mul->inputs[0] == x_id && mul->inputs[1] == sig_out_id) ||
        (mul->inputs[1] == x_id && mul->inputs[0] == sig_out_id);
    if (!is_silu) continue;
    const ::ml_drift::ir::IrTensorId out_id = mul->outputs[0];
    const auto* out_t = model->tensor(out_id);
    if (!out_t || out_t->desc.GetDataType() != dtype ||
        out_t->desc.GetBHWCShape() != x_shape) {
      continue;
    }

    ::ml_drift::ir::IrTensorId src_id = x_id;
    float scale = 1.0f;
    bool has_scale = false;
    ::ml_drift::ir::IrOpId scale_id = 0;
    bool has_slice = false;
    ::ml_drift::ir::IrOpId slice_id = 0;

    const auto x_cons = model->FindConsumers(x_id);
    const bool x_only_silu =
        !model->IsGraphOutput(x_id) && x_cons.size() == 2 &&
        ((x_cons[0]->id == sig->id && x_cons[1]->id == mul->id) ||
         (x_cons[1]->id == sig->id && x_cons[0]->id == mul->id));
    if (x_only_silu) {
      ::ml_drift::ir::IrTensorId cur_id = x_id;
      const ::ml_drift::ir::IrOp* prod = model->FindProducer(cur_id);
      if (prod && prod->name == mul_op && prod->inputs.size() == 1) {
        const auto* p_in_t = model->tensor(prod->inputs[0]);
        float s_val = 1.0f;
        if (p_in_t && p_in_t->desc.GetDataType() == dtype &&
            p_in_t->desc.GetBHWCShape() == x_shape &&
            ExtractScalarParam(prod->attr, &s_val)) {
          scale = s_val;
          has_scale = true;
          scale_id = prod->id;
          cur_id = prod->inputs[0];
          if (!model->IsGraphOutput(cur_id) &&
              model->FindConsumers(cur_id).size() == 1) {
            prod = model->FindProducer(cur_id);
          } else {
            prod = nullptr;
          }
        }
      }
      if (prod && prod->name == slice_op && prod->inputs.size() == 1) {
        const auto* s_in_t = model->tensor(prod->inputs[0]);
        int start_c = 0;
        int size_c = 0;
        if (s_in_t && s_in_t->desc.GetDataType() == dtype &&
            s_in_t->desc.GetBHWCShape().b == 1 &&
            s_in_t->desc.GetBHWCShape().h == 1 &&
            s_in_t->desc.GetBHWCShape().w == x_shape.w &&
            ExtractChannelSlice(prod->attr, s_in_t->desc.GetBHWCShape(),
                                &start_c, &size_c) &&
            start_c == 0 && size_c == x_shape.c) {
          has_slice = true;
          slice_id = prod->id;
          cur_id = prod->inputs[0];
        }
      }
      src_id = cur_id;
    }

    const ::ml_drift::ir::IrOpId mul_id = mul->id;
    // Reuse `mul` in-place (it is strictly after `src_id`).
    ::ml_drift::ir::IrOp* fused = model->ops()[mul_id].get();
    fused->name = kHcScaledSwishSliceType;
    fused->attr = HcAttributes{.size = x_shape.c, .scale = scale};
    // Detach old inputs (`x_id`, `sig_out_id`) from `mul_id`.
    for (::ml_drift::ir::IrTensorId old_in : fused->inputs) {
      if (auto* t_mut = model->GetMutableTensor(old_in)) {
        t_mut->consumers.erase(mul_id);
      }
    }
    fused->inputs.clear();
    model->AddConsumer(src_id, mul_id);

    ABSL_RETURN_IF_ERROR(model->RemoveOp(sig_id));
    if (has_scale) {
      ABSL_RETURN_IF_ERROR(model->RemoveOp(scale_id));
    }
    if (has_slice) {
      ABSL_RETURN_IF_ERROR(model->RemoveOp(slice_id));
    }
    ++(*count_out);
  }
  return absl::OkStatus();
}

absl::Status FuseHcMixMeanIr(::ml_drift::ir::IrModel* model, int* count_out) {
  const std::string mean_op = ToString(::ml_drift::OperationType::kMean);
  const std::string reshape_op = ToString(::ml_drift::OperationType::kReshape);
  const std::string mul_op = ToString(::ml_drift::OperationType::kMul);
  const std::string sigmoid_op = ToString(::ml_drift::OperationType::kSigmoid);

  std::vector<::ml_drift::ir::IrOpId> mean_ids;
  for (const auto& op_ptr : model->ops()) {
    if (op_ptr && op_ptr->name == mean_op) {
      mean_ids.push_back(op_ptr->id);
    }
  }

  for (::ml_drift::ir::IrOpId mean_id : mean_ids) {
    const ::ml_drift::ir::IrOp* mean = model->op(mean_id);
    if (!mean || mean->name != mean_op || !IsWidthReduce(mean->attr) ||
        mean->inputs.size() != 1 || mean->outputs.size() != 1) {
      continue;
    }
    const ::ml_drift::ir::IrTensorId g4_id = mean->inputs[0];
    const ::ml_drift::ir::IrTensorId mean_out_id = mean->outputs[0];
    const auto* g4_t = model->tensor(g4_id);
    const auto* mean_out_t = model->tensor(mean_out_id);
    if (!g4_t || !mean_out_t || !IsFloatDataType(g4_t->desc.GetDataType()) ||
        mean_out_t->desc.GetDataType() != g4_t->desc.GetDataType() ||
        model->IsGraphOutput(g4_id) ||
        model->FindConsumers(g4_id).size() != 1) {
      continue;
    }
    const ::ml_drift::DataType dtype = g4_t->desc.GetDataType();
    const ::ml_drift::BHWC g4_shape = g4_t->desc.GetBHWCShape();
    const int seq_len = g4_shape.h;
    const int hc_count = g4_shape.w;
    const int d = g4_shape.c;
    if (g4_shape.b != 1 || hc_count <= 1 || d <= 0 || d % 4 != 0) continue;

    bool has_post_reshape = false;
    ::ml_drift::ir::IrOpId post_reshape_id = 0;
    ::ml_drift::ir::IrTensorId final_out_id = mean_out_id;
    const ::ml_drift::BHWC target_out_shape(1, 1, seq_len, d);

    if (mean_out_t->desc.GetBHWCShape() != target_out_shape) {
      if (mean_out_t->desc.GetBHWCShape() !=
              ::ml_drift::BHWC(1, seq_len, 1, d) ||
          model->IsGraphOutput(mean_out_id)) {
        continue;
      }
      const auto m_cons = model->FindConsumers(mean_out_id);
      if (m_cons.size() != 1 || !m_cons[0] || m_cons[0]->name != reshape_op ||
          m_cons[0]->outputs.size() != 1) {
        continue;
      }
      const auto* pr_t = model->tensor(m_cons[0]->outputs[0]);
      if (!pr_t || pr_t->desc.GetDataType() != dtype ||
          pr_t->desc.GetBHWCShape() != target_out_shape) {
        continue;
      }
      has_post_reshape = true;
      post_reshape_id = m_cons[0]->id;
      final_out_id = m_cons[0]->outputs[0];
    } else if (!model->IsGraphOutput(mean_out_id)) {
      const auto m_cons = model->FindConsumers(mean_out_id);
      if (m_cons.size() == 1 && m_cons[0] && m_cons[0]->name == reshape_op &&
          m_cons[0]->outputs.size() == 1) {
        const auto* pr_t = model->tensor(m_cons[0]->outputs[0]);
        if (pr_t && pr_t->desc.GetDataType() == dtype &&
            pr_t->desc.GetBHWCShape() == target_out_shape) {
          has_post_reshape = true;
          post_reshape_id = m_cons[0]->id;
          final_out_id = m_cons[0]->outputs[0];
        }
      }
    }

    const ::ml_drift::ir::IrOp* pre_reshape = model->FindProducer(g4_id);
    if (!pre_reshape || pre_reshape->name != reshape_op ||
        pre_reshape->inputs.size() != 1) {
      continue;
    }
    const ::ml_drift::ir::IrTensorId gated_id = pre_reshape->inputs[0];
    const auto* gated_t = model->tensor(gated_id);
    if (!gated_t || gated_t->desc.GetDataType() != dtype ||
        gated_t->desc.GetBHWCShape() !=
            ::ml_drift::BHWC(1, 1, seq_len, hc_count * d) ||
        model->IsGraphOutput(gated_id) ||
        model->FindConsumers(gated_id).size() != 1) {
      continue;
    }

    const ::ml_drift::ir::IrOp* mul = model->FindProducer(gated_id);
    if (!mul || mul->name != mul_op || mul->inputs.size() != 2) continue;

    bool found_sig = false;
    ::ml_drift::ir::IrOpId sig_id = 0;
    ::ml_drift::ir::IrTensorId up_id = 0;
    ::ml_drift::ir::IrTensorId normed_id = 0;
    for (int side = 0; side < 2; ++side) {
      const ::ml_drift::ir::IrTensorId cand_sig_out = mul->inputs[side];
      const ::ml_drift::ir::IrTensorId other_id = mul->inputs[1 - side];
      if (model->IsGraphOutput(cand_sig_out) ||
          model->FindConsumers(cand_sig_out).size() != 1) {
        continue;
      }
      const ::ml_drift::ir::IrOp* cand_sig = model->FindProducer(cand_sig_out);
      if (!cand_sig || cand_sig->name != sigmoid_op ||
          cand_sig->inputs.size() != 1) {
        continue;
      }
      const auto* up_t = model->tensor(cand_sig->inputs[0]);
      const auto* other_t = model->tensor(other_id);
      if (!up_t || !other_t || up_t->desc.GetDataType() != dtype ||
          other_t->desc.GetDataType() != dtype ||
          up_t->desc.GetBHWCShape() != gated_t->desc.GetBHWCShape() ||
          other_t->desc.GetBHWCShape() != gated_t->desc.GetBHWCShape()) {
        continue;
      }
      found_sig = true;
      sig_id = cand_sig->id;
      up_id = cand_sig->inputs[0];
      normed_id = other_id;
      break;
    }
    if (!found_sig) continue;

    const ::ml_drift::ir::IrOpId pre_reshape_id = pre_reshape->id;
    const ::ml_drift::ir::IrOpId mul_id = mul->id;
    const ::ml_drift::ir::IrOpId anchor_id =
        has_post_reshape ? post_reshape_id : mean_id;

    // Reuse `anchor_id` in-place.
    ::ml_drift::ir::IrOp* fused = model->ops()[anchor_id].get();
    fused->name = kHcMixMeanType;
    fused->attr = HcAttributes{.hc_count = hc_count};
    for (::ml_drift::ir::IrTensorId old_in : fused->inputs) {
      if (auto* t_mut = model->GetMutableTensor(old_in)) {
        t_mut->consumers.erase(anchor_id);
      }
    }
    fused->inputs.clear();
    model->AddConsumer(up_id, anchor_id);
    model->AddConsumer(normed_id, anchor_id);
    // `fused` already produces `final_out_id`.

    if (has_post_reshape) {
      ABSL_RETURN_IF_ERROR(model->RemoveOp(mean_id));
    }
    ABSL_RETURN_IF_ERROR(model->RemoveOp(pre_reshape_id));
    ABSL_RETURN_IF_ERROR(model->RemoveOp(mul_id));
    ABSL_RETURN_IF_ERROR(model->RemoveOp(sig_id));
    ++(*count_out);
  }
  return absl::OkStatus();
}

absl::Status FuseHcInjectAddIr(::ml_drift::ir::IrModel* model, int* count_out) {
  const std::string add_op = ToString(::ml_drift::OperationType::kAdd);
  const std::string mul_op = ToString(::ml_drift::OperationType::kMul);
  const std::string reshape_op = ToString(::ml_drift::OperationType::kReshape);
  const std::string sigmoid_op = ToString(::ml_drift::OperationType::kSigmoid);
  const std::string slice_op = ToString(::ml_drift::OperationType::kSlice);

  std::vector<::ml_drift::ir::IrOpId> add_ids;
  for (const auto& op_ptr : model->ops()) {
    if (op_ptr && op_ptr->name == add_op) {
      add_ids.push_back(op_ptr->id);
    }
  }

  for (::ml_drift::ir::IrOpId add_id : add_ids) {
    const ::ml_drift::ir::IrOp* add = model->op(add_id);
    if (!add || add->name != add_op || add->inputs.size() != 2 ||
        add->outputs.size() != 1) {
      continue;
    }
    const ::ml_drift::ir::IrTensorId h_next_id = add->outputs[0];
    const auto* h_next_t = model->tensor(h_next_id);
    if (!h_next_t || !IsFloatDataType(h_next_t->desc.GetDataType())) continue;
    const ::ml_drift::DataType dtype = h_next_t->desc.GetDataType();
    const ::ml_drift::BHWC h_shape = h_next_t->desc.GetBHWCShape();
    const int seq_len = h_shape.b;
    const int hc_count = h_shape.w;
    const int d = h_shape.c;
    if (h_shape.h != 1 || hc_count <= 1 || d <= 0 || d % 4 != 0) continue;

    bool matched = false;
    for (int add_side = 0; add_side < 2 && !matched; ++add_side) {
      const ::ml_drift::ir::IrTensorId h_id = add->inputs[add_side];
      const ::ml_drift::ir::IrTensorId scaled_id = add->inputs[1 - add_side];
      const auto* h_t = model->tensor(h_id);
      const auto* scaled_t = model->tensor(scaled_id);
      if (!h_t || !scaled_t || h_t->desc.GetDataType() != dtype ||
          h_t->desc.GetBHWCShape() != h_shape ||
          scaled_t->desc.GetDataType() != dtype ||
          scaled_t->desc.GetBHWCShape() != h_shape ||
          model->IsGraphOutput(scaled_id) ||
          model->FindConsumers(scaled_id).size() != 1) {
        continue;
      }
      const ::ml_drift::ir::IrOp* mul = model->FindProducer(scaled_id);
      if (!mul || mul->name != mul_op || mul->inputs.size() != 2) continue;

      for (int mul_side = 0; mul_side < 2 && !matched; ++mul_side) {
        const ::ml_drift::ir::IrTensorId sub_in_id = mul->inputs[mul_side];
        const ::ml_drift::ir::IrTensorId inj3d_id = mul->inputs[1 - mul_side];
        const auto* sub_in_t = model->tensor(sub_in_id);
        const auto* inj3d_t = model->tensor(inj3d_id);
        if (!sub_in_t || !inj3d_t || sub_in_t->desc.GetDataType() != dtype ||
            inj3d_t->desc.GetDataType() != dtype ||
            sub_in_t->desc.GetBHWCShape() !=
                ::ml_drift::BHWC(seq_len, 1, 1, d) ||
            inj3d_t->desc.GetBHWCShape() !=
                ::ml_drift::BHWC(seq_len, 1, hc_count, 1) ||
            model->IsGraphOutput(inj3d_id) ||
            model->FindConsumers(inj3d_id).size() != 1) {
          continue;
        }

        ::ml_drift::ir::IrTensorId sub_id = sub_in_id;
        bool has_sub_reshape = false;
        ::ml_drift::ir::IrOpId sub_reshape_id = 0;
        if (seq_len > 1) {
          if (model->IsGraphOutput(sub_in_id) ||
              model->FindConsumers(sub_in_id).size() != 1) {
            continue;
          }
          const ::ml_drift::ir::IrOp* sr = model->FindProducer(sub_in_id);
          if (!sr || sr->name != reshape_op || sr->inputs.size() != 1) continue;
          const auto* sr_in_t = model->tensor(sr->inputs[0]);
          if (!sr_in_t || sr_in_t->desc.GetDataType() != dtype ||
              sr_in_t->desc.GetBHWCShape() !=
                  ::ml_drift::BHWC(1, 1, seq_len, d)) {
            continue;
          }
          has_sub_reshape = true;
          sub_reshape_id = sr->id;
          sub_id = sr->inputs[0];
        }

        const ::ml_drift::ir::IrOp* inj_reshape = model->FindProducer(inj3d_id);
        if (!inj_reshape || inj_reshape->name != reshape_op ||
            inj_reshape->inputs.size() != 1) {
          continue;
        }
        const ::ml_drift::ir::IrTensorId inj_w_id = inj_reshape->inputs[0];
        const auto* inj_w_t = model->tensor(inj_w_id);
        if (!inj_w_t || inj_w_t->desc.GetDataType() != dtype ||
            inj_w_t->desc.GetBHWCShape() !=
                ::ml_drift::BHWC(1, 1, seq_len, hc_count) ||
            model->IsGraphOutput(inj_w_id) ||
            model->FindConsumers(inj_w_id).size() != 1) {
          continue;
        }

        const ::ml_drift::ir::IrOp* gate_mul = model->FindProducer(inj_w_id);
        float gate_scale = 2.0f;
        if (!gate_mul || gate_mul->name != mul_op ||
            gate_mul->inputs.size() != 1 ||
            !ExtractScalarParam(gate_mul->attr, &gate_scale)) {
          continue;
        }
        const ::ml_drift::ir::IrTensorId inj_sig_id = gate_mul->inputs[0];
        const auto* inj_sig_t = model->tensor(inj_sig_id);
        if (!inj_sig_t || inj_sig_t->desc.GetDataType() != dtype ||
            inj_sig_t->desc.GetBHWCShape() != inj_w_t->desc.GetBHWCShape() ||
            model->IsGraphOutput(inj_sig_id) ||
            model->FindConsumers(inj_sig_id).size() != 1) {
          continue;
        }

        const ::ml_drift::ir::IrOp* sig = model->FindProducer(inj_sig_id);
        if (!sig || sig->name != sigmoid_op || sig->inputs.size() != 1) {
          continue;
        }
        const ::ml_drift::ir::IrTensorId inj_logit_id = sig->inputs[0];
        const auto* inj_logit_t = model->tensor(inj_logit_id);
        if (!inj_logit_t || inj_logit_t->desc.GetDataType() != dtype ||
            inj_logit_t->desc.GetBHWCShape() != inj_w_t->desc.GetBHWCShape()) {
          continue;
        }

        ::ml_drift::ir::IrTensorId inject_src_id = inj_logit_id;
        float logit_scale = 1.0f;
        int inject_offset = 0;
        bool has_pre_scale = false;
        ::ml_drift::ir::IrOpId pre_scale_id = 0;
        bool has_slice = false;
        ::ml_drift::ir::IrOpId slice_id = 0;

        if (!model->IsGraphOutput(inj_logit_id) &&
            model->FindConsumers(inj_logit_id).size() == 1) {
          const ::ml_drift::ir::IrOp* prod = model->FindProducer(inj_logit_id);
          if (prod && prod->name == mul_op && prod->inputs.size() == 1) {
            const auto* p_in_t = model->tensor(prod->inputs[0]);
            float ls = 1.0f;
            if (p_in_t && p_in_t->desc.GetDataType() == dtype &&
                p_in_t->desc.GetBHWCShape() ==
                    inj_logit_t->desc.GetBHWCShape() &&
                ExtractScalarParam(prod->attr, &ls)) {
              logit_scale = ls;
              has_pre_scale = true;
              pre_scale_id = prod->id;
              inject_src_id = prod->inputs[0];
              if (!model->IsGraphOutput(inject_src_id) &&
                  model->FindConsumers(inject_src_id).size() == 1) {
                prod = model->FindProducer(inject_src_id);
              } else {
                prod = nullptr;
              }
            }
          }
          if (prod && prod->name == slice_op && prod->inputs.size() == 1) {
            const auto* sl_in_t = model->tensor(prod->inputs[0]);
            int start_c = 0;
            int size_c = 0;
            if (sl_in_t && sl_in_t->desc.GetDataType() == dtype &&
                sl_in_t->desc.GetBHWCShape().b == 1 &&
                sl_in_t->desc.GetBHWCShape().h == 1 &&
                sl_in_t->desc.GetBHWCShape().w == seq_len &&
                ExtractChannelSlice(prod->attr, sl_in_t->desc.GetBHWCShape(),
                                    &start_c, &size_c) &&
                size_c == hc_count) {
              has_slice = true;
              slice_id = prod->id;
              inject_offset = start_c;
              inject_src_id = prod->inputs[0];
            }
          }
        }

        const ::ml_drift::ir::IrOpId mul_id = mul->id;
        const ::ml_drift::ir::IrOpId inj_reshape_id = inj_reshape->id;
        const ::ml_drift::ir::IrOpId gate_mul_id = gate_mul->id;
        const ::ml_drift::ir::IrOpId sig_id = sig->id;

        // Reuse `add_id` in-place.
        ::ml_drift::ir::IrOp* fused = model->ops()[add_id].get();
        fused->name = kHcInjectAddType;
        fused->attr = HcAttributes{
            .hc_count = hc_count,
            .scale = logit_scale,
            .inject_offset = inject_offset,
            .gate_scale = gate_scale,
        };
        for (::ml_drift::ir::IrTensorId old_in : fused->inputs) {
          if (auto* t_mut = model->GetMutableTensor(old_in)) {
            t_mut->consumers.erase(add_id);
          }
        }
        fused->inputs.clear();
        model->AddConsumer(h_id, add_id);
        model->AddConsumer(sub_id, add_id);
        model->AddConsumer(inject_src_id, add_id);

        ABSL_RETURN_IF_ERROR(model->RemoveOp(mul_id));
        if (has_sub_reshape) {
          ABSL_RETURN_IF_ERROR(model->RemoveOp(sub_reshape_id));
        }
        ABSL_RETURN_IF_ERROR(model->RemoveOp(inj_reshape_id));
        ABSL_RETURN_IF_ERROR(model->RemoveOp(gate_mul_id));
        ABSL_RETURN_IF_ERROR(model->RemoveOp(sig_id));
        if (has_pre_scale) {
          ABSL_RETURN_IF_ERROR(model->RemoveOp(pre_scale_id));
        }
        if (has_slice) {
          ABSL_RETURN_IF_ERROR(model->RemoveOp(slice_id));
        }
        ++(*count_out);
        matched = true;
      }
    }
  }
  return absl::OkStatus();
}

absl::Status FuseHcInjectAddNormIr(::ml_drift::ir::IrModel* model,
                                   int* count_out) {
  std::vector<::ml_drift::ir::IrOpId> inject_ids;
  for (const auto& op_ptr : model->ops()) {
    if (op_ptr && op_ptr->name == kHcInjectAddType) {
      inject_ids.push_back(op_ptr->id);
    }
  }

  for (::ml_drift::ir::IrOpId inj_id : inject_ids) {
    const ::ml_drift::ir::IrOp* inj = model->op(inj_id);
    if (!inj || inj->name != kHcInjectAddType || inj->outputs.size() != 1) {
      continue;
    }
    const ::ml_drift::ir::IrTensorId h_next_id = inj->outputs[0];
    const ::ml_drift::ir::IrOp* norm = nullptr;
    for (::ml_drift::ir::IrOp* cons : model->FindConsumers(h_next_id)) {
      if (cons && cons->name == kHcNormType) {
        norm = cons;
        break;
      }
    }
    if (!norm || norm->inputs.size() != 1 || norm->inputs[0] != h_next_id ||
        norm->outputs.size() != 1) {
      continue;
    }
    const auto& inj_attr = std::any_cast<const HcAttributes&>(inj->attr);
    const auto& norm_attr = std::any_cast<const HcAttributes&>(norm->attr);
    if (inj_attr.hc_count != norm_attr.hc_count) continue;

    const ::ml_drift::ir::IrOpId norm_id = norm->id;
    const ::ml_drift::ir::IrTensorId normed_id = norm->outputs[0];

    HcAttributes combined = inj_attr;
    combined.epsilon = norm_attr.epsilon;
    combined.weight = norm_attr.weight;

    ::ml_drift::ir::IrOp* fused = model->ops()[inj_id].get();
    fused->name = kHcInjectAddNormType;
    fused->attr = std::move(combined);
    model->SetProducer(normed_id, inj_id);

    ABSL_RETURN_IF_ERROR(model->RemoveOp(norm_id));
    ++(*count_out);
  }
  return absl::OkStatus();
}

}  // namespace

absl::Status FuseHcOps(::ml_drift::GraphFloat32* graph) {
  if (!graph) return absl::OkStatus();
  int norm_cnt = 0;
  int swish_cnt = 0;
  int mix_cnt = 0;
  int inject_cnt = 0;
  int inject_norm_cnt = 0;
  ABSL_RETURN_IF_ERROR(FuseHcNormGraph(graph, &norm_cnt));
  ABSL_RETURN_IF_ERROR(FuseHcScaledSwishSliceGraph(graph, &swish_cnt));
  ABSL_RETURN_IF_ERROR(FuseHcMixMeanGraph(graph, &mix_cnt));
  ABSL_RETURN_IF_ERROR(FuseHcInjectAddGraph(graph, &inject_cnt));
  ABSL_RETURN_IF_ERROR(FuseHcInjectAddNormGraph(graph, &inject_norm_cnt));
  if (norm_cnt + swish_cnt + mix_cnt + inject_cnt > 0) {
    ABSL_LOG(INFO) << "[FuseHcOps] GraphFloat32 fused: hc_norm=" << norm_cnt
                   << ", hc_scaled_swish_slice=" << swish_cnt
                   << ", hc_mix_mean=" << mix_cnt
                   << ", hc_inject_add=" << inject_cnt
                   << ", hc_inject_add_norm=" << inject_norm_cnt;
  }
  return absl::OkStatus();
}

namespace ir {

absl::Status FuseHcOps(::ml_drift::ir::IrModel* model) {
  if (!model) return absl::OkStatus();
  int norm_cnt = 0;
  int swish_cnt = 0;
  int mix_cnt = 0;
  int inject_cnt = 0;
  int inject_norm_cnt = 0;
  ABSL_RETURN_IF_ERROR(FuseHcNormIr(model, &norm_cnt));
  ABSL_RETURN_IF_ERROR(FuseHcScaledSwishSliceIr(model, &swish_cnt));
  ABSL_RETURN_IF_ERROR(FuseHcMixMeanIr(model, &mix_cnt));
  ABSL_RETURN_IF_ERROR(FuseHcInjectAddIr(model, &inject_cnt));
  ABSL_RETURN_IF_ERROR(FuseHcInjectAddNormIr(model, &inject_norm_cnt));
  if (norm_cnt + swish_cnt + mix_cnt + inject_cnt > 0) {
    ABSL_LOG(INFO) << "[FuseHcOps] IrModel fused: hc_norm=" << norm_cnt
                   << ", hc_scaled_swish_slice=" << swish_cnt
                   << ", hc_mix_mean=" << mix_cnt
                   << ", hc_inject_add=" << inject_cnt
                   << ", hc_inject_add_norm=" << inject_norm_cnt;
  }
  return absl::OkStatus();
}

}  // namespace ir
}  // namespace litert::ml_drift
