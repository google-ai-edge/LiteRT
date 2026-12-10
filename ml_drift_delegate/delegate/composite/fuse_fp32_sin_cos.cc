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

#include "ml_drift_delegate/delegate/composite/fuse_fp32_sin_cos.h"

#include <algorithm>
#include <any>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/fp32_sin_cos_kernel.h"
#include "ml_drift_delegate/delegate/composite/graph_transform_utils.h"

namespace litert::ml_drift {
namespace {

constexpr int kMaxWalkSteps = 6;

bool IsPositiveShape(const ::ml_drift::BHWC& shape) {
  return shape.b > 0 && shape.h > 0 && shape.w > 0 && shape.c > 0;
}

int64_t SpatialElements(const ::ml_drift::BHWC& shape) {
  return static_cast<int64_t>(shape.b) * shape.h * shape.w;
}

int64_t TotalElements(const ::ml_drift::BHWC& shape) {
  return SpatialElements(shape) * shape.c;
}

template <typename T>
bool AssignFreq(const std::vector<T>& data, int shape_c, int expected_c,
                bool is_div, std::vector<float>* freq_out) {
  if (shape_c == expected_c && static_cast<int>(data.size()) == expected_c) {
    freq_out->resize(expected_c);
    for (int i = 0; i < expected_c; ++i) {
      (*freq_out)[i] = static_cast<float>(data[i]);
    }
    return IsValidFp32SinCosFreq(*freq_out, is_div);
  }
  if (shape_c == 1 && data.size() == 1) {
    freq_out->assign(expected_c, static_cast<float>(data[0]));
    return IsValidFp32SinCosFreq(*freq_out, is_div);
  }
  return false;
}

bool HasSwappedRuntimeOperand(const std::any& attr_any) {
  const auto* ew_attr =
      std::any_cast<::ml_drift::ElementwiseAttributes>(&attr_any);
  return ew_attr != nullptr && ew_attr->runtime_tensor_is_second;
}

// Extracts a per-channel FP32 constant vector of length `expected_c` from an
// `ElementwiseAttributes::param` (broadcasting length-1 / scalar constants).
bool ExtractFreqFromElementwiseAttr(const std::any& attr_any, int expected_c,
                                    bool is_div, std::vector<float>* freq_out) {
  const auto* ew_attr =
      std::any_cast<::ml_drift::ElementwiseAttributes>(&attr_any);
  if (ew_attr == nullptr) return false;
  if (is_div && ew_attr->runtime_tensor_is_second) return false;

  if (std::optional<float> scalar = GetScalarFloatFromElementwiseAttr(attr_any);
      scalar.has_value()) {
    freq_out->assign(expected_c, *scalar);
    return IsValidFp32SinCosFreq(*freq_out, is_div);
  }
  if (const auto* lin =
          std::get_if<::ml_drift::Tensor<::ml_drift::Linear,
                                         ::ml_drift::DataType::kFloat32>>(
              &ew_attr->param)) {
    return AssignFreq(lin->data, lin->shape.v, expected_c, is_div, freq_out);
  }
  if (const auto* bhwc = std::get_if<
          ::ml_drift::Tensor<::ml_drift::BHWC, ::ml_drift::DataType::kFloat32>>(
          &ew_attr->param)) {
    if (bhwc->shape.b == 1 && bhwc->shape.h == 1 && bhwc->shape.w == 1) {
      return AssignFreq(bhwc->data, bhwc->shape.c, expected_c, is_div,
                        freq_out);
    }
    return false;
  }
  if (const auto* bhwdc =
          std::get_if<::ml_drift::Tensor<::ml_drift::BHWDC,
                                         ::ml_drift::DataType::kFloat32>>(
              &ew_attr->param)) {
    if (bhwdc->shape.b == 1 && bhwdc->shape.h == 1 && bhwdc->shape.w == 1 &&
        bhwdc->shape.d == 1) {
      return AssignFreq(bhwdc->data, bhwdc->shape.c, expected_c, is_div,
                        freq_out);
    }
    return false;
  }
  return false;
}

bool ExtractFreqFromConstAttr(const std::any& attr_any, int expected_c,
                              bool is_div, std::vector<float>* freq_out) {
  const auto* const_attr =
      std::any_cast<::ml_drift::ConstTensorAttributes>(&attr_any);
  if (const_attr == nullptr) return false;
  if (const auto* f32 =
          std::get_if<::ml_drift::TensorFloat32>(&const_attr->tensor)) {
    if (f32->shape.b == 1 && f32->shape.h == 1 && f32->shape.w == 1) {
      return AssignFreq(f32->data, f32->shape.c, expected_c, is_div, freq_out);
    }
    return false;
  }
  if (const auto* f16 =
          std::get_if<::ml_drift::TensorFloat16>(&const_attr->tensor)) {
    if (f16->shape.b == 1 && f16->shape.h == 1 && f16->shape.w == 1) {
      return AssignFreq(f16->data, f16->shape.c, expected_c, is_div, freq_out);
    }
    return false;
  }
  return false;
}

bool FinalizeFreq(std::vector<float>& base_freq, bool is_div, double post_scale,
                  int repeat_factor, int expected_out_c,
                  std::vector<float>* out_freq) {
  if (repeat_factor <= 0 ||
      static_cast<int64_t>(base_freq.size()) * repeat_factor !=
          expected_out_c) {
    return false;
  }
  if (post_scale != 1.0) {
    for (float& v : base_freq) {
      v = static_cast<float>(is_div ? (static_cast<double>(v) / post_scale)
                                    : (static_cast<double>(v) * post_scale));
    }
    if (!IsValidFp32SinCosFreq(base_freq, is_div)) return false;
  }
  out_freq->clear();
  out_freq->reserve(expected_out_c);
  for (int r = 0; r < repeat_factor; ++r) {
    out_freq->insert(out_freq->end(), base_freq.begin(), base_freq.end());
  }
  return true;
}

// --- GraphFloat32 matcher ---

struct Gf32SinCosMatch {
  ::ml_drift::ValueId angle_id = 0;
  ::ml_drift::ValueId pos_int_id = 0;
  std::optional<::ml_drift::NodeId> sin_node_id;
  std::optional<::ml_drift::ValueId> sin_out_id;
  std::optional<::ml_drift::NodeId> cos_node_id;
  std::optional<::ml_drift::ValueId> cos_out_id;
  Fp32SinCosAttributes attr;
};

// Extracts a scalar float constant from a 1-input or 2-input MUL/DIV node
// operating on a multi-channel tensor (e.g. `radians /= scale_factor`).
bool TryExtractPostScaleGf32(const ::ml_drift::GraphFloat32* graph,
                             const ::ml_drift::Node* node, bool is_div,
                             const ::ml_drift::BHWC& out_shape,
                             ::ml_drift::Value** runtime_input_out,
                             float* scalar_out) {
  if (out_shape.c <= 1) return false;
  const auto inputs = graph->FindInputs(node->id);
  if (inputs.size() == 1) {
    if (inputs[0] == nullptr || inputs[0]->tensor.shape != out_shape) {
      return false;
    }
    const auto* ew_attr = std::any_cast<::ml_drift::ElementwiseAttributes>(
        &node->operation.attributes);
    if (ew_attr == nullptr || (is_div && ew_attr->runtime_tensor_is_second)) {
      return false;
    }
    std::optional<float> s =
        GetScalarFloatFromElementwiseAttr(node->operation.attributes);
    if (!s.has_value() || !std::isfinite(*s) || *s == 0.0f) return false;
    *runtime_input_out = inputs[0];
    *scalar_out = *s;
    return true;
  }
  if (inputs.size() == 2) {
    if (is_div && HasSwappedRuntimeOperand(node->operation.attributes)) {
      return false;
    }
    const std::string& const_op = GetCommonOpNames().constant;
    for (int ci = 0; ci < 2; ++ci) {
      if (is_div && ci == 0) continue;
      const int ri = 1 - ci;
      if (inputs[ri] == nullptr || inputs[ci] == nullptr ||
          inputs[ri]->tensor.shape != out_shape) {
        continue;
      }
      const ::ml_drift::Node* c_prod = graph->FindProducer(inputs[ci]->id);
      if (c_prod == nullptr || c_prod->operation.type != const_op) continue;
      std::optional<float> s =
          GetScalarFloatFromConstAttr(c_prod->operation.attributes);
      if (!s.has_value() || !std::isfinite(*s) || *s == 0.0f) continue;
      *runtime_input_out = inputs[ri];
      *scalar_out = *s;
      return true;
    }
  }
  return false;
}

bool MatchScaleNodeGf32(const ::ml_drift::GraphFloat32* graph,
                        const ::ml_drift::Node* node, bool is_div,
                        int expected_c, ::ml_drift::Value** pos_f32_out,
                        std::vector<float>* freq_out) {
  const auto inputs = graph->FindInputs(node->id);
  if (inputs.size() == 1) {
    if (inputs[0] == nullptr) return false;
    if (!ExtractFreqFromElementwiseAttr(node->operation.attributes, expected_c,
                                        is_div, freq_out)) {
      return false;
    }
    *pos_f32_out = inputs[0];
    return true;
  }
  if (inputs.size() == 2) {
    if (is_div && HasSwappedRuntimeOperand(node->operation.attributes)) {
      return false;
    }
    const std::string& const_op = GetCommonOpNames().constant;
    for (int ci = 0; ci < 2; ++ci) {
      if (is_div && ci == 0) continue;
      const int ri = 1 - ci;
      if (inputs[ri] == nullptr || inputs[ci] == nullptr) continue;
      const ::ml_drift::Node* c_prod = graph->FindProducer(inputs[ci]->id);
      if (c_prod == nullptr || c_prod->operation.type != const_op) continue;
      if (ExtractFreqFromConstAttr(c_prod->operation.attributes, expected_c,
                                   is_div, freq_out)) {
        *pos_f32_out = inputs[ri];
        return true;
      }
    }
  }
  return false;
}

std::optional<Gf32SinCosMatch> MatchAngleProducerGf32(
    const ::ml_drift::GraphFloat32* graph, ::ml_drift::Value* angle_val) {
  const CommonOpNames& names = GetCommonOpNames();
  const std::string reshape_op = ToString(::ml_drift::OperationType::kReshape);
  const std::string cast_op = ToString(::ml_drift::OperationType::kCast);

  if (angle_val == nullptr ||
      angle_val->tensor.type != ::ml_drift::DataType::kFloat32) {
    return std::nullopt;
  }
  const ::ml_drift::BHWC out_shape = angle_val->tensor.shape;
  if (!IsPositiveShape(out_shape)) return std::nullopt;
  const int64_t out_spatial = SpatialElements(out_shape);

  // 1. Walk backward through optional reshapes, self-concats along C, and
  //    scalar post-scales until reaching the primary MUL/DIV by frequencies.
  ::ml_drift::Value* cur = angle_val;
  int repeat_factor = 1;
  double post_scale = 1.0;
  ::ml_drift::Value* pos_f32 = nullptr;
  std::vector<float> base_freq;
  bool is_div = false;

  for (int step = 0; step < kMaxWalkSteps; ++step) {
    cur = PeelCopy(graph, cur);
    if (cur == nullptr || cur->tensor.type != ::ml_drift::DataType::kFloat32) {
      return std::nullopt;
    }
    ::ml_drift::Node* prod = graph->FindProducer(cur->id);
    if (prod == nullptr) return std::nullopt;

    if (prod->operation.type == reshape_op) {
      const auto inputs = graph->FindInputs(prod->id);
      if (inputs.size() != 1 || inputs[0] == nullptr ||
          !IsPositiveShape(inputs[0]->tensor.shape)) {
        return std::nullopt;
      }
      if (inputs[0]->tensor.shape.c != cur->tensor.shape.c ||
          SpatialElements(inputs[0]->tensor.shape) !=
              SpatialElements(cur->tensor.shape)) {
        return std::nullopt;
      }
      cur = inputs[0];
      continue;
    }

    if (prod->operation.type == names.concat) {
      if (!IsConcatOnAxis(prod->operation.attributes,
                          ::ml_drift::Axis::kChannels)) {
        return std::nullopt;
      }
      const auto inputs = graph->FindInputs(prod->id);
      if (inputs.size() < 2) return std::nullopt;
      ::ml_drift::Value* base_input = PeelCopy(graph, inputs[0]);
      if (base_input == nullptr) return std::nullopt;
      for (size_t i = 1; i < inputs.size(); ++i) {
        ::ml_drift::Value* peeled = PeelCopy(graph, inputs[i]);
        if (peeled == nullptr || peeled->id != base_input->id) {
          return std::nullopt;
        }
      }
      const ::ml_drift::BHWC& in_shape = base_input->tensor.shape;
      if (in_shape.b != cur->tensor.shape.b ||
          in_shape.h != cur->tensor.shape.h ||
          in_shape.w != cur->tensor.shape.w ||
          static_cast<int64_t>(in_shape.c) *
                  static_cast<int64_t>(inputs.size()) !=
              cur->tensor.shape.c) {
        return std::nullopt;
      }
      repeat_factor *= static_cast<int>(inputs.size());
      cur = base_input;
      continue;
    }

    if (prod->operation.type == names.mul ||
        prod->operation.type == names.div) {
      const bool op_is_div = prod->operation.type == names.div;
      ::ml_drift::Value* post_scale_in = nullptr;
      float s = 1.0f;
      if (TryExtractPostScaleGf32(graph, prod, op_is_div, cur->tensor.shape,
                                  &post_scale_in, &s)) {
        post_scale = op_is_div ? (post_scale / static_cast<double>(s))
                               : (post_scale * static_cast<double>(s));
        if (!std::isfinite(post_scale) || post_scale == 0.0) {
          return std::nullopt;
        }
        cur = post_scale_in;
        continue;
      }
      if (!MatchScaleNodeGf32(graph, prod, op_is_div, cur->tensor.shape.c,
                              &pos_f32, &base_freq)) {
        return std::nullopt;
      }
      is_div = op_is_div;
      break;
    }

    return std::nullopt;
  }

  if (pos_f32 == nullptr ||
      pos_f32->tensor.type != ::ml_drift::DataType::kFloat32 ||
      !IsPositiveShape(pos_f32->tensor.shape) || pos_f32->tensor.shape.c != 1) {
    return std::nullopt;
  }
  const int64_t pos_elements = TotalElements(pos_f32->tensor.shape);
  if (pos_elements != out_spatial && pos_elements != 1) {
    return std::nullopt;
  }

  // 2. Walk backward from `pos_f32` through optional reshapes to an integer ->
  //    FP32 CAST node, then peel optional total-element-preserving pre-CAST
  //    reshapes (e.g. HF v5 `position_ids[..., None].float()`).
  ::ml_drift::Value* pos_int = nullptr;
  cur = pos_f32;
  for (int step = 0; step < kMaxWalkSteps; ++step) {
    cur = PeelCopy(graph, cur);
    if (cur == nullptr) return std::nullopt;
    ::ml_drift::Node* prod = graph->FindProducer(cur->id);
    if (prod == nullptr) return std::nullopt;
    if (prod->operation.type == reshape_op) {
      const auto inputs = graph->FindInputs(prod->id);
      if (inputs.size() != 1 || inputs[0] == nullptr ||
          !IsPositiveShape(inputs[0]->tensor.shape) ||
          TotalElements(inputs[0]->tensor.shape) != pos_elements) {
        return std::nullopt;
      }
      cur = inputs[0];
      continue;
    }
    if (prod->operation.type == cast_op) {
      const auto inputs = graph->FindInputs(prod->id);
      if (inputs.size() != 1 || inputs[0] == nullptr ||
          !IsSupportedFp32SinCosPosType(inputs[0]->tensor.type) ||
          !IsPositiveShape(inputs[0]->tensor.shape) ||
          TotalElements(inputs[0]->tensor.shape) != pos_elements) {
        return std::nullopt;
      }
      pos_int = inputs[0];
      break;
    }
    return std::nullopt;
  }

  if (pos_int == nullptr) return std::nullopt;

  for (int step = 0; step < kMaxWalkSteps; ++step) {
    ::ml_drift::Value* peeled = PeelCopy(graph, pos_int);
    if (peeled == nullptr) break;
    ::ml_drift::Node* prod = graph->FindProducer(peeled->id);
    if (prod == nullptr || prod->operation.type != reshape_op) break;
    const auto inputs = graph->FindInputs(prod->id);
    if (inputs.size() != 1 || inputs[0] == nullptr ||
        inputs[0]->tensor.type != pos_int->tensor.type ||
        !IsPositiveShape(inputs[0]->tensor.shape) ||
        TotalElements(inputs[0]->tensor.shape) != pos_elements) {
      break;
    }
    pos_int = inputs[0];
  }

  Gf32SinCosMatch match;
  match.angle_id = angle_val->id;
  match.pos_int_id = pos_int->id;
  match.attr.is_div = is_div;
  if (!FinalizeFreq(base_freq, is_div, post_scale, repeat_factor, out_shape.c,
                    &match.attr.freq)) {
    return std::nullopt;
  }
  return match;
}

// --- IrModel matcher ---

struct IrSinCosMatch {
  ::ml_drift::ir::IrTensorId angle_id = 0;
  ::ml_drift::ir::IrTensorId pos_int_id = 0;
  std::optional<::ml_drift::ir::IrOpId> sin_op_id;
  std::optional<::ml_drift::ir::IrTensorId> sin_out_id;
  std::optional<::ml_drift::ir::IrOpId> cos_op_id;
  std::optional<::ml_drift::ir::IrTensorId> cos_out_id;
  Fp32SinCosAttributes attr;
};

bool Is4D(const ::ml_drift::ir::IrTensor* t) {
  return t != nullptr && !t->desc.HasAxis(::ml_drift::Axis::kDepth) &&
         t->desc.GetBHWDCShape().d == 1;
}

bool IsSupportedPosIrTensor(const ::ml_drift::ir::IrTensor* t) {
  if (!Is4D(t)) return false;
  const ::ml_drift::Layout layout = t->desc.GetLayout();
  if (layout != ::ml_drift::Layout::kLinear &&
      layout != ::ml_drift::Layout::kHWC &&
      layout != ::ml_drift::Layout::kBHWC) {
    return false;
  }
  const ::ml_drift::BHWC shape = t->desc.GetBHWCShape();
  if (!IsPositiveShape(shape)) return false;
  if (layout == ::ml_drift::Layout::kLinear &&
      (shape.b != 1 || shape.h != 1 || shape.w != 1)) {
    return false;
  }
  if (layout == ::ml_drift::Layout::kHWC && shape.b != 1) {
    return false;
  }
  return true;
}

bool IsSupportedDstIrTensor(const ::ml_drift::ir::IrTensor* t) {
  if (!Is4D(t)) return false;
  const ::ml_drift::Layout layout = t->desc.GetLayout();
  if (layout != ::ml_drift::Layout::kHWC &&
      layout != ::ml_drift::Layout::kBHWC) {
    return false;
  }
  const ::ml_drift::BHWC shape = t->desc.GetBHWCShape();
  if (!IsPositiveShape(shape)) return false;
  if (layout == ::ml_drift::Layout::kHWC && shape.b != 1) {
    return false;
  }
  return true;
}

bool TryExtractPostScaleIr(const ::ml_drift::ir::IrModel* model,
                           const ::ml_drift::ir::IrOp* op, bool is_div,
                           const ::ml_drift::BHWC& out_shape,
                           ::ml_drift::ir::IrTensorId* runtime_input_out,
                           float* scalar_out) {
  if (out_shape.c <= 1) return false;
  if (op->inputs.size() == 1) {
    const auto* in_t = model->tensor(op->inputs[0]);
    if (!Is4D(in_t) || in_t->desc.GetBHWCShape() != out_shape) return false;
    const auto* ew_attr =
        std::any_cast<::ml_drift::ElementwiseAttributes>(&op->attr);
    if (ew_attr == nullptr || (is_div && ew_attr->runtime_tensor_is_second)) {
      return false;
    }
    std::optional<float> s = GetScalarFloatFromElementwiseAttr(op->attr);
    if (!s.has_value() || !std::isfinite(*s) || *s == 0.0f) return false;
    *runtime_input_out = op->inputs[0];
    *scalar_out = *s;
    return true;
  }
  if (op->inputs.size() == 2) {
    if (is_div && HasSwappedRuntimeOperand(op->attr)) {
      return false;
    }
    const std::string& const_op = GetCommonOpNames().constant;
    for (int ci = 0; ci < 2; ++ci) {
      if (is_div && ci == 0) continue;
      const int ri = 1 - ci;
      const auto* in_t = model->tensor(op->inputs[ri]);
      if (!Is4D(in_t) || in_t->desc.GetBHWCShape() != out_shape) continue;
      const ::ml_drift::ir::IrOp* c_prod = model->FindProducer(op->inputs[ci]);
      if (c_prod == nullptr || c_prod->name != const_op) continue;
      std::optional<float> s = GetScalarFloatFromConstAttr(c_prod->attr);
      if (!s.has_value() || !std::isfinite(*s) || *s == 0.0f) continue;
      *runtime_input_out = op->inputs[ri];
      *scalar_out = *s;
      return true;
    }
  }
  return false;
}

bool MatchScaleOpIr(const ::ml_drift::ir::IrModel* model,
                    const ::ml_drift::ir::IrOp* op, bool is_div, int expected_c,
                    ::ml_drift::ir::IrTensorId* pos_f32_out,
                    std::vector<float>* freq_out) {
  if (op->inputs.size() == 1) {
    if (!ExtractFreqFromElementwiseAttr(op->attr, expected_c, is_div,
                                        freq_out)) {
      return false;
    }
    *pos_f32_out = op->inputs[0];
    return true;
  }
  if (op->inputs.size() == 2) {
    if (is_div && HasSwappedRuntimeOperand(op->attr)) {
      return false;
    }
    const std::string& const_op = GetCommonOpNames().constant;
    for (int ci = 0; ci < 2; ++ci) {
      if (is_div && ci == 0) continue;
      const int ri = 1 - ci;
      const ::ml_drift::ir::IrOp* c_prod = model->FindProducer(op->inputs[ci]);
      if (c_prod == nullptr || c_prod->name != const_op) continue;
      if (ExtractFreqFromConstAttr(c_prod->attr, expected_c, is_div,
                                   freq_out)) {
        *pos_f32_out = op->inputs[ri];
        return true;
      }
    }
  }
  return false;
}

std::optional<IrSinCosMatch> MatchAngleProducerIr(
    const ::ml_drift::ir::IrModel* model, ::ml_drift::ir::IrTensorId angle_id) {
  const CommonOpNames& names = GetCommonOpNames();
  const std::string reshape_op = ToString(::ml_drift::OperationType::kReshape);
  const std::string cast_op = ToString(::ml_drift::OperationType::kCast);

  const auto* angle_t = model->tensor(angle_id);
  if (!Is4D(angle_t) ||
      angle_t->desc.GetDataType() != ::ml_drift::DataType::kFloat32) {
    return std::nullopt;
  }
  const ::ml_drift::BHWC out_shape = angle_t->desc.GetBHWCShape();
  const int64_t out_spatial = SpatialElements(out_shape);
  if (out_spatial <= 0 || out_shape.c <= 0) return std::nullopt;

  ::ml_drift::ir::IrTensorId cur_id = angle_id;
  int repeat_factor = 1;
  double post_scale = 1.0;
  std::optional<::ml_drift::ir::IrTensorId> pos_f32_id;
  std::vector<float> base_freq;
  bool is_div = false;

  for (int step = 0; step < kMaxWalkSteps; ++step) {
    cur_id = ir::PeelCopy(model, cur_id);
    const auto* cur_t = model->tensor(cur_id);
    if (!Is4D(cur_t) ||
        cur_t->desc.GetDataType() != ::ml_drift::DataType::kFloat32) {
      return std::nullopt;
    }
    const ::ml_drift::BHWC cur_shape = cur_t->desc.GetBHWCShape();
    const ::ml_drift::ir::IrOp* prod = model->FindProducer(cur_id);
    if (prod == nullptr) return std::nullopt;

    if (prod->name == reshape_op) {
      if (prod->inputs.size() != 1) return std::nullopt;
      const auto* in_t = model->tensor(prod->inputs[0]);
      if (!Is4D(in_t)) return std::nullopt;
      const ::ml_drift::BHWC in_shape = in_t->desc.GetBHWCShape();
      if (in_shape.c != cur_shape.c ||
          SpatialElements(in_shape) != SpatialElements(cur_shape)) {
        return std::nullopt;
      }
      cur_id = prod->inputs[0];
      continue;
    }

    if (prod->name == names.concat) {
      if (!IsConcatOnAxis(prod->attr, ::ml_drift::Axis::kChannels) ||
          prod->inputs.size() < 2) {
        return std::nullopt;
      }
      const ::ml_drift::ir::IrTensorId base_id =
          ir::PeelCopy(model, prod->inputs[0]);
      for (size_t i = 1; i < prod->inputs.size(); ++i) {
        if (ir::PeelCopy(model, prod->inputs[i]) != base_id) {
          return std::nullopt;
        }
      }
      const auto* in_t = model->tensor(base_id);
      if (!Is4D(in_t)) return std::nullopt;
      const ::ml_drift::BHWC in_shape = in_t->desc.GetBHWCShape();
      if (in_shape.b != cur_shape.b || in_shape.h != cur_shape.h ||
          in_shape.w != cur_shape.w ||
          static_cast<int64_t>(in_shape.c) *
                  static_cast<int64_t>(prod->inputs.size()) !=
              cur_shape.c) {
        return std::nullopt;
      }
      repeat_factor *= static_cast<int>(prod->inputs.size());
      cur_id = base_id;
      continue;
    }

    if (prod->name == names.mul || prod->name == names.div) {
      const bool op_is_div = prod->name == names.div;
      ::ml_drift::ir::IrTensorId post_scale_in = 0;
      float s = 1.0f;
      if (TryExtractPostScaleIr(model, prod, op_is_div, cur_shape,
                                &post_scale_in, &s)) {
        post_scale = op_is_div ? (post_scale / static_cast<double>(s))
                               : (post_scale * static_cast<double>(s));
        if (!std::isfinite(post_scale) || post_scale == 0.0) {
          return std::nullopt;
        }
        cur_id = post_scale_in;
        continue;
      }
      ::ml_drift::ir::IrTensorId matched_pos = 0;
      if (!MatchScaleOpIr(model, prod, op_is_div, cur_shape.c, &matched_pos,
                          &base_freq)) {
        return std::nullopt;
      }
      pos_f32_id = matched_pos;
      is_div = op_is_div;
      break;
    }

    return std::nullopt;
  }

  if (!pos_f32_id.has_value()) return std::nullopt;
  const auto* pos_f32_t = model->tensor(*pos_f32_id);
  if (!Is4D(pos_f32_t) ||
      pos_f32_t->desc.GetDataType() != ::ml_drift::DataType::kFloat32 ||
      pos_f32_t->desc.GetBHWCShape().c != 1) {
    return std::nullopt;
  }
  const int64_t pos_elements = TotalElements(pos_f32_t->desc.GetBHWCShape());
  if (pos_elements != out_spatial && pos_elements != 1) {
    return std::nullopt;
  }

  std::optional<::ml_drift::ir::IrTensorId> pos_int_id;
  cur_id = *pos_f32_id;
  for (int step = 0; step < kMaxWalkSteps; ++step) {
    cur_id = ir::PeelCopy(model, cur_id);
    const ::ml_drift::ir::IrOp* prod = model->FindProducer(cur_id);
    if (prod == nullptr) return std::nullopt;
    if (prod->name == reshape_op) {
      if (prod->inputs.size() != 1) return std::nullopt;
      const auto* in_t = model->tensor(prod->inputs[0]);
      if (!Is4D(in_t) ||
          TotalElements(in_t->desc.GetBHWCShape()) != pos_elements) {
        return std::nullopt;
      }
      cur_id = prod->inputs[0];
      continue;
    }
    if (prod->name == cast_op) {
      if (prod->inputs.size() != 1) return std::nullopt;
      const auto* in_t = model->tensor(prod->inputs[0]);
      if (!Is4D(in_t) ||
          !IsSupportedFp32SinCosPosType(in_t->desc.GetDataType()) ||
          TotalElements(in_t->desc.GetBHWCShape()) != pos_elements) {
        return std::nullopt;
      }
      pos_int_id = prod->inputs[0];
      break;
    }
    return std::nullopt;
  }

  if (!pos_int_id.has_value()) return std::nullopt;

  // Peel optional total-element-preserving pre-CAST reshapes, keeping the
  // farthest position tensor that satisfies the kernel's layout constraints.
  std::optional<::ml_drift::ir::IrTensorId> valid_pos_int_id;
  if (IsSupportedPosIrTensor(model->tensor(*pos_int_id))) {
    valid_pos_int_id = *pos_int_id;
  }
  const ::ml_drift::DataType pos_int_dtype =
      model->tensor(*pos_int_id)->desc.GetDataType();
  ::ml_drift::ir::IrTensorId walk_pos_id = *pos_int_id;
  for (int step = 0; step < kMaxWalkSteps; ++step) {
    walk_pos_id = ir::PeelCopy(model, walk_pos_id);
    const ::ml_drift::ir::IrOp* prod = model->FindProducer(walk_pos_id);
    if (prod == nullptr || prod->name != reshape_op ||
        prod->inputs.size() != 1) {
      break;
    }
    const auto* in_t = model->tensor(prod->inputs[0]);
    if (!Is4D(in_t) || in_t->desc.GetDataType() != pos_int_dtype ||
        TotalElements(in_t->desc.GetBHWCShape()) != pos_elements) {
      break;
    }
    walk_pos_id = prod->inputs[0];
    if (IsSupportedPosIrTensor(in_t)) {
      valid_pos_int_id = walk_pos_id;
    }
  }

  if (!valid_pos_int_id.has_value()) return std::nullopt;

  IrSinCosMatch match;
  match.angle_id = angle_id;
  match.pos_int_id = *valid_pos_int_id;
  match.attr.is_div = is_div;
  if (!FinalizeFreq(base_freq, is_div, post_scale, repeat_factor, out_shape.c,
                    &match.attr.freq)) {
    return std::nullopt;
  }
  return match;
}

}  // namespace

absl::Status FuseFp32SinCos(::ml_drift::GraphFloat32* graph) {
  if (graph == nullptr) return absl::OkStatus();

  const std::string sin_op = ToString(::ml_drift::OperationType::kSin);
  const std::string cos_op = ToString(::ml_drift::OperationType::kCos);

  absl::flat_hash_set<::ml_drift::ValueId> orig_graph_outputs;
  for (const ::ml_drift::Value* out : graph->outputs()) {
    if (out != nullptr) orig_graph_outputs.insert(out->id);
  }

  // Group candidate SIN/COS nodes by their input angle value while preserving
  // topological encounter order.
  struct TrigConsumers {
    std::vector<::ml_drift::NodeId> sin_nodes;
    std::vector<::ml_drift::NodeId> cos_nodes;
  };
  std::vector<::ml_drift::ValueId> candidate_angles;
  absl::flat_hash_map<::ml_drift::ValueId, TrigConsumers> by_angle;
  absl::flat_hash_map<::ml_drift::NodeId, size_t> node_order;

  const auto nodes = graph->nodes();
  for (size_t i = 0; i < nodes.size(); ++i) {
    ::ml_drift::Node* node = nodes[i];
    if (node == nullptr) continue;
    node_order[node->id] = i;
    const bool is_sin = node->operation.type == sin_op;
    const bool is_cos = node->operation.type == cos_op;
    if (!is_sin && !is_cos) continue;

    const auto inputs = graph->FindInputs(node->id);
    const auto outputs = graph->FindOutputs(node->id);
    if (inputs.size() != 1 || outputs.size() != 1 || inputs[0] == nullptr ||
        outputs[0] == nullptr) {
      continue;
    }
    if (outputs[0]->tensor.type != ::ml_drift::DataType::kFloat32 ||
        outputs[0]->tensor.shape != inputs[0]->tensor.shape) {
      continue;
    }
    auto [it, inserted] = by_angle.try_emplace(inputs[0]->id);
    if (inserted) candidate_angles.push_back(inputs[0]->id);
    if (is_sin) {
      it->second.sin_nodes.push_back(node->id);
    } else {
      it->second.cos_nodes.push_back(node->id);
    }
  }

  std::vector<Gf32SinCosMatch> matches;
  for (::ml_drift::ValueId angle_id : candidate_angles) {
    ::ml_drift::Value* angle_val = graph->GetValue(angle_id);
    auto base_match = MatchAngleProducerGf32(graph, angle_val);
    if (!base_match.has_value()) continue;

    const auto& consumers = by_angle[angle_id];
    const size_t pair_count =
        std::max(consumers.sin_nodes.size(), consumers.cos_nodes.size());
    for (size_t p = 0; p < pair_count; ++p) {
      Gf32SinCosMatch m = *base_match;
      if (p < consumers.sin_nodes.size()) {
        m.sin_node_id = consumers.sin_nodes[p];
        m.sin_out_id = graph->FindOutputs(*m.sin_node_id)[0]->id;
        m.attr.emit_sin = true;
      }
      if (p < consumers.cos_nodes.size()) {
        m.cos_node_id = consumers.cos_nodes[p];
        m.cos_out_id = graph->FindOutputs(*m.cos_node_id)[0]->id;
        m.attr.emit_cos = true;
      }
      matches.push_back(std::move(m));
    }
  }

  if (matches.empty()) return absl::OkStatus();

  ABSL_VLOG(1) << "[FuseFp32SinCos] Fusing " << matches.size()
               << " integer-position trig subgraph(s).";

  std::vector<::ml_drift::ValueId> dead_value_worklist;
  dead_value_worklist.reserve(matches.size());

  for (auto& match : matches) {
    ::ml_drift::NodeId anchor_id = 0;
    if (match.sin_node_id.has_value() && match.cos_node_id.has_value()) {
      anchor_id =
          node_order[*match.sin_node_id] <= node_order[*match.cos_node_id]
              ? *match.sin_node_id
              : *match.cos_node_id;
    } else if (match.sin_node_id.has_value()) {
      anchor_id = *match.sin_node_id;
    } else {
      anchor_id = *match.cos_node_id;
    }

    ::ml_drift::Node* fused_node = nullptr;
    ABSL_RETURN_IF_ERROR(graph->InsertNodeAfter(anchor_id, &fused_node));
    fused_node->operation.type = std::string(kFp32SinCosType);
    fused_node->operation.attributes = std::move(match.attr);

    if (match.sin_node_id.has_value()) {
      ABSL_RETURN_IF_ERROR(graph->DeleteNode(*match.sin_node_id));
    }
    if (match.cos_node_id.has_value()) {
      ABSL_RETURN_IF_ERROR(graph->DeleteNode(*match.cos_node_id));
    }

    graph->AddConsumer(fused_node->id, match.pos_int_id);
    if (match.sin_out_id.has_value()) {
      graph->SetProducer(fused_node->id, *match.sin_out_id);
    }
    if (match.cos_out_id.has_value()) {
      graph->SetProducer(fused_node->id, *match.cos_out_id);
    }
    dead_value_worklist.push_back(match.angle_id);
  }

  return PruneDeadNodes(graph, std::move(dead_value_worklist),
                        orig_graph_outputs);
}

namespace ir {

absl::Status FuseFp32SinCos(::ml_drift::ir::IrModel* model) {
  if (model == nullptr) return absl::OkStatus();

  const std::string sin_op = ToString(::ml_drift::OperationType::kSin);
  const std::string cos_op = ToString(::ml_drift::OperationType::kCos);

  absl::flat_hash_set<::ml_drift::ir::IrTensorId> orig_graph_outputs(
      model->outputs().begin(), model->outputs().end());

  using AngleLayoutKey =
      std::pair<::ml_drift::ir::IrTensorId, ::ml_drift::Layout>;
  struct TrigConsumers {
    std::vector<::ml_drift::ir::IrOpId> sin_ops;
    std::vector<::ml_drift::ir::IrOpId> cos_ops;
  };
  std::vector<AngleLayoutKey> candidate_keys;
  absl::flat_hash_map<AngleLayoutKey, TrigConsumers> by_angle_layout;

  for (size_t i = 0; i < model->ops().size(); ++i) {
    const ::ml_drift::ir::IrOp* op = model->ops()[i].get();
    if (op == nullptr) continue;
    const bool is_sin = op->name == sin_op;
    const bool is_cos = op->name == cos_op;
    if (!is_sin && !is_cos) continue;
    if (op->inputs.size() != 1 || op->outputs.size() != 1) continue;

    const auto* in_t = model->tensor(op->inputs[0]);
    const auto* out_t = model->tensor(op->outputs[0]);
    if (!Is4D(in_t) || !IsSupportedDstIrTensor(out_t)) continue;
    if (out_t->desc.GetDataType() != ::ml_drift::DataType::kFloat32 ||
        out_t->desc.GetBHWCShape() != in_t->desc.GetBHWCShape()) {
      continue;
    }
    const AngleLayoutKey key{op->inputs[0], out_t->desc.GetLayout()};
    auto [it, inserted] = by_angle_layout.try_emplace(key);
    if (inserted) candidate_keys.push_back(key);
    if (is_sin) {
      it->second.sin_ops.push_back(op->id);
    } else {
      it->second.cos_ops.push_back(op->id);
    }
  }

  absl::flat_hash_map<::ml_drift::ir::IrTensorId, std::optional<IrSinCosMatch>>
      matched_angles;
  std::vector<IrSinCosMatch> matches;
  for (const AngleLayoutKey& key : candidate_keys) {
    auto [cache_it, cache_inserted] = matched_angles.try_emplace(key.first);
    if (cache_inserted) {
      cache_it->second = MatchAngleProducerIr(model, key.first);
    }
    if (!cache_it->second.has_value()) continue;

    const auto& consumers = by_angle_layout[key];
    const size_t pair_count =
        std::max(consumers.sin_ops.size(), consumers.cos_ops.size());
    for (size_t p = 0; p < pair_count; ++p) {
      IrSinCosMatch m = *cache_it->second;
      if (p < consumers.sin_ops.size()) {
        m.sin_op_id = consumers.sin_ops[p];
        m.sin_out_id = model->op(*m.sin_op_id)->outputs[0];
        m.attr.emit_sin = true;
      }
      if (p < consumers.cos_ops.size()) {
        m.cos_op_id = consumers.cos_ops[p];
        m.cos_out_id = model->op(*m.cos_op_id)->outputs[0];
        m.attr.emit_cos = true;
      }
      matches.push_back(std::move(m));
    }
  }

  if (matches.empty()) return absl::OkStatus();

  ABSL_VLOG(1) << "[FuseFp32SinCos IrModel] Fusing " << matches.size()
               << " integer-position trig subgraph(s).";

  std::vector<::ml_drift::ir::IrTensorId> dead_tensor_worklist;
  dead_tensor_worklist.reserve(matches.size());

  for (auto& match : matches) {
    // Reuse the earlier trig op slot in place so `model->ops()` stays in
    // topological order during `IrModelToGpuModel`.
    ::ml_drift::ir::IrOpId anchor_id = 0;
    std::optional<::ml_drift::ir::IrOpId> other_id;
    if (match.sin_op_id.has_value() && match.cos_op_id.has_value()) {
      if (*match.sin_op_id <= *match.cos_op_id) {
        anchor_id = *match.sin_op_id;
        other_id = *match.cos_op_id;
      } else {
        anchor_id = *match.cos_op_id;
        other_id = *match.sin_op_id;
      }
    } else if (match.sin_op_id.has_value()) {
      anchor_id = *match.sin_op_id;
    } else {
      anchor_id = *match.cos_op_id;
    }

    if (other_id.has_value()) {
      ::ml_drift::ir::IrOp* other_op = model->ops()[*other_id].get();
      ClearOpInPlace(model, other_op);
      ABSL_RETURN_IF_ERROR(model->RemoveOp(*other_id));
    }

    ::ml_drift::ir::IrOp* fused_op = model->ops()[anchor_id].get();
    ClearOpInPlace(model, fused_op);
    fused_op->name = std::string(kFp32SinCosType);
    fused_op->attr = std::move(match.attr);

    model->AddConsumer(match.pos_int_id, anchor_id);
    if (match.sin_out_id.has_value()) {
      model->SetProducer(*match.sin_out_id, anchor_id);
    }
    if (match.cos_out_id.has_value()) {
      model->SetProducer(*match.cos_out_id, anchor_id);
    }
    dead_tensor_worklist.push_back(match.angle_id);
  }

  return PruneDeadOps(model, std::move(dead_tensor_worklist),
                      orig_graph_outputs);
}

}  // namespace ir
}  // namespace litert::ml_drift
