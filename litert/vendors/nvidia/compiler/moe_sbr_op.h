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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_MOE_SBR_OP_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_MOE_SBR_OP_H_

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_element_type.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/vendors/nvidia/compiler/moe_sbr_encoding.h"
#include "litert/vendors/nvidia/compiler/moe_scale_blocks.h"

namespace litert::nvidia {

// The forms of the "moe" custom op beyond blockwise INT4 experts: experts of
// centered INT2 or of INT8 weights, and a Kronecker rotation of the hidden
// activations given by one or two more inputs. This header holds what the
// plugin decides about such an op without TensorRT, so that it has tests
// that run without a GPU.
inline constexpr char kMoeCustomCode[] = "moe";

// Each switch is on unless its variable is "0". Off, the plugin declines the
// ops of that form and they run on the CPU.
struct MoeSbrSwitches {
  // LITERT_NVIDIA_TENSORRT_MOE_CINT2: experts of INT2 weights.
  bool cint2 = true;
  // LITERT_NVIDIA_TENSORRT_MOE_HIDDEN_ROTATION: the hidden rotation inputs.
  bool hidden_rotation = true;
  // LITERT_NVIDIA_TENSORRT_MOE_INT8: experts of INT8 weights.
  bool int8 = true;
};

// The switches as the environment sets them, read once per process.
inline const MoeSbrSwitches& MoeSbrEnvSwitches() {
  static const MoeSbrSwitches switches = [] {
    const auto on = [](const char* name) {
      const char* value = std::getenv(name);
      return value == nullptr || std::strcmp(value, "0") != 0;
    };
    MoeSbrSwitches result;
    result.cint2 = on("LITERT_NVIDIA_TENSORRT_MOE_CINT2");
    result.hidden_rotation = on("LITERT_NVIDIA_TENSORRT_MOE_HIDDEN_ROTATION");
    result.int8 = on("LITERT_NVIDIA_TENSORRT_MOE_INT8");
    return result;
  }();
  return switches;
}

// Parsed and validated metadata of a CUSTOM "moe" op, including optional
// subbyte/INT8 weight encoding and optional hidden Kronecker rotation.
struct ParsedMoeOp {
  int32_t experts = 0;
  int32_t top_k = 0;
  int32_t model_dim = 0;
  int32_t hidden_dim = 0;
  int32_t gate = 0;        // 1: gelu_tanh, 2: gelu, 3: silu / swish
  int32_t rows = 0;        // product of leading dims of x
  int32_t scale_type = 0;  // 0: FP32, 1: FP16
  int32_t weight_encoding = kMoeWeightsInt4;
  int32_t hidden_rot_q2_index = -1;  // >= 10 when present, else -1
  int32_t hidden_rot_q1_index = -1;  // >= 10 when present, else -1
  int32_t hidden_rot_d = 0;          // d when hidden_rot_q2 present, else 0
  int32_t hidden_rot_m = 0;          // hidden_dim / d when present, else 0

  bool HasHiddenRotation() const { return hidden_rot_q2_index >= 0; }
  bool HasExtensions() const {
    return weight_encoding != kMoeWeightsInt4 || HasHiddenRotation();
  }
};

namespace moe_sbr_internal {

inline bool IsFloatLike(litert::ElementType type) {
  return type == litert::ElementType::Float32 ||
         type == litert::ElementType::Float16;
}

inline bool ReadPositiveInt32(flexbuffers::Reference ref, int32_t* out) {
  if (!ref.IsIntOrUint()) return false;
  if (ref.IsUInt()) {
    const uint64_t v = ref.AsUInt64();
    if (v == 0 ||
        v > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
      return false;
    }
    *out = static_cast<int32_t>(v);
    return true;
  }
  const int64_t v = ref.AsInt64();
  if (v <= 0 || v > std::numeric_limits<int32_t>::max()) return false;
  *out = static_cast<int32_t>(v);
  return true;
}

inline bool IsZeroOrAbsentSoftcap(flexbuffers::Reference ref) {
  if (ref.IsNull()) return true;
  if (!ref.IsNumeric()) return false;
  const double v = ref.AsDouble();
  return std::isfinite(v) && v == 0.0;
}

inline bool ReadRotationIndex(flexbuffers::Reference ref, int32_t num_inputs,
                              int32_t* out) {
  if (!ref.IsIntOrUint()) return false;
  int64_t idx = -1;
  if (ref.IsUInt()) {
    const uint64_t u = ref.AsUInt64();
    if (u >= static_cast<uint64_t>(num_inputs)) return false;
    idx = static_cast<int64_t>(u);
  } else {
    idx = ref.AsInt64();
  }
  if (idx < 10 || idx >= static_cast<int64_t>(num_inputs)) return false;
  *out = static_cast<int32_t>(idx);
  return true;
}

// Checks whether a tensor is a single-element constant equal to 1.0f.
inline bool IsUnitScalarConstant(const litert::compiler::Tensor& tensor) {
  if (!tensor.HasWeights() || tensor.DefiningOp().has_value()) return false;
  const auto type = tensor.RankedTensorType();
  if (!type) return false;
  const auto elems = type->Layout().NumElements();
  if (!elems || *elems != 1) return false;
  const auto bytes = tensor.Weights().Bytes();
  if (tensor.ElementType() == litert::ElementType::Float32) {
    if (bytes.size() != sizeof(float)) return false;
    float v = 0.0f;
    std::memcpy(&v, bytes.data(), sizeof(v));
    return v == 1.0f;
  }
  if (tensor.ElementType() == litert::ElementType::Float16) {
    if (bytes.size() != sizeof(uint16_t)) return false;
    uint16_t bits = 0;
    std::memcpy(&bits, bytes.data(), sizeof(bits));
    return MoeHalfBitsToFloat(bits) == 1.0f;
  }
  return false;
}

// Validates a weight tensor's quantization record and extracts its effective
// float zero point `z` (0.0f or -0.5f for INT2). Returns nullptr on success or
// a reject token.
inline const char* ValidateWeightRecord(const litert::compiler::Tensor& weights,
                                        const litert::compiler::Tensor& scales,
                                        const std::string& weight_type,
                                        float* zp_out) {
  *zp_out = 0.0f;
  const LiteRtQuantizationTypeId qtype = weights.QTypeId();
  if (qtype == kLiteRtQuantizationNone) {
    return nullptr;
  }
  if (qtype == kLiteRtQuantizationPerTensor) {
    const LiteRtQuantizationPerTensor q = weights.PerTensorQuantization();
    return (q.scale == 1.0f && q.zero_point == 0) ? nullptr : "weight_record";
  }
  if (qtype != kLiteRtQuantizationBlockWise) {
    return "weight_record";
  }
  // INT8 experts allow only no record or unit per-tensor (1.0, 0).
  if (weight_type == "int8") {
    return "weight_record";
  }
  const LiteRtQuantizationBlockWise bw = weights.BlockWiseQuantization();
  if (bw.scales == nullptr) {
    return "weight_record";
  }
  if (bw.scales != scales.Get()) {
    const litert::compiler::Tensor rec_scale(weights.Context(), bw.scales);
    if (!IsUnitScalarConstant(rec_scale)) {
      return "weight_record";
    }
  }
  if (bw.zero_points == nullptr) {
    return nullptr;
  }
  const litert::compiler::Tensor zp(weights.Context(), bw.zero_points);
  if (!zp.HasWeights() || zp.DefiningOp().has_value()) {
    return "zero_point_tensor";
  }
  const auto zp_type = zp.RankedTensorType();
  if (!zp_type) return "zero_point_tensor";
  const auto zp_elems = zp_type->Layout().NumElements();
  if (!zp_elems || *zp_elems < 1) return "zero_point_tensor";
  const size_t count = static_cast<size_t>(*zp_elems);
  const auto zp_bytes = zp.Weights().Bytes();
  const litert::ElementType elem_type = zp.ElementType();
  if (elem_type == litert::ElementType::Int8) {
    if (zp_bytes.size() != count) return "zero_point_tensor";
    for (size_t idx = 0; idx < count; ++idx) {
      if (zp_bytes[idx] != 0) return "zero_point_value";
    }
    return nullptr;
  }
  if (elem_type == litert::ElementType::Int32) {
    if (zp_bytes.size() != count * sizeof(int32_t)) return "zero_point_tensor";
    for (size_t idx = 0; idx < count; ++idx) {
      int32_t v = 0;
      std::memcpy(&v, zp_bytes.data() + idx * sizeof(int32_t), sizeof(v));
      if (v != 0) return "zero_point_value";
    }
    return nullptr;
  }
  if (elem_type == litert::ElementType::Float32) {
    if (zp_bytes.size() != count * sizeof(float)) return "zero_point_tensor";
    float first = 0.0f;
    std::memcpy(&first, zp_bytes.data(), sizeof(first));
    if (!std::isfinite(first)) return "zero_point_value";
    for (size_t idx = 1; idx < count; ++idx) {
      float v = 0.0f;
      std::memcpy(&v, zp_bytes.data() + idx * sizeof(float), sizeof(v));
      if (!std::isfinite(v) || v != first) return "zero_point_value";
    }
    if (first == 0.0f) {
      *zp_out = 0.0f;
      return nullptr;
    }
    if (first == -0.5f && weight_type == "int2") {
      *zp_out = -0.5f;
      return nullptr;
    }
    return "zero_point_value";
  }
  return "zero_point_tensor";
}

inline const char* ValidateRotationTensor(const litert::compiler::Tensor& t,
                                          int32_t* dim_out) {
  if (!t.HasWeights() || t.DefiningOp().has_value() ||
      t.QTypeId() != kLiteRtQuantizationNone || !IsFloatLike(t.ElementType())) {
    return "rotation_tensor";
  }
  const auto type = t.RankedTensorType();
  if (!type) return "rotation_dims";
  const auto dims = type->Layout().Dimensions();
  if (dims.size() != 2 || dims[0] <= 0 || dims[0] != dims[1] ||
      dims[0] > std::numeric_limits<int32_t>::max()) {
    return "rotation_dims";
  }
  const size_t n = static_cast<size_t>(dims[0]);
  const size_t elem_bytes =
      t.ElementType() == litert::ElementType::Float32 ? 4 : 2;
  if (n > std::numeric_limits<size_t>::max() / n ||
      n * n > std::numeric_limits<size_t>::max() / elem_bytes ||
      t.Weights().Bytes().size() != n * n * elem_bytes) {
    return "rotation_tensor";
  }
  *dim_out = static_cast<int32_t>(n);
  return nullptr;
}

}  // namespace moe_sbr_internal

// Reads a validated constant 2D FLOAT32 or FLOAT16 rotation tensor into FP32.
inline bool ReadMoeRotationMatrix(const litert::compiler::Tensor& tensor,
                                  std::vector<float>* values) {
  int32_t dim = 0;
  if (values == nullptr ||
      moe_sbr_internal::ValidateRotationTensor(tensor, &dim) != nullptr) {
    return false;
  }
  const size_t count = static_cast<size_t>(dim) * static_cast<size_t>(dim);
  const auto bytes = tensor.Weights().Bytes();
  values->resize(count);
  if (tensor.ElementType() == litert::ElementType::Float32) {
    std::memcpy(values->data(), bytes.data(), count * sizeof(float));
    return true;
  }
  for (size_t i = 0; i < count; ++i) {
    uint16_t bits = 0;
    std::memcpy(&bits, bytes.data() + i * sizeof(uint16_t), sizeof(bits));
    (*values)[i] = MoeHalfBitsToFloat(bits);
  }
  return true;
}

// Parses and validates a CUSTOM "moe" op (pure CPU, no TensorRT/CUDA).
// Returns nullptr and populates `*out` (if non-null) on success; otherwise
// returns a stable reject token for the compile log.
inline const char* ParseMoeSbr(const litert::compiler::Op& op,
                               const MoeSbrSwitches& switches,
                               ParsedMoeOp* out) {
  if (op.Code() != kLiteRtOpCodeTflCustom) {
    return "options_missing";
  }
  const auto code = op.CustomCode();
  if (!code || *code != kMoeCustomCode) {
    return "options_missing";
  }
  if (op.Outputs().size() != 1) {
    return "io_shapes";
  }
  const auto options = op.CustomOptions();
  if (!options || options->empty() ||
      !flexbuffers::VerifyBuffer(options->data(), options->size())) {
    return "options_missing";
  }
  const flexbuffers::Reference root =
      flexbuffers::GetRoot(options->data(), options->size());
  if (!root.IsMap()) {
    return "options_missing";
  }
  const flexbuffers::Map map = root.AsMap();
  if (map.IsTheEmptyMap()) {
    return "options_missing";
  }

  ParsedMoeOp moe;
  const flexbuffers::Reference experts_ref = map["num_experts"];
  const flexbuffers::Reference topk_ref = map["num_active_experts"];
  const flexbuffers::Reference model_dim_ref = map["model_dim"];
  const flexbuffers::Reference hidden_dim_ref = map["hidden_dim"];
  if (experts_ref.IsNull() || topk_ref.IsNull() || model_dim_ref.IsNull() ||
      hidden_dim_ref.IsNull()) {
    return "options_missing";
  }
  if (!moe_sbr_internal::ReadPositiveInt32(experts_ref, &moe.experts) ||
      !moe_sbr_internal::ReadPositiveInt32(topk_ref, &moe.top_k) ||
      !moe_sbr_internal::ReadPositiveInt32(model_dim_ref, &moe.model_dim) ||
      !moe_sbr_internal::ReadPositiveInt32(hidden_dim_ref, &moe.hidden_dim)) {
    return "io_shapes";
  }

  // Activation mode.
  const flexbuffers::Reference act_ref = map["activation"];
  std::string activation = "gelu";
  if (!act_ref.IsNull()) {
    if (!act_ref.IsString()) return "activation_unsupported";
    activation = act_ref.AsString().str();
  }
  if (activation == "gelu_tanh") {
    moe.gate = 1;
  } else if (activation == "gelu") {
    moe.gate = 2;
  } else if (activation == "silu" || activation == "swish") {
    moe.gate = 3;
  } else {
    return "activation_unsupported";
  }

  // Softcaps (unsupported if present and non-zero).
  if (!moe_sbr_internal::IsZeroOrAbsentSoftcap(map["gate_softcap"]) ||
      !moe_sbr_internal::IsZeroOrAbsentSoftcap(map["up_softcap"])) {
    return "softcap_unsupported";
  }

  // Weight type and switches.
  const flexbuffers::Reference wt_ref = map["weight_type"];
  std::string weight_type = "int4";
  if (!wt_ref.IsNull()) {
    if (!wt_ref.IsString()) return "weight_type_unknown";
    weight_type = wt_ref.AsString().str();
  }
  if (weight_type == "fp32") {
    return "weight_type_fp32";
  }
  if (weight_type != "int4" && weight_type != "int2" && weight_type != "int8") {
    return "weight_type_unknown";
  }
  if (weight_type == "int2" && !switches.cint2) {
    return "switch_off_cint2";
  }
  if (weight_type == "int8" && !switches.int8) {
    return "switch_off_int8";
  }

  // Input count and index-addressed rotation ABI rules.
  const auto inputs = op.Inputs();
  if (inputs.size() < 10) {
    return "input_count";
  }
  const flexbuffers::Reference q2_ref = map["hidden_rot_q2_input_index"];
  const flexbuffers::Reference q1_ref = map["hidden_rot_q1_input_index"];
  const bool has_q2 = !q2_ref.IsNull();
  const bool has_q1 = !q1_ref.IsNull();
  if (has_q1 && !has_q2) {
    return "rotation_q1_without_q2";
  }
  if (has_q2 && !switches.hidden_rotation) {
    return "switch_off_hidden_rotation";
  }
  const int32_t num_inputs = static_cast<int32_t>(inputs.size());
  if (has_q2 && !moe_sbr_internal::ReadRotationIndex(
                    q2_ref, num_inputs, &moe.hidden_rot_q2_index)) {
    return "rotation_index_range";
  }
  if (has_q1 && !moe_sbr_internal::ReadRotationIndex(
                    q1_ref, num_inputs, &moe.hidden_rot_q1_index)) {
    return "rotation_index_range";
  }
  if (has_q2 && has_q1 && moe.hidden_rot_q2_index == moe.hidden_rot_q1_index) {
    return "rotation_index_duplicate";
  }
  const size_t expected_inputs = 10 + (has_q2 ? 1u : 0u) + (has_q1 ? 1u : 0u);
  if (inputs.size() != expected_inputs) {
    return "input_count";
  }

  // Activation, routing, and output shapes.
  const auto x_type = inputs[0].RankedTensorType();
  const auto w_type = inputs[1].RankedTensorType();
  const auto i_type = inputs[2].RankedTensorType();
  const auto o_type = op.Outputs()[0].RankedTensorType();
  if (!x_type || !w_type || !i_type || !o_type ||
      !moe_sbr_internal::IsFloatLike(inputs[0].ElementType()) ||
      !moe_sbr_internal::IsFloatLike(inputs[1].ElementType()) ||
      inputs[2].ElementType() != litert::ElementType::Int32 ||
      !moe_sbr_internal::IsFloatLike(op.Outputs()[0].ElementType()) ||
      x_type->Layout().Rank() < 2 || inputs[0].HasWeights()) {
    return "io_shapes";
  }
  const auto x_dims = x_type->Layout().Dimensions();
  const auto w_dims = w_type->Layout().Dimensions();
  const auto i_dims = i_type->Layout().Dimensions();
  const auto o_dims = o_type->Layout().Dimensions();
  if (x_dims.back() != moe.model_dim || w_dims.empty() ||
      w_dims.back() != moe.top_k || i_dims.empty() ||
      i_dims.back() != moe.top_k || o_dims.size() != x_dims.size() ||
      o_dims.back() != moe.model_dim) {
    return "io_shapes";
  }
  int64_t rows = 1;
  int64_t w_rows = 1;
  int64_t i_rows = 1;
  for (size_t d = 0; d + 1 < x_dims.size(); ++d) {
    if (x_dims[d] <= 0 || o_dims[d] != x_dims[d] ||
        rows > std::numeric_limits<int32_t>::max() / x_dims[d]) {
      return "io_shapes";
    }
    rows *= x_dims[d];
  }
  for (size_t d = 0; d + 1 < w_dims.size(); ++d) {
    if (w_dims[d] <= 0 ||
        w_rows > std::numeric_limits<int32_t>::max() / w_dims[d]) {
      return "io_shapes";
    }
    w_rows *= w_dims[d];
  }
  for (size_t d = 0; d + 1 < i_dims.size(); ++d) {
    if (i_dims[d] <= 0 ||
        i_rows > std::numeric_limits<int32_t>::max() / i_dims[d]) {
      return "io_shapes";
    }
    i_rows *= i_dims[d];
  }
  if (rows < 1 || w_rows != rows || i_rows != rows) {
    return "io_shapes";
  }
  moe.rows = static_cast<int32_t>(rows);

  // Expert weights, records, zero points, and scales.
  const litert::ElementType expected_w_dtype =
      weight_type == "int2"
          ? litert::ElementType::Int2
          : (weight_type == "int8" ? litert::ElementType::Int8
                                   : litert::ElementType::Int4);
  const size_t gate_rows =
      static_cast<size_t>(moe.hidden_dim) * static_cast<size_t>(moe.experts);
  const size_t down_rows =
      static_cast<size_t>(moe.model_dim) * static_cast<size_t>(moe.experts);
  float first_zp = 0.0f;
  for (int i : {3, 5, 7}) {
    const litert::compiler::Tensor weights = inputs[i];
    const litert::compiler::Tensor scales = inputs[i + 1];
    if (weights.ElementType() != expected_w_dtype) {
      return "weight_dtype_mismatch";
    }
    const size_t piece_rows = i == 7 ? down_rows : gate_rows;
    const size_t columns =
        static_cast<size_t>(i == 7 ? moe.hidden_dim : moe.model_dim);
    const size_t values = piece_rows * columns;
    size_t expected_bytes = 0;
    if (weight_type == "int4") {
      if (values % 2 != 0) return "weight_bytes";
      expected_bytes = values / 2;
    } else if (weight_type == "int2") {
      if (values % 4 != 0) return "weight_bytes";
      expected_bytes = values / 4;
    } else {
      expected_bytes = values;
    }
    if (!weights.HasWeights() ||
        weights.Weights().Bytes().size() != expected_bytes) {
      return "weight_bytes";
    }
    if (!scales.HasWeights()) {
      return "scale_tensor";
    }
    const litert::ElementType scale_elem = scales.ElementType();
    const int32_t type_code =
        scale_elem == litert::ElementType::Float32
            ? 0
            : (scale_elem == litert::ElementType::Float16 ? 1 : -1);
    if (type_code < 0 || (i > 3 && type_code != moe.scale_type)) {
      return "scale_tensor";
    }
    if (weight_type == "int8") {
      // INT8 kernels take one FP32 scale per (row, expert).
      if (type_code != 0 ||
          scales.Weights().Bytes().size() != piece_rows * sizeof(float)) {
        return "scale_tensor";
      }
    } else if (MoeScaleRepeat(scales.Weights().Bytes().size(),
                              type_code == 0 ? 4 : 2, piece_rows,
                              columns) == 0) {
      return "scale_tensor";
    }
    moe.scale_type = type_code;

    float piece_zp = 0.0f;
    if (const char* rec_err = moe_sbr_internal::ValidateWeightRecord(
            weights, scales, weight_type, &piece_zp);
        rec_err != nullptr) {
      return rec_err;
    }
    if (i == 3) {
      first_zp = piece_zp;
    } else if (piece_zp != first_zp) {
      return "zero_point_mismatch";
    }
  }

  if (weight_type == "int4") {
    moe.weight_encoding = kMoeWeightsInt4;
  } else if (weight_type == "int2") {
    moe.weight_encoding =
        first_zp == -0.5f ? kMoeWeightsCenteredInt2 : kMoeWeightsInt2;
  } else {
    moe.weight_encoding = kMoeWeightsInt8;
  }

  // per_expert_scale [experts] FP32 constant.
  const litert::compiler::Tensor expert_scale = inputs[9];
  if (expert_scale.ElementType() != litert::ElementType::Float32 ||
      !expert_scale.HasWeights() ||
      expert_scale.Weights().Bytes().size() !=
          static_cast<size_t>(moe.experts) * sizeof(float)) {
    return "expert_scale_tensor";
  }

  // Rotation matrices: constant 2D square float tensors matching hidden_dim.
  if (has_q2) {
    int32_t d = 0;
    if (const char* err = moe_sbr_internal::ValidateRotationTensor(
            inputs[moe.hidden_rot_q2_index], &d);
        err != nullptr) {
      return err;
    }
    if (moe.hidden_dim % d != 0) {
      return "rotation_dims";
    }
    const int32_t m = moe.hidden_dim / d;
    if (has_q1) {
      int32_t q1_dim = 0;
      if (const char* err = moe_sbr_internal::ValidateRotationTensor(
              inputs[moe.hidden_rot_q1_index], &q1_dim);
          err != nullptr) {
        return err;
      }
      if (q1_dim != m) {
        return "rotation_dims";
      }
    }
    moe.hidden_rot_d = d;
    moe.hidden_rot_m = m;
  }

  // Kernel shape invariants (pure integer portion of LiteRtNvidiaMoeSupports
  // and LiteRtNvidiaMoeHiddenRotationSupports).
  constexpr int32_t kMaxTopK = 32;
  constexpr int32_t kMaxExperts = 1024;
  if (moe.top_k > kMaxTopK || moe.experts > kMaxExperts || moe.model_dim < 32 ||
      moe.model_dim % 32 != 0 || moe.hidden_dim < 32 ||
      moe.hidden_dim % 32 != 0 ||
      static_cast<int64_t>(moe.rows) * moe.top_k >
          std::numeric_limits<int32_t>::max() / 4) {
    return "kernel_shape";
  }
  if (has_q2 && (moe.hidden_rot_d > kMoeHiddenRotationMaxDim ||
                 moe.hidden_rot_m > kMoeHiddenRotationMaxDim)) {
    return "kernel_shape";
  }

  if (out != nullptr) {
    *out = moe;
  }
  return nullptr;
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_MOE_SBR_OP_H_
