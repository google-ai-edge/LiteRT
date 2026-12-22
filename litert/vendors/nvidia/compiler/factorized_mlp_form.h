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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_FACTORIZED_MLP_FORM_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_FACTORIZED_MLP_FORM_H_

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <vector>

#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers

// Pure-host contract for factorized-MLP StableHLO composites lowered to the
// centered-INT2 quantized factorized-MLP CUDA kernels:
//  - carved form (`odml.factorized_mlp`): 6 stage scales (`scale_in` ..
//    `scale_out`), optional `activation == "silu"`, other attributes ignored;
//  - exported form (`odml.blocked_ffw`, `odml.block_ffw`): 8 per-stage
//    input/output scales (`u1|u2|d1|d2` x `_in_scale|_out_scale`) with matching
//    paired scales (`u2_in_scale == u1_out_scale`,
//    `d2_in_scale == d1_out_scale`), optional `activation` (`"silu"` or
//    `"swish"`), and an explicit allow-list rejecting dynamic quantization
//    specs (`*_quant_spec`) and any unknown attribute.
//
// Plain functions without TensorRT or CUDA headers, so that host CPU tests and
// Windows non-CUDA builds cover them directly.
namespace litert::nvidia {

inline constexpr char kCarvedFactorizedMlpName[] = "odml.factorized_mlp";
inline constexpr char kExportedBlockedFfwName[] = "odml.blocked_ffw";
inline constexpr char kExportedBlockFfwName[] = "odml.block_ffw";

enum class FactorizedMlpForm {
  kNone,
  kCarved,
  kExported,
};

inline FactorizedMlpForm FactorizedMlpFormOf(absl::string_view name) {
  if (name == kCarvedFactorizedMlpName) {
    return FactorizedMlpForm::kCarved;
  }
  if (name == kExportedBlockedFfwName || name == kExportedBlockFfwName) {
    return FactorizedMlpForm::kExported;
  }
  return FactorizedMlpForm::kNone;
}

// Validates the FP32 zero-point tensor of a centered INT2 blockwise weight
// tensor of shape `weight_dims` quantized along `input_axis`. Accepts either:
//  - per-output dims: `zp_dims[d] == (d == input_axis ? 1 : weight_dims[d])`,
//    with one `-0.5f` per output; or
//  - one-element broadcast dims: `[1] * rank` (`zp_dims[d] == 1` for every d),
//    with a single `-0.5f` value.
// Rejects any other shape (rank 0, wrong rank, partial broadcast, non-positive
// dims, or byte count mismatch) and any value other than `-0.5f`.
inline bool IsCenteredInt2ZeroPoints(absl::Span<const int64_t> weight_dims,
                                     size_t input_axis,
                                     absl::Span<const int64_t> zp_dims,
                                     absl::Span<const uint8_t> zp_bytes) {
  if (weight_dims.empty() || input_axis >= weight_dims.size() ||
      zp_dims.size() != weight_dims.size()) {
    return false;
  }
  bool is_unit = true;
  bool is_per_output = true;
  size_t outputs = 1;
  constexpr size_t kMaxElements =
      std::numeric_limits<size_t>::max() / sizeof(float);
  for (size_t d = 0; d < weight_dims.size(); ++d) {
    if (weight_dims[d] <= 0 || zp_dims[d] <= 0) {
      return false;
    }
    if (zp_dims[d] != 1) {
      is_unit = false;
    }
    const int64_t expected_dim = (d == input_axis ? 1 : weight_dims[d]);
    if (zp_dims[d] != expected_dim) {
      is_per_output = false;
    }
    if (d != input_axis) {
      const uint64_t dim = static_cast<uint64_t>(weight_dims[d]);
      if (dim > kMaxElements || outputs > kMaxElements / dim) {
        return false;
      }
      outputs *= static_cast<size_t>(dim);
    }
  }
  if (!is_unit && !is_per_output) {
    return false;
  }
  const size_t expected_elements = is_unit ? 1u : outputs;
  if (zp_bytes.size() != expected_elements * sizeof(float)) {
    return false;
  }
  for (size_t i = 0; i < expected_elements; ++i) {
    float value = 0.0f;
    std::memcpy(&value, zp_bytes.data() + i * sizeof(float), sizeof(float));
    if (value != -0.5f) {
      return false;
    }
  }
  return true;
}

// Validated dimensions shared between partition-time composite matching and
// compile-time lowering (`LowerQuantFactorizedMlp`).
struct FactorizedMlpShape {
  int32_t up1_rows = 0;
  int32_t up1_columns = 0;
  int32_t blocks = 0;
  int32_t up2_in = 0;
  int32_t up2_out = 0;
  int32_t down1_out = 0;
  int32_t down2_rows = 0;
  int32_t down2_columns = 0;
};

// Validates the six weight shapes `[up1_a, up1_b, up2, down1, down2_a,
// down2_b]` against both the stage dimension relations and the centered-INT2
// row-kernel alignment requirements (`rows / segments % 8 == 0`,
// `columns % 16 == 0`). Edge weights must be rank 2 `[O, I]`; block weights
// must be rank 3 `[B, I, O]` or rank 4 `[1, B, I, O]`.
inline std::optional<FactorizedMlpShape> ValidateFactorizedMlpWeightDims(
    const std::array<absl::Span<const int64_t>, 6>& weight_dims) {
  constexpr int64_t kMaxI32 = std::numeric_limits<int32_t>::max();
  for (int i = 0; i < 6; ++i) {
    const absl::Span<const int64_t> dims = weight_dims[i];
    const bool is_block = (i == 2 || i == 3);
    if (is_block) {
      if (dims.size() != 3 && !(dims.size() == 4 && dims[0] == 1)) {
        return std::nullopt;
      }
    } else if (dims.size() != 2) {
      return std::nullopt;
    }
    for (const int64_t d : dims) {
      if (d <= 0 || d > kMaxI32) {
        return std::nullopt;
      }
    }
  }

  const int64_t up1_rows = weight_dims[0][0];
  const int64_t up1_columns = weight_dims[0][1];
  if (weight_dims[1][0] != up1_rows || weight_dims[1][1] != up1_columns) {
    return std::nullopt;
  }

  const size_t up2_rank = weight_dims[2].size();
  const int64_t blocks = weight_dims[2][up2_rank - 3];
  const int64_t up2_in = weight_dims[2][up2_rank - 2];
  const int64_t up2_out = weight_dims[2][up2_rank - 1];

  const size_t down1_rank = weight_dims[3].size();
  const int64_t down1_blocks = weight_dims[3][down1_rank - 3];
  const int64_t down1_in = weight_dims[3][down1_rank - 2];
  const int64_t down1_out = weight_dims[3][down1_rank - 1];

  const int64_t down2_rows = weight_dims[4][0];
  const int64_t down2_columns = weight_dims[4][1];
  if (weight_dims[5][0] != down2_rows || weight_dims[5][1] != down2_columns) {
    return std::nullopt;
  }

  // Stage dimension relations and int32 kernel-parameter bounds.
  if (up1_rows % blocks != 0 || up2_in != 2 * (up1_rows / blocks) ||
      down1_blocks != blocks || down1_in != up2_out || down1_out % 2 != 0 ||
      down2_columns != blocks * (down1_out / 2)) {
    return std::nullopt;
  }
  if (up1_rows > kMaxI32 / 2 || up1_columns > kMaxI32 / 2 ||
      down2_rows > kMaxI32 / 2 || up2_out > kMaxI32 / blocks ||
      down1_out > kMaxI32 / blocks) {
    return std::nullopt;
  }

  // Centered-INT2 row-kernel alignment across all four stages
  // (kRowsPerBlock = 8, 32 / 2 = 16 columns per 32-bit word).
  if (up1_rows % 8 != 0 || up1_columns % 16 != 0 || up2_in % 16 != 0 ||
      up2_out % 16 != 0 || down1_out % 8 != 0 || down2_rows % 8 != 0 ||
      down2_columns % 16 != 0) {
    return std::nullopt;
  }

  return FactorizedMlpShape{
      static_cast<int32_t>(up1_rows),   static_cast<int32_t>(up1_columns),
      static_cast<int32_t>(blocks),     static_cast<int32_t>(up2_in),
      static_cast<int32_t>(up2_out),    static_cast<int32_t>(down1_out),
      static_cast<int32_t>(down2_rows), static_cast<int32_t>(down2_columns),
  };
}

// Host-testable operand facts extracted from a factorized-MLP composite op.
struct FactorizedMlpOperandFacts {
  size_t num_inputs = 0;
  size_t num_outputs = 0;
  bool x_constant = false;
  bool x_is_float16 = false;
  bool out_is_float16 = false;
  std::vector<int64_t> x_dims;
  std::vector<int64_t> out_dims;
  std::array<std::vector<int64_t>, 6> weight_dims;
  std::array<bool, 6> weight_centered_int2 = {};
};

// Validates the operands of a factorized-MLP composite. Returns nullptr if
// valid (optionally populating `*shape_out`), otherwise a stable reject token:
// `"operands"`, `"x_type"`, `"weights_form"`, or `"shape"`.
inline const char* FactorizedMlpOperandReason(
    const FactorizedMlpOperandFacts& facts,
    FactorizedMlpShape* shape_out = nullptr) {
  if (facts.num_inputs != 7 || facts.num_outputs != 1 || facts.x_constant) {
    return "operands";
  }
  if (!facts.x_is_float16 || !facts.out_is_float16) {
    return "x_type";
  }
  for (int i = 0; i < 6; ++i) {
    if (!facts.weight_centered_int2[i]) {
      return "weights_form";
    }
  }

  std::array<absl::Span<const int64_t>, 6> weight_spans;
  for (int i = 0; i < 6; ++i) {
    weight_spans[i] = facts.weight_dims[i];
  }
  const std::optional<FactorizedMlpShape> shape =
      ValidateFactorizedMlpWeightDims(weight_spans);
  if (!shape.has_value()) {
    return "shape";
  }

  if (facts.x_dims.size() < 2 || facts.out_dims.size() != facts.x_dims.size()) {
    return "shape";
  }
  constexpr int64_t kMaxI32 = std::numeric_limits<int32_t>::max();
  int64_t rows = 1;
  for (size_t d = 0; d + 1 < facts.x_dims.size(); ++d) {
    if (facts.x_dims[d] <= 0 || facts.x_dims[d] != facts.out_dims[d] ||
        rows > kMaxI32 / facts.x_dims[d]) {
      return "shape";
    }
    rows *= facts.x_dims[d];
  }
  if (facts.x_dims.back() != 2 * int64_t{shape->up1_columns} ||
      facts.out_dims.back() != 2 * int64_t{shape->down2_rows}) {
    return "shape";
  }
  if (shape_out != nullptr) {
    *shape_out = *shape;
  }
  return nullptr;
}

namespace factorized_mlp_internal {

inline const char* ReadPositiveFiniteScale(const flexbuffers::Map& map,
                                           const char* key, float* out) {
  const flexbuffers::Reference ref = map[key];
  if (ref.IsNull()) {
    return "scale_missing";
  }
  if (!ref.IsNumeric()) {
    return "scale_type";
  }
  const double value = ref.AsDouble();
  const float narrowed = static_cast<float>(value);
  if (!std::isfinite(value) || !(value > 0.0) || !std::isfinite(narrowed) ||
      !(narrowed > 0.0f)) {
    return "scale_value";
  }
  *out = narrowed;
  return nullptr;
}

}  // namespace factorized_mlp_internal

// Parses the FlexBuffers attribute map of a factorized-MLP composite into the
// six stage scales `[in, up1, up2, act, down1, out]`. Returns nullptr on
// success, otherwise a stable reject token:
// `"dynamic_quant"`, `"unknown_attribute"`, `"activation"`, `"scale_missing"`,
// `"scale_type"`, `"scale_value"`, or `"scale_pair"`.
inline const char* ParseFactorizedMlpAttributes(FactorizedMlpForm form,
                                                const flexbuffers::Map& map,
                                                float scales[6]) {
  namespace detail = factorized_mlp_internal;
  if (form == FactorizedMlpForm::kCarved) {
    constexpr const char* kCarvedScales[6] = {
        "scale_in",  "scale_up1",   "scale_up2",
        "scale_act", "scale_down1", "scale_out",
    };
    for (int i = 0; i < 6; ++i) {
      if (const char* reason = detail::ReadPositiveFiniteScale(
              map, kCarvedScales[i], &scales[i]);
          reason != nullptr) {
        return reason;
      }
    }
    const flexbuffers::Reference activation = map["activation"];
    if (!activation.IsNull()) {
      if (!activation.IsString()) {
        return "activation";
      }
      const auto str = activation.AsString();
      if (absl::string_view(str.c_str(), str.size()) != "silu") {
        return "activation";
      }
    }
    return nullptr;
  }

  if (form != FactorizedMlpForm::kExported) {
    return "operands";
  }

  // Exported form uses an explicit allow-list so dynamic quantization specs or
  // unrecognized attributes decline cleanly to the composite's decomposition.
  constexpr absl::string_view kAllowedKeys[9] = {
      "activation",   "u1_in_scale",  "u1_out_scale",
      "u2_in_scale",  "u2_out_scale", "d1_in_scale",
      "d1_out_scale", "d2_in_scale",  "d2_out_scale",
  };
  constexpr absl::string_view kQuantSpecSuffix = "_quant_spec";
  bool has_unknown = false;
  const auto keys = map.Keys();
  for (size_t i = 0; i < keys.size(); ++i) {
    const absl::string_view key(keys[i].AsKey());
    if (key.size() >= kQuantSpecSuffix.size() &&
        key.substr(key.size() - kQuantSpecSuffix.size()) == kQuantSpecSuffix) {
      return "dynamic_quant";
    }
    bool allowed = false;
    for (const absl::string_view name : kAllowedKeys) {
      if (key == name) {
        allowed = true;
        break;
      }
    }
    if (!allowed) {
      has_unknown = true;
    }
  }
  if (has_unknown) {
    return "unknown_attribute";
  }

  const flexbuffers::Reference activation = map["activation"];
  if (!activation.IsNull()) {
    if (!activation.IsString()) {
      return "activation";
    }
    const auto str = activation.AsString();
    const absl::string_view act(str.c_str(), str.size());
    if (act != "silu" && act != "swish") {
      return "activation";
    }
  }

  constexpr const char* kExportedScales[6] = {
      "u1_in_scale", "u1_out_scale", "u2_out_scale",
      "d1_in_scale", "d1_out_scale", "d2_out_scale",
  };
  for (int i = 0; i < 6; ++i) {
    if (const char* reason = detail::ReadPositiveFiniteScale(
            map, kExportedScales[i], &scales[i]);
        reason != nullptr) {
      return reason;
    }
  }
  float u2_in = 0.0f;
  if (const char* reason =
          detail::ReadPositiveFiniteScale(map, "u2_in_scale", &u2_in);
      reason != nullptr) {
    return reason;
  }
  float d2_in = 0.0f;
  if (const char* reason =
          detail::ReadPositiveFiniteScale(map, "d2_in_scale", &d2_in);
      reason != nullptr) {
    return reason;
  }
  if (u2_in != scales[1] || d2_in != scales[4]) {
    return "scale_pair";
  }
  return nullptr;
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_FACTORIZED_MLP_FORM_H_
