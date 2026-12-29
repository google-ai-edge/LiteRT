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

#include "weight_loader/streaming/lut_op_schema.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "litert/c/litert_common.h"
#include "weight_loader/streaming/lut_moe_record_layout.h"
#include "weight_loader/streaming/windowed_op_schema.h"

namespace weight_loader::streaming {
namespace {

// Both schemas use the same table ids and activation encoding. Read only
// verified FlexBuffers and leave the caller's result unchanged on errors.
class Attributes {
 public:
  Attributes(const char* op, std::string* error) : op_(op), error_(error) {}

  bool Read(const uint8_t* data, size_t size) {
    return schema_internal::GetAttributeMap(data, size, op_, &map_, error_) ==
           kLiteRtStatusOk;
  }

  bool Integer(const char* key, uint32_t* out, bool optional = false) const {
    int64_t value = *out;
    if (schema_internal::ReadInt(map_, op_, key, !optional, 0, UINT32_MAX,
                                 &value, nullptr, error_) != kLiteRtStatusOk) {
      return false;
    }
    *out = static_cast<uint32_t>(value);
    return true;
  }

  bool Float(const char* key, float* out) const {
    const auto ref = map_[key];
    if (ref.IsNull()) return true;
    if (!ref.IsNumeric() || !std::isfinite(ref.AsDouble()) ||
        std::abs(ref.AsDouble()) > std::numeric_limits<float>::max()) {
      schema_internal::Fail(error_, std::string(op_) + ": invalid " + key);
      return false;
    }
    *out = static_cast<float>(ref.AsDouble());
    return true;
  }

  bool Common(LutLinearParams* p, bool linear) const {
    if (!Integer("code_format", &p->code_format) ||
        !Integer("scale_format", &p->scale_format) ||
        !Integer("block", &p->block) ||
        !Float("activation_limit", &p->activation_limit)) {
      return false;
    }
    const bool per_tensor = linear && p->code_format == kLutMoeCodeFormatE4m3 &&
                            p->scale_format == 0 && p->block == 0;
    if (!per_tensor && !IsLutMoeFormatCombination(p->code_format,
                                                  p->scale_format, p->block)) {
      schema_internal::Fail(error_, std::string(op_) + ": invalid LUT format");
      return false;
    }
    std::string activation = linear ? "none" : "relu2";
    if (schema_internal::ReadString(map_, op_, "activation", &activation,
                                    error_) != kLiteRtStatusOk) {
      return false;
    }
    if (activation == "relu2") {
      p->activation = kLutMoeActivationReluSquare;
    } else if (activation == "relu") {
      p->activation = kLutMoeActivationRelu;
    } else if (!linear || activation != "none") {
      schema_internal::Fail(error_, std::string(op_) + ": invalid activation");
      return false;
    }
    return true;
  }

 private:
  const char* op_;
  std::string* error_;
  flexbuffers::Map map_ = flexbuffers::Map::EmptyMap();
};

template <typename Params>
void WriteCommon(flexbuffers::Builder& b, const Params& p) {
  b.Int("code_format", p.code_format);
  b.Int("scale_format", p.scale_format);
  b.Int("block", p.block);
  b.String("activation", p.activation == kLutMoeActivationReluSquare ? "relu2"
                         : p.activation == kLutMoeActivationRelu     ? "relu"
                                                                      : "none");
  b.Float("activation_limit", p.activation_limit);
}

}  // namespace

LiteRtStatus ParseLutLinear(const uint8_t* data, size_t size,
                            LutLinearParams* params, std::string* error) {
  Attributes a(kLutLinearOp, error);
  LutLinearParams p;
  if (!params || !a.Read(data, size) || !a.Common(&p, true) ||
      !a.Float("tensor_scale", &p.tensor_scale)) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *params = p;
  return kLiteRtStatusOk;
}

LiteRtStatus ParseLutMoe(const uint8_t* data, size_t size, LutMoeParams* params,
                         std::string* error) {
  Attributes a(kLutMoeOp, error);
  LutLinearParams common;
  uint32_t e = 0, k = 0, d = 0, h = 0, alignment = 4096;
  if (!params || !a.Read(data, size) || !a.Common(&common, false) ||
      !a.Integer("num_experts", &e) || !a.Integer("top_k", &k) ||
      !a.Integer("model_dim", &d) || !a.Integer("hidden_dim", &h) ||
      !a.Integer("record_alignment", &alignment, true)) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (k == 0 || k > e || e > INT32_MAX || d > INT32_MAX || h > INT32_MAX ||
      alignment < 4096 || (alignment & (alignment - 1)) != 0) {
    return schema_internal::Fail(error, "odml.lut_moe: invalid shape or alignment");
  }
  LutMoeRecordLayout l = LutMoeRecordLayout::Canonical(
      e, d, h, common.code_format, common.scale_format, common.block, alignment);
  l.activation = common.activation;
  // The bank header uses zero for all unclamped activations.
  l.activation_limit = common.activation_limit > 0 ? common.activation_limit : 0;
  if (!a.Integer("header_bytes", &l.header_bytes, true) ||
      !a.Integer("record_stride", &l.record_stride, true) ||
      !a.Integer("up_codes_offset", &l.up_codes_offset, true) ||
      !a.Integer("up_scales_offset", &l.up_scales_offset, true) ||
      !a.Integer("down_codes_offset", &l.down_codes_offset, true) ||
      !a.Integer("down_scales_offset", &l.down_scales_offset, true) ||
      !a.Integer("tensor_scales_offset", &l.tensor_scales_offset, true)) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const auto status = ValidateLutMoeRecordLayout(l, l.bank_bytes(), error);
  if (status == kLiteRtStatusOk) *params = {l, static_cast<int32_t>(k)};
  return status;
}

std::vector<uint8_t> SerializeLutMoe(const LutMoeParams& p) {
  const auto& l = p.layout;
  flexbuffers::Builder b;
  b.Map([&] {
    WriteCommon(b, l);
    b.Int("num_experts", l.num_experts);
    b.Int("top_k", p.top_k);
    b.Int("model_dim", l.model_dim);
    b.Int("hidden_dim", l.hidden_dim);
    b.Int("header_bytes", l.header_bytes);
    b.Int("record_stride", l.record_stride);
    b.Int("record_alignment", l.record_alignment);
    b.Int("up_codes_offset", l.up_codes_offset);
    b.Int("up_scales_offset", l.up_scales_offset);
    b.Int("down_codes_offset", l.down_codes_offset);
    b.Int("down_scales_offset", l.down_scales_offset);
    b.Int("tensor_scales_offset", l.tensor_scales_offset);
  });
  b.Finish();
  return b.GetBuffer();
}

std::vector<uint8_t> SerializeLutLinear(const LutLinearParams& p) {
  flexbuffers::Builder b;
  b.Map([&] {
    WriteCommon(b, p);
    b.Float("tensor_scale", p.tensor_scale);
  });
  b.Finish();
  return b.GetBuffer();
}

}  // namespace weight_loader::streaming
