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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_LUT_MOE_PLUGIN_OP_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_LUT_MOE_PLUGIN_OP_H_

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "litert/c/litert_common.h"
#include "litert/cc/litert_element_type.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/vendors/nvidia/compiler/lut_moe_plugin_fields.h"
#include "litert/vendors/nvidia/compiler/windowed_moe_op.h"
#include "weight_loader/streaming/lut_moe_record_layout.h"
#include "weight_loader/streaming/lut_op_schema.h"
#include "weight_loader/streaming/stream_packing.h"

namespace litert::nvidia::lut_ops {

inline constexpr char kSwitch[] = "LITERT_NVIDIA_TENSORRT_LUT_MOE";
// The first compiler cache schema that emits the LUT family of plugins.
inline constexpr uint32_t kCacheSchema = 87;

inline bool Enabled() {
  const char* value = std::getenv(kSwitch);
  return !value || std::strcmp(value, "0") != 0;
}

// The compiler context exposes the same names and FlexBuffer maps for custom
// and composite forms as for the windowed operators.
inline const char* Name(const compiler::Op& op) {
  std::string name;
  if (!windowed_moe_op_internal::GetWindowedOpName(op, &name)) return nullptr;
  if (name == weight_loader::streaming::kLutMoeOp) {
    return weight_loader::streaming::kLutMoeOp;
  }
  if (name == weight_loader::streaming::kLutLinearOp) {
    return weight_loader::streaming::kLutLinearOp;
  }
  return nullptr;
}

struct Parsed {
  int32_t rows = 0;
  int32_t columns = 0;
  int32_t channels = 0;
  int32_t bits = 0;
  bool moe = false;
  bool streamed = false;
  uint32_t external_buffer_id = 0;
  weight_loader::streaming::LutMoeParams experts;
  weight_loader::streaming::LutLinearParams linear;
};

inline bool Dimensions(const compiler::Tensor& t, std::vector<int32_t>* dims) {
  auto type = t.RankedTensorType();
  if (!type) return false;
  auto shape = type->Layout().Dimensions();
  if (shape.empty()) return false;
  for (int d : shape) {
    if (d < 1) return false;
  }
  dims->assign(shape.begin(), shape.end());
  return true;
}

inline bool ByteMatrix(const compiler::Tensor& t, int rows, int cols) {
  std::vector<int32_t> dims;
  return t.ElementType() == ElementType::UInt8 && !t.DefiningOp() &&
         Dimensions(t, &dims) && dims.size() == 2 && dims[0] == rows &&
         dims[1] == cols &&
         t.Weights().Bytes().size() == static_cast<uint64_t>(rows) * cols;
}

inline bool SameGeometry(const weight_loader::streaming::LutMoeRecordLayout& a,
                         const weight_loader::streaming::LutMoeRecordLayout& b) {
  return a.num_experts == b.num_experts && a.model_dim == b.model_dim &&
         a.hidden_dim == b.hidden_dim && a.code_format == b.code_format &&
         a.scale_format == b.scale_format && a.block == b.block &&
         a.header_bytes == b.header_bytes && a.record_stride == b.record_stride &&
         a.record_alignment == b.record_alignment &&
         a.up_codes_offset == b.up_codes_offset &&
         a.up_scales_offset == b.up_scales_offset &&
         a.down_codes_offset == b.down_codes_offset &&
         a.down_scales_offset == b.down_scales_offset;
}

// Return a stable diagnostic for a declined op, or null and its lowering
// parameters. A streamed bank is resolved by buffer id before asking for
// bytes: it is intentionally not mapped into the compiler process.
inline const char* Parse(const compiler::Op& op, Parsed* result,
                         const WindowedMoeStreamSourceMap* sources =
                             CurrentTensorRtWeightStreamSources(),
                         bool enabled = Enabled()) {
  namespace ws = weight_loader::streaming;
  if (!enabled) return "switch_off";
  const char* name = Name(op);
  const uint8_t* attrs = nullptr;
  size_t size = 0;
  if (!name || !windowed_moe_op_internal::GetWindowedOpAttrs(op, &attrs, &size)) {
    return "unsupported_form";
  }
  Parsed p;
  p.moe = std::strcmp(name, ws::kLutMoeOp) == 0;
  const auto in = op.Inputs();
  const auto out = op.Outputs();
  if ((p.moe ? in.size() != 4 : (in.size() != 2 && in.size() != 3)) ||
      out.size() != 1) {
    return "arity";
  }
  const auto type = in[0].ElementType();
  std::vector<int32_t> x, y;
  if ((type != ElementType::Float32 && type != ElementType::BFloat16) ||
      type != out[0].ElementType() || !Dimensions(in[0], &x) ||
      !Dimensions(out[0], &y)) {
    return "activation_type";
  }
  p.columns = x.back();
  p.channels = y.back();
  if (p.columns % 64 || (p.moe && p.columns != p.channels)) return "dims";
  p.rows = 1;
  for (size_t i = 0; i + 1 < x.size(); ++i) {
    if (p.rows > INT32_MAX / x[i]) return "rows";
    p.rows *= x[i];
  }
  x.back() = p.channels;
  if (x != y) return "dims";
  if (!p.moe) {
    auto& l = p.linear;
    if (ws::ParseLutLinear(attrs, size, &l) != kLiteRtStatusOk) return "format";
    p.bits = lut_plugin::CodeBits(l.code_format, l.scale_format, l.block);
    if (!p.bits || in.size() != (l.block ? 3 : 2) ||
        !ByteMatrix(in[1], p.channels, p.columns / (8 / p.bits)) ||
        (l.block && !ByteMatrix(in[2], p.channels, p.columns / l.block))) {
      return "linear_weights";
    }
  } else {
    if (ws::ParseLutMoe(attrs, size, &p.experts) != kLiteRtStatusOk) {
      return "format";
    }
    auto& l = p.experts.layout;
    const int k = p.experts.top_k;
    p.bits = lut_plugin::CodeBits(l.code_format, l.scale_format, l.block);
    if (!p.bits || l.num_experts > 1024 || k > 32 ||
        p.rows > (INT32_MAX / 2) / k ||
        l.model_dim != static_cast<uint32_t>(p.columns) ||
        l.hidden_dim > INT32_MAX) {
      return "dims";
    }
    x.back() = k;
    std::vector<int32_t> ids, weights;
    if (in[1].ElementType() != ElementType::Int32 ||
        in[2].ElementType() != ElementType::Float32 ||
        !Dimensions(in[1], &ids) || !Dimensions(in[2], &weights) ||
        ids != x || weights != x) {
      return "routes";
    }
    const auto& bank = in[3];
    // IsSubgraphInput() also describes a zero-byte external bank. Resolve
    // only through the explicit source table or a complete resident header.
    if (bank.ElementType() != ElementType::UInt8 || bank.DefiningOp()) {
      return "bank_type";
    }
    std::vector<int32_t> bank_dims;
    if (!Dimensions(bank, &bank_dims) ||
        !((bank_dims.size() == 1 &&
           static_cast<uint64_t>(bank_dims[0]) == l.bank_bytes()) ||
          (bank_dims.size() == 2 &&
           static_cast<uint32_t>(bank_dims[0]) == l.num_experts &&
           static_cast<uint32_t>(bank_dims[1]) == l.record_stride))) {
      return "bank_dims";
    }
    const int id = bank.Weights().BufferId();
    if (id >= 0 && sources && sources->count(id)) {
      const auto& source = sources->at(id);
      if (source.model_buffer_id != id ||
          source.packing != ws::kLutMoeRecordsPackingV1 ||
          source.length != l.bank_bytes()) {
        return "bank_source";
      }
      p.streamed = true;
      p.external_buffer_id = source.external_buffer_id;
    } else {
      auto bytes = bank.Weights().Bytes();
      if (bytes.empty()) return "missing_stream_source";
      ws::LutMoeRecordLayout header;
      if (ws::ParseLutMoeBankHeader(bytes.data(), bytes.size(), bytes.size(),
                                    &header, nullptr) != kLiteRtStatusOk ||
          !SameGeometry(l, header)) {
        return "bank_header";
      }
      l.tensor_scales_offset = header.tensor_scales_offset;
    }
  }
  if (result) *result = p;
  return nullptr;
}

}  // namespace litert::nvidia::lut_ops

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_LUT_MOE_PLUGIN_OP_H_
