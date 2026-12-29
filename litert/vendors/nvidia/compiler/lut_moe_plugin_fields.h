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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_LUT_MOE_PLUGIN_FIELDS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_LUT_MOE_PLUGIN_FIELDS_H_

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <tuple>

#include "litert/vendors/nvidia/trtllm/lut_linear_formats.h"

namespace litert::nvidia {

// The entire serialized state of either streamed plugin. The session supplies
// all record locations, tensor scales and device addresses when binding.
struct LutMoeCacheSpec {
  uint32_t external_buffer_id = 0;
  int32_t experts = 0;
  int32_t top_k = 0;
  int32_t model_dim = 0;
  int32_t hidden_dim = 0;
  int32_t code_format = 0;
  int32_t scale_format = 0;
  int32_t block = 0;
  int32_t activation_fn = 0;
  int32_t activation_type = 0;
  int32_t output_type = 0;
  float activation_limit = 0.0f;
};

namespace lut_plugin {

struct Resident {
  LutMoeCacheSpec spec;
  int32_t code_bits = 0;
  int64_t weight_offset = 0;
  int64_t holder_granule = 0;
  std::array<int64_t, 5> layout{};  // stride, then up and down codes/scales
  LiteRtNvidiaLutTables tables{};
};

struct Linear {
  int32_t rows = 0;
  int32_t columns = 0;
  int32_t code_bits = 0;
  int32_t block = 0;
  float tensor_scale = 1.0f;
  int32_t activation_fn = 0;
  int32_t activation_type = 0;
  int32_t output_type = 0;
  int64_t weight_offset = 0;
  int64_t holder_granule = 0;
  LiteRtNvidiaLutTables tables{};
  float activation_limit = 0.0f;
  int32_t code_format = 0;  // Zero means use the serialized tables verbatim.
  int32_t scale_format = 0;
};

inline bool ValidHolder(int64_t offset, int64_t granule) {
  if (granule == 0) return offset == 0;
  return granule >= 16 && (granule & (granule - 1)) == 0 && offset >= 0 &&
         offset % 16 == 0;
}

inline bool ValidType(int32_t type) { return type == 0 || type == 1; }

// Named formats are more restrictive than the original, arbitrary tables.
inline int32_t CodeBits(int32_t code, int32_t scale, int32_t block) {
  using lut::LutCodeFormat;
  using lut::LutScaleFormat;
  if (code == static_cast<int32_t>(LutCodeFormat::kE2m1)) {
    if (block == 16 && scale == static_cast<int32_t>(LutScaleFormat::kE4m3)) {
      return 4;
    }
    if (block == 32 && scale == static_cast<int32_t>(LutScaleFormat::kUe8m0)) {
      return 4;
    }
  }
  if (code == static_cast<int32_t>(LutCodeFormat::kE4m3)) {
    if (block == 0 && scale == static_cast<int32_t>(LutScaleFormat::kNone)) {
      return 8;
    }
    if (block == 32 && scale == static_cast<int32_t>(LutScaleFormat::kUe8m0)) {
      return 8;
    }
  }
  return 0;
}

inline bool Valid(const Linear& l) {
  if (l.rows <= 0 || l.columns <= 0 || l.columns % 64 != 0 ||
      !ValidHolder(l.weight_offset, l.holder_granule) ||
      !ValidType(l.activation_type) || !ValidType(l.output_type) ||
      l.activation_fn < 0 || l.activation_fn > 2 ||
      !std::isfinite(l.tensor_scale) || !std::isfinite(l.activation_limit)) {
    return false;
  }
  if (l.code_format == 0 && l.scale_format == 0) {
    return (l.code_bits == 4 || l.code_bits == 8) &&
           (l.block == 16 || l.block == 32 ||
            (l.code_bits == 8 && l.block == 0));
  }
  return l.code_bits != 0 &&
         l.code_bits == CodeBits(l.code_format, l.scale_format, l.block);
}

inline bool ValidShape(const LutMoeCacheSpec& s) {
  return s.experts >= 1 && s.experts <= 1024 && s.top_k >= 1 &&
         s.top_k <= 32 && s.model_dim > 0 && s.model_dim % 64 == 0 &&
         s.hidden_dim > 0 && s.hidden_dim % 64 == 0 &&
         (s.block == 16 || s.block == 32) &&
         (s.activation_fn == 1 || s.activation_fn == 2) &&
         ValidType(s.activation_type) && ValidType(s.output_type) &&
         std::isfinite(s.activation_limit);
}

inline bool Valid(const LutMoeCacheSpec& s) {
  return ValidShape(s) && s.top_k <= s.experts &&
         CodeBits(s.code_format, s.scale_format, s.block) != 0;
}

inline bool ValidLayout(const LutMoeCacheSpec& s, int32_t bits,
                        const std::array<int64_t, 5>& layout) {
  const int64_t stride = layout[0];
  if (stride <= 0 || stride % 16 != 0 || (bits != 4 && bits != 8) ||
      s.block <= 0) {
    return false;
  }
  const int64_t elements = static_cast<int64_t>(s.model_dim) * s.hidden_dim;
  const int64_t codes = elements / (8 / bits);
  const int64_t scales = elements / s.block;
  const auto fits = [stride](int64_t offset, int64_t size) {
    return offset >= 0 && offset % 16 == 0 && offset <= stride - size;
  };
  return fits(layout[1], codes) && fits(layout[2], scales) &&
         fits(layout[3], codes) && fits(layout[4], scales);
}

inline bool Valid(const Resident& r) {
  return ValidShape(r.spec) && ValidHolder(r.weight_offset, r.holder_granule) &&
         ValidLayout(r.spec, r.code_bits, r.layout) &&
         r.layout[0] <= (std::numeric_limits<int64_t>::max() - r.weight_offset) /
                            r.spec.experts;
}

// One schema per plan type drives both the creator's field names and the
// plugin's serialization and parsing. Fields borrow their parameter storage.
// WireField is a TensorRT PluginField in the plugins; host tests need no SDK.
enum class Type { kINT32, kINT64, kFLOAT32 };
struct Field {
  const char* name;
  void* data;
  Type type;
  int32_t length = 1;
  bool optional = false;

  template <class WireType>
  WireType Wire() const {
    if (type == Type::kINT32) return WireType::kINT32;
    if (type == Type::kINT64) return WireType::kINT64;
    return WireType::kFLOAT32;
  }
};

inline std::array<Field, 12> Fields(LutMoeCacheSpec& s) {
  return {{{"external_buffer_id", &s.external_buffer_id, Type::kINT32},
           {"experts", &s.experts, Type::kINT32},
           {"top_k", &s.top_k, Type::kINT32},
           {"model_dim", &s.model_dim, Type::kINT32},
           {"hidden_dim", &s.hidden_dim, Type::kINT32},
           {"code_format", &s.code_format, Type::kINT32},
           {"scale_format", &s.scale_format, Type::kINT32},
           {"block", &s.block, Type::kINT32},
           {"activation_fn", &s.activation_fn, Type::kINT32},
           {"activation_type", &s.activation_type, Type::kINT32},
           {"output_type", &s.output_type, Type::kINT32},
           {"activation_limit", &s.activation_limit, Type::kFLOAT32}}};
}

inline std::array<Field, 15> Fields(Resident& r) {
  auto& s = r.spec;
  return {{{"experts", &s.experts, Type::kINT32},
           {"top_k", &s.top_k, Type::kINT32},
           {"model_dim", &s.model_dim, Type::kINT32},
           {"hidden_dim", &s.hidden_dim, Type::kINT32},
           {"code_bits", &r.code_bits, Type::kINT32},
           {"block", &s.block, Type::kINT32},
           {"activation_fn", &s.activation_fn, Type::kINT32},
           {"activation_type", &s.activation_type, Type::kINT32},
           {"output_type", &s.output_type, Type::kINT32},
           {"weight_offset", &r.weight_offset, Type::kINT64},
           {"holder_granule", &r.holder_granule, Type::kINT64},
           {"layout", r.layout.data(), Type::kINT64, 5},
           {"code_lut", r.tables.code, Type::kFLOAT32, 256},
           {"scale_lut", r.tables.scale, Type::kFLOAT32, 256},
           {"activation_limit", &s.activation_limit, Type::kFLOAT32, 1, true}}};
}

inline std::array<Field, 15> Fields(Linear& l) {
  return {{{"rows", &l.rows, Type::kINT32},
           {"columns", &l.columns, Type::kINT32},
           {"code_bits", &l.code_bits, Type::kINT32},
           {"block", &l.block, Type::kINT32},
           {"tensor_scale", &l.tensor_scale, Type::kFLOAT32},
           {"activation_fn", &l.activation_fn, Type::kINT32},
           {"activation_type", &l.activation_type, Type::kINT32},
           {"output_type", &l.output_type, Type::kINT32},
           {"weight_offset", &l.weight_offset, Type::kINT64},
           {"holder_granule", &l.holder_granule, Type::kINT64},
           {"code_lut", l.tables.code, Type::kFLOAT32, 256},
           {"scale_lut", l.tables.scale, Type::kFLOAT32, 256},
           {"activation_limit", &l.activation_limit, Type::kFLOAT32, 1, true},
           {"code_format", &l.code_format, Type::kINT32, 1, true},
           {"scale_format", &l.scale_format, Type::kINT32, 1, true}}};
}

template <class WireField = Field>
struct PackedFields {
  int32_t count = 0;
  std::array<WireField, 15> fields{};

  template <class Params>
  static PackedFields Names() {
    Params params{};
    return PackedFields(params, /*names_only=*/true);
  }

  template <class Params>
  explicit PackedFields(Params& params, bool names_only = false) {
    using WireType = decltype(WireField::type);
    const auto schema = Fields(params);
    static_assert(std::tuple_size_v<decltype(schema)> <= 15);
    for (const Field& f : schema) {
      fields[count++] = {f.name, names_only ? nullptr : f.data,
                         f.Wire<WireType>(), f.length};
    }
  }
};

template <class WireField, class Params>
bool Unpack(const WireField* fields, int32_t count, Params* result) {
  Params params{};
  const auto schema = Fields(params);
  constexpr int32_t kCount = std::tuple_size_v<decltype(schema)>;
  if (fields == nullptr || count < 0 || count > kCount) return false;
  std::array<bool, kCount> seen{};
  for (int32_t i = 0; i < count; ++i) {
    const auto& f = fields[i];
    if (f.name == nullptr || f.data == nullptr) return false;
    int32_t j = 0;
    while (j < kCount && std::strcmp(f.name, schema[j].name) != 0) ++j;
    if (j == kCount || seen[j]) return false;
    const Field& expected = schema[j];
    if (f.type != expected.Wire<decltype(f.type)>() ||
        f.length != expected.length) {
      return false;
    }
    // Serialized fields need not be aligned for their original types.
    const int32_t bytes = expected.type == Type::kINT64 ? 8 : 4;
    std::memcpy(expected.data, f.data, bytes * f.length);
    seen[j] = true;
  }
  for (int32_t j = 0; j < kCount; ++j) {
    if (!seen[j] && !schema[j].optional) return false;
  }
  if (!Valid(params)) return false;
  *result = params;
  return true;
}

}  // namespace lut_plugin
}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_LUT_MOE_PLUGIN_FIELDS_H_
