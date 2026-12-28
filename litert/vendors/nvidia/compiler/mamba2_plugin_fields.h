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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_MAMBA2_PLUGIN_FIELDS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_MAMBA2_PLUGIN_FIELDS_H_

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <optional>

#include "litert/vendors/nvidia/trtllm/mamba2_block_params.h"  // IWYU pragma: export

namespace litert::nvidia {

// The v1 plugin stores only INT32 scalars. The row count is not serialized:
// it comes from the profile at build time and the projection at execution.
struct Mamba2PluginFields {
  struct Scalar {
    const char* name;
    int32_t value;
  };
  static constexpr int32_t kCount = 13;
  using Blob = std::array<Scalar, kCount>;

  int32_t heads;
  int32_t head_dim;
  int32_t state_size;
  int32_t groups;
  int32_t norm_groups;
  int32_t conv_kernel;
  int32_t flags;
  int32_t activation_type;
  int32_t output_type;
  int32_t eps_bits;
  int32_t dt_min_bits;
  int32_t dt_max_bits;
  int32_t softplus_threshold_bits;

  static Mamba2PluginFields FromShape(const LiteRtNvidiaMamba2BlockShape& s,
                                      int32_t activation_type,
                                      int32_t output_type) noexcept {
    return {s.heads, s.head_dim, s.state_size, s.groups, s.norm_groups,
            s.conv_kernel, s.flags, activation_type, output_type,
            Bits(s.eps), Bits(s.dt_min), Bits(s.dt_max),
            Bits(s.softplus_threshold)};
  }

  LiteRtNvidiaMamba2BlockShape Shape(int32_t rows) const noexcept {
    return {rows, heads, head_dim, state_size, groups, norm_groups, conv_kernel,
            flags, Float(eps_bits), Float(dt_min_bits), Float(dt_max_bits),
            Float(softplus_threshold_bits)};
  }

  bool Valid(int32_t rows) const noexcept {
    const auto shape = Shape(rows);
    return (activation_type == 0 || activation_type == 1) &&
           (output_type == 0 || output_type == 1) &&
           LiteRtNvidiaMamba2BlockSupports(&shape);
  }

  Blob Serialize() const noexcept {
    Blob blob;
    for (int i = 0; i < kCount; ++i) {
      blob[i] = {kFields[i].name, this->*kFields[i].member};
    }
    return blob;
  }

  // The registry may supply fields in any order. Require every name once,
  // even for attributes (such as a type code) for which zero is valid.
  static std::optional<Mamba2PluginFields> Parse(const Blob& blob) noexcept {
    Mamba2PluginFields result{};
    std::array<bool, kCount> seen{};
    for (const Scalar& field : blob) {
      if (field.name == nullptr) return std::nullopt;
      int i = 0;
      while (i < kCount && std::strcmp(kFields[i].name, field.name) != 0) ++i;
      if (i == kCount || seen[i]) return std::nullopt;
      seen[i] = true;
      result.*kFields[i].member = field.value;
    }
    if (!result.Valid(1)) return std::nullopt;
    return result;
  }

  int32_t NumInputs() const noexcept {
    return (flags & kLiteRtNvidiaMamba2HasValid) ? 6 : 5;
  }

  // Dims has a rank (nbDims) and a fixed array (d) of 64-bit extents. Reject
  // bad ranks, dimensions and products before indexing, multiplying or casting.
  template <typename Dims>
  int32_t Rows(const Dims& projected) const noexcept {
    if (projected.nbDims < 2 ||
        projected.nbDims > static_cast<int32_t>(std::size(projected.d))) {
      return 0;
    }
    int32_t rows = 1;
    const int last = projected.nbDims - 1;
    for (int i = 0; i < last; ++i) {
      const int64_t dim = projected.d[i];
      if (dim <= 0 || dim > std::numeric_limits<int32_t>::max() / rows) {
        return 0;
      }
      rows *= static_cast<int32_t>(dim);
    }
    if (!Valid(rows) || projected.d[last] != Inner() + Channels() + heads) {
      return 0;
    }
    return rows;
  }

  // Infer all three concrete outputs and return the row count, or zero on
  // mismatch. The last input, if present, is a flat per-row mask.
  template <typename Dims>
  int32_t Infer(const Dims* inputs, int32_t count,
                Dims* outputs) const noexcept {
    if (inputs == nullptr || outputs == nullptr || count != NumInputs()) {
      return 0;
    }
    const int32_t rows = Rows(inputs[0]);
    if (rows == 0) return 0;
    const int32_t channels = Channels();
    auto matches = [&](int i, std::initializer_list<int64_t> dims) {
      return inputs[i].nbDims == static_cast<int32_t>(dims.size()) &&
             std::equal(dims.begin(), dims.end(), inputs[i].d);
    };
    if (!matches(1, {1, conv_kernel - 1, channels}) ||
        !matches(2, {1, heads, head_dim, state_size}) ||
        !matches(3, {conv_kernel, channels}) ||
        !matches(4, {channels + 3 * heads + Inner()}) ||
        (count == 6 && !matches(5, {rows}))) {
      return 0;
    }
    outputs[0] = inputs[0];
    outputs[0].d[inputs[0].nbDims - 1] = Inner();
    outputs[1] = inputs[1];
    outputs[2] = inputs[2];
    return rows;
  }

  // Use only on validated fields.
  int32_t Inner() const noexcept { return heads * head_dim; }
  int32_t Channels() const noexcept {
    return Inner() + 2 * groups * state_size;
  }

 private:
  struct Binding {
    const char* name;
    int32_t Mamba2PluginFields::*member;
  };
  static constexpr Binding kFields[kCount] = {
      {"heads", &Mamba2PluginFields::heads},
      {"head_dim", &Mamba2PluginFields::head_dim},
      {"state_size", &Mamba2PluginFields::state_size},
      {"groups", &Mamba2PluginFields::groups},
      {"norm_groups", &Mamba2PluginFields::norm_groups},
      {"conv_kernel", &Mamba2PluginFields::conv_kernel},
      {"flags", &Mamba2PluginFields::flags},
      {"activation_type", &Mamba2PluginFields::activation_type},
      {"output_type", &Mamba2PluginFields::output_type},
      {"eps", &Mamba2PluginFields::eps_bits},
      {"dt_min", &Mamba2PluginFields::dt_min_bits},
      {"dt_max", &Mamba2PluginFields::dt_max_bits},
      {"softplus_threshold", &Mamba2PluginFields::softplus_threshold_bits},
  };

  static int32_t Bits(float value) noexcept {
    static_assert(sizeof(float) == sizeof(int32_t));
    int32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
  }
  static float Float(int32_t bits) noexcept {
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
  }
};

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_MAMBA2_PLUGIN_FIELDS_H_
