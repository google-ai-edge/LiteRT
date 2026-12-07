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

#include "litert/vendors/nvidia/compiler/rotated_linear_gemm_group_plugin.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <utility>
#include <vector>

#include "cuda_runtime_api.h"
#include "driver_types.h"
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/rotated_linear_gemm.h"

namespace litert::nvidia {
namespace {

// Debug: LITERT_NVIDIA_PLUGIN_SKIP, a comma list of plugin families whose
// launches are skipped (the outputs are garbage): measures what each family
// costs a step. Read once per library.
bool SkipPluginFamily(const char* family) {
  static const char* const value = std::getenv("LITERT_NVIDIA_PLUGIN_SKIP");
  if (value == nullptr || value[0] == '\0') return false;
  const char* at = value;
  const size_t length = std::strlen(family);
  while (*at != '\0') {
    const char* end = std::strchr(at, ',');
    const size_t item =
        end == nullptr ? std::strlen(at) : static_cast<size_t>(end - at);
    if (item == length && std::strncmp(at, family, length) == 0) return true;
    if (end == nullptr) break;
    at = end + 1;
  }
  return false;
}

constexpr char kPluginName[] = "LiteRtNvidiaRotatedLinearGemmGroup";
constexpr char kPluginVersion[] = "1";
constexpr char kPluginNamespace[] = "";
constexpr char kColumnsField[] = "columns";
constexpr char kNumInputsField[] = "num_inputs";
constexpr char kNumKeysField[] = "num_keys";
constexpr char kNumMembersField[] = "num_members";
constexpr char kNumOutputsField[] = "num_outputs";
constexpr char kKeyDField[] = "key_d";
constexpr char kKeyTwoStageField[] = "key_two_stage";
constexpr char kKeyRotDInputField[] = "key_rot_d_input";
constexpr char kKeyRotMInputField[] = "key_rot_m_input";
constexpr char kMemberKeyField[] = "member_key";
constexpr char kMemberBitsField[] = "member_bits";
constexpr char kMemberChannelsField[] = "member_channels";
constexpr char kMemberCenteredField[] = "member_centered";
constexpr char kMemberWeightInputField[] = "member_weight_input";
constexpr char kMemberWeightOffsetField[] = "member_weight_offset";
constexpr char kMemberHolderGranuleField[] = "member_holder_granule";
constexpr char kMemberScaleOffsetField[] = "member_scale_offset";
constexpr char kMemberOutputIndexField[] = "member_output_index";
constexpr char kMemberOutputOffsetField[] = "member_output_offset";
constexpr char kOutputWidthsField[] = "output_widths";
constexpr int32_t kFields = 20;
constexpr int32_t kMaxGroupKeys = 32;
constexpr int32_t kMaxGroupMembers = 64;
constexpr int32_t kMaxGroupInputs = 256;

// The activation rows [..., columns] of a descriptor, or 0.
int64_t ActivationRows(const nvinfer1::Dims& dims, int32_t columns) noexcept {
  if (dims.nbDims < 1 || dims.d[dims.nbDims - 1] != columns) {
    return 0;
  }
  int64_t rows = 1;
  for (int32_t i = 0; i + 1 < dims.nbDims; ++i) {
    if (dims.d[i] <= 0 || dims.d[i] > std::numeric_limits<int32_t>::max() ||
        rows > std::numeric_limits<int32_t>::max() / dims.d[i]) {
      return 0;
    }
    rows *= dims.d[i];
  }
  return rows;
}

int64_t StaticElements(const nvinfer1::Dims& dims) noexcept {
  if (dims.nbDims < 1) return -1;
  int64_t count = 1;
  for (int32_t i = 0; i < dims.nbDims; ++i) {
    if (dims.d[i] < 0) return -1;
    if (dims.d[i] > 0 &&
        count > std::numeric_limits<int64_t>::max() / dims.d[i]) {
      return -1;
    }
    count *= dims.d[i];
  }
  return count;
}

bool BufferRangesOverlap(const void* a, size_t a_bytes, const void* b,
                         size_t b_bytes) noexcept {
  if (a == nullptr || b == nullptr || a_bytes == 0 || b_bytes == 0) {
    return false;
  }
  const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
  const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
  if (a0 == b0) return true;
  const uintptr_t a1 = a0 + a_bytes;
  const uintptr_t b1 = b0 + b_bytes;
  if (a1 < a0 || b1 < b0) return true;
  return a0 < b1 && b0 < a1;
}

const uint8_t* ResolveMemberWeights(const nvinfer1::Dims& dims,
                                    const void* input, int64_t weight_offset,
                                    int64_t holder_granule,
                                    size_t weight_bytes) noexcept {
  if (dims.nbDims != 1 || dims.d[0] <= 0 || input == nullptr) {
    return nullptr;
  }
  if (holder_granule == 0) {
    return static_cast<uint64_t>(dims.d[0]) >=
                   static_cast<uint64_t>(weight_bytes)
               ? static_cast<const uint8_t*>(input)
               : nullptr;
  }
  const uint64_t words = static_cast<uint64_t>(dims.d[0]);
  if (words > std::numeric_limits<uint64_t>::max() / sizeof(int64_t)) {
    return nullptr;
  }
  const uint64_t granule = static_cast<uint64_t>(holder_granule);
  const uint64_t holder_bytes = words * sizeof(int64_t);
  if (holder_bytes < granule || weight_offset < 0 ||
      static_cast<uint64_t>(weight_bytes) > holder_bytes - granule ||
      static_cast<uint64_t>(weight_offset) >
          holder_bytes - granule - static_cast<uint64_t>(weight_bytes)) {
    return nullptr;
  }
  const uintptr_t address = reinterpret_cast<uintptr_t>(input);
  const uintptr_t segment = (address + granule - 1) & ~(granule - 1);
  return reinterpret_cast<const uint8_t*>(segment) + weight_offset;
}

bool ValidateWeightInputDims(const nvinfer1::Dims& dims, int64_t weight_offset,
                             int64_t holder_granule, size_t weight_bytes,
                             bool allow_dynamic) noexcept {
  if (dims.nbDims != 1) return false;
  if (dims.d[0] < 0) return allow_dynamic;
  if (dims.d[0] == 0) return false;
  if (holder_granule == 0) {
    return static_cast<uint64_t>(dims.d[0]) >=
           static_cast<uint64_t>(weight_bytes);
  }
  const uint64_t words = static_cast<uint64_t>(dims.d[0]);
  if (words > std::numeric_limits<uint64_t>::max() / sizeof(int64_t)) {
    return false;
  }
  const uint64_t granule = static_cast<uint64_t>(holder_granule);
  const uint64_t holder_bytes = words * sizeof(int64_t);
  return holder_bytes >= granule && weight_offset >= 0 &&
         static_cast<uint64_t>(weight_bytes) <= holder_bytes - granule &&
         static_cast<uint64_t>(weight_offset) <=
             holder_bytes - granule - static_cast<uint64_t>(weight_bytes);
}

struct ValidatedGemmGroupConfig {
  RotatedLinearGroupSpec spec;
  std::vector<nvinfer1::DataType> input_types;
  std::vector<size_t> member_weight_bytes;
  int64_t required_scales = 0;  // C; last input requires >= 2 * C floats.
};

bool ValidateRotatedLinearGemmGroupSpec(const RotatedLinearGroupSpec& spec,
                                        ValidatedGemmGroupConfig* out) {
  if (out == nullptr) return false;
  if (!LiteRtNvidiaRotatedLinearGemmSupports(
          kLiteRtNvidiaRotatedLinearGemmTileRows, spec.columns,
          /*bit_width=*/4)) {
    return false;
  }
  if (spec.keys.empty() ||
      static_cast<int32_t>(spec.keys.size()) > kMaxGroupKeys) {
    return false;
  }
  if (spec.members.empty() ||
      static_cast<int32_t>(spec.members.size()) > kMaxGroupMembers) {
    return false;
  }
  if (spec.output_widths.empty() ||
      spec.output_widths.size() > spec.members.size()) {
    return false;
  }
  // Prefill GEMM group emits BF16 outputs only.
  if (!spec.output_fp32.empty()) {
    if (spec.output_fp32.size() != spec.output_widths.size()) {
      return false;
    }
    for (bool fp32 : spec.output_fp32) {
      if (fp32) return false;
    }
  }
  if (spec.num_inputs < 3 || spec.num_inputs > kMaxGroupInputs) {
    return false;
  }
  for (int32_t w : spec.output_widths) {
    if (w <= 0) return false;
  }

  // Roles: 0=unused, 1=x(BF16), 2=rot(FP32), 3=weights(INT8),
  // 4=holder(INT64), 5=scales_and_sums(FP32).
  std::vector<int32_t> roles(static_cast<size_t>(spec.num_inputs), 0);
  roles[0] = 1;
  roles[static_cast<size_t>(spec.num_inputs - 1)] = 5;

  RotatedLinearGroupSpec resolved = spec;
  resolved.output_fp32.clear();

  LiteRtNvidiaRotatedLinearPrefillKey probe_keys[kMaxGroupKeys];
  for (size_t k = 0; k < resolved.keys.size(); ++k) {
    auto& key = resolved.keys[k];
    // `tiles` belongs to the decode rotation kernel; ignored here.
    key.tiles = 0;
    probe_keys[k] = {key.d, key.two_stage ? 1 : 0, nullptr, nullptr};
    if (key.d == 0) {
      if (key.two_stage || key.rot_d_input != -1 || key.rot_m_input != -1) {
        return false;
      }
      continue;
    }
    if (key.rot_d_input < 1 || key.rot_d_input >= resolved.num_inputs - 1) {
      return false;
    }
    if (roles[static_cast<size_t>(key.rot_d_input)] != 0 &&
        roles[static_cast<size_t>(key.rot_d_input)] != 2) {
      return false;
    }
    roles[static_cast<size_t>(key.rot_d_input)] = 2;
    if (key.two_stage) {
      if (key.rot_m_input < 1 || key.rot_m_input >= resolved.num_inputs - 1) {
        return false;
      }
      if (roles[static_cast<size_t>(key.rot_m_input)] != 0 &&
          roles[static_cast<size_t>(key.rot_m_input)] != 2) {
        return false;
      }
      roles[static_cast<size_t>(key.rot_m_input)] = 2;
    } else if (key.rot_m_input != -1) {
      return false;
    }
  }
  if (!LiteRtNvidiaRotatedLinearPrefillGroupSupports(
          kLiteRtNvidiaRotatedLinearGemmTileRows, resolved.columns, probe_keys,
          static_cast<int32_t>(resolved.keys.size()))) {
    return false;
  }

  std::vector<uint8_t> key_used(resolved.keys.size(), 0);
  std::vector<size_t> member_weight_bytes;
  member_weight_bytes.reserve(resolved.members.size());
  std::vector<std::vector<std::pair<int32_t, int32_t>>> out_intervals(
      resolved.output_widths.size());
  int64_t required_scales = 0;

  for (const auto& member : resolved.members) {
    if (member.key < 0 ||
        member.key >= static_cast<int32_t>(resolved.keys.size())) {
      return false;
    }
    key_used[static_cast<size_t>(member.key)] = 1;
    if (!LiteRtNvidiaRotatedLinearGemmSupports(
            kLiteRtNvidiaRotatedLinearGemmTileRows, resolved.columns,
            member.bit_width)) {
      return false;
    }
    if (member.channels <= 0) return false;
    if (member.centered && member.bit_width != 2) return false;
    if (member.weight_input < 1 ||
        member.weight_input >= resolved.num_inputs - 1) {
      return false;
    }
    const uint64_t weight_bytes_u64 =
        (static_cast<uint64_t>(member.channels) *
         static_cast<uint64_t>(resolved.columns) / 8u) *
        static_cast<uint64_t>(member.bit_width);
    if (weight_bytes_u64 == 0 ||
        weight_bytes_u64 >
            static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
        weight_bytes_u64 >
            static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
      return false;
    }
    const int32_t expected_role = member.holder_granule == 0 ? 3 : 4;
    if (member.holder_granule == 0) {
      if (member.weight_offset != 0) return false;
    } else {
      if (member.holder_granule < 16 ||
          (member.holder_granule & (member.holder_granule - 1)) != 0 ||
          member.weight_offset < 0 || member.weight_offset % 16 != 0 ||
          static_cast<uint64_t>(member.weight_offset) >
              static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) -
                  weight_bytes_u64) {
        return false;
      }
    }
    if (roles[static_cast<size_t>(member.weight_input)] != 0 &&
        roles[static_cast<size_t>(member.weight_input)] != expected_role) {
      return false;
    }
    roles[static_cast<size_t>(member.weight_input)] = expected_role;
    member_weight_bytes.push_back(static_cast<size_t>(weight_bytes_u64));

    if (member.scale_offset < 0 ||
        member.channels >
            std::numeric_limits<int32_t>::max() - member.scale_offset) {
      return false;
    }
    required_scales = std::max<int64_t>(
        required_scales,
        static_cast<int64_t>(member.scale_offset) + member.channels);

    if (member.output_index < 0 ||
        member.output_index >=
            static_cast<int32_t>(resolved.output_widths.size())) {
      return false;
    }
    const int32_t out_w =
        resolved.output_widths[static_cast<size_t>(member.output_index)];
    if (member.output_offset < 0 ||
        member.channels > out_w - member.output_offset) {
      return false;
    }
    out_intervals[static_cast<size_t>(member.output_index)].emplace_back(
        member.output_offset, member.channels);
  }

  if (required_scales <= 0 ||
      required_scales > std::numeric_limits<int64_t>::max() / 2) {
    return false;
  }
  for (uint8_t used : key_used) {
    if (used == 0) return false;
  }

  std::vector<nvinfer1::DataType> input_types(
      static_cast<size_t>(resolved.num_inputs));
  for (int32_t i = 0; i < resolved.num_inputs; ++i) {
    switch (roles[static_cast<size_t>(i)]) {
      case 1:
        input_types[static_cast<size_t>(i)] = nvinfer1::DataType::kBF16;
        break;
      case 2:
      case 5:
        input_types[static_cast<size_t>(i)] = nvinfer1::DataType::kFLOAT;
        break;
      case 3:
        input_types[static_cast<size_t>(i)] = nvinfer1::DataType::kINT8;
        break;
      case 4:
        input_types[static_cast<size_t>(i)] = nvinfer1::DataType::kINT64;
        break;
      default:
        return false;
    }
  }

  // Every output tensor must be cleanly partitioned by its members with no
  // overlaps and no uninitialized gaps.
  for (size_t o = 0; o < out_intervals.size(); ++o) {
    auto& spans = out_intervals[o];
    std::sort(spans.begin(), spans.end());
    int32_t covered = 0;
    for (const auto& span : spans) {
      if (span.first != covered) return false;
      covered += span.second;
    }
    if (covered != resolved.output_widths[o]) return false;
  }

  out->spec = std::move(resolved);
  out->input_types = std::move(input_types);
  out->member_weight_bytes = std::move(member_weight_bytes);
  out->required_scales = required_scales;
  return true;
}

class RotatedLinearGemmGroupPlugin final
    : public nvinfer1::IPluginV3,
      public nvinfer1::IPluginV3OneCore,
      public nvinfer1::IPluginV3OneBuild,
      public nvinfer1::IPluginV3OneRuntime {
 public:
  explicit RotatedLinearGemmGroupPlugin(ValidatedGemmGroupConfig config)
      : spec_(std::move(config.spec)),
        columns_(spec_.columns),
        num_inputs_(spec_.num_inputs),
        num_keys_(static_cast<int32_t>(spec_.keys.size())),
        num_members_(static_cast<int32_t>(spec_.members.size())),
        num_outputs_(static_cast<int32_t>(spec_.output_widths.size())),
        input_types_(std::move(config.input_types)),
        member_weight_bytes_(std::move(config.member_weight_bytes)),
        required_scales_(config.required_scales),
        output_widths_(spec_.output_widths) {
    key_d_.reserve(spec_.keys.size());
    key_two_stage_.reserve(spec_.keys.size());
    key_rot_d_input_.reserve(spec_.keys.size());
    key_rot_m_input_.reserve(spec_.keys.size());
    for (const auto& k : spec_.keys) {
      key_d_.push_back(k.d);
      key_two_stage_.push_back(k.two_stage ? 1 : 0);
      key_rot_d_input_.push_back(k.rot_d_input);
      key_rot_m_input_.push_back(k.rot_m_input);
    }
    member_key_.reserve(spec_.members.size());
    member_bits_.reserve(spec_.members.size());
    member_channels_.reserve(spec_.members.size());
    member_centered_.reserve(spec_.members.size());
    member_weight_input_.reserve(spec_.members.size());
    member_weight_offset_.reserve(spec_.members.size());
    member_holder_granule_.reserve(spec_.members.size());
    member_scale_offset_.reserve(spec_.members.size());
    member_output_index_.reserve(spec_.members.size());
    member_output_offset_.reserve(spec_.members.size());
    for (const auto& m : spec_.members) {
      member_key_.push_back(m.key);
      member_bits_.push_back(m.bit_width);
      member_channels_.push_back(m.channels);
      member_centered_.push_back(m.centered ? 1 : 0);
      member_weight_input_.push_back(m.weight_input);
      member_weight_offset_.push_back(m.weight_offset);
      member_holder_granule_.push_back(m.holder_granule);
      member_scale_offset_.push_back(m.scale_offset);
      member_output_index_.push_back(m.output_index);
      member_output_offset_.push_back(m.output_offset);
    }
    fields_ = {{
        {kColumnsField, &columns_, nvinfer1::PluginFieldType::kINT32, 1},
        {kNumInputsField, &num_inputs_, nvinfer1::PluginFieldType::kINT32, 1},
        {kNumKeysField, &num_keys_, nvinfer1::PluginFieldType::kINT32, 1},
        {kNumMembersField, &num_members_, nvinfer1::PluginFieldType::kINT32, 1},
        {kNumOutputsField, &num_outputs_, nvinfer1::PluginFieldType::kINT32, 1},
        {kKeyDField, key_d_.data(), nvinfer1::PluginFieldType::kINT32,
         num_keys_},
        {kKeyTwoStageField, key_two_stage_.data(),
         nvinfer1::PluginFieldType::kINT32, num_keys_},
        {kKeyRotDInputField, key_rot_d_input_.data(),
         nvinfer1::PluginFieldType::kINT32, num_keys_},
        {kKeyRotMInputField, key_rot_m_input_.data(),
         nvinfer1::PluginFieldType::kINT32, num_keys_},
        {kMemberKeyField, member_key_.data(), nvinfer1::PluginFieldType::kINT32,
         num_members_},
        {kMemberBitsField, member_bits_.data(),
         nvinfer1::PluginFieldType::kINT32, num_members_},
        {kMemberChannelsField, member_channels_.data(),
         nvinfer1::PluginFieldType::kINT32, num_members_},
        {kMemberCenteredField, member_centered_.data(),
         nvinfer1::PluginFieldType::kINT32, num_members_},
        {kMemberWeightInputField, member_weight_input_.data(),
         nvinfer1::PluginFieldType::kINT32, num_members_},
        {kMemberWeightOffsetField, member_weight_offset_.data(),
         nvinfer1::PluginFieldType::kINT64, num_members_},
        {kMemberHolderGranuleField, member_holder_granule_.data(),
         nvinfer1::PluginFieldType::kINT64, num_members_},
        {kMemberScaleOffsetField, member_scale_offset_.data(),
         nvinfer1::PluginFieldType::kINT32, num_members_},
        {kMemberOutputIndexField, member_output_index_.data(),
         nvinfer1::PluginFieldType::kINT32, num_members_},
        {kMemberOutputOffsetField, member_output_offset_.data(),
         nvinfer1::PluginFieldType::kINT32, num_members_},
        {kOutputWidthsField, output_widths_.data(),
         nvinfer1::PluginFieldType::kINT32, num_outputs_},
    }};
    field_collection_ = {static_cast<int32_t>(fields_.size()), fields_.data()};
  }

  RotatedLinearGemmGroupPlugin(const RotatedLinearGemmGroupPlugin&) = delete;
  RotatedLinearGemmGroupPlugin& operator=(const RotatedLinearGemmGroupPlugin&) =
      delete;

  nvinfer1::IPluginCapability* getCapabilityInterface(
      nvinfer1::PluginCapabilityType type) noexcept override {
    switch (type) {
      case nvinfer1::PluginCapabilityType::kCORE:
        return static_cast<nvinfer1::IPluginV3OneCore*>(this);
      case nvinfer1::PluginCapabilityType::kBUILD:
        return static_cast<nvinfer1::IPluginV3OneBuild*>(this);
      case nvinfer1::PluginCapabilityType::kRUNTIME:
        return static_cast<nvinfer1::IPluginV3OneRuntime*>(this);
    }
    return nullptr;
  }

  nvinfer1::IPluginV3* clone() noexcept override {
    return CreateRotatedLinearGemmGroupPlugin(spec_);
  }

  const char* getPluginName() const noexcept override { return kPluginName; }
  const char* getPluginVersion() const noexcept override {
    return kPluginVersion;
  }
  const char* getPluginNamespace() const noexcept override {
    return kPluginNamespace;
  }

  int32_t getNbOutputs() const noexcept override { return num_outputs_; }

  int32_t getOutputDataTypes(nvinfer1::DataType* output_types,
                             int32_t num_outputs,
                             const nvinfer1::DataType* input_types,
                             int32_t num_inputs) const noexcept override {
    if (output_types == nullptr || input_types == nullptr ||
        num_inputs != num_inputs_ || num_outputs != num_outputs_) {
      return 1;
    }
    for (int32_t i = 0; i < num_inputs_; ++i) {
      if (input_types[i] != input_types_[static_cast<size_t>(i)]) {
        return 1;
      }
    }
    for (int32_t o = 0; o < num_outputs_; ++o) {
      output_types[o] = nvinfer1::DataType::kBF16;
    }
    return 0;
  }

  bool supportsFormatCombination(
      int32_t position, const nvinfer1::DynamicPluginTensorDesc* in_out,
      int32_t num_inputs, int32_t num_outputs) noexcept override {
    if (in_out == nullptr || num_inputs != num_inputs_ ||
        num_outputs != num_outputs_ || position < 0 ||
        position >= num_inputs + num_outputs) {
      return false;
    }
    const nvinfer1::DataType expected =
        position < num_inputs_ ? input_types_[static_cast<size_t>(position)]
                               : nvinfer1::DataType::kBF16;
    return in_out[position].desc.type == expected &&
           in_out[position].desc.format == nvinfer1::TensorFormat::kLINEAR;
  }

  int32_t getOutputShapes(
      const nvinfer1::DimsExprs* inputs, int32_t num_inputs,
      const nvinfer1::DimsExprs* shape_inputs, int32_t num_shape_inputs,
      nvinfer1::DimsExprs* outputs, int32_t num_outputs,
      nvinfer1::IExprBuilder& expr_builder) noexcept override {
    static_cast<void>(shape_inputs);
    if (inputs == nullptr || outputs == nullptr || num_inputs != num_inputs_ ||
        num_shape_inputs != 0 || num_outputs != num_outputs_ ||
        inputs[0].nbDims < 1) {
      return 1;
    }
    for (int32_t k = 0; k < num_keys_; ++k) {
      if (key_d_[static_cast<size_t>(k)] > 0) {
        if (inputs[key_rot_d_input_[static_cast<size_t>(k)]].nbDims != 2) {
          return 1;
        }
        if (key_two_stage_[static_cast<size_t>(k)] != 0 &&
            inputs[key_rot_m_input_[static_cast<size_t>(k)]].nbDims != 2) {
          return 1;
        }
      }
    }
    for (int32_t o = 0; o < num_outputs_; ++o) {
      outputs[o] = inputs[0];
      outputs[o].d[outputs[o].nbDims - 1] =
          expr_builder.constant(output_widths_[static_cast<size_t>(o)]);
      if (outputs[o].d[outputs[o].nbDims - 1] == nullptr) {
        return 1;
      }
    }
    return 0;
  }

  int32_t configurePlugin(const nvinfer1::DynamicPluginTensorDesc* inputs,
                          int32_t num_inputs,
                          const nvinfer1::DynamicPluginTensorDesc* outputs,
                          int32_t num_outputs) noexcept override {
    if (inputs == nullptr || outputs == nullptr || num_inputs != num_inputs_ ||
        num_outputs != num_outputs_) {
      return 1;
    }
    for (int32_t i = 0; i < num_inputs_; ++i) {
      if (inputs[i].desc.type != input_types_[static_cast<size_t>(i)] ||
          inputs[i].desc.format != nvinfer1::TensorFormat::kLINEAR) {
        return 1;
      }
    }
    const nvinfer1::Dims& x_dims = inputs[0].desc.dims;
    if (x_dims.nbDims < 1) return 1;
    const int64_t x_last = x_dims.d[x_dims.nbDims - 1];
    if (x_last >= 0 && x_last != columns_) return 1;
    if (StaticElements(x_dims) >= 0) {
      const int64_t rows = ActivationRows(x_dims, columns_);
      if (rows <= 0 || rows % kLiteRtNvidiaRotatedLinearGemmTileRows != 0) {
        return 1;
      }
    }

    for (int32_t o = 0; o < num_outputs_; ++o) {
      if (outputs[o].desc.type != nvinfer1::DataType::kBF16 ||
          outputs[o].desc.format != nvinfer1::TensorFormat::kLINEAR ||
          outputs[o].desc.dims.nbDims != x_dims.nbDims) {
        return 1;
      }
      for (int32_t a = 0; a + 1 < x_dims.nbDims; ++a) {
        if (x_dims.d[a] >= 0 && outputs[o].desc.dims.d[a] >= 0 &&
            outputs[o].desc.dims.d[a] != x_dims.d[a]) {
          return 1;
        }
      }
      const int64_t out_last = outputs[o].desc.dims.d[x_dims.nbDims - 1];
      if (out_last >= 0 && out_last != output_widths_[static_cast<size_t>(o)]) {
        return 1;
      }
    }

    for (int32_t k = 0; k < num_keys_; ++k) {
      const int32_t d = key_d_[static_cast<size_t>(k)];
      if (d == 0) continue;
      const nvinfer1::Dims& rd =
          inputs[key_rot_d_input_[static_cast<size_t>(k)]].desc.dims;
      if (rd.nbDims != 2 || (rd.d[0] >= 0 && rd.d[0] != d) ||
          (rd.d[1] >= 0 && rd.d[1] != d)) {
        return 1;
      }
      if (key_two_stage_[static_cast<size_t>(k)] != 0) {
        const int32_t m = columns_ / d;
        const nvinfer1::Dims& rm =
            inputs[key_rot_m_input_[static_cast<size_t>(k)]].desc.dims;
        if (rm.nbDims != 2 || (rm.d[0] >= 0 && rm.d[0] != m) ||
            (rm.d[1] >= 0 && rm.d[1] != m)) {
          return 1;
        }
      }
    }

    if (inputs[num_inputs_ - 1].desc.dims.nbDims < 1) {
      return 1;
    }
    const int64_t scales_elems =
        StaticElements(inputs[num_inputs_ - 1].desc.dims);
    if (scales_elems >= 0 && scales_elems < required_scales_ * 2) {
      return 1;
    }

    for (int32_t m = 0; m < num_members_; ++m) {
      const size_t idx = static_cast<size_t>(m);
      if (!ValidateWeightInputDims(inputs[member_weight_input_[idx]].desc.dims,
                                   member_weight_offset_[idx],
                                   member_holder_granule_[idx],
                                   member_weight_bytes_[idx],
                                   /*allow_dynamic=*/true)) {
        return 1;
      }
    }
    return 0;
  }

  int32_t onShapeChange(const nvinfer1::PluginTensorDesc* inputs,
                        int32_t num_inputs,
                        const nvinfer1::PluginTensorDesc* outputs,
                        int32_t num_outputs) noexcept override {
    if (inputs == nullptr || outputs == nullptr || num_inputs != num_inputs_ ||
        num_outputs != num_outputs_) {
      return 1;
    }
    int32_t rows = 0;
    return ValidateConcreteDescs(inputs, outputs, &rows) ? 0 : 1;
  }

  size_t WorkspaceBytesForRows(int32_t rows) const noexcept {
    LiteRtNvidiaRotatedLinearPrefillKey keys[kMaxGroupKeys];
    for (int32_t k = 0; k < num_keys_; ++k) {
      const auto& ks = spec_.keys[static_cast<size_t>(k)];
      keys[k] = {ks.d, ks.two_stage ? 1 : 0, nullptr, nullptr};
    }
    return LiteRtNvidiaRotatedLinearPrefillGroupWorkspaceBytesForKeys(
        rows, columns_, keys, num_keys_);
  }

  size_t getWorkspaceSize(const nvinfer1::DynamicPluginTensorDesc* inputs,
                          int32_t num_inputs,
                          const nvinfer1::DynamicPluginTensorDesc* outputs,
                          int32_t num_outputs) const noexcept override {
    static_cast<void>(outputs);
    if (inputs == nullptr || num_inputs != num_inputs_ ||
        num_outputs != num_outputs_) {
      return 0;
    }
    const int64_t raw_max_rows = ActivationRows(inputs[0].max, columns_);
    if (raw_max_rows < kLiteRtNvidiaRotatedLinearGemmTileRows) {
      return 0;
    }
    const int64_t max_rows =
        (raw_max_rows / kLiteRtNvidiaRotatedLinearGemmTileRows) *
        kLiteRtNvidiaRotatedLinearGemmTileRows;
    if (max_rows > std::numeric_limits<int32_t>::max()) {
      return 0;
    }
    return WorkspaceBytesForRows(static_cast<int32_t>(max_rows));
  }

  int32_t enqueue(const nvinfer1::PluginTensorDesc* input_desc,
                  const nvinfer1::PluginTensorDesc* output_desc,
                  const void* const* inputs, void* const* outputs,
                  void* workspace, cudaStream_t stream) noexcept override {
    if (input_desc == nullptr || output_desc == nullptr || inputs == nullptr ||
        outputs == nullptr) {
      return 1;
    }
    if (SkipPluginFamily("rotated_linear_group") || SkipPluginFamily("gemv")) {
      return 0;
    }
    int32_t rows = 0;
    if (!ValidateConcreteDescs(input_desc, output_desc, &rows)) {
      std::fprintf(stderr,
                   "[LiteRtNvidiaRotatedLinearGemmGroup] Invalid tensor shape "
                   "(columns=%d keys=%d members=%d outputs=%d)\n",
                   columns_, num_keys_, num_members_, num_outputs_);
      return 1;
    }
    for (int32_t i = 0; i < num_inputs_; ++i) {
      if (inputs[i] == nullptr) return 1;
    }
    for (int32_t o = 0; o < num_outputs_; ++o) {
      if (outputs[o] == nullptr) return 1;
    }
    const size_t ws_bytes = WorkspaceBytesForRows(rows);
    if (ws_bytes == 0 || workspace == nullptr ||
        (reinterpret_cast<uintptr_t>(workspace) & 15u) != 0u) {
      std::fprintf(stderr,
                   "[LiteRtNvidiaRotatedLinearGemmGroup] Invalid workspace "
                   "(ptr=%p bytes=%zu rows=%d)\n",
                   workspace, ws_bytes, rows);
      return 1;
    }

    auto input_byte_size = [&](int32_t i) -> size_t {
      const int64_t elems = StaticElements(input_desc[i].dims);
      const size_t elem_bytes =
          InputElementBytes(input_types_[static_cast<size_t>(i)]);
      if (elems > 0 && elem_bytes > 0 &&
          static_cast<uint64_t>(elems) <=
              std::numeric_limits<size_t>::max() / elem_bytes) {
        return static_cast<size_t>(elems) * elem_bytes;
      }
      return 0;
    };
    for (int32_t i = 0; i < num_inputs_; ++i) {
      if (BufferRangesOverlap(workspace, ws_bytes, inputs[i],
                              input_byte_size(i))) {
        std::fprintf(stderr,
                     "[LiteRtNvidiaRotatedLinearGemmGroup] Workspace aliases "
                     "input %d\n",
                     i);
        return 1;
      }
    }
    for (int32_t o = 0; o < num_outputs_; ++o) {
      const size_t out_bytes =
          static_cast<size_t>(rows) *
          static_cast<size_t>(output_widths_[static_cast<size_t>(o)]) * 2u;
      for (int32_t p = 0; p < o; ++p) {
        const size_t prev_bytes =
            static_cast<size_t>(rows) *
            static_cast<size_t>(output_widths_[static_cast<size_t>(p)]) * 2u;
        if (BufferRangesOverlap(outputs[o], out_bytes, outputs[p],
                                prev_bytes)) {
          std::fprintf(stderr,
                       "[LiteRtNvidiaRotatedLinearGemmGroup] Output %d aliases "
                       "output %d\n",
                       o, p);
          return 1;
        }
      }
      if (BufferRangesOverlap(outputs[o], out_bytes, workspace, ws_bytes)) {
        std::fprintf(stderr,
                     "[LiteRtNvidiaRotatedLinearGemmGroup] Output %d aliases "
                     "workspace\n",
                     o);
        return 1;
      }
      for (int32_t i = 0; i < num_inputs_; ++i) {
        if (BufferRangesOverlap(outputs[o], out_bytes, inputs[i],
                                input_byte_size(i))) {
          std::fprintf(stderr,
                       "[LiteRtNvidiaRotatedLinearGemmGroup] Output %d aliases "
                       "input %d\n",
                       o, i);
          return 1;
        }
      }
    }

    LiteRtNvidiaRotatedLinearPrefillKey prefill_keys[kMaxGroupKeys];
    for (int32_t k = 0; k < num_keys_; ++k) {
      const size_t idx = static_cast<size_t>(k);
      const int32_t d = key_d_[idx];
      prefill_keys[k].d = d;
      prefill_keys[k].two_stage = key_two_stage_[idx];
      prefill_keys[k].rot_d =
          d > 0 ? static_cast<const float*>(inputs[key_rot_d_input_[idx]])
                : nullptr;
      prefill_keys[k].rot_m =
          key_two_stage_[idx] != 0
              ? static_cast<const float*>(inputs[key_rot_m_input_[idx]])
              : nullptr;
    }

    const float* all_scales =
        static_cast<const float*>(inputs[num_inputs_ - 1]);
    const float* all_weight_sums = all_scales + required_scales_;
    LiteRtNvidiaRotatedLinearGemmMember gemm_members[kMaxGroupMembers];
    for (int32_t m = 0; m < num_members_; ++m) {
      const size_t idx = static_cast<size_t>(m);
      const int32_t w_in = member_weight_input_[idx];
      const uint8_t* weights = ResolveMemberWeights(
          input_desc[w_in].dims, inputs[w_in], member_weight_offset_[idx],
          member_holder_granule_[idx], member_weight_bytes_[idx]);
      if (weights == nullptr ||
          (reinterpret_cast<uintptr_t>(weights) & 15u) != 0u) {
        std::fprintf(stderr,
                     "[LiteRtNvidiaRotatedLinearGemmGroup] Invalid or "
                     "unaligned weight input for member %d (ptr=%p)\n",
                     m, static_cast<const void*>(weights));
        return 1;
      }
      LiteRtNvidiaRotatedLinearGemmMember& gm = gemm_members[m];
      gm.key = member_key_[idx];
      gm.bit_width = member_bits_[idx];
      gm.packed_weights = weights;
      gm.scales = all_scales + member_scale_offset_[idx];
      gm.weight_sums = all_weight_sums + member_scale_offset_[idx];
      gm.output = outputs[member_output_index_[idx]];
      gm.output_size = member_channels_[idx];
      gm.output_stride =
          output_widths_[static_cast<size_t>(member_output_index_[idx])];
      gm.output_offset = member_output_offset_[idx];
      gm.centered = member_centered_[idx];
      gm.output_fp32 = 0;
    }

    const cudaError_t status = LiteRtNvidiaLaunchRotatedLinearPrefillGroup(
        inputs[0], prefill_keys, num_keys_, gemm_members, num_members_, rows,
        columns_, workspace, stream);
    if (status != cudaSuccess) {
      std::fprintf(stderr,
                   "[LiteRtNvidiaRotatedLinearGemmGroup] Prefill group launch "
                   "failed: %s (%d): %s\n",
                   cudaGetErrorName(status), static_cast<int>(status),
                   cudaGetErrorString(status));
      return 1;
    }
    return 0;
  }

  nvinfer1::IPluginV3* attachToContext(
      nvinfer1::IPluginResourceContext* context) noexcept override {
    static_cast<void>(context);
    return clone();
  }

  const nvinfer1::PluginFieldCollection* getFieldsToSerialize() noexcept
      override {
    return &field_collection_;
  }

 private:
  static size_t InputElementBytes(nvinfer1::DataType type) noexcept {
    switch (type) {
      case nvinfer1::DataType::kINT8:
        return 1;
      case nvinfer1::DataType::kBF16:
        return 2;
      case nvinfer1::DataType::kFLOAT:
        return 4;
      case nvinfer1::DataType::kINT64:
        return 8;
      default:
        return 0;
    }
  }

  bool ValidateConcreteDescs(const nvinfer1::PluginTensorDesc* inputs,
                             const nvinfer1::PluginTensorDesc* outputs,
                             int32_t* out_rows) const noexcept {
    for (int32_t i = 0; i < num_inputs_; ++i) {
      if (inputs[i].type != input_types_[static_cast<size_t>(i)] ||
          inputs[i].format != nvinfer1::TensorFormat::kLINEAR) {
        return false;
      }
    }
    const int64_t rows = ActivationRows(inputs[0].dims, columns_);
    if (rows <= 0 || rows % kLiteRtNvidiaRotatedLinearGemmTileRows != 0) {
      return false;
    }
    const nvinfer1::Dims& x_dims = inputs[0].dims;
    for (int32_t o = 0; o < num_outputs_; ++o) {
      if (outputs[o].type != nvinfer1::DataType::kBF16 ||
          outputs[o].format != nvinfer1::TensorFormat::kLINEAR ||
          outputs[o].dims.nbDims != x_dims.nbDims) {
        return false;
      }
      for (int32_t a = 0; a + 1 < x_dims.nbDims; ++a) {
        if (outputs[o].dims.d[a] != x_dims.d[a]) {
          return false;
        }
      }
      if (outputs[o].dims.d[x_dims.nbDims - 1] !=
          output_widths_[static_cast<size_t>(o)]) {
        return false;
      }
    }
    for (int32_t k = 0; k < num_keys_; ++k) {
      const int32_t d = key_d_[static_cast<size_t>(k)];
      if (d == 0) continue;
      const nvinfer1::Dims& rd =
          inputs[key_rot_d_input_[static_cast<size_t>(k)]].dims;
      if (rd.nbDims != 2 || rd.d[0] != d || rd.d[1] != d) {
        return false;
      }
      if (key_two_stage_[static_cast<size_t>(k)] != 0) {
        const int32_t m = columns_ / d;
        const nvinfer1::Dims& rm =
            inputs[key_rot_m_input_[static_cast<size_t>(k)]].dims;
        if (rm.nbDims != 2 || rm.d[0] != m || rm.d[1] != m) {
          return false;
        }
      }
    }
    const int64_t scales_elems = StaticElements(inputs[num_inputs_ - 1].dims);
    if (scales_elems < required_scales_ * 2) {
      return false;
    }
    for (int32_t m = 0; m < num_members_; ++m) {
      const size_t idx = static_cast<size_t>(m);
      if (!ValidateWeightInputDims(inputs[member_weight_input_[idx]].dims,
                                   member_weight_offset_[idx],
                                   member_holder_granule_[idx],
                                   member_weight_bytes_[idx],
                                   /*allow_dynamic=*/false)) {
        return false;
      }
    }
    *out_rows = static_cast<int32_t>(rows);
    return true;
  }

  RotatedLinearGroupSpec spec_;
  int32_t columns_;
  int32_t num_inputs_;
  int32_t num_keys_;
  int32_t num_members_;
  int32_t num_outputs_;
  std::vector<nvinfer1::DataType> input_types_;
  std::vector<size_t> member_weight_bytes_;
  int64_t required_scales_;
  std::vector<int32_t> key_d_;
  std::vector<int32_t> key_two_stage_;
  std::vector<int32_t> key_rot_d_input_;
  std::vector<int32_t> key_rot_m_input_;
  std::vector<int32_t> member_key_;
  std::vector<int32_t> member_bits_;
  std::vector<int32_t> member_channels_;
  std::vector<int32_t> member_centered_;
  std::vector<int32_t> member_weight_input_;
  std::vector<int64_t> member_weight_offset_;
  std::vector<int64_t> member_holder_granule_;
  std::vector<int32_t> member_scale_offset_;
  std::vector<int32_t> member_output_index_;
  std::vector<int32_t> member_output_offset_;
  std::vector<int32_t> output_widths_;
  std::array<nvinfer1::PluginField, kFields> fields_;
  nvinfer1::PluginFieldCollection field_collection_;
};

class RotatedLinearGemmGroupPluginCreator final
    : public nvinfer1::IPluginCreatorV3One {
 public:
  RotatedLinearGemmGroupPluginCreator() noexcept
      : fields_{
            {{kColumnsField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
             {kNumInputsField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
             {kNumKeysField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
             {kNumMembersField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
             {kNumOutputsField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
             {kKeyDField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
             {kKeyTwoStageField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
             {kKeyRotDInputField, nullptr, nvinfer1::PluginFieldType::kINT32,
              1},
             {kKeyRotMInputField, nullptr, nvinfer1::PluginFieldType::kINT32,
              1},
             {kMemberKeyField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
             {kMemberBitsField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
             {kMemberChannelsField, nullptr, nvinfer1::PluginFieldType::kINT32,
              1},
             {kMemberCenteredField, nullptr, nvinfer1::PluginFieldType::kINT32,
              1},
             {kMemberWeightInputField, nullptr,
              nvinfer1::PluginFieldType::kINT32, 1},
             {kMemberWeightOffsetField, nullptr,
              nvinfer1::PluginFieldType::kINT64, 1},
             {kMemberHolderGranuleField, nullptr,
              nvinfer1::PluginFieldType::kINT64, 1},
             {kMemberScaleOffsetField, nullptr,
              nvinfer1::PluginFieldType::kINT32, 1},
             {kMemberOutputIndexField, nullptr,
              nvinfer1::PluginFieldType::kINT32, 1},
             {kMemberOutputOffsetField, nullptr,
              nvinfer1::PluginFieldType::kINT32, 1},
             {kOutputWidthsField, nullptr, nvinfer1::PluginFieldType::kINT32,
              1}}},
        field_collection_{static_cast<int32_t>(fields_.size()),
                          fields_.data()} {}

  nvinfer1::IPluginV3* createPlugin(
      const char* name, const nvinfer1::PluginFieldCollection* fields,
      nvinfer1::TensorRTPhase phase) noexcept override {
    static_cast<void>(name);
    static_cast<void>(phase);
    if (fields == nullptr || fields->fields == nullptr) {
      return nullptr;
    }
    try {
      int32_t columns = 0;
      int32_t num_inputs = 0;
      int32_t num_keys = 0;
      int32_t num_members = 0;
      int32_t num_outputs = 0;
      bool have_columns = false;
      bool have_num_inputs = false;
      bool have_num_keys = false;
      bool have_num_members = false;
      bool have_num_outputs = false;

      std::vector<int32_t> key_d;
      std::vector<int32_t> key_two_stage;
      std::vector<int32_t> key_rot_d_input;
      std::vector<int32_t> key_rot_m_input;
      std::vector<int32_t> member_key;
      std::vector<int32_t> member_bits;
      std::vector<int32_t> member_channels;
      std::vector<int32_t> member_centered;
      std::vector<int32_t> member_weight_input;
      std::vector<int64_t> member_weight_offset;
      std::vector<int64_t> member_holder_granule;
      std::vector<int32_t> member_scale_offset;
      std::vector<int32_t> member_output_index;
      std::vector<int32_t> member_output_offset;
      std::vector<int32_t> output_widths;

      const auto read_scalar_i32 = [](const nvinfer1::PluginField& f,
                                      int32_t* dst, bool* seen) -> bool {
        if (*seen || f.type != nvinfer1::PluginFieldType::kINT32 ||
            f.length != 1) {
          return false;
        }
        *dst = *static_cast<const int32_t*>(f.data);
        *seen = true;
        return true;
      };
      const auto read_array_i32 = [](const nvinfer1::PluginField& f,
                                     std::vector<int32_t>* dst) -> bool {
        if (!dst->empty() || f.type != nvinfer1::PluginFieldType::kINT32 ||
            f.length <= 0 || f.length > kMaxGroupMembers) {
          return false;
        }
        const auto* ptr = static_cast<const int32_t*>(f.data);
        dst->assign(ptr, ptr + f.length);
        return true;
      };
      const auto read_array_i64 = [](const nvinfer1::PluginField& f,
                                     std::vector<int64_t>* dst) -> bool {
        if (!dst->empty() || f.type != nvinfer1::PluginFieldType::kINT64 ||
            f.length <= 0 || f.length > kMaxGroupMembers) {
          return false;
        }
        const auto* ptr = static_cast<const int64_t*>(f.data);
        dst->assign(ptr, ptr + f.length);
        return true;
      };

      for (int32_t i = 0; i < fields->nbFields; ++i) {
        const auto& f = fields->fields[i];
        if (f.name == nullptr || f.data == nullptr) return nullptr;
        if (std::strcmp(f.name, kColumnsField) == 0) {
          if (!read_scalar_i32(f, &columns, &have_columns)) return nullptr;
        } else if (std::strcmp(f.name, kNumInputsField) == 0) {
          if (!read_scalar_i32(f, &num_inputs, &have_num_inputs)) {
            return nullptr;
          }
        } else if (std::strcmp(f.name, kNumKeysField) == 0) {
          if (!read_scalar_i32(f, &num_keys, &have_num_keys)) return nullptr;
        } else if (std::strcmp(f.name, kNumMembersField) == 0) {
          if (!read_scalar_i32(f, &num_members, &have_num_members)) {
            return nullptr;
          }
        } else if (std::strcmp(f.name, kNumOutputsField) == 0) {
          if (!read_scalar_i32(f, &num_outputs, &have_num_outputs)) {
            return nullptr;
          }
        } else if (std::strcmp(f.name, kKeyDField) == 0) {
          if (!read_array_i32(f, &key_d)) return nullptr;
        } else if (std::strcmp(f.name, kKeyTwoStageField) == 0) {
          if (!read_array_i32(f, &key_two_stage)) return nullptr;
        } else if (std::strcmp(f.name, kKeyRotDInputField) == 0) {
          if (!read_array_i32(f, &key_rot_d_input)) return nullptr;
        } else if (std::strcmp(f.name, kKeyRotMInputField) == 0) {
          if (!read_array_i32(f, &key_rot_m_input)) return nullptr;
        } else if (std::strcmp(f.name, kMemberKeyField) == 0) {
          if (!read_array_i32(f, &member_key)) return nullptr;
        } else if (std::strcmp(f.name, kMemberBitsField) == 0) {
          if (!read_array_i32(f, &member_bits)) return nullptr;
        } else if (std::strcmp(f.name, kMemberChannelsField) == 0) {
          if (!read_array_i32(f, &member_channels)) return nullptr;
        } else if (std::strcmp(f.name, kMemberCenteredField) == 0) {
          if (!read_array_i32(f, &member_centered)) return nullptr;
        } else if (std::strcmp(f.name, kMemberWeightInputField) == 0) {
          if (!read_array_i32(f, &member_weight_input)) return nullptr;
        } else if (std::strcmp(f.name, kMemberWeightOffsetField) == 0) {
          if (!read_array_i64(f, &member_weight_offset)) return nullptr;
        } else if (std::strcmp(f.name, kMemberHolderGranuleField) == 0) {
          if (!read_array_i64(f, &member_holder_granule)) return nullptr;
        } else if (std::strcmp(f.name, kMemberScaleOffsetField) == 0) {
          if (!read_array_i32(f, &member_scale_offset)) return nullptr;
        } else if (std::strcmp(f.name, kMemberOutputIndexField) == 0) {
          if (!read_array_i32(f, &member_output_index)) return nullptr;
        } else if (std::strcmp(f.name, kMemberOutputOffsetField) == 0) {
          if (!read_array_i32(f, &member_output_offset)) return nullptr;
        } else if (std::strcmp(f.name, kOutputWidthsField) == 0) {
          if (!read_array_i32(f, &output_widths)) return nullptr;
        }
      }

      if (!have_columns || !have_num_inputs || !have_num_keys ||
          !have_num_members || !have_num_outputs) {
        return nullptr;
      }
      if (num_keys <= 0 || num_keys > kMaxGroupKeys || num_members <= 0 ||
          num_members > kMaxGroupMembers || num_outputs <= 0 ||
          num_outputs > num_members) {
        return nullptr;
      }
      const auto nkeys = static_cast<size_t>(num_keys);
      const auto nmembers = static_cast<size_t>(num_members);
      const auto noutputs = static_cast<size_t>(num_outputs);
      if (key_d.size() != nkeys || key_two_stage.size() != nkeys ||
          key_rot_d_input.size() != nkeys || key_rot_m_input.size() != nkeys ||
          member_key.size() != nmembers || member_bits.size() != nmembers ||
          member_channels.size() != nmembers ||
          member_centered.size() != nmembers ||
          member_weight_input.size() != nmembers ||
          member_weight_offset.size() != nmembers ||
          member_holder_granule.size() != nmembers ||
          member_scale_offset.size() != nmembers ||
          member_output_index.size() != nmembers ||
          member_output_offset.size() != nmembers ||
          output_widths.size() != noutputs) {
        return nullptr;
      }

      RotatedLinearGroupSpec spec;
      spec.columns = columns;
      spec.num_inputs = num_inputs;
      spec.keys.resize(nkeys);
      for (size_t k = 0; k < nkeys; ++k) {
        if (key_two_stage[k] != 0 && key_two_stage[k] != 1) return nullptr;
        spec.keys[k].d = key_d[k];
        spec.keys[k].two_stage = key_two_stage[k] != 0;
        spec.keys[k].rot_d_input = key_rot_d_input[k];
        spec.keys[k].rot_m_input = key_rot_m_input[k];
        spec.keys[k].tiles = 0;
      }
      spec.members.resize(nmembers);
      for (size_t m = 0; m < nmembers; ++m) {
        if (member_centered[m] != 0 && member_centered[m] != 1) return nullptr;
        spec.members[m].key = member_key[m];
        spec.members[m].bit_width = member_bits[m];
        spec.members[m].channels = member_channels[m];
        spec.members[m].centered = member_centered[m] != 0;
        spec.members[m].weight_input = member_weight_input[m];
        spec.members[m].weight_offset = member_weight_offset[m];
        spec.members[m].holder_granule = member_holder_granule[m];
        spec.members[m].scale_offset = member_scale_offset[m];
        spec.members[m].output_index = member_output_index[m];
        spec.members[m].output_offset = member_output_offset[m];
      }
      spec.output_widths = std::move(output_widths);
      return CreateRotatedLinearGemmGroupPlugin(spec);
    } catch (...) {
      return nullptr;
    }
  }

  const nvinfer1::PluginFieldCollection* getFieldNames() noexcept override {
    return &field_collection_;
  }
  const char* getPluginName() const noexcept override { return kPluginName; }
  const char* getPluginVersion() const noexcept override {
    return kPluginVersion;
  }
  const char* getPluginNamespace() const noexcept override {
    return kPluginNamespace;
  }

 private:
  std::array<nvinfer1::PluginField, kFields> fields_;
  nvinfer1::PluginFieldCollection field_collection_;
};

}  // namespace

nvinfer1::IPluginV3* CreateRotatedLinearGemmGroupPlugin(
    const RotatedLinearGroupSpec& spec) noexcept {
  try {
    ValidatedGemmGroupConfig config;
    if (!ValidateRotatedLinearGemmGroupSpec(spec, &config)) {
      return nullptr;
    }
    return new (std::nothrow) RotatedLinearGemmGroupPlugin(std::move(config));
  } catch (...) {
    return nullptr;
  }
}

void EnsureRotatedLinearGemmGroupPluginRegistered() noexcept {}

REGISTER_TENSORRT_PLUGIN(RotatedLinearGemmGroupPluginCreator);

}  // namespace litert::nvidia
