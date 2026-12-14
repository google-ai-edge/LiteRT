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

#include "litert/vendors/nvidia/compiler/gated_delta_plugin.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>

#include "cuda_runtime_api.h"
#include "driver_types.h"
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/gated_delta.h"
#include "litert/vendors/nvidia/trtllm/gated_delta_block.h"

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
    const size_t item = end == nullptr ? std::strlen(at) : end - at;
    if (item == length && std::strncmp(at, family, length) == 0) return true;
    if (end == nullptr) break;
    at = end + 1;
  }
  return false;
}

// Debug: LITERT_NVIDIA_GATED_DELTA_DEBUG=1 prints the rows and valid length
// of every launch (synchronizes the stream; run without CUDA graphs).
bool DebugLaunches() {
  static const bool enabled = [] {
    const char* value = std::getenv("LITERT_NVIDIA_GATED_DELTA_DEBUG");
    return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
  }();
  return enabled;
}

void DebugLaunch(const char* plugin, int64_t tokens, const void* valid_len,
                 cudaStream_t stream) {
  int32_t valid = -1;
  if (valid_len != nullptr) {
    cudaMemcpyAsync(&valid, valid_len, sizeof(valid), cudaMemcpyDeviceToHost,
                    stream);
    cudaStreamSynchronize(stream);
  }
  std::fprintf(stderr, "[%s] tokens=%lld valid_len=%d\n", plugin,
               static_cast<long long>(tokens), static_cast<int>(valid));
}

constexpr char kPluginVersion[] = "1";
constexpr char kPluginNamespace[] = "";

int32_t FloatBits(float value) noexcept {
  int32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

float BitsFloat(int32_t bits) noexcept {
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

// The int32 attributes of a plugin, serialized as its fields.
template <int kCount>
class IntFields {
 public:
  explicit IntFields(const std::array<const char*, kCount>& names) noexcept
      : names_(names) {
    for (int i = 0; i < kCount; ++i) {
      fields_[i] = {names_[i], &values_[i], nvinfer1::PluginFieldType::kINT32,
                    1};
    }
    collection_ = {kCount, fields_.data()};
  }
  int32_t& operator[](int i) noexcept { return values_[i]; }
  int32_t operator[](int i) const noexcept { return values_[i]; }
  const nvinfer1::PluginFieldCollection* Collection() noexcept {
    return &collection_;
  }
  // Reads the named int32 fields of `fields` (missing ones stay 0).
  bool Read(const nvinfer1::PluginFieldCollection* fields) noexcept {
    if (fields == nullptr || fields->fields == nullptr) return false;
    for (int32_t i = 0; i < fields->nbFields; ++i) {
      const auto& field = fields->fields[i];
      if (field.name == nullptr || field.data == nullptr || field.length != 1 ||
          field.type != nvinfer1::PluginFieldType::kINT32) {
        continue;
      }
      for (int j = 0; j < kCount; ++j) {
        if (std::strcmp(field.name, names_[j]) == 0) {
          values_[j] = *static_cast<const int32_t*>(field.data);
        }
      }
    }
    return true;
  }

 private:
  std::array<const char*, kCount> names_;
  std::array<int32_t, kCount> values_{};
  std::array<nvinfer1::PluginField, kCount> fields_;
  nvinfer1::PluginFieldCollection collection_;
};

struct RowStepList {
  int32_t count = 0;
  std::array<int32_t, kLiteRtNvidiaMaxRowStateOutputs> steps{};
};

bool ReadRowStepsField(const nvinfer1::PluginFieldCollection* fields,
                       const char* name, RowStepList* out) noexcept {
  *out = {};
  if (fields == nullptr || fields->fields == nullptr) return false;
  bool seen = false;
  for (int32_t i = 0; i < fields->nbFields; ++i) {
    const auto& field = fields->fields[i];
    if (field.name == nullptr || std::strcmp(field.name, name) != 0) continue;
    if (seen || field.type != nvinfer1::PluginFieldType::kINT32 ||
        field.length < 0 || field.length > kLiteRtNvidiaMaxRowStateOutputs) {
      return false;
    }
    if (field.length > 0) {
      if (field.data == nullptr) return false;
      const auto* data = static_cast<const int32_t*>(field.data);
      for (int32_t j = 0; j < field.length; ++j) {
        if (data[j] < 0) return false;
        out->steps[j] = data[j];
      }
    }
    out->count = field.length;
    seen = true;
  }
  return true;
}

// Shared plugin plumbing: FP32 linear tensors except the optional trailing
// INT32 valid length; two or more outputs (output 0 shaped like
// `FirstShapeInput`, remaining outputs shaped like `SecondShapeInput`).
class StatefulPluginBase : public nvinfer1::IPluginV3,
                           public nvinfer1::IPluginV3OneCore,
                           public nvinfer1::IPluginV3OneBuild,
                           public nvinfer1::IPluginV3OneRuntime {
 public:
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
  const char* getPluginVersion() const noexcept override {
    return kPluginVersion;
  }
  const char* getPluginNamespace() const noexcept override {
    return kPluginNamespace;
  }
  int32_t getNbOutputs() const noexcept override { return NumOutputs(); }

  int32_t getOutputDataTypes(nvinfer1::DataType* output_types,
                             int32_t num_outputs,
                             const nvinfer1::DataType* input_types,
                             int32_t num_inputs) const noexcept override {
    if (output_types == nullptr || input_types == nullptr ||
        num_inputs != NumInputs() || num_outputs != NumOutputs()) {
      return 1;
    }
    for (int i = 0; i < num_inputs; ++i) {
      if (input_types[i] != InputType(i)) return 1;
    }
    for (int32_t o = 0; o < num_outputs; ++o) {
      output_types[o] = nvinfer1::DataType::kFLOAT;
    }
    return 0;
  }

  bool supportsFormatCombination(
      int32_t position, const nvinfer1::DynamicPluginTensorDesc* in_out,
      int32_t num_inputs, int32_t num_outputs) noexcept override {
    if (in_out == nullptr || num_inputs != NumInputs() ||
        num_outputs != NumOutputs() || position < 0 ||
        position >= num_inputs + num_outputs) {
      return false;
    }
    const nvinfer1::DataType type = position < num_inputs
                                        ? InputType(position)
                                        : nvinfer1::DataType::kFLOAT;
    return in_out[position].desc.type == type &&
           in_out[position].desc.format == nvinfer1::TensorFormat::kLINEAR;
  }

  int32_t getOutputShapes(
      const nvinfer1::DimsExprs* inputs, int32_t num_inputs,
      const nvinfer1::DimsExprs* shape_inputs, int32_t num_shape_inputs,
      nvinfer1::DimsExprs* outputs, int32_t num_outputs,
      nvinfer1::IExprBuilder& expr_builder) noexcept override {
    static_cast<void>(shape_inputs);
    static_cast<void>(expr_builder);
    if (inputs == nullptr || outputs == nullptr || num_inputs != NumInputs() ||
        num_shape_inputs != 0 || num_outputs != NumOutputs()) {
      return 1;
    }
    outputs[0] = inputs[FirstShapeInput()];
    for (int32_t o = 1; o < num_outputs; ++o) {
      outputs[o] = inputs[SecondShapeInput()];
    }
    return 0;
  }

  int32_t configurePlugin(const nvinfer1::DynamicPluginTensorDesc* inputs,
                          int32_t num_inputs,
                          const nvinfer1::DynamicPluginTensorDesc* outputs,
                          int32_t num_outputs) noexcept override {
    return inputs != nullptr && outputs != nullptr &&
                   num_inputs == NumInputs() && num_outputs == NumOutputs()
               ? 0
               : 1;
  }

  int32_t onShapeChange(const nvinfer1::PluginTensorDesc* inputs,
                        int32_t num_inputs,
                        const nvinfer1::PluginTensorDesc* outputs,
                        int32_t num_outputs) noexcept override {
    return inputs != nullptr && outputs != nullptr &&
                   num_inputs == NumInputs() && num_outputs == NumOutputs()
               ? 0
               : 1;
  }

  size_t getWorkspaceSize(const nvinfer1::DynamicPluginTensorDesc*, int32_t,
                          const nvinfer1::DynamicPluginTensorDesc*,
                          int32_t) const noexcept override {
    return 0;
  }

  nvinfer1::IPluginV3* attachToContext(
      nvinfer1::IPluginResourceContext*) noexcept override {
    return clone();
  }

 protected:
  virtual int32_t NumInputs() const noexcept = 0;
  virtual int32_t NumOutputs() const noexcept { return 2; }
  virtual bool HasValidLen() const noexcept = 0;
  virtual int32_t FirstShapeInput() const noexcept = 0;
  virtual int32_t SecondShapeInput() const noexcept = 0;
  nvinfer1::DataType InputType(int position) const noexcept {
    return HasValidLen() && position == NumInputs() - 1
               ? nvinfer1::DataType::kINT32
               : nvinfer1::DataType::kFLOAT;
  }
  static int32_t Report(const char* plugin, cudaError_t status) noexcept {
    if (status == cudaSuccess) return 0;
    std::fprintf(stderr, "[%s] CUDA launch failed: %s (%d): %s\n", plugin,
                 cudaGetErrorName(status), static_cast<int>(status),
                 cudaGetErrorString(status));
    return 1;
  }
};

// ---------------------------------------------------------------------------
// gated_delta_update
// ---------------------------------------------------------------------------

constexpr char kGatedDeltaName[] = "LiteRtNvidiaGatedDeltaUpdate";
constexpr std::array<const char*, 5> kGatedDeltaFields = {
    "heads", "key_heads", "key_dim", "value_dim", "has_valid_len"};

class GatedDeltaUpdatePlugin final : public StatefulPluginBase {
 public:
  GatedDeltaUpdatePlugin(int32_t heads, int32_t key_heads, int32_t key_dim,
                         int32_t value_dim, int32_t has_valid_len) noexcept
      : fields_(kGatedDeltaFields) {
    fields_[0] = heads;
    fields_[1] = key_heads;
    fields_[2] = key_dim;
    fields_[3] = value_dim;
    fields_[4] = has_valid_len;
  }

  nvinfer1::IPluginV3* clone() noexcept override {
    return new (std::nothrow) GatedDeltaUpdatePlugin(
        fields_[0], fields_[1], fields_[2], fields_[3], fields_[4]);
  }
  const char* getPluginName() const noexcept override {
    return kGatedDeltaName;
  }

  int32_t enqueue(const nvinfer1::PluginTensorDesc* input_desc,
                  const nvinfer1::PluginTensorDesc* output_desc,
                  const void* const* inputs, void* const* outputs,
                  void* workspace, cudaStream_t stream) noexcept override {
    static_cast<void>(output_desc);
    static_cast<void>(workspace);
    if (input_desc == nullptr || inputs == nullptr || outputs == nullptr ||
        input_desc[2].dims.nbDims != 4) {
      return 1;
    }
    if (SkipPluginFamily("gated_delta")) return 0;
    if (DebugLaunches()) {
      DebugLaunch(kGatedDeltaName, input_desc[2].dims.d[2],
                  fields_[4] != 0 ? inputs[6] : nullptr, stream);
    }
    const LiteRtNvidiaGatedDeltaParams params = {
        fields_[0], fields_[1], static_cast<int32_t>(input_desc[2].dims.d[2]),
        fields_[2], fields_[3]};
    return Report(
        kGatedDeltaName,
        LiteRtNvidiaLaunchGatedDeltaUpdate(
            &params, static_cast<const float*>(inputs[0]),
            static_cast<const float*>(inputs[1]),
            static_cast<const float*>(inputs[2]),
            static_cast<const float*>(inputs[3]),
            static_cast<const float*>(inputs[4]),
            static_cast<const float*>(inputs[5]),
            fields_[4] != 0 ? static_cast<const int32_t*>(inputs[6]) : nullptr,
            static_cast<float*>(outputs[0]), static_cast<float*>(outputs[1]),
            stream));
  }

  const nvinfer1::PluginFieldCollection* getFieldsToSerialize() noexcept
      override {
    return fields_.Collection();
  }

 protected:
  int32_t NumInputs() const noexcept override {
    return fields_[4] != 0 ? 7 : 6;
  }
  bool HasValidLen() const noexcept override { return fields_[4] != 0; }
  int32_t FirstShapeInput() const noexcept override { return 2; }   // v
  int32_t SecondShapeInput() const noexcept override { return 5; }  // state

 private:
  IntFields<5> fields_;
};

class GatedDeltaUpdatePluginCreator final
    : public nvinfer1::IPluginCreatorV3One {
 public:
  GatedDeltaUpdatePluginCreator() noexcept : fields_(kGatedDeltaFields) {}

  nvinfer1::IPluginV3* createPlugin(
      const char* name, const nvinfer1::PluginFieldCollection* fields,
      nvinfer1::TensorRTPhase phase) noexcept override {
    static_cast<void>(name);
    static_cast<void>(phase);
    IntFields<5> values(kGatedDeltaFields);
    if (!values.Read(fields)) return nullptr;
    return CreateGatedDeltaUpdatePlugin(values[0], values[1], values[2],
                                        values[3], values[4] != 0);
  }
  const nvinfer1::PluginFieldCollection* getFieldNames() noexcept override {
    return fields_.Collection();
  }
  const char* getPluginName() const noexcept override {
    return kGatedDeltaName;
  }
  const char* getPluginVersion() const noexcept override {
    return kPluginVersion;
  }
  const char* getPluginNamespace() const noexcept override {
    return kPluginNamespace;
  }

 private:
  IntFields<5> fields_;
};

// ---------------------------------------------------------------------------
// odml.short_conv_step
// ---------------------------------------------------------------------------

constexpr char kShortConvName[] = "LiteRtNvidiaShortConv";
constexpr char kShortConvRowStepsField[] = "row_state_steps";
constexpr std::array<const char*, 6> kShortConvFields = {
    "channels", "taps", "silu", "has_valid_len", "residual_scale_bits",
    "num_heads"};
// The "silu" field: bit 0 the SiLU, bit 1 the channels-last layout of state
// and weight (a channels-first convolution keeps its field).
constexpr int32_t kShortConvSilu = 1;
constexpr int32_t kShortConvChannelsLast = 2;

class ShortConvPlugin final : public StatefulPluginBase {
 public:
  ShortConvPlugin(int32_t channels, int32_t taps, int32_t flags,
                  int32_t has_valid_len, float residual_scale,
                  int32_t num_heads,
                  const RowStepList& row_state_steps = {}) noexcept
      : channels_(channels),
        taps_(taps),
        flags_(flags),
        has_valid_len_(has_valid_len),
        residual_scale_bits_(residual_scale > 0.0f ? FloatBits(residual_scale)
                                                   : 0),
        num_heads_(num_heads),
        residual_scale_(residual_scale > 0.0f ? residual_scale : 0.0f),
        row_state_steps_(row_state_steps) {
    int32_t count = 0;
    serialized_fields_[count++] = {kShortConvFields[0], &channels_,
                                   nvinfer1::PluginFieldType::kINT32, 1};
    serialized_fields_[count++] = {kShortConvFields[1], &taps_,
                                   nvinfer1::PluginFieldType::kINT32, 1};
    serialized_fields_[count++] = {kShortConvFields[2], &flags_,
                                   nvinfer1::PluginFieldType::kINT32, 1};
    serialized_fields_[count++] = {kShortConvFields[3], &has_valid_len_,
                                   nvinfer1::PluginFieldType::kINT32, 1};
    if (residual_scale_bits_ != 0) {
      serialized_fields_[count++] = {kShortConvFields[4], &residual_scale_bits_,
                                     nvinfer1::PluginFieldType::kINT32, 1};
    }
    if (num_heads_ > 0) {
      serialized_fields_[count++] = {kShortConvFields[5], &num_heads_,
                                     nvinfer1::PluginFieldType::kINT32, 1};
    }
    if (row_state_steps_.count > 0) {
      serialized_fields_[count++] = {kShortConvRowStepsField,
                                     row_state_steps_.steps.data(),
                                     nvinfer1::PluginFieldType::kINT32,
                                     row_state_steps_.count};
    }
    field_collection_ = {count, serialized_fields_.data()};
  }

  nvinfer1::IPluginV3* clone() noexcept override {
    return new (std::nothrow)
        ShortConvPlugin(channels_, taps_, flags_, has_valid_len_,
                        residual_scale_, num_heads_, row_state_steps_);
  }
  const char* getPluginName() const noexcept override { return kShortConvName; }

  int32_t enqueue(const nvinfer1::PluginTensorDesc* input_desc,
                  const nvinfer1::PluginTensorDesc* output_desc,
                  const void* const* inputs, void* const* outputs,
                  void* workspace, cudaStream_t stream) noexcept override {
    static_cast<void>(output_desc);
    static_cast<void>(workspace);
    if (input_desc == nullptr || inputs == nullptr || outputs == nullptr ||
        input_desc[0].dims.nbDims < 2) {
      return 1;
    }
    if (SkipPluginFamily("short_conv")) return 0;
    const int32_t num_outputs = NumOutputs();
    for (int32_t o = 0; o < num_outputs; ++o) {
      if (outputs[o] == nullptr) return 1;
      for (int32_t prev = 0; prev < o; ++prev) {
        if (outputs[o] == outputs[prev]) return 1;
      }
    }
    if (row_state_steps_.count > 0) {
      for (int i = 0; i < NumInputs(); ++i) {
        if (i != 1 && inputs[i] == outputs[1]) return 1;
        for (int32_t o = 2; o < num_outputs; ++o) {
          if (inputs[i] == outputs[o]) return 1;
        }
      }
    }
    // Every leading dim of x [.., n, channels] is a token.
    int64_t tokens = 1;
    for (int i = 0; i + 1 < input_desc[0].dims.nbDims; ++i) {
      tokens *= input_desc[0].dims.d[i];
    }
    const float* dyn_weight = nullptr;
    if (num_heads_ > 0) {
      int64_t dyn_elems = 1;
      for (int i = 0; i < input_desc[3].dims.nbDims; ++i) {
        dyn_elems *= input_desc[3].dims.d[i];
      }
      if (dyn_elems != tokens * num_heads_ * taps_) {
        return 1;
      }
      dyn_weight = static_cast<const float*>(inputs[3]);
    }
    const int32_t* valid_len =
        has_valid_len_ != 0
            ? static_cast<const int32_t*>(inputs[NumInputs() - 1])
            : nullptr;
    if (DebugLaunches()) {
      DebugLaunch(kShortConvName, tokens, valid_len, stream);
    }
    const LiteRtNvidiaShortConvParams params = {
        channels_,
        static_cast<int32_t>(tokens),
        taps_,
        (flags_ & kShortConvSilu) != 0 ? 1 : 0,
        (flags_ & kShortConvChannelsLast) != 0 ? 1 : 0,
        residual_scale_,
        num_heads_};
    if (row_state_steps_.count > 0) {
      LiteRtNvidiaRowStateOutputs row_states{};
      row_states.count = row_state_steps_.count;
      for (int32_t i = 0; i < row_state_steps_.count; ++i) {
        row_states.ptrs[i] = static_cast<float*>(outputs[2 + i]);
        row_states.steps[i] = row_state_steps_.steps[i];
      }
      return Report(kShortConvName,
                    LiteRtNvidiaLaunchShortConvWithRowStates(
                        &params, static_cast<const float*>(inputs[0]),
                        static_cast<const float*>(inputs[1]),
                        static_cast<const float*>(inputs[2]), dyn_weight,
                        valid_len, static_cast<float*>(outputs[0]),
                        static_cast<float*>(outputs[1]), &row_states, stream));
    }
    return Report(kShortConvName,
                  LiteRtNvidiaLaunchShortConvWithDynamic(
                      &params, static_cast<const float*>(inputs[0]),
                      static_cast<const float*>(inputs[1]),
                      static_cast<const float*>(inputs[2]), dyn_weight,
                      valid_len, static_cast<float*>(outputs[0]),
                      static_cast<float*>(outputs[1]), stream));
  }

  const nvinfer1::PluginFieldCollection* getFieldsToSerialize() noexcept
      override {
    return &field_collection_;
  }

 protected:
  int32_t NumInputs() const noexcept override {
    return 3 + (num_heads_ > 0 ? 1 : 0) + (has_valid_len_ != 0 ? 1 : 0);
  }
  int32_t NumOutputs() const noexcept override {
    return 2 + row_state_steps_.count;
  }
  bool HasValidLen() const noexcept override { return has_valid_len_ != 0; }
  int32_t FirstShapeInput() const noexcept override { return 0; }   // x
  int32_t SecondShapeInput() const noexcept override { return 1; }  // state

 private:
  int32_t channels_;
  int32_t taps_;
  int32_t flags_;
  int32_t has_valid_len_;
  int32_t residual_scale_bits_;
  int32_t num_heads_;
  float residual_scale_;
  RowStepList row_state_steps_{};
  std::array<nvinfer1::PluginField, 7> serialized_fields_{};
  nvinfer1::PluginFieldCollection field_collection_{};
};

class ShortConvPluginCreator final : public nvinfer1::IPluginCreatorV3One {
 public:
  ShortConvPluginCreator() noexcept {
    for (int32_t i = 0; i < 6; ++i) {
      fields_[i] = {kShortConvFields[i], nullptr,
                    nvinfer1::PluginFieldType::kINT32, 1};
    }
    fields_[6] = {kShortConvRowStepsField, nullptr,
                  nvinfer1::PluginFieldType::kINT32, 1};
    field_collection_ = {static_cast<int32_t>(fields_.size()), fields_.data()};
  }

  nvinfer1::IPluginV3* createPlugin(
      const char* name, const nvinfer1::PluginFieldCollection* fields,
      nvinfer1::TensorRTPhase phase) noexcept override {
    static_cast<void>(name);
    static_cast<void>(phase);
    IntFields<6> values(kShortConvFields);
    if (!values.Read(fields)) return nullptr;
    RowStepList row_steps{};
    if (!ReadRowStepsField(fields, kShortConvRowStepsField, &row_steps)) {
      return nullptr;
    }
    const float residual_scale = values[4] != 0 ? BitsFloat(values[4]) : 0.0f;
    return CreateShortConvPlugin(
        values[0], values[1], (values[2] & kShortConvSilu) != 0, values[3] != 0,
        (values[2] & kShortConvChannelsLast) != 0, residual_scale, values[5],
        row_steps.count > 0 ? row_steps.steps.data() : nullptr,
        row_steps.count);
  }
  const nvinfer1::PluginFieldCollection* getFieldNames() noexcept override {
    return &field_collection_;
  }
  const char* getPluginName() const noexcept override { return kShortConvName; }
  const char* getPluginVersion() const noexcept override {
    return kPluginVersion;
  }
  const char* getPluginNamespace() const noexcept override {
    return kPluginNamespace;
  }

 private:
  std::array<nvinfer1::PluginField, 7> fields_{};
  nvinfer1::PluginFieldCollection field_collection_{};
};

// ---------------------------------------------------------------------------
// The whole gated DeltaNet layer
// ---------------------------------------------------------------------------

constexpr char kGatedDeltaNetName[] = "LiteRtNvidiaGatedDeltaNet";
// The epsilons travel as the bits of their floats.
constexpr std::array<const char*, 14> kGatedDeltaNetFields = {
    "key_heads",   "value_heads", "head_dim",     "taps",         "silu",
    "proj_stride", "qkv_offset",  "z_offset",     "a_offset",     "b_offset",
    "q_eps_bits",  "k_eps_bits",  "out_eps_bits", "has_valid_len"};
using GatedDeltaNetFields = IntFields<14>;

LiteRtNvidiaGatedDeltaNetParams GatedDeltaNetParams(
    const GatedDeltaNetFields& f, int64_t tokens) noexcept {
  LiteRtNvidiaGatedDeltaNetParams p{};
  p.tokens = static_cast<int32_t>(tokens);
  p.key_heads = f[0];
  p.value_heads = f[1];
  p.head_dim = f[2];
  p.taps = f[3];
  // Bit 0 the convolution's SiLU, bit 1 the sigmoid output gate.
  p.silu = f[4] & 1;
  p.sigmoid_gate = (f[4] >> 1) & 1;
  p.proj_stride = f[5];
  p.qkv_offset = f[6];
  p.z_offset = f[7];
  p.a_offset = f[8];
  p.b_offset = f[9];
  p.q_eps = BitsFloat(f[10]);
  p.k_eps = BitsFloat(f[11]);
  p.out_eps = BitsFloat(f[12]);
  return p;
}

// The rows of proj [.., n, proj_stride]: every dim but the last.
int64_t ProjRows(const nvinfer1::Dims& dims) noexcept {
  int64_t rows = 1;
  for (int i = 0; i + 1 < dims.nbDims; ++i) rows *= dims.d[i];
  return rows;
}

class GatedDeltaNetPlugin final : public nvinfer1::IPluginV3,
                                  public nvinfer1::IPluginV3OneCore,
                                  public nvinfer1::IPluginV3OneBuild,
                                  public nvinfer1::IPluginV3OneRuntime {
 public:
  explicit GatedDeltaNetPlugin(const GatedDeltaNetFields& values) noexcept
      : fields_(kGatedDeltaNetFields) {
    for (int i = 0; i < 14; ++i) fields_[i] = values[i];
  }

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
    return new (std::nothrow) GatedDeltaNetPlugin(fields_);
  }
  const char* getPluginName() const noexcept override {
    return kGatedDeltaNetName;
  }
  const char* getPluginVersion() const noexcept override {
    return kPluginVersion;
  }
  const char* getPluginNamespace() const noexcept override {
    return kPluginNamespace;
  }
  int32_t getNbOutputs() const noexcept override { return 3; }

  int32_t getOutputDataTypes(nvinfer1::DataType* output_types,
                             int32_t num_outputs,
                             const nvinfer1::DataType* input_types,
                             int32_t num_inputs) const noexcept override {
    if (output_types == nullptr || input_types == nullptr ||
        num_inputs != NumInputs() || num_outputs != 3) {
      return 1;
    }
    for (int i = 0; i < num_inputs; ++i) {
      if (input_types[i] != InputType(i)) return 1;
    }
    output_types[0] = nvinfer1::DataType::kBF16;
    output_types[1] = nvinfer1::DataType::kFLOAT;
    output_types[2] = nvinfer1::DataType::kFLOAT;
    return 0;
  }

  bool supportsFormatCombination(
      int32_t position, const nvinfer1::DynamicPluginTensorDesc* in_out,
      int32_t num_inputs, int32_t num_outputs) noexcept override {
    if (in_out == nullptr || num_inputs != NumInputs() || num_outputs != 3 ||
        position < 0 || position >= num_inputs + num_outputs) {
      return false;
    }
    const nvinfer1::DataType type = position < num_inputs ? InputType(position)
                                    : position == num_inputs
                                        ? nvinfer1::DataType::kBF16
                                        : nvinfer1::DataType::kFLOAT;
    return in_out[position].desc.type == type &&
           in_out[position].desc.format == nvinfer1::TensorFormat::kLINEAR;
  }

  int32_t getOutputShapes(
      const nvinfer1::DimsExprs* inputs, int32_t num_inputs,
      const nvinfer1::DimsExprs* shape_inputs, int32_t num_shape_inputs,
      nvinfer1::DimsExprs* outputs, int32_t num_outputs,
      nvinfer1::IExprBuilder& expr_builder) noexcept override {
    static_cast<void>(shape_inputs);
    if (inputs == nullptr || outputs == nullptr || num_inputs != NumInputs() ||
        num_shape_inputs != 0 || num_outputs != 3 || inputs[0].nbDims < 1) {
      return 1;
    }
    outputs[0] = inputs[0];
    outputs[0].d[outputs[0].nbDims - 1] =
        expr_builder.constant(fields_[1] * fields_[2]);
    outputs[1] = inputs[1];
    outputs[2] = inputs[2];
    return outputs[0].d[outputs[0].nbDims - 1] != nullptr ? 0 : 1;
  }

  int32_t configurePlugin(const nvinfer1::DynamicPluginTensorDesc* inputs,
                          int32_t num_inputs,
                          const nvinfer1::DynamicPluginTensorDesc* outputs,
                          int32_t num_outputs) noexcept override {
    return inputs != nullptr && outputs != nullptr &&
                   num_inputs == NumInputs() && num_outputs == 3
               ? 0
               : 1;
  }

  int32_t onShapeChange(const nvinfer1::PluginTensorDesc* inputs,
                        int32_t num_inputs,
                        const nvinfer1::PluginTensorDesc* outputs,
                        int32_t num_outputs) noexcept override {
    return inputs != nullptr && outputs != nullptr &&
                   num_inputs == NumInputs() && num_outputs == 3
               ? 0
               : 1;
  }

  size_t getWorkspaceSize(const nvinfer1::DynamicPluginTensorDesc* inputs,
                          int32_t num_inputs,
                          const nvinfer1::DynamicPluginTensorDesc* outputs,
                          int32_t num_outputs) const noexcept override {
    static_cast<void>(outputs);
    static_cast<void>(num_outputs);
    if (inputs == nullptr || num_inputs != NumInputs()) return 0;
    const auto params = GatedDeltaNetParams(fields_, ProjRows(inputs[0].max));
    return LiteRtNvidiaGatedDeltaNetWorkspaceBytes(&params);
  }

  int32_t enqueue(const nvinfer1::PluginTensorDesc* input_desc,
                  const nvinfer1::PluginTensorDesc* output_desc,
                  const void* const* inputs, void* const* outputs,
                  void* workspace, cudaStream_t stream) noexcept override {
    static_cast<void>(output_desc);
    if (input_desc == nullptr || inputs == nullptr || outputs == nullptr) {
      return 1;
    }
    if (SkipPluginFamily("gated_delta")) return 0;
    const int64_t tokens = ProjRows(input_desc[0].dims);
    const bool has_valid_len = fields_[13] != 0;
    if (DebugLaunches()) {
      DebugLaunch(kGatedDeltaNetName, tokens,
                  has_valid_len ? inputs[4] : nullptr, stream);
    }
    const auto params = GatedDeltaNetParams(fields_, tokens);
    const cudaError_t status = LiteRtNvidiaLaunchGatedDeltaNet(
        &params, inputs[0], static_cast<const float*>(inputs[1]),
        static_cast<const float*>(inputs[2]),
        static_cast<const float*>(inputs[3]),
        has_valid_len ? static_cast<const int32_t*>(inputs[4]) : nullptr,
        outputs[0], static_cast<float*>(outputs[1]),
        static_cast<float*>(outputs[2]), workspace, stream);
    if (status == cudaSuccess) return 0;
    std::fprintf(stderr, "[%s] CUDA launch failed: %s (%d): %s\n",
                 kGatedDeltaNetName, cudaGetErrorName(status),
                 static_cast<int>(status), cudaGetErrorString(status));
    return 1;
  }

  nvinfer1::IPluginV3* attachToContext(
      nvinfer1::IPluginResourceContext*) noexcept override {
    return clone();
  }
  const nvinfer1::PluginFieldCollection* getFieldsToSerialize() noexcept
      override {
    return fields_.Collection();
  }

 private:
  int32_t NumInputs() const noexcept { return fields_[13] != 0 ? 5 : 4; }
  nvinfer1::DataType InputType(int position) const noexcept {
    if (position == 0) return nvinfer1::DataType::kBF16;
    return position == 4 ? nvinfer1::DataType::kINT32
                         : nvinfer1::DataType::kFLOAT;
  }

  GatedDeltaNetFields fields_;
};

class GatedDeltaNetPluginCreator final : public nvinfer1::IPluginCreatorV3One {
 public:
  GatedDeltaNetPluginCreator() noexcept : fields_(kGatedDeltaNetFields) {}

  nvinfer1::IPluginV3* createPlugin(
      const char* name, const nvinfer1::PluginFieldCollection* fields,
      nvinfer1::TensorRTPhase phase) noexcept override {
    static_cast<void>(name);
    static_cast<void>(phase);
    GatedDeltaNetFields values(kGatedDeltaNetFields);
    if (!values.Read(fields)) return nullptr;
    return CreateGatedDeltaNetPlugin(GatedDeltaNetParams(values, 1),
                                     values[13] != 0);
  }
  const nvinfer1::PluginFieldCollection* getFieldNames() noexcept override {
    return fields_.Collection();
  }
  const char* getPluginName() const noexcept override {
    return kGatedDeltaNetName;
  }
  const char* getPluginVersion() const noexcept override {
    return kPluginVersion;
  }
  const char* getPluginNamespace() const noexcept override {
    return kPluginNamespace;
  }

 private:
  GatedDeltaNetFields fields_;
};

// ---------------------------------------------------------------------------
// odml.gated_delta_block
// ---------------------------------------------------------------------------

constexpr char kGatedDeltaBlockName[] = "LiteRtNvidiaGatedDeltaBlock";
// The epsilons travel as the bits of their floats.
constexpr std::array<const char*, 8> kGatedDeltaBlockFields = {
    "key_heads", "value_heads",   "key_dim",      "value_dim",
    "eps_bits",  "norm_eps_bits", "sigmoid_gate", "has_mask"};
using GatedDeltaBlockFields = IntFields<8>;

LiteRtNvidiaGatedDeltaBlockParams GatedDeltaBlockParams(
    const GatedDeltaBlockFields& f, int64_t tokens) noexcept {
  LiteRtNvidiaGatedDeltaBlockParams p{};
  p.tokens = static_cast<int32_t>(tokens);
  p.key_heads = f[0];
  p.value_heads = f[1];
  p.key_dim = f[2];
  p.value_dim = f[3];
  p.eps = BitsFloat(f[4]);
  p.norm_eps = BitsFloat(f[5]);
  p.sigmoid_gate = f[6];
  return p;
}

// Inputs conv_out, zba, the constants, the state and with has_mask the mask,
// all FP32; outputs the block's rows and the state.
class GatedDeltaBlockPlugin final : public StatefulPluginBase {
 public:
  explicit GatedDeltaBlockPlugin(const GatedDeltaBlockFields& values) noexcept
      : fields_(kGatedDeltaBlockFields) {
    for (int i = 0; i < 8; ++i) fields_[i] = values[i];
  }

  nvinfer1::IPluginV3* clone() noexcept override {
    return new (std::nothrow) GatedDeltaBlockPlugin(fields_);
  }
  const char* getPluginName() const noexcept override {
    return kGatedDeltaBlockName;
  }

  int32_t getOutputShapes(
      const nvinfer1::DimsExprs* inputs, int32_t num_inputs,
      const nvinfer1::DimsExprs* shape_inputs, int32_t num_shape_inputs,
      nvinfer1::DimsExprs* outputs, int32_t num_outputs,
      nvinfer1::IExprBuilder& expr_builder) noexcept override {
    static_cast<void>(shape_inputs);
    if (inputs == nullptr || outputs == nullptr || num_inputs != NumInputs() ||
        num_shape_inputs != 0 || num_outputs != 2 || inputs[0].nbDims < 1) {
      return 1;
    }
    // conv_out's rows, of every value head's values.
    outputs[0] = inputs[0];
    outputs[0].d[outputs[0].nbDims - 1] =
        expr_builder.constant(fields_[1] * fields_[3]);
    outputs[1] = inputs[3];
    return outputs[0].d[outputs[0].nbDims - 1] != nullptr ? 0 : 1;
  }

  size_t getWorkspaceSize(const nvinfer1::DynamicPluginTensorDesc* inputs,
                          int32_t num_inputs,
                          const nvinfer1::DynamicPluginTensorDesc* outputs,
                          int32_t num_outputs) const noexcept override {
    static_cast<void>(outputs);
    static_cast<void>(num_outputs);
    if (inputs == nullptr || num_inputs != NumInputs()) return 0;
    const auto params = GatedDeltaBlockParams(fields_, ProjRows(inputs[0].max));
    return LiteRtNvidiaGatedDeltaBlockWorkspaceBytes(&params);
  }

  int32_t enqueue(const nvinfer1::PluginTensorDesc* input_desc,
                  const nvinfer1::PluginTensorDesc* output_desc,
                  const void* const* inputs, void* const* outputs,
                  void* workspace, cudaStream_t stream) noexcept override {
    static_cast<void>(output_desc);
    if (input_desc == nullptr || inputs == nullptr || outputs == nullptr) {
      return 1;
    }
    if (SkipPluginFamily("gated_delta")) return 0;
    // Every leading dim of conv_out [.., n, channels] is a token.
    const int64_t tokens = ProjRows(input_desc[0].dims);
    if (DebugLaunches()) {
      DebugLaunch(kGatedDeltaBlockName, tokens, nullptr, stream);
    }
    const auto params = GatedDeltaBlockParams(fields_, tokens);
    // The constants: a_log and dt_bias per value head, then norm_weight.
    const float* constants = static_cast<const float*>(inputs[2]);
    return Report(
        kGatedDeltaBlockName,
        LiteRtNvidiaLaunchGatedDeltaBlock(
            &params, static_cast<const float*>(inputs[0]),
            static_cast<const float*>(inputs[1]), constants,
            constants + params.value_heads, constants + 2 * params.value_heads,
            static_cast<const float*>(inputs[3]),
            fields_[7] != 0 ? static_cast<const float*>(inputs[4]) : nullptr,
            static_cast<float*>(outputs[0]), static_cast<float*>(outputs[1]),
            workspace, stream));
  }

  const nvinfer1::PluginFieldCollection* getFieldsToSerialize() noexcept
      override {
    return fields_.Collection();
  }

 protected:
  int32_t NumInputs() const noexcept override {
    return fields_[7] != 0 ? 5 : 4;
  }
  bool HasValidLen() const noexcept override { return false; }
  int32_t FirstShapeInput() const noexcept override { return 0; }   // conv_out
  int32_t SecondShapeInput() const noexcept override { return 3; }  // state

 private:
  GatedDeltaBlockFields fields_;
};

class GatedDeltaBlockPluginCreator final
    : public nvinfer1::IPluginCreatorV3One {
 public:
  GatedDeltaBlockPluginCreator() noexcept : fields_(kGatedDeltaBlockFields) {}

  nvinfer1::IPluginV3* createPlugin(
      const char* name, const nvinfer1::PluginFieldCollection* fields,
      nvinfer1::TensorRTPhase phase) noexcept override {
    static_cast<void>(name);
    static_cast<void>(phase);
    GatedDeltaBlockFields values(kGatedDeltaBlockFields);
    if (!values.Read(fields)) return nullptr;
    return CreateGatedDeltaBlockPlugin(GatedDeltaBlockParams(values, 1),
                                       values[7] != 0);
  }
  const nvinfer1::PluginFieldCollection* getFieldNames() noexcept override {
    return fields_.Collection();
  }
  const char* getPluginName() const noexcept override {
    return kGatedDeltaBlockName;
  }
  const char* getPluginVersion() const noexcept override {
    return kPluginVersion;
  }
  const char* getPluginNamespace() const noexcept override {
    return kPluginNamespace;
  }

 private:
  GatedDeltaBlockFields fields_;
};

// ---------------------------------------------------------------------------
// Fused odml.short_conv_step + odml.gated_delta_block (BF16 in/out)
// ---------------------------------------------------------------------------

constexpr char kFusedGatedDeltaBlockName[] = "LiteRtNvidiaFusedGatedDeltaBlock";
constexpr char kConvRowStepsField[] = "conv_row_steps";
constexpr char kRecRowStepsField[] = "rec_row_steps";
// The epsilons travel as the bits of their floats; conv_flags holds
// kShortConvSilu (bit 0) and kShortConvChannelsLast (bit 1).
constexpr std::array<const char*, 15> kFusedGatedDeltaBlockFields = {
    "key_heads",     "value_heads",   "key_dim",      "value_dim",
    "eps_bits",      "norm_eps_bits", "sigmoid_gate", "taps",
    "conv_flags",    "proj_stride",   "conv_offset",  "zba_offset",
    "has_valid_len", "has_mask",      "split_proj"};
using FusedGatedDeltaBlockFields = IntFields<15>;

LiteRtNvidiaFusedGatedDeltaBlockParams FusedGatedDeltaBlockParams(
    const FusedGatedDeltaBlockFields& f, int64_t tokens) noexcept {
  LiteRtNvidiaFusedGatedDeltaBlockParams p{};
  p.block.tokens = static_cast<int32_t>(tokens);
  p.block.key_heads = f[0];
  p.block.value_heads = f[1];
  p.block.key_dim = f[2];
  p.block.value_dim = f[3];
  p.block.eps = BitsFloat(f[4]);
  p.block.norm_eps = BitsFloat(f[5]);
  p.block.sigmoid_gate = f[6];
  p.taps = f[7];
  p.silu = (f[8] & kShortConvSilu) != 0 ? 1 : 0;
  p.channels_last = (f[8] & kShortConvChannelsLast) != 0 ? 1 : 0;
  p.proj_stride = f[9];
  p.conv_offset = f[10];
  p.zba_offset = f[11];
  return p;
}

LiteRtNvidiaFusedGatedDeltaBlockSplitParams FusedGatedDeltaBlockSplitParams(
    const FusedGatedDeltaBlockFields& f, int64_t tokens) noexcept {
  const LiteRtNvidiaFusedGatedDeltaBlockParams base =
      FusedGatedDeltaBlockParams(f, tokens);
  LiteRtNvidiaFusedGatedDeltaBlockSplitParams s{};
  s.block = base.block;
  s.taps = base.taps;
  s.silu = base.silu;
  s.channels_last = base.channels_last;
  const int64_t keys =
      static_cast<int64_t>(s.block.key_heads) * s.block.key_dim;
  const int64_t values =
      static_cast<int64_t>(s.block.value_heads) * s.block.value_dim;
  s.conv_stride = static_cast<int32_t>(2 * keys + values);
  s.conv_offset = 0;
  s.zba_stride = static_cast<int32_t>(
      values + 2 * static_cast<int64_t>(s.block.value_heads));
  s.zba_offset = 0;
  return s;
}

class FusedGatedDeltaBlockPlugin final : public nvinfer1::IPluginV3,
                                         public nvinfer1::IPluginV3OneCore,
                                         public nvinfer1::IPluginV3OneBuild,
                                         public nvinfer1::IPluginV3OneRuntime {
 public:
  explicit FusedGatedDeltaBlockPlugin(
      const FusedGatedDeltaBlockFields& values,
      const RowStepList& conv_row_steps = {},
      const RowStepList& rec_row_steps = {}) noexcept
      : fields_(kFusedGatedDeltaBlockFields),
        conv_row_steps_(conv_row_steps),
        rec_row_steps_(rec_row_steps) {
    for (int i = 0; i < 15; ++i) fields_[i] = values[i];
    const auto* base = fields_.Collection();
    int32_t count = base->nbFields;
    for (int32_t i = 0; i < count; ++i) {
      serialized_fields_[i] = base->fields[i];
    }
    if (conv_row_steps_.count > 0) {
      serialized_fields_[count++] = {kConvRowStepsField,
                                     conv_row_steps_.steps.data(),
                                     nvinfer1::PluginFieldType::kINT32,
                                     conv_row_steps_.count};
    }
    if (rec_row_steps_.count > 0) {
      serialized_fields_[count++] = {kRecRowStepsField,
                                     rec_row_steps_.steps.data(),
                                     nvinfer1::PluginFieldType::kINT32,
                                     rec_row_steps_.count};
    }
    field_collection_ = {count, serialized_fields_.data()};
  }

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
    return new (std::nothrow)
        FusedGatedDeltaBlockPlugin(fields_, conv_row_steps_, rec_row_steps_);
  }
  const char* getPluginName() const noexcept override {
    return kFusedGatedDeltaBlockName;
  }
  const char* getPluginVersion() const noexcept override {
    return kPluginVersion;
  }
  const char* getPluginNamespace() const noexcept override {
    return kPluginNamespace;
  }
  int32_t getNbOutputs() const noexcept override { return NumOutputs(); }

  int32_t getOutputDataTypes(nvinfer1::DataType* output_types,
                             int32_t num_outputs,
                             const nvinfer1::DataType* input_types,
                             int32_t num_inputs) const noexcept override {
    if (output_types == nullptr || input_types == nullptr ||
        num_inputs != NumInputs() || num_outputs != NumOutputs()) {
      return 1;
    }
    for (int i = 0; i < num_inputs; ++i) {
      if (input_types[i] != InputType(i)) return 1;
    }
    output_types[0] = nvinfer1::DataType::kBF16;
    for (int32_t o = 1; o < num_outputs; ++o) {
      output_types[o] = nvinfer1::DataType::kFLOAT;
    }
    return 0;
  }

  bool supportsFormatCombination(
      int32_t position, const nvinfer1::DynamicPluginTensorDesc* in_out,
      int32_t num_inputs, int32_t num_outputs) noexcept override {
    if (in_out == nullptr || num_inputs != NumInputs() ||
        num_outputs != NumOutputs() || position < 0 ||
        position >= num_inputs + num_outputs) {
      return false;
    }
    const nvinfer1::DataType type = position < num_inputs ? InputType(position)
                                    : position == num_inputs
                                        ? nvinfer1::DataType::kBF16
                                        : nvinfer1::DataType::kFLOAT;
    return in_out[position].desc.type == type &&
           in_out[position].desc.format == nvinfer1::TensorFormat::kLINEAR;
  }

  int32_t getOutputShapes(
      const nvinfer1::DimsExprs* inputs, int32_t num_inputs,
      const nvinfer1::DimsExprs* shape_inputs, int32_t num_shape_inputs,
      nvinfer1::DimsExprs* outputs, int32_t num_outputs,
      nvinfer1::IExprBuilder& expr_builder) noexcept override {
    static_cast<void>(shape_inputs);
    if (inputs == nullptr || outputs == nullptr || num_inputs != NumInputs() ||
        num_shape_inputs != 0 || num_outputs != NumOutputs() ||
        inputs[0].nbDims < 1 || (SplitProj() && inputs[1].nbDims < 1)) {
      return 1;
    }
    const int off = InputOffset();
    outputs[0] = inputs[0];
    outputs[0].d[outputs[0].nbDims - 1] =
        expr_builder.constant(fields_[1] * fields_[3]);
    outputs[1] = inputs[1 + off];
    outputs[2] = inputs[4 + off];
    for (int32_t i = 0; i < conv_row_steps_.count; ++i) {
      outputs[3 + i] = inputs[1 + off];
    }
    for (int32_t i = 0; i < rec_row_steps_.count; ++i) {
      outputs[3 + conv_row_steps_.count + i] = inputs[4 + off];
    }
    return outputs[0].d[outputs[0].nbDims - 1] != nullptr ? 0 : 1;
  }

  int32_t configurePlugin(const nvinfer1::DynamicPluginTensorDesc* inputs,
                          int32_t num_inputs,
                          const nvinfer1::DynamicPluginTensorDesc* outputs,
                          int32_t num_outputs) noexcept override {
    if (inputs == nullptr || outputs == nullptr || num_inputs != NumInputs() ||
        num_outputs != NumOutputs() || inputs[0].desc.dims.nbDims < 1 ||
        (SplitProj() && inputs[1].desc.dims.nbDims < 1)) {
      return 1;
    }
    if (SplitProj()) {
      const int64_t keys = static_cast<int64_t>(fields_[0]) * fields_[2];
      const int64_t values = static_cast<int64_t>(fields_[1]) * fields_[3];
      const int64_t conv_last =
          inputs[0].desc.dims.d[inputs[0].desc.dims.nbDims - 1];
      const int64_t zba_last =
          inputs[1].desc.dims.d[inputs[1].desc.dims.nbDims - 1];
      if ((conv_last >= 0 && conv_last != 2 * keys + values) ||
          (zba_last >= 0 &&
           zba_last != values + 2 * static_cast<int64_t>(fields_[1]))) {
        return 1;
      }
    }
    return 0;
  }

  int32_t onShapeChange(const nvinfer1::PluginTensorDesc* inputs,
                        int32_t num_inputs,
                        const nvinfer1::PluginTensorDesc* outputs,
                        int32_t num_outputs) noexcept override {
    return inputs != nullptr && outputs != nullptr &&
                   num_inputs == NumInputs() && num_outputs == NumOutputs() &&
                   inputs[0].dims.nbDims >= 1 &&
                   (!SplitProj() || inputs[1].dims.nbDims >= 1)
               ? 0
               : 1;
  }

  size_t getWorkspaceSize(const nvinfer1::DynamicPluginTensorDesc* inputs,
                          int32_t num_inputs,
                          const nvinfer1::DynamicPluginTensorDesc* outputs,
                          int32_t num_outputs) const noexcept override {
    static_cast<void>(outputs);
    static_cast<void>(num_outputs);
    if (inputs == nullptr || num_inputs != NumInputs() ||
        inputs[0].max.nbDims < 1) {
      return 0;
    }
    if (SplitProj()) {
      const auto params =
          FusedGatedDeltaBlockSplitParams(fields_, ProjRows(inputs[0].max));
      return LiteRtNvidiaFusedGatedDeltaBlockSplitWorkspaceBytes(&params);
    }
    const auto params =
        FusedGatedDeltaBlockParams(fields_, ProjRows(inputs[0].max));
    return LiteRtNvidiaFusedGatedDeltaBlockWorkspaceBytes(&params);
  }

  int32_t enqueue(const nvinfer1::PluginTensorDesc* input_desc,
                  const nvinfer1::PluginTensorDesc* output_desc,
                  const void* const* inputs, void* const* outputs,
                  void* workspace, cudaStream_t stream) noexcept override {
    static_cast<void>(output_desc);
    if (input_desc == nullptr || inputs == nullptr || outputs == nullptr ||
        input_desc[0].dims.nbDims < 1 ||
        (SplitProj() && input_desc[1].dims.nbDims < 1)) {
      return 1;
    }
    if (SkipPluginFamily("gated_delta")) return 0;
    const int32_t num_outputs = NumOutputs();
    for (int32_t o = 0; o < num_outputs; ++o) {
      if (outputs[o] == nullptr) return 1;
      for (int32_t prev = 0; prev < o; ++prev) {
        if (outputs[o] == outputs[prev]) return 1;
      }
    }
    const int off = InputOffset();
    for (int i = 0; i < NumInputs(); ++i) {
      if (inputs[i] == outputs[0]) return 1;
      if (i != 1 + off && inputs[i] == outputs[1]) return 1;
      if (i != 4 + off && inputs[i] == outputs[2]) return 1;
      for (int32_t o = 3; o < num_outputs; ++o) {
        if (inputs[i] == outputs[o]) return 1;
      }
    }
    const int64_t tokens = ProjRows(input_desc[0].dims);
    const int32_t* valid_len =
        HasValidLen() ? static_cast<const int32_t*>(inputs[5 + off]) : nullptr;
    const float* mask =
        HasMask()
            ? static_cast<const float*>(inputs[(HasValidLen() ? 6 : 5) + off])
            : nullptr;
    if (DebugLaunches()) {
      DebugLaunch(kFusedGatedDeltaBlockName, tokens, valid_len, stream);
    }
    const float* constants = static_cast<const float*>(inputs[3 + off]);
    const bool has_row_states =
        conv_row_steps_.count > 0 || rec_row_steps_.count > 0;
    LiteRtNvidiaRowStateOutputs conv_rs{};
    LiteRtNvidiaRowStateOutputs rec_rs{};
    if (has_row_states) {
      conv_rs.count = conv_row_steps_.count;
      for (int32_t i = 0; i < conv_row_steps_.count; ++i) {
        conv_rs.ptrs[i] = static_cast<float*>(outputs[3 + i]);
        conv_rs.steps[i] = conv_row_steps_.steps[i];
      }
      rec_rs.count = rec_row_steps_.count;
      for (int32_t i = 0; i < rec_row_steps_.count; ++i) {
        rec_rs.ptrs[i] =
            static_cast<float*>(outputs[3 + conv_row_steps_.count + i]);
        rec_rs.steps[i] = rec_row_steps_.steps[i];
      }
    }
    cudaError_t status = cudaSuccess;
    if (SplitProj()) {
      const auto params = FusedGatedDeltaBlockSplitParams(fields_, tokens);
      if (ProjRows(input_desc[1].dims) != tokens ||
          input_desc[0].dims.d[input_desc[0].dims.nbDims - 1] !=
              params.conv_stride ||
          input_desc[1].dims.d[input_desc[1].dims.nbDims - 1] !=
              params.zba_stride) {
        return 1;
      }
      if (has_row_states) {
        status = LiteRtNvidiaLaunchFusedGatedDeltaBlockSplitWithRowStates(
            &params, inputs[0], inputs[1], static_cast<const float*>(inputs[2]),
            static_cast<const float*>(inputs[3]), constants,
            constants + params.block.value_heads,
            constants + 2 * params.block.value_heads,
            static_cast<const float*>(inputs[5]), valid_len, mask, outputs[0],
            static_cast<float*>(outputs[1]), static_cast<float*>(outputs[2]),
            conv_rs.count > 0 ? &conv_rs : nullptr,
            rec_rs.count > 0 ? &rec_rs : nullptr, workspace, stream);
      } else {
        status = LiteRtNvidiaLaunchFusedGatedDeltaBlockSplit(
            &params, inputs[0], inputs[1], static_cast<const float*>(inputs[2]),
            static_cast<const float*>(inputs[3]), constants,
            constants + params.block.value_heads,
            constants + 2 * params.block.value_heads,
            static_cast<const float*>(inputs[5]), valid_len, mask, outputs[0],
            static_cast<float*>(outputs[1]), static_cast<float*>(outputs[2]),
            workspace, stream);
      }
    } else {
      const auto params = FusedGatedDeltaBlockParams(fields_, tokens);
      if (input_desc[0].dims.d[input_desc[0].dims.nbDims - 1] !=
          params.proj_stride) {
        return 1;
      }
      if (has_row_states) {
        status = LiteRtNvidiaLaunchFusedGatedDeltaBlockWithRowStates(
            &params, inputs[0], static_cast<const float*>(inputs[1]),
            static_cast<const float*>(inputs[2]), constants,
            constants + params.block.value_heads,
            constants + 2 * params.block.value_heads,
            static_cast<const float*>(inputs[4]), valid_len, mask, outputs[0],
            static_cast<float*>(outputs[1]), static_cast<float*>(outputs[2]),
            conv_rs.count > 0 ? &conv_rs : nullptr,
            rec_rs.count > 0 ? &rec_rs : nullptr, workspace, stream);
      } else {
        status = LiteRtNvidiaLaunchFusedGatedDeltaBlock(
            &params, inputs[0], static_cast<const float*>(inputs[1]),
            static_cast<const float*>(inputs[2]), constants,
            constants + params.block.value_heads,
            constants + 2 * params.block.value_heads,
            static_cast<const float*>(inputs[4]), valid_len, mask, outputs[0],
            static_cast<float*>(outputs[1]), static_cast<float*>(outputs[2]),
            workspace, stream);
      }
    }
    if (status == cudaSuccess) return 0;
    std::fprintf(stderr, "[%s] CUDA launch failed: %s (%d): %s\n",
                 kFusedGatedDeltaBlockName, cudaGetErrorName(status),
                 static_cast<int>(status), cudaGetErrorString(status));
    return 1;
  }

  nvinfer1::IPluginV3* attachToContext(
      nvinfer1::IPluginResourceContext*) noexcept override {
    return clone();
  }
  const nvinfer1::PluginFieldCollection* getFieldsToSerialize() noexcept
      override {
    return &field_collection_;
  }

 private:
  bool HasValidLen() const noexcept { return fields_[12] != 0; }
  bool HasMask() const noexcept { return fields_[13] != 0; }
  bool SplitProj() const noexcept { return fields_[14] != 0; }
  int InputOffset() const noexcept { return SplitProj() ? 1 : 0; }
  int32_t NumInputs() const noexcept {
    return 5 + InputOffset() + (HasValidLen() ? 1 : 0) + (HasMask() ? 1 : 0);
  }
  int32_t NumOutputs() const noexcept {
    return 3 + conv_row_steps_.count + rec_row_steps_.count;
  }
  nvinfer1::DataType InputType(int position) const noexcept {
    const int off = InputOffset();
    if (position <= off) return nvinfer1::DataType::kBF16;
    if (HasValidLen() && position == 5 + off) return nvinfer1::DataType::kINT32;
    return nvinfer1::DataType::kFLOAT;
  }

  FusedGatedDeltaBlockFields fields_;
  RowStepList conv_row_steps_{};
  RowStepList rec_row_steps_{};
  std::array<nvinfer1::PluginField, 17> serialized_fields_{};
  nvinfer1::PluginFieldCollection field_collection_{};
};

class FusedGatedDeltaBlockPluginCreator final
    : public nvinfer1::IPluginCreatorV3One {
 public:
  FusedGatedDeltaBlockPluginCreator() noexcept {
    for (int32_t i = 0; i < 15; ++i) {
      fields_[i] = {kFusedGatedDeltaBlockFields[i], nullptr,
                    nvinfer1::PluginFieldType::kINT32, 1};
    }
    fields_[15] = {kConvRowStepsField, nullptr,
                   nvinfer1::PluginFieldType::kINT32, 1};
    fields_[16] = {kRecRowStepsField, nullptr,
                   nvinfer1::PluginFieldType::kINT32, 1};
    field_collection_ = {static_cast<int32_t>(fields_.size()), fields_.data()};
  }

  nvinfer1::IPluginV3* createPlugin(
      const char* name, const nvinfer1::PluginFieldCollection* fields,
      nvinfer1::TensorRTPhase phase) noexcept override {
    static_cast<void>(name);
    static_cast<void>(phase);
    FusedGatedDeltaBlockFields values(kFusedGatedDeltaBlockFields);
    if (!values.Read(fields)) return nullptr;
    RowStepList conv_row_steps{};
    RowStepList rec_row_steps{};
    if (!ReadRowStepsField(fields, kConvRowStepsField, &conv_row_steps) ||
        !ReadRowStepsField(fields, kRecRowStepsField, &rec_row_steps)) {
      return nullptr;
    }
    return CreateFusedGatedDeltaBlockPlugin(
        FusedGatedDeltaBlockParams(values, 1), values[12] != 0, values[13] != 0,
        values[14] != 0,
        conv_row_steps.count > 0 ? conv_row_steps.steps.data() : nullptr,
        conv_row_steps.count,
        rec_row_steps.count > 0 ? rec_row_steps.steps.data() : nullptr,
        rec_row_steps.count);
  }
  const nvinfer1::PluginFieldCollection* getFieldNames() noexcept override {
    return &field_collection_;
  }
  const char* getPluginName() const noexcept override {
    return kFusedGatedDeltaBlockName;
  }
  const char* getPluginVersion() const noexcept override {
    return kPluginVersion;
  }
  const char* getPluginNamespace() const noexcept override {
    return kPluginNamespace;
  }

 private:
  std::array<nvinfer1::PluginField, 17> fields_{};
  nvinfer1::PluginFieldCollection field_collection_{};
};

}  // namespace

nvinfer1::IPluginV3* CreateFusedGatedDeltaBlockPlugin(
    const LiteRtNvidiaFusedGatedDeltaBlockParams& params, bool has_valid_len,
    bool has_mask, bool split_proj, const int32_t* conv_row_steps,
    int32_t num_conv_row_steps, const int32_t* rec_row_steps,
    int32_t num_rec_row_steps) noexcept {
  if (num_conv_row_steps < 0 ||
      num_conv_row_steps > kLiteRtNvidiaMaxRowStateOutputs ||
      num_rec_row_steps < 0 ||
      num_rec_row_steps > kLiteRtNvidiaMaxRowStateOutputs ||
      (num_conv_row_steps > 0 && conv_row_steps == nullptr) ||
      (num_rec_row_steps > 0 && rec_row_steps == nullptr)) {
    return nullptr;
  }
  RowStepList conv_steps{};
  conv_steps.count = num_conv_row_steps;
  for (int32_t i = 0; i < num_conv_row_steps; ++i) {
    if (conv_row_steps[i] < 0) return nullptr;
    conv_steps.steps[i] = conv_row_steps[i];
  }
  RowStepList rec_steps{};
  rec_steps.count = num_rec_row_steps;
  for (int32_t i = 0; i < num_rec_row_steps; ++i) {
    if (rec_row_steps[i] < 0) return nullptr;
    rec_steps.steps[i] = rec_row_steps[i];
  }
  if (split_proj) {
    LiteRtNvidiaFusedGatedDeltaBlockSplitParams check{};
    check.block = params.block;
    check.block.tokens = 1;
    check.taps = params.taps;
    check.silu = params.silu;
    check.channels_last = params.channels_last;
    const int64_t keys =
        static_cast<int64_t>(check.block.key_heads) * check.block.key_dim;
    const int64_t values =
        static_cast<int64_t>(check.block.value_heads) * check.block.value_dim;
    const int64_t channels = 2 * keys + values;
    const int64_t zba_width =
        values + 2 * static_cast<int64_t>(check.block.value_heads);
    if (keys < 1 || values < 1 ||
        channels > std::numeric_limits<int32_t>::max() ||
        zba_width > std::numeric_limits<int32_t>::max()) {
      return nullptr;
    }
    check.conv_stride = static_cast<int32_t>(channels);
    check.zba_stride = static_cast<int32_t>(zba_width);
    if (!LiteRtNvidiaFusedGatedDeltaBlockSplitSupports(&check)) return nullptr;
  } else {
    LiteRtNvidiaFusedGatedDeltaBlockParams check = params;
    check.block.tokens = 1;
    if (!LiteRtNvidiaFusedGatedDeltaBlockSupports(&check)) return nullptr;
  }
  FusedGatedDeltaBlockFields values(kFusedGatedDeltaBlockFields);
  values[0] = params.block.key_heads;
  values[1] = params.block.value_heads;
  values[2] = params.block.key_dim;
  values[3] = params.block.value_dim;
  values[4] = FloatBits(params.block.eps);
  values[5] = FloatBits(params.block.norm_eps);
  values[6] = params.block.sigmoid_gate != 0 ? 1 : 0;
  values[7] = params.taps;
  values[8] = (params.silu != 0 ? kShortConvSilu : 0) |
              (params.channels_last != 0 ? kShortConvChannelsLast : 0);
  values[9] = params.proj_stride;
  values[10] = params.conv_offset;
  values[11] = params.zba_offset;
  values[12] = has_valid_len ? 1 : 0;
  values[13] = has_mask ? 1 : 0;
  values[14] = split_proj ? 1 : 0;
  return new (std::nothrow)
      FusedGatedDeltaBlockPlugin(values, conv_steps, rec_steps);
}

nvinfer1::IPluginV3* CreateGatedDeltaBlockPlugin(
    const LiteRtNvidiaGatedDeltaBlockParams& params, bool has_mask) noexcept {
  LiteRtNvidiaGatedDeltaBlockParams check = params;
  check.tokens = 1;
  if (!LiteRtNvidiaGatedDeltaBlockSupports(&check)) return nullptr;
  GatedDeltaBlockFields values(kGatedDeltaBlockFields);
  values[0] = params.key_heads;
  values[1] = params.value_heads;
  values[2] = params.key_dim;
  values[3] = params.value_dim;
  values[4] = FloatBits(params.eps);
  values[5] = FloatBits(params.norm_eps);
  values[6] = params.sigmoid_gate != 0 ? 1 : 0;
  values[7] = has_mask ? 1 : 0;
  return new (std::nothrow) GatedDeltaBlockPlugin(values);
}

nvinfer1::IPluginV3* CreateGatedDeltaNetPlugin(
    const LiteRtNvidiaGatedDeltaNetParams& params,
    bool has_valid_len) noexcept {
  LiteRtNvidiaGatedDeltaNetParams check = params;
  check.tokens = 1;
  if (!LiteRtNvidiaGatedDeltaNetSupports(&check)) return nullptr;
  GatedDeltaNetFields values(kGatedDeltaNetFields);
  values[0] = params.key_heads;
  values[1] = params.value_heads;
  values[2] = params.head_dim;
  values[3] = params.taps;
  // The sigmoid output gate in bit 1: a silu-gated layer keeps its field.
  values[4] = params.silu | (params.sigmoid_gate != 0 ? 2 : 0);
  values[5] = params.proj_stride;
  values[6] = params.qkv_offset;
  values[7] = params.z_offset;
  values[8] = params.a_offset;
  values[9] = params.b_offset;
  values[10] = FloatBits(params.q_eps);
  values[11] = FloatBits(params.k_eps);
  values[12] = FloatBits(params.out_eps);
  values[13] = has_valid_len ? 1 : 0;
  return new (std::nothrow) GatedDeltaNetPlugin(values);
}

nvinfer1::IPluginV3* CreateGatedDeltaUpdatePlugin(int32_t heads,
                                                  int32_t key_heads,
                                                  int32_t key_dim,
                                                  int32_t value_dim,
                                                  bool has_valid_len) noexcept {
  const LiteRtNvidiaGatedDeltaParams params = {heads, key_heads, 1, key_dim,
                                               value_dim};
  if (!LiteRtNvidiaGatedDeltaSupports(&params)) return nullptr;
  return new (std::nothrow) GatedDeltaUpdatePlugin(
      heads, key_heads, key_dim, value_dim, has_valid_len ? 1 : 0);
}

nvinfer1::IPluginV3* CreateShortConvPlugin(
    int32_t channels, int32_t taps, bool silu, bool has_valid_len,
    bool channels_last, float residual_scale, int32_t num_heads,
    const int32_t* row_state_steps, int32_t num_row_state_steps) noexcept {
  if (num_row_state_steps < 0 ||
      num_row_state_steps > kLiteRtNvidiaMaxRowStateOutputs ||
      (num_row_state_steps > 0 && row_state_steps == nullptr)) {
    return nullptr;
  }
  RowStepList row_steps{};
  row_steps.count = num_row_state_steps;
  for (int32_t i = 0; i < num_row_state_steps; ++i) {
    if (row_state_steps[i] < 0) return nullptr;
    row_steps.steps[i] = row_state_steps[i];
  }
  const LiteRtNvidiaShortConvParams params = {
      channels,       1,        taps, silu ? 1 : 0, channels_last ? 1 : 0,
      residual_scale, num_heads};
  if (!LiteRtNvidiaShortConvSupports(&params)) return nullptr;
  return new (std::nothrow)
      ShortConvPlugin(channels, taps,
                      (silu ? kShortConvSilu : 0) |
                          (channels_last ? kShortConvChannelsLast : 0),
                      has_valid_len ? 1 : 0, residual_scale, num_heads,
                      row_steps);
}

void EnsureGatedDeltaPluginsRegistered() noexcept {}

REGISTER_TENSORRT_PLUGIN(GatedDeltaUpdatePluginCreator);
REGISTER_TENSORRT_PLUGIN(ShortConvPluginCreator);
REGISTER_TENSORRT_PLUGIN(GatedDeltaNetPluginCreator);
REGISTER_TENSORRT_PLUGIN(GatedDeltaBlockPluginCreator);
REGISTER_TENSORRT_PLUGIN(FusedGatedDeltaBlockPluginCreator);

}  // namespace litert::nvidia
