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

#include "litert/vendors/nvidia/compiler/qkv_norm_rope_plugin.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <new>

#include "cuda_runtime_api.h"
#include "driver_types.h"
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/qkv_norm_rope.h"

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

constexpr char kPluginName[] = "LiteRtNvidiaQkvNormRope";
constexpr char kPluginVersion[] = "1";
constexpr char kPluginNamespace[] = "";
constexpr char kHeadsField[] = "heads";
constexpr char kKvHeadsField[] = "kv_heads";
constexpr char kDepthField[] = "depth";
constexpr char kRotaryField[] = "rotary";
constexpr char kHasVNormField[] = "has_v_norm";
constexpr char kEpsilonField[] = "epsilon";
constexpr char kMinTimescaleField[] = "min_timescale";
constexpr char kMaxTimescaleField[] = "max_timescale";
constexpr char kKvFp16Field[] = "kv_fp16";
// Only in a plugin that writes the caches (a nonzero mode).
constexpr char kKvWriteField[] = "kv_write";
// Only in a plugin whose keys and values share their projection rows.
constexpr char kSharedKvField[] = "shared_kv";
constexpr int kFields = 11;
// qkv, positions, q_scale, k_scale; a plugin that writes the caches also takes
// the key cache, the value cache, the update's parameters and its two start
// index vectors.
constexpr int kBaseInputs = 4;
constexpr int kKvWriteInputs = 9;
constexpr int kOutputs = 3;

// The token count of a qkv input [..., tokens, width], or 0.
int64_t Tokens(const nvinfer1::Dims& dims, int32_t width) {
  if (dims.nbDims < 2 || dims.d[dims.nbDims - 1] != width) return 0;
  int64_t tokens = 1;
  for (int i = 0; i + 1 < dims.nbDims; ++i) {
    if (dims.d[i] <= 0 ||
        tokens > std::numeric_limits<int32_t>::max() / dims.d[i]) {
      return 0;
    }
    tokens *= dims.d[i];
  }
  return tokens;
}

int64_t ElementCount(const nvinfer1::Dims& dims) {
  if (dims.nbDims < 0) return -1;
  int64_t count = 1;
  for (int i = 0; i < dims.nbDims; ++i) {
    if (dims.d[i] <= 0) return -1;
    count *= dims.d[i];
  }
  return count;
}

bool SameDims(const nvinfer1::Dims& a, const nvinfer1::Dims& b) {
  if (a.nbDims != b.nbDims) return false;
  for (int i = 0; i < a.nbDims; ++i) {
    if (a.d[i] != b.d[i]) return false;
  }
  return true;
}

bool Overlaps(const void* a, size_t a_bytes, const void* b, size_t b_bytes) {
  const auto a_begin = reinterpret_cast<uintptr_t>(a);
  const auto b_begin = reinterpret_cast<uintptr_t>(b);
  return a_begin < b_begin + b_bytes && b_begin < a_begin + a_bytes;
}

class QkvNormRopePlugin final : public nvinfer1::IPluginV3,
                                public nvinfer1::IPluginV3OneCore,
                                public nvinfer1::IPluginV3OneBuild,
                                public nvinfer1::IPluginV3OneRuntime {
 public:
  QkvNormRopePlugin(int32_t heads, int32_t kv_heads, int32_t depth,
                    int32_t rotary, int32_t has_v_norm, float epsilon,
                    float min_timescale, float max_timescale, int32_t kv_fp16,
                    int32_t kv_write, int32_t shared_kv) noexcept
      : heads_(heads),
        kv_heads_(kv_heads),
        depth_(depth),
        rotary_(rotary),
        has_v_norm_(has_v_norm),
        epsilon_(epsilon),
        min_timescale_(min_timescale),
        max_timescale_(max_timescale),
        kv_fp16_(kv_fp16),
        kv_write_(kv_write),
        shared_kv_(shared_kv) {
    int32_t n = 0;
    fields_[n++] = {kHeadsField, &heads_, nvinfer1::PluginFieldType::kINT32, 1};
    fields_[n++] = {kKvHeadsField, &kv_heads_,
                    nvinfer1::PluginFieldType::kINT32, 1};
    fields_[n++] = {kDepthField, &depth_, nvinfer1::PluginFieldType::kINT32, 1};
    fields_[n++] = {kRotaryField, &rotary_, nvinfer1::PluginFieldType::kINT32,
                    1};
    fields_[n++] = {kHasVNormField, &has_v_norm_,
                    nvinfer1::PluginFieldType::kINT32, 1};
    fields_[n++] = {kEpsilonField, &epsilon_,
                    nvinfer1::PluginFieldType::kFLOAT32, 1};
    fields_[n++] = {kMinTimescaleField, &min_timescale_,
                    nvinfer1::PluginFieldType::kFLOAT32, 1};
    fields_[n++] = {kMaxTimescaleField, &max_timescale_,
                    nvinfer1::PluginFieldType::kFLOAT32, 1};
    fields_[n++] = {kKvFp16Field, &kv_fp16_, nvinfer1::PluginFieldType::kINT32,
                    1};
    // Serialized only by a plugin that writes the caches: every other plugin
    // serializes as it did before the mode existed.
    if (kv_write_ != kQkvKvWriteNone) {
      fields_[n++] = {kKvWriteField, &kv_write_,
                      nvinfer1::PluginFieldType::kINT32, 1};
    }
    // Serialized only by a plugin with shared KV: every other plugin serializes
    // as it did before the mode existed.
    if (shared_kv_ != 0) {
      fields_[n++] = {kSharedKvField, &shared_kv_,
                      nvinfer1::PluginFieldType::kINT32, 1};
    }
    field_collection_ = {n, fields_.data()};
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
    return new (std::nothrow) QkvNormRopePlugin(
        heads_, kv_heads_, depth_, rotary_, has_v_norm_, epsilon_,
        min_timescale_, max_timescale_, kv_fp16_, kv_write_, shared_kv_);
  }

  const char* getPluginName() const noexcept override { return kPluginName; }
  const char* getPluginVersion() const noexcept override {
    return kPluginVersion;
  }
  const char* getPluginNamespace() const noexcept override {
    return kPluginNamespace;
  }
  int32_t getNbOutputs() const noexcept override { return kOutputs; }

  int32_t getOutputDataTypes(nvinfer1::DataType* output_types,
                             int32_t num_outputs,
                             const nvinfer1::DataType* input_types,
                             int32_t num_inputs) const noexcept override {
    if (output_types == nullptr || input_types == nullptr ||
        num_inputs != NumInputs() || num_outputs != kOutputs) {
      return 1;
    }
    for (int i = 0; i < num_inputs; ++i) {
      if (input_types[i] != InputType(i)) return 1;
    }
    for (int o = 0; o < kOutputs; ++o) {
      output_types[o] = OutputType(o);
    }
    return 0;
  }

  bool supportsFormatCombination(
      int32_t position, const nvinfer1::DynamicPluginTensorDesc* in_out,
      int32_t num_inputs, int32_t num_outputs) noexcept override {
    if (in_out == nullptr || num_inputs != NumInputs() ||
        num_outputs != kOutputs || position < 0 ||
        position >= num_inputs + kOutputs) {
      return false;
    }
    const nvinfer1::DataType type = position < num_inputs
                                        ? InputType(position)
                                        : OutputType(position - num_inputs);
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
        num_shape_inputs != 0 || num_outputs != kOutputs ||
        inputs[0].nbDims < 2) {
      return 1;
    }
    // tokens = every leading dim of the qkv input.
    const nvinfer1::IDimensionExpr* tokens = expr_builder.constant(1);
    for (int i = 0; i + 1 < inputs[0].nbDims; ++i) {
      tokens = expr_builder.operation(nvinfer1::DimensionOperation::kPROD,
                                      *tokens, *inputs[0].d[i]);
    }
    for (int o = 0; o < kOutputs; ++o) {
      outputs[o].nbDims = 4;
      outputs[o].d[0] = expr_builder.constant(1);
      outputs[o].d[1] = expr_builder.constant(o == 0 ? heads_ : kv_heads_);
      outputs[o].d[2] = tokens;
      outputs[o].d[3] = expr_builder.constant(depth_);
    }
    if (kv_write_ != kQkvKvWriteNone) {
      // The caches leave as they came.
      if (inputs[4].nbDims != 4 || inputs[5].nbDims != 4) return 1;
      outputs[1] = inputs[4];
      outputs[2] = inputs[5];
    }
    return tokens != nullptr ? 0 : 1;
  }

  int32_t configurePlugin(const nvinfer1::DynamicPluginTensorDesc* inputs,
                          int32_t num_inputs,
                          const nvinfer1::DynamicPluginTensorDesc* outputs,
                          int32_t num_outputs) noexcept override {
    if (inputs == nullptr || outputs == nullptr || num_inputs != NumInputs() ||
        num_outputs != kOutputs) {
      return 1;
    }
    if (kv_write_ == kQkvKvWriteNone) return 0;
    return ValidKvWriteDims(inputs[0].desc.dims, inputs[4].desc.dims,
                            inputs[5].desc.dims, inputs[6].desc.dims,
                            inputs[7].desc.dims, inputs[8].desc.dims,
                            outputs[1].desc.dims, outputs[2].desc.dims)
               ? 0
               : 1;
  }

  int32_t onShapeChange(const nvinfer1::PluginTensorDesc* inputs,
                        int32_t num_inputs,
                        const nvinfer1::PluginTensorDesc* outputs,
                        int32_t num_outputs) noexcept override {
    if (inputs == nullptr || outputs == nullptr || num_inputs != NumInputs() ||
        num_outputs != kOutputs) {
      return 1;
    }
    if (kv_write_ == kQkvKvWriteNone) return 0;
    return ValidKvWriteDims(inputs[0].dims, inputs[4].dims, inputs[5].dims,
                            inputs[6].dims, inputs[7].dims, inputs[8].dims,
                            outputs[1].dims, outputs[2].dims)
               ? 0
               : 1;
  }

  size_t getWorkspaceSize(const nvinfer1::DynamicPluginTensorDesc*, int32_t,
                          const nvinfer1::DynamicPluginTensorDesc*,
                          int32_t) const noexcept override {
    return 0;
  }

  int32_t enqueue(const nvinfer1::PluginTensorDesc* input_desc,
                  const nvinfer1::PluginTensorDesc* output_desc,
                  const void* const* inputs, void* const* outputs,
                  void* workspace, cudaStream_t stream) noexcept override {
    static_cast<void>(workspace);
    if (input_desc == nullptr || inputs == nullptr || outputs == nullptr) {
      return 1;
    }
    const int64_t tokens = Tokens(input_desc[0].dims, Width());
    if (tokens < 1) return 1;
    if (SkipPluginFamily("qkv_norm_rope")) return 0;
    const LiteRtNvidiaQkvNormRopeParams params = {static_cast<int32_t>(tokens),
                                                  heads_,
                                                  kv_heads_,
                                                  depth_,
                                                  rotary_,
                                                  has_v_norm_,
                                                  epsilon_,
                                                  min_timescale_,
                                                  max_timescale_,
                                                  kv_fp16_,
                                                  shared_kv_};
    cudaError_t status = cudaSuccess;
    if (kv_write_ == kQkvKvWriteNone) {
      status = LiteRtNvidiaLaunchQkvNormRope(
          &params, inputs[0], static_cast<const int32_t*>(inputs[1]),
          static_cast<const float*>(inputs[2]),
          static_cast<const float*>(inputs[3]), outputs[0], outputs[1],
          outputs[2], stream);
    } else {
      if (output_desc == nullptr ||
          !ValidKvWriteDims(input_desc[0].dims, input_desc[4].dims,
                            input_desc[5].dims, input_desc[6].dims,
                            input_desc[7].dims, input_desc[8].dims,
                            output_desc[1].dims, output_desc[2].dims)) {
        return 1;
      }
      status = EnqueueKvWrite(params, input_desc[4].dims.d[2], inputs, outputs,
                              stream);
    }
    if (status != cudaSuccess) {
      std::fprintf(
          stderr, "[LiteRtNvidiaQkvNormRope] CUDA launch failed: %s (%d): %s\n",
          cudaGetErrorName(status), static_cast<int>(status),
          cudaGetErrorString(status));
      return 1;
    }
    return 0;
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
  static nvinfer1::DataType InputType(int position) noexcept {
    switch (position) {
      case 0:
        return nvinfer1::DataType::kBF16;
      case 1:
        return nvinfer1::DataType::kINT32;
      case 2:
      case 3:
        return nvinfer1::DataType::kFLOAT;
      case 4:
      case 5:
        // The caches of a plugin that writes them.
        return nvinfer1::DataType::kHALF;
      default:
        // The update's parameters and start indices.
        return nvinfer1::DataType::kINT32;
    }
  }
  // q in BF16; k and v (or, of a plugin that writes them, the caches) in FP16
  // with kv_fp16, which such a plugin always has.
  nvinfer1::DataType OutputType(int output) const noexcept {
    return output != 0 && kv_fp16_ != 0 ? nvinfer1::DataType::kHALF
                                        : nvinfer1::DataType::kBF16;
  }
  int32_t NumInputs() const noexcept {
    return kv_write_ != kQkvKvWriteNone ? kKvWriteInputs : kBaseInputs;
  }
  int32_t Width() const noexcept {
    return (heads_ + (shared_kv_ != 0 ? 1 : 2) * kv_heads_) * depth_;
  }

  // The shapes of a plugin that writes the caches: both caches
  // [1, kv_heads, rows, depth] with a row for every token, each leaving in
  // the shape it came in; 7 parameters and 4 start indices per cache.
  bool ValidKvWriteDims(
      const nvinfer1::Dims& qkv, const nvinfer1::Dims& cache_k,
      const nvinfer1::Dims& cache_v, const nvinfer1::Dims& update_params,
      const nvinfer1::Dims& start_k, const nvinfer1::Dims& start_v,
      const nvinfer1::Dims& out_k, const nvinfer1::Dims& out_v) const noexcept {
    const int64_t tokens = Tokens(qkv, Width());
    if (tokens < 1) return false;
    for (const nvinfer1::Dims* cache : {&cache_k, &cache_v}) {
      if (cache->nbDims != 4 || cache->d[0] != 1 || cache->d[1] != kv_heads_ ||
          cache->d[2] < tokens ||
          cache->d[2] > std::numeric_limits<int32_t>::max() ||
          cache->d[3] != depth_) {
        return false;
      }
    }
    return cache_k.d[2] == cache_v.d[2] && SameDims(out_k, cache_k) &&
           SameDims(out_v, cache_v) && ElementCount(update_params) == 7 &&
           ElementCount(start_k) == 4 && ElementCount(start_v) == 4;
  }

  // The launch that writes the keys and values into the caches, which are
  // outputs 1 and 2. A cache is written where it is when the runtime gave its
  // output the buffer of its input (inputs 4 and 5), as it does for a state a
  // plugin updates in place. An output with a buffer of its own first gets
  // the whole cache, which is correct and slow: reported once per process.
  cudaError_t EnqueueKvWrite(const LiteRtNvidiaQkvNormRopeParams& params,
                             int64_t cache_rows, const void* const* inputs,
                             void* const* outputs,
                             cudaStream_t stream) const noexcept {
    for (int i = 0; i < kKvWriteInputs; ++i) {
      if (inputs[i] == nullptr) return cudaErrorInvalidValue;
    }
    for (int o = 0; o < kOutputs; ++o) {
      if (outputs[o] == nullptr) return cudaErrorInvalidValue;
    }
    const size_t cache_bytes = static_cast<size_t>(kv_heads_) *
                               static_cast<size_t>(cache_rows) *
                               static_cast<size_t>(depth_) * sizeof(uint16_t);
    const size_t tokens = static_cast<size_t>(params.tokens);
    // What the launch reads besides the caches, and q, which it writes: no
    // cache may share memory with any of it, nor with the other cache.
    const struct {
      const void* data;
      size_t bytes;
    } others[] = {
        {inputs[0], tokens * static_cast<size_t>(Width()) * sizeof(uint16_t)},
        {inputs[1], tokens * sizeof(int32_t)},
        {inputs[2], static_cast<size_t>(depth_) * sizeof(float)},
        {inputs[3], static_cast<size_t>(depth_) * sizeof(float)},
        {inputs[6], 7 * sizeof(int32_t)},
        {inputs[7], 4 * sizeof(int32_t)},
        {inputs[8], 4 * sizeof(int32_t)},
        {outputs[0], static_cast<size_t>(heads_) * tokens *
                         static_cast<size_t>(depth_) * sizeof(uint16_t)},
    };
    for (int c = 0; c < 2; ++c) {
      const void* cache = outputs[1 + c];
      for (const auto& other : others) {
        if (Overlaps(cache, cache_bytes, other.data, other.bytes)) {
          return cudaErrorInvalidValue;
        }
      }
      // The other cache, before and after its write.
      if (Overlaps(cache, cache_bytes, outputs[2 - c], cache_bytes) ||
          Overlaps(cache, cache_bytes, inputs[5 - c], cache_bytes)) {
        return cudaErrorInvalidValue;
      }
    }
    for (int c = 0; c < 2; ++c) {
      void* output = outputs[1 + c];
      const void* input = inputs[4 + c];
      if (output == input) continue;
      // Not the same buffer: then they must be two.
      if (Overlaps(output, cache_bytes, input, cache_bytes)) {
        return cudaErrorInvalidValue;
      }
      const cudaError_t status = cudaMemcpyAsync(
          output, input, cache_bytes, cudaMemcpyDeviceToDevice, stream);
      if (status != cudaSuccess) return status;
      static std::atomic<bool> reported{false};
      if (!reported.exchange(true)) {
        std::fprintf(stderr,
                     "[LiteRtNvidiaQkvNormRope] KV write is not in place: a "
                     "cache output has a buffer of its own, so the whole "
                     "cache (%zu bytes) is copied into it at every step\n",
                     cache_bytes);
      }
    }
    const bool ring = kv_write_ == kQkvKvWriteRing;
    const LiteRtNvidiaQkvKvWrite write = {
        outputs[1],
        outputs[2],
        static_cast<int32_t>(cache_rows),
        ring ? 1 : 0,
        static_cast<const int32_t*>(inputs[6]),
        static_cast<const int32_t*>(inputs[7]),
        static_cast<const int32_t*>(inputs[8])};
    return LiteRtNvidiaLaunchQkvNormRopeKvWrite(
        &params, &write, inputs[0], static_cast<const int32_t*>(inputs[1]),
        static_cast<const float*>(inputs[2]),
        static_cast<const float*>(inputs[3]), outputs[0], stream);
  }

  int32_t heads_;
  int32_t kv_heads_;
  int32_t depth_;
  int32_t rotary_;
  int32_t has_v_norm_;
  float epsilon_;
  float min_timescale_;
  float max_timescale_;
  int32_t kv_fp16_;
  // kQkvKvWriteNone, kQkvKvWriteLinear or kQkvKvWriteRing.
  int32_t kv_write_;
  int32_t shared_kv_;
  std::array<nvinfer1::PluginField, kFields> fields_;
  nvinfer1::PluginFieldCollection field_collection_;
};

class QkvNormRopePluginCreator final : public nvinfer1::IPluginCreatorV3One {
 public:
  QkvNormRopePluginCreator() noexcept
      : fields_{
            {{kHeadsField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
             {kKvHeadsField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
             {kDepthField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
             {kRotaryField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
             {kHasVNormField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
             {kEpsilonField, nullptr, nvinfer1::PluginFieldType::kFLOAT32, 1},
             {kMinTimescaleField, nullptr, nvinfer1::PluginFieldType::kFLOAT32,
              1},
             {kMaxTimescaleField, nullptr, nvinfer1::PluginFieldType::kFLOAT32,
              1},
             {kKvFp16Field, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
             {kKvWriteField, nullptr, nvinfer1::PluginFieldType::kINT32, 1},
             {kSharedKvField, nullptr, nvinfer1::PluginFieldType::kINT32, 1}}},
        field_collection_{static_cast<int32_t>(fields_.size()),
                          fields_.data()} {}

  nvinfer1::IPluginV3* createPlugin(
      const char* name, const nvinfer1::PluginFieldCollection* fields,
      nvinfer1::TensorRTPhase phase) noexcept override {
    static_cast<void>(name);
    static_cast<void>(phase);
    if (fields == nullptr || fields->fields == nullptr) return nullptr;
    // kv_write and shared_kv are absent from plugins that do not use them.
    int32_t ints[8] = {0, 0, 0, 0, 0, 0, kQkvKvWriteNone, 0};
    float floats[3] = {0.0f, 0.0f, 0.0f};
    const char* int_names[8] = {kHeadsField,    kKvHeadsField, kDepthField,
                                kRotaryField,   kHasVNormField, kKvFp16Field,
                                kKvWriteField,  kSharedKvField};
    const char* float_names[3] = {kEpsilonField, kMinTimescaleField,
                                  kMaxTimescaleField};
    for (int32_t i = 0; i < fields->nbFields; ++i) {
      const auto& field = fields->fields[i];
      if (field.name == nullptr || field.data == nullptr || field.length != 1) {
        continue;
      }
      if (field.type == nvinfer1::PluginFieldType::kINT32) {
        for (int j = 0; j < 8; ++j) {
          if (std::strcmp(field.name, int_names[j]) == 0) {
            std::memcpy(&ints[j], field.data, sizeof(ints[j]));
          }
        }
      } else if (field.type == nvinfer1::PluginFieldType::kFLOAT32) {
        for (int j = 0; j < 3; ++j) {
          if (std::strcmp(field.name, float_names[j]) == 0) {
            std::memcpy(&floats[j], field.data, sizeof(floats[j]));
          }
        }
      }
    }
    if ((ints[5] != 0 && ints[5] != 1) || (ints[7] != 0 && ints[7] != 1)) {
      return nullptr;
    }
    return CreateQkvNormRopePlugin(
        ints[0], ints[1], ints[2], ints[3], ints[4] != 0, floats[0], floats[1],
        floats[2], ints[5] != 0, ints[6], ints[7] != 0);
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

nvinfer1::IPluginV3* CreateQkvNormRopePlugin(int32_t heads, int32_t kv_heads,
                                             int32_t depth, int32_t rotary,
                                             bool has_v_norm, float epsilon,
                                             float min_timescale,
                                             float max_timescale, bool kv_fp16,
                                             int32_t kv_write,
                                             bool shared_kv) noexcept {
  // The caches are FP16: a plugin that writes them has FP16 keys and values.
  if (kv_write != kQkvKvWriteNone && kv_write != kQkvKvWriteLinear &&
      kv_write != kQkvKvWriteRing) {
    return nullptr;
  }
  if (kv_write != kQkvKvWriteNone && !kv_fp16) return nullptr;
  const LiteRtNvidiaQkvNormRopeParams params = {1,
                                                heads,
                                                kv_heads,
                                                depth,
                                                rotary,
                                                has_v_norm ? 1 : 0,
                                                epsilon,
                                                min_timescale,
                                                max_timescale,
                                                kv_fp16 ? 1 : 0,
                                                shared_kv ? 1 : 0};
  if (!LiteRtNvidiaQkvNormRopeSupports(&params)) return nullptr;
  return new (std::nothrow) QkvNormRopePlugin(
      heads, kv_heads, depth, rotary, has_v_norm ? 1 : 0, epsilon,
      min_timescale, max_timescale, kv_fp16 ? 1 : 0, kv_write,
      shared_kv ? 1 : 0);
}

void EnsureQkvNormRopePluginRegistered() noexcept {}

REGISTER_TENSORRT_PLUGIN(QkvNormRopePluginCreator);

}  // namespace litert::nvidia
