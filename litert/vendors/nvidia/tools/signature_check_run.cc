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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>  // NOLINT
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <system_error>  // NOLINT
#include <utility>
#include <vector>

#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/strings/ascii.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_split.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/cc/litert_common.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_element_type.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_environment_options.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_opaque_options.h"
#include "litert/cc/litert_options.h"
#include "litert/cc/litert_ranked_tensor_type.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "litert/cc/options/litert_cpu_options.h"
#include "litert/cc/options/litert_magic_number_options.h"
#include "litert/cc/options/litert_runtime_options.h"
#include "litert/experimental/custom_ops/gated_delta_net/gated_delta_update_litert_custom_op.h"
#include "litert/vendors/nvidia/cache_layout.h"
#include "litert/vendors/nvidia/tools/signature_check.h"
#include "litert/vendors/nvidia/tools/signature_check_index.h"
#include "litert/vendors/nvidia/tools/signature_check_model.h"
#include "litert/vendors/nvidia/windows_compat.h"
#include "tflite/delegates/xnnpack/xnnpack_delegate.h"

namespace litert::nvidia::signature_check {
namespace {

const char* TypeName(ElementType type) {
  switch (type) {
    case ElementType::Float32:
      return "float32";
    case ElementType::Float16:
      return "float16";
    case ElementType::Int32:
      return "int32";
    case ElementType::Int64:
      return "int64";
    case ElementType::Int16:
      return "int16";
    case ElementType::Int8:
      return "int8";
    case ElementType::UInt8:
      return "uint8";
    case ElementType::Bool:
      return "bool";
    default:
      return "other";
  }
}

// ---------------------------------------------------------------------------
// Inputs
// ---------------------------------------------------------------------------

uint32_t Mix(uint32_t a, uint32_t b) {
  uint32_t h = (a ^ 0x9E3779B9u) * 0x85EBCA6Bu + b;
  h ^= h >> 16;
  h *= 0x7FEB352Du;
  h ^= h >> 15;
  h *= 0x846CA68Bu;
  return h ^ (h >> 16);
}

// About a standard normal value of (seed, stream, token, column): eight
// uniform 16-bit draws, centered and scaled. Integer arithmetic and one
// division: the same bits on every platform.
float Draw(uint32_t seed, uint32_t stream, uint32_t token, uint32_t column) {
  const uint32_t key = Mix(Mix(Mix(seed, stream), token), column);
  int32_t sum = 0;
  for (uint32_t i = 0; i < 4; ++i) {
    const uint32_t bits = Mix(key, i);
    sum +=
        static_cast<int32_t>(bits & 0xffff) + static_cast<int32_t>(bits >> 16);
  }
  return static_cast<float>(sum - 262140) / 53510.0f;
}

// ---------------------------------------------------------------------------
// Running
// ---------------------------------------------------------------------------

// Where `buffer` holds each element of its tensor (ElementPlaces): empty for
// a buffer in its tensor's order, which is every buffer but one whose layout
// has strides. The files of a run and what a run writes into a buffer are in
// the tensor's order, whatever the buffer's.
Expected<std::vector<size_t>> Places(TensorBuffer& buffer) {
  LITERT_ASSIGN_OR_RETURN(const auto type, buffer.TensorType());
  const auto layout = type.Layout();
  if (!layout.HasStrides()) {
    return std::vector<size_t>();
  }
  const auto dims = layout.Dimensions();
  const auto strides = layout.Strides();
  return ElementPlaces(std::vector<int32_t>(dims.begin(), dims.end()),
                       std::vector<uint32_t>(strides.begin(), strides.end()));
}

// The bytes of an element of a buffer of `size` bytes with a place for each
// of `places`.
Expected<size_t> ElementSize(size_t size, const std::vector<size_t>& places) {
  if (size % places.size() != 0) {
    return Invalid(absl::StrCat("a buffer of ", size, " bytes does not hold ",
                                places.size(), " elements"));
  }
  return size / places.size();
}

// Logical packed size and storage format of `buffer`. A FLOAT32 tensor whose
// buffer holds half its packed bytes is a cache that its engine stores in IEEE
// binary16.
struct BufferStorage {
  size_t packed = 0;
  bool half_stored = false;
};

Expected<BufferStorage> StorageOf(TensorBuffer& buffer) {
  LITERT_ASSIGN_OR_RETURN(const auto type, buffer.TensorType());
  LITERT_ASSIGN_OR_RETURN(const size_t packed, buffer.PackedSize());
  LITERT_ASSIGN_OR_RETURN(const size_t held, buffer.Size());
  if (held >= packed) {
    return BufferStorage{packed, /*half_stored=*/false};
  }
  if (type.ElementType() == ElementType::Float32 &&
      packed % sizeof(float) == 0 && held == packed / 2) {
    return BufferStorage{packed, /*half_stored=*/true};
  }
  return Invalid(absl::StrCat("the buffer holds ", held, " bytes of a ",
                              TypeName(type.ElementType()), " tensor of ",
                              packed, " bytes"));
}

}  // namespace

uint16_t FloatToHalfBits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
  const uint32_t exp = (bits >> 23) & 0xFFu;
  const uint32_t frac = bits & 0x7FFFFFu;
  if (exp == 0xFFu) {
    if (frac == 0u) {
      return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | 0x7E00u |
                                 static_cast<uint16_t>(frac >> 13));
  }
  if (exp == 0u) {
    return sign;
  }
  const int32_t h_exp = static_cast<int32_t>(exp) - 112;
  if (h_exp <= 0) {
    if (h_exp < -10) {
      return sign;
    }
    const uint32_t mantissa = frac | 0x800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - h_exp);
    uint32_t half = mantissa >> shift;
    const uint32_t rest = mantissa & ((1u << shift) - 1u);
    const uint32_t halfway = 1u << (shift - 1u);
    if (rest > halfway || (rest == halfway && (half & 1u) != 0u)) {
      ++half;
    }
    return static_cast<uint16_t>(sign | half);
  }
  if (h_exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  uint32_t half = (static_cast<uint32_t>(h_exp) << 10) | (frac >> 13);
  const uint32_t rest = frac & 0x1FFFu;
  if (rest > 0x1000u || (rest == 0x1000u && (half & 1u) != 0u)) {
    ++half;
  }
  return static_cast<uint16_t>(sign | half);
}

float HalfBitsToFloat(uint16_t half) {
  const uint32_t sign = static_cast<uint32_t>(half & 0x8000u) << 16;
  const uint32_t exp = (half >> 10) & 0x1Fu;
  const uint32_t frac = half & 0x3FFu;
  uint32_t bits = 0;
  if (exp == 0u) {
    if (frac == 0u) {
      bits = sign;
    } else {
      uint32_t m = frac;
      uint32_t e = 113u;
      while ((m & 0x400u) == 0u) {
        m <<= 1;
        --e;
      }
      bits = sign | (e << 23) | ((m & 0x3FFu) << 13);
    }
  } else if (exp == 31u) {
    bits = frac == 0u ? (sign | 0x7F800000u)
                      : (sign | 0x7FC00000u | (frac << 13));
  } else {
    bits = sign | ((exp + 112u) << 23) | (frac << 13);
  }
  float value = 0.0f;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

Expected<std::string> UnpackHalfToFloat32(const void* src, size_t src_bytes,
                                          const std::vector<size_t>& places) {
  if (src_bytes % sizeof(uint16_t) != 0) {
    return Invalid(absl::StrCat("half buffer of ", src_bytes,
                                " bytes is not a whole number of halves"));
  }
  const size_t count = src_bytes / sizeof(uint16_t);
  if (!places.empty() && places.size() != count) {
    return Invalid(absl::StrCat("half buffer of ", count,
                                " elements does not match ", places.size(),
                                " places"));
  }
  if (count > 0 && src == nullptr) {
    return Invalid("half buffer source is null");
  }
  std::string out(count * sizeof(float), '\0');
  const char* in = static_cast<const char*>(src);
  for (size_t i = 0; i < count; ++i) {
    const size_t place = places.empty() ? i : places[i];
    if (place >= count) {
      return Invalid("place index is past the end of the half buffer");
    }
    uint16_t half = 0;
    std::memcpy(&half, in + place * sizeof(uint16_t), sizeof(half));
    const float value = HalfBitsToFloat(half);
    std::memcpy(&out[i * sizeof(float)], &value, sizeof(value));
  }
  return out;
}

Expected<void> PackFloat32ToHalf(const void* src, size_t src_bytes,
                                 const std::vector<size_t>& places, void* dst,
                                 size_t dst_bytes) {
  if (src_bytes % sizeof(float) != 0) {
    return Invalid(absl::StrCat("float32 input of ", src_bytes,
                                " bytes is not a whole number of floats"));
  }
  const size_t count = src_bytes / sizeof(float);
  if (dst_bytes != count * sizeof(uint16_t)) {
    return Invalid(absl::StrCat("half buffer holds ", dst_bytes, " bytes, not ",
                                count * sizeof(uint16_t)));
  }
  if (!places.empty() && places.size() != count) {
    return Invalid(absl::StrCat("float32 input of ", count,
                                " elements does not match ", places.size(),
                                " places"));
  }
  if (count > 0 && (src == nullptr || dst == nullptr)) {
    return Invalid("half pack buffer pointer is null");
  }
  const char* in = static_cast<const char*>(src);
  char* out = static_cast<char*>(dst);
  for (size_t i = 0; i < count; ++i) {
    const size_t place = places.empty() ? i : places[i];
    if (place >= count) {
      return Invalid("place index is past the end of the half buffer");
    }
    float value = 0.0f;
    std::memcpy(&value, in + i * sizeof(float), sizeof(value));
    const uint16_t half = FloatToHalfBits(value);
    std::memcpy(out + place * sizeof(uint16_t), &half, sizeof(half));
  }
  return {};
}

Expected<std::vector<size_t>> ElementPlaces(
    const std::vector<int32_t>& dims, const std::vector<uint32_t>& strides) {
  if (dims.size() != strides.size()) {
    return Invalid("A layout has a stride per dimension");
  }
  size_t count = 1;
  for (const int32_t dim : dims) {
    if (dim <= 0) return Invalid("A layout with strides has a static shape");
    count *= static_cast<size_t>(dim);
  }
  std::vector<size_t> places(count);
  std::vector<bool> taken(count, false);
  std::vector<int32_t> at(dims.size(), 0);
  bool in_order = true;
  for (size_t element = 0; element < count; ++element) {
    size_t place = 0;
    for (size_t d = 0; d < dims.size(); ++d) {
      place += static_cast<size_t>(at[d]) * strides[d];
    }
    if (place >= count || taken[place]) {
      return Invalid("The strides of a layout are not of its shape");
    }
    taken[place] = true;
    places[element] = place;
    in_order = in_order && place == element;
    for (size_t d = dims.size(); d-- > 0;) {
      if (++at[d] < dims[d]) break;
      at[d] = 0;
    }
  }
  if (in_order) places.clear();
  return places;
}

Expected<std::string> ReadBuffer(TensorBuffer& buffer) {
  LITERT_ASSIGN_OR_RETURN(const BufferStorage storage, StorageOf(buffer));
  LITERT_ASSIGN_OR_RETURN(const auto places, Places(buffer));
  LITERT_ASSIGN_OR_RETURN(auto lock,
                          TensorBufferScopedLock::Create<const uint8_t>(
                              buffer, TensorBuffer::LockMode::kRead));
  if (storage.half_stored) {
    return UnpackHalfToFloat32(lock.second, storage.packed / 2, places);
  }
  const char* held = reinterpret_cast<const char*>(lock.second);
  if (places.empty()) {
    return std::string(held, storage.packed);
  }
  LITERT_ASSIGN_OR_RETURN(const size_t element,
                          ElementSize(storage.packed, places));
  std::string bytes(storage.packed, '\0');
  for (size_t i = 0; i < places.size(); ++i) {
    std::memcpy(&bytes[i * element], held + places[i] * element, element);
  }
  return bytes;
}

Expected<void> WriteBuffer(TensorBuffer& buffer, const void* data,
                           size_t size) {
  LITERT_ASSIGN_OR_RETURN(const BufferStorage storage, StorageOf(buffer));
  if (storage.packed != size) {
    return Invalid(absl::StrCat("the buffer holds ", storage.packed,
                                " bytes, not ", size));
  }
  LITERT_ASSIGN_OR_RETURN(const auto places, Places(buffer));
  LITERT_ASSIGN_OR_RETURN(auto lock,
                          TensorBufferScopedLock::Create<uint8_t>(
                              buffer, TensorBuffer::LockMode::kWrite));
  if (storage.half_stored) {
    return PackFloat32ToHalf(data, size, places, lock.second,
                             storage.packed / 2);
  }
  if (places.empty()) {
    std::memcpy(lock.second, data, size);
    return {};
  }
  LITERT_ASSIGN_OR_RETURN(const size_t element, ElementSize(size, places));
  for (size_t i = 0; i < places.size(); ++i) {
    std::memcpy(lock.second + places[i] * element,
                static_cast<const char*>(data) + i * element, element);
  }
  return {};
}

namespace {

// Self-owning opaque option payload (a C struct of `num_inputs` and
// `input_names`): `input_names` points into `names`, which stay alive until
// LiteRT invokes the option destructor.
template <typename Payload>
struct OwnedCacheInputNames : Payload {
  explicit OwnedCacheInputNames(std::vector<std::string> cache_input_names)
      : names(std::move(cache_input_names)) {
    std::sort(names.begin(), names.end());
    names.erase(std::unique(names.begin(), names.end()), names.end());
    name_pointers.reserve(names.size());
    for (const auto& name : names) {
      name_pointers.push_back(name.c_str());
    }
    this->num_inputs = static_cast<uint32_t>(name_pointers.size());
    this->input_names = name_pointers.empty() ? nullptr : name_pointers.data();
  }

  std::vector<std::string> names;
  std::vector<const char*> name_pointers;
};

template <typename Payload>
Expected<OpaqueOptions> CreateCacheInputNameOptions(
    const char* identifier, uint64_t (*hash)(const void*),
    std::vector<std::string> names) {
  for (const std::string& name : names) {
    if (name.empty()) {
      return Invalid("Shared cache input name must not be empty");
    }
  }
  auto payload =
      std::make_unique<OwnedCacheInputNames<Payload>>(std::move(names));
  LITERT_ASSIGN_OR_RETURN(
      auto opaque_options,
      OpaqueOptions::Create(
          identifier, static_cast<Payload*>(payload.get()), [](void* data) {
            delete static_cast<OwnedCacheInputNames<Payload>*>(
                static_cast<Payload*>(data));
          }));
  payload.release();
  LITERT_RETURN_IF_ERROR(opaque_options.SetHash(hash));
  return opaque_options;
}

// Gives the variable `name` of the environment the value `value` unless it
// has one that is not empty, and returns the value it then has.
std::string SetUnlessSet(const char* name, const std::string& value) {
  const char* have = std::getenv(name);
  if (have != nullptr && have[0] != '\0') {
    return have;
  }
  setenv(name, value.c_str(), /*overwrite=*/1);
  return value;
}

// Whether `name` matches `pattern`, in which `*` is any run of characters.
bool Matches(absl::string_view pattern, absl::string_view name) {
  // The last `*` passed, and how much of the name it has taken so far.
  size_t p = 0, n = 0, star = absl::string_view::npos, taken = 0;
  while (n < name.size()) {
    if (p < pattern.size() && pattern[p] == '*') {
      star = p++;
      taken = n;
    } else if (p < pattern.size() && pattern[p] == name[n]) {
      ++p;
      ++n;
    } else if (star != absl::string_view::npos) {
      p = star + 1;
      n = ++taken;
    } else {
      return false;
    }
  }
  while (p < pattern.size() && pattern[p] == '*') ++p;
  return p == pattern.size();
}

class Session {
 public:
  // The index is open from the start: what fails before the model loads is
  // a line of it too.
  explicit Session(const RunOptions& options)
      : options_(options), index_(options.out_dir + "/index.jsonl") {}

  // Maps the model's file; of a container with no section named, the first
  // model that has `signature`.
  Expected<void> Open(const std::string& signature) {
    if (!index_) {
      return Error(kLiteRtStatusErrorFileIO,
                   "Cannot write " + options_.out_dir + "/index.jsonl");
    }
    LITERT_ASSIGN_OR_RETURN(
        file_, ModelFile::Open(options_.model, options_.section, signature));
    return {};
  }

  // Compiles the model's `signatures`, the ones the run calls: LiteRT would
  // compile them all, the plugin an engine for each, and one that does not
  // compile would hide the others.
  Expected<void> Compile(const std::vector<std::string>& signatures) {
    std::vector<EnvironmentOptions::Option> env_options;
    if (options_.max_num_tokens > 0) {
      LITERT_ASSIGN_OR_RETURN(
          magic_number_replacements_,
          file_->PlanMagicNumbers(options_.max_num_tokens));
      if (!magic_number_replacements_.empty()) {
        LITERT_ASSIGN_OR_RETURN(magic_number_configs_,
                                options::CreateMagicNumberConfigs(
                                    magic_number_replacements_.size()));
        for (size_t i = 0; i < magic_number_replacements_.size(); ++i) {
          const auto& entry = magic_number_replacements_[i];
          auto& config = magic_number_configs_->configs[i];
          config.magic_number = entry.magic_number;
          config.target_number = entry.target_number;
          config.signature_prefix = entry.signature_prefix.empty()
                                        ? nullptr
                                        : entry.signature_prefix.c_str();
          ABSL_LOG(INFO) << "magic_number[" << i << "]: " << config.magic_number
                         << " -> " << config.target_number << " (prefix="
                         << (config.signature_prefix != nullptr
                                 ? config.signature_prefix
                                 : "*")
                         << ")";
        }
        env_options.push_back(
            {EnvironmentOptions::Tag::kMagicNumberConfigs,
             static_cast<void*>(magic_number_configs_.get())});
      }
    } else if (file_->HasMagicNumbers()) {
      ABSL_LOG(WARNING)
          << "Model has magic-number dimensions; pass --max_num_tokens=N to "
             "specialize cache and mask shapes";
    }
    if (options_.npu) {
      // The plugin maps the weights of some ops from the model's file, into
      // a store that it keeps with its engines: it needs the file and a
      // directory, and compiles no partition with such an op without both.
      // What the environment names stands; an empty value names nothing, as
      // the plugin reads it.
      const std::string cache = options_.out_dir + "/aot_cache";
      const std::string model_path =
          SetUnlessSet(kAotModelPathVariable, options_.model);
      const std::string cache_dir = SetUnlessSet(kAotCacheDirVariable, cache);
      if (cache_dir == cache) {
        std::error_code error;
        std::filesystem::create_directories(cache, error);
      }
      ABSL_LOG(INFO) << kAotModelPathVariable << "=" << model_path << " "
                     << kAotCacheDirVariable << "=" << cache_dir;
      env_options.push_back({EnvironmentOptions::Tag::kDispatchLibraryDir,
                             options_.runtime_libs.c_str()});
      env_options.push_back({EnvironmentOptions::Tag::kCompilerPluginLibraryDir,
                             options_.runtime_libs.c_str()});
    }
    LITERT_ASSIGN_OR_RETURN(
        auto env, Environment::Create(EnvironmentOptions(env_options)));
    env_.emplace(std::move(env));
    LITERT_ASSIGN_OR_RETURN(auto options, Options::Create());
    LITERT_RETURN_IF_ERROR(options.SetHardwareAccelerators(
        options_.npu ? HwAccelerators::kNpu | HwAccelerators::kCpu
                     : HwAcceleratorSet(HwAccelerators::kCpu)));
    if (!options_.npu) {
      // LiteRT-LM's CPU settings (as cpu_replay.cc): they decide which ops
      // XNNPACK takes, and so the arithmetic.
      LITERT_ASSIGN_OR_RETURN(auto& cpu, options.GetCpuOptions());
      LITERT_RETURN_IF_ERROR(cpu.SetNumThreads(options_.cpu_threads));
      LITERT_RETURN_IF_ERROR(cpu.SetXNNPackFlags(
          TfLiteXNNPackDelegateOptionsDefault().flags |
          TFLITE_XNNPACK_DELEGATE_FLAG_DYNAMIC_FULLY_CONNECTED |
          TFLITE_XNNPACK_DELEGATE_FLAG_ENABLE_LATEST_OPERATORS));
      LITERT_RETURN_IF_ERROR(cpu.SetEnableYNNPack(false));
      LITERT_ASSIGN_OR_RETURN(auto& runtime, options.GetRuntimeOptions());
      LITERT_RETURN_IF_ERROR(runtime.SetCompressQuantizationZeroPoints(true));
    }
    if (options_.npu && options_.shared_read_only_caches) {
      const ReadOnlyCacheNames caches =
          file_->ReadOnlyCacheTensorNames(signatures);
      if (!caches.shared.empty()) {
        LITERT_ASSIGN_OR_RETURN(auto shared_option,
                                CreateSharedCacheInputsOption(caches.shared));
        LITERT_RETURN_IF_ERROR(
            options.AddOpaqueOptions(std::move(shared_option)));
      }
      if (!caches.transposed_values.empty()) {
        LITERT_ASSIGN_OR_RETURN(
            auto value_option,
            CreateReadOnlyValueCacheOption(caches.transposed_values));
        LITERT_RETURN_IF_ERROR(
            options.AddOpaqueOptions(std::move(value_option)));
      }
      ABSL_LOG(INFO) << "shared_read_only_caches: " << caches.shared.size()
                     << " shared cache inputs, "
                     << caches.transposed_values.size()
                     << " transposed value caches";
    }
    {
      const std::vector<absl::string_view> selected(signatures.begin(),
                                                    signatures.end());
      LITERT_ASSIGN_OR_RETURN(auto& runtime, options.GetRuntimeOptions());
      LITERT_RETURN_IF_ERROR(runtime.SetSelectedSignatures(selected));
    }
    LITERT_RETURN_IF_ERROR(
        gated_delta_net::RegisterGatedDeltaNetCustomOps(options));
    LITERT_RETURN_IF_ERROR(file_->SetExternalWeights(options));
    LITERT_ASSIGN_OR_RETURN(
        auto model, CompiledModel::Create(*env_, file_->model(), options));
    model_.emplace(std::move(model));
    // A plugin that did not load takes no op, and LiteRT then runs the whole
    // model on the CPU without a word: that is not a run through the plugin.
    LITERT_ASSIGN_OR_RETURN(const auto metrics, model_->GetDelegationMetrics());
    bool plugin = false;
    int npu_delegated_ops = 0;
    for (const auto& accelerator : metrics.accelerators) {
      ABSL_LOG(INFO) << accelerator.accelerator_name << ": "
                     << accelerator.delegated_node_count << " of "
                     << metrics.total_node_count << " ops in "
                     << accelerator.partition_count << " partitions";
      if ((accelerator.hardware_type & kLiteRtHwAcceleratorNpu) != 0) {
        plugin = true;
        npu_delegated_ops += accelerator.delegated_node_count;
      }
    }
    LITERT_RETURN_IF_ERROR(CheckNpuDelegation(
        options_.npu, options_.expect_npu_ops, plugin, npu_delegated_ops,
        metrics.total_node_count));
    if (options_.npu && options_.expect_npu_ops == ExpectNpuOps::kNone) {
      ABSL_LOG(INFO) << "No ops delegated to the plugin "
                        "(--expect_npu_ops=none); running on CPU";
    }
    // The tokens are below the width of the logits: this model's `decode`,
    // or the run's that the `hidden` rows come from.
    vocab_ = options_.vocab;
    if (auto logits = model_->GetOutputTensorType("decode", "logits");
        vocab_ == 0 && logits) {
      const auto dims = logits->Layout().Dimensions();
      if (!dims.empty()) vocab_ = static_cast<int>(dims[dims.size() - 1]);
    }
    if (!options_.hidden_from.empty()) {
      LITERT_ASSIGN_OR_RETURN(const auto records,
                              ReadIndex(options_.hidden_from));
      std::map<int, HiddenRow> activations_hidden;
      for (const Record& record : records) {
        if (!record.error.empty() || record.kind != "output") continue;
        if (record.tensor == "logits" && vocab_ == 0) {
          vocab_ = record.shape.empty() ? 0 : record.shape.back();
        }
        if ((record.tensor != "mtp_hidden" && record.tensor != "activations") ||
            record.dtype != "float32" || record.shape.size() != 3 ||
            record.shape[1] != record.width) {
          continue;
        }
        auto& target =
            record.tensor == "mtp_hidden" ? hidden_ : activations_hidden;
        for (int row = 0; row < record.rows; ++row) {
          target.emplace(record.pos + row,
                         HiddenRow{record.file, row, record.width});
        }
      }
      if (hidden_.empty()) {
        hidden_ = std::move(activations_hidden);
      }
    }
    if (vocab_ == 0) vocab_ = 256;
    return {};
  }

  // The rows of a signature of the model's file, 0 if it is not there.
  int Rows(const std::string& signature) const {
    return file_->Rows(signature);
  }

  // The signature whose key starts with `prefix` and that has `rows` rows.
  Expected<std::string> SignatureOfRows(absl::string_view prefix, int rows) {
    for (const std::string& key : file_->Signatures()) {
      if (key.substr(0, prefix.size()) == prefix && file_->Rows(key) == rows) {
        return key;
      }
    }
    return Invalid(
        absl::StrCat("No signature ", prefix, "* of ", rows, " rows"));
  }

  // One call of `signature` over its rows from `position`, the first `valid`
  // of them real (0: all), the others padding as a host pads. `chained`: the
  // `hidden` row is the last real row of `projected` of the call before.
  // The call's failure is a line of the index.
  void Call(const std::string& signature, int position, int valid = 0,
            bool chained = false) {
    if (auto done = TryCall(signature, position, valid, chained); !done) {
      Failed(signature, absl::StrCat(done.Error()));
    }
    ++call_;
  }

  // One call of `signature` with the inputs in `files`, by name.
  void Replay(const std::string& signature,
              const std::map<std::string, std::string>& files) {
    if (auto done = TryReplay(signature, files); !done) {
      Failed(signature, absl::StrCat(done.Error()));
    }
    ++call_;
  }

  // What a host does when it keeps `kept` rows of the last call of
  // `signature`: each state takes its copy after row kept - 1.
  void Rollback(const std::string& signature, int kept) {
    if (auto done = TryRollback(signature, kept); !done) {
      Failed("rollback of " + signature, absl::StrCat(done.Error()));
    }
  }

  // A line of the index for what failed.
  void Failed(const std::string& signature, const std::string& message) {
    Record record;
    record.call = call_;
    record.signature = signature;
    record.error = message;
    index_ << ToJson(record) << "\n" << std::flush;
    ABSL_LOG(ERROR) << "call " << call_ << " " << signature << ": "
                    << record.error;
    ++failures_;
  }

  Expected<void> Finish() {
    index_.close();
    if (failures_ > 0) {
      return Error(kLiteRtStatusErrorRuntimeFailure,
                   absl::StrCat(failures_, " calls failed, see ",
                                options_.out_dir, "/index.jsonl"));
    }
    return {};
  }

 private:
  // A signature's names and its own buffers; the states' are bound per call.
  struct Io {
    size_t index = 0;
    std::vector<std::string> input_names, output_names;
    std::vector<TensorBuffer> inputs, outputs;
    int rows = 1;
  };
  // A state's buffers: one, or two that calls alternate between.
  struct State {
    std::vector<TensorBuffer> banks;
    size_t current = 0;
    size_t Next() const { return banks.size() == 1 ? 0 : 1 - current; }
  };

  static bool Has(const std::vector<std::string>& names,
                  const std::string& name) {
    return std::find(names.begin(), names.end(), name) != names.end();
  }

  Expected<Io*> IoOf(const std::string& key) {
    if (const auto it = ios_.find(key); it != ios_.end()) return &it->second;
    Io io;
    LITERT_ASSIGN_OR_RETURN(io.index, model_->GetSignatureIndex(key));
    LITERT_ASSIGN_OR_RETURN(const auto inputs,
                            model_->GetSignatureInputNames(io.index));
    LITERT_ASSIGN_OR_RETURN(const auto outputs,
                            model_->GetSignatureOutputNames(io.index));
    for (const auto name : inputs) io.input_names.emplace_back(name);
    for (const auto name : outputs) io.output_names.emplace_back(name);
    io.inputs.resize(io.input_names.size());
    io.outputs.resize(io.output_names.size());
    for (size_t i = 0; i < io.input_names.size(); ++i) {
      const std::string& name = io.input_names[i];
      if (states_.count(name) != 0) continue;
      if (Has(io.output_names, name)) {
        // Zeros, in one buffer or two.
        State state;
        const int banks = options_.npu && !options_.ping_pong ? 1 : 2;
        for (int b = 0; b < banks; ++b) {
          LITERT_ASSIGN_OR_RETURN(auto buffer,
                                  model_->CreateInputBuffer(key, name));
          // No more than the buffer holds: a float cache that its engine
          // stores in 16 bits has a buffer of half its tensor's bytes.
          LITERT_ASSIGN_OR_RETURN(const size_t packed, buffer.PackedSize());
          LITERT_ASSIGN_OR_RETURN(const size_t held, buffer.Size());
          {
            LITERT_ASSIGN_OR_RETURN(
                auto lock, TensorBufferScopedLock::Create<uint8_t>(
                               buffer, TensorBuffer::LockMode::kWrite));
            std::memset(lock.second, 0, std::min(packed, held));
          }
          state.banks.push_back(std::move(buffer));
        }
        states_.emplace(name, std::move(state));
        continue;
      }
      LITERT_ASSIGN_OR_RETURN(io.inputs[i],
                              model_->CreateInputBuffer(key, name));
    }
    io.rows = 0;
    for (const char* pos_name : {"input_pos", "positions"}) {
      if (auto pos_type = model_->GetInputTensorType(key, pos_name); pos_type) {
        int rows = 1;
        for (const auto dim : pos_type->Layout().Dimensions()) {
          rows *= static_cast<int>(dim);
        }
        io.rows = rows;
        break;
      }
    }
    if (io.rows <= 0) io.rows = std::max(file_->Rows(key), 1);
    for (size_t i = 0; i < io.output_names.size(); ++i) {
      if (Has(io.input_names, io.output_names[i])) continue;
      LITERT_ASSIGN_OR_RETURN(
          io.outputs[i], model_->CreateOutputBuffer(key, io.output_names[i]));
    }
    return &ios_.emplace(key, std::move(io)).first->second;
  }

  int Token(int position) const {
    const uint32_t draw =
        Mix(Mix(options_.seed, 0x746F6B65u), static_cast<uint32_t>(position));
    return vocab_ > 2 ? 2 + static_cast<int>(draw % (vocab_ - 2)) : 0;
  }

  // The row of `mtp_hidden` that the run in `hidden_from` has for `position`.
  Expected<std::string> Hidden(int position) {
    const auto row = hidden_.find(position);
    if (row == hidden_.end()) {
      return Invalid(absl::StrCat(
          "no mtp_hidden row for position ", position, " in --hidden_from ",
          options_.hidden_from.empty() ? "(not given)" : options_.hidden_from));
    }
    LITERT_ASSIGN_OR_RETURN(
        const std::string bytes,
        ReadFile(options_.hidden_from + "/" + row->second.file));
    const size_t size = bytes.size() / row->second.width;
    return bytes.substr(row->second.row * size, size);
  }

  // What a call's inputs are functions of.
  struct CallRows {
    int position = 0;  // of the first row
    int width = 0;     // the signature's rows
    int valid = 0;     // the real ones, the first
    bool chained = false;
    // A drafter's call (it has a `cache_slot` input): a row is the streams of
    // its position with the embedding of the next position's token, and the
    // mask is over the slots of a ring.
    bool drafter = false;
  };

  // The input `name` of a call.
  Expected<void> Fill(const std::string& name, TensorBuffer& buffer,
                      const CallRows& rows) {
    LITERT_ASSIGN_OR_RETURN(const auto type, buffer.TensorType());
    const auto dims = type.Layout().Dimensions();
    const ElementType element = type.ElementType();
    size_t count = 1;
    for (const auto dim : dims) count *= static_cast<size_t>(dim);
    const Error unexpected = Invalid(absl::StrCat(
        "input ", name, " has a type or shape there is no rule for (",
        TypeName(element), ", ", count, " elements, ", rows.width, " rows)"));
    const int position = rows.position;
    const bool wide = dims.size() >= 3 && dims[0] == 1 && dims[1] == rows.width;
    if (name == "embeddings" || name == "per_layer_embeddings") {
      if (element != ElementType::Float32 || !wide) return unexpected;
      const size_t per_row = count / rows.width;
      const bool limbs = name != "embeddings" && dims[dims.size() - 1] == 4;
      std::vector<float> values(count, 0.0f);
      for (size_t i = 0; i < static_cast<size_t>(rows.valid) * per_row; ++i) {
        const int token = Token(position + static_cast<int>(i / per_row) +
                                (rows.drafter ? 1 : 0));
        const uint32_t column = static_cast<uint32_t>(i % per_row);
        if (!limbs) {
          values[i] =
              Draw(options_.seed, name == "embeddings" ? 1 : 2, token, column);
          continue;
        }
        // Base-2048 limbs (the third takes the rest) less the
        // end-of-sequence token's, then a zero.
        const int lane = column % 4;
        const int shift = lane == 0 ? 1 : lane == 1 ? 2048 : 2048 * 2048;
        const auto part = [&](int id) {
          return lane == 2 ? id / shift : id / shift % 2048;
        };
        values[i] =
            lane == 3
                ? 0.0f
                : static_cast<float>(part(token) - part(options_.eos_token));
      }
      return WriteBuffer(buffer, values.data(), count * sizeof(float));
    }
    if (name == "hidden") {
      if (element != ElementType::Float32 || !wide) return unexpected;
      const size_t row_bytes = count / rows.width * sizeof(float);
      std::string values(count * sizeof(float), '\0');
      for (int r = 0; r < rows.valid; ++r) {
        std::string row = carried_;
        if (!rows.chained) {
          LITERT_ASSIGN_OR_RETURN(row, Hidden(position + r));
        }
        if (row.size() != row_bytes) {
          return Invalid(absl::StrCat("a row of hidden is ", row_bytes,
                                      " bytes, its source has ", row.size()));
        }
        values.replace(r * row_bytes, row_bytes, row);
      }
      return WriteBuffer(buffer, values.data(), values.size());
    }
    const bool tokens =
        name == "tokens" || name == "token_ids" || name == "input_tokens";
    const bool slots = name == "cache_slot";
    if (tokens || slots || name == "input_pos" || name == "positions") {
      if (element != ElementType::Int32 ||
          count != static_cast<size_t>(rows.width) ||
          (slots && slot_position_.empty())) {
        return unexpected;
      }
      // A padding row: no token, no slot, the last real row's position.
      const int ring = static_cast<int>(slot_position_.size());
      std::vector<int32_t> values(count);
      for (int r = 0; r < rows.width; ++r) {
        const bool real = r < rows.valid;
        values[r] = tokens  ? (real ? Token(position + r) : 0)
                    : slots ? (real ? (position + r) % ring : -1)
                            : position + std::min(r, rows.valid - 1);
      }
      return WriteBuffer(buffer, values.data(), count * sizeof(int32_t));
    }
    if (name == "mask" || name == "attn_mask") {
      if (dims.size() != 4 || dims[2] != rows.width ||
          count != static_cast<size_t>(rows.width) * dims[3]) {
        return unexpected;
      }
      const size_t context = static_cast<size_t>(dims[3]);
      if (rows.drafter && context != slot_position_.size()) return unexpected;
      const auto attends = [&](size_t i) {
        const int row = static_cast<int>(i / context);
        const int column = static_cast<int>(i % context);
        // The target: the positions up to the row's own; a padding row none.
        if (!rows.drafter) return row < rows.valid && column <= position + row;
        // A drafter: the slots that hold a position of the last `ring` up to
        // the row's own; a padding row the first row's slot, to attend one.
        if (row >= rows.valid) {
          return column == position % static_cast<int>(context);
        }
        const int held = slot_position_[column];
        return held >= 0 && held <= position + row &&
               held > position + row - static_cast<int>(context);
      };
      if (element == ElementType::Bool) {
        std::vector<uint8_t> values(count);
        for (size_t i = 0; i < count; ++i) values[i] = attends(i) ? 1 : 0;
        return WriteBuffer(buffer, values.data(), count);
      }
      if (element != ElementType::Float32) return unexpected;
      std::vector<float> values(count);
      for (size_t i = 0; i < count; ++i) {
        values[i] = attends(i) ? 0.0f : options_.masked_value;
      }
      return WriteBuffer(buffer, values.data(), count * sizeof(float));
    }
    if (name == "local_mask") {
      if (dims.size() != 4 || dims[2] != rows.width || dims[3] <= 0 ||
          count != static_cast<size_t>(rows.width) * dims[3]) {
        return unexpected;
      }
      const size_t ring = static_cast<size_t>(dims[3]);
      const int ring_i = static_cast<int>(ring);
      const auto attends = [&](size_t i) {
        const int row = static_cast<int>(i / ring);
        const int column = static_cast<int>(i % ring);
        if (row >= rows.valid) return false;
        const int query_step = position + row;
        const int diff = query_step - column;
        const int distance = ((diff % ring_i) + ring_i) % ring_i;
        return distance <= query_step && distance <= ring_i - rows.valid;
      };
      if (element == ElementType::Bool) {
        std::vector<uint8_t> values(count);
        for (size_t i = 0; i < count; ++i) values[i] = attends(i) ? 1 : 0;
        return WriteBuffer(buffer, values.data(), count);
      }
      if (element != ElementType::Float32) return unexpected;
      std::vector<float> values(count);
      for (size_t i = 0; i < count; ++i) {
        values[i] = attends(i) ? 0.0f : options_.masked_value;
      }
      return WriteBuffer(buffer, values.data(), count * sizeof(float));
    }
    if (name == "param_tensor") {
      if (element != ElementType::Int32 || count < 3) return unexpected;
      std::vector<int32_t> values(count, 0);
      values[0] = position;
      values[1] = values[2] = position + rows.valid;
      return WriteBuffer(buffer, values.data(), count * sizeof(int32_t));
    }
    return Invalid("there is no rule to fill input " + name);
  }

  Expected<void> TryCall(const std::string& signature, int position, int valid,
                         bool chained) {
    LITERT_ASSIGN_OR_RETURN(Io * io, IoOf(signature));
    CallRows rows;
    rows.position = position;
    rows.width = io->rows;
    rows.valid = valid == 0 ? io->rows : valid;
    rows.chained = chained;
    rows.drafter = Has(io->input_names, "cache_slot");
    if (rows.valid < 1 || rows.valid > rows.width) {
      return Invalid(absl::StrCat(signature, " has ", rows.width, " rows, not ",
                                  rows.valid));
    }
    if (rows.drafter) {
      // The ring is as long as the mask is wide; the call's rows take their
      // slots before the mask is made: it is the mask after the writes.
      for (size_t i = 0; i < io->input_names.size(); ++i) {
        if (io->input_names[i] != "mask" || !slot_position_.empty()) continue;
        LITERT_ASSIGN_OR_RETURN(const auto type, io->inputs[i].TensorType());
        const auto dims = type.Layout().Dimensions();
        if (!dims.empty()) slot_position_.assign(dims[dims.size() - 1], -1);
      }
      if (slot_position_.empty()) {
        return Invalid(signature + " has slots but no mask over them");
      }
      for (int r = 0; r < rows.valid; ++r) {
        slot_position_[(position + r) % slot_position_.size()] = position + r;
      }
    }
    for (size_t i = 0; i < io->input_names.size(); ++i) {
      const std::string& name = io->input_names[i];
      if (const auto state = states_.find(name); state != states_.end()) {
        const State& s = state->second;
        LITERT_ASSIGN_OR_RETURN(io->inputs[i], s.banks[s.current].Duplicate());
        continue;
      }
      LITERT_RETURN_IF_ERROR(Fill(name, io->inputs[i], rows));
    }
    return RunAndWrite(signature, io, rows);
  }

  // A call whose inputs are files: `files` has each input's, by name. A
  // state that has none is what the call before left, if a pattern of
  // `carry` names it.
  Expected<void> TryReplay(const std::string& signature,
                           const std::map<std::string, std::string>& files) {
    LITERT_ASSIGN_OR_RETURN(Io * io, IoOf(signature));
    // Without recorded positions: the call's number, and all rows.
    CallRows rows;
    rows.position = call_;
    rows.width = rows.valid = io->rows;
    for (size_t i = 0; i < io->input_names.size(); ++i) {
      const std::string& name = io->input_names[i];
      const auto state = states_.find(name);
      TensorBuffer* buffer = &io->inputs[i];
      if (state != states_.end()) {
        State& s = state->second;
        LITERT_ASSIGN_OR_RETURN(io->inputs[i], s.banks[s.current].Duplicate());
      }
      const auto file = files.find(name);
      if (file == files.end()) {
        const bool carried = std::any_of(
            options_.carry.begin(), options_.carry.end(),
            [&](const std::string& pattern) { return Matches(pattern, name); });
        if (state != states_.end() && carried) continue;
        return Invalid("no file for input " + name +
                       (carried ? ", which is no state to carry" : ""));
      }
      LITERT_ASSIGN_OR_RETURN(const std::string bytes, ReadFile(file->second));
      if (auto written = WriteBuffer(*buffer, bytes.data(), bytes.size());
          !written) {
        return Invalid(absl::StrCat("input ", name, " from ", file->second,
                                    ": ", written.Error().Message()));
      }
      // The call's position is the recorded one, and its real rows are those
      // that follow the first position by position: a padding row repeats a
      // position or has none. The comparisons go by them.
      if ((name == "input_pos" || name == "positions") &&
          bytes.size() == static_cast<size_t>(io->rows) * sizeof(int32_t)) {
        std::vector<int32_t> recorded(io->rows);
        std::memcpy(recorded.data(), bytes.data(), bytes.size());
        if (recorded[0] >= 0) {
          rows.position = recorded[0];
          rows.valid = 1;
          while (rows.valid < io->rows &&
                 recorded[rows.valid] == recorded[0] + rows.valid) {
            ++rows.valid;
          }
        }
      }
    }
    return RunAndWrite(signature, io, rows);
  }

  // Binds the states' outputs, runs, and writes every output.
  Expected<void> RunAndWrite(const std::string& signature, Io* io,
                             const CallRows& rows) {
    const int position = rows.position;
    std::vector<State*> written(io->output_names.size(), nullptr);
    for (size_t i = 0; i < io->output_names.size(); ++i) {
      if (!Has(io->input_names, io->output_names[i])) continue;
      written[i] = &states_.at(io->output_names[i]);
      LITERT_ASSIGN_OR_RETURN(
          io->outputs[i], written[i]->banks[written[i]->Next()].Duplicate());
    }
    LITERT_RETURN_IF_ERROR(model_->Run(io->index, io->inputs, io->outputs));
    for (State* state : written) {
      if (state != nullptr) state->current = state->Next();
    }
    for (size_t i = 0; i < io->output_names.size(); ++i) {
      Record record;
      record.call = call_;
      record.signature = signature;
      record.tensor = io->output_names[i];
      record.pos = position;
      record.rows = rows.valid;
      record.width = rows.width;
      record.next_pos = position + rows.valid;
      int row = 0;
      if (written[i] != nullptr) {
        record.kind = "state";
        record.state = record.tensor;
        record.stale = rolled_back_ && restored_.count(record.tensor) == 0;
      } else if (IsStepState(record.tensor, &row, &record.state)) {
        record.kind = "state";
        record.next_pos = position + row + 1;
      } else {
        record.kind = "output";
      }
      LITERT_ASSIGN_OR_RETURN(const auto type, io->outputs[i].TensorType());
      record.dtype = TypeName(type.ElementType());
      for (const auto dim : type.Layout().Dimensions()) {
        record.shape.push_back(static_cast<int>(dim));
      }
      LITERT_ASSIGN_OR_RETURN(const size_t size, io->outputs[i].PackedSize());
      const bool carries = record.tensor == "projected";
      if (!carries && size > static_cast<size_t>(options_.max_dump_mb) << 20) {
        ABSL_LOG(INFO) << Label(record) << ": " << size
                       << " bytes, not written";
        continue;
      }
      LITERT_ASSIGN_OR_RETURN(const std::string bytes,
                              ReadBuffer(io->outputs[i]));
      if (carries) {
        const size_t row_bytes = bytes.size() / rows.width;
        carried_ = bytes.substr((rows.valid - 1) * row_bytes, row_bytes);
      }
      std::string name = record.tensor;
      for (char& c : name) {
        if (!absl::ascii_isalnum(static_cast<unsigned char>(c)) && c != '_') {
          c = '-';
        }
      }
      char prefix[16];
      std::snprintf(prefix, sizeof(prefix), "c%03d.", call_);
      record.file = absl::StrCat(prefix, name, ".raw");
      LITERT_RETURN_IF_ERROR(
          WriteFile(options_.out_dir + "/" + record.file, bytes));
      index_ << ToJson(record) << "\n" << std::flush;
    }
    ABSL_LOG(INFO) << "call " << call_ << " " << signature << " from "
                   << position << ", " << rows.valid << " of " << rows.width
                   << " rows";
    return {};
  }

  Expected<void> TryRollback(const std::string& signature, int kept) {
    LITERT_ASSIGN_OR_RETURN(Io * io, IoOf(signature));
    if (kept >= io->rows) return {};
    for (size_t i = 0; i < io->output_names.size(); ++i) {
      int row = 0;
      std::string name;
      if (!IsStepState(io->output_names[i], &row, &name) || row != kept - 1) {
        continue;
      }
      const auto state = states_.find(name);
      if (state == states_.end()) {
        return Invalid(io->output_names[i] + " has no state " + name);
      }
      LITERT_ASSIGN_OR_RETURN(const std::string bytes,
                              ReadBuffer(io->outputs[i]));
      State& s = state->second;
      LITERT_RETURN_IF_ERROR(
          WriteBuffer(s.banks[s.current], bytes.data(), bytes.size()));
      restored_.insert(name);
    }
    if (restored_.empty()) {
      return Invalid(
          absl::StrCat(signature, " has no per-row states of row ", kept - 1));
    }
    rolled_back_ = true;
    return {};
  }

  const RunOptions options_;
  std::unique_ptr<ModelFile> file_;
  std::vector<MagicNumberReplacement> magic_number_replacements_;
  options::MagicNumberConfigsPtr magic_number_configs_;
  std::optional<Environment> env_;
  std::optional<CompiledModel> model_;
  std::map<std::string, State> states_;
  std::map<std::string, Io> ios_;
  std::set<std::string> restored_;
  bool rolled_back_ = false;
  // The rows of `mtp_hidden` of the run in `hidden_from`, by position.
  struct HiddenRow {
    std::string file;
    int row = 0;
    int width = 1;
  };
  std::map<int, HiddenRow> hidden_;
  // A drafter's ring: the position each slot holds, -1 for none; and the
  // last real row of the last `projected`.
  std::vector<int> slot_position_;
  std::string carried_;
  std::ofstream index_;
  int vocab_ = 0;
  int call_ = 0;
  int failures_ = 0;
};

}  // namespace

Expected<ExpectNpuOps> ParseExpectNpuOps(const std::string& value) {
  if (value == "any") return ExpectNpuOps::kAny;
  if (value == "none") return ExpectNpuOps::kNone;
  if (value == "some") return ExpectNpuOps::kSome;
  return Invalid(absl::StrCat("--expect_npu_ops must be any, none, or some, "
                              "got: ",
                              value));
}

Expected<void> CheckNpuDelegation(bool npu, ExpectNpuOps expect,
                                  bool plugin_present, int npu_delegated_ops,
                                  int total_ops) {
  if (!npu) return {};
  const auto no_plugin = []() {
    return Error(kLiteRtStatusErrorRuntimeFailure,
                 "No op of the model went to the plugin: is --runtime_libs "
                 "the directory of the compiler plugin and the dispatch "
                 "library, and can they load?");
  };
  switch (expect) {
    case ExpectNpuOps::kAny:
      if (!plugin_present) return no_plugin();
      return {};
    case ExpectNpuOps::kSome:
      if (!plugin_present) return no_plugin();
      if (npu_delegated_ops <= 0) {
        return Error(kLiteRtStatusErrorRuntimeFailure,
                     absl::StrCat("Expected NPU ops (--expect_npu_ops=some), "
                                  "but 0 of ",
                                  total_ops, " ops went to the plugin"));
      }
      return {};
    case ExpectNpuOps::kNone:
      if (npu_delegated_ops > 0) {
        return Error(kLiteRtStatusErrorRuntimeFailure,
                     absl::StrCat("Expected no NPU ops "
                                  "(--expect_npu_ops=none), but ",
                                  npu_delegated_ops, " of ", total_ops,
                                  " ops went to the plugin"));
      }
      return {};
  }
  return Invalid("Unknown ExpectNpuOps mode");
}

Expected<void> Run(const RunOptions& options) {
  if (options.start < 0 || options.steps < 1 || options.max_dump_mb < 1) {
    return Invalid(
        "The start is 0 or more, the steps and the megabytes of a "
        "written tensor 1 or more");
  }
  if (options.max_num_tokens < 0) {
    return Invalid("max_num_tokens must be 0 or more");
  }
  std::error_code error;
  std::filesystem::create_directories(options.out_dir, error);
  Session session(options);
  // The model's own failures are a line of the index, as a call's.
  const auto failed = [&](const Error& error) {
    session.Failed("the model", absl::StrCat(error));
    return error;
  };
  if (!options.recorded_inputs.empty()) {
    // One call per line of the manifest: a prefix, which is not used, then
    // NAME=FILE for the inputs; a FILE that is not a whole path is in the
    // manifest's directory, or else where the tool runs. One that is in
    // neither is reported as of the manifest's directory.
    const std::string& dir = options.recorded_inputs;
    std::ifstream manifest(dir + "/manifest.txt");
    if (!manifest) {
      return failed(Invalid("Cannot open " + dir + "/manifest.txt"));
    }
    if (options.signature.empty()) {
      return failed(Invalid("Recorded inputs are of a signature: name it"));
    }
    if (auto opened = session.Open(options.signature); !opened) {
      return failed(opened.Error());
    }
    if (auto compiled = session.Compile({options.signature}); !compiled) {
      return failed(compiled.Error());
    }
    int calls = 0;
    std::string line;
    while (std::getline(manifest, line)) {
      const std::vector<std::string> fields =
          absl::StrSplit(line, absl::ByAnyChar(" \t\r"), absl::SkipEmpty());
      if (fields.empty()) continue;
      std::map<std::string, std::string> files;
      for (size_t i = 1; i < fields.size(); ++i) {
        const size_t equals = fields[i].find('=');
        if (equals == std::string::npos) {
          return failed(Invalid("Malformed manifest line: " + line));
        }
        std::string file = fields[i].substr(equals + 1);
        if (std::filesystem::path(file).is_relative() &&
            (std::filesystem::exists(dir + "/" + file, error) ||
             !std::filesystem::exists(file, error))) {
          file = dir + "/" + file;
        }
        files[fields[i].substr(0, equals)] = file;
      }
      session.Replay(options.signature, files);
      ++calls;
    }
    if (calls == 0) {
      return failed(Invalid(dir + "/manifest.txt has no call"));
    }
    return session.Finish();
  }
  const std::vector<std::string> parts =
      absl::StrSplit(options.trajectory, ':');
  const bool drafter = parts[0] == "mtp";
  if (auto opened = session.Open(drafter ? "mtp_step" : "decode"); !opened) {
    return failed(opened.Error());
  }
  const Error unknown = Invalid("Unknown trajectory " + options.trajectory);
  int width = 0, kept = 0;
  if (options.trajectory == "decode") {
    if (auto compiled = session.Compile({"decode"}); !compiled) {
      return failed(compiled.Error());
    }
    for (int i = 0; i < options.steps; ++i) {
      session.Call("decode", options.start + i);
    }
  } else if (parts.size() == 3 && parts[0] == "verify" &&
             absl::SimpleAtoi(parts[1], &width) &&
             absl::SimpleAtoi(parts[2], &kept) && width >= 2 && kept >= 1 &&
             kept <= width) {
    const auto verify_key = session.SignatureOfRows("verify", width);
    if (!verify_key) return failed(verify_key.Error());
    const std::string verify = *verify_key;
    if (auto compiled = session.Compile({"decode", verify}); !compiled) {
      return failed(compiled.Error());
    }
    session.Call("decode", options.start);
    session.Call(verify, options.start + 1);
    session.Rollback(verify, kept);
    session.Call("decode", options.start + 1 + kept);
    session.Call("decode", options.start + 2 + kept);
  } else if (drafter && parts.size() >= 2 && parts.size() <= 4 &&
             (parts[1] == "prime" || parts[1] == "steps")) {
    // The rows that prime the drafter (by default as many as `mtp_prime`
    // has), in one call or one by one, then the chained calls.
    width = std::max(session.Rows("mtp_prime"), 1);
    int rows = width, chained = 2;
    if ((parts.size() > 2 && !absl::SimpleAtoi(parts[2], &rows)) ||
        (parts.size() > 3 && !absl::SimpleAtoi(parts[3], &chained)) ||
        rows < 1 || chained < 0) {
      return unknown;
    }
    // As a host: one real row goes to the one-row signature.
    const bool wide = parts[1] == "prime" && rows > 1;
    std::vector<std::string> signatures;
    if (wide) signatures.push_back("mtp_prime");
    if (!wide || chained > 0) signatures.push_back("mtp_step");
    if (auto compiled = session.Compile(signatures); !compiled) {
      return failed(compiled.Error());
    }
    if (wide) session.Call("mtp_prime", options.start, rows);
    for (int i = 0; !wide && i < rows; ++i) {
      session.Call("mtp_step", options.start + i, 1);
    }
    for (int i = 0; i < chained; ++i) {
      session.Call("mtp_step", options.start + rows + i, 1, true);
    }
  } else {
    return unknown;
  }
  return session.Finish();
}

Expected<std::string> Describe(const std::string& model,
                               const std::string& section) {
  return ModelFile::Describe(model, section);
}

Expected<std::vector<MagicNumberReplacement>> PlanMagicNumbers(
    const std::string& model, const std::string& section, int max_num_tokens) {
  if (max_num_tokens < 0) {
    return Invalid("max_num_tokens must be 0 or more");
  }
  LITERT_ASSIGN_OR_RETURN(const auto file, ModelFile::Open(model, section, ""));
  return file->PlanMagicNumbers(max_num_tokens);
}

Expected<ReadOnlyCacheNames> PlanReadOnlyCacheNames(
    const std::string& model, const std::string& section,
    const std::vector<std::string>& signatures) {
  const std::string first_signature =
      signatures.empty() ? "" : signatures.front();
  LITERT_ASSIGN_OR_RETURN(const auto file,
                          ModelFile::Open(model, section, first_signature));
  return file->ReadOnlyCacheTensorNames(signatures);
}

Expected<OpaqueOptions> CreateSharedCacheInputsOption(
    std::vector<std::string> input_names) {
  return CreateCacheInputNameOptions<LiteRtNvidiaSharedCacheInputs>(
      LITERT_NVIDIA_SHARED_CACHE_INPUTS_ID, HashSharedCacheInputs,
      std::move(input_names));
}

Expected<OpaqueOptions> CreateReadOnlyValueCacheOption(
    std::vector<std::string> input_names) {
  return CreateCacheInputNameOptions<LiteRtNvidiaReadOnlyValueCacheOptions>(
      LITERT_NVIDIA_READ_ONLY_VALUE_CACHE_OPTIONS_ID,
      HashReadOnlyValueCacheOptions, std::move(input_names));
}

}  // namespace litert::nvidia::signature_check
