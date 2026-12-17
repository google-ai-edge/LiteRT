/* Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "tensor/examples/gemma4/xnnpack_weight_cache.h"

#include <fcntl.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>  // NOLINT
#include <memory>
#include <string>
#include <system_error>  // NOLINT
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/buffer.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"
#include "tflite/delegates/xnnpack/file_util.h"
#include "tflite/delegates/xnnpack/weight_cache.h"

namespace litert::tensor::examples::gemma4 {
namespace {

// 64-bit FNV-1a: stable across runs and platforms, unlike `absl::Hash` (seeded
// per process) and `std::hash` (implementation defined).
class Fingerprint {
 public:
  Fingerprint& Add(const void* data, const size_t size) {
    const auto* bytes = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < size; ++i) {
      value_ = (value_ ^ bytes[i]) * 0x100000001b3ULL;
    }
    return *this;
  }
  template <class T, class = std::enable_if_t<std::is_arithmetic_v<T>>>
  Fingerprint& Add(const T value) {
    return Add(&value, sizeof(value));
  }
  Fingerprint& Add(const absl::string_view text) {
    // The size separates consecutive strings.
    return Add(text.size()).Add(text.data(), text.size());
  }

  uint64_t value() const { return value_; }

 private:
  uint64_t value_ = 0xcbf29ce484222325ULL;
};

// Adds the size and a sample of `values` (all of them if there are few): they
// tell checkpoints apart without reading millions of embedding table scales.
template <class T>
void AddSample(Fingerprint& fingerprint, const absl::Span<const T> values) {
  constexpr size_t kSampleSize = 16;
  fingerprint.Add(values.size());
  const size_t head = std::min(values.size(), kSampleSize);
  fingerprint.Add(values.data(), head * sizeof(T));
  const size_t tail = std::min(values.size() - head, kSampleSize);
  fingerprint.Add(values.data() + values.size() - tail, tail * sizeof(T));
}

void AddZeroPoints(Fingerprint& fingerprint, const ZeroPoints& zero_points) {
  zero_points.Visit([&](const auto& values) {
    using ValueType = typename std::decay_t<decltype(values)>::value_type;
    fingerprint.Add(static_cast<uint8_t>(std::is_floating_point_v<ValueType>));
    AddSample<ValueType>(fingerprint, values);
  });
}

// Returns the status matching a file system `error`, prefixed by `context`.
//
// Only portable (`std::generic_category()`) conditions are `errno` values:
// unmapped platform codes (e.g. Windows `ERROR_SHARING_VIOLATION`) aren't.
absl::Status FileSystemError(const std::error_code& error,
                             const absl::string_view context) {
  const std::error_condition condition = error.default_error_condition();
  if (condition.category() == std::generic_category()) {
    return absl::ErrnoToStatus(condition.value(), context);
  }
  return absl::UnknownError(absl::StrCat(context, ": ", error.message()));
}

absl::Status AddFile(Fingerprint& fingerprint,
                     const std::filesystem::path& path) {
  std::error_code error;
  const uintmax_t size = std::filesystem::file_size(path, error);
  if (error) {
    return FileSystemError(
        error, absl::StrCat("Can't read the size of '", path.string(), "'"));
  }
  const auto modified = std::filesystem::last_write_time(path, error);
  if (error) {
    return FileSystemError(
        error,
        absl::StrCat("Can't read the modification time of '", path.string(),
                     "'"));
  }
  fingerprint.Add(path.filename().string())
      .Add(static_cast<uint64_t>(size))
      .Add(static_cast<int64_t>(modified.time_since_epoch().count()));
  return absl::OkStatus();
}

// Returns `<weights_path>.cache`, next to a directory even when its path ends
// with separators.
std::string AutoWeightCachePath(absl::string_view weights_path) {
  const auto is_separator = [](const char c) {
#if defined(_WIN32)
    return c == '/' || c == '\\';
#else
    return c == '/';
#endif
  };
  while (weights_path.size() > 1 && is_separator(weights_path.back())) {
    weights_path.remove_suffix(1);
  }
  return absl::StrCat(weights_path, ".cache");
}

}  // namespace

absl::StatusOr<uint64_t> CheckpointFingerprint(
    const absl::string_view weights_path) {
  const std::filesystem::path path{std::string(weights_path)};
  Fingerprint fingerprint;
  std::error_code error;
  if (!std::filesystem::is_directory(path, error)) {
    LRT_TENSOR_RETURN_IF_ERROR(AddFile(fingerprint, path));
    return fingerprint.value();
  }
  std::vector<std::filesystem::path> files;
  // `increment(error)` doesn't throw, unlike `operator++`.
  for (std::filesystem::directory_iterator it(path, error);
       !error && it != std::filesystem::directory_iterator();
       it.increment(error)) {
    const std::filesystem::directory_entry& entry = *it;
    // Like `SafetensorLoader::Load`, skip non-regular entries.
    std::error_code entry_error;
    if (entry.is_regular_file(entry_error) &&
        absl::EndsWith(entry.path().filename().string(), ".safetensors")) {
      files.push_back(entry.path());
    }
  }
  if (error) {
    return FileSystemError(error,
                           absl::StrCat("Can't list '", path.string(), "'"));
  }
  if (files.empty()) {
    return absl::NotFoundError(
        absl::StrCat("No .safetensors files found in '", path.string(), "'."));
  }
  std::sort(files.begin(), files.end());
  for (const std::filesystem::path& file : files) {
    LRT_TENSOR_RETURN_IF_ERROR(AddFile(fingerprint, file));
  }
  return fingerprint.value();
}

uint64_t WeightCacheIdentifier(const absl::string_view model_name,
                               const TensorHandle& weight,
                               const uint64_t checkpoint_fingerprint) {
  Fingerprint fingerprint;
  fingerprint.Add(checkpoint_fingerprint)
      .Add(model_name)
      .Add(static_cast<int>(weight.GetType()));
  const Shape& shape = weight.GetShape();
  fingerprint.Add(shape.size());
  for (const int32_t dim : shape) {
    fingerprint.Add(static_cast<int64_t>(dim));
  }
  if (absl::StatusOr<Buffer&> buffer = weight.GetBuffer(); buffer.ok()) {
    if (absl::StatusOr<size_t> bytes = buffer->ByteSize(); bytes.ok()) {
      fingerprint.Add(static_cast<uint64_t>(*bytes));
    }
  }
  if (const std::shared_ptr<const Quantization> quantization =
          weight.GetQuantization();
      quantization != nullptr) {
    if (absl::StatusOr<const PerChannelAffineQuantization&> per_channel =
            quantization->As<const PerChannelAffineQuantization>();
        per_channel.ok()) {
      fingerprint.Add(absl::string_view("per_channel"))
          .Add(per_channel->quantized_dimension);
      AddSample<float>(fingerprint, per_channel->scales);
      AddZeroPoints(fingerprint, per_channel->zero_points);
    } else if (absl::StatusOr<const BlockwiseQuantization&> blockwise =
                   quantization->As<const BlockwiseQuantization>();
               blockwise.ok()) {
      fingerprint.Add(absl::string_view("blockwise"))
          .Add(blockwise->block_size)
          .Add(blockwise->quantized_dimension);
      if (blockwise->HasLazySpec()) {
        // `scales` and `zero_points` stay empty until materialized, and the
        // materializer derives them from the checkpoint (already
        // fingerprinted). Only `NumBlocks()` stays the same across
        // materialization: `MayHaveFloatZeroPoints()` reports the lazy spec
        // before and the actual values after.
        fingerprint.Add(absl::string_view("lazy"))
            .Add(static_cast<uint64_t>(blockwise->NumBlocks()));
      } else {
        // The lock keeps `ReleaseMaterializedData()` from racing the reads.
        blockwise->WithMaterializedParams(
            [&](const absl::Span<const float> scales,
                const ZeroPoints& zero_points) {
              AddSample<float>(fingerprint, scales);
              AddZeroPoints(fingerprint, zero_points);
            });
      }
    } else {
      fingerprint.Add(absl::string_view("other"));
    }
  }
  // Avoid `PackIdentifier::kNoId` and `kInvalidId` (`SIZE_MAX` and `SIZE_MAX -
  // 1`). The provider truncates identifiers to `size_t`, which keeps only the
  // low 32 bits on 32-bit targets.
  const uint64_t value = fingerprint.value();
  const size_t truncated = static_cast<size_t>(value);
  if (truncated == tflite::xnnpack::PackIdentifier::kNoId ||
      truncated == tflite::xnnpack::PackIdentifier::kInvalidId) {
    return value ^ 2ULL;
  }
  return value;
}

absl::Status XnnpackWeightCacheHooks::OnLoaded(
    const absl::string_view model_name, TensorHandle& weight) {
  if (weight_cache_ == nullptr) {
    return absl::OkStatus();
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(Buffer & buffer, weight.GetBuffer());
  const LockedBufferSpan<const std::byte> locked = buffer.Lock();
  const uint64_t identifier =
      WeightCacheIdentifier(model_name, weight, checkpoint_fingerprint_);
  if (!weight_cache_->MapBufferIdentifier(locked.data(), locked.size(),
                                          identifier)) {
    return absl::InternalError(
        absl::StrCat("Failed to map weight identifier for ", model_name));
  }
  return absl::OkStatus();
}

absl::Status OpenWeightCache(
    const absl::string_view weight_cache_flag,
    const absl::string_view weights_path,
    tflite::xnnpack::MMapWeightCacheProvider& provider) {
  if (weight_cache_flag.empty()) {
    return absl::OkStatus();
  }
  const bool is_auto = weight_cache_flag == kAutoWeightCache;
  const std::string path = is_auto ? AutoWeightCachePath(weights_path)
                                   : std::string(weight_cache_flag);
  // Opening an existing cache file read-write lets the provider flag it as
  // stale when it misses (e.g. the checkpoint changed): the next run then
  // builds it again. A missing or read-only file leaves `fd` invalid, and the
  // provider creates the file or loads it read-only.
  tflite::xnnpack::FileDescriptor fd;
  if (!absl::StartsWith(path, tflite::xnnpack::kInMemoryCachePath)) {
    fd = tflite::xnnpack::FileDescriptor::Open(path.c_str(), O_RDWR);
  }
  if (provider.LoadOrStartBuild(path.c_str(), std::move(fd))) {
    return absl::OkStatus();
  }
  if (!is_auto) {
    return absl::InternalError(absl::StrCat(
        "Failed to load or start building the XNNPACK weight cache file '",
        path, "'."));
  }
  // E.g. the weights are in a read-only directory.
  ABSL_LOG(WARNING) << "Can't load or create the XNNPACK weight cache '" << path
                    << "', using a cache in memory instead.";
  provider = tflite::xnnpack::MMapWeightCacheProvider();
  if (!provider.LoadOrStartBuild(tflite::xnnpack::kInMemoryCachePath)) {
    return absl::InternalError(
        "Failed to create an in-memory XNNPACK weight cache.");
  }
  return absl::OkStatus();
}

WeightCacheBuildGuard::~WeightCacheBuildGuard() {
  if (provider_.CanStartBuildStep() && !provider_.WriteStaleFlag()) {
    ABSL_LOG(WARNING) << "Can't flag the unfinished XNNPACK weight cache '"
                      << provider_.GetFilePath() << "' as stale.";
  }
}

}  // namespace litert::tensor::examples::gemma4
