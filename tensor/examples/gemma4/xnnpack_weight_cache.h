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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_EXAMPLES_GEMMA4_XNNPACK_WEIGHT_CACHE_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_EXAMPLES_GEMMA4_XNNPACK_WEIGHT_CACHE_H_

#include <cstdint>

#include "absl/base/attributes.h"  // from @com_google_absl
#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/tensor.h"
#include "tflite/delegates/xnnpack/weight_cache.h"

namespace litert::tensor::examples::gemma4 {

// `--weight_cache` value that stores the cache next to the weights.
inline constexpr absl::string_view kAutoWeightCache = ":auto";

// Returns a fingerprint of the checkpoint at `weights_path`, made from file
// metadata only: the name, size and modification time of the file, or of every
// `.safetensors` file of the directory. It only lists the directory and stats
// the files: it doesn't read their contents.
absl::StatusOr<uint64_t> CheckpointFingerprint(absl::string_view weights_path);

// Returns the identifier of `weight` in the XNNPACK weight cache.
//
// It hashes `checkpoint_fingerprint`, `model_name` and the metadata of
// `weight`: its type, shape, byte size and quantization parameters (the number
// of scales and zero points, and at most the first and last 16 of each). For a
// lazy `BlockwiseQuantization`, it hashes the number of blocks instead of the
// scales and zero points: the identifier is the same before and after
// materialization, and computing it doesn't materialize them. It doesn't read
// the weight data. With the checkpoint fingerprint, a cache built
// for another checkpoint (or an older version of it) misses and the weights get
// packed again, instead of silently returning packed weights that don't match.
uint64_t WeightCacheIdentifier(absl::string_view model_name,
                               const TensorHandle& weight,
                               uint64_t checkpoint_fingerprint);

// Weight mapping hooks that register the weights with the XNNPACK weight
// cache, using `WeightCacheIdentifier`.
class XnnpackWeightCacheHooks final : public TensorMappingHooks {
 public:
  // - `weight_cache`: must outlive the hooks. Null makes `OnLoaded` a no-op.
  XnnpackWeightCacheHooks(
      tflite::xnnpack::MMapWeightCacheProvider* absl_nullable weight_cache,
      uint64_t checkpoint_fingerprint)
      : weight_cache_(weight_cache),
        checkpoint_fingerprint_(checkpoint_fingerprint) {}

  absl::Status OnLoaded(absl::string_view model_name,
                        TensorHandle& weight) override;

 private:
  tflite::xnnpack::MMapWeightCacheProvider* absl_nullable weight_cache_;
  uint64_t checkpoint_fingerprint_;
};

// Opens the weight cache that `weight_cache_flag` selects in `provider`:
//
// - an empty flag: no cache, `provider` stays inactive (`!IsActive()`);
// - `:memory`: a cache in memory, packed again by every run;
// - `:auto`: `<weights_path>.cache` (without trailing separators), or a cache
//   in memory if that file can't be loaded or created (e.g. next to read-only
//   weights);
// - any other value: the path of the cache file.
//
// On success with a non-empty flag, `provider.IsActive()` is true. An existing
// cache file is opened read-write when possible so that a cache that misses
// gets flagged as stale and built again by the next run.
absl::Status OpenWeightCache(
    absl::string_view weight_cache_flag, absl::string_view weights_path,
    tflite::xnnpack::MMapWeightCacheProvider& provider);

// Flags the cache file of `provider` as stale if the cache is still being built
// when the guard is destroyed (`CanStartBuildStep()`), e.g. when an error ends
// the run before `StopBuild()`. Starting a build writes a valid empty cache:
// without the flag, the next runs would load it and miss every weight instead
// of building it again.
class WeightCacheBuildGuard final {
 public:
  // - `provider`: must outlive the guard.
  explicit WeightCacheBuildGuard(
      tflite::xnnpack::MMapWeightCacheProvider& provider
          ABSL_ATTRIBUTE_LIFETIME_BOUND)
      : provider_(provider) {}
  WeightCacheBuildGuard(const WeightCacheBuildGuard&) = delete;
  WeightCacheBuildGuard& operator=(const WeightCacheBuildGuard&) = delete;
  ~WeightCacheBuildGuard();

 private:
  tflite::xnnpack::MMapWeightCacheProvider& provider_;
};

}  // namespace litert::tensor::examples::gemma4

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_EXAMPLES_GEMMA4_XNNPACK_WEIGHT_CACHE_H_
