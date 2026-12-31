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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_BACKENDS_ML_DRIFT_ML_DRIFT_TUNING_CONFIG_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_BACKENDS_ML_DRIFT_ML_DRIFT_TUNING_CONFIG_H_

// Compact, closed-set per-op/per-shape kernel configuration types and lookup
// table for ML Drift lowering. Only bounded enums and numeric dispatch
// parameters are stored here—never shader source strings or compiler flags.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <tuple>
#include <utility>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/hash/hash.h"  // from @com_google_absl

namespace litert::tensor {

// Bump whenever the meaning or validity contract of any tuned kernel changes.
inline constexpr uint32_t kKernelTuningSchemaVersion = 1;

enum class KernelTuningOpKind : uint8_t {
  kUnknown = 0,
  kFullyConnected = 1,
  kSdpaPrefill = 2,
  kSdpaDecode = 3,
  kGroupedMoe = 4,
};

enum class FcKernelVariant : uint8_t {
  kAuto = 0,
  kDefault = 1,
  kPrefillTiled = 2,
  kHoisted = 3,
};

enum class FcTiledPreset : uint8_t {
  kAuto = 0,
  k64x64 = 1,
  k64x128 = 2,
  k128x64 = 3,
  k128x128 = 4,
};

enum class SdpaPrefillFamily : uint8_t {
  kAuto = 0,
  kFlash = 1,
  kFlash2 = 2,
  kGemm = 3,
};

enum class SdpaDecodeFamily : uint8_t {
  kAuto = 0,
  kD128 = 1,
  kWgWide = 2,
  kGeneric = 3,
};

enum class MoeKernelMode : uint8_t {
  kAuto = 0,
  kGrouped = 1,
  kMpp = 2,
};

// Device-independent normalized lookup key for a single ML Drift op shape.
// Device, driver, precision-context, and storage binding are enforced by the
// surrounding `KernelTuningCache` file header.
struct KernelTuningKey {
  KernelTuningOpKind op_kind = KernelTuningOpKind::kUnknown;
  // Format v1 wire encoding: `weight_dtype` and `activation_dtype` carry
  // `static_cast<uint8_t>(ml_drift::DataType)` (never `litert::tensor::Type`),
  // and `precision` carries
  // `static_cast<uint8_t>(ml_drift::CalculationsPrecision)`.
  uint8_t weight_dtype = 0;
  uint8_t activation_dtype = 0;
  uint8_t precision = 0;
  uint32_t block_size = 0;
  uint32_t dim0 = 0;
  uint32_t dim1 = 0;
  uint32_t dim2 = 0;
  uint32_t dim3 = 0;
  uint32_t dim4 = 0;
  uint32_t kernel_schema_version = kKernelTuningSchemaVersion;

  // In format v1, symmetric and affine blockwise formats of the same dtype and
  // `block_size` (e.g. `Q4_0` vs. `Q4_1`/`Q4_K`) intentionally share one hint.
  static KernelTuningKey ForFullyConnected(uint32_t total_spatial,
                                           uint32_t out_channels,
                                           uint32_t in_channels,
                                           uint8_t weight_dtype,
                                           uint8_t activation_dtype,
                                           uint32_t block_size,
                                           uint8_t precision);

  // In format v1, Q/KV dtypes are collapsed into `dtype` and lowering
  // attributes such as `has_cache`, `sliding_window`, and `has_gate`
  // intentionally share one hint.
  static KernelTuningKey ForSdpaPrefill(uint32_t seq_len, uint32_t kv_len,
                                        uint32_t num_heads,
                                        uint32_t num_kv_heads,
                                        uint32_t head_dim, uint8_t dtype,
                                        uint8_t precision);

  // Same format v1 sharing contract as `ForSdpaPrefill`.
  static KernelTuningKey ForSdpaDecode(uint32_t kv_len, uint32_t num_heads,
                                       uint32_t num_kv_heads, uint32_t head_dim,
                                       uint8_t dtype, uint8_t precision);

  static KernelTuningKey ForGroupedMoe(uint32_t total_spatial,
                                       uint32_t num_experts,
                                       uint32_t out_channels,
                                       uint32_t in_channels, uint32_t top_k,
                                       uint8_t weight_dtype,
                                       uint8_t activation_dtype,
                                       uint32_t block_size, uint8_t precision);

  // Returns true iff `op_kind` is known, required dimensions are non-zero,
  // unused dimensions are zero, and SDPA keys use equal Q/KV dtype slots.
  bool IsValid() const;

 private:
  auto AsTuple() const {
    return std::tie(op_kind, weight_dtype, activation_dtype, precision,
                    block_size, dim0, dim1, dim2, dim3, dim4,
                    kernel_schema_version);
  }

 public:
  friend bool operator==(const KernelTuningKey& a, const KernelTuningKey& b) {
    return a.AsTuple() == b.AsTuple();
  }
  friend bool operator!=(const KernelTuningKey& a, const KernelTuningKey& b) {
    return !(a == b);
  }
  friend bool operator<(const KernelTuningKey& a, const KernelTuningKey& b) {
    return a.AsTuple() < b.AsTuple();
  }
  template <typename H>
  friend H AbslHashValue(H h, const KernelTuningKey& k) {
    return H::combine(std::move(h), k.op_kind, k.weight_dtype,
                      k.activation_dtype, k.precision, k.block_size, k.dim0,
                      k.dim1, k.dim2, k.dim3, k.dim4, k.kernel_schema_version);
  }
};

// Closed-set dispatch configuration hint for one `KernelTuningKey`. Zero /
// `kAuto` leaves the corresponding choice to the backend's existing heuristic.
// Lowering always runs device-safety validators (`TileFitsDevice`,
// `IsValidWorkgroup`, local-memory caps) before honoring any hint.
struct KernelTuningConfig {
  FcKernelVariant fc_variant = FcKernelVariant::kAuto;
  FcTiledPreset fc_tiled_preset = FcTiledPreset::kAuto;
  SdpaPrefillFamily sdpa_prefill_family = SdpaPrefillFamily::kAuto;
  uint16_t sdpa_flash_threads = 0;
  uint16_t sdpa_flash_threads_per_row = 0;
  uint16_t sdpa_flash_key_block = 0;
  uint8_t sdpa_flash_q_per_thread = 0;
  SdpaDecodeFamily sdpa_decode_family = SdpaDecodeFamily::kAuto;
  uint16_t sdpa_decode_splits = 0;
  uint8_t sdpa_decode_heads = 0;
  MoeKernelMode moe_mode = MoeKernelMode::kAuto;
  uint16_t moe_wg_size = 0;

  // Returns true iff all enum discriminants are in-range, numeric parameters
  // satisfy closed-set bounds, no field belonging to another op kind is
  // populated, and subfields are compatible with any explicit family/variant.
  bool IsValidFor(KernelTuningOpKind kind) const;

 private:
  auto AsTuple() const {
    return std::tie(fc_variant, fc_tiled_preset, sdpa_prefill_family,
                    sdpa_flash_threads, sdpa_flash_threads_per_row,
                    sdpa_flash_key_block, sdpa_flash_q_per_thread,
                    sdpa_decode_family, sdpa_decode_splits, sdpa_decode_heads,
                    moe_mode, moe_wg_size);
  }

 public:
  friend bool operator==(const KernelTuningConfig& a,
                         const KernelTuningConfig& b) {
    return a.AsTuple() == b.AsTuple();
  }
  friend bool operator!=(const KernelTuningConfig& a,
                         const KernelTuningConfig& b) {
    return !(a == b);
  }
};

// Bounded in-memory table of validated per-shape kernel configurations.
class KernelTuningTable {
 public:
  static constexpr size_t kMaxEntries = 8192;

  // Returns the configured hint for `key`, or `std::nullopt` on miss.
  std::optional<KernelTuningConfig> Lookup(const KernelTuningKey& key) const;

  // Inserts or overwrites `key` with `config`. Returns false if `key` fails
  // `IsValid()`, `key.kernel_schema_version != kKernelTuningSchemaVersion`,
  // `config` fails `IsValidFor(key.op_kind)`, or inserting a new key would
  // exceed `kMaxEntries`.
  bool Insert(const KernelTuningKey& key, const KernelTuningConfig& config);

  size_t size() const { return entries_.size(); }
  bool empty() const { return entries_.empty(); }
  void Clear() { entries_.clear(); }

  const absl::flat_hash_map<KernelTuningKey, KernelTuningConfig>& entries()
      const {
    return entries_;
  }

 private:
  absl::flat_hash_map<KernelTuningKey, KernelTuningConfig> entries_;
};

}  // namespace litert::tensor

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_BACKENDS_ML_DRIFT_ML_DRIFT_TUNING_CONFIG_H_
