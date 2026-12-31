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

#include "tensor/backends/ml_drift/ml_drift_tuning_config.h"

#include <cstdint>
#include <optional>

namespace litert::tensor {
namespace {

bool IsValidOpKind(KernelTuningOpKind kind) {
  switch (kind) {
    case KernelTuningOpKind::kFullyConnected:
    case KernelTuningOpKind::kSdpaPrefill:
    case KernelTuningOpKind::kSdpaDecode:
    case KernelTuningOpKind::kGroupedMoe:
      return true;
    case KernelTuningOpKind::kUnknown:
      return false;
  }
  return false;
}

bool IsValidFcVariant(FcKernelVariant variant) {
  switch (variant) {
    case FcKernelVariant::kAuto:
    case FcKernelVariant::kDefault:
    case FcKernelVariant::kPrefillTiled:
    case FcKernelVariant::kHoisted:
      return true;
  }
  return false;
}

bool IsValidFcTiledPreset(FcTiledPreset preset) {
  switch (preset) {
    case FcTiledPreset::kAuto:
    case FcTiledPreset::k64x64:
    case FcTiledPreset::k64x128:
    case FcTiledPreset::k128x64:
    case FcTiledPreset::k128x128:
      return true;
  }
  return false;
}

bool IsValidSdpaPrefillFamily(SdpaPrefillFamily family) {
  switch (family) {
    case SdpaPrefillFamily::kAuto:
    case SdpaPrefillFamily::kFlash:
    case SdpaPrefillFamily::kFlash2:
    case SdpaPrefillFamily::kGemm:
      return true;
  }
  return false;
}

bool IsValidSdpaDecodeFamily(SdpaDecodeFamily family) {
  switch (family) {
    case SdpaDecodeFamily::kAuto:
    case SdpaDecodeFamily::kD128:
    case SdpaDecodeFamily::kWgWide:
    case SdpaDecodeFamily::kGeneric:
      return true;
  }
  return false;
}

bool IsValidMoeKernelMode(MoeKernelMode mode) {
  switch (mode) {
    case MoeKernelMode::kAuto:
    case MoeKernelMode::kGrouped:
    case MoeKernelMode::kMpp:
      return true;
  }
  return false;
}

bool HasNoFcFields(const KernelTuningConfig& c) {
  return c.fc_variant == FcKernelVariant::kAuto &&
         c.fc_tiled_preset == FcTiledPreset::kAuto;
}

bool HasNoSdpaPrefillFields(const KernelTuningConfig& c) {
  return c.sdpa_prefill_family == SdpaPrefillFamily::kAuto &&
         c.sdpa_flash_threads == 0 && c.sdpa_flash_threads_per_row == 0 &&
         c.sdpa_flash_key_block == 0 && c.sdpa_flash_q_per_thread == 0;
}

bool HasNoSdpaDecodeFields(const KernelTuningConfig& c) {
  return c.sdpa_decode_family == SdpaDecodeFamily::kAuto &&
         c.sdpa_decode_splits == 0 && c.sdpa_decode_heads == 0;
}

bool HasNoMoeFields(const KernelTuningConfig& c) {
  return c.moe_mode == MoeKernelMode::kAuto && c.moe_wg_size == 0;
}

}  // namespace

KernelTuningKey KernelTuningKey::ForFullyConnected(
    uint32_t total_spatial, uint32_t out_channels, uint32_t in_channels,
    uint8_t weight_dtype, uint8_t activation_dtype, uint32_t block_size,
    uint8_t precision) {
  return KernelTuningKey{
      .op_kind = KernelTuningOpKind::kFullyConnected,
      .weight_dtype = weight_dtype,
      .activation_dtype = activation_dtype,
      .precision = precision,
      .block_size = block_size,
      .dim0 = total_spatial,
      .dim1 = out_channels,
      .dim2 = in_channels,
  };
}

KernelTuningKey KernelTuningKey::ForSdpaPrefill(uint32_t seq_len,
                                                uint32_t kv_len,
                                                uint32_t num_heads,
                                                uint32_t num_kv_heads,
                                                uint32_t head_dim,
                                                uint8_t dtype,
                                                uint8_t precision) {
  return KernelTuningKey{
      .op_kind = KernelTuningOpKind::kSdpaPrefill,
      .weight_dtype = dtype,
      .activation_dtype = dtype,
      .precision = precision,
      .dim0 = seq_len,
      .dim1 = kv_len,
      .dim2 = num_heads,
      .dim3 = num_kv_heads,
      .dim4 = head_dim,
  };
}

KernelTuningKey KernelTuningKey::ForSdpaDecode(uint32_t kv_len,
                                               uint32_t num_heads,
                                               uint32_t num_kv_heads,
                                               uint32_t head_dim, uint8_t dtype,
                                               uint8_t precision) {
  return KernelTuningKey{
      .op_kind = KernelTuningOpKind::kSdpaDecode,
      .weight_dtype = dtype,
      .activation_dtype = dtype,
      .precision = precision,
      .dim1 = kv_len,
      .dim2 = num_heads,
      .dim3 = num_kv_heads,
      .dim4 = head_dim,
  };
}

KernelTuningKey KernelTuningKey::ForGroupedMoe(
    uint32_t total_spatial, uint32_t num_experts, uint32_t out_channels,
    uint32_t in_channels, uint32_t top_k, uint8_t weight_dtype,
    uint8_t activation_dtype, uint32_t block_size, uint8_t precision) {
  return KernelTuningKey{
      .op_kind = KernelTuningOpKind::kGroupedMoe,
      .weight_dtype = weight_dtype,
      .activation_dtype = activation_dtype,
      .precision = precision,
      .block_size = block_size,
      .dim0 = total_spatial,
      .dim1 = num_experts,
      .dim2 = out_channels,
      .dim3 = in_channels,
      .dim4 = top_k,
  };
}

bool KernelTuningKey::IsValid() const {
  switch (op_kind) {
    case KernelTuningOpKind::kFullyConnected:
      return dim0 > 0 && dim1 > 0 && dim2 > 0 && dim3 == 0 && dim4 == 0;
    case KernelTuningOpKind::kSdpaPrefill:
      return block_size == 0 && weight_dtype == activation_dtype && dim0 > 0 &&
             dim1 > 0 && dim2 > 0 && dim3 > 0 && dim4 > 0;
    case KernelTuningOpKind::kSdpaDecode:
      return block_size == 0 && weight_dtype == activation_dtype && dim0 == 0 &&
             dim1 > 0 && dim2 > 0 && dim3 > 0 && dim4 > 0;
    case KernelTuningOpKind::kGroupedMoe:
      return dim0 > 0 && dim1 > 0 && dim2 > 0 && dim3 > 0 && dim4 > 0;
    case KernelTuningOpKind::kUnknown:
      return false;
  }
  return false;
}

bool KernelTuningConfig::IsValidFor(KernelTuningOpKind kind) const {
  if (!IsValidOpKind(kind) || !IsValidFcVariant(fc_variant) ||
      !IsValidFcTiledPreset(fc_tiled_preset) ||
      !IsValidSdpaPrefillFamily(sdpa_prefill_family) ||
      !IsValidSdpaDecodeFamily(sdpa_decode_family) ||
      !IsValidMoeKernelMode(moe_mode)) {
    return false;
  }

  switch (kind) {
    case KernelTuningOpKind::kFullyConnected:
      if (!HasNoSdpaPrefillFields(*this) || !HasNoSdpaDecodeFields(*this) ||
          !HasNoMoeFields(*this)) {
        return false;
      }
      if ((fc_variant == FcKernelVariant::kDefault ||
           fc_variant == FcKernelVariant::kHoisted) &&
          fc_tiled_preset != FcTiledPreset::kAuto) {
        return false;
      }
      return true;
    case KernelTuningOpKind::kSdpaPrefill: {
      if (!HasNoFcFields(*this) || !HasNoSdpaDecodeFields(*this) ||
          !HasNoMoeFields(*this)) {
        return false;
      }
      const bool any_flash =
          sdpa_flash_threads != 0 || sdpa_flash_threads_per_row != 0 ||
          sdpa_flash_key_block != 0 || sdpa_flash_q_per_thread != 0;
      if (!any_flash) return true;
      if (sdpa_prefill_family == SdpaPrefillFamily::kGemm ||
          sdpa_prefill_family == SdpaPrefillFamily::kFlash2) {
        return false;
      }
      const uint8_t qpt =
          sdpa_flash_q_per_thread == 0 ? 1 : sdpa_flash_q_per_thread;
      if (sdpa_flash_threads == 0 || sdpa_flash_threads > 1024 ||
          sdpa_flash_threads_per_row == 0 ||
          sdpa_flash_threads_per_row > 1024 || sdpa_flash_key_block == 0 ||
          sdpa_flash_key_block > 256 || qpt > 4 ||
          sdpa_flash_threads % sdpa_flash_threads_per_row != 0) {
        return false;
      }
      const uint32_t total_scores =
          static_cast<uint32_t>(sdpa_flash_key_block) * qpt;
      return total_scores % sdpa_flash_threads_per_row == 0 ||
             sdpa_flash_threads_per_row % total_scores == 0;
    }
    case KernelTuningOpKind::kSdpaDecode:
      if (!HasNoFcFields(*this) || !HasNoSdpaPrefillFields(*this) ||
          !HasNoMoeFields(*this)) {
        return false;
      }
      if (sdpa_decode_family == SdpaDecodeFamily::kGeneric &&
          (sdpa_decode_splits != 0 || sdpa_decode_heads != 0)) {
        return false;
      }
      return sdpa_decode_splits <= 256 && sdpa_decode_heads <= 8;
    case KernelTuningOpKind::kGroupedMoe:
      return HasNoFcFields(*this) && HasNoSdpaPrefillFields(*this) &&
             HasNoSdpaDecodeFields(*this) && moe_wg_size <= 1024;
    case KernelTuningOpKind::kUnknown:
      return false;
  }
  return false;
}

std::optional<KernelTuningConfig> KernelTuningTable::Lookup(
    const KernelTuningKey& key) const {
  if (auto it = entries_.find(key); it != entries_.end()) {
    return it->second;
  }
  return std::nullopt;
}

bool KernelTuningTable::Insert(const KernelTuningKey& key,
                               const KernelTuningConfig& config) {
  if (key.kernel_schema_version != kKernelTuningSchemaVersion) return false;
  if (!key.IsValid()) return false;
  if (!config.IsValidFor(key.op_kind)) return false;
  if (entries_.size() >= kMaxEntries && !entries_.contains(key)) return false;
  entries_[key] = config;
  return true;
}

}  // namespace litert::tensor
