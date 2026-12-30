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

#include "tensor/models/common/transformer_blocks.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/base/attributes.h"  // from @com_google_absl
#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/functional/any_invocable.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/strings/strip.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/internal/graph.h"
#include "tensor/internal/type_id.h"
#include "tensor/tensor.h"

namespace litert::tensor::models::common::transformer_blocks_internal {
namespace {

// Quantization shared by every weight of a fused projection. Scales follow
// the output channels (`quantized_dimension == 0`), the axis the weights are
// concatenated along.
struct FcQuantization {
  enum class Kind { kNone, kPerChannel, kBlockwise };
  Kind kind = Kind::kNone;
  int block_size = 0;
};

bool IsSupportedWeightType(Type type) {
  return type == Type::kFP32 || type == Type::kFP16 || type == Type::kI8 ||
         type == Type::kI4 || type == Type::kI2;
}

// Bytes of a dense buffer of `num_elements` values of a supported `type`.
size_t DenseByteSize(Type type, size_t num_elements) {
  switch (type) {
    case Type::kI2:
      return num_elements / 4;
    case Type::kI4:
      return num_elements / 2;
    case Type::kI8:
      return num_elements;
    case Type::kFP16:
      return num_elements * 2;
    default:
      return num_elements * 4;
  }
}

// The quantization of a `[*, in_dim]` weight if fusing supports it.
std::optional<FcQuantization> GetFcQuantization(
    const graph::TensorInformation& info, int in_dim) {
  FcQuantization quantization;
  if (info.quantization == nullptr) return quantization;
  if (auto per_channel =
          info.quantization->As<const PerChannelAffineQuantization>();
      per_channel.ok()) {
    if (per_channel->quantized_dimension != 0) return std::nullopt;
    quantization.kind = FcQuantization::Kind::kPerChannel;
    return quantization;
  }
  if (auto blockwise = info.quantization->As<const BlockwiseQuantization>();
      blockwise.ok()) {
    if (blockwise->quantized_dimension != 0 || blockwise->block_size <= 0 ||
        in_dim % blockwise->block_size != 0) {
      return std::nullopt;
    }
    quantization.kind = FcQuantization::Kind::kBlockwise;
    quantization.block_size = blockwise->block_size;
    return quantization;
  }
  return std::nullopt;
}

// Whether a `[out_dim, in_dim]` weight is quantized like `quantization`.
bool MatchesQuantization(const graph::TensorInformation& info,
                         const FcQuantization& quantization, int out_dim,
                         int in_dim) {
  switch (quantization.kind) {
    case FcQuantization::Kind::kNone:
      return info.quantization == nullptr;
    case FcQuantization::Kind::kPerChannel: {
      if (info.quantization == nullptr) return false;
      auto per_channel =
          info.quantization->As<const PerChannelAffineQuantization>();
      const size_t num_scales = static_cast<size_t>(out_dim);
      return per_channel.ok() && per_channel->quantized_dimension == 0 &&
             per_channel->scales.size() == num_scales &&
             per_channel->zero_points.Validate<float>(num_scales).ok();
    }
    case FcQuantization::Kind::kBlockwise: {
      if (info.quantization == nullptr) return false;
      auto blockwise = info.quantization->As<const BlockwiseQuantization>();
      if (!blockwise.ok() || blockwise->quantized_dimension != 0 ||
          blockwise->block_size != quantization.block_size) {
        return false;
      }
      if (info.buffer == nullptr && blockwise->IsMaterialized() &&
          blockwise->scales.empty()) {
        // Bufferless warm-cache stub without materialized block scales: accept
        // either symmetric zero points or a 1-element sentinel indicating
        // non-symmetric zero points in the persistent weight cache. Like
        // `FuseQuantization`, unmaterialized lazy quantizations (which also
        // report empty `scales`) are not stubs and are checked below.
        return blockwise->zero_points.IsSymmetric() ||
               blockwise->zero_points.Validate<float>(1).ok();
      }
      const size_t num_scales =
          static_cast<size_t>(out_dim) * (in_dim / quantization.block_size);
      if (blockwise->NumBlocks() != num_scales) {
        return false;
      }
      if (!blockwise->IsMaterialized()) {
        return !blockwise->HasIntegerZeroPoints();
      }
      bool valid = false;
      if (blockwise->WithMaterializedParams(
              [&](absl::Span<const float>, const ZeroPoints& zps) {
                valid = zps.Validate<float>(num_scales).ok();
              })) {
        return valid;
      }
      return !blockwise->HasIntegerZeroPoints();
    }
  }
  return false;
}

// The `QuantizationT` of every weight, or `std::nullopt` if a weight is
// quantized differently.
template <class QuantizationT>
std::optional<std::vector<const QuantizationT*>> GetQuantizations(
    absl::Span<const graph::TensorInformation* const> infos) {
  std::vector<const QuantizationT*> quantizations;
  quantizations.reserve(infos.size());
  for (const graph::TensorInformation* info : infos) {
    if (info->quantization == nullptr) return std::nullopt;
    auto quantization = info->quantization->As<const QuantizationT>();
    if (!quantization.ok()) return std::nullopt;
    quantizations.push_back(&*quantization);
  }
  return quantizations;
}

// Sets `zero_points` to every weight's zero points as `T` (integers or
// floats), expanding empty and scalar ones to one value per scale. Returns
// `false` if any weight's zero points cannot be represented as `T`.
template <class T, class QuantizationT>
bool ExpandZeroPoints(absl::Span<const QuantizationT* const> quantizations,
                      size_t num_scales, ZeroPoints* zero_points) {
  std::vector<T> expanded(num_scales);
  size_t offset = 0;
  for (const QuantizationT* quantization : quantizations) {
    const size_t n = quantization->scales.size();
    if (!quantization->zero_points
             .template CopyTo<T>(absl::MakeSpan(expanded).subspan(offset, n))
             .ok()) {
      return false;
    }
    offset += n;
  }
  *zero_points = ZeroPoints::From(std::move(expanded));
  return true;
}

// Appends the scales of every weight to `scales` and sets `zero_points` to
// their zero points, expanding empty and scalar ones. `zero_points` is left
// empty when all of them are zero, and holds floats if any weight has non-zero
// float zero points. Returns `false` if weights mix integer and float non-zero
// zero points.
template <class QuantizationT>
bool ConcatScalesAndZeroPoints(
    absl::Span<const QuantizationT* const> quantizations,
    std::vector<float>* scales, ZeroPoints* zero_points) {
  bool any_non_zero_int_zp = false;
  bool any_non_zero_float_zp = false;
  for (const QuantizationT* quantization : quantizations) {
    scales->insert(scales->end(), quantization->scales.begin(),
                   quantization->scales.end());
    if (!quantization->zero_points.IsSymmetric()) {
      (quantization->zero_points.template Data<float>().ok()
           ? any_non_zero_float_zp
           : any_non_zero_int_zp) = true;
    }
  }
  if (any_non_zero_int_zp && any_non_zero_float_zp) {
    return false;
  }
  if (any_non_zero_float_zp) {
    return ExpandZeroPoints<float>(quantizations, scales->size(), zero_points);
  }
  if (any_non_zero_int_zp) {
    return ExpandZeroPoints<int64_t>(quantizations, scales->size(),
                                     zero_points);
  }
  return true;
}

// Appends `count` unit scales, and zero zero points unless all the zero points
// are implicitly zero (`zero_points` is empty), for zero padding rows.
void PadScalesAndZeroPoints(size_t count, std::vector<float>* scales,
                            ZeroPoints* zero_points) {
  scales->insert(scales->end(), count, 1.0f);
  zero_points->Visit([count, zero_points](const auto& values) {
    if (values.empty()) {
      return;
    }
    std::decay_t<decltype(values)> padded(values.begin(), values.end());
    padded.insert(padded.end(), count, 0);
    *zero_points = ZeroPoints::From(std::move(padded));
  });
}

// The quantization of the fused `[sum(O_k) + num_pad_rows, in_dim]` weight
// (`nullptr` when unquantized), or `std::nullopt` if a weight is not quantized
// like `quantization`.
std::optional<std::shared_ptr<Quantization>> FuseQuantization(
    const FcQuantization& quantization,
    absl::Span<const graph::TensorInformation* const> infos, int in_dim,
    int num_pad_rows) {
  std::vector<float> scales;
  ZeroPoints zero_points;
  switch (quantization.kind) {
    case FcQuantization::Kind::kNone:
      return std::shared_ptr<Quantization>(nullptr);
    case FcQuantization::Kind::kPerChannel: {
      const std::optional<std::vector<const PerChannelAffineQuantization*>>
          per_channel = GetQuantizations<PerChannelAffineQuantization>(infos);
      if (!per_channel.has_value()) {
        return std::nullopt;
      }
      if (!ConcatScalesAndZeroPoints<PerChannelAffineQuantization>(
              *per_channel, &scales, &zero_points)) {
        return std::nullopt;
      }
      PadScalesAndZeroPoints(static_cast<size_t>(num_pad_rows), &scales,
                             &zero_points);
      return std::make_shared<PerChannelAffineQuantization>(
          std::move(scales), std::move(zero_points),
          /*quantized_dimension=*/0);
    }
    case FcQuantization::Kind::kBlockwise: {
      const std::optional<std::vector<const BlockwiseQuantization*>>
          blockwise = GetQuantizations<BlockwiseQuantization>(infos);
      if (!blockwise.has_value()) {
        return std::nullopt;
      }
      // Bufferless warm-cache stubs carry materialized but empty block scales
      // (unmaterialized lazy quantizations also report empty `scales`, so only
      // materialized ones count as stubs).
      bool any_empty_scales = false;
      bool all_empty_scales = true;
      bool any_non_zero_float_zp = false;
      bool any_non_zero_int_zp = false;
      // Stub zero points are either a preserved uniform integer zero point
      // (e.g. 8) or a non-uniform `1` marker; keep a value shared by every
      // component (padding rows have zero point 0).
      std::optional<int32_t> uniform_zp;
      bool zp_uniform = true;
      for (const BlockwiseQuantization* bw : *blockwise) {
        if (bw->IsMaterialized() && bw->scales.empty()) {
          any_empty_scales = true;
          int32_t component_zp = 0;
          if (!bw->zero_points.IsSymmetric()) {
            if (bw->zero_points.Data<float>().ok()) {
              any_non_zero_float_zp = true;
            } else {
              any_non_zero_int_zp = true;
            }
            const absl::StatusOr<int32_t> scalar =
                bw->zero_points.Scalar<int32_t>();
            if (scalar.ok()) {
              component_zp = *scalar;
            } else {
              zp_uniform = false;
            }
          }
          if (uniform_zp.has_value() && *uniform_zp != component_zp) {
            zp_uniform = false;
          }
          uniform_zp = component_zp;
        } else {
          all_empty_scales = false;
        }
      }
      if (any_empty_scales) {
        if (!all_empty_scales ||
            (any_non_zero_float_zp && any_non_zero_int_zp)) {
          return std::nullopt;
        }
        const int32_t marker =
            zp_uniform && uniform_zp.has_value() &&
                    (num_pad_rows == 0 || *uniform_zp == 0)
                ? *uniform_zp
                : 1;
        if (any_non_zero_float_zp) {
          zero_points =
              ZeroPoints::Float(std::vector<float>{static_cast<float>(marker)});
        } else if (any_non_zero_int_zp) {
          zero_points = ZeroPoints::From(std::vector<int64_t>{marker});
        }
        return std::make_shared<BlockwiseQuantization>(
            std::vector<float>{}, std::move(zero_points),
            quantization.block_size, /*quantized_dimension=*/0);
      }
      bool all_pre_sanitized = true;
      for (const BlockwiseQuantization* bwq : *blockwise) {
        bwq->EnsureMaterialized();
        all_pre_sanitized = all_pre_sanitized && bwq->IsPreSanitized();
      }
      if (!ConcatScalesAndZeroPoints<BlockwiseQuantization>(*blockwise, &scales,
                                                            &zero_points)) {
        return std::nullopt;
      }
      PadScalesAndZeroPoints(static_cast<size_t>(num_pad_rows) *
                                 (in_dim / quantization.block_size),
                             &scales, &zero_points);
      auto out_bq = std::make_shared<BlockwiseQuantization>(
          std::move(scales), std::move(zero_points), quantization.block_size,
          /*quantized_dimension=*/0);
      out_bq->SetPreSanitized(all_pre_sanitized);
      return out_bq;
    }
  }
  return std::nullopt;
}

// Deferred concatenation buffer for lazy blockwise-quantized projections
// (`{q_proj, k_proj, v_proj}`, `{gate_proj, up_proj}`, `{in_proj_qkv, ...}`).
// Unpacks each lazy sibling directly into its destination slice of a single
// `OwningCpuBuffer` on first `Lock()`, avoiding intermediate per-sibling CPU
// allocations and avoiding any unpacking on warm disk-cache hits.
class LazyConcatBuffer final : public Buffer {
 public:
  struct Part {
    std::shared_ptr<Buffer> buffer;
    std::shared_ptr<BlockwiseQuantization> bq;
    int out_dim = 0;
    size_t byte_size = 0;
    size_t num_blocks = 0;
  };

  LazyConcatBuffer(Type type, int in_dim, int total_out_dim, int fused_out_dim,
                   int block_size, size_t total_bytes, size_t fused_bytes,
                   std::vector<Part> parts)
      : type_(type),
        in_dim_(in_dim),
        total_out_dim_(total_out_dim),
        fused_out_dim_(fused_out_dim),
        block_size_(block_size),
        total_bytes_(total_bytes),
        fused_bytes_(fused_bytes),
        parts_(std::move(parts)) {
    const size_t blocks_per_row = static_cast<size_t>(in_dim_ / block_size_);
    total_blocks_ = static_cast<size_t>(fused_out_dim_) * blocks_per_row;
    pad_blocks_ =
        static_cast<size_t>(fused_out_dim_ - total_out_dim_) * blocks_per_row;
    for (const Part& p : parts_) {
      may_have_fzp_ = may_have_fzp_ || p.bq->MayHaveFloatZeroPoints();
    }
  }

  static internal::TypeId TypeId() {
    return internal::TypeId::Get<LazyConcatBuffer>();
  }
  internal::TypeId GetTypeId() const override { return TypeId(); }
  bool IsA(internal::TypeId id) const override { return id == TypeId(); }

  void BindQuantization(std::weak_ptr<BlockwiseQuantization> bq) {
    weak_bq_ = std::move(bq);
  }

  size_t total_blocks() const { return total_blocks_; }
  bool may_have_fzp() const { return may_have_fzp_; }

  bool IsMaterialized() const override {
    return materialized_.load(std::memory_order_acquire);
  }

  absl::StatusOr<size_t> ByteSize() const override { return fused_bytes_; }

  bool HasDeterministicRawHash() const override {
    for (const Part& p : parts_) {
      if (!p.buffer->HasDeterministicRawHash() &&
          !p.buffer->IsA(OwningCpuBuffer::TypeId())) {
        return false;
      }
    }
    return true;
  }

  void HashDeterministicContent(void (*mix_fn)(uint64_t*, const std::byte*,
                                               size_t),
                                uint64_t* state) const override {
    if (mix_fn == nullptr || state == nullptr) return;
    struct Header {
      int32_t tag;
      int32_t type;
      int32_t in_dim;
      int32_t total_out_dim;
      int32_t fused_out_dim;
      int32_t block_size;
      uint64_t num_parts;
    } hdr{0x4C5A4342,
          static_cast<int32_t>(type_),
          in_dim_,
          total_out_dim_,
          fused_out_dim_,
          block_size_,
          static_cast<uint64_t>(parts_.size())};
    mix_fn(state, reinterpret_cast<const std::byte*>(&hdr), sizeof(hdr));
    for (const Part& p : parts_) {
      const int32_t part_out = p.out_dim;
      mix_fn(state, reinterpret_cast<const std::byte*>(&part_out),
             sizeof(part_out));
      if (p.buffer->HasDeterministicRawHash()) {
        p.buffer->HashDeterministicContent(mix_fn, state);
      } else {
        LockedBufferSpan<const std::byte> locked = p.buffer->Lock();
        mix_fn(state, locked.data(), locked.size());
        p.bq->EnsureMaterialized();
        p.bq->WithMaterializedParams([&](absl::Span<const float> scales,
                                         const ZeroPoints& zero_points) {
          auto mix_scalar = [&](const auto& value) {
            mix_fn(state, reinterpret_cast<const std::byte*>(&value),
                   sizeof(value));
          };
          auto mix_zero_points = [&](uint8_t tag, const void* data,
                                     uint64_t count, size_t elem_bytes) {
            mix_scalar(tag);
            mix_scalar(count);
            if (count > 0) {
              mix_fn(state, static_cast<const std::byte*>(data),
                     count * elem_bytes);
            }
          };
          const uint64_t scale_count = scales.size();
          mix_scalar(scale_count);
          if (!scales.empty()) {
            mix_fn(state, reinterpret_cast<const std::byte*>(scales.data()),
                   scales.size() * sizeof(float));
          }
          if (auto fzps = zero_points.Data<float>();
              fzps.ok() && !fzps->empty()) {
            mix_zero_points(/*tag=*/1, fzps->data(), fzps->size(),
                            sizeof(float));
          } else if (auto izps = zero_points.Data<int64_t>();
                     izps.ok() && !izps->empty()) {
            mix_zero_points(/*tag=*/2, izps->data(), izps->size(),
                            sizeof(int64_t));
          } else {
            mix_zero_points(/*tag=*/0, /*data=*/nullptr, /*count=*/0,
                            /*elem_bytes=*/0);
          }
        });
      }
    }
  }

  bool TryReadRowAsFp32(int row, absl::Span<float> out) const override {
    if (row < 0 || row >= fused_out_dim_ ||
        out.size() != static_cast<size_t>(in_dim_)) {
      return false;
    }
    if (row >= total_out_dim_) {
      std::fill(out.begin(), out.end(), 0.0f);
      return true;
    }
    int cur = 0;
    for (const Part& p : parts_) {
      if (row < cur + p.out_dim) {
        return p.buffer->TryReadRowAsFp32(row - cur, out);
      }
      cur += p.out_dim;
    }
    return false;
  }

  LockedBufferSpan<const std::byte> Lock() override {
    std::shared_ptr<OwningCpuBuffer> buf =
        EnsureMaterializedInternal(/*out_params=*/nullptr,
                                   /*export_params=*/false);
    if (buf == nullptr) {
      return LockedBufferSpan<const std::byte>::Empty();
    }
    return buf->Lock();
  }

  BlockwiseQuantization::MaterializedBlockwiseParams
  EnsureMaterializedAndReturnParams() {
    BlockwiseQuantization::MaterializedBlockwiseParams params;
    (void)EnsureMaterializedInternal(&params, /*export_params=*/true);
    return params;
  }

  void ReleaseMaterializedData() override {
    {
      absl::MutexLock lock(mu_);
      materialized_.store(false, std::memory_order_release);
      buffer_.reset();
      if (auto bq = weak_bq_.lock()) {
        bq->ReleaseMaterializedData();
      }
    }
    for (const Part& p : parts_) {
      p.buffer->ReleaseMaterializedData();
    }
  }

  void AppendConstituentBuffers(
      std::vector<const Buffer*>* out) const override {
    if (out == nullptr) return;
    for (const Part& p : parts_) {
      if (p.buffer != nullptr) {
        out->push_back(p.buffer.get());
        p.buffer->AppendConstituentBuffers(out);
      }
    }
  }

  bool SupportsConcatMemoization() const override { return true; }

 private:
  bool UnpackPartsInto(absl::Span<std::byte> dst_bytes_all,
                       std::vector<float>& out_scales,
                       std::vector<float>& out_fzps) const {
    out_scales.resize(total_blocks_);
    if (may_have_fzp_) {
      out_fzps.assign(total_blocks_, 0.0f);
    } else {
      out_fzps.clear();
    }

    size_t byte_off = 0;
    size_t blk_off = 0;
    for (const Part& p : parts_) {
      absl::Span<std::byte> dst_bytes =
          dst_bytes_all.subspan(byte_off, p.byte_size);
      absl::Span<float> dst_scales(out_scales.data() + blk_off, p.num_blocks);
      absl::Span<float> dst_fzps =
          (may_have_fzp_ && p.bq->MayHaveFloatZeroPoints())
              ? absl::Span<float>(out_fzps.data() + blk_off, p.num_blocks)
              : absl::Span<float>();
      if (!p.buffer->TryUnpackQuantizedInto(dst_bytes, dst_scales, dst_fzps)) {
        LockedBufferSpan<const std::byte> src = p.buffer->Lock();
        if (src.size() != p.byte_size) return false;
        std::memcpy(dst_bytes.data(), src.data(), p.byte_size);
        p.bq->EnsureMaterialized();
        bool ok = false;
        p.bq->WithMaterializedParams([&](absl::Span<const float> scales,
                                         const ZeroPoints& zero_points) {
          if (scales.size() != p.num_blocks) return;
          std::copy_n(scales.data(), p.num_blocks, dst_scales.data());
          if (may_have_fzp_) {
            zero_points
                .CopyTo<float>(
                    absl::MakeSpan(out_fzps).subspan(blk_off, p.num_blocks))
                .IgnoreError();
          }
          ok = true;
        });
        if (!ok) return false;
      }
      byte_off += p.byte_size;
      blk_off += p.num_blocks;
    }
    if (fused_bytes_ > total_bytes_) {
      std::memset(dst_bytes_all.data() + total_bytes_, 0,
                  fused_bytes_ - total_bytes_);
    }
    if (pad_blocks_ > 0) {
      std::fill_n(out_scales.data() + blk_off, pad_blocks_, 1.0f);
    }
    if (may_have_fzp_) {
      const bool any_non_zero = std::any_of(out_fzps.begin(), out_fzps.end(),
                                            [](float z) { return z != 0.0f; });
      if (!any_non_zero) {
        out_fzps.clear();
      }
    }
    return true;
  }

  std::shared_ptr<OwningCpuBuffer> EnsureMaterializedInternal(
      BlockwiseQuantization::MaterializedBlockwiseParams* out_params,
      bool export_params) {
    if (materialized_.load(std::memory_order_acquire) && !export_params) {
      absl::MutexLock lock(mu_);
      if (buffer_ != nullptr) return buffer_;
    }

    absl::MutexLock lock(mu_);
    if (buffer_ == nullptr) {
      const size_t fused_elems =
          static_cast<size_t>(fused_out_dim_) * static_cast<size_t>(in_dim_);
      std::shared_ptr<OwningCpuBuffer> dst_buf =
          OwningCpuBuffer::AllocateAs(type_, fused_elems);
      if (dst_buf == nullptr || dst_buf->size() != fused_bytes_) {
        return nullptr;
      }
      std::vector<float> scales_for_bq;
      std::vector<float> fzps_for_bq;
      if (!UnpackPartsInto(absl::MakeSpan(dst_buf->data(), fused_bytes_),
                           scales_for_bq, fzps_for_bq)) {
        return nullptr;
      }
      buffer_ = std::move(dst_buf);
      materialized_.store(true, std::memory_order_release);
      if (export_params && out_params != nullptr) {
        out_params->scales = std::move(scales_for_bq);
        out_params->float_zero_points = std::move(fzps_for_bq);
      } else if (auto bq = weak_bq_.lock()) {
        // Populate `bq` under `mu_` so a concurrent
        // `ReleaseMaterializedData()` cannot interleave and lose its reset.
        bq->SetMaterializedParams(std::move(scales_for_bq),
                                  std::move(fzps_for_bq));
      }
      return buffer_;
    }

    if (export_params && out_params != nullptr) {
      bool copied = false;
      if (auto bq = weak_bq_.lock()) {
        bq->WithMaterializedParams([&](absl::Span<const float> scales,
                                       const ZeroPoints& zero_points) {
          if (scales.size() != total_blocks_) return;
          out_params->scales.assign(scales.begin(), scales.end());
          if (zero_points.IsSymmetric()) {
            out_params->float_zero_points.clear();
          } else {
            out_params->float_zero_points =
                zero_points.CopyAs<float>(total_blocks_)
                    .value_or(std::vector<float>{});
          }
          copied = true;
        });
      }
      if (!copied) {
        std::vector<std::byte> scratch(fused_bytes_);
        std::vector<float> tmp_scales;
        std::vector<float> tmp_fzps;
        if (UnpackPartsInto(absl::MakeSpan(scratch), tmp_scales, tmp_fzps)) {
          out_params->scales = std::move(tmp_scales);
          out_params->float_zero_points = std::move(tmp_fzps);
        }
      }
    }
    return buffer_;
  }

  Type type_ = Type::kUnknown;
  int in_dim_ = 0;
  int total_out_dim_ = 0;
  int fused_out_dim_ = 0;
  int block_size_ = 0;
  size_t total_bytes_ = 0;
  size_t fused_bytes_ = 0;
  size_t total_blocks_ = 0;
  size_t pad_blocks_ = 0;
  bool may_have_fzp_ = false;
  std::vector<Part> parts_;
  std::weak_ptr<BlockwiseQuantization> weak_bq_;

  mutable absl::Mutex mu_;
  std::shared_ptr<OwningCpuBuffer> buffer_ ABSL_GUARDED_BY(mu_);
  std::atomic<bool> materialized_{false};
};

// Weak-reference memoization cache for axis-0 concatenated (fused)
// FullyConnected weight matrices so multi-pass graph compilation (`prefill_64`,
// `prefill_1024`, `decode_1`) reuses the exact same fused `Buffer` and
// `Quantization` instances without duplicating CPU buffers, symmetric fallback
// caches, or backend weight-cache entries. Entries are keyed by `fused_name`
// and expired weak references are swept on insert in amortized O(1) time so
// capacity stays proportional to live fused weights without a hard cap.
class FusedFcWeightCache {
 public:
  struct PartRef {
    std::weak_ptr<Buffer> buffer;
    std::weak_ptr<Quantization> quantization;
    bool has_quantization = false;
    int out_dim = 0;
  };

  struct Entry {
    int out_dim_multiple = 0;
    Type type = Type::kUnknown;
    int in_dim = 0;
    std::vector<PartRef> parts;
    int fused_out_dim = 0;
    std::weak_ptr<Buffer> fused_buffer;
    std::weak_ptr<Quantization> fused_quantization;
    bool has_fused_quantization = false;
  };

  static bool IsSafeForMemo(
      absl::Span<const graph::TensorInformation* const> infos) {
    for (const graph::TensorInformation* info : infos) {
      if (info->buffer == nullptr) return false;
      // Only memoize buffers that explicitly opt into stable identity keying
      // (never non-owning `SpanCpuBuffer`s or lazy wrappers around them).
      if (!info->buffer->SupportsConcatMemoization()) {
        return false;
      }
    }
    return true;
  }

  std::optional<TensorInit> Lookup(
      int out_dim_multiple, Type type, int in_dim, absl::string_view fused_name,
      absl::Span<const graph::TensorInformation* const> infos) {
    absl::MutexLock lock(mu_);
    auto it = entries_by_name_.find(fused_name);
    if (it == entries_by_name_.end()) return std::nullopt;
    for (const Entry& e : it->second) {
      if (e.out_dim_multiple != out_dim_multiple || e.type != type ||
          e.in_dim != in_dim || e.parts.size() != infos.size()) {
        continue;
      }
      auto fbuf = e.fused_buffer.lock();
      if (fbuf == nullptr) continue;
      std::shared_ptr<Quantization> fquant;
      if (e.has_fused_quantization) {
        fquant = e.fused_quantization.lock();
        if (fquant == nullptr) continue;
      }
      bool match = true;
      for (size_t i = 0; i < infos.size(); ++i) {
        if (e.parts[i].out_dim != infos[i]->shape[0] ||
            e.parts[i].has_quantization !=
                (infos[i]->quantization != nullptr)) {
          match = false;
          break;
        }
        auto pbuf = e.parts[i].buffer.lock();
        if (pbuf == nullptr || pbuf.get() != infos[i]->buffer.get()) {
          match = false;
          break;
        }
        if (e.parts[i].has_quantization) {
          auto pq = e.parts[i].quantization.lock();
          if (pq == nullptr || pq.get() != infos[i]->quantization.get()) {
            match = false;
            break;
          }
        }
      }
      if (match) {
        return TensorInit{.name = it->first,
                          .type = e.type,
                          .shape = {e.fused_out_dim, e.in_dim},
                          .buffer = std::move(fbuf),
                          .quantization = std::move(fquant)};
      }
    }
    return std::nullopt;
  }

  void Insert(int out_dim_multiple, Type type, int in_dim,
              absl::Span<const graph::TensorInformation* const> infos,
              const std::string& fused_name, int fused_out_dim,
              const std::shared_ptr<Buffer>& fused_buffer,
              const std::shared_ptr<Quantization>& fused_quantization) {
    Entry entry;
    entry.out_dim_multiple = out_dim_multiple;
    entry.type = type;
    entry.in_dim = in_dim;
    entry.parts.reserve(infos.size());
    for (const graph::TensorInformation* info : infos) {
      entry.parts.push_back(PartRef{
          .buffer = info->buffer,
          .quantization = info->quantization,
          .has_quantization = info->quantization != nullptr,
          .out_dim = info->shape[0],
      });
    }
    entry.fused_out_dim = fused_out_dim;
    entry.fused_buffer = fused_buffer;
    entry.fused_quantization = fused_quantization;
    entry.has_fused_quantization = fused_quantization != nullptr;

    absl::MutexLock lock(mu_);
    // Amortize expired weak-reference sweeps so N distinct live inserts stay
    // O(N) total while keeping retained entries within max(2 * live, 64).
    if (total_entries_ >= next_sweep_entries_) {
      total_entries_ = 0;
      for (auto it = entries_by_name_.begin(); it != entries_by_name_.end();) {
        std::vector<Entry>& bucket = it->second;
        bucket.erase(
            std::remove_if(bucket.begin(), bucket.end(), IsEntryExpired),
            bucket.end());
        if (bucket.empty()) {
          entries_by_name_.erase(it++);
        } else {
          total_entries_ += bucket.size();
          ++it;
        }
      }
      next_sweep_entries_ = std::max(total_entries_ * 2, kMinSweepEntries);
    }
    entries_by_name_[fused_name].push_back(std::move(entry));
    ++total_entries_;
  }

 private:
  static bool IsEntryExpired(const Entry& e) {
    if (e.fused_buffer.expired()) return true;
    if (e.has_fused_quantization && e.fused_quantization.expired()) return true;
    for (const PartRef& p : e.parts) {
      if (p.buffer.expired()) return true;
      if (p.has_quantization && p.quantization.expired()) return true;
    }
    return false;
  }

  static constexpr size_t kMinSweepEntries = 64;

  absl::Mutex mu_;
  absl::flat_hash_map<std::string, std::vector<Entry>> entries_by_name_
      ABSL_GUARDED_BY(mu_);
  size_t total_entries_ ABSL_GUARDED_BY(mu_) = 0;
  size_t next_sweep_entries_ ABSL_GUARDED_BY(mu_) = kMinSweepEntries;
};

FusedFcWeightCache& GetFusedFcWeightCache() {
  static FusedFcWeightCache* const cache = new FusedFcWeightCache();
  return *cache;
}

// Zero-copy view of the bytes `[offset, offset + size)` of `parent` (row
// blocks of a constant weight, see `SplitConstantFcWeightRows`). Keeps
// `parent` alive and locked while a span is in use. Never releases the
// parent's data: the parent (e.g. a tied embedding table) usually has other
// readers.
class RowSliceBuffer final : public Buffer {
 public:
  RowSliceBuffer(std::shared_ptr<Buffer> parent, size_t offset, size_t size)
      : parent_(std::move(parent)), offset_(offset), size_(size) {}

  static internal::TypeId TypeId() {
    return internal::TypeId::Get<RowSliceBuffer>();
  }
  internal::TypeId GetTypeId() const override { return TypeId(); }
  bool IsA(internal::TypeId id) const override { return id == TypeId(); }

  absl::StatusOr<size_t> ByteSize() const override { return size_; }

  LockedBufferSpan<const std::byte> Lock() override {
    auto parent_lock =
        std::make_shared<LockedBufferSpan<const std::byte>>(parent_->Lock());
    if (parent_lock->data() == nullptr ||
        parent_lock->size() < offset_ + size_) {
      return LockedBufferSpan<const std::byte>::Empty();
    }
    const std::byte* data = parent_lock->data() + offset_;
    return LockedBufferSpan<const std::byte>::Aliasing(std::move(parent_lock),
                                                       data, size_);
  }

  bool SupportsConcatMemoization() const override {
    return parent_->SupportsConcatMemoization();
  }

 private:
  std::shared_ptr<Buffer> parent_;
  size_t offset_;
  size_t size_;
};

}  // namespace

std::optional<ZeroPoints> SliceZeroPoints(const ZeroPoints& zero_points,
                                          size_t total,
                                          absl::Span<const size_t> starts,
                                          size_t count) {
  return zero_points.Visit(
      [&](const auto& zps) -> std::optional<ZeroPoints> {
        if (zps.size() <= 1) {
          return zero_points;
        }
        if (zps.size() != total) {
          return std::nullopt;
        }
        std::decay_t<decltype(zps)> sliced;
        sliced.reserve(starts.size() * count);
        for (const size_t start : starts) {
          if (start > total || count > total - start) {
            return std::nullopt;
          }
          sliced.insert(sliced.end(), zps.begin() + start,
                        zps.begin() + start + count);
        }
        return ZeroPoints::From(std::move(sliced));
      });
}

std::vector<TensorInit> SplitConstantFcWeightRows(
    const graph::TensorInformation& info, int num_shards, int row_alignment) {
  if (info.buffer == nullptr || info.shape.size() != 2 || num_shards <= 1 ||
      row_alignment <= 0 || !IsSupportedWeightType(info.type)) {
    return {};
  }
  const int rows = info.shape[0];
  const int cols = info.shape[1];
  // Sub-byte rows must start on byte boundaries.
  if (rows <= 0 || cols <= 0 || cols % 4 != 0) return {};
  const PerChannelAffineQuantization* pcq = nullptr;
  if (info.quantization != nullptr) {
    absl::StatusOr<const PerChannelAffineQuantization&> per_channel =
        info.quantization->As<const PerChannelAffineQuantization>();
    if (!per_channel.ok() || per_channel->quantized_dimension != 0 ||
        (per_channel->scales.size() != 1 &&
         per_channel->scales.size() != static_cast<size_t>(rows))) {
      return {};
    }
    pcq = &*per_channel;
  }
  const size_t row_bytes = DenseByteSize(info.type, static_cast<size_t>(cols));
  const absl::StatusOr<size_t> total_bytes = info.buffer->ByteSize();
  if (!total_bytes.ok() ||
      *total_bytes != row_bytes * static_cast<size_t>(rows)) {
    return {};
  }
  const int64_t min_rows =
      (static_cast<int64_t>(rows) + num_shards - 1) / num_shards;
  const int64_t aligned =
      (min_rows + row_alignment - 1) / row_alignment * row_alignment;
  if (aligned <= 0 || aligned >= rows) return {};
  const int shard_rows = static_cast<int>(aligned);

  std::vector<TensorInit> shards;
  for (int begin = 0, index = 0; begin < rows; begin += shard_rows, ++index) {
    const int count = std::min(shard_rows, rows - begin);
    std::shared_ptr<Quantization> quantization;
    if (pcq != nullptr) {
      std::vector<float> scales =
          pcq->scales.size() == 1
              ? pcq->scales
              : std::vector<float>(pcq->scales.begin() + begin,
                                   pcq->scales.begin() + begin + count);
      const size_t start = static_cast<size_t>(begin);
      std::optional<ZeroPoints> zero_points =
          SliceZeroPoints(pcq->zero_points, static_cast<size_t>(rows),
                          absl::MakeConstSpan(&start, 1),
                          static_cast<size_t>(count));
      if (!zero_points.has_value()) return {};
      quantization = std::make_shared<PerChannelAffineQuantization>(
          std::move(scales), *std::move(zero_points),
          /*quantized_dimension=*/0);
    }
    shards.push_back(TensorInit{
        .name = info.name.empty() ? std::string()
                                  : absl::StrCat(info.name, "#rowblock", index),
        .type = info.type,
        .shape = {count, cols},
        .buffer = std::make_shared<RowSliceBuffer>(
            info.buffer, static_cast<size_t>(begin) * row_bytes,
            static_cast<size_t>(count) * row_bytes),
        .quantization = std::move(quantization),
    });
  }
  return shards;
}

int DefaultCpuLmHeadShards() {
  static const int shards = [] {
    if (const char* env = std::getenv("LRT_LM_HEAD_SHARDS");
        env != nullptr && env[0] != '\0') {
      int parsed = 0;
      if (absl::SimpleAtoi(env, &parsed) && parsed >= 1) return parsed;
    }
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__ANDROID__)
    // Desktop x86 hosts pack the large tied lm_head serially on one core;
    // splitting it lets XNNPACK pack the row blocks in parallel.
    return 8;
#else
    // Arm phones and Apple silicon measured no init gain and slightly slower
    // E4B decode with sharding, so keep a single FullyConnected there.
    return 1;
#endif
  }();
  return shards;
}

bool IsZeroPaddingComponent(absl::string_view part) {
  if (!absl::ConsumePrefix(&part, "zeros") || part.empty()) return false;
  for (char c : part) {
    if (c < '0' || c > '9') return false;
  }
  return true;
}

std::optional<TensorInit> ConcatConstantFcWeights(
    absl::Span<const graph::Tensor> weights, int out_dim_multiple) {
  if (weights.size() < 2 || out_dim_multiple <= 0 ||
      (out_dim_multiple != 1 && out_dim_multiple % 4 != 0)) {
    return std::nullopt;
  }
  std::vector<const graph::TensorInformation*> infos;
  infos.reserve(weights.size());
  for (const graph::Tensor& weight : weights) {
    auto info = graph::GetInfo(weight);
    if (!info.ok()) return std::nullopt;
    infos.push_back(&*info);
  }

  const graph::TensorInformation& first = *infos[0];
  if (first.shape.size() != 2 || !IsSupportedWeightType(first.type)) {
    return std::nullopt;
  }
  const bool all_bufferless = (first.buffer == nullptr);
  if (all_bufferless) {
    for (const graph::Tensor& weight : weights) {
      if (weight.group == nullptr || weight.group->producer != nullptr) {
        return std::nullopt;
      }
    }
  }
  const Type type = first.type;
  const int in_dim = first.shape[1];
  if (in_dim <= 0 || in_dim % 4 != 0) return std::nullopt;
  const std::optional<FcQuantization> quantization =
      GetFcQuantization(first, in_dim);
  if (!quantization.has_value()) return std::nullopt;

  int total_out_dim = 0;
  size_t total_bytes = 0;
  std::string fused_name;
  for (const graph::TensorInformation* info : infos) {
    if ((info->buffer == nullptr) != all_bufferless ||
        (all_bufferless && info->name.empty()) || info->shape.size() != 2 ||
        info->shape[1] != in_dim || info->shape[0] <= 0 ||
        info->shape[0] % 4 != 0 || info->type != type) {
      return std::nullopt;
    }
    const int out_dim = info->shape[0];
    if (!MatchesQuantization(*info, *quantization, out_dim, in_dim)) {
      return std::nullopt;
    }
    const size_t num_bytes =
        DenseByteSize(type, static_cast<size_t>(out_dim) * in_dim);
    if (!all_bufferless) {
      auto byte_size = info->buffer->ByteSize();
      if (!byte_size.ok() || *byte_size != num_bytes) return std::nullopt;
    }
    total_out_dim += out_dim;
    total_bytes += num_bytes;
    if (!info->name.empty()) {
      if (!fused_name.empty()) absl::StrAppend(&fused_name, "+");
      absl::StrAppend(&fused_name, info->name);
    }
  }

  // Zero rows after all the weights, up to a multiple of `out_dim_multiple`.
  const int num_pad_rows =
      (out_dim_multiple - total_out_dim % out_dim_multiple) % out_dim_multiple;
  if (num_pad_rows > 0) absl::StrAppend(&fused_name, "+zeros", num_pad_rows);
  const int fused_out_dim = total_out_dim + num_pad_rows;
  if (all_bufferless) {
    if (!BufferlessFcFusionFilter::AllowsFusedStub(fused_name)) {
      return std::nullopt;
    }
    std::optional<std::shared_ptr<Quantization>> fused_quantization =
        FuseQuantization(*quantization, infos, in_dim, num_pad_rows);
    if (!fused_quantization.has_value()) return std::nullopt;
    return TensorInit{.name = std::move(fused_name),
                      .type = type,
                      .shape = {fused_out_dim, in_dim},
                      .buffer = nullptr,
                      .quantization = *std::move(fused_quantization)};
  }
  const size_t fused_num_elements = static_cast<size_t>(fused_out_dim) * in_dim;
  const size_t fused_bytes = DenseByteSize(type, fused_num_elements);

  const bool can_memoize = FusedFcWeightCache::IsSafeForMemo(infos);
  if (can_memoize) {
    if (std::optional<TensorInit> cached = GetFusedFcWeightCache().Lookup(
            out_dim_multiple, type, in_dim, fused_name, infos);
        cached.has_value()) {
      return cached;
    }
  }

  // Deferred zero-copy fusion when concatenating blockwise-quantized weights
  // with at least one unmaterialized lazy matrix and no integer zero-points.
  if (quantization->kind == FcQuantization::Kind::kBlockwise) {
    bool any_lazy = false;
    bool can_use_lazy_concat = true;
    bool all_pre_sanitized = true;
    std::vector<LazyConcatBuffer::Part> lazy_parts;
    lazy_parts.reserve(infos.size());
    for (const graph::TensorInformation* info : infos) {
      absl::StatusOr<const BlockwiseQuantization&> bq =
          info->quantization->As<BlockwiseQuantization>();
      if (!bq.ok() || bq->HasIntegerZeroPoints()) {
        can_use_lazy_concat = false;
        break;
      }
      if (!info->buffer->IsMaterialized() || !bq->IsMaterialized()) {
        any_lazy = true;
      }
      all_pre_sanitized = all_pre_sanitized && bq->IsPreSanitized();
      const int out_dim = info->shape[0];
      const size_t part_bytes =
          DenseByteSize(type, static_cast<size_t>(out_dim) * in_dim);
      const size_t part_blocks =
          static_cast<size_t>(out_dim) *
          static_cast<size_t>(in_dim / quantization->block_size);
      lazy_parts.push_back(LazyConcatBuffer::Part{
          .buffer = info->buffer,
          .bq = std::static_pointer_cast<BlockwiseQuantization>(
              info->quantization),
          .out_dim = out_dim,
          .byte_size = part_bytes,
          .num_blocks = part_blocks,
      });
    }
    if (any_lazy && can_use_lazy_concat) {
      auto lazy_buf = std::make_shared<LazyConcatBuffer>(
          type, in_dim, total_out_dim, fused_out_dim, quantization->block_size,
          total_bytes, fused_bytes, std::move(lazy_parts));
      std::weak_ptr<LazyConcatBuffer> weak_buf = lazy_buf;
      auto lazy_bq = BlockwiseQuantization::CreateLazily(
          quantization->block_size, /*quantized_dimension=*/0,
          lazy_buf->total_blocks(),
          [weak_buf]() -> BlockwiseQuantization::MaterializedBlockwiseParams {
            if (auto buf = weak_buf.lock()) {
              return buf->EnsureMaterializedAndReturnParams();
            }
            return {};
          },
          BlockwiseQuantization::LazyOptions{
              .zero_points =
                  lazy_buf->may_have_fzp()
                      ? BlockwiseQuantization::ZeroPointPresence::kMayHaveFloat
                      : BlockwiseQuantization::ZeroPointPresence::kNone,
              .pre_sanitized = all_pre_sanitized,
          });
      lazy_buf->BindQuantization(lazy_bq);
      if (can_memoize) {
        GetFusedFcWeightCache().Insert(out_dim_multiple, type, in_dim, infos,
                                       fused_name, fused_out_dim, lazy_buf,
                                       lazy_bq);
      }
      return TensorInit{.name = std::move(fused_name),
                        .type = type,
                        .shape = {fused_out_dim, in_dim},
                        .buffer = std::move(lazy_buf),
                        .quantization = std::move(lazy_bq)};
    }
  }

  std::shared_ptr<OwningCpuBuffer> fused_buffer =
      OwningCpuBuffer::AllocateAs(type, fused_num_elements);
  if (fused_buffer == nullptr || fused_buffer->size() != fused_bytes) {
    return std::nullopt;
  }
  std::byte* dst = fused_buffer->data();
  for (const graph::TensorInformation* info : infos) {
    const size_t expected_bytes =
        DenseByteSize(type, static_cast<size_t>(info->shape[0]) * in_dim);
    LockedBufferSpan<const std::byte> src = info->buffer->Lock();
    if (src.size() != expected_bytes) {
      return std::nullopt;
    }
    std::memcpy(dst, src.data(), expected_bytes);
    dst += expected_bytes;
  }
  std::memset(dst, 0, fused_bytes - total_bytes);

  std::optional<std::shared_ptr<Quantization>> fused_quantization =
      FuseQuantization(*quantization, infos, in_dim, num_pad_rows);
  if (!fused_quantization.has_value()) return std::nullopt;
  if (can_memoize) {
    GetFusedFcWeightCache().Insert(out_dim_multiple, type, in_dim, infos,
                                   fused_name, fused_out_dim, fused_buffer,
                                   *fused_quantization);
  }
  return TensorInit{.name = std::move(fused_name),
                    .type = type,
                    .shape = {fused_out_dim, in_dim},
                    .buffer = std::move(fused_buffer),
                    .quantization = *std::move(fused_quantization)};
}

std::optional<std::pair<TensorHandle, TensorHandle>>
SplitFusedGateUpConstantFcWeights(const graph::Tensor& flat, int num_experts,
                                  bool release_source) {
  if (num_experts <= 0) return std::nullopt;
  const auto flat_info = graph::GetInfo(flat);
  if (!flat_info.ok()) return std::nullopt;
  const graph::TensorInformation& info = *flat_info;
  if (info.shape.size() != 2 || info.shape[0] <= 0 ||
      info.shape[0] % (2 * num_experts) != 0 || info.shape[1] <= 0) {
    return std::nullopt;
  }
  const int total_rows = info.shape[0];
  const int half_total_rows = total_rows / 2;
  const int moe_inter = half_total_rows / num_experts;
  const int cols = info.shape[1];
  const Type type = info.type;
  const std::string gate_name =
      info.name.empty() ? "" : absl::StrCat(info.name, ".gate");
  const std::string up_name =
      info.name.empty() ? "" : absl::StrCat(info.name, ".up");
  const size_t elems_per_half = static_cast<size_t>(moe_inter) * cols;
  const std::optional<size_t> bytes_per_half_opt =
      FcWeightSliceBytes(type, elems_per_half);
  if (!bytes_per_half_opt.has_value()) {
    return std::nullopt;
  }
  if (info.buffer == nullptr) {
    // Only named constant leaves (e.g. weights served from a backend cache)
    // become bufferless stubs; produced tensors keep their producers.
    const graph::Tensor& raw = flat;
    if (info.name.empty() ||
        (raw.group != nullptr && raw.group->producer != nullptr) ||
        !BufferlessFcFusionFilter::AllowsFusedStub(gate_name) ||
        !BufferlessFcFusionFilter::AllowsFusedStub(up_name)) {
      return std::nullopt;
    }
    auto gate_q = MakeSplitStubQuantization(
        info.quantization, half_total_rows, cols);
    auto up_q = MakeSplitStubQuantization(
        info.quantization, half_total_rows, cols);
    if (!gate_q.has_value() || !up_q.has_value()) return std::nullopt;
    TensorHandle gate_stub(TensorInit{.name = gate_name,
                                           .type = type,
                                           .shape = {half_total_rows, cols},
                                           .quantization = *std::move(gate_q)});
    TensorHandle up_stub(TensorInit{.name = up_name,
                                         .type = type,
                                         .shape = {half_total_rows, cols},
                                         .quantization = *std::move(up_q)});
    return std::make_pair(std::move(gate_stub), std::move(up_stub));
  }
  const size_t bytes_per_half = *bytes_per_half_opt;
  const size_t total_elems_per_out =
      elems_per_half * static_cast<size_t>(num_experts);
  const size_t total_bytes_per_out =
      bytes_per_half * static_cast<size_t>(num_experts);
  const auto total_bytes = info.buffer->ByteSize();
  if (!total_bytes.ok() || *total_bytes != 2 * total_bytes_per_out) {
    return std::nullopt;
  }

  // Weak references only, so the cache never keeps the source or the split
  // halves (and their host buffers) alive.
  struct SplitCacheEntry {
    std::weak_ptr<Buffer> src_buffer;
    int num_experts = 0;
    std::weak_ptr<graph::TensorGroup> gate_group;
    size_t gate_index = 0;
    std::weak_ptr<graph::TensorGroup> up_group;
    size_t up_index = 0;
  };
  static absl::Mutex* const cache_mu = new absl::Mutex();
  static auto* const cache = new std::vector<SplitCacheEntry>();
  // One cache and mutex for every `Mixins...` instantiation of the template
  // wrapper. `cache_mu` is held for the whole split, so concurrent calls on
  // the same source wait and then hit the cache (no duplicate buffers) and
  // never read its params while `release_source` is releasing them.
  absl::MutexLock lock(*cache_mu);
  // Drops the source's materialized host data and its lazy blockwise
  // parameters. Buffers that don't own the quantization (e.g. safetensors
  // mmap views) don't release it themselves; for eager quantization this only
  // clears derived caches.
  const auto release_source_data = [&info] {
    info.buffer->ReleaseMaterializedData();
    if (info.quantization != nullptr) {
      if (absl::StatusOr<BlockwiseQuantization&> bwq =
              info.quantization->As<BlockwiseQuantization>();
          bwq.ok()) {
        bwq->ReleaseMaterializedData();
      }
    }
  };
  cache->erase(std::remove_if(cache->begin(), cache->end(),
                              [](const SplitCacheEntry& e) {
                                return e.src_buffer.expired() ||
                                       e.gate_group.expired() ||
                                       e.up_group.expired();
                              }),
               cache->end());
  for (const SplitCacheEntry& entry : *cache) {
    if (entry.num_experts != num_experts ||
        entry.src_buffer.lock() != info.buffer) {
      continue;
    }
    std::shared_ptr<graph::TensorGroup> gate_group = entry.gate_group.lock();
    std::shared_ptr<graph::TensorGroup> up_group = entry.up_group.lock();
    if (gate_group == nullptr || up_group == nullptr) continue;
    if (release_source) release_source_data();
    return std::make_pair(
        TensorHandle(graph::Tensor{std::move(gate_group), entry.gate_index}),
        TensorHandle(graph::Tensor{std::move(up_group), entry.up_index}));
  }

  std::shared_ptr<OwningCpuBuffer> gate_buf =
      OwningCpuBuffer::AllocateAs(type, total_elems_per_out);
  std::shared_ptr<OwningCpuBuffer> up_buf =
      OwningCpuBuffer::AllocateAs(type, total_elems_per_out);
  if (gate_buf == nullptr || gate_buf->size() != total_bytes_per_out ||
      up_buf == nullptr || up_buf->size() != total_bytes_per_out) {
    return std::nullopt;
  }
  {
    LockedBufferSpan<const std::byte> src_lock = info.buffer->Lock();
    // Lazy buffers return an empty span when they fail to materialize.
    if (src_lock.data() == nullptr ||
        src_lock.size() != 2 * total_bytes_per_out) {
      return std::nullopt;
    }
    for (int e = 0; e < num_experts; ++e) {
      const size_t src_gate_off = static_cast<size_t>(2 * e) * bytes_per_half;
      const size_t src_up_off = static_cast<size_t>(2 * e + 1) * bytes_per_half;
      const size_t dst_off = static_cast<size_t>(e) * bytes_per_half;
      std::memcpy(gate_buf->data() + dst_off, src_lock.data() + src_gate_off,
                  bytes_per_half);
      std::memcpy(up_buf->data() + dst_off, src_lock.data() + src_up_off,
                  bytes_per_half);
    }
  }

  std::shared_ptr<Quantization> gate_quant = nullptr;
  std::shared_ptr<Quantization> up_quant = nullptr;
  if (info.quantization != nullptr) {
    if (auto pcq = info.quantization->As<const PerChannelAffineQuantization>();
        pcq.ok()) {
      if (pcq->quantized_dimension != 0) {
        return std::nullopt;
      }
      std::vector<float> gate_scales;
      std::vector<float> up_scales;
      if (pcq->scales.size() == 1) {
        gate_scales.assign(half_total_rows, pcq->scales[0]);
        up_scales.assign(half_total_rows, pcq->scales[0]);
      } else if (pcq->scales.size() == static_cast<size_t>(total_rows)) {
        gate_scales.reserve(half_total_rows);
        up_scales.reserve(half_total_rows);
        for (int e = 0; e < num_experts; ++e) {
          const size_t g0 = static_cast<size_t>(2 * e) * moe_inter;
          const size_t u0 = static_cast<size_t>(2 * e + 1) * moe_inter;
          gate_scales.insert(gate_scales.end(), pcq->scales.begin() + g0,
                             pcq->scales.begin() + g0 + moe_inter);
          up_scales.insert(up_scales.end(), pcq->scales.begin() + u0,
                           pcq->scales.begin() + u0 + moe_inter);
        }
      } else {
        return std::nullopt;
      }
      std::vector<size_t> gate_starts;
      std::vector<size_t> up_starts;
      for (int e = 0; e < num_experts; ++e) {
        gate_starts.push_back(static_cast<size_t>(2 * e) * moe_inter);
        up_starts.push_back(static_cast<size_t>(2 * e + 1) * moe_inter);
      }
      std::optional<ZeroPoints> gate_zps =
          SliceZeroPoints(
              pcq->zero_points, static_cast<size_t>(total_rows), gate_starts,
              static_cast<size_t>(moe_inter));
      std::optional<ZeroPoints> up_zps =
          SliceZeroPoints(
              pcq->zero_points, static_cast<size_t>(total_rows), up_starts,
              static_cast<size_t>(moe_inter));
      if (!gate_zps.has_value() || !up_zps.has_value()) {
        return std::nullopt;
      }
      gate_quant = std::make_shared<PerChannelAffineQuantization>(
          std::move(gate_scales), *std::move(gate_zps),
          pcq->quantized_dimension);
      up_quant = std::make_shared<PerChannelAffineQuantization>(
          std::move(up_scales), *std::move(up_zps), pcq->quantized_dimension);
    } else if (auto bwq = info.quantization->As<const BlockwiseQuantization>();
               bwq.ok()) {
      if (bwq->quantized_dimension != 0 || bwq->block_size <= 0 ||
          cols % bwq->block_size != 0) {
        return std::nullopt;
      }
      bwq->EnsureMaterialized();
      const size_t blocks_per_half =
          static_cast<size_t>(moe_inter) * (cols / bwq->block_size);
      const size_t total_blocks_per_out =
          blocks_per_half * static_cast<size_t>(num_experts);
      std::vector<float> gate_scales;
      std::vector<float> up_scales;
      std::optional<ZeroPoints> gate_zps;
      std::optional<ZeroPoints> up_zps;
      bool valid_bwq = false;
      const bool had_params = bwq->WithMaterializedParams(
          [&](absl::Span<const float> scales, const ZeroPoints& zero_points) {
            if (scales.size() != 2 * total_blocks_per_out) return;
            gate_scales.reserve(total_blocks_per_out);
            up_scales.reserve(total_blocks_per_out);
            std::vector<size_t> gate_starts;
            std::vector<size_t> up_starts;
            gate_starts.reserve(num_experts);
            up_starts.reserve(num_experts);
            for (int e = 0; e < num_experts; ++e) {
              const size_t g0 = static_cast<size_t>(2 * e) * blocks_per_half;
              const size_t u0 =
                  static_cast<size_t>(2 * e + 1) * blocks_per_half;
              gate_scales.insert(gate_scales.end(), scales.begin() + g0,
                                 scales.begin() + g0 + blocks_per_half);
              up_scales.insert(up_scales.end(), scales.begin() + u0,
                               scales.begin() + u0 + blocks_per_half);
              gate_starts.push_back(g0);
              up_starts.push_back(u0);
            }
            gate_zps = SliceZeroPoints(
                zero_points, 2 * total_blocks_per_out, gate_starts,
                blocks_per_half);
            up_zps = SliceZeroPoints(
                zero_points, 2 * total_blocks_per_out, up_starts,
                blocks_per_half);
            valid_bwq = gate_zps.has_value() && up_zps.has_value();
          });
      if (!had_params || !valid_bwq) {
        return std::nullopt;
      }
      auto gate_bwq = std::make_shared<BlockwiseQuantization>(
          std::move(gate_scales), *std::move(gate_zps), bwq->block_size,
          bwq->quantized_dimension);
      gate_bwq->SetPreSanitized(bwq->IsPreSanitized());
      auto up_bwq = std::make_shared<BlockwiseQuantization>(
          std::move(up_scales), *std::move(up_zps), bwq->block_size,
          bwq->quantized_dimension);
      up_bwq->SetPreSanitized(bwq->IsPreSanitized());
      gate_quant = std::move(gate_bwq);
      up_quant = std::move(up_bwq);
    } else {
      return std::nullopt;
    }
  }
  if (release_source) {
    // Both halves now own copies, so drop the source's materialized host data
    // (e.g. decoded lazy GGUF bytes) to avoid holding the MoE weights twice.
    release_source_data();
  }

  TensorHandle gate_tensor(
      TensorInit{.name = gate_name,
                 .type = type,
                 .shape = {half_total_rows, cols},
                 .buffer = std::move(gate_buf),
                 .quantization = std::move(gate_quant)});
  TensorHandle up_tensor(TensorInit{.name = up_name,
                                         .type = type,
                                         .shape = {half_total_rows, cols},
                                         .buffer = std::move(up_buf),
                                         .quantization = std::move(up_quant)});
  cache->push_back(SplitCacheEntry{
      .src_buffer = info.buffer,
      .num_experts = num_experts,
      .gate_group = gate_tensor.GetRaw().group,
      .gate_index = gate_tensor.GetRaw().index,
      .up_group = up_tensor.GetRaw().group,
      .up_index = up_tensor.GetRaw().index,
  });
  return std::make_pair(std::move(gate_tensor), std::move(up_tensor));
}

}  // namespace litert::tensor::models::common::transformer_blocks_internal

namespace litert::tensor::models::common {
namespace {

// The innermost `BufferlessFcFusionFilter` alive on the calling thread.
ABSL_CONST_INIT thread_local const BufferlessFcFusionFilter*
    current_bufferless_fc_fusion_filter = nullptr;

// Whether `ScopedEmitFusedSparseMoeOp` enables direct `SparseMoeGatedMlp`
// op emission on the calling thread.
ABSL_CONST_INIT thread_local bool emit_fused_sparse_moe_op = false;

// Thread-local default `out_dim_multiple` applied when
// `TryConcatConstantFcWeights` omits an explicit multiple.
ABSL_CONST_INIT thread_local int default_fc_out_dim_multiple = 1;

}  // namespace

BufferlessFcFusionFilter::BufferlessFcFusionFilter(
    absl::AnyInvocable<bool(absl::string_view) const> has_fused_weight)
    : has_fused_weight_(std::move(has_fused_weight)),
      prev_(current_bufferless_fc_fusion_filter) {
  current_bufferless_fc_fusion_filter = this;
}

BufferlessFcFusionFilter::~BufferlessFcFusionFilter() {
  current_bufferless_fc_fusion_filter = prev_;
}

bool BufferlessFcFusionFilter::AllowsFusedStub(absl::string_view fused_name) {
  const BufferlessFcFusionFilter* filter = current_bufferless_fc_fusion_filter;
  return filter == nullptr || filter->has_fused_weight_(fused_name);
}

ScopedEmitFusedSparseMoeOp::ScopedEmitFusedSparseMoeOp(bool enable)
    : prev_(emit_fused_sparse_moe_op) {
  emit_fused_sparse_moe_op = enable;
}

ScopedEmitFusedSparseMoeOp::~ScopedEmitFusedSparseMoeOp() {
  emit_fused_sparse_moe_op = prev_;
}

bool ScopedEmitFusedSparseMoeOp::IsEnabled() {
  return emit_fused_sparse_moe_op;
}

ScopedDefaultFcOutDimMultiple::ScopedDefaultFcOutDimMultiple(int multiple)
    : prev_(default_fc_out_dim_multiple) {
  default_fc_out_dim_multiple =
      (multiple == 1 || (multiple > 0 && multiple % 4 == 0)) ? multiple : 1;
}

ScopedDefaultFcOutDimMultiple::~ScopedDefaultFcOutDimMultiple() {
  default_fc_out_dim_multiple = prev_;
}

int ScopedDefaultFcOutDimMultiple::Current() {
  return default_fc_out_dim_multiple;
}

}  // namespace litert::tensor::models::common
