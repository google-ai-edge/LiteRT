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

#include "tensor/models/qwen3_5/qwen3_5_weights.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/strings/strip.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/internal/type_id.h"
#include "tensor/models/common/weight_hooks.h"
#include "tensor/models/common/weight_map.h"
#include "tensor/models/qwen3_5/qwen3_5_config.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"
#include "tensor/utils/parallel.h"

namespace litert::tensor::models::qwen3_5::weights {

bool IsZeroCenteredNorm(absl::string_view model_name) {
  if (model_name == kFinalNorm) return true;
  return absl::EndsWith(model_name, ".input_layernorm.weight") ||
         absl::EndsWith(model_name, ".post_attention_layernorm.weight") ||
         absl::EndsWith(model_name, ".self_attn.q_norm.weight") ||
         absl::EndsWith(model_name, ".self_attn.k_norm.weight");
}

bool IsLinearAttnConv1d(absl::string_view model_name) {
  return absl::EndsWith(model_name, ".linear_attn.conv1d.weight");
}

bool IsLinearWeight(absl::string_view model_name) {
  if (!IsTextDecoderTensor(model_name)) return false;
  if (IsZeroCenteredNorm(model_name) || IsLinearAttnConv1d(model_name)) {
    return false;
  }
  if (absl::EndsWith(model_name, ".linear_attn.norm.weight") ||
      absl::EndsWith(model_name, ".linear_attn.A_log") ||
      absl::EndsWith(model_name, ".linear_attn.dt_bias")) {
    return false;
  }
  return absl::EndsWith(model_name, ".weight");
}

void RegisterCheckpointHooks(
    ::litert::tensor::examples::LazyTensorMapping& mapping,
    WeightQuantization scheme) {
  if (scheme != WeightQuantization::kNone) {
    mapping.Register<LinearWeightQuantizationHooks>(scheme);
  }
  mapping.Register<BF16ToFp32Hooks>();
  mapping.Register<NormOffsetHooks>();
  mapping.Register<Conv1dLayoutHooks>();
  mapping.Register<QuantizedScaleHooks>();
}

bool IsLinearAttnALog(absl::string_view model_name) {
  return absl::EndsWith(model_name, ".linear_attn.A_log");
}

absl::Status SsmAToALogHooks::OnLoaded(absl::string_view model_name,
                                       TensorHandle& weight) {
  if (!IsLinearAttnALog(model_name)) return absl::OkStatus();
  if (weight.GetType() != Type::kFP32) {
    return absl::InvalidArgumentError(absl::StrCat(
        "SsmAToALogHooks expects FP32 '", model_name, "' but got non-FP32."));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(Buffer & buffer, weight.GetBuffer());
  std::vector<float> a_log;
  {
    LockedBufferSpan<const std::byte> locked = buffer.Lock();
    const absl::Span<const float> stored = locked.As<const float>();
    a_log.assign(stored.begin(), stored.end());
  }
  for (float& v : a_log) {
    if (v >= 0.0f) {
      return absl::InvalidArgumentError(
          absl::StrCat("GGUF ssm_a ('", model_name,
                       "') must be negative (-exp(A_log)), got ", v));
    }
    v = std::log(-v);
  }
  std::shared_ptr<OwningCpuBuffer> converted =
      OwningCpuBuffer::Copy<Type::kFP32>(a_log);
  if (converted == nullptr) {
    return absl::ResourceExhaustedError(
        absl::StrCat("Failed to allocate A_log buffer for ", model_name));
  }
  weight.SetBuffer(std::move(converted));
  return absl::OkStatus();
}

namespace {

// Why GGUF V-head repacking is needed and how it stays consistent with kernels:
// When `linear_num_value_heads > linear_num_key_heads` (4B/9B have 16 K-heads
// and 32 V-heads; 27B has 16 K-heads and 48 V-heads, so
// `num_v_per_k = num_v_heads / num_k_heads`), Hugging Face safetensors stores
// the V-head dimension grouped by K-head `[num_k_heads, num_v_per_k, head_dim]`
// (so V-heads `0..num_v_per_k-1` share K-head `0`). By contrast, llama.cpp's
// `convert_hf_to_gguf.py` (`_LinearAttentionVReorderBase`) permutes GGUF V-head
// tensors into GGML's tiled `ggml_repeat` broadcast order
// `[num_v_per_k, num_k_heads, head_dim]`.
//
// Rather than branching in backend kernels, `GgufLinearAttnVHeadOrderHooks`
// normalizes GGUF tensors at load time back to the canonical Hugging Face
// `[num_k_heads, num_v_per_k, head_dim]` layout consumed by
// `BuildGatedDeltaNet` in `qwen3_5_graph.h` (which expands K/Q via
// `RepeatKVHeads(q/k, num_v_per_k)`).
// Thus `qwen3_5_graph.h` and all backend kernels (XNNPACK, YNNPACK, ML Drift)
// use a single canonical head order for both safetensors and GGUF checkpoints.
//
// `PermuteTiledToGroupedRowMeta` permutes per-row quantization metadata
// (`PerChannelAffineQuantization` scales/zero-points with `elems_per_row = 1`,
// or `BlockwiseQuantization` scales/zero-points with
// `elems_per_row = cols / block_size`) in lockstep with the row permutation in
// `ReorderLinearAttnRows`.
template <typename Elem>
std::vector<Elem> PermuteTiledToGroupedRowMeta(const std::vector<Elem>& src,
                                               int rows, int row_offset,
                                               int num_k_heads, int num_v_per_k,
                                               int group_rows,
                                               size_t elems_per_row) {
  if (src.size() != static_cast<size_t>(rows) * elems_per_row) {
    return src;
  }
  std::vector<Elem> dst(src.size());
  if (row_offset > 0) {
    std::copy_n(src.begin(), static_cast<size_t>(row_offset) * elems_per_row,
                dst.begin());
  }
  const size_t group_elems = static_cast<size_t>(group_rows) * elems_per_row;
  for (int k = 0; k < num_k_heads; ++k) {
    for (int r = 0; r < num_v_per_k; ++r) {
      const int dst_head = k * num_v_per_k + r;
      const int src_head = r * num_k_heads + k;
      const size_t dst_idx =
          static_cast<size_t>(row_offset + dst_head * group_rows) *
          elems_per_row;
      const size_t src_idx =
          static_cast<size_t>(row_offset + src_head * group_rows) *
          elems_per_row;
      std::copy_n(src.begin() + src_idx, group_elems, dst.begin() + dst_idx);
    }
  }
  return dst;
}

ZeroPoints PermuteTiledToGroupedRowMeta(const ZeroPoints& src, int rows,
                                        int row_offset, int num_k_heads,
                                        int num_v_per_k, int group_rows,
                                        size_t elems_per_row) {
  return src.Visit([&](const auto& vec) {
    return ZeroPoints::From(
        PermuteTiledToGroupedRowMeta(vec, rows, row_offset, num_k_heads,
                                     num_v_per_k, group_rows, elems_per_row));
  });
}

template <typename Fn>
void ParallelRows(int rows, Fn&& fn) {
  constexpr size_t kMinGrain = 64;
  if (rows < 256 ||
      ::litert::tensor::internal::InOuterParallelPrepackWorker()) {
    fn(0, rows);
    return;
  }
  ParallelFor(
      static_cast<size_t>(rows), kMinGrain,
      [&](size_t r_begin, size_t r_end) {
        fn(static_cast<int>(r_begin), static_cast<int>(r_end));
      },
      /*max_threads=*/8);
}

// Lazy 2-D row/column head-order permutation wrapper over an unmaterialized
// blockwise-quantized GGUF `Buffer` so warm XNNPACK/Metal disk caches hash raw
// GGUF bytes in O(1) without unpacking or allocating Gated DeltaNet weights.
class LazyPermutedBlockwiseBuffer final : public Buffer {
 public:
  enum class Mode : int32_t {
    kRowPermute = 0,
    kColPermute = 1,
  };

  LazyPermutedBlockwiseBuffer(Mode mode, Type type, int rows, int cols,
                              int row_offset, int num_k_heads, int num_v_heads,
                              int group_dim, int block_size, size_t byte_size,
                              size_t total_blocks, bool may_have_fzp,
                              std::shared_ptr<Buffer> src_buf,
                              std::shared_ptr<BlockwiseQuantization> src_bq)
      : mode_(mode),
        type_(type),
        rows_(rows),
        cols_(cols),
        row_offset_(row_offset),
        num_k_heads_(num_k_heads),
        num_v_heads_(num_v_heads),
        group_dim_(group_dim),
        block_size_(block_size),
        byte_size_(byte_size),
        total_blocks_(total_blocks),
        may_have_fzp_(may_have_fzp),
        src_buf_(std::move(src_buf)),
        src_bq_(std::move(src_bq)) {}

  static internal::TypeId TypeId() {
    return internal::TypeId::Get<LazyPermutedBlockwiseBuffer>();
  }

  internal::TypeId GetTypeId() const override { return TypeId(); }
  bool IsA(internal::TypeId id) const override { return id == TypeId(); }

  absl::StatusOr<size_t> ByteSize() const override { return byte_size_; }

  bool IsMaterialized() const override {
    return materialized_.load(std::memory_order_acquire);
  }

  bool SupportsConcatMemoization() const override {
    return src_buf_ != nullptr && src_buf_->SupportsConcatMemoization();
  }

  bool HasDeterministicRawHash() const override {
    return src_buf_ != nullptr && src_buf_->HasDeterministicRawHash();
  }

  void HashDeterministicContent(void (*mix_fn)(uint64_t*, const std::byte*,
                                               size_t),
                                uint64_t* state) const override {
    if (mix_fn == nullptr || state == nullptr || src_buf_ == nullptr) return;
    struct Header {
      int32_t tag;
      int32_t mode;
      int32_t type;
      int32_t rows;
      int32_t cols;
      int32_t row_offset;
      int32_t num_k_heads;
      int32_t num_v_heads;
      int32_t group_dim;
      int32_t block_size;
    } hdr{0x4C5A5042,
          static_cast<int32_t>(mode_),
          static_cast<int32_t>(type_),
          rows_,
          cols_,
          row_offset_,
          num_k_heads_,
          num_v_heads_,
          group_dim_,
          block_size_};
    mix_fn(state, reinterpret_cast<const std::byte*>(&hdr), sizeof(hdr));
    src_buf_->HashDeterministicContent(mix_fn, state);
  }

  void BindQuantization(const std::shared_ptr<BlockwiseQuantization>& bq) {
    weak_bq_ = bq;
  }

  BlockwiseQuantization::MaterializedBlockwiseParams
  EnsureMaterializedAndReturnParams() {
    BlockwiseQuantization::MaterializedBlockwiseParams params;
    (void)EnsureMaterializedInternal(&params, /*export_params=*/true);
    return params;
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

  bool TryReadRowAsFp32(int row, absl::Span<float> out) const override {
    if (src_buf_ == nullptr || row < 0 || row >= rows_ ||
        out.size() != static_cast<size_t>(cols_)) {
      return false;
    }
    const int num_v_per_k = num_v_heads_ / num_k_heads_;
    if (mode_ == Mode::kRowPermute) {
      int src_row = row;
      if (row >= row_offset_) {
        const int rel = row - row_offset_;
        const int dst_head = rel / group_dim_;
        const int within = rel % group_dim_;
        const int src_head =
            (dst_head % num_v_per_k) * num_k_heads_ + (dst_head / num_v_per_k);
        src_row = row_offset_ + src_head * group_dim_ + within;
      }
      return src_buf_->TryReadRowAsFp32(src_row, out);
    }
    std::array<float, 4096> stack_tmp;
    std::vector<float> heap_tmp;
    float* tmp_ptr = nullptr;
    if (static_cast<size_t>(cols_) <= stack_tmp.size()) {
      tmp_ptr = stack_tmp.data();
    } else {
      heap_tmp.resize(cols_);
      tmp_ptr = heap_tmp.data();
    }
    if (!src_buf_->TryReadRowAsFp32(
            row, absl::MakeSpan(tmp_ptr, static_cast<size_t>(cols_)))) {
      return false;
    }
    for (int k = 0; k < num_k_heads_; ++k) {
      for (int r = 0; r < num_v_per_k; ++r) {
        const int dst_head = k * num_v_per_k + r;
        const int src_head = r * num_k_heads_ + k;
        std::copy_n(tmp_ptr + static_cast<size_t>(src_head * group_dim_),
                    static_cast<size_t>(group_dim_),
                    out.data() + static_cast<size_t>(dst_head * group_dim_));
      }
    }
    return true;
  }

  bool TryUnpackQuantizedInto(absl::Span<std::byte> dst,
                              absl::Span<float> scales_dst,
                              absl::Span<float> float_zps_dst) const override {
    if (dst.size() != byte_size_ || scales_dst.size() != total_blocks_) {
      return false;
    }
    if (may_have_fzp_ && float_zps_dst.size() != total_blocks_) {
      return false;
    }
    if (!float_zps_dst.empty() && float_zps_dst.size() != total_blocks_) {
      return false;
    }
    if (IsMaterialized()) {
      std::shared_ptr<OwningCpuBuffer> buf;
      {
        absl::MutexLock lock(mu_);
        buf = buffer_;
      }
      auto bq = weak_bq_.lock();
      if (buf != nullptr && bq != nullptr) {
        bq->EnsureMaterialized();
        bool copied = false;
        bq->WithMaterializedParams(
            [&](absl::Span<const float> scales, const ZeroPoints& zero_points) {
              if (scales.size() != total_blocks_) return;
              std::memcpy(dst.data(), buf->data(), byte_size_);
              std::copy_n(scales.data(), total_blocks_, scales_dst.data());
              if (!float_zps_dst.empty()) {
                zero_points.CopyTo<float>(float_zps_dst).IgnoreError();
              }
              copied = true;
            });
        if (copied) return true;
      }
    }
    return UnpackAndPermuteInto(dst, scales_dst, float_zps_dst);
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
    if (src_buf_ != nullptr) {
      src_buf_->ReleaseMaterializedData();
    }
  }

  void AppendConstituentBuffers(
      std::vector<const Buffer*>* out) const override {
    if (out == nullptr || src_buf_ == nullptr) return;
    out->push_back(src_buf_.get());
    src_buf_->AppendConstituentBuffers(out);
  }

 private:
  bool UnpackAndPermuteInto(absl::Span<std::byte> dst_bytes,
                            absl::Span<float> dst_scales,
                            absl::Span<float> dst_fzps) const {
    if (src_buf_ == nullptr || src_bq_ == nullptr) return false;
    std::vector<std::byte> tmp_bytes(byte_size_);
    std::vector<float> tmp_scales(total_blocks_);
    std::vector<float> tmp_fzps;
    if (may_have_fzp_ || !dst_fzps.empty()) {
      tmp_fzps.assign(total_blocks_, 0.0f);
    }
    absl::Span<float> tmp_fzps_span =
        tmp_fzps.empty() ? absl::Span<float>() : absl::MakeSpan(tmp_fzps);
    if (!src_buf_->TryUnpackQuantizedInto(absl::MakeSpan(tmp_bytes),
                                          absl::MakeSpan(tmp_scales),
                                          tmp_fzps_span)) {
      const bool src_was_materialized = src_buf_->IsMaterialized();
      bool copied_src = false;
      {
        LockedBufferSpan<const std::byte> locked = src_buf_->Lock();
        if (locked.size() != byte_size_) return false;
        std::memcpy(tmp_bytes.data(), locked.data(), byte_size_);
        src_bq_->EnsureMaterialized();
        src_bq_->WithMaterializedParams([&](absl::Span<const float> scales,
                                            const ZeroPoints& zero_points) {
          if (scales.size() != total_blocks_) return;
          std::copy_n(scales.data(), total_blocks_, tmp_scales.data());
          if (!tmp_fzps.empty()) {
            zero_points.CopyTo<float>(absl::MakeSpan(tmp_fzps)).IgnoreError();
          }
          copied_src = true;
        });
      }
      // Only release `src_buf_` if we triggered its materialization here, and
      // only after `locked` has gone out of scope.
      if (!src_was_materialized) {
        src_buf_->ReleaseMaterializedData();
      }
      if (!copied_src) return false;
    }

    const int num_v_per_k = num_v_heads_ / num_k_heads_;
    const size_t row_bytes = byte_size_ / static_cast<size_t>(rows_);
    const size_t blocks_per_row = static_cast<size_t>(cols_ / block_size_);
    if (mode_ == Mode::kRowPermute) {
      if (row_offset_ > 0) {
        const size_t off_rows = static_cast<size_t>(row_offset_);
        std::memcpy(dst_bytes.data(), tmp_bytes.data(), off_rows * row_bytes);
        std::copy_n(tmp_scales.data(), off_rows * blocks_per_row,
                    dst_scales.data());
        if (!dst_fzps.empty()) {
          std::copy_n(tmp_fzps.data(), off_rows * blocks_per_row,
                      dst_fzps.data());
        }
      }
      const size_t group_bytes = static_cast<size_t>(group_dim_) * row_bytes;
      const size_t group_blocks =
          static_cast<size_t>(group_dim_) * blocks_per_row;
      for (int k = 0; k < num_k_heads_; ++k) {
        for (int r = 0; r < num_v_per_k; ++r) {
          const int dst_head = k * num_v_per_k + r;
          const int src_head = r * num_k_heads_ + k;
          const size_t dst_row =
              static_cast<size_t>(row_offset_ + dst_head * group_dim_);
          const size_t src_row =
              static_cast<size_t>(row_offset_ + src_head * group_dim_);
          std::memcpy(dst_bytes.data() + dst_row * row_bytes,
                      tmp_bytes.data() + src_row * row_bytes, group_bytes);
          std::copy_n(tmp_scales.data() + src_row * blocks_per_row,
                      group_blocks,
                      dst_scales.data() + dst_row * blocks_per_row);
          if (!dst_fzps.empty()) {
            std::copy_n(tmp_fzps.data() + src_row * blocks_per_row,
                        group_blocks,
                        dst_fzps.data() + dst_row * blocks_per_row);
          }
        }
      }
      return true;
    }

    const size_t head_bytes = row_bytes / static_cast<size_t>(num_v_heads_);
    const size_t blocks_per_head =
        static_cast<size_t>(group_dim_ / block_size_);
    ParallelRows(rows_, [&](int r_begin, int r_end) {
      for (int row = r_begin; row < r_end; ++row) {
        const std::byte* src_row_b =
            tmp_bytes.data() + static_cast<size_t>(row) * row_bytes;
        std::byte* dst_row_b =
            dst_bytes.data() + static_cast<size_t>(row) * row_bytes;
        const size_t row_blk_base = static_cast<size_t>(row) * blocks_per_row;
        for (int k = 0; k < num_k_heads_; ++k) {
          for (int r = 0; r < num_v_per_k; ++r) {
            const int dst_head = k * num_v_per_k + r;
            const int src_head = r * num_k_heads_ + k;
            std::memcpy(dst_row_b + static_cast<size_t>(dst_head) * head_bytes,
                        src_row_b + static_cast<size_t>(src_head) * head_bytes,
                        head_bytes);
            const size_t dst_off =
                row_blk_base + static_cast<size_t>(dst_head) * blocks_per_head;
            const size_t src_off =
                row_blk_base + static_cast<size_t>(src_head) * blocks_per_head;
            std::copy_n(tmp_scales.data() + src_off, blocks_per_head,
                        dst_scales.data() + dst_off);
            if (!dst_fzps.empty()) {
              std::copy_n(tmp_fzps.data() + src_off, blocks_per_head,
                          dst_fzps.data() + dst_off);
            }
          }
        }
      }
    });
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
      const size_t total_elems =
          static_cast<size_t>(rows_) * static_cast<size_t>(cols_);
      std::shared_ptr<OwningCpuBuffer> dst_buf =
          OwningCpuBuffer::AllocateAs(type_, total_elems);
      if (dst_buf == nullptr || dst_buf->size() != byte_size_) {
        return nullptr;
      }
      std::vector<float> scales_for_bq(total_blocks_);
      std::vector<float> fzps_for_bq;
      if (may_have_fzp_) {
        fzps_for_bq.assign(total_blocks_, 0.0f);
      }
      if (!UnpackAndPermuteInto(absl::MakeSpan(dst_buf->data(), byte_size_),
                                absl::MakeSpan(scales_for_bq),
                                may_have_fzp_ ? absl::MakeSpan(fzps_for_bq)
                                              : absl::Span<float>())) {
        return nullptr;
      }
      if (may_have_fzp_) {
        const bool any_non_zero =
            std::any_of(fzps_for_bq.begin(), fzps_for_bq.end(),
                        [](float z) { return z != 0.0f; });
        if (!any_non_zero) {
          fzps_for_bq.clear();
        }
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
        bq->WithMaterializedParams(
            [&](absl::Span<const float> scales, const ZeroPoints& zero_points) {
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
        std::vector<std::byte> scratch(byte_size_);
        std::vector<float> tmp_scales(total_blocks_);
        std::vector<float> tmp_fzps(may_have_fzp_ ? total_blocks_ : 0, 0.0f);
        if (UnpackAndPermuteInto(absl::MakeSpan(scratch),
                                 absl::MakeSpan(tmp_scales),
                                 may_have_fzp_ ? absl::MakeSpan(tmp_fzps)
                                               : absl::Span<float>())) {
          out_params->scales = std::move(tmp_scales);
          const bool any_non_zero =
              may_have_fzp_ && std::any_of(tmp_fzps.begin(), tmp_fzps.end(),
                                           [](float z) { return z != 0.0f; });
          if (any_non_zero) {
            out_params->float_zero_points = std::move(tmp_fzps);
          } else {
            out_params->float_zero_points.clear();
          }
        }
      }
    }
    return buffer_;
  }

  Mode mode_;
  Type type_;
  int rows_ = 0;
  int cols_ = 0;
  int row_offset_ = 0;
  int num_k_heads_ = 0;
  int num_v_heads_ = 0;
  int group_dim_ = 0;
  int block_size_ = 0;
  size_t byte_size_ = 0;
  size_t total_blocks_ = 0;
  bool may_have_fzp_ = false;
  std::shared_ptr<Buffer> src_buf_;
  std::shared_ptr<BlockwiseQuantization> src_bq_;
  std::weak_ptr<BlockwiseQuantization> weak_bq_;

  mutable absl::Mutex mu_;
  std::shared_ptr<OwningCpuBuffer> buffer_ ABSL_GUARDED_BY(mu_);
  std::atomic<bool> materialized_{false};
};

absl::Status ReorderLinearAttnRows(absl::string_view model_name,
                                   TensorHandle& weight, int num_k_heads,
                                   int num_v_heads, int row_offset,
                                   int group_rows) {
  // Note: `model_name` is the graph weight tensor name (e.g.
  // `model.language_model.layers.0.linear_attn.in_proj_qkv.weight`).
  const Shape& orig_shape = weight.GetShape();
  int rows = 0;
  int cols = 0;
  if (orig_shape.size() == 1) {
    // 1-D per-V-head vectors: `linear_attn.A_log` and `linear_attn.dt_bias`
    // (`[num_v_heads]`).
    rows = orig_shape[0];
    cols = 1;
  } else if (orig_shape.size() == 2) {
    // 2-D linear projections: `linear_attn.in_proj_{qkv,z,b,a}.weight`
    // (`[rows, hidden_size]`).
    rows = orig_shape[0];
    cols = orig_shape[1];
  } else if (orig_shape.size() == 3 && orig_shape[1] == 1) {
    // 3-D depthwise causal conv1d weight: `linear_attn.conv1d.weight`
    // (`[conv_dim, 1, kernel_size]`, before `Conv1dLayoutHooks` transposes it
    // to `[1, 1, kernel_size, conv_dim]`).
    rows = orig_shape[0];
    cols = orig_shape[2];
  } else {
    return absl::InvalidArgumentError(
        absl::StrCat("Unexpected rank ", orig_shape.size(),
                     " for GGUF V-head row reorder of '", model_name, "'"));
  }
  const int expected_rows = row_offset + num_v_heads * group_rows;
  if (rows != expected_rows || cols <= 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("GGUF V-head row reorder of '", model_name, "' expected ",
                     expected_rows, " rows and positive cols, got [", rows,
                     ", ", cols, "]"));
  }
  if (weight.GetType() == Type::kI2 && cols % 4 != 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("INT2 GGUF tensor '", model_name,
                     "' has column count not divisible by 4: ", cols));
  }
  if (weight.GetType() == Type::kI4 && cols % 2 != 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "INT4 GGUF tensor '", model_name, "' has odd column count ", cols));
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(Buffer & src_buf, weight.GetBuffer());
  std::shared_ptr<Quantization> quant_mut = weight.GetQuantization();
  if (orig_shape.size() == 2 && !src_buf.IsMaterialized() &&
      quant_mut != nullptr &&
      (weight.GetType() == Type::kI2 || weight.GetType() == Type::kI4 ||
       weight.GetType() == Type::kI8)) {
    if (auto bq = quant_mut->As<BlockwiseQuantization>();
        bq.ok() && bq->quantized_dimension == 0 && bq->block_size > 0 &&
        cols % bq->block_size == 0 && !bq->HasIntegerZeroPoints()) {
      LRT_TENSOR_ASSIGN_OR_RETURN(const size_t src_bytes, src_buf.ByteSize());
      const size_t blocks_per_row = static_cast<size_t>(cols / bq->block_size);
      const size_t total_blocks = static_cast<size_t>(rows) * blocks_per_row;
      if (src_bytes > 0 && src_bytes % static_cast<size_t>(rows) == 0 &&
          bq->NumBlocks() == total_blocks) {
        std::shared_ptr<BlockwiseQuantization> src_bq(quant_mut, &*bq);
        const bool may_have_fzp = src_bq->MayHaveFloatZeroPoints();
        const int block_size = src_bq->block_size;
        const bool pre_sanitized = src_bq->IsPreSanitized();
        auto lazy_buf = std::make_shared<LazyPermutedBlockwiseBuffer>(
            LazyPermutedBlockwiseBuffer::Mode::kRowPermute, weight.GetType(),
            rows, cols, row_offset, num_k_heads, num_v_heads, group_rows,
            block_size, src_bytes, total_blocks, may_have_fzp,
            weight.GetBufferPtr(), std::move(src_bq));
        std::weak_ptr<LazyPermutedBlockwiseBuffer> weak_buf = lazy_buf;
        auto lazy_bq = BlockwiseQuantization::CreateLazily(
            block_size, /*quantized_dimension=*/0, total_blocks,
            [weak_buf]() -> BlockwiseQuantization::MaterializedBlockwiseParams {
              if (auto buf = weak_buf.lock()) {
                return buf->EnsureMaterializedAndReturnParams();
              }
              return {};
            },
            BlockwiseQuantization::LazyOptions{
                .zero_points =
                    may_have_fzp
                        ? BlockwiseQuantization::ZeroPointPresence::
                              kMayHaveFloat
                        : BlockwiseQuantization::ZeroPointPresence::kNone,
                .pre_sanitized = pre_sanitized,
            });
        lazy_buf->BindQuantization(lazy_bq);
        weight.SetQuantization(std::move(lazy_bq));
        weight.SetBuffer(std::move(lazy_buf));
        return absl::OkStatus();
      }
    }
  }

  LockedBufferSpan<const std::byte> src_locked = src_buf.Lock();
  if (src_locked.size() == 0 ||
      src_locked.size() % static_cast<size_t>(rows) != 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("Buffer byte size ", src_locked.size(), " of '",
                     model_name, "' is not divisible by row count ", rows));
  }
  const size_t row_bytes = src_locked.size() / static_cast<size_t>(rows);
  const size_t total_elements = static_cast<size_t>(rows) * cols;
  std::shared_ptr<OwningCpuBuffer> dst_buf =
      OwningCpuBuffer::AllocateAs(weight.GetType(), total_elements);
  if (dst_buf == nullptr || dst_buf->size() != src_locked.size()) {
    return absl::ResourceExhaustedError(absl::StrCat(
        "Failed to allocate reordered buffer for '", model_name, "'"));
  }

  // Because quantization blocks lie along the column axis (`quantized_dimension
  // == 0`, `cols % block_size == 0`), each row is self-contained in `row_bytes`
  // bytes. Permuting rows copies raw unquantized or quantized row bytes
  // directly without dequantizing, and the quantization block below permutes
  // the per-row/per-block scales and zero-points via
  // `PermuteTiledToGroupedRowMeta`.
  const int num_v_per_k = num_v_heads / num_k_heads;
  if (row_offset > 0) {
    std::memcpy(dst_buf->data(), src_locked.data(),
                static_cast<size_t>(row_offset) * row_bytes);
  }
  const size_t group_bytes = static_cast<size_t>(group_rows) * row_bytes;
  for (int k = 0; k < num_k_heads; ++k) {
    for (int r = 0; r < num_v_per_k; ++r) {
      const int dst_head = k * num_v_per_k + r;
      const int src_head = r * num_k_heads + k;
      const size_t dst_row =
          static_cast<size_t>(row_offset + dst_head * group_rows);
      const size_t src_row =
          static_cast<size_t>(row_offset + src_head * group_rows);
      std::memcpy(dst_buf->data() + dst_row * row_bytes,
                  src_locked.data() + src_row * row_bytes, group_bytes);
    }
  }

  // Permute per-row quantization metadata (`PerChannelAffineQuantization` or
  // `BlockwiseQuantization`) to match the reordered rows.
  std::shared_ptr<const Quantization> quant = weight.GetQuantization();
  if (quant != nullptr) {
    if (auto pcq = quant->As<PerChannelAffineQuantization>(); pcq.ok()) {
      if (pcq->quantized_dimension != 0 ||
          pcq->scales.size() != static_cast<size_t>(rows)) {
        return absl::InvalidArgumentError(
            absl::StrCat("Unexpected PerChannelAffineQuantization layout on '",
                         model_name, "'"));
      }
      weight.SetQuantization(std::make_shared<PerChannelAffineQuantization>(
          PermuteTiledToGroupedRowMeta(pcq->scales, rows, row_offset,
                                       num_k_heads, num_v_per_k, group_rows, 1),
          PermuteTiledToGroupedRowMeta(pcq->zero_points, rows, row_offset,
                                       num_k_heads, num_v_per_k, group_rows, 1),
          pcq->quantized_dimension));
    } else if (auto bq = quant->As<BlockwiseQuantization>(); bq.ok()) {
      bq->EnsureMaterialized();
      if (bq->quantized_dimension != 0 || bq->block_size <= 0 ||
          cols % bq->block_size != 0) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Unexpected BlockwiseQuantization layout on '", model_name, "'"));
      }
      const size_t blocks_per_row = static_cast<size_t>(cols / bq->block_size);
      if (bq->scales.size() != static_cast<size_t>(rows) * blocks_per_row) {
        return absl::InvalidArgumentError(
            absl::StrCat("Unexpected BlockwiseQuantization scale count on '",
                         model_name, "'"));
      }
      auto new_bq = std::make_shared<BlockwiseQuantization>(
          PermuteTiledToGroupedRowMeta(bq->scales, rows, row_offset,
                                       num_k_heads, num_v_per_k, group_rows,
                                       blocks_per_row),
          PermuteTiledToGroupedRowMeta(bq->zero_points, rows, row_offset,
                                       num_k_heads, num_v_per_k, group_rows,
                                       blocks_per_row),
          bq->block_size, bq->quantized_dimension);
      new_bq->SetPreSanitized(bq->IsPreSanitized());
      weight.SetQuantization(std::move(new_bq));
    } else {
      return absl::UnimplementedError(absl::StrCat(
          "Unsupported quantization scheme on GGUF tensor '", model_name, "'"));
    }
  }

  weight.SetBuffer(std::move(dst_buf));
  return absl::OkStatus();
}

absl::Status ReorderLinearAttnCols(absl::string_view model_name,
                                   TensorHandle& weight, int num_k_heads,
                                   int num_v_heads, int head_v_dim) {
  const Shape& shape = weight.GetShape();
  const int expected_cols = num_v_heads * head_v_dim;
  if (shape.size() != 2 || shape[0] <= 0 || shape[1] != expected_cols) {
    return absl::InvalidArgumentError(
        absl::StrCat("GGUF V-head column reorder of '", model_name,
                     "' expected 2-D [rows, ", expected_cols, "]"));
  }
  const int rows = shape[0];
  const int cols = shape[1];
  const int num_v_per_k = num_v_heads / num_k_heads;
  const size_t total_elements = static_cast<size_t>(rows) * cols;

  LRT_TENSOR_ASSIGN_OR_RETURN(Buffer & src_buf, weight.GetBuffer());
  std::shared_ptr<Quantization> quant_mut = weight.GetQuantization();
  if (!src_buf.IsMaterialized() && quant_mut != nullptr &&
      (weight.GetType() == Type::kI8 ||
       (weight.GetType() == Type::kI4 && head_v_dim % 2 == 0) ||
       (weight.GetType() == Type::kI2 && head_v_dim % 4 == 0))) {
    if (auto bq = quant_mut->As<BlockwiseQuantization>();
        bq.ok() && bq->quantized_dimension == 0 && bq->block_size > 0 &&
        cols % bq->block_size == 0 && head_v_dim % bq->block_size == 0 &&
        !bq->HasIntegerZeroPoints()) {
      LRT_TENSOR_ASSIGN_OR_RETURN(const size_t src_bytes, src_buf.ByteSize());
      const size_t total_head_groups =
          static_cast<size_t>(rows) * static_cast<size_t>(num_v_heads);
      const size_t blocks_per_row = static_cast<size_t>(cols / bq->block_size);
      const size_t total_blocks = static_cast<size_t>(rows) * blocks_per_row;
      if (src_bytes > 0 && src_bytes % total_head_groups == 0 &&
          bq->NumBlocks() == total_blocks) {
        std::shared_ptr<BlockwiseQuantization> src_bq(quant_mut, &*bq);
        const bool may_have_fzp = src_bq->MayHaveFloatZeroPoints();
        const int block_size = src_bq->block_size;
        const bool pre_sanitized = src_bq->IsPreSanitized();
        auto lazy_buf = std::make_shared<LazyPermutedBlockwiseBuffer>(
            LazyPermutedBlockwiseBuffer::Mode::kColPermute, weight.GetType(),
            rows, cols, /*row_offset=*/0, num_k_heads, num_v_heads, head_v_dim,
            block_size, src_bytes, total_blocks, may_have_fzp,
            weight.GetBufferPtr(), std::move(src_bq));
        std::weak_ptr<LazyPermutedBlockwiseBuffer> weak_buf = lazy_buf;
        auto lazy_bq = BlockwiseQuantization::CreateLazily(
            block_size, /*quantized_dimension=*/0, total_blocks,
            [weak_buf]() -> BlockwiseQuantization::MaterializedBlockwiseParams {
              if (auto buf = weak_buf.lock()) {
                return buf->EnsureMaterializedAndReturnParams();
              }
              return {};
            },
            BlockwiseQuantization::LazyOptions{
                .zero_points =
                    may_have_fzp
                        ? BlockwiseQuantization::ZeroPointPresence::
                              kMayHaveFloat
                        : BlockwiseQuantization::ZeroPointPresence::kNone,
                .pre_sanitized = pre_sanitized,
            });
        lazy_buf->BindQuantization(lazy_bq);
        weight.SetQuantization(std::move(lazy_bq));
        weight.SetBuffer(std::move(lazy_buf));
        return absl::OkStatus();
      }
    }
  }

  LockedBufferSpan<const std::byte> src_locked = src_buf.Lock();
  std::shared_ptr<const Quantization> quant = weight.GetQuantization();

  auto copy_byte_col_groups = [&]() -> absl::Status {
    const size_t total_head_groups =
        static_cast<size_t>(rows) * static_cast<size_t>(num_v_heads);
    if (src_locked.size() == 0 || src_locked.size() % total_head_groups != 0) {
      return absl::InvalidArgumentError(
          absl::StrCat("Buffer byte size ", src_locked.size(), " of '",
                       model_name, "' is not divisible by rows * num_v_heads"));
    }
    const size_t row_bytes = src_locked.size() / static_cast<size_t>(rows);
    const size_t head_bytes = row_bytes / static_cast<size_t>(num_v_heads);
    std::shared_ptr<OwningCpuBuffer> dst_buf =
        OwningCpuBuffer::AllocateAs(weight.GetType(), total_elements);
    if (dst_buf == nullptr || dst_buf->size() != src_locked.size()) {
      return absl::ResourceExhaustedError(absl::StrCat(
          "Failed to allocate reordered buffer for '", model_name, "'"));
    }
    const std::byte* src_base = src_locked.data();
    std::byte* dst_base = dst_buf->data();
    ParallelRows(rows, [&](int r_begin, int r_end) {
      for (int row = r_begin; row < r_end; ++row) {
        const std::byte* src_row =
            src_base + static_cast<size_t>(row) * row_bytes;
        std::byte* dst_row = dst_base + static_cast<size_t>(row) * row_bytes;
        for (int k = 0; k < num_k_heads; ++k) {
          for (int r = 0; r < num_v_per_k; ++r) {
            const int dst_head = k * num_v_per_k + r;
            const int src_head = r * num_k_heads + k;
            std::memcpy(dst_row + static_cast<size_t>(dst_head) * head_bytes,
                        src_row + static_cast<size_t>(src_head) * head_bytes,
                        head_bytes);
          }
        }
      }
    });
    weight.SetBuffer(std::move(dst_buf));
    return absl::OkStatus();
  };

  if (quant == nullptr) {
    if (weight.GetType() == Type::kI2 && head_v_dim % 4 != 0) {
      return absl::InvalidArgumentError(
          absl::StrCat("INT2 tensor '", model_name,
                       "' has head_v_dim not divisible by 4: ", head_v_dim));
    }
    if (weight.GetType() == Type::kI4 && head_v_dim % 2 != 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "INT4 tensor '", model_name, "' has odd head_v_dim ", head_v_dim));
    }
    return copy_byte_col_groups();
  }

  if (auto pcq = quant->As<PerChannelAffineQuantization>(); pcq.ok()) {
    if (pcq->quantized_dimension != 0) {
      return absl::InvalidArgumentError(
          absl::StrCat("Expected row-wise PerChannelAffineQuantization on '",
                       model_name, "'"));
    }
    if (weight.GetType() == Type::kI2 && head_v_dim % 4 != 0) {
      return absl::InvalidArgumentError(
          absl::StrCat("INT2 tensor '", model_name,
                       "' has head_v_dim not divisible by 4: ", head_v_dim));
    }
    if (weight.GetType() == Type::kI4 && head_v_dim % 2 != 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "INT4 tensor '", model_name, "' has odd head_v_dim ", head_v_dim));
    }
    // Scales are per output row (axis 0), so permuting input columns leaves
    // `PerChannelAffineQuantization` unchanged.
    return copy_byte_col_groups();
  }

  if (auto bq = quant->As<BlockwiseQuantization>(); bq.ok()) {
    bq->EnsureMaterialized();
    if (bq->quantized_dimension != 0 || bq->block_size <= 0 ||
        cols % bq->block_size != 0 ||
        (weight.GetType() != Type::kI2 && weight.GetType() != Type::kI4 &&
         weight.GetType() != Type::kI8)) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Unexpected BlockwiseQuantization layout on '", model_name, "'"));
    }
    const size_t blocks_per_row = static_cast<size_t>(cols / bq->block_size);
    if (bq->scales.size() != static_cast<size_t>(rows) * blocks_per_row) {
      return absl::InvalidArgumentError(
          absl::StrCat("Unexpected BlockwiseQuantization scale count on '",
                       model_name, "'"));
    }

    if (head_v_dim % bq->block_size == 0 &&
        (weight.GetType() != Type::kI4 || head_v_dim % 2 == 0) &&
        (weight.GetType() != Type::kI2 || head_v_dim % 4 == 0)) {
      // Lossless fast path (all Qwen3.5 presets have `head_v_dim = 128`, a
      // multiple of `block_size = 32`): permute quantized blocks and their
      // per-block scales/zero-points together with zero re-quantization.
      LRT_TENSOR_RETURN_IF_ERROR(copy_byte_col_groups());
      const BlockwiseQuantization& bq_ref = *bq;
      const size_t blocks_per_head =
          static_cast<size_t>(head_v_dim / bq_ref.block_size);
      std::vector<float> new_scales(bq_ref.scales.size());
      ZeroPoints new_zero_points =
          bq_ref.zero_points.Visit([&](const auto& src_zps) {
            using ElemT = typename std::decay_t<decltype(src_zps)>::value_type;
            std::vector<ElemT> new_zps = src_zps;
            const bool permute_zps = (new_zps.size() == bq_ref.scales.size());
            ParallelRows(rows, [&](int r_begin, int r_end) {
              for (int row = r_begin; row < r_end; ++row) {
                const size_t row_base =
                    static_cast<size_t>(row) * blocks_per_row;
                for (int k = 0; k < num_k_heads; ++k) {
                  for (int r = 0; r < num_v_per_k; ++r) {
                    const int dst_head = k * num_v_per_k + r;
                    const int src_head = r * num_k_heads + k;
                    const size_t dst_off =
                        row_base +
                        static_cast<size_t>(dst_head) * blocks_per_head;
                    const size_t src_off =
                        row_base +
                        static_cast<size_t>(src_head) * blocks_per_head;
                    std::copy_n(bq_ref.scales.begin() + src_off,
                                blocks_per_head, new_scales.begin() + dst_off);
                    if (permute_zps) {
                      std::copy_n(src_zps.begin() + src_off, blocks_per_head,
                                  new_zps.begin() + dst_off);
                    }
                  }
                }
              }
            });
            return ZeroPoints::From(std::move(new_zps));
          });
      auto new_bq = std::make_shared<BlockwiseQuantization>(
          std::move(new_scales), std::move(new_zero_points), bq_ref.block_size,
          bq_ref.quantized_dimension);
      new_bq->SetPreSanitized(bq_ref.IsPreSanitized());
      weight.SetQuantization(std::move(new_bq));
      return absl::OkStatus();
    }

    // Sub-block fallback for tiny synthetic test configs (`head_v_dim < 32`).
    const Type orig_type = weight.GetType();
    if (orig_type == Type::kI2 && cols % 4 != 0) {
      return absl::InvalidArgumentError(
          absl::StrCat("INT2 tensor '", model_name,
                       "' has cols not divisible by 4: ", cols));
    }
    if (orig_type == Type::kI4 && cols % 2 != 0) {
      return absl::InvalidArgumentError(
          absl::StrCat("INT4 tensor '", model_name, "' has odd cols ", cols));
    }
    const absl::Span<const int2_t> src_i2 = src_locked.As<const int2_t>();
    const absl::Span<const int4_t> src_i4 = src_locked.As<const int4_t>();
    const absl::Span<const int8_t> src_i8 = src_locked.As<const int8_t>();
    const size_t packed_per_row_i2 = static_cast<size_t>(cols / 4);
    const size_t packed_per_row_i4 = static_cast<size_t>(cols / 2);
    if ((orig_type == Type::kI2 &&
         src_i2.size() < static_cast<size_t>(rows) * packed_per_row_i2) ||
        (orig_type == Type::kI4 &&
         src_i4.size() < static_cast<size_t>(rows) * packed_per_row_i4) ||
        (orig_type == Type::kI8 && src_i8.size() < total_elements)) {
      return absl::InvalidArgumentError(
          absl::StrCat("Truncated or unmaterialized blockwise buffer on '",
                       model_name, "'"));
    }

    std::vector<float> dequant_reordered(total_elements);
    std::vector<float> row_vals(cols);
    const BlockwiseQuantization& bq_ref = *bq;
    LRT_TENSOR_RETURN_IF_ERROR(
        bq_ref.zero_points.Visit(bq_ref.scales.size(), [&](auto zp_view) {
          for (int row = 0; row < rows; ++row) {
            const size_t row_blk_base =
                static_cast<size_t>(row) * blocks_per_row;
            const float* rs = bq_ref.scales.data() + row_blk_base;
            if (orig_type == Type::kI2) {
              const int2_t* rp =
                  src_i2.data() + static_cast<size_t>(row) * packed_per_row_i2;
              for (int c = 0; c < cols; ++c) {
                const int2_t p = rp[c / 4];
                const int8_t vals[4] = {p.a, p.b, p.c, p.d};
                const int8_t q = vals[c % 4];
                const int b = c / bq_ref.block_size;
                const float zp = static_cast<float>(zp_view[row_blk_base + b]);
                row_vals[c] = (static_cast<float>(q) - zp) * rs[b];
              }
            } else if (orig_type == Type::kI4) {
              const int4_t* rp =
                  src_i4.data() + static_cast<size_t>(row) * packed_per_row_i4;
              for (int c = 0; c < cols; ++c) {
                const int8_t q = (c % 2 == 0) ? rp[c / 2].a : rp[c / 2].b;
                const int b = c / bq_ref.block_size;
                const float zp = static_cast<float>(zp_view[row_blk_base + b]);
                row_vals[c] = (static_cast<float>(q) - zp) * rs[b];
              }
            } else {
              const int8_t* rp =
                  src_i8.data() + static_cast<size_t>(row) * cols;
              for (int c = 0; c < cols; ++c) {
                const int b = c / bq_ref.block_size;
                const float zp = static_cast<float>(zp_view[row_blk_base + b]);
                row_vals[c] = (static_cast<float>(rp[c]) - zp) * rs[b];
              }
            }
            float* dst_row =
                dequant_reordered.data() + static_cast<size_t>(row) * cols;
            for (int k = 0; k < num_k_heads; ++k) {
              for (int r = 0; r < num_v_per_k; ++r) {
                const int dst_head = k * num_v_per_k + r;
                const int src_head = r * num_k_heads + k;
                std::copy_n(row_vals.data() + src_head * head_v_dim, head_v_dim,
                            dst_row + dst_head * head_v_dim);
              }
            }
          }
        }));
    TensorHandle fp32_tmp(TensorInit{.name = std::string(model_name),
                                     .type = Type::kFP32,
                                     .shape = {rows, cols},
                                     .buffer = std::move(dequant_reordered)});
    if (orig_type == Type::kI8) {
      LRT_TENSOR_ASSIGN_OR_RETURN(
          weight, QuantizeTensorToInt8Channel(model_name, fp32_tmp));
    } else {
      LRT_TENSOR_ASSIGN_OR_RETURN(weight,
                                  QuantizeTensorToQ4_0(model_name, fp32_tmp));
    }
    return absl::OkStatus();
  }

  return absl::UnimplementedError(absl::StrCat(
      "Unsupported quantization scheme on GGUF tensor '", model_name, "'"));
}

}  // namespace

absl::Status GgufLinearAttnVHeadOrderHooks::OnLoaded(
    absl::string_view weight_name, TensorHandle& weight) {
  if (num_k_heads_ <= 0 || num_v_heads_ <= 0 || num_k_heads_ == num_v_heads_) {
    return absl::OkStatus();
  }
  if (num_v_heads_ % num_k_heads_ != 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "linear_num_value_heads (", num_v_heads_,
        ") must be divisible by linear_num_key_heads (", num_k_heads_, ")"));
  }
  if (!absl::StrContains(weight_name, ".linear_attn.")) {
    return absl::OkStatus();
  }

  const int qk_dim = 2 * num_k_heads_ * head_k_dim_;
  if (absl::EndsWith(weight_name, ".linear_attn.in_proj_qkv.weight") ||
      absl::EndsWith(weight_name, ".linear_attn.conv1d.weight")) {
    return ReorderLinearAttnRows(weight_name, weight, num_k_heads_,
                                 num_v_heads_, /*row_offset=*/qk_dim,
                                 /*group_rows=*/head_v_dim_);
  }
  if (absl::EndsWith(weight_name, ".linear_attn.in_proj_z.weight")) {
    return ReorderLinearAttnRows(weight_name, weight, num_k_heads_,
                                 num_v_heads_, /*row_offset=*/0,
                                 /*group_rows=*/head_v_dim_);
  }
  if (absl::EndsWith(weight_name, ".linear_attn.in_proj_b.weight") ||
      absl::EndsWith(weight_name, ".linear_attn.in_proj_a.weight") ||
      absl::EndsWith(weight_name, ".linear_attn.A_log") ||
      absl::EndsWith(weight_name, ".linear_attn.dt_bias")) {
    return ReorderLinearAttnRows(weight_name, weight, num_k_heads_,
                                 num_v_heads_, /*row_offset=*/0,
                                 /*group_rows=*/1);
  }
  if (absl::EndsWith(weight_name, ".linear_attn.out_proj.weight")) {
    return ReorderLinearAttnCols(weight_name, weight, num_k_heads_,
                                 num_v_heads_, head_v_dim_);
  }
  return absl::OkStatus();
}

void RegisterGgufCheckpointHooks(
    ::litert::tensor::examples::LazyTensorMapping& mapping,
    const Config& config) {
  mapping.Register<SsmAToALogHooks>();
  if (config.linear_num_key_heads > 0 && config.linear_num_value_heads > 0 &&
      config.linear_num_key_heads != config.linear_num_value_heads) {
    mapping.Register<GgufLinearAttnVHeadOrderHooks>(config);
  }
  mapping.Register<Conv1dLayoutHooks>();
  mapping.Register<QuantizedScaleHooks>();
}

bool IsTextDecoderTensor(absl::string_view checkpoint_name) {
  return absl::StartsWith(checkpoint_name, "model.language_model.") ||
         checkpoint_name == kLmHead;
}

absl::flat_hash_map<std::string, std::string> TextDecoderNameMapping(
    absl::Span<const std::string> checkpoint_names) {
  return common::IdentityNameMapping(checkpoint_names, &IsTextDecoderTensor);
}

namespace {

std::string MapGgufTensorName(absl::string_view gguf_name) {
  if (gguf_name == "token_embd.weight") return std::string(kEmbedTokens);
  if (gguf_name == "output_norm.weight") return std::string(kFinalNorm);
  if (gguf_name == "output.weight") return std::string(kLmHead);

  absl::string_view rest = gguf_name;
  if (!absl::ConsumePrefix(&rest, "blk.")) return "";
  const size_t dot = rest.find('.');
  if (dot == absl::string_view::npos) return "";
  int layer_idx = -1;
  if (!absl::SimpleAtoi(rest.substr(0, dot), &layer_idx) || layer_idx < 0) {
    return "";
  }
  const absl::string_view suffix = rest.substr(dot + 1);
  if (suffix == "attn_norm.weight") return InputLayerNorm(layer_idx);
  if (suffix == "post_attention_norm.weight") {
    return PostAttentionLayerNorm(layer_idx);
  }
  if (suffix == "ffn_gate.weight") return MlpGateProj(layer_idx);
  if (suffix == "ffn_up.weight") return MlpUpProj(layer_idx);
  if (suffix == "ffn_down.weight") return MlpDownProj(layer_idx);

  // Full attention (`self_attn.*`).
  if (suffix == "attn_q.weight") return AttnQProj(layer_idx);
  if (suffix == "attn_k.weight") return AttnKProj(layer_idx);
  if (suffix == "attn_v.weight") return AttnVProj(layer_idx);
  if (suffix == "attn_output.weight") return AttnOProj(layer_idx);
  if (suffix == "attn_q_norm.weight") return AttnQNorm(layer_idx);
  if (suffix == "attn_k_norm.weight") return AttnKNorm(layer_idx);

  // Gated DeltaNet (`linear_attn.*`).
  if (suffix == "attn_qkv.weight") return LinearAttnInProjQkv(layer_idx);
  if (suffix == "attn_gate.weight") return LinearAttnInProjZ(layer_idx);
  if (suffix == "ssm_beta.weight") return LinearAttnInProjB(layer_idx);
  if (suffix == "ssm_alpha.weight") return LinearAttnInProjA(layer_idx);
  if (suffix == "ssm_conv1d.weight") return LinearAttnConv1d(layer_idx);
  if (suffix == "ssm_a") return LinearAttnALog(layer_idx);
  if (suffix == "ssm_dt.bias") return LinearAttnDtBias(layer_idx);
  if (suffix == "ssm_norm.weight") return LinearAttnNorm(layer_idx);
  if (suffix == "ssm_out.weight") return LinearAttnOutProj(layer_idx);

  return "";
}

}  // namespace

absl::flat_hash_map<std::string, std::string> GgufTextDecoderNameMapping(
    absl::Span<const std::string> gguf_names) {
  absl::flat_hash_map<std::string, std::string> mapping;
  for (const std::string& gguf_name : gguf_names) {
    std::string model_name = MapGgufTensorName(gguf_name);
    if (!model_name.empty()) {
      mapping.emplace(gguf_name, std::move(model_name));
    }
  }
  return mapping;
}

common::WeightMap DeclareWeights(const Config& c) {
  // Synthetic initialization scales (`init_scale`) used only by
  // `WeightMap::CreateSynthetic()` for hermetic unit tests and `--synthetic`
  // benchmark runs; ignored when loading real safetensors or GGUF checkpoints.
  const float proj_scale =
      c.hidden_size >= 256 ? 1.0f / std::sqrt(static_cast<float>(c.hidden_size))
                           : 0.5f;
  const float out_scale = proj_scale * 0.5f;
  const float norm_scale = 0.25f;
  const float embed_scale = proj_scale;

  common::WeightMap map;
  for (int l = 0; l < c.num_hidden_layers; ++l) {
    map.Add(InputLayerNorm(l), {c.hidden_size}, norm_scale);
    map.Add(PostAttentionLayerNorm(l), {c.hidden_size}, norm_scale);
    if (c.GetLayerType(l) == LayerType::kFullAttention) {
      map.Add(AttnQProj(l), {c.QueryProjectionDim(), c.hidden_size},
              proj_scale);
      map.Add(AttnKProj(l), {c.KvProjectionDim(), c.hidden_size}, proj_scale);
      map.Add(AttnVProj(l), {c.KvProjectionDim(), c.hidden_size}, proj_scale);
      map.Add(AttnOProj(l), {c.hidden_size, c.num_attention_heads * c.head_dim},
              out_scale);
      map.Add(AttnQNorm(l), {c.head_dim}, norm_scale);
      map.Add(AttnKNorm(l), {c.head_dim}, norm_scale);
    } else {
      map.Add(LinearAttnInProjQkv(l), {c.LinearConvDim(), c.hidden_size},
              proj_scale);
      map.Add(LinearAttnInProjZ(l), {c.LinearValueDim(), c.hidden_size},
              proj_scale);
      map.Add(LinearAttnInProjB(l), {c.linear_num_value_heads, c.hidden_size},
              proj_scale);
      map.Add(LinearAttnInProjA(l), {c.linear_num_value_heads, c.hidden_size},
              proj_scale);
      map.Add(LinearAttnConv1d(l),
              {c.LinearConvDim(), 1, c.linear_conv_kernel_dim}, 1.0f);
      map.Add(LinearAttnALog(l), {c.linear_num_value_heads}, 2.0f);
      map.Add(LinearAttnDtBias(l), {c.linear_num_value_heads}, 4.0f);
      map.Add(LinearAttnNorm(l), {c.linear_value_head_dim}, 0.5f,
              /*init_offset=*/1.0f);
      map.Add(LinearAttnOutProj(l), {c.hidden_size, c.LinearValueDim()},
              out_scale);
    }
    map.Add(MlpGateProj(l), {c.intermediate_size, c.hidden_size}, proj_scale);
    map.Add(MlpUpProj(l), {c.intermediate_size, c.hidden_size}, proj_scale);
    map.Add(MlpDownProj(l), {c.hidden_size, c.intermediate_size}, out_scale);
  }
  map.Add(std::string(kFinalNorm), {c.hidden_size}, norm_scale);
  map.Add(std::string(kEmbedTokens), {c.vocab_size, c.hidden_size},
          embed_scale);
  if (!c.tie_word_embeddings) {
    map.Add(std::string(kLmHead), {c.vocab_size, c.hidden_size}, embed_scale);
  }
  return map;
}

}  // namespace litert::tensor::models::qwen3_5::weights
