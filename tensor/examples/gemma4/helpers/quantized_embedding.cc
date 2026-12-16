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

#include "tensor/examples/gemma4/helpers/quantized_embedding.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::examples::gemma4 {

GemmaEmbeddingTable::GemmaEmbeddingTable(TensorHandle tensor, int vocab_size,
                                         int emb_dim, Type type)
    : tensor_(std::move(tensor)),
      buffer_(tensor_.GetBufferPtr()),
      vocab_size_(vocab_size),
      emb_dim_(emb_dim),
      type_(type) {}

int32_t GemmaEmbeddingTable::ClampTokenId(int32_t token_id) const {
  if (token_id < 0 || token_id >= vocab_size_) {
    ABSL_LOG(WARNING) << "Token ID " << token_id << " out of range [0, "
                      << vocab_size_ << "), using 0";
    return 0;
  }
  return token_id;
}

absl::Status GemmaEmbeddingTable::Lookup(absl::Span<const int32_t> token_ids,
                                         absl::Span<float> output) const {
  if (emb_dim_ <= 0 ||
      token_ids.size() > output.size() / static_cast<size_t>(emb_dim_)) {
    return absl::InvalidArgumentError(
        "Output buffer is smaller than requested lookup size");
  }

  for (size_t i = 0; i < token_ids.size(); ++i) {
    const int32_t token_id = ClampTokenId(token_ids[i]);
    LRT_TENSOR_RETURN_IF_ERROR(
        DecodeRow(token_id, 0, emb_dim_, output.data() + i * emb_dim_));
  }
  return absl::OkStatus();
}

absl::Status GemmaEmbeddingTable::LookupPerLayer(
    absl::Span<const int32_t> token_ids, int num_layers, int per_layer_dim,
    absl::Span<std::vector<float>> output_per_layer) const {
  if (output_per_layer.size() < static_cast<size_t>(num_layers)) {
    return absl::InvalidArgumentError("output_per_layer size mismatch");
  }
  if (emb_dim_ < num_layers * per_layer_dim) {
    return absl::InvalidArgumentError(
        "Embedding dimension smaller than num_layers * per_layer_dim");
  }
  const size_t seq_len = token_ids.size();
  for (size_t l = 0; l < num_layers; ++l) {
    if (output_per_layer[l].size() < seq_len * per_layer_dim) {
      return absl::InvalidArgumentError(
          absl::StrCat("Layer ", l, " output size is too small."));
    }
  }

  for (size_t s = 0; s < seq_len; ++s) {
    const int32_t token_id = ClampTokenId(token_ids[s]);
    for (int l = 0; l < num_layers; ++l) {
      const int col_start = l * per_layer_dim;
      float* dst = output_per_layer[l].data() + s * per_layer_dim;
      LRT_TENSOR_RETURN_IF_ERROR(
          DecodeRow(token_id, col_start, per_layer_dim, dst));
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<std::vector<LockedBufferSpan<const float>>>
GemmaEmbeddingTable::LookupPerLayer(int32_t token_id, int num_layers,
                                    int per_layer_dim) const {
  if (emb_dim_ < num_layers * per_layer_dim) {
    return absl::InvalidArgumentError(
        "Embedding dimension smaller than num_layers * per_layer_dim");
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(LockedBufferSpan<const float> full_row,
                              Lookup(token_id));

  std::vector<LockedBufferSpan<const float>> result;
  result.reserve(num_layers);
  for (int l = 0; l < num_layers; ++l) {
    result.push_back(full_row.SubSpan(l * per_layer_dim, per_layer_dim));
  }
  return result;
}

namespace {

// Extracts the `bit`-wide value at offset `col` from `raw_bytes`
//
// Note: Sub-byte data is assumed to be stored in little-endian order. Signed
// values are stored in two's complement.
constexpr int8_t ExtractPackedField(const uint8_t* const row_data,
                                    const int col, const int bits,
                                    const int fields_per_byte,
                                    const bool is_signed) {
  const int byte_index = col / fields_per_byte;
  const int sub_byte_index = col % fields_per_byte;
  const int shift = sub_byte_index * bits;
  const unsigned int bits_mask = (1 << bits) - 1;
  const unsigned int bits_msb = 1 << (bits - 1);
  const uint8_t field = (row_data[byte_index] >> shift) & bits_mask;
  return (is_signed && (field & bits_msb))
             ? static_cast<int8_t>(field - (1 << bits))
             : static_cast<int8_t>(field);
}

// Lookup for FP32 stored embeddings.
class Fp32GemmaEmbeddingTable : public GemmaEmbeddingTable {
 public:
  Fp32GemmaEmbeddingTable(TensorHandle tensor, int vocab_size, int emb_dim,
                          LockedBufferSpan<const float> locked_span)
      : GemmaEmbeddingTable(std::move(tensor), vocab_size, emb_dim,
                            Type::kFP32),
        locked_span_(std::move(locked_span)) {}

  absl::StatusOr<LockedBufferSpan<const float>> Lookup(
      int32_t token_id) const override {
    token_id = ClampTokenId(token_id);
    // The offset doesn't fit in an `int` for large tables, e.g. from token
    // 199729 in the E4B per-layer embedding table (10752 columns).
    return locked_span_.SubSpan(
        static_cast<size_t>(token_id) * static_cast<size_t>(emb_dim_),
        emb_dim_);
  }

 protected:
  absl::Status DecodeRow(int32_t row, int col_start, int num_cols,
                         float* dst) const override {
    std::copy_n(
        locked_span_.data() + static_cast<size_t>(row) * emb_dim_ + col_start,
        num_cols, dst);
    return absl::OkStatus();
  }

 private:
  LockedBufferSpan<const float> locked_span_;
};

// Lookup for BF16 stored embeddings.
//
// The table stays BF16 (e.g. in the memory mapped checkpoint): only the rows
// that are looked up are converted to FP32.
class Bf16GemmaEmbeddingTable : public GemmaEmbeddingTable {
 public:
  Bf16GemmaEmbeddingTable(TensorHandle tensor, int vocab_size, int emb_dim,
                          LockedBufferSpan<const bf16_t> locked_span)
      : GemmaEmbeddingTable(std::move(tensor), vocab_size, emb_dim,
                            Type::kBF16),
        locked_span_(std::move(locked_span)) {}

  absl::StatusOr<LockedBufferSpan<const float>> Lookup(
      int32_t token_id) const override {
    token_id = ClampTokenId(token_id);
    auto buffer = std::make_unique<float[]>(emb_dim_);
    LRT_TENSOR_RETURN_IF_ERROR(DecodeRow(token_id, 0, emb_dim_, buffer.get()));
    return LockedBufferSpan<const float>(std::move(buffer), emb_dim_);
  }

 protected:
  absl::Status DecodeRow(int32_t row, int col_start, int num_cols,
                         float* dst) const override {
    const bf16_t* src =
        locked_span_.data() + static_cast<size_t>(row) * emb_dim_ + col_start;
    std::copy_n(src, num_cols, dst);
    return absl::OkStatus();
  }

 private:
  LockedBufferSpan<const bf16_t> locked_span_;
};

// On-the-fly dequantizing embedding table implementation for INT4 and INT8.
class QuantizedGemmaEmbeddingTable : public GemmaEmbeddingTable {
 public:
  QuantizedGemmaEmbeddingTable(
      TensorHandle tensor, int vocab_size, int emb_dim, Type type,
      LockedBufferSpan<const uint8_t> locked_span,
      std::shared_ptr<const PerChannelAffineQuantization> per_channel_quant,
      std::shared_ptr<const BlockwiseQuantization> blockwise_quant,
      size_t expected_zp_count)
      : GemmaEmbeddingTable(std::move(tensor), vocab_size, emb_dim, type),
        locked_span_(std::move(locked_span)),
        per_channel_quant_(std::move(per_channel_quant)),
        blockwise_quant_(std::move(blockwise_quant)),
        expected_zp_count_(expected_zp_count) {}

  absl::StatusOr<LockedBufferSpan<const float>> Lookup(
      int32_t token_id) const override {
    token_id = ClampTokenId(token_id);
    auto buffer = std::make_unique<float[]>(emb_dim_);
    LRT_TENSOR_RETURN_IF_ERROR(DecodeRow(token_id, 0, emb_dim_, buffer.get()));
    return LockedBufferSpan<const float>(std::move(buffer), emb_dim_);
  }

 protected:
  absl::Status DecodeRow(int32_t row, int col_start, int num_cols,
                         float* dst) const override {
    const uint8_t* raw_bytes = locked_span_.data();
    const auto decode_with_params = [&](absl::Span<const float> scales,
                                        const ZeroPoints& zps) {
      return zps.Visit(expected_zp_count_, [&](auto zp_view) {
        if (type_ == Type::kI2 || type_ == Type::kI4 || type_ == Type::kU4) {
          const int bits = BitSize(type_);
          const int fields_per_byte = NumElements(type_);
          const bool is_signed = type_ != Type::kU4;
          const size_t row_byte_offset =
              static_cast<size_t>(row) * (emb_dim_ / fields_per_byte);

          if (blockwise_quant_ != nullptr) {
            const int block_size = blockwise_quant_->block_size;
            const int num_blocks_per_row = emb_dim_ / block_size;
            const size_t row_block_offset =
                static_cast<size_t>(row) * num_blocks_per_row;
            const float* row_scales = scales.data() + row_block_offset;

            for (int c = 0; c < num_cols; ++c) {
              const int col = col_start + c;
              const int8_t val =
                  ExtractPackedField(raw_bytes + row_byte_offset, col, bits,
                                     fields_per_byte, is_signed);
              const size_t block_in_row = col / block_size;
              const size_t block_idx = row_block_offset + block_in_row;
              const float zp = static_cast<float>(zp_view[block_idx]);
              const float scale = row_scales[block_in_row];
              dst[c] = (static_cast<float>(val) - zp) * scale;
            }
          } else if (per_channel_quant_ != nullptr) {
            const float scale = scales[row];
            const float zp = static_cast<float>(zp_view[row]);
            for (int c = 0; c < num_cols; ++c) {
              const int8_t val =
                  ExtractPackedField(raw_bytes + row_byte_offset, col_start + c,
                                     bits, fields_per_byte, is_signed);
              dst[c] = (static_cast<float>(val) - zp) * scale;
            }
          }
        } else if (type_ == Type::kI8) {
          const int8_t* int8_bytes = reinterpret_cast<const int8_t*>(raw_bytes);
          const size_t row_offset =
              static_cast<size_t>(row) * emb_dim_ + col_start;

          if (per_channel_quant_ != nullptr) {
            const float scale = scales[row];
            const float zp = static_cast<float>(zp_view[row]);
            for (int c = 0; c < num_cols; ++c) {
              dst[c] =
                  (static_cast<float>(int8_bytes[row_offset + c]) - zp) * scale;
            }
          } else if (blockwise_quant_ != nullptr) {
            const int block_size = blockwise_quant_->block_size;
            const int num_blocks_per_row = emb_dim_ / block_size;
            const size_t row_block_offset =
                static_cast<size_t>(row) * num_blocks_per_row;
            const float* row_scales = scales.data() + row_block_offset;

            for (int c = 0; c < num_cols; ++c) {
              const int col = col_start + c;
              const size_t block_in_row = col / block_size;
              const size_t block_idx = row_block_offset + block_in_row;
              const float zp = static_cast<float>(zp_view[block_idx]);
              const float scale = row_scales[block_in_row];
              dst[c] =
                  (static_cast<float>(int8_bytes[row_offset + c]) - zp) * scale;
            }
          }
        }
      });
    };

    if (per_channel_quant_ != nullptr) {
      return decode_with_params(per_channel_quant_->scales,
                                per_channel_quant_->zero_points);
    }

    absl::Status status;
    const auto decode_blockwise = [&](absl::Span<const float> scales,
                                      const ZeroPoints& zps) {
      if (scales.size() != expected_zp_count_) {
        status = absl::FailedPreconditionError(
            absl::StrCat("Expected ", expected_zp_count_,
                         " embedding table scales, got ", scales.size()));
        return;
      }
      status = decode_with_params(scales, zps);
    };
    if (!blockwise_quant_->WithMaterializedParams(decode_blockwise)) {
      blockwise_quant_->EnsureMaterialized();
      if (!blockwise_quant_->WithMaterializedParams(decode_blockwise)) {
        return absl::FailedPreconditionError(
            "Failed to materialize blockwise embedding quantization "
            "parameters.");
      }
    }
    return status;
  }

  LockedBufferSpan<const uint8_t> locked_span_;
  std::shared_ptr<const PerChannelAffineQuantization> per_channel_quant_;
  std::shared_ptr<const BlockwiseQuantization> blockwise_quant_;
  size_t expected_zp_count_ = 0;
};

// Returns `rows * per_row`, or an error if it doesn't fit in `size_t`.
absl::StatusOr<size_t> CheckedTableSize(int rows, uint64_t per_row) {
  const uint64_t num_rows = static_cast<uint64_t>(rows);
  if (per_row != 0 && num_rows > std::numeric_limits<size_t>::max() / per_row) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Embedding table size ", rows, " x ", per_row, " overflows size_t"));
  }
  return static_cast<size_t>(num_rows * per_row);
}

// Locks `buffer` and checks that the span holds at least `expected_bytes`.
// `Buffer::ByteSize()` is metadata only: a buffer can report enough bytes and
// still fail to lock or lock a shorter span.
absl::StatusOr<LockedBufferSpan<const std::byte>> LockTable(
    Buffer& buffer, size_t expected_bytes) {
  LockedBufferSpan<const std::byte> locked = buffer.Lock();
  if (locked.data() == nullptr || locked.size() < expected_bytes) {
    return absl::FailedPreconditionError(
        absl::StrCat("Locked embedding table holds ", locked.size(),
                     " bytes, expected ", expected_bytes));
  }
  return locked;
}

}  // namespace

absl::StatusOr<std::unique_ptr<GemmaEmbeddingTable>>
GemmaEmbeddingTable::Create(TensorHandle tensor, int expected_emb_dim) {
  if (tensor.GetShape().size() != 2) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Embedding table must be 2D, got rank ", tensor.GetShape().size()));
  }
  const int vocab_size = tensor.GetShape()[0];
  int emb_dim = tensor.GetShape()[1];
  if (vocab_size <= 0 || emb_dim <= 0) {
    return absl::InvalidArgumentError(
        "Embedding table dimensions must be positive");
  }
  if (expected_emb_dim < 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Expected embedding dimension must not be negative, got ",
        expected_emb_dim));
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(Buffer & buffer, tensor.GetBuffer());
  LRT_TENSOR_ASSIGN_OR_RETURN(const size_t buffer_bytes, buffer.ByteSize());
  const Type type = tensor.GetType();
  auto quant = tensor.GetQuantization();

  if (quant != nullptr) {
    // `DecodeRow` only knows how to unpack these element types.
    if (type != Type::kI2 && type != Type::kI4 && type != Type::kU4 &&
        type != Type::kI8) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Unsupported quantized embedding element type: ", ToString(type)));
    }
    // Share the tensor's quantization parameters instead of copying them: the
    // scales of a quantized per-layer embedding table take tens to hundreds of
    // MiB.
    std::shared_ptr<const PerChannelAffineQuantization> per_channel_quant;
    std::shared_ptr<const BlockwiseQuantization> blockwise_quant;
    int quantized_dimension = 0;
    if (quant->As<const PerChannelAffineQuantization>().ok()) {
      per_channel_quant =
          std::static_pointer_cast<const PerChannelAffineQuantization>(quant);
      quantized_dimension = per_channel_quant->quantized_dimension;
    } else if (quant->As<const BlockwiseQuantization>().ok()) {
      blockwise_quant =
          std::static_pointer_cast<const BlockwiseQuantization>(quant);
      blockwise_quant->EnsureMaterialized();
      quantized_dimension = blockwise_quant->quantized_dimension;
    } else {
      return absl::InvalidArgumentError(
          "Unsupported quantization format for embedding table");
    }
    // Each row (token) has its own scales.
    if (quantized_dimension != 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Embedding table must be quantized along dimension 0, got ",
          quantized_dimension));
    }

    // Tensor shapes count logical elements, including for packed INT4. Some
    // loaders give sub-byte tables their physical shape instead (one column
    // per byte), which holds `fields_per_byte` logical values per column.
    const uint64_t fields_per_byte = NumElements(type);
    const auto is_physical_shape_of = [&](uint64_t logical_dim) {
      return fields_per_byte > 1 &&
             static_cast<uint64_t>(emb_dim) * fields_per_byte == logical_dim;
    };
    int logical_emb_dim = emb_dim;
    if (expected_emb_dim > 0) {
      if (expected_emb_dim != emb_dim &&
          !is_physical_shape_of(static_cast<uint64_t>(expected_emb_dim))) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Embedding table has ", emb_dim, " ", ToString(type),
            " columns, expected ", expected_emb_dim));
      }
      logical_emb_dim = expected_emb_dim;
    } else if (blockwise_quant != nullptr && blockwise_quant->block_size > 0 &&
               !blockwise_quant->scales.empty() &&
               blockwise_quant->scales.size() %
                       static_cast<size_t>(vocab_size) ==
                   0) {
      // Without an expected dimension, the scales tell a physical shape apart
      // from a logical one.
      const uint64_t computed_dim =
          static_cast<uint64_t>(blockwise_quant->scales.size() /
                                static_cast<size_t>(vocab_size)) *
          static_cast<uint64_t>(blockwise_quant->block_size);
      if (is_physical_shape_of(computed_dim) &&
          computed_dim <= std::numeric_limits<int>::max()) {
        logical_emb_dim = static_cast<int>(computed_dim);
      }
    }

    // Sub-byte packed data with a dimension that isn't a multiple of the
    // elements-per-byte means either padding or rows that change mid-byte. We
    // don't support that.
    if ((type == Type::kI4 || type == Type::kU4) && logical_emb_dim % 2 != 0) {
      return absl::InvalidArgumentError(
          absl::StrCat(ToString(type), " embedding dimension must be even, ",
                       "got ", logical_emb_dim));
    }
    if (type == Type::kI2 && logical_emb_dim % 4 != 0) {
      return absl::InvalidArgumentError(
          absl::StrCat("INT2 embedding dimension must be a multiple of 4, got ",
                       logical_emb_dim));
    }

    size_t expected_zp_count = static_cast<size_t>(vocab_size);
    if (per_channel_quant != nullptr) {
      LRT_TENSOR_RETURN_IF_ERROR(
          per_channel_quant->zero_points.Validate<float>(expected_zp_count));
    } else if (blockwise_quant != nullptr) {
      if (blockwise_quant->block_size <= 0 ||
          logical_emb_dim % blockwise_quant->block_size != 0) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Invalid blockwise block_size ", blockwise_quant->block_size,
            " for embedding dimension ", logical_emb_dim));
      }
      LRT_TENSOR_ASSIGN_OR_RETURN(
          expected_zp_count,
          CheckedTableSize(vocab_size,
                        logical_emb_dim / blockwise_quant->block_size));
      LRT_TENSOR_RETURN_IF_ERROR(
          blockwise_quant->zero_points.Validate<float>(expected_zp_count));
    }
    // `DecodeRow` reads one scale per row (per-channel) or per block
    // (blockwise).
    const size_t num_scales = per_channel_quant != nullptr
                                  ? per_channel_quant->scales.size()
                                  : blockwise_quant->scales.size();
    if (num_scales != expected_zp_count) {
      return absl::InvalidArgumentError(
          absl::StrCat("Expected ", expected_zp_count,
                       " embedding table scales, got ", num_scales));
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(
        const size_t expected_bytes,
        CheckedTableSize(vocab_size, BufferSize(type, logical_emb_dim)));
    if (buffer_bytes < expected_bytes) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Embedding table buffer holds ", buffer_bytes, " bytes, expected ",
          expected_bytes, " for ", vocab_size, " rows of ", logical_emb_dim,
          " ", ToString(type), " values"));
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(LockedBufferSpan<const std::byte> locked,
                                LockTable(buffer, expected_bytes));

    return std::make_unique<QuantizedGemmaEmbeddingTable>(
        std::move(tensor), vocab_size, logical_emb_dim, type,
        locked.As<const uint8_t>(), std::move(per_channel_quant),
        std::move(blockwise_quant), expected_zp_count);
  }

  if (type != Type::kFP32 && type != Type::kBF16) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Unquantized embedding table must be FP32 or BF16, got ",
        ToString(type)));
  }

  // Rows are `emb_dim` values apart.
  if (expected_emb_dim > 0 && expected_emb_dim != emb_dim) {
    return absl::InvalidArgumentError(
        absl::StrCat("Embedding table has ", emb_dim, " columns, expected ",
                     expected_emb_dim));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(
      const size_t expected_bytes,
      CheckedTableSize(vocab_size,
                       static_cast<uint64_t>(emb_dim) * (BitSize(type) / 8)));
  if (buffer_bytes < expected_bytes) {
    return absl::InvalidArgumentError(
        absl::StrCat("Embedding table buffer holds ", buffer_bytes,
                     " bytes, expected ", expected_bytes));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(LockedBufferSpan<const std::byte> locked,
                              LockTable(buffer, expected_bytes));
  if (type == Type::kBF16) {
    return std::make_unique<Bf16GemmaEmbeddingTable>(
        std::move(tensor), vocab_size, emb_dim, locked.As<const bf16_t>());
  }
  return std::make_unique<Fp32GemmaEmbeddingTable>(
      std::move(tensor), vocab_size, emb_dim, locked.As<const float>());
}

}  // namespace litert::tensor::examples::gemma4
