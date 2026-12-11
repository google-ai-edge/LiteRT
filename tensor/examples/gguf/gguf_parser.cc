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

#include "tensor/examples/gguf/gguf_parser.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ggml.h"  // from @llama_cpp
#include "gguf.h"  // from @llama_cpp
#include "tensor/examples/gguf/gguf_header_reader.h"
#include "tensor/utils/mapped_file.h"

namespace litert {
namespace tensor {

namespace {

std::string FormatScalarElement(gguf_type type, const void* data, size_t idx) {
  switch (type) {
    case GGUF_TYPE_UINT8:
      return std::to_string(static_cast<const uint8_t*>(data)[idx]);
    case GGUF_TYPE_INT8:
      return std::to_string(static_cast<const int8_t*>(data)[idx]);
    case GGUF_TYPE_UINT16:
      return std::to_string(static_cast<const uint16_t*>(data)[idx]);
    case GGUF_TYPE_INT16:
      return std::to_string(static_cast<const int16_t*>(data)[idx]);
    case GGUF_TYPE_UINT32:
      return std::to_string(static_cast<const uint32_t*>(data)[idx]);
    case GGUF_TYPE_INT32:
      return std::to_string(static_cast<const int32_t*>(data)[idx]);
    case GGUF_TYPE_FLOAT32:
      return std::to_string(static_cast<const float*>(data)[idx]);
    case GGUF_TYPE_BOOL:
      return static_cast<const int8_t*>(data)[idx] != 0 ? "true" : "false";
    case GGUF_TYPE_UINT64:
      return std::to_string(static_cast<const uint64_t*>(data)[idx]);
    case GGUF_TYPE_INT64:
      return std::to_string(static_cast<const int64_t*>(data)[idx]);
    case GGUF_TYPE_FLOAT64:
      return std::to_string(static_cast<const double*>(data)[idx]);
    default:
      return "";
  }
}

std::string FormatMetadataValue(const gguf_context* ctx, int64_t key_id) {
  const gguf_type kv_type = gguf_get_kv_type(ctx, key_id);
  switch (kv_type) {
    case GGUF_TYPE_UINT8:
      return std::to_string(gguf_get_val_u8(ctx, key_id));
    case GGUF_TYPE_INT8:
      return std::to_string(gguf_get_val_i8(ctx, key_id));
    case GGUF_TYPE_UINT16:
      return std::to_string(gguf_get_val_u16(ctx, key_id));
    case GGUF_TYPE_INT16:
      return std::to_string(gguf_get_val_i16(ctx, key_id));
    case GGUF_TYPE_UINT32:
      return std::to_string(gguf_get_val_u32(ctx, key_id));
    case GGUF_TYPE_INT32:
      return std::to_string(gguf_get_val_i32(ctx, key_id));
    case GGUF_TYPE_FLOAT32:
      return std::to_string(gguf_get_val_f32(ctx, key_id));
    case GGUF_TYPE_BOOL:
      return gguf_get_val_bool(ctx, key_id) ? "true" : "false";
    case GGUF_TYPE_STRING:
      return absl::StrCat("\"", gguf_get_val_str(ctx, key_id), "\"");
    case GGUF_TYPE_UINT64:
      return std::to_string(gguf_get_val_u64(ctx, key_id));
    case GGUF_TYPE_INT64:
      return std::to_string(gguf_get_val_i64(ctx, key_id));
    case GGUF_TYPE_FLOAT64:
      return std::to_string(gguf_get_val_f64(ctx, key_id));
    case GGUF_TYPE_ARRAY: {
      const gguf_type item_type = gguf_get_arr_type(ctx, key_id);
      const size_t len = gguf_get_arr_n(ctx, key_id);
      std::string res = "[";
      const size_t limit = len < 10 ? len : 10;
      const void* raw = item_type == GGUF_TYPE_STRING
                            ? nullptr
                            : gguf_get_arr_data(ctx, key_id);
      for (size_t i = 0; i < limit; ++i) {
        if (i > 0) res += ", ";
        if (item_type == GGUF_TYPE_STRING) {
          absl::StrAppend(&res, "\"", gguf_get_arr_str(ctx, key_id, i), "\"");
        } else {
          res += FormatScalarElement(item_type, raw, i);
        }
      }
      if (len > 10) {
        res += ", ...";
      }
      res += ']';
      return res;
    }
    default:
      return "";
  }
}

size_t ReadHeaderFramedCallback(void* userdata, void* output, uint64_t offset,
                                size_t len) {
  const auto span = *static_cast<const absl::Span<const uint8_t>*>(userdata);
  if (offset < span.size()) {
    const size_t avail = span.size() - static_cast<size_t>(offset);
    const size_t to_copy = len < avail ? len : avail;
    std::memcpy(output, span.data() + offset, to_copy);
    if (to_copy < len) {
      std::memset(static_cast<uint8_t*>(output) + to_copy, 0, len - to_copy);
    }
  } else {
    std::memset(output, 0, len);
  }
  return len;
}

// Clamps `[sub_offset, sub_offset + sub_length)` inside `info` against
// `file_size` using 64-bit arithmetic so an oversized or unvalidated
// `GgufTensorInfo` cannot wrap `size_t` or truncate on 32-bit targets.
std::optional<std::pair<size_t, size_t>> ClampTensorSubRange(
    size_t file_size, uint64_t tensor_data_offset, const GgufTensorInfo& info,
    size_t sub_offset, size_t sub_length) {
  const uint64_t file_size_u64 = file_size;
  if (info.size_bytes == 0 || sub_length == 0 ||
      tensor_data_offset >= file_size_u64 ||
      info.offset >= file_size_u64 - tensor_data_offset) {
    return std::nullopt;
  }
  const uint64_t base = tensor_data_offset + info.offset;
  const uint64_t clamped_size =
      std::min<uint64_t>(info.size_bytes, file_size_u64 - base);
  if (sub_offset >= clamped_size) {
    return std::nullopt;
  }
  const size_t avail = static_cast<size_t>(clamped_size - sub_offset);
  return std::pair<size_t, size_t>{static_cast<size_t>(base) + sub_offset,
                                   std::min(sub_length, avail)};
}

}  // namespace

GgufParser::~GgufParser() = default;

absl::Status GgufParser::Load(const std::string& file_path) {
  fast_header_.reset();
  mapped_file_.Reset();

  file_path_ = file_path;
  tensor_infos_.clear();
  metadata_.clear();
  tensor_name_to_index_.clear();
  tensor_data_offset_ = 0;

  const char* nocache_env = std::getenv("LRT_GGUF_NOCACHE");
  const bool bypass_os_cache =
      nocache_env == nullptr || absl::string_view(nocache_env) != "0";
  // Hint macOS/iOS `MAP_NOCACHE` for multi-GB GGUF shards (>= 2 GiB) so
  // host-only tables (e.g. 9.77 GiB PLE) and cold weight repacking do not
  // pollute unified RAM.
  constexpr size_t kLargeGgufThresholdBytes = 2ULL << 30;
  absl::StatusOr<MappedFile> mapped_file = MappedFile::OpenReadOnly(
      file_path, MappedFileOptions{
                     .random_access = false,
                     .bypass_os_cache = bypass_os_cache,
                     .min_bytes_for_cache_bypass = kLargeGgufThresholdBytes});
  if (!mapped_file.ok()) {
    return mapped_file.status();
  }
  mapped_file_ = *std::move(mapped_file);
  const size_t file_size = mapped_file_.size();
  const absl::Span<const uint8_t> mapped_span = mapped_file_.span();
  if (absl::StatusOr<FastGgufHeader> fast = FastGgufHeader::Parse(mapped_span);
      fast.ok()) {
    const auto& kvs = fast->kvs();
    metadata_.reserve(kvs.size());
    for (size_t i = 0; i < kvs.size(); ++i) {
      metadata_.push_back({
          .key = std::string(kvs[i].key),
          .type = static_cast<uint32_t>(kvs[i].type),
          .value = fast->FormatMetadataValue(static_cast<int64_t>(i)),
      });
    }
    const auto& tensors = fast->tensors();
    tensor_infos_.reserve(tensors.size());
    for (size_t i = 0; i < tensors.size(); ++i) {
      const FastGgufHeader::TensorEntry& t = tensors[i];
      GgufTensorInfo info;
      info.name = std::string(t.name);
      int n_dims = 1;
      for (int d = GGML_MAX_DIMS - 1; d >= 1; --d) {
        if (t.ne[d] > 1) {
          n_dims = d + 1;
          break;
        }
      }
      info.dimensions.reserve(n_dims);
      for (int d = 0; d < n_dims; ++d) {
        info.dimensions.push_back(static_cast<uint64_t>(t.ne[d]));
      }
      if (info.dimensions.size() == 1 && t.ne[0] >= 32 &&
          t.type != GGML_TYPE_F32 && t.type != GGML_TYPE_I8) {
        info.dimensions.push_back(1);
      }
      info.type = static_cast<uint32_t>(t.type);
      info.offset = t.offset;
      info.size_bytes = t.size_bytes;
      tensor_name_to_index_[info.name] = i;
      tensor_infos_.push_back(std::move(info));
    }
    tensor_data_offset_ = fast->data_offset();
    fast_header_ = *std::move(fast);
    return absl::OkStatus();
  }
  gguf_init_params params = {.no_alloc = true, .ctx = nullptr};
  // `gguf_init_from_callback` parses the header, metadata KVs, tensor infos,
  // and aligned data offset via libgguf without allocating tensor buffers;
  // setting `max_expected_size = file_size + GGUF_DEFAULT_ALIGNMENT` also
  // allows header-only synthetic test files that omit trailing alignment
  // padding before the tensor data blob.
  gguf_context* ctx = gguf_init_from_callback(
      ReadHeaderFramedCallback,
      const_cast<absl::Span<const uint8_t>*>(&mapped_span),
      /*max_chunk_read=*/0, file_size + GGUF_DEFAULT_ALIGNMENT, params);
  if (ctx == nullptr) {
    mapped_file_.Reset();
    return absl::InvalidArgumentError(
        absl::StrCat("Failed to parse GGUF header via libgguf: ", file_path));
  }
  const absl::Cleanup free_ctx = [ctx] { gguf_free(ctx); };

  const int64_t n_kv = gguf_get_n_kv(ctx);
  metadata_.reserve(static_cast<size_t>(n_kv));
  for (int64_t i = 0; i < n_kv; ++i) {
    metadata_.push_back({
        .key = gguf_get_key(ctx, i),
        .type = static_cast<uint32_t>(gguf_get_kv_type(ctx, i)),
        .value = FormatMetadataValue(ctx, i),
    });
  }

  const int64_t n_tensors = gguf_get_n_tensors(ctx);
  tensor_infos_.reserve(static_cast<size_t>(n_tensors));
  for (int64_t i = 0; i < n_tensors; ++i) {
    GgufTensorInfo info;
    info.name = gguf_get_tensor_name(ctx, i);
    const int64_t* ne = gguf_get_tensor_ne(ctx, i);
    int n_dims = 1;
    for (int d = GGML_MAX_DIMS - 1; d >= 1; --d) {
      if (ne[d] > 1) {
        n_dims = d + 1;
        break;
      }
    }
    info.dimensions.reserve(n_dims);
    for (int d = 0; d < n_dims; ++d) {
      info.dimensions.push_back(static_cast<uint64_t>(ne[d]));
    }
    // Preserve trailing size-1 dimensions for 2-D matrix weights (`[cols, 1]`)
    // when the tensor has a 2-D quantized block layout or more than 1 dimension
    // in the header.
    if (info.dimensions.size() == 1 && ne[0] >= 32 &&
        gguf_get_tensor_type(ctx, i) != GGML_TYPE_F32 &&
        gguf_get_tensor_type(ctx, i) != GGML_TYPE_I8) {
      info.dimensions.push_back(1);
    }
    info.type = static_cast<uint32_t>(gguf_get_tensor_type(ctx, i));
    info.offset = gguf_get_tensor_offset(ctx, i);
    info.size_bytes = gguf_get_tensor_size(ctx, i);
    tensor_name_to_index_[info.name] = static_cast<size_t>(i);
    tensor_infos_.push_back(std::move(info));
  }

  tensor_data_offset_ = gguf_get_data_offset(ctx);
  return absl::OkStatus();
}

absl::StatusOr<absl::Span<const uint8_t>> GgufParser::GetTensorData(
    const std::string& name) const {
  auto info_or = GetTensorInfo(name);
  if (!info_or.ok()) return info_or.status();
  const auto& info = info_or.value();

  // Compares by subtraction so a crafted header cannot wrap the `uint64_t`
  // sums below the file size.
  const uint64_t file_size = mapped_file_.size();
  if (tensor_data_offset_ > file_size ||
      info.offset > file_size - tensor_data_offset_ ||
      info.size_bytes > file_size - tensor_data_offset_ - info.offset) {
    return absl::InternalError(absl::StrCat(
        "Tensor offset out of bounds: ", name,
        " data_offset=", tensor_data_offset_, " tensor_offset=", info.offset,
        " size=", info.size_bytes, " file_size=", file_size));
  }
  const uint64_t offset = tensor_data_offset_ + info.offset;

  return absl::MakeConstSpan(mapped_file_.data() + offset, info.size_bytes);
}

absl::StatusOr<GgufTensorInfo> GgufParser::GetTensorInfo(
    const std::string& name) const {
  if (auto it = tensor_name_to_index_.find(name);
      it != tensor_name_to_index_.end()) {
    return tensor_infos_[it->second];
  }
  return absl::NotFoundError(absl::StrCat("Tensor not found: ", name));
}

void GgufParser::AdviseDontNeed(const GgufTensorInfo& info) const {
  AdviseDontNeedRange(info, 0, std::numeric_limits<size_t>::max());
}

void GgufParser::AdviseDontNeedRange(const GgufTensorInfo& info,
                                     size_t sub_offset,
                                     size_t sub_length) const {
  if (!mapped_file_.is_mapped()) return;
  const std::optional<std::pair<size_t, size_t>> range = ClampTensorSubRange(
      mapped_file_.size(), tensor_data_offset_, info, sub_offset, sub_length);
  if (!range.has_value()) return;
  // Once a tensor's data has been copied or packed into the backend, its
  // file-backed pages only add to the resident footprint (RSS); dropping them
  // keeps peak memory low while loading large models. They are paged back in
  // from the file if the tensor is read again.
  mapped_file_.AdviseDontNeed(range->first, range->second);
}

void GgufParser::AdviseRandom(const GgufTensorInfo& info) const {
  if (!mapped_file_.is_mapped()) return;
  const std::optional<std::pair<size_t, size_t>> range =
      ClampTensorSubRange(mapped_file_.size(), tensor_data_offset_, info, 0,
                          std::numeric_limits<size_t>::max());
  if (!range.has_value()) return;
  mapped_file_.AdviseRandom(range->first, range->second);
}

void GgufParser::AdviseWillNeedRange(const GgufTensorInfo& info,
                                     size_t sub_offset,
                                     size_t sub_length) const {
  if (!mapped_file_.is_mapped()) return;
  const std::optional<std::pair<size_t, size_t>> range = ClampTensorSubRange(
      mapped_file_.size(), tensor_data_offset_, info, sub_offset, sub_length);
  if (!range.has_value()) return;
  mapped_file_.AdviseWillNeed(range->first, range->second);
}

std::optional<std::string> GgufParser::GetMetadataString(
    absl::string_view key) const {
  if (!fast_header_.has_value()) return std::nullopt;
  const std::optional<absl::string_view> val =
      fast_header_->GetString(fast_header_->FindKey(key));
  return val.has_value() ? std::optional<std::string>(*val) : std::nullopt;
}

std::optional<int64_t> GgufParser::GetMetadataInt(absl::string_view key) const {
  if (!fast_header_.has_value()) return std::nullopt;
  return fast_header_->GetInt(fast_header_->FindKey(key));
}

std::optional<std::vector<int64_t>> GgufParser::GetMetadataInt64Array(
    absl::string_view key) const {
  if (!fast_header_.has_value()) return std::nullopt;
  const int64_t id = fast_header_->FindKey(key);
  if (id < 0) return std::nullopt;
  const FastGgufHeader::KvEntry& kv =
      fast_header_->kvs()[static_cast<size_t>(id)];
  if (kv.type != GGUF_TYPE_ARRAY) {
    if (auto scalar = fast_header_->GetInt(id); scalar.has_value()) {
      return std::vector<int64_t>{*scalar};
    }
    return std::nullopt;
  }
  switch (kv.array_elem_type) {
    case GGUF_TYPE_UINT8:
    case GGUF_TYPE_INT8:
    case GGUF_TYPE_UINT16:
    case GGUF_TYPE_INT16:
    case GGUF_TYPE_UINT32:
    case GGUF_TYPE_INT32:
    case GGUF_TYPE_UINT64:
    case GGUF_TYPE_INT64:
      break;
    default:
      return std::nullopt;
  }
  std::vector<int64_t> out;
  out.reserve(kv.array_len);
  for (size_t i = 0; i < kv.array_len; ++i) {
    const std::optional<int64_t> elem = fast_header_->GetArrayInt(id, i);
    if (!elem.has_value()) return std::nullopt;
    out.push_back(*elem);
  }
  return out;
}

}  // namespace tensor
}  // namespace litert
