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

#include "tensor/examples/gguf/gguf_header_reader.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <filesystem>  // NOLINT
#include <string>
#include <system_error>  // NOLINT
#include <vector>

#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/ascii.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ggml.h"  // from @llama_cpp
#include "gguf.h"  // from @llama_cpp

namespace litert::tensor {
namespace {

template <typename T>
bool ReadPod(absl::Span<const uint8_t> data, size_t* pos, T* out) {
  if (data.size() - *pos < sizeof(T)) {
    return false;
  }
  std::memcpy(out, data.data() + *pos, sizeof(T));
  *pos += sizeof(T);
  return true;
}

template <typename T>
T LoadUnaligned(const uint8_t* ptr) {
  T val;
  std::memcpy(&val, ptr, sizeof(T));
  return val;
}

bool ReadStringView(absl::Span<const uint8_t> data, size_t* pos,
                    absl::string_view* out) {
  uint64_t len = 0;
  if (!ReadPod(data, pos, &len)) {
    return false;
  }
  if (len > data.size() - *pos) {
    return false;
  }
  const size_t n = static_cast<size_t>(len);
  *out =
      absl::string_view(reinterpret_cast<const char*>(data.data() + *pos), n);
  *pos += n;
  return true;
}

size_t ScalarElementSize(gguf_type type) {
  switch (type) {
    case GGUF_TYPE_UINT8:
    case GGUF_TYPE_INT8:
    case GGUF_TYPE_BOOL:
      return 1;
    case GGUF_TYPE_UINT16:
    case GGUF_TYPE_INT16:
      return 2;
    case GGUF_TYPE_UINT32:
    case GGUF_TYPE_INT32:
    case GGUF_TYPE_FLOAT32:
      return 4;
    case GGUF_TYPE_UINT64:
    case GGUF_TYPE_INT64:
    case GGUF_TYPE_FLOAT64:
      return 8;
    default:
      return 0;
  }
}

std::string FormatScalarBytes(gguf_type type, const uint8_t* ptr) {
  switch (type) {
    case GGUF_TYPE_UINT8:
      return std::to_string(LoadUnaligned<uint8_t>(ptr));
    case GGUF_TYPE_INT8:
      return std::to_string(LoadUnaligned<int8_t>(ptr));
    case GGUF_TYPE_UINT16:
      return std::to_string(LoadUnaligned<uint16_t>(ptr));
    case GGUF_TYPE_INT16:
      return std::to_string(LoadUnaligned<int16_t>(ptr));
    case GGUF_TYPE_UINT32:
      return std::to_string(LoadUnaligned<uint32_t>(ptr));
    case GGUF_TYPE_INT32:
      return std::to_string(LoadUnaligned<int32_t>(ptr));
    case GGUF_TYPE_FLOAT32:
      return std::to_string(LoadUnaligned<float>(ptr));
    case GGUF_TYPE_BOOL:
      return LoadUnaligned<int8_t>(ptr) != 0 ? "true" : "false";
    case GGUF_TYPE_UINT64:
      return std::to_string(LoadUnaligned<uint64_t>(ptr));
    case GGUF_TYPE_INT64:
      return std::to_string(LoadUnaligned<int64_t>(ptr));
    case GGUF_TYPE_FLOAT64:
      return std::to_string(LoadUnaligned<double>(ptr));
    default:
      return "";
  }
}

std::optional<int64_t> ReadIntScalarBytes(gguf_type type, const uint8_t* ptr) {
  switch (type) {
    case GGUF_TYPE_UINT8:
      return LoadUnaligned<uint8_t>(ptr);
    case GGUF_TYPE_INT8:
      return LoadUnaligned<int8_t>(ptr);
    case GGUF_TYPE_UINT16:
      return LoadUnaligned<uint16_t>(ptr);
    case GGUF_TYPE_INT16:
      return LoadUnaligned<int16_t>(ptr);
    case GGUF_TYPE_UINT32:
      return LoadUnaligned<uint32_t>(ptr);
    case GGUF_TYPE_INT32:
      return LoadUnaligned<int32_t>(ptr);
    case GGUF_TYPE_UINT64:
      return static_cast<int64_t>(LoadUnaligned<uint64_t>(ptr));
    case GGUF_TYPE_INT64:
      return LoadUnaligned<int64_t>(ptr);
    default:
      return std::nullopt;
  }
}

// Matches libgguf's `GGUF_MAX_ARRAY_ELEMENTS`, so `Parse` accepts exactly the
// array lengths `gguf_init_from_callback` accepts and every array length and
// element index fits in `int`.
constexpr uint64_t kMaxArrayElements = uint64_t{1} << 30;

bool ValidGgufScalarOrStringType(int32_t raw_type) {
  return raw_type >= 0 && raw_type < static_cast<int32_t>(GGUF_TYPE_COUNT) &&
         raw_type != static_cast<int32_t>(GGUF_TYPE_ARRAY);
}

}  // namespace

absl::StatusOr<FastGgufHeader> FastGgufHeader::Parse(
    absl::Span<const uint8_t> data) {
  size_t pos = 0;
  if (data.size() < 4 || std::memcmp(data.data(), GGUF_MAGIC, 4) != 0) {
    return absl::InvalidArgumentError("Invalid GGUF magic");
  }
  pos = 4;

  uint32_t version = 0;
  if (!ReadPod(data, &pos, &version)) {
    return absl::InvalidArgumentError("Truncated GGUF version");
  }
  if ((version & 0x0000FFFFu) == 0 || version < 2 || version > GGUF_VERSION) {
    return absl::InvalidArgumentError(
        absl::StrCat("Unsupported GGUF version: ", version));
  }

  int64_t n_tensors = 0;
  int64_t n_kv = 0;
  if (!ReadPod(data, &pos, &n_tensors) || !ReadPod(data, &pos, &n_kv)) {
    return absl::InvalidArgumentError("Truncated GGUF counts");
  }
  // Each KV entry occupies at least 8 (key len) + 1 (key) + 4 (type) = 13 B;
  // each tensor entry occupies at least 8 (name len) + 4 (n_dims) + 4 (type) +
  // 8 (offset) = 24 B.
  constexpr size_t kMinKvBytes = 13;
  constexpr size_t kMinTensorBytes = 24;
  if (n_kv < 0 ||
      static_cast<uint64_t>(n_kv) > (data.size() - pos) / kMinKvBytes) {
    return absl::InvalidArgumentError("Invalid GGUF KV count");
  }
  if (n_tensors < 0 || static_cast<uint64_t>(n_tensors) >
                           (data.size() - pos) / kMinTensorBytes) {
    return absl::InvalidArgumentError("Invalid GGUF tensor count");
  }

  constexpr size_t kMaxInitialReserve = 4096;
  const size_t initial_kv_reserve =
      std::min<size_t>(static_cast<size_t>(n_kv), kMaxInitialReserve);
  FastGgufHeader header;
  header.data_ = data;
  header.version_ = version;
  header.kvs_.reserve(initial_kv_reserve);
  header.key_to_index_.reserve(initial_kv_reserve);

  for (int64_t i = 0; i < n_kv; ++i) {
    absl::string_view key;
    if (!ReadStringView(data, &pos, &key) || key.empty()) {
      return absl::InvalidArgumentError("Invalid GGUF KV key");
    }
    int32_t raw_type = -1;
    if (!ReadPod(data, &pos, &raw_type) || raw_type < 0 ||
        raw_type >= static_cast<int32_t>(GGUF_TYPE_COUNT)) {
      return absl::InvalidArgumentError("Invalid GGUF KV type");
    }
    KvEntry entry;
    entry.key = key;
    entry.type = static_cast<gguf_type>(raw_type);

    if (entry.type == GGUF_TYPE_ARRAY) {
      int32_t raw_elem_type = -1;
      uint64_t count = 0;
      if (!ReadPod(data, &pos, &raw_elem_type) ||
          !ValidGgufScalarOrStringType(raw_elem_type) ||
          !ReadPod(data, &pos, &count)) {
        return absl::InvalidArgumentError("Invalid GGUF array header");
      }
      if (count > kMaxArrayElements) {
        return absl::InvalidArgumentError(
            absl::StrCat("GGUF array exceeds maximum element count: ", count));
      }
      entry.array_elem_type = static_cast<gguf_type>(raw_elem_type);
      entry.value_offset = pos;
      if (entry.array_elem_type == GGUF_TYPE_STRING) {
        if (count > (data.size() - pos) / sizeof(uint64_t)) {
          return absl::InvalidArgumentError("GGUF string array exceeds buffer");
        }
        for (uint64_t j = 0; j < count; ++j) {
          absl::string_view elem;
          if (!ReadStringView(data, &pos, &elem)) {
            return absl::InvalidArgumentError("Truncated GGUF string array");
          }
        }
        entry.array_len = static_cast<size_t>(count);
        entry.value_bytes = pos - entry.value_offset;
      } else {
        const size_t elem_size = ScalarElementSize(entry.array_elem_type);
        if (elem_size == 0 || count > (data.size() - pos) / elem_size) {
          return absl::InvalidArgumentError("GGUF scalar array exceeds buffer");
        }
        entry.array_len = static_cast<size_t>(count);
        entry.value_bytes = entry.array_len * elem_size;
        pos += entry.value_bytes;
      }
    } else if (entry.type == GGUF_TYPE_STRING) {
      absl::string_view val;
      if (!ReadStringView(data, &pos, &val)) {
        return absl::InvalidArgumentError("Truncated GGUF string value");
      }
      entry.value_offset = static_cast<size_t>(
          reinterpret_cast<const uint8_t*>(val.data()) - data.data());
      entry.value_bytes = val.size();
    } else {
      const size_t elem_size = ScalarElementSize(entry.type);
      if (elem_size == 0 || data.size() - pos < elem_size) {
        return absl::InvalidArgumentError("Truncated GGUF scalar value");
      }
      entry.value_offset = pos;
      entry.value_bytes = elem_size;
      pos += elem_size;
    }

    const int64_t kv_idx = static_cast<int64_t>(header.kvs_.size());
    if (!header.key_to_index_.try_emplace(entry.key, kv_idx).second) {
      return absl::InvalidArgumentError("Duplicate GGUF KV key");
    }
    header.kvs_.push_back(entry);
  }

  if (const int64_t align_id = header.FindKey(GGUF_KEY_GENERAL_ALIGNMENT);
      align_id >= 0) {
    if (header.kvs_[align_id].type != GGUF_TYPE_UINT32) {
      return absl::InvalidArgumentError("general.alignment must be uint32");
    }
    const uint32_t align = LoadUnaligned<uint32_t>(
        data.data() + header.kvs_[align_id].value_offset);
    if (align == 0 || (align & (align - 1)) != 0) {
      return absl::InvalidArgumentError("general.alignment must be power of 2");
    }
    header.alignment_ = align;
  }

  const size_t initial_tensor_reserve =
      std::min<size_t>(static_cast<size_t>(n_tensors), kMaxInitialReserve);
  header.tensors_.reserve(initial_tensor_reserve);
  header.tensor_to_index_.reserve(initial_tensor_reserve);
  size_t expected_data_offset = 0;

  for (int64_t i = 0; i < n_tensors; ++i) {
    TensorEntry tensor;
    if (!ReadStringView(data, &pos, &tensor.name) ||
        tensor.name.size() >= GGML_MAX_NAME) {
      return absl::InvalidArgumentError("Invalid GGUF tensor name");
    }
    if (!ReadPod(data, &pos, &tensor.n_dims) || tensor.n_dims > GGML_MAX_DIMS) {
      return absl::InvalidArgumentError("Invalid GGUF tensor n_dims");
    }
    for (uint32_t d = 0; d < tensor.n_dims; ++d) {
      if (!ReadPod(data, &pos, &tensor.ne[d]) || tensor.ne[d] < 0) {
        return absl::InvalidArgumentError("Invalid GGUF tensor dim");
      }
    }
    int64_t nelements = tensor.ne[0];
    for (int d = 1; d < GGML_MAX_DIMS; ++d) {
      if (tensor.ne[d] > 1 &&
          std::numeric_limits<int64_t>::max() / tensor.ne[d] < nelements) {
        return absl::InvalidArgumentError("GGUF tensor element count overflow");
      }
      nelements *= tensor.ne[d];
    }

    int32_t raw_ggml_type = -1;
    if (!ReadPod(data, &pos, &raw_ggml_type) || raw_ggml_type < 0 ||
        raw_ggml_type >= static_cast<int32_t>(GGML_TYPE_COUNT)) {
      return absl::InvalidArgumentError("Invalid GGUF tensor type");
    }
    tensor.type = static_cast<ggml_type>(raw_ggml_type);
    const size_t type_size = ggml_type_size(tensor.type);
    const int64_t blck_size = ggml_blck_size(tensor.type);
    if (blck_size <= 0 || tensor.ne[0] % blck_size != 0) {
      return absl::InvalidArgumentError("GGUF tensor row not block-aligned");
    }
    const uint64_t num_blocks = static_cast<uint64_t>(nelements / blck_size);
    if (type_size > 0 &&
        num_blocks > std::numeric_limits<size_t>::max() / type_size) {
      return absl::InvalidArgumentError("GGUF tensor byte size overflow");
    }
    tensor.size_bytes = static_cast<size_t>(num_blocks) * type_size;

    if (!ReadPod(data, &pos, &tensor.offset)) {
      return absl::InvalidArgumentError("Truncated GGUF tensor offset");
    }
    if (tensor.offset != expected_data_offset) {
      return absl::InvalidArgumentError("Unexpected GGUF tensor offset");
    }
    const size_t align_mask = header.alignment_ - 1;
    if (tensor.size_bytes > std::numeric_limits<size_t>::max() - align_mask) {
      return absl::InvalidArgumentError("GGUF tensor padded size overflow");
    }
    const size_t padded_size = (tensor.size_bytes + align_mask) & ~align_mask;
    if (std::numeric_limits<size_t>::max() - expected_data_offset <
        padded_size) {
      return absl::InvalidArgumentError("GGUF total data size overflow");
    }
    expected_data_offset += padded_size;

    const int64_t tid = static_cast<int64_t>(header.tensors_.size());
    if (!header.tensor_to_index_.try_emplace(tensor.name, tid).second) {
      return absl::InvalidArgumentError("Duplicate GGUF tensor name");
    }
    header.tensors_.push_back(tensor);
  }

  if (n_tensors > 0) {
    const size_t align_mask = header.alignment_ - 1;
    if (pos > std::numeric_limits<size_t>::max() - align_mask) {
      return absl::InvalidArgumentError("GGUF data offset overflow");
    }
    header.data_offset_ = (pos + align_mask) & ~align_mask;
  } else {
    header.data_offset_ = pos;
  }
  if (expected_data_offset >
      std::numeric_limits<size_t>::max() - header.data_offset_) {
    return absl::InvalidArgumentError("GGUF data range overflow");
  }
  return header;
}

int64_t FastGgufHeader::FindKey(absl::string_view key) const {
  auto it = key_to_index_.find(key);
  return it != key_to_index_.end() ? it->second : -1;
}

int64_t FastGgufHeader::FindTensor(absl::string_view name) const {
  auto it = tensor_to_index_.find(name);
  return it != tensor_to_index_.end() ? it->second : -1;
}

std::optional<absl::string_view> FastGgufHeader::GetString(int64_t id) const {
  if (id < 0 || static_cast<uint64_t>(id) >= kvs_.size()) return std::nullopt;
  const KvEntry& kv = kvs_[static_cast<size_t>(id)];
  if (kv.type != GGUF_TYPE_STRING) return std::nullopt;
  return absl::string_view(
      reinterpret_cast<const char*>(data_.data() + kv.value_offset),
      kv.value_bytes);
}

std::optional<int64_t> FastGgufHeader::GetArrayInt(int64_t id,
                                                   size_t idx) const {
  if (id < 0 || static_cast<uint64_t>(id) >= kvs_.size()) return std::nullopt;
  const KvEntry& kv = kvs_[static_cast<size_t>(id)];
  if (kv.type != GGUF_TYPE_ARRAY || idx >= kv.array_len) return std::nullopt;
  const size_t elem_size = ScalarElementSize(kv.array_elem_type);
  if (elem_size == 0) return std::nullopt;
  return ReadIntScalarBytes(kv.array_elem_type,
                            data_.data() + kv.value_offset + idx * elem_size);
}

std::optional<bool> FastGgufHeader::GetArrayBool(int64_t id, size_t idx) const {
  if (id < 0 || static_cast<uint64_t>(id) >= kvs_.size()) return std::nullopt;
  const KvEntry& kv = kvs_[static_cast<size_t>(id)];
  if (kv.type != GGUF_TYPE_ARRAY || idx >= kv.array_len) return std::nullopt;
  if (kv.array_elem_type == GGUF_TYPE_BOOL) {
    return LoadUnaligned<int8_t>(data_.data() + kv.value_offset + idx) != 0;
  }
  if (const auto v = GetArrayInt(id, idx); v.has_value()) {
    return *v != 0;
  }
  return std::nullopt;
}

std::optional<int64_t> FastGgufHeader::GetInt(int64_t id) const {
  if (id < 0 || static_cast<uint64_t>(id) >= kvs_.size()) return std::nullopt;
  const KvEntry& kv = kvs_[static_cast<size_t>(id)];
  if (kv.type == GGUF_TYPE_ARRAY) {
    return kv.array_len > 0 ? GetArrayInt(id, 0) : std::nullopt;
  }
  return ReadIntScalarBytes(kv.type, data_.data() + kv.value_offset);
}

std::optional<double> FastGgufHeader::GetFloat(int64_t id) const {
  if (id < 0 || static_cast<uint64_t>(id) >= kvs_.size()) return std::nullopt;
  const KvEntry& kv = kvs_[static_cast<size_t>(id)];
  if (kv.type == GGUF_TYPE_FLOAT32) {
    return LoadUnaligned<float>(data_.data() + kv.value_offset);
  }
  if (kv.type == GGUF_TYPE_FLOAT64) {
    return LoadUnaligned<double>(data_.data() + kv.value_offset);
  }
  if (const auto iv = GetInt(id); iv.has_value()) {
    return static_cast<double>(*iv);
  }
  return std::nullopt;
}

std::optional<bool> FastGgufHeader::GetBool(int64_t id) const {
  if (id < 0 || static_cast<uint64_t>(id) >= kvs_.size()) return std::nullopt;
  const KvEntry& kv = kvs_[static_cast<size_t>(id)];
  if (kv.type == GGUF_TYPE_BOOL) {
    return LoadUnaligned<int8_t>(data_.data() + kv.value_offset) != 0;
  }
  if (const auto iv = GetInt(id); iv.has_value()) {
    return *iv != 0;
  }
  return std::nullopt;
}

std::optional<absl::string_view> FastGgufHeader::GetArrayString(
    int64_t id, size_t idx) const {
  if (id < 0 || static_cast<uint64_t>(id) >= kvs_.size()) return std::nullopt;
  const KvEntry& kv = kvs_[static_cast<size_t>(id)];
  if (kv.type != GGUF_TYPE_ARRAY || kv.array_elem_type != GGUF_TYPE_STRING ||
      idx >= kv.array_len) {
    return std::nullopt;
  }
  size_t pos = kv.value_offset;
  absl::string_view elem;
  for (size_t i = 0; i <= idx; ++i) {
    if (!ReadStringView(data_, &pos, &elem)) {
      return std::nullopt;
    }
  }
  return elem;
}

void FastGgufHeader::ForEachArrayString(
    int64_t id, size_t max_count,
    absl::FunctionRef<bool(size_t, absl::string_view)> fn) const {
  if (id < 0 || static_cast<uint64_t>(id) >= kvs_.size()) return;
  const KvEntry& kv = kvs_[static_cast<size_t>(id)];
  if (kv.type != GGUF_TYPE_ARRAY || kv.array_elem_type != GGUF_TYPE_STRING) {
    return;
  }
  const size_t limit = kv.array_len < max_count ? kv.array_len : max_count;
  size_t pos = kv.value_offset;
  for (size_t i = 0; i < limit; ++i) {
    absl::string_view elem;
    if (!ReadStringView(data_, &pos, &elem)) return;
    if (!fn(i, elem)) return;
  }
}

std::string FastGgufHeader::FormatMetadataValue(int64_t id) const {
  if (id < 0 || static_cast<uint64_t>(id) >= kvs_.size()) return "";
  const KvEntry& kv = kvs_[static_cast<size_t>(id)];
  if (kv.type == GGUF_TYPE_STRING) {
    return absl::StrCat("\"", *GetString(id), "\"");
  }
  if (kv.type == GGUF_TYPE_ARRAY) {
    std::string res = "[";
    const size_t limit = kv.array_len < 10 ? kv.array_len : 10;
    if (kv.array_elem_type == GGUF_TYPE_STRING) {
      ForEachArrayString(id, limit, [&](size_t i, absl::string_view elem) {
        if (i > 0) res += ", ";
        absl::StrAppend(&res, "\"", elem, "\"");
        return true;
      });
    } else {
      const size_t elem_size = ScalarElementSize(kv.array_elem_type);
      const uint8_t* base = data_.data() + kv.value_offset;
      for (size_t i = 0; i < limit; ++i) {
        if (i > 0) res += ", ";
        res += FormatScalarBytes(kv.array_elem_type, base + i * elem_size);
      }
    }
    if (kv.array_len > 10) {
      res += ", ...";
    }
    res += ']';
    return res;
  }
  return FormatScalarBytes(kv.type, data_.data() + kv.value_offset);
}

std::vector<std::string> ParseGgufSplitPaths(absl::string_view file_path) {
  auto single = [&]() {
    return std::vector<std::string>{std::string(file_path)};
  };
  if (!absl::EndsWithIgnoreCase(file_path, ".gguf") || file_path.size() <= 5) {
    return single();
  }
  const absl::string_view ext = file_path.substr(file_path.size() - 5);
  const absl::string_view stem = file_path.substr(0, file_path.size() - 5);
  constexpr absl::string_view kOf = "-of-";
  const size_t of_pos = stem.rfind(kOf);
  if (of_pos == absl::string_view::npos || of_pos == 0) {
    return single();
  }
  const absl::string_view count_str = stem.substr(of_pos + kOf.size());
  if (count_str.empty() || count_str.size() > 6) {
    return single();
  }
  for (char c : count_str) {
    if (!absl::ascii_isdigit(static_cast<unsigned char>(c))) return single();
  }
  const size_t dash_pos = stem.rfind('-', of_pos - 1);
  if (dash_pos == absl::string_view::npos || dash_pos == 0) {
    return single();
  }
  const absl::string_view idx_str =
      stem.substr(dash_pos + 1, of_pos - dash_pos - 1);
  if (idx_str.empty() || idx_str.size() > 6) {
    return single();
  }
  for (char c : idx_str) {
    if (!absl::ascii_isdigit(static_cast<unsigned char>(c))) return single();
  }
  int shard_idx = 0;
  int shard_count = 0;
  if (!absl::SimpleAtoi(idx_str, &shard_idx) ||
      !absl::SimpleAtoi(count_str, &shard_count) || shard_count < 2 ||
      shard_count > 99999 || shard_idx < 1 || shard_idx > shard_count) {
    return single();
  }
  const absl::string_view prefix = stem.substr(0, dash_pos);
  const bool has_zero_pad =
      (idx_str.size() > 1 && idx_str[0] == '0') ||
      (count_str.size() > 1 && count_str[0] == '0');
  const size_t pad_width = has_zero_pad ? count_str.size() : 0;
  auto format_idx = [pad_width](int value) {
    std::string s = std::to_string(value);
    if (s.size() < pad_width) {
      s.insert(0, pad_width - s.size(), '0');
    }
    return s;
  };
  // Mismatched zero-padding (e.g. `model-1-of-00002.gguf`) would produce a
  // shard list that does not contain `file_path`.
  if (format_idx(shard_idx) != idx_str) return single();
  std::vector<std::string> paths;
  paths.reserve(static_cast<size_t>(shard_count));
  for (int i = 1; i <= shard_count; ++i) {
    paths.push_back(
        absl::StrCat(prefix, "-", format_idx(i), kOf, count_str, ext));
  }
  return paths;
}

absl::StatusOr<std::vector<std::string>> ResolveGgufSplitShards(
    absl::string_view file_path, absl::Span<const std::string> split_paths,
    std::optional<int64_t> split_count) {
  if (split_paths.size() <= 1) {
    return std::vector<std::string>{std::string(file_path)};
  }
  const bool is_primary = split_paths[0] == file_path;
  if (split_count.has_value() && *split_count <= 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Invalid GGUF split.count (", *split_count, ") in ", split_paths[0]));
  }
  bool require_all = false;
  if (split_count.has_value()) {
    if (*split_count == 1) {
      if (!is_primary) {
        return absl::InvalidArgumentError(absl::StrCat(
            "GGUF split.count is 1 in ", split_paths[0], " but ", file_path,
            " names another shard"));
      }
    } else if (static_cast<uint64_t>(*split_count) !=
               static_cast<uint64_t>(split_paths.size())) {
      return absl::InvalidArgumentError(absl::StrCat(
          "GGUF split.count (", *split_count, ") does not match filename ",
          "shard count (", split_paths.size(), ") for ", file_path));
    } else {
      require_all = true;
    }
  } else {
    std::error_code ec;
    require_all = !is_primary ||
                  (std::filesystem::exists(split_paths[1], ec) && !ec);
  }
  if (!require_all) return std::vector<std::string>{split_paths[0]};
  for (size_t s = 1; s < split_paths.size(); ++s) {
    std::error_code ec;
    if (!std::filesystem::exists(split_paths[s], ec) || ec) {
      return absl::NotFoundError(absl::StrCat("Missing GGUF split shard ",
                                              s + 1, " of ", split_paths.size(),
                                              ": ", split_paths[s]));
    }
  }
  return std::vector<std::string>(split_paths.begin(), split_paths.end());
}

}  // namespace litert::tensor
