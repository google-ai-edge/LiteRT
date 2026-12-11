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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_EXAMPLES_GGUF_GGUF_HEADER_READER_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_EXAMPLES_GGUF_GGUF_HEADER_READER_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ggml.h"  // from @llama_cpp
#include "gguf.h"  // from @llama_cpp

namespace litert::tensor {

// Zero-copy GGUF v2/v3 header parser over an in-memory byte span.
//
// Unlike `gguf_init_from_callback`, this parser records byte offsets for
// metadata values and arrays without copying large string or scalar arrays
// (such as 262K-entry `tokenizer.ggml.tokens` / `tokenizer.ggml.merges`) onto
// the heap. All returned `absl::string_view`s point into the backing `data`
// span, which must outlive this object.
class FastGgufHeader {
 public:
  struct KvEntry {
    absl::string_view key;
    gguf_type type = GGUF_TYPE_COUNT;
    gguf_type array_elem_type = GGUF_TYPE_COUNT;
    size_t array_len = 0;
    // Byte offset in `data_` where the scalar value, string payload, or first
    // array element begins.
    size_t value_offset = 0;
    size_t value_bytes = 0;
  };

  struct TensorEntry {
    absl::string_view name;
    uint32_t n_dims = 0;
    std::array<int64_t, GGML_MAX_DIMS> ne = {1, 1, 1, 1};
    ggml_type type = GGML_TYPE_F32;
    uint64_t offset = 0;
    size_t size_bytes = 0;
  };

  // Parses a GGUF v2/v3 header from `data`, validating magic, version, counts,
  // duplicate keys/tensor names, alignment, and tensor layouts with overflow-
  // safe bounds checks. Like libgguf, rejects arrays with more than
  // `GGUF_MAX_ARRAY_ELEMENTS` (2^30) elements, so `KvEntry::array_len` and
  // array element indices always fit in `int`.
  static absl::StatusOr<FastGgufHeader> Parse(absl::Span<const uint8_t> data);

  // Move-only: copying would duplicate every metadata and tensor table.
  FastGgufHeader(const FastGgufHeader&) = delete;
  FastGgufHeader& operator=(const FastGgufHeader&) = delete;
  FastGgufHeader(FastGgufHeader&&) = default;
  FastGgufHeader& operator=(FastGgufHeader&&) = default;

  uint32_t version() const { return version_; }
  size_t alignment() const { return alignment_; }
  size_t data_offset() const { return data_offset_; }

  const std::vector<KvEntry>& kvs() const { return kvs_; }
  const std::vector<TensorEntry>& tensors() const { return tensors_; }

  int64_t FindKey(absl::string_view key) const;
  int64_t FindTensor(absl::string_view name) const;

  std::optional<absl::string_view> GetString(int64_t id) const;
  std::optional<int64_t> GetInt(int64_t id) const;
  std::optional<double> GetFloat(int64_t id) const;
  std::optional<bool> GetBool(int64_t id) const;
  std::optional<int64_t> GetArrayInt(int64_t id, size_t idx) const;
  std::optional<bool> GetArrayBool(int64_t id, size_t idx) const;
  std::optional<absl::string_view> GetArrayString(int64_t id, size_t idx) const;

  // Iterates up to `max_count` elements of a `GGUF_TYPE_STRING` array at `id`
  // sequentially without allocating strings, stopping early if `fn` returns
  // false.
  void ForEachArrayString(
      int64_t id, size_t max_count,
      absl::FunctionRef<bool(size_t, absl::string_view)> fn) const;

  // Formats the KV entry at `id` identically to `GgufParser`'s metadata string
  // representation (arrays truncated to the first 10 elements with `, ...`).
  std::string FormatMetadataValue(int64_t id) const;

 private:
  FastGgufHeader() = default;

  absl::Span<const uint8_t> data_;
  uint32_t version_ = 0;
  size_t alignment_ = GGUF_DEFAULT_ALIGNMENT;
  size_t data_offset_ = 0;
  std::vector<KvEntry> kvs_;
  absl::flat_hash_map<absl::string_view, int64_t> key_to_index_;
  std::vector<TensorEntry> tensors_;
  absl::flat_hash_map<absl::string_view, int64_t> tensor_to_index_;
};

// If `file_path` matches the standard multi-shard GGUF naming convention
// `<prefix>-<idx>-of-<count>.gguf` (1-based `idx`, `count >= 2`, e.g.
// `model-00001-of-00002.gguf` or `model-00002-of-00002.gguf`), returns the
// ordered list of all `count` shard paths (`1 .. count`). Otherwise returns
// `{std::string(file_path)}`.
std::vector<std::string> ParseGgufSplitPaths(absl::string_view file_path);

// Returns the ordered shard paths to load for `file_path`, given its
// `ParseGgufSplitPaths` result `split_paths` and the `split.count` metadata of
// the primary shard `split_paths[0]` (which the caller has already opened):
//   * Not a split set (`split_paths.size() <= 1`): `{file_path}`.
//   * `split.count <= 0`: `InvalidArgumentError`.
//   * `split.count == 1`: only the primary shard; `InvalidArgumentError` if
//     `file_path` names another shard.
//   * `split.count > 1`: every shard; `InvalidArgumentError` if it differs from
//     the shard count in the file name.
//   * No `split.count`: every shard when `file_path` names a non-primary shard
//     or the second shard exists on disk (a single probe), else only the
//     primary shard.
// Fails with `NotFoundError` if a required shard is missing.
absl::StatusOr<std::vector<std::string>> ResolveGgufSplitShards(
    absl::string_view file_path, absl::Span<const std::string> split_paths,
    std::optional<int64_t> split_count);

}  // namespace litert::tensor

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_EXAMPLES_GGUF_GGUF_HEADER_READER_H_
