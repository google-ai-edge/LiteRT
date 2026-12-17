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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_EXAMPLES_GGUF_GGUF_PARSER_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_EXAMPLES_GGUF_GGUF_PARSER_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/examples/gguf/gguf_header_reader.h"
#include "tensor/utils/mapped_file.h"

namespace litert {
namespace tensor {

// GGUF tensor information.
struct GgufTensorInfo {
  std::string name;
  std::vector<uint64_t> dimensions;
  uint32_t type;
  uint64_t offset;
  // Size in bytes, calculated from type and dimensions.
  uint64_t size_bytes;
};

struct GgufMetadata {
  std::string key;
  uint32_t type;
  std::string value;
};

// A simple GGUF parser.
class GgufParser {
 public:
  ~GgufParser();

  // Loads and parses the GGUF file header and metadata.
  // This mmap's the file and keeps it open until the parser is destroyed.
  absl::Status Load(const std::string& file_path);

  // Returns the tensor info for the given name.
  absl::StatusOr<GgufTensorInfo> GetTensorInfo(const std::string& name) const;

  // Returns all tensor infos.
  const std::vector<GgufTensorInfo>& GetTensorInfos() const {
    return tensor_infos_;
  }

  // Returns all metadata key-value pairs.
  const std::vector<GgufMetadata>& GetMetadata() const { return metadata_; }

  // Typed accessors for exact metadata values without `FormatMetadataValue`
  // array truncation.
  std::optional<std::string> GetMetadataString(absl::string_view key) const;
  std::optional<int64_t> GetMetadataInt(absl::string_view key) const;
  std::optional<std::vector<int64_t>> GetMetadataInt64Array(
      absl::string_view key) const;

  // Returns the file path.
  const std::string& GetFilePath() const { return file_path_; }

  // Returns the offset to the beginning of the tensor data block.
  uint64_t GetTensorDataOffset() const { return tensor_data_offset_; }

  // Returns a span of the tensor data.
  // The data is valid as long as the parser is alive.
  absl::StatusOr<absl::Span<const uint8_t>>
    GetTensorData(const std::string& name) const;

  // Advises the OS kernel that the mmap pages exclusively backing `info` are no
  // longer needed in resident memory (`MADV_DONTNEED`). The mapping itself
  // remains valid if accessed again later.
  void AdviseDontNeed(const GgufTensorInfo& info) const;
  void AdviseDontNeedRange(const GgufTensorInfo& info, size_t sub_offset,
                           size_t sub_length) const;

  // Advises the OS kernel that `info`'s mmap pages will be read in random order
  // (`MADV_RANDOM`), suppressing sequential readahead on cold page faults.
  void AdviseRandom(const GgufTensorInfo& info) const;

  // Advises the OS kernel to prefault the mmap sub-range
  // `[sub_offset, sub_offset + sub_length)` of `info` (`MADV_WILLNEED`).
  void AdviseWillNeedRange(const GgufTensorInfo& info, size_t sub_offset,
                           size_t sub_length) const;

 private:
  std::string file_path_;
  MappedFile mapped_file_;
  // Declared after `mapped_file_` so its string_views are destroyed first.
  std::optional<FastGgufHeader> fast_header_;
  std::vector<GgufTensorInfo> tensor_infos_;
  std::vector<GgufMetadata> metadata_;
  absl::flat_hash_map<std::string, size_t> tensor_name_to_index_;
  uint64_t tensor_data_offset_ = 0;
};

}  // namespace tensor
}  // namespace litert

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_EXAMPLES_GGUF_GGUF_PARSER_H_
