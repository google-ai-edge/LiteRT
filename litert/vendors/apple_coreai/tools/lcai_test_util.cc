// Copyright 2026 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "litert/vendors/apple_coreai/tools/lcai_test_util.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "flatbuffers/vector.h"  // from @flatbuffers
#include "litert/vendors/apple_coreai/schema/lcai_manifest_generated.h"
#include "litert/vendors/apple_coreai/utils/lcai_extraction_util.h"

namespace litert::apple_coreai::lcai_testing {
namespace {

uint64_t AlignUp(uint64_t value) {
  return (value + kLcaiAlignment - 1) / kLcaiAlignment * kLcaiAlignment;
}

flatbuffers::Offset<flatbuffers::Vector<flatbuffers::Offset<schema::LcaiPort>>>
BuildPorts(flatbuffers::FlatBufferBuilder& builder,
           const std::vector<LcaiPortSpec>& ports) {
  std::vector<flatbuffers::Offset<schema::LcaiPort>> offsets;
  offsets.reserve(ports.size());
  for (const LcaiPortSpec& port : ports) {
    offsets.push_back(schema::CreateLcaiPort(
        builder, builder.CreateString(port.name),
        builder.CreateVector(port.shape), port.element_type));
  }
  return builder.CreateVector(offsets);
}

std::vector<uint8_t> BuildManifest(
    absl::Span<const LcaiTestFile> files,
    const std::vector<uint64_t>& file_offsets, uint64_t data_offset,
    const std::optional<std::vector<LcaiFunctionSpec>>& functions) {
  flatbuffers::FlatBufferBuilder builder;
  builder.ForceDefaults(true);
  std::vector<flatbuffers::Offset<schema::LcaiFileEntry>> entries;
  entries.reserve(files.size());
  for (size_t i = 0; i < files.size(); ++i) {
    entries.push_back(schema::CreateLcaiFileEntry(
        builder, builder.CreateString(files[i].path), file_offsets[i],
        files[i].contents.size()));
  }
  flatbuffers::Offset<
      flatbuffers::Vector<flatbuffers::Offset<schema::LcaiFunction>>>
      function_vector = 0;
  if (functions.has_value()) {
    std::vector<flatbuffers::Offset<schema::LcaiFunction>> function_offsets;
    function_offsets.reserve(functions->size());
    for (const LcaiFunctionSpec& function : *functions) {
      function_offsets.push_back(schema::CreateLcaiFunction(
          builder, builder.CreateString(function.name),
          BuildPorts(builder, function.inputs),
          BuildPorts(builder, function.outputs)));
    }
    function_vector = builder.CreateVector(function_offsets);
  }
  const auto root = schema::CreateLcaiManifest(
      builder, kLcaiContainerVersion, data_offset,
      builder.CreateVector(entries), function_vector);
  schema::FinishSizePrefixedLcaiManifestBuffer(builder, root);
  return {builder.GetBufferPointer(),
          builder.GetBufferPointer() + builder.GetSize()};
}

}  // namespace

std::vector<uint8_t> BuildLcaiContainer(
    absl::Span<const LcaiTestFile> files,
    const std::optional<std::vector<LcaiFunctionSpec>>& functions) {
  std::vector<uint64_t> file_offsets;
  file_offsets.reserve(files.size());
  // Like the production writer, the container ends right after the last file.
  uint64_t data_size = 0;
  for (const LcaiTestFile& file : files) {
    const uint64_t offset = AlignUp(data_size);
    file_offsets.push_back(offset);
    data_size = offset + file.contents.size();
  }
  // `ForceDefaults` keeps the manifest size independent of `data_offset`.
  const uint64_t data_offset =
      AlignUp(BuildManifest(files, file_offsets, 0, functions).size());
  std::vector<uint8_t> container =
      BuildManifest(files, file_offsets, data_offset, functions);
  container.resize(data_offset + data_size, 0);
  for (size_t i = 0; i < files.size(); ++i) {
    absl::c_copy(files[i].contents,
                 container.begin() + data_offset + file_offsets[i]);
  }
  return container;
}

LcaiPortSpec Float32Port(std::string name, std::vector<int64_t> shape) {
  return LcaiPortSpec{std::move(name), std::move(shape),
                      schema::LcaiElementType_FLOAT32};
}

}  // namespace litert::apple_coreai::lcai_testing
