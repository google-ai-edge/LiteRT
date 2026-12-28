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

#include "litert/runtime/weight_stream_sources.h"

#if defined(_WIN32)
#include <windows.h>
#else
#include <sys/stat.h>
#include <sys/types.h>
#endif  // defined(_WIN32)

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "litert/c/internal/litert_weight_stream_sources.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/options/litert_weight_streaming_options.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "weight_loader/external_weight_loader_litert.h"
#include "weight_loader/weight_file_range.h"

namespace litert::internal {
namespace {

constexpr uint64_t kUint64Max = std::numeric_limits<uint64_t>::max();

uint64_t HashWeightStreamSourcesNode(const void* /*payload*/) {
  return kWeightStreamSourcesNodeHash;
}

uint64_t HashWeightStreamingOptionsNode(const void* /*payload*/) {
  return kWeightStreamingOptionsNodeHash;
}

// The size of the regular file that `source` names: by its descriptor or
// handle if it has one, else by its path. Nothing is opened or read.
bool GetFileSize(const LiteRtWeightStreamSource& source, uint64_t* size) {
#if defined(_WIN32)
  if (source.os_file_handle != nullptr) {
    LARGE_INTEGER file_size;
    if (!GetFileSizeEx(static_cast<HANDLE>(source.os_file_handle),
                       &file_size) ||
        file_size.QuadPart < 0) {
      return false;
    }
    *size = static_cast<uint64_t>(file_size.QuadPart);
    return true;
  }
  if (source.path[0] == '\0') {
    return false;
  }
  const int wide_size =
      MultiByteToWideChar(CP_UTF8, 0, source.path, -1, nullptr, 0);
  if (wide_size <= 0) {
    return false;
  }
  std::wstring wide_path(static_cast<size_t>(wide_size), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, source.path, -1, wide_path.data(), wide_size);
  WIN32_FILE_ATTRIBUTE_DATA attributes;
  if (!GetFileAttributesExW(wide_path.c_str(), GetFileExInfoStandard,
                            &attributes) ||
      (attributes.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0) {
    return false;
  }
  *size = (static_cast<uint64_t>(attributes.nFileSizeHigh) << 32) |
          attributes.nFileSizeLow;
  return true;
#else
  struct stat info;
  if (source.fd >= 0) {
    if (fstat(source.fd, &info) != 0) {
      return false;
    }
  } else if (source.path[0] == '\0' || stat(source.path, &info) != 0) {
    return false;
  }
  if (!S_ISREG(info.st_mode) || info.st_size < 0) {
    return false;
  }
  *size = static_cast<uint64_t>(info.st_size);
  return true;
#endif  // defined(_WIN32)
}

// The last node of a list, null for an empty list.
LiteRtOpaqueOptions LastNode(LiteRtOpaqueOptions options) {
  LiteRtOpaqueOptions last = nullptr;
  while (options != nullptr) {
    last = options;
    if (LiteRtGetNextOpaqueOptions(&options) != kLiteRtStatusOk) {
      break;
    }
  }
  return last;
}

bool HasIdentifier(LiteRtOpaqueOptions node, const char* identifier) {
  const char* node_identifier = nullptr;
  return LiteRtGetOpaqueOptionsIdentifier(node, &node_identifier) ==
             kLiteRtStatusOk &&
         node_identifier != nullptr &&
         std::strcmp(node_identifier, identifier) == 0;
}

}  // namespace

Expected<std::unique_ptr<WeightStreamSources>> WeightStreamSources::Build(
    std::vector<StreamedBufferInfo> buffers,
    const std::vector<WeightBankDescriptor>& banks,
    weight_loader::WeightLoader* loader) {
  std::unique_ptr<WeightStreamSources> result(new WeightStreamSources());
  result->sources_.reserve(buffers.size());

  for (StreamedBufferInfo& buffer : buffers) {
    bool listed = false;
    for (LiteRtWeightStreamSource& known : result->sources_) {
      if (known.external_buffer_id == buffer.external_buffer_id) {
        // The same buffer through another constant: keep an id of a constant.
        if (known.model_buffer_id < 0) {
          known.model_buffer_id = buffer.model_buffer_id;
        }
        listed = true;
        break;
      }
    }
    if (listed) {
      continue;
    }
    const std::string what =
        absl::StrCat("streamed external buffer ", buffer.external_buffer_id,
                     " of group '", buffer.group_name, "'");

    LiteRtWeightStreamSource source = {};
    source.abi_header.struct_size = sizeof(LiteRtWeightStreamSource);
    source.abi_header.major_version = LITERT_WEIGHT_STREAM_SOURCES_ABI_MAJOR;
    source.abi_header.minor_version = LITERT_WEIGHT_STREAM_SOURCES_ABI_MINOR;
    source.external_buffer_id = buffer.external_buffer_id;
    source.model_buffer_id = buffer.model_buffer_id;
    source.group_offset = buffer.group_offset;
    source.length = buffer.length;
    source.fd = -1;
    source.os_file_handle = nullptr;
    source.path = "";

    const WeightBankDescriptor* bank = nullptr;
    for (const WeightBankDescriptor& candidate : banks) {
      if (candidate.group_name == buffer.group_name) {
        bank = &candidate;
        break;
      }
    }
    if (bank != nullptr) {
      // The options say where the group is.
      if (bank->length != 0 &&
          (buffer.group_offset > bank->length ||
           buffer.length > bank->length - buffer.group_offset)) {
        return Unexpected(
            kLiteRtStatusErrorFileIO,
            absl::StrCat("Weight streaming: ", what, " needs bytes [",
                         buffer.group_offset, ", +", buffer.length,
                         ") of its group, but the bank that the options "
                         "describe has ",
                         bank->length, " bytes (", bank->path, ")"));
      }
      if (bank->offset > kUint64Max - buffer.group_offset) {
        return Unexpected(
            kLiteRtStatusErrorFileIO,
            absl::StrCat("Weight streaming: ", what,
                         " is beyond the last file offset (", bank->path, ")"));
      }
      result->strings_.push_back(bank->path);
      source.path = result->strings_.back().c_str();
      source.file_offset = bank->offset + buffer.group_offset;
    } else {
      weight_loader::WeightFileRange range;
      const LiteRtStatus status = loader != nullptr
                                      ? loader->GetExternalWeightFileRange(
                                            buffer.external_buffer_id, &range)
                                      : kLiteRtStatusErrorNotFound;
      if (status != kLiteRtStatusOk) {
        return Unexpected(
            kLiteRtStatusErrorFileIO,
            absl::StrCat(
                "Weight streaming: cannot locate ", what, " in a file (",
                LiteRtGetStatusString(status),
                "). A streamed buffer must be in a file: give the model's "
                "weights as a file, or name the file of the group with the "
                "weight streaming options."));
      }
      if (range.length != buffer.length) {
        return Unexpected(
            kLiteRtStatusErrorFileIO,
            absl::StrCat("Weight streaming: ", what, " has ", buffer.length,
                         " bytes in the model and ", range.length,
                         " bytes in the weight loader"));
      }
      source.fd = range.fd;
      source.os_file_handle = range.os_file_handle;
      result->strings_.push_back(range.path != nullptr ? range.path : "");
      source.path = result->strings_.back().c_str();
      source.file_offset = range.offset;
    }

    uint64_t file_size = 0;
    if (!GetFileSize(source, &file_size)) {
      return Unexpected(
          kLiteRtStatusErrorFileIO,
          absl::StrCat("Weight streaming: the file of ", what,
                       " cannot be found or is not a file",
                       source.path[0] != '\0' ? " (" : "", source.path,
                       source.path[0] != '\0' ? ")" : ""));
    }
    if (source.file_offset > kUint64Max - source.length ||
        file_size < source.file_offset + source.length) {
      return Unexpected(
          kLiteRtStatusErrorFileIO,
          absl::StrCat("Weight streaming: the file of ", what,
                       " is truncated: the buffer is bytes [",
                       source.file_offset, ", +", source.length,
                       ") and the file has ", file_size, " bytes",
                       source.path[0] != '\0' ? " (" : "", source.path,
                       source.path[0] != '\0' ? ")" : ""));
    }
    if (source.file_offset % 4096 == 0) {
      source.flags |= LITERT_WEIGHT_STREAM_SOURCE_FLAG_FILE_OFFSET_ALIGNED;
    }

    result->strings_.push_back(std::move(buffer.packing));
    source.packing = result->strings_.back().c_str();
    result->strings_.push_back(std::move(buffer.group_name));
    source.group_name = result->strings_.back().c_str();
    result->sources_.push_back(source);
  }

  LiteRtWeightStreamSources& table = result->table_;
  table.abi_header.struct_size = sizeof(LiteRtWeightStreamSources);
  table.abi_header.major_version = LITERT_WEIGHT_STREAM_SOURCES_ABI_MAJOR;
  table.abi_header.minor_version = LITERT_WEIGHT_STREAM_SOURCES_ABI_MINOR;
  table.num_sources = static_cast<uint32_t>(result->sources_.size());
  table.source_struct_size = sizeof(LiteRtWeightStreamSource);
  table.sources = result->sources_.data();
  return result;
}

void WeightStreamSources::ClearModelBufferIds() {
  for (LiteRtWeightStreamSource& source : sources_) {
    source.model_buffer_id = -1;
  }
}

Expected<LiteRtOpaqueOptions> WeightStreamSources::CreateOptionsNode() const {
  LiteRtOpaqueOptions node = nullptr;
  // The table stays with this object: the node only points at it.
  LITERT_RETURN_IF_ERROR(LiteRtCreateOpaqueOptions(
      LITERT_WEIGHT_STREAM_SOURCES_OPTIONS_ID,
      const_cast<LiteRtWeightStreamSources*>(&table_), [](void*) {}, &node));
  if (const LiteRtStatus status =
          LiteRtSetOpaqueOptionsHash(node, &HashWeightStreamSourcesNode);
      status != kLiteRtStatusOk) {
    LiteRtDestroyOpaqueOptions(node);
    return Unexpected(status,
                      "Failed to set the hash of the weight stream "
                      "sources node");
  }
  return node;
}

Expected<std::vector<WeightBankDescriptor>> GetWeightBankDescriptors(
    LiteRtOpaqueOptions options) {
  std::vector<WeightBankDescriptor> banks;
  void* payload = nullptr;
  if (options == nullptr ||
      LiteRtFindOpaqueOptionsData(options,
                                  LrtGetWeightStreamingOptionsIdentifier(),
                                  &payload) != kLiteRtStatusOk) {
    return banks;  // No weight streaming options.
  }
  LrtWeightStreamingOptions* parsed = nullptr;
  if (const LiteRtStatus status = LrtCreateWeightStreamingOptionsFromToml(
          static_cast<const char*>(payload), &parsed);
      status != kLiteRtStatusOk) {
    return Unexpected(status, "The weight streaming options do not parse");
  }
  int num_banks = 0;
  LiteRtStatus status =
      LrtGetNumWeightStreamingOptionsBanks(parsed, &num_banks);
  for (int i = 0; status == kLiteRtStatusOk && i < num_banks; ++i) {
    const char* group_name = nullptr;
    const char* path = nullptr;
    WeightBankDescriptor bank;
    status = LrtGetWeightStreamingOptionsBank(parsed, i, &group_name, &path,
                                              &bank.offset, &bank.length);
    if (status == kLiteRtStatusOk) {
      bank.group_name = group_name;
      bank.path = path;
      banks.push_back(std::move(bank));
    }
  }
  LrtDestroyWeightStreamingOptions(parsed);
  if (status != kLiteRtStatusOk) {
    return Unexpected(status, "Failed to read the weight streaming options");
  }
  return banks;
}

int SetConstantHashOnWeightStreamingOptions(LiteRtOpaqueOptions options) {
  int count = 0;
  while (options != nullptr) {
    if (HasIdentifier(options, LrtGetWeightStreamingOptionsIdentifier()) &&
        LiteRtSetOpaqueOptionsHash(options, &HashWeightStreamingOptionsNode) ==
            kLiteRtStatusOk) {
      ++count;
    }
    if (LiteRtGetNextOpaqueOptions(&options) != kLiteRtStatusOk) {
      break;
    }
  }
  return count;
}

bool PopWeightStreamSourcesNode(LiteRtOpaqueOptions* options) {
  if (options == nullptr || *options == nullptr) {
    return true;
  }
  const LiteRtOpaqueOptions last = LastNode(*options);
  if (HasIdentifier(last, LITERT_WEIGHT_STREAM_SOURCES_OPTIONS_ID)) {
    return LiteRtPopOpaqueOptions(options) == kLiteRtStatusOk;
  }
  // Not at the end: is it anywhere?
  for (LiteRtOpaqueOptions node = *options; node != nullptr;) {
    if (HasIdentifier(node, LITERT_WEIGHT_STREAM_SOURCES_OPTIONS_ID)) {
      return false;
    }
    if (LiteRtGetNextOpaqueOptions(&node) != kLiteRtStatusOk) {
      break;
    }
  }
  return true;
}

}  // namespace litert::internal
