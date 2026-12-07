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

#include "ml_drift_delegate/delegate/serialization_weight_cache/serialization_weight_cache.h"

#include <fcntl.h>  // IWYU pragma: keep b/332641196

#include <memory>

#include "absl/types/span.h"  // from @com_google_absl
#include "tflite/c/common.h"
#include "farmhash.h"
namespace ml_drift {
namespace {
inline uint64_t Fingerprint64(const char* s, size_t len) {
  return util::Fingerprint64(s, len);
}
}  // namespace
}  // namespace ml_drift

#if defined(_WIN32)
#include <io.h>
#define F_OK 0
#else  // defined(_WIN32)
#include <unistd.h>
#endif  // defined(_WIN32)

#include <algorithm>
#include <cerrno>  // IWYU pragma: keep
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "flatbuffers/verifier.h"  // from @flatbuffers
#include "ml_drift/common/task/serialization_base.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/serialization_weight_cache/build_identifier.h"
#include "ml_drift_delegate/delegate/serialization_weight_cache/cache_builder.h"
#include "ml_drift_delegate/delegate/serialization_weight_cache/file_util.h"
#include "ml_drift_delegate/delegate/serialization_weight_cache/mmap_handle.h"
#include "ml_drift_delegate/delegate/serialization_weight_cache/serialization_schema_generated.h"

namespace ml_drift {

namespace {

// Returns true if the given path exists.
[[nodiscard]]
bool FileExists(const char* path) {
  return access(path, F_OK) != -1;
}

[[nodiscard]]
std::string JoinPath(absl::string_view path1, absl::string_view path2) {
#if defined(_WIN32)
  char slash = '\\';
#else   // defined(_WIN32)
  char slash = '/';
#endif  // defined(_WIN32)
  return (path1.empty() || path1.back() == slash)
             ? absl::StrCat(path1, path2)
             : absl::StrCat(path1, std::string(1, slash), path2);
}

// Combines two 64-bit fingerprints using the FarmHash / CityHash mixing
// algorithm (util/hash/farmhash.cc).
uint64_t CombineFingerprints(uint64_t l, uint64_t h) {
  const uint64_t kMul = 0x9ddfea08eb382d69ULL;
  uint64_t a = (l ^ h) * kMul;
  a ^= (a >> 47);
  uint64_t b = (h ^ a) * kMul;
  b ^= (b >> 44);
  b *= kMul;
  b ^= (b >> 41);
  b *= kMul;
  return b;
}

bool IsConstantTensor(
    size_t tensor_idx, const TfLiteTensor& tensor,
    std::optional<absl::FunctionRef<bool(size_t)>> is_extra_constant_tensor) {
  if (tensor.allocation_type == kTfLiteMmapRo ||
      tensor.allocation_type == kTfLitePersistentRo) {
    return true;
  }
  return is_extra_constant_tensor.has_value() &&
         (*is_extra_constant_tensor)(tensor_idx);
}

uint64_t ComputeContextFingerprint(
    const TfLiteContext& context,
    std::optional<absl::FunctionRef<bool(size_t)>> is_extra_constant_tensor) {
  // Cap the number of tensors hashed from the context table to match TFLite's
  // default model-fingerprint heuristic while keeping hashing O(1).
  constexpr size_t kMaxTensorsToConsider = 100;
  const size_t num_tensors_to_consider =
      context.tensors != nullptr
          ? std::min<size_t>(context.tensors_size, kMaxTensorsToConsider)
          : 0;
  std::vector<uint64_t> context_data;
  context_data.reserve(1 + 2 * num_tensors_to_consider);
  context_data.push_back(static_cast<uint64_t>(context.tensors_size));
  for (size_t i = 0; i < num_tensors_to_consider; ++i) {
    const TfLiteTensor& tensor = context.tensors[i];
    context_data.push_back(static_cast<uint64_t>(tensor.type));
    context_data.push_back(IsConstantTensor(i, tensor, is_extra_constant_tensor)
                               ? static_cast<uint64_t>(tensor.bytes)
                               : 0);
  }
  return Fingerprint64(reinterpret_cast<const char*>(context_data.data()),
                       context_data.size() * sizeof(uint64_t));
}

uint64_t ComputePartitionFingerprint(
    const TfLiteContext* context, const TfLiteDelegateParams& delegate_params,
    std::optional<absl::FunctionRef<bool(size_t)>> is_extra_constant_tensor) {
  std::vector<uint64_t> partition_data;
  const TfLiteIntArray* nodes = delegate_params.nodes_to_replace;
  const TfLiteIntArray* input_tensors = delegate_params.input_tensors;
  const TfLiteIntArray* output_tensors = delegate_params.output_tensors;
  const size_t num_nodes = (nodes != nullptr && nodes->size > 0)
                               ? static_cast<size_t>(nodes->size)
                               : 0;
  const size_t num_inputs =
      (input_tensors != nullptr && input_tensors->size > 0)
          ? static_cast<size_t>(input_tensors->size)
          : 0;
  const size_t num_outputs =
      (output_tensors != nullptr && output_tensors->size > 0)
          ? static_cast<size_t>(output_tensors->size)
          : 0;
  partition_data.reserve(num_nodes + 3 * num_inputs + 2 * num_outputs + 3);
  partition_data.push_back(static_cast<uint64_t>(num_nodes));
  for (size_t i = 0; i < num_nodes; ++i) {
    partition_data.push_back(static_cast<uint64_t>(nodes->data[i]));
  }
  partition_data.push_back(static_cast<uint64_t>(num_inputs));
  for (size_t i = 0; i < num_inputs; ++i) {
    const int tensor_idx = input_tensors->data[i];
    partition_data.push_back(static_cast<uint64_t>(tensor_idx));
    if (context != nullptr && context->tensors != nullptr && tensor_idx >= 0 &&
        static_cast<size_t>(tensor_idx) < context->tensors_size) {
      const TfLiteTensor& tensor = context->tensors[tensor_idx];
      partition_data.push_back(static_cast<uint64_t>(tensor.type));
      partition_data.push_back(IsConstantTensor(static_cast<size_t>(tensor_idx),
                                                tensor,
                                                is_extra_constant_tensor)
                                   ? static_cast<uint64_t>(tensor.bytes)
                                   : 0);
    }
  }
  partition_data.push_back(static_cast<uint64_t>(num_outputs));
  for (size_t i = 0; i < num_outputs; ++i) {
    const int tensor_idx = output_tensors->data[i];
    partition_data.push_back(static_cast<uint64_t>(tensor_idx));
    if (context != nullptr && context->tensors != nullptr && tensor_idx >= 0 &&
        static_cast<size_t>(tensor_idx) < context->tensors_size) {
      partition_data.push_back(
          static_cast<uint64_t>(context->tensors[tensor_idx].type));
    }
  }
  return Fingerprint64(reinterpret_cast<const char*>(partition_data.data()),
                       partition_data.size() * sizeof(uint64_t));
}

}  // namespace

absl::Status SerializationWeightCache::StartBuild(
    absl::string_view directory, absl::string_view model_token,
    uint64_t unique_model_identifier) {
  if (IsBuilding()) {
    return absl::InvalidArgumentError(
        "Cannot start building when the cache is already building.");
  }
  ABSL_RETURN_IF_ERROR(SetFilePath(directory, model_token));
  temporary_file_descriptor_.Close();
  return StartBuildInternal(unique_model_identifier);
}

absl::Status SerializationWeightCache::StartBuildInternal(
    uint64_t unique_model_identifier) {
  unique_model_identifier_ = unique_model_identifier;
  if (!builder_.IsStarted()) {
    absl::Status status;
    if (temporary_file_descriptor_.IsValid()) {
      status = builder_.Start(std::move(temporary_file_descriptor_),
                              unique_model_identifier_,
                              /*append=*/!is_first_build_);
    } else {
      status = builder_.Start(file_path_, unique_model_identifier_,
                              /*append=*/!is_first_build_);
    }
    if (!status.ok()) {
      return status;
    }
  }
  is_first_build_ = false;
  ABSL_RETURN_IF_ERROR(builder_.StartBuildStep(unique_model_identifier_));
  // Duplicate the file descriptor to avoid losing the temporary file when
  // the builder is reset. The file descriptor is a RAII object. It will be
  // cleaned up when the builder_ is destroyed.
  temporary_file_descriptor_ = builder_.GetFileDescriptor().Duplicate();
  is_building_ = true;

  return absl::OkStatus();
}

absl::Status SerializationWeightCache::StartBuild(
    int fd, uint64_t unique_model_identifier) {
  if (IsBuilding()) {
    // Close the fd since we took ownership of it.
    if (fd >= 0) {
      close(fd);
    }
    return absl::InvalidArgumentError(
        "Cannot start building when the cache is already building.");
  }
  temporary_file_descriptor_.Reset(fd);
  file_path_ = absl::StrCat("FD:", fd);
  return StartBuildInternal(unique_model_identifier);
}

absl::Status SerializationWeightCache::StopBuild() {
  // If we never started building, then we can exit early.
  if (!IsBuilding()) {
    return absl::OkStatus();
  }
  ABSL_RETURN_IF_ERROR(builder_.StopBuildStep());
  is_building_ = false;
  return absl::OkStatus();
}

absl::Status SerializationWeightCache::Load(absl::string_view directory,
                                            absl::string_view model_token,
                                            uint64_t unique_model_identifier) {
  ABSL_RETURN_IF_ERROR(SetFilePath(directory, model_token));

  bool opened_internally = false;
  if (!temporary_file_descriptor_.IsValid()) {
    if (!FileExists(file_path_.c_str())) {
      return absl::NotFoundError(absl::StrCat(
          "MLDrift shared memory serialization cache: could not load ",
          file_path_, ": ", strerror(errno)));
    }
    temporary_file_descriptor_ = FileDescriptor::Open(
        file_path_.c_str(), O_RDONLY);  // NOLINT: b/332641196
    opened_internally = true;
  }

  auto status =
      LoadInternal(temporary_file_descriptor_, unique_model_identifier);
  if (!status.ok() && opened_internally) {
    temporary_file_descriptor_.Close();
  }
  return status;
}

absl::Status SerializationWeightCache::LoadInternal(
    const FileDescriptor& fd, uint64_t unique_model_identifier) {
  mmap_buffer_base_offset_ = 0;
  global_tensor_id_to_cache_entry_.clear();
  mmap_handles_.resize(2);
  ScopeGuard unmap_on_fail([this] { mmap_handles_.clear(); });

  // Mmap just the header for now.
  MMapHandle& header_handle = mmap_handles_.at(0);
  ABSL_RETURN_IF_ERROR(header_handle.Map(
      fd,
      /*offset=*/0, sizeof(MLDriftCacheHeader), file_path_.c_str()));

  if (header_handle.size() < sizeof(MLDriftCacheHeader)) {
    return absl::InternalError("Invalid cache file size");
  }

  const MLDriftCacheHeader header = [&header_handle] {
    MLDriftCacheHeader header;
    memcpy(&header, header_handle.data(), sizeof(header));
    return header;
  }();

  if (header.version != MLDriftCacheHeader::kVersion) {
    return absl::InternalError(absl::StrCat(
        "Incompatible header version. Got ", header.version, ", expected ",
        MLDriftCacheHeader::kVersion, ". Cache needs to be built again."));
  }

  if (!ml_drift::CheckBuildIdentifier(
          absl::MakeSpan(header.mldrift_build_identifier,
                         sizeof(header.mldrift_build_identifier)))) {
    return absl::InternalError(
        "Incompatible MLDrift version. Cache needs to be built again.");
  }

  unique_model_identifier_ = unique_model_identifier;

  // Mmap just the model cache.
  MMapHandle& buffer_list_handle = mmap_handles_.at(1);
  ABSL_RETURN_IF_ERROR(buffer_list_handle.Map(fd, header.buffer_list_offset,
                                              header.buffer_list_size,
                                              file_path_.c_str()));

  if (buffer_list_handle.size() < header.buffer_list_size) {
    return absl::InternalError("Invalid buffer list size");
  }

  // Verify the flatbuffer part of the file.
  flatbuffers::Verifier verifier(buffer_list_handle.data(),
                                 header.buffer_list_size);
  if (!ml_drift::cache::schema::VerifyModelCacheBuffer(verifier)) {
    return absl::InternalError("Model cache validation failed.");
  }
  is_first_build_ = false;

  // Load flatbuffer.
  const ml_drift::cache::schema::ModelCache* model_cache =
      ml_drift::cache::schema::GetModelCache(buffer_list_handle.data());
  if (!model_cache) {
    return absl::InternalError("Could not load model cache from cache file.");
  }

  const ml_drift::cache::schema::SubgraphBufferList* current_subgraph = nullptr;
  if (model_cache->subgraphs()) {
    if (model_cache->subgraphs()->size() > kMaxSupportedSubgraphs) {
      return absl::InternalError("Corrupted cache: Too many subgraphs.");
    }
    for (const auto* subgraph : *model_cache->subgraphs()) {
      if (subgraph->unique_model_identifier() == unique_model_identifier_) {
        current_subgraph = subgraph;
        break;
      }
    }
  }

  if (!current_subgraph) {
    return absl::NotFoundError(absl::StrCat(
        "Subgraph ", unique_model_identifier_, " not found in cache."));
  }

  mmap_buffer_base_offset_ = current_subgraph->base_offset();
  if (const auto buffers = current_subgraph->buffers(); buffers) {
    for (auto* buffer : *buffers) {
      if (!buffer) {
        return absl::InternalError("Invalid buffer address in buffer list.");
      }

      // Tensor will be decoded without its data. Its data will be read
      // separately on demand.
      TensorDescriptor tensor_desc;
      ABSL_RETURN_IF_ERROR(Decode(buffer->tensor_descriptor(), &tensor_desc));

      global_tensor_id_to_cache_entry_.emplace(
          std::piecewise_construct,
          std::forward_as_tuple(buffer->global_tensor_id(),
                                buffer->is_quantization_param_tensor()),
          std::forward_as_tuple(BufferLocation{.offset = buffer->offset(),
                                               .size = buffer->size()},
                                std::move(tensor_desc)));
    }
  }

  unmap_on_fail.Deactivate();
  return absl::OkStatus();
}

absl::Status SerializationWeightCache::Load(int fd,
                                            uint64_t unique_model_identifier) {
  temporary_file_descriptor_.Reset(fd);
  file_path_ = absl::StrCat("FD:", fd);

  return LoadInternal(temporary_file_descriptor_, unique_model_identifier);
}

absl::Status SerializationWeightCache::LookUp(
    uint32_t global_tensor_id, bool is_quantization_param_tensor,
    UnownedDataTensorDescriptor& unowned_data_tensor_desc,
    size_t& page_adjusted_offset, ReleaseDataCallback& release_data_callback) {
  if (IsBuilding()) {
    return absl::InvalidArgumentError(
        "Cannot look up a buffer in a cache that is building.");
  }
  if (!temporary_file_descriptor_.IsValid()) {
    return absl::InvalidArgumentError(
        "Cannot look up a buffer in a cache that is not loaded.");
  }
  auto offset_it = global_tensor_id_to_cache_entry_.find(
      CacheKey{global_tensor_id, is_quantization_param_tensor});
  if (offset_it == global_tensor_id_to_cache_entry_.end()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Failed to look up ", global_tensor_id, " from cache."));
  }
  const auto& cache_entry = offset_it->second;
  TensorDescriptor tensor_desc_no_data = cache_entry.tensor_desc;

  if (cache_entry.location.offset >
      std::numeric_limits<size_t>::max() - mmap_buffer_base_offset_) {
    return absl::InvalidArgumentError(
        absl::StrCat("Cache entry offset integer overflow: offset=",
                     cache_entry.location.offset,
                     ", base_offset=", mmap_buffer_base_offset_));
  }
  size_t offset = mmap_buffer_base_offset_ + cache_entry.location.offset;

  auto mmap_handle = std::make_unique<MMapHandle>();
  ABSL_RETURN_IF_ERROR(mmap_handle->Map(temporary_file_descriptor_, offset,
                                        cache_entry.location.size,
                                        file_path_.c_str()));
  page_adjusted_offset = mmap_handle->offset_page_adjustment();

  unowned_data_tensor_desc = UnownedDataTensorDescriptor(
      tensor_desc_no_data,
      absl::MakeSpan(mmap_handle->data(), cache_entry.location.size));

  // Take ownership of the mmaped memory so the caller can release it after
  // it has been uploaded to the GPU.
  release_data_callback = mmap_handle->TakeOwnership();

  return absl::OkStatus();
}

absl::Status SerializationWeightCache::LookUp(uint32_t global_tensor_id,
                                              bool is_quantization_param_tensor,
                                              TensorDescriptor& tensor_desc) {
  if (IsBuilding()) {
    return absl::InvalidArgumentError(
        "Cannot look up a buffer in a cache that is building.");
  }
  if (!temporary_file_descriptor_.IsValid()) {
    return absl::InvalidArgumentError(
        "Cannot look up a buffer in a cache that is not loaded.");
  }
  auto offset_it = global_tensor_id_to_cache_entry_.find(
      CacheKey{global_tensor_id, is_quantization_param_tensor});
  if (offset_it == global_tensor_id_to_cache_entry_.end()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Failed to look up ", global_tensor_id, " from cache."));
  }
  const auto& cache_entry = offset_it->second;
  tensor_desc = cache_entry.tensor_desc;

  auto file_size = temporary_file_descriptor_.SetPosFromEnd(0);
  if (file_size < 0) {
    return absl::InternalError("Failed to get file size.");
  }

  if (cache_entry.location.offset >
      std::numeric_limits<size_t>::max() - mmap_buffer_base_offset_) {
    return absl::InvalidArgumentError(
        absl::StrCat("Cache entry offset integer overflow: offset=",
                     cache_entry.location.offset,
                     ", base_offset=", mmap_buffer_base_offset_));
  }
  size_t offset = mmap_buffer_base_offset_ + cache_entry.location.offset;
  size_t size = cache_entry.location.size;

  if (size > file_size || offset > file_size - size) {
    return absl::InvalidArgumentError(
        absl::StrCat("Cache entry location out of bounds: offset=", offset,
                     ", size=", size, ", file_size=", file_size));
  }

  temporary_file_descriptor_.SetPos(offset);

  std::vector<uint8_t> data(size);

  if (!temporary_file_descriptor_.Read(data.data(), size)) {
    return absl::InternalError("Failed to lookup serialized tensor from file.");
  }

  tensor_desc.SetData(std::move(data));

  return absl::OkStatus();
}

absl::Status SerializationWeightCache::Insert(
    uint32_t global_tensor_id, bool is_quantization_param_tensor,
    const TensorDescriptor& tensor_desc) {
  return InsertFromSpan(global_tensor_id, is_quantization_param_tensor,
                        tensor_desc, tensor_desc.GetData());
}

absl::Status SerializationWeightCache::InsertFromSpan(
    uint32_t global_tensor_id, bool is_quantization_param_tensor,
    const TensorDescriptor& tensor_desc, absl::Span<const uint8_t> data) {
  if (!IsBuilding()) {
    return absl::InvalidArgumentError(
        "Cannot insert a buffer in a cache that is not building.");
  }

  if (auto offset_it = global_tensor_id_to_cache_entry_.find(
          CacheKey{global_tensor_id, is_quantization_param_tensor});
      offset_it != global_tensor_id_to_cache_entry_.end()) {
    return absl::InvalidArgumentError("Tensor already exists in cache.");
  }

  TensorDescriptor tensor_desc_without_data;
  tensor_desc.CopyWithoutData(&tensor_desc_without_data);

  BufferLocation location;
  ABSL_RETURN_IF_ERROR(builder_.Append(
      global_tensor_id, is_quantization_param_tensor, tensor_desc_without_data,
      data.data(), data.size(), location));

  global_tensor_id_to_cache_entry_.emplace(
      std::piecewise_construct,
      std::forward_as_tuple(global_tensor_id, is_quantization_param_tensor),
      std::forward_as_tuple(std::move(location),
                            std::move(tensor_desc_without_data)));
  return absl::OkStatus();
}

absl::Status SerializationWeightCache::InsertWithWriter(
    uint32_t global_tensor_id, bool is_quantization_param_tensor,
    const TensorDescriptor& tensor_desc, size_t size,
    absl::FunctionRef<absl::Status(absl::Span<uint8_t>)> write_data) {
  if (!IsBuilding()) {
    return absl::InvalidArgumentError(
        "Cannot insert a buffer in a cache that is not building.");
  }

  if (auto offset_it = global_tensor_id_to_cache_entry_.find(
          CacheKey{global_tensor_id, is_quantization_param_tensor});
      offset_it != global_tensor_id_to_cache_entry_.end()) {
    return absl::InvalidArgumentError("Tensor already exists in cache.");
  }

  void* ptr = builder_.Reserve(size);
  if (ptr == nullptr && size > 0) {
    return absl::ResourceExhaustedError(
        "Failed to allocate memory for cache staging buffer.");
  }
  if (size > 0) {
    ABSL_RETURN_IF_ERROR(
        write_data(absl::MakeSpan(static_cast<uint8_t*>(ptr), size)));
  }

  TensorDescriptor tensor_desc_without_data;
  tensor_desc.CopyWithoutData(&tensor_desc_without_data);

  BufferLocation location;
  ABSL_RETURN_IF_ERROR(
      builder_.Append(global_tensor_id, is_quantization_param_tensor,
                      tensor_desc_without_data, ptr, size, location));

  global_tensor_id_to_cache_entry_.emplace(
      std::piecewise_construct,
      std::forward_as_tuple(global_tensor_id, is_quantization_param_tensor),
      std::forward_as_tuple(std::move(location),
                            std::move(tensor_desc_without_data)));
  return absl::OkStatus();
}

void SerializationWeightCache::Release() {
  global_tensor_id_to_cache_entry_.clear();
  mmap_handles_.clear();
  mmap_buffer_base_offset_ = 0;
  builder_ = CacheBuilder();
}

absl::Status SerializationWeightCache::SetFilePath(
    absl::string_view directory, absl::string_view model_token) {
  if (absl::StrContains(model_token, "/") ||
      absl::StrContains(model_token, "\\") ||
      absl::StrContains(model_token, "..")) {
    return absl::InvalidArgumentError(
        "Invalid model_token: contains path traversal characters.");
  }
  std::string file_name =
      absl::StrCat(model_token, "_mldrift_weight_cache.bin");
  std::string path = JoinPath(directory, file_name);
  if (IsBuilding()) {
    return absl::InvalidArgumentError(
        "Cannot change the path of a cache that has already been loaded.");
  }
  // We try to keep file_path_'s data as stable as possible. Don't overwrite
  // if the path hasn't changed.
  if (file_path_ != path) {
    file_path_ = path;
  }
  return absl::OkStatus();
}

uint64_t SerializationWeightCache::GenerateUniqueModelIdentifier(
    absl::string_view model_token, TfLiteContext* context,
    const TfLiteDelegateParams* delegate_params,
    absl::string_view serialization_prefix,
    const ModelIdentifierOptions& options,
    std::optional<absl::FunctionRef<bool(size_t)>> is_extra_constant_tensor) {
  // Generate fingerprints for the relevant delegate data options.
  uint64_t options_fingerprint = CombineFingerprints(
      Fingerprint64(reinterpret_cast<const char*>(&options), sizeof(options)),
      Fingerprint64(reinterpret_cast<const char*>(&kMinAlignment),
                    sizeof(kMinAlignment)));

  // Add "_external_tensors" to prevent collision with the non-external
  // tensors serialization.
  std::string custom_key = absl::StrCat(
      serialization_prefix, options_fingerprint, "_external_tensors");

  // Compute a weight-cache fingerprint locally (rather than extending TFLite's
  // `Serialization::GetFingerprint` across the separate `tensorflow` repo) so
  // the key depends on model identity, delegate options, subgraph topology,
  // tensor types, and 64-bit constant/external weight sizes while staying
  // invariant to non-constant activation / KV-cache buffer sizes (e.g.
  // `--max_num_tokens` resizing), allowing one packed weight cache across all
  // context lengths.
  uint64_t fingerprint =
      CombineFingerprints(Fingerprint64(model_token.data(), model_token.size()),
                          Fingerprint64(custom_key.data(), custom_key.size()));

  if (context != nullptr) {
    fingerprint = CombineFingerprints(
        fingerprint,
        ComputeContextFingerprint(*context, is_extra_constant_tensor));
  }

  if (delegate_params != nullptr) {
    fingerprint = CombineFingerprints(
        fingerprint, ComputePartitionFingerprint(context, *delegate_params,
                                                 is_extra_constant_tensor));
  }

  return fingerprint;
}

}  // namespace ml_drift
