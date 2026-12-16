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

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_SERIALIZATION_WEIGHT_CACHE_SERIALIZATION_CACHE_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_SERIALIZATION_WEIGHT_CACHE_SERIALIZATION_CACHE_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/precision.h"
#include "ml_drift_delegate/delegate/serialization_weight_cache/cache_builder.h"
#include "ml_drift_delegate/delegate/serialization_weight_cache/file_util.h"
#include "ml_drift_delegate/delegate/serialization_weight_cache/mmap_handle.h"
#include "ml_drift_delegate/delegate/serialization_weight_cache/page_cache_warmer.h"
#include "ml_drift_delegate/delegate/unowned_tensor_desc.h"
#include "tflite/c/common.h"

namespace ml_drift {

using ::litert::ml_drift::ReleaseDataCallback;
using ::litert::ml_drift::UnownedDataTensorDescriptor;

// The key to identify a cache entry. It is not enough to use the global tensor
// id to identify a cache entry because quantization tensors have a different
// global tensor id space.
struct CacheKey {
  CacheKey(uint32_t global_tensor_id, bool is_quantization_param_tensor)
      : global_tensor_id(global_tensor_id),
        is_quantization_param_tensor(is_quantization_param_tensor) {}

  // The global tensor id for the tensor.
  uint32_t global_tensor_id;
  // If the tensor is a quantization parameter tensor, it will have a different
  // global tensor id space. These two fields must be used together to identify
  // an entry.
  bool is_quantization_param_tensor;

  bool operator==(const CacheKey& other) const {
    return global_tensor_id == other.global_tensor_id &&
           is_quantization_param_tensor == other.is_quantization_param_tensor;
  }

  struct Hash {
    size_t operator()(const CacheKey& key) const {
      std::hash<uint64_t> hasher;
      return hasher(key.global_tensor_id) ^
             hasher(key.is_quantization_param_tensor);
    }
  };
};

// The location and descriptor of a buffer in the cache. This information is
// used to construct the flatbuffer.
struct CacheEntry {
  CacheEntry(BufferLocation location, TensorDescriptor tensor_desc)
      : location(std::move(location)), tensor_desc(std::move(tensor_desc)) {}

  BufferLocation location;
  TensorDescriptor tensor_desc;
};

// Identifies the backing constant buffer of a TFLite tensor without reading
// its weight bytes. Inline FlatBuffer buffers (`model->buffers()`) and
// external weight buffers (`Tensor.external_buffer`) live in distinct ID
// spaces and are tagged separately.
struct ConstantBufferId {
  enum class Source : uint8_t {
    kInlineBuffer = 1,
    kExternalBuffer = 2,
  };
  Source source = Source::kInlineBuffer;
  uint64_t id = 0;
};

// Options for generating a unique model identifier for the weight cache.
// Pack the struct to prevent hashing uninitialized alignment padding bytes.
#pragma pack(push, 1)
struct ModelIdentifierOptions {
  MlDriftDelegatePrecision precision = kDefault;
  bool prefer_texture_weights = false;
  bool allow_src_quantized_fc_conv_ops = false;
  bool prepare_weights_in_batches = false;
  bool serialize_external_tensors = false;
  bool ordered_by_size = true;
  bool use_ir_model = false;
};
#pragma pack(pop)

// Allows MLDrift to directly load packed weights from disk instead of having to
// repack them every time.
class SerializationWeightCache {
 public:
  SerializationWeightCache() = default;

  // Non-copyable.
  SerializationWeightCache(const SerializationWeightCache&) = delete;
  SerializationWeightCache& operator=(const SerializationWeightCache&) = delete;

  // Non-moveable.
  SerializationWeightCache(SerializationWeightCache&&) = delete;
  SerializationWeightCache& operator=(SerializationWeightCache&&) = delete;

  // Makes the cache provider ready for new entries to be inserted via Insert().
  // When insertion is done, StopBuild() should be called to write the data to
  // disk.
  absl::Status StartBuild(absl::string_view directory,
                          absl::string_view model_token,
                          uint64_t unique_model_identifier);
  // Starts building the cache using the given file descriptor. The file
  // descriptor is owned by the cache.
  absl::Status StartBuild(int fd, uint64_t unique_model_identifier);

  // Writes the new cache entries from Insert() to disk at the file path
  // specified in StartBuild().
  absl::Status StopBuild();

  // Loads the cache from the given path.
  absl::Status Load(absl::string_view directory, absl::string_view model_token,
                    uint64_t unique_model_identifier);
  // Loads the cache from the given file descriptor. The file descriptor is
  // owned by the cache.
  absl::Status Load(int fd, uint64_t unique_model_identifier);

  // Returns the TensorDescriptor for the given global_tensor_id. Will error if
  // the global_tensor_id is not found.
  absl::Status LookUp(uint32_t global_tensor_id,
                      bool is_quantization_param_tensor,
                      TensorDescriptor& tensor_desc);

  // Similar to the above, but returns an unowned data tensor descriptor which
  // is backed by mmap'd memory. This is used to avoid unnecessary copies when
  // creating tensors from the cache. This approach is useful on Apple platforms
  // where the CPU/GPU memory is unified.
  //
  // Returns:
  //   - unowned_data_tensor_desc: The unowned data tensor descriptor that has a
  //       pointer to the data.
  //   - page_adjusted_offset: The offset of the data in the mmaped memory.
  //   - release_data_callback: A callback to release the data when it is no
  //       longer needed. The user is responsible for calling this callback
  //       when they are done using the data.
  absl::Status LookUp(uint32_t global_tensor_id,
                      bool is_quantization_param_tensor,
                      UnownedDataTensorDescriptor& unowned_data_tensor_desc,
                      size_t& page_adjusted_offset,
                      ReleaseDataCallback& release_data_callback);

  // Returns true if the loaded cache has an entry for `global_tensor_id`, i.e.
  // `LookUp()` won't fail because the entry is missing.
  bool Contains(uint32_t global_tensor_id,
                bool is_quantization_param_tensor) const {
    return !IsBuilding() &&
           global_tensor_id_to_cache_entry_.find(CacheKey{
               global_tensor_id, is_quantization_param_tensor}) !=
               global_tensor_id_to_cache_entry_.end();
  }

  // Returns true if the cache is ready for Insert() to be called.
  bool IsReadyForInsert() const { return IsBuilding(); }

  // Inserts a new TensorDescriptor into the cache using the global_tensor_id as
  // the key.
  absl::Status Insert(uint32_t global_tensor_id,
                      bool is_quantization_param_tensor,
                      const TensorDescriptor& tensor_desc);

  // Like Insert(), but writes `data` directly to the cache file without
  // allocating or copying into the staging buffer. `tensor_desc`'s own data is
  // ignored. Useful when the caller already holds a CPU-readable view of the
  // tensor bytes (for example a shared unified-memory GPU buffer).
  absl::Status InsertFromSpan(uint32_t global_tensor_id,
                              bool is_quantization_param_tensor,
                              const TensorDescriptor& tensor_desc,
                              absl::Span<const uint8_t> data);

  // Like Insert(), but the tensor data isn't taken from `tensor_desc`, whose
  // data is ignored. Instead, `write_data` is called with a staging buffer of
  // `size` bytes to fill with the tensor data. The staging buffer is reused
  // across insertions, so the caller doesn't need to allocate a CPU copy of
  // every tensor, e.g. when reading the tensor back from the GPU.
  absl::Status InsertWithWriter(
      uint32_t global_tensor_id, bool is_quantization_param_tensor,
      const TensorDescriptor& tensor_desc, size_t size,
      absl::FunctionRef<absl::Status(absl::Span<uint8_t>)> write_data);

  // Releases the cache's memory.
  void Release();

  // Starts reading the buffers of the loaded cache from the cache file on a
  // background thread, so that the operating system has them in its page cache
  // by the time they are accessed through the memory mappings that LookUp()
  // returns. This is useful right after the file was built, because the pages
  // that were just written don't necessarily stay in the page cache.
  //
  // Subsequent calls for additional subgraphs append their buffer ranges
  // without cancelling an in-progress read-ahead. The read is best effort and
  // StopReadAhead() abandons it. Does nothing if the cache is building or isn't
  // loaded.
  void StartReadAhead();

  // Stops the read that StartReadAhead() started, if it is still running.
  // Thread-safe, and cheap when no read is running.
  void StopReadAhead() { page_cache_warmer_.Stop(); }

  // Returns the current size of the cache.
  size_t GetCurrentSize() const {
    return global_tensor_id_to_cache_entry_.size();
  }

  // A general helper function for generating a unique model + runtime options
  // identifier for the weight cache. Users may choose to use this function to
  // generate a unique identifier for their cache or they may choose to use
  // their own custom logic. When `get_constant_buffer_id` is provided, every
  // constant tensor's buffer source, buffer ID, type, and byte size across the
  // full subgraph (without the 100-tensor cap of
  // `tflite::delegates::Serialization::GetFingerprint`) are mixed into the key
  // without reading weight bytes so distinct subgraphs with identical topology
  // and tensor sizes never collide.
  static uint64_t GenerateUniqueModelIdentifier(
      absl::string_view model_token, TfLiteContext* context,
      const TfLiteDelegateParams* delegate_params,
      absl::string_view serialization_prefix,
      const ModelIdentifierOptions& options,
      std::optional<absl::FunctionRef<std::optional<ConstantBufferId>(size_t)>>
          get_constant_buffer_id = std::nullopt);

 private:
  friend class SerializationWeightCacheTestPeer;

  absl::Status LoadInternal(const FileDescriptor& fd,
                            uint64_t unique_model_identifier);

  absl::Status StartBuildInternal(uint64_t unique_model_identifier);

  absl::Status SetFilePath(absl::string_view directory,
                           absl::string_view model_token);

  // Returns true if any weights have been added to the underlying builder.
  bool IsBuilding() const { return is_building_; };

  // Path to the cache file.
  std::string file_path_;

  // Unique model identifier for the cache file.
  uint64_t unique_model_identifier_;

  // Mapping of the global tensor id to the cache entry.
  std::unordered_multimap<CacheKey, CacheEntry, CacheKey::Hash>
      global_tensor_id_to_cache_entry_;

  // MMap allocation handler.
  std::vector<MMapHandle> mmap_handles_;

  // The offset to the first buffer data in the MMap allocation.
  size_t mmap_buffer_base_offset_ = 0;

  // Can hold a file descriptor when building a temporary cache to prevent it
  // from being deleted.
  FileDescriptor temporary_file_descriptor_;

  // Used to build the cache.
  CacheBuilder builder_;

  // This is used to check whether the builder is active, which means that
  // some of the buffers are not available/can't be retrieved.
  bool is_building_ = false;

  // True after LoadInternal() succeeds, until the next build, load, or
  // Release().
  bool is_loaded_ = false;

  // Stores the loaded buffer addresses corresponding to the given offset in
  // the cache file.
  std::map<size_t, void*> offset_to_addr_;

  // True if this is the first build in the current instance. Used to determine
  // whether to truncate or append to the file.
  bool is_first_build_ = true;

  // Reads the cache file in the background for StartReadAhead().
  PageCacheWarmer page_cache_warmer_;
};

}  // namespace ml_drift

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_SERIALIZATION_WEIGHT_CACHE_SERIALIZATION_CACHE_H_
