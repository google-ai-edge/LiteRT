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
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <cassert>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "ml_drift/common/access_type.h"  // from @ml_drift
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/serialization_base_generated.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/precision.h"
#include "ml_drift_delegate/delegate/serialization_weight_cache/build_identifier.h"
#include "ml_drift_delegate/delegate/serialization_weight_cache/cache_builder.h"
#include "ml_drift_delegate/delegate/serialization_weight_cache/serialization_schema_generated.h"
#include "tflite/c/c_api_types.h"
#include "tflite/c/common.h"

namespace ml_drift {
class SerializationWeightCacheTestPeer {
 public:
  static void InjectMaliciousCacheEntry(SerializationWeightCache& cache,
                                        uint32_t global_tensor_id,
                                        bool is_quantization_param_tensor,
                                        size_t offset, size_t size) {
    CacheKey key{global_tensor_id, is_quantization_param_tensor};
    auto it = cache.global_tensor_id_to_cache_entry_.find(key);
    if (it != cache.global_tensor_id_to_cache_entry_.end()) {
      it->second.location.offset = offset;
      it->second.location.size = size;
    }
  }
  static void SetMMapBaseOffset(SerializationWeightCache& cache,
                                size_t offset) {
    cache.mmap_buffer_base_offset_ = offset;
  }
};
}  // namespace ml_drift

namespace mldrift {
namespace {

using ::ml_drift::DataType;
using ::ml_drift::Layout;
using ::ml_drift::TensorStorageType;
using ::testing::AllOf;
using ::testing::ElementsAreArray;
using ::testing::Eq;
using ::testing::HasSubstr;
using ::testing::Property;
using ::testing::status::StatusIs;

MATCHER_P(TensorDescEq, expected, "") {
  return ExplainMatchResult(
      AllOf(Property(&ml_drift::TensorDescriptor::GetDataType,
                     Eq(expected.GetDataType())),
            Property(&ml_drift::TensorDescriptor::GetStorageType,
                     Eq(expected.GetStorageType())),
            Property(&ml_drift::TensorDescriptor::GetLayout,
                     Eq(expected.GetLayout())),
            Property(&ml_drift::TensorDescriptor::GetData,
                     ElementsAreArray(expected.GetData()))),
      arg, result_listener);
}

struct SerializationWeightCacheTest : public ::testing::TestWithParam<bool> {
  void SetUp() override { AddTensors(); }

  void AddTensors() {
    const int num_external_tensors = 20;
    // Create a few different types of tensors to help verify
    // serialized tensors are matched with their correct ids.
    static const DataType kDataTypes[] = {DataType::kFloat32, DataType::kInt8};
    static const TensorStorageType kStorageTypes[] = {
        TensorStorageType::kTexture2D, TensorStorageType::kImageBuffer,
        TensorStorageType::kBuffer};
    static const Layout kLayouts[] = {Layout::kHWC, Layout::kBHWDC,
                                      Layout::kLinear, Layout::kBHWC};

    for (size_t i = 0; i < num_external_tensors; ++i) {
      DataType data_type = kDataTypes[i % 2];
      TensorStorageType storage_type = kStorageTypes[i % 3];
      Layout layout = kLayouts[i % 4];
      tensor_descs[i] =
          ml_drift::TensorDescriptor(data_type, storage_type, layout);
      // Fill the data with a unique value for each tensor.
      std::vector<uint8_t> data(i);
      for (size_t j = 0; j < i; ++j) {
        data[j] = j;
      }
      tensor_descs[i].SetAccess(ml_drift::AccessType::kRead);
      tensor_descs[i].SetData(std::move(data));
    }
  }

  void InsertTensors(bool is_quantization_param_tensor) {
    for (const auto& [id, tensor_desc] : tensor_descs) {
      ASSERT_OK(cache.Insert(id, is_quantization_param_tensor, tensor_desc));
    }
  }

  bool GetQuantizationParamTensor() { return GetParam(); }

  absl::flat_hash_map<uint32_t, ml_drift::TensorDescriptor> tensor_descs;
  ml_drift::SerializationWeightCache cache;
  std::string tmp_dir = ::testing::TempDir();
};

TEST_P(SerializationWeightCacheTest, StartBuildFailsIfFilePathIsInvalid) {
  const uint64_t unique_model_identifier = 9876;
  EXPECT_THAT(
      cache.StartBuild("", "model_token", unique_model_identifier),
      StatusIs(::util::error::INTERNAL, HasSubstr("Could not open file")));

  EXPECT_THAT(
      cache.StartBuild("/seldf/sedsft", "model_token", unique_model_identifier),
      StatusIs(::util::error::INTERNAL, HasSubstr("Could not open file")));
}

TEST_P(SerializationWeightCacheTest, StartBuildSucceeds) {
  const uint64_t unique_model_identifier = 9876;
  ASSERT_OK(cache.StartBuild(tmp_dir, "start_build_succeeds",
                             unique_model_identifier));
  ASSERT_OK(cache.StopBuild());
}

TEST_P(SerializationWeightCacheTest,
       EmptyCacheFileIsWrittenAndLoadedSuccessfully) {
  // Start build but insert no tensors.
  const uint64_t unique_model_identifier = 9876;
  ASSERT_OK(
      cache.StartBuild(tmp_dir, "empty_cache_file", unique_model_identifier));
  ASSERT_OK(cache.StopBuild());

  // Load the "empty" cache file.
  ASSERT_OK(cache.Load(tmp_dir, "empty_cache_file", unique_model_identifier));

  // Attempting to lookup any tensor should fail since it is empty.
  uint32_t global_tensor_id = 12345;
  ml_drift::TensorDescriptor tensor_desc;
  EXPECT_THAT(
      cache.LookUp(global_tensor_id, GetQuantizationParamTensor(), tensor_desc),
      StatusIs(::util::error::INVALID_ARGUMENT,
               HasSubstr("Failed to look up ")));
}

TEST_P(SerializationWeightCacheTest, InsertFailsWhenCacheIsNotBuilding) {
  EXPECT_THAT(
      cache.Insert(tensor_descs.begin()->first, GetQuantizationParamTensor(),
                   tensor_descs.begin()->second),
      StatusIs(
          ::util::error::INVALID_ARGUMENT,
          HasSubstr("Cannot insert a buffer in a cache that is not building")));
}

TEST_P(SerializationWeightCacheTest,
       InsertFailsWhenTensorDescriptorIsAlreadyInserted) {
  const uint64_t unique_model_identifier = 9876;
  ASSERT_OK(cache.StartBuild(
      tmp_dir, "insert_fails_when_tensor_descriptor_is_already_inserted",
      unique_model_identifier));
  ASSERT_OK(cache.Insert(tensor_descs.begin()->first,
                         GetQuantizationParamTensor(),
                         tensor_descs.begin()->second));
  EXPECT_THAT(
      cache.Insert(tensor_descs.begin()->first, GetQuantizationParamTensor(),
                   tensor_descs.begin()->second),
      StatusIs(::util::error::INVALID_ARGUMENT,
               HasSubstr("Tensor already exists in cache")));
}

TEST_P(SerializationWeightCacheTest, LookUpFailsIfKeyDoesntMatch) {
  const uint64_t unique_model_identifier = 9876;
  ASSERT_OK(cache.StartBuild(tmp_dir, "look_up_fails_if_key_doesnt_match",
                             unique_model_identifier));
  InsertTensors(/*is_quantization_param_tensor=*/GetParam());
  ASSERT_OK(cache.StopBuild());

  uint32_t global_tensor_id = 12345;
  ml_drift::TensorDescriptor tensor_desc;
  tensor_desc.SetAccess(ml_drift::AccessType::kRead);
  EXPECT_THAT(
      cache.LookUp(global_tensor_id, GetQuantizationParamTensor(), tensor_desc),
      StatusIs(::util::error::INVALID_ARGUMENT,
               HasSubstr("Failed to look up ")));
}

TEST_P(SerializationWeightCacheTest, ContainsReportsLoadedEntries) {
  const uint64_t unique_model_identifier = 9876;
  ASSERT_OK(cache.StartBuild(tmp_dir, "contains_reports_loaded_entries",
                             unique_model_identifier));
  InsertTensors(/*is_quantization_param_tensor=*/GetParam());
  // Entries can't be looked up while building.
  EXPECT_FALSE(cache.Contains(tensor_descs.begin()->first, GetParam()));
  ASSERT_OK(cache.StopBuild());
  ASSERT_OK(cache.Load(tmp_dir, "contains_reports_loaded_entries",
                       unique_model_identifier));

  for (const auto& [id, tensor_desc] : tensor_descs) {
    EXPECT_TRUE(cache.Contains(id, GetParam())) << id;
    EXPECT_FALSE(cache.Contains(id, !GetParam())) << id;
  }
  EXPECT_FALSE(cache.Contains(12345, GetParam()));
}

TEST_P(SerializationWeightCacheTest, LookUpFailsIfCacheIsBuilding) {
  const uint64_t unique_model_identifier = 9876;
  ASSERT_OK(cache.StartBuild(tmp_dir, "look_up_fails_if_cache_is_building",
                             unique_model_identifier));
  InsertTensors(/*is_quantization_param_tensor=*/GetParam());

  for (const auto& [id, tensor_desc] : tensor_descs) {
    ml_drift::TensorDescriptor looked_up_tensor_desc;
    EXPECT_THAT(
        cache.LookUp(id, GetQuantizationParamTensor(), looked_up_tensor_desc),
        StatusIs(
            ::util::error::INVALID_ARGUMENT,
            HasSubstr("Cannot look up a buffer in a cache that is building")));
  }
}

TEST_P(SerializationWeightCacheTest, LookUpSucceeds) {
  const uint64_t unique_model_identifier = 9876;
  ASSERT_OK(
      cache.StartBuild(tmp_dir, "look_up_succeeds", unique_model_identifier));
  InsertTensors(/*is_quantization_param_tensor=*/GetParam());
  ASSERT_OK(cache.StopBuild());
  ASSERT_OK(cache.Load(tmp_dir, "look_up_succeeds", unique_model_identifier));

  for (const auto& [id, tensor_desc] : tensor_descs) {
    ml_drift::TensorDescriptor looked_up_tensor_desc;
    ASSERT_OK(
        cache.LookUp(id, GetQuantizationParamTensor(), looked_up_tensor_desc));
    EXPECT_THAT(looked_up_tensor_desc, TensorDescEq(tensor_desc));
  }
}

TEST_P(SerializationWeightCacheTest, InsertWithWriterLookUpSucceeds) {
  const uint64_t unique_model_identifier = 9876;
  ASSERT_OK(cache.StartBuild(tmp_dir, "insert_with_writer_look_up_succeeds",
                             unique_model_identifier));
  for (const auto& [id, tensor_desc] : tensor_descs) {
    // The written data comes from the writer, not from the descriptor.
    ml_drift::TensorDescriptor tensor_desc_without_data;
    tensor_desc.CopyWithoutData(&tensor_desc_without_data);
    const absl::Span<const uint8_t> data = tensor_desc.GetData();
    ASSERT_OK(cache.InsertWithWriter(
        id, GetQuantizationParamTensor(), tensor_desc_without_data, data.size(),
        [&](absl::Span<uint8_t> staging) -> absl::Status {
          EXPECT_EQ(staging.size(), data.size());
          std::copy(data.begin(), data.end(), staging.begin());
          return absl::OkStatus();
        }));
  }
  ASSERT_OK(cache.StopBuild());
  ASSERT_OK(cache.Load(tmp_dir, "insert_with_writer_look_up_succeeds",
                       unique_model_identifier));

  for (const auto& [id, tensor_desc] : tensor_descs) {
    ml_drift::TensorDescriptor looked_up_tensor_desc;
    ASSERT_OK(
        cache.LookUp(id, GetQuantizationParamTensor(), looked_up_tensor_desc));
    EXPECT_THAT(looked_up_tensor_desc, TensorDescEq(tensor_desc));
  }
}

TEST_P(SerializationWeightCacheTest, InsertWithWriterPropagatesWriterError) {
  const uint64_t unique_model_identifier = 9876;
  ASSERT_OK(cache.StartBuild(tmp_dir,
                             "insert_with_writer_propagates_writer_error",
                             unique_model_identifier));
  ml_drift::TensorDescriptor tensor_desc;
  tensor_desc.SetAccess(ml_drift::AccessType::kRead);
  EXPECT_THAT(cache.InsertWithWriter(
                  /*global_tensor_id=*/10, GetQuantizationParamTensor(),
                  tensor_desc, /*size=*/4,
                  [](absl::Span<uint8_t>) -> absl::Status {
                    return absl::InternalError("GPU read failed");
                  }),
              StatusIs(::util::error::INTERNAL, HasSubstr("GPU read failed")));
}

// The delegate falls back to Insert() when the writer of InsertWithWriter()
// returns an UnimplementedError, so a failed InsertWithWriter() must not leave
// anything behind for that tensor.
TEST_P(SerializationWeightCacheTest,
       InsertSucceedsAfterInsertWithWriterFailsForTheSameTensor) {
  const uint64_t unique_model_identifier = 9876;
  ASSERT_OK(cache.StartBuild(tmp_dir,
                             "insert_succeeds_after_insert_with_writer_fails",
                             unique_model_identifier));
  for (const auto& [id, tensor_desc] : tensor_descs) {
    // The writer isn't called for empty tensors, so there's nothing to fail.
    if (!tensor_desc.GetData().empty()) {
      EXPECT_THAT(cache.InsertWithWriter(
                      id, GetQuantizationParamTensor(), tensor_desc,
                      tensor_desc.GetData().size(),
                      [](absl::Span<uint8_t>) -> absl::Status {
                        return absl::UnimplementedError("can't read directly");
                      }),
                  StatusIs(::util::error::UNIMPLEMENTED));
    }
    ASSERT_OK(cache.Insert(id, GetQuantizationParamTensor(), tensor_desc));
  }
  ASSERT_OK(cache.StopBuild());
  ASSERT_OK(cache.Load(tmp_dir,
                       "insert_succeeds_after_insert_with_writer_fails",
                       unique_model_identifier));

  for (const auto& [id, tensor_desc] : tensor_descs) {
    ml_drift::TensorDescriptor looked_up_tensor_desc;
    ASSERT_OK(
        cache.LookUp(id, GetQuantizationParamTensor(), looked_up_tensor_desc));
    EXPECT_THAT(looked_up_tensor_desc, TensorDescEq(tensor_desc));
  }
}

TEST_P(SerializationWeightCacheTest, InsertWithWriterFailsWhenNotBuilding) {
  ml_drift::TensorDescriptor tensor_desc;
  bool writer_called = false;
  EXPECT_THAT(
      cache.InsertWithWriter(/*global_tensor_id=*/10,
                             GetQuantizationParamTensor(), tensor_desc,
                             /*size=*/4,
                             [&](absl::Span<uint8_t>) -> absl::Status {
                               writer_called = true;
                               return absl::OkStatus();
                             }),
      StatusIs(
          ::util::error::INVALID_ARGUMENT,
          HasSubstr("Cannot insert a buffer in a cache that is not building")));
  EXPECT_FALSE(writer_called);
}

TEST_P(SerializationWeightCacheTest,
       LookUpSucceedsEvenWithEmptyTensorDescriptorData) {
  const uint64_t unique_model_identifier = 9876;
  ASSERT_OK(cache.StartBuild(
      tmp_dir, "look_up_succeeds_even_with_empty_tensor_descriptor_data",
      unique_model_identifier));
  uint32_t global_tensor_id = 10;
  ml_drift::TensorDescriptor tensor_desc;
  tensor_desc.SetAccess(ml_drift::AccessType::kRead);
  ASSERT_OK(cache.Insert(global_tensor_id, GetQuantizationParamTensor(),
                         tensor_desc));
  EXPECT_OK(cache.StopBuild());

  ASSERT_OK(cache.Load(
      tmp_dir, "look_up_succeeds_even_with_empty_tensor_descriptor_data",
      unique_model_identifier));

  ml_drift::TensorDescriptor looked_up_tensor_desc;
  ASSERT_OK(cache.LookUp(global_tensor_id, GetQuantizationParamTensor(),
                         looked_up_tensor_desc));
  EXPECT_THAT(looked_up_tensor_desc, TensorDescEq(tensor_desc));
}

TEST_P(SerializationWeightCacheTest, LookUpIntegerOverflowFails) {
  const uint64_t unique_model_identifier = 9876;
  ASSERT_OK(cache.StartBuild(tmp_dir, "look_up_integer_overflow_fails",
                             unique_model_identifier));
  uint32_t global_tensor_id = 10;
  ml_drift::TensorDescriptor tensor_desc;
  tensor_desc.SetAccess(ml_drift::AccessType::kRead);
  tensor_desc.SetData({1, 2, 3, 4});
  ASSERT_OK(cache.Insert(global_tensor_id, GetQuantizationParamTensor(),
                         tensor_desc));
  EXPECT_OK(cache.StopBuild());

  ASSERT_OK(cache.Load(tmp_dir, "look_up_integer_overflow_fails",
                       unique_model_identifier));

  // Inject a malicious entry that will cause integer overflow.
  ml_drift::SerializationWeightCacheTestPeer::SetMMapBaseOffset(cache, 100);
  size_t huge_offset = std::numeric_limits<size_t>::max() - 99;
  ml_drift::SerializationWeightCacheTestPeer::InjectMaliciousCacheEntry(
      cache, global_tensor_id, GetQuantizationParamTensor(), huge_offset, 4);

  ml_drift::TensorDescriptor looked_up_tensor_desc;
  EXPECT_THAT(cache.LookUp(global_tensor_id, GetQuantizationParamTensor(),
                           looked_up_tensor_desc),
              StatusIs(::util::error::INVALID_ARGUMENT,
                       HasSubstr("Cache entry offset integer overflow:")));
}

TEST_P(SerializationWeightCacheTest, LookUpOutOfBoundsFails) {
  const uint64_t unique_model_identifier = 9876;
  ASSERT_OK(cache.StartBuild(tmp_dir, "look_up_out_of_bounds_fails",
                             unique_model_identifier));
  uint32_t global_tensor_id = 10;
  ml_drift::TensorDescriptor tensor_desc;
  tensor_desc.SetAccess(ml_drift::AccessType::kRead);
  tensor_desc.SetData({1, 2, 3, 4});
  ASSERT_OK(cache.Insert(global_tensor_id, GetQuantizationParamTensor(),
                         tensor_desc));
  EXPECT_OK(cache.StopBuild());

  ASSERT_OK(cache.Load(tmp_dir, "look_up_out_of_bounds_fails",
                       unique_model_identifier));

  // Inject a malicious entry with a massive size.
  ml_drift::SerializationWeightCacheTestPeer::InjectMaliciousCacheEntry(
      cache, global_tensor_id, GetQuantizationParamTensor(), 0,
      std::numeric_limits<size_t>::max() / 2);

  ml_drift::TensorDescriptor looked_up_tensor_desc;
  EXPECT_THAT(cache.LookUp(global_tensor_id, GetQuantizationParamTensor(),
                           looked_up_tensor_desc),
              StatusIs(::util::error::INVALID_ARGUMENT,
                       HasSubstr("Cache entry location out of bounds:")));
}

class OOMTensorDescriptor : public ml_drift::TensorDescriptor {
 public:
  absl::Span<const uint8_t> GetData() const override {
    // Return a massive span size to simulate OOM without actually allocating.
    // std::numeric_limits<size_t>::max() / 2 avoids overflow when adding
    // alignment.
    return absl::MakeSpan(reinterpret_cast<const uint8_t*>(1),
                          std::numeric_limits<size_t>::max() / 2);
  }
};

TEST_P(SerializationWeightCacheTest, InsertHandlesOOMGracefully) {
  const uint64_t unique_model_identifier = 9876;
  ASSERT_OK(cache.StartBuild(tmp_dir, "insert_handles_oom_gracefully",
                             unique_model_identifier));
  uint32_t global_tensor_id = 10;
  OOMTensorDescriptor tensor_desc;

  EXPECT_THAT(
      cache.Insert(global_tensor_id, GetQuantizationParamTensor(), tensor_desc),
      StatusIs(
          ::util::error::RESOURCE_EXHAUSTED,
          HasSubstr("Failed to allocate memory for cache staging buffer.")));
  EXPECT_OK(cache.StopBuild());
}

TEST_P(SerializationWeightCacheTest, ExceedsMaxSupportedSubgraphsFails) {
  const uint64_t unique_model_identifier_base = 1000;
  ml_drift::TensorDescriptor tensor_desc;
  tensor_desc.SetAccess(ml_drift::AccessType::kRead);

  for (int i = 0; i <= ml_drift::kMaxSupportedSubgraphs; ++i) {
    ASSERT_OK(cache.StartBuild(tmp_dir, "exceeds_max_subgraphs",
                               unique_model_identifier_base + i));
    ASSERT_OK(cache.Insert(i, GetQuantizationParamTensor(), tensor_desc));
    ASSERT_OK(cache.StopBuild());
  }

  EXPECT_THAT(cache.StartBuild(tmp_dir, "exceeds_max_subgraphs",
                               unique_model_identifier_base +
                                   ml_drift::kMaxSupportedSubgraphs + 1),
              StatusIs(::util::error::INTERNAL,
                       HasSubstr("Corrupted cache: Too many subgraphs.")));
}

TEST_P(SerializationWeightCacheTest, LookUpWithoutLoadFails) {
  const uint64_t unique_model_identifier = 9876;
  ASSERT_OK(cache.StartBuild(tmp_dir, "look_up_without_load_fails",
                             unique_model_identifier));
  InsertTensors(/*is_quantization_param_tensor=*/GetParam());
  ASSERT_OK(cache.StopBuild());

  ml_drift::SerializationWeightCache new_cache;
  for (const auto& [id, tensor_desc] : tensor_descs) {
    ml_drift::TensorDescriptor looked_up_tensor_desc;
    EXPECT_THAT(
        new_cache.LookUp(id, GetQuantizationParamTensor(),
                         looked_up_tensor_desc),
        StatusIs(::util::error::INVALID_ARGUMENT,
                 HasSubstr("Cannot look up a buffer in a cache that is not "
                           "loaded.")));
  }
}

TEST_P(SerializationWeightCacheTest, UniqueModelIdentifierIsUsedToRejectCache) {
  const uint64_t unique_model_identifier = 9876;
  ASSERT_OK(cache.StartBuild(tmp_dir,
                             "unique_model_identifier_is_used_to_reject_cache",
                             unique_model_identifier));
  uint32_t global_tensor_id = 10;
  ml_drift::TensorDescriptor tensor_desc;
  tensor_desc.SetAccess(ml_drift::AccessType::kRead);
  ASSERT_OK(cache.Insert(global_tensor_id, GetQuantizationParamTensor(),
                         tensor_desc));
  EXPECT_OK(cache.StopBuild());

  const uint64_t different_unique_model_identifier = 67890;
  EXPECT_THAT(
      cache.Load(tmp_dir, "unique_model_identifier_is_used_to_reject_cache",
                 different_unique_model_identifier),
      testing::status::StatusIs(::util::error::NOT_FOUND,
                                testing::HasSubstr("not found in cache")));

  ASSERT_OK(cache.Load(tmp_dir,
                       "unique_model_identifier_is_used_to_reject_cache",
                       unique_model_identifier));
}

TEST_P(SerializationWeightCacheTest, MultipleSubgraphsShareCacheWorks) {
  ASSERT_OK(cache.StartBuild(tmp_dir, "multiple_subgraphs_share_cache", 111));
  uint32_t id1 = 10;
  ml_drift::TensorDescriptor desc1;
  desc1.SetAccess(ml_drift::AccessType::kRead);
  ASSERT_OK(cache.Insert(id1, GetQuantizationParamTensor(), desc1));
  EXPECT_OK(cache.StopBuild());

  // Now build for another subgraph on the same file.
  // We need to reuse the file, so we use the same model_token.
  // But we use a different unique_model_identifier.
  ASSERT_OK(cache.StartBuild(tmp_dir, "multiple_subgraphs_share_cache", 222));
  uint32_t id2 = 20;
  ml_drift::TensorDescriptor desc2;
  desc2.SetAccess(ml_drift::AccessType::kWrite);
  ASSERT_OK(cache.Insert(id2, GetQuantizationParamTensor(), desc2));
  EXPECT_OK(cache.StopBuild());

  // Verify we can load and find tensors for subgraph 1.
  ASSERT_OK(cache.Load(tmp_dir, "multiple_subgraphs_share_cache", 111));
  ml_drift::TensorDescriptor looked_up_desc1;
  ASSERT_OK(cache.LookUp(id1, GetQuantizationParamTensor(), looked_up_desc1));
  EXPECT_THAT(looked_up_desc1, TensorDescEq(desc1));

  // Verify we can load and find tensors for subgraph 2.
  ASSERT_OK(cache.Load(tmp_dir, "multiple_subgraphs_share_cache", 222));
  ml_drift::TensorDescriptor looked_up_desc2;
  ASSERT_OK(cache.LookUp(id2, GetQuantizationParamTensor(), looked_up_desc2));
  EXPECT_THAT(looked_up_desc2, TensorDescEq(desc2));
}

TEST_P(SerializationWeightCacheTest, LoadFailureThenStartBuildSucceeds) {
  const uint64_t identifier1 = 111;
  const uint64_t identifier2 = 222;
  const std::string model_token = "load_failure_then_start_build_succeeds";

  // 1. Create cache file with identifier1.
  ASSERT_OK(cache.StartBuild(tmp_dir, model_token, identifier1));
  uint32_t id1 = 10;
  ml_drift::TensorDescriptor desc1;
  desc1.SetAccess(ml_drift::AccessType::kRead);
  ASSERT_OK(cache.Insert(id1, GetQuantizationParamTensor(), desc1));
  EXPECT_OK(cache.StopBuild());

  // Create a new cache instance to simulate a new session/process.
  ml_drift::SerializationWeightCache new_cache;

  // 2. Attempt to load identifier2 (which is NOT in the cache).
  // This should fail, but it will open the file O_RDONLY.
  EXPECT_THAT(new_cache.Load(tmp_dir, model_token, identifier2),
              StatusIs(::util::error::NOT_FOUND));

  // 3. Call StartBuild for identifier2.
  // With the bug, this will fail because it tries to reuse the O_RDONLY FD.
  // With the fix, it should succeed and append.
  ASSERT_OK(new_cache.StartBuild(tmp_dir, model_token, identifier2));
  uint32_t id2 = 20;
  ml_drift::TensorDescriptor desc2;
  desc2.SetAccess(ml_drift::AccessType::kWrite);
  ASSERT_OK(new_cache.Insert(id2, GetQuantizationParamTensor(), desc2));
  EXPECT_OK(new_cache.StopBuild());

  // Verify we can load both now.
  ASSERT_OK(new_cache.Load(tmp_dir, model_token, identifier1));
  ml_drift::TensorDescriptor looked_up_desc1;
  ASSERT_OK(
      new_cache.LookUp(id1, GetQuantizationParamTensor(), looked_up_desc1));
  EXPECT_THAT(looked_up_desc1, TensorDescEq(desc1));

  ASSERT_OK(new_cache.Load(tmp_dir, model_token, identifier2));
  ml_drift::TensorDescriptor looked_up_desc2;
  ASSERT_OK(
      new_cache.LookUp(id2, GetQuantizationParamTensor(), looked_up_desc2));
  EXPECT_THAT(looked_up_desc2, TensorDescEq(desc2));
}

TEST(SerializationWeightCacheTest, FileDescriptorSupportWorks) {
  const std::string tmp_dir = std::getenv("TEST_TMPDIR");
  const std::string file_path = tmp_dir + "/fd_test_cache.bin";

  // Clean up if file exists.
  std::remove(file_path.c_str());

  int fd = open(file_path.c_str(), O_CREAT | O_RDWR,  // NOLINT: b/332641196
                0644);
  ASSERT_GE(fd, 0);

  ml_drift::SerializationWeightCache cache;
  uint64_t identifier = 12345;

  // Test StartBuild with FD.
  ASSERT_OK(cache.StartBuild(fd, identifier));

  uint32_t tensor_id = 10;
  ml_drift::TensorDescriptor desc;
  desc.SetAccess(ml_drift::AccessType::kRead);
  std::vector<uint8_t> data = {1, 2, 3, 4};
  desc.SetData(std::move(data));

  ASSERT_OK(
      cache.Insert(tensor_id, /*is_quantization_param_tensor=*/false, desc));
  EXPECT_OK(cache.StopBuild());

  // Test Load with FD.
  // We need a new FD because the previous one was closed by cache destruction
  // or reset.
  int fd_read = open(file_path.c_str(), O_RDONLY);  // NOLINT: b/332641196
  ASSERT_GE(fd_read, 0);

  ASSERT_OK(cache.Load(fd_read, identifier));

  ml_drift::TensorDescriptor looked_up_desc;
  ASSERT_OK(cache.LookUp(tensor_id, /*is_quantization_param_tensor=*/false,
                         looked_up_desc));

  EXPECT_THAT(looked_up_desc, TensorDescEq(desc));

  // Clean up.
  std::remove(file_path.c_str());
}

TEST(SerializationWeightCacheUniqueModelIdentifierTest,
     OptionsAffectFingerprint) {
  const std::string model_token = "test_model";
  const std::string prefix = "prefix";
  const MlDriftDelegatePrecision precision = kDefault;

  // Base fingerprint with default options.
  ml_drift::ModelIdentifierOptions default_options;
  default_options.precision = precision;
  default_options.prefer_texture_weights = false;
  default_options.allow_src_quantized_fc_conv_ops = false;
  default_options.prepare_weights_in_batches = false;
  default_options.serialize_external_tensors = false;
  default_options.ordered_by_size = true;
  default_options.use_ir_model = false;

  uint64_t base_fp =
      ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
          model_token, /*context=*/nullptr, /*delegate_params=*/nullptr, prefix,
          default_options);

  // Test precision changes fingerprint.
  ml_drift::ModelIdentifierOptions fp_precision_options = default_options;
  fp_precision_options.precision = kFp16;
  EXPECT_NE(base_fp,
            ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
                model_token, /*context=*/nullptr, /*delegate_params=*/nullptr,
                prefix, fp_precision_options));

  // Test prefer_texture_weights changes fingerprint.
  ml_drift::ModelIdentifierOptions fp_prefer_texture_options = default_options;
  fp_prefer_texture_options.prefer_texture_weights = true;
  EXPECT_NE(base_fp,
            ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
                model_token, /*context=*/nullptr, /*delegate_params=*/nullptr,
                prefix, fp_prefer_texture_options));

  // Test allow_src_quantized_fc_conv_ops changes fingerprint.
  ml_drift::ModelIdentifierOptions fp_allow_src_quantized_options =
      default_options;
  fp_allow_src_quantized_options.allow_src_quantized_fc_conv_ops = true;
  EXPECT_NE(base_fp,
            ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
                model_token, /*context=*/nullptr, /*delegate_params=*/nullptr,
                prefix, fp_allow_src_quantized_options));

  // Test prepare_weights_in_batches changes fingerprint.
  ml_drift::ModelIdentifierOptions fp_prepare_batches_options = default_options;
  fp_prepare_batches_options.prepare_weights_in_batches = true;
  EXPECT_NE(base_fp,
            ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
                model_token, /*context=*/nullptr, /*delegate_params=*/nullptr,
                prefix, fp_prepare_batches_options));

  // Test serialize_external_tensors changes fingerprint.
  ml_drift::ModelIdentifierOptions fp_serialize_tensors_options =
      default_options;
  fp_serialize_tensors_options.serialize_external_tensors = true;
  EXPECT_NE(base_fp,
            ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
                model_token, /*context=*/nullptr, /*delegate_params=*/nullptr,
                prefix, fp_serialize_tensors_options));

  // Test ordered_by_size changes fingerprint.
  ml_drift::ModelIdentifierOptions fp_ordered_by_size_options = default_options;
  fp_ordered_by_size_options.ordered_by_size = false;
  EXPECT_NE(base_fp,
            ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
                model_token, /*context=*/nullptr, /*delegate_params=*/nullptr,
                prefix, fp_ordered_by_size_options));

  // Test use_ir_model changes fingerprint.
  ml_drift::ModelIdentifierOptions fp_use_ir_model_options = default_options;
  fp_use_ir_model_options.use_ir_model = true;
  EXPECT_NE(base_fp,
            ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
                model_token, /*context=*/nullptr, /*delegate_params=*/nullptr,
                prefix, fp_use_ir_model_options));
}

TEST(SerializationWeightCacheUniqueModelIdentifierTest,
     InvariantToNonConstantTensorSizeChanges) {
  const std::string model_token = "test_llm_model";
  const std::string prefix = "gpuv3_metal_data_";
  ml_drift::ModelIdentifierOptions options;
  options.precision = kFp16;
  options.prepare_weights_in_batches = true;
  options.serialize_external_tensors = true;
  options.ordered_by_size = true;

  // Padded backing array so OOB indices -1 (`backing[0]`) and `tensors_size`
  // (`backing[7]`) refer to valid memory and prove bounds checks do not read
  // past `[0, tensors_size)`.
  // Tensor 0: constant weight (kTfLiteMmapRo), in `params.input_tensors`.
  // Tensor 1: KV cache input (kTfLiteArenaRw) whose byte size changes with
  // `--max_num_tokens`.
  // Tensor 2: KV cache output (kTfLiteArenaRw), in `params.output_tensors`.
  // Tensor 3: persistent constant weight (kTfLitePersistentRo), in inputs.
  // Tensor 4: context-only constant weight (kTfLiteMmapRo), NOT in params.
  // Tensor 5: context-only non-constant tensor (kTfLiteArenaRw), NOT in params.
  std::vector<TfLiteTensor> backing(8, TfLiteTensor{});
  TfLiteTensor* tensors = backing.data() + 1;
  constexpr size_t kNumTensors = 6;
  tensors[0].type = kTfLiteInt4;
  tensors[0].allocation_type = kTfLiteMmapRo;
  tensors[0].bytes = 16 * 1024 * 1024;
  tensors[1].type = kTfLiteFloat16;
  tensors[1].allocation_type = kTfLiteArenaRw;
  tensors[1].bytes = 4096 * 1024;
  tensors[2].type = kTfLiteFloat16;
  tensors[2].allocation_type = kTfLiteArenaRw;
  tensors[2].bytes = 4096 * 1024;
  tensors[3].type = kTfLiteFloat16;
  tensors[3].allocation_type = kTfLitePersistentRo;
  tensors[3].bytes = 8 * 1024 * 1024;
  tensors[4].type = kTfLiteInt8;
  tensors[4].allocation_type = kTfLiteMmapRo;
  tensors[4].bytes = 4 * 1024 * 1024;
  tensors[5].type = kTfLiteFloat16;
  tensors[5].allocation_type = kTfLiteArenaRw;
  tensors[5].bytes = 2048 * 1024;

  // Guard elements outside `[0, kNumTensors)` at indices -1 and `kNumTensors`.
  backing[0].type = kTfLiteFloat32;
  backing[0].allocation_type = kTfLiteMmapRo;
  backing[0].bytes = 123456;
  backing[kNumTensors + 1].type = kTfLiteFloat32;
  backing[kNumTensors + 1].allocation_type = kTfLiteMmapRo;
  backing[kNumTensors + 1].bytes = 654321;

  TfLiteContext context = {};
  context.tensors = tensors;
  context.tensors_size = kNumTensors;

  using IntArrayPtr =
      std::unique_ptr<TfLiteIntArray, decltype(&TfLiteIntArrayFree)>;
  auto make_int_array = [](std::initializer_list<int> values) -> IntArrayPtr {
    IntArrayPtr arr(TfLiteIntArrayCreate(static_cast<int>(values.size())),
                    &TfLiteIntArrayFree);
    int idx = 0;
    for (int v : values) {
      arr->data[idx++] = v;
    }
    return arr;
  };

  IntArrayPtr nodes = make_int_array({0});
  IntArrayPtr inputs = make_int_array({0, 1, 3});
  IntArrayPtr outputs = make_int_array({2});
  TfLiteDelegateParams params = {};
  params.nodes_to_replace = nodes.get();
  params.input_tensors = inputs.get();
  params.output_tensors = outputs.get();

  const uint64_t fp_4k =
      ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
          model_token, &context, &params, prefix, options);

  // Resize non-constant KV cache tensors from 4K to 256K: weight-cache key
  // must remain identical so one weight cache serves all context lengths.
  tensors[1].bytes = 262144 * 1024;
  tensors[2].bytes = 262144 * 1024;
  const uint64_t fp_256k =
      ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
          model_token, &context, &params, prefix, options);
  EXPECT_EQ(fp_4k, fp_256k);

  // Changing a non-constant tensor's dtype must change the fingerprint.
  tensors[1].type = kTfLiteFloat32;
  const uint64_t fp_diff_kv_type =
      ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
          model_token, &context, &params, prefix, options);
  EXPECT_NE(fp_4k, fp_diff_kv_type);
  tensors[1].type = kTfLiteFloat16;

  // Changing a kTfLiteMmapRo constant weight size must change the fingerprint.
  tensors[0].bytes = 32 * 1024 * 1024;
  const uint64_t fp_diff_mmap_weight =
      ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
          model_token, &context, &params, prefix, options);
  EXPECT_NE(fp_4k, fp_diff_mmap_weight);
  tensors[0].bytes = 16 * 1024 * 1024;

  // Changing a kTfLitePersistentRo constant size must change the fingerprint.
  tensors[3].bytes = 16 * 1024 * 1024;
  const uint64_t fp_diff_persistent_weight =
      ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
          model_token, &context, &params, prefix, options);
  EXPECT_NE(fp_4k, fp_diff_persistent_weight);
  tensors[3].bytes = 8 * 1024 * 1024;

  // Independently exercise `ComputeContextFingerprint` via context-only tensors
  // (not referenced in `params.input_tensors` / `params.output_tensors`) and
  // with `delegate_params = nullptr`.
  const uint64_t fp_context_only =
      ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
          model_token, &context, /*delegate_params=*/nullptr, prefix, options);
  tensors[5].bytes = 512 * 1024 * 1024;
  EXPECT_EQ(fp_4k,
            ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
                model_token, &context, &params, prefix, options));
  EXPECT_EQ(
      fp_context_only,
      ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
          model_token, &context, /*delegate_params=*/nullptr, prefix, options));
  tensors[5].type = kTfLiteFloat32;
  EXPECT_NE(fp_4k,
            ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
                model_token, &context, &params, prefix, options));
  EXPECT_NE(
      fp_context_only,
      ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
          model_token, &context, /*delegate_params=*/nullptr, prefix, options));
  tensors[5].type = kTfLiteFloat16;
  tensors[4].bytes = 8 * 1024 * 1024;
  EXPECT_NE(fp_4k,
            ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
                model_token, &context, &params, prefix, options));
  EXPECT_NE(
      fp_context_only,
      ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
          model_token, &context, /*delegate_params=*/nullptr, prefix, options));
  tensors[4].bytes = 4 * 1024 * 1024;

  // Out-of-bounds indices (-1 and `tensors_size`) in `input_tensors` and
  // `output_tensors` must not dereference outside `[0, tensors_size)`.
  IntArrayPtr oob_inputs =
      make_int_array({0, -1, static_cast<int>(kNumTensors)});
  IntArrayPtr oob_outputs =
      make_int_array({2, -1, static_cast<int>(kNumTensors)});
  TfLiteDelegateParams oob_params = params;
  oob_params.input_tensors = oob_inputs.get();
  oob_params.output_tensors = oob_outputs.get();
  const uint64_t fp_oob_before =
      ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
          model_token, &context, &oob_params, prefix, options);
  backing[0].type = kTfLiteInt32;
  backing[0].bytes = 999999;
  backing[kNumTensors + 1].type = kTfLiteInt32;
  backing[kNumTensors + 1].bytes = 888888;
  EXPECT_EQ(fp_oob_before,
            ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
                model_token, &context, &oob_params, prefix, options));

  // Changing delegate partition topology must change the fingerprint.
  IntArrayPtr alt_nodes = make_int_array({0, 1});
  params.nodes_to_replace = alt_nodes.get();
  const uint64_t fp_diff_topology =
      ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
          model_token, &context, &params, prefix, options);
  EXPECT_NE(fp_4k, fp_diff_topology);

  // Null context or null TfLiteIntArray sub-fields must not crash.
  TfLiteDelegateParams empty_params = {};
  EXPECT_NE(
      ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
          model_token, /*context=*/nullptr, &empty_params, prefix, options),
      0);
  TfLiteContext null_tensors_context = {};
  null_tensors_context.tensors_size = 4;
  EXPECT_NE(ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
                model_token, &null_tensors_context, &params, prefix, options),
            0);
}

TEST(SerializationWeightCacheUniqueModelIdentifierTest,
     ExternalWeightsConsistentAcrossAllocationTypes) {
  const std::string model_token = "test_external_weights_model";
  const std::string prefix = "gpuv3_metal_data_";
  ml_drift::ModelIdentifierOptions options;
  options.precision = kFp16;
  options.prepare_weights_in_batches = true;
  options.serialize_external_tensors = true;
  options.ordered_by_size = true;

  // Tensor 0: extra constant weight (predicate returns true).
  // Tensor 1: CPU-synced user KV-cache buffer (kTfLiteCustom, not constant).
  // Tensor 2: non-constant tensor (predicate returns false).
  // Tensor 3: non-constant tensor (predicate returns false).
  std::vector<TfLiteTensor> tensors(4, TfLiteTensor{});
  tensors[0].type = kTfLiteInt4;
  tensors[0].allocation_type = kTfLiteArenaRw;
  tensors[0].bytes = 64 * 1024 * 1024;
  tensors[1].type = kTfLiteFloat16;
  tensors[1].allocation_type = kTfLiteCustom;
  tensors[1].bytes = 4096 * 1024;
  tensors[2].type = kTfLiteFloat16;
  tensors[2].allocation_type = kTfLiteArenaRw;
  tensors[2].bytes = 1024;
  tensors[3].type = kTfLiteFloat16;
  tensors[3].allocation_type = kTfLiteArenaRw;
  tensors[3].bytes = 2048;

  const absl::flat_hash_map<size_t, size_t> external_buffer_ids = {
      {0, 42},
      {2, 0},
      {3, kTfLiteNoBufferIdentifier},
  };
  auto get_constant_buffer_id =
      [&](size_t tensor_idx) -> std::optional<ml_drift::ConstantBufferId> {
    auto it = external_buffer_ids.find(tensor_idx);
    if (it != external_buffer_ids.end() && it->second != 0 &&
        it->second != kTfLiteNoBufferIdentifier) {
      return ml_drift::ConstantBufferId{
          .source = ml_drift::ConstantBufferId::Source::kExternalBuffer,
          .id = it->second,
      };
    }
    return std::nullopt;
  };

  TfLiteContext context = {};
  context.tensors = tensors.data();
  context.tensors_size = tensors.size();

  using IntArrayPtr =
      std::unique_ptr<TfLiteIntArray, decltype(&TfLiteIntArrayFree)>;
  auto make_int_array = [](std::initializer_list<int> values) -> IntArrayPtr {
    IntArrayPtr arr(TfLiteIntArrayCreate(static_cast<int>(values.size())),
                    &TfLiteIntArrayFree);
    int idx = 0;
    for (int v : values) {
      arr->data[idx++] = v;
    }
    return arr;
  };

  IntArrayPtr nodes = make_int_array({0});
  IntArrayPtr inputs = make_int_array({0, 1, 2, 3});
  IntArrayPtr outputs = make_int_array({});
  TfLiteDelegateParams params = {};
  params.nodes_to_replace = nodes.get();
  params.input_tensors = inputs.get();
  params.output_tensors = outputs.get();

  // GPU-only run (kTfLiteArenaRw), CPU+GPU pre-binding (kTfLiteMmapRo), and
  // post-binding (kTfLiteCustom) must all produce the exact same fingerprint.
  const uint64_t fp_gpu_only =
      ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
          model_token, &context, &params, prefix, options,
          get_constant_buffer_id);

  tensors[0].allocation_type = kTfLiteMmapRo;
  const uint64_t fp_cpu_restored =
      ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
          model_token, &context, &params, prefix, options,
          get_constant_buffer_id);
  EXPECT_EQ(fp_gpu_only, fp_cpu_restored);

  tensors[0].allocation_type = kTfLiteCustom;
  const uint64_t fp_post_bind =
      ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
          model_token, &context, &params, prefix, options,
          get_constant_buffer_id);
  EXPECT_EQ(fp_gpu_only, fp_post_bind);

  // Resizing non-external kTfLiteCustom KV cache or sentinel entries must not
  // change the fingerprint.
  tensors[1].bytes = 262144 * 1024;
  tensors[2].bytes = 4096;
  tensors[3].bytes = 8192;
  EXPECT_EQ(fp_gpu_only,
            ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
                model_token, &context, &params, prefix, options,
                get_constant_buffer_id));

  // Changing the external weight's size must change the fingerprint even when
  // its allocation_type is kTfLiteArenaRw or kTfLiteCustom.
  tensors[0].bytes = 128 * 1024 * 1024;
  EXPECT_NE(fp_gpu_only,
            ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
                model_token, &context, &params, prefix, options,
                get_constant_buffer_id));
}

TEST(SerializationWeightCacheUniqueModelIdentifierTest,
     DistinctConstantBufferIdsProduceDistinctIdentifiers) {
  const std::string model_token = "peer_stage_model";
  const std::string prefix = "gpuv3_opencl_data_";
  ml_drift::ModelIdentifierOptions options;
  options.precision = kFp16;
  options.serialize_external_tensors = true;

  std::vector<TfLiteTensor> tensors(3, TfLiteTensor{});
  tensors[0].type = kTfLiteFloat32;
  tensors[0].allocation_type = kTfLiteArenaRw;
  tensors[0].bytes = 4096;
  tensors[1].type = kTfLiteInt8;
  tensors[1].allocation_type = kTfLiteMmapRo;
  tensors[1].bytes = 16 * 1024 * 1024;
  tensors[2].type = kTfLiteFloat32;
  tensors[2].allocation_type = kTfLiteArenaRw;
  tensors[2].bytes = 4096;

  TfLiteContext context = {};
  context.tensors = tensors.data();
  context.tensors_size = tensors.size();

  using IntArrayPtr =
      std::unique_ptr<TfLiteIntArray, decltype(&TfLiteIntArrayFree)>;
  auto make_int_array = [](std::initializer_list<int> values) -> IntArrayPtr {
    IntArrayPtr arr(TfLiteIntArrayCreate(static_cast<int>(values.size())),
                    &TfLiteIntArrayFree);
    int idx = 0;
    for (int v : values) arr->data[idx++] = v;
    return arr;
  };
  IntArrayPtr nodes = make_int_array({0});
  IntArrayPtr inputs = make_int_array({0, 1});
  IntArrayPtr outputs = make_int_array({2});
  TfLiteDelegateParams params = {};
  params.nodes_to_replace = nodes.get();
  params.input_tensors = inputs.get();
  params.output_tensors = outputs.get();

  auto make_lookup = [](ml_drift::ConstantBufferId::Source source,
                        uint64_t id) {
    return [source, id](
               size_t tensor_idx) -> std::optional<ml_drift::ConstantBufferId> {
      if (tensor_idx == 1) {
        return ml_drift::ConstantBufferId{.source = source, .id = id};
      }
      return std::nullopt;
    };
  };

  const uint64_t fp_inline_1 =
      ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
          model_token, &context, &params, prefix, options,
          make_lookup(ml_drift::ConstantBufferId::Source::kInlineBuffer, 10));
  const uint64_t fp_inline_2 =
      ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
          model_token, &context, &params, prefix, options,
          make_lookup(ml_drift::ConstantBufferId::Source::kInlineBuffer, 20));
  const uint64_t fp_external_1 =
      ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
          model_token, &context, &params, prefix, options,
          make_lookup(ml_drift::ConstantBufferId::Source::kExternalBuffer, 10));
  const uint64_t fp_external_2 =
      ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
          model_token, &context, &params, prefix, options,
          make_lookup(ml_drift::ConstantBufferId::Source::kExternalBuffer, 20));

  EXPECT_NE(fp_inline_1, fp_inline_2);
  EXPECT_NE(fp_external_1, fp_external_2);
  // Inline and external buffer ID namespaces must not collide even on the same
  // numeric ID.
  EXPECT_NE(fp_inline_1, fp_external_1);
}

TEST(SerializationWeightCacheUniqueModelIdentifierTest,
     IdenticalBufferIdsShareWeightIdAcrossNonConstantResizes) {
  const std::string model_token = "multi_prefill_model";
  const std::string prefix = "gpuv3_opencl_data_";
  ml_drift::ModelIdentifierOptions options;
  options.precision = kFp16;
  options.serialize_external_tensors = true;

  using IntArrayPtr =
      std::unique_ptr<TfLiteIntArray, decltype(&TfLiteIntArrayFree)>;
  auto make_int_array = [](std::initializer_list<int> values) -> IntArrayPtr {
    IntArrayPtr arr(TfLiteIntArrayCreate(static_cast<int>(values.size())),
                    &TfLiteIntArrayFree);
    int idx = 0;
    for (int v : values) arr->data[idx++] = v;
    return arr;
  };

  IntArrayPtr act_dims_64 = make_int_array({1, 64, 2048});
  IntArrayPtr act_dims_128 = make_int_array({1, 128, 2048});
  IntArrayPtr weight_dims = make_int_array({2048, 2048});

  std::vector<TfLiteTensor> tensors(3, TfLiteTensor{});
  tensors[0].type = kTfLiteFloat16;
  tensors[0].allocation_type = kTfLiteArenaRw;
  tensors[0].bytes = 64 * 2048 * 2;
  tensors[0].dims = act_dims_64.get();
  tensors[1].type = kTfLiteInt4;
  tensors[1].allocation_type = kTfLiteMmapRo;
  tensors[1].bytes = 2048 * 2048 / 2;
  tensors[1].dims = weight_dims.get();
  tensors[2].type = kTfLiteFloat16;
  tensors[2].allocation_type = kTfLiteArenaRw;
  tensors[2].bytes = 64 * 2048 * 2;
  tensors[2].dims = act_dims_64.get();

  TfLiteContext context = {};
  context.tensors = tensors.data();
  context.tensors_size = tensors.size();

  IntArrayPtr nodes = make_int_array({0});
  IntArrayPtr inputs = make_int_array({0, 1});
  IntArrayPtr outputs = make_int_array({2});
  TfLiteDelegateParams params = {};
  params.nodes_to_replace = nodes.get();
  params.input_tensors = inputs.get();
  params.output_tensors = outputs.get();

  auto shared_buffer_lookup =
      [](size_t tensor_idx) -> std::optional<ml_drift::ConstantBufferId> {
    if (tensor_idx == 1) {
      return ml_drift::ConstantBufferId{
          .source = ml_drift::ConstantBufferId::Source::kInlineBuffer,
          .id = 7,
      };
    }
    return std::nullopt;
  };

  const uint64_t weight_fp_64 =
      ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
          model_token, &context, &params, prefix, options,
          shared_buffer_lookup);

  // Switch activation shapes/sizes from prefill_64 to prefill_128 while keeping
  // the exact same shared weight buffer ID.
  tensors[0].bytes = 128 * 2048 * 2;
  tensors[0].dims = act_dims_128.get();
  tensors[2].bytes = 128 * 2048 * 2;
  tensors[2].dims = act_dims_128.get();

  const uint64_t weight_fp_128 =
      ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
          model_token, &context, &params, prefix, options,
          shared_buffer_lookup);

  EXPECT_EQ(weight_fp_64, weight_fp_128);
}

TEST(SerializationWeightCacheUniqueModelIdentifierTest,
     ConstantsBeyondFirstHundredTensorsAffectFingerprint) {
  const std::string model_token = "large_subgraph_model";
  const std::string prefix = "gpuv3_opencl_data_";
  ml_drift::ModelIdentifierOptions options;
  options.precision = kFp16;
  options.serialize_external_tensors = true;

  constexpr size_t kNumTensors = 150;
  constexpr size_t kLateWeightIdx = 125;
  std::vector<TfLiteTensor> tensors(kNumTensors, TfLiteTensor{});
  for (size_t i = 0; i < kNumTensors; ++i) {
    tensors[i].type = kTfLiteFloat16;
    tensors[i].allocation_type = kTfLiteArenaRw;
    tensors[i].bytes = 1024;
  }
  tensors[kLateWeightIdx].type = kTfLiteInt8;
  tensors[kLateWeightIdx].allocation_type = kTfLiteMmapRo;
  tensors[kLateWeightIdx].bytes = 4 * 1024 * 1024;

  TfLiteContext context = {};
  context.tensors = tensors.data();
  context.tensors_size = tensors.size();

  auto make_lookup = [](uint64_t id) {
    return [id](
               size_t tensor_idx) -> std::optional<ml_drift::ConstantBufferId> {
      if (tensor_idx == kLateWeightIdx) {
        return ml_drift::ConstantBufferId{
            .source = ml_drift::ConstantBufferId::Source::kInlineBuffer,
            .id = id,
        };
      }
      return std::nullopt;
    };
  };

  EXPECT_NE(
      ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
          model_token, &context, /*delegate_params=*/nullptr, prefix, options,
          make_lookup(101)),
      ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
          model_token, &context, /*delegate_params=*/nullptr, prefix, options,
          make_lookup(202)));
}

TEST(SerializationWeightCacheTest, StartBuildClosesFdWhenAlreadyBuilding) {
  const std::string tmp_dir = std::getenv("TEST_TMPDIR");
  const std::string file_path = tmp_dir + "/fd_close_test.bin";
  std::remove(file_path.c_str());

  int fd1 = open(file_path.c_str(), O_CREAT | O_RDWR, 0644);
  ASSERT_GE(fd1, 0);

  ml_drift::SerializationWeightCache cache;
  uint64_t identifier = 12345;

  ASSERT_OK(cache.StartBuild(fd1, identifier));

  int fd2 = open(file_path.c_str(), O_RDONLY);
  ASSERT_GE(fd2, 0);

  EXPECT_THAT(cache.StartBuild(fd2, identifier),
              StatusIs(::util::error::INVALID_ARGUMENT));

  EXPECT_EQ(fcntl(fd2, F_GETFD), -1);  // NOLINT: b/332641196
  EXPECT_EQ(errno, EBADF);

  EXPECT_OK(cache.StopBuild());
  std::remove(file_path.c_str());
}

TEST(SerializationWeightCacheTest,
     StalePreviousVersionCacheIsReplacedNotAppended) {
  const std::string tmp_dir = std::getenv("TEST_TMPDIR");
  const std::string model_token = "v3_upgrade_test";
  const std::string file_path =
      tmp_dir + "/" + model_token + "_mldrift_weight_cache.bin";
  std::remove(file_path.c_str());

  constexpr uint64_t kOldIdentifier = 11111;
  constexpr uint64_t kNewIdentifier = 22222;

  auto make_desc = [](int channels, uint8_t fill_byte) {
    ml_drift::TensorDescriptor desc(ml_drift::DataType::kUint8,
                                    ml_drift::TensorStorageType::kBuffer,
                                    ml_drift::Layout::kHWC);
    desc.SetBHWCShape(ml_drift::BHWC(1, 1, 1, channels));
    std::vector<uint8_t> data(channels, fill_byte);
    desc.SetData(std::move(data));
    return desc;
  };
  auto get_file_size = [](const std::string& path) -> off_t {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) return -1;
    off_t size = lseek(fd, 0, SEEK_END);
    close(fd);
    return size;
  };
  auto downgrade_header_to_prev_version = [](const std::string& path) {
    int fd = open(path.c_str(), O_RDWR);
    ASSERT_GE(fd, 0);
    ml_drift::MLDriftCacheHeader header{};
    ASSERT_EQ(pread(fd, &header, sizeof(header), 0),
              static_cast<ssize_t>(sizeof(header)));
    header.version = ml_drift::MLDriftCacheHeader::kVersion - 1;
    ASSERT_EQ(pwrite(fd, &header, sizeof(header), 0),
              static_cast<ssize_t>(sizeof(header)));
    close(fd);
  };

  // Seed a large (256 KiB) cache file and downgrade its header to kVersion - 1
  // (simulating an existing v3 cache on disk with matching build_identifier).
  const ml_drift::TensorDescriptor large_old_desc =
      make_desc(256 * 1024, /*fill_byte=*/0xAB);
  {
    ml_drift::SerializationWeightCache seed_cache;
    ASSERT_OK(seed_cache.StartBuild(tmp_dir, model_token, kOldIdentifier));
    ASSERT_OK(seed_cache.Insert(/*global_tensor_id=*/1,
                                /*is_quantization_param_tensor=*/false,
                                large_old_desc));
    ASSERT_OK(seed_cache.StopBuild());
  }
  downgrade_header_to_prev_version(file_path);
  const off_t stale_size = get_file_size(file_path);
  ASSERT_GT(stale_size, 256 * 1024);

  // Path-based upgrade: Load rejects the stale header version without clearing
  // `is_first_build_`, so StartBuild truncates and replaces the file instead of
  // appending a second full copy.
  const ml_drift::TensorDescriptor small_new_desc =
      make_desc(64, /*fill_byte=*/0xCD);
  {
    ml_drift::SerializationWeightCache cache;
    EXPECT_THAT(
        cache.Load(tmp_dir, model_token, kNewIdentifier),
        StatusIs(::util::error::INTERNAL, HasSubstr("Incompatible header")));
    ASSERT_OK(cache.StartBuild(tmp_dir, model_token, kNewIdentifier));
    ASSERT_OK(cache.Insert(/*global_tensor_id=*/1,
                           /*is_quantization_param_tensor=*/false,
                           small_new_desc));
    ASSERT_OK(cache.StopBuild());
  }
  const off_t replaced_size = get_file_size(file_path);
  EXPECT_GT(replaced_size, 0);
  EXPECT_LT(replaced_size, stale_size / 4);

  {
    ml_drift::SerializationWeightCache verify_cache;
    EXPECT_THAT(verify_cache.Load(tmp_dir, model_token, kOldIdentifier),
                StatusIs(::util::error::NOT_FOUND));
    ASSERT_OK(verify_cache.Load(tmp_dir, model_token, kNewIdentifier));
    ml_drift::TensorDescriptor loaded_desc;
    ASSERT_OK(verify_cache.LookUp(/*global_tensor_id=*/1,
                                  /*is_quantization_param_tensor=*/false,
                                  loaded_desc));
    EXPECT_EQ(loaded_desc.GetData(), small_new_desc.GetData());
  }

  // FD-based upgrade: rebuilds in place over a stale v3 cache even when the
  // caller's FD starts at a non-zero offset and the replacement payload is
  // smaller, rewinding and truncating rather than appending or leaving trailing
  // stale bytes.
  const std::string fd_file_path = tmp_dir + "/v3_upgrade_fd_test.bin";
  std::remove(fd_file_path.c_str());
  {
    int seed_fd = open(fd_file_path.c_str(), O_CREAT | O_RDWR | O_TRUNC, 0644);
    ASSERT_GE(seed_fd, 0);
    ml_drift::SerializationWeightCache seed_cache;
    ASSERT_OK(seed_cache.StartBuild(seed_fd, kOldIdentifier));
    ASSERT_OK(seed_cache.Insert(/*global_tensor_id=*/1,
                                /*is_quantization_param_tensor=*/false,
                                large_old_desc));
    ASSERT_OK(seed_cache.StopBuild());
  }
  downgrade_header_to_prev_version(fd_file_path);
  const off_t stale_fd_size = get_file_size(fd_file_path);
  ASSERT_GT(stale_fd_size, 256 * 1024);

  {
    int base_fd = open(fd_file_path.c_str(), O_RDWR);
    ASSERT_GE(base_fd, 0);
    // Advance the shared open file description offset past the header to prove
    // StartBuild rewinds and truncates before writing the initial header.
    ASSERT_EQ(lseek(base_fd, 128, SEEK_SET), 128);
    ml_drift::SerializationWeightCache cache;
    int load_fd = dup(base_fd);
    ASSERT_GE(load_fd, 0);
    EXPECT_THAT(
        cache.Load(load_fd, kNewIdentifier),
        StatusIs(::util::error::INTERNAL, HasSubstr("Incompatible header")));
    int build_fd = dup(base_fd);
    ASSERT_GE(build_fd, 0);
    ASSERT_OK(cache.StartBuild(build_fd, kNewIdentifier));
    ASSERT_OK(cache.Insert(/*global_tensor_id=*/1,
                           /*is_quantization_param_tensor=*/false,
                           small_new_desc));
    ASSERT_OK(cache.StopBuild());
    close(base_fd);
  }
  const off_t rebuilt_fd_size = get_file_size(fd_file_path);
  EXPECT_GT(rebuilt_fd_size, 0);
  EXPECT_LT(rebuilt_fd_size, stale_fd_size / 4);

  {
    int verify_fd = open(fd_file_path.c_str(), O_RDONLY);
    ASSERT_GE(verify_fd, 0);
    int verify_old_fd = dup(verify_fd);
    ASSERT_GE(verify_old_fd, 0);
    ml_drift::SerializationWeightCache verify_cache;
    EXPECT_THAT(verify_cache.Load(verify_old_fd, kOldIdentifier),
                StatusIs(::util::error::NOT_FOUND));
    ASSERT_OK(verify_cache.Load(verify_fd, kNewIdentifier));
    ml_drift::TensorDescriptor loaded_desc;
    ASSERT_OK(verify_cache.LookUp(/*global_tensor_id=*/1,
                                  /*is_quantization_param_tensor=*/false,
                                  loaded_desc));
    EXPECT_EQ(loaded_desc.GetData(), small_new_desc.GetData());
  }

  std::remove(file_path.c_str());
  std::remove(fd_file_path.c_str());
}

TEST(SerializationWeightCacheSecurityTest,
     LoadFailsIfFlatbufferHasMissingShape) {
  const std::string tmp_dir = std::getenv("TEST_TMPDIR");
  const std::string file_path =
      tmp_dir + "/corrupted_flatbuffer_test_mldrift_weight_cache.bin";
  std::remove(file_path.c_str());

  flatbuffers::FlatBufferBuilder builder;

  // Build a TensorDescriptor missing the optional 'shape' field.
  // 1. GPUObjectDescriptor
  ml_drift::data::GPUObjectDescriptorBuilder obj_builder(builder);
  auto obj_offset = obj_builder.Finish();

  // 2. TensorDescriptor (omitting shape)
  ml_drift::data::TensorDescriptorBuilder tensor_builder(builder);
  tensor_builder.add_base_obj(obj_offset);
  tensor_builder.add_data_type(ml_drift::data::DataType::FLOAT32);
  auto tensor_desc_offset = tensor_builder.Finish();

  // 3. Buffer
  ml_drift::cache::schema::BufferBuilder buffer_builder(builder);
  buffer_builder.add_tensor_descriptor(tensor_desc_offset);
  buffer_builder.add_global_tensor_id(42);
  buffer_builder.add_is_quantization_param_tensor(false);
  buffer_builder.add_offset(100);
  buffer_builder.add_size(10);
  auto buffer_offset = buffer_builder.Finish();

  // 4. Subgraph
  std::vector<flatbuffers::Offset<ml_drift::cache::schema::Buffer>> buffers = {
      buffer_offset};
  auto buffers_vec = builder.CreateVector(buffers);

  ml_drift::cache::schema::SubgraphBufferListBuilder subgraph_builder(builder);
  uint64_t unique_model_identifier = 12345;
  subgraph_builder.add_unique_model_identifier(unique_model_identifier);
  subgraph_builder.add_buffers(buffers_vec);
  subgraph_builder.add_base_offset(100);
  auto subgraph_offset = subgraph_builder.Finish();

  // 5. ModelCache
  std::vector<flatbuffers::Offset<ml_drift::cache::schema::SubgraphBufferList>>
      subgraphs = {subgraph_offset};
  auto subgraphs_vec = builder.CreateVector(subgraphs);

  ml_drift::cache::schema::ModelCacheBuilder model_cache_builder(builder);
  model_cache_builder.add_subgraphs(subgraphs_vec);
  auto model_cache_offset = model_cache_builder.Finish();

  ml_drift::cache::schema::FinishModelCacheBuffer(builder, model_cache_offset);

  // Write to file
  int fd = open(file_path.c_str(), O_CREAT | O_RDWR, 0644);
  ASSERT_GE(fd, 0);

  // Header
  ml_drift::MLDriftCacheHeader header{ml_drift::MLDriftCacheHeader::kVersion};
  absl::Span<const uint8_t> build_identifier = ml_drift::GetBuildIdentifier();
  std::memcpy(header.mldrift_build_identifier, build_identifier.data(),
              build_identifier.size());
  header.buffer_list_offset = sizeof(header);
  header.buffer_list_size = builder.GetSize();

  // Write header and flatbuffer
  ASSERT_TRUE(write(fd, &header, sizeof(header)) == sizeof(header));
  ASSERT_TRUE(write(fd, builder.GetBufferPointer(), builder.GetSize()) ==
              static_cast<ssize_t>(builder.GetSize()));
  close(fd);

  // Try to load
  ml_drift::SerializationWeightCache cache;
  EXPECT_THAT(
      cache.Load(tmp_dir, "corrupted_flatbuffer_test", unique_model_identifier),
      StatusIs(::util::error::INVALID_ARGUMENT,
               HasSubstr("Tensor shape is null.")));

  std::remove(file_path.c_str());
}

TEST(SerializationWeightCacheSecurityTest, RejectsPathTraversal) {
  const std::string tmp_dir = std::getenv("TEST_TMPDIR");
  ml_drift::SerializationWeightCache cache;
  EXPECT_THAT(
      cache.StartBuild(tmp_dir, "../malicious_model_token", 1234),
      StatusIs(
          ::util::error::INVALID_ARGUMENT,
          HasSubstr(
              "Invalid model_token: contains path traversal characters.")));

  EXPECT_THAT(
      cache.Load(tmp_dir, "/absolute/malicious_model_token", 1234),
      StatusIs(
          ::util::error::INVALID_ARGUMENT,
          HasSubstr(
              "Invalid model_token: contains path traversal characters.")));

  EXPECT_THAT(
      cache.Load(tmp_dir, "foo\\bar", 1234),
      StatusIs(
          ::util::error::INVALID_ARGUMENT,
          HasSubstr(
              "Invalid model_token: contains path traversal characters.")));
}

INSTANTIATE_TEST_SUITE_P(WithParam, SerializationWeightCacheTest,
                         testing::Bool());

}  // namespace
}  // namespace mldrift
