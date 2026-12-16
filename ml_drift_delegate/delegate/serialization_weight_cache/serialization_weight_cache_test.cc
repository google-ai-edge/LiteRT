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
#include "ml_drift_delegate/delegate/serialization_weight_cache/page_cache_warmer.h"
#include "ml_drift_delegate/delegate/serialization_weight_cache/serialization_schema_generated.h"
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
  static const CacheBuilder& GetBuilder(const SerializationWeightCache& cache) {
    return cache.builder_;
  }
  static PageCacheWarmer& GetPageCacheWarmer(SerializationWeightCache& cache) {
    return cache.page_cache_warmer_;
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
      cache.InsertWithWriter(
          global_tensor_id, GetQuantizationParamTensor(), tensor_desc,
          tensor_desc.GetData().size(),
          [](absl::Span<uint8_t>) { return absl::OkStatus(); }),
      StatusIs(
          ::util::error::RESOURCE_EXHAUSTED,
          HasSubstr("Failed to allocate memory for cache staging buffer.")));
  EXPECT_OK(cache.StopBuild());
}

TEST_P(SerializationWeightCacheTest,
       InsertFromSpanLookUpSucceedsWithoutStagingAllocation) {
  const uint64_t unique_model_identifier = 1234;
  ASSERT_OK(cache.StartBuild(tmp_dir, "insert_from_span_model",
                             unique_model_identifier));
  for (const auto& [id, tensor_desc] : tensor_descs) {
    ml_drift::TensorDescriptor desc_without_data;
    tensor_desc.CopyWithoutData(&desc_without_data);
    ASSERT_OK(cache.InsertFromSpan(id, GetQuantizationParamTensor(),
                                   desc_without_data, tensor_desc.GetData()));
  }
  EXPECT_EQ(
      ml_drift::SerializationWeightCacheTestPeer::GetBuilder(cache).capacity(),
      0u);
  ASSERT_OK(cache.StopBuild());

  ASSERT_OK(
      cache.Load(tmp_dir, "insert_from_span_model", unique_model_identifier));
  for (const auto& [id, expected_desc] : tensor_descs) {
    ml_drift::TensorDescriptor loaded_desc;
    ASSERT_OK(cache.LookUp(id, GetQuantizationParamTensor(), loaded_desc));
    EXPECT_THAT(loaded_desc, TensorDescEq(expected_desc));
  }
}

TEST_P(SerializationWeightCacheTest,
       InsertWithDefaultAccessTypeRoundTripsAsRead) {
  const uint64_t unique_model_identifier = 4321;
  const std::string model_token = "insert_default_access_type_model";
  ASSERT_OK(cache.StartBuild(tmp_dir, model_token, unique_model_identifier));

  // Leave GPUObjectDescriptor::access_type_ unset on every descriptor to verify
  // that all insertion paths initialize it to AccessType::kRead before encoding
  // (MSan).
  ml_drift::TensorDescriptor insert_desc(
      DataType::kInt32, TensorStorageType::kBuffer, Layout::kLinear);
  insert_desc.SetData({1, 2, 3, 4});
  ASSERT_OK(cache.Insert(/*global_tensor_id=*/1, GetQuantizationParamTensor(),
                         insert_desc));

  ml_drift::TensorDescriptor span_desc(
      DataType::kFloat32, TensorStorageType::kBuffer, Layout::kLinear);
  const std::vector<uint8_t> span_data = {5, 6, 7, 8};
  ASSERT_OK(cache.InsertFromSpan(/*global_tensor_id=*/2,
                                 GetQuantizationParamTensor(), span_desc,
                                 span_data));

  ml_drift::TensorDescriptor writer_desc(
      DataType::kInt8, TensorStorageType::kBuffer, Layout::kLinear);
  const std::vector<uint8_t> writer_data = {9, 10, 11, 12};
  ASSERT_OK(cache.InsertWithWriter(
      /*global_tensor_id=*/3, GetQuantizationParamTensor(), writer_desc,
      writer_data.size(), [&](absl::Span<uint8_t> dst) -> absl::Status {
        std::copy(writer_data.begin(), writer_data.end(), dst.begin());
        return absl::OkStatus();
      }));

  ASSERT_OK(cache.StopBuild());
  ASSERT_OK(cache.Load(tmp_dir, model_token, unique_model_identifier));

  ml_drift::TensorDescriptor loaded_insert;
  ASSERT_OK(cache.LookUp(/*global_tensor_id=*/1, GetQuantizationParamTensor(),
                         loaded_insert));
  EXPECT_THAT(loaded_insert, TensorDescEq(insert_desc));
  EXPECT_EQ(loaded_insert.GetAccess(), ml_drift::AccessType::kRead);

  ml_drift::TensorDescriptor loaded_span;
  ASSERT_OK(cache.LookUp(/*global_tensor_id=*/2, GetQuantizationParamTensor(),
                         loaded_span));
  span_desc.SetData(std::vector<uint8_t>(span_data));
  EXPECT_THAT(loaded_span, TensorDescEq(span_desc));
  EXPECT_EQ(loaded_span.GetAccess(), ml_drift::AccessType::kRead);

  ml_drift::TensorDescriptor loaded_writer;
  ASSERT_OK(cache.LookUp(/*global_tensor_id=*/3, GetQuantizationParamTensor(),
                         loaded_writer));
  writer_desc.SetData(std::vector<uint8_t>(writer_data));
  EXPECT_THAT(loaded_writer, TensorDescEq(writer_desc));
  EXPECT_EQ(loaded_writer.GetAccess(), ml_drift::AccessType::kRead);
}

TEST_P(SerializationWeightCacheTest, StartReadAheadReadsLoadedBuffers) {
  const uint64_t unique_model_identifier = 1234;
  ASSERT_OK(cache.StartBuild(tmp_dir, "start_read_ahead_reads_loaded_buffers",
                             unique_model_identifier));
  InsertTensors(GetQuantizationParamTensor());
  uint64_t total_size = 0;
  for (const auto& [id, tensor_desc] : tensor_descs) {
    total_size += tensor_desc.GetData().size();
  }
  ASSERT_GT(total_size, 0u);
  ASSERT_OK(cache.StopBuild());
  ASSERT_OK(cache.Load(tmp_dir, "start_read_ahead_reads_loaded_buffers",
                       unique_model_identifier));
  ml_drift::PageCacheWarmer& warmer =
      ml_drift::SerializationWeightCacheTestPeer::GetPageCacheWarmer(cache);

  cache.StartReadAhead();
  warmer.Wait();

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
  EXPECT_EQ(warmer.bytes_read(), total_size);
#else
  EXPECT_EQ(warmer.bytes_read(), 0);
#endif
  // The cache is unaffected by the read.
  for (const auto& [id, expected_desc] : tensor_descs) {
    ml_drift::TensorDescriptor loaded_desc;
    ASSERT_OK(cache.LookUp(id, GetQuantizationParamTensor(), loaded_desc));
    EXPECT_THAT(loaded_desc, TensorDescEq(expected_desc));
  }
}

TEST_P(SerializationWeightCacheTest, StartReadAheadDoesNothingWhileBuilding) {
  const uint64_t unique_model_identifier = 1234;
  ASSERT_OK(cache.StartBuild(tmp_dir, "start_read_ahead_while_building",
                             unique_model_identifier));
  InsertTensors(GetQuantizationParamTensor());
  ml_drift::PageCacheWarmer& warmer =
      ml_drift::SerializationWeightCacheTestPeer::GetPageCacheWarmer(cache);

  cache.StartReadAhead();
  warmer.Wait();

  EXPECT_EQ(warmer.bytes_read(), 0);
  EXPECT_OK(cache.StopBuild());
}

TEST_P(SerializationWeightCacheTest,
       StartReadAheadDoesNothingAfterStopBuildWithoutLoad) {
  const uint64_t unique_model_identifier = 1234;
  ASSERT_OK(cache.StartBuild(tmp_dir, "start_read_ahead_without_load",
                             unique_model_identifier));
  InsertTensors(GetQuantizationParamTensor());
  ASSERT_OK(cache.StopBuild());
  ml_drift::PageCacheWarmer& warmer =
      ml_drift::SerializationWeightCacheTestPeer::GetPageCacheWarmer(cache);

  cache.StartReadAhead();
  warmer.Wait();

  EXPECT_EQ(warmer.bytes_read(), 0);
}

TEST_P(SerializationWeightCacheTest,
       StartReadAheadAccumulatesMultipleSubgraphs) {
  const std::string model_token = "start_read_ahead_multi_subgraph";
  const uint64_t subgraph_1_id = 111;
  const uint64_t subgraph_2_id = 222;
  uint64_t total_size = 0;
  for (const auto& [id, tensor_desc] : tensor_descs) {
    total_size += tensor_desc.GetData().size();
  }
  ASSERT_GT(total_size, 0u);

  ASSERT_OK(cache.StartBuild(tmp_dir, model_token, subgraph_1_id));
  InsertTensors(GetQuantizationParamTensor());
  ASSERT_OK(cache.StopBuild());
  ASSERT_OK(cache.Load(tmp_dir, model_token, subgraph_1_id));
  cache.StartReadAhead();

  ASSERT_OK(cache.StartBuild(tmp_dir, model_token, subgraph_2_id));
  constexpr uint32_t kSubgraph2TensorId = 1000;
  ASSERT_OK(cache.Insert(kSubgraph2TensorId, GetQuantizationParamTensor(),
                         tensor_descs.at(19)));
  const uint64_t subgraph_2_size = tensor_descs.at(19).GetData().size();
  ASSERT_GT(subgraph_2_size, 0u);
  ASSERT_OK(cache.StopBuild());
  ASSERT_OK(cache.Load(tmp_dir, model_token, subgraph_2_id));
  cache.StartReadAhead();

  ml_drift::PageCacheWarmer& warmer =
      ml_drift::SerializationWeightCacheTestPeer::GetPageCacheWarmer(cache);
  warmer.Wait();

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
  EXPECT_EQ(warmer.bytes_read(), total_size + subgraph_2_size);
#else
  EXPECT_EQ(warmer.bytes_read(), 0);
#endif
}

TEST_P(SerializationWeightCacheTest, StartReadAheadCoalescesOverlappingRanges) {
  const std::string model_token = "start_read_ahead_coalesces_overlapping";
  const uint64_t unique_model_identifier = 1234;
  ASSERT_OK(cache.StartBuild(tmp_dir, model_token, unique_model_identifier));
  ml_drift::TensorDescriptor tensor_desc(DataType::kFloat32,
                                         TensorStorageType::kBuffer,
                                         Layout::kLinear);
  tensor_desc.SetAccess(ml_drift::AccessType::kRead);
  tensor_desc.SetData(std::vector<uint8_t>(256, 0xAB));
  ASSERT_OK(cache.Insert(1, GetQuantizationParamTensor(), tensor_desc));
  ASSERT_OK(cache.Insert(2, GetQuantizationParamTensor(), tensor_desc));
  ASSERT_OK(cache.Insert(3, GetQuantizationParamTensor(), tensor_desc));
  ASSERT_OK(cache.StopBuild());
  ASSERT_OK(cache.Load(tmp_dir, model_token, unique_model_identifier));

  // Duplicate [0, 100) and partially overlapping [50, 150) should coalesce to
  // a single [0, 150) read instead of 300 bytes.
  ml_drift::SerializationWeightCacheTestPeer::InjectMaliciousCacheEntry(
      cache, 1, GetQuantizationParamTensor(), /*offset=*/0, /*size=*/100);
  ml_drift::SerializationWeightCacheTestPeer::InjectMaliciousCacheEntry(
      cache, 2, GetQuantizationParamTensor(), /*offset=*/0, /*size=*/100);
  ml_drift::SerializationWeightCacheTestPeer::InjectMaliciousCacheEntry(
      cache, 3, GetQuantizationParamTensor(), /*offset=*/50, /*size=*/100);

  ml_drift::PageCacheWarmer& warmer =
      ml_drift::SerializationWeightCacheTestPeer::GetPageCacheWarmer(cache);
  cache.StartReadAhead();
  warmer.Wait();

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
  EXPECT_EQ(warmer.bytes_read(), 150);
#else
  EXPECT_EQ(warmer.bytes_read(), 0);
#endif
}

TEST_P(SerializationWeightCacheTest, StartReadAheadSkipsOverflowingOffset) {
  const std::string model_token = "start_read_ahead_skips_overflowing_offset";
  const uint64_t unique_model_identifier = 1234;
  ASSERT_OK(cache.StartBuild(tmp_dir, model_token, unique_model_identifier));
  ml_drift::TensorDescriptor tensor_desc(DataType::kFloat32,
                                         TensorStorageType::kBuffer,
                                         Layout::kLinear);
  tensor_desc.SetAccess(ml_drift::AccessType::kRead);
  tensor_desc.SetData(std::vector<uint8_t>(64, 0xAB));
  ASSERT_OK(cache.Insert(1, GetQuantizationParamTensor(), tensor_desc));
  ASSERT_OK(cache.StopBuild());
  ASSERT_OK(cache.Load(tmp_dir, model_token, unique_model_identifier));

  ml_drift::SerializationWeightCacheTestPeer::InjectMaliciousCacheEntry(
      cache, 1, GetQuantizationParamTensor(),
      /*offset=*/std::numeric_limits<size_t>::max(), /*size=*/64);

  ml_drift::PageCacheWarmer& warmer =
      ml_drift::SerializationWeightCacheTestPeer::GetPageCacheWarmer(cache);
  cache.StartReadAhead();
  warmer.Wait();

  EXPECT_EQ(warmer.bytes_read(), 0);
}

TEST_P(SerializationWeightCacheTest, StopReadAheadWithoutStartDoesNothing) {
  cache.StopReadAhead();

  EXPECT_EQ(ml_drift::SerializationWeightCacheTestPeer::GetPageCacheWarmer(
                cache)
                .bytes_read(),
            0);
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
     ExternalWeightsConsistentAcrossAllocationTypes) {
  const std::string model_token = "test_external_weights_model";
  const std::string prefix = "gpuv3_metal_data_";
  ml_drift::ModelIdentifierOptions options;
  options.precision = kFp16;
  options.prepare_weights_in_batches = true;
  options.serialize_external_tensors = true;
  options.ordered_by_size = true;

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
    for (int v : values) {
      arr->data[idx++] = v;
    }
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
     NonConstantTensorSizeChangesAffectFingerprint) {
  const std::string model_token = "multi_shape_model";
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
    for (int v : values) {
      arr->data[idx++] = v;
    }
    return arr;
  };

  std::vector<TfLiteTensor> tensors(3, TfLiteTensor{});
  tensors[0].type = kTfLiteFloat16;
  tensors[0].allocation_type = kTfLiteArenaRw;
  tensors[0].bytes = 64 * 2048 * 2;
  tensors[1].type = kTfLiteInt4;
  tensors[1].allocation_type = kTfLiteMmapRo;
  tensors[1].bytes = 2048 * 2048 / 2;
  tensors[2].type = kTfLiteFloat16;
  tensors[2].allocation_type = kTfLiteArenaRw;
  tensors[2].bytes = 64 * 2048 * 2;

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

  // Resizing non-constant activation tensors must change the fingerprint even
  // when constant buffer IDs are shared so backend-specific packed metadata
  // keyed on input spatial size is never reused across mismatched shapes.
  tensors[0].bytes = 128 * 2048 * 2;
  tensors[2].bytes = 128 * 2048 * 2;

  const uint64_t weight_fp_128 =
      ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
          model_token, &context, &params, prefix, options,
          shared_buffer_lookup);

  EXPECT_NE(weight_fp_64, weight_fp_128);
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

  auto make_lookup = [](ml_drift::ConstantBufferId::Source source,
                        uint64_t id) {
    return [source, id](
               size_t tensor_idx) -> std::optional<ml_drift::ConstantBufferId> {
      if (tensor_idx == kLateWeightIdx) {
        return ml_drift::ConstantBufferId{
            .source = source,
            .id = id,
        };
      }
      return std::nullopt;
    };
  };

  const uint64_t fp_inline_101 =
      ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
          model_token, &context, /*delegate_params=*/nullptr, prefix, options,
          make_lookup(ml_drift::ConstantBufferId::Source::kInlineBuffer, 101));
  const uint64_t fp_inline_202 =
      ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
          model_token, &context, /*delegate_params=*/nullptr, prefix, options,
          make_lookup(ml_drift::ConstantBufferId::Source::kInlineBuffer, 202));
  const uint64_t fp_external_101 =
      ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
          model_token, &context, /*delegate_params=*/nullptr, prefix, options,
          make_lookup(ml_drift::ConstantBufferId::Source::kExternalBuffer,
                      101));

  EXPECT_NE(fp_inline_101, fp_inline_202);
  EXPECT_NE(fp_inline_101, fp_external_101);

  tensors[kLateWeightIdx].bytes = 8 * 1024 * 1024;
  EXPECT_NE(
      fp_inline_101,
      ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
          model_token, &context, /*delegate_params=*/nullptr, prefix, options,
          make_lookup(ml_drift::ConstantBufferId::Source::kInlineBuffer, 101)));
  tensors[kLateWeightIdx].bytes = 4 * 1024 * 1024;

  tensors[kLateWeightIdx].type = kTfLiteInt4;
  EXPECT_NE(
      fp_inline_101,
      ml_drift::SerializationWeightCache::GenerateUniqueModelIdentifier(
          model_token, &context, /*delegate_params=*/nullptr, prefix, options,
          make_lookup(ml_drift::ConstantBufferId::Source::kInlineBuffer, 101)));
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
