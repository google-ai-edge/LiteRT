// Copyright 2025 Google LLC.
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

#include "ml_drift_delegate/delegate/buffer_handler_utils.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer_types.h"

namespace litert::ml_drift {
namespace {

using ::testing::Eq;

TEST(BufferHandlerUtilsTest, CreateTensorDescriptorRank2Float32) {
  LiteRtRankedTensorType tensor_type;
  tensor_type.layout.rank = 2;
  tensor_type.layout.dimensions[0] = 3;
  tensor_type.layout.dimensions[1] = 4;
  tensor_type.element_type = kLiteRtElementTypeFloat32;

  auto desc = CreateTensorDescriptor(
      tensor_type, kLiteRtTensorBufferTypeOpenClImageBuffer);
  ASSERT_TRUE(desc.ok());
  EXPECT_THAT(desc->GetDataType(), Eq(::ml_drift::DataType::kFloat32));
  EXPECT_THAT(desc->GetStorageType(),
              Eq(::ml_drift::TensorStorageType::kImageBuffer));
  EXPECT_THAT(desc->GetBHWDCShape().b, Eq(3));
  EXPECT_THAT(desc->GetBHWDCShape().h, Eq(1));
  EXPECT_THAT(desc->GetBHWDCShape().w, Eq(1));
  EXPECT_THAT(desc->GetBHWDCShape().c, Eq(4));
}

TEST(BufferHandlerUtilsTest, CreateTensorDescriptorRank4Float16) {
  LiteRtRankedTensorType tensor_type;
  tensor_type.layout.rank = 4;
  tensor_type.layout.dimensions[0] = 1;
  tensor_type.layout.dimensions[1] = 2;
  tensor_type.layout.dimensions[2] = 3;
  tensor_type.layout.dimensions[3] = 4;
  tensor_type.element_type = kLiteRtElementTypeFloat32;

  auto desc = CreateTensorDescriptor(
      tensor_type, kLiteRtTensorBufferTypeMetalBufferFp16);
  ASSERT_TRUE(desc.ok());
  EXPECT_THAT(desc->GetDataType(), Eq(::ml_drift::DataType::kFloat16));
  EXPECT_THAT(desc->GetStorageType(),
              Eq(::ml_drift::TensorStorageType::kBuffer));
}

TEST(BufferHandlerUtilsTest, CreateTensorDescriptorRank1Dim0Scalar) {
  LiteRtRankedTensorType tensor_type;
  tensor_type.layout.rank = 1;
  tensor_type.layout.dimensions[0] = 0;
  tensor_type.element_type = kLiteRtElementTypeFloat32;

  auto desc = CreateTensorDescriptor(
      tensor_type, kLiteRtTensorBufferTypeOpenClBuffer);
  ASSERT_TRUE(desc.ok());
  if (desc.ok()) {
    EXPECT_THAT(desc->GetDataType(), Eq(::ml_drift::DataType::kFloat32));
    EXPECT_THAT(desc->GetStorageType(),
                Eq(::ml_drift::TensorStorageType::kBuffer));
    EXPECT_THAT(desc->GetBHWDCShape().b, Eq(1));
    EXPECT_THAT(desc->GetBHWDCShape().h, Eq(1));
    EXPECT_THAT(desc->GetBHWDCShape().w, Eq(1));
    EXPECT_THAT(desc->GetBHWDCShape().c, Eq(1));
  }
}

TEST(BufferHandlerUtilsTest, CreateTensorDescriptorRank5Bhwdc) {
  LiteRtRankedTensorType tensor_type;
  tensor_type.layout.rank = 5;
  tensor_type.layout.dimensions[0] = 2;
  tensor_type.layout.dimensions[1] = 3;
  tensor_type.layout.dimensions[2] = 4;
  tensor_type.layout.dimensions[3] = 5;
  tensor_type.layout.dimensions[4] = 6;
  tensor_type.element_type = kLiteRtElementTypeFloat32;

  auto desc = CreateTensorDescriptor(tensor_type,
                                     kLiteRtTensorBufferTypeWebGpuBufferPacked);
  ASSERT_TRUE(desc.ok());
  EXPECT_THAT(desc->GetDataType(), Eq(::ml_drift::DataType::kFloat32));
  EXPECT_THAT(desc->GetStorageType(),
              Eq(::ml_drift::TensorStorageType::kBuffer));
  EXPECT_THAT(desc->GetLayout(), Eq(::ml_drift::Layout::kBHWDC));
  EXPECT_THAT(desc->GetBHWDCShape().b, Eq(2));
  EXPECT_THAT(desc->GetBHWDCShape().h, Eq(3));
  EXPECT_THAT(desc->GetBHWDCShape().w, Eq(4));
  EXPECT_THAT(desc->GetBHWDCShape().d, Eq(5));
  EXPECT_THAT(desc->GetBHWDCShape().c, Eq(6));
}

TEST(BufferHandlerUtilsTest, CreateTensorDescriptorRank5Hwdc) {
  LiteRtRankedTensorType tensor_type;
  tensor_type.layout.rank = 5;
  tensor_type.layout.dimensions[0] = 1;
  tensor_type.layout.dimensions[1] = 3;
  tensor_type.layout.dimensions[2] = 4;
  tensor_type.layout.dimensions[3] = 5;
  tensor_type.layout.dimensions[4] = 6;
  tensor_type.element_type = kLiteRtElementTypeFloat16;

  auto desc = CreateTensorDescriptor(tensor_type,
                                     kLiteRtTensorBufferTypeWebGpuBufferPacked);
  ASSERT_TRUE(desc.ok());
  EXPECT_THAT(desc->GetDataType(), Eq(::ml_drift::DataType::kFloat16));
  EXPECT_THAT(desc->GetLayout(), Eq(::ml_drift::Layout::kHWDC));
  EXPECT_THAT(desc->GetBHWDCShape().b, Eq(1));
  EXPECT_THAT(desc->GetBHWDCShape().d, Eq(5));
  EXPECT_THAT(desc->GetBHWDCShape().c, Eq(6));
}

TEST(BufferHandlerUtilsTest, CreateTensorDescriptorRank5WithoutDepthIsHwc) {
  // [1, 1, 1, 1, 4] has no batch or depth, so it maps to the same HWC layout
  // as the equivalent 4D tensor [1, 1, 1, 4].
  LiteRtRankedTensorType tensor_type;
  tensor_type.layout.rank = 5;
  tensor_type.layout.dimensions[0] = 1;
  tensor_type.layout.dimensions[1] = 1;
  tensor_type.layout.dimensions[2] = 1;
  tensor_type.layout.dimensions[3] = 1;
  tensor_type.layout.dimensions[4] = 4;
  tensor_type.element_type = kLiteRtElementTypeFloat16;

  auto desc = CreateTensorDescriptor(tensor_type,
                                     kLiteRtTensorBufferTypeWebGpuBufferPacked);
  ASSERT_TRUE(desc.ok());
  EXPECT_THAT(desc->GetLayout(), Eq(::ml_drift::Layout::kHWC));
  EXPECT_THAT(desc->GetBHWDCShape().c, Eq(4));
}

TEST(BufferHandlerUtilsTest, ConvertDataRoundTripRank5) {
  LiteRtRankedTensorType tensor_type;
  tensor_type.layout.rank = 5;
  tensor_type.layout.dimensions[0] = 2;
  tensor_type.layout.dimensions[1] = 1;
  tensor_type.layout.dimensions[2] = 1;
  tensor_type.layout.dimensions[3] = 2;
  tensor_type.layout.dimensions[4] = 3;
  tensor_type.element_type = kLiteRtElementTypeFloat32;

  auto desc =
      CreateTensorDescriptor(tensor_type, kLiteRtTensorBufferTypeMetalBuffer);
  ASSERT_TRUE(desc.ok());

  std::vector<float> host_in(12);
  for (int i = 0; i < 12; ++i) host_in[i] = static_cast<float>(i + 1);
  ConvertDataToDescriptor(host_in.data(), *desc, kLiteRtElementTypeFloat32);

  std::vector<float> host_out(12, 0.0f);
  ConvertDataFromDescriptor(*desc, host_out.data(), kLiteRtElementTypeFloat32);
  EXPECT_EQ(host_out, host_in);
}

TEST(BufferHandlerUtilsTest, CreateTensorDescriptorRank5Int4) {
  LiteRtRankedTensorType tensor_type;
  tensor_type.layout.rank = 5;
  tensor_type.layout.dimensions[0] = 1;
  tensor_type.layout.dimensions[1] = 2;
  tensor_type.layout.dimensions[2] = 2;
  tensor_type.layout.dimensions[3] = 2;
  tensor_type.layout.dimensions[4] = 3;
  tensor_type.element_type = kLiteRtElementTypeInt4;

  auto desc =
      CreateTensorDescriptor(tensor_type, kLiteRtTensorBufferTypeOpenClBuffer);
  ASSERT_TRUE(desc.ok());
  // 1 * 2 * 2 * 2 * 3 = 24 int4 elements = 12 packed bytes.
  EXPECT_THAT(desc->GetMemorySizeInBytes(), Eq(12));
}

TEST(BufferHandlerUtilsTest, CreateTensorDescriptorRejectsRank6) {
  LiteRtRankedTensorType tensor_type;
  tensor_type.layout.rank = 6;
  for (int i = 0; i < 6; ++i) tensor_type.layout.dimensions[i] = 1;
  tensor_type.element_type = kLiteRtElementTypeFloat32;

  EXPECT_THAT(
      CreateTensorDescriptor(tensor_type, kLiteRtTensorBufferTypeOpenClBuffer),
      ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(BufferHandlerUtilsTest, ConvertDataToDescriptorFloat) {
  LiteRtRankedTensorType tensor_type;
  tensor_type.layout.rank = 2;
  tensor_type.layout.dimensions[0] = 2;
  tensor_type.layout.dimensions[1] = 4;
  tensor_type.element_type = kLiteRtElementTypeFloat32;

  auto desc = CreateTensorDescriptor(
      tensor_type, kLiteRtTensorBufferTypeMetalBuffer);
  ASSERT_TRUE(desc.ok());

  std::vector<float> host_data = {1.0f, 2.0f, 3.0f, 4.0f,
                                  5.0f, 6.0f, 7.0f, 8.0f};
  ConvertDataToDescriptor(host_data.data(), *desc, kLiteRtElementTypeFloat32);

  auto result_data = desc->GetData();
  ASSERT_EQ(result_data.size(), 8 * sizeof(float));
  const float* float_data = reinterpret_cast<const float*>(result_data.data());
  EXPECT_THAT(float_data[0], Eq(1.0f));
  EXPECT_THAT(float_data[7], Eq(8.0f));
}

TEST(BufferHandlerUtilsTest, ConvertDataFromDescriptorFloat) {
  LiteRtRankedTensorType tensor_type;
  tensor_type.layout.rank = 2;
  tensor_type.layout.dimensions[0] = 2;
  tensor_type.layout.dimensions[1] = 4;
  tensor_type.element_type = kLiteRtElementTypeFloat32;

  auto desc = CreateTensorDescriptor(
      tensor_type, kLiteRtTensorBufferTypeMetalBuffer);
  ASSERT_TRUE(desc.ok());

  std::vector<float> input_data = {1.0f, 2.0f, 3.0f, 4.0f,
                                   5.0f, 6.0f, 7.0f, 8.0f};
  desc->UploadData(input_data.data());

  std::vector<float> host_data(8);
  ConvertDataFromDescriptor(*desc, host_data.data(), kLiteRtElementTypeFloat32);

  EXPECT_THAT(host_data[0], Eq(1.0f));
  EXPECT_THAT(host_data[7], Eq(8.0f));
}

TEST(BufferHandlerUtilsTest, ConvertDataToDescriptorInt8) {
  LiteRtRankedTensorType tensor_type;
  tensor_type.layout.rank = 2;
  tensor_type.layout.dimensions[0] = 2;
  tensor_type.layout.dimensions[1] = 4;
  tensor_type.element_type = kLiteRtElementTypeInt8;

  auto desc = CreateTensorDescriptor(
      tensor_type, kLiteRtTensorBufferTypeMetalBuffer);
  ASSERT_TRUE(desc.ok());

  std::vector<int8_t> host_data = {1, 2, 3, 4, 5, 6, 7, 8};
  ConvertDataToDescriptor(host_data.data(), *desc, kLiteRtElementTypeInt8);

  auto result_data = desc->GetData();
  ASSERT_EQ(result_data.size(), 8 * sizeof(int8_t));
  const int8_t* int8_data = reinterpret_cast<const int8_t*>(result_data.data());
  EXPECT_THAT(int8_data[0], Eq(1));
  EXPECT_THAT(int8_data[7], Eq(8));
}

TEST(BufferHandlerUtilsTest, ConvertDataFromDescriptorInt8) {
  LiteRtRankedTensorType tensor_type;
  tensor_type.layout.rank = 2;
  tensor_type.layout.dimensions[0] = 2;
  tensor_type.layout.dimensions[1] = 4;
  tensor_type.element_type = kLiteRtElementTypeInt8;

  auto desc = CreateTensorDescriptor(
      tensor_type, kLiteRtTensorBufferTypeMetalBuffer);
  ASSERT_TRUE(desc.ok());

  std::vector<int8_t> input_data = {1, 2, 3, 4, 5, 6, 7, 8};
  desc->UploadData(input_data.data());

  std::vector<int8_t> host_data(8);
  ConvertDataFromDescriptor(*desc, host_data.data(), kLiteRtElementTypeInt8);

  EXPECT_THAT(host_data[0], Eq(1));
  EXPECT_THAT(host_data[7], Eq(8));
}

TEST(BufferHandlerUtilsTest, ConvertDataToDescriptorUInt8) {
  LiteRtRankedTensorType tensor_type;
  tensor_type.layout.rank = 2;
  tensor_type.layout.dimensions[0] = 2;
  tensor_type.layout.dimensions[1] = 4;
  tensor_type.element_type = kLiteRtElementTypeUInt8;

  auto desc =
      CreateTensorDescriptor(tensor_type, kLiteRtTensorBufferTypeMetalBuffer);
  ASSERT_TRUE(desc.ok());

  std::vector<uint8_t> host_data = {1, 2, 3, 4, 5, 6, 7, 8};
  ConvertDataToDescriptor(host_data.data(), *desc, kLiteRtElementTypeUInt8);

  auto result_data = desc->GetData();
  ASSERT_EQ(result_data.size(), 8 * sizeof(uint8_t));
  const uint8_t* uint8_data =
      reinterpret_cast<const uint8_t*>(result_data.data());
  EXPECT_THAT(uint8_data[0], Eq(1));
  EXPECT_THAT(uint8_data[7], Eq(8));
}

TEST(BufferHandlerUtilsTest, ConvertDataFromDescriptorUInt8) {
  LiteRtRankedTensorType tensor_type;
  tensor_type.layout.rank = 2;
  tensor_type.layout.dimensions[0] = 2;
  tensor_type.layout.dimensions[1] = 4;
  tensor_type.element_type = kLiteRtElementTypeUInt8;

  auto desc =
      CreateTensorDescriptor(tensor_type, kLiteRtTensorBufferTypeMetalBuffer);
  ASSERT_TRUE(desc.ok());

  std::vector<uint8_t> input_data = {1, 2, 3, 4, 5, 6, 7, 8};
  desc->UploadData(input_data.data());

  std::vector<uint8_t> host_data(8);
  ConvertDataFromDescriptor(*desc, host_data.data(), kLiteRtElementTypeUInt8);

  EXPECT_THAT(host_data[0], Eq(1));
  EXPECT_THAT(host_data[7], Eq(8));
}

TEST(BufferHandlerUtilsTest, ConvertDataToDescriptorUInt32) {
  LiteRtRankedTensorType tensor_type;
  tensor_type.layout.rank = 2;
  tensor_type.layout.dimensions[0] = 2;
  tensor_type.layout.dimensions[1] = 4;
  tensor_type.element_type = kLiteRtElementTypeUInt32;

  auto desc =
      CreateTensorDescriptor(tensor_type, kLiteRtTensorBufferTypeMetalBuffer);
  ASSERT_TRUE(desc.ok());

  std::vector<uint32_t> host_data = {1, 2, 3, 4, 5, 6, 7, 8};
  ConvertDataToDescriptor(host_data.data(), *desc, kLiteRtElementTypeUInt32);

  auto result_data = desc->GetData();
  ASSERT_EQ(result_data.size(), 8 * sizeof(uint32_t));
  const uint32_t* uint32_data =
      reinterpret_cast<const uint32_t*>(result_data.data());
  EXPECT_THAT(uint32_data[0], Eq(1));
  EXPECT_THAT(uint32_data[7], Eq(8));
}

TEST(BufferHandlerUtilsTest, ConvertDataFromDescriptorUInt32) {
  LiteRtRankedTensorType tensor_type;
  tensor_type.layout.rank = 2;
  tensor_type.layout.dimensions[0] = 2;
  tensor_type.layout.dimensions[1] = 4;
  tensor_type.element_type = kLiteRtElementTypeUInt32;

  auto desc =
      CreateTensorDescriptor(tensor_type, kLiteRtTensorBufferTypeMetalBuffer);
  ASSERT_TRUE(desc.ok());

  std::vector<uint32_t> input_data = {1, 2, 3, 4, 5, 6, 7, 8};
  desc->UploadData(input_data.data());

  std::vector<uint32_t> host_data(8);
  ConvertDataFromDescriptor(*desc, host_data.data(), kLiteRtElementTypeUInt32);

  EXPECT_THAT(host_data[0], Eq(1));
  EXPECT_THAT(host_data[7], Eq(8));
}

TEST(BufferHandlerUtilsTest, ConvertDataToDescriptorInt64) {
  LiteRtRankedTensorType tensor_type;
  tensor_type.layout.rank = 2;
  tensor_type.layout.dimensions[0] = 2;
  tensor_type.layout.dimensions[1] = 4;
  tensor_type.element_type = kLiteRtElementTypeInt64;

  auto desc =
      CreateTensorDescriptor(tensor_type, kLiteRtTensorBufferTypeMetalBuffer);
  ASSERT_TRUE(desc.ok());

  std::vector<int64_t> host_data = {1, 2, 3, 4, 5, 6, 7, 8};
  ConvertDataToDescriptor(host_data.data(), *desc, kLiteRtElementTypeInt64);

  auto result_data = desc->GetData();
  ASSERT_EQ(result_data.size(), 8 * sizeof(int64_t));
  const int64_t* int64_data =
      reinterpret_cast<const int64_t*>(result_data.data());
  EXPECT_THAT(int64_data[0], Eq(1));
  EXPECT_THAT(int64_data[7], Eq(8));
}

TEST(BufferHandlerUtilsTest, ConvertDataFromDescriptorInt64) {
  LiteRtRankedTensorType tensor_type;
  tensor_type.layout.rank = 2;
  tensor_type.layout.dimensions[0] = 2;
  tensor_type.layout.dimensions[1] = 4;
  tensor_type.element_type = kLiteRtElementTypeInt64;

  auto desc =
      CreateTensorDescriptor(tensor_type, kLiteRtTensorBufferTypeMetalBuffer);
  ASSERT_TRUE(desc.ok());

  std::vector<int64_t> input_data = {1, 2, 3, 4, 5, 6, 7, 8};
  desc->UploadData(input_data.data());

  std::vector<int64_t> host_data(8);
  ConvertDataFromDescriptor(*desc, host_data.data(), kLiteRtElementTypeInt64);

  EXPECT_THAT(host_data[0], Eq(1));
  EXPECT_THAT(host_data[7], Eq(8));
}

TEST(BufferHandlerUtilsTest, ConvertDataToDescriptorUInt64) {
  LiteRtRankedTensorType tensor_type;
  tensor_type.layout.rank = 2;
  tensor_type.layout.dimensions[0] = 2;
  tensor_type.layout.dimensions[1] = 4;
  tensor_type.element_type = kLiteRtElementTypeUInt64;

  auto desc =
      CreateTensorDescriptor(tensor_type, kLiteRtTensorBufferTypeMetalBuffer);
  ASSERT_TRUE(desc.ok());

  std::vector<uint64_t> host_data = {1, 2, 3, 4, 5, 6, 7, 8};
  ConvertDataToDescriptor(host_data.data(), *desc, kLiteRtElementTypeUInt64);

  auto result_data = desc->GetData();
  ASSERT_EQ(result_data.size(), 8 * sizeof(uint64_t));
  const uint64_t* uint64_data =
      reinterpret_cast<const uint64_t*>(result_data.data());
  EXPECT_THAT(uint64_data[0], Eq(1));
  EXPECT_THAT(uint64_data[7], Eq(8));
}

TEST(BufferHandlerUtilsTest, ConvertDataFromDescriptorUInt64) {
  LiteRtRankedTensorType tensor_type;
  tensor_type.layout.rank = 2;
  tensor_type.layout.dimensions[0] = 2;
  tensor_type.layout.dimensions[1] = 4;
  tensor_type.element_type = kLiteRtElementTypeUInt64;

  auto desc =
      CreateTensorDescriptor(tensor_type, kLiteRtTensorBufferTypeMetalBuffer);
  ASSERT_TRUE(desc.ok());

  std::vector<uint64_t> input_data = {1, 2, 3, 4, 5, 6, 7, 8};
  desc->UploadData(input_data.data());

  std::vector<uint64_t> host_data(8);
  ConvertDataFromDescriptor(*desc, host_data.data(), kLiteRtElementTypeUInt64);

  EXPECT_THAT(host_data[0], Eq(1));
  EXPECT_THAT(host_data[7], Eq(8));
}

TEST(BufferHandlerUtilsTest, ConvertDataToDescriptorInt16) {
  LiteRtRankedTensorType tensor_type;
  tensor_type.layout.rank = 2;
  tensor_type.layout.dimensions[0] = 2;
  tensor_type.layout.dimensions[1] = 4;
  tensor_type.element_type = kLiteRtElementTypeInt16;

  auto desc =
      CreateTensorDescriptor(tensor_type, kLiteRtTensorBufferTypeMetalBuffer);
  ASSERT_TRUE(desc.ok());

  std::vector<int16_t> host_data = {1, 2, 3, 4, 5, 6, 7, 8};
  ConvertDataToDescriptor(host_data.data(), *desc, kLiteRtElementTypeInt16);

  auto result_data = desc->GetData();
  ASSERT_EQ(result_data.size(), 8 * sizeof(int16_t));
  const int16_t* int16_data =
      reinterpret_cast<const int16_t*>(result_data.data());
  EXPECT_THAT(int16_data[0], Eq(1));
  EXPECT_THAT(int16_data[7], Eq(8));
}

TEST(BufferHandlerUtilsTest, ConvertDataFromDescriptorInt16) {
  LiteRtRankedTensorType tensor_type;
  tensor_type.layout.rank = 2;
  tensor_type.layout.dimensions[0] = 2;
  tensor_type.layout.dimensions[1] = 4;
  tensor_type.element_type = kLiteRtElementTypeInt16;

  auto desc =
      CreateTensorDescriptor(tensor_type, kLiteRtTensorBufferTypeMetalBuffer);
  ASSERT_TRUE(desc.ok());

  std::vector<int16_t> input_data = {1, 2, 3, 4, 5, 6, 7, 8};
  desc->UploadData(input_data.data());

  std::vector<int16_t> host_data(8);
  ConvertDataFromDescriptor(*desc, host_data.data(), kLiteRtElementTypeInt16);

  EXPECT_THAT(host_data[0], Eq(1));
  EXPECT_THAT(host_data[7], Eq(8));
}

TEST(BufferHandlerUtilsTest, ConvertDataToDescriptorUInt16) {
  LiteRtRankedTensorType tensor_type;
  tensor_type.layout.rank = 2;
  tensor_type.layout.dimensions[0] = 2;
  tensor_type.layout.dimensions[1] = 4;
  tensor_type.element_type = kLiteRtElementTypeUInt16;

  auto desc =
      CreateTensorDescriptor(tensor_type, kLiteRtTensorBufferTypeMetalBuffer);
  ASSERT_TRUE(desc.ok());

  std::vector<uint16_t> host_data = {1, 2, 3, 4, 5, 6, 7, 8};
  ConvertDataToDescriptor(host_data.data(), *desc, kLiteRtElementTypeUInt16);

  auto result_data = desc->GetData();
  ASSERT_EQ(result_data.size(), 8 * sizeof(uint16_t));
  const uint16_t* uint16_data =
      reinterpret_cast<const uint16_t*>(result_data.data());
  EXPECT_THAT(uint16_data[0], Eq(1));
  EXPECT_THAT(uint16_data[7], Eq(8));
}

TEST(BufferHandlerUtilsTest, ConvertDataFromDescriptorUInt16) {
  LiteRtRankedTensorType tensor_type;
  tensor_type.layout.rank = 2;
  tensor_type.layout.dimensions[0] = 2;
  tensor_type.layout.dimensions[1] = 4;
  tensor_type.element_type = kLiteRtElementTypeUInt16;

  auto desc =
      CreateTensorDescriptor(tensor_type, kLiteRtTensorBufferTypeMetalBuffer);
  ASSERT_TRUE(desc.ok());

  std::vector<uint16_t> input_data = {1, 2, 3, 4, 5, 6, 7, 8};
  desc->UploadData(input_data.data());

  std::vector<uint16_t> host_data(8);
  ConvertDataFromDescriptor(*desc, host_data.data(), kLiteRtElementTypeUInt16);

  EXPECT_THAT(host_data[0], Eq(1));
  EXPECT_THAT(host_data[7], Eq(8));
}

TEST(BufferHandlerUtilsTest, CreateAndConvertInt4BufferPackedBytes) {
  LiteRtRankedTensorType tensor_type;
  tensor_type.layout.rank = 4;
  tensor_type.layout.dimensions[0] = 1;
  tensor_type.layout.dimensions[1] = 2;
  tensor_type.layout.dimensions[2] = 16;
  tensor_type.layout.dimensions[3] = 16;
  tensor_type.element_type = kLiteRtElementTypeInt4;

  // Non-buffer storage is rejected for 4-bit tensors.
  EXPECT_FALSE(CreateTensorDescriptor(
                   tensor_type, kLiteRtTensorBufferTypeOpenClTexture)
                   .ok());

  auto desc = CreateTensorDescriptor(tensor_type,
                                     kLiteRtTensorBufferTypeOpenClBuffer);
  ASSERT_TRUE(desc.ok());
  EXPECT_THAT(desc->GetDataType(), Eq(::ml_drift::DataType::kUint8));
  EXPECT_THAT(desc->GetStorageType(),
              Eq(::ml_drift::TensorStorageType::kBuffer));
  // 1 * 2 * 16 * 16 = 512 int4 elements = 256 packed bytes.
  EXPECT_THAT(desc->GetMemorySizeInBytes(), Eq(256));

  std::vector<uint8_t> host_in(256);
  for (int i = 0; i < 256; ++i) {
    host_in[i] = static_cast<uint8_t>((i * 13 + 7) & 0xFF);
  }
  ConvertDataToDescriptor(host_in.data(), *desc, kLiteRtElementTypeInt4);
  ASSERT_EQ(desc->GetData().size(), 256);

  std::vector<uint8_t> host_out(256, 0);
  ConvertDataFromDescriptor(*desc, host_out.data(), kLiteRtElementTypeInt4);
  EXPECT_EQ(host_out, host_in);
}

TEST(BufferHandlerUtilsTest, CreateAndConvertInt4OddElementCount) {
  LiteRtRankedTensorType tensor_type;
  tensor_type.layout.rank = 1;
  tensor_type.layout.dimensions[0] = 5;  // 5 nibbles -> 3 packed host bytes
  tensor_type.element_type = kLiteRtElementTypeInt4;

  auto desc =
      CreateTensorDescriptor(tensor_type, kLiteRtTensorBufferTypeMetalBuffer);
  ASSERT_TRUE(desc.ok());
  EXPECT_THAT(desc->GetMemorySizeInBytes(), Eq(4));

  std::vector<uint8_t> host_in = {0x12, 0x34, 0x05};
  ConvertDataToDescriptor(host_in.data(), *desc, kLiteRtElementTypeInt4);

  std::vector<uint8_t> host_out(3, 0xFF);
  ConvertDataFromDescriptor(*desc, host_out.data(), kLiteRtElementTypeInt4);
  EXPECT_EQ(host_out, host_in);
}

TEST(BufferHandlerUtilsTest, RejectsOverflowingInt4Dimensions) {
  LiteRtRankedTensorType tensor_type;
  tensor_type.layout.rank = 4;
  tensor_type.layout.dimensions[0] = 1 << 20;
  tensor_type.layout.dimensions[1] = 1 << 20;
  tensor_type.layout.dimensions[2] = 1 << 24;
  tensor_type.layout.dimensions[3] = 1;
  tensor_type.element_type = kLiteRtElementTypeInt4;

  EXPECT_THAT(
      CreateTensorDescriptor(tensor_type, kLiteRtTensorBufferTypeOpenClBuffer),
      ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(BufferHandlerUtilsTest, ConvertDataToAndFromBufferMatchesDescriptor) {
  // 4D bool mask tensor (like LLM attention mask [1, 1, 16, 32]).
  LiteRtRankedTensorType mask_type;
  mask_type.layout.rank = 4;
  mask_type.layout.dimensions[0] = 1;
  mask_type.layout.dimensions[1] = 1;
  mask_type.layout.dimensions[2] = 16;
  mask_type.layout.dimensions[3] = 32;
  mask_type.element_type = kLiteRtElementTypeBool;

  auto mask_desc =
      CreateTensorDescriptor(mask_type, kLiteRtTensorBufferTypeMetalBuffer);
  ASSERT_TRUE(mask_desc.ok());

  std::vector<uint8_t> mask_in(16 * 32);
  for (int r = 0; r < 16; ++r) {
    for (int c = 0; c < 32; ++c) {
      mask_in[r * 32 + c] = (c <= r) ? 1 : 0;
    }
  }
  ConvertDataToDescriptor(mask_in.data(), *mask_desc, kLiteRtElementTypeBool);

  std::vector<uint8_t> direct_gpu(mask_desc->GetMemorySizeInBytes(), 0xAA);
  EXPECT_TRUE(ConvertDataToBuffer(mask_in.data(), mask_in.size(), *mask_desc,
                                  kLiteRtElementTypeBool, direct_gpu.data(),
                                  direct_gpu.size()));
  EXPECT_EQ(direct_gpu, std::vector<uint8_t>(mask_desc->GetData().begin(),
                                             mask_desc->GetData().end()));

  std::vector<uint8_t> mask_out(16 * 32, 0xFF);
  EXPECT_TRUE(ConvertDataFromBuffer(direct_gpu.data(), direct_gpu.size(),
                                    *mask_desc, mask_out.data(),
                                    mask_out.size(), kLiteRtElementTypeBool));
  EXPECT_EQ(mask_out, mask_in);

  // Non-0/1 bytes in bool buffers must normalize safely to 0/1 without UB.
  std::vector<uint8_t> non_canonical_in(16 * 32, 0);
  non_canonical_in[0] = 0x02;
  non_canonical_in[5] = 0xFF;
  std::vector<uint8_t> non_canonical_gpu(mask_desc->GetMemorySizeInBytes(),
                                         0x7F);
  EXPECT_TRUE(
      ConvertDataToBuffer(non_canonical_in.data(), non_canonical_in.size(),
                          *mask_desc, kLiteRtElementTypeBool,
                          non_canonical_gpu.data(), non_canonical_gpu.size()));
  for (uint8_t b : non_canonical_gpu) {
    EXPECT_TRUE(b == 0 || b == 1);
  }
  std::vector<uint8_t> non_canonical_roundtrip(16 * 32, 0x55);
  EXPECT_TRUE(ConvertDataFromBuffer(
      non_canonical_gpu.data(), non_canonical_gpu.size(), *mask_desc,
      non_canonical_roundtrip.data(), non_canonical_roundtrip.size(),
      kLiteRtElementTypeBool));
  std::vector<uint8_t> expected_non_canonical(16 * 32, 0);
  expected_non_canonical[0] = 1;
  expected_non_canonical[5] = 1;
  EXPECT_EQ(non_canonical_roundtrip, expected_non_canonical);

  std::fill(non_canonical_gpu.begin(), non_canonical_gpu.end(), 0xFE);
  non_canonical_gpu[0] = 0x00;
  std::vector<uint8_t> non_canonical_out(16 * 32, 0x55);
  EXPECT_TRUE(
      ConvertDataFromBuffer(non_canonical_gpu.data(), non_canonical_gpu.size(),
                            *mask_desc, non_canonical_out.data(),
                            non_canonical_out.size(), kLiteRtElementTypeBool));
  EXPECT_EQ(non_canonical_out[0], 0);
  EXPECT_EQ(non_canonical_out[1], 1);
  for (uint8_t b : non_canonical_out) {
    EXPECT_TRUE(b == 0 || b == 1);
  }

  // Bool upload with unaligned channels (C % 4 != 0) must normalize non-zero
  // inputs to 1 and zero-fill padded channel lanes.
  ::ml_drift::TensorDescriptor unaligned_bool_desc(
      ::ml_drift::DataType::kBool, ::ml_drift::TensorStorageType::kBuffer,
      ::ml_drift::Layout::kHWC);
  unaligned_bool_desc.SetBHWCShape(::ml_drift::BHWC(1, 1, 2, 5));
  const std::vector<uint8_t> unaligned_bool_in = {
      0x02, 0x00, 0xFF, 0x01, 0x00,  // x=0
      0x00, 0x03, 0x00, 0x00, 0xFE,  // x=1
  };
  std::vector<uint8_t> unaligned_bool_expected = {
      1, 0, 1, 1, 0,  // x=0
      0, 1, 0, 0, 1,  // x=1
  };
  std::vector<uint8_t> unaligned_bool_gpu(
      unaligned_bool_desc.GetMemorySizeInBytes(), 0xAA);
  EXPECT_TRUE(ConvertDataToBuffer(
      unaligned_bool_in.data(), unaligned_bool_in.size(), unaligned_bool_desc,
      kLiteRtElementTypeBool, unaligned_bool_gpu.data(),
      unaligned_bool_gpu.size()));
  // Match canonical bool descriptor packing (including zeroed channel padding).
  ::ml_drift::TensorDescriptor ref_unaligned_bool_desc = unaligned_bool_desc;
  ConvertDataToDescriptor(unaligned_bool_expected.data(),
                          ref_unaligned_bool_desc, kLiteRtElementTypeBool);
  EXPECT_EQ(unaligned_bool_gpu,
            std::vector<uint8_t>(ref_unaligned_bool_desc.GetData().begin(),
                                 ref_unaligned_bool_desc.GetData().end()));
  std::vector<uint8_t> unaligned_bool_out(unaligned_bool_in.size(), 0x55);
  EXPECT_TRUE(ConvertDataFromBuffer(
      unaligned_bool_gpu.data(), unaligned_bool_gpu.size(), unaligned_bool_desc,
      unaligned_bool_out.data(), unaligned_bool_out.size(),
      kLiteRtElementTypeBool));
  EXPECT_EQ(unaligned_bool_out, unaligned_bool_expected);

  // Bool upload with Layout::kLinear and C % 4 != 0 must normalize elements to
  // 0/1 and zero-fill trailing padding lanes.
  ::ml_drift::TensorDescriptor linear_bool_desc(
      ::ml_drift::DataType::kBool, ::ml_drift::TensorStorageType::kBuffer,
      ::ml_drift::Layout::kLinear);
  linear_bool_desc.SetBHWCShape(::ml_drift::BHWC(1, 1, 1, 5));
  const std::vector<uint8_t> linear_bool_in = {0x00, 0x02, 0x00, 0xFF, 0x01};
  std::vector<uint8_t> linear_bool_gpu(linear_bool_desc.GetMemorySizeInBytes(),
                                       0xAA);
  EXPECT_TRUE(ConvertDataToBuffer(
      linear_bool_in.data(), linear_bool_in.size(), linear_bool_desc,
      kLiteRtElementTypeBool, linear_bool_gpu.data(), linear_bool_gpu.size()));
  EXPECT_THAT(linear_bool_gpu, ::testing::ElementsAre(0, 1, 0, 1, 1, 0, 0, 0));

  // FP32 host -> FP16 GPU buffer with unaligned channel count (C=5).
  LiteRtRankedTensorType fp16_type;
  fp16_type.layout.rank = 4;
  fp16_type.layout.dimensions[0] = 1;
  fp16_type.layout.dimensions[1] = 2;
  fp16_type.layout.dimensions[2] = 3;
  fp16_type.layout.dimensions[3] = 5;
  fp16_type.element_type = kLiteRtElementTypeFloat32;

  auto fp16_desc =
      CreateTensorDescriptor(fp16_type, kLiteRtTensorBufferTypeMetalBufferFp16);
  ASSERT_TRUE(fp16_desc.ok());

  std::vector<float> fp_in(2 * 3 * 5);
  for (int i = 0; i < static_cast<int>(fp_in.size()); ++i) {
    fp_in[i] = static_cast<float>(i) * 0.5f - 3.0f;
  }
  const size_t fp_host_bytes = fp_in.size() * sizeof(float);
  ConvertDataToDescriptor(fp_in.data(), *fp16_desc, kLiteRtElementTypeFloat32);

  std::vector<uint8_t> direct_fp16(fp16_desc->GetMemorySizeInBytes(), 0x55);
  EXPECT_TRUE(ConvertDataToBuffer(fp_in.data(), fp_host_bytes, *fp16_desc,
                                  kLiteRtElementTypeFloat32, direct_fp16.data(),
                                  direct_fp16.size()));
  EXPECT_EQ(direct_fp16, std::vector<uint8_t>(fp16_desc->GetData().begin(),
                                              fp16_desc->GetData().end()));

  std::vector<float> fp_out(fp_in.size(), 0.0f);
  EXPECT_TRUE(ConvertDataFromBuffer(direct_fp16.data(), direct_fp16.size(),
                                    *fp16_desc, fp_out.data(), fp_host_bytes,
                                    kLiteRtElementTypeFloat32));
  EXPECT_EQ(fp_out, fp_in);

  // Reject undersized GPU buffers and undersized host buffers cleanly.
  EXPECT_FALSE(ConvertDataToBuffer(fp_in.data(), fp_host_bytes, *fp16_desc,
                                   kLiteRtElementTypeFloat32,
                                   direct_fp16.data(), direct_fp16.size() - 1));
  EXPECT_FALSE(ConvertDataFromBuffer(direct_fp16.data(), direct_fp16.size() - 1,
                                     *fp16_desc, fp_out.data(), fp_host_bytes,
                                     kLiteRtElementTypeFloat32));
  EXPECT_FALSE(ConvertDataToBuffer(fp_in.data(), fp_host_bytes - 1, *fp16_desc,
                                   kLiteRtElementTypeFloat32,
                                   direct_fp16.data(), direct_fp16.size()));
  EXPECT_FALSE(ConvertDataFromBuffer(
      direct_fp16.data(), direct_fp16.size(), *fp16_desc, fp_out.data(),
      fp_host_bytes - 1, kLiteRtElementTypeFloat32));
}

TEST(BufferHandlerUtilsTest, ConvertDataBufferRejectsInvalidDescriptors) {
  std::vector<uint8_t> buf(256, 0);
  std::vector<float> host_f32(16, 1.0f);
  const size_t host_f32_bytes = host_f32.size() * sizeof(float);
  std::vector<uint8_t> host_u8(16, 1);

  // Mismatched element type vs descriptor DataType.
  auto u8_desc = ::ml_drift::CreateHwcTensorDescriptor(
      ::ml_drift::DataType::kUint8, ::ml_drift::TensorStorageType::kBuffer,
      ::ml_drift::HWC(1, 1, 4));
  EXPECT_FALSE(ConvertDataToBuffer(host_f32.data(), host_f32_bytes, u8_desc,
                                   kLiteRtElementTypeFloat32, buf.data(),
                                   buf.size()));
  EXPECT_FALSE(ConvertDataFromBuffer(buf.data(), buf.size(), u8_desc,
                                     host_f32.data(), host_f32_bytes,
                                     kLiteRtElementTypeFloat32));

  // Unrecognized element type must not silently fall back to float.
  auto f32_desc = ::ml_drift::CreateHwcTensorDescriptor(
      ::ml_drift::DataType::kFloat32, ::ml_drift::TensorStorageType::kBuffer,
      ::ml_drift::HWC(1, 1, 4));
  EXPECT_FALSE(ConvertDataToBuffer(host_f32.data(), host_f32_bytes, f32_desc,
                                   kLiteRtElementTypeNone, buf.data(),
                                   buf.size()));
  EXPECT_FALSE(ConvertDataFromBuffer(buf.data(), buf.size(), f32_desc,
                                     host_f32.data(), host_f32_bytes,
                                     kLiteRtElementTypeNone));

  // Misaligned host or GPU pointers for multi-byte types must be rejected.
  EXPECT_FALSE(ConvertDataToBuffer(buf.data() + 1, buf.size() - 1, f32_desc,
                                   kLiteRtElementTypeFloat32, buf.data(),
                                   buf.size()));
  EXPECT_FALSE(ConvertDataToBuffer(host_f32.data(), host_f32_bytes, f32_desc,
                                   kLiteRtElementTypeFloat32, buf.data() + 1,
                                   buf.size() - 1));
  EXPECT_FALSE(ConvertDataFromBuffer(buf.data() + 1, buf.size() - 1, f32_desc,
                                     host_f32.data(), host_f32_bytes,
                                     kLiteRtElementTypeFloat32));
  EXPECT_FALSE(ConvertDataFromBuffer(buf.data(), buf.size(), f32_desc,
                                     buf.data() + 1, buf.size() - 1,
                                     kLiteRtElementTypeFloat32));

  // Unknown descriptor DataType (SizeOf == 0) must be rejected.
  ::ml_drift::TensorDescriptor unknown_dtype_desc(
      ::ml_drift::DataType::kUnknown, ::ml_drift::TensorStorageType::kBuffer,
      ::ml_drift::Layout::kHWC);
  unknown_dtype_desc.SetBHWCShape(::ml_drift::BHWC(1, 1, 1, 4));
  EXPECT_FALSE(ConvertDataToBuffer(host_u8.data(), host_u8.size(),
                                   unknown_dtype_desc, kLiteRtElementTypeUInt8,
                                   buf.data(), buf.size()));
  EXPECT_FALSE(ConvertDataFromBuffer(buf.data(), buf.size(), unknown_dtype_desc,
                                     host_u8.data(), host_u8.size(),
                                     kLiteRtElementTypeUInt8));

  // Non-buffer storage types must be rejected.
  auto tex_desc = ::ml_drift::CreateHwcTensorDescriptor(
      ::ml_drift::DataType::kFloat32, ::ml_drift::TensorStorageType::kTexture2D,
      ::ml_drift::HWC(1, 1, 4));
  EXPECT_FALSE(ConvertDataToBuffer(host_f32.data(), host_f32_bytes, tex_desc,
                                   kLiteRtElementTypeFloat32, buf.data(),
                                   buf.size()));
  EXPECT_FALSE(ConvertDataFromBuffer(buf.data(), buf.size(), tex_desc,
                                     host_f32.data(), host_f32_bytes,
                                     kLiteRtElementTypeFloat32));

  // Unsupported layout (kHW) and kLinear in ConvertDataFromBuffer or with
  // non-unit non-channel dims in ConvertDataToBuffer must be rejected.
  ::ml_drift::TensorDescriptor hw_desc(::ml_drift::DataType::kFloat32,
                                       ::ml_drift::TensorStorageType::kBuffer,
                                       ::ml_drift::Layout::kHW);
  hw_desc.SetBHWCShape(::ml_drift::BHWC(1, 2, 2, 1));
  EXPECT_FALSE(ConvertDataToBuffer(host_f32.data(), host_f32_bytes, hw_desc,
                                   kLiteRtElementTypeFloat32, buf.data(),
                                   buf.size()));
  EXPECT_FALSE(ConvertDataFromBuffer(buf.data(), buf.size(), hw_desc,
                                     host_f32.data(), host_f32_bytes,
                                     kLiteRtElementTypeFloat32));

  ::ml_drift::TensorDescriptor linear_desc(
      ::ml_drift::DataType::kFloat32, ::ml_drift::TensorStorageType::kBuffer,
      ::ml_drift::Layout::kLinear);
  linear_desc.SetBHWCShape(::ml_drift::BHWC(1, 1, 1, 4));
  EXPECT_TRUE(ConvertDataToBuffer(host_f32.data(), host_f32_bytes, linear_desc,
                                  kLiteRtElementTypeFloat32, buf.data(),
                                  buf.size()));
  EXPECT_FALSE(ConvertDataFromBuffer(buf.data(), buf.size(), linear_desc,
                                     host_f32.data(), host_f32_bytes,
                                     kLiteRtElementTypeFloat32));
  linear_desc.SetBHWCShape(::ml_drift::BHWC(2, 1, 1, 4));
  EXPECT_FALSE(ConvertDataToBuffer(host_f32.data(), host_f32_bytes, linear_desc,
                                   kLiteRtElementTypeFloat32, buf.data(),
                                   buf.size()));

  // Negative dimensions and 32-bit index overflow (> INT_MAX padded elements).
  ::ml_drift::TensorDescriptor neg_desc(::ml_drift::DataType::kUint8,
                                        ::ml_drift::TensorStorageType::kBuffer,
                                        ::ml_drift::Layout::kBHWC);
  neg_desc.SetBHWCShape(::ml_drift::BHWC(1, -1, 1, 4));
  EXPECT_FALSE(ConvertDataToBuffer(host_u8.data(), host_u8.size(), neg_desc,
                                   kLiteRtElementTypeUInt8, buf.data(),
                                   buf.size()));
  EXPECT_FALSE(ConvertDataFromBuffer(buf.data(), buf.size(), neg_desc,
                                     host_u8.data(), host_u8.size(),
                                     kLiteRtElementTypeUInt8));

  ::ml_drift::TensorDescriptor overflow_desc(
      ::ml_drift::DataType::kUint8, ::ml_drift::TensorStorageType::kBuffer,
      ::ml_drift::Layout::kBHWC);
  overflow_desc.SetBHWCShape(::ml_drift::BHWC(1, 1, 65536, 65536));
  constexpr size_t kMaxSize = std::numeric_limits<size_t>::max();
  EXPECT_FALSE(ConvertDataToBuffer(host_u8.data(), kMaxSize, overflow_desc,
                                   kLiteRtElementTypeUInt8, buf.data(),
                                   kMaxSize));
  EXPECT_FALSE(ConvertDataFromBuffer(buf.data(), kMaxSize, overflow_desc,
                                     host_u8.data(), kMaxSize,
                                     kLiteRtElementTypeUInt8));
}
}  // namespace
}  // namespace litert::ml_drift
