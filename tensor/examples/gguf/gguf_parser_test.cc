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

#include "tensor/examples/gguf/gguf_parser.h"

#include <fcntl.h>
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl

namespace litert {
namespace tensor {
namespace {

using ::testing::Eq;
using ::testing::SizeIs;

class GgufParserTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // Create a temporary file.
    std::string temp_dir = testing::TempDir();
    file_path_ = temp_dir + "/test.gguf";
  }

  void TearDown() override { std::remove(file_path_.c_str()); }

  void WriteFile(const std::vector<uint8_t>& data) {
    FILE* f = std::fopen(file_path_.c_str(), "wb");
    ASSERT_NE(f, nullptr);
    ASSERT_EQ(std::fwrite(data.data(), 1, data.size(), f), data.size());
    std::fclose(f);
  }

  std::string file_path_;
};

// Helper to append data to a vector.
template <typename T>
void Append(std::vector<uint8_t>& data, const T& value) {
  const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&value);
  data.insert(data.end(), bytes, bytes + sizeof(T));
}

void AppendString(std::vector<uint8_t>& data, const std::string& s) {
  uint64_t len = s.length();
  Append(data, len);
  data.insert(data.end(), s.begin(), s.end());
}

TEST_F(GgufParserTest, TestInvalidMagic) {
  std::vector<uint8_t> data;
  Append(data, static_cast<uint32_t>(0xDEADBEEF));  // Invalid magic
  WriteFile(data);

  GgufParser parser;
  EXPECT_FALSE(parser.Load(file_path_).ok());
}

TEST_F(GgufParserTest, TestSimpleFile) {
  std::vector<uint8_t> data;
  Append(data, static_cast<uint32_t>(0x46554747));  // Magic "GGUF"
  Append(data, static_cast<uint32_t>(3));           // Version
  Append(data, static_cast<uint64_t>(1));           // Tensor count
  Append(data, static_cast<uint64_t>(1));           // Metadata KV count

  // Metadata KV
  AppendString(data, "general.architecture");
  Append(data, static_cast<uint32_t>(8));  // STRING
  AppendString(data, "llama");

  // Tensor Info
  AppendString(data, "tensor1");
  Append(data, static_cast<uint32_t>(2));   // n_dims
  Append(data, static_cast<uint64_t>(10));  // dim 0
  Append(data, static_cast<uint64_t>(20));  // dim 1
  Append(data, static_cast<uint32_t>(0));   // type F32
  Append(data, static_cast<uint64_t>(0));   // offset

  WriteFile(data);

  GgufParser parser;
  EXPECT_TRUE(parser.Load(file_path_).ok());

  // Check metadata
  const auto& metadata = parser.GetMetadata();
  ASSERT_THAT(metadata, SizeIs(1));
  EXPECT_THAT(metadata[0].key, Eq("general.architecture"));
  EXPECT_THAT(metadata[0].value, Eq("\"llama\""));

  // Check tensor info
  auto tensor_info_or = parser.GetTensorInfo("tensor1");
  ASSERT_TRUE(tensor_info_or.ok());
  auto tensor_info = tensor_info_or.value();
  EXPECT_THAT(tensor_info.name, Eq("tensor1"));
  EXPECT_THAT(tensor_info.dimensions, SizeIs(2));
  EXPECT_THAT(tensor_info.dimensions[0], Eq(10));
  EXPECT_THAT(tensor_info.dimensions[1], Eq(20));
  EXPECT_THAT(tensor_info.type, Eq(0));
  EXPECT_THAT(tensor_info.offset, Eq(0));
}

TEST_F(GgufParserTest, TestGetTensorData) {
  std::vector<uint8_t> data;
  Append(data, static_cast<uint32_t>(0x46554747));  // Magic "GGUF"
  Append(data, static_cast<uint32_t>(3));           // Version
  Append(data, static_cast<uint64_t>(1));           // Tensor count
  Append(data, static_cast<uint64_t>(0));           // Metadata KV count

  // Tensor Info
  AppendString(data, "tensor1");
  Append(data, static_cast<uint32_t>(1));   // n_dims
  Append(data, static_cast<uint64_t>(2));   // dim 0
  Append(data, static_cast<uint32_t>(24));  // type I8
  Append(data, static_cast<uint64_t>(0));   // offset

  // Align to 32 bytes
  size_t header_size = data.size();
  size_t alignment = 32;
  size_t padding = (alignment - (header_size % alignment)) % alignment;
  for (size_t i = 0; i < padding; ++i) {
    data.push_back(0);
  }

  // Tensor Data (2 bytes)
  data.push_back(0xAA);
  data.push_back(0xBB);

  WriteFile(data);

  GgufParser parser;
  EXPECT_TRUE(parser.Load(file_path_).ok());

  auto tensor_info_or = parser.GetTensorInfo("tensor1");
  ASSERT_TRUE(tensor_info_or.ok());
  EXPECT_THAT(tensor_info_or.value().size_bytes, Eq(2));

  auto tensor_data_or = parser.GetTensorData("tensor1");
  ASSERT_TRUE(tensor_data_or.ok());
  absl::Span<const uint8_t> tensor_span = tensor_data_or.value();

  ASSERT_THAT(tensor_span, SizeIs(2));
  EXPECT_THAT(tensor_span[0], Eq(0xAA));
  EXPECT_THAT(tensor_span[1], Eq(0xBB));
}

TEST_F(GgufParserTest, TypedMetadataAccessorsCoverScalarsAndArrays) {
  std::vector<uint8_t> data;
  Append(data, static_cast<uint32_t>(0x46554747));  // Magic "GGUF"
  Append(data, static_cast<uint32_t>(3));           // Version
  Append(data, static_cast<uint64_t>(0));           // Tensor count
  Append(data, static_cast<uint64_t>(6));           // Metadata KV count

  // 1. String KV (type 8)
  AppendString(data, "general.architecture");
  Append(data, static_cast<uint32_t>(8));
  AppendString(data, "qwen3");

  // 2. Scalar int KV (type 4 = UINT32)
  AppendString(data, "qwen3.block_count");
  Append(data, static_cast<uint32_t>(4));
  Append(data, static_cast<uint32_t>(24));

  // 3. Int array KV (type 9 = ARRAY, elem_type 5 = INT32)
  AppendString(data, "qwen3.layers");
  Append(data, static_cast<uint32_t>(9));
  Append(data, static_cast<uint32_t>(5));
  Append(data, static_cast<uint64_t>(3));
  Append(data, static_cast<int32_t>(0));
  Append(data, static_cast<int32_t>(4));
  Append(data, static_cast<int32_t>(8));

  // 4. Empty int array KV (elem_type 4 = UINT32)
  AppendString(data, "qwen3.empty_ints");
  Append(data, static_cast<uint32_t>(9));
  Append(data, static_cast<uint32_t>(4));
  Append(data, static_cast<uint64_t>(0));

  // 5. Empty non-integer array KV (elem_type 6 = FLOAT32) -> must be nullopt
  AppendString(data, "qwen3.empty_floats");
  Append(data, static_cast<uint32_t>(9));
  Append(data, static_cast<uint32_t>(6));
  Append(data, static_cast<uint64_t>(0));

  // 6. Non-empty string array KV (elem_type 8 = STRING) -> must be nullopt
  AppendString(data, "qwen3.strings");
  Append(data, static_cast<uint32_t>(9));
  Append(data, static_cast<uint32_t>(8));
  Append(data, static_cast<uint64_t>(1));
  AppendString(data, "abc");

  WriteFile(data);

  GgufParser parser;
  ASSERT_TRUE(parser.Load(file_path_).ok());

  EXPECT_EQ(parser.GetMetadataString("general.architecture"), "qwen3");
  EXPECT_EQ(parser.GetMetadataString("qwen3.block_count"), std::nullopt);
  EXPECT_EQ(parser.GetMetadataString("missing"), std::nullopt);

  EXPECT_EQ(parser.GetMetadataInt("qwen3.block_count"), 24);
  EXPECT_EQ(parser.GetMetadataInt("general.architecture"), std::nullopt);
  EXPECT_EQ(parser.GetMetadataInt("missing"), std::nullopt);

  EXPECT_THAT(parser.GetMetadataInt64Array("qwen3.layers"),
              testing::Optional(testing::ElementsAre(0, 4, 8)));
  EXPECT_THAT(parser.GetMetadataInt64Array("qwen3.block_count"),
              testing::Optional(testing::ElementsAre(24)));
  EXPECT_THAT(parser.GetMetadataInt64Array("qwen3.empty_ints"),
              testing::Optional(testing::IsEmpty()));
  EXPECT_EQ(parser.GetMetadataInt64Array("qwen3.empty_floats"), std::nullopt);
  EXPECT_EQ(parser.GetMetadataInt64Array("qwen3.strings"), std::nullopt);
  EXPECT_EQ(parser.GetMetadataInt64Array("general.architecture"), std::nullopt);
  EXPECT_EQ(parser.GetMetadataInt64Array("missing"), std::nullopt);
}

TEST_F(GgufParserTest, AdviseRangeMethodsHandleValidAndOutOfRangeBounds) {
  std::vector<uint8_t> data;
  Append(data, static_cast<uint32_t>(0x46554747));  // Magic "GGUF"
  Append(data, static_cast<uint32_t>(3));           // Version
  Append(data, static_cast<uint64_t>(1));           // Tensor count
  Append(data, static_cast<uint64_t>(0));           // Metadata KV count

  AppendString(data, "t");
  Append(data, static_cast<uint32_t>(1));      // 1-D
  Append(data, static_cast<uint64_t>(16384));  // 16384 F32 elements = 64 KiB
  Append(data, static_cast<uint32_t>(0));      // GGML_TYPE_F32
  Append(data, static_cast<uint64_t>(0));      // Offset 0

  while (data.size() % 32 != 0) data.push_back(0);
  const size_t data_start = data.size();
  data.resize(data_start + 16384 * sizeof(float), 0x5A);
  WriteFile(data);

  GgufParser parser;
  ASSERT_TRUE(parser.Load(file_path_).ok());
  auto info_or = parser.GetTensorInfo("t");
  ASSERT_TRUE(info_or.ok());
  const GgufTensorInfo& info = *info_or;

  // Valid full and partial ranges.
  parser.AdviseWillNeedRange(info, 0, 4096);
  parser.AdviseWillNeedRange(info, 4096, info.size_bytes);
  parser.AdviseDontNeedRange(info, 0, 4096);
  parser.AdviseDontNeedRange(info, 4096, info.size_bytes);
  parser.AdviseDontNeed(info);

  // Zero-length and out-of-range sub-offsets are safe no-ops.
  parser.AdviseWillNeedRange(info, 0, 0);
  parser.AdviseDontNeedRange(info, 0, 0);
  parser.AdviseWillNeedRange(info, info.size_bytes, 4096);
  parser.AdviseDontNeedRange(info, info.size_bytes + 128, 4096);

  // Oversized / out-of-bounds synthetic GgufTensorInfo must clamp safely
  // without wrapping `size_t`.
  GgufTensorInfo oversized = info;
  oversized.size_bytes = std::numeric_limits<uint64_t>::max();
  parser.AdviseWillNeedRange(oversized, 0, 4096);
  parser.AdviseDontNeedRange(oversized, std::numeric_limits<size_t>::max() - 16,
                             32);
  parser.AdviseDontNeed(oversized);

  GgufTensorInfo oob_offset = info;
  oob_offset.offset = std::numeric_limits<uint64_t>::max() - 8;
  parser.AdviseWillNeedRange(oob_offset, 0, 4096);
  parser.AdviseDontNeedRange(oob_offset, 0, 4096);

  // Mapping remains intact and readable after all advise calls.
  auto span_or = parser.GetTensorData("t");
  ASSERT_TRUE(span_or.ok());
  ASSERT_EQ(span_or->size(), 16384 * sizeof(float));
  EXPECT_EQ((*span_or)[0], 0x5A);
  EXPECT_EQ((*span_or)[span_or->size() - 1], 0x5A);
}

}  // namespace
}  // namespace tensor
}  // namespace litert
