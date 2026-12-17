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

#include "tensor/examples/gemma4/helpers/quantized_embedding.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/internal/type_id.h"
#include "tensor/tensor.h"
#include "tensor/utils/matchers.h"

// The sparse mapping tests need `mmap` and a 64-bit address space.
#if !defined(_WIN32) && SIZE_MAX > UINT32_MAX
#include <sys/mman.h>
#endif  // !defined(_WIN32) && SIZE_MAX > UINT32_MAX

namespace litert::tensor::examples::gemma4 {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::HasSubstr;
using ::testing::Not;
using ::testing::Pointwise;

MATCHER_P(FloatNearMatcher, tol, "") {
  return std::abs(std::get<0>(arg) - std::get<1>(arg)) <= tol;
}

TEST(QuantizedEmbeddingTest, Fp32Lookup) {
  // Vocab size = 4, Embedding dim = 4
  const std::vector<float> data = {
      1.0f,  2.0f,  3.0f,  4.0f,   // row 0
      5.0f,  6.0f,  7.0f,  8.0f,   // row 1
      9.0f,  10.0f, 11.0f, 12.0f,  // row 2
      13.0f, 14.0f, 15.0f, 16.0f   // row 3
  };

  TensorHandle tensor({.name = "emb",
                       .type = Type::kFP32,
                       .shape = {4, 4},
                       .buffer = std::make_shared<SpanCpuBuffer>(data)});

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GemmaEmbeddingTable> table,
                                  GemmaEmbeddingTable::Create(tensor));

  EXPECT_EQ(table->VocabSize(), 4);
  EXPECT_EQ(table->EmbeddingDim(), 4);

  std::vector<int32_t> tokens = {2, 0};
  std::vector<float> output(tokens.size() * 4);
  ASSERT_THAT(table->Lookup(tokens, absl::MakeSpan(output)), IsOk());
  EXPECT_THAT(output, Pointwise(FloatNearMatcher(1e-5f),
                                {
                                    9.0f, 10.0f, 11.0f, 12.0f,  // row 2
                                    1.0f, 2.0f, 3.0f, 4.0f      // row 0
                                }));
}

TEST(QuantizedEmbeddingTest, Int8PerChannelLookup) {
  // Vocab size = 2, Embedding dim = 4
  const std::vector<int8_t> data = {
      10, -20, 30, -40,  // row 0
      5,  -10, 15, -20   // row 1
  };
  std::vector<float> scales = {0.1f, 0.5f};
  std::vector<int64_t> zero_points = {0, 0};

  TensorHandle tensor(
      {.name = "emb_i8",
       .type = Type::kI8,
       .shape = {2, 4},
       .buffer = std::make_shared<SpanCpuBuffer>(data),
       .quantization = std::make_shared<PerChannelAffineQuantization>(
           scales, zero_points, /*quantized_dimension=*/0)});

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GemmaEmbeddingTable> table,
                                  GemmaEmbeddingTable::Create(tensor));

  std::vector<int32_t> tokens = {1, 0};
  std::vector<float> output(tokens.size() * 4);
  ASSERT_THAT(table->Lookup(tokens, absl::MakeSpan(output)), IsOk());
  EXPECT_THAT(output, Pointwise(FloatNearMatcher(1e-5f),
                                {
                                    2.5f, -5.0f, 7.5f, -10.0f,  // row 1 * 0.5
                                    1.0f, -2.0f, 3.0f, -4.0f    // row 0 * 0.1
                                }));
}

TEST(QuantizedEmbeddingTest, Int4PerChannelUsesLogicalShape) {
  // Each logical row has four elements.
  const std::vector<int4_t> packed_bytes = {{1, 2}, {3, 4}, {5, 6}, {7, 8}};
  TensorHandle tensor(
      {.name = "emb_i4_per_channel",
       .type = Type::kI4,
       .shape = {2, 4},
       .buffer = std::make_shared<SpanCpuBuffer>(packed_bytes),
       .quantization = std::make_shared<PerChannelAffineQuantization>(
           std::vector<float>{1.0f, 2.0f}, std::vector<int64_t>{0},
           /*quantized_dimension=*/0)});

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GemmaEmbeddingTable> table,
                                  GemmaEmbeddingTable::Create(tensor));

  EXPECT_EQ(table->VocabSize(), 2);
  ASSERT_EQ(table->EmbeddingDim(), 4);
  EXPECT_THAT(table->Lookup(/*token_id=*/1),
              IsOkAndHolds(ElementsAre(10.0f, 12.0f, 14.0f, -16.0f)));

  const std::vector<int32_t> tokens = {1, 0};
  std::vector<float> output(tokens.size() * 4);
  ASSERT_THAT(table->Lookup(tokens, absl::MakeSpan(output)), IsOk());
  EXPECT_THAT(output,
              ElementsAre(10.0f, 12.0f, 14.0f, -16.0f, 1.0f, 2.0f, 3.0f, 4.0f));
}

TEST(QuantizedEmbeddingTest, Int4EmbeddingDimNotMultipleOfTwoIsRejected) {
  // Three 4-bit elements per row cannot be byte aligned, so consecutive rows
  // would straddle a byte boundary.
  const std::vector<int4_t> packed_bytes = {{1, 2}, {3, 4}, {5, 6}, {7, 8}};
  TensorHandle tensor(
      {.name = "emb_i4_odd",
       .type = Type::kI4,
       .shape = {2, 3},
       .buffer = std::make_shared<SpanCpuBuffer>(packed_bytes),
       .quantization = std::make_shared<PerChannelAffineQuantization>(
           std::vector<float>{1.0f, 2.0f}, std::vector<int64_t>{0},
           /*quantized_dimension=*/0)});

  EXPECT_THAT(GemmaEmbeddingTable::Create(tensor), Not(IsOk()));
  EXPECT_THAT(GemmaEmbeddingTable::Create(tensor, /*expected_emb_dim=*/3),
              Not(IsOk()));
}

TEST(QuantizedEmbeddingTest, Int4BlockwisePackedLookup) {
  // Vocab size = 2, Embedding dim = 4 (block size = 2, so 2 blocks per row)
  const std::vector<int4_t> packed_bytes = {{1, -2}, {3, -4}, {-8, 7}, {0, -1}};

  // 2 blocks per row:
  // row 0 block 0 scale = 0.5, row 0 block 1 scale = 2.0
  // row 1 block 0 scale = 1.0, row 1 block 1 scale = 0.25
  std::vector<float> scales = {0.5f, 2.0f, 1.0f, 0.25f};

  TensorHandle tensor(
      {.name = "emb_i4",
       .type = Type::kI4,
       .shape = {2, 4},
       .buffer = std::make_shared<SpanCpuBuffer>(packed_bytes),
       .quantization = std::make_shared<BlockwiseQuantization>(
           scales, /*zero_points=*/std::vector<int64_t>{0}, /*block_size=*/2,
           /*quantized_dimension=*/0)});

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GemmaEmbeddingTable> table,
                                  GemmaEmbeddingTable::Create(tensor));

  std::vector<int32_t> tokens = {0, 1};
  std::vector<float> output(tokens.size() * 4);
  ASSERT_THAT(table->Lookup(tokens, absl::MakeSpan(output)), IsOk());
  EXPECT_THAT(output, Pointwise(FloatNearMatcher(1e-5f),
                                {// row 0: [1*0.5, -2*0.5, 3*2.0, -4*2.0]
                                 0.5f, -1.0f, 6.0f, -8.0f,
                                 // row 1: [-8*1.0, 7*1.0, 0*0.25, -1*0.25]
                                 -8.0f, 7.0f, 0.0f, -0.25f}));
}

TEST(QuantizedEmbeddingTest, Bf16Lookup) {
  // Vocab size = 3, embedding dim = 4. The values are exact in BF16.
  const std::vector<bf16_t> data = {
      1.0f,  -2.0f, 0.5f,   4.0f,    // row 0
      -1.5f, 3.0f,  -0.25f, 8.0f,    // row 1
      16.0f, 0.0f,  -32.0f, 0.125f,  // row 2
  };
  TensorHandle tensor({.name = "emb_bf16",
                       .type = Type::kBF16,
                       .shape = {3, 4},
                       .buffer = std::make_shared<SpanCpuBuffer>(data)});

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<GemmaEmbeddingTable> table,
      GemmaEmbeddingTable::Create(tensor, /*expected_emb_dim=*/4));
  EXPECT_EQ(table->VocabSize(), 3);
  EXPECT_EQ(table->EmbeddingDim(), 4);

  const std::vector<int32_t> tokens = {2, 0};
  std::vector<float> output(tokens.size() * 4);
  ASSERT_THAT(table->Lookup(tokens, absl::MakeSpan(output)), IsOk());
  EXPECT_THAT(output, ElementsAre(16.0f, 0.0f, -32.0f, 0.125f,  // row 2
                                  1.0f, -2.0f, 0.5f, 4.0f));    // row 0

  EXPECT_THAT(table->Lookup(/*token_id=*/1),
              IsOkAndHolds(ElementsAre(-1.5f, 3.0f, -0.25f, 8.0f)));

  std::vector<float> row(4);
  ASSERT_THAT(table->LookupInto(/*token_id=*/1, absl::MakeSpan(row)), IsOk());
  EXPECT_THAT(row, ElementsAre(-1.5f, 3.0f, -0.25f, 8.0f));
}

TEST(QuantizedEmbeddingTest, TruncatedBf16BufferIsRejected) {
  const std::vector<bf16_t> data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f};
  TensorHandle tensor({.name = "emb_bf16_truncated",
                       .type = Type::kBF16,
                       .shape = {2, 4},
                       .buffer = std::make_shared<SpanCpuBuffer>(data)});

  EXPECT_THAT(GemmaEmbeddingTable::Create(tensor),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("holds 14 bytes, expected 16")));
}

TEST(QuantizedEmbeddingTest, Bf16OutOfRangeTokensUseRowZero) {
  const std::vector<bf16_t> data = {1.0f, 2.0f, 3.0f, 4.0f};
  TensorHandle tensor({.name = "emb_bf16",
                       .type = Type::kBF16,
                       .shape = {2, 2},
                       .buffer = std::make_shared<SpanCpuBuffer>(data)});
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GemmaEmbeddingTable> table,
                                  GemmaEmbeddingTable::Create(tensor));

  EXPECT_THAT(table->Lookup(/*token_id=*/-1),
              IsOkAndHolds(ElementsAre(1.0f, 2.0f)));
  EXPECT_THAT(table->Lookup(/*token_id=*/2),
              IsOkAndHolds(ElementsAre(1.0f, 2.0f)));
  std::vector<float> output(2 * 2);
  ASSERT_THAT(table->Lookup({7, 1}, absl::MakeSpan(output)), IsOk());
  EXPECT_THAT(output, ElementsAre(1.0f, 2.0f, 3.0f, 4.0f));
}

TEST(QuantizedEmbeddingTest, Bf16SpecialValuesAreConverted) {
  constexpr float kInf = std::numeric_limits<float>::infinity();
  const std::vector<bf16_t> data = {kInf, -kInf, -0.0f, 65280.0f};
  TensorHandle tensor({.name = "emb_bf16",
                       .type = Type::kBF16,
                       .shape = {1, 4},
                       .buffer = std::make_shared<SpanCpuBuffer>(data)});
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GemmaEmbeddingTable> table,
                                  GemmaEmbeddingTable::Create(tensor));

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(LockedBufferSpan<const float> row,
                                  table->Lookup(/*token_id=*/0));
  ASSERT_EQ(row.size(), 4);
  EXPECT_EQ(row.data()[0], kInf);
  EXPECT_EQ(row.data()[1], -kInf);
  EXPECT_EQ(row.data()[2], 0.0f);
  EXPECT_TRUE(std::signbit(row.data()[2]));
  EXPECT_EQ(row.data()[3], 65280.0f);
}

TEST(QuantizedEmbeddingTest, Bf16ExpectedEmbeddingDimMismatchIsRejected) {
  const std::vector<bf16_t> data = {1.0f, 2.0f, 3.0f, 4.0f,
                                    5.0f, 6.0f, 7.0f, 8.0f};
  TensorHandle tensor({.name = "emb_bf16",
                       .type = Type::kBF16,
                       .shape = {2, 4},
                       .buffer = std::make_shared<SpanCpuBuffer>(data)});

  EXPECT_THAT(GemmaEmbeddingTable::Create(tensor, /*expected_emb_dim=*/8),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("has 4 columns, expected 8")));
}

TEST(QuantizedEmbeddingTest, UnsupportedUnquantizedTypeIsRejected) {
  const std::vector<fp16_t> data = {1.0f, 2.0f, 3.0f, 4.0f};
  TensorHandle tensor({.name = "emb_fp16",
                       .type = Type::kFP16,
                       .shape = {2, 2},
                       .buffer = std::make_shared<SpanCpuBuffer>(data)});

  EXPECT_THAT(GemmaEmbeddingTable::Create(tensor),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("must be FP32 or BF16, got FP16")));
}

TEST(QuantizedEmbeddingTest, LookupSingleTokenFp32) {
  const std::vector<float> data = {
      1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f,
  };
  TensorHandle tensor({.name = "emb",
                       .type = Type::kFP32,
                       .shape = {2, 4},
                       .buffer = std::make_shared<SpanCpuBuffer>(data)});

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GemmaEmbeddingTable> table,
                                  GemmaEmbeddingTable::Create(tensor));

  EXPECT_THAT(table->Lookup(/*token_id=*/1),
              IsOkAndHolds(Pointwise(FloatNearMatcher(1e-5f),
                                     {5.0f, 6.0f, 7.0f, 8.0f})));
}

TEST(QuantizedEmbeddingTest, LookupSingleTokenInt4) {
  const std::vector<int4_t> packed_bytes = {{1, -2}, {3, -4}, {-8, 7}, {0, -1}};
  std::vector<float> scales = {0.5f, 2.0f, 1.0f, 0.25f};

  TensorHandle tensor(
      {.name = "emb_i4",
       .type = Type::kI4,
       .shape = {2, 4},
       .buffer = std::make_shared<SpanCpuBuffer>(packed_bytes),
       .quantization = std::make_shared<BlockwiseQuantization>(
           scales, /*zero_points=*/std::vector<int64_t>{0}, /*block_size=*/2,
           /*quantized_dimension=*/0)});

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GemmaEmbeddingTable> table,
                                  GemmaEmbeddingTable::Create(tensor));
  EXPECT_THAT(table->Lookup(/*token_id=*/0),
              IsOkAndHolds(Pointwise(FloatNearMatcher(1e-5f),
                                     {0.5f, -1.0f, 6.0f, -8.0f})));
}

TEST(QuantizedEmbeddingTest, LookupIntoFp32) {
  const std::vector<float> data = {
      1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f,
  };
  TensorHandle tensor({.name = "emb",
                       .type = Type::kFP32,
                       .shape = {2, 4},
                       .buffer = std::make_shared<SpanCpuBuffer>(data)});

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GemmaEmbeddingTable> table,
                                  GemmaEmbeddingTable::Create(tensor));

  std::vector<float> row(4);
  ASSERT_THAT(table->LookupInto(/*token_id=*/1, absl::MakeSpan(row)), IsOk());
  EXPECT_THAT(row, ElementsAre(5.0f, 6.0f, 7.0f, 8.0f));
  // Out of range tokens use token 0, like `Lookup`.
  ASSERT_THAT(table->LookupInto(/*token_id=*/2, absl::MakeSpan(row)), IsOk());
  EXPECT_THAT(row, ElementsAre(1.0f, 2.0f, 3.0f, 4.0f));
}

TEST(QuantizedEmbeddingTest, LookupIntoTooSmallOutputIsRejected) {
  const std::vector<int4_t> packed_bytes = {{1, -2}, {3, -4}, {-8, 7}, {0, -1}};
  TensorHandle tensor(
      {.name = "emb_i4",
       .type = Type::kI4,
       .shape = {2, 4},
       .buffer = std::make_shared<SpanCpuBuffer>(packed_bytes),
       .quantization = std::make_shared<BlockwiseQuantization>(
           std::vector<float>{0.5f, 2.0f, 1.0f, 0.25f},
           /*zero_points=*/std::vector<int64_t>{0}, /*block_size=*/2,
           /*quantized_dimension=*/0)});
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GemmaEmbeddingTable> table,
                                  GemmaEmbeddingTable::Create(tensor));

  std::vector<float> row(3);
  EXPECT_THAT(table->LookupInto(/*token_id=*/0, absl::MakeSpan(row)),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("holds 3 values, expected at least 4")));
}

// Packs `values` (each in the range of `type`) `8 / BitSize(type)` per byte, in
// little-endian order.
std::vector<uint8_t> PackValues(const std::vector<int>& values,
                                const Type type) {
  const int bits = BitSize(type);
  const int fields_per_byte = 8 / bits;
  std::vector<uint8_t> packed(
      (values.size() + fields_per_byte - 1) / fields_per_byte, 0);
  for (size_t i = 0; i < values.size(); ++i) {
    const uint32_t mask = (1u << bits) - 1;
    const uint32_t field = static_cast<uint32_t>(values[i]) & mask;
    packed[i / fields_per_byte] |= field << (i % fields_per_byte * bits);
  }
  return packed;
}

struct DequantizationCase {
  Type type;
  // 0 for per-channel quantization.
  int block_size;
};

class QuantizedLookupMatchesReferenceTest
    : public testing::TestWithParam<DequantizationCase> {};

// Checks every row against a straightforward dequantization, including blocks
// that start and end in the middle of a byte.
TEST_P(QuantizedLookupMatchesReferenceTest, AllRows) {
  const auto [type, block_size] = GetParam();
  constexpr int kVocabSize = 5;
  constexpr int kEmbDim = 48;
  const bool is_signed = type != Type::kU4;
  const int bits = BitSize(type);
  const int min_value = is_signed ? -(1 << (bits - 1)) : 0;
  const int num_values = 1 << bits;

  std::vector<int> values(kVocabSize * kEmbDim);
  for (size_t i = 0; i < values.size(); ++i) {
    values[i] = min_value + static_cast<int>((i * 7 + i / 5) % num_values);
  }
  const int blocks_per_row = block_size == 0 ? 1 : kEmbDim / block_size;
  const int num_blocks = kVocabSize * blocks_per_row;
  std::vector<float> scales(num_blocks);
  std::vector<int64_t> zero_points(num_blocks);
  for (int b = 0; b < num_blocks; ++b) {
    scales[b] = 0.25f + 0.125f * (b % 7);
    zero_points[b] = min_value + (b * 3) % num_values;
  }
  std::shared_ptr<Quantization> quantization;
  if (block_size == 0) {
    quantization = std::make_shared<PerChannelAffineQuantization>(
        scales, zero_points, /*quantized_dimension=*/0);
  } else {
    quantization = std::make_shared<BlockwiseQuantization>(
        scales, zero_points, block_size, /*quantized_dimension=*/0);
  }
  const std::vector<uint8_t> data = PackValues(values, type);
  TensorHandle tensor({.name = "emb",
                       .type = type,
                       .shape = {kVocabSize, kEmbDim},
                       .buffer = std::make_shared<SpanCpuBuffer>(data),
                       .quantization = quantization});
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GemmaEmbeddingTable> table,
                                  GemmaEmbeddingTable::Create(tensor));

  std::vector<int32_t> tokens(kVocabSize);
  std::iota(tokens.begin(), tokens.end(), 0);
  std::vector<float> batch(kVocabSize * kEmbDim);
  ASSERT_THAT(table->Lookup(tokens, absl::MakeSpan(batch)), IsOk());
  std::vector<float> row(kEmbDim);
  for (int r = 0; r < kVocabSize; ++r) {
    SCOPED_TRACE(absl::StrCat("row ", r));
    std::vector<float> expected(kEmbDim);
    for (int c = 0; c < kEmbDim; ++c) {
      const int b = r * blocks_per_row + c / (kEmbDim / blocks_per_row);
      expected[c] =
          (static_cast<float>(values[r * kEmbDim + c]) -
           static_cast<float>(zero_points[b])) *
          scales[b];
    }
    ASSERT_THAT(table->LookupInto(r, absl::MakeSpan(row)), IsOk());
    EXPECT_THAT(row, ElementsAreArray(expected));
    EXPECT_THAT(absl::MakeConstSpan(batch).subspan(r * kEmbDim, kEmbDim),
                ElementsAreArray(expected));
  }
}

INSTANTIATE_TEST_SUITE_P(
    AllTypes, QuantizedLookupMatchesReferenceTest,
    testing::Values(
        DequantizationCase{Type::kI2, 0}, DequantizationCase{Type::kI2, 1},
        DequantizationCase{Type::kI2, 3}, DequantizationCase{Type::kI2, 6},
        DequantizationCase{Type::kI2, 16}, DequantizationCase{Type::kI4, 0},
        DequantizationCase{Type::kI4, 1}, DequantizationCase{Type::kI4, 3},
        DequantizationCase{Type::kI4, 16}, DequantizationCase{Type::kU4, 0},
        DequantizationCase{Type::kU4, 3}, DequantizationCase{Type::kU4, 24},
        DequantizationCase{Type::kI8, 0}, DequantizationCase{Type::kI8, 3},
        DequantizationCase{Type::kI8, 48}));

#if !defined(_WIN32) && SIZE_MAX > UINT32_MAX
// Reserves `bytes` of zero-initialized virtual memory. Only the pages that are
// written to are backed by physical memory.
class SparseMapping {
 public:
  explicit SparseMapping(size_t bytes) : bytes_(bytes) {
    int flags = MAP_PRIVATE | MAP_ANONYMOUS;
#ifdef MAP_NORESERVE
    flags |= MAP_NORESERVE;
#endif
    void* data = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, flags, -1, 0);
    data_ = data == MAP_FAILED ? nullptr : data;
  }
  SparseMapping(const SparseMapping&) = delete;
  SparseMapping& operator=(const SparseMapping&) = delete;
  ~SparseMapping() {
    if (data_ != nullptr) {
      munmap(data_, bytes_);
    }
  }

  void* data() { return data_; }
  size_t bytes() const { return bytes_; }

 private:
  size_t bytes_ = 0;
  void* data_ = nullptr;
};

TEST(QuantizedEmbeddingTest, Fp32LookupRowOffsetDoesNotOverflowInt32) {
  // Shape of the E4B per-layer embedding table: 42 layers * 256 values per
  // layer. From token 199729 on, `token_id * emb_dim` overflows an `int32_t`.
  // Optimized builds usually compute that product in 64 bits anyway (the
  // overflow is undefined behavior), so a 32-bit row offset only makes this
  // test fail with -O0 or --config=ubsan, which reports the overflow.
  constexpr int kVocabSize = 262144;
  constexpr int kNumLayers = 42;
  constexpr int kPerLayerDim = 256;
  constexpr int kEmbDim = kNumLayers * kPerLayerDim;
  constexpr size_t kNumValues = size_t{kVocabSize} * kEmbDim;
  SparseMapping mapping(kNumValues * sizeof(float));
  if (mapping.data() == nullptr) {
    GTEST_SKIP() << "Can't reserve " << mapping.bytes() << " bytes.";
  }
  float* const values = static_cast<float*>(mapping.data());
  // The last token that fits, the first token that overflows, '?' and the last
  // token of the vocabulary.
  const std::vector<int32_t> tokens = {199728, 199729, 236881, kVocabSize - 1};
  for (const int32_t token : tokens) {
    float* row = values + static_cast<size_t>(token) * kEmbDim;
    row[0] = static_cast<float>(token);
    row[kEmbDim - 1] = -static_cast<float>(token);
  }
  TensorHandle tensor(
      {.name = "embed_tokens_per_layer",
       .type = Type::kFP32,
       .shape = {kVocabSize, kEmbDim},
       .buffer = std::make_shared<SpanCpuBuffer>(
           static_cast<const std::byte*>(mapping.data()), mapping.bytes())});

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GemmaEmbeddingTable> table,
                                  GemmaEmbeddingTable::Create(tensor, kEmbDim));

  for (const int32_t token : tokens) {
    SCOPED_TRACE(token);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(LockedBufferSpan<const float> row,
                                    table->Lookup(token));
    ASSERT_EQ(row.size(), kEmbDim);
    EXPECT_EQ(row.data()[0], static_cast<float>(token));
    EXPECT_EQ(row.data()[kEmbDim - 1], -static_cast<float>(token));

    std::vector<float> row_copy(kEmbDim);
    ASSERT_THAT(table->LookupInto(token, absl::MakeSpan(row_copy)), IsOk());
    EXPECT_EQ(row_copy.front(), static_cast<float>(token));
    EXPECT_EQ(row_copy.back(), -static_cast<float>(token));

    std::vector<float> batch_row(kEmbDim);
    ASSERT_THAT(table->Lookup({token}, absl::MakeSpan(batch_row)), IsOk());
    EXPECT_EQ(batch_row.front(), static_cast<float>(token));
    EXPECT_EQ(batch_row.back(), -static_cast<float>(token));
  }
}

TEST(QuantizedEmbeddingTest, Bf16LookupRowOffsetDoesNotOverflowInt32) {
  // Same shape as `Fp32LookupRowOffsetDoesNotOverflowInt32`, for BF16 tables
  // that stay in the memory mapped checkpoint.
  constexpr int kVocabSize = 262144;
  constexpr int kNumLayers = 42;
  constexpr int kPerLayerDim = 256;
  constexpr int kEmbDim = kNumLayers * kPerLayerDim;
  constexpr size_t kNumValues = size_t{kVocabSize} * kEmbDim;
  SparseMapping mapping(kNumValues * sizeof(bf16_t));
  if (mapping.data() == nullptr) {
    GTEST_SKIP() << "Can't reserve " << mapping.bytes() << " bytes.";
  }
  bf16_t* const values = static_cast<bf16_t*>(mapping.data());
  // BF16 can't hold the token IDs exactly, so rows hold their (small) index in
  // `tokens` instead.
  const std::vector<int32_t> tokens = {199728, 199729, 236881, kVocabSize - 1};
  for (size_t i = 0; i < tokens.size(); ++i) {
    bf16_t* row = values + static_cast<size_t>(tokens[i]) * kEmbDim;
    row[0] = bf16_t(static_cast<float>(i + 1));
    row[kEmbDim - 1] = bf16_t(-static_cast<float>(i + 1));
  }
  TensorHandle tensor(
      {.name = "embed_tokens_per_layer",
       .type = Type::kBF16,
       .shape = {kVocabSize, kEmbDim},
       .buffer = std::make_shared<SpanCpuBuffer>(
           static_cast<const std::byte*>(mapping.data()), mapping.bytes())});

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GemmaEmbeddingTable> table,
                                  GemmaEmbeddingTable::Create(tensor, kEmbDim));

  for (size_t i = 0; i < tokens.size(); ++i) {
    SCOPED_TRACE(tokens[i]);
    const float marker = static_cast<float>(i + 1);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(LockedBufferSpan<const float> row,
                                    table->Lookup(tokens[i]));
    ASSERT_EQ(row.size(), kEmbDim);
    EXPECT_EQ(row.data()[0], marker);
    EXPECT_EQ(row.data()[kEmbDim - 1], -marker);

    std::vector<float> batch_row(kEmbDim);
    ASSERT_THAT(table->Lookup({tokens[i]}, absl::MakeSpan(batch_row)), IsOk());
    EXPECT_EQ(batch_row.front(), marker);
    EXPECT_EQ(batch_row.back(), -marker);
  }
}
#endif  // !defined(_WIN32) && SIZE_MAX > UINT32_MAX

TEST(QuantizedEmbeddingTest, Int4BlockwisePhysicalHalvedShapeAutoDeduce) {
  // Physical packed shape = {2, 2} (2 rows, 2 bytes per row = 4 4-bit elements
  // per row)
  const std::vector<int4_t> packed_bytes = {{1, -2}, {3, -4}, {-8, 7}, {0, -1}};

  // 2 blocks per row (block_size = 2, logical dim = 4):
  std::vector<float> scales = {0.5f, 2.0f, 1.0f, 0.25f};
  auto quant = std::make_shared<BlockwiseQuantization>(
      scales, std::vector<int64_t>{0}, /*block_size=*/2,
      /*quantized_dimension=*/0);

  // Tensor shape is physical {2, 2}
  TensorHandle tensor({.name = "emb_i4_packed",
                       .type = Type::kI4,
                       .shape = {2, 2},
                       .buffer = packed_bytes,
                       .quantization = quant});

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GemmaEmbeddingTable> table,
                                  GemmaEmbeddingTable::Create(tensor));

  // Logical embedding dimension should be auto-deduced as 4 (2 blocks *
  // block_size 2)
  EXPECT_EQ(table->EmbeddingDim(), 4);

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(LockedBufferSpan<const float> result,
                                  table->Lookup(/*token_id=*/0));
  std::vector<float> expected = {0.5f, -1.0f, 6.0f, -8.0f};
  EXPECT_THAT(result, Pointwise(FloatNearMatcher(1e-5f), expected));
}

TEST(QuantizedEmbeddingTest, Int4BlockwisePhysicalHalvedShapeWithExpectedDim) {
  // Physical packed shape = {2, 2}, explicitly passing expected_emb_dim = 4
  const std::vector<int4_t> packed_bytes = {{1, -2}, {3, -4}, {-8, 7}, {0, -1}};

  std::vector<float> scales = {0.5f, 2.0f, 1.0f, 0.25f};
  auto quant = std::make_shared<BlockwiseQuantization>(
      scales, std::vector<int64_t>{0}, /*block_size=*/2,
      /*quantized_dimension=*/0);

  TensorHandle tensor({.name = "emb_i4_packed",
                       .type = Type::kI4,
                       .shape = {2, 2},
                       .buffer = packed_bytes,
                       .quantization = quant});

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<GemmaEmbeddingTable> table,
      GemmaEmbeddingTable::Create(tensor, /*expected_emb_dim=*/4));

  EXPECT_EQ(table->EmbeddingDim(), 4);

  std::vector<int32_t> tokens = {0, 1};
  std::vector<float> output(tokens.size() * 4);
  ASSERT_THAT(table->Lookup(tokens, absl::MakeSpan(output)), IsOk());

  std::vector<float> expected = {0.5f,  -1.0f, 6.0f, -8.0f,
                                 -8.0f, 7.0f,  0.0f, -0.25f};
  EXPECT_THAT(output, Pointwise(FloatNearMatcher(1e-5f), expected));
}

TEST(QuantizedEmbeddingTest, Int8BlockwiseAsymmetricLookup) {
  const std::vector<int8_t> data = {
      10, -20, 30, -40,  // row 0
      5,  -10, 15, -20   // row 1
  };
  std::vector<float> scales = {0.1f, 0.2f, 0.5f, 1.0f};
  std::vector<int64_t> zero_points = {2, -5, 1, -2};

  TensorHandle tensor({.name = "emb_i8_bw_asym",
                       .type = Type::kI8,
                       .shape = {2, 4},
                       .buffer = std::make_shared<SpanCpuBuffer>(data),
                       .quantization = std::make_shared<BlockwiseQuantization>(
                           scales, zero_points, /*block_size=*/2,
                           /*quantized_dimension=*/0)});

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GemmaEmbeddingTable> table,
                                  GemmaEmbeddingTable::Create(tensor));

  std::vector<int32_t> tokens = {1, 0};
  std::vector<float> output(tokens.size() * 4);
  ASSERT_THAT(table->Lookup(tokens, absl::MakeSpan(output)), IsOk());
  EXPECT_THAT(output, Pointwise(FloatNearMatcher(1e-5f),
                                {// row 1: [(5-1)*0.5, (-10-1)*0.5,
                                 // (15-(-2))*1.0, (-20-(-2))*1.0]
                                 2.0f, -5.5f, 17.0f, -18.0f,
                                 // row 0: [(10-2)*0.1, (-20-2)*0.1,
                                 // (30-(-5))*0.2, (-40-(-5))*0.2]
                                 0.8f, -2.2f, 7.0f, -7.0f}));
}

TEST(QuantizedEmbeddingTest, Int4BlockwiseAsymmetricLookup) {
  const std::vector<int4_t> packed_bytes = {{1, -2}, {3, -4}, {-8, 7}, {0, -1}};
  std::vector<float> scales = {0.5f, 2.0f, 1.0f, 0.25f};
  std::vector<int64_t> zero_points = {1, -1, 2, -2};

  TensorHandle tensor({.name = "emb_i4_bw_asym",
                       .type = Type::kI4,
                       .shape = {2, 4},
                       .buffer = packed_bytes,
                       .quantization = std::make_shared<BlockwiseQuantization>(
                           scales, zero_points, /*block_size=*/2,
                           /*quantized_dimension=*/0)});

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GemmaEmbeddingTable> table,
                                  GemmaEmbeddingTable::Create(tensor));

  std::vector<int32_t> tokens = {0, 1};
  std::vector<float> output(tokens.size() * 4);
  ASSERT_THAT(table->Lookup(tokens, absl::MakeSpan(output)), IsOk());
  EXPECT_THAT(output, Pointwise(FloatNearMatcher(1e-5f),
                                {// row 0: [(1-1)*0.5, (-2-1)*0.5,
                                 // (3-(-1))*2.0, (-4-(-1))*2.0]
                                 0.0f, -1.5f, 8.0f, -6.0f,
                                 // row 1: [(-8-2)*1.0, (7-2)*1.0,
                                 // (0-(-2))*0.25, (-1-(-2))*0.25]
                                 -10.0f, 5.0f, 0.5f, 0.25f}));
}

TEST(QuantizedEmbeddingTest, Int2BlockwiseAsymmetricLookup) {
  const std::vector<int2_t> packed_bytes = {{1, -2, 0, -1}, {-1, 0, 1, -2}};
  std::vector<float> scales = {0.5f, 2.0f, 1.0f, 0.25f};
  std::vector<int64_t> zero_points = {1, -1, 2, -2};

  TensorHandle tensor({.name = "emb_i2_bw_asym",
                       .type = Type::kI2,
                       .shape = {2, 4},
                       .buffer = packed_bytes,
                       .quantization = std::make_shared<BlockwiseQuantization>(
                           scales, zero_points, /*block_size=*/2,
                           /*quantized_dimension=*/0)});

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GemmaEmbeddingTable> table,
                                  GemmaEmbeddingTable::Create(tensor));

  EXPECT_EQ(table->VocabSize(), 2);
  EXPECT_EQ(table->EmbeddingDim(), 4);

  std::vector<int32_t> tokens = {0, 1};
  std::vector<float> output(tokens.size() * 4);
  ASSERT_THAT(table->Lookup(tokens, absl::MakeSpan(output)), IsOk());
  EXPECT_THAT(output, Pointwise(FloatNearMatcher(1e-5f),
                                {// row 0: [(1-1)*0.5, (-2-1)*0.5,
                                 // (0-(-1))*2.0, (-1-(-1))*2.0]
                                 0.0f, -1.5f, 2.0f, 0.0f,
                                 // row 1: [(-1-2)*1.0, (0-2)*1.0,
                                 // (1-(-2))*0.25, (-2-(-2))*0.25]
                                 -3.0f, -2.0f, 0.75f, 0.0f}));

  EXPECT_THAT(table->Lookup(/*token_id=*/1),
              IsOkAndHolds(Pointwise(FloatNearMatcher(1e-5f),
                                     {-3.0f, -2.0f, 0.75f, 0.0f})));
}

TEST(QuantizedEmbeddingTest, Int2EmbeddingDimNotMultipleOfFourIsRejected) {
  const std::vector<int2_t> packed_bytes = {{1, -2, 0, -1}, {-1, 0, 1, -2}};
  TensorHandle tensor(
      {.name = "emb_i2_odd",
       .type = Type::kI2,
       .shape = {2, 2},
       .buffer = packed_bytes,
       .quantization = std::make_shared<BlockwiseQuantization>(
           std::vector<float>{0.5f, 1.0f}, std::vector<int64_t>{0},
           /*block_size=*/2,
           /*quantized_dimension=*/0)});

  EXPECT_THAT(GemmaEmbeddingTable::Create(tensor), Not(IsOk()));
  EXPECT_THAT(GemmaEmbeddingTable::Create(tensor, /*expected_emb_dim=*/2),
              Not(IsOk()));
}

TEST(QuantizedEmbeddingTest, Uint4BlockwiseAsymmetricLookup) {
  const std::vector<uint4_t> packed_bytes = {{1, 14}, {3, 12}, {0, 15}, {8, 7}};
  std::vector<float> scales = {0.5f, 2.0f, 1.0f, 0.25f};
  std::vector<int64_t> zero_points = {8, 5, 10, 3};

  TensorHandle tensor({.name = "emb_u4_bw",
                       .type = Type::kU4,
                       .shape = {2, 4},
                       .buffer = std::make_shared<SpanCpuBuffer>(packed_bytes),
                       .quantization = std::make_shared<BlockwiseQuantization>(
                           scales, zero_points, /*block_size=*/2,
                           /*quantized_dimension=*/0)});

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GemmaEmbeddingTable> table,
                                  GemmaEmbeddingTable::Create(tensor));

  std::vector<int32_t> tokens = {0, 1};
  std::vector<float> output(tokens.size() * 4);
  ASSERT_THAT(table->Lookup(tokens, absl::MakeSpan(output)), IsOk());
  EXPECT_THAT(output, Pointwise(FloatNearMatcher(1e-5f),
                                {// row 0: [(1-8)*0.5, (14-8)*0.5,
                                 // (3-5)*2.0, (12-5)*2.0]
                                 -3.5f, 3.0f, -4.0f, 14.0f,
                                 // row 1: [(0-10)*1.0, (15-10)*1.0,
                                 // (8-3)*0.25, (7-3)*0.25]
                                 -10.0f, 5.0f, 1.25f, 1.0f}));
}

TEST(QuantizedEmbeddingTest, Uint4PerChannelLookup) {
  const std::vector<uint4_t> packed_bytes = {{9, 7}, {15, 0}, {8, 12}, {4, 10}};
  TensorHandle tensor(
      {.name = "emb_u4_per_channel",
       .type = Type::kU4,
       .shape = {2, 4},
       .buffer = std::make_shared<SpanCpuBuffer>(packed_bytes),
       .quantization = std::make_shared<PerChannelAffineQuantization>(
           std::vector<float>{0.5f, 2.0f}, std::vector<int64_t>{8},
           /*quantized_dimension=*/0)});

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GemmaEmbeddingTable> table,
                                  GemmaEmbeddingTable::Create(tensor));

  std::vector<int32_t> tokens = {0, 1};
  std::vector<float> output(tokens.size() * 4);
  ASSERT_THAT(table->Lookup(tokens, absl::MakeSpan(output)), IsOk());
  EXPECT_THAT(output, Pointwise(FloatNearMatcher(1e-5f),
                                {// row 0: [9, 7, 15, 0] - 8, times 0.5
                                 0.5f, -0.5f, 3.5f, -4.0f,
                                 // row 1: [8, 12, 4, 10] - 8, times 2.0
                                 0.0f, 8.0f, -8.0f, 4.0f}));
}

TEST(QuantizedEmbeddingTest, UnsupportedQuantizedTypeIsRejected) {
  const std::vector<int16_t> data = {1, 2, 3, 4};
  TensorHandle tensor(
      {.name = "emb_i16",
       .type = Type::kI16,
       .shape = {2, 2},
       .buffer = std::make_shared<SpanCpuBuffer>(data),
       .quantization = std::make_shared<PerChannelAffineQuantization>(
           std::vector<float>{1.0f, 2.0f}, std::vector<int64_t>{0},
           /*quantized_dimension=*/0)});

  EXPECT_THAT(GemmaEmbeddingTable::Create(tensor),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Unsupported quantized embedding")));
}

TEST(QuantizedEmbeddingTest, QuantizedDimensionOtherThanRowsIsRejected) {
  const std::vector<int8_t> data = {1, 2, 3, 4, 5, 6, 7, 8};
  TensorHandle per_channel(
      {.name = "emb_i8_axis1",
       .type = Type::kI8,
       .shape = {2, 4},
       .buffer = std::make_shared<SpanCpuBuffer>(data),
       .quantization = std::make_shared<PerChannelAffineQuantization>(
           std::vector<float>{1.0f, 1.0f, 1.0f, 1.0f}, std::vector<int64_t>{0},
           /*quantized_dimension=*/1)});
  EXPECT_THAT(GemmaEmbeddingTable::Create(per_channel),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("dimension 0")));

  TensorHandle blockwise(
      {.name = "emb_i8_bw_axis1",
       .type = Type::kI8,
       .shape = {2, 4},
       .buffer = std::make_shared<SpanCpuBuffer>(data),
       .quantization = std::make_shared<BlockwiseQuantization>(
           std::vector<float>{1.0f, 1.0f, 1.0f, 1.0f}, std::vector<int64_t>{0},
           /*block_size=*/2, /*quantized_dimension=*/1)});
  EXPECT_THAT(GemmaEmbeddingTable::Create(blockwise),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("dimension 0")));
}

TEST(QuantizedEmbeddingTest, PerTensorScaleIsRejected) {
  // A single scale would be read out of bounds for every row but the first.
  const std::vector<int8_t> data = {1, 2, 3, 4, 5, 6, 7, 8};
  TensorHandle tensor(
      {.name = "emb_i8_per_tensor",
       .type = Type::kI8,
       .shape = {2, 4},
       .buffer = std::make_shared<SpanCpuBuffer>(data),
       .quantization = std::make_shared<PerChannelAffineQuantization>(
           std::vector<float>{0.5f}, std::vector<int64_t>{0},
           /*quantized_dimension=*/0)});

  EXPECT_THAT(GemmaEmbeddingTable::Create(tensor),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected 2 embedding table scales, got 1")));
}

TEST(QuantizedEmbeddingTest, BlockwiseScaleCountMismatchIsRejected) {
  const std::vector<int4_t> packed_bytes = {{1, -2}, {3, -4}, {-8, 7}, {0, -1}};
  // 2 rows of 2 blocks need 4 scales.
  TensorHandle tensor(
      {.name = "emb_i4_bw_scales",
       .type = Type::kI4,
       .shape = {2, 4},
       .buffer = packed_bytes,
       .quantization = std::make_shared<BlockwiseQuantization>(
           std::vector<float>{0.5f, 2.0f, 1.0f}, std::vector<int64_t>{0},
           /*block_size=*/2, /*quantized_dimension=*/0)});

  EXPECT_THAT(GemmaEmbeddingTable::Create(tensor, /*expected_emb_dim=*/4),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected 4 embedding table scales, got 3")));
}

TEST(QuantizedEmbeddingTest, TruncatedQuantizedBufferIsRejected) {
  // 2 rows of 4 INT8 values need 8 bytes.
  const std::vector<int8_t> int8_data = {1, 2, 3, 4, 5, 6, 7};
  TensorHandle int8_tensor(
      {.name = "emb_i8_truncated",
       .type = Type::kI8,
       .shape = {2, 4},
       .buffer = std::make_shared<SpanCpuBuffer>(int8_data),
       .quantization = std::make_shared<PerChannelAffineQuantization>(
           std::vector<float>{1.0f, 1.0f}, std::vector<int64_t>{0},
           /*quantized_dimension=*/0)});
  EXPECT_THAT(GemmaEmbeddingTable::Create(int8_tensor),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("holds 7 bytes, expected 8")));

  // 2 rows of 4 INT4 values need 4 bytes.
  const std::vector<int4_t> int4_data = {{1, -2}, {3, -4}, {-8, 7}};
  TensorHandle int4_tensor(
      {.name = "emb_i4_truncated",
       .type = Type::kI4,
       .shape = {2, 4},
       .buffer = int4_data,
       .quantization = std::make_shared<BlockwiseQuantization>(
           std::vector<float>{0.5f, 2.0f, 1.0f, 0.25f},
           std::vector<int64_t>{0}, /*block_size=*/2,
           /*quantized_dimension=*/0)});
  EXPECT_THAT(GemmaEmbeddingTable::Create(int4_tensor),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("holds 3 bytes, expected 4")));
}

TEST(QuantizedEmbeddingTest, TruncatedFp32BufferIsRejected) {
  const std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f};
  TensorHandle tensor({.name = "emb_truncated",
                       .type = Type::kFP32,
                       .shape = {2, 4},
                       .buffer = std::make_shared<SpanCpuBuffer>(data)});

  EXPECT_THAT(GemmaEmbeddingTable::Create(tensor),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("holds 28 bytes, expected 32")));
}

TEST(QuantizedEmbeddingTest, Fp32ExpectedEmbeddingDimMismatchIsRejected) {
  const std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f,
                                   5.0f, 6.0f, 7.0f, 8.0f};
  TensorHandle tensor({.name = "emb",
                       .type = Type::kFP32,
                       .shape = {2, 4},
                       .buffer = std::make_shared<SpanCpuBuffer>(data)});

  EXPECT_THAT(GemmaEmbeddingTable::Create(tensor, /*expected_emb_dim=*/2),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("has 4 columns, expected 2")));
  EXPECT_THAT(GemmaEmbeddingTable::Create(tensor, /*expected_emb_dim=*/4),
              IsOk());
}

TEST(QuantizedEmbeddingTest, NegativeExpectedEmbeddingDimIsRejected) {
  const std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f};
  TensorHandle fp32({.name = "emb",
                     .type = Type::kFP32,
                     .shape = {2, 2},
                     .buffer = std::make_shared<SpanCpuBuffer>(data)});
  EXPECT_THAT(GemmaEmbeddingTable::Create(fp32, /*expected_emb_dim=*/-2),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("must not be negative")));

  const std::vector<int8_t> int8_data = {1, 2, 3, 4};
  TensorHandle int8_tensor(
      {.name = "emb_i8",
       .type = Type::kI8,
       .shape = {2, 2},
       .buffer = std::make_shared<SpanCpuBuffer>(int8_data),
       .quantization = std::make_shared<PerChannelAffineQuantization>(
           std::vector<float>{1.0f, 1.0f}, std::vector<int64_t>{0},
           /*quantized_dimension=*/0)});
  EXPECT_THAT(GemmaEmbeddingTable::Create(int8_tensor, /*expected_emb_dim=*/-2),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("must not be negative")));
}

TEST(QuantizedEmbeddingTest, QuantizedExpectedEmbeddingDimMismatchIsRejected) {
  // 2 rows of 8 INT8 values, read as rows of 4 would decode the wrong rows.
  const std::vector<int8_t> data(16, 1);
  TensorHandle int8_tensor(
      {.name = "emb_i8",
       .type = Type::kI8,
       .shape = {2, 8},
       .buffer = std::make_shared<SpanCpuBuffer>(data),
       .quantization = std::make_shared<PerChannelAffineQuantization>(
           std::vector<float>{1.0f, 1.0f}, std::vector<int64_t>{0},
           /*quantized_dimension=*/0)});
  EXPECT_THAT(GemmaEmbeddingTable::Create(int8_tensor, /*expected_emb_dim=*/4),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("has 8 I8 columns, expected 4")));
  // INT8 has one value per byte, so no physical shape differs from the logical
  // one.
  EXPECT_THAT(GemmaEmbeddingTable::Create(int8_tensor, /*expected_emb_dim=*/16),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(GemmaEmbeddingTable::Create(int8_tensor, /*expected_emb_dim=*/8),
              IsOk());

  // An INT4 shape of 2 x 4 holds rows of 4 values (logical shape) or rows of
  // 8 values (physical shape, here too short), never rows of 2 values.
  const std::vector<int4_t> packed_bytes = {{1, -2}, {3, -4}, {-8, 7}, {0, -1}};
  TensorHandle int4({.name = "emb_i4",
                     .type = Type::kI4,
                     .shape = {2, 4},
                     .buffer = packed_bytes,
                     .quantization =
                         std::make_shared<PerChannelAffineQuantization>(
                             std::vector<float>{1.0f, 1.0f},
                             std::vector<int64_t>{0},
                             /*quantized_dimension=*/0)});
  EXPECT_THAT(GemmaEmbeddingTable::Create(int4, /*expected_emb_dim=*/2),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("has 4 I4 columns, expected 2")));
  EXPECT_THAT(GemmaEmbeddingTable::Create(int4, /*expected_emb_dim=*/8),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("holds 4 bytes, expected 8")));
  EXPECT_THAT(GemmaEmbeddingTable::Create(int4, /*expected_emb_dim=*/4),
              IsOk());
}

TEST(QuantizedEmbeddingTest, BlockwiseAutoDeductionIgnoresInconsistentScales) {
  const std::vector<int4_t> packed_bytes = {{1, -2}, {3, -4}, {-8, 7}, {0, -1}};
  // A logical 2 x 4 shape with block size 2 needs 4 scales. 2 scales (a
  // multiple of the vocabulary size) used to shrink rows to 2 values and 3
  // scales (not a multiple) reported a misleading dimension.
  for (const std::vector<float>& scales :
       {std::vector<float>{0.5f, 2.0f}, std::vector<float>{0.5f, 2.0f, 1.0f}}) {
    SCOPED_TRACE(scales.size());
    TensorHandle tensor(
        {.name = "emb_i4_bw_scales",
         .type = Type::kI4,
         .shape = {2, 4},
         .buffer = packed_bytes,
         .quantization = std::make_shared<BlockwiseQuantization>(
             scales, std::vector<int64_t>{0}, /*block_size=*/2,
             /*quantized_dimension=*/0)});
    EXPECT_THAT(
        GemmaEmbeddingTable::Create(tensor),
        StatusIs(absl::StatusCode::kInvalidArgument,
                 HasSubstr(absl::StrCat("Expected 4 embedding table scales, "
                                        "got ",
                                        scales.size()))));
  }
}

TEST(QuantizedEmbeddingTest, Uint4EmbeddingDimNotMultipleOfTwoIsRejected) {
  const std::vector<uint4_t> packed_bytes = {{1, 14}, {3, 12}, {0, 15}};
  TensorHandle tensor({.name = "emb_u4_odd",
                       .type = Type::kU4,
                       .shape = {2, 3},
                       .buffer = std::make_shared<SpanCpuBuffer>(packed_bytes),
                       .quantization =
                           std::make_shared<PerChannelAffineQuantization>(
                               std::vector<float>{1.0f, 1.0f},
                               std::vector<int64_t>{8},
                               /*quantized_dimension=*/0)});
  EXPECT_THAT(GemmaEmbeddingTable::Create(tensor),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("U4 embedding dimension must be even")));
}

TEST(QuantizedEmbeddingTest, TruncatedSubByteBuffersAreRejected) {
  // 2 rows of 4 UINT4 values need 4 bytes.
  const std::vector<uint4_t> uint4_data = {{1, 14}, {3, 12}, {0, 15}};
  TensorHandle uint4_tensor(
      {.name = "emb_u4_truncated",
       .type = Type::kU4,
       .shape = {2, 4},
       .buffer = std::make_shared<SpanCpuBuffer>(uint4_data),
       .quantization = std::make_shared<PerChannelAffineQuantization>(
           std::vector<float>{1.0f, 1.0f}, std::vector<int64_t>{8},
           /*quantized_dimension=*/0)});
  EXPECT_THAT(GemmaEmbeddingTable::Create(uint4_tensor),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("holds 3 bytes, expected 4")));

  // 2 rows of 8 INT2 values need 4 bytes.
  const std::vector<int2_t> int2_data = {
      {1, -2, 0, -1}, {-1, 0, 1, -2}, {0, 1, -1, 0}};
  TensorHandle int2_tensor(
      {.name = "emb_i2_truncated",
       .type = Type::kI2,
       .shape = {2, 8},
       .buffer = int2_data,
       .quantization = std::make_shared<PerChannelAffineQuantization>(
           std::vector<float>{1.0f, 1.0f}, std::vector<int64_t>{0},
           /*quantized_dimension=*/0)});
  EXPECT_THAT(GemmaEmbeddingTable::Create(int2_tensor),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("holds 3 bytes, expected 4")));
}

// Reports a size without being able to lock its data, like a non-CPU buffer
// that failed to map.
class UnlockableBuffer : public Buffer {
 public:
  explicit UnlockableBuffer(size_t bytes) : bytes_(bytes) {}

  internal::TypeId GetTypeId() const override {
    return internal::TypeId::Get<UnlockableBuffer>();
  }
  bool IsA(internal::TypeId id) const override { return id == GetTypeId(); }
  absl::StatusOr<size_t> ByteSize() const override { return bytes_; }
  LockedBufferSpan<const std::byte> Lock() override {
    return LockedBufferSpan<const std::byte>::Empty();
  }

 private:
  size_t bytes_;
};

TEST(QuantizedEmbeddingTest, BufferThatFailsToLockIsRejected) {
  TensorHandle fp32({.name = "emb",
                     .type = Type::kFP32,
                     .shape = {2, 4},
                     .buffer = std::make_shared<UnlockableBuffer>(
                         2 * 4 * sizeof(float))});
  EXPECT_THAT(GemmaEmbeddingTable::Create(fp32),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("holds 0 bytes, expected 32")));

  TensorHandle int8_tensor(
      {.name = "emb_i8",
       .type = Type::kI8,
       .shape = {2, 4},
       .buffer = std::make_shared<UnlockableBuffer>(8),
       .quantization = std::make_shared<PerChannelAffineQuantization>(
           std::vector<float>{1.0f, 1.0f}, std::vector<int64_t>{0},
           /*quantized_dimension=*/0)});
  EXPECT_THAT(GemmaEmbeddingTable::Create(int8_tensor),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("holds 0 bytes, expected 8")));
}

TEST(QuantizedEmbeddingTest, TableOutlivesReplacedTensorBuffer) {
  auto data = std::make_shared<std::vector<float>>(
      std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f});
  // The buffer owns the data, so replacing it in the tensor frees the data
  // unless the table keeps the buffer alive.
  class OwningSpanBuffer : public SpanCpuBuffer {
   public:
    explicit OwningSpanBuffer(std::shared_ptr<std::vector<float>> data)
        : SpanCpuBuffer(*data), owned_data_(std::move(data)) {}

   private:
    std::shared_ptr<std::vector<float>> owned_data_;
  };
  TensorHandle tensor({.name = "emb",
                       .type = Type::kFP32,
                       .shape = {2, 2},
                       .buffer = std::make_shared<OwningSpanBuffer>(data)});
  data.reset();
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GemmaEmbeddingTable> table,
                                  GemmaEmbeddingTable::Create(tensor));

  const std::vector<float> other = {5.0f, 6.0f, 7.0f, 8.0f};
  tensor.SetBuffer(std::make_shared<SpanCpuBuffer>(other));
  EXPECT_THAT(table->Lookup(/*token_id=*/1),
              IsOkAndHolds(ElementsAre(3.0f, 4.0f)));
}

TEST(QuantizedEmbeddingTest, BlockwiseTableRematerializesAfterEviction) {
  const std::vector<int8_t> data = {1, 2, 3, 4, 5, 6, 7, 8};
  bool fail_materialize = false;
  auto quant = BlockwiseQuantization::CreateLazily(
      /*block_size=*/2, /*quantized_dimension=*/0, /*num_blocks=*/4,
      [&]() -> BlockwiseQuantization::MaterializedBlockwiseParams {
        if (fail_materialize) {
          return {};
        }
        return {.scales = {0.5f, 1.0f, 2.0f, 4.0f},
                .float_zero_points = {1.0f, 0.0f, 1.0f, 3.0f}};
      },
      {.zero_points = BlockwiseQuantization::ZeroPointPresence::kMayHaveFloat});
  TensorHandle tensor({.name = "emb_i8_lazy_bw",
                       .type = Type::kI8,
                       .shape = {2, 4},
                       .buffer = std::make_shared<SpanCpuBuffer>(data),
                       .quantization = quant});
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GemmaEmbeddingTable> table,
                                  GemmaEmbeddingTable::Create(tensor));
  EXPECT_THAT(table->Lookup(/*token_id=*/1),
              IsOkAndHolds(ElementsAre(8.0f, 10.0f, 16.0f, 20.0f)));

  quant->ReleaseMaterializedData();
  EXPECT_THAT(table->Lookup(/*token_id=*/1),
              IsOkAndHolds(ElementsAre(8.0f, 10.0f, 16.0f, 20.0f)));

  fail_materialize = true;
  quant->ReleaseMaterializedData();
  EXPECT_THAT(table->Lookup(/*token_id=*/1),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST(QuantizedEmbeddingTest, QuantizationParametersAreSharedWithTheTensor) {
  const std::vector<int8_t> data = {1, 2, 3, 4};
  auto quant = std::make_shared<PerChannelAffineQuantization>(
      std::vector<float>{1.0f, 2.0f}, std::vector<int64_t>{0},
      /*quantized_dimension=*/0);
  TensorHandle tensor({.name = "emb_i8",
                       .type = Type::kI8,
                       .shape = {2, 2},
                       .buffer = std::make_shared<SpanCpuBuffer>(data),
                       .quantization = quant});
  const int64_t use_count_before = quant.use_count();
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<GemmaEmbeddingTable> table,
                                  GemmaEmbeddingTable::Create(tensor));
  // The table references the tensor's scales instead of copying them.
  EXPECT_GT(quant.use_count(), use_count_before);
  EXPECT_THAT(table->Lookup(/*token_id=*/1),
              IsOkAndHolds(ElementsAre(6.0f, 8.0f)));
}

}  // namespace
}  // namespace litert::tensor::examples::gemma4
