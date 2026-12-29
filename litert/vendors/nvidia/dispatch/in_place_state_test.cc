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

#include "litert/vendors/nvidia/dispatch/in_place_state.h"

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "litert/vendors/nvidia/cache_layout.h"

namespace litert::nvidia {
namespace {

using Ranges = std::vector<std::pair<void*, size_t>>;

// The compiler's mark: the engine's name of an output and the input it is
// written in place of.
TEST(InPlaceStateNameTest, MarkNamesTheInput) {
  const std::string name = InPlaceStateOutputName("output_7_tensor_123", 41);
  EXPECT_EQ(name, "output_7_tensor_123__litert_in_place_of_41");
  EXPECT_EQ(InPlaceStateInput(name), 41);
  EXPECT_EQ(InPlaceStateInput(InPlaceStateOutputName("output_0_tensor_5", 0)),
            0);
  EXPECT_EQ(InPlaceStateInput(InPlaceStateOutputName("o", 999999)), 999999);
  // The mark is no layout suffix, and a layout suffix no mark.
  EXPECT_FALSE(IsTransposedValueCacheTensor(name));
  EXPECT_EQ(InPlaceStateInput(std::string("output_1_tensor_9") +
                              kTransposedValueCacheSuffix),
            -1);
}

TEST(InPlaceStateNameTest, TransposedValueCacheCanAlsoBeMarkedInPlace) {
  const std::string transposed =
      std::string("output_5_tensor_42") + kTransposedValueCacheSuffix;
  EXPECT_TRUE(IsTransposedValueCacheTensor(transposed));
  EXPECT_EQ(InPlaceStateInput(transposed), -1);

  const std::string both = InPlaceStateOutputName(transposed, 11);
  EXPECT_EQ(both,
            "output_5_tensor_42__litert_value_cache_sd__litert_in_place_of_11");
  EXPECT_TRUE(IsTransposedValueCacheTensor(both));
  EXPECT_EQ(InPlaceStateInput(both), 11);

  const std::string zero =
      InPlaceStateOutputName(kTransposedValueCacheSuffix, 0);
  EXPECT_TRUE(IsTransposedValueCacheTensor(zero));
  EXPECT_EQ(InPlaceStateInput(zero), 0);

  const std::string max_index = InPlaceStateOutputName(transposed, 999999);
  EXPECT_TRUE(IsTransposedValueCacheTensor(max_index));
  EXPECT_EQ(InPlaceStateInput(max_index), 999999);

  // Malformed trailing in-place marks are not stripped, so neither predicate
  // treats them as a valid doubly-marked output.
  for (const char* bad : {
           "output_5__litert_value_cache_sd__litert_in_place_of_",
           "output_5__litert_value_cache_sd__litert_in_place_of_4x",
           "output_5__litert_value_cache_sd__litert_in_place_of_04",
           "output_5__litert_value_cache_sd__litert_in_place_of_-1",
           "output_5__litert_value_cache_sd__litert_in_place_of_1234567",
       }) {
    EXPECT_EQ(InPlaceStateInput(bad), -1) << bad;
    EXPECT_FALSE(IsTransposedValueCacheTensor(bad)) << bad;
  }

  // Two in-place marks only strip the final one, leaving the first mark
  // instead of the layout suffix.
  const std::string nested =
      "o__litert_value_cache_sd__litert_in_place_of_3__litert_in_place_of_12";
  EXPECT_EQ(InPlaceStateInput(nested), 12);
  EXPECT_FALSE(IsTransposedValueCacheTensor(nested));

  // Reversed order: the in-place mark must end the name.
  const std::string reversed = std::string(InPlaceStateOutputName("o", 11)) +
                               kTransposedValueCacheSuffix;
  EXPECT_EQ(InPlaceStateInput(reversed), -1);
  EXPECT_TRUE(IsTransposedValueCacheTensor(reversed));
}

TEST(InPlaceStateNameTest, OtherNamesHaveNoMark) {
  EXPECT_EQ(InPlaceStateInput(""), -1);
  EXPECT_EQ(InPlaceStateInput("output_7_tensor_123"), -1);
  EXPECT_EQ(InPlaceStateInput("output_7_tensor_123_41"), -1);
  // The mark ends the name, as an index in decimal.
  EXPECT_EQ(InPlaceStateInput("output_7__litert_in_place_of_"), -1);
  EXPECT_EQ(InPlaceStateInput("output_7__litert_in_place_of_4x"), -1);
  EXPECT_EQ(InPlaceStateInput("output_7__litert_in_place_of_-4"), -1);
  EXPECT_EQ(InPlaceStateInput("output_7__litert_in_place_of_04"), -1);
  EXPECT_EQ(InPlaceStateInput("output_7__litert_in_place_of_4_slot1"), -1);
  EXPECT_EQ(InPlaceStateInput("output_7__litert_in_place_of_1234567"), -1);
  // The last mark of a name counts.
  EXPECT_EQ(InPlaceStateInput("o__litert_in_place_of_3__litert_in_place_of_12"),
            12);
}

// Three inputs in one allocation: [0, 64), [64, 192) and [256, 512).
class BoundInPlaceTest : public testing::Test {
 protected:
  char memory_[1024] = {};
  Ranges inputs_ = {{memory_, 64}, {memory_ + 64, 128}, {memory_ + 256, 256}};
};

TEST_F(BoundInPlaceTest, TheMarkedInputsWholeBuffer) {
  EXPECT_TRUE(BoundInPlaceOfInput(inputs_, 0, memory_, 64));
  EXPECT_TRUE(BoundInPlaceOfInput(inputs_, 1, memory_ + 64, 128));
  EXPECT_TRUE(BoundInPlaceOfInput(inputs_, 2, memory_ + 256, 256));
}

TEST_F(BoundInPlaceTest, NotWithoutAMark) {
  EXPECT_FALSE(BoundInPlaceOfInput(inputs_, -1, memory_, 64));
  EXPECT_FALSE(BoundInPlaceOfInput(inputs_, 3, memory_, 64));
  EXPECT_FALSE(BoundInPlaceOfInput({}, 0, memory_, 64));
}

TEST_F(BoundInPlaceTest, NotInAnotherInputsBuffer) {
  // The buffer of input 0, for an output marked as an update of input 1.
  EXPECT_FALSE(BoundInPlaceOfInput(inputs_, 1, memory_, 64));
  // A buffer of its own.
  EXPECT_FALSE(BoundInPlaceOfInput(inputs_, 1, memory_ + 600, 128));
  EXPECT_FALSE(BoundInPlaceOfInput(inputs_, 1, nullptr, 128));
}

TEST_F(BoundInPlaceTest, NotPartOfTheBufferOrMoreThanIt) {
  EXPECT_FALSE(BoundInPlaceOfInput(inputs_, 2, memory_ + 256, 128));
  EXPECT_FALSE(BoundInPlaceOfInput(inputs_, 2, memory_ + 256, 257));
  EXPECT_FALSE(BoundInPlaceOfInput(inputs_, 2, memory_ + 260, 252));
  EXPECT_FALSE(BoundInPlaceOfInput(inputs_, 2, memory_ + 256, 0));
}

TEST_F(BoundInPlaceTest, NotWhereAnotherInputSharesTheBuffer) {
  // The same buffer as a second input.
  Ranges twice = inputs_;
  twice.push_back(inputs_[1]);
  EXPECT_FALSE(BoundInPlaceOfInput(twice, 1, memory_ + 64, 128));
  EXPECT_FALSE(BoundInPlaceOfInput(twice, 3, memory_ + 64, 128));
  EXPECT_TRUE(BoundInPlaceOfInput(twice, 0, memory_, 64));
  // An input inside the buffer, one that reaches into it, one that holds it.
  for (const std::pair<void*, size_t> other :
       {std::pair<void*, size_t>{memory_ + 300, 8},
        std::pair<void*, size_t>{memory_ + 200, 57},
        std::pair<void*, size_t>{memory_ + 511, 100},
        std::pair<void*, size_t>{memory_ + 192, 512}}) {
    Ranges overlapped = inputs_;
    overlapped.push_back(other);
    EXPECT_FALSE(BoundInPlaceOfInput(overlapped, 2, memory_ + 256, 256));
  }
  // Inputs that end where it starts or start where it ends share nothing,
  // nor does an input without memory.
  Ranges adjacent = inputs_;
  adjacent.push_back({memory_ + 192, 64});
  adjacent.push_back({memory_ + 512, 16});
  adjacent.push_back({nullptr, 0});
  adjacent.push_back({memory_ + 300, 0});
  EXPECT_TRUE(BoundInPlaceOfInput(adjacent, 2, memory_ + 256, 256));
}

TEST(EngineTensorRecordSizeTest, ComputesStaticMinBytesSafely) {
  const int64_t kv_dims[4] = {1, 8, 4096, 128};
  EXPECT_EQ(EngineTensorMinBytes(kv_dims, 4, /*element_bytes=*/2),
            size_t{8} << 20);
  EXPECT_EQ(EngineTensorMinBytes(kv_dims, 4, /*element_bytes=*/4),
            size_t{16} << 20);

  // Zero-sized dim yields 0; dynamic dim, invalid rank, sub-byte, or overflow
  // yield 0 (unchecked).
  const int64_t zero_dims[2] = {0, 128};
  EXPECT_EQ(EngineTensorMinBytes(zero_dims, 2, 4), 0u);
  const int64_t dynamic_dims[3] = {1, -1, 128};
  EXPECT_EQ(EngineTensorMinBytes(dynamic_dims, 3, 4), 0u);
  EXPECT_EQ(EngineTensorMinBytes(nullptr, 4, 4), 0u);
  EXPECT_EQ(EngineTensorMinBytes(kv_dims, 0, 4), 0u);
  EXPECT_EQ(EngineTensorMinBytes(kv_dims, 4, 0), 0u);
  const int64_t huge_dims[2] = {std::numeric_limits<int64_t>::max(), 4};
  EXPECT_EQ(EngineTensorMinBytes(huge_dims, 2, 4), 0u);
}

TEST(EngineTensorRecordSizeTest, RejectsSmallerStateRecordAndFormatsError) {
  constexpr size_t kFp16CacheBytes = size_t{8} << 20;
  constexpr size_t kFp32CacheBytes = size_t{16} << 20;

  // Exact match and larger buffers pass; dynamic/unchecked (0) always passes.
  EXPECT_TRUE(
      TensorBufferRecordFitsEngineTensor(kFp16CacheBytes, kFp16CacheBytes));
  EXPECT_TRUE(
      TensorBufferRecordFitsEngineTensor(kFp32CacheBytes, kFp32CacheBytes));
  EXPECT_TRUE(
      TensorBufferRecordFitsEngineTensor(kFp32CacheBytes, kFp16CacheBytes));
  EXPECT_TRUE(TensorBufferRecordFitsEngineTensor(0, 0));
  EXPECT_TRUE(TensorBufferRecordFitsEngineTensor(1024, 0));

  // Cross-signature mismatch: FP16 buffer attached to an FP32 engine cache
  // (or any record smaller than the engine tensor) must be rejected.
  EXPECT_FALSE(
      TensorBufferRecordFitsEngineTensor(kFp16CacheBytes, kFp32CacheBytes));
  EXPECT_FALSE(
      TensorBufferRecordFitsEngineTensor(kFp16CacheBytes - 1, kFp16CacheBytes));
  EXPECT_FALSE(TensorBufferRecordFitsEngineTensor(0, 4));

  const std::string error = FormatUndersizedTensorBufferError(
      "Input", "kv_cache_k_0", kFp16CacheBytes, kFp32CacheBytes);
  EXPECT_NE(error.find("Input"), std::string::npos);
  EXPECT_NE(error.find("kv_cache_k_0"), std::string::npos);
  EXPECT_NE(error.find(std::to_string(kFp16CacheBytes)), std::string::npos);
  EXPECT_NE(error.find(std::to_string(kFp32CacheBytes)), std::string::npos);
}

TEST_F(BoundInPlaceTest, ClassifiesSharedOutputAndFormatsStagingWarning) {
  // Disjoint output needs no staging or in-place mark.
  EXPECT_EQ(ClassifySharedOutput(inputs_, -1, memory_ + 600, 128),
            SharedOutputDisposition::kNotShared);
  EXPECT_EQ(ClassifySharedOutput(inputs_, 0, memory_, 0),
            SharedOutputDisposition::kNotShared);

  // Properly marked state stays in place without staging.
  EXPECT_EQ(ClassifySharedOutput(inputs_, 1, memory_ + 64, 128),
            SharedOutputDisposition::kInPlace);

  // Shared state without a mark, with a mismatched mark, partial overlap, or
  // a third overlapping input falls back to staging.
  EXPECT_EQ(ClassifySharedOutput(inputs_, -1, memory_ + 64, 128),
            SharedOutputDisposition::kStagedFallback);
  EXPECT_EQ(ClassifySharedOutput(inputs_, 0, memory_ + 64, 128),
            SharedOutputDisposition::kStagedFallback);
  EXPECT_EQ(ClassifySharedOutput(inputs_, 2, memory_ + 256, 128),
            SharedOutputDisposition::kStagedFallback);
  Ranges overlapped = inputs_;
  overlapped.push_back(inputs_[1]);
  EXPECT_EQ(ClassifySharedOutput(overlapped, 1, memory_ + 64, 128),
            SharedOutputDisposition::kStagedFallback);

  const std::string warning = FormatStagedStateWarning(
      "decode", "output_5_tensor_17", size_t{16} << 20);
  EXPECT_NE(warning.find("decode"), std::string::npos);
  EXPECT_NE(warning.find("output_5_tensor_17"), std::string::npos);
  EXPECT_NE(warning.find("shares an input's memory without an engine alias"),
            std::string::npos);
  EXPECT_NE(warning.find("staging"), std::string::npos);
  EXPECT_NE(warning.find(std::to_string(size_t{16} << 20)), std::string::npos);
}

// One output of a step, as SharedOutputMemo::Classify() is asked about it.
struct OutputQuery {
  int in_place_input;
  const void* output;
  size_t bytes;
};

// The memo's answers for `outputs`, asked in index order.
std::vector<SharedOutputDisposition> ClassifyAll(
    SharedOutputMemo& memo, const std::vector<OutputQuery>& outputs) {
  std::vector<SharedOutputDisposition> dispositions;
  for (size_t i = 0; i < outputs.size(); ++i) {
    dispositions.push_back(memo.Classify(i, outputs[i].in_place_input,
                                         outputs[i].output, outputs[i].bytes));
  }
  return dispositions;
}

// ClassifySharedOutput()'s own answers for `outputs`.
std::vector<SharedOutputDisposition> ClassifyAllDirectly(
    const Ranges& inputs, const std::vector<OutputQuery>& outputs) {
  std::vector<SharedOutputDisposition> dispositions;
  for (const OutputQuery& query : outputs) {
    dispositions.push_back(ClassifySharedOutput(inputs, query.in_place_input,
                                                query.output, query.bytes));
  }
  return dispositions;
}

class SharedOutputMemoTest : public BoundInPlaceTest {
 protected:
  // The outputs of ClassifiesSharedOutputAndFormatsStagingWarning that share
  // `inputs_`.
  std::vector<OutputQuery> outputs_ = {
      {-1, memory_ + 600, 128},  // Not shared: a buffer of its own.
      {0, memory_, 0},           // Not shared: no bytes.
      {1, memory_ + 64, 128},    // In place of input 1.
      {-1, memory_ + 64, 128},   // Staged: no mark.
      {0, memory_ + 64, 128},    // Staged: marked for another input.
      {2, memory_ + 256, 128},   // Staged: part of the input's buffer.
  };
};

TEST_F(SharedOutputMemoTest, RepeatedStepAnswersWithoutRecomputing) {
  const std::vector<SharedOutputDisposition> expected = {
      SharedOutputDisposition::kNotShared,
      SharedOutputDisposition::kNotShared,
      SharedOutputDisposition::kInPlace,
      SharedOutputDisposition::kStagedFallback,
      SharedOutputDisposition::kStagedFallback,
      SharedOutputDisposition::kStagedFallback,
  };
  SharedOutputMemo memo;
  EXPECT_EQ(memo.computed(), 0u);

  memo.BeginStep(inputs_);
  EXPECT_EQ(ClassifyAll(memo, outputs_), expected);
  EXPECT_EQ(memo.computed(), outputs_.size());

  // The same ranges again, from another vector of them.
  const Ranges same = inputs_;
  for (int step = 0; step < 3; ++step) {
    memo.BeginStep(same);
    EXPECT_EQ(ClassifyAll(memo, outputs_), expected);
  }
  EXPECT_EQ(memo.computed(), outputs_.size());

  // A second input in the buffer of input 1 takes the output out of place.
  Ranges overlapped = inputs_;
  overlapped.push_back(inputs_[1]);
  SharedOutputMemo overlapped_memo;
  for (int step = 0; step < 2; ++step) {
    overlapped_memo.BeginStep(overlapped);
    EXPECT_EQ(overlapped_memo.Classify(0, 1, memory_ + 64, 128),
              SharedOutputDisposition::kStagedFallback);
  }
  EXPECT_EQ(overlapped_memo.computed(), 1u);
}

TEST_F(SharedOutputMemoTest, ChangedInputRangeRecomputesEveryOutput) {
  SharedOutputMemo memo;
  memo.BeginStep(inputs_);
  ClassifyAll(memo, outputs_);
  uint64_t computed = outputs_.size();
  ASSERT_EQ(memo.computed(), computed);

  // An input at another address: the output marked as its update is no longer
  // in its buffer, and shares no input's.
  Ranges moved = inputs_;
  moved[1].first = memory_ + 700;
  // An input of another size: the output in its buffer covers only part.
  Ranges resized = inputs_;
  resized[1].second = 192;
  // One more input, in the buffer of input 1.
  Ranges extended = inputs_;
  extended.push_back(inputs_[1]);
  // One input fewer.
  Ranges shortened = inputs_;
  shortened.pop_back();

  for (const Ranges& inputs : {moved, resized, extended, shortened, inputs_}) {
    memo.BeginStep(inputs);
    EXPECT_EQ(ClassifyAll(memo, outputs_),
              ClassifyAllDirectly(inputs, outputs_));
    computed += outputs_.size();
    EXPECT_EQ(memo.computed(), computed);
    // And the new ranges' answers are remembered in turn.
    memo.BeginStep(inputs);
    EXPECT_EQ(ClassifyAll(memo, outputs_),
              ClassifyAllDirectly(inputs, outputs_));
    EXPECT_EQ(memo.computed(), computed);
  }

  // The output in place of input 1 is what each change above moves.
  memo.BeginStep(moved);
  EXPECT_EQ(memo.Classify(2, 1, memory_ + 64, 128),
            SharedOutputDisposition::kNotShared);
  memo.BeginStep(resized);
  EXPECT_EQ(memo.Classify(2, 1, memory_ + 64, 128),
            SharedOutputDisposition::kStagedFallback);
  memo.BeginStep(extended);
  EXPECT_EQ(memo.Classify(2, 1, memory_ + 64, 128),
            SharedOutputDisposition::kStagedFallback);
  memo.BeginStep(inputs_);
  EXPECT_EQ(memo.Classify(2, 1, memory_ + 64, 128),
            SharedOutputDisposition::kInPlace);
}

TEST_F(SharedOutputMemoTest, ChangedOutputRecomputesThatOutputOnly) {
  SharedOutputMemo memo;
  memo.BeginStep(inputs_);
  ClassifyAll(memo, outputs_);
  uint64_t computed = outputs_.size();
  ASSERT_EQ(memo.computed(), computed);

  // Output 2 is in place of input 1. Each change is to one of its arguments,
  // and the last restores them.
  const OutputQuery changes[] = {
      {1, memory_ + 600, 128},  // Another address: a buffer of its own.
      {1, memory_ + 64, 64},    // Another size: part of the input's buffer.
      {0, memory_ + 64, 128},   // Another mark: not the input it is bound to.
      {-1, memory_ + 64, 128},  // No mark.
      {1, memory_ + 64, 128},
  };
  const SharedOutputDisposition expected[] = {
      SharedOutputDisposition::kNotShared,
      SharedOutputDisposition::kStagedFallback,
      SharedOutputDisposition::kStagedFallback,
      SharedOutputDisposition::kStagedFallback,
      SharedOutputDisposition::kInPlace,
  };
  for (size_t change = 0; change < std::size(changes); ++change) {
    std::vector<OutputQuery> outputs = outputs_;
    outputs[2] = changes[change];
    for (int step = 0; step < 2; ++step) {
      memo.BeginStep(inputs_);
      const std::vector<SharedOutputDisposition> dispositions =
          ClassifyAll(memo, outputs);
      EXPECT_EQ(dispositions, ClassifyAllDirectly(inputs_, outputs));
      EXPECT_EQ(dispositions[2], expected[change]);
      // Only output 2 is computed, and only at the step that changes it.
      if (step == 0) {
        ++computed;
      }
      EXPECT_EQ(memo.computed(), computed);
    }
  }
}

TEST_F(SharedOutputMemoTest, IndicesOutOfOrderAndBeyondTheCurrentSize) {
  SharedOutputMemo memo;
  memo.BeginStep(inputs_);

  // The last index first, then one far beyond it, then the ones below.
  EXPECT_EQ(memo.Classify(5, 2, memory_ + 256, 256),
            SharedOutputDisposition::kInPlace);
  EXPECT_EQ(memo.Classify(40, 1, memory_ + 64, 128),
            SharedOutputDisposition::kInPlace);
  EXPECT_EQ(memo.Classify(3, -1, memory_ + 64, 128),
            SharedOutputDisposition::kStagedFallback);
  EXPECT_EQ(memo.Classify(0, -1, memory_ + 600, 128),
            SharedOutputDisposition::kNotShared);
  EXPECT_EQ(memo.computed(), 4u);

  // An index the step never asked about has no answer to return: a null
  // output of no bytes with no mark is computed like any other.
  EXPECT_EQ(memo.Classify(4, -1, nullptr, 0),
            SharedOutputDisposition::kNotShared);
  EXPECT_EQ(memo.computed(), 5u);
  EXPECT_EQ(memo.Classify(4, -1, nullptr, 0),
            SharedOutputDisposition::kNotShared);
  EXPECT_EQ(memo.computed(), 5u);

  // The same outputs in another order are all remembered.
  memo.BeginStep(inputs_);
  EXPECT_EQ(memo.Classify(0, -1, memory_ + 600, 128),
            SharedOutputDisposition::kNotShared);
  EXPECT_EQ(memo.Classify(40, 1, memory_ + 64, 128),
            SharedOutputDisposition::kInPlace);
  EXPECT_EQ(memo.Classify(3, -1, memory_ + 64, 128),
            SharedOutputDisposition::kStagedFallback);
  EXPECT_EQ(memo.Classify(5, 2, memory_ + 256, 256),
            SharedOutputDisposition::kInPlace);
  EXPECT_EQ(memo.computed(), 5u);

  // An answer is an index's own: the same output at another index is
  // computed there.
  EXPECT_EQ(memo.Classify(41, 1, memory_ + 64, 128),
            SharedOutputDisposition::kInPlace);
  EXPECT_EQ(memo.computed(), 6u);
}

// A step that asks before any BeginStep() has no inputs to share.
TEST_F(SharedOutputMemoTest, NoInputsShareNothing) {
  SharedOutputMemo memo;
  EXPECT_EQ(memo.Classify(0, 1, memory_ + 64, 128),
            SharedOutputDisposition::kNotShared);
  memo.BeginStep({});
  EXPECT_EQ(memo.Classify(0, 1, memory_ + 64, 128),
            SharedOutputDisposition::kNotShared);
  EXPECT_EQ(memo.computed(), 1u);

  memo.BeginStep(inputs_);
  EXPECT_EQ(memo.Classify(0, 1, memory_ + 64, 128),
            SharedOutputDisposition::kInPlace);
  EXPECT_EQ(memo.computed(), 2u);
}

TEST(MaskBoundsNameTest, EncodesParsesAndComputesLogicalBytes) {
  const std::string tagged = MaskBoundsInputName("input_2_tensor_2", 65536);
  EXPECT_EQ(tagged, "input_2_tensor_2__litert_mask_bounds_65536");
  EXPECT_EQ(MaskBoundsCols(tagged), 65536);
  EXPECT_TRUE(IsMaskBoundsInput(tagged));
  EXPECT_FALSE(IsTransposedValueCacheTensor(tagged));
  EXPECT_EQ(InPlaceStateInput(tagged), -1);

  EXPECT_EQ(MaskBoundsCols(MaskBoundsInputName("m", 1)), 1);
  EXPECT_EQ(
      MaskBoundsCols(
          MaskBoundsInputName("m", std::numeric_limits<int32_t>::max())),
      std::numeric_limits<int32_t>::max());

  for (const char* bad : {
           "",
           "input_2_tensor_2",
           "input_2__litert_mask_bounds_",
           "input_2__litert_mask_bounds_0",
           "input_2__litert_mask_bounds_065536",
           "input_2__litert_mask_bounds_-65536",
           "input_2__litert_mask_bounds_65536x",
           "input_2__litert_mask_bounds_65536_extra",
           "input_2__litert_mask_bounds_2147483648",
           "input_2__litert_mask_bounds_99999999999",
       }) {
    EXPECT_EQ(MaskBoundsCols(bad), 0) << bad;
    EXPECT_FALSE(IsMaskBoundsInput(bad)) << bad;
  }

  // Engine tensor is INT32 [rows + 1, 2] -> (rows + 1) * 8 bytes.
  EXPECT_EQ(MaskBoundsLogicalBytes(tagged, (size_t{1024} + 1) * 8),
            size_t{1024} * 65536);
  const std::string long_ctx = MaskBoundsInputName("input_2", 737280);
  EXPECT_EQ(MaskBoundsLogicalBytes(long_ctx, (size_t{128} + 1) * 8),
            size_t{128} * 737280);

  // Invalid / untagged / undersized / misaligned engine byte counts return 0.
  EXPECT_EQ(MaskBoundsLogicalBytes("input_2", (size_t{1024} + 1) * 8), 0u);
  EXPECT_EQ(MaskBoundsLogicalBytes(tagged, 0), 0u);
  EXPECT_EQ(MaskBoundsLogicalBytes(tagged, 8), 0u);   // 0 logical rows
  EXPECT_EQ(MaskBoundsLogicalBytes(tagged, 12), 0u);  // not a multiple of 8
  EXPECT_EQ(MaskBoundsLogicalBytes(
                MaskBoundsInputName("m", std::numeric_limits<int32_t>::max()),
                std::numeric_limits<size_t>::max() - 7),
            0u);
}

TEST(MaskBoundsNameTest, PacksAndUnpacksFallbackPointerBits) {
  for (const uint64_t value : {
           uint64_t{0},
           uint64_t{0x12345678ULL},
           uint64_t{0x7f123456789abcdeULL},
           uint64_t{0x8000000080000000ULL},
           uint64_t{0xffffffffffffffffULL},
       }) {
    int32_t pair[2] = {0, 0};
    PackMaskBoundsFallbackPtr(value, pair);
    EXPECT_EQ(UnpackMaskBoundsFallbackPtr(pair), value);
  }
}

}  // namespace
}  // namespace litert::nvidia
