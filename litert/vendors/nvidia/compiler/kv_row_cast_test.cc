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

#include "litert/vendors/nvidia/compiler/kv_row_cast.h"

#include <cstdint>

#include <gtest/gtest.h>

namespace litert::nvidia {
namespace {

// FLOAT32 rows [1, heads, tokens, depth] read by one unclaimed CAST to
// FLOAT16 of the same shape.
KvRowCastDesc MakeRowCast(int32_t heads, int32_t tokens, int32_t depth) {
  KvRowCastDesc desc;
  desc.rows_type = KvRowValueType::kFloat32;
  desc.rows_dims = {1, heads, tokens, depth};
  desc.readers = 1;
  desc.rows_are_graph_output = false;
  desc.reader_is_cast = true;
  desc.reader_is_unclaimed = true;
  desc.cast_type = KvRowValueType::kFloat16;
  desc.cast_dims = desc.rows_dims;
  desc.cast_is_graph_output = false;
  desc.quantized = false;
  return desc;
}

TEST(KvRowCastTest, AcceptsOneRowAndManyRows) {
  EXPECT_TRUE(IsKvRowCast(MakeRowCast(/*heads=*/2, /*tokens=*/1, 64)));
  EXPECT_TRUE(IsKvRowCast(MakeRowCast(/*heads=*/2, /*tokens=*/512, 64)));
  EXPECT_TRUE(IsKvRowCast(MakeRowCast(/*heads=*/1, /*tokens=*/1, 256)));
  EXPECT_TRUE(AreKvRowCasts(MakeRowCast(2, 1, 64), MakeRowCast(2, 1, 64)));
}

TEST(KvRowCastTest, RejectsOtherTypes) {
  // Rows that are FLOAT16 already, or of another type.
  KvRowCastDesc desc = MakeRowCast(2, 1, 64);
  desc.rows_type = KvRowValueType::kFloat16;
  EXPECT_FALSE(IsKvRowCast(desc));
  desc.rows_type = KvRowValueType::kOther;
  EXPECT_FALSE(IsKvRowCast(desc));
  // A CAST to FLOAT32 or to another type.
  desc = MakeRowCast(2, 1, 64);
  desc.cast_type = KvRowValueType::kFloat32;
  EXPECT_FALSE(IsKvRowCast(desc));
  desc.cast_type = KvRowValueType::kOther;
  EXPECT_FALSE(IsKvRowCast(desc));
  // Quantization parameters on either tensor.
  desc = MakeRowCast(2, 1, 64);
  desc.quantized = true;
  EXPECT_FALSE(IsKvRowCast(desc));
}

TEST(KvRowCastTest, RejectsOtherReaders) {
  // No reader, or a second one beside the CAST.
  KvRowCastDesc desc = MakeRowCast(2, 1, 64);
  desc.readers = 0;
  EXPECT_FALSE(IsKvRowCast(desc));
  desc.readers = 2;
  EXPECT_FALSE(IsKvRowCast(desc));
  // A reader that is not a CAST.
  desc = MakeRowCast(2, 1, 64);
  desc.reader_is_cast = false;
  EXPECT_FALSE(IsKvRowCast(desc));
  // A CAST another lowering has claimed, or outside the partition.
  desc = MakeRowCast(2, 1, 64);
  desc.reader_is_unclaimed = false;
  EXPECT_FALSE(IsKvRowCast(desc));
  // Rows, or a CAST result, that leave the graph.
  desc = MakeRowCast(2, 1, 64);
  desc.rows_are_graph_output = true;
  EXPECT_FALSE(IsKvRowCast(desc));
  desc = MakeRowCast(2, 1, 64);
  desc.cast_is_graph_output = true;
  EXPECT_FALSE(IsKvRowCast(desc));
}

TEST(KvRowCastTest, RejectsOtherShapes) {
  // A CAST result of another shape.
  KvRowCastDesc desc = MakeRowCast(2, 4, 64);
  desc.cast_dims = {1, 2, 64, 4};
  EXPECT_FALSE(IsKvRowCast(desc));
  desc.cast_dims = {1, 2, 4, 32};
  EXPECT_FALSE(IsKvRowCast(desc));
  // A batch, an unknown extent, or rows of another rank (left as zeros).
  desc = MakeRowCast(2, 4, 64);
  desc.rows_dims = {2, 2, 4, 64};
  desc.cast_dims = desc.rows_dims;
  EXPECT_FALSE(IsKvRowCast(desc));
  desc.rows_dims = {1, 2, -1, 64};
  desc.cast_dims = desc.rows_dims;
  EXPECT_FALSE(IsKvRowCast(desc));
  desc.rows_dims = {};
  desc.cast_dims = {};
  EXPECT_FALSE(IsKvRowCast(desc));
}

TEST(KvRowCastTest, BothRowsNeedTheirCast) {
  const KvRowCastDesc good = MakeRowCast(2, 1, 64);
  KvRowCastDesc direct = good;
  direct.reader_is_cast = false;
  EXPECT_TRUE(AreKvRowCasts(good, good));
  EXPECT_FALSE(AreKvRowCasts(good, direct));
  EXPECT_FALSE(AreKvRowCasts(direct, good));
  EXPECT_FALSE(AreKvRowCasts(direct, direct));
}

}  // namespace
}  // namespace litert::nvidia
