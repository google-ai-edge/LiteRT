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

#include "tensor/models/common/weight_map.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/tensor.h"
#include "tensor/utils/matchers.h"  // IWYU pragma: keep

namespace litert::tensor::models::common {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::IsEmpty;

WeightMap TinyMap() {
  WeightMap map;
  map.Add("norm", {4}, /*init_scale=*/0.5f, /*init_offset=*/1.0f)
      .Add("proj", {2, 4}, 0.25f)
      .Add("embed", {8, 4});
  return map;
}

TEST(WeightMapTest, DeclaresAndLooksUp) {
  const WeightMap map = TinyMap();
  EXPECT_EQ(map.size(), 3);
  EXPECT_THAT(map.Names(), ElementsAre("norm", "proj", "embed"));
  EXPECT_EQ(map.NumParameters(), 4 + 8 + 32);
  ASSERT_NE(map.Find("proj"), nullptr);
  EXPECT_THAT(map.Find("proj")->shape, ElementsAre(2, 4));
  EXPECT_EQ(map.Find("proj")->NumElements(), 8);
  EXPECT_EQ(map.Find("missing"), nullptr);
}

TEST(WeightMapTest, ReportsMissingTensors) {
  const WeightMap map = TinyMap();
  EXPECT_THAT(map.Missing(std::vector<std::string>{"norm", "proj", "embed"}),
              IsEmpty());
  EXPECT_THAT(map.Missing(std::vector<std::string>{"norm", "extra"}),
              ElementsAre("proj", "embed"));
  // Name mappings are checkpoint name -> graph name; graph names count.
  const absl::flat_hash_map<std::string, std::string> mapping = {
      {"ckpt.norm", "norm"}, {"ckpt.embed", "embed"}};
  EXPECT_THAT(map.Missing(mapping), ElementsAre("proj"));
}

TEST(WeightMapTest, SyntheticWeightsAreDeterministicAndShaped) {
  const WeightMap map = TinyMap();
  ::litert::tensor::examples::LazyTensorMapping a = map.SyntheticWeights();
  ::litert::tensor::examples::LazyTensorMapping b = map.SyntheticWeights();

  ASSERT_OK_AND_ASSIGN(TensorHandle proj_a, a.Get("proj"));
  ASSERT_OK_AND_ASSIGN(TensorHandle proj_b, b.Get("proj"));
  EXPECT_EQ(proj_a.GetType(), Type::kFP32);
  EXPECT_EQ(proj_a.GetShape(), (Shape{2, 4}));
  ASSERT_OK_AND_ASSIGN(Buffer & buf_a, proj_a.GetBuffer());
  ASSERT_OK_AND_ASSIGN(Buffer & buf_b, proj_b.GetBuffer());
  const std::vector<float> va = [&] {
    const auto locked = buf_a.Lock().As<const float>();
    return std::vector<float>(locked.begin(), locked.end());
  }();
  const std::vector<float> vb = [&] {
    const auto locked = buf_b.Lock().As<const float>();
    return std::vector<float>(locked.begin(), locked.end());
  }();
  EXPECT_THAT(va, ElementsAreArray(vb));
  for (float v : va) {
    EXPECT_GE(v, -0.125f);
    EXPECT_LE(v, 0.125f);
  }

  // Offsets shift the noise (norm weights centred on 1).
  ASSERT_OK_AND_ASSIGN(TensorHandle norm, a.Get("norm"));
  ASSERT_OK_AND_ASSIGN(Buffer & norm_buf, norm.GetBuffer());
  for (float v : norm_buf.Lock().As<const float>()) {
    EXPECT_GE(v, 0.75f);
    EXPECT_LE(v, 1.25f);
  }

  // Different declarations get different seeds.
  ASSERT_OK_AND_ASSIGN(TensorHandle embed, a.Get("embed"));
  ASSERT_OK_AND_ASSIGN(Buffer & embed_buf, embed.GetBuffer());
  const auto ve = embed_buf.Lock().As<const float>();
  EXPECT_NE(*ve.begin(), va[0]);

  EXPECT_THAT(a.Get("missing"), StatusIs(absl::StatusCode::kNotFound));
}

TEST(WeightMapTest, SyntheticRandomIsSeeded) {
  EXPECT_THAT(SyntheticRandom(3, 7, 1.0f),
              ElementsAreArray(SyntheticRandom(3, 7, 1.0f)));
  EXPECT_NE(SyntheticRandom(3, 7, 1.0f)[0], SyntheticRandom(3, 8, 1.0f)[0]);
}

TEST(WeightMapTest, ParallelSyntheticRandomMatchesTheSequentialLcg) {
  // Large enough to be split across threads, with uneven chunk boundaries.
  constexpr int64_t kCount = 3 * (int64_t{1} << 20) + 7;
  constexpr uint32_t kSeed = 7;
  constexpr float kScale = 0.5f;
  constexpr float kOffset = 0.25f;
  const std::vector<float> values =
      SyntheticRandom(kCount, kSeed, kScale, kOffset);
  ASSERT_EQ(values.size(), kCount);
  uint32_t state = kSeed * 2654435761u + 12345u;
  int64_t mismatches = 0;
  for (int64_t i = 0; i < kCount; ++i) {
    state = state * 1664525u + 1013904223u;
    const float expected =
        (static_cast<float>(state >> 8) / 16777216.0f - 0.5f) * kScale +
        kOffset;
    if (values[i] != expected) ++mismatches;
  }
  EXPECT_EQ(mismatches, 0);
  EXPECT_TRUE(SyntheticRandom(0, kSeed, kScale, kOffset).empty());
}

TEST(WeightMapTest, SyntheticWeightsAreLazyReleasableAndSkippable) {
  const WeightMap map = TinyMap();
  auto skip = std::make_shared<std::function<bool(absl::string_view)>>(
      [](absl::string_view name) { return name == "proj"; });
  auto weights = map.SyntheticWeights(/*seed=*/3, skip);

  ASSERT_OK_AND_ASSIGN(TensorHandle skipped, weights.Get("proj"));
  EXPECT_EQ(skipped.GetBufferPtr(), nullptr);
  EXPECT_EQ(skipped.GetShape(), (Shape{2, 4}));

  ASSERT_OK_AND_ASSIGN(TensorHandle embed, weights.Get("embed"));
  ASSERT_NE(embed.GetBufferPtr(), nullptr);
  EXPECT_FALSE(embed.GetBufferPtr()->IsMaterialized());
  EXPECT_TRUE(embed.GetBufferPtr()->HasDeterministicRawHash());

  // Reading a single row via `TryReadRowAsFp32` does not materialize the table.
  std::vector<float> row3(4);
  ASSERT_TRUE(embed.GetBufferPtr()->TryReadRowAsFp32(3, absl::MakeSpan(row3)));
  EXPECT_FALSE(embed.GetBufferPtr()->IsMaterialized());

  const std::vector<float> full = [&] {
    const auto locked = embed.GetBufferPtr()->Lock().As<const float>();
    return std::vector<float>(locked.begin(), locked.end());
  }();
  EXPECT_TRUE(embed.GetBufferPtr()->IsMaterialized());
  EXPECT_THAT(row3, ElementsAreArray(full.data() + 3 * 4, 4));

  embed.GetBufferPtr()->ReleaseMaterializedData();
  EXPECT_FALSE(embed.GetBufferPtr()->IsMaterialized());
}

}  // namespace
}  // namespace litert::tensor::models::common
