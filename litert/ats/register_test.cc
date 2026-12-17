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

#include "litert/ats/register.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/ats/common.h"
#include "litert/ats/configure.h"
#include "litert/cc/internal/litert_detail.h"
#include "litert/cc/litert_expected.h"
#include "litert/test/generators/common.h"
#include "litert/test/generators/pad.h"
#include "tflite/types/half.h"

namespace litert::testing {
namespace {

using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::Ge;

struct RecordingFixture {
  struct Capture {
    struct Entry {
      std::unique_ptr<TestGraph> graph;
      TestNames names;
    };
    std::vector<Entry> entries;
    Entry& NewEntry() {
      entries.emplace_back();
      return entries.back();
    }
  };

  static constexpr absl::string_view Name() { return "recording"; }

  static void Register(std::unique_ptr<TestGraph> graph, const AtsConf&,
                       TestNames names, Capture::Entry& entry) {
    entry.graph = std::move(graph);
    entry.names = std::move(names);
  }
};

template <typename Tag>
struct UnindexedLogic {
  inline static size_t call_count = 0;

  static constexpr absl::string_view Name() { return "UnindexedLogic"; }

  template <typename Rng>
  static Expected<Pad<SizeC<1>, float>::Ptr> Create(Rng& rng) {
    ++call_count;
    return Pad<SizeC<1>, float>::Create(rng);
  }
};

template <typename Tag>
struct IndexedLogic {
  inline static size_t unindexed_call_count = 0;
  inline static size_t observed_count = 0;
  inline static size_t observed_iters[8] = {};

  static constexpr absl::string_view Name() { return "IndexedLogic"; }

  template <typename Rng>
  static Expected<Pad<SizeC<1>, float>::Ptr> Create(Rng& rng) {
    ++unindexed_call_count;
    return Pad<SizeC<1>, float>::Create(rng);
  }

  template <typename Rng>
  static Expected<Pad<SizeC<1>, float>::Ptr> Create(Rng& rng, size_t iter) {
    if (observed_count < 8) {
      observed_iters[observed_count++] = iter;
    }
    return Pad<SizeC<1>, float>::Create(rng);
  }
};

TEST(RegisterFunctorTest, DispatchesFallbackWhenOnlyUnindexedCreateExists) {
  auto options = AtsConf::ParseFlagsAndDoSetup();
  ASSERT_TRUE(options.HasValue());

  UnindexedLogic<void>::call_count = 0;
  constexpr size_t kIters = 3;
  size_t test_id = 0;
  RecordingFixture::Capture cap;
  RegisterCombinations<RecordingFixture, UnindexedLogic, TypeList<void>>(
      kIters, test_id, *options, cap);

  EXPECT_THAT(UnindexedLogic<void>::call_count, Eq(kIters));
  EXPECT_THAT(cap.entries.size(), Eq(kIters));
}

TEST(RegisterFunctorTest, DispatchesIndexedCreateWithExactIterSequence) {
  auto options = AtsConf::ParseFlagsAndDoSetup();
  ASSERT_TRUE(options.HasValue());

  IndexedLogic<void>::unindexed_call_count = 0;
  IndexedLogic<void>::observed_count = 0;
  constexpr size_t kIters = 3;
  size_t test_id = 0;
  RecordingFixture::Capture cap;
  RegisterCombinations<RecordingFixture, IndexedLogic, TypeList<void>>(
      kIters, test_id, *options, cap);

  EXPECT_THAT(IndexedLogic<void>::unindexed_call_count, Eq(0));
  ASSERT_THAT(IndexedLogic<void>::observed_count, Eq(kIters));
  std::vector<size_t> iters(
      IndexedLogic<void>::observed_iters,
      IndexedLogic<void>::observed_iters + IndexedLogic<void>::observed_count);
  EXPECT_THAT(iters, ElementsAre(0, 1, 2));
  EXPECT_THAT(cap.entries.size(), Eq(kIters));
}

TEST(RegisterFunctorTest, PadIterZeroForcesUnitDim0ExpandedToBatched) {
  auto options = AtsConf::ParseFlagsAndDoSetup();
  ASSERT_TRUE(options.HasValue());

  constexpr size_t kIters = 3;
  size_t test_id = 0;
  RecordingFixture::Capture cap;
  RegisterCombinations<RecordingFixture, Pad, SizeListC<1, 2, 3, 4>,
                       TypeList<float, tflite::half>>(kIters, test_id, *options,
                                                      cap);

  // 4 ranks * 2 dtypes * 3 iters = 24 (no extra subtests beyond kIters).
  ASSERT_EQ(cap.entries.size(), 4 * 2 * kIters);

  for (size_t group = 0; group < 4 * 2; ++group) {
    const auto& entry = cap.entries[group * kIters];
    const auto& sg = entry.graph->Graph().Subgraph(0);
    ASSERT_EQ(sg.Inputs().size(), 1);
    ASSERT_EQ(sg.Outputs().size(), 1);
    ASSERT_EQ(sg.Ops().size(), 1);
    ASSERT_EQ(sg.Ops()[0]->Inputs().size(), 2);
    const auto paddings_buf = sg.Ops()[0]->Inputs()[1]->Weights().Buffer();
    ASSERT_GE(paddings_buf.Size(), 2 * sizeof(int32_t));
    int32_t dim0_pad[2] = {};
    std::memcpy(dim0_pad, paddings_buf.Data(), sizeof(dim0_pad));
    const auto& in_dims =
        sg.Inputs()[0]->Type().second.ranked_tensor_type.layout.dimensions;
    const auto& out_dims =
        sg.Outputs()[0]->Type().second.ranked_tensor_type.layout.dimensions;
    EXPECT_THAT(in_dims[0], Eq(1)) << "group " << group;
    EXPECT_THAT(dim0_pad[0], Ge(1)) << "group " << group;
    EXPECT_THAT(dim0_pad[1], Ge(1)) << "group " << group;
    EXPECT_THAT(out_dims[0], Eq(in_dims[0] + dim0_pad[0] + dim0_pad[1]))
        << "group " << group;
  }
}

}  // namespace
}  // namespace litert::testing

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
