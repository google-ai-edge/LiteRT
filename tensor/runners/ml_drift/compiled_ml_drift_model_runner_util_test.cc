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

#include "tensor/runners/ml_drift/compiled_ml_drift_model_runner_util.h"

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/time/time.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/profiling_info.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "tensor/arithmetic.h"
#include "tensor/backends/ml_drift/arithmetic_ml_drift.h"
#include "tensor/backends/ml_drift/ml_drift_helpers.h"
#include "tensor/datatypes.h"
#include "tensor/internal/graph.h"
#include "tensor/internal/graph_traversal.h"
#include "tensor/tensor.h"
#include "tensor/utils/matchers.h"  // IWYU pragma: keep (OSS ASSERT_OK*)

namespace litert::tensor::ml_drift_runner_internal {
namespace {

using ::testing::ElementsAre;
using ::testing::UnorderedElementsAre;
using TensorMLD = Tensor<MlDriftMixinTag>;

TEST(PerformanceReportTest, DoesNotExportCustomPackingKeys) {
  MlDriftBuildContext ctx;
  ctx.AddWeightPackStat("private\"name", absl::Microseconds(2), 24);
  ctx.AddWeightPackStat("fp", absl::Microseconds(1), 16);
  ctx.AddWeightPackStat("another", absl::Microseconds(4), 32);
  EXPECT_EQ(WeightPackingJson(ctx.weight_pack_stats),
            R"({"fp":{"count":1,"bytes":16,"time_us":1},)"
            R"("other":{"count":2,"bytes":56,"time_us":6}})");
}

TEST(PerformanceReportTest, EmptySamplesAreNotMissing) {
  EXPECT_EQ(DispatchSummaryJson(ml_drift::ProfilingInfo{}),
            R"({"count":0,"sum_us":0,"slowest":null})");
  EXPECT_EQ(FcActivationJson({}),
            R"({"count":0,"selected":0,"truncated":false,"examples":[]})");
}

TEST(PerformanceReportTest, BoundsExamplesButCountsAllDecisions) {
  using Reason = MlDriftFcActivationDecision::Reason;
  std::vector<MlDriftFcActivationDecision> decisions(
      65, MlDriftFcActivationDecision{Reason::kBelowMinTokens, Type::kI4,
                                      ml_drift::BHWC(1, 1, 127, 32),
                                      ml_drift::OHWI(8, 1, 1, 32), 128});
  decisions.front().operation_id = 42;
  decisions.back().reason = Reason::kSelected;
  const std::string json = FcActivationJson(decisions);
  EXPECT_THAT(
      json, testing::HasSubstr(R"("count":65,"selected":1,"truncated":true)"));
  EXPECT_THAT(json, testing::HasSubstr(R"("operation_id":42)"));
  EXPECT_THAT(json, testing::HasSubstr(R"("reason":"below_min_tokens")"));
  EXPECT_THAT(json, testing::HasSubstr(R"("min_tokens":128)"));
  EXPECT_THAT(json, testing::Not(testing::HasSubstr(R"("reason":"selected")")));
}

TEST(PerformanceReportTest, SdpaJsonSortsAndFiltersKeys) {
  LoweringReport report;
  EXPECT_EQ(report.SdpaJson(), "{}");
  report.sdpa.Record("prefill_flash");
  report.sdpa.Record("decode_d128");
  report.sdpa.Record("decode_d128");
  report.sdpa.Record("");
  report.sdpa.Record("Upper_Key");
  report.sdpa.Record("bad-key");
  report.sdpa.Record(std::string(65, 'a'));
  EXPECT_EQ(report.SdpaJson(), R"({"decode_d128":2,"prefill_flash":1})");
}

TEST(CollectFcAndEmbeddingWeightsTest, OrdersByFirstUseAndFlagsFcWeights) {
  constexpr int kVocab = 8;
  constexpr int kDim = 16;
  constexpr int kOut = 4;
  TensorMLD ids({.name = "ids", .type = Type::kI32, .shape = {1, 2}});
  TensorMLD embedding(
      {.name = "embedding", .type = Type::kFP32, .shape = {kVocab, kDim}});
  TensorMLD w({.name = "w", .type = Type::kFP32, .shape = {kOut, kDim}});
  TensorMLD tied({.name = "tied", .type = Type::kFP32, .shape = {kDim, kDim}});
  // `embedding` is only used by an EmbeddingLookup; `tied` by an
  // EmbeddingLookup and a FullyConnected.
  TensorMLD h = FullyConnected(EmbeddingLookup(ids, embedding), w);
  TensorMLD z = FullyConnected(EmbeddingLookup(ids, tied), tied);
  const std::vector<TensorHandle> outputs = {h, z};
  ASSERT_OK_AND_ASSIGN(const std::vector<const graph::Operation*> plan,
                       GetExecutionPlan(outputs));

  const FcAndEmbeddingWeights weights = CollectFcAndEmbeddingWeights(plan);

  // Each tensor once, `embedding` (first used by the EmbeddingLookup that
  // feeds the FullyConnected of `w`) before `w`.
  ASSERT_THAT(weights.ordered, UnorderedElementsAre(embedding.GetRaw(),
                                                    w.GetRaw(), tied.GetRaw()));
  const auto index_of = [&](const graph::Tensor& t) {
    return std::find(weights.ordered.begin(), weights.ordered.end(), t) -
           weights.ordered.begin();
  };
  EXPECT_LT(index_of(embedding.GetRaw()), index_of(w.GetRaw()));
  EXPECT_THAT(weights.used_by_fully_connected,
              UnorderedElementsAre(w.GetRaw(), tied.GetRaw()));
}

TEST(GpuWeightConversionBatchEndTest, FillsBatchesUpToTheLimit) {
  std::vector<GpuWeightConversion> conversions(5);
  const size_t raw_bytes[] = {100, 50, 60, 300, 10};
  for (size_t i = 0; i < conversions.size(); ++i) {
    conversions[i].raw_bytes = raw_bytes[i];
  }
  std::vector<size_t> ends;
  for (size_t begin = 0; begin < conversions.size();) {
    begin = GpuWeightConversionBatchEnd(conversions, begin,
                                        /*max_batch_bytes=*/160);
    ends.push_back(begin);
  }
  // A tensor larger than the limit gets a batch of its own.
  EXPECT_THAT(ends, ElementsAre(2, 3, 4, 5));
}

TEST(GpuWeightsSumIDescriptorTest, IsALinearInt32Buffer) {
  const ml_drift::TensorDescriptor desc = GpuWeightsSumIDescriptor(12);
  EXPECT_EQ(desc.GetDataType(), ml_drift::DataType::kInt32);
  EXPECT_EQ(desc.GetStorageType(), ml_drift::TensorStorageType::kBuffer);
  EXPECT_EQ(desc.GetLayout(), ml_drift::Layout::kLinear);
  EXPECT_EQ(desc.GetBHWCShape(), ml_drift::BHWC(1, 1, 1, 12));
}

}  // namespace
}  // namespace litert::tensor::ml_drift_runner_internal
