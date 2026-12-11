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

#import <Metal/Metal.h>

#include <cstring>
#include <random>
#include <utility>
#include <vector>

#include "testing/base/public/gunit.h"
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift/metal/environment.h"  // from @ml_drift
#include "ml_drift/metal/inference_context.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/decode_reshapes_test_graph.h"

namespace litert::ml_drift::testing {
namespace {

using ::ml_drift::TensorFloat32;

absl::Status RunDecodeGraph(DecodeGraph& g, bool patched, ::ml_drift::metal::Environment& env,
                            const ::ml_drift::CreateGpuModelInfo& info,
                            const std::vector<TensorFloat32>& inputs,
                            std::vector<TensorFloat32>* outputs) {
  ::ml_drift::GpuModel model;
  ABSL_RETURN_IF_ERROR(g.Lower(patched, env.GetInfo(), info, &model));
  ::ml_drift::metal::InferenceContext context;
  ABSL_RETURN_IF_ERROR(context.InitFromGpuModel(info, &model, &env));
  const auto graph_inputs = g.graph.inputs();
  for (int i = 0; i < graph_inputs.size(); ++i) {
    ABSL_RETURN_IF_ERROR(context.SetInputTensor(graph_inputs[i]->id, inputs[i]));
  }
  id<MTLCommandQueue> queue = [env.device() newCommandQueue];
  id<MTLCommandBuffer> commands = [queue commandBuffer];
  context.EncodeWithCommandBuffer(commands);
  [commands commit];
  [commands waitUntilCompleted];
  if (commands.status != MTLCommandBufferStatusCompleted) {
    return absl::InternalError("Metal decode comparison failed to execute");
  }
  for (const Value* v : g.graph.outputs()) {
    outputs->emplace_back();
    ABSL_RETURN_IF_ERROR(context.GetOutputTensor(v->id, &outputs->back()));
  }
  return absl::OkStatus();
}

TEST(DecodeReshapesMetal, WritesAllEightNegatedValuesAndGatheredIds) {
  ::ml_drift::metal::Environment env;
  ::ml_drift::CreateGpuModelInfo info;
  info.precision = ::ml_drift::CalculationsPrecision::kF32;
  info.storage_type = ::ml_drift::TensorStorageType::kBuffer;
  TensorFloat32 scores, table;
  scores.shape = table.shape = BHWC(1, 1, 1, 8);
  scores.data = {-1, -2, -3, -4, -5, -6, -7, -8};
  table.data = {0, 1, 2, 3, 4, 5, 6, 7};
  for (bool patched : {false, true}) {
    DecodeGraph g(Pattern::kTopKWithNeg);
    std::vector<TensorFloat32> outputs;
    auto status = RunDecodeGraph(g, patched, env, info, {scores, table}, &outputs);
    ASSERT_TRUE(status.ok()) << status;
    ASSERT_EQ(outputs.size(), 2u);
    EXPECT_EQ(outputs[0].data, (std::vector<float>{-8, -7, -6, -5, -4, -3, -2, -1}));
    EXPECT_EQ(outputs[1].data, (std::vector<float>{7, 6, 5, 4, 3, 2, 1, 0}));
  }
}

TEST(DecodeReshapesMetal, MatchesOriginalKernelsBitForBit) {
  ::ml_drift::metal::Environment env;
  std::mt19937 rng(53);
  std::uniform_real_distribution<float> value(-2.0f, 2.0f);
  for (auto precision :
       {::ml_drift::CalculationsPrecision::kF16, ::ml_drift::CalculationsPrecision::kF32}) {
    for (auto storage :
         {::ml_drift::TensorStorageType::kBuffer, ::ml_drift::TensorStorageType::kTexture2D}) {
      ::ml_drift::CreateGpuModelInfo info;
      info.precision = precision;
      info.storage_type = storage;
      for (Pattern p : {Pattern::kGate, Pattern::kGateFirst, Pattern::kSlice, Pattern::kTopK}) {
        for (int variant : {0, 1}) {
          SCOPED_TRACE(static_cast<int>(p));
          SCOPED_TRACE(ToString(precision));
          SCOPED_TRACE(ToString(storage));
          DecodeGraph base(p, variant * 128, variant ? 7 : 4);
          DecodeGraph patch(p, variant * 128, variant ? 7 : 4);
          std::vector<TensorFloat32> data;
          for (const Value* v : base.graph.inputs()) {
            TensorFloat32 input;
            input.shape = v->tensor.shape;
            input.data.resize(input.shape.DimensionsProduct());
            for (int i = 0; i < input.data.size(); ++i) {
              input.data[i] = value(rng);
              if (p == Pattern::kTopK && variant) input.data[i] = (i % 11) * 0.25f;
            }
            input.data[0] = -0.0f;
            if (p == Pattern::kTopK && !data.empty()) {
              // The gather result exposes every selected integer id exactly.
              for (int i = 0; i < input.data.size(); ++i) input.data[i] = i;
            }
            data.push_back(std::move(input));
          }
          std::vector<TensorFloat32> old_results, new_results;
          auto status = RunDecodeGraph(base, false, env, info, data, &old_results);
          ASSERT_TRUE(status.ok()) << status;
          status = RunDecodeGraph(patch, true, env, info, data, &new_results);
          ASSERT_TRUE(status.ok()) << status;
          ASSERT_EQ(old_results.size(), new_results.size());
          for (int i = 0; i < old_results.size(); ++i) {
            const auto& a = old_results[i];
            const auto& b = new_results[i];
            ASSERT_EQ(a.shape, b.shape);
            ASSERT_EQ(a.data.size(), b.data.size());
            ASSERT_FALSE(a.data.empty());
            EXPECT_EQ(std::memcmp(a.data.data(), b.data.data(), a.data.size() * sizeof(float)), 0);
          }
        }
      }
    }
  }
}
}  // namespace
}  // namespace litert::ml_drift::testing
