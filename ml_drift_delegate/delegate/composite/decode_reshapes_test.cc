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

#include "ml_drift_delegate/delegate/composite/decode_reshapes.h"

#include <algorithm>
#include <any>
#include <string>
#include <vector>

#include "testing/base/public/gunit.h"
#include "absl/algorithm/container.h"  // from @com_google_absl
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/decode_reshapes_test_graph.h"

namespace litert::ml_drift::testing {
namespace {

TEST(DecodeReshapes, PreservesGateOperandOrderAndConsumers) {
  for (Pattern pattern : {Pattern::kGate, Pattern::kGateFirst}) {
    DecodeGraph g(pattern);
    const int slot = pattern == Pattern::kGateFirst ? 0 : 1;
    const auto rows = g.intermediate->id;
    const auto* reshape = g.graph.FindProducer(rows);
    auto* gate = g.graph.FindInputs(reshape->id)[0];
    auto* x = g.graph.FindInputs(g.candidate->id)[1 - slot];
    auto* add = g.graph.FindConsumers(g.result->id)[0];
    auto* sum = g.graph.FindOutputs(add->id)[0];
    g.Add(OperationType::kAbs, {gate}, {g.Tensor(gate->tensor.shape)});
    g.Add(OperationType::kAbs, {g.result}, {g.Tensor(g.result->tensor.shape)});
    const auto before = g.graph.nodes().size();
    ASSERT_TRUE(FuseDecodeReshapes(&g.graph).ok());
    EXPECT_EQ(g.graph.nodes().size(), before - 1);
    EXPECT_EQ(g.graph.GetValue(rows), nullptr);
    ASSERT_EQ(g.candidate->operation.type, kStreamGateMulType);
    EXPECT_EQ(std::any_cast<int>(g.candidate->operation.attributes), slot);
    EXPECT_EQ(g.graph.FindInputs(g.candidate->id)[slot], gate);
    EXPECT_EQ(g.graph.FindInputs(g.candidate->id)[1 - slot], x);
    EXPECT_EQ(g.graph.FindProducer(g.result->id), g.candidate);
    EXPECT_EQ(g.graph.FindConsumers(g.result->id).size(), 2u);
    EXPECT_EQ(g.graph.FindProducer(sum->id), add);
    ASSERT_TRUE(FuseDecodeReshapes(&g.graph).ok());
    EXPECT_EQ(g.graph.nodes().size(), before - 1);
  }
}

TEST(DecodeReshapes, RejectsObservableConvertedOrMisShapedGateRows) {
  for (auto edit : std::vector<void (*)(DecodeGraph&)>{
           [](DecodeGraph& g) {
             g.Add(OperationType::kAbs, {g.intermediate},
                   {g.Tensor(g.intermediate->tensor.shape)});
           },
           [](DecodeGraph& g) { g.graph.AddKnownGraphOutput(g.intermediate); },
           [](DecodeGraph& g) {
             g.intermediate->tensor.is_variable_input = true;
           },
           [](DecodeGraph& g) {
             g.intermediate->tensor.type = DataType::kFloat16;
           },
           [](DecodeGraph& g) { g.intermediate->quant_params.emplace(); },
           [](DecodeGraph& g) {
             auto* reshape = g.graph.FindProducer(g.intermediate->id);
             g.graph.FindInputs(reshape->id)[0]->tensor.shape =
                 BHWC(1, 1, 2, 2);
           },
           [](DecodeGraph& g) {
             g.graph.FindInputs(g.candidate->id)[0]->tensor.shape =
                 BHWC(1, 4, 1, 512);
           },
           [](DecodeGraph& g) { g.result->tensor.shape = BHWC(1, 4, 1, 2048); },
           [](DecodeGraph& g) {
             g.graph.FindProducer(g.intermediate->id)->operation.attributes =
                 ::ml_drift::ReshapeAttributes{BHWC(1, 4, 1, 1)};
           }}) {
    DecodeGraph g(Pattern::kGate);
    edit(g);
    auto before = g.graph.nodes();
    ASSERT_TRUE(FuseDecodeReshapes(&g.graph).ok());
    EXPECT_EQ(g.graph.nodes(), before);
    EXPECT_EQ(g.candidate->operation.type, ToString(OperationType::kMul));
  }
}

TEST(DecodeReshapes, RejectsObservableAndUnalignedSlices) {
  for (auto edit : std::vector<void (*)(DecodeGraph&)>{
           [](DecodeGraph& g) { g.graph.AddKnownGraphOutput(g.intermediate); },
           [](DecodeGraph& g) {
             g.intermediate->tensor.is_variable_input = true;
           },
           [](DecodeGraph& g) { g.result->quant_params.emplace(); },
           [](DecodeGraph& g) { g.result->tensor.type = DataType::kFloat16; },
           [](DecodeGraph& g) {
             g.Add(OperationType::kAbs, {g.intermediate},
                   {g.Tensor(g.intermediate->tensor.shape)});
           },
           [](DecodeGraph& g) {
             g.candidate->operation.attributes = ::ml_drift::SliceAttributes{
                 BHWC(0, 0, 0, 1), BHWC(1, 1, 1, 513), BHWC(1, 1, 1, 1)};
           },
           [](DecodeGraph& g) {
             std::any_cast<::ml_drift::SliceAttributes&>(
                 g.candidate->operation.attributes)
                 .strides.c = 2;
           },
           [](DecodeGraph& g) { g.graph.AddKnownGraphOutput(g.result); }}) {
    DecodeGraph g(Pattern::kSlice);
    edit(g);
    auto before = g.graph.nodes();
    ASSERT_TRUE(FuseDecodeReshapes(&g.graph).ok());
    EXPECT_EQ(before, g.graph.nodes());
    EXPECT_EQ(g.candidate->operation.type, ToString(OperationType::kSlice));
  }
}

::ml_drift::GpuInfo MetalGpuForLowering() {
  ::ml_drift::GpuInfo gpu;
  ::ml_drift::GetGpuInfoFromDeviceDescription("Apple M4 Max",
                                              ::ml_drift::GpuApi::kMetal, &gpu);
  gpu.metal_info.buffer_max_size = 256 << 20;
  gpu.metal_info.image2d_max_width = gpu.metal_info.image2d_max_height = 16384;
  gpu.metal_info.max_work_group_size_x = gpu.metal_info.max_work_group_size_y =
      gpu.metal_info.max_work_group_size_z = 1024;
  return gpu;
}

TEST(DecodeReshapes, KeepsFullTopKValueWriteBeforeSoleNegConsumer) {
  DecodeGraph g(Pattern::kTopKWithNeg);
  const auto neg_output = g.graph.outputs()[0]->id;
  ::ml_drift::CreateGpuModelInfo info;
  info.precision = ::ml_drift::CalculationsPrecision::kF32;
  info.storage_type = ::ml_drift::TensorStorageType::kBuffer;
  ::ml_drift::GpuModel model;
  auto status = g.Lower(true, MetalGpuForLowering(), info, &model);
  ASSERT_TRUE(status.ok()) << status;
  EXPECT_EQ(g.candidate->operation.type, ToString(OperationType::kTopK));

  // Only the two ranking steps have both a value and an index output.
  int partial_writers = 0;
  int neg_writers = 0;
  for (const auto& node : model.nodes) {
    if (node.outputs.size() == 2) {
      ++partial_writers;
      EXPECT_NE(node.outputs[0], neg_output);
    } else if (node.outputs == std::vector<::ml_drift::ValueId>{neg_output}) {
      ++neg_writers;
    }
  }
  EXPECT_EQ(partial_writers, 2);
  EXPECT_EQ(neg_writers, 1);
}

TEST(DecodeReshapes, KeepsFullWriteWhenTwoValueReadersCanMerge) {
  DecodeGraph g(Pattern::kTopKWithNeg);
  auto* neg = g.graph.FindConsumers(g.intermediate->id)[0];
  auto* negated = g.graph.FindOutputs(neg->id)[0];
  auto* absolute = g.Tensor(negated->tensor.shape);
  g.Add(OperationType::kAbs, {g.intermediate}, {absolute});
  g.Add(OperationType::kAdd, {negated, absolute},
        {g.Tensor(absolute->tensor.shape)});

  ASSERT_TRUE(FuseDecodeReshapes(&g.graph).ok());
  EXPECT_EQ(g.candidate->operation.type, ToString(OperationType::kTopK));
}

TEST(DecodeReshapes, RequiresPrivateSingleRowTopEightResults) {
  for (auto edit : std::vector<void (*)(DecodeGraph&)>{
           [](DecodeGraph& g) { g.result->tensor.is_variable_input = true; },
           [](DecodeGraph& g) { g.graph.AddKnownGraphOutput(g.intermediate); },
           [](DecodeGraph& g) {
             g.candidate->operation.attributes = ::ml_drift::TopKAttributes{4};
           },
           [](DecodeGraph& g) {
             g.graph.FindInputs(g.candidate->id)[0]->tensor.shape.h = 2;
           },
           [](DecodeGraph& g) {
             g.graph.FindInputs(g.candidate->id)[0]->tensor.shape.c = 16388;
           },
           [](DecodeGraph& g) {
             g.result->tensor.type = DataType::kFloat32;
           }}) {
    DecodeGraph g(Pattern::kTopK);
    edit(g);
    ASSERT_TRUE(FuseDecodeReshapes(&g.graph).ok());
    EXPECT_EQ(g.candidate->operation.type, ToString(OperationType::kTopK));
  }
}

TEST(DecodeReshapes, RemovesDispatchesInMetalLowering) {
  const auto gpu = MetalGpuForLowering();
  for (auto precision : {::ml_drift::CalculationsPrecision::kF32,
                         ::ml_drift::CalculationsPrecision::kF16}) {
    for (auto storage : {::ml_drift::TensorStorageType::kBuffer,
                         ::ml_drift::TensorStorageType::kTexture2D}) {
      ::ml_drift::CreateGpuModelInfo info;
      info.precision = precision;
      info.storage_type = storage;
      for (Pattern pattern : {Pattern::kGate, Pattern::kGateFirst,
                              Pattern::kSlice, Pattern::kTopK}) {
        DecodeGraph base(pattern), patched(pattern);
        ::ml_drift::GpuModel old_model, new_model;
        auto status = base.Lower(false, gpu, info, &old_model);
        ASSERT_TRUE(status.ok()) << status;
        status = patched.Lower(true, gpu, info, &new_model);
        ASSERT_TRUE(status.ok()) << status;
        const int removed = pattern == Pattern::kTopK ? 2 : 1;
        auto names = [](const ::ml_drift::GpuModel& model) {
          std::vector<std::string> result;
          for (const auto& n : model.nodes) result.push_back(n.name);
          return result;
        };
        auto old_names = names(old_model);
        auto new_names = names(new_model);
        SCOPED_TRACE(::testing::PrintToString(old_names) + " -> " +
                     ::testing::PrintToString(new_names));
        EXPECT_EQ(new_model.nodes.size() + removed, old_model.nodes.size());
        EXPECT_EQ(
            std::count(new_names.begin(), new_names.end(), "reshape") + removed,
            std::count(old_names.begin(), old_names.end(), "reshape"));
        if (pattern == Pattern::kTopK) {
          for (const std::string step : {"top_k step 0", "top_k step 1"}) {
            const auto old_pos = absl::c_find(old_names, step);
            const auto new_pos = absl::c_find(new_names, step);
            ASSERT_NE(old_pos, old_names.end());
            ASSERT_NE(new_pos, new_names.end());
            const auto& old_step = old_model.nodes[old_pos - old_names.begin()];
            const auto& new_step = new_model.nodes[new_pos - new_names.begin()];
            EXPECT_EQ(new_step.outputs,
                      (std::vector<::ml_drift::ValueId>{
                          patched.intermediate->id, patched.result->id}));
            // The final texture descriptors may implement writes through
            // buffer views. Buffer mode has identical emitted Metal source.
            if (storage == ::ml_drift::TensorStorageType::kBuffer) {
              EXPECT_EQ(new_step.gpu_operation->code_,
                        old_step.gpu_operation->code_);
            }
            if (step == "top_k step 1") {
              ASSERT_EQ(new_step.inputs.size(), 3);
              EXPECT_EQ(new_step.inputs[1], new_step.outputs[0]);
              EXPECT_EQ(new_step.inputs[2], new_step.outputs[1]);
            }
          }
        }
      }
    }
  }
}

}  // namespace
}  // namespace litert::ml_drift::testing
