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

#include "ml_drift_delegate/delegate/deduplicate_gpu_quantize.h"

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "testing/base/public/gunit.h"
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift

namespace litert::ml_drift {
namespace {

using ::ml_drift::BHWC;
using ::ml_drift::CalculationsPrecision;
using ::ml_drift::CreateGpuModelInfo;
using ::ml_drift::DataType;
using ::ml_drift::GpuInfo;
using ::ml_drift::GpuModel;
using ::ml_drift::GpuModelBuilder;
using ::ml_drift::GpuNode;
using ::ml_drift::GPUOperation;
using ::ml_drift::PackedType;
using ::ml_drift::TensorDescriptor;
using ::ml_drift::TensorStorageType;
using ::ml_drift::ValueId;

GpuInfo MakeTestGpuInfo() {
  GpuInfo gpu_info;
  gpu_info.gpu_api = ::ml_drift::GpuApi::kMetal;
  gpu_info.vendor = ::ml_drift::GpuVendor::kApple;
  gpu_info.apple_info = ::ml_drift::AppleInfo("apple m5 max");
  gpu_info.supported_wave_sizes = {32};
  gpu_info.metal_info.language_version =
      ::ml_drift::MetalLanguageVersion::kMetal3_2;
  gpu_info.metal_info.max_work_group_size_x = 1024;
  gpu_info.metal_info.max_work_group_size_y = 1024;
  gpu_info.metal_info.max_work_group_size_z = 1024;
  gpu_info.metal_info.buffer_max_size = 1024ULL * 1024 * 1024;
  return gpu_info;
}

int CountNodesNamedPrefix(const GpuModel& model, const std::string& prefix) {
  int count = 0;
  for (const GpuNode& node : model.nodes) {
    if (node.name.rfind(prefix, 0) == 0) {
      ++count;
    }
  }
  return count;
}

GpuNode MakeDummyConsumer(const std::string& name, std::vector<ValueId> inputs,
                          ValueId output) {
  GpuNode node;
  node.name = name;
  node.inputs = std::move(inputs);
  node.outputs = {output};
  node.gpu_operation = std::make_unique<GPUOperation>();
  node.gpu_operation->code_ = "MAIN_FUNCTION($0) {}";
  return node;
}

TEST(DeduplicateGpuQuantizeTest, DeduplicatesIdenticalQuantizeNodes) {
  const GpuInfo gpu_info = MakeTestGpuInfo();
  GpuModelBuilder builder(gpu_info, {}, CalculationsPrecision::kF16,
                          TensorStorageType::kBuffer);
  auto src = builder.AddTensor(BHWC(1, 1, 128, 2048), DataType::kFloat16);
  auto q0 = builder.Quantize(src, PackedType::kInt8C4,
                             /*calculate_sum=*/false, /*symmetric=*/false);
  auto q1 = builder.Quantize(src, PackedType::kInt8C4,
                             /*calculate_sum=*/false, /*symmetric=*/false);
  auto q2 = builder.Quantize(src, PackedType::kInt8C4,
                             /*calculate_sum=*/false, /*symmetric=*/false);

  GpuModel model;
  ASSERT_TRUE(builder
                  .GetGpuModel({src.id},
                               {q0[0].id, q0[1].id, q1[0].id, q1[1].id,
                                q2[0].id, q2[1].id},
                               &model)
                  .ok());

  // Replace graph outputs with downstream consumers so the quantize outputs
  // are internal transients (matching `FullyConnectedInt8Quantized...`).
  const ValueId out0 = 9001;
  const ValueId out1 = 9002;
  const ValueId out2 = 9003;
  for (ValueId oid : {out0, out1, out2}) {
    TensorDescriptor desc(DataType::kFloat16, TensorStorageType::kBuffer,
                          ::ml_drift::Layout::kHWC);
    desc.SetBHWCShape(BHWC(1, 1, 128, 256));
    model.tensors[oid] = desc;
  }
  model.nodes.push_back(MakeDummyConsumer("conv0", {q0[0].id, q0[1].id}, out0));
  model.nodes.push_back(MakeDummyConsumer("conv1", {q1[0].id, q1[1].id}, out1));
  model.nodes.push_back(MakeDummyConsumer("conv2", {q2[0].id, q2[1].id}, out2));
  model.output_ids_and_refs = {{out0, 0}, {out1, 1}, {out2, 2}};

  ASSERT_EQ(CountNodesNamedPrefix(model, "quantize_"), 3);
  CreateGpuModelInfo create_info;
  EXPECT_EQ(DeduplicateGpuQuantizeOps(create_info, &model), 2);
  EXPECT_EQ(CountNodesNamedPrefix(model, "quantize_"), 1);

  // All three consumers now share the canonical quantize outputs.
  const ValueId canon_q = q0[0].id;
  const ValueId canon_p = q0[1].id;
  for (const GpuNode& node : model.nodes) {
    if (node.name == "conv0" || node.name == "conv1" || node.name == "conv2") {
      EXPECT_EQ(node.inputs, (std::vector<ValueId>{canon_q, canon_p}));
    }
  }
  // Dead duplicate tensors are removed while canonical tensors stay present.
  EXPECT_TRUE(model.tensors.contains(canon_q));
  EXPECT_TRUE(model.tensors.contains(canon_p));
  EXPECT_FALSE(model.tensors.contains(q1[0].id));
  EXPECT_FALSE(model.tensors.contains(q1[1].id));
  EXPECT_FALSE(model.tensors.contains(q2[0].id));
  EXPECT_FALSE(model.tensors.contains(q2[1].id));
}

TEST(DeduplicateGpuQuantizeTest,
     SubsumesCalculateSumAndDistinguishesSymmetricModes) {
  const GpuInfo gpu_info = MakeTestGpuInfo();
  GpuModelBuilder builder(gpu_info, {}, CalculationsPrecision::kF16,
                          TensorStorageType::kBuffer);
  auto src = builder.AddTensor(BHWC(1, 1, 64, 512), DataType::kFloat16);
  // First emits `calculate_sum=false` (c=2), then `calculate_sum=true` (c=3):
  // the canonical node must be promoted in place to c=3, and subsequent c=2
  // and c=3 asymmetric nodes must reuse it, while symmetric stays distinct.
  auto q_asym_nosum =
      builder.Quantize(src, PackedType::kInt8C4, /*calculate_sum=*/false,
                       /*symmetric=*/false);
  auto q_asym_sum =
      builder.Quantize(src, PackedType::kInt8C4, /*calculate_sum=*/true,
                       /*symmetric=*/false);
  auto q_sym_nosum =
      builder.Quantize(src, PackedType::kInt8C4, /*calculate_sum=*/false,
                       /*symmetric=*/true);
  auto q_asym_nosum_late =
      builder.Quantize(src, PackedType::kInt8C4, /*calculate_sum=*/false,
                       /*symmetric=*/false);
  auto q_asym_sum_dup =
      builder.Quantize(src, PackedType::kInt8C4, /*calculate_sum=*/true,
                       /*symmetric=*/false);

  GpuModel model;
  ASSERT_TRUE(builder
                  .GetGpuModel(
                      {src.id},
                      {q_asym_nosum[0].id, q_asym_nosum[1].id, q_asym_sum[0].id,
                       q_asym_sum[1].id, q_sym_nosum[0].id, q_sym_nosum[1].id,
                       q_asym_nosum_late[0].id, q_asym_nosum_late[1].id,
                       q_asym_sum_dup[0].id, q_asym_sum_dup[1].id},
                      &model)
                  .ok());

  const ValueId out0 = 9100;
  const ValueId out1 = 9101;
  const ValueId out2 = 9102;
  const ValueId out3 = 9103;
  for (ValueId oid : {out0, out1, out2, out3}) {
    TensorDescriptor desc(DataType::kFloat16, TensorStorageType::kBuffer,
                          ::ml_drift::Layout::kHWC);
    desc.SetBHWCShape(BHWC(1, 1, 64, 64));
    model.tensors[oid] = desc;
  }
  model.nodes.push_back(MakeDummyConsumer(
      "c_nosum_first", {q_asym_nosum[0].id, q_asym_nosum[1].id}, out0));
  model.nodes.push_back(
      MakeDummyConsumer("c_sum", {q_asym_sum[0].id, q_asym_sum[1].id}, out1));
  model.nodes.push_back(MakeDummyConsumer(
      "c_nosum_late", {q_asym_nosum_late[0].id, q_asym_nosum_late[1].id},
      out2));
  model.nodes.push_back(MakeDummyConsumer(
      "c_sum_dup", {q_asym_sum_dup[0].id, q_asym_sum_dup[1].id}, out3));
  model.output_ids_and_refs = {{out0, 0}, {out1, 1}, {out2, 2}, {out3, 3}};

  CreateGpuModelInfo create_info;
  EXPECT_EQ(DeduplicateGpuQuantizeOps(create_info, &model), 3);
  EXPECT_EQ(CountNodesNamedPrefix(model, "quantize_"), 2);

  // Canonical asymmetric params tensor was promoted in place from c=2 to c=3
  // and its shader now writes `final_value.z`.
  EXPECT_EQ(model.tensors.at(q_asym_nosum[1].id).GetBHWDCShape().c, 3);
  EXPECT_NE(model.nodes[0].gpu_operation->code_.find("final_value.z"),
            std::string::npos);
  for (const GpuNode& node : model.nodes) {
    if (node.name == "c_nosum_first" || node.name == "c_sum" ||
        node.name == "c_nosum_late" || node.name == "c_sum_dup") {
      EXPECT_EQ(node.inputs,
                (std::vector<ValueId>{q_asym_nosum[0].id, q_asym_nosum[1].id}));
    }
  }
  // Symmetric quantize remains separate and untouched.
  EXPECT_TRUE(model.tensors.contains(q_sym_nosum[0].id));
  EXPECT_TRUE(model.tensors.contains(q_sym_nosum[1].id));
}

TEST(DeduplicateGpuQuantizeTest, ReusesEarlierCalculateSumForLaterNoSum) {
  const GpuInfo gpu_info = MakeTestGpuInfo();
  GpuModelBuilder builder(gpu_info, {}, CalculationsPrecision::kF16,
                          TensorStorageType::kBuffer);
  auto src = builder.AddTensor(BHWC(1, 1, 64, 512), DataType::kFloat16);
  auto q_sum = builder.Quantize(src, PackedType::kInt8C4,
                                /*calculate_sum=*/true, /*symmetric=*/false);
  auto q_nosum = builder.Quantize(src, PackedType::kInt8C4,
                                  /*calculate_sum=*/false, /*symmetric=*/false);

  GpuModel model;
  ASSERT_TRUE(
      builder
          .GetGpuModel({src.id},
                       {q_sum[0].id, q_sum[1].id, q_nosum[0].id, q_nosum[1].id},
                       &model)
          .ok());
  const ValueId out = 9200;
  TensorDescriptor desc(DataType::kFloat16, TensorStorageType::kBuffer,
                        ::ml_drift::Layout::kHWC);
  desc.SetBHWCShape(BHWC(1, 1, 64, 64));
  model.tensors[out] = desc;
  model.nodes.push_back(
      MakeDummyConsumer("consumer", {q_nosum[0].id, q_nosum[1].id}, out));
  model.output_ids_and_refs = {{out, 0}};

  CreateGpuModelInfo create_info;
  EXPECT_EQ(DeduplicateGpuQuantizeOps(create_info, &model), 1);
  EXPECT_EQ(CountNodesNamedPrefix(model, "quantize_"), 1);
  EXPECT_EQ(model.tensors.at(q_sum[1].id).GetBHWDCShape().c, 3);
  EXPECT_EQ(model.nodes.back().inputs,
            (std::vector<ValueId>{q_sum[0].id, q_sum[1].id}));
  EXPECT_FALSE(model.tensors.contains(q_nosum[0].id));
  EXPECT_FALSE(model.tensors.contains(q_nosum[1].id));
}

TEST(DeduplicateGpuQuantizeTest, SkipsProtectedOutputsAndMutableSources) {
  const GpuInfo gpu_info = MakeTestGpuInfo();
  GpuModelBuilder builder(gpu_info, {}, CalculationsPrecision::kF16,
                          TensorStorageType::kBuffer);
  auto src = builder.AddTensor(BHWC(1, 1, 32, 256), DataType::kFloat16);
  auto q0 = builder.Quantize(src, PackedType::kInt8C4, false, false);
  auto q1 = builder.Quantize(src, PackedType::kInt8C4, false, false);

  GpuModel model;
  ASSERT_TRUE(builder
                  .GetGpuModel({src.id},
                               {q0[0].id, q0[1].id, q1[0].id, q1[1].id}, &model)
                  .ok());

  // Graph outputs must never be eliminated.
  CreateGpuModelInfo create_info;
  EXPECT_EQ(DeduplicateGpuQuantizeOps(create_info, &model), 0);
  EXPECT_EQ(CountNodesNamedPrefix(model, "quantize_"), 2);

  // External mutable sources must never be deduplicated.
  model.output_ids_and_refs.clear();
  create_info.external_mutable_tensors[src.id] = src.tensor_desc;
  EXPECT_EQ(DeduplicateGpuQuantizeOps(create_info, &model), 0);
  EXPECT_EQ(CountNodesNamedPrefix(model, "quantize_"), 2);
}

TEST(DeduplicateGpuQuantizeTest, RespectsOptionalTags) {
  const GpuInfo gpu_info = MakeTestGpuInfo();
  GpuModelBuilder builder(gpu_info, {}, CalculationsPrecision::kF16,
                          TensorStorageType::kBuffer);
  auto src = builder.AddTensor(BHWC(1, 1, 32, 256), DataType::kFloat16);
  auto q0 = builder.Quantize(src, PackedType::kInt8C4, false, false);
  auto q1 = builder.Quantize(src, PackedType::kInt8C4, false, false);

  GpuModel model;
  ASSERT_TRUE(builder
                  .GetGpuModel({src.id},
                               {q0[0].id, q0[1].id, q1[0].id, q1[1].id}, &model)
                  .ok());
  model.output_ids_and_refs.clear();
  model.nodes[0].optional_tag = {1};
  model.nodes[1].optional_tag = {2};

  CreateGpuModelInfo create_info;
  EXPECT_EQ(DeduplicateGpuQuantizeOps(create_info, &model), 0);
  EXPECT_EQ(CountNodesNamedPrefix(model, "quantize_"), 2);
}

}  // namespace
}  // namespace litert::ml_drift
