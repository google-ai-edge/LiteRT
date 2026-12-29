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

#include "ml_drift_delegate/delegate/composite/moe_experts_kernel.h"

#include <algorithm>
#include <any>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "ml_drift/common/access_type.h"  // from @ml_drift
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_generated.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_util.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/kernel_info.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_tensor.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/task/tuning_type.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift
#include "ml_drift/common/util.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/ir/moe_experts_parser.h"
#include "ml_drift_delegate/delegate/composite/litert_op_selector.h"
#include "ml_drift_delegate/delegate/composite/moe_experts_parser.h"
#include "ml_drift_delegate/tflite/convert/convert_testing_utils.h"
#include "ml_drift_delegate/tflite/object_reader.h"
#include "ml_drift_delegate/tflite/shared_const_tensor_map.h"
#include "tflite/builtin_ops.h"
#include "tflite/c/common.h"
#include "tflite/interpreter.h"

namespace litert::ml_drift {
namespace {

class FixedShapeTensor : public ::ml_drift::GpuSpatialTensor {
 public:
  explicit FixedShapeTensor(const ::ml_drift::TensorDescriptor& desc)
      : desc_(desc), shape_(desc.GetBHWDCShape()) {}
  int Width() const override { return shape_.w; }
  int Height() const override { return shape_.h; }
  int Depth() const override { return shape_.d; }
  int Channels() const override { return shape_.c; }
  int Slices() const override { return ::ml_drift::DivideRoundUp(shape_.c, 4); }
  int Batch() const override { return shape_.b; }
  ::ml_drift::TensorDescriptor GetDescriptor() const override { return desc_; }

 private:
  ::ml_drift::TensorDescriptor desc_;
  ::ml_drift::BHWDC shape_;
};

MoeScaleTensor MakeMoeScale(int out_channels, int num_experts, int num_blocks) {
  MoeScaleTensor scale;
  scale.shape = ::ml_drift::OHWI(out_channels, num_experts, 1, num_blocks);
  scale.data.assign(out_channels * num_experts * num_blocks, 0.25f);
  return scale;
}

void BuildAndVerifyMoeGpuModel(
    int sequence_size, int num_experts, int num_active_experts, int model_dim,
    int hidden_dim, ir::MoeExpertsAttributes::WeightType weight_type,
    int num_blocks, ::ml_drift::GpuModel* gpu_model,
    const ::ml_drift::GpuInfo& gpu_info,
    ir::MoeExpertsAttributes::Activation activation =
        ir::MoeExpertsAttributes::Activation::kGeluTanh,
    float gate_softcap = 0.0f, float up_softcap = 0.0f,
    ::ml_drift::TensorStorageType default_storage =
        ::ml_drift::TensorStorageType::kBuffer,
    float weight_zero_point = 0.0f, int hidden_rot_d = 0,
    bool use_hidden_rot_q1 = false) {
  ::ml_drift::CreateGpuModelInfo create_info;
  create_info.precision = ::ml_drift::CalculationsPrecision::kF32;
  ::ml_drift::GpuModelBuilderOptions builder_options;
  builder_options.storage = default_storage;
  ::ml_drift::GpuModelBuilder model_builder(gpu_info, builder_options);

  auto src =
      model_builder.AddTensor(::ml_drift::BHWC(1, 1, sequence_size, model_dim),
                              ::ml_drift::DataType::kFloat32);
  auto top_weights = model_builder.AddTensor(
      ::ml_drift::BHWC(1, 1, sequence_size, num_active_experts),
      ::ml_drift::DataType::kFloat32);
  auto top_indices = model_builder.AddTensor(
      ::ml_drift::BHWC(1, 1, sequence_size, num_active_experts),
      ::ml_drift::DataType::kInt32);

  ::ml_drift::DataType weight_data_type = ::ml_drift::DataType::kFloat32;
  if (weight_type == ir::MoeExpertsAttributes::WeightType::kInt8) {
    weight_data_type = ::ml_drift::DataType::kInt8;
  } else if (weight_type == ir::MoeExpertsAttributes::WeightType::kInt4) {
    weight_data_type = ::ml_drift::DataType::kInt4;
  } else if (weight_type == ir::MoeExpertsAttributes::WeightType::kInt2) {
    weight_data_type = ::ml_drift::DataType::kInt2;
  }

  auto add_weight_tensor = [&](int out_ch, int in_ch) {
    if (weight_type == ir::MoeExpertsAttributes::WeightType::kInt4 ||
        weight_type == ir::MoeExpertsAttributes::WeightType::kInt2) {
      ::ml_drift::TensorDescriptor desc(weight_data_type,
                                        ::ml_drift::TensorStorageType::kBuffer,
                                        ::ml_drift::Layout::kLinear);
      desc.SetBHWCShape(::ml_drift::BHWC(out_ch, num_experts, 1, in_ch));
      return model_builder.AddTensor(desc);
    }
    return model_builder.AddTensor(
        ::ml_drift::BHWC(out_ch, num_experts, 1, in_ch), weight_data_type);
  };

  auto gate_weight = add_weight_tensor(hidden_dim, model_dim);
  auto ff1_weight = add_weight_tensor(hidden_dim, model_dim);
  auto linear_weight = add_weight_tensor(model_dim, hidden_dim);
  auto per_expert_scale = model_builder.AddTensor(
      ::ml_drift::BHWC(1, 1, 1, num_experts), ::ml_drift::DataType::kFloat32);
  auto dst =
      model_builder.AddTensor(::ml_drift::BHWC(1, 1, sequence_size, model_dim),
                              ::ml_drift::DataType::kFloat32);

  ir::MoeExpertsAttributes attr;
  attr.num_experts = num_experts;
  attr.num_active_experts = num_active_experts;
  attr.model_dim = model_dim;
  attr.hidden_dim = hidden_dim;
  attr.weight_type = weight_type;
  attr.activation = activation;
  attr.gate_softcap = gate_softcap;
  attr.up_softcap = up_softcap;
  attr.weight_zero_point = weight_zero_point;
  if (hidden_rot_d > 0) {
    MoeScaleTensor q2;
    q2.shape = ::ml_drift::OHWI(hidden_rot_d, 1, 1, hidden_rot_d);
    q2.data.assign(q2.shape.DimensionsProduct(), 0.25f);
    attr.hidden_rot_q2 = std::move(q2);
    if (use_hidden_rot_q1) {
      const int m = hidden_dim / hidden_rot_d;
      MoeScaleTensor q1;
      q1.shape = ::ml_drift::OHWI(m, 1, 1, m);
      q1.data.assign(q1.shape.DimensionsProduct(), 0.25f);
      attr.hidden_rot_q1 = std::move(q1);
    }
  }
  if (weight_type != ir::MoeExpertsAttributes::WeightType::kFp32) {
    attr.ff_gate_scale = MakeMoeScale(hidden_dim, num_experts, num_blocks);
    attr.ff1_scale = MakeMoeScale(hidden_dim, num_experts, num_blocks);
    attr.linear_scale = MakeMoeScale(model_dim, num_experts, num_blocks);
  }

  auto make_ir_tensor =
      [](const ::ml_drift::GpuModelBuilder::TensorHandle& handle) {
        ::ml_drift::ir::IrTensor tensor(handle.id);
        tensor.desc = handle.tensor_desc;
        return tensor;
      };
  ::ml_drift::ir::IrTensor t_src = make_ir_tensor(src);
  ::ml_drift::ir::IrTensor t_top_weights = make_ir_tensor(top_weights);
  ::ml_drift::ir::IrTensor t_top_indices = make_ir_tensor(top_indices);
  ::ml_drift::ir::IrTensor t_gate = make_ir_tensor(gate_weight);
  ::ml_drift::ir::IrTensor t_ff1 = make_ir_tensor(ff1_weight);
  ::ml_drift::ir::IrTensor t_linear = make_ir_tensor(linear_weight);
  ::ml_drift::ir::IrTensor t_expert_scale = make_ir_tensor(per_expert_scale);
  ::ml_drift::ir::IrTensor t_dst = make_ir_tensor(dst);

  ::ml_drift::ir::IrOp node(0);
  node.attr = std::move(attr);

  ASSERT_OK(
      CreateMoeExpertsFromIrOp(create_info,
                               {&t_src, &t_top_weights, &t_top_indices, &t_gate,
                                &t_ff1, &t_linear, &t_expert_scale},
                               {&t_dst}, node, &model_builder));

  ASSERT_OK(model_builder.GetGpuModel(
      {src.id, top_weights.id, top_indices.id, gate_weight.id, ff1_weight.id,
       linear_weight.id, per_expert_scale.id},
      {dst.id}, gpu_model));

  // `GetGpuModel` already invokes `AssembleCode(gpu_info)` on every node.
  for (const auto& gpu_node : gpu_model->nodes) {
    ASSERT_NE(gpu_node.gpu_operation, nullptr);
    EXPECT_FALSE(gpu_node.gpu_operation->code_.empty())
        << "Empty assembled shader code for node: " << gpu_node.name;
  }
}

bool HasNodeWithSubstring(const ::ml_drift::GpuModel& gpu_model,
                          const std::string& substring) {
  for (const auto& node : gpu_model.nodes) {
    if (absl::StrContains(node.name, substring)) {
      return true;
    }
  }
  return false;
}

::ml_drift::GpuInfo MakeTestGpuInfo() {
  ::ml_drift::GpuInfo gpu_info;
  gpu_info.gpu_api = ::ml_drift::GpuApi::kOpenCl;
  gpu_info.opencl_info.max_work_group_size_x = 256;
  gpu_info.opencl_info.max_work_group_size_y = 256;
  gpu_info.opencl_info.max_work_group_size_z = 64;
  gpu_info.opencl_info.max_work_group_total_size = 256;
  return gpu_info;
}

TEST(MoeExpertsKernelTest, DecodeSingleTokenSkipsGatherAndFusesScaleReduction) {
  const ::ml_drift::GpuInfo gpu_info = MakeTestGpuInfo();
  ::ml_drift::GpuModel gpu_model;

  // sequence_size = 1, num_active_experts = 2, num_experts = 8 (1 * 2 <= 8).
  BuildAndVerifyMoeGpuModel(
      /*sequence_size=*/1, /*num_experts=*/8, /*num_active_experts=*/2,
      /*model_dim=*/16, /*hidden_dim=*/32,
      ir::MoeExpertsAttributes::WeightType::kFp32, /*num_blocks=*/1, &gpu_model,
      gpu_info);

  EXPECT_FALSE(HasNodeWithSubstring(gpu_model, "gather"));
  EXPECT_FALSE(HasNodeWithSubstring(gpu_model, "batched_matmul"));
  EXPECT_TRUE(HasNodeWithSubstring(gpu_model, "moe_scale_with_batch_ids"));
  EXPECT_FALSE(
      HasNodeWithSubstring(gpu_model, "moe_scale_with_batch_ids_from_packed"));
  EXPECT_FALSE(HasNodeWithSubstring(gpu_model, "init_inverse_experts_remap"));
  EXPECT_FALSE(HasNodeWithSubstring(gpu_model, "build_inverse_experts_remap"));
}

TEST(MoeExpertsKernelTest,
     MultiTokenNonPackedUsesGatherAndFusedScaleReduction) {
  const ::ml_drift::GpuInfo gpu_info = MakeTestGpuInfo();
  ::ml_drift::GpuModel gpu_model;

  // sequence_size = 2, num_active_experts = 2, num_experts = 8 (2 * 2 <= 8).
  BuildAndVerifyMoeGpuModel(
      /*sequence_size=*/2, /*num_experts=*/8, /*num_active_experts=*/2,
      /*model_dim=*/16, /*hidden_dim=*/32,
      ir::MoeExpertsAttributes::WeightType::kFp32, /*num_blocks=*/1, &gpu_model,
      gpu_info);

  EXPECT_TRUE(HasNodeWithSubstring(gpu_model, "gather"));
  EXPECT_FALSE(HasNodeWithSubstring(gpu_model, "batched_matmul"));
  EXPECT_TRUE(HasNodeWithSubstring(gpu_model, "moe_scale_with_batch_ids"));
  EXPECT_FALSE(
      HasNodeWithSubstring(gpu_model, "moe_scale_with_batch_ids_from_packed"));
}

TEST(MoeExpertsKernelTest,
     PrefillPackedGroupsUsesExpertsRemapAndFusedScaleReduction) {
  const ::ml_drift::GpuInfo gpu_info = MakeTestGpuInfo();
  ::ml_drift::GpuModel gpu_model;

  // sequence_size = 8, num_active_experts = 2, num_experts = 4 (8 * 2 > 4).
  BuildAndVerifyMoeGpuModel(
      /*sequence_size=*/8, /*num_experts=*/4, /*num_active_experts=*/2,
      /*model_dim=*/16, /*hidden_dim=*/32,
      ir::MoeExpertsAttributes::WeightType::kFp32, /*num_blocks=*/1, &gpu_model,
      gpu_info);

  EXPECT_TRUE(HasNodeWithSubstring(gpu_model, "experts_remap"));
  EXPECT_FALSE(HasNodeWithSubstring(gpu_model, "experts_remap_from"));
  EXPECT_FALSE(HasNodeWithSubstring(gpu_model, "transpose"));
  EXPECT_FALSE(HasNodeWithSubstring(gpu_model, "gather"));
  EXPECT_FALSE(HasNodeWithSubstring(gpu_model, "batched_matmul"));
  EXPECT_FALSE(HasNodeWithSubstring(gpu_model, "init_inverse_experts_remap"));
  EXPECT_TRUE(HasNodeWithSubstring(gpu_model, "build_inverse_experts_remap"));
  EXPECT_TRUE(
      HasNodeWithSubstring(gpu_model, "moe_scale_with_batch_ids_from_packed"));

  int build_idx = -1;
  int combine_idx = -1;
  for (int i = 0; i < static_cast<int>(gpu_model.nodes.size()); ++i) {
    const ::ml_drift::GpuNode& node = gpu_model.nodes[i];
    if (absl::StrContains(node.name, "build_inverse_experts_remap")) {
      build_idx = i;
      ASSERT_EQ(node.inputs.size(), 2);
      ASSERT_EQ(node.outputs.size(), 1);
      EXPECT_TRUE(absl::StrContains(node.gpu_operation->code_, "total_valid"));
      EXPECT_TRUE(absl::StrContains(node.gpu_operation->code_, "dst_idx"));
    } else if (absl::StrContains(node.name,
                                 "moe_scale_with_batch_ids_from_packed")) {
      combine_idx = i;
      ASSERT_EQ(node.inputs.size(), 7);
      EXPECT_TRUE(absl::StrContains(node.gpu_operation->code_, "total_valid"));
      EXPECT_TRUE(absl::StrContains(node.gpu_operation->code_, "inv_idx < 0"));
      EXPECT_TRUE(
          absl::StrContains(node.gpu_operation->code_, "packed_idx < 0"));
      EXPECT_TRUE(
          absl::StrContains(node.gpu_operation->code_, "coords.x != ae_id"));
      EXPECT_TRUE(
          absl::StrContains(node.gpu_operation->code_, "expert_id < 0"));
    }
  }
  ASSERT_GE(build_idx, 0);
  ASSERT_GT(combine_idx, build_idx);
  const ::ml_drift::ValueId inv_remap_id =
      gpu_model.nodes[build_idx].outputs[0];
  EXPECT_EQ(inv_remap_id, gpu_model.nodes[combine_idx].inputs[1]);
  int inv_remap_writers = 0;
  for (const auto& node : gpu_model.nodes) {
    for (::ml_drift::ValueId out_id : node.outputs) {
      if (out_id == inv_remap_id) {
        ++inv_remap_writers;
      }
    }
  }
  EXPECT_EQ(inv_remap_writers, 1);
}

TEST(MoeExpertsKernelTest,
     PrefillPackedGroupsPreservesGridsAfterDeserialization) {
  const ::ml_drift::GpuInfo gpu_info = MakeTestGpuInfo();
  ::ml_drift::GpuModel gpu_model;

  // sequence_size = 8, num_active_experts = 2, num_experts = 4 (8 * 2 > 4)
  // exercises the packed-groups path including custom-grid inverse remap and
  // packed scale-combine ops.
  BuildAndVerifyMoeGpuModel(
      /*sequence_size=*/8, /*num_experts=*/4, /*num_active_experts=*/2,
      /*model_dim=*/16, /*hidden_dim=*/32,
      ir::MoeExpertsAttributes::WeightType::kInt4, /*num_blocks=*/2, &gpu_model,
      gpu_info);

  // `GpuModelBuilder` leaves `GPUObjectDescriptor::access_type_` uninitialized
  // on model-level tensors, but `Encode` serializes it. Set it explicitly so
  // the round trip does not read uninitialized memory (MSan).
  for (auto& [id, desc] : gpu_model.tensors) {
    desc.SetAccess(::ml_drift::AccessType::kReadWrite);
  }
  for (auto& [id, desc] : gpu_model.const_tensors) {
    desc.SetAccess(::ml_drift::AccessType::kRead);
  }

  flatbuffers::FlatBufferBuilder builder;
  builder.Finish(::ml_drift::Encode(gpu_model, &builder));
  ::ml_drift::GpuModel restored_model;
  ASSERT_OK(::ml_drift::Decode(flatbuffers::GetRoot<::ml_drift::data::GpuModel>(
                                   builder.GetBufferPointer()),
                               &restored_model));
  ASSERT_EQ(restored_model.nodes.size(), gpu_model.nodes.size());

  bool saw_inv_remap = false;
  bool saw_packed_combine = false;
  for (size_t i = 0; i < gpu_model.nodes.size(); ++i) {
    const ::ml_drift::GpuNode& orig_node = gpu_model.nodes[i];
    const ::ml_drift::GpuNode& rest_node = restored_model.nodes[i];

    auto bind_and_recalculate = [](const ::ml_drift::GpuModel& model,
                                   const ::ml_drift::GpuNode& node) {
      std::vector<FixedShapeTensor> srcs;
      srcs.reserve(node.inputs.size());
      for (size_t j = 0; j < node.inputs.size(); ++j) {
        const ::ml_drift::ValueId id = node.inputs[j];
        const ::ml_drift::TensorDescriptor& desc =
            model.const_tensors.contains(id) ? model.const_tensors.at(id)
                                             : model.tensors.at(id);
        srcs.emplace_back(desc);
        node.gpu_operation->SetSrc(&srcs.back(), j);
      }
      std::vector<FixedShapeTensor> dsts;
      dsts.reserve(node.outputs.size());
      for (size_t j = 0; j < node.outputs.size(); ++j) {
        dsts.emplace_back(model.tensors.at(node.outputs[j]));
        node.gpu_operation->SetDst(&dsts.back(), j);
      }
      node.gpu_operation->RecalculateGridSize();
      node.gpu_operation->RecalculateWorkGroupsCount();
    };

    bind_and_recalculate(gpu_model, orig_node);
    bind_and_recalculate(restored_model, rest_node);

    const ::ml_drift::int3 orig_wg =
        orig_node.gpu_operation->GetWorkGroupsCount();
    EXPECT_GT(orig_wg.x, 0) << "Non-positive X work-group count on node " << i
                            << " (" << orig_node.name << ")";
    EXPECT_GT(orig_wg.y, 0) << "Non-positive Y work-group count on node " << i
                            << " (" << orig_node.name << ")";
    EXPECT_GT(orig_wg.z, 0) << "Non-positive Z work-group count on node " << i
                            << " (" << orig_node.name << ")";
    EXPECT_EQ(rest_node.gpu_operation->GetWorkGroupsCount(), orig_wg)
        << "Deserialized work-group count mismatch on node " << i << " ("
        << orig_node.name << ")";
    if (absl::StrContains(orig_node.name, "build_inverse_experts_remap")) {
      saw_inv_remap = true;
      EXPECT_EQ(rest_node.gpu_operation->tensor_to_grid_,
                ::ml_drift::TensorToGrid::kCustom);
    }
    if (absl::StrContains(orig_node.name,
                          "moe_scale_with_batch_ids_from_packed")) {
      saw_packed_combine = true;
      EXPECT_EQ(rest_node.gpu_operation->tensor_to_grid_,
                ::ml_drift::TensorToGrid::kCustom);
    }
  }
  EXPECT_TRUE(saw_inv_remap);
  EXPECT_TRUE(saw_packed_combine);
}

// Exercise the GraphFloat32 parser, not just the kernel with synthetic handles.
// Quantized projections use one signed value each: gate = -1, up = 0, down = 1.
void CheckExpertWeights(TfLiteType type, int bytes, int blocks, uint8_t one,
                        const std::vector<uint8_t>& expected_local_weights,
                        const TensorIndexToBufferIdMap& shared_buffers = {},
                        bool missing_gate_data = false) {
  using ::testing::HasSubstr;
  using ::testing::status::StatusIs;

  const bool quantized = type != kTfLiteFloat32;
  const std::vector<uint8_t> gate(bytes, quantized ? 0xff : 0);
  const std::vector<uint8_t> up(bytes, 0), down(bytes, one);
  const std::vector<uint8_t> scales(64 * 8 * blocks * sizeof(float), 0);
  const std::vector<uint8_t> expert_scale(8 * sizeof(float), 0);
  ir::SingleOpInterpreterBuilder builder(kTfLiteBuiltinCustom);
  builder.SetCustomName("moe");
  builder.AddInput(kTfLiteFloat32, {1, 4, 64});
  builder.AddInput(kTfLiteFloat32, {1, 4, 2});
  builder.AddInput(kTfLiteInt32, {1, 4, 2});
  for (const auto* weights : {&gate, &up, &down}) {
    builder.AddConstInput(type, {64, 8, 1, 64}, *weights);
    if (quantized) {
      builder.AddConstInput(kTfLiteFloat32, {64, 8, 1, blocks}, scales);
    }
  }
  builder.AddConstInput(kTfLiteFloat32, {1, 1, 1, 8}, expert_scale);
  builder.AddOutput(kTfLiteFloat32, {1, 4, 64});
  auto interpreter = builder.Build();
  auto* context = interpreter->primary_subgraph().context();
  const auto& [node, registration] = *interpreter->node_and_registration(0);
  ::ml_drift::GraphFloat32 graph;
  absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value;
  SharedConstTensorsMap shared;
  ObjectReader reader(&graph, context, &node, &tensor_to_value,
                      /*quant_conversion_map=*/nullptr,
                      shared_buffers.empty() ? nullptr : &shared_buffers,
                      /*tensor_to_external_buffer_id_map=*/nullptr, &shared);
  if (missing_gate_data) {
    // The tensor still declares its original byte count but has no host data.
    reader.GetInputTensor(3)->data.raw = nullptr;
  }
  MoeExpertsOperationParser parser;
  ASSERT_OK(parser.IsSupported(context, &node, &registration));
  parser.Parse(&node, &registration, &graph, &reader);
  ASSERT_THAT(shared, ::testing::SizeIs(shared_buffers.size()));
  EXPECT_THAT(graph.inputs(), ::testing::SizeIs(3 + shared.size()));
  // Supply the packed shapes that SharedMemoryManager exposes to the kernel.
  for (const auto& [id, tensor] : shared) {
    ASSERT_EQ(shared_buffers.count(tensor.tflite_tensor_id), 1);
    auto& ref = graph.GetValue(id)->tensor;
    if (ref.type == ::ml_drift::DataType::kFloat32) {
      ref.shape = ::ml_drift::BHWC(1, 8, 64 / 4, 4 * blocks);
    } else {
      ref.type = ::ml_drift::DataType::kUint8;
      ref.shape = ::ml_drift::BHWC(1, 1, 1, bytes);
    }
  }

  ::ml_drift::GpuInfo gpu_info;
  ::ml_drift::GetGpuInfoFromDeviceDescription(
      "Apple M4 Pro", ::ml_drift::GpuApi::kMetal, &gpu_info);
  gpu_info.metal_info.max_work_group_size_x = 1024;
  gpu_info.metal_info.max_work_group_size_y = 1024;
  gpu_info.metal_info.max_work_group_size_z = 1024;
  gpu_info.metal_info.buffer_max_size = 256 * 1024 * 1024;
  ::ml_drift::CreateGpuModelInfo info;
  info.precision = ::ml_drift::CalculationsPrecision::kF32;
  info.storage_type = ::ml_drift::TensorStorageType::kBuffer;
  LiteRtOpSelector selector(&info, &gpu_info);
  ::ml_drift::GpuModel model;
  const absl::Status status =
      ::ml_drift::GraphToGpuModel(graph, info, gpu_info, &model, &selector);
  if (missing_gate_data) {
    EXPECT_THAT(status, StatusIs(absl::StatusCode::kInvalidArgument,
                                 HasSubstr("Missing or truncated")));
    return;
  }
  ASSERT_OK(status);
  EXPECT_THAT(model.input_ids_and_refs, ::testing::SizeIs(3 + shared.size()));
  std::vector<::ml_drift::ValueId> consumed;
  for (const auto& op : model.nodes) {
    consumed.insert(consumed.end(), op.inputs.begin(), op.inputs.end());
  }
  for (const auto& [id, tensor] : shared) {
    EXPECT_THAT(consumed, ::testing::Contains(id));
  }
  std::vector<uint8_t> packed;
  for (const auto& [id, desc] : model.const_tensors) {
    if (desc.GetDataType() == ::ml_drift::DataType::kUint8 &&
        desc.GetData().size() == static_cast<size_t>(bytes)) {
      EXPECT_THAT(consumed, ::testing::Contains(id));
      packed.push_back(desc.GetData().front());
      EXPECT_THAT(desc.GetData(), ::testing::Each(desc.GetData().front()));
    }
  }
  EXPECT_THAT(packed,
              ::testing::UnorderedElementsAreArray(expected_local_weights));
}

TEST(MoeExpertsKernelTest, FloatWeightsUseSevenInputLayoutOnMetal) {
  CheckExpertWeights(kTfLiteFloat32, 64 * 8 * 64 * sizeof(float), /*blocks=*/0,
                     /*one=*/0, /*expected_local_weights=*/{});
}

TEST(MoeExpertsKernelTest, RejectsMissingNonSharedGateWeights) {
  CheckExpertWeights(kTfLiteInt8, 64 * 8 * 64, /*blocks=*/1, /*one=*/0x01,
                     /*expected_local_weights=*/{}, /*shared_buffers=*/{},
                     /*missing_gate_data=*/true);
}

TEST(MoeExpertsKernelTest, RejectsOversizedPaddedWeightsBeforeReadingData) {
  using ::testing::HasSubstr;
  using ::testing::status::StatusIs;

  ::ml_drift::GpuModelBuilder builder(MakeTestGpuInfo(), {});
  MoeExpertsAttributes attr;
  attr.weight_type = MoeExpertsAttributes::WeightType::kInt8;
  attr.num_experts = 2;
  attr.num_active_experts = 1;
  // The logical count fits in int, but rounding both channels to 32768
  // would require 2^31 elements. No weight storage should be needed here.
  attr.model_dim = 32767;
  attr.hidden_dim = 32767;
  attr.ff_gate_weight.emplace();
  attr.ff1_weight.emplace();
  attr.linear_weight.emplace();
  ::ml_drift::Node node{.id = 0};
  node.operation.attributes = attr;
  auto value = [&](int channels, ::ml_drift::DataType type) {
    const auto handle = builder.AddTensor(1, 1, 1, channels, type);
    return ::ml_drift::Value{.id = handle.id};
  };
  auto src = value(attr.model_dim, ::ml_drift::DataType::kFloat32);
  auto routing = value(1, ::ml_drift::DataType::kFloat32);
  auto indices = value(1, ::ml_drift::DataType::kInt32);
  auto scale = value(attr.num_experts, ::ml_drift::DataType::kFloat32);
  auto dst = value(attr.model_dim, ::ml_drift::DataType::kFloat32);
  EXPECT_THAT(
      CreateMoeExpertsFromNode(
          {}, {&src, &routing, &indices, &scale, &scale, &scale, &scale},
          {&dst}, node, &builder),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("padded")));
}

TEST(MoeExpertsKernelTest, NonSharedInt8ChannelwiseWeightsOnMetal) {
  // Signed -1, 0, 1 are offset by 128 in the GPU weights layout.
  CheckExpertWeights(kTfLiteInt8, 64 * 8 * 64, /*blocks=*/1, /*one=*/0x01,
                     {0x7f, 0x80, 0x81});
}

TEST(MoeExpertsKernelTest, NonSharedInt4BlockwiseWeightsOnMetal) {
  // Two signed nibbles per byte, each offset by 8 in the GPU layout.
  CheckExpertWeights(kTfLiteInt4, 64 * 8 * 64 / 2, /*blocks=*/2, /*one=*/0x11,
                     {0x77, 0x88, 0x99});
}

TEST(MoeExpertsKernelTest, NonSharedInt2BlockwiseWeightsOnMetal) {
  // Four signed values per byte, each offset by 2 in the GPU layout.
  CheckExpertWeights(kTfLiteInt2, 64 * 8 * 64 / 4, /*blocks=*/2, /*one=*/0x55,
                     {0x55, 0xaa, 0xff});
}

TEST(MoeExpertsKernelTest, MixedSharedAndLocalInt4WeightsOnMetal) {
  // Share the up projection and the down scale. Only the gate and down
  // weights should be uploaded as local constants.
  CheckExpertWeights(kTfLiteInt4, 64 * 8 * 64 / 2, /*blocks=*/2, /*one=*/0x11,
                     {0x77, 0x99}, /*shared_buffers=*/{{5, 10}, {8, 11}});
}

TEST(MoeExpertsKernelTest, SharedInt4WeightsAndScalesStayExternalOnMetal) {
  CheckExpertWeights(kTfLiteInt4, 64 * 8 * 64 / 2, /*blocks=*/2, /*one=*/0x11,
                     /*expected_local_weights=*/{},
                     /*shared_buffers=*/{{3, 10}, {4, 11}, {5, 12},
                                         {6, 13}, {7, 14}, {8, 15}});
}

TEST(MoeExpertsKernelTest, PrefillPackedGroupsAssemblesForAppleMetal) {
  ::ml_drift::GpuInfo gpu_info;
  ::ml_drift::GetGpuInfoFromDeviceDescription(
      "Apple M5 Max", ::ml_drift::GpuApi::kMetal, &gpu_info);
  gpu_info.apple_info.gpu_family = ::ml_drift::AppleInfo::Family::kApple10;
  gpu_info.metal_info.language_version =
      ::ml_drift::MetalLanguageVersion::kMetal4_0;
  gpu_info.metal_info.supports_mpp_cooperative_tensor_inputs = true;
  gpu_info.metal_info.max_work_group_size_x = 1024;
  gpu_info.metal_info.max_work_group_size_y = 1024;
  gpu_info.metal_info.max_work_group_size_z = 1024;
  gpu_info.metal_info.buffer_max_size = 256 * 1024 * 1024;

  ::ml_drift::GpuModelBuilder model_builder(
      gpu_info, {}, ::ml_drift::CalculationsPrecision::kF16,
      ::ml_drift::TensorStorageType::kTexture2D);

  constexpr int kSeq = 64;
  constexpr int kExperts = 4;
  constexpr int kActive = 2;
  constexpr int kModelDim = 64;
  constexpr int kHiddenDim = 64;

  auto src = model_builder.AddTensor(::ml_drift::BHWC(1, 1, kSeq, kModelDim),
                                     ::ml_drift::DataType::kFloat16);
  auto top_weights = model_builder.AddTensor(
      ::ml_drift::BHWC(1, 1, kSeq, kActive), ::ml_drift::DataType::kFloat16);
  auto top_indices = model_builder.AddTensor(
      ::ml_drift::BHWC(1, 1, kSeq, kActive), ::ml_drift::DataType::kInt32);
  auto add_int4_weights = [&](int out_ch, int in_ch) {
    ::ml_drift::TensorDescriptor desc(::ml_drift::DataType::kInt4,
                                      ::ml_drift::TensorStorageType::kBuffer,
                                      ::ml_drift::Layout::kLinear);
    desc.SetBHWCShape(::ml_drift::BHWC(out_ch, kExperts, 1, in_ch));
    return model_builder.AddTensor(desc);
  };
  auto gate_w = add_int4_weights(kHiddenDim, kModelDim);
  auto ff1_w = add_int4_weights(kHiddenDim, kModelDim);
  auto linear_w = add_int4_weights(kModelDim, kHiddenDim);
  auto expert_scale = model_builder.AddTensor(
      ::ml_drift::BHWC(1, 1, 1, kExperts), ::ml_drift::DataType::kFloat16);
  auto dst = model_builder.AddTensor(::ml_drift::BHWC(1, 1, kSeq, kModelDim),
                                     ::ml_drift::DataType::kFloat16);

  ir::MoeExpertsAttributes attr;
  attr.num_experts = kExperts;
  attr.num_active_experts = kActive;
  attr.model_dim = kModelDim;
  attr.hidden_dim = kHiddenDim;
  attr.weight_type = ir::MoeExpertsAttributes::WeightType::kInt4;
  attr.activation = ir::MoeExpertsAttributes::Activation::kGeluTanh;
  attr.ff_gate_scale = MakeMoeScale(kHiddenDim, kExperts, 2);
  attr.ff1_scale = MakeMoeScale(kHiddenDim, kExperts, 2);
  attr.linear_scale = MakeMoeScale(kModelDim, kExperts, 2);

  auto make_ir_tensor =
      [](const ::ml_drift::GpuModelBuilder::TensorHandle& handle) {
        ::ml_drift::ir::IrTensor tensor(handle.id);
        tensor.desc = handle.tensor_desc;
        return tensor;
      };
  ::ml_drift::ir::IrTensor t_src = make_ir_tensor(src);
  ::ml_drift::ir::IrTensor t_top_weights = make_ir_tensor(top_weights);
  ::ml_drift::ir::IrTensor t_top_indices = make_ir_tensor(top_indices);
  ::ml_drift::ir::IrTensor t_gate = make_ir_tensor(gate_w);
  ::ml_drift::ir::IrTensor t_ff1 = make_ir_tensor(ff1_w);
  ::ml_drift::ir::IrTensor t_linear = make_ir_tensor(linear_w);
  ::ml_drift::ir::IrTensor t_expert_scale = make_ir_tensor(expert_scale);
  ::ml_drift::ir::IrTensor t_dst = make_ir_tensor(dst);

  ::ml_drift::ir::IrOp node(0);
  node.attr = std::move(attr);
  ::ml_drift::CreateGpuModelInfo create_info;
  create_info.precision = ::ml_drift::CalculationsPrecision::kF16;
  ASSERT_OK(
      CreateMoeExpertsFromIrOp(create_info,
                               {&t_src, &t_top_weights, &t_top_indices, &t_gate,
                                &t_ff1, &t_linear, &t_expert_scale},
                               {&t_dst}, node, &model_builder));

  ::ml_drift::GpuModel gpu_model;
  ASSERT_OK(model_builder.GetGpuModel(
      {src.id, top_weights.id, top_indices.id, gate_w.id, ff1_w.id, linear_w.id,
       expert_scale.id},
      {dst.id}, &gpu_model));

  int packed_convs = 0;
  bool saw_build_inv_remap = false;
  bool saw_fused_reduction = false;
  ::ml_drift::KernelInfo kernel_info;
  kernel_info.private_memory_size = 0;
  kernel_info.max_work_group_size = 1024;
  for (const auto& gpu_node : gpu_model.nodes) {
    ASSERT_NE(gpu_node.gpu_operation, nullptr);
    EXPECT_FALSE(gpu_node.gpu_operation->code_.empty())
        << "Empty assembled shader code for node: " << gpu_node.name;
    if (absl::StrContains(gpu_node.name, "conv_packed_groups_uint4")) {
      ++packed_convs;
    }
    if (absl::StrContains(gpu_node.name, "build_inverse_experts_remap")) {
      saw_build_inv_remap = true;
      std::vector<::ml_drift::GPUOperation::DispatchInfo> dispatches;
      gpu_node.gpu_operation->GetPossibleDispatches(
          ::ml_drift::TuningType::kFast, gpu_info, kernel_info, &dispatches);
      ASSERT_EQ(dispatches.size(), 1);
      EXPECT_EQ(dispatches[0].work_group_size, ::ml_drift::int3(32, 1, 1));
    }
    if (absl::StrContains(gpu_node.name,
                          "moe_scale_with_batch_ids_from_packed")) {
      saw_fused_reduction = true;
      std::vector<::ml_drift::GPUOperation::DispatchInfo> dispatches;
      gpu_node.gpu_operation->GetPossibleDispatches(
          ::ml_drift::TuningType::kFast, gpu_info, kernel_info, &dispatches);
      ASSERT_EQ(dispatches.size(), 1);
      EXPECT_EQ(dispatches[0].work_group_size, ::ml_drift::int3(32, 1, 1));
      ASSERT_FALSE(gpu_node.inputs.empty());
      const ::ml_drift::TensorDescriptor& packed_in_desc =
          gpu_model.tensors.at(gpu_node.inputs[0]);
      EXPECT_EQ(packed_in_desc.GetStorageType(),
                ::ml_drift::TensorStorageType::kBuffer);
      EXPECT_TRUE(packed_in_desc.IsCC4Layout());
      EXPECT_EQ(packed_in_desc.GetBHWCShape(),
                ::ml_drift::BHWC(1, 1, kSeq * kActive, kModelDim));
    }
  }
  EXPECT_EQ(packed_convs, 3);
  EXPECT_FALSE(HasNodeWithSubstring(gpu_model, "init_inverse_experts_remap"));
  EXPECT_TRUE(saw_build_inv_remap);
  EXPECT_TRUE(saw_fused_reduction);
  EXPECT_FALSE(HasNodeWithSubstring(gpu_model, "experts_remap_from"));
  EXPECT_FALSE(HasNodeWithSubstring(gpu_model, "transpose"));
  EXPECT_FALSE(HasNodeWithSubstring(gpu_model, "reshape"));
}

TEST(MoeExpertsKernelTest, PrefillPackedGroupsAssemblesForWebGpu) {
  ::ml_drift::GpuInfo gpu_info;
  gpu_info.gpu_api = ::ml_drift::GpuApi::kWebGpu;
  ::ml_drift::GpuModel gpu_model;

  BuildAndVerifyMoeGpuModel(
      /*sequence_size=*/8, /*num_experts=*/4, /*num_active_experts=*/2,
      /*model_dim=*/16, /*hidden_dim=*/32,
      ir::MoeExpertsAttributes::WeightType::kInt4, /*num_blocks=*/2, &gpu_model,
      gpu_info);

  EXPECT_FALSE(HasNodeWithSubstring(gpu_model, "init_inverse_experts_remap"));
  EXPECT_TRUE(HasNodeWithSubstring(gpu_model, "build_inverse_experts_remap"));
  EXPECT_TRUE(
      HasNodeWithSubstring(gpu_model, "moe_scale_with_batch_ids_from_packed"));
  EXPECT_FALSE(HasNodeWithSubstring(gpu_model, "experts_remap_from"));
  EXPECT_FALSE(HasNodeWithSubstring(gpu_model, "transpose"));
}

::ml_drift::GpuInfo MakeVulkanTestGpuInfo(uint32_t max_storage_buffers = 0) {
  ::ml_drift::GpuInfo gpu_info;
  gpu_info.gpu_api = ::ml_drift::GpuApi::kVulkan;
  gpu_info.vulkan_info.max_compute_work_group_size_x = 256;
  gpu_info.vulkan_info.max_compute_work_group_size_y = 256;
  gpu_info.vulkan_info.max_compute_work_group_size_z = 64;
  gpu_info.vulkan_info.max_compute_work_group_invocations = 256;
  gpu_info.vulkan_info.max_per_stage_descriptor_storage_buffers =
      max_storage_buffers;
  return gpu_info;
}

TEST(MoeExpertsKernelTest,
     PrefillPackedGroupsAssemblesForVulkanWithSingleWriterInvRemap) {
  const ::ml_drift::GpuInfo gpu_info = MakeVulkanTestGpuInfo();
  ::ml_drift::GpuModel gpu_model;

  BuildAndVerifyMoeGpuModel(
      /*sequence_size=*/8, /*num_experts=*/4, /*num_active_experts=*/2,
      /*model_dim=*/16, /*hidden_dim=*/32,
      ir::MoeExpertsAttributes::WeightType::kFp32, /*num_blocks=*/1, &gpu_model,
      gpu_info);

  EXPECT_FALSE(HasNodeWithSubstring(gpu_model, "init_inverse_experts_remap"));
  EXPECT_TRUE(HasNodeWithSubstring(gpu_model, "build_inverse_experts_remap"));
  EXPECT_TRUE(
      HasNodeWithSubstring(gpu_model, "moe_scale_with_batch_ids_from_packed"));
  EXPECT_FALSE(HasNodeWithSubstring(gpu_model, "experts_remap_from"));
  EXPECT_FALSE(HasNodeWithSubstring(gpu_model, "transpose"));
}

TEST(MoeExpertsKernelTest,
     PrefillPackedGroupsFallsBackWhenStorageBufferLimitTooSmall) {
  const ::ml_drift::GpuInfo gpu_info =
      MakeVulkanTestGpuInfo(/*max_storage_buffers=*/7);
  ::ml_drift::GpuModel gpu_model;

  BuildAndVerifyMoeGpuModel(
      /*sequence_size=*/8, /*num_experts=*/4, /*num_active_experts=*/2,
      /*model_dim=*/16, /*hidden_dim=*/32,
      ir::MoeExpertsAttributes::WeightType::kFp32, /*num_blocks=*/1, &gpu_model,
      gpu_info);

  EXPECT_FALSE(HasNodeWithSubstring(gpu_model, "build_inverse_experts_remap"));
  EXPECT_FALSE(
      HasNodeWithSubstring(gpu_model, "moe_scale_with_batch_ids_from_packed"));
  EXPECT_TRUE(HasNodeWithSubstring(gpu_model, "experts_remap_from"));
  EXPECT_TRUE(HasNodeWithSubstring(gpu_model, "transpose"));
  EXPECT_TRUE(HasNodeWithSubstring(gpu_model, "moe_scale_with_batch_ids"));
}

TEST(MoeExpertsKernelTest,
     PrefillPackedGroupsSkipsDhwbcc4WhenBufferLimitExceeded) {
  ::ml_drift::GpuInfo gpu_info;
  gpu_info.gpu_api = ::ml_drift::GpuApi::kWebGpu;
  gpu_info.webgpu_info.max_texture_dimension_2d = 8192;
  // inv_remap is 16 * 4 = 64 bytes (fits), while expert_outputs [1, 1, 16, 16]
  // fp32 is 1024 bytes (exceeds max_storage_buffer_binding_size = 512).
  gpu_info.webgpu_info.max_buffer_size = 64 * 1024;
  gpu_info.webgpu_info.max_storage_buffer_binding_size = 512;
  ::ml_drift::GpuModel gpu_model;

  BuildAndVerifyMoeGpuModel(
      /*sequence_size=*/8, /*num_experts=*/4, /*num_active_experts=*/2,
      /*model_dim=*/16, /*hidden_dim=*/32,
      ir::MoeExpertsAttributes::WeightType::kFp32, /*num_blocks=*/1, &gpu_model,
      gpu_info, ir::MoeExpertsAttributes::Activation::kGeluTanh,
      /*gate_softcap=*/0.0f, /*up_softcap=*/0.0f,
      ::ml_drift::TensorStorageType::kTexture2D);

  EXPECT_FALSE(HasNodeWithSubstring(gpu_model, "init_inverse_experts_remap"));
  EXPECT_TRUE(HasNodeWithSubstring(gpu_model, "build_inverse_experts_remap"));
  EXPECT_FALSE(HasNodeWithSubstring(gpu_model, "to_dhwbcc4"));
  bool saw_fused_reduction = false;
  for (const auto& gpu_node : gpu_model.nodes) {
    if (absl::StrContains(gpu_node.name,
                          "moe_scale_with_batch_ids_from_packed")) {
      saw_fused_reduction = true;
      ASSERT_FALSE(gpu_node.inputs.empty());
      EXPECT_EQ(gpu_model.tensors.at(gpu_node.inputs[0]).GetStorageType(),
                ::ml_drift::TensorStorageType::kTexture2D);
    }
  }
  EXPECT_TRUE(saw_fused_reduction);
}

TEST(MoeExpertsKernelTest,
     PrefillPackedGroupsFallsBackWhenInvRemapExceedsBufferLimit) {
  ::ml_drift::GpuInfo gpu_info;
  gpu_info.gpu_api = ::ml_drift::GpuApi::kWebGpu;
  gpu_info.webgpu_info.max_texture_dimension_2d = 8192;
  // expert_params [1, 1, 1, 8] int32 is 32 bytes (fits), while inv_remap
  // [1, 1, 1, 16] int32 is 64 bytes (exceeds 32 bytes).
  gpu_info.webgpu_info.max_buffer_size = 64 * 1024;
  gpu_info.webgpu_info.max_storage_buffer_binding_size = 32;
  ::ml_drift::GpuModel gpu_model;

  BuildAndVerifyMoeGpuModel(
      /*sequence_size=*/8, /*num_experts=*/4, /*num_active_experts=*/2,
      /*model_dim=*/16, /*hidden_dim=*/32,
      ir::MoeExpertsAttributes::WeightType::kFp32, /*num_blocks=*/1, &gpu_model,
      gpu_info, ir::MoeExpertsAttributes::Activation::kGeluTanh,
      /*gate_softcap=*/0.0f, /*up_softcap=*/0.0f,
      ::ml_drift::TensorStorageType::kTexture2D);

  EXPECT_FALSE(HasNodeWithSubstring(gpu_model, "init_inverse_experts_remap"));
  EXPECT_FALSE(HasNodeWithSubstring(gpu_model, "build_inverse_experts_remap"));
  EXPECT_FALSE(
      HasNodeWithSubstring(gpu_model, "moe_scale_with_batch_ids_from_packed"));
  EXPECT_TRUE(HasNodeWithSubstring(gpu_model, "experts_remap_from"));
  EXPECT_TRUE(HasNodeWithSubstring(gpu_model, "transpose"));
  EXPECT_TRUE(HasNodeWithSubstring(gpu_model, "moe_scale_with_batch_ids"));
}

TEST(MoeExpertsKernelTest,
     QuantizedPerChannelAndBlockwiseScalesAssembleForDecodeAndPrefill) {
  const ::ml_drift::GpuInfo gpu_info = MakeTestGpuInfo();

  // 1. Int8 per-channel (num_blocks = 1) decode.
  {
    ::ml_drift::GpuModel gpu_model;
    BuildAndVerifyMoeGpuModel(
        /*sequence_size=*/1, /*num_experts=*/8, /*num_active_experts=*/2,
        /*model_dim=*/16, /*hidden_dim=*/32,
        ir::MoeExpertsAttributes::WeightType::kInt8, /*num_blocks=*/1,
        &gpu_model, gpu_info);
    EXPECT_FALSE(HasNodeWithSubstring(gpu_model, "gather"));
    EXPECT_TRUE(HasNodeWithSubstring(gpu_model, "moe_scale_with_batch_ids"));
    EXPECT_FALSE(HasNodeWithSubstring(gpu_model,
                                      "moe_scale_with_batch_ids_from_packed"));
    EXPECT_FALSE(HasNodeWithSubstring(gpu_model, "reshape"));
  }

  // 2. Int8 blockwise (num_blocks = 2) decode.
  {
    ::ml_drift::GpuModel gpu_model;
    BuildAndVerifyMoeGpuModel(
        /*sequence_size=*/1, /*num_experts=*/8, /*num_active_experts=*/2,
        /*model_dim=*/16, /*hidden_dim=*/32,
        ir::MoeExpertsAttributes::WeightType::kInt8, /*num_blocks=*/2,
        &gpu_model, gpu_info);
    EXPECT_FALSE(HasNodeWithSubstring(gpu_model, "gather"));
    EXPECT_TRUE(HasNodeWithSubstring(gpu_model, "moe_scale_with_batch_ids"));
    EXPECT_FALSE(HasNodeWithSubstring(gpu_model,
                                      "moe_scale_with_batch_ids_from_packed"));
    EXPECT_FALSE(HasNodeWithSubstring(gpu_model, "reshape"));
  }

  // 3. Int4 blockwise (num_blocks = 2) prefill (packed groups).
  {
    ::ml_drift::GpuModel gpu_model;
    BuildAndVerifyMoeGpuModel(
        /*sequence_size=*/8, /*num_experts=*/4, /*num_active_experts=*/2,
        /*model_dim=*/16, /*hidden_dim=*/32,
        ir::MoeExpertsAttributes::WeightType::kInt4, /*num_blocks=*/2,
        &gpu_model, gpu_info);
    EXPECT_TRUE(HasNodeWithSubstring(gpu_model, "experts_remap"));
    EXPECT_TRUE(HasNodeWithSubstring(gpu_model,
                                     "moe_scale_with_batch_ids_from_packed"));
  }

  // 4. Int4 blockwise SwiGLU (activation = silu, no softcap) decode & prefill.
  for (int seq_len : {1, 8}) {
    ::ml_drift::GpuModel gpu_model;
    BuildAndVerifyMoeGpuModel(
        /*sequence_size=*/seq_len, /*num_experts=*/4, /*num_active_experts=*/2,
        /*model_dim=*/16, /*hidden_dim=*/32,
        ir::MoeExpertsAttributes::WeightType::kInt4, /*num_blocks=*/2,
        &gpu_model, gpu_info, ir::MoeExpertsAttributes::Activation::kSilu);
    // Gate activation and multiply must link into the projection epilogues
    // (no standalone activation node).
    bool saw_linked_gate_act = false;
    for (const auto& gpu_node : gpu_model.nodes) {
      EXPECT_NE(gpu_node.name, "moe_gate_activation");
      if (absl::StrContains(gpu_node.name, "moe_gate_activation")) {
        saw_linked_gate_act = true;
      }
    }
    EXPECT_TRUE(saw_linked_gate_act);
    if (seq_len == 1) {
      EXPECT_TRUE(HasNodeWithSubstring(gpu_model, "moe_scale_with_batch_ids"));
      EXPECT_FALSE(HasNodeWithSubstring(
          gpu_model, "moe_scale_with_batch_ids_from_packed"));
    } else {
      EXPECT_TRUE(HasNodeWithSubstring(gpu_model,
                                       "moe_scale_with_batch_ids_from_packed"));
    }
    EXPECT_FALSE(HasNodeWithSubstring(gpu_model, "transpose"));
  }
}

TEST(MoeExpertsKernelTest, HiddenRotationQ2AndKroneckerAssembleDecodeAndPrefill) {
  const ::ml_drift::GpuInfo gpu_info = MakeTestGpuInfo();
  for (int seq_len : {1, 8}) {
    for (bool use_q1 : {false, true}) {
      ::ml_drift::GpuModel gpu_model;
      BuildAndVerifyMoeGpuModel(
          /*sequence_size=*/seq_len, /*num_experts=*/4,
          /*num_active_experts=*/2, /*model_dim=*/16, /*hidden_dim=*/32,
          ir::MoeExpertsAttributes::WeightType::kInt4, /*num_blocks=*/1,
          &gpu_model, gpu_info, ir::MoeExpertsAttributes::Activation::kSilu,
          /*gate_softcap=*/0.0f, /*up_softcap=*/0.0f,
          ::ml_drift::TensorStorageType::kBuffer,
          /*weight_zero_point=*/0.0f,
          /*hidden_rot_d=*/use_q1 ? 8 : 16, /*use_hidden_rot_q1=*/use_q1);
      EXPECT_TRUE(HasNodeWithSubstring(gpu_model, "moe_scale_with_batch_ids"));
      int rot_proj_nodes = 0;
      int transpose_nodes = 0;
      for (const auto& gpu_node : gpu_model.nodes) {
        if (absl::StrContains(gpu_node.name, "fully_connected") ||
            absl::StrContains(gpu_node.name, "convolution1x1")) {
          ++rot_proj_nodes;
        }
        if (absl::StrContains(gpu_node.name, "transpose")) {
          ++transpose_nodes;
        }
      }
      EXPECT_EQ(rot_proj_nodes, use_q1 ? 2 : 1);
      EXPECT_EQ(transpose_nodes, use_q1 ? 2 : 0);
    }
  }
}

TEST(MoeExpertsKernelTest, SoftcappedSwiGLUBuildsAndAssemblesGpuModel) {
  const ::ml_drift::GpuInfo gpu_info = MakeTestGpuInfo();
  for (int seq_len : {1, 8}) {
    ::ml_drift::GpuModel gpu_model;
    BuildAndVerifyMoeGpuModel(
        /*sequence_size=*/seq_len, /*num_experts=*/4, /*num_active_experts=*/2,
        /*model_dim=*/16, /*hidden_dim=*/32,
        ir::MoeExpertsAttributes::WeightType::kInt4, /*num_blocks=*/2,
        &gpu_model, gpu_info, ir::MoeExpertsAttributes::Activation::kSilu,
        /*gate_softcap=*/4.0f, /*up_softcap=*/25.0f);
    bool saw_linked_gate_act = false;
    bool saw_linked_up_mul = false;
    for (const auto& gpu_node : gpu_model.nodes) {
      // Neither op should remain standalone after MergeNodes/LinkNodes.
      EXPECT_NE(gpu_node.name, "moe_gate_activation");
      EXPECT_NE(gpu_node.name, "moe_up_mul");
      if (absl::StrContains(gpu_node.name, "moe_gate_activation")) {
        saw_linked_gate_act = true;
        ASSERT_NE(gpu_node.gpu_operation, nullptr);
        EXPECT_TRUE(absl::StrContains(gpu_node.gpu_operation->code_, "g_tanh"));
      }
      if (absl::StrContains(gpu_node.name, "moe_up_mul")) {
        saw_linked_up_mul = true;
        ASSERT_NE(gpu_node.gpu_operation, nullptr);
        EXPECT_TRUE(absl::StrContains(gpu_node.gpu_operation->code_, "u_tanh"));
      }
    }
    EXPECT_TRUE(saw_linked_gate_act);
    EXPECT_TRUE(saw_linked_up_mul);
    if (seq_len == 1) {
      EXPECT_TRUE(HasNodeWithSubstring(gpu_model, "moe_scale_with_batch_ids"));
      EXPECT_FALSE(HasNodeWithSubstring(
          gpu_model, "moe_scale_with_batch_ids_from_packed"));
    } else {
      EXPECT_TRUE(HasNodeWithSubstring(gpu_model,
                                       "moe_scale_with_batch_ids_from_packed"));
    }
  }

  // 5. Int2 centered (weight_zero_point = -0.5) SwiGLU decode and prefill.
  for (int seq_len : {1, 8}) {
    ::ml_drift::GpuModel gpu_model;
    BuildAndVerifyMoeGpuModel(
        /*sequence_size=*/seq_len, /*num_experts=*/4, /*num_active_experts=*/2,
        /*model_dim=*/16, /*hidden_dim=*/32,
        ir::MoeExpertsAttributes::WeightType::kInt2, /*num_blocks=*/1,
        &gpu_model, gpu_info, ir::MoeExpertsAttributes::Activation::kSilu,
        /*gate_softcap=*/0.0f, /*up_softcap=*/0.0f,
        ::ml_drift::TensorStorageType::kBuffer, /*weight_zero_point=*/-0.5f);
    EXPECT_TRUE(HasNodeWithSubstring(gpu_model, "moe_scale_with_batch_ids"));
  }
}

TEST(MoeExpertsKernelTest, MaybeReshapeEmitsReshapeWhenLayoutDiffers) {
  const ::ml_drift::GpuInfo gpu_info = MakeTestGpuInfo();
  ::ml_drift::CreateGpuModelInfo create_info;
  create_info.precision = ::ml_drift::CalculationsPrecision::kF32;
  ::ml_drift::GpuModelBuilder model_builder(gpu_info, {});

  constexpr int kSeq = 8;
  constexpr int kExperts = 4;
  constexpr int kActive = 2;
  constexpr int kModelDim = 16;
  constexpr int kHiddenDim = 32;

  auto src = model_builder.AddTensor(::ml_drift::BHWC(1, 1, kSeq, kModelDim),
                                     ::ml_drift::DataType::kFloat32);
  auto top_weights = model_builder.AddTensor(
      ::ml_drift::BHWC(1, 1, kSeq, kActive), ::ml_drift::DataType::kFloat32);
  auto top_indices = model_builder.AddTensor(
      ::ml_drift::BHWC(1, 1, kSeq, kActive), ::ml_drift::DataType::kInt32);
  auto gate_w = model_builder.AddTensor(
      ::ml_drift::BHWC(kHiddenDim, kExperts, 1, kModelDim),
      ::ml_drift::DataType::kFloat32);
  auto ff1_w = model_builder.AddTensor(
      ::ml_drift::BHWC(kHiddenDim, kExperts, 1, kModelDim),
      ::ml_drift::DataType::kFloat32);
  auto linear_w = model_builder.AddTensor(
      ::ml_drift::BHWC(kModelDim, kExperts, 1, kHiddenDim),
      ::ml_drift::DataType::kFloat32);
  // Provide per_expert_scale with matching BHWC shape [1, 1, 1, kExperts] but
  // kBHWC layout instead of kHWC; MaybeReshape must not skip Reshape.
  ::ml_drift::TensorDescriptor scale_desc(
      ::ml_drift::DataType::kFloat32, ::ml_drift::TensorStorageType::kBuffer,
      ::ml_drift::Layout::kBHWC);
  scale_desc.SetBHWCShape(::ml_drift::BHWC(1, 1, 1, kExperts));
  auto per_expert_scale = model_builder.AddTensor(scale_desc);
  auto dst = model_builder.AddTensor(::ml_drift::BHWC(1, 1, kSeq, kModelDim),
                                     ::ml_drift::DataType::kFloat32);

  ir::MoeExpertsAttributes attr;
  attr.num_experts = kExperts;
  attr.num_active_experts = kActive;
  attr.model_dim = kModelDim;
  attr.hidden_dim = kHiddenDim;
  attr.weight_type = ir::MoeExpertsAttributes::WeightType::kFp32;
  attr.activation = ir::MoeExpertsAttributes::Activation::kGeluTanh;

  auto make_ir_tensor =
      [](const ::ml_drift::GpuModelBuilder::TensorHandle& handle) {
        ::ml_drift::ir::IrTensor tensor(handle.id);
        tensor.desc = handle.tensor_desc;
        return tensor;
      };
  ::ml_drift::ir::IrTensor t_src = make_ir_tensor(src);
  ::ml_drift::ir::IrTensor t_top_weights = make_ir_tensor(top_weights);
  ::ml_drift::ir::IrTensor t_top_indices = make_ir_tensor(top_indices);
  ::ml_drift::ir::IrTensor t_gate = make_ir_tensor(gate_w);
  ::ml_drift::ir::IrTensor t_ff1 = make_ir_tensor(ff1_w);
  ::ml_drift::ir::IrTensor t_linear = make_ir_tensor(linear_w);
  ::ml_drift::ir::IrTensor t_expert_scale = make_ir_tensor(per_expert_scale);
  ::ml_drift::ir::IrTensor t_dst = make_ir_tensor(dst);

  ::ml_drift::ir::IrOp node(0);
  node.attr = std::move(attr);
  ASSERT_OK(CreateMoeExpertsFromIrOp(
      create_info,
      {&t_src, &t_top_weights, &t_top_indices, &t_gate, &t_ff1, &t_linear,
       &t_expert_scale},
      {&t_dst}, node, &model_builder));

  ::ml_drift::GpuModel gpu_model;
  ASSERT_OK(model_builder.GetGpuModel(
      {src.id, top_weights.id, top_indices.id, gate_w.id, ff1_w.id, linear_w.id,
       per_expert_scale.id},
      {dst.id}, &gpu_model));
  EXPECT_TRUE(HasNodeWithSubstring(gpu_model, "reshape"));
}

TEST(MoeExpertsKernelTest, RejectsBatchSizeGreaterThanOne) {
  const ::ml_drift::GpuInfo gpu_info = MakeTestGpuInfo();
  ::ml_drift::CreateGpuModelInfo create_info;
  create_info.precision = ::ml_drift::CalculationsPrecision::kF32;
  ::ml_drift::GpuModelBuilder model_builder(gpu_info, {});

  auto src = model_builder.AddTensor(::ml_drift::BHWC(2, 1, 8, 16),
                                     ::ml_drift::DataType::kFloat32);
  auto top_weights = model_builder.AddTensor(::ml_drift::BHWC(2, 1, 8, 2),
                                             ::ml_drift::DataType::kFloat32);
  auto top_indices = model_builder.AddTensor(::ml_drift::BHWC(2, 1, 8, 2),
                                             ::ml_drift::DataType::kInt32);
  auto gate_w = model_builder.AddTensor(::ml_drift::BHWC(32, 4, 1, 16),
                                        ::ml_drift::DataType::kFloat32);
  auto ff1_w = model_builder.AddTensor(::ml_drift::BHWC(32, 4, 1, 16),
                                       ::ml_drift::DataType::kFloat32);
  auto linear_w = model_builder.AddTensor(::ml_drift::BHWC(16, 4, 1, 32),
                                          ::ml_drift::DataType::kFloat32);
  auto per_expert_scale = model_builder.AddTensor(
      ::ml_drift::BHWC(1, 1, 1, 4), ::ml_drift::DataType::kFloat32);
  auto dst = model_builder.AddTensor(::ml_drift::BHWC(2, 1, 8, 16),
                                     ::ml_drift::DataType::kFloat32);

  ir::MoeExpertsAttributes attr;
  attr.num_experts = 4;
  attr.num_active_experts = 2;
  attr.model_dim = 16;
  attr.hidden_dim = 32;
  attr.weight_type = ir::MoeExpertsAttributes::WeightType::kFp32;
  attr.activation = ir::MoeExpertsAttributes::Activation::kGeluTanh;

  auto make_ir_tensor =
      [](const ::ml_drift::GpuModelBuilder::TensorHandle& handle) {
        ::ml_drift::ir::IrTensor tensor(handle.id);
        tensor.desc = handle.tensor_desc;
        return tensor;
      };
  ::ml_drift::ir::IrTensor t_src = make_ir_tensor(src);
  ::ml_drift::ir::IrTensor t_top_weights = make_ir_tensor(top_weights);
  ::ml_drift::ir::IrTensor t_top_indices = make_ir_tensor(top_indices);
  ::ml_drift::ir::IrTensor t_gate = make_ir_tensor(gate_w);
  ::ml_drift::ir::IrTensor t_ff1 = make_ir_tensor(ff1_w);
  ::ml_drift::ir::IrTensor t_linear = make_ir_tensor(linear_w);
  ::ml_drift::ir::IrTensor t_expert_scale = make_ir_tensor(per_expert_scale);
  ::ml_drift::ir::IrTensor t_dst = make_ir_tensor(dst);

  ::ml_drift::ir::IrOp node(0);
  node.attr = std::move(attr);
  EXPECT_THAT(
      CreateMoeExpertsFromIrOp(
          create_info,
          {&t_src, &t_top_weights, &t_top_indices, &t_gate, &t_ff1, &t_linear,
           &t_expert_scale},
          {&t_dst}, node, &model_builder),
      ::testing::status::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(MoeExpertsKernelTest, RejectsInvalidDimensionsAndDispatchCountOverflow) {
  auto run_with_dims = [](int sequence_size, int num_experts,
                          int num_active_experts) {
    const ::ml_drift::GpuInfo gpu_info = MakeTestGpuInfo();
    ::ml_drift::CreateGpuModelInfo create_info;
    create_info.precision = ::ml_drift::CalculationsPrecision::kF32;
    ::ml_drift::GpuModelBuilder model_builder(gpu_info, {});

    auto src =
        model_builder.AddTensor(::ml_drift::BHWC(1, 1, sequence_size, 16),
                                ::ml_drift::DataType::kFloat32);
    auto top_weights = model_builder.AddTensor(
        ::ml_drift::BHWC(1, 1, sequence_size, num_active_experts),
        ::ml_drift::DataType::kFloat32);
    auto top_indices = model_builder.AddTensor(
        ::ml_drift::BHWC(1, 1, sequence_size, num_active_experts),
        ::ml_drift::DataType::kInt32);
    auto gate_w = model_builder.AddTensor(
        ::ml_drift::BHWC(32, std::max(1, num_experts), 1, 16),
        ::ml_drift::DataType::kFloat32);
    auto ff1_w = model_builder.AddTensor(
        ::ml_drift::BHWC(32, std::max(1, num_experts), 1, 16),
        ::ml_drift::DataType::kFloat32);
    auto linear_w = model_builder.AddTensor(
        ::ml_drift::BHWC(16, std::max(1, num_experts), 1, 32),
        ::ml_drift::DataType::kFloat32);
    auto per_expert_scale = model_builder.AddTensor(
        ::ml_drift::BHWC(1, 1, 1, std::max(1, num_experts)),
        ::ml_drift::DataType::kFloat32);
    auto dst =
        model_builder.AddTensor(::ml_drift::BHWC(1, 1, sequence_size, 16),
                                ::ml_drift::DataType::kFloat32);

    ir::MoeExpertsAttributes attr;
    attr.num_experts = num_experts;
    attr.num_active_experts = num_active_experts;
    attr.model_dim = 16;
    attr.hidden_dim = 32;
    attr.weight_type = ir::MoeExpertsAttributes::WeightType::kFp32;
    attr.activation = ir::MoeExpertsAttributes::Activation::kGeluTanh;

    auto make_ir_tensor =
        [](const ::ml_drift::GpuModelBuilder::TensorHandle& handle) {
          ::ml_drift::ir::IrTensor tensor(handle.id);
          tensor.desc = handle.tensor_desc;
          return tensor;
        };
    ::ml_drift::ir::IrTensor t_src = make_ir_tensor(src);
    ::ml_drift::ir::IrTensor t_top_weights = make_ir_tensor(top_weights);
    ::ml_drift::ir::IrTensor t_top_indices = make_ir_tensor(top_indices);
    ::ml_drift::ir::IrTensor t_gate = make_ir_tensor(gate_w);
    ::ml_drift::ir::IrTensor t_ff1 = make_ir_tensor(ff1_w);
    ::ml_drift::ir::IrTensor t_linear = make_ir_tensor(linear_w);
    ::ml_drift::ir::IrTensor t_expert_scale = make_ir_tensor(per_expert_scale);
    ::ml_drift::ir::IrTensor t_dst = make_ir_tensor(dst);

    ::ml_drift::ir::IrOp node(0);
    node.attr = std::move(attr);
    return CreateMoeExpertsFromIrOp(
        create_info,
        {&t_src, &t_top_weights, &t_top_indices, &t_gate, &t_ff1, &t_linear,
         &t_expert_scale},
        {&t_dst}, node, &model_builder);
  };

  EXPECT_THAT(run_with_dims(/*sequence_size=*/0, /*num_experts=*/4,
                            /*num_active_experts=*/2),
              ::testing::status::StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(run_with_dims(/*sequence_size=*/8, /*num_experts=*/0,
                            /*num_active_experts=*/2),
              ::testing::status::StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(run_with_dims(/*sequence_size=*/8, /*num_experts=*/4,
                            /*num_active_experts=*/0),
              ::testing::status::StatusIs(absl::StatusCode::kInvalidArgument));
  // 429496729 * 5 = 2147483645 = INT_MAX - 2 (> INT_MAX - 3).
  EXPECT_THAT(run_with_dims(/*sequence_size=*/429496729, /*num_experts=*/4,
                            /*num_active_experts=*/5),
              ::testing::status::StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace litert::ml_drift
