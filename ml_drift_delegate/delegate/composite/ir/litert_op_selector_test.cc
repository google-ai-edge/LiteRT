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

#include "ml_drift_delegate/delegate/composite/ir/litert_op_selector.h"

#include <any>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/kernels/fully_connected.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/task/weights_layout.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/add_values_to_cache_parser.h"
#include "ml_drift_delegate/delegate/composite/block_ffw_parser.h"
#include "ml_drift_delegate/delegate/composite/kronecker_rotation_kernel.h"
#include "ml_drift_delegate/delegate/composite/qsa_indexer_update_parser.h"
#include "ml_drift_delegate/delegate/composite/sdpa_transposed_parser.h"
#include "ml_drift_delegate/delegate/composite/short_conv_step_parser.h"
#include "ml_drift_delegate/delegate/composite/sparse_sdpa_transposed_parser.h"

namespace litert::ml_drift::ir {
namespace {

using ::ml_drift::BHWC;
using ::ml_drift::CalculationsPrecision;
using ::ml_drift::CreateGpuModelInfo;
using ::ml_drift::DataType;
using ::ml_drift::GpuApi;
using ::ml_drift::GpuInfo;
using ::ml_drift::GpuModel;
using ::ml_drift::GpuModelBuilder;
using ::ml_drift::Layout;
using ::ml_drift::OHWI;
using ::ml_drift::OperationDef;
using ::ml_drift::SliceAttributes;
using ::ml_drift::TensorDescriptor;
using ::ml_drift::TensorStorageType;
using ::ml_drift::ValueId;
using ::ml_drift::WeightsLayout;
using ::ml_drift::ir::IrModel;
using ::ml_drift::ir::IrOp;
using ::ml_drift::ir::IrTensor;

GpuInfo GetTestGpuInfo() {
  GpuInfo gpu_info;
  gpu_info.gpu_api = GpuApi::kOpenCl;
  gpu_info.opencl_info.supports_fp16 = true;
  gpu_info.opencl_info.supports_images = true;
  gpu_info.opencl_info.compute_units_count = 4;
  gpu_info.opencl_info.max_allocation_size = 256 * 1024 * 1024;
  gpu_info.opencl_info.buffer_max_size = 256 * 1024 * 1024;
  gpu_info.opencl_info.image2d_max_width = 16384;
  gpu_info.opencl_info.image2d_max_height = 16384;
  gpu_info.opencl_info.image_buffer_max_size = 65536;
  gpu_info.opencl_info.max_work_group_size_x = 256;
  gpu_info.opencl_info.max_work_group_size_y = 256;
  gpu_info.opencl_info.max_work_group_size_z = 256;
  gpu_info.opencl_info.max_work_group_total_size = 256;
  for (auto type : {DataType::kFloat32, DataType::kFloat16, DataType::kInt32}) {
    gpu_info.opencl_info.supported_images_2d.r_layout.insert(type);
    gpu_info.opencl_info.supported_images_2d.rg_layout.insert(type);
    gpu_info.opencl_info.supported_images_2d.rgb_layout.insert(type);
    gpu_info.opencl_info.supported_images_2d.rgba_layout.insert(type);
  }
  return gpu_info;
}

class LiteRtOpSelectorIrTest : public ::testing::Test {
 protected:
  LiteRtOpSelectorIrTest()
      : gpu_info_(GetTestGpuInfo()),
        create_info_{.precision = CalculationsPrecision::kF32,
                     .storage_type = TensorStorageType::kTexture2D},
        builder_(gpu_info_, {.storage = TensorStorageType::kTexture2D}),
        selector_(&create_info_, &gpu_info_) {}

  const IrTensor* AddTensor(
      const BHWC& shape, DataType dtype = DataType::kFloat32,
      TensorStorageType storage = TensorStorageType::kTexture2D) {
    TensorDescriptor desc(dtype, storage, Layout::kHWC);
    desc.SetBHWCShape(shape);
    auto handle = builder_.AddTensor(desc);
    IrTensor* tensor =
        tensors_.emplace_back(std::make_unique<IrTensor>(handle.id)).get();
    tensor->desc = handle.tensor_desc;
    return tensor;
  }

  absl::Status SelectOp(absl::string_view name, std::any attr,
                        const std::vector<const IrTensor*>& inputs,
                        const std::vector<const IrTensor*>& outputs) {
    OperationDef op_def;
    for (const IrTensor* in : inputs) op_def.src_tensors.push_back(in->desc);
    for (const IrTensor* out : outputs) op_def.dst_tensors.push_back(out->desc);
    IrOp* op = ir_model_.add_op();
    op->name = std::string(name);
    op->attr = std::move(attr);
    return selector_.GPUOperationFromNode(op_def, inputs, outputs, *op,
                                          &builder_);
  }

  GpuModelBuilder::TensorHandle Handle(const IrTensor* tensor) {
    return {tensor->desc, static_cast<ValueId>(tensor->id)};
  }

  absl::Status BuildModel(const std::vector<const IrTensor*>& inputs,
                          const std::vector<const IrTensor*>& outputs,
                          GpuModel* gpu_model) {
    std::vector<ValueId> in_ids;
    std::vector<ValueId> out_ids;
    for (const IrTensor* in : inputs) in_ids.push_back(in->id);
    for (const IrTensor* out : outputs) out_ids.push_back(out->id);
    return builder_.GetGpuModel(in_ids, out_ids, gpu_model);
  }

  GpuInfo gpu_info_;
  CreateGpuModelInfo create_info_;
  GpuModelBuilder builder_;
  LiteRtOpSelector selector_;
  IrModel ir_model_;
  std::vector<std::unique_ptr<IrTensor>> tensors_;
};

// When a runtime-param tensor (produced by an earlier op with TEXTURE_2D
// storage) is consumed both by a composite op that requires BUFFER storage
// (such as `add_values_to_cache`) and by another op that expects the original
// TEXTURE_2D tensor (such as a channel slice in the ring-buffer SDPA path),
// `TensorToBuffer` must not orphan the original tensor by re-pointing its
// producer. Every consumer's input tensor must remain produced by some node in
// the model.
TEST_F(LiteRtOpSelectorIrTest,
       ParamTensorToBufferPreservesProducerForOtherConsumers) {
  const IrTensor* raw_param = AddTensor(BHWC(1, 1, 1, 7), DataType::kInt32);
  const IrTensor* param = AddTensor(BHWC(1, 1, 1, 7), DataType::kInt32);
  builder_.Copy(Handle(raw_param), Handle(param));

  const IrTensor* src_k = AddTensor(BHWC(1, 1, 8, 64));
  const IrTensor* src_v = AddTensor(BHWC(1, 1, 8, 64));
  const IrTensor* dst_k = AddTensor(BHWC(1, 1, 8, 64));
  const IrTensor* dst_v = AddTensor(BHWC(1, 1, 8, 64));

  AddValuesToCacheAttributes attr{
      .kv_cache_batch_size = 1, .cache_size = 64, .head_size = 64};
  ASSERT_OK(SelectOp(kAddValuesToCacheType, attr, {src_k, src_v, param},
                     {dst_k, dst_v}));

  SliceAttributes slice_attr{.starts = BHWC(0, 0, 0, 3),
                             .ends = BHWC(1, 1, 1, 7),
                             .strides = BHWC(1, 1, 1, 1)};
  auto sliced_handle = builder_.StridedSlice(Handle(param), slice_attr);
  IrTensor sliced_param(sliced_handle.id);

  GpuModel gpu_model;
  ASSERT_OK(BuildModel({raw_param, src_k, src_v},
                       {dst_k, dst_v, &sliced_param}, &gpu_model));

  absl::flat_hash_set<ValueId> defined_tensors;
  for (const auto& [in_id, ref_id] : gpu_model.input_ids_and_refs) {
    defined_tensors.insert(in_id);
  }
  for (const auto& [const_id, desc] : gpu_model.const_tensors) {
    defined_tensors.insert(const_id);
  }
  for (const auto& node : gpu_model.nodes) {
    for (ValueId out_id : node.outputs) {
      defined_tensors.insert(out_id);
    }
  }
  for (const auto& node : gpu_model.nodes) {
    for (ValueId in_id : node.inputs) {
      EXPECT_TRUE(defined_tensors.contains(in_id))
          << "Node '" << node.name << "' reads tensor " << in_id
          << " which has no producer in the GpuModel.";
    }
  }

  bool found_cache_node = false;
  for (const auto& node : gpu_model.nodes) {
    if (node.name == kAddValuesToCacheType) {
      found_cache_node = true;
      ASSERT_EQ(node.inputs.size(), 3);
      EXPECT_EQ(gpu_model.tensors.at(node.inputs[2]).GetStorageType(),
                TensorStorageType::kBuffer);
    }
  }
  EXPECT_TRUE(found_cache_node);
}

TEST_F(LiteRtOpSelectorIrTest,
       AddValuesToCacheIntermediateOutputsUseBufferForSdpaTransposed) {
  const IrTensor* q = AddTensor(BHWC(1, 4, 1, 64));
  const IrTensor* src_k = AddTensor(BHWC(1, 1, 32, 64));
  const IrTensor* src_v = AddTensor(BHWC(1, 1, 32, 64));
  const IrTensor* param = AddTensor(BHWC(1, 1, 1, 7), DataType::kInt32);
  const IrTensor* cache_k = AddTensor(BHWC(1, 1, 32, 64));
  const IrTensor* cache_v = AddTensor(BHWC(1, 1, 64, 32));
  const IrTensor* sdpa_out = AddTensor(BHWC(1, 4, 1, 64));

  AddValuesToCacheAttributes cache_attr{
      .kv_cache_batch_size = 1, .cache_size = 32, .head_size = 64};
  ASSERT_OK(SelectOp(kAddValuesToCacheType, cache_attr, {src_k, src_v, param},
                     {cache_k, cache_v}));

  SdpaTransposedAttributes sdpa_attr;
  sdpa_attr.from_cache_update = true;
  sdpa_attr.runtime_check.src_end_ch_index = 2;
  sdpa_attr.bmm1_weights.weights_shape = OHWI(32, 1, 1, 64);
  sdpa_attr.bmm1_weights.desc = ::ml_drift::GetFullyConnectedWeightsDesc(
      DataType::kFloat32, sdpa_attr.bmm1_weights.weights_shape);
  sdpa_attr.bmm1_weights.desc.layout = WeightsLayout::kOSpatialIOGroupO4I4;
  sdpa_attr.bmm2_weights.weights_shape = OHWI(64, 1, 1, 32);
  sdpa_attr.bmm2_weights.desc = ::ml_drift::GetFullyConnectedWeightsDesc(
      DataType::kFloat32, sdpa_attr.bmm2_weights.weights_shape);
  ASSERT_OK(SelectOp(kSdpaTransposedType, sdpa_attr,
                     {q, cache_k, cache_v, param}, {sdpa_out}));

  GpuModel gpu_model;
  ASSERT_OK(BuildModel({q, src_k, src_v, param}, {sdpa_out}, &gpu_model));

  bool found_cache_node = false;
  for (const auto& node : gpu_model.nodes) {
    if (node.name == kAddValuesToCacheType) {
      found_cache_node = true;
      ASSERT_EQ(node.outputs.size(), 2);
      for (ValueId out_id : node.outputs) {
        EXPECT_EQ(gpu_model.tensors.at(out_id).GetStorageType(),
                  TensorStorageType::kBuffer);
      }
    }
  }
  EXPECT_TRUE(found_cache_node);
}

TEST_F(LiteRtOpSelectorIrTest, ScaledDotProductAttentionUsesFlashSdpaKernel) {
  const IrTensor* q =
      AddTensor(BHWC(1, 10080, 12, 64), DataType::kFloat16,
                TensorStorageType::kBuffer);
  const IrTensor* k =
      AddTensor(BHWC(1, 10080, 12, 64), DataType::kFloat16,
                TensorStorageType::kBuffer);
  const IrTensor* v =
      AddTensor(BHWC(1, 10080, 12, 64), DataType::kFloat16,
                TensorStorageType::kBuffer);
  const IrTensor* out =
      AddTensor(BHWC(1, 10080, 12, 64), DataType::kFloat16,
                TensorStorageType::kBuffer);

  ::ml_drift::ScaledDotProductAttentionAttributes attr;
  attr.scale = 0.125f;
  ASSERT_OK(SelectOp(
      ToString(::ml_drift::OperationType::kScaledDotProductAttention), attr,
      {q, k, v}, {out}));

  GpuModel gpu_model;
  ASSERT_OK(BuildModel({q, k, v}, {out}, &gpu_model));
  ASSERT_EQ(gpu_model.nodes.size(), 5);
  EXPECT_EQ(gpu_model.nodes[3].name, "flash_sdpa");
}

TEST_F(LiteRtOpSelectorIrTest,
       ScaledDotProductAttentionFallsBackWhenUnsupported) {
  const IrTensor* q = AddTensor(BHWC(1, 64, 8, 256), DataType::kFloat16,
                                TensorStorageType::kBuffer);
  const IrTensor* k = AddTensor(BHWC(1, 64, 8, 256), DataType::kFloat16,
                                TensorStorageType::kBuffer);
  const IrTensor* v = AddTensor(BHWC(1, 64, 8, 256), DataType::kFloat16,
                                TensorStorageType::kBuffer);
  const IrTensor* out = AddTensor(BHWC(1, 64, 8, 256), DataType::kFloat16,
                                  TensorStorageType::kBuffer);

  ::ml_drift::ScaledDotProductAttentionAttributes attr;
  attr.scale = 0.0625f;
  ASSERT_OK(SelectOp(
      ToString(::ml_drift::OperationType::kScaledDotProductAttention), attr,
      {q, k, v}, {out}));

  GpuModel gpu_model;
  ASSERT_OK(BuildModel({q, k, v}, {out}, &gpu_model));
  EXPECT_FALSE(gpu_model.nodes.empty());
  for (const auto& node : gpu_model.nodes) {
    EXPECT_NE(node.name, "flash_sdpa");
  }
}

TEST_F(LiteRtOpSelectorIrTest,
       FullyConnectedInt4SymmetricExternalWeightsOmitsZeroPoint) {
  const IrTensor* src = AddTensor(BHWC(1, 1, 1, 64), DataType::kFloat16,
                                  TensorStorageType::kBuffer);
  const IrTensor* weights = AddTensor(BHWC(1, 1, 4, 32), DataType::kUint32,
                                      TensorStorageType::kBuffer);
  const IrTensor* scale = AddTensor(BHWC(1, 1, 4, 8), DataType::kFloat16,
                                    TensorStorageType::kBuffer);
  const IrTensor* out = AddTensor(BHWC(1, 1, 1, 16), DataType::kFloat16,
                                  TensorStorageType::kBuffer);

  ::ml_drift::FullyConnectedInt4Attributes attr;
  ::ml_drift::Tensor<OHWI, DataType::kInt4> w_tensor;
  w_tensor.shape = OHWI(16, 1, 1, 64);
  attr.weights = w_tensor;
  attr.scale.shape = OHWI(16, 1, 1, 2);
  attr.zero_point.shape = OHWI(0, 0, 0, 0);

  ASSERT_OK(SelectOp(ToString(::ml_drift::OperationType::kFullyConnectedInt4),
                     attr, {src, weights, scale}, {out}));

  GpuModel gpu_model;
  ASSERT_OK(BuildModel({src, weights, scale}, {out}, &gpu_model));
  ASSERT_EQ(gpu_model.nodes.size(), 1);
  EXPECT_EQ(gpu_model.nodes[0].inputs.size(), 3);
}

// In `IrModelToGpuModel`, external graph input/output `IrTensor`s keep
// `TensorStorageType::kUnknown` on `IrTensor::desc` while their resolved
// external descriptors live in `GpuModelBuilder` (`op_def`). Selecting
// `add_values_to_cache` must preserve those resolved descriptors instead of
// overwriting `op_def.src_tensors` with `IrTensor::desc`.
TEST_F(LiteRtOpSelectorIrTest,
       AddValuesToCachePreservesExternalInputDescriptors) {
  auto add_external_tensor = [&](const BHWC& shape, DataType dtype) {
    TensorDescriptor external_desc(dtype, TensorStorageType::kBuffer,
                                   Layout::kHWC);
    external_desc.SetBHWCShape(shape);
    auto handle = builder_.AddTensor(external_desc);
    create_info_.external_mutable_tensors[handle.id] = external_desc;
    IrTensor* tensor =
        tensors_.emplace_back(std::make_unique<IrTensor>(handle.id)).get();
    tensor->desc = TensorDescriptor(dtype, TensorStorageType::kUnknown,
                                    Layout::kHWC);
    tensor->desc.SetBHWCShape(shape);
    return std::make_pair(tensor, external_desc);
  };

  auto [src_k, src_k_desc] = add_external_tensor(BHWC(1, 2, 2, 16),
                                                 DataType::kFloat32);
  auto [src_v, src_v_desc] = add_external_tensor(BHWC(1, 2, 2, 16),
                                                 DataType::kFloat32);
  auto [param, param_desc] = add_external_tensor(BHWC(1, 1, 1, 7),
                                                 DataType::kInt32);
  auto [dst_k, dst_k_desc] = add_external_tensor(BHWC(1, 2, 16, 8),
                                                 DataType::kUint8);
  auto [dst_v, dst_v_desc] = add_external_tensor(BHWC(1, 2, 8, 16),
                                                 DataType::kUint8);

  OperationDef op_def;
  op_def.src_tensors = {src_k_desc, src_v_desc, param_desc};
  op_def.dst_tensors = {dst_k_desc, dst_v_desc};

  AddValuesToCacheAttributes attr{
      .kv_cache_batch_size = 2,
      .cache_size = 16,
      .head_size = 16,
      .kv_cache_dtype = DataType::kInt4,
      .scale_k = 0.25f,
      .scale_v = 0.5f,
  };
  IrOp* op = ir_model_.add_op();
  op->name = kAddValuesToCacheType;
  op->attr = attr;
  ASSERT_OK(selector_.GPUOperationFromNode(
      op_def, {src_k, src_v, param}, {dst_k, dst_v}, *op, &builder_));

  GpuModel gpu_model;
  ASSERT_OK(BuildModel({src_k, src_v, param}, {dst_k, dst_v}, &gpu_model));
  ASSERT_EQ(gpu_model.nodes.size(), 1);
  EXPECT_EQ(gpu_model.nodes[0].name, kAddValuesToCacheType);
}

TEST_F(LiteRtOpSelectorIrTest,
       AddValuesToCacheAndStartPosPromoteToBufferForQsaComposites) {
  const IrTensor* q_idx = AddTensor(BHWC(1, 1, 4, 16));
  const IrTensor* k_idx_new = AddTensor(BHWC(1, 1, 1, 16));
  const IrTensor* k_norm_w = AddTensor(BHWC(1, 1, 1, 16));
  const IrTensor* b_cos = AddTensor(BHWC(1, 1, 8, 8));
  const IrTensor* b_sin = AddTensor(BHWC(1, 1, 8, 8));
  // `start_pos` starts as kTexture2D and must be promoted to kBuffer.
  const IrTensor* start_pos = AddTensor(BHWC(1, 1, 1, 1), DataType::kInt32);
  const IrTensor* mask = AddTensor(BHWC(1, 1, 1, 32));
  const IrTensor* topk = AddTensor(BHWC(1, 1, 1, 2), DataType::kInt32);
  const IrTensor* new_ring = AddTensor(BHWC(1, 1, 4, 16), DataType::kFloat32,
                                       TensorStorageType::kBuffer);
  const IrTensor* new_pool = AddTensor(BHWC(1, 1, 8, 16), DataType::kFloat32,
                                       TensorStorageType::kBuffer);

  QsaIndexerUpdateAttributes idx_attr{
      .compress_ratio = 4,
      .block_topk = 2,
      .rms_norm_eps = 1e-6f,
      .scale = 0.25f,
  };
  ASSERT_OK(SelectOp(
      kQsaIndexerUpdateType, idx_attr,
      {q_idx, k_idx_new, k_norm_w, b_cos, b_sin, start_pos, mask},
      {topk, new_ring, new_pool}));

  const IrTensor* src_k = AddTensor(BHWC(1, 1, 32, 64));
  const IrTensor* src_v = AddTensor(BHWC(1, 1, 32, 64));
  const IrTensor* param = AddTensor(BHWC(1, 1, 1, 7), DataType::kInt32);
  const IrTensor* cache_k = AddTensor(BHWC(1, 1, 32, 64));
  const IrTensor* cache_v = AddTensor(BHWC(1, 1, 64, 32));
  AddValuesToCacheAttributes cache_attr{
      .kv_cache_batch_size = 1, .cache_size = 32, .head_size = 64};
  ASSERT_OK(SelectOp(kAddValuesToCacheType, cache_attr, {src_k, src_v, param},
                     {cache_k, cache_v}));

  const IrTensor* q_main = AddTensor(BHWC(1, 4, 1, 64));
  const IrTensor* sdpa_out = AddTensor(BHWC(1, 1, 4, 64));
  SparseSdpaTransposedAttributes sdpa_attr{
      .compress_ratio = 4,
      .block_topk = 2,
      .scale = 0.125f,
      .k_ts_idx = 2,
      .v_ts_idx = 3,
      .from_cache_update = true,
  };
  ASSERT_OK(SelectOp(kSparseSdpaTransposedType, sdpa_attr,
                     {q_main, cache_k, cache_v, topk, mask}, {sdpa_out}));

  GpuModel gpu_model;
  ASSERT_OK(BuildModel({q_idx, k_idx_new, k_norm_w, b_cos, b_sin, start_pos,
                        mask, src_k, src_v, param, q_main},
                       {sdpa_out, new_ring, new_pool}, &gpu_model));

  bool found_sparse_sdpa = false;
  bool found_ring_update = false;
  for (const auto& node : gpu_model.nodes) {
    if (node.name == "qsa_ring_and_pool_update") {
      found_ring_update = true;
      // Sources: k_idx_new, k_norm_weight, block_cos, block_sin, start_pos,
      // mask; `start_pos` (GPU input 5) must be promoted to kBuffer.
      ASSERT_EQ(node.inputs.size(), 6);
      EXPECT_EQ(gpu_model.tensors.at(node.inputs[4]).GetStorageType(),
                TensorStorageType::kBuffer);
    }
    if (node.name == kSparseSdpaTransposedType) {
      found_sparse_sdpa = true;
      ASSERT_EQ(node.inputs.size(), 5);
      EXPECT_EQ(gpu_model.tensors.at(node.inputs[1]).GetStorageType(),
                TensorStorageType::kBuffer);
      EXPECT_EQ(gpu_model.tensors.at(node.inputs[2]).GetStorageType(),
                TensorStorageType::kBuffer);
    }
  }
  EXPECT_TRUE(found_sparse_sdpa);
  EXPECT_TRUE(found_ring_update);
}

TEST_F(LiteRtOpSelectorIrTest,
       SparseSdpaTransposedBoundsMaskScanWithCacheUpdateParams) {
  const IrTensor* src_k = AddTensor(BHWC(1, 1, 32, 64));
  const IrTensor* src_v = AddTensor(BHWC(1, 1, 32, 64));
  // `param` starts as kTexture2D and must be promoted to kBuffer for both
  // consumers.
  const IrTensor* param = AddTensor(BHWC(1, 1, 1, 7), DataType::kInt32);
  const IrTensor* cache_k = AddTensor(BHWC(1, 1, 32, 64));
  const IrTensor* cache_v = AddTensor(BHWC(1, 1, 64, 32));
  AddValuesToCacheAttributes cache_attr{
      .kv_cache_batch_size = 1, .cache_size = 32, .head_size = 64};
  ASSERT_OK(SelectOp(kAddValuesToCacheType, cache_attr, {src_k, src_v, param},
                     {cache_k, cache_v}));

  const IrTensor* q_main = AddTensor(BHWC(1, 4, 1, 64));
  const IrTensor* topk = AddTensor(BHWC(1, 1, 1, 2), DataType::kInt32);
  const IrTensor* mask = AddTensor(BHWC(1, 1, 1, 32));
  const IrTensor* sdpa_out = AddTensor(BHWC(1, 1, 4, 64));
  SparseSdpaTransposedAttributes sdpa_attr{
      .compress_ratio = 4,
      .block_topk = 2,
      .scale = 0.125f,
      .k_ts_idx = 2,
      .v_ts_idx = 3,
      .from_cache_update = true,
  };
  ASSERT_OK(SelectOp(kSparseSdpaTransposedType, sdpa_attr,
                     {q_main, cache_k, cache_v, topk, mask, param},
                     {sdpa_out}));

  GpuModel gpu_model;
  ASSERT_OK(BuildModel({src_k, src_v, param, q_main, topk, mask}, {sdpa_out},
                       &gpu_model));

  bool found_prepare = false;
  for (const auto& node : gpu_model.nodes) {
    if (node.name == "sparse_prepare_blocks") {
      found_prepare = true;
      // Sources: topk, mask, params.
      ASSERT_EQ(node.inputs.size(), 3);
      EXPECT_EQ(gpu_model.tensors.at(node.inputs[2]).GetStorageType(),
                TensorStorageType::kBuffer);
    }
  }
  EXPECT_TRUE(found_prepare);
}

TEST_F(LiteRtOpSelectorIrTest, BlockFfwInternalOpsLowerCleanly) {
  const IrTensor* x = AddTensor(BHWC(1, 1, 4, 16));
  const IrTensor* part0 = AddTensor(BHWC(1, 1, 4, 8));
  const IrTensor* part1 = AddTensor(BHWC(1, 1, 4, 8));
  const IrTensor* packed = AddTensor(BHWC(1, 2, 4, 8));
  const IrTensor* act = AddTensor(BHWC(1, 2, 4, 8));

  ASSERT_OK(SelectOp(kBlockFfwUnpackPartType,
                     BlockFfwUnpackPartAttributes{.part = 0, .num_parts = 2},
                     {x}, {part0}));
  ASSERT_OK(SelectOp(kBlockFfwUnpackPartType,
                     BlockFfwUnpackPartAttributes{.part = 1, .num_parts = 2},
                     {x}, {part1}));
  ASSERT_OK(SelectOp(kBlockFfwPackPartsType,
                     BlockFfwPackPartsAttributes{.num_parts = 2},
                     {part0, part1}, {packed}));
  ASSERT_OK(SelectOp(kBlockFfwSiluType, std::any{}, {packed}, {act}));

  GpuModel gpu_model;
  ASSERT_OK(BuildModel({x}, {act}, &gpu_model));
  EXPECT_FALSE(gpu_model.nodes.empty());
}

TEST_F(LiteRtOpSelectorIrTest, BlockFfwEdgeFcSubgraphFusesSingleTokenDecode) {
  struct EdgeIrOptions {
    int tokens = 1;
    bool mismatch_qdq = false;
    bool extra_consumer = false;
    bool swap_parts = false;
    bool trailing_qdq_extra_input = false;
  };
  auto run_edge_match = [&](const EdgeIrOptions& opts) {
    const int tokens = opts.tokens;
    IrModel model;
    absl::flat_hash_map<ValueId, TensorDescriptor> runtime_tensors;
    absl::flat_hash_map<ValueId, TensorDescriptor> const_tensors;
    auto add_rt = [&](const BHWC& shape) {
      IrTensor* t = model.add_tensor(DataType::kFloat32, shape);
      TensorDescriptor desc(DataType::kFloat32, TensorStorageType::kBuffer,
                            Layout::kHWC);
      desc.SetBHWCShape(shape);
      runtime_tensors[t->id] = desc;
      return t->id;
    };
    auto add_const = [&](const BHWC& shape, DataType dt) {
      IrTensor* t = model.add_tensor(dt, shape);
      TensorDescriptor desc(dt, TensorStorageType::kBuffer, Layout::kLinear);
      desc.SetBHWCShape(shape);
      const_tensors[t->id] = desc;
      return t->id;
    };

    const auto x_id = add_rt(BHWC(1, 1, tokens, 16));
    const auto out_id = add_rt(BHWC(1, 2, tokens, 8));
    model.add_input(x_id);
    model.add_output(out_id);

    std::vector<::ml_drift::ir::IrTensorId> parts(2);
    ::ml_drift::ir::IrOpId first_op_id = 0;
    for (int k = 0; k < 2; ++k) {
      const auto unp_id = add_rt(BHWC(1, 1, tokens, 8));
      IrOp* unp = model.add_op();
      if (k == 0) first_op_id = unp->id;
      unp->name = kBlockFfwUnpackPartType;
      unp->attr = BlockFfwUnpackPartAttributes{
          .part = opts.swap_parts ? (1 - k) : k, .num_parts = 2};
      model.AddConsumer(x_id, unp->id);
      model.SetProducer(unp_id, unp->id);

      if (opts.extra_consumer && k == 0) {
        const auto sink_id = add_rt(BHWC(1, 1, tokens, 8));
        IrOp* extra = model.add_op();
        extra->name = kBlockFfwSiluType;
        model.AddConsumer(unp_id, extra->id);
        model.SetProducer(sink_id, extra->id);
      }

      const float in_sc = (opts.mismatch_qdq && k == 1) ? 0.03f : 0.025f;
      const auto q_in_id = add_rt(BHWC(1, 1, tokens, 8));
      IrOp* q_in = model.add_op();
      q_in->name = ToString(::ml_drift::OperationType::kQuantizeAndDequantize);
      q_in->attr = ::ml_drift::QuantizeAndDequantizeAttributes{
          .min = -128.0f * in_sc, .max = 127.0f * in_sc, .scale = in_sc};
      model.AddConsumer(unp_id, q_in->id);
      model.SetProducer(q_in_id, q_in->id);

      const auto w_id = add_const(BHWC(1, 1, 1, 4), DataType::kUint32);
      const auto s_id = add_const(BHWC(1, 1, 1, 8), DataType::kFloat32);
      const auto zp_id = add_const(BHWC(1, 1, 1, 8), DataType::kFloat32);
      const auto fc_out_id = add_rt(BHWC(1, 1, tokens, 8));
      IrOp* fc = model.add_op();
      fc->name = ToString(::ml_drift::OperationType::kFullyConnectedInt2);
      ::ml_drift::FullyConnectedInt2Attributes fc_attr;
      ::ml_drift::Tensor<OHWI, DataType::kInt2> w_dummy;
      w_dummy.shape = OHWI(8, 1, 1, 8);
      fc_attr.weights = w_dummy;
      fc_attr.scale.shape = OHWI(8, 1, 1, 1);
      fc_attr.zero_point.shape = OHWI(8, 1, 1, 1);
      fc->attr = std::move(fc_attr);
      model.AddConsumer(q_in_id, fc->id);
      model.AddConsumer(w_id, fc->id);
      model.AddConsumer(s_id, fc->id);
      model.AddConsumer(zp_id, fc->id);
      model.SetProducer(fc_out_id, fc->id);

      parts[k] = add_rt(BHWC(1, 1, tokens, 8));
      IrOp* q_out = model.add_op();
      q_out->name = ToString(::ml_drift::OperationType::kQuantizeAndDequantize);
      q_out->attr = ::ml_drift::QuantizeAndDequantizeAttributes{
          .min = -6.4f, .max = 6.35f, .scale = 0.05f};
      model.AddConsumer(fc_out_id, q_out->id);
      model.SetProducer(parts[k], q_out->id);
    }

    const auto packed_id = add_rt(BHWC(1, 2, tokens, 8));
    IrOp* pack = model.add_op();
    pack->name = kBlockFfwPackPartsType;
    pack->attr = BlockFfwPackPartsAttributes{.num_parts = 2};
    model.AddConsumer(parts[0], pack->id);
    model.AddConsumer(parts[1], pack->id);
    model.SetProducer(packed_id, pack->id);

    IrOp* trail_qdq = model.add_op();
    trail_qdq->name =
        ToString(::ml_drift::OperationType::kQuantizeAndDequantize);
    trail_qdq->attr = ::ml_drift::QuantizeAndDequantizeAttributes{
        .min = -7.68f, .max = 7.62f, .scale = 0.06f};
    model.AddConsumer(packed_id, trail_qdq->id);
    if (opts.trailing_qdq_extra_input) {
      const auto extra_in_id = add_rt(BHWC(1, 2, tokens, 8));
      model.AddConsumer(extra_in_id, trail_qdq->id);
    }
    model.SetProducer(out_id, trail_qdq->id);

    GpuModelBuilder builder(gpu_info_, {.storage = TensorStorageType::kBuffer},
                            std::move(runtime_tensors),
                            std::move(const_tensors));
    CreateGpuModelInfo create_info{.precision = CalculationsPrecision::kF32,
                                   .storage_type = TensorStorageType::kBuffer};
    LiteRtOpSelector selector(&create_info, &gpu_info_);
    absl::flat_hash_set<::ml_drift::ir::IrOpId> consumed;
    absl::flat_hash_set<::ml_drift::ir::IrOpId> new_consumed;
    absl::Status status = selector.GPUSubgraphFromIrModel(
        model, first_op_id, consumed, &new_consumed, &builder);
    GpuModel gpu_model;
    std::vector<std::string> node_names;
    if (status.ok()) {
      const ValueId final_out_id = new_consumed.contains(trail_qdq->id)
                                       ? static_cast<ValueId>(out_id)
                                       : static_cast<ValueId>(packed_id);
      EXPECT_OK(builder.GetGpuModel({static_cast<ValueId>(x_id)},
                                    {final_out_id}, &gpu_model));
      for (const auto& node : gpu_model.nodes) {
        node_names.push_back(node.name);
      }
    }
    return std::make_pair(status,
                          std::make_pair(new_consumed.size(), node_names));
  };

  auto [decode_status, decode_res] = run_edge_match({.tokens = 1});
  ASSERT_OK(decode_status);
  // 2 * (Unpack + QDQ + FC + QDQ) + Pack + trailing QDQ = 10 fused ops.
  EXPECT_EQ(decode_res.first, 10);
  ASSERT_EQ(decode_res.second.size(), 1);
  EXPECT_EQ(decode_res.second[0], "block_ffw_edge_fc");

  auto [prefill_status, prefill_res] = run_edge_match({.tokens = 4});
  EXPECT_FALSE(prefill_status.ok());
  EXPECT_EQ(prefill_res.first, 0);

  // Mismatched branch QDQ scales must not fuse.
  auto [mismatch_status, mismatch_res] =
      run_edge_match({.tokens = 1, .mismatch_qdq = true});
  EXPECT_FALSE(mismatch_status.ok());
  EXPECT_EQ(mismatch_res.first, 0);

  // Extra consumer on an intermediate tensor must not fuse.
  auto [extra_status, extra_res] =
      run_edge_match({.tokens = 1, .extra_consumer = true});
  EXPECT_FALSE(extra_status.ok());
  EXPECT_EQ(extra_res.first, 0);

  // Misordered `part != k` across branches must not fuse.
  auto [swap_status, swap_res] =
      run_edge_match({.tokens = 1, .swap_parts = true});
  EXPECT_FALSE(swap_status.ok());
  EXPECT_EQ(swap_res.first, 0);

  // Trailing QDQ with extra input is not absorbed, while core stage still
  // fuses (9 ops instead of 10).
  auto [trail_status, trail_res] =
      run_edge_match({.tokens = 1, .trailing_qdq_extra_input = true});
  ASSERT_OK(trail_status);
  EXPECT_EQ(trail_res.first, 9);
  ASSERT_EQ(trail_res.second.size(), 1);
  EXPECT_EQ(trail_res.second[0], "block_ffw_edge_fc");
}

TEST_F(LiteRtOpSelectorIrTest, ShortConvStepDynamicWeightsFromIrOp) {
  constexpr int kSeq = 4;
  constexpr int kHidden = 32;
  constexpr int kHeads = 4;
  constexpr int kTaps = 4;

  auto run_short_conv = [&](bool is_gated, BHWC dyn_shape,
                            bool with_num_valid) -> absl::Status {
    const IrTensor* in_proj =
        AddTensor(BHWC(1, 1, kSeq, kHidden), DataType::kFloat32,
                  TensorStorageType::kBuffer);
    const IrTensor* weight =
        AddTensor(BHWC(1, 1, kTaps, kHidden), DataType::kFloat32,
                  TensorStorageType::kBuffer);
    const IrTensor* dyn_weight =
        AddTensor(dyn_shape, DataType::kFloat32, TensorStorageType::kBuffer);
    const IrTensor* out =
        AddTensor(BHWC(1, 1, kSeq, kHidden), DataType::kFloat32,
                  TensorStorageType::kBuffer);
    const IrTensor* next_state =
        AddTensor(BHWC(1, 1, kTaps - 1, kHidden), DataType::kFloat32,
                  TensorStorageType::kBuffer);

    std::vector<const IrTensor*> inputs = {in_proj, weight, dyn_weight};
    if (with_num_valid) {
      inputs.push_back(AddTensor(BHWC(1, 1, 1, 1), DataType::kInt32,
                                 TensorStorageType::kBuffer));
    }

    ShortConvStepAttributes attr;
    attr.conv_L_cache = kTaps;
    attr.is_gated = is_gated;
    attr.use_silu = false;
    attr.channels_last = true;
    attr.num_heads = kHeads;
    attr.residual_scale = 0.5f;

    absl::Status status =
        SelectOp("short_conv_step", attr, inputs, {out, next_state});
    if (status.ok()) {
      GpuModel gpu_model;
      EXPECT_OK(BuildModel(inputs, {out, next_state}, &gpu_model));
      bool saw_short_conv = false;
      for (const auto& node : gpu_model.nodes) {
        if (node.name == "short_conv_step") {
          saw_short_conv = true;
        }
      }
      EXPECT_TRUE(saw_short_conv);
    }
    return status;
  };

  // Valid dynamic-weight IR op (with and without num_valid_tokens).
  EXPECT_OK(run_short_conv(/*is_gated=*/false, BHWC(1, 1, kSeq, kHeads * kTaps),
                           /*with_num_valid=*/false));
  EXPECT_OK(run_short_conv(/*is_gated=*/false, BHWC(1, 1, kSeq, kHeads * kTaps),
                           /*with_num_valid=*/true));
  // Defense-in-depth: reject gated dynamic conv and mismatched dyn_weight
  // shape.
  EXPECT_FALSE(
      run_short_conv(/*is_gated=*/true, BHWC(1, 1, kSeq, kHeads * kTaps),
                     /*with_num_valid=*/false)
          .ok());
  EXPECT_FALSE(run_short_conv(/*is_gated=*/false,
                              BHWC(1, 1, kSeq, kHeads * kTaps + 4),
                              /*with_num_valid=*/false)
                   .ok());
}

TEST_F(LiteRtOpSelectorIrTest, KroneckerRotationUsesKroneckerRotationKernel) {
  const BHWC shape(1, 1, 4, 16 * 4);
  const IrTensor* src = AddTensor(shape);
  const IrTensor* other = AddTensor(shape);
  const IrTensor* dst = AddTensor(shape);

  ::litert::ml_drift::KroneckerRotationAttributes attr;
  attr.inner_size = 16;
  attr.outer_size = 4;
  attr.inner_weights.assign(16 * 16, 0.1f);
  attr.outer_weights.assign(4 * 4, 0.1f);

  // The rotation takes exactly one input.
  EXPECT_EQ(SelectOp(::litert::ml_drift::kKroneckerRotationType, attr,
                     {src, other}, {dst})
                .code(),
            absl::StatusCode::kInvalidArgument);
  // Attributes of another operation are rejected.
  EXPECT_EQ(SelectOp(::litert::ml_drift::kKroneckerRotationType,
                     SliceAttributes(), {src}, {dst})
                .code(),
            absl::StatusCode::kInvalidArgument);
  ASSERT_OK(SelectOp(::litert::ml_drift::kKroneckerRotationType, attr, {src},
                     {dst}));

  GpuModel gpu_model;
  ASSERT_OK(BuildModel({src}, {dst}, &gpu_model));
  ASSERT_EQ(gpu_model.nodes.size(), 1);
  EXPECT_EQ(gpu_model.nodes[0].name, "kronecker_rotation_fused");
  EXPECT_EQ(gpu_model.nodes[0].outputs[0], static_cast<ValueId>(dst->id));
}

TEST_F(LiteRtOpSelectorIrTest, DeduplicatesSharedInt4KvCacheUnpack) {
  auto add_buf = [&](const BHWC& shape, DataType dtype) {
    return AddTensor(shape, dtype, TensorStorageType::kBuffer);
  };
  const IrTensor* q1 = add_buf(BHWC(1, 4, 1, 64), DataType::kFloat16);
  const IrTensor* q2 = add_buf(BHWC(1, 4, 1, 64), DataType::kFloat16);
  const IrTensor* q3 = add_buf(BHWC(1, 4, 1, 64), DataType::kFloat16);
  const IrTensor* q4 = add_buf(BHWC(1, 4, 1, 64), DataType::kFloat16);
  const IrTensor* k1 = add_buf(BHWC(1, 1, 32, 32), DataType::kUint8);
  const IrTensor* v1 = add_buf(BHWC(1, 1, 32, 32), DataType::kUint8);
  const IrTensor* k2 = add_buf(BHWC(1, 1, 32, 32), DataType::kUint8);
  const IrTensor* v2 = add_buf(BHWC(1, 1, 32, 32), DataType::kUint8);
  const IrTensor* param = add_buf(BHWC(1, 1, 1, 4), DataType::kInt32);
  const IrTensor* out1 = add_buf(BHWC(1, 4, 1, 64), DataType::kFloat16);
  const IrTensor* out2 = add_buf(BHWC(1, 4, 1, 64), DataType::kFloat16);
  const IrTensor* out3 = add_buf(BHWC(1, 4, 1, 64), DataType::kFloat16);
  const IrTensor* out4 = add_buf(BHWC(1, 4, 1, 64), DataType::kFloat16);

  SdpaTransposedAttributes attr;
  attr.from_cache_update = true;
  attr.kv_cache_dtype = DataType::kInt4;
  attr.scale_k = 0.05f;
  attr.scale_v = 0.05f;
  attr.runtime_check.src_end_ch_index = 2;
  attr.bmm1_weights.weights_shape = OHWI(32, 1, 1, 64);
  attr.bmm1_weights.desc = ::ml_drift::GetFullyConnectedWeightsDesc(
      DataType::kUint8, attr.bmm1_weights.weights_shape);
  attr.bmm1_weights.desc.layout = WeightsLayout::kOSpatialIOGroupO4I4;
  attr.bmm2_weights.weights_shape = OHWI(64, 1, 1, 32);
  attr.bmm2_weights.desc = ::ml_drift::GetFullyConnectedWeightsDesc(
      DataType::kUint8, attr.bmm2_weights.weights_shape);
  attr.bmm2_weights.desc.layout = WeightsLayout::kOSpatialIOGroupI4O4;

  SdpaTransposedAttributes attr_diff_param_idx = attr;
  attr_diff_param_idx.runtime_check.src_end_ch_index = 3;

  ASSERT_OK(SelectOp(kSdpaTransposedType, attr, {q1, k1, v1, param}, {out1}));
  ASSERT_OK(SelectOp(kSdpaTransposedType, attr, {q2, k1, v1, param}, {out2}));
  ASSERT_OK(SelectOp(kSdpaTransposedType, attr, {q3, k2, v2, param}, {out3}));
  ASSERT_OK(SelectOp(kSdpaTransposedType, attr_diff_param_idx,
                     {q4, k1, v1, param}, {out4}));

  GpuModel gpu_model;
  ASSERT_OK(BuildModel({q1, q2, q3, q4, k1, v1, k2, v2, param},
                       {out1, out2, out3, out4}, &gpu_model));

  int unpack_count = 0;
  for (const auto& gpu_node : gpu_model.nodes) {
    if (gpu_node.name == "unpack_int4_kv_cache") {
      ++unpack_count;
    }
  }
  EXPECT_EQ(unpack_count, 3);
}

TEST_F(LiteRtOpSelectorIrTest,
       ReusesSelectorAcrossSequentialBuildersAtSameAddress) {
  SdpaTransposedAttributes attr;
  attr.from_cache_update = true;
  attr.kv_cache_dtype = DataType::kInt4;
  attr.scale_k = 0.05f;
  attr.scale_v = 0.05f;
  attr.runtime_check.src_end_ch_index = 2;
  attr.bmm1_weights.weights_shape = OHWI(32, 1, 1, 64);
  attr.bmm1_weights.desc = ::ml_drift::GetFullyConnectedWeightsDesc(
      DataType::kUint8, attr.bmm1_weights.weights_shape);
  attr.bmm1_weights.desc.layout = WeightsLayout::kOSpatialIOGroupO4I4;
  attr.bmm2_weights.weights_shape = OHWI(64, 1, 1, 32);
  attr.bmm2_weights.desc = ::ml_drift::GetFullyConnectedWeightsDesc(
      DataType::kUint8, attr.bmm2_weights.weights_shape);
  attr.bmm2_weights.desc.layout = WeightsLayout::kOSpatialIOGroupI4O4;

  std::optional<GpuModelBuilder> builder;
  const GpuModelBuilder* first_builder_addr = nullptr;

  auto run_build = [&](bool call_reset) {
    if (call_reset) {
      selector_.Reset();
    }
    builder.emplace(gpu_info_, ::ml_drift::GpuModelBuilderOptions{
                                   .storage = TensorStorageType::kBuffer});
    if (first_builder_addr == nullptr) {
      first_builder_addr = &*builder;
    } else {
      ASSERT_EQ(&*builder, first_builder_addr);
    }

    std::vector<std::unique_ptr<IrTensor>> local_tensors;
    auto add_buf = [&](const BHWC& shape, DataType dtype) {
      TensorDescriptor desc(dtype, TensorStorageType::kBuffer, Layout::kHWC);
      desc.SetBHWCShape(shape);
      auto handle = builder->AddTensor(desc);
      IrTensor* t =
          local_tensors.emplace_back(std::make_unique<IrTensor>(handle.id))
              .get();
      t->desc = handle.tensor_desc;
      return t;
    };
    const IrTensor* q1 = add_buf(BHWC(1, 4, 1, 64), DataType::kFloat16);
    const IrTensor* q2 = add_buf(BHWC(1, 4, 1, 64), DataType::kFloat16);
    const IrTensor* k1 = add_buf(BHWC(1, 1, 32, 32), DataType::kUint8);
    const IrTensor* v1 = add_buf(BHWC(1, 1, 32, 32), DataType::kUint8);
    const IrTensor* param = add_buf(BHWC(1, 1, 1, 4), DataType::kInt32);
    const IrTensor* out1 = add_buf(BHWC(1, 4, 1, 64), DataType::kFloat16);
    const IrTensor* out2 = add_buf(BHWC(1, 4, 1, 64), DataType::kFloat16);

    auto select_sdpa = [&](const IrTensor* q, const IrTensor* out) {
      IrOp op(0);
      op.name = kSdpaTransposedType;
      op.attr = attr;
      OperationDef op_def;
      op_def.src_tensors = {q->desc, k1->desc, v1->desc, param->desc};
      op_def.dst_tensors = {out->desc};
      return selector_.GPUOperationFromNode(op_def, {q, k1, v1, param}, {out},
                                            op, &*builder);
    };
    ASSERT_OK(select_sdpa(q1, out1));
    ASSERT_OK(select_sdpa(q2, out2));

    GpuModel gpu_model;
    ASSERT_OK(builder->GetGpuModel(
        {static_cast<ValueId>(q1->id), static_cast<ValueId>(q2->id),
         static_cast<ValueId>(k1->id), static_cast<ValueId>(v1->id),
         static_cast<ValueId>(param->id)},
        {static_cast<ValueId>(out1->id), static_cast<ValueId>(out2->id)},
        &gpu_model));
    int unpack_count = 0;
    for (const auto& gpu_node : gpu_model.nodes) {
      if (gpu_node.name == "unpack_int4_kv_cache") {
        ++unpack_count;
      }
      for (uint32_t in_id : gpu_node.inputs) {
        EXPECT_TRUE(gpu_model.tensors.contains(in_id) ||
                    gpu_model.const_tensors.contains(in_id));
      }
    }
    EXPECT_EQ(unpack_count, 1);
  };

  run_build(/*call_reset=*/false);
  run_build(/*call_reset=*/false);
  run_build(/*call_reset=*/true);
}
}  // namespace
}  // namespace litert::ml_drift::ir
