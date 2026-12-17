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

#include "ml_drift_delegate/delegate/composite/litert_op_selector.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/kernels/fully_connected.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/task/weights_layout.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift/common/tensor_handle.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/add_values_to_cache_parser.h"
#include "ml_drift_delegate/delegate/composite/block_ffw_parser.h"
#include "ml_drift_delegate/delegate/composite/fused_sdpa_cache_update_parser.h"
#include "ml_drift_delegate/delegate/composite/kronecker_rotation_kernel.h"
#include "ml_drift_delegate/delegate/composite/sdpa_transposed_kernel.h"
#include "ml_drift_delegate/delegate/composite/sdpa_transposed_parser.h"
#include "ml_drift_delegate/delegate/composite/short_conv_step_parser.h"
#include "ml_drift_delegate/delegate/composite/sparse_sdpa_transposed_parser.h"

namespace litert::ml_drift {
namespace {

using ::absl_testing::StatusIs;
using ::ml_drift::BHWC;
using ::ml_drift::CalculationsPrecision;
using ::ml_drift::CreateGpuModelInfo;
using ::ml_drift::DataType;
using ::ml_drift::GpuApi;
using ::ml_drift::GpuInfo;
using ::ml_drift::GpuModel;
using ::ml_drift::GpuModelBuilder;
using ::ml_drift::GpuModelBuilderOptions;
using ::ml_drift::GraphFloat32;
using ::ml_drift::Layout;
using ::ml_drift::Node;
using ::ml_drift::OHWI;
using ::ml_drift::OperationDef;
using ::ml_drift::SliceAttributes;
using ::ml_drift::TensorDescriptor;
using ::ml_drift::TensorHandle;
using ::ml_drift::TensorStorageType;
using ::ml_drift::Value;
using ::ml_drift::ValueId;
using ::ml_drift::WeightsLayout;
using ::testing::HasSubstr;
using ::testing::Not;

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

// Regression test for b/565413009: when a runtime-param tensor (produced by an
// earlier op with TEXTURE_2D storage) is consumed both by a composite op that
// requires BUFFER storage (such as `add_values_to_cache`) and by another op
// that expects the original TEXTURE_2D tensor (such as a channel slice in the
// ring-buffer SDPA path), `ParamTensorToBuffer` must not orphan the original
// tensor by re-pointing its producer. Every consumer's input tensor must remain
// produced by some node in the model.
TEST(LiteRtOpSelectorTest,
     ParamTensorToBufferPreservesProducerForOtherConsumers) {
  const GpuInfo gpu_info = GetTestGpuInfo();
  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF32;
  create_info.storage_type = TensorStorageType::kTexture2D;

  GpuModelBuilderOptions options;
  options.storage = TensorStorageType::kTexture2D;
  GpuModelBuilder builder(gpu_info, options);

  // Graph input and an internal producer that writes `param_tensor` with
  // TEXTURE_2D storage (modeling the in-graph concat that builds `param'`).
  const TensorDescriptor param_tex_desc(
      DataType::kInt32, TensorStorageType::kTexture2D, Layout::kHWC);
  TensorDescriptor raw_param_desc = param_tex_desc;
  raw_param_desc.SetBHWCShape(BHWC(1, 1, 1, 7));
  TensorDescriptor param_desc = param_tex_desc;
  param_desc.SetBHWCShape(BHWC(1, 1, 1, 7));

  auto raw_param = builder.AddTensor(raw_param_desc);
  auto param = builder.AddTensor(param_desc);
  builder.Copy(raw_param, param);

  // Tensors for `add_values_to_cache` (inputs: src_k, src_v, param; outputs:
  // dst_k, dst_v).
  TensorDescriptor kv_desc(DataType::kFloat32, TensorStorageType::kTexture2D,
                           Layout::kHWC);
  kv_desc.SetBHWCShape(BHWC(1, 1, 8, 64));
  auto src_k = builder.AddTensor(kv_desc);
  auto src_v = builder.AddTensor(kv_desc);
  auto dst_k = builder.AddTensor(kv_desc);
  auto dst_v = builder.AddTensor(kv_desc);

  Value v_src_k{src_k.id, {DataType::kFloat32, BHWC(1, 1, 8, 64)}};
  Value v_src_v{src_v.id, {DataType::kFloat32, BHWC(1, 1, 8, 64)}};
  Value v_param{param.id, {DataType::kInt32, BHWC(1, 1, 1, 7)}};
  Value v_dst_k{dst_k.id, {DataType::kFloat32, BHWC(1, 1, 8, 64)}};
  Value v_dst_v{dst_v.id, {DataType::kFloat32, BHWC(1, 1, 8, 64)}};

  OperationDef cache_op_def;
  cache_op_def.src_tensors = {src_k.tensor_desc, src_v.tensor_desc,
                              param.tensor_desc};
  cache_op_def.dst_tensors = {dst_k.tensor_desc, dst_v.tensor_desc};

  GraphFloat32 graph;
  Node* cache_node = graph.NewNode();
  cache_node->operation.type = kAddValuesToCacheType;
  AddValuesToCacheAttributes attr;
  attr.kv_cache_batch_size = 1;
  attr.cache_size = 64;
  attr.head_size = 64;
  cache_node->operation.attributes = attr;

  LiteRtOpSelector selector(&create_info, &gpu_info);
  ASSERT_OK(selector.GPUOperationFromNode(cache_op_def,
                                          {&v_src_k, &v_src_v, &v_param},
                                          {&v_dst_k, &v_dst_v}, *cache_node,
                                          &builder));

  // Second consumer of the original `param` tensor (as TEXTURE_2D), modeling
  // `rest = param'[3:7]` in the ring-buffer SDPA path.
  SliceAttributes slice_attr;
  slice_attr.starts = BHWC(0, 0, 0, 3);
  slice_attr.ends = BHWC(1, 1, 1, 7);
  slice_attr.strides = BHWC(1, 1, 1, 1);
  auto sliced_param = builder.StridedSlice(param, slice_attr);

  GpuModel gpu_model;
  ASSERT_OK(builder.GetGpuModel({raw_param.id, src_k.id, src_v.id},
                                {dst_k.id, dst_v.id, sliced_param.id},
                                &gpu_model));

  // Build the set of tensors that have a valid source (graph input, constant,
  // or produced by a node).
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

  // Every node input must be defined. Before the fix, `param.id` had its
  // producer hijacked to `new_param_tensor.id`, leaving the StridedSlice node
  // reading an unproduced tensor.
  for (const auto& node : gpu_model.nodes) {
    for (ValueId in_id : node.inputs) {
      EXPECT_TRUE(defined_tensors.contains(in_id))
          << "Node '" << node.name << "' reads tensor " << in_id
          << " which has no producer in the GpuModel.";
    }
  }

  // And the `add_values_to_cache` node must receive a BUFFER-storage param.
  bool found_cache_node = false;
  for (const auto& node : gpu_model.nodes) {
    if (node.name == kAddValuesToCacheType) {
      found_cache_node = true;
      ASSERT_EQ(node.inputs.size(), 3);
      const ValueId cache_param_id = node.inputs[2];
      ASSERT_TRUE(gpu_model.tensors.contains(cache_param_id));
      EXPECT_EQ(gpu_model.tensors.at(cache_param_id).GetStorageType(),
                TensorStorageType::kBuffer);
    }
  }
  EXPECT_TRUE(found_cache_node);
}

TEST(LiteRtOpSelectorTest, FusedSdpaCacheUpdateConvertsParamTensorToBuffer) {
  const GpuInfo gpu_info = GetTestGpuInfo();
  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF32;
  create_info.storage_type = TensorStorageType::kTexture2D;

  GpuModelBuilderOptions options;
  options.storage = TensorStorageType::kTexture2D;
  GpuModelBuilder builder(gpu_info, options);

  auto add_tex_tensor = [&](DataType dtype, const BHWC& shape) {
    TensorDescriptor desc(dtype, TensorStorageType::kTexture2D, Layout::kHWC);
    desc.SetBHWCShape(shape);
    return builder.AddTensor(desc);
  };
  auto add_buf_tensor = [&](DataType dtype, const BHWC& shape) {
    TensorDescriptor desc(dtype, TensorStorageType::kBuffer, Layout::kHWC);
    desc.SetBHWCShape(shape);
    return builder.AddTensor(desc);
  };

  const int Hkv = 2, G = 1, T = 4, W = 16, D = 8;
  auto q = add_tex_tensor(DataType::kFloat32, BHWC(1, Hkv, G * T, D));
  auto kc = add_buf_tensor(DataType::kFloat32, BHWC(1, Hkv, W, D));
  auto vc = add_buf_tensor(DataType::kFloat32, BHWC(1, Hkv, D, W));
  auto kn = add_tex_tensor(DataType::kFloat32, BHWC(1, Hkv, T, D));
  auto vn = add_tex_tensor(DataType::kFloat32, BHWC(1, Hkv, D, T));
  auto mask = add_tex_tensor(DataType::kFloat32, BHWC(1, 1, T, W + T));
  auto param = add_tex_tensor(DataType::kInt32, BHWC(1, 1, 1, 7));
  auto attn_out = add_tex_tensor(DataType::kFloat32, BHWC(1, Hkv, G * T, D));
  auto kc_out = add_buf_tensor(DataType::kFloat32, BHWC(1, Hkv, W, D));
  auto vc_out = add_buf_tensor(DataType::kFloat32, BHWC(1, Hkv, D, W));

  Value v_q{q.id, {DataType::kFloat32, BHWC(1, Hkv, G * T, D)}};
  Value v_kc{kc.id, {DataType::kFloat32, BHWC(1, Hkv, W, D)}};
  Value v_vc{vc.id, {DataType::kFloat32, BHWC(1, Hkv, D, W)}};
  Value v_kn{kn.id, {DataType::kFloat32, BHWC(1, Hkv, T, D)}};
  Value v_vn{vn.id, {DataType::kFloat32, BHWC(1, Hkv, D, T)}};
  Value v_mask{mask.id, {DataType::kFloat32, BHWC(1, 1, T, W + T)}};
  Value v_param{param.id, {DataType::kInt32, BHWC(1, 1, 1, 7)}};
  Value v_attn{attn_out.id, {DataType::kFloat32, BHWC(1, Hkv, G * T, D)}};
  Value v_kc_out{kc_out.id, {DataType::kFloat32, BHWC(1, Hkv, W, D)}};
  Value v_vc_out{vc_out.id, {DataType::kFloat32, BHWC(1, Hkv, D, W)}};

  OperationDef op_def;
  op_def.src_tensors = {q.tensor_desc,    kc.tensor_desc, vc.tensor_desc,
                        kn.tensor_desc,   vn.tensor_desc, mask.tensor_desc,
                        param.tensor_desc};
  op_def.dst_tensors = {attn_out.tensor_desc, kc_out.tensor_desc,
                        vc_out.tensor_desc};

  GraphFloat32 graph;
  Node* sdpa_node = graph.NewNode();
  sdpa_node->operation.type = kFusedSdpaCacheUpdateType;
  FusedSdpaCacheUpdateAttributes attr;
  attr.update_cache = true;
  sdpa_node->operation.attributes = attr;

  LiteRtOpSelector selector(&create_info, &gpu_info);
  ASSERT_OK(selector.GPUOperationFromNode(
      op_def, {&v_q, &v_kc, &v_vc, &v_kn, &v_vn, &v_mask, &v_param},
      {&v_attn, &v_kc_out, &v_vc_out}, *sdpa_node, &builder));

  GpuModel gpu_model;
  ASSERT_OK(
      builder.GetGpuModel({q.id, kc.id, vc.id, kn.id, vn.id, mask.id, param.id},
                          {attn_out.id, kc_out.id, vc_out.id}, &gpu_model));

  // Verify that the softmax and ring-cache write ops inside
  // fused_sdpa_cache_update receive a BUFFER-storage param tensor.
  int checked_nodes = 0;
  for (const auto& node : gpu_model.nodes) {
    if (node.name == "fused_sdpa_masked_softmax") {
      ASSERT_EQ(node.inputs.size(), 4);
      const ValueId param_id = node.inputs[3];
      ASSERT_TRUE(gpu_model.tensors.contains(param_id));
      EXPECT_EQ(gpu_model.tensors.at(param_id).GetStorageType(),
                TensorStorageType::kBuffer);
      ++checked_nodes;
    } else if (node.name == "fused_sdpa_ring_cache_write") {
      ASSERT_EQ(node.inputs.size(), 4);
      const ValueId param_id = node.inputs[2];
      ASSERT_TRUE(gpu_model.tensors.contains(param_id));
      EXPECT_EQ(gpu_model.tensors.at(param_id).GetStorageType(),
                TensorStorageType::kBuffer);
      ++checked_nodes;
    }
  }
  EXPECT_EQ(checked_nodes, 2);
}

TEST(LiteRtOpSelectorTest, FusedSdpaCacheUpdateRejectsScaleOnFloatQuery) {
  const GpuInfo gpu_info = GetTestGpuInfo();
  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF32;
  create_info.storage_type = TensorStorageType::kBuffer;

  GpuModelBuilderOptions options;
  options.storage = TensorStorageType::kBuffer;
  GpuModelBuilder builder(gpu_info, options);

  auto add_buf = [&](DataType dtype, const BHWC& shape) {
    TensorDescriptor desc(dtype, TensorStorageType::kBuffer, Layout::kHWC);
    desc.SetBHWCShape(shape);
    return builder.AddTensor(desc);
  };

  constexpr int kHkv = 2, kT = 4, kW = 16, kD = 8;
  auto query = add_buf(DataType::kFloat32, BHWC(1, kHkv, kT, kD));
  auto key_cache = add_buf(DataType::kFloat32, BHWC(1, kHkv, kW, kD));
  auto value_cache = add_buf(DataType::kFloat32, BHWC(1, kHkv, kD, kW));
  auto key_new = add_buf(DataType::kFloat32, BHWC(1, kHkv, kT, kD));
  auto value_new = add_buf(DataType::kFloat32, BHWC(1, kHkv, kD, kT));
  auto mask = add_buf(DataType::kFloat32, BHWC(1, 1, kT, kW + kT));
  auto param = add_buf(DataType::kInt32, BHWC(1, 1, 1, 7));
  auto attn_out = add_buf(DataType::kFloat32, BHWC(1, kHkv, kT, kD));

  Value v_query{query.id, {DataType::kFloat32, BHWC(1, kHkv, kT, kD)}};
  Value v_kc{key_cache.id, {DataType::kFloat32, BHWC(1, kHkv, kW, kD)}};
  Value v_vc{value_cache.id, {DataType::kFloat32, BHWC(1, kHkv, kD, kW)}};
  Value v_kn{key_new.id, {DataType::kFloat32, BHWC(1, kHkv, kT, kD)}};
  Value v_vn{value_new.id, {DataType::kFloat32, BHWC(1, kHkv, kD, kT)}};
  Value v_mask{mask.id, {DataType::kFloat32, BHWC(1, 1, kT, kW + kT)}};
  Value v_param{param.id, {DataType::kInt32, BHWC(1, 1, 1, 7)}};
  Value v_attn{attn_out.id, {DataType::kFloat32, BHWC(1, kHkv, kT, kD)}};

  OperationDef op_def;
  op_def.src_tensors = {
      query.tensor_desc, key_cache.tensor_desc, value_cache.tensor_desc,
      key_new.tensor_desc, value_new.tensor_desc, mask.tensor_desc,
      param.tensor_desc};
  op_def.dst_tensors = {attn_out.tensor_desc};

  GraphFloat32 graph;
  Node* sdpa_node = graph.NewNode();
  sdpa_node->operation.type = kFusedSdpaCacheUpdateType;
  FusedSdpaCacheUpdateAttributes attr;
  attr.scale_q = 0.0625f;
  sdpa_node->operation.attributes = attr;

  LiteRtOpSelector selector(&create_info, &gpu_info);
  EXPECT_EQ(
      selector
          .GPUOperationFromNode(
              op_def,
              {&v_query, &v_kc, &v_vc, &v_kn, &v_vn, &v_mask, &v_param},
              {&v_attn}, *sdpa_node, &builder)
          .code(),
      absl::StatusCode::kInvalidArgument);
}

TEST(LiteRtOpSelectorTest,
     AddValuesToCacheIntermediateOutputsUseBufferForSdpaTransposed) {
  const GpuInfo gpu_info = GetTestGpuInfo();
  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF32;
  create_info.storage_type = TensorStorageType::kTexture2D;

  GpuModelBuilderOptions options;
  options.storage = TensorStorageType::kTexture2D;
  GpuModelBuilder builder(gpu_info, options);

  TensorDescriptor q_desc(DataType::kFloat32, TensorStorageType::kTexture2D,
                          Layout::kHWC);
  q_desc.SetBHWCShape(BHWC(1, 4, 1, 64));
  TensorDescriptor k_desc(DataType::kFloat32, TensorStorageType::kTexture2D,
                          Layout::kHWC);
  k_desc.SetBHWCShape(BHWC(1, 1, 32, 64));
  TensorDescriptor v_in_desc = k_desc;
  TensorDescriptor v_cache_desc(DataType::kFloat32,
                                TensorStorageType::kTexture2D, Layout::kHWC);
  v_cache_desc.SetBHWCShape(BHWC(1, 1, 64, 32));
  TensorDescriptor param_desc(DataType::kInt32, TensorStorageType::kTexture2D,
                              Layout::kHWC);
  param_desc.SetBHWCShape(BHWC(1, 1, 1, 7));

  auto q = builder.AddTensor(q_desc);
  auto src_k = builder.AddTensor(k_desc);
  auto src_v = builder.AddTensor(v_in_desc);
  auto param = builder.AddTensor(param_desc);
  auto cache_k = builder.AddTensor(k_desc);
  auto cache_v = builder.AddTensor(v_cache_desc);
  auto sdpa_out = builder.AddTensor(q_desc);

  Value v_q{q.id, {DataType::kFloat32, BHWC(1, 4, 1, 64)}};
  Value v_src_k{src_k.id, {DataType::kFloat32, BHWC(1, 1, 32, 64)}};
  Value v_src_v{src_v.id, {DataType::kFloat32, BHWC(1, 1, 32, 64)}};
  Value v_param{param.id, {DataType::kInt32, BHWC(1, 1, 1, 7)}};
  Value v_cache_k{cache_k.id, {DataType::kFloat32, BHWC(1, 1, 32, 64)}};
  Value v_cache_v{cache_v.id, {DataType::kFloat32, BHWC(1, 1, 64, 32)}};
  Value v_sdpa_out{sdpa_out.id, {DataType::kFloat32, BHWC(1, 4, 1, 64)}};

  OperationDef cache_op_def;
  cache_op_def.src_tensors = {src_k.tensor_desc, src_v.tensor_desc,
                              param.tensor_desc};
  cache_op_def.dst_tensors = {cache_k.tensor_desc, cache_v.tensor_desc};

  GraphFloat32 graph;
  Node* cache_node = graph.NewNode();
  cache_node->operation.type = kAddValuesToCacheType;
  AddValuesToCacheAttributes cache_attr;
  cache_attr.kv_cache_batch_size = 1;
  cache_attr.cache_size = 32;
  cache_attr.head_size = 64;
  cache_node->operation.attributes = cache_attr;

  LiteRtOpSelector selector(&create_info, &gpu_info);
  ASSERT_OK(selector.GPUOperationFromNode(
      cache_op_def, {&v_src_k, &v_src_v, &v_param}, {&v_cache_k, &v_cache_v},
      *cache_node, &builder));

  Node* sdpa_node = graph.NewNode();
  sdpa_node->operation.type = kSdpaTransposedType;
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
  sdpa_node->operation.attributes = sdpa_attr;

  OperationDef sdpa_op_def;
  sdpa_op_def.src_tensors = {q.tensor_desc, cache_k.tensor_desc,
                             cache_v.tensor_desc, param.tensor_desc};
  sdpa_op_def.dst_tensors = {sdpa_out.tensor_desc};

  ASSERT_OK(selector.GPUOperationFromNode(
      sdpa_op_def, {&v_q, &v_cache_k, &v_cache_v, &v_param}, {&v_sdpa_out},
      *sdpa_node, &builder));

  GpuModel gpu_model;
  ASSERT_OK(builder.GetGpuModel({q.id, src_k.id, src_v.id, param.id},
                                {sdpa_out.id}, &gpu_model));

  bool found_cache_node = false;
  for (const auto& node : gpu_model.nodes) {
    if (node.name == kAddValuesToCacheType) {
      found_cache_node = true;
      ASSERT_EQ(node.outputs.size(), 2);
      for (ValueId out_id : node.outputs) {
        ASSERT_TRUE(gpu_model.tensors.contains(out_id));
        EXPECT_EQ(gpu_model.tensors.at(out_id).GetStorageType(),
                  TensorStorageType::kBuffer);
      }
    }
  }
  EXPECT_TRUE(found_cache_node);
}

TEST(LiteRtOpSelectorTest,
     SparseSdpaTransposedBoundsMaskScanWithCacheUpdateParams) {
  const GpuInfo gpu_info = GetTestGpuInfo();
  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF32;
  create_info.storage_type = TensorStorageType::kTexture2D;

  GpuModelBuilderOptions options;
  options.storage = TensorStorageType::kTexture2D;
  GpuModelBuilder builder(gpu_info, options);

  auto add_tensor = [&](DataType dtype, const BHWC& shape) {
    TensorDescriptor desc(dtype, TensorStorageType::kTexture2D, Layout::kHWC);
    desc.SetBHWCShape(shape);
    return builder.AddTensor(desc);
  };
  auto q = add_tensor(DataType::kFloat32, BHWC(1, 4, 1, 64));
  auto src_k = add_tensor(DataType::kFloat32, BHWC(1, 1, 32, 64));
  auto src_v = add_tensor(DataType::kFloat32, BHWC(1, 1, 32, 64));
  // `param` starts as kTexture2D and is promoted to kBuffer for both consumers.
  auto param = add_tensor(DataType::kInt32, BHWC(1, 1, 1, 7));
  auto cache_k = add_tensor(DataType::kFloat32, BHWC(1, 1, 32, 64));
  auto cache_v = add_tensor(DataType::kFloat32, BHWC(1, 1, 64, 32));
  auto topk = add_tensor(DataType::kInt32, BHWC(1, 1, 1, 2));
  auto mask = add_tensor(DataType::kFloat32, BHWC(1, 1, 1, 32));
  auto sdpa_out = add_tensor(DataType::kFloat32, BHWC(1, 1, 4, 64));

  Value v_q{q.id, {DataType::kFloat32, BHWC(1, 4, 1, 64)}};
  Value v_src_k{src_k.id, {DataType::kFloat32, BHWC(1, 1, 32, 64)}};
  Value v_src_v{src_v.id, {DataType::kFloat32, BHWC(1, 1, 32, 64)}};
  Value v_param{param.id, {DataType::kInt32, BHWC(1, 1, 1, 7)}};
  Value v_cache_k{cache_k.id, {DataType::kFloat32, BHWC(1, 1, 32, 64)}};
  Value v_cache_v{cache_v.id, {DataType::kFloat32, BHWC(1, 1, 64, 32)}};
  Value v_topk{topk.id, {DataType::kInt32, BHWC(1, 1, 1, 2)}};
  Value v_mask{mask.id, {DataType::kFloat32, BHWC(1, 1, 1, 32)}};
  Value v_sdpa_out{sdpa_out.id, {DataType::kFloat32, BHWC(1, 1, 4, 64)}};

  OperationDef cache_op_def;
  cache_op_def.src_tensors = {src_k.tensor_desc, src_v.tensor_desc,
                              param.tensor_desc};
  cache_op_def.dst_tensors = {cache_k.tensor_desc, cache_v.tensor_desc};

  GraphFloat32 graph;
  Node* cache_node = graph.NewNode();
  cache_node->operation.type = kAddValuesToCacheType;
  AddValuesToCacheAttributes cache_attr;
  cache_attr.kv_cache_batch_size = 1;
  cache_attr.cache_size = 32;
  cache_attr.head_size = 64;
  cache_node->operation.attributes = cache_attr;

  LiteRtOpSelector selector(&create_info, &gpu_info);
  ASSERT_OK(selector.GPUOperationFromNode(
      cache_op_def, {&v_src_k, &v_src_v, &v_param}, {&v_cache_k, &v_cache_v},
      *cache_node, &builder));

  Node* sdpa_node = graph.NewNode();
  sdpa_node->operation.type = kSparseSdpaTransposedType;
  sdpa_node->operation.attributes = SparseSdpaTransposedAttributes{
      .compress_ratio = 4,
      .block_topk = 2,
      .scale = 0.125f,
      .k_ts_idx = 2,
      .v_ts_idx = 3,
      .from_cache_update = true,
  };
  OperationDef sdpa_op_def;
  sdpa_op_def.src_tensors = {q.tensor_desc,       cache_k.tensor_desc,
                             cache_v.tensor_desc, topk.tensor_desc,
                             mask.tensor_desc,    param.tensor_desc};
  sdpa_op_def.dst_tensors = {sdpa_out.tensor_desc};
  ASSERT_OK(selector.GPUOperationFromNode(
      sdpa_op_def, {&v_q, &v_cache_k, &v_cache_v, &v_topk, &v_mask, &v_param},
      {&v_sdpa_out}, *sdpa_node, &builder));

  GpuModel gpu_model;
  ASSERT_OK(builder.GetGpuModel(
      {q.id, src_k.id, src_v.id, param.id, topk.id, mask.id}, {sdpa_out.id},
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

TEST(LiteRtOpSelectorTest, ShortConvStepAllOptionCombinationsAndConvLengths) {
  const GpuInfo gpu_info = GetTestGpuInfo();
  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF32;
  create_info.storage_type = TensorStorageType::kTexture2D;

  constexpr int kHiddenSize = 6144;
  for (int filter_size : {2, 3, 4, 7, 8}) {
    const int state_cache_size = filter_size - 1;
    for (bool is_gated : {false, true}) {
      for (bool use_silu : {false, true}) {
        GpuModelBuilderOptions options;
        options.storage = TensorStorageType::kTexture2D;
        GpuModelBuilder builder(gpu_info, options);

        const int in_channels = is_gated ? (3 * kHiddenSize) : kHiddenSize;
        TensorDescriptor in_proj_desc(
            DataType::kFloat32, TensorStorageType::kTexture2D, Layout::kHWC);
        in_proj_desc.SetBHWCShape(BHWC(1, 1, 1, in_channels));
        TensorDescriptor conv_weight_desc(
            DataType::kFloat32, TensorStorageType::kTexture2D, Layout::kHWC);
        conv_weight_desc.SetBHWCShape(BHWC(1, 1, filter_size, kHiddenSize));
        TensorDescriptor out_desc(
            DataType::kFloat32, TensorStorageType::kTexture2D, Layout::kHWC);
        out_desc.SetBHWCShape(BHWC(1, 1, 1, kHiddenSize));
        TensorDescriptor next_state_desc(
            DataType::kFloat32, TensorStorageType::kBuffer, Layout::kHWC);
        next_state_desc.SetBHWCShape(BHWC(1, 1, state_cache_size, kHiddenSize));

        auto in_proj = builder.AddTensor(in_proj_desc);
        auto conv_weight = builder.AddTensor(conv_weight_desc);
        auto out = builder.AddTensor(out_desc);
        auto next_state = builder.AddTensor(next_state_desc);

        Value v_in_proj{
            in_proj.id, {DataType::kFloat32, BHWC(1, 1, 1, in_channels)}};
        Value v_conv_weight{
            conv_weight.id,
            {DataType::kFloat32, BHWC(1, 1, filter_size, kHiddenSize)}};
        Value v_out{out.id, {DataType::kFloat32, BHWC(1, 1, 1, kHiddenSize)}};
        Value v_next_state{
            next_state.id,
            {DataType::kFloat32, BHWC(1, 1, state_cache_size, kHiddenSize)}};

        OperationDef op_def;
        op_def.src_tensors = {in_proj.tensor_desc, conv_weight.tensor_desc};
        op_def.dst_tensors = {out.tensor_desc, next_state.tensor_desc};

        GraphFloat32 graph;
        Node* conv_node = graph.NewNode();
        conv_node->operation.type = kShortConvStepType;
        ShortConvStepAttributes attr;
        attr.conv_L_cache = filter_size;
        attr.is_gated = is_gated;
        attr.use_silu = use_silu;
        conv_node->operation.attributes = attr;

        LiteRtOpSelector selector(&create_info, &gpu_info);
        ASSERT_OK(selector.GPUOperationFromNode(
            op_def, {&v_in_proj, &v_conv_weight}, {&v_out, &v_next_state},
            *conv_node, &builder));

        GpuModel gpu_model;
        ASSERT_OK(builder.GetGpuModel({in_proj.id, conv_weight.id},
                                      {out.id, next_state.id}, &gpu_model));

        ASSERT_EQ(gpu_model.nodes.size(), 1);
        EXPECT_EQ(gpu_model.nodes[0].name, "short_conv_step");
        const std::string& code = gpu_model.nodes[0].gpu_operation->code_;
        EXPECT_THAT(code,
                    HasSubstr("convert_float4(args.state_in_out_buffer["));
        EXPECT_THAT(
            code,
            HasSubstr("acc0 += wt" + std::to_string(filter_size - 1) +
                      " * bx0;"));
        if (is_gated) {
          EXPECT_THAT(code, HasSubstr("S + 2 * args.num_slices"));
          EXPECT_THAT(code, HasSubstr("S + args.num_slices"));
        } else {
          EXPECT_THAT(code, Not(HasSubstr("args.num_slices")));
        }
        if (use_silu) {
          EXPECT_THAT(code, HasSubstr("exp(-acc0)"));
        } else {
          EXPECT_THAT(code, Not(HasSubstr("exp(-acc0)")));
        }
        EXPECT_THAT(code, HasSubstr("args.state_in_out_buffer[(((S) * "
                                    "args.state_in_out_height + (0)) * "
                                    "args.state_in_out_width + (0))] ="));
      }
    }
  }
}

TEST(LiteRtOpSelectorTest, ShortConvStepRejectsChannelsFirstStateOrWeight) {
  const GpuInfo gpu_info = GetTestGpuInfo();
  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF32;
  create_info.storage_type = TensorStorageType::kTexture2D;

  constexpr int kHiddenSize = 64;
  constexpr int kFilterSize = 3;
  constexpr int kStateCacheSize = kFilterSize - 1;
  const BHWC channels_last_weight(1, 1, kFilterSize, kHiddenSize);
  const BHWC channels_last_state(1, 1, kStateCacheSize, kHiddenSize);
  // Channels-first shapes of older exports: weight [H, 1, L] and state
  // [1, H, L - 1].
  const BHWC channels_first_weight(kHiddenSize, 1, 1, kFilterSize);
  const BHWC channels_first_state(1, 1, kHiddenSize, kStateCacheSize);
  for (const auto& [weight_shape, state_shape] :
       {std::pair(channels_first_weight, channels_last_state),
        std::pair(channels_last_weight, channels_first_state)}) {
    GpuModelBuilderOptions options;
    options.storage = TensorStorageType::kTexture2D;
    GpuModelBuilder builder(gpu_info, options);

    TensorDescriptor in_proj_desc(DataType::kFloat32,
                                  TensorStorageType::kTexture2D, Layout::kHWC);
    in_proj_desc.SetBHWCShape(BHWC(1, 1, 1, kHiddenSize));
    TensorDescriptor conv_weight_desc(
        DataType::kFloat32, TensorStorageType::kTexture2D, Layout::kHWC);
    conv_weight_desc.SetBHWCShape(weight_shape);
    TensorDescriptor out_desc(DataType::kFloat32, TensorStorageType::kTexture2D,
                              Layout::kHWC);
    out_desc.SetBHWCShape(BHWC(1, 1, 1, kHiddenSize));
    TensorDescriptor next_state_desc(DataType::kFloat32,
                                     TensorStorageType::kBuffer, Layout::kHWC);
    next_state_desc.SetBHWCShape(state_shape);

    auto in_proj = builder.AddTensor(in_proj_desc);
    auto conv_weight = builder.AddTensor(conv_weight_desc);
    auto out = builder.AddTensor(out_desc);
    auto next_state = builder.AddTensor(next_state_desc);

    Value v_in_proj{in_proj.id,
                    {DataType::kFloat32, BHWC(1, 1, 1, kHiddenSize)}};
    Value v_conv_weight{conv_weight.id, {DataType::kFloat32, weight_shape}};
    Value v_out{out.id, {DataType::kFloat32, BHWC(1, 1, 1, kHiddenSize)}};
    Value v_next_state{next_state.id, {DataType::kFloat32, state_shape}};

    OperationDef op_def;
    op_def.src_tensors = {in_proj.tensor_desc, conv_weight.tensor_desc};
    op_def.dst_tensors = {out.tensor_desc, next_state.tensor_desc};

    GraphFloat32 graph;
    Node* conv_node = graph.NewNode();
    conv_node->operation.type = kShortConvStepType;
    ShortConvStepAttributes attr;
    attr.conv_L_cache = kFilterSize;
    attr.is_gated = false;
    conv_node->operation.attributes = attr;

    LiteRtOpSelector selector(&create_info, &gpu_info);
    EXPECT_FALSE(selector
                     .GPUOperationFromNode(op_def, {&v_in_proj, &v_conv_weight},
                                           {&v_out, &v_next_state}, *conv_node,
                                           &builder)
                     .ok());
  }
}

TEST(LiteRtOpSelectorTest, ShortConvStepRejectsOutOfRangeConvLCache) {
  auto select_with_conv_l_cache = [](int conv_l_cache) -> absl::Status {
    const GpuInfo gpu_info = GetTestGpuInfo();
    CreateGpuModelInfo create_info;
    create_info.precision = CalculationsPrecision::kF32;
    create_info.storage_type = TensorStorageType::kTexture2D;

    GpuModelBuilderOptions options;
    options.storage = TensorStorageType::kTexture2D;
    GpuModelBuilder builder(gpu_info, options);

    constexpr int kHiddenSize = 64;
    const BHWC weight_shape(1, 1, conv_l_cache, kHiddenSize);
    const BHWC state_shape(1, 1, std::max(1, conv_l_cache - 1), kHiddenSize);

    TensorDescriptor in_proj_desc(DataType::kFloat32,
                                  TensorStorageType::kTexture2D, Layout::kHWC);
    in_proj_desc.SetBHWCShape(BHWC(1, 1, 1, kHiddenSize));
    TensorDescriptor conv_weight_desc(
        DataType::kFloat32, TensorStorageType::kTexture2D, Layout::kHWC);
    conv_weight_desc.SetBHWCShape(weight_shape);
    TensorDescriptor out_desc(DataType::kFloat32, TensorStorageType::kTexture2D,
                              Layout::kHWC);
    out_desc.SetBHWCShape(BHWC(1, 1, 1, kHiddenSize));
    TensorDescriptor next_state_desc(DataType::kFloat32,
                                     TensorStorageType::kBuffer, Layout::kHWC);
    next_state_desc.SetBHWCShape(state_shape);

    const TensorHandle in_proj = builder.AddTensor(in_proj_desc);
    const TensorHandle conv_weight = builder.AddTensor(conv_weight_desc);
    const TensorHandle out = builder.AddTensor(out_desc);
    const TensorHandle next_state = builder.AddTensor(next_state_desc);

    Value v_in_proj{in_proj.id,
                    {DataType::kFloat32, BHWC(1, 1, 1, kHiddenSize)}};
    Value v_conv_weight{conv_weight.id, {DataType::kFloat32, weight_shape}};
    Value v_out{out.id, {DataType::kFloat32, BHWC(1, 1, 1, kHiddenSize)}};
    Value v_next_state{next_state.id, {DataType::kFloat32, state_shape}};

    OperationDef op_def;
    op_def.src_tensors = {in_proj.tensor_desc, conv_weight.tensor_desc};
    op_def.dst_tensors = {out.tensor_desc, next_state.tensor_desc};

    GraphFloat32 graph;
    Node* conv_node = graph.NewNode();
    conv_node->operation.type = kShortConvStepType;
    ShortConvStepAttributes attr;
    attr.conv_L_cache = conv_l_cache;
    attr.is_gated = false;
    conv_node->operation.attributes = attr;

    LiteRtOpSelector selector(&create_info, &gpu_info);
    return selector.GPUOperationFromNode(op_def, {&v_in_proj, &v_conv_weight},
                                         {&v_out, &v_next_state}, *conv_node,
                                         &builder);
  };

  EXPECT_THAT(select_with_conv_l_cache(kMinShortConvLCache - 1),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(select_with_conv_l_cache(kMaxShortConvLCache + 1),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(LiteRtOpSelectorTest, ScaledDotProductAttentionUsesFlashSdpaKernel) {
  const GpuInfo gpu_info = GetTestGpuInfo();
  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF16;
  create_info.storage_type = TensorStorageType::kBuffer;

  GpuModelBuilderOptions options;
  options.storage = TensorStorageType::kBuffer;
  GpuModelBuilder builder(gpu_info, options);

  TensorDescriptor desc(DataType::kFloat16, TensorStorageType::kBuffer,
                        Layout::kHWC);
  desc.SetBHWCShape(BHWC(1, 10080, 12, 64));
  auto q = builder.AddTensor(desc);
  auto k = builder.AddTensor(desc);
  auto v = builder.AddTensor(desc);
  auto out = builder.AddTensor(desc);

  Value v_q{q.id, {DataType::kFloat16, BHWC(1, 10080, 12, 64)}};
  Value v_k{k.id, {DataType::kFloat16, BHWC(1, 10080, 12, 64)}};
  Value v_v{v.id, {DataType::kFloat16, BHWC(1, 10080, 12, 64)}};
  Value v_out{out.id, {DataType::kFloat16, BHWC(1, 10080, 12, 64)}};

  OperationDef op_def;
  op_def.src_tensors = {q.tensor_desc, k.tensor_desc, v.tensor_desc};
  op_def.dst_tensors = {out.tensor_desc};

  GraphFloat32 graph;
  Node* sdpa_node = graph.NewNode();
  sdpa_node->operation.type =
      ToString(::ml_drift::OperationType::kScaledDotProductAttention);
  ::ml_drift::ScaledDotProductAttentionAttributes attr;
  attr.scale = 0.125f;
  sdpa_node->operation.attributes = attr;

  LiteRtOpSelector selector(&create_info, &gpu_info);
  ASSERT_OK(selector.GPUOperationFromNode(op_def, {&v_q, &v_k, &v_v}, {&v_out},
                                          *sdpa_node, &builder));

  GpuModel gpu_model;
  ASSERT_OK(builder.GetGpuModel({q.id, k.id, v.id}, {out.id}, &gpu_model));
  ASSERT_EQ(gpu_model.nodes.size(), 5);
  EXPECT_EQ(gpu_model.nodes[3].name, "flash_sdpa");
}

TEST(LiteRtOpSelectorTest,
     ScaledDotProductAttentionFallsBackWhenUnsupported) {
  const GpuInfo gpu_info = GetTestGpuInfo();
  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF16;
  create_info.storage_type = TensorStorageType::kBuffer;

  GpuModelBuilderOptions options;
  options.storage = TensorStorageType::kBuffer;
  GpuModelBuilder builder(gpu_info, options);

  TensorDescriptor desc(DataType::kFloat16, TensorStorageType::kBuffer,
                        Layout::kHWC);
  desc.SetBHWCShape(BHWC(1, 64, 8, 256));
  auto q = builder.AddTensor(desc);
  auto k = builder.AddTensor(desc);
  auto v = builder.AddTensor(desc);
  auto out = builder.AddTensor(desc);

  Value v_q{q.id, {DataType::kFloat16, BHWC(1, 64, 8, 256)}};
  Value v_k{k.id, {DataType::kFloat16, BHWC(1, 64, 8, 256)}};
  Value v_v{v.id, {DataType::kFloat16, BHWC(1, 64, 8, 256)}};
  Value v_out{out.id, {DataType::kFloat16, BHWC(1, 64, 8, 256)}};

  OperationDef op_def;
  op_def.src_tensors = {q.tensor_desc, k.tensor_desc, v.tensor_desc};
  op_def.dst_tensors = {out.tensor_desc};

  GraphFloat32 graph;
  Node* sdpa_node = graph.NewNode();
  sdpa_node->operation.type =
      ToString(::ml_drift::OperationType::kScaledDotProductAttention);
  ::ml_drift::ScaledDotProductAttentionAttributes attr;
  attr.scale = 0.0625f;
  sdpa_node->operation.attributes = attr;

  LiteRtOpSelector selector(&create_info, &gpu_info);
  ASSERT_OK(selector.GPUOperationFromNode(op_def, {&v_q, &v_k, &v_v}, {&v_out},
                                          *sdpa_node, &builder));

  GpuModel gpu_model;
  ASSERT_OK(builder.GetGpuModel({q.id, k.id, v.id}, {out.id}, &gpu_model));
  EXPECT_FALSE(gpu_model.nodes.empty());
  for (const auto& node : gpu_model.nodes) {
    EXPECT_NE(node.name, "flash_sdpa");
  }
}
TEST(LiteRtOpSelectorTest,
     FullyConnectedInt4SymmetricExternalWeightsOmitsZeroPoint) {
  const GpuInfo gpu_info = GetTestGpuInfo();
  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF16;
  create_info.storage_type = TensorStorageType::kBuffer;

  GpuModelBuilderOptions options;
  options.storage = TensorStorageType::kBuffer;
  GpuModelBuilder builder(gpu_info, options);

  TensorDescriptor act_desc(DataType::kFloat16, TensorStorageType::kBuffer,
                            Layout::kHWC);
  act_desc.SetBHWCShape(BHWC(1, 1, 1, 64));
  auto src = builder.AddTensor(act_desc);

  TensorDescriptor out_desc(DataType::kFloat16, TensorStorageType::kBuffer,
                            Layout::kHWC);
  out_desc.SetBHWCShape(BHWC(1, 1, 1, 16));
  auto out = builder.AddTensor(out_desc);

  TensorDescriptor weights_desc(DataType::kUint32, TensorStorageType::kBuffer,
                                Layout::kHWC);
  weights_desc.SetBHWCShape(BHWC(1, 1, 4, 32));
  auto weights = builder.AddTensor(weights_desc);

  TensorDescriptor scale_desc(DataType::kFloat16, TensorStorageType::kBuffer,
                              Layout::kHWC);
  scale_desc.SetBHWCShape(BHWC(1, 1, 4, 8));
  auto scale = builder.AddTensor(scale_desc);

  Value v_src{src.id, {DataType::kFloat16, BHWC(1, 1, 1, 64)}};
  Value v_weights{weights.id, {DataType::kUint32, BHWC(1, 1, 4, 32)}};
  Value v_scale{scale.id, {DataType::kFloat16, BHWC(1, 1, 4, 8)}};
  Value v_out{out.id, {DataType::kFloat16, BHWC(1, 1, 1, 16)}};

  OperationDef op_def;
  op_def.src_tensors = {src.tensor_desc, weights.tensor_desc,
                        scale.tensor_desc};
  op_def.dst_tensors = {out.tensor_desc};

  GraphFloat32 graph;
  Node* fc_node = graph.NewNode();
  fc_node->operation.type =
      ToString(::ml_drift::OperationType::kFullyConnectedInt4);
  ::ml_drift::FullyConnectedInt4Attributes attr;
  ::ml_drift::Tensor<OHWI, DataType::kInt4> w_tensor;
  w_tensor.shape = OHWI(16, 1, 1, 64);
  attr.weights = w_tensor;
  attr.scale.shape = OHWI(16, 1, 1, 2);
  attr.zero_point.shape = OHWI(0, 0, 0, 0);
  fc_node->operation.attributes = attr;

  LiteRtOpSelector selector(&create_info, &gpu_info);
  ASSERT_OK(selector.GPUOperationFromNode(
      op_def, {&v_src, &v_weights, &v_scale}, {&v_out}, *fc_node, &builder));

  GpuModel gpu_model;
  ASSERT_OK(builder.GetGpuModel({src.id, weights.id, scale.id}, {out.id},
                                &gpu_model));
  ASSERT_EQ(gpu_model.nodes.size(), 1);
  EXPECT_EQ(gpu_model.nodes[0].inputs.size(), 3);
}

TEST(LiteRtOpSelectorTest,
     BlockFfwPackPartsUsesSerializableGridAndChunksForWebGpu) {
  GpuInfo gpu_info;
  gpu_info.gpu_api = GpuApi::kWebGpu;
  gpu_info.webgpu_info.max_storage_buffers_per_shader_stage = 8;
  gpu_info.webgpu_info.max_storage_textures_per_shader_stage = 4;

  auto run_pack = [&](int num_parts, TensorStorageType storage,
                      int expected_pack_nodes, bool expect_concat) {
    CreateGpuModelInfo create_info;
    create_info.precision = CalculationsPrecision::kF32;
    create_info.storage_type = storage;
    GpuModelBuilderOptions options;
    options.storage = storage;
    GpuModelBuilder builder(gpu_info, options);

    constexpr int kK2 = 2;
    constexpr int kS = 8;
    constexpr int kT = 2;
    std::vector<GpuModelBuilder::TensorHandle> src_handles;
    std::vector<Value> src_values;
    OperationDef op_def;
    src_handles.reserve(num_parts);
    src_values.reserve(num_parts);
    for (int k = 0; k < num_parts; ++k) {
      TensorDescriptor desc(DataType::kFloat32, storage, Layout::kHWC);
      desc.SetBHWCShape(BHWC(1, 1, kT, kK2 * kS));
      src_handles.push_back(builder.AddTensor(desc));
      op_def.src_tensors.push_back(src_handles.back().tensor_desc);
      src_values.push_back(
          Value{src_handles.back().id,
                {DataType::kFloat32, BHWC(1, 1, kT, kK2 * kS)}});
    }
    std::vector<Value*> src_ptrs;
    src_ptrs.reserve(num_parts);
    for (Value& v : src_values) src_ptrs.push_back(&v);

    TensorDescriptor dst_desc(DataType::kFloat32, storage, Layout::kHWC);
    dst_desc.SetBHWCShape(BHWC(1, kK2, kT, num_parts * kS));
    const auto dst_handle = builder.AddTensor(dst_desc);
    op_def.dst_tensors.push_back(dst_handle.tensor_desc);
    Value dst_val{dst_handle.id,
                  {DataType::kFloat32, BHWC(1, kK2, kT, num_parts * kS)}};

    GraphFloat32 graph;
    Node* pack_node = graph.NewNode();
    pack_node->operation.type = kBlockFfwPackPartsType;
    pack_node->operation.attributes =
        BlockFfwPackPartsAttributes{.num_parts = num_parts};

    LiteRtOpSelector selector(&create_info, &gpu_info);
    ASSERT_OK(selector.GPUOperationFromNode(op_def, src_ptrs, {&dst_val},
                                            *pack_node, &builder));

    std::vector<ValueId> in_ids;
    in_ids.reserve(num_parts);
    for (const auto& h : src_handles) in_ids.push_back(h.id);
    GpuModel gpu_model;
    ASSERT_OK(builder.GetGpuModel(in_ids, {dst_handle.id}, &gpu_model));

    int pack_count = 0;
    int concat_count = 0;
    const int max_bindings =
        storage == TensorStorageType::kBuffer
            ? gpu_info.webgpu_info.max_storage_buffers_per_shader_stage
            : gpu_info.webgpu_info.max_storage_textures_per_shader_stage;
    for (const auto& node : gpu_model.nodes) {
      EXPECT_LE(static_cast<int>(node.inputs.size() + node.outputs.size()),
                max_bindings);
      if (node.name == kBlockFfwPackPartsType) {
        ++pack_count;
        EXPECT_EQ(node.gpu_operation->tensor_to_grid_,
                  ::ml_drift::TensorToGrid::kWBToX_HDToY_SToZ);
      } else if (absl::StrContains(node.name, "concat")) {
        ++concat_count;
      }
    }
    EXPECT_EQ(pack_count, expected_pack_nodes);
    EXPECT_EQ(concat_count > 0, expect_concat);
  };

  // k1 = 2 on WebGPU buffer fits in 1 dispatch with kWBToX_HDToY_SToZ.
  run_pack(/*num_parts=*/2, TensorStorageType::kBuffer,
           /*expected_pack_nodes=*/1, /*expect_concat=*/false);
  // k1 = 8 on WebGPU buffer (limit 8 -> max_inputs 4) chunks into 2 packs +
  // concat.
  run_pack(/*num_parts=*/8, TensorStorageType::kBuffer,
           /*expected_pack_nodes=*/2, /*expect_concat=*/true);
  // k1 = 5 on WebGPU texture (limit 4 -> max_inputs 2) chunks into 3 packs
  // (sizes 2, 2, 1) + concat.
  run_pack(/*num_parts=*/5, TensorStorageType::kTexture2D,
           /*expected_pack_nodes=*/3, /*expect_concat=*/true);
}

TEST(LiteRtOpSelectorTest,
     BlockFfwKernelRejectsMalformedOpDefAndNonMultipleOf4Parts) {
  GpuInfo gpu_info = GetTestGpuInfo();
  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF32;
  create_info.storage_type = TensorStorageType::kBuffer;
  GpuModelBuilderOptions options;
  options.storage = TensorStorageType::kBuffer;
  GpuModelBuilder builder(gpu_info, options);
  LiteRtOpSelector selector(&create_info, &gpu_info);

  auto make_desc = [](DataType dtype, const BHWC& shape, Layout layout) {
    TensorDescriptor desc(dtype, TensorStorageType::kBuffer, layout);
    desc.SetBHWCShape(shape);
    return desc;
  };
  Value v0{0, {DataType::kFloat32, BHWC(1, 1, 1, 12)}};
  Value v1{1, {DataType::kFloat32, BHWC(1, 1, 1, 6)}};
  Value v2{2, {DataType::kFloat32, BHWC(1, 1, 1, 12)}};

  // UnpackPart: (c / num_parts) % 4 != 0 (12 / 2 = 6).
  {
    GraphFloat32 graph;
    Node* node = graph.NewNode();
    node->operation.type = kBlockFfwUnpackPartType;
    node->operation.attributes =
        BlockFfwUnpackPartAttributes{.part = 0, .num_parts = 2};
    OperationDef op_def;
    op_def.src_tensors = {
        make_desc(DataType::kFloat32, BHWC(1, 1, 1, 12), Layout::kHWC)};
    op_def.dst_tensors = {
        make_desc(DataType::kFloat32, BHWC(1, 1, 1, 6), Layout::kHWC)};
    EXPECT_EQ(selector.GPUOperationFromNode(op_def, {&v0}, {&v1}, *node,
                                            &builder)
                  .code(),
              absl::StatusCode::kInvalidArgument);
  }

  // UnpackPart: mismatched op_def tensor counts.
  {
    GraphFloat32 graph;
    Node* node = graph.NewNode();
    node->operation.type = kBlockFfwUnpackPartType;
    node->operation.attributes =
        BlockFfwUnpackPartAttributes{.part = 0, .num_parts = 2};
    OperationDef op_def;
    EXPECT_EQ(selector.GPUOperationFromNode(op_def, {&v0}, {&v1}, *node,
                                            &builder)
                  .code(),
              absl::StatusCode::kInvalidArgument);
  }

  // PackParts: (c / num_parts) % 4 != 0 (12 / 2 = 6).
  {
    GraphFloat32 graph;
    Node* node = graph.NewNode();
    node->operation.type = kBlockFfwPackPartsType;
    node->operation.attributes = BlockFfwPackPartsAttributes{.num_parts = 2};
    OperationDef op_def;
    op_def.src_tensors = {
        make_desc(DataType::kFloat32, BHWC(1, 1, 1, 6), Layout::kHWC),
        make_desc(DataType::kFloat32, BHWC(1, 1, 1, 6), Layout::kHWC)};
    op_def.dst_tensors = {
        make_desc(DataType::kFloat32, BHWC(1, 1, 1, 12), Layout::kHWC)};
    EXPECT_EQ(selector.GPUOperationFromNode(op_def, {&v0, &v1}, {&v2}, *node,
                                            &builder)
                  .code(),
              absl::StatusCode::kInvalidArgument);
  }

  // PackParts: inconsistent Axis::kBatch across src_tensors.
  {
    GraphFloat32 graph;
    Node* node = graph.NewNode();
    node->operation.type = kBlockFfwPackPartsType;
    node->operation.attributes = BlockFfwPackPartsAttributes{.num_parts = 2};
    OperationDef op_def;
    op_def.src_tensors = {
        make_desc(DataType::kFloat32, BHWC(1, 1, 1, 8), Layout::kHWC),
        make_desc(DataType::kFloat32, BHWC(1, 1, 1, 8), Layout::kBHWC)};
    op_def.dst_tensors = {
        make_desc(DataType::kFloat32, BHWC(1, 1, 1, 16), Layout::kHWC)};
    EXPECT_EQ(selector.GPUOperationFromNode(op_def, {&v0, &v1}, {&v2}, *node,
                                            &builder)
                  .code(),
              absl::StatusCode::kInvalidArgument);
  }

  // PackParts: mismatched op_def.src_tensors size vs src_ids.
  {
    GraphFloat32 graph;
    Node* node = graph.NewNode();
    node->operation.type = kBlockFfwPackPartsType;
    node->operation.attributes = BlockFfwPackPartsAttributes{.num_parts = 2};
    OperationDef op_def;
    op_def.src_tensors = {
        make_desc(DataType::kFloat32, BHWC(1, 1, 1, 8), Layout::kHWC)};
    op_def.dst_tensors = {
        make_desc(DataType::kFloat32, BHWC(1, 1, 1, 16), Layout::kHWC)};
    EXPECT_EQ(selector.GPUOperationFromNode(op_def, {&v0, &v1}, {&v2}, *node,
                                            &builder)
                  .code(),
              absl::StatusCode::kInvalidArgument);
  }

  // UnpackPart: mismatched dtype and mismatched dst shape.
  {
    GraphFloat32 graph;
    Node* node = graph.NewNode();
    node->operation.type = kBlockFfwUnpackPartType;
    node->operation.attributes =
        BlockFfwUnpackPartAttributes{.part = 0, .num_parts = 2};
    OperationDef dtype_def;
    dtype_def.src_tensors = {
        make_desc(DataType::kFloat32, BHWC(1, 2, 1, 16), Layout::kHWC)};
    dtype_def.dst_tensors = {
        make_desc(DataType::kFloat16, BHWC(1, 1, 1, 16), Layout::kHWC)};
    EXPECT_EQ(selector.GPUOperationFromNode(dtype_def, {&v0}, {&v1}, *node,
                                            &builder)
                  .code(),
              absl::StatusCode::kInvalidArgument);

    OperationDef bad_dst_h;
    bad_dst_h.src_tensors = {
        make_desc(DataType::kFloat32, BHWC(1, 2, 1, 16), Layout::kHWC)};
    bad_dst_h.dst_tensors = {
        make_desc(DataType::kFloat32, BHWC(1, 2, 1, 8), Layout::kHWC)};
    EXPECT_EQ(selector.GPUOperationFromNode(bad_dst_h, {&v0}, {&v1}, *node,
                                            &builder)
                  .code(),
              absl::StatusCode::kInvalidArgument);

    OperationDef bad_dst_c;
    bad_dst_c.src_tensors = {
        make_desc(DataType::kFloat32, BHWC(1, 2, 1, 16), Layout::kHWC)};
    bad_dst_c.dst_tensors = {
        make_desc(DataType::kFloat32, BHWC(1, 1, 1, 8), Layout::kHWC)};
    EXPECT_EQ(selector.GPUOperationFromNode(bad_dst_c, {&v0}, {&v1}, *node,
                                            &builder)
                  .code(),
              absl::StatusCode::kInvalidArgument);
  }

  // PackParts: non-positive dst height and mismatched src shape.
  {
    GraphFloat32 graph;
    Node* node = graph.NewNode();
    node->operation.type = kBlockFfwPackPartsType;
    node->operation.attributes = BlockFfwPackPartsAttributes{.num_parts = 2};
    OperationDef bad_dst_h;
    bad_dst_h.src_tensors = {
        make_desc(DataType::kFloat32, BHWC(1, 1, 1, 8), Layout::kHWC),
        make_desc(DataType::kFloat32, BHWC(1, 1, 1, 8), Layout::kHWC)};
    bad_dst_h.dst_tensors = {
        make_desc(DataType::kFloat32, BHWC(1, 0, 1, 16), Layout::kHWC)};
    EXPECT_EQ(selector.GPUOperationFromNode(bad_dst_h, {&v0, &v1}, {&v2}, *node,
                                            &builder)
                  .code(),
              absl::StatusCode::kInvalidArgument);

    OperationDef bad_src_c;
    bad_src_c.src_tensors = {
        make_desc(DataType::kFloat32, BHWC(1, 1, 1, 8), Layout::kHWC),
        make_desc(DataType::kFloat32, BHWC(1, 1, 1, 12), Layout::kHWC)};
    bad_src_c.dst_tensors = {
        make_desc(DataType::kFloat32, BHWC(1, 2, 1, 8), Layout::kHWC)};
    EXPECT_EQ(selector.GPUOperationFromNode(bad_src_c, {&v0, &v1}, {&v2}, *node,
                                            &builder)
                  .code(),
              absl::StatusCode::kInvalidArgument);
  }

  // Silu: mismatched src/dst dtypes, mismatched shapes, and empty op_def.
  {
    GraphFloat32 graph;
    Node* node = graph.NewNode();
    node->operation.type = kBlockFfwSiluType;
    OperationDef op_def;
    op_def.src_tensors = {
        make_desc(DataType::kFloat32, BHWC(1, 1, 1, 8), Layout::kHWC)};
    op_def.dst_tensors = {
        make_desc(DataType::kFloat16, BHWC(1, 1, 1, 8), Layout::kHWC)};
    EXPECT_EQ(selector.GPUOperationFromNode(op_def, {&v0}, {&v1}, *node,
                                            &builder)
                  .code(),
              absl::StatusCode::kInvalidArgument);

    OperationDef bad_shape;
    bad_shape.src_tensors = {
        make_desc(DataType::kFloat32, BHWC(1, 1, 1, 8), Layout::kHWC)};
    bad_shape.dst_tensors = {
        make_desc(DataType::kFloat32, BHWC(1, 1, 2, 8), Layout::kHWC)};
    EXPECT_EQ(selector.GPUOperationFromNode(bad_shape, {&v0}, {&v1}, *node,
                                            &builder)
                  .code(),
              absl::StatusCode::kInvalidArgument);

    OperationDef empty_def;
    EXPECT_EQ(selector.GPUOperationFromNode(empty_def, {&v0}, {&v1}, *node,
                                            &builder)
                  .code(),
              absl::StatusCode::kInvalidArgument);
  }
}

TEST(LiteRtOpSelectorTest, KroneckerRotationUsesKroneckerRotationKernel) {
  const GpuInfo gpu_info = GetTestGpuInfo();
  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF32;
  create_info.storage_type = TensorStorageType::kBuffer;

  GpuModelBuilderOptions options;
  options.storage = TensorStorageType::kBuffer;
  GpuModelBuilder builder(gpu_info, options);

  const BHWC shape(1, 1, 4, 16 * 4);
  TensorDescriptor desc(DataType::kFloat32, TensorStorageType::kBuffer,
                        Layout::kHWC);
  desc.SetBHWCShape(shape);
  auto src = builder.AddTensor(desc);
  auto other = builder.AddTensor(desc);
  auto dst = builder.AddTensor(desc);

  Value v_src{src.id, {DataType::kFloat32, shape}};
  Value v_other{other.id, {DataType::kFloat32, shape}};
  Value v_dst{dst.id, {DataType::kFloat32, shape}};

  OperationDef op_def;
  op_def.src_tensors = {src.tensor_desc};
  op_def.dst_tensors = {dst.tensor_desc};

  GraphFloat32 graph;
  Node* node = graph.NewNode();
  node->operation.type = std::string(kKroneckerRotationType);
  KroneckerRotationAttributes attr;
  attr.inner_size = 16;
  attr.outer_size = 4;
  attr.inner_weights.assign(16 * 16, 0.1f);
  attr.outer_weights.assign(4 * 4, 0.1f);
  node->operation.attributes = attr;

  LiteRtOpSelector selector(&create_info, &gpu_info);
  // The rotation takes exactly one input.
  EXPECT_THAT(selector.GPUOperationFromNode(op_def, {&v_src, &v_other},
                                            {&v_dst}, *node, &builder),
              StatusIs(absl::StatusCode::kInvalidArgument));
  ASSERT_OK(selector.GPUOperationFromNode(op_def, {&v_src}, {&v_dst}, *node,
                                          &builder));

  GpuModel gpu_model;
  ASSERT_OK(builder.GetGpuModel({src.id}, {dst.id}, &gpu_model));
  ASSERT_EQ(gpu_model.nodes.size(), 1);
  EXPECT_EQ(gpu_model.nodes[0].name, "kronecker_rotation_fused");
  EXPECT_EQ(gpu_model.nodes[0].outputs[0], dst.id);

  // Attributes of another operation are rejected.
  Node* bad_node = graph.NewNode();
  bad_node->operation.type = std::string(kKroneckerRotationType);
  bad_node->operation.attributes = SliceAttributes();
  EXPECT_THAT(selector.GPUOperationFromNode(op_def, {&v_src}, {&v_dst},
                                            *bad_node, &builder),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(LiteRtOpSelectorTest, DeduplicatesSharedInt4KvCacheUnpack) {
  GpuInfo gpu_info = GetTestGpuInfo();
  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF32;
  create_info.storage_type = TensorStorageType::kBuffer;
  GpuModelBuilderOptions options;
  options.storage = TensorStorageType::kBuffer;
  GpuModelBuilder builder(gpu_info, options);

  auto add_buf = [&](const BHWC& shape, DataType dtype) {
    TensorDescriptor desc(dtype, TensorStorageType::kBuffer, Layout::kHWC);
    desc.SetBHWCShape(shape);
    auto handle = builder.AddTensor(desc);
    return std::make_pair(handle, Value{handle.id, {dtype, shape}});
  };

  auto [q1, v_q1] = add_buf(BHWC(1, 4, 1, 64), DataType::kFloat16);
  auto [q2, v_q2] = add_buf(BHWC(1, 4, 1, 64), DataType::kFloat16);
  auto [q3, v_q3] = add_buf(BHWC(1, 4, 1, 64), DataType::kFloat16);
  auto [q4, v_q4] = add_buf(BHWC(1, 4, 1, 64), DataType::kFloat16);
  auto [k1, v_k1] = add_buf(BHWC(1, 1, 32, 32), DataType::kUint8);
  auto [v1, v_v1] = add_buf(BHWC(1, 1, 32, 32), DataType::kUint8);
  auto [k2, v_k2] = add_buf(BHWC(1, 1, 32, 32), DataType::kUint8);
  auto [v2, v_v2] = add_buf(BHWC(1, 1, 32, 32), DataType::kUint8);
  auto [param, v_param] = add_buf(BHWC(1, 1, 1, 4), DataType::kInt32);
  auto [out1, v_out1] = add_buf(BHWC(1, 4, 1, 64), DataType::kFloat16);
  auto [out2, v_out2] = add_buf(BHWC(1, 4, 1, 64), DataType::kFloat16);
  auto [out3, v_out3] = add_buf(BHWC(1, 4, 1, 64), DataType::kFloat16);
  auto [out4, v_out4] = add_buf(BHWC(1, 4, 1, 64), DataType::kFloat16);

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

  GraphFloat32 graph;
  Node* node = graph.NewNode();
  node->operation.type = kSdpaTransposedType;
  node->operation.attributes = attr;

  SdpaTransposedAttributes attr_diff_param_idx = attr;
  attr_diff_param_idx.runtime_check.src_end_ch_index = 3;
  Node* node_diff_param_idx = graph.NewNode();
  node_diff_param_idx->operation.type = kSdpaTransposedType;
  node_diff_param_idx->operation.attributes = attr_diff_param_idx;

  LiteRtOpSelector selector(&create_info, &gpu_info);
  auto select_sdpa = [&](const Node& sdpa_node, auto& q_h, Value& q_v,
                         auto& k_h, Value& k_v, auto& val_h, Value& val_v,
                         auto& out_h, Value& out_v) {
    OperationDef op_def;
    op_def.src_tensors = {q_h.tensor_desc, k_h.tensor_desc, val_h.tensor_desc,
                          param.tensor_desc};
    op_def.dst_tensors = {out_h.tensor_desc};
    return selector.GPUOperationFromNode(op_def, {&q_v, &k_v, &val_v, &v_param},
                                         {&out_v}, sdpa_node, &builder);
  };

  // First two layers share (k1, v1, param, param_index=2); third uses distinct
  // (k2, v2); fourth shares (k1, v1, param) with a different param_index.
  ASSERT_OK(select_sdpa(*node, q1, v_q1, k1, v_k1, v1, v_v1, out1, v_out1));
  ASSERT_OK(select_sdpa(*node, q2, v_q2, k1, v_k1, v1, v_v1, out2, v_out2));
  ASSERT_OK(select_sdpa(*node, q3, v_q3, k2, v_k2, v2, v_v2, out3, v_out3));
  ASSERT_OK(select_sdpa(*node_diff_param_idx, q4, v_q4, k1, v_k1, v1, v_v1,
                        out4, v_out4));

  GpuModel gpu_model;
  ASSERT_OK(builder.GetGpuModel(
      {q1.id, q2.id, q3.id, q4.id, k1.id, v1.id, k2.id, v2.id, param.id},
      {out1.id, out2.id, out3.id, out4.id}, &gpu_model));

  int unpack_count = 0;
  for (const auto& gpu_node : gpu_model.nodes) {
    if (gpu_node.name == "unpack_int4_kv_cache") {
      ++unpack_count;
    }
  }
  EXPECT_EQ(unpack_count, 3);
}

TEST(LiteRtOpSelectorTest,
     ReusesSelectorAcrossSequentialBuildersAtSameAddress) {
  GpuInfo gpu_info = GetTestGpuInfo();
  CreateGpuModelInfo create_info;
  create_info.precision = CalculationsPrecision::kF32;
  create_info.storage_type = TensorStorageType::kBuffer;
  GpuModelBuilderOptions options;
  options.storage = TensorStorageType::kBuffer;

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

  GraphFloat32 graph;
  Node* node = graph.NewNode();
  node->operation.type = kSdpaTransposedType;
  node->operation.attributes = attr;

  LiteRtOpSelector selector(&create_info, &gpu_info);
  std::optional<GpuModelBuilder> builder;
  const GpuModelBuilder* first_builder_addr = nullptr;

  auto run_build = [&](bool call_reset) {
    if (call_reset) {
      selector.Reset();
    }
    builder.emplace(gpu_info, options);
    if (first_builder_addr == nullptr) {
      first_builder_addr = &*builder;
    } else {
      ASSERT_EQ(&*builder, first_builder_addr);
    }

    auto add_buf = [&](const BHWC& shape, DataType dtype) {
      TensorDescriptor desc(dtype, TensorStorageType::kBuffer, Layout::kHWC);
      desc.SetBHWCShape(shape);
      auto handle = builder->AddTensor(desc);
      return std::make_pair(handle, Value{handle.id, {dtype, shape}});
    };
    auto [q1, v_q1] = add_buf(BHWC(1, 4, 1, 64), DataType::kFloat16);
    auto [q2, v_q2] = add_buf(BHWC(1, 4, 1, 64), DataType::kFloat16);
    auto [k1, v_k1] = add_buf(BHWC(1, 1, 32, 32), DataType::kUint8);
    auto [v1, v_v1] = add_buf(BHWC(1, 1, 32, 32), DataType::kUint8);
    auto [param, v_param] = add_buf(BHWC(1, 1, 1, 4), DataType::kInt32);
    auto [out1, v_out1] = add_buf(BHWC(1, 4, 1, 64), DataType::kFloat16);
    auto [out2, v_out2] = add_buf(BHWC(1, 4, 1, 64), DataType::kFloat16);

    auto select_sdpa = [&](auto& q_h, Value& q_v, auto& out_h, Value& out_v) {
      OperationDef op_def;
      op_def.src_tensors = {q_h.tensor_desc, k1.tensor_desc, v1.tensor_desc,
                            param.tensor_desc};
      op_def.dst_tensors = {out_h.tensor_desc};
      return selector.GPUOperationFromNode(
          op_def, {&q_v, &v_k1, &v_v1, &v_param}, {&out_v}, *node, &*builder);
    };
    ASSERT_OK(select_sdpa(q1, v_q1, out1, v_out1));
    ASSERT_OK(select_sdpa(q2, v_q2, out2, v_out2));

    GpuModel gpu_model;
    ASSERT_OK(builder->GetGpuModel({q1.id, q2.id, k1.id, v1.id, param.id},
                                   {out1.id, out2.id}, &gpu_model));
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
  // Second builder reuses the exact same address without calling `Reset()`.
  run_build(/*call_reset=*/false);
  // Third builder reuses the exact same address after calling `Reset()`.
  run_build(/*call_reset=*/true);
}

TEST(LiteRtOpSelectorTest, UnpackedInt4KvCacheRespectsBudgetAndGpuInfo) {
  GpuInfo mobile_gpu = GetTestGpuInfo();
  mobile_gpu.vendor = ::ml_drift::GpuVendor::kQualcomm;
  mobile_gpu.opencl_info.max_allocation_size = 512ull << 20;
  EXPECT_EQ(UnpackedInt4KvCacheBudgetBytes(mobile_gpu),
            kMaxMobileUnpackedInt4KvCacheBytes);

  mobile_gpu.opencl_info.max_allocation_size = 16ull << 20;
  EXPECT_EQ(UnpackedInt4KvCacheBudgetBytes(mobile_gpu), 16ull << 20);

  GpuInfo desktop_gpu = GetTestGpuInfo();
  desktop_gpu.vendor = ::ml_drift::GpuVendor::kNvidia;
  desktop_gpu.opencl_info.max_allocation_size = 1024ull << 20;
  EXPECT_EQ(UnpackedInt4KvCacheBudgetBytes(desktop_gpu),
            kMaxDesktopUnpackedInt4KvCacheBytes);

  GpuInfo gpu_info = GetTestGpuInfo();
  GpuModelBuilderOptions options;
  options.storage = TensorStorageType::kBuffer;
  GpuModelBuilder builder(gpu_info, options);

  auto add_buf = [&](const BHWC& shape, DataType dtype) {
    TensorDescriptor desc(dtype, TensorStorageType::kBuffer, Layout::kHWC);
    desc.SetBHWCShape(shape);
    return builder.AddTensor(desc);
  };
  auto q1 = add_buf(BHWC(1, 4, 1, 64), DataType::kFloat16);
  auto q2 = add_buf(BHWC(1, 4, 1, 64), DataType::kFloat16);
  auto q3 = add_buf(BHWC(1, 4, 1, 64), DataType::kFloat16);
  auto q4 = add_buf(BHWC(1, 4, 1, 64), DataType::kFloat16);
  auto k1 = add_buf(BHWC(1, 1, 32, 32), DataType::kUint8);
  auto v1 = add_buf(BHWC(1, 1, 32, 32), DataType::kUint8);
  auto k2 = add_buf(BHWC(1, 1, 32, 32), DataType::kUint8);
  auto v2 = add_buf(BHWC(1, 1, 32, 32), DataType::kUint8);
  auto param = add_buf(BHWC(1, 1, 1, 4), DataType::kInt32);
  auto out1 = add_buf(BHWC(1, 4, 1, 64), DataType::kFloat16);
  auto out2 = add_buf(BHWC(1, 4, 1, 64), DataType::kFloat16);
  auto out3 = add_buf(BHWC(1, 4, 1, 64), DataType::kFloat16);
  auto out4 = add_buf(BHWC(1, 4, 1, 64), DataType::kFloat16);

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

  // One unpacked INT8 K+V pair for [1, 1, 32, 64] + [1, 1, 64, 32] is 4096 B.
  // Allow only one pair to be cached; the second distinct cache falls back to
  // per-layer unpacking instead of exceeding the budget.
  UnpackedInt4KvCache cache;
  cache.max_bytes_override = 4096;

  ASSERT_OK(BuildSdpaTransposedGpuGraph(
      {q1.id, k1.id, v1.id, param.id}, out1.id, attr, &builder,
      kMaxDecomposedSdpaScoreBytes, kMaxDecomposedSdpaScoreChunkBytes, &cache));
  ASSERT_OK(BuildSdpaTransposedGpuGraph(
      {q2.id, k1.id, v1.id, param.id}, out2.id, attr, &builder,
      kMaxDecomposedSdpaScoreBytes, kMaxDecomposedSdpaScoreChunkBytes, &cache));
  ASSERT_OK(BuildSdpaTransposedGpuGraph(
      {q3.id, k2.id, v2.id, param.id}, out3.id, attr, &builder,
      kMaxDecomposedSdpaScoreBytes, kMaxDecomposedSdpaScoreChunkBytes, &cache));
  ASSERT_OK(BuildSdpaTransposedGpuGraph(
      {q4.id, k2.id, v2.id, param.id}, out4.id, attr, &builder,
      kMaxDecomposedSdpaScoreBytes, kMaxDecomposedSdpaScoreChunkBytes, &cache));

  GpuModel gpu_model;
  ASSERT_OK(builder.GetGpuModel(
      {q1.id, q2.id, q3.id, q4.id, k1.id, v1.id, k2.id, v2.id, param.id},
      {out1.id, out2.id, out3.id, out4.id}, &gpu_model));
  int unpack_count = 0;
  for (const auto& gpu_node : gpu_model.nodes) {
    if (gpu_node.name == "unpack_int4_kv_cache") {
      ++unpack_count;
    }
  }
  // 1 shared unpack for (k1, v1) + 2 uncached unpacks for (k2, v2).
  EXPECT_EQ(unpack_count, 3);
  EXPECT_EQ(cache.cached_bytes, 4096u);
}

}  // namespace
}  // namespace litert::ml_drift
