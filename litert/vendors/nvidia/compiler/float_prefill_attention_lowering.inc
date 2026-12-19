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

// Members of TensorRtGraphBuilder (compiler/tensorrt_graph_builder.cc), which
// includes this file inside the class:
//   - Shared zero-position constant builder for tiled depth-128 prefill
//     attention (rel_bias=null, sink=null, window=0).
//   - Lowering of odml.fused_sdpa_cache_update on float (FP16-stored) ring
//     caches at head depth 128: concat(ring, new) -> tiled depth-128 attention
//     -> ring write via CacheUpdatePlugin(ring=true, transposed=true,
//     forward_read=true) ordered strictly after attention + native
//     KVCacheUpdate.

private:
std::unordered_map<int32_t, nvinfer1::ITensor*> zero_prefill_positions_;
std::map<std::pair<nvinfer1::ITensor*, int32_t>, nvinfer1::ITensor*>
    float_ring_update_params_;
nvinfer1::ITensor* float_ring_zero_base_ = nullptr;

Expected<nvinfer1::ITensor*> AddZeroPrefillPositions(int32_t mask_rows) {
  if (mask_rows <= 0) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Prefill attention mask_rows must be positive");
  }
  if (const auto it = zero_prefill_positions_.find(mask_rows);
      it != zero_prefill_positions_.end()) {
    return it->second;
  }
  const std::vector<int32_t> zeros(static_cast<size_t>(mask_rows), 0);
  const nvinfer1::Dims dims{1, {mask_rows}};
  LITERT_ASSIGN_OR_RETURN(
      auto* pos, AddInt32Constant(zeros, dims, "prefill_attention_zero_pos"));
  zero_prefill_positions_[mask_rows] = pos;
  return pos;
}

// Builds CacheUpdatePlugin params [1, 1, 1, 7] INT32 from raw prefill
// param_tensor [start, end, ...]:
//   out[0] = start
//   out[3] = clamp(end - start, 0, tokens)
Expected<nvinfer1::ITensor*> BuildFloatRingUpdateParams(
    nvinfer1::ITensor* raw_params, int32_t tokens) {
  const std::pair<nvinfer1::ITensor*, int32_t> key{raw_params, tokens};
  if (const auto it = float_ring_update_params_.find(key);
      it != float_ring_update_params_.end()) {
    return it->second;
  }
  LITERT_ASSIGN_OR_RETURN(auto* flat,
                          ReshapeTensor(raw_params, nvinfer1::Dims{1, {7}}));
  LITERT_ASSIGN_OR_RETURN(auto* start, SliceTensor1d(flat, 0, 1));
  LITERT_ASSIGN_OR_RETURN(auto* end, SliceTensor1d(flat, 1, 1));
  auto* diff_layer = network_->addElementWise(
      *end, *start, nvinfer1::ElementWiseOperation::kSUB);
  if (diff_layer == nullptr || diff_layer->getOutput(0) == nullptr) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Failed to compute float ring update length");
  }
  const int32_t zero_val = 0;
  LITERT_ASSIGN_OR_RETURN(
      auto* zero_1, AddInt32Constant(absl::MakeConstSpan(&zero_val, 1),
                                     nvinfer1::Dims{1, {1}}, "ring_valid_min"));
  LITERT_ASSIGN_OR_RETURN(
      auto* max_1, AddInt32Constant(absl::MakeConstSpan(&tokens, 1),
                                    nvinfer1::Dims{1, {1}}, "ring_valid_max"));
  auto* nonneg_layer = network_->addElementWise(
      *diff_layer->getOutput(0), *zero_1, nvinfer1::ElementWiseOperation::kMAX);
  if (nonneg_layer == nullptr || nonneg_layer->getOutput(0) == nullptr) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Failed to clamp float ring update length lower bound");
  }
  auto* valid_layer = network_->addElementWise(
      *nonneg_layer->getOutput(0), *max_1,
      nvinfer1::ElementWiseOperation::kMIN);
  if (valid_layer == nullptr || valid_layer->getOutput(0) == nullptr) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Failed to clamp float ring update length upper bound");
  }
  const std::array<int32_t, 2> pad2 = {0, 0};
  const std::array<int32_t, 3> pad3 = {0, 0, 0};
  LITERT_ASSIGN_OR_RETURN(
      auto* zeros_2,
      AddInt32Constant(pad2, nvinfer1::Dims{1, {2}}, "ring_params_pad2"));
  LITERT_ASSIGN_OR_RETURN(
      auto* zeros_3,
      AddInt32Constant(pad3, nvinfer1::Dims{1, {3}}, "ring_params_pad3"));
  std::vector<nvinfer1::ITensor*> param_parts = {
      start, zeros_2, valid_layer->getOutput(0), zeros_3};
  LITERT_ASSIGN_OR_RETURN(
      auto* packed_1d,
      ConcatTensors(std::move(param_parts), /*axis=*/0,
                    "float ring update params"));
  LITERT_ASSIGN_OR_RETURN(
      auto* packed, ReshapeTensor(packed_1d, nvinfer1::Dims{4, {1, 1, 1, 7}}));
  float_ring_update_params_[key] = packed;
  return packed;
}

Expected<void> LowerFloatRingFusedSdpa(const Op& op,
                                       const FloatRingFusedSdpaMatch& form) {
  const auto k_info = in_place_caches_.find(op.Inputs()[1].Get());
  const auto v_info = in_place_caches_.find(op.Inputs()[2].Get());
  if (k_info == in_place_caches_.end() || k_info->second.op != op.Get() ||
      v_info == in_place_caches_.end() || v_info->second.op != op.Get() ||
      !v_info->second.transposed) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Float ring fused sdpa has no transposed in-place cache "
                 "contract");
  }
  const auto raw_k_it = raw_input_map_.find(op.Inputs()[1].Get());
  const auto raw_v_it = raw_input_map_.find(op.Inputs()[2].Get());
  if (raw_k_it == raw_input_map_.end() || raw_k_it->second == nullptr ||
      raw_v_it == raw_input_map_.end() || raw_v_it->second == nullptr) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Float ring fused sdpa caches are not network inputs");
  }
  nvinfer1::ITensor* raw_k = raw_k_it->second;
  nvinfer1::ITensor* raw_v = raw_v_it->second;
  if (raw_k->getType() != nvinfer1::DataType::kHALF ||
      raw_v->getType() != nvinfer1::DataType::kHALF) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Float ring fused sdpa requires FP16-stored KV caches");
  }

  LITERT_ASSIGN_OR_RETURN(auto* q_in, GetTensor(op.Inputs()[0]));
  if (q_in->getType() != nvinfer1::DataType::kHALF &&
      q_in->getType() != nvinfer1::DataType::kBF16) {
    LITERT_ASSIGN_OR_RETURN(q_in, AddCastTensor(q_in, ModeFloatType()));
  }
  LITERT_ASSIGN_OR_RETURN(auto* k_new, GetTensor(op.Inputs()[3]));
  LITERT_ASSIGN_OR_RETURN(k_new,
                          AddCastTensor(k_new, nvinfer1::DataType::kHALF));
  LITERT_ASSIGN_OR_RETURN(auto* v_new_transposed, GetTensor(op.Inputs()[4]));
  LITERT_ASSIGN_OR_RETURN(
      v_new_transposed,
      AddCastTensor(v_new_transposed, nvinfer1::DataType::kHALF));
  // v_new arrives as [1, H, D, T]; transpose to [1, H, T, D] for both the
  // concatenated attention values and CacheUpdatePlugin(transposed=true).
  auto* v_shuffle = network_->addShuffle(*v_new_transposed);
  if (v_shuffle == nullptr || v_shuffle->getOutput(0) == nullptr) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Failed to transpose float ring fused sdpa v_new");
  }
  nvinfer1::Permutation v_perm{};
  v_perm.order[0] = 0;
  v_perm.order[1] = 1;
  v_perm.order[2] = 3;
  v_perm.order[3] = 2;
  v_shuffle->setFirstTranspose(v_perm);
  nvinfer1::ITensor* v_new = v_shuffle->getOutput(0);

  // Step 1: Concatenate the existing ring and fresh rows on the slot axis.
  std::vector<nvinfer1::ITensor*> k_parts = {raw_k, k_new};
  LITERT_ASSIGN_OR_RETURN(
      auto* k_all, ConcatTensors(std::move(k_parts), /*axis=*/2,
                                 "float ring fused sdpa keys"));
  std::vector<nvinfer1::ITensor*> v_parts = {raw_v, v_new};
  LITERT_ASSIGN_OR_RETURN(
      auto* v_all, ConcatTensors(std::move(v_parts), /*axis=*/2,
                                 "float ring fused sdpa values"));

  // Step 2: Tiled depth-128 attention over K', V', mask, and zero positions.
  LITERT_ASSIGN_OR_RETURN(auto* mask, GetTensor(op.Inputs()[5]));
  LITERT_ASSIGN_OR_RETURN(auto* zero_pos, AddZeroPrefillPositions(form.tokens));
  TrtPtr<nvinfer1::IPluginV3> attn_plugin(CreateDecodeAttentionPlugin(
      kSdpaTransposedFill, /*new_keys=*/false, /*int8_cache=*/nullptr,
      /*window=*/0, /*row_tokens=*/0, /*has_rel_bias=*/false,
      /*has_sink=*/false, /*has_pos=*/true));
  if (!attn_plugin) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Failed to create CUDA prefill attention plugin");
  }
  std::array<nvinfer1::ITensor*, 5> attn_inputs = {q_in, k_all, v_all, mask,
                                                   zero_pos};
  auto* attn_layer = tensorrt_rtx_1_5_0_99::AddPluginV3(
      *network_, attn_inputs.data(), attn_inputs.size(), *attn_plugin);
  if (attn_layer == nullptr || attn_layer->getOutput(0) == nullptr) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Failed to add CUDA prefill attention plugin layer");
  }
  attn_layer->setName(KeepName(UniqueName("cuda_prefill_attention")));
  nvinfer1::ITensor* attn_out = attn_layer->getOutput(0);
  attn_out->setName(KeepName(UniqueName("cuda_prefill_attention")));
  owned_plugins_.push_back(std::move(attn_plugin));

  // Step 3: Ring write ordered strictly after attention via forward_read=true.
  LITERT_ASSIGN_OR_RETURN(auto* raw_params, GetTensor(op.Inputs()[6]));
  LITERT_ASSIGN_OR_RETURN(auto* ring_params,
                          BuildFloatRingUpdateParams(raw_params, form.tokens));
  TrtPtr<nvinfer1::IPluginV3> update_plugin(CreateCacheUpdatePlugin(
      /*ring_buffer=*/true, /*transposed_value_cache=*/true,
      /*forward_read=*/true, /*in_place=*/false));
  if (!update_plugin) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Failed to create CUDA cache update plugin for float ring");
  }
  std::array<nvinfer1::ITensor*, 6> update_inputs = {
      raw_k, raw_v, k_new, v_new, ring_params, attn_out};
  auto* update_layer = tensorrt_rtx_1_5_0_99::AddPluginV3(
      *network_, update_inputs.data(), update_inputs.size(), *update_plugin);
  if (update_layer == nullptr || update_layer->getOutput(0) == nullptr ||
      update_layer->getOutput(1) == nullptr ||
      update_layer->getOutput(2) == nullptr) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Failed to add CUDA cache update plugin layer for float ring");
  }
  update_layer->setName(
      KeepName(UniqueName("float_ring_fused_sdpa_cache_update")));
  owned_plugins_.push_back(std::move(update_plugin));

  // Forwarded attention output forces the cache patch preparation to run
  // strictly after attention and prevents TensorRT from bypassing it.
  LITERT_RETURN_IF_ERROR(
      SetOutputTensor(op.Outputs()[0], update_layer->getOutput(2)));

  if (float_ring_zero_base_ == nullptr) {
    const int32_t zero_val = 0;
    LITERT_ASSIGN_OR_RETURN(
        float_ring_zero_base_,
        AddInt32Constant(absl::MakeConstSpan(&zero_val, 1),
                         nvinfer1::Dims{1, {1}}, "float_ring_cache_base"));
  }
  const std::array<nvinfer1::ITensor*, 2> raw_caches = {raw_k, raw_v};
  for (int i = 0; i < 2; ++i) {
    auto* native = network_->addKVCacheUpdate(
        *raw_caches[i], *update_layer->getOutput(i), *float_ring_zero_base_,
        nvinfer1::KVCacheMode::kLINEAR);
    if (native == nullptr || native->getOutput(0) == nullptr) {
      return Error(kLiteRtStatusErrorCompilation,
                   "Failed to add native float ring KV cache update");
    }
    nvinfer1::ITensor* cache_out = native->getOutput(0);
    raw_output_map_[op.Outputs()[1 + i].Get()] = cache_out;
    LITERT_RETURN_IF_ERROR(SetOutputTensor(op.Outputs()[1 + i], cache_out));
  }
  return {};
}
