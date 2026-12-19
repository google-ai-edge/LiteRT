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
//   - Shared active-key-bounded position vector builder for linear full-context
//     depth-128 prefill attention (`window = seq`), derived from
//     `odml.sdpa_transposed`'s int32 [1, 1, 1, 7] params tensor.
//   - Lowering of odml.fused_sdpa_cache_update on float (FP16-stored) ring
//     caches at head depth 128: concat(ring, new) -> tiled depth-128 attention
//     -> ring write via CacheUpdatePlugin(ring=true, transposed=true,
//     forward_read=true) ordered strictly after attention + native
//     KVCacheUpdate.

private:
struct BoundedPrefillPosKey {
  nvinfer1::ITensor* params = nullptr;
  int32_t mask_rows = 0;
  int32_t seq = 0;
  bool operator<(const BoundedPrefillPosKey& other) const {
    if (params != other.params) {
      return std::less<const nvinfer1::ITensor*>{}(params, other.params);
    }
    if (mask_rows != other.mask_rows) return mask_rows < other.mask_rows;
    return seq < other.seq;
  }
};

std::unordered_map<int32_t, nvinfer1::ITensor*> zero_prefill_positions_;
std::map<BoundedPrefillPosKey, nvinfer1::ITensor*> bounded_prefill_positions_;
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

// Builds the shared [mask_rows] INT32 position vector for linear full-context
// depth-128 prefill attention (`window = seq`), mirroring
// `ComputeBoundedPrefillPositions` in `grouped_prefill_attention.h`:
//   active_valid  = (params[2] > 0) xor (seq < params[2])
//   active        = active_valid ? params[2] : seq
//   bound_pos     = active - 1
//   has_pad_bound = active_valid && params[0] > -1 && params[1] > params[0] &&
//                   params[1] == params[2]
//   valid_rows    = has_pad_bound ? (params[1] - params[0]) : mask_rows
//   pos[t]        = (t < valid_rows) ? bound_pos : -1
Expected<nvinfer1::ITensor*> BuildBoundedPrefillPositions(
    nvinfer1::ITensor* params, int32_t mask_rows, int32_t seq) {
  if (params == nullptr || params->getType() != nvinfer1::DataType::kINT32 ||
      mask_rows <= 0 || seq <= 0) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Invalid arguments for bounded prefill attention positions");
  }
  const BoundedPrefillPosKey key{params, mask_rows, seq};
  if (const auto it = bounded_prefill_positions_.find(key);
      it != bounded_prefill_positions_.end()) {
    return it->second;
  }
  const auto binary =
      [&](nvinfer1::ITensor* a, nvinfer1::ITensor* b,
          nvinfer1::ElementWiseOperation op) -> nvinfer1::ITensor* {
    if (a == nullptr || b == nullptr) return nullptr;
    auto* layer = network_->addElementWise(*a, *b, op);
    return layer == nullptr ? nullptr : layer->getOutput(0);
  };
  const auto select = [&](nvinfer1::ITensor* cond, nvinfer1::ITensor* a,
                          nvinfer1::ITensor* b) -> nvinfer1::ITensor* {
    if (cond == nullptr || a == nullptr || b == nullptr) return nullptr;
    auto* layer = network_->addSelect(*cond, *a, *b);
    return layer == nullptr ? nullptr : layer->getOutput(0);
  };

  const auto add_const = [&](const std::vector<int32_t>& values,
                             nvinfer1::Dims dims,
                             const char* name) -> nvinfer1::ITensor* {
    owned_weights_.emplace_back(values.size() * sizeof(int32_t));
    std::memcpy(owned_weights_.back().data(), values.data(),
                owned_weights_.back().size());
    nvinfer1::Weights weights{nvinfer1::DataType::kINT32,
                              owned_weights_.back().data(),
                              static_cast<int64_t>(values.size())};
    auto* layer = network_->addConstant(dims, weights);
    if (layer == nullptr || layer->getOutput(0) == nullptr) return nullptr;
    layer->getOutput(0)->setName(KeepName(UniqueName(name)));
    return layer->getOutput(0);
  };

  LITERT_ASSIGN_OR_RETURN(auto* flat,
                          ReshapeTensor(params, nvinfer1::Dims{1, {7}}));
  LITERT_ASSIGN_OR_RETURN(auto* p0, SliceTensor1d(flat, 0, 1));
  LITERT_ASSIGN_OR_RETURN(auto* p1, SliceTensor1d(flat, 1, 1));
  LITERT_ASSIGN_OR_RETURN(auto* p2, SliceTensor1d(flat, 2, 1));

  const nvinfer1::Dims one_dim{1, {1}};
  nvinfer1::ITensor* zero_1 = add_const({0}, one_dim, "prefill_bound_zero");
  nvinfer1::ITensor* one_1 = add_const({1}, one_dim, "prefill_bound_one");
  nvinfer1::ITensor* neg_one_1 =
      add_const({-1}, one_dim, "prefill_bound_neg_one");
  nvinfer1::ITensor* seq_1 = add_const({seq}, one_dim, "prefill_bound_seq");
  nvinfer1::ITensor* mask_rows_1 =
      add_const({mask_rows}, one_dim, "prefill_bound_mask_rows");

  std::vector<int32_t> iota(static_cast<size_t>(mask_rows));
  for (int32_t t = 0; t < mask_rows; ++t) {
    iota[static_cast<size_t>(t)] = t;
  }
  nvinfer1::ITensor* row_idx =
      add_const(iota, nvinfer1::Dims{1, {mask_rows}}, "prefill_bound_row_idx");

  using Op = nvinfer1::ElementWiseOperation;
  // (p2 > 0) xor (seq < p2): true iff 0 < p2 <= seq (since seq > 0).
  nvinfer1::ITensor* active_valid = binary(
      binary(p2, zero_1, Op::kGREATER), binary(seq_1, p2, Op::kLESS), Op::kXOR);
  nvinfer1::ITensor* active = select(active_valid, p2, seq_1);
  nvinfer1::ITensor* bound_pos = binary(active, one_1, Op::kSUB);

  // Padding guard: 0 <= p0 < p1 == p2 <= seq.
  nvinfer1::ITensor* p0_nonneg = binary(p0, neg_one_1, Op::kGREATER);
  nvinfer1::ITensor* p1_gt_p0 = binary(p1, p0, Op::kGREATER);
  nvinfer1::ITensor* p1_eq_p2 = binary(p1, p2, Op::kEQUAL);
  nvinfer1::ITensor* has_pad_bound =
      binary(binary(active_valid, p0_nonneg, Op::kAND),
             binary(p1_gt_p0, p1_eq_p2, Op::kAND), Op::kAND);
  nvinfer1::ITensor* valid_rows =
      select(has_pad_bound, binary(p1, p0, Op::kSUB), mask_rows_1);

  nvinfer1::ITensor* row_active = binary(row_idx, valid_rows, Op::kLESS);
  nvinfer1::ITensor* pos = select(row_active, bound_pos, neg_one_1);
  if (pos == nullptr) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Failed to build bounded prefill attention positions");
  }
  pos->setName(KeepName(UniqueName("prefill_attention_bounded_pos")));
  bounded_prefill_positions_[key] = pos;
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
