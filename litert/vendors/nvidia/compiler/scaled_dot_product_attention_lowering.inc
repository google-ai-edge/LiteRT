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
// includes this file inside the class: lowers unmasked 3-input float
// `odml.scaled_dot_product_attention` composites through the tiled general
// attention CUDA plugin (general_attention_plugin.h) with an all-true BOOL
// mask [1, 1, 1, S], avoiding [B, N_q, T, S] score materialization.

private:
std::unordered_map<int32_t, nvinfer1::ITensor*> sdpa_true_masks_;

Expected<nvinfer1::ITensor*> AddTrueBoolMask(int32_t kv_tokens) {
  if (kv_tokens <= 0) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "SDPA mask length must be positive");
  }
  if (const auto it = sdpa_true_masks_.find(kv_tokens);
      it != sdpa_true_masks_.end()) {
    return it->second;
  }
  owned_weights_.emplace_back(static_cast<size_t>(kv_tokens), uint8_t{1});
  nvinfer1::Dims dims{};
  dims.nbDims = 4;
  dims.d[0] = 1;
  dims.d[1] = 1;
  dims.d[2] = 1;
  dims.d[3] = kv_tokens;
  nvinfer1::Weights weights{nvinfer1::DataType::kBOOL,
                            owned_weights_.back().data(),
                            static_cast<int64_t>(kv_tokens)};
  auto* layer = network_->addConstant(dims, weights);
  if (layer == nullptr || layer->getOutput(0) == nullptr) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Failed to add TensorRT SDPA all-true boolean mask");
  }
  layer->getOutput(0)->setName(
      KeepName(UniqueName("sdpa_true_mask_" + std::to_string(kv_tokens))));
  sdpa_true_masks_[kv_tokens] = layer->getOutput(0);
  return layer->getOutput(0);
}

Expected<nvinfer1::ITensor*> Permute4d(nvinfer1::ITensor* input, int32_t p0,
                                       int32_t p1, int32_t p2, int32_t p3,
                                       const char* label) {
  auto* layer = network_->addShuffle(*input);
  if (layer == nullptr || layer->getOutput(0) == nullptr) {
    return Error(kLiteRtStatusErrorCompilation,
                 std::string("Failed to add TensorRT transpose for ") + label);
  }
  nvinfer1::Permutation perm{};
  perm.order[0] = p0;
  perm.order[1] = p1;
  perm.order[2] = p2;
  perm.order[3] = p3;
  layer->setFirstTranspose(perm);
  return layer->getOutput(0);
}

Expected<nvinfer1::ITensor*> ReshapeIfNeeded4d(nvinfer1::ITensor* input,
                                               int64_t d0, int64_t d1,
                                               int64_t d2, int64_t d3) {
  const auto cur = input->getDimensions();
  if (cur.nbDims == 4 && cur.d[0] == d0 && cur.d[1] == d1 && cur.d[2] == d2 &&
      cur.d[3] == d3) {
    return input;
  }
  nvinfer1::Dims target{};
  target.nbDims = 4;
  target.d[0] = d0;
  target.d[1] = d1;
  target.d[2] = d2;
  target.d[3] = d3;
  return ReshapeTensor(input, target);
}

Expected<void> LowerCompositeScaledDotProductAttention(
    const Op& op, const ScaledDotProductAttentionMatch& match) {
  const nvinfer1::DataType compute_type =
      Fp16ActivationsEnabled()
          ? (lowering_fp32_chain_ ? nvinfer1::DataType::kFLOAT
                                  : ModeFloatType())
          : nvinfer1::DataType::kFLOAT;
  const int32_t general_type =
      compute_type == nvinfer1::DataType::kHALF
          ? kLiteRtNvidiaGeneralFloat16
      : compute_type == nvinfer1::DataType::kBF16
          ? kLiteRtNvidiaGeneralBFloat16
          : kLiteRtNvidiaGeneralFloat32;

  LITERT_ASSIGN_OR_RETURN(auto* q, GetTensor(op.Inputs()[0]));
  LITERT_ASSIGN_OR_RETURN(auto* k, GetTensor(op.Inputs()[1]));
  LITERT_ASSIGN_OR_RETURN(auto* v, GetTensor(op.Inputs()[2]));
  LITERT_ASSIGN_OR_RETURN(q, AddCastTensor(q, compute_type));
  LITERT_ASSIGN_OR_RETURN(k, AddCastTensor(k, compute_type));
  LITERT_ASSIGN_OR_RETURN(v, AddCastTensor(v, compute_type));

  // Q [B, T, N_q, D] -> [B, N_q, T, D] -> [1, B * N_kv, group * T, D].
  LITERT_ASSIGN_OR_RETURN(q, Permute4d(q, 0, 2, 1, 3, "sdpa Q"));
  LITERT_ASSIGN_OR_RETURN(
      q, ReshapeIfNeeded4d(q, 1, match.merged_kv_heads, match.merged_q_rows,
                           match.depth));

  // K [B, S, N_kv, D] -> [B, N_kv, S, D] -> [1, B * N_kv, S, D].
  LITERT_ASSIGN_OR_RETURN(k, Permute4d(k, 0, 2, 1, 3, "sdpa K"));
  LITERT_ASSIGN_OR_RETURN(
      k, ReshapeIfNeeded4d(k, 1, match.merged_kv_heads, match.kv_tokens,
                           match.depth));

  // V [B, S, N_kv, D] -> [B, N_kv, D, S] (columns) -> [1, B * N_kv, D, S].
  LITERT_ASSIGN_OR_RETURN(v, Permute4d(v, 0, 2, 3, 1, "sdpa V"));
  LITERT_ASSIGN_OR_RETURN(
      v, ReshapeIfNeeded4d(v, 1, match.merged_kv_heads, match.depth,
                           match.kv_tokens));

  LITERT_ASSIGN_OR_RETURN(
      auto* mask, AddTrueBoolMask(static_cast<int32_t>(match.kv_tokens)));

  GeneralAttentionOptions options;
  options.mode = GeneralAttentionMode::kAttention;
  options.cache_type = general_type;
  options.k_scale = 1.0f;
  options.v_scale = 1.0f;
  options.scale = match.scale;
  options.softcap = 0.0f;

  std::vector<nvinfer1::ITensor*> plugin_inputs;
  plugin_inputs.reserve(4);
  plugin_inputs.push_back(q);
  plugin_inputs.push_back(k);
  plugin_inputs.push_back(v);
  plugin_inputs.push_back(mask);

  LITERT_ASSIGN_OR_RETURN(
      auto* layer, AddGeneralAttentionLayer(
                       options, std::move(plugin_inputs),
                       "cuda_scaled_dot_product_attention"));
  nvinfer1::ITensor* out = layer->getOutput(0);
  if (out == nullptr) {
    return Error(kLiteRtStatusErrorCompilation,
                 "General attention plugin returned null output for SDPA");
  }
  // [1, B * N_kv, group * T, D] -> [B, N_q, T, D] -> [B, T, N_q, D].
  LITERT_ASSIGN_OR_RETURN(
      out, ReshapeIfNeeded4d(out, match.batch, match.q_heads, match.q_tokens,
                             match.depth));
  LITERT_ASSIGN_OR_RETURN(out, Permute4d(out, 0, 2, 1, 3, "sdpa output"));
  if (!Fp16ActivationsEnabled()) {
    LITERT_ASSIGN_OR_RETURN(auto output_type,
                            op.Outputs()[0].RankedTensorType());
    LITERT_ASSIGN_OR_RETURN(auto trt_output_type,
                            ConvertDataType(output_type.ElementType()));
    if (trt_output_type != compute_type) {
      LITERT_ASSIGN_OR_RETURN(out, AddCastTensor(out, trt_output_type));
    }
  }
  return SetOutputTensor(op.Outputs()[0], out);
}
