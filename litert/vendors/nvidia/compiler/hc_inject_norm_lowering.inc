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
// includes this file inside the class: fused lowering of multi-stream residual
// injection and grouped RMS norm blocks to LiteRtNvidiaHcInjectNorm.

private:
std::vector<HcInjectNormMatch> hc_inject_norm_blocks_;
std::unordered_map<LiteRtOp, size_t> hc_inject_norm_anchor_ops_;

Expected<void> FindHcInjectNormBlocks(const Subgraph& subgraph) {
  if (!EnvEnabled("LITERT_NVIDIA_TENSORRT_FUSE_HC_INJECT_NORM",
                  /*default_value=*/true) ||
      !Fp16ActivationsEnabled() ||
      ModeFloatType() != nvinfer1::DataType::kBF16) {
    return {};
  }
  std::unordered_set<LiteRtOp> excluded = unlowered_ops_;
  for (const auto& [op, _] : fused_attention_ops_) excluded.insert(op);
  for (const auto& [op, _] : gdn_anchor_ops_) excluded.insert(op);
  for (const auto& [op, _] : fused_gdb_anchor_ops_) excluded.insert(op);
  for (const auto& [op, _] : hc_mix_anchor_ops_) excluded.insert(op);
  for (const auto& [op, _] : ple_tail_anchor_ops_) excluded.insert(op);
  for (const auto& [op, _] : quant_regions_) excluded.insert(op);
  for (const auto& [op, _] : moe_input_rot_anchors_) excluded.insert(op);

  std::unordered_set<LiteRtTensor> graph_outputs;
  for (const auto& out : subgraph.Outputs()) {
    graph_outputs.insert(out.Get());
  }

  auto matches =
      FindHcInjectNormMatches(subgraph, op_order_, excluded, graph_outputs);
  size_t sub_norm = 0;
  size_t moe_norm = 0;
  size_t norm_only = 0;
  size_t inject_only = 0;
  for (auto& m : matches) {
    if (m.has_norm && m.kind == HcInjectNormKind::kSub) {
      ++sub_norm;
    } else if (m.has_norm && m.kind == HcInjectNormKind::kMoe) {
      ++moe_norm;
    } else if (m.has_norm) {
      ++norm_only;
    } else {
      ++inject_only;
    }
    unlowered_ops_.insert(m.members.begin(), m.members.end());
    hc_inject_norm_anchor_ops_[m.anchor] = hc_inject_norm_blocks_.size();
    hc_inject_norm_blocks_.push_back(std::move(m));
  }
  if (!hc_inject_norm_blocks_.empty()) {
    LITERT_LOG(LITERT_INFO,
               "NVIDIA TensorRT-RTX fused %zu hyper-connection inject/norm "
               "blocks (sub+norm=%zu moe+norm=%zu norm=%zu inject=%zu)",
               hc_inject_norm_blocks_.size(), sub_norm, moe_norm, norm_only,
               inject_only);
  }
  return {};
}

Expected<nvinfer1::ITensor*> BuildHcInjectNormScale(
    const HcInjectNormMatch& m, const LiteRtCompilerContext* ctx,
    size_t index) {
  const size_t total =
      static_cast<size_t>(m.streams) * static_cast<size_t>(m.width);
  std::vector<float> expanded(total, 1.0f);
  std::string suffix = std::to_string(index);
  if (m.scale != nullptr) {
    const Tensor scale_t(ctx, m.scale);
    suffix += "_" + std::to_string(scale_t.TensorIndex());
    const auto bytes = scale_t.Weights().Bytes();
    const bool is_f32 = scale_t.ElementType() == litert::ElementType::Float32;
    const size_t elem_bytes = is_f32 ? sizeof(float) : sizeof(uint16_t);
    if (bytes.size() % elem_bytes != 0) {
      return Error(kLiteRtStatusErrorCompilation,
                   "Invalid hyper-connection inject/norm scale buffer size");
    }
    const size_t count = bytes.size() / elem_bytes;
    std::vector<float> raw(count);
    for (size_t i = 0; i < count; ++i) {
      if (is_f32) {
        std::memcpy(&raw[i], bytes.data() + i * sizeof(float), sizeof(float));
      } else {
        uint16_t h = 0;
        std::memcpy(&h, bytes.data() + i * sizeof(uint16_t), sizeof(uint16_t));
        raw[i] = hc_inject_norm_match_internal::HalfBitsToFloat(h);
      }
    }
    if (count == 1) {
      std::fill(expanded.begin(), expanded.end(), raw[0]);
    } else if (count == static_cast<size_t>(m.width)) {
      for (int32_t c = 0; c < m.streams; ++c) {
        std::copy(raw.begin(), raw.end(),
                  expanded.begin() +
                      static_cast<size_t>(c) * static_cast<size_t>(m.width));
      }
    } else if (count == total) {
      expanded = std::move(raw);
    } else {
      return Error(kLiteRtStatusErrorCompilation,
                   "Unexpected hyper-connection inject/norm scale count");
    }
  }
  nvinfer1::Dims dims{};
  dims.nbDims = 2;
  dims.d[0] = m.streams;
  dims.d[1] = m.width;
  return AddFloatConstant(expanded, dims, "cuda_hc_inject_norm_scale_" + suffix,
                          nvinfer1::DataType::kBF16);
}

Expected<void> LowerHcInjectNormBlock(const Op& anchor_op, size_t index) {
  if (lowering_exact_fp32_) return {};
  const HcInjectNormMatch& m = hc_inject_norm_blocks_[index];
  const LiteRtCompilerContext* ctx = anchor_op.ctx();
  const auto dims3 = [](int32_t d0, int32_t d1, int32_t d2) {
    nvinfer1::Dims d{};
    d.nbDims = 3;
    d.d[0] = d0;
    d.d[1] = d1;
    d.d[2] = d2;
    return d;
  };
  const auto dims2 = [](int32_t d0, int32_t d1) {
    nvinfer1::Dims d{};
    d.nbDims = 2;
    d.d[0] = d0;
    d.d[1] = d1;
    return d;
  };
  const auto dims1 = [](int32_t d0) {
    nvinfer1::Dims d{};
    d.nbDims = 1;
    d.d[0] = d0;
    return d;
  };

  LITERT_ASSIGN_OR_RETURN(auto* streams, GetTensor(Tensor(ctx, m.streams_in)));
  LITERT_ASSIGN_OR_RETURN(streams,
                          AddCastTensor(streams, nvinfer1::DataType::kBF16));
  LITERT_ASSIGN_OR_RETURN(
      streams, ReshapeTensor(streams, dims3(m.rows, m.streams, m.width)));

  HcInjectNormPluginParams params;
  params.streams = m.streams;
  params.width = m.width;
  params.inject = static_cast<int32_t>(m.kind);
  params.norm = m.has_norm ? 1 : 0;
  params.logits_stride = m.logits_stride;
  params.logits_offset = m.logits_offset;
  params.emit_streams_out = m.streams_out_views.empty() ? 0 : 1;
  params.eps = m.eps;

  std::vector<nvinfer1::ITensor*> inputs = {streams};
  if (m.kind != HcInjectNormKind::kNone) {
    LITERT_ASSIGN_OR_RETURN(auto* sub, GetTensor(Tensor(ctx, m.sub)));
    LITERT_ASSIGN_OR_RETURN(sub, AddCastTensor(sub, nvinfer1::DataType::kBF16));
    LITERT_ASSIGN_OR_RETURN(sub, ReshapeTensor(sub, dims2(m.rows, m.width)));
    inputs.push_back(sub);

    LITERT_ASSIGN_OR_RETURN(auto* logits,
                            GetTensor(Tensor(ctx, m.inject_logits)));
    LITERT_ASSIGN_OR_RETURN(logits,
                            AddCastTensor(logits, nvinfer1::DataType::kBF16));
    LITERT_ASSIGN_OR_RETURN(
        logits, ReshapeTensor(logits, dims2(m.rows, m.logits_stride)));
    inputs.push_back(logits);

    if (m.kind == HcInjectNormKind::kMoe) {
      LITERT_ASSIGN_OR_RETURN(auto* shared, GetTensor(Tensor(ctx, m.shared)));
      LITERT_ASSIGN_OR_RETURN(shared,
                              AddCastTensor(shared, nvinfer1::DataType::kBF16));
      LITERT_ASSIGN_OR_RETURN(shared,
                              ReshapeTensor(shared, dims2(m.rows, m.width)));
      inputs.push_back(shared);

      LITERT_ASSIGN_OR_RETURN(auto* gate, GetTensor(Tensor(ctx, m.gate_logit)));
      if (gate->getType() == nvinfer1::DataType::kFLOAT) {
        params.gate_logit_fp32 = 1;
      } else {
        LITERT_ASSIGN_OR_RETURN(gate,
                                AddCastTensor(gate, nvinfer1::DataType::kBF16));
        params.gate_logit_fp32 = 0;
      }
      LITERT_ASSIGN_OR_RETURN(gate, ReshapeTensor(gate, dims1(m.rows)));
      inputs.push_back(gate);
    }
  }
  if (m.has_norm) {
    LITERT_ASSIGN_OR_RETURN(auto* scale, BuildHcInjectNormScale(m, ctx, index));
    inputs.push_back(scale);
  }

  TrtPtr<nvinfer1::IPluginV3> plugin(CreateHcInjectNormPlugin(params));
  if (!plugin) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Failed to create the hyper-connection inject/norm plugin");
  }
  auto* layer = tensorrt_rtx_1_5_0_99::AddPluginV3(
      *network_, inputs.data(), static_cast<int32_t>(inputs.size()), *plugin);
  const int32_t num_outputs =
      (params.emit_streams_out != 0 ? 1 : 0) + (params.norm != 0 ? 1 : 0);
  if (layer == nullptr || layer->getNbOutputs() != num_outputs) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Failed to add the hyper-connection inject/norm plugin layer");
  }
  const std::string name = "cuda_hc_inject_norm_" + std::to_string(index);
  layer->setName(KeepName(UniqueName(name)));
  for (int32_t o = 0; o < num_outputs; ++o) {
    if (layer->getOutput(o) == nullptr) {
      return Error(kLiteRtStatusErrorCompilation,
                   "The hyper-connection inject/norm plugin lacks an output");
    }
    layer->getOutput(o)->setName(
        KeepName(UniqueName(name + "_" + std::to_string(o))));
    plugin_backed_tensors_.insert(layer->getOutput(o));
  }
  owned_plugins_.push_back(std::move(plugin));

  int32_t out_idx = 0;
  if (params.emit_streams_out != 0) {
    nvinfer1::ITensor* streams_out = layer->getOutput(out_idx++);
    for (LiteRtTensor view_handle : m.streams_out_views) {
      const Tensor view(ctx, view_handle);
      LITERT_ASSIGN_OR_RETURN(auto type, view.RankedTensorType());
      LITERT_ASSIGN_OR_RETURN(auto dims, ConvertDims(type));
      LITERT_ASSIGN_OR_RETURN(auto* reshaped, ReshapeTensor(streams_out, dims));
      LITERT_RETURN_IF_ERROR(SetOutputTensor(view, reshaped));
    }
  }
  if (params.norm != 0) {
    nvinfer1::ITensor* normed_out = layer->getOutput(out_idx++);
    const Tensor out_t(ctx, m.normed_out);
    LITERT_ASSIGN_OR_RETURN(auto type, out_t.RankedTensorType());
    LITERT_ASSIGN_OR_RETURN(auto dims, ConvertDims(type));
    LITERT_ASSIGN_OR_RETURN(auto* reshaped, ReshapeTensor(normed_out, dims));
    LITERT_RETURN_IF_ERROR(SetOutputTensor(out_t, reshaped));
  }
  return {};
}
