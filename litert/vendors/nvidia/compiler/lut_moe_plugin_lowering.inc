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

// Members of TensorRtGraphBuilder. All streamed layers share a dependency
// chain: a plan cannot evict a slot until the preceding stream has consumed
// its last partial. The plan itself orders the two plugins within a pair.
private:
nvinfer1::ITensor* lut_cache_token_ = nullptr;

struct LutPackedInput {
  nvinfer1::ITensor* tensor = nullptr;
  uint32_t segment = 0;
  int64_t offset = 0;
  int64_t granule = 0;
};

// Only resident weights come here. Use the same segment holders as the
// subbyte projections. In-memory models without a file mapping instead keep
// their packed bytes in an ordinary constant in the plan.
Expected<LutPackedInput> AddLutWeights(
    const std::vector<absl::Span<const uint8_t>>& members) {
  LutPackedInput input;
  if (weight_store_) {
    auto location = weight_store_->Add(members);
    if (location) {
      LITERT_ASSIGN_OR_RETURN(input.tensor, ProvisionalWeightHolder());
      input.segment = location->segment;
      input.offset = location->offset;
      input.granule = weight_store_->granule();
      return input;
    }
    if (location.Error().Status() != kLiteRtStatusErrorNotFound) {
      return location.Error();
    }
  }
  size_t bytes = 0;
  for (auto member : members) {
    if (member.size() > INT32_MAX - bytes) {
      return Error(kLiteRtStatusErrorUnsupported,
                   "Large LUT weights require a mapped weight store");
    }
    bytes += member.size();
  }
  const uint8_t* data = members.front().data();
  if (members.size() > 1) {
    owned_weights_.emplace_back();
    auto& packed = owned_weights_.back();
    packed.reserve(bytes);
    for (auto member : members) {
      packed.insert(packed.end(), member.begin(), member.end());
    }
    data = packed.data();
  }
  const auto count = static_cast<int64_t>(bytes);
  auto* layer = network_->addConstant(
      nvinfer1::Dims{1, {count}}, {nvinfer1::DataType::kINT8, data, count});
  if (!layer || !layer->getOutput(0)) {
    return Error(kLiteRtStatusErrorCompilation, "Failed to add LUT weights");
  }
  input.tensor = layer->getOutput(0);
  uses_cuda_subbyte_gemv_ = true;  // The INT8 constant is not a holder.
  return input;
}

Expected<nvinfer1::IPluginV3Layer*> AddLutLayer(
    nvinfer1::IPluginV3* plugin, std::vector<nvinfer1::ITensor*> inputs,
    const char* name, int outputs = 1) {
  if (!plugin) return Error(kLiteRtStatusErrorCompilation, name);
  owned_plugins_.emplace_back(plugin);
  auto* layer = tensorrt_rtx_1_5_0_99::AddPluginV3(
      *network_, inputs.data(), inputs.size(), *plugin);
  if (!layer || layer->getNbOutputs() != outputs) {
    return Error(kLiteRtStatusErrorCompilation, name);
  }
  layer->setName(KeepName(UniqueName(name)));
  for (int i = 0; i < outputs; ++i) {
    auto* tensor = layer->getOutput(i);
    if (!tensor) return Error(kLiteRtStatusErrorCompilation, name);
    tensor->setName(KeepName(UniqueName(std::string(name) + "_out")));
    plugin_backed_tensors_.insert(tensor);
  }
  return layer;
}

Expected<nvinfer1::ITensor*> AddStreamedLutMoe(
    const lut_ops::Parsed& parsed, nvinfer1::ITensor* x,
    nvinfer1::ITensor* ids, nvinfer1::ITensor* weights, int input_type,
    int output_type) {
  const auto& l = parsed.experts.layout;
  LutMoeCacheSpec spec;
  spec.external_buffer_id = parsed.external_buffer_id;
  spec.experts = l.num_experts;
  spec.top_k = parsed.experts.top_k;
  spec.model_dim = l.model_dim;
  spec.hidden_dim = l.hidden_dim;
  spec.code_format = l.code_format;
  spec.scale_format = l.scale_format;
  spec.block = l.block;
  spec.activation_fn = l.activation;
  spec.activation_type = input_type;
  spec.output_type = output_type;
  spec.activation_limit = l.activation_limit;
  if (!lut_cache_token_) {
    const int32_t zero = 0;
    LITERT_ASSIGN_OR_RETURN(lut_cache_token_,
                            AddInt32Constant(absl::MakeConstSpan(&zero, 1),
                                             nvinfer1::Dims{1, {1}},
                                             "lut_cache_token"));
  }
  LITERT_ASSIGN_OR_RETURN(
      auto* prefetch, AddLutLayer(CreateLutMoePrefetchPlugin(spec),
                                  {ids, lut_cache_token_}, "lut_moe_prefetch", 2));
  auto* plan = prefetch->getOutput(0);
  LITERT_ASSIGN_OR_RETURN(
      auto* stream, AddLutLayer(CreateLutMoeStreamPlugin(spec),
                                {x, ids, weights, plan}, "lut_moe_stream", 2));
  lut_cache_token_ = stream->getOutput(1);
  windowed_router_anchor_records_.push_back(
      {prefetch, plan, true, parsed.rows, {stream->getOutput(0)}, true});
  return stream->getOutput(0);
}

Expected<nvinfer1::ITensor*> AddResidentLutMoe(
    const lut_ops::Parsed& parsed, nvinfer1::ITensor* x,
    nvinfer1::ITensor* ids, nvinfer1::ITensor* weights, int input_type,
    int output_type, absl::Span<const uint8_t> bank) {
  const auto& l = parsed.experts.layout;
  const auto code = static_cast<lut::LutCodeFormat>(l.code_format);
  const auto scale = static_cast<lut::LutScaleFormat>(l.scale_format);
  const uint64_t count = l.up_scales_bytes();
  for (uint32_t e = 0; e < l.num_experts; ++e) {
    const auto* record = bank.data() + l.record_offset(e);
    for (uint32_t offset : {l.up_scales_offset, l.down_scales_offset}) {
      for (uint64_t i = 0; i < count; ++i) {
        if (!lut::LutScaleCodeIsValid(code, scale, record[offset + i])) {
          return Error(kLiteRtStatusErrorInvalidArgument,
                       "Invalid resident expert scale code");
        }
      }
    }
  }
  std::vector<float> scales(2 * l.num_experts, 1.0f);
  if (l.tensor_scales_offset) {
    std::memcpy(scales.data(), bank.data() + l.tensor_scales_offset,
                scales.size() * sizeof(float));
    for (float s : scales) {
      if (!std::isfinite(s)) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "Nonfinite resident expert tensor scale");
      }
    }
  }
  LITERT_ASSIGN_OR_RETURN(auto* tensor_scales,
                          AddFloatConstant(scales, nvinfer1::Dims{2, {2, l.num_experts}},
                                           "lut_moe_tensor_scales"));
  LITERT_ASSIGN_OR_RETURN(auto arena, AddLutWeights({bank.subspan(l.header_bytes)}));
  const LutMoeLayout layout{l.record_stride, l.up_codes_offset,
                            l.up_scales_offset, l.down_codes_offset,
                            l.down_scales_offset};
  auto* plugin = CreateLutMoePlugin(
      l.num_experts, parsed.experts.top_k, l.model_dim, l.hidden_dim,
      parsed.bits, l.block, l.activation, input_type, output_type, layout,
      lut::MakeLutTables(code, scale), arena.offset, arena.granule,
      l.activation_limit);
  LITERT_ASSIGN_OR_RETURN(auto* layer,
                          AddLutLayer(plugin, {x, ids, weights, arena.tensor,
                                               tensor_scales}, "lut_moe_resident"));
  if (arena.granule) holder_readers_.push_back({layer, arena.segment, false, 3});
  return layer->getOutput(0);
}

Expected<nvinfer1::ITensor*> AddLutLinear(const Op& op,
                                         const lut_ops::Parsed& parsed,
                                         nvinfer1::ITensor* x, int input_type,
                                         int output_type) {
  const auto& l = parsed.linear;
  const auto code = static_cast<lut::LutCodeFormat>(l.code_format);
  const auto scale = static_cast<lut::LutScaleFormat>(l.scale_format);
  const auto in = op.Inputs();
  std::vector<absl::Span<const uint8_t>> pieces{in[1].Weights().Bytes()};
  if (l.block) {
    pieces.push_back(in[2].Weights().Bytes());
    for (uint8_t s : pieces.back()) {
      if (!lut::LutScaleCodeIsValid(code, scale, s)) {
        return Error(kLiteRtStatusErrorInvalidArgument, "Invalid LUT scale code");
      }
    }
  }
  LITERT_ASSIGN_OR_RETURN(auto packed, AddLutWeights(pieces));
  auto* plugin = CreateLutLinearPlugin(
      parsed.channels, parsed.columns, parsed.bits, l.block, l.tensor_scale,
      lut::MakeLutTables(code, scale), l.activation, input_type, output_type,
      packed.offset, packed.granule, l.activation_limit, l.code_format,
      l.scale_format);
  LITERT_ASSIGN_OR_RETURN(auto* layer,
                          AddLutLayer(plugin, {x, packed.tensor}, "lut_linear"));
  if (packed.granule) holder_readers_.push_back({layer, packed.segment, false, 1});
  return layer->getOutput(0);
}

Expected<void> LowerLutOp(const Op& op) {
  lut_ops::Parsed parsed;
  if (const char* reason = lut_ops::Parse(op, &parsed)) {
    return Error(kLiteRtStatusErrorUnsupported,
                 std::string("Unsupported LUT op: ") + reason);
  }
  const auto in = op.Inputs();
  const Tensor out = op.Outputs()[0];
  int32_t type;
  LITERT_ASSIGN_OR_RETURN(auto* x, WindowedMoeFloatInput(in[0], &type));
  if (x->getType() == nvinfer1::DataType::kHALF) {
    LITERT_ASSIGN_OR_RETURN(x, AddCastTensor(x, nvinfer1::DataType::kFLOAT));
  }
  const int input_type = x->getType() == nvinfer1::DataType::kBF16 ? 1 : 0;
  const int output_type = out.ElementType() == ElementType::BFloat16 ? 1 : 0;
  nvinfer1::ITensor* y;
  if (parsed.moe) {
    LITERT_ASSIGN_OR_RETURN(auto* ids, GetTensor(in[1]));
    LITERT_ASSIGN_OR_RETURN(auto* weights, WindowedMoeWeightsInput(in[2]));
    if (parsed.streamed) {
      LITERT_ASSIGN_OR_RETURN(y, AddStreamedLutMoe(parsed, x, ids, weights,
                                                  input_type, output_type));
    } else {
      LITERT_ASSIGN_OR_RETURN(y, AddResidentLutMoe(parsed, x, ids, weights,
                                                  input_type, output_type,
                                                  in[3].Weights().Bytes()));
    }
  } else {
    LITERT_ASSIGN_OR_RETURN(y, AddLutLinear(op, parsed, x, input_type, output_type));
  }
  if (graph_outputs_.count(out.Get()) && output_type == 0) {
    raw_output_map_[out.Get()] = y;
  }
  return SetOutputTensor(out, y);
}
