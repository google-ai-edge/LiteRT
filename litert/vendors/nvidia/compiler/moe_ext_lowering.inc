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
// includes this file inside the class: what the lowering of the "moe" custom
// op needs for the forms of moe_ext_op.h.

private:
struct MoeExtSummary {
  int ops = 0;
  int int4 = 0;
  int int2 = 0;
  int cint2 = 0;
  int int8 = 0;
  int hidden_rot_q2 = 0;
  int hidden_rot_q2q1 = 0;
  int routing_plain = 0;
  int routing_logits = 0;
  int routing_fused = 0;
  int block = 0;
  int input_rotation = 0;
};

MoeExtSummary moe_ext_summary_;
struct MoePostArenaHintReset {
  mutable bool active = false;
  ~MoePostArenaHintReset() {
    if (active) SetMoePostArenaHintForBuild(0);
  }
} moe_post_arena_hint_reset_;
std::unordered_map<LiteRtTensor, nvinfer1::ITensor*> moe_rot_constants_;
std::unordered_map<LiteRtOp, KroneckerRotationChain> moe_input_rot_anchors_;
std::unordered_map<LiteRtTensor, nvinfer1::ITensor*> moe_input_rot_constants_;

Expected<void> FindMoeInputRotations(const Subgraph& subgraph) {
  // Estimate post-arena static allocations (e.g., KV cache and static subgraph
  // inputs; tensors with dynamic dims skipped) so MoE plugins created while
  // lowering this partition serialize the hint for load-time V2 placement.
  // The engine holds an in-place or shared FP32 cache as FP16
  // (fp16_stored_caches_, filled by AddInputs before this runs), and the
  // device buffer is allocated at that size: such an input counts half, and
  // the hint is then the bytes on the device.
  // LITERT_NVIDIA_MOE_POST_ARENA_HINT_NARROW=0 emits the bytes as the model
  // declares them instead, as every engine did before.
  static const bool narrow_hint = [] {
    const char* value = std::getenv("LITERT_NVIDIA_MOE_POST_ARENA_HINT_NARROW");
    return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
  }();
  const auto saturating_add = [](uint64_t a, uint64_t b) {
    return a > std::numeric_limits<uint64_t>::max() - b
               ? std::numeric_limits<uint64_t>::max()
               : a + b;
  };
  uint64_t post_arena_hint_bytes = 0;
  uint64_t post_arena_device_bytes = 0;
  int fp16_stored = 0;
  for (const auto& input : subgraph.Inputs()) {
    auto is_static = IsStaticRankedTensor(input);
    if (!is_static.HasValue() || !*is_static) continue;
    auto bytes = StaticTensorByteSize(input);
    if (!bytes.HasValue()) continue;
    const uint64_t add = static_cast<uint64_t>(*bytes);
    post_arena_hint_bytes = saturating_add(post_arena_hint_bytes, add);
    const bool stored_as_half = fp16_stored_caches_.count(input.Get()) != 0;
    if (stored_as_half) ++fp16_stored;
    post_arena_device_bytes =
        saturating_add(post_arena_device_bytes, stored_as_half ? add / 2 : add);
  }
  if (narrow_hint) {
    SetMoePostArenaDeviceBytesForBuild(post_arena_device_bytes);
    if (post_arena_device_bytes > 0) {
      LITERT_LOG(LITERT_INFO,
                 "moe post-arena hint: %.1f MiB on the device (%.1f MiB as "
                 "declared, %d FP16-stored caches)",
                 post_arena_device_bytes / 1048576.0,
                 post_arena_hint_bytes / 1048576.0, fp16_stored);
    }
  } else {
    SetMoePostArenaHintForBuild(post_arena_hint_bytes);
  }
  moe_post_arena_hint_reset_.active = true;

  int chains = 0;
  int two_stage = 0;
  if (MoeExtEnvSwitches().input_rotation && Fp16ActivationsEnabled() &&
      ModeFloatType() == nvinfer1::DataType::kBF16) {
    std::unordered_set<LiteRtTensor> subgraph_outputs;
    for (const auto& output : subgraph.Outputs()) {
      subgraph_outputs.insert(output.Get());
    }
    for (const auto& op : subgraph.Ops()) {
      if (op.Code() != kLiteRtOpCodeTflReshape ||
          op_order_.count(op.Get()) == 0 ||
          unlowered_ops_.count(op.Get()) != 0 ||
          moe_input_rot_anchors_.count(op.Get()) != 0) {
        continue;
      }
      auto matched = MatchKroneckerRotationChain(op, &subgraph_outputs);
      if (!matched.has_value()) continue;
      bool conflict = false;
      for (LiteRtOp member : matched->ops) {
        if (op_order_.count(member) == 0 || unlowered_ops_.count(member) != 0 ||
            moe_input_rot_anchors_.count(member) != 0 ||
            fused_attention_ops_.count(member) != 0 ||
            gdn_anchor_ops_.count(member) != 0 ||
            fused_gdb_anchor_ops_.count(member) != 0 ||
            hc_mix_anchor_ops_.count(member) != 0 ||
            ple_tail_anchor_ops_.count(member) != 0 ||
            quant_regions_.count(member) != 0) {
          conflict = true;
          break;
        }
      }
      if (conflict) continue;
      for (size_t i = 0; i + 1 < matched->ops.size(); ++i) {
        unlowered_ops_.insert(matched->ops[i]);
      }
      const LiteRtOp anchor = matched->ops.back();
      if (matched->two_stage) ++two_stage;
      ++chains;
      moe_input_rot_anchors_.emplace(anchor, std::move(*matched));
    }
  }
  LITERT_LOG(LITERT_INFO,
             "NVIDIA TensorRT-RTX moe input rotation: chains=%d two_stage=%d",
             chains, two_stage);
  return {};
}

Expected<nvinfer1::ITensor*> AddMoeInputRotationConstant(const Tensor& tensor,
                                                         int32_t dim,
                                                         const char* prefix) {
  if (const auto it = moe_input_rot_constants_.find(tensor.Get());
      it != moe_input_rot_constants_.end()) {
    return it->second;
  }
  int32_t actual_dim = 0;
  std::vector<float> values;
  if (!ReadKroneckerFactorMatrix(tensor, &actual_dim, &values) ||
      actual_dim != dim) {
    return Error(kLiteRtStatusErrorUnsupported,
                 "Failed to read moe input rotation factor matrix");
  }
  nvinfer1::Dims dims{};
  dims.nbDims = 2;
  dims.d[0] = dim;
  dims.d[1] = dim;
  LITERT_ASSIGN_OR_RETURN(
      auto* constant, AddFloatConstant(values, dims,
                                       std::string(prefix) +
                                           std::to_string(tensor.TensorIndex()),
                                       nvinfer1::DataType::kFLOAT));
  moe_input_rot_constants_[tensor.Get()] = constant;
  return constant;
}

Expected<void> LowerMoeInputRotation(const Op& anchor_op,
                                     const KroneckerRotationChain& chain) {
  const Tensor in_tensor(anchor_op.ctx(), chain.input);
  const Tensor out_tensor(anchor_op.ctx(), chain.output);
  LITERT_ASSIGN_OR_RETURN(auto* x, GetTensor(in_tensor));
  LITERT_ASSIGN_OR_RETURN(x, AddCastTensor(x, nvinfer1::DataType::kBF16));
  const Tensor q2_tensor(anchor_op.ctx(), chain.q2);
  LITERT_ASSIGN_OR_RETURN(
      auto* q2,
      AddMoeInputRotationConstant(q2_tensor, chain.d, "moe_input_rot_q2_"));
  std::vector<nvinfer1::ITensor*> inputs = {x, q2};
  if (chain.two_stage) {
    const Tensor q1_tensor(anchor_op.ctx(), chain.q1);
    LITERT_ASSIGN_OR_RETURN(
        auto* q1,
        AddMoeInputRotationConstant(q1_tensor, chain.m, "moe_input_rot_q1_"));
    inputs.push_back(q1);
  }
  TrtPtr<nvinfer1::IPluginV3> plugin(
      CreateKroneckerRotationPlugin(chain.d, chain.two_stage));
  if (!plugin) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Failed to create the Kronecker rotation plugin");
  }
  auto* layer = tensorrt_rtx_1_5_0_99::AddPluginV3(
      *network_, inputs.data(), static_cast<int32_t>(inputs.size()), *plugin);
  if (layer == nullptr || layer->getOutput(0) == nullptr) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Failed to add the Kronecker rotation plugin layer");
  }
  const std::string name =
      "cuda_kronecker_rotation_" + std::to_string(q2_tensor.TensorIndex());
  layer->setName(KeepName(UniqueName(name)));
  layer->getOutput(0)->setName(KeepName(UniqueName(name)));
  owned_plugins_.push_back(std::move(plugin));
  ++moe_ext_summary_.input_rotation;
  return SetOutputTensor(out_tensor, layer->getOutput(0));
}

Expected<nvinfer1::ITensor*> AddMoeHiddenRotationConstant(const Tensor& tensor,
                                                          int32_t dim,
                                                          const char* prefix) {
  if (const auto it = moe_rot_constants_.find(tensor.Get());
      it != moe_rot_constants_.end()) {
    return it->second;
  }
  std::vector<float> values;
  if (!ReadMoeRotationMatrix(tensor, &values)) {
    return Error(kLiteRtStatusErrorUnsupported,
                 "Failed to read moe hidden rotation matrix");
  }
  nvinfer1::Dims dims{};
  dims.nbDims = 2;
  dims.d[0] = dim;
  dims.d[1] = dim;
  LITERT_ASSIGN_OR_RETURN(
      auto* constant, AddFloatConstant(values, dims,
                                       std::string(prefix) +
                                           std::to_string(tensor.TensorIndex()),
                                       nvinfer1::DataType::kFLOAT));
  moe_rot_constants_[tensor.Get()] = constant;
  return constant;
}

Expected<void> AddMoeHiddenRotationConstants(
    const Op& op, const MoeCustomOp& moe,
    std::vector<nvinfer1::ITensor*>* out) {
  if (!moe.HasHiddenRotation()) return {};
  LITERT_ASSIGN_OR_RETURN(
      auto* q2,
      AddMoeHiddenRotationConstant(op.Inputs()[moe.hidden_rot_q2_index],
                                   moe.hidden_rot_d, "moe_hidden_rot_q2_"));
  out->push_back(q2);
  if (moe.hidden_rot_q1_index >= 0) {
    LITERT_ASSIGN_OR_RETURN(
        auto* q1,
        AddMoeHiddenRotationConstant(op.Inputs()[moe.hidden_rot_q1_index],
                                     moe.hidden_rot_m, "moe_hidden_rot_q1_"));
    out->push_back(q1);
  }
  return {};
}

void RecordMoeExtLowered(const MoeCustomOp& moe, bool has_block,
                         bool has_routing, bool has_logits_routing) {
  ++moe_ext_summary_.ops;
  switch (moe.weight_encoding) {
    case kMoeWeightsInt4:
      ++moe_ext_summary_.int4;
      break;
    case kMoeWeightsInt2:
      ++moe_ext_summary_.int2;
      break;
    case kMoeWeightsCenteredInt2:
      ++moe_ext_summary_.cint2;
      break;
    case kMoeWeightsInt8:
      ++moe_ext_summary_.int8;
      break;
    default:
      break;
  }
  if (moe.HasHiddenRotation()) {
    if (moe.hidden_rot_q1_index >= 0) {
      ++moe_ext_summary_.hidden_rot_q2q1;
    } else {
      ++moe_ext_summary_.hidden_rot_q2;
    }
  }
  if (has_block) {
    ++moe_ext_summary_.block;
  } else if (has_routing) {
    ++moe_ext_summary_.routing_fused;
  } else if (has_logits_routing) {
    ++moe_ext_summary_.routing_logits;
  } else {
    ++moe_ext_summary_.routing_plain;
  }
}

// Logs, once per partition that lowered a "moe" op or input rotation chain,
// how many of each form it lowered.
void LogMoeExtSummary() const {
  SetMoePostArenaHintForBuild(0);
  moe_post_arena_hint_reset_.active = false;
  if (moe_ext_summary_.ops == 0 && moe_ext_summary_.input_rotation == 0) return;
  LITERT_LOG(LITERT_INFO,
             "NVIDIA TensorRT-RTX moe summary: ops=%d int4=%d int2=%d cint2=%d "
             "int8=%d hidden_rot_q2=%d hidden_rot_q2q1=%d routing_plain=%d "
             "routing_logits=%d routing_fused=%d block=%d input_rotation=%d",
             moe_ext_summary_.ops, moe_ext_summary_.int4, moe_ext_summary_.int2,
             moe_ext_summary_.cint2, moe_ext_summary_.int8,
             moe_ext_summary_.hidden_rot_q2, moe_ext_summary_.hidden_rot_q2q1,
             moe_ext_summary_.routing_plain, moe_ext_summary_.routing_logits,
             moe_ext_summary_.routing_fused, moe_ext_summary_.block,
             moe_ext_summary_.input_rotation);
}
