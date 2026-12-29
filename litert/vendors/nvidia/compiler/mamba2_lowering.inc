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

// Members of TensorRtGraphBuilder. Run the finder after op_order_ is built;
// dispatch an anchor before skipping members in unlowered_ops_.
private:
std::vector<Mamba2BlockMatch> mamba2_blocks_;
std::unordered_map<LiteRtOp, size_t> mamba2_anchor_ops_;

Expected<void> FindMamba2Blocks(const compiler::Subgraph& graph) {
  if (!EnvEnabled("LITERT_NVIDIA_TENSORRT_FUSE_MAMBA2", true) ||
      (Fp16ActivationsEnabled() && ModeFloatType() != nvinfer1::DataType::kBF16)) {
    return {};
  }
  auto matches = FindMamba2Matches(graph, op_order_, [&](LiteRtOp op) {
    return IsOpClaimedByPriorPass(op);
  });
  for (auto& m : matches) {
    mamba2_anchor_ops_[m.anchor] = mamba2_blocks_.size();
    unlowered_ops_.insert(m.members.begin(), m.members.end());
    mamba2_blocks_.push_back(std::move(m));
  }
  return {};
}

Expected<void> LowerMamba2Block(const compiler::Op& op, size_t index) {
  if (index >= mamba2_blocks_.size() || mamba2_blocks_[index].anchor != op.Get()) {
    return Unexpected(kLiteRtStatusErrorCompilation, "Invalid Mamba-2 block anchor");
  }
  const auto& m = mamba2_blocks_[index];
  const int type = Fp16ActivationsEnabled() ? 1 : 0;
  const auto plan = PlanMamba2Lowering(m, type);
  if (!plan) {
    return Unexpected(kLiteRtStatusErrorCompilation, "Invalid Mamba-2 block shape");
  }
  const auto tensor = [&](LiteRtTensor handle) {
    return compiler::Tensor(op.ctx(), handle);
  };
  const auto& f = plan->fields;
  const auto fp32 = nvinfer1::DataType::kFLOAT;
  const std::string name = "cuda_mamba2_block_" + std::to_string(index);
  std::array<nvinfer1::ITensor*, 6> inputs{};
  LITERT_ASSIGN_OR_RETURN(auto* projection, GetTensor(tensor(plan->inputs[0])));
  LITERT_ASSIGN_OR_RETURN(
      inputs[0], AddCastTensor(projection,
                               type == 0 ? fp32 : nvinfer1::DataType::kBF16));
  // Use the raw bindings even in BF16 mode. Narrowing the recurrence would
  // accumulate error, and introducing casts would lose safe in-place updates.
  LITERT_ASSIGN_OR_RETURN(inputs[1], GetFp32StateInput(tensor(plan->inputs[1])));
  LITERT_ASSIGN_OR_RETURN(inputs[2], GetFp32StateInput(tensor(plan->inputs[2])));
  const nvinfer1::Dims filter{2, {f.conv_kernel, f.Channels()}};
  const nvinfer1::Dims params{1, {static_cast<int64_t>(m.params.size())}};
  LITERT_ASSIGN_OR_RETURN(
      inputs[3], AddFloatConstant(m.conv_weight, filter, name + "_filter", fp32));
  LITERT_ASSIGN_OR_RETURN(
      inputs[4], AddFloatConstant(m.params, params, name + "_params", fp32));
  if (plan->inputs[5]) {
    LITERT_ASSIGN_OR_RETURN(auto* valid, GetTensor(tensor(plan->inputs[5])));
    LITERT_ASSIGN_OR_RETURN(valid, AddCastTensor(valid, fp32));
    LITERT_ASSIGN_OR_RETURN(
        inputs[5], ReshapeTensor(valid, nvinfer1::Dims{1, {m.shape.rows}}));
  }
  std::unique_ptr<nvinfer1::IPluginV3> plugin(
      CreateMamba2Plugin(m.shape, f.activation_type, f.output_type));
  if (!plugin) {
    return Unexpected(kLiteRtStatusErrorCompilation, "Failed to create Mamba-2 plugin");
  }
  auto* layer = tensorrt_rtx_1_5_0_99::AddPluginV3(
      *network_, inputs.data(), f.NumInputs(), *plugin);
  if (!layer || !layer->getOutput(0) || !layer->getOutput(1) ||
      !layer->getOutput(2)) {
    return Unexpected(kLiteRtStatusErrorCompilation, "Failed to add Mamba-2 plugin");
  }
  owned_plugins_.push_back(std::move(plugin));
  layer->setName(KeepName(name));
  for (int i = 0; i < 3; ++i) {
    auto* out = layer->getOutput(i);
    out->setName(KeepName(UniqueName(name + "_" + std::to_string(i))));
    plugin_backed_tensors_.insert(out);
    const compiler::Tensor result = tensor(plan->outputs[i]);
    if (i != 0) {
      raw_output_map_[result.Get()] = out;
      NoteInPlaceState(tensor(plan->inputs[i]), inputs[i], result, out,
                       i == 1 ? m.conv_reader : m.ssm_reader);
    }
    LITERT_RETURN_IF_ERROR(SetOutputTensor(result, out));
  }
  return {};
}
