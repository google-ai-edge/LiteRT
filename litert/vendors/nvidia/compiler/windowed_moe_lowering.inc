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
// includes this file inside the class: lowers `odml.windowed_router_select` and
// `odml.windowed_moe` (both custom and composite forms) to
// LiteRtNvidiaWindowedRouterSelect and LiteRtNvidiaWindowedMoe IPluginV3
// layers, pairing each router op with its same-partition MoE consumer and
// marking single-reader window state tensors for in-place updates. Once the
// network is whole, AddWindowedRouterAsapAnchors makes the trunk between a
// paired router and its MoE layer depend on the router, so that the router,
// which posts the prefetch of the MoE layer's experts, runs ahead of it. The
// prefetch of a streamed LUT-MoE layer is put ahead of the layers that run
// beside it and its experts as well.

private:
std::unordered_map<LiteRtTensor, nvinfer1::ITensor*> windowed_moe_fp32_weights_;

// The lowered odml.windowed_router_select ops in lowering order, and each
// one's place among them by its op: the router's layer and its window_trace
// output, whether the partition pairs it with an MoE op, its rows, and the
// outputs of the layers of the odml.windowed_moe ops that read its
// window_trace.
struct WindowedRouterAnchorRecord {
  nvinfer1::ILayer* router = nullptr;
  nvinfer1::ITensor* trace = nullptr;
  bool paired = false;
  int32_t rows = 0;
  std::vector<nvinfer1::ITensor*> moe_outputs;
  // A prefetch has no window state. Its trace is the [2, E] cache plan.
  bool lut_prefetch = false;
};
std::vector<WindowedRouterAnchorRecord> windowed_router_anchor_records_;
std::unordered_map<LiteRtOp, size_t> windowed_router_anchor_index_;

static int32_t WindowedMoeTrtFloatCode(nvinfer1::DataType dtype) {
  switch (dtype) {
    case nvinfer1::DataType::kFLOAT:
      return 0;
    case nvinfer1::DataType::kHALF:
      return 1;
    case nvinfer1::DataType::kBF16:
      return 2;
    default:
      return -1;
  }
}

Expected<nvinfer1::ITensor*> WindowedMoeFloatInput(const Tensor& tensor,
                                                   int32_t* type_code_out) {
  // Prefer an exact FP32 subgraph input when present to avoid a lossy
  // FP32 -> BF16/FP16 round-trip on direct router logits or activations.
  if (tensor.ElementType() == litert::ElementType::Float32) {
    if (auto raw = raw_input_map_.find(tensor.Get());
        raw != raw_input_map_.end() && raw->second != nullptr &&
        raw->second->getType() == nvinfer1::DataType::kFLOAT) {
      *type_code_out = 0;
      return raw->second;
    }
  }
  LITERT_ASSIGN_OR_RETURN(nvinfer1::ITensor* trt, GetTensor(tensor));
  int32_t code = WindowedMoeTrtFloatCode(trt->getType());
  if (code < 0) {
    LITERT_ASSIGN_OR_RETURN(trt, AddCastTensor(trt, nvinfer1::DataType::kFLOAT));
    code = 0;
  }
  *type_code_out = code;
  return trt;
}

Expected<nvinfer1::ITensor*> WindowedMoeWeightsInput(const Tensor& tensor) {
  if (auto it = windowed_moe_fp32_weights_.find(tensor.Get());
      it != windowed_moe_fp32_weights_.end() && it->second != nullptr) {
    return it->second;
  }
  if (auto raw = raw_input_map_.find(tensor.Get());
      raw != raw_input_map_.end() && raw->second != nullptr &&
      raw->second->getType() == nvinfer1::DataType::kFLOAT) {
    return raw->second;
  }
  LITERT_ASSIGN_OR_RETURN(nvinfer1::ITensor* trt, GetTensor(tensor));
  if (trt->getType() != nvinfer1::DataType::kFLOAT) {
    LITERT_ASSIGN_OR_RETURN(trt, AddCastTensor(trt, nvinfer1::DataType::kFLOAT));
  }
  return trt;
}

// Finds the unique external_buffer_id of the same-partition `odml.windowed_moe`
// op that consumes `router_op`'s `window_trace` (output 1) as its input 1.
bool FindPairedMoeForWindowedRouter(const Op& router_op,
                                    uint32_t* external_buffer_id_out) const {
  const auto outputs = router_op.Outputs();
  if (outputs.size() != 3) return false;
  const Tensor& trace = outputs[1];
  bool found = false;
  uint32_t paired_ext_id = 0;
  for (const auto& use : trace.Uses()) {
    if (op_order_.count(use.user.Get()) == 0) continue;
    if (use.user_arg_ind != 1 || !IsWindowedMoeOp(use.user)) continue;
    ParsedWindowedMoeOp moe_parsed;
    if (!ParseNvidiaWindowedMoeOp(
            use.user, CurrentTensorRtWeightStreamSources(), &moe_parsed)) {
      continue;
    }
    if (!found) {
      found = true;
      paired_ext_id = moe_parsed.external_buffer_id;
    } else if (moe_parsed.external_buffer_id != paired_ext_id) {
      return false;
    }
  }
  if (!found) return false;
  if (external_buffer_id_out != nullptr) {
    *external_buffer_id_out = paired_ext_id;
  }
  return true;
}

// Finds the same-partition `odml.windowed_router_select` op that produces
// `moe_op`'s `window_trace` (input 1) and is symmetrically paired to the same
// `external_buffer_id`.
bool FindPairedRouterForWindowedMoe(const Op& moe_op, uint32_t moe_ext_buf_id,
                                    ParsedWindowedRouterOp* router_out) const {
  const auto inputs = moe_op.Inputs();
  if (inputs.size() != 4) return false;
  const auto def = inputs[1].DefiningOp();
  if (!def.has_value() || def->op_output_index != 1 ||
      op_order_.count(def->op) == 0) {
    return false;
  }
  const Op router_op(moe_op.Context(), def->op);
  ParsedWindowedRouterOp parsed;
  if (!ParseNvidiaWindowedRouterSelectOp(router_op, &parsed)) return false;
  uint32_t paired_ext_id = 0;
  if (!FindPairedMoeForWindowedRouter(router_op, &paired_ext_id) ||
      paired_ext_id != moe_ext_buf_id) {
    return false;
  }
  if (router_out != nullptr) *router_out = std::move(parsed);
  return true;
}

Expected<void> LowerWindowedMoeOp(const Op& op) {
  if (IsWindowedRouterSelectOp(op)) {
    ParsedWindowedRouterOp parsed;
    const char* reject = nullptr;
    if (!ParseNvidiaWindowedRouterSelectOp(op, &parsed, &reject)) {
      return Error(kLiteRtStatusErrorUnsupported,
                   std::string("Unsupported odml.windowed_router_select: ") +
                       (reject != nullptr ? reject : "unknown"));
    }
    const auto inputs = op.Inputs();
    const auto outputs = op.Outputs();
    int32_t logits_type_code = 0;
    LITERT_ASSIGN_OR_RETURN(nvinfer1::ITensor* logits_trt,
                            WindowedMoeFloatInput(inputs[0], &logits_type_code));
    LITERT_ASSIGN_OR_RETURN(nvinfer1::ITensor* state_in_trt,
                            GetTensor(inputs[1]));

    uint32_t paired_ext_id = 0;
    const bool paired = FindPairedMoeForWindowedRouter(op, &paired_ext_id);

    WindowedRouterSelectPluginParams params;
    params.experts = parsed.params.num_experts;
    params.window = parsed.params.window_size;
    params.rows = parsed.params.rows;
    params.combine = static_cast<int32_t>(parsed.params.combine);
    params.logits_type = logits_type_code;
    params.initial_ids = parsed.params.initial_window_ids;
    params.bound = paired;
    params.external_buffer_id = paired ? paired_ext_id : 0u;
    params.lookahead_distance = parsed.params.lookahead_distance;

    TrtPtr<nvinfer1::IPluginV3> plugin(
        CreateWindowedRouterSelectPlugin(params));
    if (!plugin) {
      return Error(kLiteRtStatusErrorCompilation,
                   "Failed to create LiteRtNvidiaWindowedRouterSelect plugin");
    }
    nvinfer1::ITensor* plugin_inputs[2] = {logits_trt, state_in_trt};
    auto* layer = tensorrt_rtx_1_5_0_99::AddPluginV3(
        *network_, plugin_inputs, 2, *plugin);
    if (layer == nullptr || layer->getNbOutputs() != 3 ||
        layer->getOutput(0) == nullptr || layer->getOutput(1) == nullptr ||
        layer->getOutput(2) == nullptr) {
      return Error(kLiteRtStatusErrorCompilation,
                   "Failed to add LiteRtNvidiaWindowedRouterSelect layer");
    }
    layer->setName(KeepName(UniqueName("windowed_router_select")));
    nvinfer1::ITensor* state_out_trt = layer->getOutput(0);
    nvinfer1::ITensor* trace_out_trt = layer->getOutput(1);
    nvinfer1::ITensor* weights_out_trt = layer->getOutput(2);
    state_out_trt->setName(KeepName(UniqueName("windowed_router_state_out")));
    trace_out_trt->setName(KeepName(UniqueName("windowed_router_trace")));
    weights_out_trt->setName(KeepName(UniqueName("windowed_router_weights")));

    owned_plugins_.push_back(std::move(plugin));
    plugin_backed_tensors_.insert(state_out_trt);
    plugin_backed_tensors_.insert(trace_out_trt);
    plugin_backed_tensors_.insert(weights_out_trt);
    windowed_router_anchor_index_[op.Get()] =
        windowed_router_anchor_records_.size();
    windowed_router_anchor_records_.push_back(
        {layer, trace_out_trt, paired, parsed.params.rows, {}});

    // Keep exact FP32 combine_weights for same-partition WindowedMoe consumers
    // and FP32 graph outputs without a BF16/FP16 round-trip.
    windowed_moe_fp32_weights_[outputs[2].Get()] = weights_out_trt;
    if (graph_outputs_.count(outputs[2].Get()) != 0) {
      raw_output_map_[outputs[2].Get()] = weights_out_trt;
    }

    LITERT_RETURN_IF_ERROR(SetOutputTensor(outputs[0], state_out_trt));
    LITERT_RETURN_IF_ERROR(SetOutputTensor(outputs[1], trace_out_trt));
    LITERT_RETURN_IF_ERROR(SetOutputTensor(outputs[2], weights_out_trt));

    // Mark window_state_out in place of window_state_in when single-reader
    // partition input -> partition output.
    NoteInPlaceState(inputs[1], state_in_trt, outputs[0], state_out_trt);
    return {};
  }

  if (IsWindowedMoeOp(op)) {
    ParsedWindowedMoeOp parsed;
    const char* reject = nullptr;
    if (!ParseNvidiaWindowedMoeOp(op, CurrentTensorRtWeightStreamSources(),
                                  &parsed, &reject)) {
      return Error(kLiteRtStatusErrorUnsupported,
                   std::string("Unsupported odml.windowed_moe: ") +
                       (reject != nullptr ? reject : "unknown"));
    }
    const auto inputs = op.Inputs();
    const auto outputs = op.Outputs();
    int32_t act_type_code = 0;
    LITERT_ASSIGN_OR_RETURN(nvinfer1::ITensor* z_in_trt,
                            WindowedMoeFloatInput(inputs[0], &act_type_code));
    LITERT_ASSIGN_OR_RETURN(nvinfer1::ITensor* trace_trt, GetTensor(inputs[1]));
    LITERT_ASSIGN_OR_RETURN(nvinfer1::ITensor* weights_trt,
                            WindowedMoeWeightsInput(inputs[2]));
    // Note: inputs[3] (expert_bank) is deliberately not a plugin input.

    ParsedWindowedRouterOp paired_router;
    const bool router_bound = FindPairedRouterForWindowedMoe(
        op, parsed.external_buffer_id, &paired_router);

    const auto& layout = parsed.params.layout;
    WindowedMoePluginParams params;
    params.experts = static_cast<int32_t>(layout.num_experts);
    params.window = parsed.params.window_size;
    params.rows = parsed.params.rows;
    params.latent = static_cast<int32_t>(layout.latent_dim);
    params.ffw = static_cast<int32_t>(layout.ffw_dim);
    params.weight_bits = static_cast<int32_t>(layout.weight_bits);
    params.zero_point_offset = layout.weight_zero_point_offset;
    params.record_stride = static_cast<int32_t>(layout.record_stride);
    params.record_alignment = static_cast<int32_t>(layout.record_alignment);
    params.gate_offset = static_cast<int32_t>(layout.gate_packed_offset);
    params.down_offset = static_cast<int32_t>(layout.down_packed_offset);
    params.gate_scale_offset = static_cast<int32_t>(layout.gate_scale_offset);
    params.down_scale_offset = static_cast<int32_t>(layout.down_scale_offset);
    params.activation_type = act_type_code;
    params.external_buffer_id = parsed.external_buffer_id;
    params.bank_length = parsed.bank_length;
    params.router_bound = router_bound;
    if (router_bound) {
      params.initial_ids = paired_router.params.initial_window_ids;
    }

    TrtPtr<nvinfer1::IPluginV3> plugin(CreateWindowedMoePlugin(params));
    if (!plugin) {
      return Error(kLiteRtStatusErrorCompilation,
                   "Failed to create LiteRtNvidiaWindowedMoe plugin");
    }
    nvinfer1::ITensor* plugin_inputs[3] = {z_in_trt, trace_trt, weights_trt};
    auto* layer = tensorrt_rtx_1_5_0_99::AddPluginV3(
        *network_, plugin_inputs, 3, *plugin);
    if (layer == nullptr || layer->getNbOutputs() != 1 ||
        layer->getOutput(0) == nullptr) {
      return Error(kLiteRtStatusErrorCompilation,
                   "Failed to add LiteRtNvidiaWindowedMoe layer");
    }
    layer->setName(KeepName(UniqueName("windowed_moe")));
    nvinfer1::ITensor* z_out_trt = layer->getOutput(0);
    z_out_trt->setName(KeepName(UniqueName("windowed_moe_out")));

    owned_plugins_.push_back(std::move(plugin));
    plugin_backed_tensors_.insert(z_out_trt);
    if (const auto trace_def = inputs[1].DefiningOp();
        trace_def.has_value() && trace_def->op_output_index == 1) {
      if (const auto record = windowed_router_anchor_index_.find(trace_def->op);
          record != windowed_router_anchor_index_.end()) {
        windowed_router_anchor_records_[record->second].moe_outputs.push_back(
            z_out_trt);
      }
    }

    if (graph_outputs_.count(outputs[0].Get()) != 0 &&
        outputs[0].ElementType() == litert::ElementType::Float32 &&
        z_out_trt->getType() == nvinfer1::DataType::kFLOAT) {
      raw_output_map_[outputs[0].Get()] = z_out_trt;
    }
    return SetOutputTensor(outputs[0], z_out_trt);
  }

  return Error(kLiteRtStatusErrorUnsupported, "Not a windowed MoE op");
}

// The network as the planner of windowed_router_anchor.h reads it: layer `i`
// of the graph is layer `i` of the network.
struct WindowedRouterAnchorNetwork {
  RouterAnchorGraph graph;
  // The network's tensors by their id in the graph.
  std::vector<nvinfer1::ITensor*> tensors;
  // The layer that produces each tensor a layer produces.
  std::unordered_map<const nvinfer1::ITensor*, int32_t> producers;
};

// The tensors no anchor stands on, whatever their type: the states and caches
// the engine keeps in place, as the network reads them and as plugins write
// them. An anchor's output is a copy in the engine's own memory.
std::unordered_set<const nvinfer1::ITensor*>
WindowedRouterAnchorProtectedTensors() const {
  std::unordered_set<const nvinfer1::ITensor*> tensors;
  const auto add_input = [&](LiteRtTensor input) {
    if (const auto raw = raw_input_map_.find(input);
        raw != raw_input_map_.end() && raw->second != nullptr) {
      tensors.insert(raw->second);
    }
  };
  for (const auto& [updated, state] : in_place_states_) {
    static_cast<void>(updated);
    add_input(state.input);
    if (state.written != nullptr) tensors.insert(state.written);
  }
  for (const auto& [cache, info] : in_place_caches_) {
    static_cast<void>(info);
    add_input(cache);
  }
  for (const LiteRtTensor cache : shared_cache_inputs_) add_input(cache);
  return tensors;
}

// A real tensor of a static shape and of at most
// kWindowedRouterAnchorMaxElements elements.
static bool IsWindowedRouterAnchorable(const nvinfer1::ITensor& tensor) {
  if (WindowedMoeTrtFloatCode(tensor.getType()) < 0) return false;
  const nvinfer1::Dims dims = tensor.getDimensions();
  if (dims.nbDims < 1 || dims.nbDims > nvinfer1::Dims::MAX_DIMS) return false;
  int64_t elements = 1;
  for (int32_t i = 0; i < dims.nbDims; ++i) {
    if (dims.d[i] <= 0) return false;
    elements *= dims.d[i];
    if (elements > kWindowedRouterAnchorMaxElements) return false;
  }
  return true;
}

WindowedRouterAnchorNetwork ExtractWindowedRouterAnchorNetwork() const {
  WindowedRouterAnchorNetwork extracted;
  const std::unordered_set<const nvinfer1::ITensor*> protected_tensors =
      WindowedRouterAnchorProtectedTensors();
  std::unordered_map<const nvinfer1::ITensor*, int32_t> ids;
  const auto id_of = [&](nvinfer1::ITensor* tensor) -> int32_t {
    if (tensor == nullptr) return -1;
    const auto [it, added] =
        ids.emplace(tensor, static_cast<int32_t>(extracted.tensors.size()));
    if (added) {
      extracted.tensors.push_back(tensor);
      extracted.graph.is_network_output.push_back(
          tensor->isNetworkOutput() ? 1 : 0);
      extracted.graph.anchorable.push_back(
          protected_tensors.count(tensor) == 0 &&
                  IsWindowedRouterAnchorable(*tensor)
              ? 1
              : 0);
    }
    return it->second;
  };
  const int32_t num_layers = network_->getNbLayers();
  extracted.graph.layers.resize(num_layers);
  for (int32_t i = 0; i < num_layers; ++i) {
    nvinfer1::ILayer* layer = network_->getLayer(i);
    if (layer == nullptr) continue;
    RouterAnchorLayer& node = extracted.graph.layers[i];
    for (int32_t j = 0; j < layer->getNbInputs(); ++j) {
      node.inputs.push_back(id_of(layer->getInput(j)));
    }
    for (int32_t j = 0; j < layer->getNbOutputs(); ++j) {
      nvinfer1::ITensor* output = layer->getOutput(j);
      node.outputs.push_back(id_of(output));
      if (output != nullptr) extracted.producers[output] = i;
    }
  }
  return extracted;
}

// A BOOL [1, 1] that is true whatever the router writes, and that only the
// three comparisons together say so: with a and b the first two elements of
// `trace` (a window trace or a LUT plan), (a < b) or (a > b) or (a == b).
// No comparison has two equal operands or a constant one, so the condition
// does not fold and its consumers depend on the router's output.
Expected<nvinfer1::ITensor*> AddWindowedRouterAnchorCondition(
    nvinfer1::ITensor* trace) {
  const auto named = [&](nvinfer1::ILayer* layer,
                         const char* what) -> Expected<nvinfer1::ITensor*> {
    if (layer == nullptr || layer->getOutput(0) == nullptr) {
      return Error(kLiteRtStatusErrorCompilation,
                   "Failed to add a windowed router ASAP anchor layer");
    }
    const std::string base = std::string("windowed_router_asap_anchor_") + what;
    layer->setName(KeepName(UniqueName(base)));
    layer->getOutput(0)->setName(KeepName(UniqueName(base + "_out")));
    return layer->getOutput(0);
  };
  const auto element = [&](int32_t index) {
    // A one-expert LUT plan still has two elements, one per pass.
    const bool single_column = trace->getDimensions().d[1] == 1;
    const nvinfer1::Dims start = single_column ? nvinfer1::Dims{2, {index, 0}}
                                                : nvinfer1::Dims{2, {0, index}};
    return named(network_->addSlice(*trace, start,
                                    nvinfer1::Dims{2, {1, 1}},
                                    nvinfer1::Dims{2, {1, 1}}),
                 index == 0 ? "first" : "second");
  };
  using Operation = nvinfer1::ElementWiseOperation;
  const auto binary = [&](nvinfer1::ITensor* left, nvinfer1::ITensor* right,
                          Operation operation, const char* what) {
    return named(network_->addElementWise(*left, *right, operation), what);
  };
  LITERT_ASSIGN_OR_RETURN(nvinfer1::ITensor* first, element(0));
  LITERT_ASSIGN_OR_RETURN(nvinfer1::ITensor* second, element(1));
  LITERT_ASSIGN_OR_RETURN(nvinfer1::ITensor* less,
                          binary(first, second, Operation::kLESS, "less"));
  LITERT_ASSIGN_OR_RETURN(
      nvinfer1::ITensor* greater,
      binary(first, second, Operation::kGREATER, "greater"));
  LITERT_ASSIGN_OR_RETURN(nvinfer1::ITensor* equal,
                          binary(first, second, Operation::kEQUAL, "equal"));
  LITERT_ASSIGN_OR_RETURN(nvinfer1::ITensor* unequal,
                          binary(less, greater, Operation::kOR, "unequal"));
  return binary(unequal, equal, Operation::kOR, "ordered");
}

// `tensor` through a select by `condition` (AddWindowedRouterAnchorCondition)
// between it and a zero: the same values bit for bit, in a tensor that is
// computed after the router.
Expected<nvinfer1::ITensor*> AddWindowedRouterAnchor(
    nvinfer1::ITensor* tensor, nvinfer1::ITensor* condition) {
  nvinfer1::Dims ones{};
  ones.nbDims = tensor->getDimensions().nbDims;
  for (int32_t i = 0; i < ones.nbDims; ++i) ones.d[i] = 1;
  if (ones.nbDims != 2) {
    auto* shuffle = network_->addShuffle(*condition);
    if (shuffle == nullptr || shuffle->getOutput(0) == nullptr) {
      return Error(kLiteRtStatusErrorCompilation,
                   "Failed to shape a windowed router ASAP anchor's condition");
    }
    shuffle->setReshapeDimensions(ones);
    shuffle->setName(
        KeepName(UniqueName("windowed_router_asap_anchor_condition")));
    condition = shuffle->getOutput(0);
    condition->setName(
        KeepName(UniqueName("windowed_router_asap_anchor_condition_out")));
  }
  const float zero_value = 0.0f;
  LITERT_ASSIGN_OR_RETURN(
      nvinfer1::ITensor* zero,
      AddFloatConstant(absl::MakeConstSpan(&zero_value, 1), ones,
                       "windowed_router_asap_anchor_zero_out",
                       tensor->getType()));
  // The constant's layer is the network's last.
  if (nvinfer1::ILayer* constant =
          network_->getLayer(network_->getNbLayers() - 1);
      constant != nullptr && constant->getOutput(0) == zero) {
    constant->setName(KeepName(UniqueName("windowed_router_asap_anchor_zero")));
  }
  auto* select = network_->addSelect(*condition, *tensor, *zero);
  if (select == nullptr || select->getOutput(0) == nullptr) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Failed to add a windowed router ASAP anchor");
  }
  select->setName(KeepName(UniqueName("windowed_router_asap_anchor")));
  select->getOutput(0)->setName(
      KeepName(UniqueName("windowed_router_asap_anchor_out")));
  return select->getOutput(0);
}

// Anchors each paired router or prefetch ahead of the trunk before its
// MoE layer, and a prefetch ahead of the layers that run beside it and its
// experts as well (windowed_router_anchor.h), unless
// LITERT_NVIDIA_WINDOWED_ROUTER_ASAP_ANCHOR=0. Called once every op is
// lowered and the network's outputs are marked: the plan is made on the
// network's own layers, whatever the lowerings fused, and the network's
// layers are all it changes. A partition without a router is left as it is,
// and so is a router without a site: no layer is added for either.
Expected<void> AddWindowedRouterAsapAnchors() {
  if (windowed_router_anchor_records_.empty()) {
    return {};
  }
  const bool enabled = WindowedRouterAsapAnchorEnabled(
      std::getenv(kWindowedRouterAsapAnchorVariable));
  int anchored = 0;
  int total_sites = 0;
  int total_edges = 0;
  for (const WindowedRouterAnchorRecord& record :
       windowed_router_anchor_records_) {
    const char* skip = WindowedRouterAnchorSkipReason(
        enabled, record.paired, static_cast<int>(record.moe_outputs.size()),
        record.rows, record.lut_prefetch);
    if (skip == nullptr) {
      // The two elements the condition reads.
      const nvinfer1::Dims trace_dims = record.trace->getDimensions();
      if (record.trace->getType() != nvinfer1::DataType::kINT32 ||
          trace_dims.nbDims != 2 ||
          trace_dims.d[0] != (record.lut_prefetch ? 2 : 1) ||
          trace_dims.d[1] < (record.lut_prefetch ? 1 : 2)) {
        skip = "trace_shape";
      }
    }
    // The network as the anchors of the routers before this one left it.
    WindowedRouterAnchorNetwork extracted;
    RouterAnchorPlan plan;
    if (skip == nullptr) {
      extracted = ExtractWindowedRouterAnchorNetwork();
      // A layer by a tensor it produces, -1 without one.
      const auto producer_of = [&](const nvinfer1::ITensor* tensor) {
        const auto it = extracted.producers.find(tensor);
        return it != extracted.producers.end() ? it->second : -1;
      };
      std::vector<int32_t> routers;
      for (const WindowedRouterAnchorRecord& other :
           windowed_router_anchor_records_) {
        routers.push_back(producer_of(other.trace));
      }
      std::vector<int32_t> moes;
      for (const nvinfer1::ITensor* moe_output : record.moe_outputs) {
        moes.push_back(producer_of(moe_output));
      }
      // Input 1 is the window state of a windowed router or the cache order
      // token of a LUT prefetch; neither is a data source for anchoring.
      plan = PlanWindowedRouterAnchor(
          extracted.graph, routers, producer_of(record.trace),
          /*router_state_input=*/1, moes, record.lut_prefetch);
      skip = plan.sites.empty() ? plan.skip_reason : nullptr;
      if (plan.sites.empty() && skip == nullptr) skip = "no_site";
    }
    if (skip != nullptr) {
      LITERT_LOG(LITERT_INFO,
                 "NVIDIA TensorRT-RTX windowed router ASAP anchor: router=%s "
                 "skipped (%s)",
                 record.router->getName(), skip);
      continue;
    }
    LITERT_ASSIGN_OR_RETURN(nvinfer1::ITensor* condition,
                            AddWindowedRouterAnchorCondition(record.trace));
    int edges = 0;
    for (const RouterAnchorSite& site : plan.sites) {
      nvinfer1::ITensor* tensor = extracted.tensors[site.tensor];
      LITERT_ASSIGN_OR_RETURN(nvinfer1::ITensor* anchor,
                              AddWindowedRouterAnchor(tensor, condition));
      // The layers that now wait for the router, for the log.
      std::string consumers;
      for (const RouterAnchorEdge& edge : site.edges) {
        nvinfer1::ILayer* consumer = network_->getLayer(edge.layer);
        if (consumer == nullptr || consumer->getInput(edge.input) != tensor) {
          return Error(kLiteRtStatusErrorCompilation,
                       "A windowed router ASAP anchor's consumer does not "
                       "read the anchored tensor");
        }
        consumer->setInput(edge.input, *anchor);
        if (consumer->getInput(edge.input) != anchor) {
          return Error(kLiteRtStatusErrorCompilation,
                       "Failed to rewire a consumer to a windowed router ASAP "
                       "anchor");
        }
        consumers += ' ';
        consumers += consumer->getName();
        consumers += ':';
        consumers += std::to_string(edge.input);
        ++edges;
      }
      LITERT_LOG(LITERT_INFO,
                 "NVIDIA TensorRT-RTX windowed router ASAP anchor: router=%s "
                 "site=%s consumers:%s",
                 record.router->getName(), tensor->getName(),
                 consumers.c_str());
    }
    LITERT_LOG(LITERT_INFO,
               "NVIDIA TensorRT-RTX windowed router ASAP anchor: router=%s "
               "sites=%zu edges=%d",
               record.router->getName(), plan.sites.size(), edges);
    ++anchored;
    total_sites += static_cast<int>(plan.sites.size());
    total_edges += edges;
  }
  LITERT_LOG(LITERT_INFO,
             "NVIDIA TensorRT-RTX windowed router ASAP anchor: enabled=%d "
             "routers=%zu anchored=%d sites=%d edges=%d",
             enabled ? 1 : 0, windowed_router_anchor_records_.size(), anchored,
             total_sites, total_edges);
  return {};
}
