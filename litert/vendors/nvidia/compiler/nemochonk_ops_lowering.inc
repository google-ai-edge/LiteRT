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
// includes this file inside the class: the lowerings of six composites,
//   odml.gdp3_block             -> LiteRtNvidiaGdp3Block (gdp3_plugin.h)
//   odml.wide_residual_read     -> LiteRtNvidiaWideResidualRead
//   odml.wide_residual_write    -> LiteRtNvidiaWideResidualWrite
//                                  (wide_residual_plugin.h)
//   odml.dsa_indexer            -> LiteRtNvidiaDsaIndexer
//   odml.dsa_sparse_attention   -> LiteRtNvidiaDsaSparseAttention
//                                  (dsa_plugin.h)
//   odml.clamped_relu_square    -> native layers (clamped_relu_square.h)
// A composite is taken when its Parse function accepts it: the tensors must
// be the ones its plugin's Resolve function takes, so what is accepted here
// builds.

public:
static bool IsGdpWrDsaCompositeName(const std::string& name) {
  return name == "odml.gdp3_block" || name == "odml.wide_residual_read" ||
         name == "odml.wide_residual_write" || name == "odml.dsa_indexer" ||
         name == "odml.dsa_sparse_attention" ||
         name == "odml.clamped_relu_square";
}

static bool IsGdpWrDsaComposite(const Op& op) {
  return op.Code() == kLiteRtOpCodeShloComposite &&
         IsGdpWrDsaCompositeName(CompositeOpName(op));
}

// Whether the partitioner gives the composite to this backend: enabled
// (NativeCompositeEnabled) and of a form its lowering takes.
static Expected<bool> GdpWrDsaCompositeSupported(const Op& op) {
  const std::string name = CompositeOpName(op);
  if (!IsGdpWrDsaCompositeName(name) || !NativeCompositeEnabled(name)) {
    return false;
  }
  if (name == "odml.gdp3_block") return ParseGdp3Block(op).has_value();
  if (name == "odml.wide_residual_read") {
    return ParseWideResidualRead(op).has_value();
  }
  if (name == "odml.wide_residual_write") {
    return ParseWideResidualWrite(op).has_value();
  }
  if (name == "odml.dsa_indexer") return ParseDsaIndexer(op).has_value();
  if (name == "odml.dsa_sparse_attention") {
    return ParseDsaSparseAttention(op).has_value();
  }
  return ParseClampedReluSquare(op).has_value();
}

private:
// The clamped squared ReLUs' plans: the constants of a decomposed tanh point
// into them until the engine is built.
std::vector<std::unique_ptr<clamped_relu_square::Plan>>
    clamped_relu_square_plans_;

// --- What the Parse functions share. ---

// The static dims of `tensor`, every one of them positive.
static bool GdpWrDsaDims(const Tensor& tensor, nvinfer1::Dims* dims) {
  auto type = tensor.RankedTensorType();
  if (!type) return false;
  const auto dimensions = type->Layout().Dimensions();
  if (dimensions.size() > static_cast<size_t>(nvinfer1::Dims::MAX_DIMS)) {
    return false;
  }
  *dims = {};
  dims->nbDims = static_cast<int32_t>(dimensions.size());
  for (int32_t i = 0; i < dims->nbDims; ++i) {
    if (dimensions[i] <= 0) return false;
    dims->d[i] = dimensions[i];
  }
  return true;
}

// `tensor` as a plugin sees it once lowered with `type`.
static bool GdpWrDsaDesc(const Tensor& tensor, nvinfer1::DataType type,
                         nvinfer1::PluginTensorDesc* desc) {
  *desc = {};
  desc->type = type;
  desc->format = nvinfer1::TensorFormat::kLINEAR;
  desc->scale = -1.0f;
  return GdpWrDsaDims(tensor, &desc->dims);
}

// A constant as a plugin sees it once lowered: FP32 of `dims`.
static nvinfer1::PluginTensorDesc GdpWrDsaConstantDesc(
    std::initializer_list<int64_t> dims) {
  nvinfer1::PluginTensorDesc desc{};
  desc.type = nvinfer1::DataType::kFLOAT;
  desc.format = nvinfer1::TensorFormat::kLINEAR;
  desc.scale = -1.0f;
  for (const int64_t dim : dims) desc.dims.d[desc.dims.nbDims++] = dim;
  return desc;
}

// An activation: a float tensor the graph computes.
static bool IsGdpWrDsaActivation(const Tensor& tensor) {
  return IsFloatLike(tensor.ElementType()) &&
         tensor.QTypeId() == kLiteRtQuantizationNone && !tensor.HasWeights();
}

// One INT32 value the graph computes or holds: a position or a length.
static bool IsGdpWrDsaScalar(const Tensor& tensor) {
  return tensor.ElementType() == litert::ElementType::Int32 &&
         StaticElementCount(tensor) == 1;
}

// The `count` values of an FP32 or FP16 constant, in FP32.
static std::optional<std::vector<float>> GdpWrDsaConstant(
    const Tensor& tensor, int64_t count) {
  if (!tensor.HasWeights() || count < 1 ||
      !IsUnquantizedFloat32Or16(tensor) ||
      StaticElementCount(tensor) != count) {
    return std::nullopt;
  }
  const auto bytes = tensor.Weights().Bytes();
  std::vector<float> values(count);
  if (tensor.ElementType() == litert::ElementType::Float16) {
    if (bytes.size() != static_cast<size_t>(count) * sizeof(uint16_t)) {
      return std::nullopt;
    }
    for (int64_t i = 0; i < count; ++i) {
      uint16_t bits;
      std::memcpy(&bits, bytes.data() + i * sizeof(bits), sizeof(bits));
      values[i] = HalfBitsToFloat(bits);
    }
  } else {
    if (bytes.size() != static_cast<size_t>(count) * sizeof(float)) {
      return std::nullopt;
    }
    std::memcpy(values.data(), bytes.data(), bytes.size());
  }
  return values;
}

// The type a cache of the DSA composites has in the network: the model's,
// FP32, FP16 or rows of INT8 with their scale.
static std::optional<nvinfer1::DataType> DsaCacheType(const Tensor& cache) {
  if (cache.QTypeId() != kLiteRtQuantizationNone || cache.HasWeights()) {
    return std::nullopt;
  }
  switch (cache.ElementType()) {
    case litert::ElementType::Float32:
      return nvinfer1::DataType::kFLOAT;
    case litert::ElementType::Float16:
      return nvinfer1::DataType::kHALF;
    case litert::ElementType::Int8:
      return nvinfer1::DataType::kINT8;
    default:
      return std::nullopt;
  }
}

// A cache a DSA plugin updates in place: a subgraph input that the op alone
// reads, whose updated value is an output of the same type that nothing
// reads (the runtime binds both to one buffer).
static bool IsInPlaceDsaState(const Tensor& input, const Tensor& output) {
  return input.IsSubgraphInput() && DsaCacheType(input).has_value() &&
         output.ElementType() == input.ElementType() &&
         output.QTypeId() == kLiteRtQuantizationNone &&
         output.Uses().empty() && input.Uses().size() == 1;
}

static bool GdpWrDsaSameShape(const Tensor& a, const Tensor& b) {
  nvinfer1::Dims x, y;
  if (!GdpWrDsaDims(a, &x) || !GdpWrDsaDims(b, &y) || x.nbDims != y.nbDims) {
    return false;
  }
  for (int32_t i = 0; i < x.nbDims; ++i) {
    if (x.d[i] != y.d[i]) return false;
  }
  return true;
}

// The attributes of a composite; nothing for one without any.
static std::optional<CompositeOptions> GdpWrDsaOptions(const Op& op) {
  CompositeOptions options;
  if (options.InitFromOp(op.ctx(), op.Get()) != kLiteRtStatusOk ||
      !options.attributes_map.has_value()) {
    return std::nullopt;
  }
  return options;
}

// --- odml.gdp3_block ---
// (conv_out [B, T, H * (Dk + R * (Dk + Dv))], alpha [B, T, H], beta [B, T,
// R * H], z_gate [B, T, H * Dv], a_neg_exp [H], dt_bias [H], o_norm [H * Dv],
// state [B, H, Dv, Dk][, valid_len (int32, one value)]) -> (out [B, T,
// H * Dv], state'). Attributes num_householder (R, when given), l2_eps
// (1e-6), rms_eps (1e-5) and decay_min (0). See trtllm/gdp3_block.h.
struct Gdp3BlockOp {
  Gdp3PluginParams params;
  bool in_place = false;
};

static std::optional<Gdp3BlockOp> ParseGdp3Block(const Op& op,
                                                 int chain_depth = 0) {
  if (chain_depth >= 64) return std::nullopt;
  const auto& in = op.Inputs();
  if ((in.size() != 8 && in.size() != 9) || op.Outputs().size() != 2) {
    return std::nullopt;
  }
  Gdp3BlockOp result;
  auto& p = result.params;
  p.has_valid_len = in.size() == 9;
  // The updates of a token, when the composite states them: they must be
  // the ones the width of conv_out gives.
  std::optional<int64_t> householder;
  if (const auto options = GdpWrDsaOptions(op); options.has_value()) {
    const auto& map = options->attributes_map.value();
    if (!map["num_householder"].IsNull()) {
      householder = map["num_householder"].AsInt64();
    }
    if (!map["l2_eps"].IsNull()) p.l2_eps = map["l2_eps"].AsFloat();
    if (!map["rms_eps"].IsNull()) p.rms_eps = map["rms_eps"].AsFloat();
    if (!map["decay_min"].IsNull()) p.decay_min = map["decay_min"].AsFloat();
  }
  // The heads follow from the state, the updates from the width of conv_out.
  nvinfer1::PluginTensorDesc descs[9];
  for (int i = 0; i < 4; ++i) {
    if (!IsGdpWrDsaActivation(in[i]) ||
        !GdpWrDsaDesc(in[i], nvinfer1::DataType::kFLOAT, &descs[i])) {
      return std::nullopt;
    }
  }
  if (!GdpWrDsaDesc(in[7], nvinfer1::DataType::kFLOAT, &descs[7]) ||
      descs[0].dims.nbDims != 3 || descs[7].dims.nbDims != 4) {
    return std::nullopt;
  }
  const int64_t heads = descs[7].dims.d[1];
  const int64_t values = descs[7].dims.d[2];
  const int64_t keys = descs[7].dims.d[3];
  const int64_t width = descs[0].dims.d[2];
  if (heads > 65535 || keys > 256 || values > 128 || width % heads != 0 ||
      (width / heads - keys) % (keys + values) != 0) {
    return std::nullopt;
  }
  const int64_t updates = (width / heads - keys) / (keys + values);
  if (updates < 1 || updates > 8 ||
      (householder.has_value() && *householder != updates)) {
    return std::nullopt;
  }
  p.heads = static_cast<int32_t>(heads);
  p.key_dim = static_cast<int32_t>(keys);
  p.value_dim = static_cast<int32_t>(values);
  p.householder = static_cast<int32_t>(updates);
  // The constants, whatever their rank: the lowering gives them one dim.
  if (!GdpWrDsaConstant(in[4], heads).has_value() ||
      !GdpWrDsaConstant(in[5], heads).has_value() ||
      !GdpWrDsaConstant(in[6], heads * values).has_value()) {
    return std::nullopt;
  }
  descs[4] = GdpWrDsaConstantDesc({heads});
  descs[5] = GdpWrDsaConstantDesc({heads});
  descs[6] = GdpWrDsaConstantDesc({heads * values});
  // The state: an FP32 graph input updated in place when the block alone reads
  // it and nothing reads the output, or a chained FP32 state from an earlier
  // accepted odml.gdp3_block (for example verify_W per-row state taps), which
  // stays FP32 and is lowered out of place.
  if (!IsUnquantizedFloat32(in[7]) || in[7].HasWeights() ||
      !IsUnquantizedFloat32(op.Outputs()[1]) ||
      !GdpWrDsaSameShape(in[7], op.Outputs()[1])) {
    return std::nullopt;
  }
  result.in_place = IsFp32State(in[7], op.Outputs()[1]) &&
                    ClassifyStateReaders(in[7]) == StateReaders::kSole;
  if (!result.in_place && !in[7].IsSubgraphInput()) {
    const auto def = in[7].DefiningOp();
    if (!def.has_value() || def->op_output_index != 1) return std::nullopt;
    const Op producer(op.ctx(), def->op);
    if (!IsGdpWrDsaComposite(producer) ||
        CompositeOpName(producer) != "odml.gdp3_block" ||
        !ParseGdp3Block(producer, chain_depth + 1).has_value()) {
      return std::nullopt;
    }
  }
  if (p.has_valid_len) {
    if (!IsGdpWrDsaScalar(in[8]) ||
        !GdpWrDsaDesc(in[8], nvinfer1::DataType::kINT32, &descs[8])) {
      return std::nullopt;
    }
  }
  LiteRtNvidiaGdp3Params launch;
  if (!Gdp3PluginResolve(p, descs, static_cast<int32_t>(in.size()),
                         &launch)) {
    return std::nullopt;
  }
  // out: a row of every head's values per row of conv_out.
  nvinfer1::Dims out;
  if (!IsFloatLike(op.Outputs()[0].ElementType()) ||
      !GdpWrDsaDims(op.Outputs()[0], &out) || out.nbDims != 3 ||
      out.d[0] != launch.batch || out.d[1] != launch.tokens ||
      out.d[2] != heads * values) {
    return std::nullopt;
  }
  return result;
}

// --- odml.wide_residual_read ---
// (streams [.., C, D], read_w [C], norm_w [D]) -> out [.., D]. Attribute eps
// (1e-5). The read weights travel as the plugin's fields. See
// trtllm/wide_residual.h.
struct WideResidualReadOp {
  WideResidualReadPluginParams params;
};

static std::optional<WideResidualReadOp> ParseWideResidualRead(const Op& op) {
  const auto& in = op.Inputs();
  if (in.size() != 3 || op.Outputs().size() != 1) return std::nullopt;
  WideResidualReadOp result;
  auto& p = result.params;
  if (const auto options = GdpWrDsaOptions(op); options.has_value()) {
    const auto& map = options->attributes_map.value();
    if (!map["eps"].IsNull()) {
      p.eps = map["eps"].AsFloat();
    } else if (!map["epsilon"].IsNull()) {
      p.eps = map["epsilon"].AsFloat();
    }
  }
  nvinfer1::PluginTensorDesc descs[2];
  if (!IsGdpWrDsaActivation(in[0]) ||
      !GdpWrDsaDesc(in[0], nvinfer1::DataType::kFLOAT, &descs[0]) ||
      descs[0].dims.nbDims < 3) {
    return std::nullopt;
  }
  const int32_t rank = descs[0].dims.nbDims;
  const int64_t streams = descs[0].dims.d[rank - 2];
  const int64_t dim = descs[0].dims.d[rank - 1];
  if (streams > 8 || dim > 65536) return std::nullopt;
  const auto read_w = GdpWrDsaConstant(in[1], streams);
  if (!read_w.has_value() || !GdpWrDsaConstant(in[2], dim).has_value()) {
    return std::nullopt;
  }
  p.streams = static_cast<int32_t>(streams);
  p.dim = static_cast<int32_t>(dim);
  for (int64_t s = 0; s < streams; ++s) p.read_w[s] = (*read_w)[s];
  descs[1] = GdpWrDsaConstantDesc({dim});
  LiteRtNvidiaWideResidualParams launch;
  if (!WideResidualReadPluginResolve(p, descs, 2, &launch)) {
    return std::nullopt;
  }
  // out: the streams' rows, without the stream dim.
  nvinfer1::Dims out;
  if (!IsFloatLike(op.Outputs()[0].ElementType()) ||
      !GdpWrDsaDims(op.Outputs()[0], &out) || out.nbDims != rank - 1 ||
      out.d[rank - 2] != dim) {
    return std::nullopt;
  }
  for (int32_t i = 0; i < rank - 2; ++i) {
    if (out.d[i] != descs[0].dims.d[i]) return std::nullopt;
  }
  return result;
}

// --- odml.wide_residual_write ---
// (streams [.., C, D], update [.., D], ret_w [C], write_w [C]) -> streams'
// like streams. The weights travel as the plugin's fields.
struct WideResidualWriteOp {
  WideResidualWritePluginParams params;
};

static std::optional<WideResidualWriteOp> ParseWideResidualWrite(
    const Op& op) {
  const auto& in = op.Inputs();
  if (in.size() != 4 || op.Outputs().size() != 1) return std::nullopt;
  WideResidualWriteOp result;
  auto& p = result.params;
  nvinfer1::PluginTensorDesc descs[2];
  for (int i = 0; i < 2; ++i) {
    if (!IsGdpWrDsaActivation(in[i]) ||
        !GdpWrDsaDesc(in[i], nvinfer1::DataType::kFLOAT, &descs[i])) {
      return std::nullopt;
    }
  }
  if (descs[0].dims.nbDims < 3) return std::nullopt;
  const int32_t rank = descs[0].dims.nbDims;
  const int64_t streams = descs[0].dims.d[rank - 2];
  const int64_t dim = descs[0].dims.d[rank - 1];
  if (streams > 8 || dim > 65536) return std::nullopt;
  const auto ret_w = GdpWrDsaConstant(in[2], streams);
  const auto write_w = GdpWrDsaConstant(in[3], streams);
  if (!ret_w.has_value() || !write_w.has_value()) return std::nullopt;
  p.streams = static_cast<int32_t>(streams);
  p.dim = static_cast<int32_t>(dim);
  for (int64_t s = 0; s < streams; ++s) {
    p.ret_w[s] = (*ret_w)[s];
    p.write_w[s] = (*write_w)[s];
  }
  LiteRtNvidiaWideResidualParams launch;
  if (!WideResidualWritePluginResolve(p, descs, 2, &launch) ||
      !IsFloatLike(op.Outputs()[0].ElementType()) ||
      !GdpWrDsaSameShape(in[0], op.Outputs()[0])) {
    return std::nullopt;
  }
  return result;
}

// --- odml.dsa_indexer ---
// (q_idx [B, T, Hi, Di], k_idx_new [B, T, Di], x [B, T, Dx], weights_proj_w
// [Hi, Dx], k_norm_w [Di], k_norm_b [Di], k_cache [B, L, Di] float or [B, L,
// Di + 4] int8 rows, start_pos (int32, one value)) -> (topk_indices [B, T, K]
// int32, k_cache'). Attributes topk (2048, the K of the output), norm_eps
// (1e-6) and weight_scale ((Hi * Di)^-1/2). The cache is an in-place state
// (IsInPlaceDsaState). See trtllm/dsa_attention.h.
struct DsaIndexerOp {
  DsaIndexerPluginParams params;
  nvinfer1::DataType cache_type = nvinfer1::DataType::kFLOAT;
  int64_t index_heads = 0, index_dim = 0, model_dim = 0;
  // True when operands 0..2 are ordered [x, q_idx, k_idx_new] instead of
  // [q_idx, k_idx_new, x].
  bool x_first = false;
};

static std::optional<DsaIndexerOp> ParseDsaIndexer(const Op& op) {
  const auto& in = op.Inputs();
  if (in.size() != 8 || op.Outputs().size() != 2) return std::nullopt;
  DsaIndexerOp result;
  auto& p = result.params;
  nvinfer1::PluginTensorDesc raw[3];
  for (int i = 0; i < 3; ++i) {
    if (!IsGdpWrDsaActivation(in[i]) ||
        !GdpWrDsaDesc(in[i], nvinfer1::DataType::kFLOAT, &raw[i])) {
      return std::nullopt;
    }
  }
  nvinfer1::PluginTensorDesc descs[8];
  if (raw[0].dims.nbDims == 4 && raw[1].dims.nbDims == 3 &&
      raw[2].dims.nbDims == 3) {
    result.x_first = false;
    descs[0] = raw[0];
    descs[1] = raw[1];
    descs[2] = raw[2];
  } else if (raw[0].dims.nbDims == 3 && raw[1].dims.nbDims == 4 &&
             raw[2].dims.nbDims == 3) {
    result.x_first = true;
    descs[0] = raw[1];
    descs[1] = raw[2];
    descs[2] = raw[0];
  } else {
    return std::nullopt;
  }
  result.index_heads = descs[0].dims.d[2];
  result.index_dim = descs[0].dims.d[3];
  result.model_dim = descs[2].dims.d[2];
  bool has_scale = false;
  if (const auto options = GdpWrDsaOptions(op); options.has_value()) {
    const auto& map = options->attributes_map.value();
    if (!map["topk"].IsNull()) p.topk = map["topk"].AsInt32();
    if (!map["norm_eps"].IsNull()) p.norm_eps = map["norm_eps"].AsFloat();
    if (!map["weight_scale"].IsNull()) {
      p.weight_scale = map["weight_scale"].AsFloat();
      has_scale = true;
    }
  }
  if (!has_scale) {
    p.weight_scale = 1.0f / std::sqrt(static_cast<float>(result.index_heads *
                                                         result.index_dim));
  }
  // The projection as rows of heads, [Hi, Dx]: the same values in another
  // shape (its transpose) would be read row by row as something else.
  if (result.index_heads > INT32_MAX || result.model_dim > INT32_MAX ||
      !TensorHasShape(in[3], {static_cast<int32_t>(result.index_heads),
                              static_cast<int32_t>(result.model_dim)}) ||
      !GdpWrDsaConstant(in[3], result.index_heads * result.model_dim)
           .has_value() ||
      !GdpWrDsaConstant(in[4], result.index_dim).has_value() ||
      !GdpWrDsaConstant(in[5], result.index_dim).has_value()) {
    return std::nullopt;
  }
  descs[3] = GdpWrDsaConstantDesc({result.index_heads, result.model_dim});
  descs[4] = GdpWrDsaConstantDesc({result.index_dim});
  descs[5] = GdpWrDsaConstantDesc({result.index_dim});
  const auto cache_type = DsaCacheType(in[6]);
  if (!cache_type.has_value() ||
      !IsInPlaceDsaState(in[6], op.Outputs()[1]) ||
      !GdpWrDsaSameShape(in[6], op.Outputs()[1]) ||
      !GdpWrDsaDesc(in[6], *cache_type, &descs[6]) ||
      !IsGdpWrDsaScalar(in[7]) ||
      !GdpWrDsaDesc(in[7], nvinfer1::DataType::kINT32, &descs[7])) {
    return std::nullopt;
  }
  result.cache_type = *cache_type;
  LiteRtNvidiaDsaIndexerParams launch;
  if (!DsaIndexerPluginResolve(p, descs, 8, &launch)) return std::nullopt;
  // topk_indices: K ids per row, K the attribute's.
  nvinfer1::Dims out;
  if (op.Outputs()[0].ElementType() != litert::ElementType::Int32 ||
      !GdpWrDsaDims(op.Outputs()[0], &out) || out.nbDims != 3 ||
      out.d[0] != launch.batch || out.d[1] != launch.rows ||
      out.d[2] != p.topk) {
    return std::nullopt;
  }
  return result;
}

// --- odml.dsa_sparse_attention ---
// (q [B, T, Hq, Dh], k_cache and v_cache [B, Hkv, L, Dh] float or [B, Hkv, L,
// Dh + 4] int8 rows, topk_indices [B, T, K] int32, start_pos (int32, one
// value)) -> out [B, T, Hq, Dh]; or, the write form, with k_new and v_new
// [B, T, Hkv, Dh] after them -> (out, k_cache', v_cache'), the caches then
// in-place states (IsInPlaceDsaState). Attribute scale (Dh^-1/2).
struct DsaSparseAttentionOp {
  DsaSparseAttentionPluginParams params;
  nvinfer1::DataType cache_type = nvinfer1::DataType::kFLOAT;
  // True when read-only multi-head caches arrive in token-major
  // [B, L, Hkv, Dh] layout and must be transposed to [B, Hkv, L, Dh].
  bool transpose_cache = false;
};

static std::optional<DsaSparseAttentionOp> ParseDsaSparseAttention(
    const Op& op) {
  const auto& in = op.Inputs();
  const bool write = in.size() == 7;
  if ((in.size() != 5 && !write) || op.Outputs().size() != (write ? 3 : 1)) {
    return std::nullopt;
  }
  DsaSparseAttentionOp result;
  auto& p = result.params;
  p.has_write = write;
  nvinfer1::PluginTensorDesc descs[7];
  if (!IsGdpWrDsaActivation(in[0]) ||
      !GdpWrDsaDesc(in[0], nvinfer1::DataType::kFLOAT, &descs[0]) ||
      descs[0].dims.nbDims != 4) {
    return std::nullopt;
  }
  p.scale = 1.0f / std::sqrt(static_cast<float>(descs[0].dims.d[3]));
  int64_t attr_kv_heads = -1;
  if (const auto options = GdpWrDsaOptions(op); options.has_value()) {
    const auto& map = options->attributes_map.value();
    if (!map["scale"].IsNull()) p.scale = map["scale"].AsFloat();
    if (!map["n_kv_heads"].IsNull()) attr_kv_heads = map["n_kv_heads"].AsInt64();
  }
  const auto cache_type = DsaCacheType(in[1]);
  if (!cache_type.has_value() || DsaCacheType(in[2]) != cache_type ||
      !GdpWrDsaDesc(in[1], *cache_type, &descs[1]) ||
      !GdpWrDsaDesc(in[2], *cache_type, &descs[2])) {
    return std::nullopt;
  }
  result.cache_type = *cache_type;
  if (!write && descs[1].dims.nbDims == 4 && descs[2].dims.nbDims == 4 &&
      descs[1].dims.d[1] == descs[2].dims.d[1] &&
      descs[1].dims.d[2] == descs[2].dims.d[2]) {
    const int64_t d1 = descs[1].dims.d[1];
    const int64_t d2 = descs[1].dims.d[2];
    const int64_t q_heads = descs[0].dims.d[2];
    const bool matches_token_major =
        (attr_kv_heads > 0 && d2 == attr_kv_heads && d1 != attr_kv_heads) ||
        (attr_kv_heads <= 0 && d2 == 1 && d1 > 1 && (q_heads % d1 != 0));
    if (matches_token_major) {
      if (d2 == 1) {
        // MQA [B, L, 1, Dh] has identical byte layout to [B, 1, L, Dh]; pass
        // straight through so Myelin does not materialize a full-cache copy.
        p.cache_token_major = true;
      } else {
        result.transpose_cache = true;
        std::swap(descs[1].dims.d[1], descs[1].dims.d[2]);
        std::swap(descs[2].dims.d[1], descs[2].dims.d[2]);
      }
    }
  }
  if (in[3].ElementType() != litert::ElementType::Int32 ||
      !GdpWrDsaDesc(in[3], nvinfer1::DataType::kINT32, &descs[3]) ||
      !IsGdpWrDsaScalar(in[4]) ||
      !GdpWrDsaDesc(in[4], nvinfer1::DataType::kINT32, &descs[4])) {
    return std::nullopt;
  }
  if (write) {
    for (int i = 5; i < 7; ++i) {
      if (!IsGdpWrDsaActivation(in[i]) ||
          !GdpWrDsaDesc(in[i], nvinfer1::DataType::kFLOAT, &descs[i]) ||
          !IsInPlaceDsaState(in[i - 4], op.Outputs()[i - 4]) ||
          !GdpWrDsaSameShape(in[i - 4], op.Outputs()[i - 4])) {
        return std::nullopt;
      }
    }
  }
  LiteRtNvidiaDsaAttentionParams launch;
  if (!DsaSparseAttentionPluginResolve(p, descs,
                                       static_cast<int32_t>(in.size()),
                                       &launch) ||
      !IsFloatLike(op.Outputs()[0].ElementType()) ||
      !GdpWrDsaSameShape(in[0], op.Outputs()[0])) {
    return std::nullopt;
  }
  return result;
}

// --- odml.clamped_relu_square ---
// x -> out of x's shape. Attribute limit (16).
struct ClampedReluSquareOp {
  float limit = 16.0f;
};

static std::optional<ClampedReluSquareOp> ParseClampedReluSquare(
    const Op& op) {
  if (op.Inputs().size() != 1 || op.Outputs().size() != 1) return std::nullopt;
  ClampedReluSquareOp result;
  if (const auto options = GdpWrDsaOptions(op); options.has_value()) {
    const auto& map = options->attributes_map.value();
    if (!map["limit"].IsNull()) {
      result.limit = map["limit"].AsFloat();
    } else if (!map["clamp_scale"].IsNull()) {
      result.limit = map["clamp_scale"].AsFloat();
    }
  }
  nvinfer1::Dims dims;
  if (!std::isfinite(result.limit) || !IsGdpWrDsaActivation(op.Inputs()[0]) ||
      !GdpWrDsaDims(op.Inputs()[0], &dims) || dims.nbDims < 1 ||
      !IsFloatLike(op.Outputs()[0].ElementType()) ||
      !GdpWrDsaSameShape(op.Inputs()[0], op.Outputs()[0])) {
    return std::nullopt;
  }
  return result;
}

// --- The lowerings. ---

Expected<void> LowerGdpWrDsaComposite(const Op& op, const std::string& name) {
  if (name == "odml.gdp3_block") return LowerCompositeGdp3Block(op);
  if (name == "odml.wide_residual_read") {
    return LowerCompositeWideResidualRead(op);
  }
  if (name == "odml.wide_residual_write") {
    return LowerCompositeWideResidualWrite(op);
  }
  if (name == "odml.dsa_indexer") return LowerCompositeDsaIndexer(op);
  if (name == "odml.dsa_sparse_attention") {
    return LowerCompositeDsaSparseAttention(op);
  }
  if (name == "odml.clamped_relu_square") {
    return LowerCompositeClampedReluSquare(op);
  }
  return Error(kLiteRtStatusErrorUnsupported,
               "Unsupported composite op during lowering");
}

// An activation input of a plugin: the tensor as the network holds it, in
// FP32 when that is no type the plugins take.
Expected<nvinfer1::ITensor*> GetGdpWrDsaActivation(const Tensor& tensor) {
  LITERT_ASSIGN_OR_RETURN(auto* value, GetTensor(tensor));
  const nvinfer1::DataType type = value->getType();
  if (type == nvinfer1::DataType::kFLOAT || type == nvinfer1::DataType::kHALF ||
      type == nvinfer1::DataType::kBF16) {
    return value;
  }
  return AddCastTensor(value, nvinfer1::DataType::kFLOAT);
}

// A constant of a plugin in FP32, from the model's bytes (not through
// GetTensor, which rounds constants to the activation type).
Expected<nvinfer1::ITensor*> AddGdpWrDsaConstant(
    const Tensor& tensor, std::initializer_list<int64_t> shape,
    const std::string& name) {
  nvinfer1::Dims dims{};
  int64_t count = 1;
  for (const int64_t dim : shape) {
    dims.d[dims.nbDims++] = dim;
    count *= dim;
  }
  const auto values = GdpWrDsaConstant(tensor, count);
  if (!values.has_value()) {
    return Error(kLiteRtStatusErrorUnsupported,
                 "A constant is not FP32 or FP16 of the expected size");
  }
  return AddFloatConstant(*values, dims,
                          name + std::to_string(tensor.TensorIndex()),
                          nvinfer1::DataType::kFLOAT);
}

// The INT32 scalar a plugin reads on the device.
Expected<nvinfer1::ITensor*> GetGdpWrDsaScalar(const Tensor& tensor) {
  LITERT_ASSIGN_OR_RETURN(auto* value, GetTensor(tensor));
  return AddCastTensor(value, nvinfer1::DataType::kINT32);
}

// A cache a DSA plugin updates in place: the network input itself, in the
// model's type.
Expected<nvinfer1::ITensor*> GetDsaStateInput(const Tensor& cache,
                                              nvinfer1::DataType type) {
  const auto raw = raw_input_map_.find(cache.Get());
  if (raw == raw_input_map_.end() || raw->second == nullptr ||
      raw->second->getType() != type) {
    return Error(kLiteRtStatusErrorUnsupported,
                 "A DSA cache is not a network input of the model's type");
  }
  return raw->second;
}

Expected<void> LowerCompositeGdp3Block(const Op& op) {
  const auto parsed = ParseGdp3Block(op);
  if (!parsed.has_value()) {
    return Error(kLiteRtStatusErrorUnsupported,
                 "Unsupported gdp3_block composite");
  }
  const auto& p = parsed->params;
  const auto& in = op.Inputs();
  std::vector<nvinfer1::ITensor*> inputs;
  // The activations in conv_out's type.
  LITERT_ASSIGN_OR_RETURN(auto* conv, GetGdpWrDsaActivation(in[0]));
  inputs.push_back(conv);
  for (int i : {1, 2, 3}) {
    LITERT_ASSIGN_OR_RETURN(auto* tensor, GetTensor(in[i]));
    LITERT_ASSIGN_OR_RETURN(tensor, AddCastTensor(tensor, conv->getType()));
    inputs.push_back(tensor);
  }
  const int64_t heads = p.heads;
  LITERT_ASSIGN_OR_RETURN(
      auto* a_neg_exp,
      AddGdpWrDsaConstant(in[4], {heads}, "cuda_gdp3_block_a_neg_exp_"));
  LITERT_ASSIGN_OR_RETURN(
      auto* dt_bias,
      AddGdpWrDsaConstant(in[5], {heads}, "cuda_gdp3_block_dt_bias_"));
  LITERT_ASSIGN_OR_RETURN(
      auto* o_norm, AddGdpWrDsaConstant(in[6], {heads * p.value_dim},
                                        "cuda_gdp3_block_o_norm_"));
  inputs.push_back(a_neg_exp);
  inputs.push_back(dt_bias);
  inputs.push_back(o_norm);
  nvinfer1::ITensor* state = nullptr;
  if (parsed->in_place || in[7].IsSubgraphInput()) {
    LITERT_ASSIGN_OR_RETURN(state, GetFp32StateInput(in[7]));
  } else {
    const auto raw = raw_output_map_.find(in[7].Get());
    if (raw == raw_output_map_.end() || raw->second == nullptr ||
        raw->second->getType() != nvinfer1::DataType::kFLOAT) {
      return Error(kLiteRtStatusErrorUnsupported,
                   "Chained gdp3_block state is not an FP32 plugin output");
    }
    state = raw->second;
  }
  inputs.push_back(state);
  if (p.has_valid_len) {
    LITERT_ASSIGN_OR_RETURN(auto* valid_len, GetGdpWrDsaScalar(in[8]));
    inputs.push_back(valid_len);
  }
  TrtPtr<nvinfer1::IPluginV3> plugin(CreateGdp3BlockPlugin(p));
  if (!plugin) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Failed to create the gdp3_block plugin");
  }
  auto* layer = tensorrt_rtx_1_5_0_99::AddPluginV3(
      *network_, inputs.data(), static_cast<int32_t>(inputs.size()), *plugin);
  if (layer == nullptr || layer->getOutput(0) == nullptr ||
      layer->getOutput(1) == nullptr) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Failed to add the gdp3_block plugin layer");
  }
  const std::string name =
      "cuda_gdp3_block_" + std::to_string(in[7].TensorIndex());
  layer->setName(KeepName(UniqueName(name)));
  owned_plugins_.push_back(std::move(plugin));
  LITERT_LOG(LITERT_INFO,
             "NVIDIA TensorRT-RTX gdp3 block: %d heads of %d keys and %d "
             "values, %d updates a token%s%s",
             p.heads, p.key_dim, p.value_dim, p.householder,
             p.has_valid_len ? ", valid length" : "",
             parsed->in_place ? "" : ", chained");
  if (parsed->in_place) {
    return SetStatefulPluginOutputs(op, in[7], state, layer, name);
  }
  for (int o = 0; o < 2; ++o) {
    layer->getOutput(o)->setName(
        KeepName(UniqueName(name + "_" + std::to_string(o))));
  }
  raw_output_map_[op.Outputs()[1].Get()] = layer->getOutput(1);
  LITERT_RETURN_IF_ERROR(
      SetOutputTensor(op.Outputs()[0], layer->getOutput(0)));
  return SetOutputTensor(op.Outputs()[1], layer->getOutput(1));
}

Expected<void> LowerCompositeWideResidualRead(const Op& op) {
  const auto parsed = ParseWideResidualRead(op);
  if (!parsed.has_value()) {
    return Error(kLiteRtStatusErrorUnsupported,
                 "Unsupported wide_residual_read composite");
  }
  const auto& p = parsed->params;
  const auto& in = op.Inputs();
  LITERT_ASSIGN_OR_RETURN(auto* streams, GetGdpWrDsaActivation(in[0]));
  LITERT_ASSIGN_OR_RETURN(
      auto* norm_w, AddGdpWrDsaConstant(in[2], {static_cast<int64_t>(p.dim)},
                                        "cuda_wide_residual_norm_w_"));
  TrtPtr<nvinfer1::IPluginV3> plugin(CreateWideResidualReadPlugin(p));
  if (!plugin) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Failed to create the wide_residual_read plugin");
  }
  nvinfer1::ITensor* inputs[] = {streams, norm_w};
  auto* layer =
      tensorrt_rtx_1_5_0_99::AddPluginV3(*network_, inputs, 2, *plugin);
  if (layer == nullptr || layer->getOutput(0) == nullptr) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Failed to add the wide_residual_read plugin layer");
  }
  const std::string name = "cuda_wide_residual_read_" +
                           std::to_string(op.Outputs()[0].TensorIndex());
  layer->setName(KeepName(UniqueName(name)));
  layer->getOutput(0)->setName(KeepName(UniqueName(name + "_0")));
  owned_plugins_.push_back(std::move(plugin));
  LITERT_LOG(LITERT_INFO,
             "NVIDIA TensorRT-RTX wide residual read: %d streams of %d",
             p.streams, p.dim);
  return SetOutputTensor(op.Outputs()[0], layer->getOutput(0));
}

Expected<void> LowerCompositeWideResidualWrite(const Op& op) {
  const auto parsed = ParseWideResidualWrite(op);
  if (!parsed.has_value()) {
    return Error(kLiteRtStatusErrorUnsupported,
                 "Unsupported wide_residual_write composite");
  }
  const auto& p = parsed->params;
  const auto& in = op.Inputs();
  LITERT_ASSIGN_OR_RETURN(auto* streams, GetGdpWrDsaActivation(in[0]));
  LITERT_ASSIGN_OR_RETURN(auto* update, GetTensor(in[1]));
  LITERT_ASSIGN_OR_RETURN(update, AddCastTensor(update, streams->getType()));
  TrtPtr<nvinfer1::IPluginV3> plugin(CreateWideResidualWritePlugin(p));
  if (!plugin) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Failed to create the wide_residual_write plugin");
  }
  nvinfer1::ITensor* inputs[] = {streams, update};
  auto* layer =
      tensorrt_rtx_1_5_0_99::AddPluginV3(*network_, inputs, 2, *plugin);
  if (layer == nullptr || layer->getOutput(0) == nullptr) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Failed to add the wide_residual_write plugin layer");
  }
  const std::string name = "cuda_wide_residual_write_" +
                           std::to_string(op.Outputs()[0].TensorIndex());
  layer->setName(KeepName(UniqueName(name)));
  layer->getOutput(0)->setName(KeepName(UniqueName(name + "_0")));
  owned_plugins_.push_back(std::move(plugin));
  LITERT_LOG(LITERT_INFO,
             "NVIDIA TensorRT-RTX wide residual write: %d streams of %d",
             p.streams, p.dim);
  return SetOutputTensor(op.Outputs()[0], layer->getOutput(0));
}

Expected<void> LowerCompositeDsaIndexer(const Op& op) {
  const auto parsed = ParseDsaIndexer(op);
  if (!parsed.has_value()) {
    return Error(kLiteRtStatusErrorUnsupported,
                 "Unsupported dsa_indexer composite");
  }
  const auto& p = parsed->params;
  const auto& in = op.Inputs();
  // The activations in q_idx's type.
  const int q_idx = parsed->x_first ? 1 : 0;
  const int k_idx = parsed->x_first ? 2 : 1;
  const int x_idx = parsed->x_first ? 0 : 2;
  LITERT_ASSIGN_OR_RETURN(auto* q, GetGdpWrDsaActivation(in[q_idx]));
  LITERT_ASSIGN_OR_RETURN(auto* k_new, GetTensor(in[k_idx]));
  LITERT_ASSIGN_OR_RETURN(k_new, AddCastTensor(k_new, q->getType()));
  LITERT_ASSIGN_OR_RETURN(auto* x, GetTensor(in[x_idx]));
  LITERT_ASSIGN_OR_RETURN(x, AddCastTensor(x, q->getType()));
  LITERT_ASSIGN_OR_RETURN(
      auto* proj,
      AddGdpWrDsaConstant(in[3], {parsed->index_heads, parsed->model_dim},
                          "cuda_dsa_indexer_weights_proj_"));
  LITERT_ASSIGN_OR_RETURN(
      auto* norm_w, AddGdpWrDsaConstant(in[4], {parsed->index_dim},
                                        "cuda_dsa_indexer_k_norm_w_"));
  LITERT_ASSIGN_OR_RETURN(
      auto* norm_b, AddGdpWrDsaConstant(in[5], {parsed->index_dim},
                                        "cuda_dsa_indexer_k_norm_b_"));
  LITERT_ASSIGN_OR_RETURN(auto* cache,
                          GetDsaStateInput(in[6], parsed->cache_type));
  LITERT_ASSIGN_OR_RETURN(auto* start_pos, GetGdpWrDsaScalar(in[7]));
  TrtPtr<nvinfer1::IPluginV3> plugin(CreateDsaIndexerPlugin(p));
  if (!plugin) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Failed to create the dsa_indexer plugin");
  }
  nvinfer1::ITensor* inputs[] = {q,      k_new,  x,     proj,
                                 norm_w, norm_b, cache, start_pos};
  auto* layer =
      tensorrt_rtx_1_5_0_99::AddPluginV3(*network_, inputs, 8, *plugin);
  if (layer == nullptr || layer->getOutput(0) == nullptr ||
      layer->getOutput(1) == nullptr) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Failed to add the dsa_indexer plugin layer");
  }
  const std::string name =
      "cuda_dsa_indexer_" + std::to_string(in[6].TensorIndex());
  layer->setName(KeepName(UniqueName(name)));
  owned_plugins_.push_back(std::move(plugin));
  for (int o = 0; o < 2; ++o) {
    layer->getOutput(o)->setName(
        KeepName(UniqueName(name + "_" + std::to_string(o))));
  }
  LITERT_LOG(LITERT_INFO,
             "NVIDIA TensorRT-RTX DSA indexer: %d heads of %d, top %d, %s "
             "cache",
             static_cast<int>(parsed->index_heads),
             static_cast<int>(parsed->index_dim), p.topk,
             parsed->cache_type == nvinfer1::DataType::kINT8 ? "int8 rows"
                                                             : "float");
  // The cache leaves the network in the model's type, updated in place.
  raw_output_map_[op.Outputs()[1].Get()] = layer->getOutput(1);
  NoteInPlaceState(in[6], cache, op.Outputs()[1], layer->getOutput(1));
  LITERT_RETURN_IF_ERROR(
      SetOutputTensor(op.Outputs()[0], layer->getOutput(0)));
  return SetOutputTensor(op.Outputs()[1], layer->getOutput(1));
}

// Prefer the raw cache before any narrowing to the activation type. Otherwise
// keep the network's representation until both cache types are known.
Expected<nvinfer1::ITensor*> GetDsaCacheRead(const Tensor& cache,
                                             nvinfer1::DataType type) {
  for (const auto* map : {&raw_output_map_, &raw_input_map_}) {
    const auto raw = map->find(cache.Get());
    if (raw != map->end() && raw->second != nullptr &&
        raw->second->getType() == type) {
      return raw->second;
    }
  }
  if (type == nvinfer1::DataType::kINT8) {
    return Error(kLiteRtStatusErrorUnsupported,
                 "A DSA cache of INT8 rows has no raw form in the network");
  }
  return GetTensor(cache);
}

Expected<void> LowerCompositeDsaSparseAttention(const Op& op) {
  const auto parsed = ParseDsaSparseAttention(op);
  if (!parsed.has_value()) {
    return Error(kLiteRtStatusErrorUnsupported,
                 "Unsupported dsa_sparse_attention composite");
  }
  const auto& p = parsed->params;
  const auto& in = op.Inputs();
  std::vector<nvinfer1::ITensor*> inputs;
  LITERT_ASSIGN_OR_RETURN(auto* q, GetGdpWrDsaActivation(in[0]));
  inputs.push_back(q);
  nvinfer1::ITensor* caches[2] = {nullptr, nullptr};
  for (int i = 0; i < 2; ++i) {
    if (p.has_write) {
      LITERT_ASSIGN_OR_RETURN(
          caches[i], GetDsaStateInput(in[1 + i], parsed->cache_type));
    } else {
      LITERT_ASSIGN_OR_RETURN(caches[i],
                              GetDsaCacheRead(in[1 + i], parsed->cache_type));
    }
  }
  const auto key_type = caches[0]->getType();
  const auto value_type = caches[1]->getType();
  const auto read_type = DsaSparseAttentionReadType(parsed->cache_type,
                                                     key_type, value_type);
  for (int i = 0; i < 2; ++i) {
    if (!p.has_write) {
      if (caches[i]->getType() != read_type) {
        LITERT_ASSIGN_OR_RETURN(caches[i], AddCastTensor(caches[i], read_type));
      }
      if (parsed->transpose_cache) {
        auto* shuf = network_->addShuffle(*caches[i]);
        if (shuf == nullptr || shuf->getOutput(0) == nullptr) {
          return Error(kLiteRtStatusErrorCompilation,
                       "Failed to transpose DSA cache");
        }
        shuf->setFirstTranspose(nvinfer1::Permutation{0, 2, 1, 3});
        caches[i] = shuf->getOutput(0);
      }
    }
    inputs.push_back(caches[i]);
  }
  LITERT_ASSIGN_OR_RETURN(auto* indices, GetTensor(in[3]));
  LITERT_ASSIGN_OR_RETURN(
      indices, AddCastTensor(indices, nvinfer1::DataType::kINT32));
  inputs.push_back(indices);
  LITERT_ASSIGN_OR_RETURN(auto* start_pos, GetGdpWrDsaScalar(in[4]));
  inputs.push_back(start_pos);
  if (p.has_write) {
    for (int i : {5, 6}) {
      LITERT_ASSIGN_OR_RETURN(auto* tensor, GetTensor(in[i]));
      LITERT_ASSIGN_OR_RETURN(tensor, AddCastTensor(tensor, q->getType()));
      inputs.push_back(tensor);
    }
  }
  TrtPtr<nvinfer1::IPluginV3> plugin(CreateDsaSparseAttentionPlugin(p));
  if (!plugin) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Failed to create the dsa_sparse_attention plugin");
  }
  auto* layer = tensorrt_rtx_1_5_0_99::AddPluginV3(
      *network_, inputs.data(), static_cast<int32_t>(inputs.size()), *plugin);
  const int outputs = p.has_write ? 3 : 1;
  if (layer == nullptr) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Failed to add the dsa_sparse_attention plugin layer");
  }
  for (int o = 0; o < outputs; ++o) {
    if (layer->getOutput(o) == nullptr) {
      return Error(kLiteRtStatusErrorCompilation,
                   "The dsa_sparse_attention plugin layer lacks an output");
    }
  }
  const std::string name = "cuda_dsa_sparse_attention_" +
                           std::to_string(op.Outputs()[0].TensorIndex());
  layer->setName(KeepName(UniqueName(name)));
  owned_plugins_.push_back(std::move(plugin));
  for (int o = 0; o < outputs; ++o) {
    layer->getOutput(o)->setName(
        KeepName(UniqueName(name + "_" + std::to_string(o))));
  }
  const auto type_name = [](nvinfer1::DataType type) {
    switch (type) {
      case nvinfer1::DataType::kFLOAT:
        return "FP32";
      case nvinfer1::DataType::kHALF:
        return "FP16";
      case nvinfer1::DataType::kBF16:
        return "BF16";
      case nvinfer1::DataType::kINT8:
        return "INT8 rows";
      default:
        return "other";
    }
  };
  LITERT_LOG(LITERT_INFO,
             "NVIDIA TensorRT-RTX DSA sparse attention: %s caches, %s%s, "
             "network K=%s V=%s",
             type_name(caches[0]->getType()),
             p.has_write ? "written in place" : "read only",
             p.cache_token_major ? " (token-major)" : "",
             type_name(key_type), type_name(value_type));
  // The write form's caches leave the network in the model's type, updated
  // in place.
  for (int o = 1; o < outputs; ++o) {
    raw_output_map_[op.Outputs()[o].Get()] = layer->getOutput(o);
    NoteInPlaceState(in[o], caches[o - 1], op.Outputs()[o],
                     layer->getOutput(o));
  }
  for (int o = 0; o < outputs; ++o) {
    LITERT_RETURN_IF_ERROR(
        SetOutputTensor(op.Outputs()[o], layer->getOutput(o)));
  }
  return {};
}

// LITERT_NVIDIA_TENSORRT_CLAMPED_RELU_SCALED_TANH=0 decomposes the scaled
// tanh into a product, a tanh and a product.
Expected<void> LowerCompositeClampedReluSquare(const Op& op) {
  const auto parsed = ParseClampedReluSquare(op);
  if (!parsed.has_value()) {
    return Error(kLiteRtStatusErrorUnsupported,
                 "Unsupported clamped_relu_square composite");
  }
  LITERT_ASSIGN_OR_RETURN(auto* x, GetGdpWrDsaActivation(op.Inputs()[0]));
  clamped_relu_square_plans_.push_back(
      std::make_unique<clamped_relu_square::Plan>(
          clamped_relu_square::MakePlan(
              parsed->limit, x->getType() == nvinfer1::DataType::kHALF,
              EnvEnabled("LITERT_NVIDIA_TENSORRT_CLAMPED_RELU_SCALED_TANH",
                         /*default_value=*/true))));
  nvinfer1::ITensor* out = clamped_relu_square::AddLayers(
      *network_, *x, *clamped_relu_square_plans_.back());
  if (out == nullptr) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Failed to add the clamped_relu_square layers");
  }
  return SetOutputTensor(op.Outputs()[0], out);
}
