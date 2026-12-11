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
// includes this file inside the class: the lowering of the
// odml.rotated_linear composite (rotated_linear_op.h) to TensorRT layers and
// the builder's weight-only products.
//
//   x [.., I] -> y [.., O], with rows the product of x's other dimensions
//   1. xf [rows, I] in FP32; with a rotation, as X [rows, m, d]:
//        X <- X RdT           RdT [1, d, d] the transposed rot_d
//        X <- Rm X            Rm [1, m, m], with rot_m
//   2. the activation a [rows, I] the product reads and the scale p of its
//      sum:
//        none            a = x_rot
//        static_int8     a = clip(round(x_rot / in_scale)), p = in_scale
//        dynamic_int8    a = q - zero_point and p = scale of each row's own
//                        range (AddRotatedLinearDynamicInt8), or as none in
//                        the float form
//      In the reference form of dynamic_int8 the rows that enter each
//      rotation product are quantized the same way first.
//   3. the product with the weight's codes, [rows, O]: the CUDA GEMV or GEMM
//      where LowerFullyConnected would use them, else TensorRT's layers
//   4. in FP32: * p, + 0.5 * scale * sum(x_rot) for a centered weight (or the
//      residual 0.5 * scale * (sum(x_rot) - p * sum(carried)) when a widened
//      INT2 prefill GEMM already accumulated centered 2q + 1 codes at s / 2),
//      + bias, and the symmetric INT8 round trip of out_scale
//
// Quantized activations enter the product as integers of at most 255, which
// the 16-bit types of the engine's activations hold exactly, and their scale
// multiplies the sum: the type that carries the activations does not round
// them. Everything between x and the product, and after it, is FP32.
//
// Composites that read the same x through the same rotation and activation
// quantization share steps 1 and 2 (a model exports one linear as several
// composites whose results it concatenates), and rotation factors with the
// same values are one constant.

private:
// What the composites of the partition were (rotated_linear_op.h).
RotatedLinearCounts rotated_linear_counts_;

// The rotated and quantized activations of a composite, shared by the
// composites with the same key.
struct RotatedLinearActivation {
  // [rows, I]: what the product reads. Reals in the type of the graph's
  // activations when nothing was computed on them, else FP32.
  nvinfer1::ITensor* product_input = nullptr;
  // `product_input` in BF16, for the CUDA kernels: null until one reads it.
  nvinfer1::ITensor* carried = nullptr;
  // FP32 [rows, 1] or [1, 1]: the scale of the product's sum, or null.
  nvinfer1::ITensor* scale = nullptr;
  // FP32 [rows, I]: the float rotated x, null until something needs it.
  nvinfer1::ITensor* rotated = nullptr;
  // FP32 [rows, 1]: the sum of each row of `rotated`, null until a centered
  // weight needs it.
  nvinfer1::ITensor* row_sum = nullptr;
  // FP32 [rows, 1]: the sum of each row of `carried` (multiplied by `scale`
  // when `scale` is set), null until a centered widened INT2 GEMM needs it.
  nvinfer1::ITensor* carried_sum = nullptr;
};
// By x, the rotation constants (indexes into rotated_linear_rotations_, -1
// without), act_quant and the bits of in_scale.
using RotatedLinearActivationKey =
    std::tuple<LiteRtTensor, int, int, int, uint32_t>;
std::map<RotatedLinearActivationKey, RotatedLinearActivation>
    rotated_linear_activations_;

// A rotation factor as an FP32 constant: [1, n, n] (transposed for rot_d)
// for TensorRT matmul lowering, or [n, n] (untransposed row-major) for the
// fused prologue plugin.
struct RotatedLinearRotation {
  bool transposed = false;
  int32_t rank = 3;
  std::vector<float> values;
  nvinfer1::ITensor* constant = nullptr;
};
std::vector<RotatedLinearRotation> rotated_linear_rotations_;

// The FP32 constants of one value, by the bits of the value and the rank.
std::map<std::pair<uint32_t, int>, nvinfer1::ITensor*> rotated_linear_scalars_;

// Centered-INT2 consumers of a prologue activation key, discovered by
// FindRotatedLinearRowSumKeys(subgraph) before lowering so an earlier
// non-centered sibling sharing the same activation emits `row_sum`.
struct RotatedLinearRowSumNeed {
  int act_quant = 0;
  uint32_t in_scale_bits = 0;
  std::vector<float> rot_d;
  std::vector<float> rot_m;
};
std::map<LiteRtTensor, std::vector<RotatedLinearRowSumNeed>>
    rotated_linear_row_sum_needs_;

bool SameFloatVectorBits(const std::vector<float>& a,
                         const std::vector<float>& b) const {
  return a.size() == b.size() &&
         (a.empty() ||
          std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

bool NeedRotatedLinearPrologueRowSum(LiteRtTensor x_tensor, int rot_d,
                                     int rot_m, int act_quant,
                                     uint32_t in_scale_bits) const {
  auto it = rotated_linear_row_sum_needs_.find(x_tensor);
  if (it == rotated_linear_row_sum_needs_.end()) {
    return false;
  }
  const std::vector<float> empty;
  const std::vector<float>& rd =
      rot_d >= 0 ? rotated_linear_rotations_[rot_d].values : empty;
  const std::vector<float>& rm =
      rot_m >= 0 ? rotated_linear_rotations_[rot_m].values : empty;
  for (const auto& need : it->second) {
    if (need.act_quant == act_quant && need.in_scale_bits == in_scale_bits &&
        SameFloatVectorBits(need.rot_d, rd) &&
        SameFloatVectorBits(need.rot_m, rm)) {
      return true;
    }
  }
  return false;
}

Expected<nvinfer1::ITensor*> RotatedLinearCheck(nvinfer1::ILayer* layer) {
  if (layer == nullptr || layer->getOutput(0) == nullptr) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Failed to add a TensorRT layer of odml.rotated_linear");
  }
  return layer->getOutput(0);
}

// An FP32 constant of one value with `rank` dimensions of 1: one per value
// and rank in a partition.
Expected<nvinfer1::ITensor*> RotatedLinearScalar(float value, int rank) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  nvinfer1::ITensor*& scalar = rotated_linear_scalars_[{bits, rank}];
  if (scalar != nullptr) {
    return scalar;
  }
  nvinfer1::Dims dims{};
  dims.nbDims = rank;
  for (int i = 0; i < rank; ++i) {
    dims.d[i] = 1;
  }
  LITERT_ASSIGN_OR_RETURN(scalar,
                          AddFloatConstant(absl::MakeConstSpan(&value, 1), dims,
                                           "rotated_linear_scalar"));
  return scalar;
}

Expected<nvinfer1::ITensor*> RotatedLinearBinary(
    nvinfer1::ITensor* a, nvinfer1::ITensor* b,
    nvinfer1::ElementWiseOperation operation) {
  return RotatedLinearCheck(network_->addElementWise(*a, *b, operation));
}

// `a` (FP32) combined with the scalar `value`, in this order or the other.
Expected<nvinfer1::ITensor*> RotatedLinearWithScalar(
    nvinfer1::ITensor* a, float value, nvinfer1::ElementWiseOperation operation,
    bool scalar_first = false) {
  LITERT_ASSIGN_OR_RETURN(
      auto* scalar, RotatedLinearScalar(value, a->getDimensions().nbDims));
  return RotatedLinearBinary(scalar_first ? scalar : a,
                             scalar_first ? a : scalar, operation);
}

// clip(round(`a`), -128, 127): the rounding is to the nearest integer, a
// tie to the even one. Explicit float layers, which no optimizer of
// quantize and dequantize pairs can take for an identity.
Expected<nvinfer1::ITensor*> RotatedLinearRoundToInt8(nvinfer1::ITensor* a) {
  LITERT_ASSIGN_OR_RETURN(auto* rounded,
                          RotatedLinearCheck(network_->addUnary(
                              *a, nvinfer1::UnaryOperation::kROUND)));
  auto* clip =
      network_->addActivation(*rounded, nvinfer1::ActivationType::kCLIP);
  if (clip == nullptr) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Failed to add a TensorRT layer of odml.rotated_linear");
  }
  clip->setAlpha(-128.0f);
  clip->setBeta(127.0f);
  return RotatedLinearCheck(clip);
}

// The dynamic asymmetric INT8 quantization of the rows of `values` (FP32)
// along `axis`, as the hybrid FULLY_CONNECTED of TFLite quantizes its
// input, each row over its own range extended to 0:
//   rmin = min(min(row), 0), rmax = max(max(row), 0), range = rmax - rmin
//   scale = range / 255, inv = 255 / max(range, 1e-30)
//   zero_point = clip(round(-128 - rmin * inv), -128, 127)
//   q = clip(round(x * inv + zero_point), -128, 127)
// Gives the integers q - zero_point, of the shape of `values`, and the
// scale, with 1 at `axis`. A row of zeros has integers 0 and scale 0.
struct RotatedLinearQuantized {
  nvinfer1::ITensor* integers = nullptr;
  nvinfer1::ITensor* scale = nullptr;
};

Expected<RotatedLinearQuantized> AddRotatedLinearDynamicInt8(
    nvinfer1::ITensor* values, int axis) {
  using Binary = nvinfer1::ElementWiseOperation;
  LITERT_ASSIGN_OR_RETURN(
      auto* lowest, RotatedLinearCheck(network_->addReduce(
                        *values, nvinfer1::ReduceOperation::kMIN, 1u << axis,
                        /*keepDimensions=*/true)));
  LITERT_ASSIGN_OR_RETURN(
      auto* highest, RotatedLinearCheck(network_->addReduce(
                         *values, nvinfer1::ReduceOperation::kMAX, 1u << axis,
                         /*keepDimensions=*/true)));
  LITERT_ASSIGN_OR_RETURN(auto* rmin,
                          RotatedLinearWithScalar(lowest, 0.0f, Binary::kMIN));
  LITERT_ASSIGN_OR_RETURN(auto* rmax,
                          RotatedLinearWithScalar(highest, 0.0f, Binary::kMAX));
  LITERT_ASSIGN_OR_RETURN(auto* range,
                          RotatedLinearBinary(rmax, rmin, Binary::kSUB));
  RotatedLinearQuantized result;
  LITERT_ASSIGN_OR_RETURN(result.scale,
                          RotatedLinearWithScalar(range, 255.0f, Binary::kDIV));
  LITERT_ASSIGN_OR_RETURN(auto* floored,
                          RotatedLinearWithScalar(range, 1e-30f, Binary::kMAX));
  LITERT_ASSIGN_OR_RETURN(auto* inv,
                          RotatedLinearWithScalar(floored, 255.0f, Binary::kDIV,
                                                  /*scalar_first=*/true));
  LITERT_ASSIGN_OR_RETURN(auto* scaled_min,
                          RotatedLinearBinary(rmin, inv, Binary::kPROD));
  LITERT_ASSIGN_OR_RETURN(
      auto* raw_zero_point,
      RotatedLinearWithScalar(scaled_min, -128.0f, Binary::kSUB,
                              /*scalar_first=*/true));
  LITERT_ASSIGN_OR_RETURN(auto* zero_point,
                          RotatedLinearRoundToInt8(raw_zero_point));
  LITERT_ASSIGN_OR_RETURN(auto* scaled,
                          RotatedLinearBinary(values, inv, Binary::kPROD));
  LITERT_ASSIGN_OR_RETURN(
      auto* shifted, RotatedLinearBinary(scaled, zero_point, Binary::kSUM));
  LITERT_ASSIGN_OR_RETURN(auto* codes, RotatedLinearRoundToInt8(shifted));
  LITERT_ASSIGN_OR_RETURN(result.integers,
                          RotatedLinearBinary(codes, zero_point, Binary::kSUB));
  return result;
}

// The index in rotated_linear_rotations_ of the rotation factor `factor`
// [n, n], dequantized on the host, as an FP32 constant: [1, n, n] for
// TensorRT matmul lowering (transposed for rot_d so X RdT multiplies along the
// last dimension, untransposed for rot_m so Rm X multiplies along the one
// before), or [n, n] (untransposed row-major) for the fused prologue plugin.
// Factors of the same values, orientation, and rank share one constant.
Expected<int> RotatedLinearRotationConstant(const Tensor& factor, int32_t n,
                                            bool transposed, int32_t rank = 3) {
  std::vector<float> values;
  if (!RotatedLinearConstantValues(factor, n, n, &values)) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Cannot read a rotation factor of odml.rotated_linear");
  }
  if (transposed) {
    for (int32_t r = 0; r < n; ++r) {
      for (int32_t c = r + 1; c < n; ++c) {
        std::swap(values[static_cast<size_t>(r) * n + c],
                  values[static_cast<size_t>(c) * n + r]);
      }
    }
  }
  for (size_t i = 0; i < rotated_linear_rotations_.size(); ++i) {
    const auto& known = rotated_linear_rotations_[i];
    if (known.transposed == transposed && known.rank == rank &&
        known.values.size() == values.size() &&
        std::memcmp(known.values.data(), values.data(),
                    values.size() * sizeof(float)) == 0) {
      return static_cast<int>(i);
    }
  }
  nvinfer1::Dims dims{};
  if (rank == 2) {
    dims.nbDims = 2;
    dims.d[0] = n;
    dims.d[1] = n;
  } else {
    dims.nbDims = 3;
    dims.d[0] = 1;
    dims.d[1] = n;
    dims.d[2] = n;
  }
  RotatedLinearRotation rotation;
  rotation.transposed = transposed;
  rotation.rank = rank;
  const char* const_name = rank == 2 ? "rotated_linear_prologue_rot"
                                     : (transposed ? "rotated_linear_rot_d"
                                                   : "rotated_linear_rot_m");
  LITERT_ASSIGN_OR_RETURN(
      rotation.constant,
      AddFloatConstant(absl::MakeConstSpan(values), dims, const_name));
  rotation.values = std::move(values);
  rotated_linear_rotations_.push_back(std::move(rotation));
  return static_cast<int>(rotated_linear_rotations_.size()) - 1;
}

// Whether `parsed` lowers steps 1 and 2 via LiteRtNvidiaRotatedLinearPrologue
// (emit = 0, dequantized BF16 x_hat + FP32 row_sum). Populates `*shape_out`
// when returning true. Unrotated float/none composites need no prologue;
// static_int8 and unsupported shapes stay on the TensorRT-layer path.
bool CanUseRotatedLinearPrologue(
    const RotatedLinearOp& parsed, RotatedLinearDynamicInt8 form,
    LiteRtNvidiaRotatedLinearPrologueShape* shape_out) const {
  if (!RotatedLinearPrologueEnabled() || !Fp16ActivationsEnabled() ||
      ModeFloatType() != nvinfer1::DataType::kBF16) {
    return false;
  }
  const bool has_rotation = parsed.rot_d_input >= 0;
  const bool dynamic =
      parsed.act_quant == RotatedLinearActQuant::kDynamicInt8 &&
      form != RotatedLinearDynamicInt8::kFloat;
  if (parsed.act_quant == RotatedLinearActQuant::kStaticInt8 ||
      (!has_rotation && !dynamic)) {
    return false;
  }
  int32_t quant = kLiteRtNvidiaRotatedLinearQuantNone;
  if (dynamic) {
    quant = (has_rotation && form == RotatedLinearDynamicInt8::kReference)
                ? kLiteRtNvidiaRotatedLinearQuantAll
                : kLiteRtNvidiaRotatedLinearQuantMain;
  }
  const LiteRtNvidiaRotatedLinearPrologueShape shape = {
      static_cast<int32_t>(parsed.rows),
      parsed.in_features,
      has_rotation ? parsed.rot_d : 0,
      parsed.rot_m_input >= 0 ? 1 : 0,
      quant,
      kLiteRtNvidiaRotatedLinearEmitDequantized};
  if (!LiteRtNvidiaRotatedLinearPrologueSupports(&shape)) {
    return false;
  }
  *shape_out = shape;
  return true;
}

// Pre-scans `subgraph` for centered-INT2 odml.rotated_linear ops eligible for
// the prologue plugin so that any earlier sibling sharing the same activation
// key declares `row_sum`, while non-centered prologues emit only `activation`
// (zero dead plugin outputs).
void FindRotatedLinearRowSumKeys(const Subgraph& subgraph) {
  rotated_linear_row_sum_needs_.clear();
  const RotatedLinearSwitches& switches = RotatedLinearEnvSwitches();
  if (!switches.enabled || !RotatedLinearPrologueEnabled() ||
      !Fp16ActivationsEnabled() ||
      ModeFloatType() != nvinfer1::DataType::kBF16) {
    return;
  }
  const size_t max_float_bytes = MaxTensorRtFullyConnectedWeightBytes();
  for (const Op& op : subgraph.Ops()) {
    if (op.Code() != kLiteRtOpCodeShloComposite ||
        CompositeOpName(op) != kRotatedLinearCompositeName) {
      continue;
    }
    RotatedLinearOp parsed;
    if (ParseRotatedLinear(op, switches, &parsed, max_float_bytes) != nullptr ||
        !parsed.CenteredWeight() ||
        parsed.rows > std::numeric_limits<int32_t>::max()) {
      continue;
    }
    LiteRtNvidiaRotatedLinearPrologueShape prologue_shape = {};
    if (!CanUseRotatedLinearPrologue(parsed, switches.dynamic_int8,
                                     &prologue_shape)) {
      continue;
    }
    const auto inputs = op.Inputs();
    RotatedLinearRowSumNeed need;
    need.act_quant = static_cast<int>(parsed.act_quant);
    std::memcpy(&need.in_scale_bits, &parsed.in_scale,
                sizeof(need.in_scale_bits));
    if (parsed.rot_d_input >= 0 &&
        !RotatedLinearConstantValues(inputs[parsed.rot_d_input], parsed.rot_d,
                                     parsed.rot_d, &need.rot_d)) {
      continue;
    }
    if (parsed.rot_m_input >= 0 &&
        !RotatedLinearConstantValues(inputs[parsed.rot_m_input], parsed.rot_m,
                                     parsed.rot_m, &need.rot_m)) {
      continue;
    }
    rotated_linear_row_sum_needs_[inputs[0].Get()].push_back(std::move(need));
  }
}

// `tensor` as [rows, columns].
Expected<nvinfer1::ITensor*> RotatedLinearAsMatrix(nvinfer1::ITensor* tensor,
                                                   int64_t rows,
                                                   int32_t columns) {
  const auto dims = tensor->getDimensions();
  if (dims.nbDims == 2) {
    return tensor;
  }
  nvinfer1::Dims matrix{};
  matrix.nbDims = 2;
  matrix.d[0] = rows;
  matrix.d[1] = columns;
  return ReshapeTensor(tensor, matrix);
}

// Steps 1 and 2 for the composite `op`, or those of an earlier composite
// with the same x, rotation and activation quantization.
Expected<RotatedLinearActivation*> RotatedLinearActivationOf(
    const Op& op, const RotatedLinearOp& parsed) {
  using Binary = nvinfer1::ElementWiseOperation;
  const auto inputs = op.Inputs();
  const RotatedLinearDynamicInt8 form = RotatedLinearEnvSwitches().dynamic_int8;
  LiteRtNvidiaRotatedLinearPrologueShape prologue_shape = {};
  const bool use_prologue =
      CanUseRotatedLinearPrologue(parsed, form, &prologue_shape);
  const int32_t rot_rank = use_prologue ? 2 : 3;
  int rot_d = -1;
  int rot_m = -1;
  if (parsed.rot_d_input >= 0) {
    LITERT_ASSIGN_OR_RETURN(rot_d, RotatedLinearRotationConstant(
                                       inputs[parsed.rot_d_input], parsed.rot_d,
                                       /*transposed=*/!use_prologue, rot_rank));
  }
  if (parsed.rot_m_input >= 0) {
    LITERT_ASSIGN_OR_RETURN(rot_m, RotatedLinearRotationConstant(
                                       inputs[parsed.rot_m_input], parsed.rot_m,
                                       /*transposed=*/false, rot_rank));
  }
  uint32_t in_scale_bits = 0;
  std::memcpy(&in_scale_bits, &parsed.in_scale, sizeof(in_scale_bits));
  const RotatedLinearActivationKey key(inputs[0].Get(), rot_d, rot_m,
                                       static_cast<int>(parsed.act_quant),
                                       in_scale_bits);
  if (auto found = rotated_linear_activations_.find(key);
      found != rotated_linear_activations_.end()) {
    ++rotated_linear_counts_.memo_hits;
    return &found->second;
  }

  const int64_t rows = parsed.rows;
  const int32_t features = parsed.in_features;
  const bool dynamic =
      parsed.act_quant == RotatedLinearActQuant::kDynamicInt8 &&
      form != RotatedLinearDynamicInt8::kFloat;
  const bool quantize_rotation =
      dynamic && form == RotatedLinearDynamicInt8::kReference;
  LITERT_ASSIGN_OR_RETURN(auto* x, GetTensor(inputs[0]));
  RotatedLinearActivation activation;
  if (use_prologue) {
    LITERT_ASSIGN_OR_RETURN(auto* x_bf16,
                            AddCastTensor(x, nvinfer1::DataType::kBF16));
    LITERT_ASSIGN_OR_RETURN(auto* x_matrix,
                            RotatedLinearAsMatrix(x_bf16, rows, features));
    const bool need_row_sum =
        parsed.CenteredWeight() ||
        NeedRotatedLinearPrologueRowSum(inputs[0].Get(), rot_d, rot_m,
                                        static_cast<int>(parsed.act_quant),
                                        in_scale_bits);
    const int32_t expected_outputs = need_row_sum ? 2 : 1;
    TrtPtr<nvinfer1::IPluginV3> plugin(CreateRotatedLinearProloguePlugin(
        prologue_shape.d, prologue_shape.two_stage != 0, prologue_shape.quant,
        prologue_shape.emit, /*emit_row_scale=*/false,
        /*emit_row_sum=*/need_row_sum));
    if (!plugin) {
      return Error(kLiteRtStatusErrorCompilation,
                   "Failed to create rotated_linear prologue plugin");
    }
    std::vector<nvinfer1::ITensor*> plugin_inputs = {x_matrix};
    if (rot_d >= 0) {
      plugin_inputs.push_back(rotated_linear_rotations_[rot_d].constant);
    }
    if (rot_m >= 0) {
      plugin_inputs.push_back(rotated_linear_rotations_[rot_m].constant);
    }
    auto* layer = tensorrt_rtx_1_5_0_99::AddPluginV3(
        *network_, plugin_inputs.data(),
        static_cast<int32_t>(plugin_inputs.size()), *plugin);
    if (layer == nullptr || layer->getNbOutputs() != expected_outputs ||
        layer->getOutput(0) == nullptr ||
        (need_row_sum && layer->getOutput(1) == nullptr)) {
      return Error(kLiteRtStatusErrorCompilation,
                   "Failed to add rotated_linear prologue plugin layer");
    }
    const std::string suffix = "_" + std::to_string(inputs[0].TensorIndex());
    layer->setName(
        KeepName(UniqueName("LiteRtNvidiaRotatedLinearPrologue" + suffix)));
    layer->getOutput(0)->setName(
        KeepName(UniqueName("rotated_linear_prologue_act" + suffix)));
    if (need_row_sum) {
      layer->getOutput(1)->setName(
          KeepName(UniqueName("rotated_linear_prologue_sum" + suffix)));
    }
    owned_plugins_.push_back(std::move(plugin));
    // emit = 0 already bakes row_scale into BF16 x_hat, so downstream products
    // consume it directly and step 4 skips the row-scale multiply.
    activation.product_input = layer->getOutput(0);
    activation.carried = layer->getOutput(0);
    activation.scale = nullptr;
    activation.row_sum = need_row_sum ? layer->getOutput(1) : nullptr;
    ++rotated_linear_counts_.prologue;
  } else if (rot_d < 0 && !dynamic &&
             parsed.act_quant != RotatedLinearActQuant::kStaticInt8) {
    // Float activations as the graph has them.
    LITERT_ASSIGN_OR_RETURN(activation.product_input,
                            RotatedLinearAsMatrix(x, rows, features));
  } else {
    LITERT_ASSIGN_OR_RETURN(auto* wide,
                            AddCastTensor(x, nvinfer1::DataType::kFLOAT));
    LITERT_ASSIGN_OR_RETURN(auto* rotated,
                            RotatedLinearAsMatrix(wide, rows, features));
    if (rot_d >= 0) {
      nvinfer1::Dims blocks{};
      blocks.nbDims = 3;
      blocks.d[0] = rows;
      blocks.d[1] = parsed.rot_m;
      blocks.d[2] = parsed.rot_d;
      LITERT_ASSIGN_OR_RETURN(auto* value, ReshapeTensor(rotated, blocks));
      // Along d: X RdT.
      RotatedLinearQuantized quantized;
      if (quantize_rotation) {
        LITERT_ASSIGN_OR_RETURN(quantized,
                                AddRotatedLinearDynamicInt8(value, /*axis=*/2));
        value = quantized.integers;
      }
      LITERT_ASSIGN_OR_RETURN(value,
                              RotatedLinearCheck(network_->addMatrixMultiply(
                                  *value, nvinfer1::MatrixOperation::kNONE,
                                  *rotated_linear_rotations_[rot_d].constant,
                                  nvinfer1::MatrixOperation::kNONE)));
      if (quantize_rotation) {
        LITERT_ASSIGN_OR_RETURN(
            value, RotatedLinearBinary(value, quantized.scale, Binary::kPROD));
      }
      if (rot_m >= 0) {
        // Along m: Rm X.
        if (quantize_rotation) {
          LITERT_ASSIGN_OR_RETURN(
              quantized, AddRotatedLinearDynamicInt8(value, /*axis=*/1));
          value = quantized.integers;
        }
        LITERT_ASSIGN_OR_RETURN(value,
                                RotatedLinearCheck(network_->addMatrixMultiply(
                                    *rotated_linear_rotations_[rot_m].constant,
                                    nvinfer1::MatrixOperation::kNONE, *value,
                                    nvinfer1::MatrixOperation::kNONE)));
        if (quantize_rotation) {
          LITERT_ASSIGN_OR_RETURN(
              value,
              RotatedLinearBinary(value, quantized.scale, Binary::kPROD));
        }
      }
      LITERT_ASSIGN_OR_RETURN(rotated,
                              RotatedLinearAsMatrix(value, rows, features));
    }
    activation.rotated = rotated;
    if (parsed.act_quant == RotatedLinearActQuant::kStaticInt8) {
      // The quotient, as the composite's definition writes it.
      LITERT_ASSIGN_OR_RETURN(
          auto* scaled,
          RotatedLinearWithScalar(rotated, parsed.in_scale, Binary::kDIV));
      LITERT_ASSIGN_OR_RETURN(activation.product_input,
                              RotatedLinearRoundToInt8(scaled));
      LITERT_ASSIGN_OR_RETURN(activation.scale,
                              RotatedLinearScalar(parsed.in_scale, 2));
    } else if (dynamic) {
      LITERT_ASSIGN_OR_RETURN(auto quantized,
                              AddRotatedLinearDynamicInt8(rotated, /*axis=*/1));
      activation.product_input = quantized.integers;
      activation.scale = quantized.scale;
    } else {
      activation.product_input = rotated;
    }
  }
  return &rotated_linear_activations_.emplace(key, activation).first->second;
}

// The sum of each row of the float rotated x, FP32 [rows, 1].
Expected<nvinfer1::ITensor*> RotatedLinearRowSum(
    RotatedLinearActivation* activation) {
  if (activation->row_sum != nullptr) {
    return activation->row_sum;
  }
  if (activation->rotated == nullptr) {
    // The activations went to the product as the graph has them.
    LITERT_ASSIGN_OR_RETURN(
        activation->rotated,
        AddCastTensor(activation->product_input, nvinfer1::DataType::kFLOAT));
  }
  LITERT_ASSIGN_OR_RETURN(
      activation->row_sum,
      RotatedLinearCheck(network_->addReduce(
          *activation->rotated, nvinfer1::ReduceOperation::kSUM, 1u << 1,
          /*keepDimensions=*/true)));
  return activation->row_sum;
}

// Whether widened INT2 prefill GEMMs use centered INT4 codes (2q + 1, scale
// s / 2) so the +0.5 term accumulates inside the GEMM and step 4 adds only
// the small quantization residual. On unless =0; read per build for bisection.
static bool RotatedLinearCenteredGemmEnabled() {
  const char* value =
      std::getenv("LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_CENTERED_GEMM");
  return value == nullptr || std::strcmp(value, "0") != 0;
}

// The sum of each row of the BF16 activations the CUDA product read
// (`activation->carried`), multiplied by `activation->scale` when set,
// FP32 [rows, 1].
Expected<nvinfer1::ITensor*> RotatedLinearCarriedSum(
    RotatedLinearActivation* activation) {
  if (activation->carried_sum != nullptr) {
    return activation->carried_sum;
  }
  LITERT_ASSIGN_OR_RETURN(
      auto* carried_fp32,
      AddCastTensor(activation->carried, nvinfer1::DataType::kFLOAT));
  auto* reduce = network_->addReduce(*carried_fp32,
                                     nvinfer1::ReduceOperation::kSUM, 1u << 1,
                                     /*keepDimensions=*/true);
  LITERT_ASSIGN_OR_RETURN(auto* sum, RotatedLinearCheck(reduce));
  reduce->setName(KeepName(UniqueName("rotated_linear_carried_sum")));
  sum->setName(KeepName(UniqueName("rotated_linear_carried_sum")));
  if (activation->scale != nullptr) {
    LITERT_ASSIGN_OR_RETURN(
        sum, RotatedLinearBinary(sum, activation->scale,
                                 nvinfer1::ElementWiseOperation::kPROD));
  }
  activation->carried_sum = sum;
  return activation->carried_sum;
}

// Widens packed INT2 weights [out_features, in_features] (four signed 2-bit
// codes per byte, low bits first) to signed 4-bit nibbles (two per byte, low
// nibble first) in an engine-private constant buffer and emits the CUDA INT4
// GEMM plugin (bit_width = 4, per-channel BF16 scales). By default (when
// LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_CENTERED_GEMM != "0"), widens q in
// {-2, -1, 0, +1} to centered codes 2q + 1 in {-3, -1, +1, +3} with scales
// halved (s / 2), setting `*centered_in_product = true` so step 4 adds only
// the small residual 0.5 * s * (sum(x_rot) - scale_act * sum(carried)).
// Returns an error without adding anything to the network if the CUDA INT4
// GEMM does not support the shape.
Expected<nvinfer1::ITensor*> AddRotatedLinearWidenedInt2Gemm(
    const Tensor& weight, const RotatedLinearOp& parsed,
    nvinfer1::ITensor* activation, bool* centered_in_product) {
  *centered_in_product = false;
  if (!CudaGemmTakes(parsed.rows, parsed.in_features, /*bit_width=*/4,
                     /*scale_block=*/0)) {
    return Error(kLiteRtStatusErrorUnsupported,
                 "The CUDA INT4 GEMM does not take these rows");
  }
  const LiteRtNvidiaGemmShape shape = {static_cast<int32_t>(parsed.rows),
                                       parsed.in_features,
                                       parsed.out_features,
                                       kLiteRtNvidiaGemmGateNone,
                                       /*scale_block=*/0,
                                       /*weight_bits=*/4};
  if (!LiteRtNvidiaSubbyteGemmSupports(&shape)) {
    return Error(kLiteRtStatusErrorUnsupported,
                 "The CUDA INT4 GEMM does not support this INT2 shape");
  }
  LITERT_RETURN_IF_ERROR(ValidateSubbyteGemvActivation(
      activation, nvinfer1::DataType::kBF16, parsed.in_features,
      /*bit_width=*/4));
  const size_t num_elements = static_cast<size_t>(parsed.out_features) *
                              static_cast<size_t>(parsed.in_features);
  const auto src = weight.Weights().Bytes();
  if (num_elements % 4 != 0 || src.size() != num_elements / 4) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Unexpected INT2 weight byte count for CUDA INT4 GEMM");
  }
  const size_t widened_bytes = num_elements / 2;
  if (widened_bytes >
          static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
      LiteRtNvidiaSubbyteGemmWeightBytes(&shape) != widened_bytes) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Unexpected widened INT4 weight byte count for CUDA GEMM");
  }
  std::vector<float> scales;
  if (!RotatedLinearRowScales(weight, parsed.out_features, &scales)) {
    return Error(kLiteRtStatusErrorUnsupported,
                 "Cannot read INT2 scales for CUDA INT4 GEMM");
  }
  const bool centered = RotatedLinearCenteredGemmEnabled();
  for (float& scale : scales) {
    if (!(scale > 0.0f)) {
      return Error(kLiteRtStatusErrorUnsupported,
                   "CUDA INT4 GEMM requires positive scales");
    }
    if (centered) {
      scale *= 0.5f;
      if (!(scale > 0.0f)) {
        return Error(kLiteRtStatusErrorUnsupported,
                     "CUDA INT4 GEMM requires positive halved scales");
      }
    }
  }

  // Signed 2-bit two's-complement codes {0, 1, -2, -1}:
  //   plain:    q      in {0, 1, -2, -1} -> nibbles {0x0, 0x1, 0xE, 0xF}
  //   centered: 2q + 1 in {1, 3, -3, -1} -> nibbles {0x1, 0x3, 0xD, 0xF}
  constexpr uint8_t kPlainInt2ToInt4[4] = {0x0u, 0x1u, 0xEu, 0xFu};
  constexpr uint8_t kCenteredInt2ToInt4[4] = {0x1u, 0x3u, 0xDu, 0xFu};
  const uint8_t* const lut = centered ? kCenteredInt2ToInt4 : kPlainInt2ToInt4;
  owned_weights_.emplace_back(widened_bytes);
  auto& widened = owned_weights_.back();
  for (size_t i = 0; i < src.size(); ++i) {
    const uint8_t byte = src[i];
    widened[2 * i] =
        static_cast<uint8_t>(lut[byte & 0x3u] | (lut[(byte >> 2) & 0x3u] << 4));
    widened[2 * i + 1] = static_cast<uint8_t>(lut[(byte >> 4) & 0x3u] |
                                              (lut[(byte >> 6) & 0x3u] << 4));
  }

  const std::string suffix = "_" + std::to_string(weight.TensorIndex());
  nvinfer1::Dims packed_dims{};
  packed_dims.nbDims = 1;
  packed_dims.d[0] = static_cast<int32_t>(widened.size());
  nvinfer1::Weights packed_weights{nvinfer1::DataType::kINT8, widened.data(),
                                   static_cast<int64_t>(widened.size())};
  auto* packed_constant = network_->addConstant(packed_dims, packed_weights);
  if (packed_constant == nullptr || packed_constant->getOutput(0) == nullptr) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Failed to add widened INT2-to-INT4 CUDA GEMM weights");
  }
  LITERT_RETURN_IF_ERROR(RegisterRefitWeight(
      packed_weights, "cuda_subbyte_gemv_int2_as_int4_weights" + suffix));
  nvinfer1::ITensor* packed_tensor = packed_constant->getOutput(0);

  nvinfer1::Dims scale_dims{};
  scale_dims.nbDims = 1;
  scale_dims.d[0] = parsed.out_features;
  LITERT_ASSIGN_OR_RETURN(
      nvinfer1::ITensor * scale_tensor,
      AddFloatConstant(absl::MakeConstSpan(scales), scale_dims,
                       "cuda_subbyte_gemv_int2_as_int4_scales" + suffix,
                       nvinfer1::DataType::kBF16));

  const bool row_positions = row_positions_ != nullptr &&
                             row_positions_count_ == parsed.rows &&
                             LiteRtNvidiaInt8GemmSupports(&shape);
  TrtPtr<nvinfer1::IPluginV3> plugin(CreateSubbyteGemvPlugin(
      /*bit_width=*/4, parsed.out_features, parsed.in_features, /*gate=*/0,
      /*gemm=*/true, /*weight_offset=*/0, /*holder_granule=*/0,
      /*scale_block=*/0, /*scale_offset=*/-1, /*norm_eps=*/-1.0f,
      /*norm_multiplier=*/1.0f, row_positions, /*int8_blockwise=*/false));
  if (!plugin) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Failed to create widened INT2-to-INT4 CUDA GEMM plugin");
  }
  std::vector<nvinfer1::ITensor*> inputs = {activation, packed_tensor,
                                            scale_tensor};
  if (row_positions) {
    inputs.push_back(row_positions_);
  }
  auto* layer = tensorrt_rtx_1_5_0_99::AddPluginV3(
      *network_, inputs.data(), static_cast<int32_t>(inputs.size()), *plugin);
  if (layer == nullptr || layer->getOutput(0) == nullptr) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Failed to add widened INT2-to-INT4 CUDA GEMM plugin layer");
  }
  const std::string output_name = "cuda_subbyte_gemv_int2_as_int4" + suffix;
  layer->setName(KeepName(UniqueName(output_name)));
  layer->getOutput(0)->setName(KeepName(UniqueName(output_name)));
  owned_plugins_.push_back(std::move(plugin));
  uses_cuda_subbyte_gemv_ = true;
  plugin_backed_tensors_.insert(layer->getOutput(0));
  *centered_in_product = centered;
  return layer->getOutput(0);
}

// The product of `activation` [rows, I], in BF16, with the quantized
// `weight` on the CUDA GEMV (a few rows) or GEMM (many rows): the kernels of
// a FULLY_CONNECTED with such a weight, plus INT2 over GEMM rows widened to
// INT4 nibbles for the CUDA INT4 GEMM. An error if they do not take the
// product; nothing is added to the network then.
Expected<nvinfer1::ITensor*> AddRotatedLinearCudaProduct(
    const Tensor& weight, const RotatedLinearOp& parsed,
    nvinfer1::ITensor* activation, bool* centered_in_product) {
  *centered_in_product = false;
  const bool blocks =
      parsed.weight_quantization == RotatedLinearQuantization::kBlocksOf32;
  const bool widened_int2_gemm =
      parsed.weight_bits == 2 && !blocks && !BatchedGemvTakes(parsed.rows);
  const int gemm_bits = widened_int2_gemm ? 4 : parsed.weight_bits;
  // The choice LowerFullyConnected makes (with INT2 over GEMM rows widened to
  // INT4 nibbles).
  if (!BatchedGemvTakes(parsed.rows) &&
      !(CudaGemmTakes(parsed.rows, parsed.in_features, gemm_bits,
                      blocks ? 32 : 0) &&
        (GetCudaGemmMode() == CudaGemmMode::kAll || blocks))) {
    return Error(kLiteRtStatusErrorUnsupported,
                 "The CUDA kernels do not take these rows");
  }
  if (widened_int2_gemm) {
    return AddRotatedLinearWidenedInt2Gemm(weight, parsed, activation,
                                           centered_in_product);
  }
  if (parsed.weight_quantization != RotatedLinearQuantization::kPerTensor) {
    return AddCudaSubbyteGemv(weight, activation, nvinfer1::DataType::kBF16);
  }
  // One scale for the tensor: the kernels read it as the scale of each row.
  if (parsed.in_features % 16 != 0) {
    return Error(kLiteRtStatusErrorUnsupported,
                 "CUDA subbyte GEMV requires aligned rank-2 weights");
  }
  SubbyteGemvWeights info;
  info.bit_width = parsed.weight_bits;
  info.rows = parsed.out_features;
  info.columns = parsed.in_features;
  LITERT_RETURN_IF_ERROR(ValidateSubbyteGemvActivation(
      activation, nvinfer1::DataType::kBF16, info.columns, info.bit_width));
  const std::vector<float> scales(parsed.out_features,
                                  weight.PerTensorQuantization().scale);
  const absl::Span<const uint8_t> members[] = {weight.Weights().Bytes()};
  const std::string suffix = "_" + std::to_string(weight.TensorIndex());
  return AddSubbyteGemvPlugin(activation, info, members,
                              absl::MakeConstSpan(scales), suffix,
                              "cuda_subbyte_gemv" + suffix);
}

// The product of `activation` [rows, I] with `weight` in TensorRT's layers,
// as the end of LowerFullyConnected builds it: the weight's constant (INT2
// codes widened to INT4), its dequantization, and a matrix product.
Expected<nvinfer1::ITensor*> AddRotatedLinearTensorRtProduct(
    const Tensor& weight, const RotatedLinearOp& parsed,
    nvinfer1::ITensor* activation) {
  const bool sub_byte = parsed.weight_bits == 4 || parsed.weight_bits == 2;
  const nvinfer1::DataType compute_type =
      Fp16ActivationsEnabled()
          ? ModeFloatType()
          : (sub_byte ? nvinfer1::DataType::kHALF : nvinfer1::DataType::kFLOAT);
  nvinfer1::ITensor* weights = nullptr;
  if (parsed.weight_quantization == RotatedLinearQuantization::kBlocksOf32) {
    // TensorRT has no dequantization of these blocks: the values, computed
    // on the host.
    std::vector<float> values;
    if (!RotatedLinearConstantValues(weight, parsed.out_features,
                                     parsed.in_features, &values)) {
      return Error(kLiteRtStatusErrorCompilation,
                   "Cannot read the weight of odml.rotated_linear");
    }
    nvinfer1::Dims dims{};
    dims.nbDims = 2;
    dims.d[0] = parsed.out_features;
    dims.d[1] = parsed.in_features;
    LITERT_ASSIGN_OR_RETURN(
        weights, AddFloatConstant(absl::MakeConstSpan(values), dims,
                                  "rotated_linear_weight_" +
                                      std::to_string(weight.TensorIndex())));
  } else {
    LITERT_ASSIGN_OR_RETURN(weights, GetTensor(weight));
    if (weights->getType() == nvinfer1::DataType::kINT4 &&
        Fp16ActivationsEnabled()) {
      LITERT_ASSIGN_OR_RETURN(auto block_scaled,
                              AddBlockScaledDequantizeTensor(
                                  weight, weights, compute_type, parsed.rows));
      if (block_scaled.has_value()) {
        weights = *block_scaled;
      }
    }
    if (weights->getType() == nvinfer1::DataType::kINT8 ||
        weights->getType() == nvinfer1::DataType::kINT4) {
      LITERT_ASSIGN_OR_RETURN(
          weights, AddDequantizeTensor(weight, weights, compute_type));
    }
  }
  LITERT_ASSIGN_OR_RETURN(activation, AddCastTensor(activation, compute_type));
  LITERT_ASSIGN_OR_RETURN(weights, AddCastTensor(weights, compute_type));
  return RotatedLinearCheck(network_->addMatrixMultiply(
      *activation, nvinfer1::MatrixOperation::kNONE, *weights,
      nvinfer1::MatrixOperation::kTRANSPOSE));
}

// Step 3: [rows, O], in a float type of the engine. The composites that
// share `shared` share its cast to the type the CUDA kernels read.
Expected<nvinfer1::ITensor*> AddRotatedLinearProduct(
    const Tensor& weight, const RotatedLinearOp& parsed,
    RotatedLinearActivation* shared, bool* centered_in_product) {
  *centered_in_product = false;
  nvinfer1::ITensor* activation = shared->product_input;
  if (parsed.weight_bits != 0 && Fp16ActivationsEnabled() &&
      ModeFloatType() == nvinfer1::DataType::kBF16 &&
      PredequantizeFcWeightsMode() == PredequantMode::kCudaGemv) {
    if (shared->carried == nullptr) {
      LITERT_ASSIGN_OR_RETURN(
          shared->carried,
          AddCastTensor(activation, nvinfer1::DataType::kBF16));
    }
    nvinfer1::ITensor* carried = shared->carried;
    auto product = AddRotatedLinearCudaProduct(weight, parsed, carried,
                                               centered_in_product);
    if (product.HasValue()) {
      ++(BatchedGemvTakes(parsed.rows) ? rotated_linear_counts_.product_gemv
                                       : rotated_linear_counts_.product_gemm);
      return *product;
    }
    *centered_in_product = false;
    LITERT_LOG(LITERT_INFO,
               "NVIDIA TensorRT-RTX odml.rotated_linear: TensorRT product for "
               "tensor %u: %s",
               weight.TensorIndex(), product.Error().Message().c_str());
    activation = carried;
  }
  ++rotated_linear_counts_.product_tensorrt;
  return AddRotatedLinearTensorRtProduct(weight, parsed, activation);
}

// An FP32 constant [1, O] of `values`.
Expected<nvinfer1::ITensor*> RotatedLinearRowConstant(
    const std::vector<float>& values, const std::string& name) {
  nvinfer1::Dims dims{};
  dims.nbDims = 2;
  dims.d[0] = 1;
  dims.d[1] = static_cast<int32_t>(values.size());
  return AddFloatConstant(absl::MakeConstSpan(values), dims, name);
}

// Lowers an odml.rotated_linear composite. The partition function selected
// it because RotatedLinearRejectReason took it, which read its
// decomposition too; the decomposition is not there when the engine is
// built, and what it said follows from the composite having been taken: an
// INT2 weight is centered.
Expected<void> LowerCompositeRotatedLinear(const Op& op) {
  using Binary = nvinfer1::ElementWiseOperation;
  RotatedLinearOp parsed;
  if (const char* reason =
          ParseRotatedLinear(op, RotatedLinearEnvSwitches(), &parsed,
                             MaxTensorRtFullyConnectedWeightBytes());
      reason != nullptr) {
    return Error(
        kLiteRtStatusErrorUnsupported,
        std::string("Unsupported odml.rotated_linear composite: ") + reason);
  }
  if (parsed.rows > std::numeric_limits<int32_t>::max()) {
    return Error(kLiteRtStatusErrorUnsupported,
                 "Unsupported odml.rotated_linear composite: rows");
  }
  const auto inputs = op.Inputs();
  const Tensor& weight = inputs[1];
  const std::string suffix = "_" + std::to_string(weight.TensorIndex());
  LITERT_ASSIGN_OR_RETURN(auto* activation,
                          RotatedLinearActivationOf(op, parsed));
  bool centered_in_product = false;
  LITERT_ASSIGN_OR_RETURN(auto* y,
                          AddRotatedLinearProduct(weight, parsed, activation,
                                                  &centered_in_product));
  const bool need_centered_term =
      parsed.CenteredWeight() &&
      (!centered_in_product || activation->row_sum != nullptr ||
       activation->rotated != nullptr || activation->scale != nullptr ||
       activation->carried != activation->product_input);

  // Step 4, in FP32, if there is any of it.
  if (activation->scale != nullptr || need_centered_term ||
      parsed.bias_input >= 0 || parsed.out_scale > 0.0f) {
    LITERT_ASSIGN_OR_RETURN(y, AddCastTensor(y, nvinfer1::DataType::kFLOAT));
    if (activation->scale != nullptr) {
      LITERT_ASSIGN_OR_RETURN(
          y, RotatedLinearBinary(y, activation->scale, Binary::kPROD));
    }
    if (need_centered_term) {
      // (q + 0.5) * scale: either the product read q * scale (add
      // 0.5 * scale * sum(x_rot)), or the widened prefill GEMM already
      // accumulated (2q + 1) * (0.5 * scale) over `carried` (add only the
      // residual 0.5 * scale * (sum(x_rot) - scale_act * sum(carried))).
      std::vector<float> half;
      if (!RotatedLinearRowScales(weight, parsed.out_features, &half)) {
        return Error(kLiteRtStatusErrorCompilation,
                     "Cannot read the scales of a centered weight");
      }
      for (float& scale : half) {
        scale *= 0.5f;
      }
      LITERT_ASSIGN_OR_RETURN(auto* half_scales,
                              RotatedLinearRowConstant(
                                  half, "rotated_linear_half_scales" + suffix));
      LITERT_ASSIGN_OR_RETURN(auto* row_sum, RotatedLinearRowSum(activation));
      nvinfer1::ITensor* sum_for_term = row_sum;
      if (centered_in_product) {
        LITERT_ASSIGN_OR_RETURN(auto* carried_sum,
                                RotatedLinearCarriedSum(activation));
        LITERT_ASSIGN_OR_RETURN(
            sum_for_term,
            RotatedLinearBinary(row_sum, carried_sum, Binary::kSUB));
      }
      auto* term_layer =
          network_->addElementWise(*sum_for_term, *half_scales, Binary::kPROD);
      LITERT_ASSIGN_OR_RETURN(auto* term, RotatedLinearCheck(term_layer));
      term_layer->setName(
          KeepName(UniqueName("rotated_linear_centered_term" + suffix)));
      term->setName(
          KeepName(UniqueName("rotated_linear_centered_term" + suffix)));
      LITERT_ASSIGN_OR_RETURN(y, RotatedLinearBinary(y, term, Binary::kSUM));
    }
    if (parsed.bias_input >= 0) {
      std::vector<float> values;
      if (!RotatedLinearConstantValues(inputs[parsed.bias_input], 1,
                                       parsed.out_features, &values)) {
        return Error(kLiteRtStatusErrorCompilation,
                     "Cannot read the bias of odml.rotated_linear");
      }
      LITERT_ASSIGN_OR_RETURN(
          auto* bias,
          RotatedLinearRowConstant(values, "rotated_linear_bias" + suffix));
      LITERT_ASSIGN_OR_RETURN(y, RotatedLinearBinary(y, bias, Binary::kSUM));
    }
    if (parsed.out_scale > 0.0f) {
      LITERT_ASSIGN_OR_RETURN(
          auto* scaled,
          RotatedLinearWithScalar(y, parsed.out_scale, Binary::kDIV));
      LITERT_ASSIGN_OR_RETURN(auto* codes, RotatedLinearRoundToInt8(scaled));
      LITERT_ASSIGN_OR_RETURN(
          y, RotatedLinearWithScalar(codes, parsed.out_scale, Binary::kPROD));
    }
  }

  // y [.., O], in the type the graph's values have inside the engine.
  LITERT_ASSIGN_OR_RETURN(auto output_type, op.Outputs()[0].RankedTensorType());
  LITERT_ASSIGN_OR_RETURN(auto output_dims, ConvertDims(output_type));
  if (output_dims.nbDims != 2) {
    LITERT_ASSIGN_OR_RETURN(y, ReshapeTensor(y, output_dims));
  }
  if (!Fp16ActivationsEnabled()) {
    LITERT_ASSIGN_OR_RETURN(auto declared,
                            ConvertDataType(output_type.ElementType()));
    LITERT_ASSIGN_OR_RETURN(y, AddCastTensor(y, declared));
  }
  CountRotatedLinear(parsed, &rotated_linear_counts_);
  return SetOutputTensor(op.Outputs()[0], y);
}

// Logs, once per partition that lowered such a composite, how many of each
// form it lowered.
void LogRotatedLinearSummary() const {
  if (rotated_linear_counts_.ops == 0) {
    return;
  }
  LITERT_LOG(LITERT_INFO, "%s",
             RotatedLinearSummaryLine(rotated_linear_counts_,
                                      RotatedLinearEnvSwitches().dynamic_int8)
                 .c_str());
}
