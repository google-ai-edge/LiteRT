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
//   4. in FP32: * p, + 0.5 * scale * sum(x_rot) for a centered weight,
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
};
// By x, the rotation constants (indexes into rotated_linear_rotations_, -1
// without), act_quant and the bits of in_scale.
using RotatedLinearActivationKey =
    std::tuple<LiteRtTensor, int, int, int, uint32_t>;
std::map<RotatedLinearActivationKey, RotatedLinearActivation>
    rotated_linear_activations_;

// A rotation factor as an FP32 constant [1, n, n], transposed for rot_d.
struct RotatedLinearRotation {
  bool transposed = false;
  std::vector<float> values;
  nvinfer1::ITensor* constant = nullptr;
};
std::vector<RotatedLinearRotation> rotated_linear_rotations_;

// The FP32 constants of one value, by the bits of the value and the rank.
std::map<std::pair<uint32_t, int>, nvinfer1::ITensor*> rotated_linear_scalars_;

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
  return scalar_first ? RotatedLinearBinary(scalar, a, operation)
                      : RotatedLinearBinary(a, scalar, operation);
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
// [n, n], dequantized on the host, as an FP32 constant [1, n, n]: its
// transpose for rot_d (X RdT multiplies along the last dimension), itself
// for rot_m (Rm X multiplies along the one before). Factors of the same
// values are one constant.
Expected<int> RotatedLinearRotationConstant(const Tensor& factor, int32_t n,
                                            bool transposed) {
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
    if (known.transposed == transposed &&
        known.values.size() == values.size() &&
        std::memcmp(known.values.data(), values.data(),
                    values.size() * sizeof(float)) == 0) {
      return static_cast<int>(i);
    }
  }
  nvinfer1::Dims dims{};
  dims.nbDims = 3;
  dims.d[0] = 1;
  dims.d[1] = n;
  dims.d[2] = n;
  RotatedLinearRotation rotation;
  rotation.transposed = transposed;
  LITERT_ASSIGN_OR_RETURN(
      rotation.constant, AddFloatConstant(absl::MakeConstSpan(values), dims,
                                          transposed ? "rotated_linear_rot_d"
                                                     : "rotated_linear_rot_m"));
  rotation.values = std::move(values);
  rotated_linear_rotations_.push_back(std::move(rotation));
  return static_cast<int>(rotated_linear_rotations_.size()) - 1;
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
  int rot_d = -1;
  int rot_m = -1;
  if (parsed.rot_d_input >= 0) {
    LITERT_ASSIGN_OR_RETURN(rot_d, RotatedLinearRotationConstant(
                                       inputs[parsed.rot_d_input], parsed.rot_d,
                                       /*transposed=*/true));
  }
  if (parsed.rot_m_input >= 0) {
    LITERT_ASSIGN_OR_RETURN(rot_m, RotatedLinearRotationConstant(
                                       inputs[parsed.rot_m_input], parsed.rot_m,
                                       /*transposed=*/false));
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
  if (rot_d < 0 && !dynamic &&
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

// The product of `activation` [rows, I], in BF16, with the quantized
// `weight` on the CUDA GEMV (a few rows) or GEMM (many rows): the kernels of
// a FULLY_CONNECTED with such a weight. An error if they do not take the
// product; nothing is added to the network then.
Expected<nvinfer1::ITensor*> AddRotatedLinearCudaProduct(
    const Tensor& weight, const RotatedLinearOp& parsed,
    nvinfer1::ITensor* activation) {
  const bool blocks =
      parsed.weight_quantization == RotatedLinearQuantization::kBlocksOf32;
  // The choice LowerFullyConnected makes.
  if (!BatchedGemvTakes(parsed.rows) &&
      !(CudaGemmTakes(parsed.rows, parsed.in_features, parsed.weight_bits,
                      blocks ? 32 : 0) &&
        (GetCudaGemmMode() == CudaGemmMode::kAll || blocks))) {
    return Error(kLiteRtStatusErrorUnsupported,
                 "The CUDA kernels do not take these rows");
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
    RotatedLinearActivation* shared) {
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
    auto product = AddRotatedLinearCudaProduct(weight, parsed, carried);
    if (product.HasValue()) {
      ++(BatchedGemvTakes(parsed.rows) ? rotated_linear_counts_.product_gemv
                                       : rotated_linear_counts_.product_gemm);
      return *product;
    }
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
  LITERT_ASSIGN_OR_RETURN(auto* y,
                          AddRotatedLinearProduct(weight, parsed, activation));

  // Step 4, in FP32, if there is any of it.
  if (activation->scale != nullptr || parsed.CenteredWeight() ||
      parsed.bias_input >= 0 || parsed.out_scale > 0.0f) {
    LITERT_ASSIGN_OR_RETURN(y, AddCastTensor(y, nvinfer1::DataType::kFLOAT));
    if (activation->scale != nullptr) {
      LITERT_ASSIGN_OR_RETURN(
          y, RotatedLinearBinary(y, activation->scale, Binary::kPROD));
    }
    if (parsed.CenteredWeight()) {
      // (q + 0.5) * scale: the product read q * scale.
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
      LITERT_ASSIGN_OR_RETURN(
          auto* term, RotatedLinearBinary(row_sum, half_scales, Binary::kPROD));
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
