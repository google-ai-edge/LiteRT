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

// Member of TensorRtGraphBuilder (compiler/tensorrt_graph_builder.cc), which
// includes this file inside the class: lowers FULLY_CONNECTED ops with
// symmetric blockwise INT8 weights (no zero points) by folding the weights on
// the host into the engine's float compute type and emitting a dense
// MatrixMultiply.

  BlockwiseInt8TargetType CurrentBlockwiseInt8TargetType() const {
    if (!Fp16ActivationsEnabled() || lowering_fp32_chain_) {
      return BlockwiseInt8TargetType::kFloat32;
    }
    return ModeFloatType() == nvinfer1::DataType::kHALF
               ? BlockwiseInt8TargetType::kFloat16
               : BlockwiseInt8TargetType::kBFloat16;
  }

  Expected<void> LowerBlockwiseInt8FullyConnected(
      const Op& op, const BlockwiseInt8FcMatch& match,
      nvinfer1::ITensor* input) {
    const BlockwiseInt8TargetType target_type =
        CurrentBlockwiseInt8TargetType();
    const nvinfer1::DataType compute_type =
        target_type == BlockwiseInt8TargetType::kFloat16
            ? nvinfer1::DataType::kHALF
        : target_type == BlockwiseInt8TargetType::kBFloat16
            ? nvinfer1::DataType::kBF16
            : nvinfer1::DataType::kFLOAT;
    const Tensor weights = op.Inputs()[1];
    const auto q = weights.BlockWiseQuantization();
    if (q.scales == nullptr) {
      return Error(kLiteRtStatusErrorCompilation,
                   "Blockwise INT8 weights have no scales tensor");
    }
    const Tensor scales(weights.Context(), q.scales);
    const BlockwiseInt8ScaleType scale_type =
        scales.ElementType() == litert::ElementType::Float16
            ? BlockwiseInt8ScaleType::kFloat16
        : scales.ElementType() == litert::ElementType::Float32
            ? BlockwiseInt8ScaleType::kFloat32
            : BlockwiseInt8ScaleType::kOther;
    std::vector<uint8_t> folded;
    if (!FoldBlockwiseInt8Weights(weights.Weights().Bytes(), match,
                                  scales.Weights().Bytes(), scale_type,
                                  target_type, folded)) {
      return Error(kLiteRtStatusErrorCompilation,
                   "Failed to fold blockwise INT8 FC weights");
    }
    owned_weights_.push_back(std::move(folded));
    nvinfer1::Dims w_dims{};
    w_dims.nbDims = 2;
    w_dims.d[0] = match.rows;
    w_dims.d[1] = match.columns;
    const int64_t num_elements = match.rows * match.columns;
    nvinfer1::Weights w_trt{compute_type, owned_weights_.back().data(),
                            num_elements};
    auto* w_const = network_->addConstant(w_dims, w_trt);
    if (w_const == nullptr || w_const->getOutput(0) == nullptr) {
      return Error(kLiteRtStatusErrorCompilation,
                   "Failed to add folded blockwise INT8 FC weight constant");
    }
    w_const->getOutput(0)->setName(
        KeepName(UniqueName("blockwise_int8_fc_weights_" +
                            std::to_string(weights.TensorIndex()))));
    LITERT_ASSIGN_OR_RETURN(input, AddCastTensor(input, compute_type));
    const auto input_dims = input->getDimensions();
    nvinfer1::ITensor* matmul_input = input;
    if (input_dims.nbDims != 2) {
      int64_t m = 1;
      for (int i = 0; i + 1 < input_dims.nbDims; ++i) {
        m *= input_dims.d[i];
      }
      nvinfer1::Dims flat{};
      flat.nbDims = 2;
      flat.d[0] = m;
      flat.d[1] = match.columns;
      LITERT_ASSIGN_OR_RETURN(matmul_input, ReshapeTensor(input, flat));
    }
    auto* layer = network_->addMatrixMultiply(
        *matmul_input, nvinfer1::MatrixOperation::kNONE,
        *w_const->getOutput(0), nvinfer1::MatrixOperation::kTRANSPOSE);
    if (layer == nullptr || layer->getOutput(0) == nullptr) {
      return Error(kLiteRtStatusErrorCompilation,
                   "Failed to add blockwise INT8 fully connected matmul layer");
    }
    nvinfer1::ITensor* out = layer->getOutput(0);
    LITERT_ASSIGN_OR_RETURN(auto out_type,
                            op.Outputs()[0].RankedTensorType());
    LITERT_ASSIGN_OR_RETURN(auto out_dims, ConvertDims(out_type));
    const auto got_dims = out->getDimensions();
    bool same_dims = got_dims.nbDims == out_dims.nbDims;
    for (int d = 0; same_dims && d < out_dims.nbDims; ++d) {
      same_dims = got_dims.d[d] == out_dims.d[d];
    }
    if (!same_dims) {
      LITERT_ASSIGN_OR_RETURN(out, ReshapeTensor(out, out_dims));
    }
    return FinishFullyConnected(op, out, compute_type);
  }
