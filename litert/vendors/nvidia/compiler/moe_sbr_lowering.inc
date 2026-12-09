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
// op needs for the forms of moe_sbr_op.h.

private:
struct MoeSbrSummary {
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
};

MoeSbrSummary moe_sbr_summary_;
std::unordered_map<LiteRtTensor, nvinfer1::ITensor*> moe_rot_constants_;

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

void RecordMoeSbrLowered(const MoeCustomOp& moe, bool has_block,
                         bool has_routing, bool has_logits_routing) {
  ++moe_sbr_summary_.ops;
  switch (moe.weight_encoding) {
    case kMoeWeightsInt4:
      ++moe_sbr_summary_.int4;
      break;
    case kMoeWeightsInt2:
      ++moe_sbr_summary_.int2;
      break;
    case kMoeWeightsCenteredInt2:
      ++moe_sbr_summary_.cint2;
      break;
    case kMoeWeightsInt8:
      ++moe_sbr_summary_.int8;
      break;
    default:
      break;
  }
  if (moe.HasHiddenRotation()) {
    if (moe.hidden_rot_q1_index >= 0) {
      ++moe_sbr_summary_.hidden_rot_q2q1;
    } else {
      ++moe_sbr_summary_.hidden_rot_q2;
    }
  }
  if (has_block) {
    ++moe_sbr_summary_.block;
  } else if (has_routing) {
    ++moe_sbr_summary_.routing_fused;
  } else if (has_logits_routing) {
    ++moe_sbr_summary_.routing_logits;
  } else {
    ++moe_sbr_summary_.routing_plain;
  }
}

// Logs, once per partition that lowered a "moe" op, how many of each form it
// lowered.
void LogMoeSbrSummary() const {
  if (moe_sbr_summary_.ops == 0) return;
  LITERT_LOG(LITERT_INFO,
             "NVIDIA TensorRT-RTX moe summary: ops=%d int4=%d int2=%d cint2=%d "
             "int8=%d hidden_rot_q2=%d hidden_rot_q2q1=%d routing_plain=%d "
             "routing_logits=%d routing_fused=%d block=%d",
             moe_sbr_summary_.ops, moe_sbr_summary_.int4, moe_sbr_summary_.int2,
             moe_sbr_summary_.cint2, moe_sbr_summary_.int8,
             moe_sbr_summary_.hidden_rot_q2, moe_sbr_summary_.hidden_rot_q2q1,
             moe_sbr_summary_.routing_plain, moe_sbr_summary_.routing_logits,
             moe_sbr_summary_.routing_fused, moe_sbr_summary_.block);
}
