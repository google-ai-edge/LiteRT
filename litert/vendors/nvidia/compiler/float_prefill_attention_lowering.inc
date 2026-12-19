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
// includes this file inside the class: shared zero-position constant builder
// for tiled depth-128 prefill attention with null relative bias / sink /
// window.

private:
std::unordered_map<int32_t, nvinfer1::ITensor*> zero_prefill_positions_;

Expected<nvinfer1::ITensor*> AddZeroPrefillPositions(int32_t mask_rows) {
  if (mask_rows <= 0) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Prefill attention mask_rows must be positive");
  }
  if (const auto it = zero_prefill_positions_.find(mask_rows);
      it != zero_prefill_positions_.end()) {
    return it->second;
  }
  const std::vector<int32_t> zeros(static_cast<size_t>(mask_rows), 0);
  const nvinfer1::Dims dims{1, {mask_rows}};
  LITERT_ASSIGN_OR_RETURN(
      auto* pos, AddInt32Constant(zeros, dims, "prefill_attention_zero_pos"));
  zero_prefill_positions_[mask_rows] = pos;
  return pos;
}
