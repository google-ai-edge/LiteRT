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

#ifndef LITERT_VENDORS_AMD_TESTS_HOST_FAKE_HOST_H_
#define LITERT_VENDORS_AMD_TESTS_HOST_FAKE_HOST_H_

// A small stand-in for the LiteRT host: it implements the LiteRtRuntimeContext
// (Dispatch side) and LiteRtCompilerContext (compiler plugin side) callback
// tables over in-memory objects, so the vendor libraries can be driven exactly
// as LiteRT drives them, without building LiteRT.

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/c/litert_tensor_buffer_types.h"

namespace fake {
// The values the host's option getters report for an op.
struct OpOptions {
  uint32_t fused_activation = 0;
  uint32_t padding = 0;  // 0 = SAME, 1 = VALID
  int32_t stride_w = 1, stride_h = 1, dilation_w = 1, dilation_h = 1;
  int32_t filter_w = 1, filter_h = 1, depth_multiplier = 1, axis = 0;
  uint32_t weights_format = 0;
  bool keep_dims = false, adj_x = false, adj_y = false;
  float beta = 1.f;
  float alpha = 0.f;  // LEAKY_RELU
  int32_t num = 0;    // SPLIT, SPLIT_V num_splits and UNPACK num; 0 reports the
                      // number of outputs
  int32_t batch_dims = 0;  // GATHER
  int32_t begin_mask = 0, end_mask = 0, shrink_axis_mask = 0, ellipsis_mask = 0,
          new_axis_mask = 0;
  bool offset = false;                      // STRIDED_SLICE
  bool exclusive = false, reverse = false;  // CUMSUM
  bool approximate = false;                 // GELU
  uint32_t mirror_mode = 0;  // MIRROR_PAD: 0 = REFLECT, 1 = SYMMETRIC
  bool align_corners = false, half_pixel_centers = false;  // RESIZE_*
  int32_t block_size = 1;                // SPACE_TO_DEPTH, DEPTH_TO_SPACE
  int32_t stride_d = 1, dilation_d = 1;  // CONV_3D, CONV_3D_TRANSPOSE
  int32_t radius =
      0;  // LOCAL_RESPONSE_NORMALIZATION, with bias, alpha and beta
  float bias = 0.f;
  std::string custom_code;              // CUSTOM; empty: get_custom_code fails
  std::vector<uint8_t> custom_options;  // CUSTOM (a FlexBuffer)
  std::string
      composite_name;  // STABLEHLO_COMPOSITE; empty: the name getter fails
  std::vector<uint8_t>
      composite_attributes;  // FlexBuffer map of the composite's attributes
};
}  // namespace fake

// LiteRT handle types are opaque to the vendor libraries; the host defines
// them.
class LiteRtTensorT {
 public:
  LiteRtRankedTensorType type{};
  std::vector<char> weights;  // empty unless the tensor is a constant
  // Quantization as the host reports it. Per-tensor uses scales[0] and
  // zero_points[0]; block-wise reads its scales and zero points from the
  // `block_scales` / `block_zero_points` tensors.
  LiteRtQuantizationTypeId quantization = kLiteRtQuantizationNone;
  std::vector<float> scales;
  std::vector<int64_t> zero_points;
  int32_t quantized_dimension = 0;
  LiteRtTensor block_scales = nullptr, block_zero_points = nullptr;
  int32_t block_size = 0;
};
class LiteRtOpT {
 public:
  LiteRtOpCode code = kLiteRtOpCodeTflCustom;
  std::vector<LiteRtTensor> inputs;
  std::vector<LiteRtTensor> outputs;
  fake::OpOptions options;
};
class LiteRtSubgraphT {
 public:
  std::vector<std::unique_ptr<LiteRtTensorT>> tensors;
  std::vector<std::unique_ptr<LiteRtOpT>> ops;
  std::vector<LiteRtTensor> inputs;
  std::vector<LiteRtTensor> outputs;
};
class LiteRtModelT {
 public:
  std::vector<std::unique_ptr<LiteRtSubgraphT>> subgraphs;
};
class LiteRtOpListT {
 public:
  std::vector<LiteRtOp> ops;
};
struct LiteRtOptionsT {
  std::string amd_options_toml;  // payload of the "amd_options" opaque option;
                                 // empty if unset
};
class LiteRtOpaqueOptionsT {
 public:
  std::string id;
  std::string payload;
};
class LiteRtTensorBufferT {
 public:
  LiteRtTensorBufferType type = kLiteRtTensorBufferTypeHostMemory;
  std::vector<char> data;  // also the "device memory" of a custom buffer type
                           // (the mock's HIP is host memory)
  int lock_depth = 0;
  int max_lock_depth = 0;  // LiteRT itself refuses a second lock
};
class LiteRtTensorBufferRequirementsT {
 public:
  std::vector<LiteRtTensorBufferType> types;
  size_t size = 0;
  size_t alignment = 1;
};

namespace fake {

const LiteRtRuntimeContext* RuntimeContext();
const LiteRtCompilerContext* CompilerContext();

LiteRtRankedTensorType FloatType(const std::vector<int>& dims);

LiteRtTensorBuffer NewBuffer(
    size_t bytes,
    LiteRtTensorBufferType type = kLiteRtTensorBufferTypeHostMemory);
void* BufferData(LiteRtTensorBuffer buffer);
int OutstandingLocks(LiteRtTensorBuffer buffer);
int MaxLockDepth(LiteRtTensorBuffer buffer);
void FreeBuffer(LiteRtTensorBuffer buffer);
const LiteRtTensorBufferRequirementsT& Requirements(
    LiteRtTensorBufferRequirements req);

// Builds a LiteRtOptions carrying `amd_options_toml` as the "amd_options"
// opaque payload.
std::unique_ptr<LiteRtOptionsT> MakeOptions(
    const std::string& amd_options_toml);

// Subgraph construction helpers.
LiteRtTensor AddTensor(LiteRtSubgraphT& g, const std::vector<int>& dims);
LiteRtTensor AddConstant(LiteRtSubgraphT& g, const std::vector<int>& dims,
                         const std::vector<float>& values);
LiteRtTensor AddInt32Constant(LiteRtSubgraphT& g, const std::vector<int>& dims,
                              const std::vector<int32_t>& values);
// A tensor of any element type; empty `dims` is a rank-0 tensor.
LiteRtTensor AddTypedTensor(LiteRtSubgraphT& g, LiteRtElementType type,
                            const std::vector<int>& dims);
// A constant of any element type, from the raw bytes of its elements.
LiteRtTensor AddTypedConstant(LiteRtSubgraphT& g, LiteRtElementType type,
                              const std::vector<int>& dims, const void* data,
                              size_t bytes);
// Marks `t` quantized: per-tensor with one scale, per-channel along `axis` with
// several.
void Quantize(LiteRtTensor t, const std::vector<float>& scales,
              const std::vector<int64_t>& zero_points, int32_t axis = 0);
// Block-wise quantization along the last axis; the scales (and zero points, if
// any) are constants.
void QuantizeBlockWise(LiteRtTensor t, LiteRtTensor scales,
                       LiteRtTensor zero_points, int32_t block_size);
LiteRtOp AddOp(LiteRtSubgraphT& g, LiteRtOpCode code,
               const std::vector<LiteRtTensor>& inputs, LiteRtTensor output,
               uint32_t fused_activation = 0);
LiteRtOp AddOp(LiteRtSubgraphT& g, LiteRtOpCode code,
               const std::vector<LiteRtTensor>& inputs, LiteRtTensor output,
               const OpOptions& options);
// An op with several results (TOPK_V2, SPLIT, UNPACK, ...).
LiteRtOp AddMultiOutputOp(LiteRtSubgraphT& g, LiteRtOpCode code,
                          const std::vector<LiteRtTensor>& inputs,
                          const std::vector<LiteRtTensor>& outputs,
                          const OpOptions& options = {});

// Mimics the host's partition outlining: groups the selected ops into connected
// components and returns one subgraph per component (new inputs/outputs,
// constants copied in).
std::unique_ptr<LiteRtModelT> ExtractPartitions(
    const LiteRtSubgraphT& graph, const std::vector<LiteRtOp>& selected);

}  // namespace fake

#endif  // LITERT_VENDORS_AMD_TESTS_HOST_FAKE_HOST_H_
