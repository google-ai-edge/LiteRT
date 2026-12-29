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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_LUT_LINEAR_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_LUT_LINEAR_H_

#include <cstddef>
#include <cstdint>

#include "cuda_runtime_api.h"  // from @local_cuda
#include "litert/vendors/nvidia/trtllm/lut_linear_formats.h"  // IWYU pragma: export

// Products over weights whose values are codes into a lookup table, the
// TFLite blockwise quantization V3 form (BlockwiseQuantization.aux LUTs):
//   NVFP4: E2M1 codes, E4M3 scales per 16 inputs, FP32 tensor scale;
//   MXFP4: E2M1 codes, UE8M0 scales per 32 inputs;
//   FP8: E4M3 codes, UE8M0 scales per 32 inputs or an FP32 tensor scale.
// The weight of output channel n and input dim k is
//   w[n][k] = tensor_scale * scale_lut[scales[n][k / block]] * code_lut[c]
// with c = codes[n][k] (block 0: no block scales, the factor is 1). The codes
// are the model file's bytes: row-major [output_size, input_size] codes, two
// 4-bit codes per byte with the even element in the low nibble; the scale
// codes row-major [output_size, input_size / block] bytes.
//
// The kernels convert a weight to a float as code_lut[c] * scale_lut[s] and
// multiply the sums by tensor_scale once. For finite weight codes and block
// scales accepted by LutScaleCodeIsValid, the product is exact in BF16, so
// the tensor core path multiplies the exact weights.

struct LiteRtNvidiaLutWeights {
  const uint8_t* codes;
  const uint8_t* scales;  // nullptr when block == 0
  float tensor_scale;
  int32_t code_bits;  // 4 or 8
  int32_t block;      // 16 or 32 input dims per scale code; 0: none
};

enum LiteRtNvidiaLutActivation : int32_t {
  kLiteRtNvidiaLutActivationNone = 0,
  kLiteRtNvidiaLutActivationRelu = 1,
  // relu(y)^2: NemotronH's experts (relu(u) * u).
  kLiteRtNvidiaLutActivationReluSquare = 2,
};

// Data types of activations and outputs.
enum LiteRtNvidiaLutDataType : int32_t {
  kLiteRtNvidiaLutFloat32 = 0,
  kLiteRtNvidiaLutBf16 = 1,
};

constexpr int kLiteRtNvidiaLutGemvMaxRows = 8;

struct LiteRtNvidiaLutLinearArgs {
  const void* activation;  // [rows, input_size]
  int32_t activation_type;  // LiteRtNvidiaLutDataType
  void* output;            // [rows, output_size]
  int32_t output_type;     // LiteRtNvidiaLutDataType
  int32_t rows;
  int32_t input_size;   // a multiple of 32
  int32_t output_size;
  int32_t activation_fn;  // LiteRtNvidiaLutActivation
  LiteRtNvidiaLutWeights weights;
  // Positive: apply limit * tanh(y / limit) before squared ReLU only.
  float activation_limit = 0.0f;
};

// Whether the launches take these weights: 4-bit codes with blocks of 16 or
// 32, or 8-bit codes with blocks of 16, 32 or none; input_size a multiple of
// 32 (64 for the tensor-core GEMM) and the code and scale rows 16-byte
// aligned.
extern "C" bool LiteRtNvidiaLutLinearSupports(int32_t code_bits, int32_t block,
                                             int32_t input_size,
                                             int32_t output_size);

// rows <= kLiteRtNvidiaLutGemvMaxRows: a GEMV on the CUDA cores (FP32
// products and sums, the activations read as they are); more rows: a GEMM on
// the tensor cores (the exact BF16 weights times BF16 activations, FP32
// activations split into a BF16 high and low part, FP32 sums).
// `tables` is host memory, passed by value to the kernels.
extern "C" cudaError_t LiteRtNvidiaLaunchLutLinear(
    const LiteRtNvidiaLutLinearArgs* args, const LiteRtNvidiaLutTables* tables,
    cudaStream_t stream);

// One copy of a LiteRtNvidiaLaunchCopies batch.
struct LiteRtNvidiaCopy {
  void* dst;
  const void* src;
  uint64_t bytes;
};
constexpr int kLiteRtNvidiaMaxCopies = 64;

// `count` (at most kLiteRtNvidiaMaxCopies) device-to-device copies in one
// kernel launch, in stream order as a whole: the NVIDIA dispatch's staged
// outputs after each step, which as separate copies cost far more than
// their bytes (23 Mamba2 convolution states of 72 KB took 0.9 ms).
extern "C" cudaError_t LiteRtNvidiaLaunchCopies(const LiteRtNvidiaCopy* copies,
                                                int32_t count,
                                                cudaStream_t stream);

// Rows of an FP32 table [table_rows, columns] by index (EMBEDDING_LOOKUP):
// output[i] = table[ids[i]], zeros for an index outside the table. columns a
// multiple of 4.
extern "C" cudaError_t LiteRtNvidiaLaunchRowGather(
    const float* table, int32_t table_rows, int32_t columns,
    const int32_t* ids, int32_t count, float* output, cudaStream_t stream);

// Rows of a symmetric per-row INT8 table [table_rows, columns] with FP32 row
// scales [table_rows] (EMBEDDING_LOOKUP): output[i, c] = table[ids[i], c] *
// scales[ids[i]], zeros for an index outside the table. columns a multiple of
// 4.
extern "C" cudaError_t LiteRtNvidiaLaunchRowGatherInt8(
    const int8_t* table, const float* scales, int32_t table_rows,
    int32_t columns, const int32_t* ids, int32_t count, float* output,
    cudaStream_t stream);

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_LUT_LINEAR_H_
