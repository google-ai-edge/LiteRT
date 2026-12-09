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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_ROTATED_LINEAR_PROLOGUE_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_ROTATED_LINEAR_PROLOGUE_H_

#include <cstdint>

#include "cuda_runtime_api.h"

// Activation quantization mode for the odml.rotated_linear prologue kernel.
enum LiteRtNvidiaRotatedLinearQuant : int32_t {
  // "float": activation is the rotated row rounded to BF16; row_scale is 1.
  kLiteRtNvidiaRotatedLinearQuantNone = 0,
  // "spec": dynamic asymmetric INT8 quantization of each rotated row.
  kLiteRtNvidiaRotatedLinearQuantMain = 1,
  // "reference": also dynamically quantize the rows entering stage d (d values
  // per block) and stage m (m values per column).
  kLiteRtNvidiaRotatedLinearQuantAll = 2,
};

// Output representation of `activation` when quant != None.
enum LiteRtNvidiaRotatedLinearEmit : int32_t {
  // Default: dequantized x_hat = (q - zp) * scale rounded to BF16 (or the
  // rotated row itself when quant == None).
  kLiteRtNvidiaRotatedLinearEmitDequantized = 0,
  // Integer q - zp in [-255, 255] stored in BF16 (or the rotated row when
  // quant == None); caller scales the downstream product by row_scale.
  kLiteRtNvidiaRotatedLinearEmitInteger = 1,
};

// Shape and mode of LiteRtNvidiaLaunchRotatedLinearPrologue.
struct LiteRtNvidiaRotatedLinearPrologueShape {
  int32_t rows;        // >= 1
  int32_t input_size;  // I: 1 <= I <= 8192
  // 0: no rotation (requires two_stage == 0), else 1 <= d <= 256 and I % d == 0
  int32_t d;
  // 0 or 1; if 1, requires d > 0 and m = I / d <= 256
  int32_t two_stage;
  int32_t quant;  // LiteRtNvidiaRotatedLinearQuant in {0, 1, 2}
  int32_t emit;   // LiteRtNvidiaRotatedLinearEmit in {0, 1}
};

// Whether LiteRtNvidiaLaunchRotatedLinearPrologue supports `shape`.
extern "C" bool LiteRtNvidiaRotatedLinearPrologueSupports(
    const LiteRtNvidiaRotatedLinearPrologueShape* shape);

// Fused rotation + dynamic INT8 quantizer + float row sum for
// odml.rotated_linear in one launch (one CTA per row, no workspace):
//   x          BF16 [rows, I]
//   rot_d      FP32 [d, d] row-major (required when d > 0, ignored when d == 0)
//   rot_m      FP32 [m, m] row-major (required when two_stage != 0, ignored
//              otherwise), where m = I / d
//   activation BF16 [rows, I]:
//              - quant == None: rotated row rounded to BF16
//              - quant != None, emit == 0: (q - zp) * scale rounded to BF16
//              - quant != None, emit == 1: (q - zp) stored in BF16
//   row_scale  FP32 [rows] or nullptr: rotated row's dynamic INT8 scale (1.0f
//              when quant == None), regardless of `emit`; skipped if nullptr
//   row_sum    FP32 [rows] or nullptr: sum of the float rotated row (for
//              centered INT2); skipped if nullptr
//
// Stage d (when d > 0, row read as [m, d]):
//   y[b][o] = sum_{i=0..d-1} in[b][i] * rot_d[o * d + i]
// Stage m (when two_stage != 0, y read as [m, d]):
//   z[p][j] = sum_{k=0..m-1} rot_m[p * m + k] * in[k][j]
// With quant == QuantAll, each block of d values entering stage d and each
// column of m values entering stage m is replaced by its dynamic INT8 integers
// (q - zp), and the stage output is multiplied by that block/column's scale.
extern "C" cudaError_t LiteRtNvidiaLaunchRotatedLinearPrologue(
    const LiteRtNvidiaRotatedLinearPrologueShape* shape, const void* x,
    const float* rot_d, const float* rot_m, void* activation, float* row_scale,
    float* row_sum, cudaStream_t stream);

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_ROTATED_LINEAR_PROLOGUE_H_
