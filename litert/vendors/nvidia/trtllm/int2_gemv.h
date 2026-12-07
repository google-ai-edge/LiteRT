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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_INT2_GEMV_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_INT2_GEMV_H_

#include <cstdint>

#include "driver_types.h"

// Computes one BF16 activation row times raw TFLite row-major signed INT2
// weights. Four consecutive two's-complement INT2 values occupy each byte,
// least-significant value first. Scales and output are BF16; accumulation is
// FP32.
extern "C" cudaError_t LiteRtNvidiaLaunchBf16Int2PerChannelGemv(
    const void* activation, const uint8_t* packed_weights, const void* scales,
    void* output, int input_size, int output_size, cudaStream_t stream);

// Computes one BF16 activation row times raw TFLite row-major signed INT2 or
// INT4 weights with BF16 per-channel scales and FP32 accumulation.
extern "C" cudaError_t LiteRtNvidiaLaunchBf16SubbytePerChannelGemv(
    const void* activation, const uint8_t* packed_weights, const void* scales,
    void* output, int bit_width, int input_size, int output_size,
    cudaStream_t stream);

// The most activation rows the batched GEMV takes: a verify step over the
// draft tokens and the token they follow.
constexpr int kLiteRtNvidiaSubbyteGemvMaxRows = 8;

// Computes `rows` BF16 activation rows [rows, input_size] times the same
// row-major INT2 or INT4 weights [output_size, input_size], giving
// [rows, output_size] BF16 outputs with FP32 accumulation. Each thread reads
// a weight word once and multiplies it with every row, so a few rows cost
// about one row's memory traffic. 1 <= rows <= kLiteRtNvidiaSubbyteGemvMaxRows.
extern "C" cudaError_t LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRows(
    const void* activation, const uint8_t* packed_weights, const void* scales,
    void* output, int bit_width, int rows, int input_size, int output_size,
    cudaStream_t stream);

// The same with an RMS norm of each activation row fused in: row x becomes
// x * rsqrt(mean(x^2) + norm_eps) * norm_scale[k] * norm_multiplier
// (norm_scale an FP32 vector of input_size values; null is the plain
// product). INT4 weights only.
extern "C" cudaError_t LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRowsNormed(
    const void* activation, const uint8_t* packed_weights, const void* scales,
    const float* norm_scale, float norm_eps, float norm_multiplier,
    void* output, int bit_width, int rows, int input_size, int output_size,
    cudaStream_t stream);

// Overrides LITERT_NVIDIA_SUBBYTE_GEMV_ADAPTIVE_TILES for tests: 0 forces
// fixed 8-channel blocks, > 0 enables adaptive single-row block sizing, < 0
// restores the environment variable (default on).
extern "C" void LiteRtNvidiaSetSubbyteGemvAdaptiveTiles(int32_t enabled);

// Overrides single-row OutputsPerBlock for tests and microbenchmarks: 1, 2,
// 4, or 8 forces that block width when rows == 1; any other value restores
// automatic selection.
extern "C" void LiteRtNvidiaSetSubbyteGemvOutputsPerBlock(
    int32_t outputs_per_block);

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_INT2_GEMV_H_
