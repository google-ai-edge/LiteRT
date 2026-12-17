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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_ROTATED_LINEAR_PROLOGUE_REFERENCE_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_ROTATED_LINEAR_PROLOGUE_REFERENCE_H_

// Pure host C++17 reference for trtllm/rotated_linear_prologue.h, with zero
// CUDA dependency. Reproduces the exact FP32 fmaf accumulation order, dynamic
// INT8 quantizer, CTA/warp row_sum reduction order, and BF16 round-to-nearest-
// even conversion of rotated_linear_prologue.cu so all three outputs
// (activation, row_scale, row_sum) match bit-for-bit.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "litert/vendors/nvidia/trtllm/rotated_linear_prologue_limits.h"

namespace litert::nvidia::rotated_linear_prologue_reference {

inline constexpr int kWarpSize = 32;
inline constexpr int kThreads = 256;
inline constexpr int kWarps = kThreads / kWarpSize;
inline constexpr int32_t kMaxInputSize = 8192;
inline constexpr int32_t kMaxFactor =
    kLiteRtNvidiaRotatedLinearPrologueMaxFactor;

inline constexpr int32_t kQuantNone = 0;
inline constexpr int32_t kQuantMain = 1;
inline constexpr int32_t kQuantAll = 2;

inline constexpr int32_t kEmitDequantized = 0;
inline constexpr int32_t kEmitInteger = 1;

struct Shape {
  int32_t rows = 0;
  int32_t input_size = 0;
  int32_t d = 0;
  int32_t two_stage = 0;
  int32_t quant = kQuantMain;
  int32_t emit = kEmitDequantized;
};

struct DynamicInt8 {
  float scale = 0.0f;
  float zero_point = 0.0f;
  std::vector<float> integers;  // q - zero_point in [-255, 255]
};

struct Output {
  std::vector<uint16_t> activation_bf16;  // [rows, input_size]
  std::vector<float> row_scale;           // [rows]
  std::vector<float> row_sum;             // [rows]
};

inline bool Supports(const Shape& shape) {
  if (shape.rows < 1 || shape.input_size < 1 ||
      shape.input_size > kMaxInputSize ||
      (shape.two_stage != 0 && shape.two_stage != 1) ||
      shape.quant < kQuantNone || shape.quant > kQuantAll ||
      (shape.emit != kEmitDequantized && shape.emit != kEmitInteger)) {
    return false;
  }
  if (shape.d == 0) {
    return shape.two_stage == 0;
  }
  if (shape.d < 1 || shape.d > kMaxFactor || shape.input_size % shape.d != 0) {
    return false;
  }
  const int32_t m = shape.input_size / shape.d;
  if (shape.two_stage != 0 && m > kMaxFactor) {
    return false;
  }
  return true;
}

// FP32 -> BF16 bits, round to nearest even.
inline uint16_t FloatToBf16Bits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  if ((bits & 0x7fffffffu) > 0x7f800000u) {
    return static_cast<uint16_t>((bits >> 16) | 0x0040u);
  }
  const uint32_t rounding = 0x7fffu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>((bits + rounding) >> 16);
}

inline float Bf16BitsToFloat(uint16_t bits) {
  const uint32_t wide = static_cast<uint32_t>(bits) << 16;
  float value = 0.0f;
  std::memcpy(&value, &wide, sizeof(value));
  return value;
}

// Rounds to nearest integer with ties to even, independent of host FPU
// rounding mode, canonicalizing -0.0f to +0.0f.
inline float RoundHalfToEven(float value) {
  const float floor_val = std::floor(value);
  const float rest = value - floor_val;
  float rounded = floor_val;
  if (rest > 0.5f) {
    rounded = floor_val + 1.0f;
  } else if (rest == 0.5f) {
    rounded = std::fmod(floor_val, 2.0f) == 0.0f ? floor_val : floor_val + 1.0f;
  }
  return rounded == 0.0f ? 0.0f : rounded;
}

inline float ClampInt8(float value) {
  return std::fmin(std::fmax(value, -128.0f), 127.0f);
}

// Dynamic asymmetric INT8 quantizer matching rotated_linear_prologue.cu
// bit-for-bit (explicit std::fma matching device fmaf).
inline DynamicInt8 QuantizeDynamicInt8(const float* values, int32_t count) {
  float rmin = 0.0f;
  float rmax = 0.0f;
  for (int32_t i = 0; i < count; ++i) {
    rmin = std::fmin(rmin, values[i]);
    rmax = std::fmax(rmax, values[i]);
  }
  const float range = rmax - rmin;
  const float scale = range / 255.0f;
  const float inv = 255.0f / std::fmax(range, 1e-30f);
  const float zp = ClampInt8(RoundHalfToEven(std::fma(-rmin, inv, -128.0f)));
  DynamicInt8 result;
  result.scale = scale;
  result.zero_point = zp;
  result.integers.resize(static_cast<size_t>(count));
  for (int32_t i = 0; i < count; ++i) {
    const float q = ClampInt8(RoundHalfToEven(std::fma(values[i], inv, zp)));
    result.integers[static_cast<size_t>(i)] = q - zp;
  }
  return result;
}

// Reproduces rotated_linear_prologue.cu's per-thread strided accumulation,
// warp __shfl_down_sync reduction (offsets 16..1), and ascending warp sum.
inline float RowSumInKernelOrder(const float* values, int32_t count) {
  float per_thread[kThreads];
  for (int t = 0; t < kThreads; ++t) {
    float acc = 0.0f;
    for (int32_t k = t; k < count; k += kThreads) {
      acc += values[k];
    }
    per_thread[t] = acc;
  }
  float total = 0.0f;
  for (int w = 0; w < kWarps; ++w) {
    float lanes[kWarpSize];
    for (int lane = 0; lane < kWarpSize; ++lane) {
      lanes[lane] = per_thread[w * kWarpSize + lane];
    }
    for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
      for (int lane = 0; lane < offset; ++lane) {
        lanes[lane] += lanes[lane + offset];
      }
    }
    total += lanes[0];
  }
  return total;
}

// Computes the FP32 rotated row for one BF16 input row in exact kernel fmaf
// order (including per-stage dynamic INT8 quantization when quant == QuantAll).
inline std::vector<float> RotateRowInKernelOrder(const uint16_t* x_row_bf16,
                                                 const float* rot_d,
                                                 const float* rot_m,
                                                 const Shape& shape) {
  const int32_t n = shape.input_size;
  std::vector<float> buf_a(static_cast<size_t>(n));
  for (int32_t k = 0; k < n; ++k) {
    buf_a[static_cast<size_t>(k)] = Bf16BitsToFloat(x_row_bf16[k]);
  }
  if (shape.d == 0) {
    return buf_a;
  }
  const int32_t d = shape.d;
  const int32_t m = n / d;
  const bool quant_all = (shape.quant == kQuantAll);

  // Stage d: y[b][o] = sum_{i=0..d-1} in[b][i] * rot_d[o * d + i].
  std::vector<float> buf_b(static_cast<size_t>(n));
  for (int32_t b = 0; b < m; ++b) {
    const float* in = buf_a.data() + static_cast<size_t>(b) * d;
    DynamicInt8 q;
    if (quant_all) {
      q = QuantizeDynamicInt8(in, d);
      in = q.integers.data();
    }
    float* out = buf_b.data() + static_cast<size_t>(b) * d;
    for (int32_t o = 0; o < d; ++o) {
      const float* rot_row = rot_d + static_cast<size_t>(o) * d;
      float acc = 0.0f;
      for (int32_t i = 0; i < d; ++i) {
        acc = std::fma(in[i], rot_row[i], acc);
      }
      if (quant_all) {
        acc *= q.scale;
      }
      out[o] = acc;
    }
  }
  if (shape.two_stage == 0) {
    return buf_b;
  }

  // Stage m: z[p][j] = sum_{k=0..m-1} rot_m[p * m + k] * in[k][j].
  std::vector<float> col(static_cast<size_t>(m));
  std::vector<float> col_scales(static_cast<size_t>(d), 1.0f);
  if (quant_all) {
    for (int32_t j = 0; j < d; ++j) {
      for (int32_t k = 0; k < m; ++k) {
        col[static_cast<size_t>(k)] = buf_b[static_cast<size_t>(k) * d + j];
      }
      const DynamicInt8 q = QuantizeDynamicInt8(col.data(), m);
      col_scales[static_cast<size_t>(j)] = q.scale;
      for (int32_t k = 0; k < m; ++k) {
        buf_b[static_cast<size_t>(k) * d + j] =
            q.integers[static_cast<size_t>(k)];
      }
    }
  }
  for (int32_t p = 0; p < m; ++p) {
    const float* rot_row = rot_m + static_cast<size_t>(p) * m;
    for (int32_t j = 0; j < d; ++j) {
      float acc = 0.0f;
      for (int32_t k = 0; k < m; ++k) {
        acc = std::fma(rot_row[k], buf_b[static_cast<size_t>(k) * d + j], acc);
      }
      if (quant_all) {
        acc *= col_scales[static_cast<size_t>(j)];
      }
      buf_a[static_cast<size_t>(p) * d + j] = acc;
    }
  }
  return buf_a;
}

// End-to-end reference matching LiteRtNvidiaLaunchRotatedLinearPrologue
// bit-for-bit on all three outputs.
inline Output RunPrologue(const Shape& shape, const uint16_t* x_bf16,
                          const float* rot_d, const float* rot_m) {
  const size_t total =
      static_cast<size_t>(shape.rows) * static_cast<size_t>(shape.input_size);
  Output out;
  out.activation_bf16.resize(total);
  out.row_scale.resize(static_cast<size_t>(shape.rows));
  out.row_sum.resize(static_cast<size_t>(shape.rows));
  const bool emit_int = (shape.emit == kEmitInteger);
  for (int32_t r = 0; r < shape.rows; ++r) {
    const size_t row_offset =
        static_cast<size_t>(r) * static_cast<size_t>(shape.input_size);
    const std::vector<float> rotated =
        RotateRowInKernelOrder(x_bf16 + row_offset, rot_d, rot_m, shape);
    out.row_sum[static_cast<size_t>(r)] =
        RowSumInKernelOrder(rotated.data(), shape.input_size);
    if (shape.quant == kQuantNone) {
      out.row_scale[static_cast<size_t>(r)] = 1.0f;
      for (int32_t k = 0; k < shape.input_size; ++k) {
        out.activation_bf16[row_offset + k] =
            FloatToBf16Bits(rotated[static_cast<size_t>(k)]);
      }
    } else {
      const DynamicInt8 q =
          QuantizeDynamicInt8(rotated.data(), shape.input_size);
      out.row_scale[static_cast<size_t>(r)] = q.scale;
      for (int32_t k = 0; k < shape.input_size; ++k) {
        const float diff = q.integers[static_cast<size_t>(k)];
        const float val = emit_int ? diff : (diff * q.scale);
        out.activation_bf16[row_offset + k] = FloatToBf16Bits(val);
      }
    }
  }
  return out;
}

inline constexpr int32_t kRotationOutFp32 = 0;
inline constexpr int32_t kRotationOutBf16 = 1;
inline constexpr int32_t kRotationTileRangePad = 16;

struct RotationShape {
  int32_t rows = 0;
  int32_t input_size = 0;
  int32_t d = 0;
  int32_t two_stage = 0;
  int32_t out_format = kRotationOutFp32;
};

struct RotationOutput {
  std::vector<float> output_fp32;     // [rows, input_size] when Fp32
  std::vector<uint16_t> output_bf16;  // [rows, input_size] when Bf16
  // [rows, padded_tiles, 2] when Fp32, padded with (0, 0) to multiple of 16.
  std::vector<float> tile_ranges;
  int32_t tiles = 0;
  int32_t padded_tiles = 0;
};

inline bool RotationSupports(const RotationShape& shape) {
  if (shape.rows < 1 || shape.input_size < 1 ||
      shape.input_size > kMaxInputSize || shape.d < 1 || shape.d > kMaxFactor ||
      shape.input_size % shape.d != 0 ||
      (shape.two_stage != 0 && shape.two_stage != 1) ||
      (shape.out_format != kRotationOutFp32 &&
       shape.out_format != kRotationOutBf16)) {
    return false;
  }
  const int32_t m = shape.input_size / shape.d;
  if (shape.two_stage != 0 && m > kMaxFactor) {
    return false;
  }
  return true;
}

inline int32_t RotationTiles(const RotationShape& shape,
                             int32_t forced_tiles = 0) {
  if (!RotationSupports(shape)) {
    return 0;
  }
  if (forced_tiles > 0) {
    const int32_t max_tiles = (shape.d & 3) == 0 ? (shape.d / 4) : shape.d;
    return forced_tiles < max_tiles ? forced_tiles : max_tiles;
  }
  if (shape.rows > 8) {
    return 1;
  }
  const int32_t m = shape.input_size / shape.d;
  const int32_t max_auto_tiles = shape.d >= 4 ? (shape.d / 4) : 1;
  const int64_t work = static_cast<int64_t>(shape.input_size) * (shape.d + m);
  const int64_t raw = (work + 19999) / 20000;
  if (raw <= 1) return 1;
  if (raw >= max_auto_tiles) return max_auto_tiles;
  return static_cast<int32_t>(raw);
}

// Host reference matching LiteRtNvidiaLaunchRotatedLinearRotation bit-for-bit
// on both FP32/BF16 rotated outputs and per-tile (min, max) ranges.
inline RotationOutput RunRotation(const RotationShape& shape,
                                  const uint16_t* x_bf16, const float* rot_d,
                                  const float* rot_m,
                                  int32_t forced_tiles = 0) {
  RotationOutput out;
  const int32_t tiles = RotationTiles(shape, forced_tiles);
  const int32_t padded_tiles =
      (tiles + kRotationTileRangePad - 1) & ~(kRotationTileRangePad - 1);
  out.tiles = tiles;
  out.padded_tiles = padded_tiles;
  const size_t total =
      static_cast<size_t>(shape.rows) * static_cast<size_t>(shape.input_size);
  const int32_t d = shape.d;
  const int32_t m = shape.input_size / d;
  if (shape.out_format == kRotationOutFp32) {
    out.output_fp32.resize(total);
    out.tile_ranges.resize(
        static_cast<size_t>(shape.rows) * static_cast<size_t>(padded_tiles) * 2,
        0.0f);
  } else {
    out.output_bf16.resize(total);
  }
  const Shape pro_shape = {shape.rows,      shape.input_size, shape.d,
                           shape.two_stage, kQuantNone,       kEmitDequantized};
  for (int32_t r = 0; r < shape.rows; ++r) {
    const size_t row_offset =
        static_cast<size_t>(r) * static_cast<size_t>(shape.input_size);
    const std::vector<float> rotated =
        RotateRowInKernelOrder(x_bf16 + row_offset, rot_d, rot_m, pro_shape);
    if (shape.out_format == kRotationOutBf16) {
      for (int32_t k = 0; k < shape.input_size; ++k) {
        out.output_bf16[row_offset + k] =
            FloatToBf16Bits(rotated[static_cast<size_t>(k)]);
      }
    } else {
      for (int32_t k = 0; k < shape.input_size; ++k) {
        out.output_fp32[row_offset + k] = rotated[static_cast<size_t>(k)];
      }
      for (int32_t t = 0; t < tiles; ++t) {
        int32_t col_begin = 0;
        int32_t col_end = 0;
        if ((d & 3) == 0) {
          const int32_t d4 = d >> 2;
          col_begin = ((t * d4) / tiles) << 2;
          col_end = (((t + 1) * d4) / tiles) << 2;
        } else {
          col_begin = (t * d) / tiles;
          col_end = ((t + 1) * d) / tiles;
        }
        float tmin = 0.0f;
        float tmax = 0.0f;
        for (int32_t p = 0; p < m; ++p) {
          for (int32_t c = col_begin; c < col_end; ++c) {
            const float v = rotated[static_cast<size_t>(p) * d + c];
            tmin = std::fmin(tmin, v);
            tmax = std::fmax(tmax, v);
          }
        }
        const size_t idx =
            (static_cast<size_t>(r) * static_cast<size_t>(padded_tiles) +
             static_cast<size_t>(t)) *
            2;
        out.tile_ranges[idx + 0] = tmin;
        out.tile_ranges[idx + 1] = tmax;
      }
    }
  }
  return out;
}

// What LiteRtNvidiaLaunchRotatedLinearPrologueCodes stores for the prefill
// GEMM: a key's dynamic INT8 codes q in the GEMM's layout, with the rows' zero
// points as their offsets.

inline constexpr int32_t kCodesTileRows = 128;
inline constexpr int32_t kCodesChunk = 128;

// Byte offset of the code of (row, k) in a key's codes: by tile of 128 rows,
// by chunk of 128 input dims, by row of the tile.
inline size_t CodesOffset(int32_t row, int32_t k, int32_t input_size) {
  return static_cast<size_t>(row / kCodesTileRows) * kCodesTileRows *
             static_cast<size_t>(input_size) +
         static_cast<size_t>(k / kCodesChunk) * kCodesTileRows * kCodesChunk +
         static_cast<size_t>(row % kCodesTileRows) * kCodesChunk +
         static_cast<size_t>(k % kCodesChunk);
}

struct CodesOutput {
  // q at CodesOffset: [rows * input_size] for whole tiles of rows; rows that
  // are not a multiple of 128 leave the rest of their last tile zero.
  std::vector<int8_t> codes;
  std::vector<int32_t> row_offset;  // [rows]: zero point
  std::vector<float> row_scale;     // [rows]
  std::vector<float> row_sum;       // [rows]
  std::vector<float> rotated;       // [rows, input_size]: what was quantized
};

// The dynamic INT8 codes q of `values` (QuantizeDynamicInt8's integers are
// q - zero_point), written `stride` bytes apart.
inline void QuantizeDynamicInt8Codes(const float* values, int32_t count,
                                     float* scale, int32_t* zero_point,
                                     int8_t* codes, size_t stride = 1) {
  const DynamicInt8 q = QuantizeDynamicInt8(values, count);
  *scale = q.scale;
  *zero_point = static_cast<int32_t>(q.zero_point);
  for (int32_t i = 0; i < count; ++i) {
    codes[static_cast<size_t>(i) * stride] =
        static_cast<int8_t>(q.integers[static_cast<size_t>(i)] + q.zero_point);
  }
}

// The codes, offsets, scales and sums of FP32 rows [rows, input_size], the
// row sums in the prologue's order (RowSumInKernelOrder).
inline CodesOutput CodesOfRows(const float* rows_fp32, int32_t rows,
                               int32_t input_size) {
  CodesOutput out;
  const size_t tiles =
      (static_cast<size_t>(rows) + kCodesTileRows - 1) / kCodesTileRows;
  out.codes.assign(tiles * kCodesTileRows * static_cast<size_t>(input_size), 0);
  out.row_offset.resize(static_cast<size_t>(rows));
  out.row_scale.resize(static_cast<size_t>(rows));
  out.row_sum.resize(static_cast<size_t>(rows));
  out.rotated.assign(rows_fp32,
                     rows_fp32 + static_cast<size_t>(rows) * input_size);
  std::vector<int8_t> row_codes(static_cast<size_t>(input_size));
  for (int32_t r = 0; r < rows; ++r) {
    const float* row = rows_fp32 + static_cast<size_t>(r) * input_size;
    out.row_sum[static_cast<size_t>(r)] = RowSumInKernelOrder(row, input_size);
    QuantizeDynamicInt8Codes(
        row, input_size, &out.row_scale[static_cast<size_t>(r)],
        &out.row_offset[static_cast<size_t>(r)], row_codes.data());
    for (int32_t k = 0; k < input_size; ++k) {
      out.codes[CodesOffset(r, k, input_size)] =
          row_codes[static_cast<size_t>(k)];
    }
  }
  return out;
}

// Host reference of LiteRtNvidiaLaunchRotatedLinearPrologueCodes's rotated
// key with math == Fp32, bit for bit (shape.quant and shape.emit are not
// read: the row is quantized once, after the rotation).
inline CodesOutput RunPrologueCodes(const Shape& shape, const uint16_t* x_bf16,
                                    const float* rot_d, const float* rot_m) {
  const Shape rotation = {shape.rows,      shape.input_size, shape.d,
                          shape.two_stage, kQuantMain,       kEmitInteger};
  std::vector<float> rotated(static_cast<size_t>(shape.rows) *
                             shape.input_size);
  for (int32_t r = 0; r < shape.rows; ++r) {
    const size_t row_offset = static_cast<size_t>(r) * shape.input_size;
    const std::vector<float> row =
        RotateRowInKernelOrder(x_bf16 + row_offset, rot_d, rot_m, rotation);
    std::memcpy(rotated.data() + row_offset, row.data(),
                row.size() * sizeof(float));
  }
  return CodesOfRows(rotated.data(), shape.rows, shape.input_size);
}

// The sum of a BF16 row in the order of the prefill GEMM's prep kernel, which
// is the order of the unrotated key of
// LiteRtNvidiaLaunchRotatedLinearPrologueCodes: 256 threads, each adding the
// quads tid, tid + 256, ... of the row value by value; a shuffle-down
// reduction per warp; the warps in ascending order. (RowSumInKernelOrder is
// the rotated key's order: a thread adds every 256th value.)
inline float UnrotatedRowSumInPrepOrder(const uint16_t* x_row,
                                        int32_t input_size) {
  const int32_t quads = input_size / 4;
  float per_thread[kThreads];
  for (int t = 0; t < kThreads; ++t) {
    float acc = 0.0f;
    for (int32_t quad = t; quad < quads; quad += kThreads) {
      for (int32_t e = 0; e < 4; ++e) {
        acc += Bf16BitsToFloat(x_row[4 * quad + e]);
      }
    }
    per_thread[t] = acc;
  }
  float total = 0.0f;
  for (int w = 0; w < kWarps; ++w) {
    float lanes[kWarpSize];
    for (int lane = 0; lane < kWarpSize; ++lane) {
      lanes[lane] = per_thread[w * kWarpSize + lane];
    }
    for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
      for (int lane = 0; lane < offset; ++lane) {
        lanes[lane] += lanes[lane + offset];
      }
    }
    total += lanes[0];
  }
  return total;
}

// Host reference of the unrotated key of
// LiteRtNvidiaLaunchRotatedLinearPrologueCodes, bit for bit: the rows of x
// (input_size a multiple of 4) quantized as they are.
inline CodesOutput RunUnrotatedCodes(int32_t rows, int32_t input_size,
                                     const uint16_t* x_bf16) {
  const size_t total = static_cast<size_t>(rows) * input_size;
  std::vector<float> values(total);
  for (size_t i = 0; i < total; ++i) {
    values[i] = Bf16BitsToFloat(x_bf16[i]);
  }
  CodesOutput out = CodesOfRows(values.data(), rows, input_size);
  for (int32_t r = 0; r < rows; ++r) {
    out.row_sum[static_cast<size_t>(r)] = UnrotatedRowSumInPrepOrder(
        x_bf16 + static_cast<size_t>(r) * input_size, input_size);
  }
  return out;
}

// The arithmetic of the tensor-core rotation of
// LiteRtNvidiaLaunchRotatedLinearPrologueCodes (rotated_linear_prologue.h),
// modeled: what its results are up to how a tensor core rounds a step.

// The TF32 halves of an FP32 operand: v rounded to 11 significant bits, half
// away from zero, and what is left of it rounded the same way. Non-finite
// values (exponent all ones) keep their value, matching cvt.rna.tf32.f32.
inline float Tf32Hi(float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  if ((bits & 0x7F800000u) == 0x7F800000u) return v;
  bits = (bits + 0x1000u) & 0xFFFFE000u;
  std::memcpy(&v, &bits, sizeof(bits));
  return v;
}
inline float Tf32Lo(float v) { return Tf32Hi(v - Tf32Hi(v)); }

// One tensor-core step in the model: the accumulator plus eight products,
// each exact, rounded once to FP32, to nearest or toward zero. The hardware's
// rounding of a step is not specified; these are two it may be near.
inline float Tf32ModelStep(double sum, bool toward_zero) {
  float rounded = static_cast<float>(sum);
  if (toward_zero && std::fabs(static_cast<double>(rounded)) > std::fabs(sum)) {
    rounded = std::nextafter(rounded, 0.0f);
  }
  return rounded;
}

// The model's rotated row of one BF16 input row (shape.d > 0; shape.quant is
// not read). Stage d adds, for each 8 input dims in turn, the products of x
// with hi(rot_d) and then with lo(rot_d); stage m adds, for each 8 rows in
// turn, hi(rot_m) hi(y), then hi(rot_m) lo(y), then lo(rot_m) hi(y). Without
// `split` only the hi products are there: single-pass TF32.
inline std::vector<float> RotateRowTf32Model(const uint16_t* x_row_bf16,
                                             const float* rot_d,
                                             const float* rot_m,
                                             const Shape& shape, bool split,
                                             bool toward_zero) {
  const int32_t n = shape.input_size;
  const int32_t d = shape.d;
  const int32_t m = n / d;
  std::vector<float> x(static_cast<size_t>(n));
  for (int32_t k = 0; k < n; ++k) {
    x[static_cast<size_t>(k)] = Bf16BitsToFloat(x_row_bf16[k]);
  }
  std::vector<float> y(static_cast<size_t>(n));
  for (int32_t b = 0; b < m; ++b) {
    const float* in = x.data() + static_cast<size_t>(b) * d;
    for (int32_t o = 0; o < d; ++o) {
      const float* rot_row = rot_d + static_cast<size_t>(o) * d;
      float acc = 0.0f;
      for (int32_t step = 0; step < d; step += 8) {
        double sum = acc;
        for (int32_t i = step; i < step + 8; ++i) {
          sum += static_cast<double>(in[i]) *
                 static_cast<double>(Tf32Hi(rot_row[i]));
        }
        acc = Tf32ModelStep(sum, toward_zero);
        if (split) {
          sum = acc;
          for (int32_t i = step; i < step + 8; ++i) {
            sum += static_cast<double>(in[i]) *
                   static_cast<double>(Tf32Lo(rot_row[i]));
          }
          acc = Tf32ModelStep(sum, toward_zero);
        }
      }
      y[static_cast<size_t>(b) * d + o] = acc;
    }
  }
  if (shape.two_stage == 0) {
    return y;
  }
  std::vector<float> z(static_cast<size_t>(n));
  for (int32_t p = 0; p < m; ++p) {
    const float* rot_row = rot_m + static_cast<size_t>(p) * m;
    for (int32_t j = 0; j < d; ++j) {
      float acc = 0.0f;
      for (int32_t step = 0; step < m; step += 8) {
        double sum = acc;
        for (int32_t k = step; k < step + 8; ++k) {
          sum += static_cast<double>(Tf32Hi(rot_row[k])) *
                 static_cast<double>(Tf32Hi(y[static_cast<size_t>(k) * d + j]));
        }
        acc = Tf32ModelStep(sum, toward_zero);
        if (split) {
          sum = acc;
          for (int32_t k = step; k < step + 8; ++k) {
            sum +=
                static_cast<double>(Tf32Hi(rot_row[k])) *
                static_cast<double>(Tf32Lo(y[static_cast<size_t>(k) * d + j]));
          }
          acc = Tf32ModelStep(sum, toward_zero);
          sum = acc;
          for (int32_t k = step; k < step + 8; ++k) {
            sum +=
                static_cast<double>(Tf32Lo(rot_row[k])) *
                static_cast<double>(Tf32Hi(y[static_cast<size_t>(k) * d + j]));
          }
          acc = Tf32ModelStep(sum, toward_zero);
        }
      }
      z[static_cast<size_t>(p) * d + j] = acc;
    }
  }
  return z;
}

// How far a rotated row and what is quantized from it are from a reference
// row's, in the terms the tensor-core rotation is held to.
struct RowDeviation {
  double rms = 0.0;           // rms(z - ref) / rms(ref)
  double max = 0.0;           // max |z - ref| / max |ref|
  double max_abs = 0.0;       // max |z - ref|
  double cosine = 1.0;        // of z and ref
  double scale = 0.0;         // |scale - ref scale| / ref scale
  double row_sum = 0.0;       // |row_sum - ref row_sum| / sum |ref|
  int32_t zero_point = 0;     // |zp - ref zp|
  int32_t codes_differ = 0;   // elements whose q - zp differ
  int32_t codes_far = 0;      // by more than one
  bool zero_row_kept = true;  // a zero reference row is exactly zero
};

inline RowDeviation DeviationOfRow(const float* z, const float* ref,
                                   int32_t count) {
  RowDeviation out;
  double error2 = 0.0;
  double ref2 = 0.0;
  double z2 = 0.0;
  double dot = 0.0;
  double ref_max = 0.0;
  double ref_abs_sum = 0.0;
  bool z_zero = true;
  for (int32_t i = 0; i < count; ++i) {
    const double e = static_cast<double>(z[i]) - static_cast<double>(ref[i]);
    error2 += e * e;
    ref2 += static_cast<double>(ref[i]) * ref[i];
    z2 += static_cast<double>(z[i]) * z[i];
    dot += static_cast<double>(z[i]) * ref[i];
    out.max_abs = std::fmax(out.max_abs, std::fabs(e));
    ref_max = std::fmax(ref_max, std::fabs(static_cast<double>(ref[i])));
    ref_abs_sum += std::fabs(static_cast<double>(ref[i]));
    z_zero = z_zero && z[i] == 0.0f;
  }
  if (ref_max == 0.0) {
    out.zero_row_kept = z_zero;
    return out;
  }
  out.rms = std::sqrt(error2 / ref2);
  out.max = out.max_abs / ref_max;
  out.cosine = dot / std::sqrt(z2 * ref2);
  const DynamicInt8 q = QuantizeDynamicInt8(z, count);
  const DynamicInt8 q_ref = QuantizeDynamicInt8(ref, count);
  out.scale = std::fabs(static_cast<double>(q.scale) - q_ref.scale) /
              static_cast<double>(q_ref.scale);
  out.zero_point =
      static_cast<int32_t>(std::fabs(q.zero_point - q_ref.zero_point));
  for (int32_t i = 0; i < count; ++i) {
    const float diff = std::fabs(q.integers[static_cast<size_t>(i)] -
                                 q_ref.integers[static_cast<size_t>(i)]);
    out.codes_differ += diff != 0.0f ? 1 : 0;
    out.codes_far += diff > 1.0f ? 1 : 0;
  }
  out.row_sum = std::fabs(static_cast<double>(RowSumInKernelOrder(z, count)) -
                          RowSumInKernelOrder(ref, count)) /
                ref_abs_sum;
  return out;
}

// What the tensor-core rotation's rows must stay within, against the FP32
// rows (DeviationOfRow's terms).
inline constexpr double kTcMaxRowRms = 1e-5;
inline constexpr double kTcMaxRowMax = 5e-5;
inline constexpr double kTcMaxScale = 2e-5;
inline constexpr double kTcMaxRowSum = 1e-5;
inline constexpr double kTcMaxCodesDiffer = 5e-4;    // of the elements
inline constexpr double kTcMaxZeroPointRows = 0.02;  // of the rows

}  // namespace litert::nvidia::rotated_linear_prologue_reference

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_ROTATED_LINEAR_PROLOGUE_REFERENCE_H_
