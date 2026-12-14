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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_ROTATED_LINEAR_REFERENCE_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_ROTATED_LINEAR_REFERENCE_H_

// The odml.rotated_linear composite computed on the host, step by step as
// its definition gives them: what the tests hold the engine's results to.
// Standard C++ only.
//
//   x [rows, I] -> y [rows, O]
//   1. rotation (optional): x read as X [rows, m, d] with m * d == I,
//        X <- X Rd^T       (along d: X[r][j][.] <- Rd X[r][j][.])
//        X <- Rm X         (along m, only with Rm)
//   2. activation quantization (act_quant) of the rotated x
//   3. y = x_rot W^T (+ bias), W [O, I] = code * scale, or
//      (code + 0.5) * scale for a centered weight
//   4. quantization of y to symmetric INT8 and back (out_scale, optional)
//
// Quantized activations enter a product as their integers and the scale
// multiplies the sum, as the kernels of the engine compute them:
//   static_int8   a = clamp(round(x / in_scale), -128, 127), y = in_scale *
//                 sum(a * w)
//   dynamic_int8  per row: a = q - zero_point, y = scale * sum(a * w), with
//                 scale, zero_point and q of the row's own range
//                 (DynamicInt8)
// The term of a centered weight, 0.5 * scale * sum(x_rot), sums the float
// rotated x, also when the product reads quantized activations: that is the
// decomposition's term.
//
// Sums accumulate in double, in the order of the index, and each step gives
// float values: where every value is a small integer times a power of two
// the results are exact, whatever the order an engine sums in.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace litert::nvidia::rotated_linear_reference {

// Rounds to the nearest integer, a tie to the even one: the rounding of the
// engine's layers (and of XNNPACK's quantization; TFLite's portable kernels
// round a tie away from zero).
inline float RoundHalfToEven(float value) {
  const float floor = std::floor(value);
  const float rest = value - floor;
  if (rest > 0.5f) return floor + 1.0f;
  if (rest < 0.5f) return floor;
  return std::fmod(floor, 2.0f) == 0.0f ? floor : floor + 1.0f;
}

// The value of the FLOAT16 bits `half`.
inline float HalfToFloat(uint16_t half) {
  const int exponent = (half >> 10) & 0x1f;
  const int mantissa = half & 0x3ff;
  const float sign = (half & 0x8000) != 0 ? -1.0f : 1.0f;
  if (exponent == 0) {
    return sign * std::ldexp(static_cast<float>(mantissa), -24);
  }
  if (exponent == 31) {
    return mantissa == 0 ? sign * std::numeric_limits<float>::infinity()
                         : std::numeric_limits<float>::quiet_NaN();
  }
  return sign * std::ldexp(1.0f + static_cast<float>(mantissa) / 1024.0f,
                           exponent - 15);
}

// The `count` codes of `bits` bits (8, 4 or 2) densely packed in `bytes`:
// two's complement, the first code in the low bits of the first byte.
inline std::vector<float> UnpackCodes(const uint8_t* bytes, size_t count,
                                      int bits) {
  std::vector<float> codes(count);
  const int per_byte = 8 / bits;
  const int mask = (1 << bits) - 1;
  const int sign = 1 << (bits - 1);
  for (size_t i = 0; i < count; ++i) {
    const int raw = (bytes[i / per_byte] >> ((i % per_byte) * bits)) & mask;
    codes[i] = static_cast<float>((raw ^ sign) - sign);
  }
  return codes;
}

// The values (code - zero_point) * scale of the codes [rows, columns] of a
// factor with one scale and one zero point per row, or one of each for the
// tensor (vectors of one value).
inline std::vector<float> Dequantize(const std::vector<float>& codes, int rows,
                                     int columns,
                                     const std::vector<float>& scales,
                                     const std::vector<int64_t>& zero_points) {
  std::vector<float> values(codes.size());
  for (int r = 0; r < rows; ++r) {
    const float scale = scales.size() == 1 ? scales[0] : scales[r];
    const float zero_point = static_cast<float>(
        zero_points.empty()
            ? 0
            : (zero_points.size() == 1 ? zero_points[0] : zero_points[r]));
    for (int c = 0; c < columns; ++c) {
      const size_t i = static_cast<size_t>(r) * columns + c;
      values[i] = (codes[i] - zero_point) * scale;
    }
  }
  return values;
}

// The dynamic asymmetric INT8 quantization of one row of activations (the
// TFLite hybrid kernels' AsymmetricQuantizeFloats), in float arithmetic:
//   rmin = min(min(row), 0), rmax = max(max(row), 0), range = rmax - rmin
//   scale = range / 255, inv = 255 / max(range, 1e-30)
//   zero_point = clamp(round(-128 - rmin * inv), -128, 127)
//   q = clamp(round(x * inv + zero_point), -128, 127)
// A row of zeros has scale 0 and integers 0.
struct DynamicInt8 {
  float scale = 0.0f;
  float zero_point = 0.0f;
  // q - zero_point of each value: integers in [-255, 255].
  std::vector<float> integers;
};

inline DynamicInt8 QuantizeDynamicInt8(const float* row, int size) {
  float rmin = 0.0f;
  float rmax = 0.0f;
  for (int i = 0; i < size; ++i) {
    rmin = std::min(rmin, row[i]);
    rmax = std::max(rmax, row[i]);
  }
  const float range = rmax - rmin;
  const float inv = 255.0f / std::max(range, 1e-30f);
  DynamicInt8 result;
  result.scale = range / 255.0f;
  result.zero_point = std::min(
      std::max(RoundHalfToEven(-128.0f - rmin * inv), -128.0f), 127.0f);
  result.integers.resize(size);
  for (int i = 0; i < size; ++i) {
    const float q = std::min(
        std::max(RoundHalfToEven(row[i] * inv + result.zero_point), -128.0f),
        127.0f);
    result.integers[i] = q - result.zero_point;
  }
  return result;
}

// The integer clamp(round(value / scale), -128, 127) of the symmetric INT8
// quantization with `scale`.
inline float QuantizeStaticInt8(float value, float scale) {
  return std::min(std::max(RoundHalfToEven(value / scale), -128.0f), 127.0f);
}

enum class ActQuant { kNone, kDynamicInt8, kStaticInt8 };

// How dynamic_int8 quantizes (RotatedLinearDynamicInt8 of
// rotated_linear_op.h).
enum class Form {
  // The rows of the rotated x, before the product with the weight.
  kSpec,
  // Also the rows that enter each rotation product: the d values of each
  // block before Rd, then the m values of each column before Rm, as the
  // hybrid FULLY_CONNECTED ops of the decomposition do.
  kReference,
  // Nothing.
  kFloat,
};

// A composite with its factors as values on the host.
struct Linear {
  int in_features = 0;
  int out_features = 0;
  // The weight [O, I]: the codes of a quantized weight, or the values of a
  // float one with `scales` of ones.
  std::vector<float> weight;
  // The scales of the weight: [O] (one per row) or [O, I / scale_block] (one
  // per row and block of `scale_block` columns).
  std::vector<float> scales;
  int scale_block = 0;
  // The weight stands for (code + 0.5) * scale (INT2).
  bool centered = false;
  // [O], or empty.
  std::vector<float> bias;
  // The rotation factors as values: rot_d [d, d], and rot_m [m, m] or empty.
  // d == 0: no rotation.
  int d = 0;
  int m = 0;
  std::vector<float> rot_d;
  std::vector<float> rot_m;
  ActQuant act_quant = ActQuant::kNone;
  float in_scale = 0.0f;
  // 0: none.
  float out_scale = 0.0f;
};

// The scale of the weight's row `o` at column `k`.
inline float WeightScale(const Linear& linear, int o, int k) {
  if (linear.scale_block == 0) {
    return linear.scales[o];
  }
  const int blocks = linear.in_features / linear.scale_block;
  return linear
      .scales[static_cast<size_t>(o) * blocks + k / linear.scale_block];
}

// Step 1: x [rows, I] rotated. With Form::kReference and act_quant
// dynamic_int8 the rows that enter each product are quantized first.
inline std::vector<float> Rotate(const Linear& linear,
                                 const std::vector<float>& x, int rows,
                                 Form form = Form::kSpec) {
  if (linear.d == 0) {
    return x;
  }
  const int d = linear.d;
  const int m = linear.in_features / d;
  const bool quantize =
      form == Form::kReference && linear.act_quant == ActQuant::kDynamicInt8;
  std::vector<float> rotated(x.size());
  // Along d: each block [d] of x by Rd.
  for (int block = 0; block < rows * m; ++block) {
    const float* in = x.data() + static_cast<size_t>(block) * d;
    float* out = rotated.data() + static_cast<size_t>(block) * d;
    DynamicInt8 q;
    float scale = 1.0f;
    if (quantize) {
      q = QuantizeDynamicInt8(in, d);
      in = q.integers.data();
      scale = q.scale;
    }
    for (int o = 0; o < d; ++o) {
      double sum = 0.0;
      for (int i = 0; i < d; ++i) {
        sum += static_cast<double>(in[i]) *
               linear.rot_d[static_cast<size_t>(o) * d + i];
      }
      out[o] =
          quantize ? scale * static_cast<float>(sum) : static_cast<float>(sum);
    }
  }
  if (linear.rot_m.empty()) {
    return rotated;
  }
  // Along m: each column [m] of the blocks of a row by Rm.
  std::vector<float> result(x.size());
  std::vector<float> column(m);
  for (int r = 0; r < rows; ++r) {
    for (int o = 0; o < d; ++o) {
      for (int j = 0; j < m; ++j) {
        column[j] = rotated[(static_cast<size_t>(r) * m + j) * d + o];
      }
      const float* in = column.data();
      DynamicInt8 q;
      float scale = 1.0f;
      if (quantize) {
        q = QuantizeDynamicInt8(in, m);
        in = q.integers.data();
        scale = q.scale;
      }
      for (int p = 0; p < m; ++p) {
        double sum = 0.0;
        for (int j = 0; j < m; ++j) {
          sum += static_cast<double>(
                     linear.rot_m[static_cast<size_t>(p) * m + j]) *
                 in[j];
        }
        result[(static_cast<size_t>(r) * m + p) * d + o] =
            quantize ? scale * static_cast<float>(sum)
                     : static_cast<float>(sum);
      }
    }
  }
  return result;
}

// The composite of x [rows, I]: y [rows, O].
inline std::vector<float> Evaluate(const Linear& linear,
                                   const std::vector<float>& x, int rows,
                                   Form form = Form::kSpec) {
  const int features = linear.in_features;
  const int outputs = linear.out_features;
  const std::vector<float> rotated = Rotate(linear, x, rows, form);
  std::vector<float> y(static_cast<size_t>(rows) * outputs);
  std::vector<float> activation(features);
  for (int r = 0; r < rows; ++r) {
    const float* row = rotated.data() + static_cast<size_t>(r) * features;
    // Step 2: the activations the product reads, and the scale of its sum.
    float scale = 1.0f;
    bool scaled = false;
    if (linear.act_quant == ActQuant::kStaticInt8) {
      for (int k = 0; k < features; ++k) {
        activation[k] = QuantizeStaticInt8(row[k], linear.in_scale);
      }
      scale = linear.in_scale;
      scaled = true;
    } else if (linear.act_quant == ActQuant::kDynamicInt8 &&
               form != Form::kFloat) {
      const DynamicInt8 q = QuantizeDynamicInt8(row, features);
      activation = q.integers;
      scale = q.scale;
      scaled = true;
    } else {
      activation.assign(row, row + features);
    }
    // The sum of the float rotated row, for a centered weight.
    double row_sum = 0.0;
    for (int k = 0; k < features; ++k) {
      row_sum += row[k];
    }
    for (int o = 0; o < outputs; ++o) {
      // Step 3.
      double sum = 0.0;
      for (int k = 0; k < features; ++k) {
        sum += static_cast<double>(activation[k]) *
               linear.weight[static_cast<size_t>(o) * features + k] *
               WeightScale(linear, o, k);
      }
      float value = static_cast<float>(sum);
      if (scaled) {
        value *= scale;
      }
      if (linear.centered) {
        value += static_cast<float>(0.5 * linear.scales[o] * row_sum);
      }
      if (!linear.bias.empty()) {
        value += linear.bias[o];
      }
      // Step 4.
      if (linear.out_scale > 0.0f) {
        value = QuantizeStaticInt8(value, linear.out_scale) * linear.out_scale;
      }
      y[static_cast<size_t>(r) * outputs + o] = value;
    }
  }
  return y;
}

// The composite with the rotation as one matrix and the weight as values:
// y = (W_real K) x with K = Rm (x) Rd the Kronecker product, without
// activation quantization, bias terms included. What the stepwise
// evaluation of a composite with act_quant none must equal.
inline std::vector<float> EvaluateDense(const Linear& linear,
                                        const std::vector<float>& x, int rows) {
  const int features = linear.in_features;
  const int outputs = linear.out_features;
  const int d = linear.d;
  const int m = d == 0 ? 0 : features / d;
  std::vector<float> y(static_cast<size_t>(rows) * outputs);
  std::vector<double> rotated(features);
  for (int r = 0; r < rows; ++r) {
    const float* row = x.data() + static_cast<size_t>(r) * features;
    for (int k = 0; k < features; ++k) {
      if (d == 0) {
        rotated[k] = row[k];
        continue;
      }
      // K[(p, o), (j, i)] = Rm[p][j] * Rd[o][i].
      const int p = k / d;
      const int o = k % d;
      double sum = 0.0;
      for (int j = 0; j < m; ++j) {
        const double rm = linear.rot_m.empty()
                              ? (j == p ? 1.0 : 0.0)
                              : linear.rot_m[static_cast<size_t>(p) * m + j];
        if (rm == 0.0) continue;
        for (int i = 0; i < d; ++i) {
          sum += rm * linear.rot_d[static_cast<size_t>(o) * d + i] *
                 row[static_cast<size_t>(j) * d + i];
        }
      }
      rotated[k] = sum;
    }
    for (int o = 0; o < outputs; ++o) {
      double sum = 0.0;
      for (int k = 0; k < features; ++k) {
        const double code =
            linear.weight[static_cast<size_t>(o) * features + k] +
            (linear.centered ? 0.5 : 0.0);
        sum += code * WeightScale(linear, o, k) * rotated[k];
      }
      if (!linear.bias.empty()) {
        sum += linear.bias[o];
      }
      y[static_cast<size_t>(r) * outputs + o] = static_cast<float>(sum);
    }
  }
  return y;
}

}  // namespace litert::nvidia::rotated_linear_reference

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_ROTATED_LINEAR_REFERENCE_H_
