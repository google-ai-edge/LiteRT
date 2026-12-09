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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_ROTATED_LINEAR_GRAPH_CASES_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_ROTATED_LINEAR_GRAPH_CASES_H_

// The models and inputs that rotated_linear_graph_test runs on a GPU, and
// what the host reference expects of them. They are here, without TensorRT,
// so that a test without a GPU (rotated_linear_graph_cases_test) holds
// everything about them that does not need the engine: that the plugin
// takes each composite, and that the data tells a right result from the
// wrong ones a test is there to catch.
//
// The engine carries activations in BF16, so x has values BF16 holds, the
// scales are small integers times powers of two, and where a test wants
// equality every value on the way has at most 8 significant bits.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "litert/vendors/nvidia/compiler/rotated_linear_reference.h"
#include "litert/vendors/nvidia/compiler/rotated_linear_test_model.h"
#include "tflite/schema/schema_generated.h"

namespace litert::nvidia::rotated_linear_cases {

namespace reference = rotated_linear_reference;

using rotated_linear_test::Factor;
using rotated_linear_test::Float32;
using rotated_linear_test::Int2PerRow;
using rotated_linear_test::Int4PerRow;
using rotated_linear_test::Int8PerRow;
using rotated_linear_test::Record;
using rotated_linear_test::Spec;

// The same values on every platform.
class Random {
 public:
  explicit Random(uint32_t seed) : state_(seed * 2654435761u + 7u) {}
  uint32_t Next() {
    state_ = state_ * 1664525u + 1013904223u;
    return state_ >> 8;
  }
  // An integer in [low, high].
  int Int(int low, int high) {
    return low +
           static_cast<int>(Next() % static_cast<uint32_t>(high - low + 1));
  }
  std::vector<uint8_t> Bytes(size_t count) {
    std::vector<uint8_t> bytes(count);
    for (uint8_t& byte : bytes) byte = static_cast<uint8_t>(Next());
    return bytes;
  }

 private:
  uint32_t state_;
};

// The float BF16 holds nearest to `value` (a tie to the even one): what the
// engine makes of a FLOAT32 input.
inline float RoundToBf16(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t rest = bits & 0xffffu;
  bits &= 0xffff0000u;
  if (rest > 0x8000u || (rest == 0x8000u && (bits & 0x10000u) != 0)) {
    bits += 0x10000u;
  }
  float rounded = 0.0f;
  std::memcpy(&rounded, &bits, sizeof(rounded));
  return rounded;
}

inline int Bits(tflite::TensorType type) {
  return type == tflite::TensorType_INT8
             ? 8
             : (type == tflite::TensorType_INT4
                    ? 4
                    : (type == tflite::TensorType_INT2 ? 2 : 0));
}

// `codes` of `bits` bits, densely packed from the low bits of each byte.
inline std::vector<uint8_t> PackCodes(const std::vector<int>& codes, int bits) {
  const int per_byte = 8 / bits;
  std::vector<uint8_t> bytes((codes.size() + per_byte - 1) / per_byte, 0);
  for (size_t i = 0; i < codes.size(); ++i) {
    bytes[i / per_byte] |= static_cast<uint8_t>((codes[i] & ((1 << bits) - 1))
                                                << ((i % per_byte) * bits));
  }
  return bytes;
}

// The values of the factor [rows, columns] of `factor`, whose bytes the case
// gave: codes without their scale for a quantized one.
inline std::vector<float> FactorCodes(const Factor& factor, int rows,
                                      int columns) {
  const size_t count = static_cast<size_t>(rows) * columns;
  if (factor.type == tflite::TensorType_FLOAT32) {
    std::vector<float> values(count);
    std::memcpy(values.data(), factor.bytes.data(), count * sizeof(float));
    return values;
  }
  return reference::UnpackCodes(factor.bytes.data(), count, Bits(factor.type));
}

// The values of a rotation factor [n, n].
inline std::vector<float> RotationValues(const Factor& factor, int n) {
  std::vector<float> codes = FactorCodes(factor, n, n);
  if (factor.record == Record::kNone) {
    return codes;
  }
  std::vector<float> scales;
  for (int row = 0; row < (factor.record == Record::kPerTensor ? 1 : n);
       ++row) {
    scales.push_back(rotated_linear_test::RowScale(factor, row));
  }
  return reference::Dequantize(codes, n, n, scales, {factor.zero_point});
}

inline std::vector<float> Transposed(const std::vector<float>& matrix, int n) {
  std::vector<float> result(matrix.size());
  for (int r = 0; r < n; ++r) {
    for (int c = 0; c < n; ++c) {
      result[static_cast<size_t>(c) * n + r] =
          matrix[static_cast<size_t>(r) * n + c];
    }
  }
  return result;
}

// The composite of `spec` for the host reference: the first of the main
// graph, or with `copy` the one of the weight spec.more_weights[copy - 1].
// The case gave the bytes of every factor.
inline reference::Linear ReferenceOf(const Spec& spec, size_t copy = 0) {
  Factor weight = spec.weight;
  if (copy > 0) {
    weight.bytes = spec.more_weights[copy - 1];
  }
  reference::Linear linear;
  linear.in_features = spec.x_shape.back();
  linear.out_features = spec.out_features;
  linear.weight = FactorCodes(weight, linear.out_features, linear.in_features);
  if (weight.record == Record::kBlocksOf32) {
    // The test model's block scales are 1.
    linear.scale_block = 32;
    linear.scales.assign(
        static_cast<size_t>(linear.out_features) * (linear.in_features / 32),
        1.0f);
  } else {
    for (int row = 0; row < linear.out_features; ++row) {
      linear.scales.push_back(weight.record == Record::kNone
                                  ? 1.0f
                                  : rotated_linear_test::RowScale(weight, row));
    }
  }
  // The plugin takes an INT2 weight as centered.
  linear.centered = weight.type == tflite::TensorType_INT2;
  if (spec.bias) {
    linear.bias = spec.bias_values;
  }
  if (spec.d != 0) {
    linear.d = spec.d;
    linear.m = linear.in_features / spec.d;
    linear.rot_d = RotationValues(spec.rot, linear.d);
    if (spec.rot_m) {
      Factor rot_m = spec.rot;
      rot_m.bytes = spec.rot_m_bytes;
      rot_m.scales = spec.rot_m_scales;
      linear.rot_m = RotationValues(rot_m, linear.m);
    }
  }
  linear.act_quant = spec.act_quant == "none"
                         ? reference::ActQuant::kNone
                         : (spec.act_quant == "static_int8"
                                ? reference::ActQuant::kStaticInt8
                                : reference::ActQuant::kDynamicInt8);
  linear.in_scale = spec.in_scale;
  linear.out_scale = spec.out_scale;
  return linear;
}

inline int Rows(const Spec& spec) {
  int rows = 1;
  for (size_t i = 0; i + 1 < spec.x_shape.size(); ++i) {
    rows *= spec.x_shape[i];
  }
  return rows;
}

// Random codes for every factor of `spec`, and rotation factors that are
// not symmetric.
inline void FillFactors(Spec* spec, uint32_t seed) {
  Random random(seed);
  const int features = spec->x_shape.back();
  const size_t weight_count =
      static_cast<size_t>(spec->out_features) * features;
  if (spec->weight.type == tflite::TensorType_FLOAT32) {
    std::vector<float> values(weight_count);
    for (float& value : values) {
      value = static_cast<float>(random.Int(-64, 64)) / 64.0f;
    }
    spec->weight.bytes.resize(weight_count * sizeof(float));
    std::memcpy(spec->weight.bytes.data(), values.data(),
                spec->weight.bytes.size());
  } else {
    spec->weight.bytes = random.Bytes(
        rotated_linear_test::PackedBytes(spec->weight.type, weight_count));
  }
  if (spec->d != 0) {
    const int d = spec->d;
    const int m = features / d;
    const auto codes = [&](int n) {
      if (spec->rot.type == tflite::TensorType_FLOAT32) {
        std::vector<float> values(static_cast<size_t>(n) * n);
        for (float& value : values) {
          value = static_cast<float>(random.Int(-32, 32)) / 64.0f;
        }
        std::vector<uint8_t> bytes(values.size() * sizeof(float));
        std::memcpy(bytes.data(), values.data(), bytes.size());
        return bytes;
      }
      // Small codes: the rotated values stay near those of x. A factor of
      // one value is not zero.
      std::vector<int> small(static_cast<size_t>(n) * n);
      for (int& code : small) code = random.Int(-4, 4);
      if (n == 1) small[0] = 3;
      return PackCodes(small, Bits(spec->rot.type));
    };
    spec->rot.bytes = codes(d);
    spec->rot_m_bytes = codes(m);
  }
  if (spec->bias) {
    spec->bias_values.resize(spec->out_features);
    for (float& value : spec->bias_values) {
      value = static_cast<float>(random.Int(-16, 16)) / 8.0f;
    }
  }
}

// x [rows, I] with values BF16 holds: integers in [-100, 100] over 16.
inline std::vector<float> RandomX(const Spec& spec, uint32_t seed) {
  Random random(seed);
  std::vector<float> x(static_cast<size_t>(Rows(spec)) * spec.x_shape.back());
  for (float& value : x) {
    value = static_cast<float>(random.Int(-100, 100)) / 16.0f;
  }
  return x;
}

inline float LargestMagnitude(const std::vector<float>& values) {
  float largest = 0.0f;
  for (const float value : values) {
    largest = std::max(largest, std::fabs(value));
  }
  return largest;
}

inline float LargestDifference(const std::vector<float>& a,
                               const std::vector<float>& b) {
  float largest = 0.0f;
  for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
    largest = std::max(largest, std::fabs(a[i] - b[i]));
  }
  return largest;
}

// A model and its input.
struct Case {
  std::string name;
  Spec spec;
  std::vector<float> x;

  int rows() const { return Rows(spec); }

  // The composites of the model: they read one x.
  size_t composites() const { return 1 + spec.more_weights.size(); }

  // What the engine may differ from the reference by, as a share of the
  // largest result. The engine carries the product and the result in BF16
  // (8 significant bits) and its kernels sum in their own order; over many
  // rows the products run on kernels that quantize their activations on the
  // way.
  float tolerance() const { return rows() > 8 ? 0.05f : 0.02f; }

  std::vector<float> Expected(reference::Form form, size_t copy = 0) const {
    return reference::Evaluate(ReferenceOf(spec, copy), x, rows(), form);
  }
};

// A composite over 64 features with 16 results, and its rotation: 0 none,
// 1 rot_d [16, 16], 2 rot_d [16, 16] with rot_m [4, 4].
inline Spec Base(int rotation, int rows) {
  Spec spec;
  spec.x_shape = {1, rows, 64};
  spec.out_features = 16;
  spec.weight = Int4PerRow();
  if (rotation >= 1) {
    spec.d = 16;
  }
  spec.rot_m = rotation == 2;
  // Rotation factors of small codes times 1/16.
  spec.rot.scale = 0.0625f;
  spec.rot.record = Record::kPerTensor;
  return spec;
}

inline Case MakeCase(const std::string& name, Spec spec, uint32_t seed,
                     int composites = 1) {
  Case c;
  c.name = name;
  FillFactors(&spec, seed);
  for (int copy = 1; copy < composites; ++copy) {
    spec.more_weights.push_back(
        Random(seed + 5000 + copy).Bytes(spec.weight.bytes.size()));
  }
  c.x = RandomX(spec, seed + 1000);
  c.spec = std::move(spec);
  return c;
}

// Rotations, activation quantizations, weight types and rows: a decode step,
// the rows of a verify step, and a prefill chunk.
inline std::vector<Case> MatrixCases() {
  std::vector<Case> cases;
  uint32_t seed = 10;
  for (const int rotation : {0, 1, 2}) {
    for (const char* act_quant : {"dynamic_int8", "none", "static_int8"}) {
      for (const Factor& weight : {Int4PerRow(), Int8PerRow()}) {
        for (const int rows : {1, 8, 128}) {
          Spec spec = Base(rotation, rows);
          spec.act_quant = act_quant;
          spec.in_scale = spec.act_quant == "static_int8" ? 0.125f : 0.0f;
          spec.weight = weight;
          cases.push_back(MakeCase("rotation " + std::to_string(rotation) +
                                       " " + act_quant + " bits " +
                                       std::to_string(Bits(weight.type)) +
                                       " rows " + std::to_string(rows),
                                   spec, ++seed));
        }
      }
    }
  }
  return cases;
}

// Centered INT2 non-GEMM fallback cases (rows % 128 != 0 and K % 64 != 0).
inline Case CenteredInt2NonGemmRows() {
  Spec spec = Base(/*rotation=*/1, /*rows=*/16);
  spec.weight = Int2PerRow();
  return MakeCase("centered int2 fallback non-gemm rows=16", spec, 513);
}

inline Case CenteredInt2NonGemmK() {
  Spec spec = Base(/*rotation=*/1, /*rows=*/128);
  spec.x_shape = {1, 128, 32};
  spec.d = 8;
  spec.weight = Int2PerRow();
  Case c = MakeCase("centered int2 fallback non-gemm k=32", spec, 512);
  for (float& value : c.x) {
    value += 0.5f;
  }
  return c;
}

// INT2 weights, which the plugin takes as centered.
inline std::vector<Case> CenteredCases() {
  std::vector<Case> cases;
  uint32_t seed = 100;
  for (const int rotation : {0, 1, 2}) {
    for (const int rows : {1, 8, 128}) {
      Spec spec = Base(rotation, rows);
      spec.weight = Int2PerRow();
      cases.push_back(MakeCase("centered, rotation " +
                                   std::to_string(rotation) + " rows " +
                                   std::to_string(rows),
                               spec, ++seed));
    }
  }
  cases.push_back(CenteredInt2NonGemmRows());
  cases.push_back(CenteredInt2NonGemmK());
  return cases;
}

// The other operands, attributes and records.
inline std::vector<Case> OperandCases() {
  std::vector<Case> cases;
  {
    Spec spec = Base(2, 8);
    spec.bias = true;
    cases.push_back(MakeCase("bias", spec, 201));
  }
  {
    Spec spec = Base(2, 8);
    spec.out_scale = 0.25f;
    cases.push_back(MakeCase("out_scale", spec, 202));
  }
  {
    Spec spec = Base(2, 8);
    spec.act_quant = "static_int8";
    spec.in_scale = 0.125f;
    spec.out_scale = 0.25f;
    spec.bias = true;
    spec.order = "bmd";
    cases.push_back(MakeCase("static, bias, out_scale", spec, 203));
  }
  {
    Spec spec = Base(2, 8);
    spec.weight = Float32();
    cases.push_back(MakeCase("float weight", spec, 204));
  }
  for (const auto type : {tflite::TensorType_INT8, tflite::TensorType_INT4}) {
    Spec spec = Base(2, 8);
    spec.weight = {type, Record::kPerTensor, 0.03125f};
    cases.push_back(
        MakeCase("per-tensor weight of " + std::to_string(Bits(type)) + " bits",
                 spec, 205));
  }
  {
    Spec spec = Base(2, 8);
    spec.weight = {tflite::TensorType_INT4, Record::kBlocksOf32};
    cases.push_back(MakeCase("blocks of 32 columns", spec, 206));
  }
  for (const auto type : {tflite::TensorType_INT8, tflite::TensorType_INT4}) {
    // Rotation factors with a scale and a zero point per row.
    Spec spec = Base(2, 8);
    spec.rot = {type, Record::kPerRow, 0.03125f, /*zero_point=*/1};
    cases.push_back(
        MakeCase("rotation codes of " + std::to_string(Bits(type)) + " bits",
                 spec, 207));
  }
  {
    Spec spec = Base(2, 8);
    spec.rot = Float32();
    cases.push_back(MakeCase("float rotation", spec, 208));
  }
  {
    Spec spec = Base(2, 8);
    spec.x_type = tflite::TensorType_FLOAT16;
    cases.push_back(MakeCase("float16 x", spec, 209));
  }
  return cases;
}

// Other shapes of x and of the factors.
inline std::vector<Case> ShapeCases() {
  std::vector<Case> cases;
  {
    Spec spec = Base(2, 8);
    spec.x_shape = {8, 64};
    cases.push_back(MakeCase("x of rank 2", spec, 301));
  }
  {
    Spec spec = Base(2, 8);
    spec.x_shape = {2, 1, 4, 64};
    cases.push_back(MakeCase("x of rank 4", spec, 302));
  }
  {
    // rot_m of one block.
    Spec spec = Base(2, 8);
    spec.d = 64;
    cases.push_back(MakeCase("one block", spec, 303));
  }
  {
    // 24 features: no CUDA kernel takes them, TensorRT's layers do.
    Spec spec = Base(0, 8);
    spec.x_shape = {1, 8, 24};
    spec.d = 8;
    spec.rot_m = true;
    cases.push_back(MakeCase("features no kernel takes", spec, 304));
  }
  {
    // An odd number of results and of packed values.
    Spec spec = Base(1, 3);
    spec.out_features = 5;
    cases.push_back(MakeCase("five results", spec, 305));
  }
  return cases;
}

// Models with several composites that read one x through the same rotation
// and activation quantization, each with a weight of its own: the lowering
// computes the rotated and quantized activations once for them.
inline std::vector<Case> SharedCases() {
  std::vector<Case> cases;
  cases.push_back(MakeCase("three composites of one x", Base(2, 8), 401, 3));
  {
    Spec spec = Base(2, 1);
    spec.weight = Int2PerRow();
    cases.push_back(MakeCase("two centered composites of one x", spec, 402, 2));
  }
  {
    Spec spec = Base(0, 8);
    spec.act_quant = "none";
    cases.push_back(
        MakeCase("two unrotated float composites of one x", spec, 403, 2));
  }
  {
    Spec spec = Base(1, 128);
    spec.act_quant = "static_int8";
    spec.in_scale = 0.125f;
    spec.weight = Int8PerRow();
    cases.push_back(
        MakeCase("two static composites of one x, many rows", spec, 404, 2));
  }
  return cases;
}

inline Case CaptureControlOneRow() {
  return MakeCase("capture control int4 unrotated 1 row", Base(0, 1), 501);
}

inline Case CaptureControl128Rows() {
  Spec spec = Base(0, 128);
  spec.weight = {tflite::TensorType_INT4, Record::kBlocksOf32};
  return MakeCase("capture control int4 block32 unrotated 128 rows", spec, 502);
}

inline Case CaptureTensorRtInt4128Rows() {
  return MakeCase("capture tensorrt int4 unrotated 128 rows", Base(0, 128),
                  503);
}

inline Case CaptureCenteredInt2128Rows() {
  Spec spec = Base(0, 128);
  spec.weight = Int2PerRow();
  return MakeCase("capture centered int2 unrotated 128 rows", spec, 504);
}

inline Case CaptureCenteredInt2GemmK64() {
  Spec spec = Base(/*rotation=*/1, /*rows=*/128);
  spec.x_shape = {1, 128, 64};
  spec.out_features = 32;
  spec.d = 16;
  spec.weight = Int2PerRow();
  return MakeCase("capture centered int2 gemm k=64 n=32 rows=128", spec, 509);
}

inline Case CaptureCenteredInt2GemmK128() {
  Spec spec = Base(/*rotation=*/2, /*rows=*/128);
  spec.x_shape = {1, 128, 128};
  spec.out_features = 32;
  spec.d = 16;
  spec.rot_m = true;
  spec.weight = Int2PerRow();
  return MakeCase("capture centered int2 gemm k=128 n=32 rows=128", spec, 510);
}

inline Case CaptureRotatedOneRow() {
  return MakeCase("capture rot_d+rot_m 1 row", Base(2, 1), 505);
}

inline Case CaptureRotated128Rows() {
  Spec spec = Base(2, 128);
  spec.weight = {tflite::TensorType_INT4, Record::kBlocksOf32};
  return MakeCase("capture rot_d+rot_m 128 rows", spec, 506);
}

inline Case RotatedNoneOneRow() {
  Spec spec = Base(/*rotation=*/1, /*rows=*/1);
  spec.act_quant = "none";
  return MakeCase("rotated none 1 row", spec, 601);
}

// Single-stage rotation with d = 272 > 256, outside prologue Supports limits:
// verifies clean fallback to TensorRT-layer lowering when prologue is enabled.
inline Case PrologueFallbackD272() {
  Spec spec = Base(/*rotation=*/1, /*rows=*/1);
  spec.x_shape = {1, 1, 272};
  spec.out_features = 8;
  spec.d = 272;
  return MakeCase("prologue fallback d=272", spec, 602);
}

// Isolated single-construct cases for CUDA graph capture diagnostics and
// regression testing.
inline std::vector<Case> CaptureCases() {
  return {
      CaptureControlOneRow(),       CaptureControl128Rows(),
      CaptureTensorRtInt4128Rows(), CaptureCenteredInt2128Rows(),
      CaptureCenteredInt2GemmK64(), CaptureCenteredInt2GemmK128(),
      CaptureRotatedOneRow(),       CaptureRotated128Rows(),
  };
}

inline std::vector<Case> AllCases() {
  std::vector<Case> cases = MatrixCases();
  for (auto more :
       {CenteredCases(), OperandCases(), ShapeCases(), SharedCases(),
        CaptureCases(),
        std::vector<Case>{RotatedNoneOneRow(), PrologueFallbackD272()}}) {
    cases.insert(cases.end(), more.begin(), more.end());
  }
  return cases;
}

// A model of exact values, on which the three forms of dynamic_int8 give
// three results: 2 rows of 16 features in 2 blocks of 8, rot_d alone.
//
// Every block of x holds -64 and 63.5, so every range is [-64, 63.5]: a step
// of 0.5 with zero at the code 0, and values on that grid quantize to
// themselves. Positions 1 and 2 of each block hold 0.3, off the grid (BF16
// holds 0.30078125 for it).
//
// rot_d moves position i + 1 to i (the last from 0), and position 0 also
// receives position 2: y0 = x1 + x2. It is not symmetric.
//   float      y0 = 0.6015625
//   spec       y0 quantizes to 0.5
//   reference  x1 and x2 quantize to 0.5 each before the product: y0 = 1
// The weight reads one position per result by 1, -2 or -1 over 8, so every
// product has the significant bits of one activation. The first result
// reads y0 of the first block by 1/8.
inline Case ExactCase(const Factor& weight) {
  Case exact;
  exact.name =
      "exact, weight of " + std::to_string(Bits(weight.type)) + " bits";
  Spec& spec = exact.spec;
  spec.x_shape = {1, 2, 16};
  spec.out_features = 16;
  spec.d = 8;
  spec.rot = {tflite::TensorType_INT8, Record::kPerTensor, 0.015625f};
  std::vector<int> rotation(64, 0);
  for (int o = 0; o < 8; ++o) {
    rotation[o * 8 + (o + 1) % 8] = 64;  // 1.0
  }
  rotation[0 * 8 + 2] = 64;
  spec.rot.bytes = PackCodes(rotation, 8);
  spec.weight = weight;
  spec.weight.scales.assign(weight.record == Record::kPerTensor ? 1 : 16,
                            0.125f);
  std::vector<int> codes(16 * 16, 0);
  const int multipliers[] = {1, -2, -1, 1};
  for (int o = 0; o < 16; ++o) {
    codes[o * 16 + o] = multipliers[o % 4];
  }
  spec.weight.bytes = PackCodes(codes, Bits(weight.type));
  // Each row: two blocks of (g, 0.3, 0.3, -64, 63.5, g, g, g) with g on the
  // grid, other in each row.
  const float first[] = {1.5f, 0.3f, 0.3f, -64.0f, 63.5f, -7.0f, 20.5f, 0.5f};
  const float second[] = {-3.0f, 0.3f,  0.3f,  -64.0f,
                          63.5f, 12.0f, -0.5f, 31.0f};
  for (int row = 0; row < 2; ++row) {
    for (const float* block : {first, second}) {
      for (int i = 0; i < 8; ++i) {
        exact.x.push_back(i == 0 || i >= 5 ? block[i] + row : block[i]);
      }
    }
  }
  return exact;
}

// Exact centered INT2 case at GEMM rows (rows=128, K=64, N=16, unrotated,
// act_quant="dynamic_int8"): places all four signed 2-bit codes {-2, -1, 0, +1}
// in all four 2-bit positions of a packed byte (low/high nibbles of both
// widened INT4 bytes) with every row on the [-64, 63.5] grid (step 0.5, zp 0)
// so every result is exact in BF16 across all three dynamic_int8 forms.
inline Case ExactCenteredInt2GemmCase() {
  Case exact;
  exact.name = "exact centered int2 gemm rows=128 k=64 n=16";
  Spec& spec = exact.spec;
  spec.x_shape = {1, 128, 64};
  spec.out_features = 16;
  spec.weight = Int2PerRow();
  spec.weight.scales.assign(16, 0.125f);
  std::vector<int> codes(16 * 64, 0);
  constexpr int kCodes[4] = {-2, -1, 0, 1};
  for (int o = 0; o < 16; ++o) {
    const int g = o % 14;
    for (int slot = 0; slot < 4; ++slot) {
      codes[o * 64 + 4 * g + slot] = kCodes[(o + slot) % 4];
    }
  }
  spec.weight.bytes = PackCodes(codes, 2);
  exact.x.assign(128 * 64, 0.0f);
  for (int row = 0; row < 128; ++row) {
    const int g = row % 14;
    exact.x[row * 64 + 4 * g + 0] = 1.0f;
    exact.x[row * 64 + 4 * g + 1] = 2.0f;
    exact.x[row * 64 + 4 * g + 2] = 4.0f;
    exact.x[row * 64 + 4 * g + 3] = 8.0f;
    exact.x[row * 64 + 4 * ((g + 1) % 14)] =
        static_cast<float>(2 + 2 * ((row / 14) % 3));
    // Anchor each row's range to [-64, 63.5] (columns 60..62 have 0 weights).
    exact.x[row * 64 + 60] = -64.0f;
    exact.x[row * 64 + 61] = 63.5f;
    exact.x[row * 64 + 62] = 1.5f;
  }
  return exact;
}

// The input of a case as the engine reads it.
inline std::vector<float> AsBf16(std::vector<float> values) {
  for (float& value : values) value = RoundToBf16(value);
  return values;
}

}  // namespace litert::nvidia::rotated_linear_cases

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_ROTATED_LINEAR_GRAPH_CASES_H_
