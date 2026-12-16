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

#ifndef ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_DIFFUSION_LOWERING_H_
#define ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_DIFFUSION_LOWERING_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <vector>

// The "diffusion" partition policy
// (LITERT_NVIDIA_TENSORRT_PARTITION_POLICY=diffusion): what the compiler
// plugin decides differently for the graphs of an image generation model (the
// text encoder shards, the transformer chunks and the image decoder of a
// FLUX.2 export), which the policies validated on language models leave
// partly on the CPU. Every decision here is a function of the policy, so that
// no other policy changes what it selects or how it lowers.
//
// No TensorRT types: the plugin and the graph builder map these decisions to
// layers, and the tests of this header need neither TensorRT nor a GPU.

namespace litert::nvidia {

inline constexpr char kPartitionPolicyEnv[] =
    "LITERT_NVIDIA_TENSORRT_PARTITION_POLICY";
inline constexpr char kDiffusionPartitionPolicy[] = "diffusion";
inline constexpr char kAotModelPathEnv[] =
    "LITERT_NVIDIA_TENSORRT_AOT_MODEL_PATH";
// The older name of the same model file.
inline constexpr char kAotModelPathFallbackEnv[] = "G4MODEL";

// Whether `policy`, a value of kPartitionPolicyEnv (null when unset), is the
// diffusion policy.
inline bool IsDiffusionPartitionPolicy(const char* policy) {
  return policy != nullptr &&
         std::strcmp(policy, kDiffusionPartitionPolicy) == 0;
}

// Whether the process asks for the diffusion policy.
inline bool DiffusionPolicyRequested() {
  return IsDiffusionPartitionPolicy(std::getenv(kPartitionPolicyEnv));
}

// The version of what the plugin builds for a graph under the diffusion
// policy when no variable asks for anything else. A change that makes the
// plan of such a graph a different one increments it: the switches of this
// policy are in the key of a compiled engine only when they are set, so
// without this number a cache written by an older plugin would answer a newer
// one with the older plan.
//   1: initial diffusion lowering (N3-N7b)
//   2: default power-of-two pre/post shift (k=4) on FP16 products (N6b)
//   3: FLOAT16 constant through DEQUANTIZE folded into FC products (N9)
//   4: direct FLOAT8_E4M3FN constant FC weights (N10)
//   5: bytecode share-process-arena flag for diffusion plans (N13)
//   6: host-fold constant per-channel INT8 FC weights to FP32 by default (H3)
//   7: FP16 runtime attention BATCH_MATMULs by default (H2)
//   8: FP16 CONV_2D lowering for constant FP32 filters by default (H4)
//   9: fused FP8 static activation Q/DQ matmuls by default (N14)
//  10: EMBEDDING_LOOKUP over FLOAT32 and INT8 tables as TensorRT layers (M1)
//  11: FP16 islands between FP16 convolutions by default (W1a)
//  12: per-row dynamic FP8 activation quantization (=1) by default (W4-dyn)
//  13: FP16 runtime-weight FC (W1c) and native 4-D GroupNorm (W1d) by default
//  14: NCHW twins default ON for FP16-conv subgraphs without frame re-indexing
//  15: half-precision attention scores, mask add, and softmax by default (HS)
inline constexpr int kDiffusionLoweringVersion = 15;

// `sdk_version`, the string LiteRT's compilation cache and the plugin's own
// keys identify the plugin by, as the plugin reports it under `policy`: under
// the diffusion policy it ends with " diffusion-schema=<n>", n being
// kDiffusionLoweringVersion; every other policy leaves it as it is.
inline std::string SdkVersionForPolicy(std::string sdk_version,
                                       const char* policy) {
  if (IsDiffusionPartitionPolicy(policy)) {
    sdk_version += " diffusion-schema=";
    sdk_version += std::to_string(kDiffusionLoweringVersion);
  }
  return sdk_version;
}

// The model file that the plugin's direct AOT lookup is keyed on and that the
// weight store maps: `aot_model_path` (kAotModelPathEnv), else `fallback`
// (kAotModelPathFallbackEnv), each null or empty when unset. Empty turns both
// off.
//
// Always empty under the diffusion policy. The direct lookup identifies a
// compilation by the model file and the structure of its partitions, not by
// the weights of the graph: the chunks of one model file that differ only in
// their weights (the four single-block chunks of a FLUX.2 transformer, the
// three text encoder shards) would all be answered with the engines of the
// first one compiled. Without the file, plans carry their own weights.
inline std::string AotSourceModelPath(const char* policy,
                                      const char* aot_model_path,
                                      const char* fallback) {
  if (IsDiffusionPartitionPolicy(policy)) {
    return std::string();
  }
  const char* value = aot_model_path;
  if (value == nullptr || value[0] == '\0') {
    value = fallback;
  }
  return value == nullptr ? std::string() : std::string(value);
}

// AotSourceModelPath of the process environment.
inline std::string AotSourceModelPath() {
  return AotSourceModelPath(std::getenv(kPartitionPolicyEnv),
                            std::getenv(kAotModelPathEnv),
                            std::getenv(kAotModelPathFallbackEnv));
}

// Whether plans may be built without their weights (weight-stripped plans that
// are refitted at load, or plans that read a weight store): not under the
// diffusion policy, whose plans are self-contained whatever
// LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS says.
inline bool SharedWeightPlansAllowed(const char* policy) {
  return !IsDiffusionPartitionPolicy(policy);
}

// Whether the activations of an engine are FP32 because nothing asks for
// another type: under the diffusion policy an unset
// LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS (`fp16_activations`, null or empty)
// means FP32 activations, where every other policy runs 16-bit ones. The
// graphs of a diffusion model compute their norms op by op (MEAN,
// SQUARED_DIFFERENCE, RSQRT, x * x): FP16 overflows the squares above 255 and
// BF16 keeps 8 significant bits of them. A value that is set keeps its
// meaning under every policy.
inline bool ActivationsDefaultToFloat32(const char* policy,
                                        const char* fp16_activations) {
  return IsDiffusionPartitionPolicy(policy) &&
         (fp16_activations == nullptr || fp16_activations[0] == '\0');
}

// What the support predicates need to know of a float operand, in terms the
// tests can write down: the graph builder fills it from a tensor.
struct DiffusionOperand {
  // A ranked tensor of static shape and a float element type.
  bool static_float = false;
  // The LiteRT element type, as an integer: operands of one type compare
  // equal.
  int element_type = 0;
  // Its value is a constant of the model.
  bool constant = false;
};

// Whether SQUARED_DIFFERENCE(a, b) -> out is taken: under the diffusion
// policy only, for static float operands and result of one element type, at
// least one operand computed at run time (a product of two constants is the
// converter's to fold). It lowers to (a - b) * (a - b) with the broadcast of
// the other elementwise ops.
inline bool AcceptsSquaredDifference(bool diffusion_policy,
                                     const DiffusionOperand& a,
                                     const DiffusionOperand& b,
                                     const DiffusionOperand& out) {
  return diffusion_policy && a.static_float && b.static_float &&
         out.static_float && a.element_type == b.element_type &&
         a.element_type == out.element_type && !(a.constant && b.constant);
}

// RESIZE_NEAREST_NEIGHBOR as a TensorRT resize layer: how an output index maps
// to an input coordinate, and how that coordinate rounds to an input index.
// The names are TensorRT's (ResizeCoordinateTransformation, ResizeRoundMode).
enum class ResizeCoordinates {
  // in = out * in_size / out_size.
  kAsymmetric,
  // in = (out + 0.5) * in_size / out_size - 0.5.
  kHalfPixel,
  // in = out * (in_size - 1) / (out_size - 1), 0 for an output of size 1.
  kAlignCorners,
};
enum class ResizeRounding {
  kFloor,
  // The nearest integer, a tie going up.
  kHalfUp,
};
struct NearestResizePlan {
  ResizeCoordinates coordinates = ResizeCoordinates::kAsymmetric;
  ResizeRounding rounding = ResizeRounding::kFloor;

  friend bool operator==(const NearestResizePlan& a,
                         const NearestResizePlan& b) {
    return a.coordinates == b.coordinates && a.rounding == b.rounding;
  }
};

// What PlanNearestResize needs to know of a RESIZE_NEAREST_NEIGHBOR op.
struct NearestResizeFacts {
  // The input and the result are static float tensors of one element type.
  bool static_float = false;
  // Their shapes, [N, H, W, C].
  std::vector<int64_t> input_dims;
  std::vector<int64_t> output_dims;
  // The size operand is a constant of two elements, the new H and W.
  bool constant_size = false;
  int64_t size_height = 0;
  int64_t size_width = 0;
  // The op's options.
  bool align_corners = false;
  bool half_pixel_centers = false;
};

// How RESIZE_NEAREST_NEIGHBOR lowers to one TensorRT resize layer on the NHWC
// tensor, or nullopt when the op is not taken. Taken under the diffusion
// policy only, for rank-4 static float tensors, a constant size that is the
// result's H and W, N and C unchanged.
//
// The TFLite kernel reads input index
//   min(in_size - 1, rounding((out + offset) * scale)), not below 0,
// with offset 0.5 for half_pixel_centers, else 0; scale
// (in_size - 1) / (out_size - 1) for align_corners and an output larger than
// 1, else in_size / out_size; and rounding to nearest for align_corners, else
// floor. In TensorRT's terms:
//   neither option:      asymmetric coordinates, floor;
//   half_pixel_centers:  half-pixel coordinates, half up
//                        (floor(v) == half_up(v - 0.5));
//   align_corners:       align-corners coordinates, half up.
// Both options together are not taken: round((out + 0.5) * scale) is none of
// TensorRT's transformations.
inline std::optional<NearestResizePlan> PlanNearestResize(
    bool diffusion_policy, const NearestResizeFacts& facts) {
  if (!diffusion_policy || !facts.static_float || !facts.constant_size ||
      facts.input_dims.size() != 4 || facts.output_dims.size() != 4) {
    return std::nullopt;
  }
  for (int i = 0; i < 4; ++i) {
    if (facts.input_dims[i] <= 0 || facts.output_dims[i] <= 0) {
      return std::nullopt;
    }
  }
  if (facts.input_dims[0] != facts.output_dims[0] ||
      facts.input_dims[3] != facts.output_dims[3] ||
      facts.size_height != facts.output_dims[1] ||
      facts.size_width != facts.output_dims[2]) {
    return std::nullopt;
  }
  if (facts.align_corners && facts.half_pixel_centers) {
    return std::nullopt;
  }
  if (facts.align_corners) {
    return NearestResizePlan{ResizeCoordinates::kAlignCorners,
                             ResizeRounding::kHalfUp};
  }
  if (facts.half_pixel_centers) {
    return NearestResizePlan{ResizeCoordinates::kHalfPixel,
                             ResizeRounding::kHalfUp};
  }
  return NearestResizePlan{ResizeCoordinates::kAsymmetric,
                           ResizeRounding::kFloor};
}

// The input index a resize layer of `plan` reads for output index `out`, in
// exact arithmetic: twice the input coordinate is the rational
// numerator / denominator, which is rounded and clamped to the input. For the
// tests of the mapping above.
inline int64_t NearestResizeSourceIndex(const NearestResizePlan& plan,
                                        int64_t out, int64_t in_size,
                                        int64_t out_size) {
  // 2 * coordinate = numerator / denominator, denominator > 0.
  int64_t numerator = 0;
  int64_t denominator = 1;
  switch (plan.coordinates) {
    case ResizeCoordinates::kAsymmetric:
      numerator = 2 * out * in_size;
      denominator = out_size;
      break;
    case ResizeCoordinates::kHalfPixel:
      numerator = (2 * out + 1) * in_size - out_size;
      denominator = out_size;
      break;
    case ResizeCoordinates::kAlignCorners:
      if (out_size > 1) {
        numerator = 2 * out * (in_size - 1);
        denominator = out_size - 1;
      }
      break;
  }
  // floor(numerator / (2 * denominator)), or with half added first.
  if (plan.rounding == ResizeRounding::kHalfUp) {
    numerator += denominator;
  }
  const int64_t divisor = 2 * denominator;
  int64_t index = numerator / divisor;
  if (numerator % divisor != 0 && numerator < 0) {
    --index;
  }
  if (index < 0) {
    return 0;
  }
  return index > in_size - 1 ? in_size - 1 : index;
}

// FULLY_CONNECTED over blockwise INT4 weights as TensorRT layers: the INT4
// constant [rows, columns], a dequantize with one scale for each block of
// `block` input dims of each row, and a matrix multiply. For blocks of any
// size, where the CUDA kernels of the language model path take blocks of 32
// only and need a GPU to build.

// The element type the product is computed in
// (LITERT_NVIDIA_TENSORRT_DIFFUSION_GEMM_TYPE): "fp16", "bf16", or "fp32".
// The activation is cast to it, the weights dequantize (or cast) into it, and
// the result is cast back to the type of the activations. FP16 is the default
// (11 significant bits, shifted by N6b); BF16 has FP32 range; FP32 is an
// opt-in diagnostic mode with FP32/TF32 accumulation and no shift. Read under
// the diffusion policy only.
inline constexpr char kDiffusionGemmTypeEnv[] =
    "LITERT_NVIDIA_TENSORRT_DIFFUSION_GEMM_TYPE";

enum class DiffusionGemmType { kFp16, kBf16, kFp32 };

struct DiffusionGemmTypeChoice {
  DiffusionGemmType type = DiffusionGemmType::kFp16;
  // The variable names a type.
  bool is_set = false;
  // False for a value that is neither unset nor a type: the caller warns and
  // uses the default.
  bool recognized = true;
};

// The choice `value` makes, the value of kDiffusionGemmTypeEnv (null or empty
// when unset).
inline DiffusionGemmTypeChoice ParseDiffusionGemmType(const char* value) {
  DiffusionGemmTypeChoice choice;
  if (value == nullptr || value[0] == '\0') {
    return choice;
  }
  if (std::strcmp(value, "fp16") == 0) {
    choice.is_set = true;
  } else if (std::strcmp(value, "bf16") == 0) {
    choice.type = DiffusionGemmType::kBf16;
    choice.is_set = true;
  } else if (std::strcmp(value, "fp32") == 0) {
    choice.type = DiffusionGemmType::kFp32;
    choice.is_set = true;
  } else {
    choice.recognized = false;
  }
  return choice;
}

// The type of the activations of an engine, as far as the product type
// depends on it.
enum class DiffusionActivations { kFloat32, kFp16, kBf16 };

// The product type: the one the variable names; without it, the type of
// 16-bit activations, so that the product needs no cast, and FP16 for FP32
// activations.
inline DiffusionGemmType ResolveDiffusionGemmType(
    const DiffusionGemmTypeChoice& choice, DiffusionActivations activations) {
  if (choice.is_set) {
    return choice.type;
  }
  return activations == DiffusionActivations::kBf16 ? DiffusionGemmType::kBf16
                                                    : DiffusionGemmType::kFp16;
}

// Power-of-two pre/post shift for FP16 products with FP32 activations
// (LITERT_NVIDIA_TENSORRT_DIFFUSION_GEMM_SHIFT): an integer k in [0, 8],
// default 4. Scales inputs by 2^-k in FP32 before the cast to FP16 and the
// product output by 2^k after the cast back to FP32, moving the FP16 overflow
// limit from 65504 to 65504 * 2^k without changing precision. k=0 inserts no
// scaling layers; BF16 products and 16-bit activation modes ignore k.
inline constexpr char kDiffusionGemmShiftEnv[] =
    "LITERT_NVIDIA_TENSORRT_DIFFUSION_GEMM_SHIFT";
inline constexpr int kDefaultDiffusionGemmShift = 4;
inline constexpr int kMaxDiffusionGemmShift = 8;

struct DiffusionGemmShiftChoice {
  int shift = kDefaultDiffusionGemmShift;
  // The variable names a valid shift.
  bool is_set = false;
  // False for a value that is neither unset nor an integer in [0, 8]: the
  // caller warns and uses kDefaultDiffusionGemmShift.
  bool recognized = true;
};

// The shift `value` asks for, the value of kDiffusionGemmShiftEnv (null or
// empty when unset).
inline DiffusionGemmShiftChoice ParseDiffusionGemmShift(const char* value) {
  DiffusionGemmShiftChoice choice;
  if (value == nullptr || value[0] == '\0') {
    return choice;
  }
  if (value[0] >= '0' && value[0] <= '0' + kMaxDiffusionGemmShift &&
      value[1] == '\0') {
    choice.shift = value[0] - '0';
    choice.is_set = true;
  } else {
    choice.recognized = false;
  }
  return choice;
}

// Effective shift: applies only when the product is FP16 and activations are
// FP32; 0 otherwise (BF16/FP32 products or 16-bit activations).
inline int ResolveDiffusionGemmShift(const DiffusionGemmShiftChoice& choice,
                                     DiffusionGemmType product_type,
                                     DiffusionActivations activations) {
  if (product_type != DiffusionGemmType::kFp16 ||
      activations != DiffusionActivations::kFloat32) {
    return 0;
  }
  return choice.shift;
}

// What MatchNativeBlockwiseInt4 needs to know of the weights of a
// FULLY_CONNECTED op.
struct BlockwiseInt4Facts {
  // An INT4 constant.
  bool int4_constant = false;
  // With blockwise quantization, and whether that has zero points.
  bool blockwise = false;
  bool has_zero_points = false;
  // The block size the model states, 0 when it states none.
  int64_t block_size = 0;
  // The shape of the weights.
  std::vector<int64_t> dims;
  // The scales are a constant FLOAT16 or FLOAT32 tensor of this shape.
  bool scales_constant_float = false;
  std::vector<int64_t> scales_dims;
};

struct NativeBlockwiseInt4 {
  int64_t rows = 0;     // Output channels.
  int64_t columns = 0;  // Input dims.
  int64_t block = 0;    // Input dims that share a scale, within a row.

  friend bool operator==(const NativeBlockwiseInt4& a,
                         const NativeBlockwiseInt4& b) {
    return a.rows == b.rows && a.columns == b.columns && a.block == b.block;
  }
};

// The weights as [rows, columns] with one scale per `block` input dims of a
// row, or nullopt when they are not taken. Taken under the diffusion policy
// only: constant INT4 weights of rank 2 with blockwise quantization and no
// zero points, constant float scales of shape [rows, columns / block]. The
// block is the one the model states, else the one the shape of the scales
// implies; it divides the columns and is smaller than them (TensorRT's
// requirement for block scales). The values of the scales are the caller's to
// check (BlockScalesAreUsable).
inline std::optional<NativeBlockwiseInt4> MatchNativeBlockwiseInt4(
    bool diffusion_policy, const BlockwiseInt4Facts& facts) {
  if (!diffusion_policy || !facts.int4_constant || !facts.blockwise ||
      facts.has_zero_points || !facts.scales_constant_float ||
      facts.dims.size() != 2 || facts.scales_dims.size() != 2) {
    return std::nullopt;
  }
  NativeBlockwiseInt4 match;
  match.rows = facts.dims[0];
  match.columns = facts.dims[1];
  const int64_t scales_per_row = facts.scales_dims[1];
  if (match.rows <= 0 || match.columns <= 0 || scales_per_row <= 0 ||
      facts.scales_dims[0] != match.rows || facts.block_size < 0) {
    return std::nullopt;
  }
  if (facts.block_size > 0) {
    match.block = facts.block_size;
  } else if (match.columns % scales_per_row == 0) {
    match.block = match.columns / scales_per_row;
  } else {
    return std::nullopt;
  }
  if (match.columns % match.block != 0 || match.block >= match.columns ||
      match.columns / match.block != scales_per_row) {
    return std::nullopt;
  }
  return match;
}

// The value of the FLOAT16 with bits `bits`.
inline float HalfBitsToFloat(uint16_t bits) {
  const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
  uint32_t exponent = (bits >> 10) & 0x1Fu;
  uint32_t mantissa = bits & 0x3FFu;
  uint32_t result;
  if (exponent == 0x1Fu) {
    // Infinity or NaN.
    result = sign | 0x7F800000u | (mantissa << 13);
  } else if (exponent != 0) {
    result = sign | ((exponent + 112) << 23) | (mantissa << 13);
  } else if (mantissa == 0) {
    result = sign;
  } else {
    // Subnormal: shift the leading one up to the hidden bit.
    exponent = 113;
    while ((mantissa & 0x400u) == 0) {
      mantissa <<= 1;
      --exponent;
    }
    result = sign | (exponent << 23) | ((mantissa & 0x3FFu) << 13);
  }
  float value;
  std::memcpy(&value, &result, sizeof(value));
  return value;
}

// What AcceptsFloat16ConstantDequantize needs to know of a DEQUANTIZE op.
struct Float16ConstantDequantizeFacts {
  // The input is a compile-time constant of FLOAT16 with no quantization
  // parameters.
  bool input_constant = false;
  bool input_float16 = false;
  bool input_unquantized = false;
  // The output is unquantized FLOAT32.
  bool output_float32 = false;
  bool output_unquantized = false;
  // Static shapes of input and output (empty when unranked).
  std::vector<int64_t> input_dims;
  std::vector<int64_t> output_dims;
};

// Whether DEQUANTIZE widens an unquantized FLOAT16 constant to FLOAT32 of the
// same positive static shape. Taken under the diffusion policy only: a
// FULLY_CONNECTED whose weights are that output multiplies directly on the
// FLOAT16 constant so no FP32 copy reaches the plan, while any other consumer
// casts lazily to the activation type.
inline bool AcceptsFloat16ConstantDequantize(
    bool diffusion_policy, const Float16ConstantDequantizeFacts& facts) {
  if (!diffusion_policy || !facts.input_constant || !facts.input_float16 ||
      !facts.input_unquantized || !facts.output_float32 ||
      !facts.output_unquantized || facts.input_dims.empty() ||
      facts.input_dims != facts.output_dims) {
    return false;
  }
  for (int64_t dim : facts.input_dims) {
    if (dim <= 0) {
      return false;
    }
  }
  return true;
}

// Quantization scheme of direct FLOAT8_E4M3FN FULLY_CONNECTED weights.
enum class Fp8QuantKind { kNone, kPerTensor, kPerChannel };

// What AcceptsDirectFp8FullyConnected needs to know of a FULLY_CONNECTED op
// with FLOAT8_E4M3FN constant weights.
struct DirectFp8FcFacts {
  // Weight tensor is a compile-time FLOAT8_E4M3FN constant of shape [O, K].
  bool fp8_constant = false;
  std::vector<int64_t> dims;
  Fp8QuantKind quant_kind = Fp8QuantKind::kNone;
  // Quantized axis when quant_kind == kPerChannel (must be 0, output rows).
  int32_t quantized_dimension = 0;
  std::vector<float> scales;
  std::vector<int64_t> zero_points;
  // FC input and output are FLOAT32; bias is absent or a FLOAT32 constant.
  bool input_float32 = false;
  bool output_float32 = false;
  bool bias_ok = true;
};

// Whether FULLY_CONNECTED with direct FLOAT8_E4M3FN constant weights [O, K]
// is accepted under the diffusion policy: per-tensor symmetric scale or
// per-row (quantized_dimension == 0, O scales) symmetric scales, every scale
// finite and positive, every zero point 0, FLOAT32 input/output, bias absent
// or a FLOAT32 constant.
inline bool AcceptsDirectFp8FullyConnected(bool diffusion_policy,
                                           const DirectFp8FcFacts& facts) {
  if (!diffusion_policy || !facts.fp8_constant || !facts.input_float32 ||
      !facts.output_float32 || !facts.bias_ok || facts.dims.size() != 2 ||
      facts.dims[0] <= 0 || facts.dims[1] <= 0) {
    return false;
  }
  size_t expected_scales = 0;
  switch (facts.quant_kind) {
    case Fp8QuantKind::kPerTensor:
      expected_scales = 1;
      break;
    case Fp8QuantKind::kPerChannel:
      if (facts.quantized_dimension != 0) {
        return false;
      }
      expected_scales = static_cast<size_t>(facts.dims[0]);
      break;
    case Fp8QuantKind::kNone:
      return false;
  }
  if (facts.scales.size() != expected_scales ||
      facts.zero_points.size() != expected_scales) {
    return false;
  }
  for (size_t i = 0; i < expected_scales; ++i) {
    if (!(facts.scales[i] > 0.0f) || !std::isfinite(facts.scales[i]) ||
        facts.zero_points[i] != 0) {
      return false;
    }
  }
  return true;
}

// First index in `bytes` holding an IEEE/OFP8 E4M3FN NaN encoding (0x7F or
// 0xFF), or nullopt when every byte is finite.
inline std::optional<size_t> FindFp8E4M3FnNaNIndex(const uint8_t* bytes,
                                                   size_t size) {
  for (size_t i = 0; i < size; ++i) {
    if ((bytes[i] & 0x7Fu) == 0x7Fu) {
      return i;
    }
  }
  return std::nullopt;
}

// Decodes one E4M3FN byte (1 sign, 4 exponent bias-7, 3 mantissa, no infinity;
// 0x7F and 0xFF are NaN) to float.
inline float Fp8E4M3FnBitsToFloat(uint8_t bits) {
  const uint32_t exp = (bits >> 3) & 0x0Fu;
  const uint32_t man = bits & 0x07u;
  if (exp == 15 && man == 7) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  const float magnitude = exp == 0 ? std::ldexp(static_cast<float>(man), -9)
                                   : std::ldexp(static_cast<float>(8 + man),
                                                static_cast<int>(exp) - 10);
  return (bits & 0x80u) != 0 ? -magnitude : magnitude;
}

// Rounds `value` to IEEE/OFP8 E4M3FN (round-to-nearest-even, clamping finite
// magnitudes >= 448 to +/-448, preserving -0.0 as 0x80). NaN maps to 0x7F/0xFF.
inline uint8_t FloatToFp8E4M3FnBits(float value) {
  const uint8_t sign = std::signbit(value) ? 0x80u : 0x00u;
  if (std::isnan(value)) {
    return static_cast<uint8_t>(sign | 0x7Fu);
  }
  const float mag = std::fabs(value);
  if (mag >= 448.0f) {
    return static_cast<uint8_t>(sign | 0x7Eu);
  }
  if (mag == 0.0f) {
    return sign;
  }
  uint32_t bits = 0;
  std::memcpy(&bits, &mag, sizeof(bits));
  const int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127;
  const uint32_t man = bits & 0x7FFFFFu;
  if (exp >= -6) {
    uint32_t e4 = static_cast<uint32_t>(exp + 7);
    uint32_t m3 = man >> 20;
    const uint32_t rem = man & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u) != 0)) {
      ++m3;
      if (m3 == 8u) {
        m3 = 0u;
        ++e4;
      }
    }
    if (e4 > 15u || (e4 == 15u && m3 >= 7u)) {
      return static_cast<uint8_t>(sign | 0x7Eu);
    }
    return static_cast<uint8_t>(sign | (e4 << 3) | m3);
  }
  if (exp >= -10) {
    const uint32_t sig = 0x800000u | man;
    const int shift = 14 - exp;
    uint32_t m3 = sig >> shift;
    const uint32_t half_bit = uint32_t{1} << (shift - 1);
    const uint32_t rem = sig & ((uint32_t{1} << shift) - 1u);
    if (rem > half_bit || (rem == half_bit && (m3 & 1u) != 0)) {
      ++m3;
    }
    return static_cast<uint8_t>(sign | m3);
  }
  return sign;
}

// Rounds `value` to IEEE-754 binary16 (FLOAT16) using round-to-nearest-even.
inline uint16_t FloatToHalfBits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const uint32_t exp = (bits >> 23) & 0xFFu;
  const uint32_t man = bits & 0x7FFFFFu;
  if (exp == 0xFFu) {
    if (man == 0) {
      return static_cast<uint16_t>(sign | 0x7C00u);
    }
    const uint32_t payload = (man >> 13) | (man != 0 ? 1u : 0u);
    return static_cast<uint16_t>(sign | 0x7E00u | payload);
  }
  const int e = static_cast<int>(exp) - 127;
  if (e > 15) {
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  if (e >= -14) {
    uint32_t half_exp = static_cast<uint32_t>(e + 15);
    uint32_t half_man = man >> 13;
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_man & 1u) != 0)) {
      ++half_man;
      if (half_man == 0x400u) {
        half_man = 0;
        ++half_exp;
      }
    }
    return static_cast<uint16_t>(sign | (half_exp << 10) | half_man);
  }
  if (e >= -25) {
    const uint32_t sig = 0x800000u | man;
    const int shift = -1 - e;  // 14..24
    uint32_t half_man = sig >> shift;
    const uint32_t half_bit = uint32_t{1} << (shift - 1);
    const uint32_t rem = sig & ((uint32_t{1} << shift) - 1u);
    if (rem > half_bit || (rem == half_bit && (half_man & 1u) != 0)) {
      ++half_man;
    }
    return static_cast<uint16_t>(sign | half_man);
  }
  return static_cast<uint16_t>(sign);
}

// Optimization switch (default ON under diffusion + FP32 activations; =0 rolls
// back): lowers runtime FLOAT32 BATCH_MATMUL ops (QK^T and PV) in FP16 with the
// N6b shift on the second operand (rhs * 2^-k -> cast both to FP16 -> MatMul ->
// cast to FP32 -> * 2^k), keeping SOFTMAX, mask ADD, and other ops in FP32.
inline constexpr char kDiffusionFp16AttentionEnv[] =
    "LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_ATTENTION";

struct Fp16AttentionBatchMatmulFacts {
  // Both operands are runtime (non-constant) FLOAT32 tensors, output FLOAT32.
  bool lhs_runtime_float32 = false;
  bool rhs_runtime_float32 = false;
  bool output_float32 = false;
};

inline bool UseDiffusionFp16AttentionBatchMatmul(
    const char* policy, bool fp16_activations, const char* env_value,
    const Fp16AttentionBatchMatmulFacts& facts) {
  if (!IsDiffusionPartitionPolicy(policy) || fp16_activations ||
      !facts.lhs_runtime_float32 || !facts.rhs_runtime_float32 ||
      !facts.output_float32) {
    return false;
  }
  return env_value == nullptr || env_value[0] == '\0' ||
         std::strcmp(env_value, "0") != 0;
}

// Optimization switch (default ON under diffusion + FP32 activations with
// FP16_ATTENTION enabled; "0" rolls back): lowers a FULLY_CONNECTED whose
// weight operand is a run-time FLOAT32 rank-2 tensor [rows, cols], with no
// bias and no fused activation, in FP16 with the GEMM_SHIFT power-of-two scale
// on the weight operand (matching LowerBatchMatmul's FP16 attention lowering).
inline constexpr char kDiffusionFp16RuntimeFcEnv[] =
    "LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_RUNTIME_FC";

struct Fp16RuntimeFcFacts {
  bool input_runtime_float32 = false;
  bool weights_runtime_float32_rank2 = false;
  bool output_float32 = false;
  bool no_bias = false;
  bool no_fused_activation = false;
};

inline bool UseDiffusionFp16RuntimeFc(const char* policy, bool fp16_activations,
                                      const char* fp16_attention_env,
                                      const char* env_value,
                                      const Fp16RuntimeFcFacts& facts) {
  if (!IsDiffusionPartitionPolicy(policy) || fp16_activations) {
    return false;
  }
  if (env_value != nullptr && std::strcmp(env_value, "0") == 0) {
    return false;
  }
  const bool fp16_attention_on = fp16_attention_env == nullptr ||
                                 fp16_attention_env[0] == '\0' ||
                                 std::strcmp(fp16_attention_env, "0") != 0;
  if (!fp16_attention_on) {
    return false;
  }
  return facts.input_runtime_float32 && facts.weights_runtime_float32_rank2 &&
         facts.output_float32 && facts.no_bias && facts.no_fused_activation;
}

// Optimization switch (default ON under diffusion + FP32 activations with
// FP16_ATTENTION enabled; "0" rolls back): keeps attention scores, optional
// scale multiply, optional mask add, and softmax in kHALF between the score
// product P1 (FP16 attention BATCH_MATMUL or W1c runtime-weight
// FULLY_CONNECTED) and the value product P2 (FP16 attention BATCH_MATMUL).
inline constexpr char kDiffusionHalfScoresEnv[] =
    "LITERT_NVIDIA_TENSORRT_DIFFUSION_HALF_SCORES";

inline bool UseDiffusionHalfScores(const char* policy, bool fp16_activations,
                                   const char* fp16_attention_env,
                                   const char* env_value) {
  if (!IsDiffusionPartitionPolicy(policy) || fp16_activations) {
    return false;
  }
  if (env_value != nullptr && std::strcmp(env_value, "0") == 0) {
    return false;
  }
  return fp16_attention_env == nullptr || fp16_attention_env[0] == '\0' ||
         std::strcmp(fp16_attention_env, "0") != 0;
}

enum class HalfScoresMaskKind { kNone, kConstant, kRuntime };

struct DiffusionHalfScoresFacts {
  bool ops_in_order = false;
  bool p1_fp16_attention = false;
  bool p2_fp16_attention = false;
  bool static_float32_chain = false;
  bool has_scale_mul = false;
  bool scale_fits_fp16 = false;
  HalfScoresMaskKind mask_kind = HalfScoresMaskKind::kNone;
  bool mask_valid = true;
  bool softmax_beta_one = false;
  bool single_consumer_chain = false;
};

inline bool AcceptsDiffusionHalfScores(const DiffusionHalfScoresFacts& facts) {
  if (!facts.ops_in_order || !facts.p1_fp16_attention ||
      !facts.p2_fp16_attention || !facts.static_float32_chain ||
      !facts.softmax_beta_one || !facts.single_consumer_chain) {
    return false;
  }
  if (facts.has_scale_mul && !facts.scale_fits_fp16) {
    return false;
  }
  if (facts.mask_kind != HalfScoresMaskKind::kNone && !facts.mask_valid) {
    return false;
  }
  return true;
}

// Converts a constant FLOAT32 attention mask to IEEE FLOAT16 bits on the host,
// clamping values below -65504 to -65504. Returns false if any entry is
// non-finite or above +65504.
inline bool ConvertMaskFloat32ToHalfBits(const float* src, size_t count,
                                         uint16_t* dst) {
  for (size_t i = 0; i < count; ++i) {
    const float v = src[i];
    if (!std::isfinite(v) || v > 65504.0f) {
      return false;
    }
    dst[i] = FloatToHalfBits(v < -65504.0f ? -65504.0f : v);
  }
  return true;
}

// Opt-in diagnostic switch (default OFF): under the diffusion policy with FP32
// activations, setting LITERT_NVIDIA_TENSORRT_DIFFUSION_HYBRID_INPUTS=1
// emulates XNNPack's per-row dynamic int8 input quantization
// (xnn_qd8_asymmetric_quantization_params) on FULLY_CONNECTED ops with FLOAT32
// activations and integer constant weights (blockwise INT4 and per-channel
// INT8), leaving FLOAT16 and FLOAT8 weight FCs untouched.
inline constexpr char kDiffusionHybridInputsEnv[] =
    "LITERT_NVIDIA_TENSORRT_DIFFUSION_HYBRID_INPUTS";

inline bool UseDiffusionHybridInputs(const char* policy, bool fp16_activations,
                                     const char* env_value) {
  return IsDiffusionPartitionPolicy(policy) && !fp16_activations &&
         env_value != nullptr && std::strcmp(env_value, "1") == 0;
}

// IEEE-754 round-to-nearest-even for float, independent of FE_* rounding mode.
inline float RoundHalfToEven(float value) {
  if (!std::isfinite(value)) {
    return value;
  }
  const float floored = std::floor(value);
  const float frac = value - floored;
  if (frac < 0.5f) {
    return floored;
  }
  if (frac > 0.5f) {
    return floored + 1.0f;
  }
  return std::fmod(floored, 2.0f) == 0.0f ? floored : floored + 1.0f;
}

struct HybridInputRowParams {
  float inv_scale = 1.0f;
  float scale = 1.0f;
  float zero_point = 0.0f;
};

// Per-row dynamic int8 quantization parameters matching XNNPack's
// xnn_qd8_asymmetric_quantization_params.
inline HybridInputRowParams ComputeHybridInputRowParams(const float* row,
                                                        size_t columns) {
  HybridInputRowParams params;
  if (columns == 0) {
    return params;
  }
  float min_val = row[0];
  float max_val = row[0];
  for (size_t i = 1; i < columns; ++i) {
    if (row[i] < min_val) min_val = row[i];
    if (row[i] > max_val) max_val = row[i];
  }
  const float rmin = std::min(0.0f, min_val);
  const float rmax = std::max(0.0f, max_val);
  const float inv = (rmin == rmax) ? 1.0f : (255.0f / (rmax - rmin));
  const float descaled_min = rmin * inv;
  const float descaled_max = rmax * inv;
  const float err_min = -128.0f + descaled_min;
  const float err_max = 127.0f + descaled_max;
  float zp = (err_min + err_max > 0.0f) ? (-128.0f - descaled_min)
                                        : (127.0f - descaled_max);
  zp = std::max(-128.0f, std::min(127.0f, zp));
  zp = RoundHalfToEven(zp);
  params.inv_scale = inv;
  params.scale = 1.0f / inv;
  params.zero_point = zp;
  return params;
}

// Quantizes one FP32 activation row into integer-valued k[i] (|k[i]| <= 255,
// exact in FP16 and FP32) such that the emulated hybrid activation is
// k[i] * params.scale.
inline HybridInputRowParams QuantizeHybridInputRow(const float* row,
                                                   size_t columns,
                                                   float* out_k) {
  const HybridInputRowParams params = ComputeHybridInputRowParams(row, columns);
  const float lo = -128.0f - params.zero_point;
  const float hi = 127.0f - params.zero_point;
  for (size_t i = 0; i < columns; ++i) {
    const float rounded = RoundHalfToEven(row[i] * params.inv_scale);
    out_k[i] = std::max(lo, std::min(hi, rounded));
  }
  return params;
}

// Whether `activations` preserves full FP32 exponent range (FP32 default or
// opt-in BF16) and is eligible for diffusion lowering hooks.
inline bool SupportsDiffusionFullRangeActivations(
    DiffusionActivations activations) {
  return activations == DiffusionActivations::kFloat32 ||
         activations == DiffusionActivations::kBf16;
}

// Optimization switch (default ON under diffusion + FP32/BF16 activations; =0
// rolls back): dequantizes constant per-channel INT8 FULLY_CONNECTED weights
// [rows, cols] on the host into a FLOAT32 constant (w[o, k] = scale[o] *
// q[o, k], exact) instead of Constant(INT8) -> Dequantize at runtime.
inline constexpr char kDiffusionFoldInt8WeightsEnv[] =
    "LITERT_NVIDIA_TENSORRT_DIFFUSION_FOLD_INT8_WEIGHTS";

inline bool UseDiffusionFoldInt8Weights(const char* policy,
                                        DiffusionActivations activations,
                                        const char* env_value) {
  if (!IsDiffusionPartitionPolicy(policy) ||
      !SupportsDiffusionFullRangeActivations(activations)) {
    return false;
  }
  return env_value == nullptr || env_value[0] == '\0' ||
         std::strcmp(env_value, "0") != 0;
}

// Dequantizes per-channel (axis 0, symmetric zero-point 0) signed INT8 weights
// [rows, columns] into exact FLOAT32 weights:
// out[r, k] = scales[r] * float(quantized[r, k]).
// `out` must point to at least `rows * columns` elements.
inline void DequantizePerChannelInt8ToFp32(const int8_t* quantized,
                                           int64_t rows, int64_t columns,
                                           const float* scales, float* out) {
  for (int64_t r = 0; r < rows; ++r) {
    const float scale = scales[r];
    const size_t base = static_cast<size_t>(r) * columns;
    for (int64_t k = 0; k < columns; ++k) {
      out[base + k] = scale * static_cast<float>(quantized[base + k]);
    }
  }
}

// Candidate switch (default OFF; "1" turns it on): under the diffusion policy,
// folds constant blockwise INT4 FULLY_CONNECTED weights [rows, columns] on the
// host to a FLOAT16 constant (int4 * block_scale in FP32, rounded once to
// FLOAT16) and takes the FP16 product path, eliminating in-kernel INT4
// dequantization at the cost of 2 bytes per weight in the plan instead of 0.5.
inline constexpr char kDiffusionFoldInt4WeightsEnv[] =
    "LITERT_NVIDIA_TENSORRT_DIFFUSION_FOLD_INT4_WEIGHTS";

inline bool UseDiffusionFoldInt4Weights(const char* policy,
                                        const char* env_value) {
  return IsDiffusionPartitionPolicy(policy) && env_value != nullptr &&
         std::strcmp(env_value, "1") == 0;
}

// Folds packed signed INT4 blockwise weights [rows, columns] (low nibble first,
// two's complement in [-8, 7]) with block scales [rows, columns / block] into
// IEEE binary16 bits on the host: out[r, k] = FloatToHalfBits(float(q) * s).
// Returns false if any dimension/block is invalid or any folded weight is
// non-finite or overflows FLOAT16 (|val| > 65504).
inline bool FoldBlockwiseInt4ToFp16Bits(const uint8_t* packed, int64_t rows,
                                        int64_t columns, int64_t block,
                                        const float* scales, uint16_t* out) {
  if (rows <= 0 || columns <= 0 || block <= 0 || columns % block != 0 ||
      packed == nullptr || scales == nullptr || out == nullptr) {
    return false;
  }
  const int64_t blocks_per_row = columns / block;
  for (int64_t r = 0; r < rows; ++r) {
    const size_t row_base = static_cast<size_t>(r) * columns;
    const size_t scale_base = static_cast<size_t>(r) * blocks_per_row;
    for (int64_t blk = 0; blk < blocks_per_row; ++blk) {
      const float scale = scales[scale_base + static_cast<size_t>(blk)];
      if (!std::isfinite(scale)) {
        return false;
      }
      const size_t blk_base = row_base + static_cast<size_t>(blk) * block;
      for (int64_t j = 0; j < block; ++j) {
        const size_t idx = blk_base + static_cast<size_t>(j);
        const uint8_t byte = packed[idx / 2];
        const uint8_t nibble = (idx % 2 == 0) ? (byte & 0x0Fu) : (byte >> 4);
        const int8_t q =
            static_cast<int8_t>(nibble >= 8u ? static_cast<int>(nibble) - 16
                                             : static_cast<int>(nibble));
        const float value = static_cast<float>(q) * scale;
        if (!std::isfinite(value) || std::fabs(value) > 65504.0f) {
          return false;
        }
        out[idx] = FloatToHalfBits(value);
      }
    }
  }
  return true;
}

// Optimization switch (default ON under diffusion + FP32/BF16 activations; =0
// rolls back; =narrow fuses only narrow private-input products): fuses a
// single-consumer QUANTIZE(FLOAT32 -> FLOAT8_E4M3FN per-tensor symmetric) ->
// DEQUANTIZE(-> FLOAT32) activation chain feeding a direct FLOAT8_E4M3FN
// constant FULLY_CONNECTED into TensorRT's Q/DQ FP8 matmul topology with no
// layers between the activation/weight dequantizes and the MatrixMultiply.
inline constexpr char kDiffusionFp8QdqEnv[] =
    "LITERT_NVIDIA_TENSORRT_DIFFUSION_FP8_QDQ";

enum class DiffusionFp8QdqMode {
  kOff,
  kAll,
  kNarrowOnly,
};

inline DiffusionFp8QdqMode PlanDiffusionFp8Qdq(const char* policy,
                                               DiffusionActivations activations,
                                               const char* env_value) {
  if (!IsDiffusionPartitionPolicy(policy) ||
      !SupportsDiffusionFullRangeActivations(activations)) {
    return DiffusionFp8QdqMode::kOff;
  }
  if (env_value == nullptr || env_value[0] == '\0') {
    return DiffusionFp8QdqMode::kAll;
  }
  if (std::strcmp(env_value, "0") == 0) {
    return DiffusionFp8QdqMode::kOff;
  }
  if (std::strcmp(env_value, "narrow") == 0) {
    return DiffusionFp8QdqMode::kNarrowOnly;
  }
  return DiffusionFp8QdqMode::kAll;
}

inline bool UseDiffusionFp8Qdq(const char* policy,
                               DiffusionActivations activations,
                               const char* env_value) {
  return PlanDiffusionFp8Qdq(policy, activations, env_value) !=
         DiffusionFp8QdqMode::kOff;
}

struct Fp8QdqActivationFacts {
  bool input_runtime_float32 = false;
  bool input_unquantized = false;
  bool quant_is_fp8 = false;
  bool quant_is_constant = false;
  bool quant_per_tensor = false;
  float scale = 0.0f;
  int64_t zero_point = 0;
  bool dequant_output_float32 = false;
  bool dequant_output_unquantized = false;
  size_t quant_uses = 0;
  size_t dequant_uses = 0;
  // Of dequant_uses, those that are the input of a direct FLOAT8_E4M3FN
  // constant FULLY_CONNECTED this build lowers after the DEQUANTIZE.
  size_t dequant_fc_uses = 0;
  bool quant_is_subgraph_output = false;
  bool dequant_is_subgraph_output = false;
  // Whether the consuming FC satisfies IsNarrowDiffusionProduct (used when
  // LITERT_NVIDIA_TENSORRT_DIFFUSION_FP8_QDQ=narrow).
  bool fc_is_narrow = true;
};

// Candidate switch (off unless "1" or "2"), acting only where
// PlanDiffusionFp8Qdq is kAll: a QUANTIZE -> DEQUANTIZE chain whose DEQUANTIZE
// feeds several direct FLOAT8_E4M3FN products and nothing else (q, k and v of
// one attention stream) is fused into each of them, where the single-consumer
// rule leaves all of them unfused.
//   "1": one TensorRT quantize for the chain and a dequantize per product.
//   "2": a quantize and a dequantize per product.
// Any other value, another policy, 16-bit activations, FP8_QDQ=0, and
// FP8_QDQ=narrow leave the plan as it is without the variable.
inline constexpr char kDiffusionFp8QdqSharedEnv[] =
    "LITERT_NVIDIA_TENSORRT_DIFFUSION_FP8_QDQ_SHARED";

enum class DiffusionFp8QdqShared {
  kOff,
  kOneQuantize,
  kQuantizePerProduct,
};

inline DiffusionFp8QdqShared PlanDiffusionFp8QdqShared(
    const char* policy, DiffusionActivations activations,
    const char* qdq_env_value, const char* shared_env_value) {
  if (PlanDiffusionFp8Qdq(policy, activations, qdq_env_value) !=
          DiffusionFp8QdqMode::kAll ||
      shared_env_value == nullptr) {
    return DiffusionFp8QdqShared::kOff;
  }
  if (std::strcmp(shared_env_value, "1") == 0) {
    return DiffusionFp8QdqShared::kOneQuantize;
  }
  if (std::strcmp(shared_env_value, "2") == 0) {
    return DiffusionFp8QdqShared::kQuantizePerProduct;
  }
  return DiffusionFp8QdqShared::kOff;
}

// Whether the chain of `facts` is fused into the products behind it. Without
// `shared_env_value` the DEQUANTIZE has one use; with it (see
// kDiffusionFp8QdqSharedEnv) it may have several, when every one of them is
// such a product: one other reader keeps the whole chain as it is. Under
// FP8_QDQ=narrow only private narrow products (dequant_uses == 1 and
// fc_is_narrow) are fused.
inline bool AcceptsFp8QdqActivation(const char* policy,
                                    DiffusionActivations activations,
                                    const char* env_value,
                                    const Fp8QdqActivationFacts& facts,
                                    const char* shared_env_value = nullptr) {
  const DiffusionFp8QdqMode mode =
      PlanDiffusionFp8Qdq(policy, activations, env_value);
  if (mode == DiffusionFp8QdqMode::kOff) {
    return false;
  }
  if (mode == DiffusionFp8QdqMode::kNarrowOnly && !facts.fc_is_narrow) {
    return false;
  }
  const bool shared = PlanDiffusionFp8QdqShared(policy, activations, env_value,
                                                shared_env_value) !=
                      DiffusionFp8QdqShared::kOff;
  const bool dequant_feeds_products_only =
      facts.dequant_uses == 1 || (shared && facts.dequant_uses > 1 &&
                                  facts.dequant_uses == facts.dequant_fc_uses);
  return facts.input_runtime_float32 && facts.input_unquantized &&
         facts.quant_is_fp8 && !facts.quant_is_constant &&
         facts.quant_per_tensor && facts.scale > 0.0f &&
         std::isfinite(facts.scale) && facts.zero_point == 0 &&
         facts.dequant_output_float32 && facts.dequant_output_unquantized &&
         facts.quant_uses == 1 && dequant_feeds_products_only &&
         !facts.quant_is_subgraph_output && !facts.dequant_is_subgraph_output;
}

// Optimization switch (default "1" under diffusion + FP32/BF16 activations;
// "0" rolls back): on a direct FLOAT8_E4M3FN constant FULLY_CONNECTED with
// FLOAT32 input and no static FP8 Q/DQ chain, dynamically quantizes each
// activation row into E4M3FN using its per-row maximum
// (s = max(max|x_row| / 448, 1e-12)), runs the product in TensorRT's Q/DQ FP8
// matmul topology with unit activation scale, and rescales each output row by
// s before bias and fused activation.
//   unset / "" / "1": one TensorRT quantize (and row scale) per distinct input
//        tensor, with a private dequantize per product.
//   "2": one row scale per distinct input tensor, and a private quantize
//        and dequantize per product.
//   "0": off (rolls back to the FP16 weight-dequantize path).
// Acts only under the diffusion policy with FP32 or BF16 activations; FP16
// activations and other policies return kOff.
inline constexpr char kDiffusionFp8DynamicInputsEnv[] =
    "LITERT_NVIDIA_TENSORRT_DIFFUSION_FP8_DYNAMIC_INPUTS";

inline constexpr float kFp8E4M3FnMax = 448.0f;
inline constexpr float kFp8DynamicMinScale = 1e-12f;

enum class DiffusionFp8DynamicInputs {
  kOff,
  kOneQuantize,
  kQuantizePerProduct,
};

inline DiffusionFp8DynamicInputs PlanDiffusionFp8DynamicInputs(
    const char* policy, DiffusionActivations activations,
    const char* env_value) {
  if (!IsDiffusionPartitionPolicy(policy) ||
      !SupportsDiffusionFullRangeActivations(activations)) {
    return DiffusionFp8DynamicInputs::kOff;
  }
  if (env_value == nullptr || env_value[0] == '\0') {
    return DiffusionFp8DynamicInputs::kOneQuantize;
  }
  if (std::strcmp(env_value, "0") == 0) {
    return DiffusionFp8DynamicInputs::kOff;
  }
  if (std::strcmp(env_value, "2") == 0) {
    return DiffusionFp8DynamicInputs::kQuantizePerProduct;
  }
  return DiffusionFp8DynamicInputs::kOneQuantize;
}

struct Fp8DynamicInputFacts {
  bool input_runtime_float32 = false;
  bool input_unquantized = false;
  bool has_static_qdq_chain = false;
};

inline bool AcceptsFp8DynamicInputs(const char* policy,
                                    DiffusionActivations activations,
                                    const char* env_value,
                                    const Fp8DynamicInputFacts& facts) {
  return PlanDiffusionFp8DynamicInputs(policy, activations, env_value) !=
             DiffusionFp8DynamicInputs::kOff &&
         facts.input_runtime_float32 && facts.input_unquantized &&
         !facts.has_static_qdq_chain;
}

// Per-row dynamic E4M3FN activation scale:
//   s = max(max_k |row[k]| / 448, 1e-12).
inline float ComputeFp8DynamicRowScale(const float* row, size_t columns) {
  float max_abs = 0.0f;
  for (size_t k = 0; k < columns; ++k) {
    const float mag = std::fabs(row[k]);
    if (mag > max_abs) {
      max_abs = mag;
    }
  }
  const float raw_scale = max_abs / kFp8E4M3FnMax;
  return raw_scale > kFp8DynamicMinScale ? raw_scale : kFp8DynamicMinScale;
}

// Per-row dynamic E4M3FN fake-quantization reference: scales each row by
// s = ComputeFp8DynamicRowScale(row), rounds x / s to E4M3FN (saturating at
// +/-448), and writes float(q) * s into `out`. If `row_scales` is non-null,
// writes `rows` per-row scales to it.
inline void QuantizeDequantizeFp8DynamicRows(const float* input, size_t rows,
                                             size_t columns, float* out,
                                             float* row_scales = nullptr) {
  for (size_t r = 0; r < rows; ++r) {
    const float* src = input + r * columns;
    float* dst = out + r * columns;
    const float scale = ComputeFp8DynamicRowScale(src, columns);
    if (row_scales != nullptr) {
      row_scales[r] = scale;
    }
    for (size_t k = 0; k < columns; ++k) {
      const uint8_t code = FloatToFp8E4M3FnBits(src[k] / scale);
      dst[k] = Fp8E4M3FnBitsToFloat(code) * scale;
    }
  }
}

// Candidate switch (off unless "1" or "2"): lowers eligible constant-weight
// FULLY_CONNECTED ops (direct FP8 or FLOAT16 behind DEQUANTIZE, at least 2^16
// weight elements, runtime FLOAT32 input) under diffusion + FP32 activations as
// per-token dynamic INT8 x per-row INT8 products:
//   weights (host):  s_w[r] = max|w_real[r, :]| / 127  (1 for an all-zero row)
//                    q[r, :] = clamp(round_half_even(w_real[r, :] / s_w[r]),
//                    -127, 127)
//   input (device):  a = max(ReduceMax(Abs(x), last axis) / 127, 1e-12)
//                    xq = IQuantize(x / a, scale 1.0, kINT8)  (one per input)
//   product:         y = MatMul(IDequantize(xq, 1.0, kFLOAT),
//                               IDequantize(q, s_w, axis 0, kFLOAT)^T)
//   result:          y * a (+ bias, fused activation).
//   "1": every eligible FULLY_CONNECTED.
//   "2": only eligible FULLY_CONNECTED ops whose input tensor is shared by at
//        least two eligible FULLY_CONNECTED ops (e.g. q/k/v/MLP-in).
//   "4": bench/probe mode on every eligible FULLY_CONNECTED: both dequantizes
//        emit kHALF, 2^-4 is folded into the activation dequantize scale, and
//        the kHALF product is cast to kFLOAT and multiplied by (a * 2^4).
// When it applies to an op it takes precedence over FP8 lowerings; if the
// input comes through a static FP8 QUANTIZE -> DEQUANTIZE pair, the product
// reads the pair's source tensor instead, bypassing the pair when every
// consumer of its DEQUANTIZE is taken.
inline constexpr char kDiffusionInt8ProductsEnv[] =
    "LITERT_NVIDIA_TENSORRT_DIFFUSION_INT8_PRODUCTS";

inline constexpr float kInt8SymmetricMax = 127.0f;
inline constexpr float kInt8DynamicMinScale = 1e-12f;
inline constexpr uint64_t kInt8ProductMinWeightElements = 65536;

enum class DiffusionInt8Products {
  kOff,
  kAll,
  kSharedInputOnly,
  kAllHalfDequant,
};

inline DiffusionInt8Products PlanDiffusionInt8Products(
    const char* policy, DiffusionActivations activations,
    const char* env_value) {
  if (!IsDiffusionPartitionPolicy(policy) ||
      activations != DiffusionActivations::kFloat32 || env_value == nullptr) {
    return DiffusionInt8Products::kOff;
  }
  if (std::strcmp(env_value, "1") == 0) {
    return DiffusionInt8Products::kAll;
  }
  if (std::strcmp(env_value, "2") == 0) {
    return DiffusionInt8Products::kSharedInputOnly;
  }
  if (std::strcmp(env_value, "4") == 0) {
    return DiffusionInt8Products::kAllHalfDequant;
  }
  return DiffusionInt8Products::kOff;
}

enum class Int8ProductWeightKind {
  kNone,
  kDirectFp8,
  kFloat16Dequant,
};

struct Int8ProductFacts {
  bool input_runtime_float32 = false;
  bool input_unquantized = false;
  bool output_float32 = false;
  bool output_unquantized = false;
  Int8ProductWeightKind weight_kind = Int8ProductWeightKind::kNone;
  int64_t weight_rows = 0;
  int64_t weight_cols = 0;
  // Number of eligible FULLY_CONNECTED ops reading the same effective input
  // tensor (for LITERT_NVIDIA_TENSORRT_DIFFUSION_INT8_PRODUCTS=2).
  size_t shared_input_eligible_fcs = 1;
};

inline bool IsInt8ProductWeightShapeEligible(int64_t rows, int64_t cols) {
  if (rows <= 0 || cols <= 0) {
    return false;
  }
  const uint64_t r = static_cast<uint64_t>(rows);
  const uint64_t c = static_cast<uint64_t>(cols);
  if (r > std::numeric_limits<uint64_t>::max() / c) {
    return true;
  }
  return r * c >= kInt8ProductMinWeightElements;
}

inline bool AcceptsInt8ProductEligibility(const char* policy,
                                          DiffusionActivations activations,
                                          const char* env_value,
                                          const Int8ProductFacts& facts) {
  return PlanDiffusionInt8Products(policy, activations, env_value) !=
             DiffusionInt8Products::kOff &&
         facts.input_runtime_float32 && facts.input_unquantized &&
         facts.output_float32 && facts.output_unquantized &&
         facts.weight_kind != Int8ProductWeightKind::kNone &&
         IsInt8ProductWeightShapeEligible(facts.weight_rows, facts.weight_cols);
}

inline bool AcceptsInt8Product(const char* policy,
                               DiffusionActivations activations,
                               const char* env_value,
                               const Int8ProductFacts& facts) {
  if (!AcceptsInt8ProductEligibility(policy, activations, env_value, facts)) {
    return false;
  }
  const DiffusionInt8Products mode =
      PlanDiffusionInt8Products(policy, activations, env_value);
  return mode == DiffusionInt8Products::kAll ||
         mode == DiffusionInt8Products::kAllHalfDequant ||
         facts.shared_input_eligible_fcs >= 2;
}

// Whether a static FP8 QUANTIZE -> DEQUANTIZE pair feeding taken INT8 products
// can be placed in unlowered_ops_ (bypassed completely).
struct Int8BypassPairFacts {
  bool pair_valid = false;
  size_t quant_uses = 0;
  size_t dequant_uses = 0;
  size_t dequant_taken_fcs = 0;
  bool quant_is_subgraph_output = false;
  bool dequant_is_subgraph_output = false;
};

inline bool BypassStaticFp8QdqPairForInt8(const Int8BypassPairFacts& facts) {
  return facts.pair_valid && facts.quant_uses == 1 && facts.dequant_uses > 0 &&
         facts.dequant_taken_fcs == facts.dequant_uses &&
         !facts.quant_is_subgraph_output && !facts.dequant_is_subgraph_output;
}

// Requantizes one row of real weights to symmetric INT8 in [-127, 127]:
//   s = max_k |row[k]| / 127  (1.0f for an all-zero or underflowing row),
//   q[k] = clamp(round_half_even(row[k] / s), -127, 127).
// Returns s.
inline float RequantizeRowToSymmetricInt8(const float* row, size_t columns,
                                          int8_t* out_q) {
  float max_abs = 0.0f;
  for (size_t k = 0; k < columns; ++k) {
    const float mag = std::fabs(row[k]);
    if (mag > max_abs) {
      max_abs = mag;
    }
  }
  const float scale = max_abs / kInt8SymmetricMax;
  if (scale == 0.0f) {
    for (size_t k = 0; k < columns; ++k) {
      out_q[k] = 0;
    }
    return 1.0f;
  }
  for (size_t k = 0; k < columns; ++k) {
    const float rounded = RoundHalfToEven(row[k] / scale);
    const float clamped =
        std::max(-kInt8SymmetricMax, std::min(kInt8SymmetricMax, rounded));
    out_q[k] = static_cast<int8_t>(clamped);
  }
  return scale;
}

// Per-row dynamic symmetric INT8 activation scale:
//   a = max(max_k |row[k]| / 127, 1e-12).
inline float ComputeInt8DynamicRowScale(const float* row, size_t columns) {
  float max_abs = 0.0f;
  for (size_t k = 0; k < columns; ++k) {
    const float mag = std::fabs(row[k]);
    if (mag > max_abs) {
      max_abs = mag;
    }
  }
  const float raw_scale = max_abs / kInt8SymmetricMax;
  return raw_scale > kInt8DynamicMinScale ? raw_scale : kInt8DynamicMinScale;
}

// Candidate switch (off unless "int8" or "fp8"): dynamically quantizes narrow
// constant-weight FULLY_CONNECTED ops (eligible in W5's sense, rows <= cols,
// and the effective input tensor has no other FULLY_CONNECTED consumer) under
// diffusion + FP32 activations:
//   "int8": W5 per-token dynamic INT8 x per-row INT8 lowering.
//   "fp8":  W4-dyn per-token dynamic FP8 lowering (with FLOAT16 weights
//           host-requantized per row to E4M3FN; direct FP8 weights kept).
// Preceding static FP8 Q/DQ pairs are bypassed by W5's rule.
inline constexpr char kDiffusionNarrowProductsEnv[] =
    "LITERT_NVIDIA_TENSORRT_DIFFUSION_NARROW_PRODUCTS";

enum class DiffusionNarrowProducts {
  kOff,
  kInt8,
  kFp8,
};

inline DiffusionNarrowProducts PlanDiffusionNarrowProducts(
    const char* policy, DiffusionActivations activations,
    const char* env_value) {
  if (!IsDiffusionPartitionPolicy(policy) ||
      activations != DiffusionActivations::kFloat32 || env_value == nullptr) {
    return DiffusionNarrowProducts::kOff;
  }
  if (std::strcmp(env_value, "int8") == 0) {
    return DiffusionNarrowProducts::kInt8;
  }
  if (std::strcmp(env_value, "fp8") == 0) {
    return DiffusionNarrowProducts::kFp8;
  }
  return DiffusionNarrowProducts::kOff;
}

// Whether a product with [rows, cols] weights and `input_fc_consumers` total
// FULLY_CONNECTED consumers of its effective input tensor is "narrow".
inline bool IsNarrowDiffusionProduct(int64_t rows, int64_t cols,
                                     size_t input_fc_consumers) {
  return rows > 0 && cols > 0 && rows <= cols && input_fc_consumers == 1;
}

struct NarrowProductFacts {
  bool input_runtime_float32 = false;
  bool input_unquantized = false;
  bool output_float32 = false;
  bool output_unquantized = false;
  Int8ProductWeightKind weight_kind = Int8ProductWeightKind::kNone;
  int64_t weight_rows = 0;
  int64_t weight_cols = 0;
  size_t input_fc_consumers = 0;
};

inline bool AcceptsNarrowProduct(const char* policy,
                                 DiffusionActivations activations,
                                 const char* env_value,
                                 const NarrowProductFacts& facts) {
  return PlanDiffusionNarrowProducts(policy, activations, env_value) !=
             DiffusionNarrowProducts::kOff &&
         facts.input_runtime_float32 && facts.input_unquantized &&
         facts.output_float32 && facts.output_unquantized &&
         facts.weight_kind != Int8ProductWeightKind::kNone &&
         IsInt8ProductWeightShapeEligible(facts.weight_rows,
                                          facts.weight_cols) &&
         IsNarrowDiffusionProduct(facts.weight_rows, facts.weight_cols,
                                  facts.input_fc_consumers);
}

// Requantizes one row of real weights to symmetric E4M3FN FP8:
//   s = max_k |row[k]| / 448  (1.0f for an all-zero or underflowing row),
//   q[k] = FloatToFp8E4M3FnBits(row[k] / s).
// Returns s.
inline float RequantizeRowToFp8E4M3Fn(const float* row, size_t columns,
                                      uint8_t* out_q) {
  float max_abs = 0.0f;
  for (size_t k = 0; k < columns; ++k) {
    const float mag = std::fabs(row[k]);
    if (mag > max_abs) {
      max_abs = mag;
    }
  }
  const float scale = max_abs / kFp8E4M3FnMax;
  if (scale == 0.0f) {
    for (size_t k = 0; k < columns; ++k) {
      out_q[k] = 0;
    }
    return 1.0f;
  }
  for (size_t k = 0; k < columns; ++k) {
    out_q[k] = FloatToFp8E4M3FnBits(row[k] / scale);
  }
  return scale;
}

// Scalar reference for per-token dynamic INT8 x per-row INT8 product:
//   a_m = ComputeInt8DynamicRowScale(x[m, :]),
//   xq[m, k] = clamp(round_half_even(x[m, k] / a_m), -127, 127),
//   out[m, r] = (sum_k xq[m, k] * weights_q[r, k]) * weight_scales[r] * a_m
//               + bias[r].
inline std::vector<float> Int8DynamicProductReference(
    const float* input, size_t tokens, size_t rows, size_t columns,
    const int8_t* weights_q, const float* weight_scales,
    const float* bias = nullptr) {
  std::vector<int8_t> x_q(tokens * columns);
  std::vector<float> act_scales(tokens);
  for (size_t m = 0; m < tokens; ++m) {
    const float* src = input + m * columns;
    int8_t* dst = x_q.data() + m * columns;
    const float a = ComputeInt8DynamicRowScale(src, columns);
    act_scales[m] = a;
    for (size_t k = 0; k < columns; ++k) {
      const float rounded = RoundHalfToEven(src[k] / a);
      const float clamped =
          std::max(-kInt8SymmetricMax, std::min(kInt8SymmetricMax, rounded));
      dst[k] = static_cast<int8_t>(clamped);
    }
  }
  std::vector<float> out(tokens * rows, 0.0f);
  for (size_t r = 0; r < rows; ++r) {
    const int8_t* w_row = weights_q + r * columns;
    const double w_scale = static_cast<double>(weight_scales[r]);
    const double b = bias == nullptr ? 0.0 : static_cast<double>(bias[r]);
    for (size_t m = 0; m < tokens; ++m) {
      const int8_t* a_row = x_q.data() + m * columns;
      int64_t acc = 0;
      for (size_t k = 0; k < columns; ++k) {
        acc += static_cast<int64_t>(a_row[k]) * static_cast<int64_t>(w_row[k]);
      }
      out[m * rows + r] =
          static_cast<float>(static_cast<double>(acc) * w_scale *
                                 static_cast<double>(act_scales[m]) +
                             b);
    }
  }
  return out;
}

// Optimization switch (default ON under diffusion + FP32/BF16 activations; =0
// rolls back): converts constant FLOAT32 CONV_2D filter (and bias) weights to
// FLOAT16 on the host, casts the NHWC-transposed input to FLOAT16 for the
// convolution, and casts the output back to the activation type.
inline constexpr char kDiffusionFp16ConvEnv[] =
    "LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_CONV";

inline bool UseDiffusionFp16Conv(const char* policy,
                                 DiffusionActivations activations,
                                 const char* env_value) {
  if (!IsDiffusionPartitionPolicy(policy) ||
      !SupportsDiffusionFullRangeActivations(activations)) {
    return false;
  }
  return env_value == nullptr || env_value[0] == '\0' ||
         std::strcmp(env_value, "0") != 0;
}

// Converts `count` IEEE-754 float32 values to binary16 bits using
// round-to-nearest-even (FloatToHalfBits).
inline void ConvertFloat32ToFp16Bits(const float* src, size_t count,
                                     uint16_t* dst) {
  for (size_t i = 0; i < count; ++i) {
    dst[i] = FloatToHalfBits(src[i]);
  }
}

// Whether `scales` can scale a dequantize: every one finite and above zero.
inline bool BlockScalesAreUsable(const std::vector<float>& scales) {
  if (scales.empty()) {
    return false;
  }
  for (const float scale : scales) {
    if (!(scale > 0.0f) || !std::isfinite(scale)) {
      return false;
    }
  }
  return true;
}

// EMBEDDING_LOOKUP(ids, table) as TensorRT layers: the rows that INT32 ids [N]
// select from a constant table [rows, columns], by a gather of the table and,
// for an INT8 table, one FP32 multiply by the scale of each row. The text
// encoder of an image generation model starts with one over an INT8 table
// with a scale per row. The other policies take an FP32 table only, through a
// CUDA plugin that needs a GPU to build.

// The forms of table that are taken.
enum class EmbeddingTableKind {
  // FLOAT32 without quantization: out[i, j] = table[ids[i], j].
  kFloat32,
  // INT8 with one scale: out[i, j] = float(q[ids[i], j]) * scale.
  kInt8PerTensor,
  // INT8 with one scale per row (per-channel quantization along axis 0):
  // out[i, j] = float(q[ids[i], j]) * scales[ids[i]].
  kInt8PerRow,
};

// The element type of a table, as far as PlanDiffusionEmbeddingLookup tells
// one from another.
enum class EmbeddingTableElement { kOther, kFloat32, kInt8 };

// How a table is quantized: not at all, with one scale and zero point, with
// one of each per slice along an axis, or in another way (blockwise).
enum class EmbeddingTableQuantization {
  kNone,
  kPerTensor,
  kPerChannel,
  kOther
};

// What PlanDiffusionEmbeddingLookup needs to know of an EMBEDDING_LOOKUP op.
struct DiffusionEmbeddingLookupFacts {
  // The ids: a constant of the model or a value computed at run time, INT32
  // or not, and their shape when it is static.
  bool ids_constant = false;
  bool ids_int32 = false;
  bool ids_static = false;
  std::vector<int64_t> ids_dims;
  // The table: a constant of the model or not, its element type, its shape
  // when it is static, and the bytes the model holds for it.
  bool table_constant = false;
  EmbeddingTableElement table_element = EmbeddingTableElement::kOther;
  bool table_static = false;
  std::vector<int64_t> table_dims;
  int64_t table_bytes = 0;
  // Its quantization: one scale and zero point for kPerTensor, one of each
  // per slice along `quantized_dimension` for kPerChannel.
  EmbeddingTableQuantization quantization = EmbeddingTableQuantization::kNone;
  int32_t quantized_dimension = 0;
  std::vector<float> scales;
  std::vector<int64_t> zero_points;
  // The result: FLOAT32 or not, quantized or not, and its shape when it is
  // static.
  bool output_float32 = false;
  bool output_unquantized = false;
  bool output_static = false;
  std::vector<int64_t> output_dims;
};

// The largest table that is taken, in elements: an INT8 table is a constant
// of two bytes per element in the plan, which this keeps within 2 GiB.
inline constexpr int64_t kMaxDiffusionEmbeddingTableElements = int64_t{1} << 30;

// The form of the table of an EMBEDDING_LOOKUP that is taken, or nullopt when
// the op is not. Taken under the diffusion policy only, for:
//   - ids computed at run time, INT32, of static shape [N], N > 0;
//   - a constant table of static shape [rows, columns], both above zero and
//     rows * columns <= kMaxDiffusionEmbeddingTableElements, whose bytes are
//     exactly its elements;
//   - an unquantized FLOAT32 result of static shape [N, columns];
//   - a table that is FLOAT32 without quantization, or INT8 with one scale,
//     or INT8 with one scale per row (quantized dimension 0, `rows` scales),
//     every scale finite and every zero point 0.
//
// A scale has to be finite, not above zero: a row of zeros may carry the scale
// 0, and no dequantize layer sees these scales, the lowering multiplies by
// them. The TFLite kernel computes float(q) * scale the same way and does not
// apply a zero point; it requires the first one to be 0, this requires all.
inline std::optional<EmbeddingTableKind> PlanDiffusionEmbeddingLookup(
    bool diffusion_policy, const DiffusionEmbeddingLookupFacts& facts) {
  if (!diffusion_policy || facts.ids_constant || !facts.ids_int32 ||
      !facts.ids_static || facts.ids_dims.size() != 1 ||
      facts.ids_dims[0] <= 0) {
    return std::nullopt;
  }
  if (!facts.table_constant || !facts.table_static ||
      facts.table_dims.size() != 2) {
    return std::nullopt;
  }
  const int64_t rows = facts.table_dims[0];
  const int64_t columns = facts.table_dims[1];
  if (rows <= 0 || columns <= 0 ||
      rows > kMaxDiffusionEmbeddingTableElements / columns) {
    return std::nullopt;
  }
  if (!facts.output_float32 || !facts.output_unquantized ||
      !facts.output_static || facts.output_dims.size() != 2 ||
      facts.output_dims[0] != facts.ids_dims[0] ||
      facts.output_dims[1] != columns) {
    return std::nullopt;
  }
  const int64_t elements = rows * columns;
  if (facts.table_element == EmbeddingTableElement::kFloat32) {
    if (facts.quantization != EmbeddingTableQuantization::kNone ||
        facts.table_bytes != elements * static_cast<int64_t>(sizeof(float))) {
      return std::nullopt;
    }
    return EmbeddingTableKind::kFloat32;
  }
  if (facts.table_element != EmbeddingTableElement::kInt8 ||
      facts.table_bytes != elements) {
    return std::nullopt;
  }
  EmbeddingTableKind kind = EmbeddingTableKind::kInt8PerTensor;
  size_t expected = 1;
  switch (facts.quantization) {
    case EmbeddingTableQuantization::kPerTensor:
      break;
    case EmbeddingTableQuantization::kPerChannel:
      if (facts.quantized_dimension != 0) {
        return std::nullopt;
      }
      kind = EmbeddingTableKind::kInt8PerRow;
      expected = static_cast<size_t>(rows);
      break;
    case EmbeddingTableQuantization::kNone:
    case EmbeddingTableQuantization::kOther:
      return std::nullopt;
  }
  if (facts.scales.size() != expected || facts.zero_points.size() != expected) {
    return std::nullopt;
  }
  for (size_t i = 0; i < expected; ++i) {
    if (!std::isfinite(facts.scales[i]) || facts.zero_points[i] != 0) {
      return std::nullopt;
    }
  }
  return kind;
}

// The name of `kind` in the builder's log line.
inline const char* EmbeddingTableKindName(EmbeddingTableKind kind) {
  switch (kind) {
    case EmbeddingTableKind::kFloat32:
      return "float32";
    case EmbeddingTableKind::kInt8PerTensor:
      return "int8_per_tensor";
    case EmbeddingTableKind::kInt8PerRow:
      return "int8_per_row";
  }
  return "unknown";
}

// The FLOAT16 bits of float(q) for each of `count` INT8 values: an integer in
// [-128, 127] is exact in FLOAT16. `dst` has room for `count` elements.
inline void ConvertInt8ToFp16IntegerBits(const int8_t* src, size_t count,
                                         uint16_t* dst) {
  uint16_t bits[256];
  for (int q = -128; q <= 127; ++q) {
    bits[static_cast<uint8_t>(q)] = FloatToHalfBits(static_cast<float>(q));
  }
  for (size_t i = 0; i < count; ++i) {
    dst[i] = bits[static_cast<uint8_t>(src[i])];
  }
}

// Candidate switch (default OFF; "1" turns it on): FP16 islands. Under the
// diffusion policy with FP32 activations a CONV_2D computes in FP16
// (UseDiffusionFp16Conv) and casts its result back to FP32, so everything
// between two convolutions of an image decoder (the op-by-op group norm, the
// SiLU, the residual add, the upsampling) runs on FP32 tensors of activation
// size. With the switch, in a graph that has such a convolution, the result of
// a convolution stays FP16 and the ops between convolutions that can take it
// compute in FP16; the statistics of a norm (mean, variance, reciprocal
// square root) stay in FP32. Every other op sees an FP32 view as before, and
// a graph without such a convolution is built by the same calls as with the
// switch unset.
inline constexpr char kDiffusionFp16IslandsEnv[] =
    "LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_ISLANDS";

// Whether FP16 islands are enabled (default ON under diffusion + FP32
// activations with FP16 convolutions on; =0 rolls back).
inline bool UseDiffusionFp16Islands(const char* policy,
                                    DiffusionActivations activations,
                                    const char* fp16_conv_env,
                                    const char* env_value) {
  if (!IsDiffusionPartitionPolicy(policy) ||
      activations != DiffusionActivations::kFloat32 ||
      !UseDiffusionFp16Conv(policy, activations, fp16_conv_env)) {
    return false;
  }
  return env_value == nullptr || env_value[0] == '\0' ||
         std::strcmp(env_value, "0") != 0;
}

// Whether a FLOAT32 constant next to an FP16 island value is converted to
// FP16, so that the op computes in FP16: every element finite and at most
// 65504 in magnitude (no Inf), and the largest magnitude 0 or at least 2^-14
// (the smallest normal FP16). The test is on the largest element: the weight
// or bias of a norm with a few tiny elements is converted (a subnormal rounds
// with an absolute error of at most 2^-25), a constant that is tiny
// throughout (a small scale factor) is not, it would lose its significant
// bits. An empty constant is not converted.
inline bool Float32ConstantFitsFp16(const float* values, size_t count) {
  if (count == 0) {
    return false;
  }
  float largest = 0.0f;
  for (size_t i = 0; i < count; ++i) {
    const float magnitude = std::fabs(values[i]);
    if (!std::isfinite(magnitude) || magnitude > 65504.0f) {
      return false;
    }
    largest = std::max(largest, magnitude);
  }
  return largest == 0.0f || largest >= std::ldexp(1.0f, -14);
}

// The largest magnitude among `count` FLOAT32 values, 0 for none.
inline float Float32MaxMagnitude(const float* values, size_t count) {
  float largest = 0.0f;
  for (size_t i = 0; i < count; ++i) {
    largest = std::max(largest, std::fabs(values[i]));
  }
  return largest;
}

// A binary elementwise op with an FP16 island value among its operands.
enum class IslandElementwiseOp { kAdd, kSub, kMul, kDiv, kMaximum, kMinimum };

// The largest finite FLOAT16.
inline constexpr float kFp16Max = 65504.0f;

// What PlanIslandElementwise needs to know of one operand.
struct IslandElementwiseOperand {
  // A FLOAT32 value of the model computed at run time and held in FP16.
  bool island_value = false;
  // A bound on the magnitude of an island value that the builder recorded
  // when it produced the value: 1 for the result of LOGISTIC or TANH, the
  // square root of the reduced count for the result of a norm core, and what
  // follows from those through the ops below. Most values have none (the
  // result of a convolution).
  bool has_bound = false;
  float bound = 0.0f;
  // An unquantized FLOAT32 constant of the model: whether it converts to FP16
  // (Float32ConstantFitsFp16), and its largest magnitude.
  bool float32_constant = false;
  bool constant_fits_fp16 = false;
  float constant_max_magnitude = 0.0f;
};

// Whether the op computes in FP16, its result an island value, and the bound
// that result then carries.
struct IslandElementwisePlan {
  bool fp16 = false;
  bool has_bound = false;
  float bound = 0.0f;

  friend bool operator==(const IslandElementwisePlan& a,
                         const IslandElementwisePlan& b) {
    return a.fp16 == b.fp16 && a.has_bound == b.has_bound &&
           (!a.has_bound || a.bound == b.bound);
  }
};

// The type an elementwise op with an island value computes in. The rule: an
// FP16 result must not overflow where the FP32 graph of today is finite,
// beyond what is accepted for the FP16 result of a convolution. When the op
// does not compute in FP16, the island values among its operands are read
// through their FP32 views and it computes in FP32, as without the switch.
//   - No island value among the operands: not FP16 (the op is not the
//     island's).
//   - Two island values: FP16 for ADD, SUB, MAXIMUM and MINIMUM. For MUL only
//     when one of them is bounded by 1 (SiLU, x * sigmoid(x)): the product of
//     two unbounded FP16 values overflows above 65504, as the square of a
//     norm written op by op does above 255. The product carries the bound of
//     the other operand when that has one.
//   - An island value and a constant that fits FP16: FP16 for ADD and SUB,
//     with the bound B + max|c| when the value has a bound B. For MUL only
//     when the value has a bound B and B * max|c| is at most 65504, which is
//     then the bound of the product: the affine weight of a norm over the
//     result of its core.
//   - DIV: not FP16. A quotient is unbounded for a small divisor.
//   - Anything else (an FP32 value computed at run time, a constant that does
//     not fit, MAXIMUM or MINIMUM with a constant): not FP16.
inline IslandElementwisePlan PlanIslandElementwise(
    IslandElementwiseOp op, const IslandElementwiseOperand& lhs,
    const IslandElementwiseOperand& rhs) {
  IslandElementwisePlan plan;
  if ((!lhs.island_value && !rhs.island_value) ||
      op == IslandElementwiseOp::kDiv) {
    return plan;
  }
  if (lhs.island_value && rhs.island_value) {
    if (op != IslandElementwiseOp::kMul) {
      plan.fp16 = true;
      return plan;
    }
    const bool lhs_unit = lhs.has_bound && lhs.bound <= 1.0f;
    const bool rhs_unit = rhs.has_bound && rhs.bound <= 1.0f;
    if (!lhs_unit && !rhs_unit) {
      return plan;
    }
    plan.fp16 = true;
    // |x * y| <= |y| for |x| <= 1: the bound of the operand that is not the
    // unit one, or of either when both are.
    const IslandElementwiseOperand& other = lhs_unit ? rhs : lhs;
    plan.has_bound = other.has_bound;
    plan.bound = other.bound;
    if (lhs_unit && rhs_unit) {
      plan.bound = std::min(lhs.bound, rhs.bound);
    }
    return plan;
  }
  const IslandElementwiseOperand& value = lhs.island_value ? lhs : rhs;
  const IslandElementwiseOperand& constant = lhs.island_value ? rhs : lhs;
  if (!constant.float32_constant || !constant.constant_fits_fp16) {
    return plan;
  }
  switch (op) {
    case IslandElementwiseOp::kAdd:
    case IslandElementwiseOp::kSub:
      plan.fp16 = true;
      if (value.has_bound) {
        plan.has_bound = true;
        plan.bound = value.bound + constant.constant_max_magnitude;
      }
      return plan;
    case IslandElementwiseOp::kMul: {
      if (!value.has_bound) {
        return plan;
      }
      const float product = value.bound * constant.constant_max_magnitude;
      if (!(product <= kFp16Max)) {
        return plan;
      }
      plan.fp16 = true;
      plan.has_bound = true;
      plan.bound = product;
      return plan;
    }
    case IslandElementwiseOp::kDiv:
    case IslandElementwiseOp::kMaximum:
    case IslandElementwiseOp::kMinimum:
      return plan;
  }
  return plan;
}

// The norm core: the part of a group norm (or layer norm) written op by op
// that normalizes, between the reshape to groups and the affine weight:
//   m  = MEAN(a, axes, keep_dims)
//   d  = SUB(a, m)
//   sq = MUL(d, d)        or  SQUARED_DIFFERENCE(a, m), in either order
//   v  = MEAN(sq, axes)   keep_dims or not
//   ve = ADD(v, eps)      eps a FLOAT32 constant of one element, either
//                         order; with one RESHAPE before or after it when the
//                         second MEAN does not keep its dims
//   r  = RSQRT(ve)        its operand has the shape of m
//   o  = MUL(d, r)        in either order: the "apply" op
// none of them with a fused activation.
// Under FP16 islands the whole core lowers at the apply op, with the
// statistics (m, the variance, r) in FP32 and the result in FP16, written as
// a * r + (-m * r): the squares are never formed in FP16, and no FP32 tensor
// of the size of `a` has more than one reader.

// How the square of a norm core is written.
enum class NormCoreSquare {
  kNone,
  // MUL(d, d): both operands are d.
  kProductOfDifference,
  // SQUARED_DIFFERENCE(a, m) or SQUARED_DIFFERENCE(m, a).
  kSquaredDifference,
};

// What AcceptsDiffusionNormCore needs to know of the ops behind an RSQRT. The
// builder fills it as far as the chain goes: a link that is missing leaves
// its flag false.
struct DiffusionNormCoreFacts {
  // Every op of the chain is one the builder lowers in order: among the ops
  // of the subgraph, not claimed by another lowering, each before its reader.
  bool ops_in_order = false;
  // Every tensor of the chain is FLOAT32, unquantized, of static shape.
  bool static_float32 = false;
  // `a` is computed at run time.
  bool input_runtime = false;
  // The shapes of a, of m, and of the operand of the RSQRT.
  std::vector<int64_t> input_dims;
  std::vector<int64_t> mean_dims;
  std::vector<int64_t> rsqrt_input_dims;
  // m = MEAN(a, mean_axes, mean_keep_dims), the axes constant.
  bool mean_of_input = false;
  std::vector<int32_t> mean_axes;
  bool mean_keep_dims = false;
  // d = SUB(a, m), in that order.
  bool difference_of_input_and_mean = false;
  // sq, and v = MEAN(sq, variance_axes), the axes constant.
  NormCoreSquare square = NormCoreSquare::kNone;
  bool variance_is_mean_of_square = false;
  std::vector<int32_t> variance_axes;
  // The tail from v to the operand of the RSQRT: one ADD of a FLOAT32
  // constant of one element (`epsilon`), and the number of RESHAPE ops.
  bool epsilon_added = false;
  float epsilon = 0.0f;
  int tail_reshapes = 0;
  // The apply: MUL of d and r.
  bool apply_is_product_of_difference_and_rsqrt = false;
  // The readers of each tensor, an op that reads a tensor through two
  // operands counted twice: m, d, sq, v, the most-read tensor of the tail,
  // and r.
  size_t mean_uses = 0;
  size_t difference_uses = 0;
  size_t square_uses = 0;
  size_t variance_uses = 0;
  size_t tail_uses = 0;
  size_t rsqrt_uses = 0;
  // One of m, d, sq, v, the tail tensors or r is an output of the subgraph.
  bool intermediate_is_output = false;
  // None of the ops of the chain has a fused activation: the SUB, the square,
  // the ADD of epsilon and the apply can state one (RELU, RELU6, RELU_N1_TO_1),
  // which the lowering of the core as one unit would not apply.
  bool no_fused_activation = false;
};

// The largest number of elements one statistic of a norm core reduces: the
// result (a - m) * r is at most the square root of that count in magnitude,
// 32768 here, which FP16 holds.
inline constexpr int64_t kMaxNormCoreReducedElements = int64_t{1} << 30;

// Whether the chain described by `facts` is a norm core.
inline bool AcceptsDiffusionNormCore(const DiffusionNormCoreFacts& facts) {
  if (!facts.ops_in_order || !facts.static_float32 || !facts.input_runtime ||
      !facts.mean_of_input || !facts.mean_keep_dims ||
      !facts.difference_of_input_and_mean ||
      facts.square == NormCoreSquare::kNone ||
      !facts.variance_is_mean_of_square || !facts.epsilon_added ||
      !facts.apply_is_product_of_difference_and_rsqrt ||
      facts.intermediate_is_output || !facts.no_fused_activation) {
    return false;
  }
  // The axes: at least one, each within the rank, none twice, the same for
  // both statistics whatever their order.
  const int rank = static_cast<int>(facts.input_dims.size());
  if (rank == 0 || rank > 8 || facts.mean_axes.empty()) {
    return false;
  }
  std::vector<bool> reduced(rank, false);
  for (const int32_t axis : facts.mean_axes) {
    if (axis < 0 || axis >= rank || reduced[axis]) {
      return false;
    }
    reduced[axis] = true;
  }
  std::vector<bool> variance_reduced(rank, false);
  for (const int32_t axis : facts.variance_axes) {
    if (axis < 0 || axis >= rank || variance_reduced[axis]) {
      return false;
    }
    variance_reduced[axis] = true;
  }
  if (reduced != variance_reduced) {
    return false;
  }
  // The shapes: m is `a` with the reduced axes of size 1, and so is the
  // operand of the RSQRT. The count each statistic reduces is bounded.
  if (facts.mean_dims.size() != facts.input_dims.size() ||
      facts.rsqrt_input_dims != facts.mean_dims) {
    return false;
  }
  int64_t reduced_elements = 1;
  for (int i = 0; i < rank; ++i) {
    const int64_t dim = facts.input_dims[i];
    if (dim <= 0 || facts.mean_dims[i] != (reduced[i] ? 1 : dim)) {
      return false;
    }
    if (reduced[i]) {
      if (dim > kMaxNormCoreReducedElements / reduced_elements) {
        return false;
      }
      reduced_elements *= dim;
    }
  }
  if (!std::isfinite(facts.epsilon) || facts.epsilon < 0.0f ||
      facts.tail_reshapes < 0 || facts.tail_reshapes > 1) {
    return false;
  }
  // The readers, exactly: m by the SUB (and by the SQUARED_DIFFERENCE); d by
  // the apply (and by both operands of its square); everything else by one
  // op.
  const bool product = facts.square == NormCoreSquare::kProductOfDifference;
  return facts.mean_uses == (product ? 1u : 2u) &&
         facts.difference_uses == (product ? 3u : 1u) &&
         facts.square_uses == 1 && facts.variance_uses == 1 &&
         facts.tail_uses == 1 && facts.rsqrt_uses == 1;
}

// Optimization switch (default "native" under FP16 islands; "core" rolls back;
// "native32" opts into FP32 INormalizationLayer): lowers a matched 4-D
// GroupNorm (RESHAPE [N, C, H, W] -> [N, G, C/G, H*W] -> norm core over axes
// {2, 3} -> RESHAPE [N, C, H, W]) directly on the 4-D tensor without forming
// the channel-major view.
inline constexpr char kDiffusionGroupNormEnv[] =
    "LITERT_NVIDIA_TENSORRT_DIFFUSION_GROUP_NORM";

enum class DiffusionGroupNormMode {
  // Rollback ("core") or FP16 islands disabled: keep the reshaped norm core.
  kCore,
  // Default under FP16 islands (unset, empty, or "native"): TensorRT
  // INormalizationLayer directly on x (kHALF in an island).
  kNative,
  // Opt-in ("native32"): Cast(kFLOAT) -> TensorRT INormalizationLayer ->
  // Cast(kHALF).
  kNative32,
};

struct DiffusionGroupNormChoice {
  DiffusionGroupNormMode mode = DiffusionGroupNormMode::kNative;
  // False for a value that is neither unset nor one of core/native/native32:
  // the caller warns and uses the default (kNative).
  bool recognized = true;
};

inline DiffusionGroupNormChoice ParseDiffusionGroupNorm(const char* value) {
  DiffusionGroupNormChoice choice;
  if (value == nullptr || value[0] == '\0') {
    return choice;
  }
  if (std::strcmp(value, "core") == 0) {
    choice.mode = DiffusionGroupNormMode::kCore;
  } else if (std::strcmp(value, "native") == 0) {
    choice.mode = DiffusionGroupNormMode::kNative;
  } else if (std::strcmp(value, "native32") == 0) {
    choice.mode = DiffusionGroupNormMode::kNative32;
  } else {
    choice.recognized = false;
  }
  return choice;
}

inline DiffusionGroupNormMode PlanDiffusionGroupNorm(
    const char* policy, DiffusionActivations activations,
    const char* fp16_conv_env, const char* fp16_islands_env,
    const char* env_value) {
  if (!UseDiffusionFp16Islands(policy, activations, fp16_conv_env,
                               fp16_islands_env)) {
    return DiffusionGroupNormMode::kCore;
  }
  return ParseDiffusionGroupNorm(env_value).mode;
}

// What AcceptsDiffusionSpatialGroupNorm needs to know of the RESHAPEs wrapping
// a matched norm core:
//   x [N, C, H, W] -> lead RESHAPE -> a [N, G, C/G, H*W]
//                  -> norm core over axes {2, 3} -> o
//                  -> trail RESHAPE -> y [N, C, H, W]
struct DiffusionSpatialGroupNormFacts {
  bool ops_in_order = false;
  bool static_float32 = false;
  bool input_runtime = false;
  std::vector<int64_t> x_dims;
  std::vector<int64_t> a_dims;
  std::vector<int64_t> out_dims;
  uint32_t core_axes_mask = 0;
  size_t lead_output_uses = 0;
  size_t core_input_uses = 0;
  bool lead_output_is_subgraph_output = false;
  size_t apply_output_uses = 0;
  bool apply_output_is_subgraph_output = false;
};

struct DiffusionSpatialGroupNormPlan {
  int64_t groups = 0;
  int64_t channels_per_group = 0;

  friend bool operator==(const DiffusionSpatialGroupNormPlan& a,
                         const DiffusionSpatialGroupNormPlan& b) {
    return a.groups == b.groups && a.channels_per_group == b.channels_per_group;
  }
};

inline std::optional<DiffusionSpatialGroupNormPlan>
AcceptsDiffusionSpatialGroupNorm(const DiffusionSpatialGroupNormFacts& facts) {
  if (!facts.ops_in_order || !facts.static_float32 || !facts.input_runtime) {
    return std::nullopt;
  }
  if (facts.core_axes_mask != ((uint32_t{1} << 2) | (uint32_t{1} << 3))) {
    return std::nullopt;
  }
  if (facts.lead_output_is_subgraph_output ||
      facts.apply_output_is_subgraph_output || facts.core_input_uses == 0 ||
      facts.lead_output_uses != facts.core_input_uses ||
      facts.apply_output_uses != 1) {
    return std::nullopt;
  }
  if (facts.x_dims.size() != 4 || facts.a_dims.size() != 4 ||
      facts.out_dims != facts.x_dims) {
    return std::nullopt;
  }
  for (int i = 0; i < 4; ++i) {
    if (facts.x_dims[i] <= 0 || facts.a_dims[i] <= 0) {
      return std::nullopt;
    }
  }
  const int64_t n = facts.x_dims[0];
  const int64_t c = facts.x_dims[1];
  const int64_t h = facts.x_dims[2];
  const int64_t w = facts.x_dims[3];
  const int64_t groups = facts.a_dims[1];
  const int64_t c_per_g = facts.a_dims[2];
  if (facts.a_dims[0] != n) {
    return std::nullopt;
  }
  if (c % groups != 0 || c / groups != c_per_g) {
    return std::nullopt;
  }
  if (h > std::numeric_limits<int64_t>::max() / w || facts.a_dims[3] != h * w) {
    return std::nullopt;
  }
  return DiffusionSpatialGroupNormPlan{groups, c_per_g};
}

// Optimization switch (default ON in schema v14 for subgraphs with an FP16
// convolution and no axis-0 rank-4 float SLICE/CONCATENATION with batch > 1;
// "1" forces on for any subgraph with a CONV_2D, "0" forces off): NCHW twins.
// A model for this plugin is NHWC, a TensorRT convolution is NCHW, and an image
// decoder export writes its group norm in NCHW between a TRANSPOSE to NCHW and
// one back. Every convolution therefore has a transpose layer on each side, and
// they do not cancel: the SiLU and the residual add lie between the norm's
// transpose back and the next convolution's transpose in. With twins active, an
// NHWC tensor that a convolution or a TRANSPOSE {0, 2, 3, 1} produces is held
// as its NCHW twin, the same values in NCHW order, and the ops between
// convolutions that can compute on the twin do so (LOGISTIC, TANH, ADD, SUB,
// MUL, RESIZE_NEAREST_NEIGHBOR, SLICE, CONCATENATION); a convolution reads the
// twin as it is, and a TRANSPOSE {0, 3, 1, 2} is the twin itself. Any other op
// reads the NHWC tensor, which is then transposed once from the twin.
inline constexpr char kDiffusionNchwTwinsEnv[] =
    "LITERT_NVIDIA_TENSORRT_DIFFUSION_NCHW_TWINS";

enum class DiffusionNchwTwinsSetting {
  // Unset, empty, or unrecognized: ON when has_fp16_conv2d &&
  // !has_frame_reindexing.
  kAuto,
  // "1": forced ON for any subgraph with a CONV_2D.
  kOn,
  // "0": forced OFF.
  kOff,
};

struct DiffusionNchwTwinsChoice {
  DiffusionNchwTwinsSetting setting = DiffusionNchwTwinsSetting::kAuto;
  // False for a value other than unset, empty, "0", or "1": caller warns and
  // uses the default (kAuto).
  bool recognized = true;
};

inline DiffusionNchwTwinsChoice ParseDiffusionNchwTwins(const char* value) {
  DiffusionNchwTwinsChoice choice;
  if (value == nullptr || value[0] == '\0') {
    return choice;
  }
  if (std::strcmp(value, "1") == 0) {
    choice.setting = DiffusionNchwTwinsSetting::kOn;
  } else if (std::strcmp(value, "0") == 0) {
    choice.setting = DiffusionNchwTwinsSetting::kOff;
  } else {
    choice.recognized = false;
  }
  return choice;
}

// Whether a SLICE op re-indexes frames along axis 0 of a rank-4 float tensor
// whose batch dimension (dim 0) on its input or output is above 1.
inline bool IsFrameReindexingSlice(bool is_float,
                                   const std::vector<int64_t>& input_dims,
                                   const std::vector<int64_t>& output_dims,
                                   int64_t begin_axis0 = 0) {
  if (!is_float || input_dims.size() != 4 || output_dims.size() != 4) {
    return false;
  }
  if (input_dims[0] <= 1 && output_dims[0] <= 1) {
    return false;
  }
  return output_dims[0] != input_dims[0] || begin_axis0 != 0;
}

// Whether a CONCATENATION op concatenates along axis 0 of a rank-4 float tensor
// whose batch dimension (dim 0) on any input or its output is above 1.
inline bool IsFrameReindexingConcat(bool is_float, int32_t axis,
                                    const std::vector<int64_t>& output_dims,
                                    bool any_input_batch_gt_one = false) {
  if (!is_float || output_dims.size() != 4) {
    return false;
  }
  const int32_t normalized_axis = axis < 0 ? axis + 4 : axis;
  return normalized_axis == 0 && (output_dims[0] > 1 || any_input_batch_gt_one);
}

struct DiffusionNchwTwinsFacts {
  bool has_conv2d = false;
  bool has_fp16_conv2d = false;
  bool has_frame_reindexing = false;
};

// Whether NCHW twins engage for a subgraph: diffusion policy with FP32
// activations; "1" forces on for any CONV_2D subgraph, "0" forces off, and
// unset/empty engages when has_fp16_conv2d && !has_frame_reindexing.
inline bool UseDiffusionNchwTwins(const char* policy,
                                  DiffusionActivations activations,
                                  const char* env_value,
                                  const DiffusionNchwTwinsFacts& facts) {
  if (!IsDiffusionPartitionPolicy(policy) ||
      activations != DiffusionActivations::kFloat32) {
    return false;
  }
  switch (ParseDiffusionNchwTwins(env_value).setting) {
    case DiffusionNchwTwinsSetting::kOff:
      return false;
    case DiffusionNchwTwinsSetting::kOn:
      return facts.has_conv2d;
    case DiffusionNchwTwinsSetting::kAuto:
      return facts.has_fp16_conv2d && !facts.has_frame_reindexing;
  }
  return false;
}

// What a TRANSPOSE is to the twins of rank-4 tensors.
enum class TwinTranspose {
  // Any other permutation, or another rank.
  kOther,
  // {0, 3, 1, 2}, NHWC to NCHW: the result is the twin of the operand.
  kToNchw,
  // {0, 2, 3, 1}, NCHW to NHWC: the operand is the twin of the result.
  kToNhwc,
};

inline TwinTranspose ClassifyTwinTranspose(
    const std::vector<int32_t>& permutation) {
  if (permutation == std::vector<int32_t>{0, 3, 1, 2}) {
    return TwinTranspose::kToNchw;
  }
  if (permutation == std::vector<int32_t>{0, 2, 3, 1}) {
    return TwinTranspose::kToNhwc;
  }
  return TwinTranspose::kOther;
}

// The axis of an NCHW twin that holds axis `axis` (0..3) of its NHWC tensor:
// N stays 0, H and W move to 2 and 3, C moves to 1. -1 for any other axis.
inline int NhwcAxisInNchw(int axis) {
  switch (axis) {
    case 0:
      return 0;
    case 1:
      return 2;
    case 2:
      return 3;
    case 3:
      return 1;
    default:
      return -1;
  }
}

// The NHWC shape, begin or size [n, h, w, c] of a rank-4 tensor as the one of
// its NCHW twin, [n, c, h, w]. Empty for another rank.
inline std::vector<int64_t> NhwcToNchw(const std::vector<int64_t>& nhwc) {
  if (nhwc.size() != 4) {
    return {};
  }
  return {nhwc[0], nhwc[3], nhwc[1], nhwc[2]};
}

// What TwinElementwiseOnTwins needs to know of one operand of an ADD, SUB or
// MUL.
struct TwinElementwiseOperand {
  // Computed at run time and held as an NCHW twin.
  bool twinned = false;
  // A constant of the model of one element: of rank at most 4, it broadcasts
  // the same way in either layout without raising the result's rank.
  bool one_element_constant = false;
  // The shape the model states (NHWC).
  std::vector<int64_t> dims;
};

// Whether an ADD, SUB or MUL computes on the twins of its operands, its
// result held as a twin: two twinned operands of one shape (no broadcast,
// which would read the axes of the wrong layout), or a twinned operand and a
// constant of one element of rank at most 4 (so the result stays rank 4).
inline bool TwinElementwiseOnTwins(const TwinElementwiseOperand& lhs,
                                   const TwinElementwiseOperand& rhs) {
  if (lhs.twinned && rhs.twinned) {
    return lhs.dims.size() == 4 && lhs.dims == rhs.dims;
  }
  if (lhs.twinned) {
    return lhs.dims.size() == 4 && rhs.one_element_constant &&
           rhs.dims.size() <= 4;
  }
  if (rhs.twinned) {
    return rhs.dims.size() == 4 && lhs.one_element_constant &&
           lhs.dims.size() <= 4;
  }
  return false;
}

}  // namespace litert::nvidia

#endif  // ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_DIFFUSION_LOWERING_H_
