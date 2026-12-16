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

#include <cstdint>
#include <cstdlib>
#include <cstring>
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

}  // namespace litert::nvidia

#endif  // ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_DIFFUSION_LOWERING_H_
