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

#include <cstdlib>
#include <cstring>
#include <string>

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

}  // namespace litert::nvidia

#endif  // ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_DIFFUSION_LOWERING_H_
