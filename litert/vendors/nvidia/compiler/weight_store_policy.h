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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_WEIGHT_STORE_POLICY_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_WEIGHT_STORE_POLICY_H_

#include <string>

namespace litert::nvidia {

// What a compilation's weight store (weight_store_builder.h) needs of the
// process, before CUDA and the model file are looked at. The compiler plugin
// creates the store from these (compiler_plugin.cc, CreateWeightStore) and
// checks them when it partitions a graph with "moe" ops, which read their
// experts through the store and have no other lowering. Both read the answer
// here, so they cannot differ.
//
// The policy is here, without LiteRT, TensorRT or CUDA, so that it has a test
// that runs without a device.
struct WeightStoreRequirements {
  // LITERT_NVIDIA_TENSORRT_AOT_CACHE_DIR names a directory.
  bool aot_cache_dir = false;
  // The model file is known: LITERT_NVIDIA_TENSORRT_AOT_MODEL_PATH, else
  // G4MODEL, and not under the diffusion partition policy.
  bool model_path = false;
  // LITERT_NVIDIA_TENSORRT_WEIGHT_STORE is not 0.
  bool store_enabled = false;
  // The TensorRT-RTX SDK has weight placeholders and a weights manager.
  bool weight_holders = false;
  // Plans may be built without their weights (TensorRtSharedWeightsEnabled).
  bool shared_weights = false;
};

// What a compilation with `met` lacks for a weight store, in words that name
// the variable, or null when it lacks nothing. The directory comes first:
// without it shared weights are off by default too, and the directory is what
// to set.
inline const char* MissingWeightStoreRequirement(
    const WeightStoreRequirements& met) {
  if (!met.aot_cache_dir) {
    return "LITERT_NVIDIA_TENSORRT_AOT_CACHE_DIR is not set";
  }
  if (!met.model_path) {
    return "no model file is named: LITERT_NVIDIA_TENSORRT_AOT_MODEL_PATH (or "
           "G4MODEL) is not set, or the diffusion partition policy is on";
  }
  if (!met.store_enabled) {
    return "LITERT_NVIDIA_TENSORRT_WEIGHT_STORE=0 turns the weight store off";
  }
  if (!met.weight_holders) {
    return "the plugin was built with a TensorRT-RTX SDK without the weights "
           "manager";
  }
  if (!met.shared_weights) {
    return "LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS=0 turns off the plans that "
           "read a weight store";
  }
  return nullptr;
}

// The error of a partition call that selects `moe_ops` "moe" ops of
// `signature` in a compilation without a weight store for the reason
// `missing` (MissingWeightStoreRequirement).
inline std::string MoeWithoutWeightStoreError(const std::string& signature,
                                              int moe_ops,
                                              const char* missing) {
  return "NVIDIA TensorRT-RTX cannot compile the " + std::to_string(moe_ops) +
         " \"moe\" ops of signature `" +
         (signature.empty() ? std::string("(unnamed)") : signature) +
         "`: they read their experts through the weight store of the "
         "compilation, and there is none: " +
         missing +
         ". Set LITERT_NVIDIA_TENSORRT_AOT_CACHE_DIR together with "
         "LITERT_NVIDIA_TENSORRT_AOT_MODEL_PATH and leave the weight store "
         "on, or unset LITERT_NVIDIA_TENSORRT_AOT_MODEL_PATH to leave these "
         "ops to the CPU.";
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_WEIGHT_STORE_POLICY_H_
