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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_ROTATED_LINEAR_OP_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_ROTATED_LINEAR_OP_H_

#include <cstdlib>
#include <cstring>

namespace litert::nvidia {

// The odml.rotated_linear composite: a linear layer y = x_rot W^T + b whose
// input may first be rotated by a Kronecker product of two small orthogonal
// matrices and quantized (act_quant), and whose weight may be quantized. This
// header holds what the plugin decides about such an op without TensorRT, so
// that it has tests that run without a GPU.
inline constexpr char kRotatedLinearCompositeName[] = "odml.rotated_linear";

// How a composite with act_quant "dynamic_int8" quantizes its activations
// (LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_DYNAMIC_INT8).
enum class RotatedLinearDynamicInt8 {
  // "spec" (the default): the rotation in float, then each row of the
  // rotated input quantized to asymmetric INT8 before the product with the
  // weight, as the composite's definition says.
  kSpec,
  // "reference": as kSpec, and also the rows that enter each rotation
  // product, as the three hybrid FULLY_CONNECTED ops of the composite's
  // decomposition compute on the CPU.
  kReference,
  // "float" or "0": no activation quantization, a numerical deviation from
  // the composite's definition.
  kFloat,
};

// The value of LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_DYNAMIC_INT8: "spec" or
// "1", "reference", "float" or "0". Null and empty are the default, and so
// is any other value, which sets `*unknown` (if given).
inline RotatedLinearDynamicInt8 ParseRotatedLinearDynamicInt8(
    const char* value, bool* unknown = nullptr) {
  if (unknown != nullptr) {
    *unknown = false;
  }
  if (value == nullptr || value[0] == '\0' || std::strcmp(value, "spec") == 0 ||
      std::strcmp(value, "1") == 0) {
    return RotatedLinearDynamicInt8::kSpec;
  }
  if (std::strcmp(value, "reference") == 0) {
    return RotatedLinearDynamicInt8::kReference;
  }
  if (std::strcmp(value, "float") == 0 || std::strcmp(value, "0") == 0) {
    return RotatedLinearDynamicInt8::kFloat;
  }
  if (unknown != nullptr) {
    *unknown = true;
  }
  return RotatedLinearDynamicInt8::kSpec;
}

inline const char* RotatedLinearDynamicInt8Name(RotatedLinearDynamicInt8 form) {
  switch (form) {
    case RotatedLinearDynamicInt8::kSpec:
      return "spec";
    case RotatedLinearDynamicInt8::kReference:
      return "reference";
    case RotatedLinearDynamicInt8::kFloat:
      return "float";
  }
  return "spec";
}

struct RotatedLinearSwitches {
  // LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR, on unless "0": off, the plugin
  // declines the composite, LiteRT inlines its decomposition, and the ops of
  // the decomposition are taken as any other op of the graph.
  bool enabled = true;
  RotatedLinearDynamicInt8 dynamic_int8 = RotatedLinearDynamicInt8::kSpec;
  // The environment gave a value for the form that is none of the known
  // ones (the default form applies); the builder warns about it once.
  bool dynamic_int8_unknown = false;
};

// The switches as the environment sets them, read once per process.
inline const RotatedLinearSwitches& RotatedLinearEnvSwitches() {
  static const RotatedLinearSwitches switches = [] {
    RotatedLinearSwitches result;
    const char* enabled = std::getenv("LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR");
    result.enabled = enabled == nullptr || std::strcmp(enabled, "0") != 0;
    result.dynamic_int8 = ParseRotatedLinearDynamicInt8(
        std::getenv("LITERT_NVIDIA_TENSORRT_ROTATED_LINEAR_DYNAMIC_INT8"),
        &result.dynamic_int8_unknown);
    return result;
  }();
  return switches;
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_ROTATED_LINEAR_OP_H_
