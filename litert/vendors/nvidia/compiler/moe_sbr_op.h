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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_MOE_SBR_OP_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_MOE_SBR_OP_H_

#include <cstdlib>
#include <cstring>

namespace litert::nvidia {

// The forms of the "moe" custom op beyond blockwise INT4 experts: experts of
// centered INT2 or of INT8 weights, and a Kronecker rotation of the hidden
// activations given by one or two more inputs. This header holds what the
// plugin decides about such an op without TensorRT, so that it has tests
// that run without a GPU.
inline constexpr char kMoeCustomCode[] = "moe";

// Each switch is on unless its variable is "0". Off, the plugin declines the
// ops of that form and they run on the CPU.
struct MoeSbrSwitches {
  // LITERT_NVIDIA_TENSORRT_MOE_CINT2: experts of INT2 weights.
  bool cint2 = true;
  // LITERT_NVIDIA_TENSORRT_MOE_HIDDEN_ROTATION: the hidden rotation inputs.
  bool hidden_rotation = true;
  // LITERT_NVIDIA_TENSORRT_MOE_INT8: experts of INT8 weights.
  bool int8 = true;
};

// The switches as the environment sets them, read once per process.
inline const MoeSbrSwitches& MoeSbrEnvSwitches() {
  static const MoeSbrSwitches switches = [] {
    const auto on = [](const char* name) {
      const char* value = std::getenv(name);
      return value == nullptr || std::strcmp(value, "0") != 0;
    };
    MoeSbrSwitches result;
    result.cint2 = on("LITERT_NVIDIA_TENSORRT_MOE_CINT2");
    result.hidden_rotation = on("LITERT_NVIDIA_TENSORRT_MOE_HIDDEN_ROTATION");
    result.int8 = on("LITERT_NVIDIA_TENSORRT_MOE_INT8");
    return result;
  }();
  return switches;
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_MOE_SBR_OP_H_
