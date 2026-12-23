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

#ifndef LITERT_VENDORS_AMD_COMPILER_AMD_LOWERING_H_
#define LITERT_VENDORS_AMD_COMPILER_AMD_LOWERING_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_common.h"
#include "litert/vendors/amd/migraphx_api.h"

namespace amd {

// True if `op` can be lowered by LowerSubgraph (see the Plan* functions in
// amd_lowering.cc).
bool IsOpSupported(const LiteRtCompilerContext* ctx, LiteRtOp op);

// Takes the large constants of a program: they become parameters "w<index>"
// instead of literals so that programs holding the same bytes share them.
class WeightSink {
 public:
  virtual ~WeightSink() = default;
  // `data` must stay valid until the module is built.
  virtual bool Add(const void* data, size_t size, uint32_t* index) = 0;
  // Takes ownership of bytes computed during lowering, for a later Add.
  virtual const std::string& Keep(std::string bytes) = 0;
};

struct LoweredProgram {
  mgx::Owned program;  // uncompiled MIGraphX program
  uint32_t num_inputs = 0;
  uint32_t num_outputs = 0;
  std::vector<uint32_t>
      weights;  // WeightSink indices read as parameters, in creation order
};

// Builds a MIGraphX program from a partition. Subgraph input i becomes
// parameter "in<i>"; the subgraph outputs become the program's return values in
// order. Without a `weights` sink every constant is a literal.
bool LowerSubgraph(const LiteRtCompilerContext* ctx, const mgx::Api& api,
                   LiteRtSubgraph subgraph, LoweredProgram* out,
                   WeightSink* weights = nullptr);

// Tells the lowering whether the program will be compiled for MIGraphX's gpu
// target (the custom GPU operators are only emitted then). Applies to the
// calling thread.
void SetLoweringTargetGpu(bool gpu);

}  // namespace amd

#endif  // LITERT_VENDORS_AMD_COMPILER_AMD_LOWERING_H_
