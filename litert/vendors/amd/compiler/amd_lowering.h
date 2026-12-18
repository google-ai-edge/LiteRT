#ifndef LITERT_VENDORS_AMD_COMPILER_AMD_LOWERING_H_
#define LITERT_VENDORS_AMD_COMPILER_AMD_LOWERING_H_

#include <cstddef>
#include <cstdint>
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
  virtual bool Add(const void* data, size_t size, uint32_t* index) = 0;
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

}  // namespace amd

#endif  // LITERT_VENDORS_AMD_COMPILER_AMD_LOWERING_H_
