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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_REGION_SOURCE_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_REGION_SOURCE_H_

#include <optional>

#include "litert/c/internal/litert_abi_header.h"
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_common.h"
#include "litert/compiler/cc/litert_model.h"

namespace litert::nvidia {

// A region op (a scatter with its update computation) refers to a subgraph of
// the model that holds it, and an op gives only the index of that subgraph.
// The functions that receive the model publish it here for the time of the
// call, so that the predicates and the lowerings, which receive the op alone,
// can read the subgraph: the partition function that receives the model
// (compiler_plugin_partition_v2), and the compile function that receives the
// partitions with the subgraphs their ops refer to
// (compiler_plugin_compile_v2). The model is that of the calling thread's
// call only, and it is read, never changed.
//
// Apart from the model the decompositions of composites are read from
// (decomposition_source.h), which is published when partitioning only: what
// is read of a region must be the same when the op is taken and when it is
// lowered.
class ScopedRegionSource {
 public:
  explicit ScopedRegionSource(LiteRtModel model) : previous_(Current()) {
    Current() = model;
  }
  ~ScopedRegionSource() { Current() = previous_; }
  ScopedRegionSource(const ScopedRegionSource&) = delete;
  ScopedRegionSource& operator=(const ScopedRegionSource&) = delete;

  // The model of the call in progress on this thread, or null.
  static LiteRtModel Model() { return Current(); }

 private:
  static LiteRtModel& Current() {
    static thread_local LiteRtModel model = nullptr;
    return model;
  }

  LiteRtModel previous_;
};

// The subgraph that `op` refers to in its slot `slot` (a scatter's update
// computation is its slot 0): nothing if `op` has no such slot, no model is
// published, or the LiteRT runtime that loaded the plugin cannot follow an
// op's subgraph references.
inline std::optional<litert::compiler::Subgraph> RegionBody(
    const litert::compiler::Op& op, LiteRtParamIndex slot = 0) {
  const LiteRtCompilerContext* ctx = op.ctx();
  const LiteRtModel model = ScopedRegionSource::Model();
  if (model == nullptr || op.Get() == nullptr || ctx == nullptr ||
      !LITERT_ABI_HAS_API(ctx, /*req_major=*/1, get_num_op_subgraph_refs) ||
      !LITERT_ABI_HAS_API(ctx, /*req_major=*/1, get_op_subgraph_ref) ||
      !LITERT_ABI_HAS_API(ctx, /*req_major=*/1, get_model_subgraph)) {
    return std::nullopt;
  }
  LiteRtParamIndex refs = 0;
  if (ctx->get_num_op_subgraph_refs(op.Get(), &refs) != kLiteRtStatusOk ||
      slot >= refs) {
    return std::nullopt;
  }
  LiteRtParamIndex index = 0;
  if (ctx->get_op_subgraph_ref(op.Get(), slot, &index) != kLiteRtStatusOk) {
    return std::nullopt;
  }
  LiteRtSubgraph subgraph = nullptr;
  if (ctx->get_model_subgraph(model, index, &subgraph) != kLiteRtStatusOk ||
      subgraph == nullptr) {
    return std::nullopt;
  }
  return litert::compiler::Subgraph(ctx, subgraph);
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_REGION_SOURCE_H_
