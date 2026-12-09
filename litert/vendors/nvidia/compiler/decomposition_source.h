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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_DECOMPOSITION_SOURCE_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_DECOMPOSITION_SOURCE_H_

#include <optional>

#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_op_code.h"
#include "litert/compiler/cc/litert_model.h"

namespace litert::nvidia {

// A composite's decomposition is a subgraph of the model that holds the
// composite, and an op gives only the index of that subgraph. The partition
// function that receives the model (compiler_plugin_partition_v2) publishes
// it here for the time of the call, so that the predicates that decide
// whether the plugin takes an op, which receive the op alone, can read the
// decomposition. The model is that of the calling thread's partition call
// only, and it is read, never changed.
//
// At compile time no model is published: LiteRT hands the plugin the selected
// ops without the decompositions of their composites. What a lowering needs
// to know of a decomposition must follow from the plugin having taken the op.
class ScopedDecompositionSource {
 public:
  explicit ScopedDecompositionSource(LiteRtModel model) : previous_(Current()) {
    Current() = model;
  }
  ~ScopedDecompositionSource() { Current() = previous_; }
  ScopedDecompositionSource(const ScopedDecompositionSource&) = delete;
  ScopedDecompositionSource& operator=(const ScopedDecompositionSource&) =
      delete;

  // The model of the partition call in progress on this thread, or null.
  static LiteRtModel Model() { return Current(); }

 private:
  static LiteRtModel& Current() {
    static thread_local LiteRtModel model = nullptr;
    return model;
  }

  LiteRtModel previous_;
};

// The decomposition subgraph of the composite `op`: nothing if `op` is not a
// composite, has no decomposition, no model is published, or the LiteRT
// runtime that loaded the plugin cannot follow an op's subgraph references.
inline std::optional<litert::compiler::Subgraph> CompositeDecomposition(
    const litert::compiler::Op& op) {
  const LiteRtCompilerContext* ctx = op.ctx();
  const LiteRtModel model = ScopedDecompositionSource::Model();
  if (model == nullptr || op.Get() == nullptr ||
      op.Code() != kLiteRtOpCodeShloComposite ||
      !LITERT_ABI_HAS_API(ctx, /*req_major=*/1, get_num_op_subgraph_refs) ||
      !LITERT_ABI_HAS_API(ctx, /*req_major=*/1, get_op_subgraph_ref) ||
      !LITERT_ABI_HAS_API(ctx, /*req_major=*/1, get_model_subgraph)) {
    return std::nullopt;
  }
  LiteRtParamIndex refs = 0;
  if (ctx->get_num_op_subgraph_refs(op.Get(), &refs) != kLiteRtStatusOk ||
      refs != 1) {
    return std::nullopt;
  }
  LiteRtParamIndex index = 0;
  if (ctx->get_op_subgraph_ref(op.Get(), 0, &index) != kLiteRtStatusOk) {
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

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_DECOMPOSITION_SOURCE_H_
