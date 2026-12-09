// Copyright 2026 Intel Corporation.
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

#ifndef ODML_LITERT_LITERT_VENDORS_INTEL_OPENVINO_COMPILER_NPUDSL_COMPILER_H_
#define ODML_LITERT_LITERT_VENDORS_INTEL_OPENVINO_COMPILER_NPUDSL_COMPILER_H_

// NPU DSL routing inside the Intel OpenVINO LiteRT compiler plugin.
//
// When NPUDSL_MODELS names one or more NPU DSL package directories (PATH-style
// list: ';' on Windows, ':' on POSIX), LLM prefill/decode subgraphs are
// partitioned as a single DISPATCH_OP per signature and compiled into one
// shared NPUDSL v1 bundle ("NPUDSL\0\0") consumed by dispatch/npudsl_dispatch.
// When NPUDSL_MODELS is unset or empty, or a subgraph is not an LLM
// prefill/decode graph, every hook returns false and the OpenVINO compiler
// path runs unchanged. Nothing here depends on OpenVINO.

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "litert/c/litert_common.h"
#include "litert/cc/litert_expected.h"
#include "litert/compiler/cc/litert_model.h"

namespace litert::openvino::npudsl {

struct LlmSubgraphInfo {
  bool is_decode = false;
  int token_ids_index = -1;
  int positions_index = -1;
  int logits_index = -1;
  int64_t num_tokens = 0;  // 1 for decode, >1 for prefill, -1 if dynamic
  int64_t vocab_size = 0;  // last dim of logits, 0 if unknown
};

// Configured package directories from NPUDSL_MODELS (empty when unset).
std::vector<std::string> ConfiguredModelPaths();

// Recognizes a generic LLM prefill or decode subgraph (token_ids + positions
// inputs, and logits output for decode). Returns std::nullopt otherwise.
std::optional<LlmSubgraphInfo> MatchLlmSubgraph(
    const litert::compiler::Subgraph& subgraph);

// Encodes the DISPATCH_OP function_name ("decode" / "prefill", with an
// optional ";tok,pos,out" suffix when tensor indices differ from 0, 1, 0).
std::string FormatCallInfo(const LlmSubgraphInfo& info);

// Builds an NPUDSL v1 bundle ("NPUDSL\0\0") from one or more package
// directories (each entry may be a package dir holding model.json, or a parent
// dir of package dirs).
litert::Expected<std::string> BuildBundleFromPackages(
    const std::vector<std::string>& paths);

// Partition hook: when NPUDSL_MODELS is set and `subgraph` matches an LLM
// prefill/decode graph, selects all ops in `subgraph` into one partition and
// returns true. Returns false to fall through to OpenVINO.
bool TryPartition(const litert::compiler::Subgraph& subgraph,
                  LiteRtOpList selected_ops, LiteRtStatus* status);

// Compile hook: when NPUDSL_MODELS is set and every partition in `model`
// matches an LLM prefill/decode graph, packs the configured NPU DSL packages
// into a single shared bundle (`byte_code` of size 1) and populates
// `graph_names` with each partition's call_info. Returns false to fall through
// to OpenVINO.
bool TryCompile(const litert::compiler::Model& model,
                std::vector<std::string>* byte_code,
                std::vector<std::string>* graph_names, LiteRtStatus* status);

}  // namespace litert::openvino::npudsl

#endif  // ODML_LITERT_LITERT_VENDORS_INTEL_OPENVINO_COMPILER_NPUDSL_COMPILER_H_
