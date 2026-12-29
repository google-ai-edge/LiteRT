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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_MAMBA2_TESTDATA_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_MAMBA2_TESTDATA_H_

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/strings/escaping.h"  // from @com_google_absl
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/core/model/model_load.h"

namespace litert::nvidia::mamba2_testdata {

inline constexpr const char* kCases[] = {
    "decode_t1", "prefill_t16", "prefill_t24_limited", "chain2_decode_t1"};

// The most fragments that a file may have. The entries of a file with fewer
// are null.
inline constexpr int kMaxFragments = 16;

// The fragments are an array and not a std::initializer_list: MSVC does not
// keep the array behind a list that is a member of a constant.
struct EncodedFile {
  const char* name;
  const char* sha256;
  const char* fragments[kMaxFragments];
};

// Ordered like SHA256SUMS. Embed rather than depend on the working directory
// or runfiles of a standalone device test.
inline constexpr EncodedFile kFiles[] = {
#include "litert/vendors/nvidia/compiler/mamba2_testdata/manifest.inc"
#include "litert/vendors/nvidia/compiler/mamba2_testdata/chain2_decode_t1.inc"
#include "litert/vendors/nvidia/compiler/mamba2_testdata/decode_t1.inc"
#include "litert/vendors/nvidia/compiler/mamba2_testdata/prefill_t16.inc"
#include "litert/vendors/nvidia/compiler/mamba2_testdata/prefill_t24_limited.inc"
};

inline std::string GoldenBytes(std::string_view filename) {
  for (const auto& file : kFiles) {
    if (file.name != filename) continue;
    std::string bytes;
    for (const char* fragment : file.fragments) {
      if (fragment == nullptr) break;
      std::string part;
      if (!absl::Base64Unescape(fragment, &part)) return {};
      bytes.append(part);
    }
    return bytes;
  }
  return {};
}

// Use the copying constructor: the model can reference constants in the
// flatbuffer after the caller's string has gone out of scope.
inline std::unique_ptr<LiteRtModelT> LoadModel(std::string_view bytes) {
  if (bytes.empty()) return nullptr;
  auto model = litert::internal::LoadModelFromBuffer(OwningBufferRef<uint8_t>(
      reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size()));
  if (!model || (*model)->NumSubgraphs() == 0) return nullptr;
  return std::move(*model);
}

struct GoldenRun {
  std::string name;
  // In graph I/O order (not lexicographic signature order). The BOOL mask
  // is stored as zeros and ones in float32 like the other vector files.
  std::vector<std::vector<float>> inputs;
  std::vector<std::vector<float>> outputs;
};

struct GoldenCase {
  std::string name;
  int rows;
  int mixers;
  std::vector<GoldenRun> runs;
  std::unique_ptr<LiteRtModelT> model;

  compiler::Subgraph Graph() const {
    return compiler::Subgraph(LrtGetCompilerContext(), model->MainSubgraph());
  }
};

// The exporter lists each run as its graph inputs followed by its outputs.
// Check sizes against the loaded tensors before handing buffers to the tests.
inline std::unique_ptr<GoldenCase> LoadGolden(const std::string& name) {
  auto golden = std::make_unique<GoldenCase>();
  golden->name = name;
  golden->model = LoadModel(GoldenBytes(name + ".tflite"));
  if (!golden->model) return nullptr;
  const auto graph = golden->Graph();
  const auto inputs = graph.Inputs();
  const auto outputs = graph.Outputs();
  if (inputs.empty() || outputs.size() < 3) return nullptr;
  const auto hidden = inputs.front().RankedTensorType();
  if (!hidden || hidden->Layout().Dimensions().size() != 3) return nullptr;
  golden->rows = hidden->Layout().Dimensions()[1];
  golden->mixers = static_cast<int>((outputs.size() - 1) / 2);

  std::istringstream manifest(GoldenBytes("MANIFEST.txt"));
  std::string line;
  while (std::getline(manifest, line)) {
    std::istringstream record(line);
    std::string id, role, shape, file;
    if (!(record >> id) || id != name) continue;
    if (!(record >> role >> shape >> file)) return nullptr;
    const std::string run_name = role.substr(0, role.find('/'));
    if (golden->runs.empty() || golden->runs.back().name != run_name) {
      golden->runs.push_back({run_name, {}, {}});
    }
    auto& run = golden->runs.back();
    const bool input = run.inputs.size() < inputs.size();
    const auto& tensors = input ? inputs : outputs;
    auto& vectors = input ? run.inputs : run.outputs;
    if (vectors.size() >= tensors.size()) return nullptr;
    const auto type = tensors[vectors.size()].RankedTensorType();
    if (!type) return nullptr;
    const auto count = type->Layout().NumElements();
    const std::string bytes = GoldenBytes(file);
    if (!count || bytes.empty() || bytes.size() != *count * sizeof(float)) {
      return nullptr;
    }
    vectors.emplace_back(*count);
    std::memcpy(vectors.back().data(), bytes.data(), bytes.size());
  }
  if (golden->runs.empty()) return nullptr;
  for (const auto& run : golden->runs) {
    if (run.inputs.size() != inputs.size() ||
        run.outputs.size() != outputs.size()) {
      return nullptr;
    }
  }
  return golden;
}

}  // namespace litert::nvidia::mamba2_testdata

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_MAMBA2_TESTDATA_H_
