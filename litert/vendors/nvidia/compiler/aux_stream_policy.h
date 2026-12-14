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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_AUX_STREAM_POLICY_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_AUX_STREAM_POLICY_H_

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace litert::nvidia {

// The most auxiliary streams TensorRT may run an engine's parallel branches on
// (IBuilderConfig::setMaxAuxStreams), chosen per engine. It is a maximum: an
// engine uses fewer where it has less to run in parallel or TensorRT finds no
// gain, and the dispatch provides as many streams as the engine reports.
//
// The choice, in this order:
//   1. LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS_{PREFILL,DECODE,VERIFY,DRAFTER},
//      for the engines of that kind.
//   2. LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS, for every engine.
//   3. The table of defaults (DefaultMaxAuxStreams), or the 2 every engine had
//      before the table with LITERT_NVIDIA_TENSORRT_ADAPTIVE_AUX_STREAMS=0.
// A variable holds an integer in [0, 8] (0 is single-stream inference), or
// "auto" or "-1" to leave the number to TensorRT's own heuristic. An unset or
// empty variable is skipped; any other value is skipped and reported.
//
// The choice changes the engine, so all of the variables are part of the AOT
// cache key (compiler_plugin.cc), and so is the table from its second version
// on (AuxStreamPolicyCacheKeyToken).
//
// The policy is here, without LiteRT, TensorRT or CUDA, so that it has a test
// that runs without a device.

// Bumped with every change of DefaultMaxAuxStreams. Version 1 is 2 for every
// engine: the engines built before the table.
inline constexpr int32_t kAuxStreamPolicyVersion = 1;

// What every engine was built with before the table.
inline constexpr int32_t kLegacyMaxAuxStreams = 2;
inline constexpr int32_t kLargestMaxAuxStreams = 8;

inline constexpr char kAuxStreamsVariable[] =
    "LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS";
inline constexpr char kAuxStreamsPrefillVariable[] =
    "LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS_PREFILL";
inline constexpr char kAuxStreamsDecodeVariable[] =
    "LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS_DECODE";
inline constexpr char kAuxStreamsVerifyVariable[] =
    "LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS_VERIFY";
inline constexpr char kAuxStreamsDrafterVariable[] =
    "LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS_DRAFTER";
inline constexpr char kAdaptiveAuxStreamsVariable[] =
    "LITERT_NVIDIA_TENSORRT_ADAPTIVE_AUX_STREAMS";

// Where a choice came from when no variable made it.
inline constexpr char kAuxStreamsFromPolicy[] = "policy";
inline constexpr char kAuxStreamsFromLegacy[] = "legacy";

// The signature an engine runs, as far as the policy tells engines apart.
enum class AuxStreamEngineKind {
  // None of the others: a partition whose inputs carry no signature name.
  kOther,
  kPrefill,
  kDecode,
  // The verify step of speculative decoding (MTP).
  kVerify,
  // An MTP drafter's step: an engine that reads another engine's KV caches.
  kDrafter,
};

inline const char* AuxStreamEngineKindName(AuxStreamEngineKind kind) {
  switch (kind) {
    case AuxStreamEngineKind::kPrefill:
      return "prefill";
    case AuxStreamEngineKind::kDecode:
      return "decode";
    case AuxStreamEngineKind::kVerify:
      return "verify";
    case AuxStreamEngineKind::kDrafter:
      return "drafter";
    case AuxStreamEngineKind::kOther:
      break;
  }
  return "other";
}

// The variable of the engines of `kind`, or nullptr: kOther has none.
inline const char* AuxStreamKindVariable(AuxStreamEngineKind kind) {
  switch (kind) {
    case AuxStreamEngineKind::kPrefill:
      return kAuxStreamsPrefillVariable;
    case AuxStreamEngineKind::kDecode:
      return kAuxStreamsDecodeVariable;
    case AuxStreamEngineKind::kVerify:
      return kAuxStreamsVerifyVariable;
    case AuxStreamEngineKind::kDrafter:
      return kAuxStreamsDrafterVariable;
    case AuxStreamEngineKind::kOther:
      break;
  }
  return nullptr;
}

// What the policy may decide by. Only `kind` comes from names; the builder
// derives the rest from the shapes of the engine's inputs and the device, and
// a value it could not derive is 0.
struct AuxStreamEngine {
  AuxStreamEngineKind kind = AuxStreamEngineKind::kOther;
  // The token rows of one invocation: 1 for a decode or drafter step, the
  // window of a verify step, the chunk of a prefill.
  int64_t rows = 0;
  // The context length the engine's KV caches hold.
  int64_t context = 0;
  // The device's compute capability, major * 10 + minor (89, 120).
  int compute_capability = 0;
};

// The kind of the engine whose inputs have `input_names`. An engine that reads
// shared caches is a drafter whatever its names say. Otherwise the signature's
// name is in front of its tensors' names (verify_embeddings, decode_input_pos,
// prefill_1024_embeddings): an engine with a verify_ input is a verify step,
// as for the builder's batched engines, and else the first input named
// decode_ or prefill_ decides.
inline AuxStreamEngineKind AuxStreamEngineKindOf(
    const std::vector<std::string>& input_names, bool reads_shared_caches) {
  if (reads_shared_caches) {
    return AuxStreamEngineKind::kDrafter;
  }
  const auto starts_with = [](const std::string& name, const char* prefix) {
    return name.rfind(prefix, 0) == 0;
  };
  for (const std::string& name : input_names) {
    if (starts_with(name, "verify_")) return AuxStreamEngineKind::kVerify;
  }
  for (const std::string& name : input_names) {
    if (starts_with(name, "decode_")) return AuxStreamEngineKind::kDecode;
    if (starts_with(name, "prefill_")) return AuxStreamEngineKind::kPrefill;
  }
  return AuxStreamEngineKind::kOther;
}

// A variable's value, read.
struct AuxStreamSetting {
  // Whether the value is one a variable may hold.
  bool valid = false;
  // With `valid`: the maximum, or nullopt to leave the number to TensorRT.
  std::optional<int32_t> max_aux_streams;
};

inline AuxStreamSetting ParseAuxStreamSetting(const char* value) {
  AuxStreamSetting setting;
  if (value == nullptr || value[0] == '\0') {
    return setting;
  }
  if (std::strcmp(value, "auto") == 0 || std::strcmp(value, "-1") == 0) {
    setting.valid = true;
    return setting;
  }
  char* end = nullptr;
  const long long parsed = std::strtoll(value, &end, 10);  // NOLINT
  if (end == value || *end != '\0' || parsed < 0 ||
      parsed > kLargestMaxAuxStreams) {
    return setting;
  }
  setting.valid = true;
  setting.max_aux_streams = static_cast<int32_t>(parsed);
  return setting;
}

// The table: the maximum of an engine no variable speaks for, or nullopt to
// leave the number to TensorRT. A change here changes engines, so it must
// bump kAuxStreamPolicyVersion.
inline std::optional<int32_t> DefaultMaxAuxStreams(
    const AuxStreamEngine& engine) {
  static_cast<void>(engine);
  return kLegacyMaxAuxStreams;
}

// The line the table adds to the AOT cache key's configuration: none for
// version 1, whose engines are those built before the table, so that they
// keep their keys.
inline std::string AuxStreamPolicyCacheKeyToken(
    int32_t version = kAuxStreamPolicyVersion) {
  if (version == 1) {
    return std::string();
  }
  return "aux_stream_policy=" + std::to_string(version) + "\n";
}

// An engine's maximum and where it came from.
struct AuxStreamChoice {
  // nullopt leaves the number to TensorRT.
  std::optional<int32_t> max_aux_streams;
  // The variable that made the choice, or kAuxStreamsFromPolicy or
  // kAuxStreamsFromLegacy.
  std::string source;
  // The variables (name, value) that were set to something a variable may not
  // hold and were skipped, in the order of the precedence.
  std::vector<std::pair<std::string, std::string>> ignored;
};

// The choice for `engine` under the variables `getenv` returns (nullptr for
// an unset one, as std::getenv does).
inline AuxStreamChoice ResolveMaxAuxStreams(
    const AuxStreamEngine& engine,
    const std::function<const char*(const char*)>& getenv) {
  AuxStreamChoice choice;
  const char* const variables[] = {AuxStreamKindVariable(engine.kind),
                                   kAuxStreamsVariable};
  for (const char* name : variables) {
    if (name == nullptr) continue;
    const char* value = getenv(name);
    if (value == nullptr || value[0] == '\0') continue;
    const AuxStreamSetting setting = ParseAuxStreamSetting(value);
    if (!setting.valid) {
      choice.ignored.emplace_back(name, value);
      continue;
    }
    choice.max_aux_streams = setting.max_aux_streams;
    choice.source = name;
    return choice;
  }
  const char* adaptive = getenv(kAdaptiveAuxStreamsVariable);
  if (adaptive != nullptr && std::strcmp(adaptive, "0") == 0) {
    choice.max_aux_streams = kLegacyMaxAuxStreams;
    choice.source = kAuxStreamsFromLegacy;
    return choice;
  }
  choice.max_aux_streams = DefaultMaxAuxStreams(engine);
  choice.source = kAuxStreamsFromPolicy;
  return choice;
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_AUX_STREAM_POLICY_H_
