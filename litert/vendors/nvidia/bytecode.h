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

#ifndef ODML_LITERT_LITERT_VENDORS_NVIDIA_BYTECODE_H_
#define ODML_LITERT_LITERT_VENDORS_NVIDIA_BYTECODE_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "litert/cc/litert_expected.h"

namespace litert::nvidia {

inline constexpr uint32_t kTensorRtBytecodeVersion = 1;
inline constexpr uint32_t kTensorRtBytecodeVersionWithTrtLlmHead = 2;
inline constexpr uint32_t kTensorRtBytecodeVersionWithTypedHead = 3;
inline constexpr uint32_t kTensorRtBytecodeVersionWithSharedWeights = 4;
// Version 4 plus, per engine, an optional weight store: where the weights
// the plan was built without come from.
inline constexpr uint32_t kTensorRtBytecodeVersionWithWeightStore = 5;
// Version 5 plus, per engine, an optional step feed: how a decode step's
// inputs follow from its outputs (TensorRtStepFeed), so that the dispatch can
// run the next step before the host asks for it.
inline constexpr uint32_t kTensorRtBytecodeVersionWithStepFeed = 6;
// Version 6 plus, in the step feed, the per-layer embeddings: a second input
// the feed writes, from the per-layer embedder's tables the runtime registers.
inline constexpr uint32_t kTensorRtBytecodeVersionWithPerLayerFeed = 7;
// Version 7 plus, in the step feed, the token table's element width and zero
// point: a table of centered INT2 weights (TensorRtStepFeed::table_bits).
inline constexpr uint32_t kTensorRtBytecodeVersionWithFeedTableFormat = 8;
// Single-engine version 1 plus a trailing uint32_t plan-flags word (not a
// shared-weight bundle). Used only when flags != 0 so unflagged plans stay
// byte-identical to version 1.
inline constexpr uint32_t kTensorRtBytecodeVersionWithFlags = 9;

// Plan-level flags carried in kTensorRtBytecodeVersionWithFlags bytecodes.
// Bit 0: plain engine eligible to share the process-wide activation arena
// instead of allocating a per-device-context activation arena.
inline constexpr uint32_t kTensorRtBytecodeFlagShareProcessArena = 1u << 0;
inline constexpr uint32_t kTensorRtBytecodeKnownFlags =
    kTensorRtBytecodeFlagShareProcessArena;

// Versioned POD payload behind LiteRtJitExecutable. The compiler plugin owns
// the bytecode for the lifetime of the compiled result; dispatch reads it
// directly instead of forcing LiteRT to copy it into the JIT-rewritten
// FlatBuffer.
inline constexpr uint64_t kTensorRtJitExecutableMagic =
    0x4a49544e56545254ULL;  // "JITNVTRT"
inline constexpr uint32_t kTensorRtJitExecutableVersion = 1;

// A small, serializable locator used by the persistent AOT path. The LiteRT
// model cache stores this locator while the large TensorRT bytecode bundle
// remains in a separate immutable, memory-mappable artifact file.
inline constexpr uint32_t kTensorRtAotLocatorVersion = 2;
inline constexpr uint32_t kTensorRtAotManifestVersion = 1;
inline constexpr size_t kTensorRtAotFingerprintChunkBytes = 4ULL << 20;

struct TensorRtJitExecutable {
  uint64_t magic = kTensorRtJitExecutableMagic;
  uint32_t version = kTensorRtJitExecutableVersion;
  uint32_t reserved = 0;
  const void* bytecode_data = nullptr;
  uint64_t bytecode_size = 0;
};

struct TensorRtArtifactFingerprint {
  uint64_t low = 0;
  uint64_t high = 0;

  friend bool operator==(const TensorRtArtifactFingerprint& lhs,
                         const TensorRtArtifactFingerprint& rhs) {
    return lhs.low == rhs.low && lhs.high == rhs.high;
  }
};

// File identity captured after an AOT artifact has been atomically published
// and sealed read-only. Dispatch can trust the content fingerprint already
// computed by that writer while every field still matches the opened inode.
struct TensorRtAotFileIdentity {
  uint64_t device = 0;
  uint64_t inode = 0;
  int64_t mtime_seconds = 0;
  int64_t mtime_nanoseconds = 0;
  int64_t ctime_seconds = 0;
  int64_t ctime_nanoseconds = 0;

  friend bool operator==(const TensorRtAotFileIdentity& lhs,
                         const TensorRtAotFileIdentity& rhs) {
    return lhs.device == rhs.device && lhs.inode == rhs.inode &&
           lhs.mtime_seconds == rhs.mtime_seconds &&
           lhs.mtime_nanoseconds == rhs.mtime_nanoseconds &&
           lhs.ctime_seconds == rhs.ctime_seconds &&
           lhs.ctime_nanoseconds == rhs.ctime_nanoseconds;
  }
};

struct TensorRtAotLocator {
  std::string path;
  uint64_t artifact_size = 0;
  TensorRtArtifactFingerprint fingerprint;
  std::optional<TensorRtAotFileIdentity> file_identity;
  uint32_t version = kTensorRtAotLocatorVersion;
};

struct TensorRtAotManifest {
  TensorRtArtifactFingerprint cache_key;
  std::vector<std::vector<uint8_t>> locators;
  std::vector<std::string> call_infos;
  std::vector<uint32_t> bytecode_indices;
};

enum class TensorRtLlmHeadWeightFormat : uint32_t {
  kInvalid = 0,
  kInt4ColumnMajorInterleaved = 1,
  kInt2TfliteRowMajor = 2,
};

// TensorRT-LLM's ColumnMajorInterleaved W4A16 layout is shared by the
// upstream SM80 and SM120 kernels. Hopper and datacenter Blackwell use
// different layouts, so they must fall back to the ordinary TensorRT engine.
inline constexpr bool IsTensorRtLlmHeadComputeCapabilitySupported(
    int compute_capability) {
  return (compute_capability >= 80 && compute_capability < 90) ||
         compute_capability >= 120;
}

// The local row-major W2 kernel carries compute_80 PTX and does not depend on
// TensorRT-LLM's architecture-specific interleaved weight layout.
inline constexpr bool IsInt2GemvComputeCapabilitySupported(
    int compute_capability) {
  return compute_capability >= 80;
}

// Optional TensorRT-LLM weight-only LM-head payload. The pointers alias the
// enclosing bytecode buffer, just like TensorRtBytecode::engine_data, and
// remain valid only while that buffer is alive. BF16 scales are serialized as
// little-endian uint16 bit patterns and exposed as bytes to avoid imposing an
// alignment requirement on the bytecode buffer.
struct TensorRtLlmHead {
  uint32_t hidden_output_port = 0;
  uint32_t logits_output_port = 0;
  uint32_t k = 0;
  uint32_t n = 0;
  float soft_cap = 0.0f;
  TensorRtLlmHeadWeightFormat weight_format =
      TensorRtLlmHeadWeightFormat::kInvalid;
  const uint8_t* packed_weights = nullptr;
  size_t packed_weights_size = 0;
  const uint8_t* bf16_scales = nullptr;
  size_t bf16_scales_size = 0;
};

inline constexpr uint32_t kTensorRtStepFeedNoPort = 0xffffffffu;
// A feed without a token table of its own: the runtime registers the
// embedder's (dispatch/token_table_c_api.h) before the first decode step.
inline constexpr uint64_t kTensorRtStepFeedNoTable = 0xffffffffffffffffull;

// A decode step feeds itself: given the step's logits, the next step's inputs
// are the greedy token's embedding (a row of the token table times the
// embedder's multiplier), the position plus one, the cache parameter
// {start + 1, end + 1, end + 1} and the local mask of the next position
// (LiteRT-LM's ring-buffer decode mask). The dispatch runs that step on the
// device before the host asks for it and verifies the host's inputs against
// what it ran. The row scales alias the enclosing bytecode buffer.
struct TensorRtStepFeed {
  uint32_t embeddings_port = kTensorRtStepFeedNoPort;   // FP32 [1, 1, dim]
  uint32_t positions_port = kTensorRtStepFeedNoPort;    // INT32 [1]
  uint32_t param_port = kTensorRtStepFeedNoPort;        // INT32 [.., 7]
  uint32_t local_mask_port = kTensorRtStepFeedNoPort;   // BOOL [1, 1, 1, ring]
  uint32_t global_mask_port = kTensorRtStepFeedNoPort;  // BOOL [1, 1, 1, keys]
  // FP32 [1, 1, per_layer_count, per_layer_width]: the per-layer embedder's
  // lookups of the token, concatenated (the Gemma 3n and 4 E models).
  uint32_t per_layer_port = kTensorRtStepFeedNoPort;
  uint32_t per_layer_count = 0;
  uint32_t per_layer_width = 0;
  uint32_t logits_output_port = 0;  // the logits the greedy sampler reads
  uint32_t vocab = 0;
  uint32_t dim = 0;
  // The local mask's keys, and the sliding window the host fills it with.
  uint32_t ring = 0;
  uint32_t window = 0;
  // The token table in the weight store's source file: row-major
  // [vocab, dim] elements of table_bits bits (4 or 2), the low bits first,
  // two's complement, one FP32 scale per row: a value is
  // (element - table_zero_point) * scale (0 for an INT4 per-channel head,
  // -0.5 for centered INT2 weights). Or no table and no scales
  // (kTensorRtStepFeedNoTable): the runtime registers the embedder's table,
  // scales and multiplier.
  uint64_t table_offset = 0;
  float multiplier = 1.0f;
  const uint8_t* row_scales = nullptr;  // vocab little-endian FP32 values
  size_t row_scales_size = 0;
  uint32_t table_bits = 4;
  float table_zero_point = 0.0f;
};

// TensorRT weight types are kept independent of NvInfer headers so the
// bytecode parser remains usable by LiteRT tooling that does not link the
// TensorRT SDK. The numeric values intentionally match nvinfer1::DataType.
enum class TensorRtWeightDataType : int32_t {
  kFloat = 0,
  kHalf = 1,
  kInt8 = 2,
  kInt32 = 3,
  kBool = 4,
  kUint8 = 5,
  kFp8 = 6,
  kBf16 = 7,
  kInt64 = 8,
  kInt4 = 9,
  kFp4 = 10,
  kE8m0 = 11,
};

// A view of one named weight required to refit a stripped TensorRT plan. The
// data aliases the enclosing bytecode buffer and remains valid only while the
// buffer is alive.
struct TensorRtRefitWeight {
  std::string name;
  TensorRtWeightDataType data_type = TensorRtWeightDataType::kFloat;
  uint64_t count = 0;
  const uint8_t* data = nullptr;
  size_t size = 0;
};

// A weight store describes the packed plugin weights that a plan was built
// without. The plan holds each "segment" of them as one placeholder constant
// (a "holder") that the plugins read at an offset; the bytes are pieces of the
// source model file, uploaded once per process and mapped into the weight
// memory of every engine that holds the same segment
// (nvinfer1::IWeightsManager::restoreFromVmmAllocation).
//
// Bytes of the source model file that a segment copies.
struct TensorRtWeightPiece {
  uint64_t source_offset = 0;
  uint64_t size = 0;
  uint64_t segment_offset = 0;
};

struct TensorRtWeightSegment {
  // The refittable TensorRT constant that stands for the segment. It is one
  // CUDA virtual memory granule larger than the segment: the segment starts
  // at the first granule boundary inside the constant.
  std::string holder_name;
  // A positive multiple of the granule.
  uint64_t size = 0;
  // Where the segment starts in the engine's weight data
  // (nvinfer1::IWeightsManager): a multiple of the granule.
  uint64_t payload_offset = 0;
  // Identifies the source file and the pieces: engines whose segments have
  // equal keys map the same device memory.
  TensorRtArtifactFingerprint key;
  std::vector<TensorRtWeightPiece> pieces;
};

// Weight data of the engine outside its segments, where it is not zero. The
// data aliases the enclosing bytecode buffer.
struct TensorRtWeightRun {
  uint64_t offset = 0;
  const uint8_t* data = nullptr;
  size_t size = 0;
};

struct TensorRtWeightStore {
  // The model file the pieces are read from, and its identity when the plan
  // was built.
  std::string source_path;
  uint64_t source_size = 0;
  TensorRtAotFileIdentity source_identity;
  // The CUDA virtual memory granule the layout was computed for.
  uint64_t granule = 0;
  // nvinfer1::IWeightsManager::getSize() of the engine: a multiple of the
  // granule.
  uint64_t weight_data_size = 0;
  // In increasing payload_offset order, not overlapping.
  std::vector<TensorRtWeightSegment> segments;
  // In increasing offset order, not overlapping each other or a segment.
  std::vector<TensorRtWeightRun> private_runs;
};

// Owning input used when packing the shared store. Multiple engine entries
// can reference the same element by index.
struct TensorRtSharedWeight {
  TensorRtWeightDataType data_type = TensorRtWeightDataType::kFloat;
  uint64_t count = 0;
  std::vector<uint8_t> data;
};

struct TensorRtSharedWeightRef {
  std::string name;
  uint32_t shared_weight_index = 0;
};

// Non-owning engine view used only for PackTensorRtSharedWeightBundle().
struct TensorRtBundleEntry {
  std::string function_name;
  std::vector<std::string> input_names;
  std::vector<std::string> output_names;
  const void* engine_data = nullptr;
  size_t engine_size = 0;
  const TensorRtLlmHead* trtllm_head = nullptr;
  std::vector<TensorRtSharedWeightRef> refit_weights;
  const TensorRtWeightStore* weight_store = nullptr;
  const TensorRtStepFeed* step_feed = nullptr;
};

struct TensorRtBytecode {
  uint32_t version = 0;
  std::string function_name;
  std::vector<std::string> input_names;
  std::vector<std::string> output_names;
  const uint8_t* engine_data = nullptr;
  size_t engine_size = 0;
  std::optional<TensorRtLlmHead> trtllm_head;
  std::vector<TensorRtRefitWeight> refit_weights;
  std::optional<TensorRtWeightStore> weight_store;
  std::optional<TensorRtStepFeed> step_feed;
  uint32_t flags = 0;

  bool ShareProcessArena() const {
    return (flags & kTensorRtBytecodeFlagShareProcessArena) != 0;
  }
};

Expected<std::vector<uint8_t>> PackTensorRtBytecode(
    const std::string& function_name, const std::vector<std::string>& inputs,
    const std::vector<std::string>& outputs, const void* engine_data,
    size_t engine_size, const TensorRtLlmHead* trtllm_head = nullptr,
    uint32_t flags = 0);

// Packs several stripped TensorRT plans and one deduplicated weight store into
// a single bytecode module. LiteRT dispatch calls select an engine by their
// call-info function name while sharing the same serialized module.
Expected<std::vector<uint8_t>> PackTensorRtSharedWeightBundle(
    const std::vector<TensorRtSharedWeight>& shared_weights,
    const std::vector<TensorRtBundleEntry>& entries);

// Packs one engine with only the shared weights referenced by that engine.
// The references are remapped to the shard-local store without copying the
// source weights before serialization. Persistent AOT uses this form so each
// dispatch context maps only the bytes it can consume.
Expected<std::vector<uint8_t>> PackTensorRtSharedWeightShard(
    const std::vector<TensorRtSharedWeight>& shared_weights,
    const TensorRtBundleEntry& entry);

// Returns a stable, non-cryptographic 128-bit content fingerprint. The AOT
// writer additionally compares existing artifacts byte-for-byte before reuse;
// dispatch uses the fingerprint to detect accidental corruption.
TensorRtArtifactFingerprint FingerprintTensorRtArtifact(const void* data,
                                                        size_t size);

// Locator v2 uses a chunk-composable fingerprint so dispatch can validate a
// file through a small streaming buffer rather than faulting its entire mmap
// into process RSS. Call Add() with consecutive chunks and preserve boundaries
// when reproducing a fingerprint.
class TensorRtAotFingerprintBuilder {
 public:
  void Add(const void* data, size_t size);
  TensorRtArtifactFingerprint Finish() const;

 private:
  TensorRtArtifactFingerprint fingerprint_;
  uint64_t total_size_ = 0;
  uint64_t chunk_count_ = 0;
};

TensorRtArtifactFingerprint FingerprintTensorRtAotArtifact(const void* data,
                                                           size_t size);

Expected<std::vector<uint8_t>> PackTensorRtAotLocator(
    const TensorRtAotLocator& locator);

// A locator as the compiler plugin hands it to LiteRT ends in zero bytes up
// to a multiple of this. LiteRT writes the locators behind the rewritten
// model and the model's constants right behind them, one after the other: a
// locator is as long as its artifact's path, so with some cache directories
// the constants landed on addresses their types cannot be read at (an odd
// one for FP16 scales), and the runtime copied each of them to the heap
// (234 MiB for Gemma 4 26B-A4B with its drafter). The alignment is that of
// the model before them, so the constants lie as they do behind no locator.
inline constexpr size_t kTensorRtAotLocatorAlignment = 16;

// Appends that padding to a packed locator. The AOT index keeps its locators
// as they were packed.
void PadTensorRtAotLocator(std::vector<uint8_t>& locator);

// Returns nullopt when data is ordinary TensorRT bytecode. Once the AOT magic
// is present, malformed locator data is reported as an error rather than being
// reinterpreted as engine bytecode. A locator is read with or without its
// padding.
Expected<std::optional<TensorRtAotLocator>> TryParseTensorRtAotLocator(
    const void* data, size_t size);

Expected<std::vector<uint8_t>> PackTensorRtAotManifest(
    const TensorRtAotManifest& manifest);
Expected<TensorRtAotManifest> ParseTensorRtAotManifest(const void* data,
                                                       size_t size);

// Legacy bytecodes contain one engine and ignore function_name. Version 4
// and 5 bundles require function_name when they contain more than one engine.
Expected<TensorRtBytecode> ParseTensorRtBytecode(
    const void* data, size_t size, const char* function_name = nullptr);

}  // namespace litert::nvidia

#endif  // ODML_LITERT_LITERT_VENDORS_NVIDIA_BYTECODE_H_
