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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TOOLS_SIGNATURE_CHECK_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TOOLS_SIGNATURE_CHECK_H_

// signature_check: scripted calls of a language model's signatures on
// LiteRT's CPU or through the NVIDIA plugin, without a host loop, and the
// comparison of what they wrote. It knows no model: it reads signature keys,
// tensor names, shapes and types.
//
// Inputs are functions of (seed, token, position) only, so two runs and two
// backends read the same bytes:
//  - the token at a position is drawn from the seed and the position;
//  - `embeddings` rows are seeded values of the row's token (sums of uniform
//    draws: integer arithmetic and one division, the same bits everywhere);
//  - `per_layer_embeddings` likewise, or, four wide, the token's three
//    base-2048 limbs less the end-of-sequence token's and a zero;
//  - `tokens` (`token_ids`, `input_tokens`) are the tokens, `input_pos`
//    (`positions`) the positions;
//  - `mask` (`attn_mask`) is causal: a row attends the positions up to its
//    own, as bool or as an additive float (0, or `masked_value`);
//  - `local_mask` is ring-causal over its last dimension `ring` (distance from
//    the row's position modulo `ring` <= position and <= ring - valid_rows),
//    as bool or additive float;
//  - `param_tensor` is {start, end, end}.
// Any other input is an error that names it. A tensor that is an input and an
// output of a signature is a state: it starts at zero and each call reads
// what the call before wrote, whatever the signature. Through the plugin a
// state's output is its input's buffer, as LiteRT-LM binds it, or the other
// of two buffers (`ping_pong`); on the CPU always the other.
//
// Trajectories, from fresh states at `start`:
//  - `decode`: `steps` calls of `decode`, one position each.
//  - `verify:W:K`: one `decode` call, the signature `verify*` of W rows over
//    the next W positions, then the rollback to K kept rows as a host does
//    it (each output `kv_cache_vstep<K-1>_<s>` copied over the state
//    `kv_cache_<s>` through buffer locks; none for K = W), then two `decode`
//    calls from the position after the kept rows.
//  - `mtp:prime[:N[:R]]` and `mtp:steps[:N[:R]]`, of a drafter (signatures
//    `mtp_prime` of several rows and `mtp_step` of one, with a ring of
//    `cache_slot`s): N rows (by default as many as `mtp_prime` has) in one
//    call of `mtp_prime` (padded, as a host pads it; `mtp_step` if N is 1) or
//    in N calls of `mtp_step`, then R (2) calls of `mtp_step` chained as a
//    host chains its drafts. A row is the streams `hidden` of its position
//    (the row of `mtp_hidden` that the run in `hidden_from` wrote for it; a
//    chained call: the last real row of `projected` of the call before) with
//    the `embeddings` of the next position's token; its `cache_slot` is its
//    position modulo the ring, and its `mask` row attends the slots that hold
//    one of the last `ring` positions up to its own. A padding row has zeros,
//    the last real row's position, the slot -1, and attends the first row's
//    slot. The chained calls read the sequence's own tokens, not the drafts:
//    the two backends of a comparison then read the same rows.
//
// The model is a .tflite file, or a LiteRT-LM container (.litertlm): then the
// section of the model type `section`, or, by default, the first model
// section that has the trajectory's first signature. The weight sections the
// model names (its external buffer groups) are resolved as LiteRT-LM resolves
// them. The file is mapped, not read. The plugin maps the weights of some ops
// from the file, into a store it keeps with its engines: a run through the
// plugin sets LITERT_NVIDIA_TENSORRT_AOT_MODEL_PATH to the file and
// LITERT_NVIDIA_TENSORRT_AOT_CACHE_DIR to OUT_DIR/aot_cache, each unless the
// environment has a value for it that is not empty (then the path must name
// the same file).
//
// A run through the plugin fails if no op of the model went to it: LiteRT
// runs a model whose plugin did not load on the CPU, without a word.
//
// Instead of a trajectory, a run can replay recorded calls of one signature
// (`signature`, `recorded_inputs`): each line of DIR/manifest.txt is a call,
// a prefix (not used) then NAME=FILE for the inputs, FILE holding the input's
// packed bytes, as tools/cpu_replay.cc reads it and tools/teacher_forced.py
// replay-manifest writes it from the dispatch library's recording of a real
// run. An input that a line does not name is an error, but for a state that
// a pattern of `carry` names (`*` is any run of characters): it is what the
// call before left.
//
// A run writes OUT_DIR/index.jsonl, one line per tensor of each call, and
// the tensors' packed bytes (signature_check_index.h), in the order of the
// tensor's shape whatever the order its buffer holds them in (a layout with
// strides: the dispatch library's sequence-major value caches). A call that
// fails, or a model that does not load, is one line with its error; the run
// goes on and fails at the end.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_opaque_options.h"
#include "litert/cc/litert_tensor_buffer.h"

namespace litert::nvidia::signature_check {

// The variables of the plugin's weight store that a run through the plugin
// sets when the environment has not.
inline constexpr char kAotModelPathVariable[] =
    "LITERT_NVIDIA_TENSORRT_AOT_MODEL_PATH";
inline constexpr char kAotCacheDirVariable[] =
    "LITERT_NVIDIA_TENSORRT_AOT_CACHE_DIR";

enum class ExpectNpuOps {
  kAny,   // plugin loaded (default, existing behavior)
  kNone,  // 0 ops delegated to the plugin
  kSome,  // >0 ops delegated to the plugin
};

// Parses "any", "none", or "some".
Expected<ExpectNpuOps> ParseExpectNpuOps(const std::string& value);

// Validates NPU delegation metrics against `expect` (no-op when `!npu`).
Expected<void> CheckNpuDelegation(bool npu, ExpectNpuOps expect,
                                  bool plugin_present, int npu_delegated_ops,
                                  int total_ops);

struct RunOptions {
  std::string model;         // a .tflite file or a LiteRT-LM container
  std::string section;       // of a container: the model type of the section
  bool npu = false;          // through the plugin and dispatch libraries
  std::string runtime_libs;  // their directory
  std::string out_dir;
  std::string trajectory = "decode";
  int steps = 8;
  int start = 0;
  uint32_t seed = 1;
  // The token ids are below this; 0 takes the width of `decode`'s `logits`,
  // of this model or of the run in `hidden_from`.
  int vocab = 0;
  // A `decode` run of the model whose `mtp_hidden` (or `activations` when
  // `mtp_hidden` is absent) rows a drafter reads.
  std::string hidden_from;
  // Instead of a trajectory: the calls of DIR/manifest.txt of `signature`,
  // and the patterns of the states a call may leave to the next.
  std::string signature;
  std::string recorded_inputs;
  std::vector<std::string> carry;
  int eos_token = 0;
  float masked_value = -45824.0f;  // LiteRT-LM's, finite in FP16
  bool ping_pong = false;
  int max_dump_mb = 64;  // larger tensors are not written
  int cpu_threads = 4;
  // Target context length for models whose cache/mask shapes use LiteRT magic
  // numbers (prime dimensions >= 11). 0 leaves the model's shapes unchanged.
  int max_num_tokens = 0;
  // Through the plugin: attach LiteRtNvidiaSharedCacheInputs and
  // LiteRtNvidiaReadOnlyValueCacheOptions for the selected signatures'
  // read-only `kv_cache_*` inputs (not outputs), by underlying tensor name.
  bool shared_read_only_caches = false;
  // Through the plugin: expected NPU op delegation (`any`, `none`, or `some`).
  ExpectNpuOps expect_npu_ops = ExpectNpuOps::kAny;
};

struct ReadOnlyCacheNames {
  std::vector<std::string> shared;
  std::vector<std::string> transposed_values;
};

// Underlying TFLite tensor names (sorted, unique) of rank-4 read-only
// `kv_cache_*` inputs of `signatures` in `model` (section `section`, if a
// container). Value caches (`_v_`) appear in both `shared` and
// `transposed_values`.
Expected<ReadOnlyCacheNames> PlanReadOnlyCacheNames(
    const std::string& model, const std::string& section,
    const std::vector<std::string>& signatures);

// Creates LiteRtNvidiaSharedCacheInputs / LiteRtNvidiaReadOnlyValueCacheOptions
// opaque compilation options owning sorted, deduplicated copies of
// `input_names` with their cache-key hash functions set.
Expected<OpaqueOptions> CreateSharedCacheInputsOption(
    std::vector<std::string> input_names);
Expected<OpaqueOptions> CreateReadOnlyValueCacheOption(
    std::vector<std::string> input_names);

struct MagicNumberReplacement {
  int64_t magic_number = 0;
  int64_t target_number = 0;
  std::string signature_prefix;  // empty applies to every signature
};

// Magic-number replacements planned for `model` (section `section`, if a
// container) at `max_num_tokens` (> 0). Empty when the model has none or
// `max_num_tokens <= 0`.
Expected<std::vector<MagicNumberReplacement>> PlanMagicNumbers(
    const std::string& model, const std::string& section, int max_num_tokens);

Expected<void> Run(const RunOptions& options);

// Where a buffer holds each element of a tensor of the shape `dims`, by the
// tensor's order, when the buffer's layout has `strides` (in elements, one
// per dimension): the dispatch library holds some value caches sequence-major
// ([1, H, S, D] for the model's [1, H, D, S]) and says so with strides. Empty
// when the buffer's order is the tensor's. An error when the strides do not
// give every element a place of its own in the buffer.
Expected<std::vector<size_t>> ElementPlaces(
    const std::vector<int32_t>& dims, const std::vector<uint32_t>& strides);

// Portable IEEE-754 binary32 <-> binary16 conversion (round to nearest even;
// preserves sign, subnormals, infinities, and NaNs).
uint16_t FloatToHalfBits(float value);
float HalfBitsToFloat(uint16_t half);

// Unpacks IEEE binary16 values from `src` (`src_bytes` bytes, in buffer order,
// permuted by `places` if non-empty so logical element i lives at `places[i]`)
// into logical-order FLOAT32 bytes (`src_bytes * 2` bytes).
Expected<std::string> UnpackHalfToFloat32(const void* src, size_t src_bytes,
                                          const std::vector<size_t>& places);

// Packs logical-order FLOAT32 bytes (`src_bytes` bytes) into IEEE binary16
// values in `dst` (`src_bytes / 2` bytes), permuted by `places` if non-empty
// so logical element i is written to `places[i]`.
Expected<void> PackFloat32ToHalf(const void* src, size_t src_bytes,
                                 const std::vector<size_t>& places, void* dst,
                                 size_t dst_bytes);

// The packed bytes of the tensor that `buffer` holds, in the order of the
// tensor's shape whatever the buffer's (ElementPlaces), and the writing of
// such bytes into it. A FLOAT32 tensor whose buffer holds half its packed
// bytes (a cache that its engine stores in IEEE binary16) is converted between
// FLOAT32 and binary16.
Expected<std::string> ReadBuffer(TensorBuffer& buffer);
Expected<void> WriteBuffer(TensorBuffer& buffer, const void* data, size_t size);

// JSON of what `model` holds: a container's sections and, for each model
// (for the one of type `section` only, if not empty), its external weight
// groups, whether it is quantized (a tensor of it has quantization
// parameters: through the plugin such a model runs with 16-bit activations
// only) and its
// signatures with every input's and output's name, type and shape.
Expected<std::string> Describe(const std::string& model,
                               const std::string& section);

struct Verdict {
  bool ok = true;
  int compared = 0;    // tensors (Compare) or rows and states (Consistency)
  std::string report;  // one line per comparison
};

// Every tensor of the run in `ref_dir` against the same call's in `test_dir`.
// Floats: the largest error over the largest magnitude of the reference, to
// `tolerance`. INT8: max_delta <= 1 + floor(tolerance * max|reference|) when
// `tolerance > 0`, exact at `tolerance == 0`. Other integers and bools: equal.
// A tensor whose name has `idx_ring_k` ([batch, ring, width], the open block
// of an indexer): only the slots below (the position after the call) % ring,
// the others are never read. For `logits` (and any additional float32 output
// named in `top1_outputs`) the report also has the rows whose largest value is
// at another index in the test and the reference's smallest gap between its two
// largest; and `draft_ids`, indices of the largest of the same call's `logits`,
// may differ in a row if the logits compare, each index is its own logits'
// largest, and that gap is within twice the row's error, which is not zero.
// `json_path`, if not empty, gets one record per tensor.
Expected<Verdict> Compare(const std::string& ref_dir,
                          const std::string& test_dir, double tolerance,
                          const std::string& json_path,
                          const std::vector<std::string>& top1_outputs = {});

// The run in `with` against the run in `dir` of the same model, seed and
// start on one backend, by position: each row of an output against the row
// `dir` has for that position, each state (and each `kv_cache_vstep<t>_<s>`
// as the state `kv_cache_<s>`) against the state `dir` has after the same
// positions. States that a rollback did not restore are not compared after
// it. A row or a state `dir` has no counterpart for fails.
Expected<Verdict> Consistency(
    const std::string& dir, const std::string& with, double tolerance,
    const std::vector<std::string>& top1_outputs = {});

}  // namespace litert::nvidia::signature_check

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TOOLS_SIGNATURE_CHECK_H_
