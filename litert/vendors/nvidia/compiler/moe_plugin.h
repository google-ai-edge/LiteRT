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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_MOE_PLUGIN_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_MOE_PLUGIN_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "NvInferRuntime.h"

struct LiteRtNvidiaMoeArena;  // trtllm/int4_block_gemv.h
struct LiteRtNvidiaMoeStage;  // trtllm/int4_block_gemv.h

namespace litert::nvidia {

// The mixture-of-experts feed-forward of Gemma 4 26B-A4B (the "moe" custom
// op) as a TensorRT plugin over the blockwise INT4 experts:
//   inputs  x BF16 [..., model_dim], top_weights FP32 [..., top_k],
//           top_indices INT32 [..., top_k], per_expert_scale FP32 [experts]
//   output  [..., model_dim] BF16
// (trtllm/int4_block_gemv.h, LiteRtNvidiaLaunchMoeInt4Block).
//
// The experts (12.8 GB for the 26B) live outside the engine: the plugin
// records where their weights and scales are in the model file, and loads
// them into an arena, device memory while a reserve stays free and pinned
// host memory the kernels read over PCIe otherwise, the first time an
// execution context attaches it. The arenas of all the layers of a
// deserialized engine load together then, a few threads' worth at a time.
// Arenas are shared by every engine and context of the process that names
// the same pieces (the prefill and decode engines of a model), and loaded
// only once MoeArenaLoadingEnabled() is set, which the dispatch library
// does: an engine build never loads them.
struct MoeExpertSource {
  std::string model_path;
  uint64_t model_size = 0;
  // The gate, up and down INT4 weights and their scales, in that order,
  // then (a fused router only) the router's INT4 rows [experts, model_dim]
  // and their scales, then (a layer block only) the dense feed-forward's
  // gate rows [dense_hidden, model_dim], up rows, gate scales, up scales,
  // down rows [model_dim, dense_hidden] and down scales: bytes [offset,
  // offset + size) of the file. FP32 scales (scale_type 0) are converted to
  // FP16 on the way in; FP16 scales (1) are copied. router_scale_type and
  // dense_scale_type likewise; -1 without a router / dense feed-forward.
  // The scales are one per block of 32 input columns; the experts' may also
  // be one per wider block, a multiple of 32 (moe_scale_blocks.h), which the
  // arena then holds for each of its blocks of 32.
  uint64_t offsets[14] = {};
  uint64_t sizes[14] = {};
  int32_t scale_type = 0;
  int32_t router_scale_type = -1;
  int32_t dense_scale_type = -1;
  int32_t dense_hidden = 0;
  // Expert weight encoding in the model file (moe_ext_encoding.h):
  // 0 INT4, 1 symmetric INT2, 2 centered INT2 (zero point -0.5), 3 INT8
  // (per-row FP32 scales, plain form only). Part of the arena key.
  int32_t weight_encoding = 0;
  // Optional hidden Kronecker rotation passed as trailing FP32 plugin inputs
  // (not of the arena, not in ArenaKey): hidden_rot_d > 0 enables stage 1
  // (q2 [d, d]) as the first trailing input; hidden_rot_q1 != 0 adds stage 2
  // (q1 [hidden_dim / d, hidden_dim / d]) as the second trailing input.
  int32_t hidden_rot_d = 0;
  int32_t hidden_rot_q1 = 0;
  // Dynamic storage-tier streaming (§7, "odml.moe_expert_records.v1"):
  // when stream_record_stride > 0, the six expert pieces live in the external
  // buffer named by stream_external_buffer_id and are served via MoePoolBinder.
  // Zero for resident models (nothing extra is serialized for resident models).
  uint32_t stream_external_buffer_id = 0;
  uint32_t stream_record_stride = 0;

  bool IsStreamed() const noexcept { return stream_record_stride > 0; }
};

// Runtime specification passed by a streamed MoePlugin to MoePoolBinder during
// attachToContext() (§7).
struct MoePoolBindSpec {
  uint32_t external_buffer_id = 0;
  uint64_t bank_length = 0;
  int32_t experts = 0;
  int32_t top_k = 0;
  int32_t model_dim = 0;
  int32_t hidden_dim = 0;
  int32_t scale_type = 0;       // 0 FP32, 1 FP16
  int32_t weight_encoding = 0;  // 0 INT4, 1 INT2, 2 centered INT2
  uint32_t scale_repeat[3] = {1, 1, 1};
  uint32_t record_stride = 0;
};

// Device-visible pointers returned by MoePoolBinder::BindPool() for a streamed
// MoePlugin. Keeping `owner` alive guarantees all pointers stay valid.
struct MoePoolBinding {
  void* device_mailbox = nullptr;
  const int32_t* device_pool_slot = nullptr;
  const uint8_t* device_pool_records = nullptr;
  int32_t pool_slots = 0;
  uint64_t pool_slot_stride = 0;
  uint64_t piece_offsets[9] = {};
  int32_t compact_scales = 1;
  int32_t weight_bits = 4;
  int32_t centered = 0;
  // Recommended T0 device stage slot count (0 = plugin picks default).
  int32_t stage_slots = 0;
  std::shared_ptr<void> owner;
};

// Model-scoped binder implemented by dispatch (wrapping MoeStreamSession) and
// injected into runtime-local MoePluginCreator instances without globals.
class MoePoolBinder {
 public:
  virtual ~MoePoolBinder() = default;
  virtual bool BindPool(const MoePoolBindSpec& spec,
                        MoePoolBinding* out) noexcept = 0;
};

// `routed`: the plugin computes the routing itself from the residual stream
// (LiteRtNvidiaLaunchMoeInt4BlockFused). Its inputs are then x BF16,
// per_expert_scale FP32 [experts], the router norm's scale FP32 [model_dim]
// and the expert norm's scale FP32 [model_dim]; norm_eps is both norms'
// epsilon and router_multiplier the scalar between the router norm and its
// projection; the top weights are renormalized.
// `block` (routed only): the plugin is the layer's whole feed-forward block
// (LiteRtNvidiaLaunchMoeLayerBlock): the dense feed-forward (source's dense
// pieces, dense_hidden wide, GELU dense_gate: 1 tanh, 2 erf) beside the
// experts, the output norms and the residual update, times
// residual_multiplier. Four more FP32 [model_dim] inputs follow: the dense
// input norm's scale, the dense output norm's, the experts' output norm's
// and the sum's norm's. The output is the next residual stream.
// `slot_rows` (a layer block only): the rows of x are separate sequences, the
// slots of a batched decode step (at most kLiteRtNvidiaInt4BlockGemvMaxRows):
// each row gets the bits it gets alone
// (LiteRtNvidiaLaunchMoeLayerBlockSlotRows), the router and the dense
// feed-forward read once for all of them. The field is serialized only when
// set.
// Many rows (prefill) reach the experts each scaled once and gathered by the
// experts' GEMM; LITERT_NVIDIA_MOE_PREFILL_UNIQUE_ROWS=0 in the environment
// of the process that creates the plugin for an engine build has them scaled
// and written once per routed expert ahead of the GEMM instead, with the same
// output. The plugin serializes which, and the workspace it asks for is that
// way's.
// `logits_routed` (mutually exclusive with `routed`, `block`, and `slot_rows`):
// the plugin routes directly from router logits (BF16, or FP32 when
// `logits_fp32` is true; LiteRtNvidiaLaunchMoeInt4BlockLogits /
// LiteRtNvidiaLaunchMoeInt4BlockLogitsFp32). Its inputs are then x BF16,
// logits [..., stride] (reading columns [logits_offset, logits_offset +
// experts) per row), and per_expert_scale FP32 [experts]. The logits routing
// fields are serialized only when `logits_routed` is set (`logits_fp32` only
// when true).
// `gate_softcap` and `up_softcap` (SiLU `gate == 3` only; `0.0f` disables):
// optional softcaps applied to the expert gate and up projections before the
// SiLU gate product (sigmoid uses the uncapped gate value). Each field is
// serialized only when positive so engines without softcaps serialize
// identically to before.
nvinfer1::IPluginV3* CreateMoePlugin(
    int32_t experts, int32_t top_k, int32_t model_dim, int32_t hidden_dim,
    int32_t gate, const MoeExpertSource& source, bool routed = false,
    float norm_eps = -1.0f, float router_multiplier = 1.0f, bool block = false,
    int32_t dense_gate = 0, float residual_multiplier = 1.0f,
    bool slot_rows = false, bool logits_routed = false,
    int32_t logits_offset = 0, bool logits_renormalize = true,
    bool select_bf16_prob = false, bool logits_fp32 = false,
    float gate_softcap = 0.0f, float up_softcap = 0.0f) noexcept;

// The slot-rows form of `plugin`, a layer block of this file, sharing its
// expert arena; null for any other plugin.
nvinfer1::IPluginV3* MoeSlotRowsPlugin(nvinfer1::IPluginV3& plugin) noexcept;

// Referenced by the dispatch library so the creator's registration object is
// retained when linking the shared library used for engine deserialization.
void EnsureMoePluginRegistered() noexcept;

// Creates a runtime-local MoePlugin creator whose created runtime plugins
// carry `loading_enabled` and optional `pool_binder` (for streamed §7 models)
// directly without touching process environment variables.
std::unique_ptr<nvinfer1::IPluginCreatorV3One> NewMoePluginCreator(
    bool loading_enabled, MoePoolBinder* pool_binder = nullptr);

// Process-local flag for global-registry tests to let attached execution
// contexts load their expert arenas. Dispatch uses NewMoePluginCreator instead.
void SetMoeArenaLoadingEnabled(bool enabled) noexcept;
bool MoeArenaLoadingEnabled() noexcept;

// Metadata used to order MoE expert arenas before device vs pinned-host
// placement: multi-visit arenas (e.g. looped core layers read multiple times
// per token) take device memory ahead of single-visit arenas.
struct MoeArenaPriorityEntry {
  uint64_t file_offset = 0;
  size_t use_count = 1;
  size_t announce_order = 0;
};

// Returns indices `[0, entries.size())` sorted in descending device-placement
// priority: higher `use_count` first, breaking ties deterministically by
// ascending `announce_order` and then ascending `file_offset`.
std::vector<size_t> OrderMoeArenaPlacement(
    const std::vector<MoeArenaPriorityEntry>& entries);

// Inspects or clears the pending announced-arena registry. For tests.
std::vector<MoeArenaPriorityEntry> AnnouncedMoeArenasForTest();
void ClearAnnouncedMoeArenasForTest() noexcept;

// Bytes of expert arenas currently loaded, on the device and in pinned host
// memory, for memory reports.
void MoeArenaBytes(size_t* device_bytes, size_t* host_bytes) noexcept;

// Loads the arena of `source` as an attached plugin does, unless it is
// loaded already, and tells where the kernels find its pieces and whether
// they are in device memory. False if it cannot be loaded. For tests.
bool LoadMoeArena(const MoeExpertSource& source, int32_t experts,
                  int32_t model_dim, int32_t hidden_dim,
                  LiteRtNvidiaMoeArena* pieces, bool* on_device) noexcept;

// Makes device arena allocations fail so tests can exercise the host-memory
// fallback without exhausting the GPU. For tests.
void SetMoeFailDeviceAllocForTest(bool fail) noexcept;

// Makes the page-locked host allocation of the arenas fail so tests can
// exercise the device fallback (LITERT_NVIDIA_MOE_HOST_ALLOC_FALLBACK, on by
// default: the arena is loaded into device memory where the device has its
// bytes free over the reserve headroom) without exhausting the host's
// page-locked memory. For tests.
void SetMoeFailHostAllocForTest(bool fail) noexcept;

// Makes the page-locked host allocation of an arena fail once the arenas in
// page-locked host memory and this one would hold more than `bytes` in all,
// as LITERT_NVIDIA_MOE_FAIL_HOST_ALLOC_AFTER_MB does in megabytes: the arenas
// up to the limit are hosted and the ones after it take the device fallback,
// as when a driver stops page-locking partway through a load. 0 fails every
// one; negative values restore the environment setting (unset: no limit).
// For tests.
void SetMoeFailHostAllocAfterBytesForTest(int64_t bytes) noexcept;

// Overrides the page-locked host bytes the arenas may take in all
// (LITERT_NVIDIA_MOE_HOST_PINNED_MAX_MB; by default half of the physical
// memory less 1 GiB on Windows and unlimited elsewhere) for tests: 0 is
// unlimited, negative values restore the environment setting.
void SetMoeHostPinnedBudgetBytesForTest(int64_t bytes) noexcept;

// Thread-local build-time hint recording estimated device bytes allocated
// after MoE expert arenas (e.g., static subgraph inputs / KV cache). Read by
// CreateMoePlugin and serialized into the optional `post_alloc_bytes` field
// only when nonzero. Pass 0 to clear.
void SetMoePostArenaHintForBuild(uint64_t bytes) noexcept;
uint64_t MoePostArenaHintForBuild() noexcept;

// SetMoePostArenaHintForBuild for a hint that counts the static inputs' bytes
// as the engine holds them on the device (an FP32 cache held as FP16 counts
// half) instead of as the model declares them. The plugins created with it
// serialize the optional `post_alloc_device` field after `post_alloc_bytes`,
// and their arenas are placed with the estimate for device bytes
// (LITERT_NVIDIA_MOE_POST_ALLOC_EXTRA_MB more than the other's, 768 MiB by
// default, for what the static inputs do not show). SetMoePostArenaHintForBuild
// clears it.
void SetMoePostArenaDeviceBytesForBuild(uint64_t bytes) noexcept;

// Sets or reads the device bytes that other models' engines in the process
// have registered as lazy activation arenas and have not yet allocated, and
// whether the process holds any engine whose plan carries the
// share-process-arena flag. Placement and first-run promotion subtract this
// value according to LITERT_NVIDIA_MOE_FOREIGN_PENDING (auto by default: only
// when `has_shared_arena_plans` is true; 0: off; any other value: on),
// skipping subtraction when an explicit manual device reserve is active or
// free bytes are injected for tests.
void SetMoeForeignPendingDeviceBytes(
    uint64_t bytes, bool has_shared_arena_plans = false) noexcept;
uint64_t MoeForeignPendingDeviceBytes() noexcept;

// Overrides cudaMemGetInfo free bytes seen by placement and first-run
// promotion for tests. Negative values restore real cudaMemGetInfo queries.
void SetMoeDeviceFreeBytesForTest(int64_t free_bytes) noexcept;

// Overrides LITERT_NVIDIA_MOE_PROMOTE for tests: 0 disables first-run
// promotion, > 0 enables it, < 0 restores the environment setting (default on).
void SetMoePromoteOverrideForTest(int32_t mode) noexcept;

// Overrides LITERT_NVIDIA_MOE_FINAL_FREE_MB for tests (`enabled == false`
// restores the environment setting; unset, the margin is
// LITERT_NVIDIA_MOE_PROMOTE_HEADROOM_MB, or with
// LITERT_NVIDIA_MOE_SAFE_PROMOTE=0 -128 on Windows and +64 elsewhere).
void SetMoeFinalFreeMbOverrideForTest(bool enabled, int64_t mb) noexcept;

// Overrides LITERT_NVIDIA_MOE_SAFE_PROMOTE for tests: 0 restores the first run
// of before (the platform's default margin, -128 MiB on Windows and +64 MiB
// elsewhere, and no look at the free memory before each promotion), > 0
// enables the safe first run, < 0 restores the environment setting (default
// on).
void SetMoeSafePromoteOverrideForTest(int32_t mode) noexcept;

// Overrides LITERT_NVIDIA_MOE_PROMOTE_HEADROOM_MB for tests: the MiB the safe
// first run keeps free when LITERT_NVIDIA_MOE_FINAL_FREE_MB is not set (512 by
// default). Negative values restore the environment setting.
void SetMoePromoteHeadroomMbOverrideForTest(int64_t mb) noexcept;

// Overrides LITERT_NVIDIA_MOE_ALL_DEVICE_FREE_MB for tests: the MiB the first
// run keeps free when promoting every hosted arena leaves none hosted (96 by
// default; 0 disables all-device completion). Negative values restore the
// environment setting.
void SetMoeAllDeviceFreeMbOverrideForTest(int64_t mb) noexcept;

// Overrides LITERT_NVIDIA_MOE_PREFETCH_MIN_HOSTED for tests: the hosted
// prefetchable arenas it takes for the first run to give them the shared
// prefill prefetch buffer, 1 to 30 (1 by default; 3 restores Drop 1.1's rule).
// Zero or negative values restore the environment setting.
void SetMoePrefetchMinHostedOverrideForTest(int32_t count) noexcept;

// Overrides LITERT_NVIDIA_MOE_POST_ALLOC_MB for tests: >= 0 forces the
// post-allocation estimate to `mb` MiB, < 0 restores the environment/hint.
void SetMoePostAllocMbOverrideForTest(int64_t mb) noexcept;

// Overrides LITERT_NVIDIA_MOE_HOST_STAGING for tests: 0 disables decode
// staging and prefill prefetch buffers, > 0 enables them, < 0 restores the
// environment setting (default on).
void SetMoeHostStagingOverrideForTest(int32_t mode) noexcept;

// Overrides LITERT_NVIDIA_MOE_STAGE_SLOTS for tests: 0 selects automatically,
// > 0 forces that slot count (clamped to [top_k, min(experts, 64)]), < 0
// restores the environment setting (default 0 / auto).
void SetMoeStageSlotsOverrideForTest(int32_t slots) noexcept;

// Overrides LITERT_NVIDIA_MOE_STAGE_STICKY for tests: 0 disables sticky slot
// reuse, > 0 enables it, < 0 restores the environment setting (default on).
void SetMoeStageStickyOverrideForTest(int32_t mode) noexcept;

// Inspects a loaded arena's host-offload staging and shared prefetch buffer
// state without closing any pending promotion batch. Returns false if the
// arena is not loaded. For tests.
bool GetMoeArenaOffloadForTest(const MoeExpertSource& source,
                               LiteRtNvidiaMoeStage* stage, size_t* stage_bytes,
                               size_t* prefetch_bytes) noexcept;

// Overrides LITERT_NVIDIA_MOE_PIN_DENSE for tests: 0 leaves the router and
// dense pieces of a hosted arena in host memory, > 0 keeps a copy of them in
// device memory for the kernels to read, < 0 restores the environment setting
// (default on).
void SetMoePinDenseOverrideForTest(int32_t mode) noexcept;

// The waves the offload planner counts for a staged launch of `rows` rows
// over a stage of `slots` slots (MoeStageWaves of moe_placement.h), for tests
// to hold against the kernels' LiteRtNvidiaMoeBlockStageWaves.
int32_t MoeStageWavesForTest(int32_t rows, int32_t top_k, int32_t experts,
                             int32_t slots, bool grouped) noexcept;

// Overrides LITERT_NVIDIA_MOE_BLOCK_STAGING for tests: 0 gives the hosted
// arena of a layer block no decode stage and no prefill prefetch buffer, > 0
// gives it both where the device has room, < 0 restores the environment
// setting (default on).
void SetMoeBlockStagingOverrideForTest(int32_t mode) noexcept;

// Overrides LITERT_NVIDIA_MOE_STAGE_ROWS for tests: the rows of a step, 1 to
// 8, a layer block's stage is sized to take in one wave (5 by default). Zero
// or negative values restore the environment setting.
void SetMoeStageRowsOverrideForTest(int32_t rows) noexcept;

// Overrides LITERT_NVIDIA_MOE_HOST_SPREAD for tests: 0 hosts the last arenas
// in load order, > 0 spaces the hosted arenas of an offload plan evenly, < 0
// restores the environment setting (default on).
void SetMoeHostSpreadOverrideForTest(int32_t mode) noexcept;

// Where a loaded arena is and the device memory it holds as a hosted arena.
struct MoeArenaOffloadInfo {
  bool on_device = false;
  // Placed in host memory by a plan the first run may revise.
  bool promotable = false;
  // Its stage is the layer-block launch's, for the rows of a step together.
  bool multi_row_stage = false;
  void* stage_buffer = nullptr;
  int32_t stage_slots = 0;
  int32_t stage_sticky = 0;
  size_t stage_bytes = 0;
  // The shared prefill prefetch buffer's bytes when the arena uses it.
  size_t prefetch_bytes = 0;
  // The device copy of its router and dense pieces.
  void* pinned_memory = nullptr;
  size_t pinned_bytes = 0;
};

// GetMoeArenaOffloadForTest with all of the arena's offload state. Does not
// close a pending promotion batch. Returns false if the arena is not loaded.
// For tests.
bool GetMoeArenaOffloadInfoForTest(const MoeExpertSource& source,
                                   MoeArenaOffloadInfo* info) noexcept;

// Overrides LITERT_NVIDIA_MOE_PREFILL_PREFETCH for tests: 0 disables
// asynchronous prefill prefetch, > 0 enables it, < 0 restores the environment
// setting (default on).
void SetMoePrefillPrefetchOverrideForTest(int32_t mode) noexcept;

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_MOE_PLUGIN_H_
