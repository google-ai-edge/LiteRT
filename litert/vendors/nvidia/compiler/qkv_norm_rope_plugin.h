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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_QKV_NORM_ROPE_PLUGIN_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_QKV_NORM_ROPE_PLUGIN_H_

#include <cstdint>

#include "NvInferRuntime.h"

namespace litert::nvidia {

// Gemma 4's odml.qkv_norm_rope composite as one plugin
// (trtllm/qkv_norm_rope.h): the per-head RMS norms and the rotary embedding
// of the fused qkv projection.
//   inputs  qkv BF16 [1, tokens, (heads + 2 kv_heads) * depth], or
//           [1, tokens, (heads + kv_heads) * depth] when shared_kv is true
//           (a value head reads its key head's row),
//           positions INT32 (tokens values), q_scale FP32 [depth],
//           k_scale FP32 [depth]
//   outputs q BF16 [1, heads, tokens, depth], k and v BF16 (or FP16 when
//           kv_fp16 is true) [1, kv_heads, tokens, depth]
//
// With a nonzero `kv_write` the plugin is also the odml.cache_update behind
// the composite: it stores the keys and values into the rows of the KV caches
// that the update writes (LiteRtNvidiaLaunchQkvNormRopeKvWrite), all the
// tokens at the update's start indices (kQkvKvWriteLinear) or the valid
// tokens at the write position of a ring (kQkvKvWriteRing). It needs
// kv_fp16, and takes and returns the caches instead of returning k and v:
//   inputs  the four above, then
//           key cache FP16 [1, kv_heads, rows, depth],
//           value cache FP16 [1, kv_heads, rows, depth] (held as rows),
//           the update's parameters INT32 (7 values: [0] the write
//           position, [3] the valid tokens; read by the ring form),
//           the key and the value start indices INT32 (4 values each: [2]
//           the keys' first row, [3] the values'; read by the linear form)
//   outputs q as above, the key cache, the value cache
// The caches are written where they are when the runtime gives each cache
// output the buffer of its input (a state updated in place, cache_layout.h).
// An output with a buffer of its own first receives the whole cache, and the
// plugin says so once on stderr. The fields kv_write and shared_kv are
// serialized only when nonzero, so a plugin without them serializes as before.
inline constexpr int32_t kQkvKvWriteNone = 0;
inline constexpr int32_t kQkvKvWriteLinear = 1;
inline constexpr int32_t kQkvKvWriteRing = 2;

nvinfer1::IPluginV3* CreateQkvNormRopePlugin(
    int32_t heads, int32_t kv_heads, int32_t depth, int32_t rotary,
    bool has_v_norm, float epsilon, float min_timescale, float max_timescale,
    bool kv_fp16 = false, int32_t kv_write = kQkvKvWriteNone,
    bool shared_kv = false) noexcept;

// Referenced by the dispatch library so the creator's registration object is
// retained when linking the shared library used for engine deserialization.
void EnsureQkvNormRopePluginRegistered() noexcept;

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_QKV_NORM_ROPE_PLUGIN_H_
