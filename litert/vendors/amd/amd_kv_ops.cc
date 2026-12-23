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

#include "litert/vendors/amd/amd_kv_ops.h"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <string>

#include "litert/vendors/amd/amd_custom_op_util.h"

// Not part of this repository; see AMD_KERNEL_DIR in CMakeLists.txt. Without
// the code object the operators are never registered.
#ifdef AMD_HAS_CUSTOM_KERNELS
#include "amd_kv_ops_hsaco.inc"
#else
static constexpr const unsigned char* kKvOpsHsaco = nullptr;
#endif

namespace amd::mgx {
namespace {

const Api* g_api = nullptr;
std::atomic<bool> g_registered{false};

constexpr int kMaxRank = 4;
// Kernel argument; must match KvLayout in the kernel source.
struct KvLayout {
  int dims[kMaxRank];  // of the update
  int upd[kMaxRank];   // strides in elements
  int cache[kMaxRank];
  int axis, slots;
};

// Kernel argument; must match SdpaParams in the kernel source.
struct SdpaParams {
  int hq, hkv, S, D, num_blocks;
  int q_h_stride, k_h_stride, k_s_stride, v_h_stride, v_d_stride, m_s_stride,
      o_h_stride;
};

// Kernel argument; must match GdnParams in the kernel source.
struct GdnParams {
  int h, hk, T, dk, dv;
  int qkv_stride, zba_stride, out_stride, mask_stride;
};

// Kernel argument; must match SdpaPrefillParams in the kernel source.
struct SdpaPrefillParams {
  int hq, hkv, T, rows, S, num_blocks;
  int q_h_stride, q_t_stride, k_h_stride, k_s_stride, v_h_stride, v_d_stride;
  int m_t_stride, m_s_stride, o_h_stride, o_t_stride;
};
constexpr int kPrefillRowTile =
    16;  // rows per workgroup; must match kPrefillRows in the kernel
constexpr int kPrefillWideRowTile =
    64;  // must match kWideRowsPerGroup in the kernel

struct Kernels {
  std::mutex mu;
  bool tried = false, ok = false;
  HipModuleLaunchFn launch = nullptr;
  void* update_b2 = nullptr;
  void* update_b4 = nullptr;
  void* sdpa_part = nullptr;
  void* sdpa_part_g4_d256 = nullptr;
  void* sdpa_part_w16 = nullptr;  // 512-thread workgroups, for wide GPUs
  void* sdpa_merge_wide_f16 = nullptr;
  void* sdpa_merge_wide_f32 = nullptr;
  void* sdpa_merge_f16 = nullptr;
  void* sdpa_merge_f32 = nullptr;
  void* sdpa_prefill_f16 = nullptr;
  void* sdpa_prefill_f32 = nullptr;
  void* sdpa_prefill_wide_f16 = nullptr;  // for wide GPUs
  void* sdpa_prefill_wide_f32 = nullptr;
  void* gated_delta = nullptr;
};
Kernels& K() {
  static Kernels k;
  return k;
}

bool EnsureKernels(const Api& api, std::string* err) {
  Kernels& k = K();
  std::lock_guard<std::mutex> lock(k.mu);
  if (k.tried) {
    if (!k.ok) *err = "kernels are not available";
    return k.ok;
  }
  k.tried = true;
  auto load = reinterpret_cast<HipModuleLoadDataFn>(
      HipRuntimeSymbol(api, "hipModuleLoadData"));
  auto get = reinterpret_cast<HipModuleGetFunctionFn>(
      HipRuntimeSymbol(api, "hipModuleGetFunction"));
  k.launch = reinterpret_cast<HipModuleLaunchFn>(
      HipRuntimeSymbol(api, "hipModuleLaunchKernel"));
  if (!load || !get || !k.launch) {
    *err = "HIP module API not found";
    return false;
  }
  void* mod = nullptr;
  if (int s = load(&mod, kKvOpsHsaco); s != 0 || !mod) {
    *err = "hipModuleLoadData failed (" + std::to_string(s) + ")";
    return false;
  }
  k.ok = get(&k.update_b2, mod, "kv_update_b2") == 0 &&
         get(&k.update_b4, mod, "kv_update_b4") == 0 &&
         get(&k.sdpa_part, mod, "sdpa_decode_part") == 0 &&
         get(&k.sdpa_part_g4_d256, mod, "sdpa_decode_part_g4_d256") == 0 &&
         get(&k.sdpa_part_w16, mod, "sdpa_decode_part_w16") == 0 &&
         get(&k.sdpa_merge_wide_f16, mod, "sdpa_decode_merge_wide_f16") == 0 &&
         get(&k.sdpa_merge_wide_f32, mod, "sdpa_decode_merge_wide_f32") == 0 &&
         get(&k.sdpa_merge_f16, mod, "sdpa_decode_merge_f16") == 0 &&
         get(&k.sdpa_merge_f32, mod, "sdpa_decode_merge_f32") == 0 &&
         get(&k.sdpa_prefill_f16, mod, "sdpa_prefill_f16") == 0 &&
         get(&k.sdpa_prefill_f32, mod, "sdpa_prefill_f32") == 0 &&
         get(&k.sdpa_prefill_wide_f16, mod, "sdpa_prefill_wide_f16") == 0 &&
         get(&k.sdpa_prefill_wide_f32, mod, "sdpa_prefill_wide_f32") == 0 &&
         get(&k.gated_delta, mod, "gated_delta_128") == 0;
  if (!k.ok) *err = "kernels missing from the embedded code object";
  return k.ok;
}

int OpCopy(void** out, void* in) {
  *out = in;
  return kSuccess;
}
int OpDelete(void*) { return kSuccess; }
int OpRunsOnOffloadTarget(bool* out, void*, char*, size_t) {
  *out = true;
  return kSuccess;
}

int Fail(char* msg, size_t n, const std::string& text) {
  SetOpMessage(msg, n, text.c_str());
  return 1;
}

int UpdateAlias(size_t* out, size_t* out_size, void*, char*, size_t, Handle) {
  out[0] = 0;
  *out_size = 1;
  return kSuccess;
}
int UpdateShape(Handle out, void*, char* msg, size_t msg_size, Handle shapes) {
  size_t n = 0;
  CHandle cache = nullptr;
  if (g_api->shapes_size(&n, shapes) != kSuccess || n != 3)
    return Fail(msg, msg_size,
                "amd_kv_update expects 3 inputs (cache, update, start)");
  if (g_api->shapes_get(&cache, shapes, 0) != kSuccess ||
      g_api->shape_assign_to(out, cache) != kSuccess)
    return 1;
  return kSuccess;
}
int UpdateCompute(Handle out, void*, char* msg, size_t msg_size, Handle ctx,
                  Handle, Handle inputs) {
  const Api& api = *g_api;
  OpArg cache, upd, start;
  if (!GetOpArg(api, inputs, 0, &cache) || !GetOpArg(api, inputs, 1, &upd) ||
      !GetOpArg(api, inputs, 2, &start))
    return Fail(msg, msg_size, "amd_kv_update: cannot read the arguments");
  // Attributes are not serialized with the program, so the slot axis is the one
  // the dims differ in.
  int axis = -1;
  bool ok = cache.type == upd.type && cache.dims.size() == upd.dims.size() &&
            start.elements == 1 && start.type == api.types.k_int32;
  for (size_t i = 0; ok && i < cache.dims.size(); ++i) {
    if (cache.dims[i] == upd.dims[i]) continue;
    ok = axis < 0 && upd.dims[i] < cache.dims[i];
    axis = static_cast<int>(i);
  }
  const bool b2 = cache.type == api.types.k_half,
             b4 = cache.type == api.types.k_float;
  if (!ok || axis < 0 || (!b2 && !b4))
    return Fail(msg, msg_size, "amd_kv_update: unsupported shapes");
  const int rank = static_cast<int>(cache.dims.size()), pad = kMaxRank - rank;
  if (pad < 0 || upd.strides.size() != cache.dims.size() ||
      cache.strides.size() != cache.dims.size())
    return Fail(msg, msg_size, "amd_kv_update: unsupported rank or strides");
  // MIGraphX removes a `contiguous` in front of an operator, so the update is
  // usually a strided view.
  KvLayout layout = {
      {1, 1, 1, 1}, {}, {}, axis + pad, static_cast<int>(cache.dims[axis])};
  for (int i = 0; i < rank; ++i) {
    layout.dims[pad + i] = static_cast<int>(upd.dims[i]);
    layout.upd[pad + i] = static_cast<int>(upd.strides[i]);
    layout.cache[pad + i] = static_cast<int>(cache.strides[i]);
  }
  std::string err;
  void* stream = nullptr;
  if (!EnsureKernels(api, &err))
    return Fail(msg, msg_size, "amd_kv_update: " + err);
  if (api.context_get_queue(&stream, ctx) != kSuccess)
    return Fail(msg, msg_size, "amd_kv_update: no HIP stream");
  void* args[] = {&upd.data, &cache.data, &start.data, &layout};
  constexpr unsigned kGroup = 256;
  const unsigned groups =
      static_cast<unsigned>((upd.elements + kGroup - 1) / kGroup);
  if (int s = K().launch(b2 ? K().update_b2 : K().update_b4, groups, 1, 1,
                         kGroup, 1, 1, 0, stream, args, nullptr);
      s != 0)
    return Fail(
        msg, msg_size,
        "amd_kv_update: hipModuleLaunchKernel failed " + std::to_string(s));
  CHandle result = nullptr;
  if (api.arguments_get(&result, inputs, 0) != kSuccess ||
      api.argument_assign_to(out, result) != kSuccess)
    return 1;
  return kSuccess;
}

int SdpaAlias(size_t* out, size_t* out_size, void*, char*, size_t, Handle) {
  out[0] = 5;
  *out_size = 1;
  return kSuccess;
}
int SdpaShape(Handle out, void*, char* msg, size_t msg_size, Handle shapes) {
  size_t n = 0;
  CHandle y = nullptr;
  if (g_api->shapes_size(&n, shapes) != kSuccess || n != 6)
    return Fail(
        msg, msg_size,
        "amd_sdpa_decode expects 6 inputs (q, k, v, mask, scratch, out)");
  if (g_api->shapes_get(&y, shapes, 5) != kSuccess ||
      g_api->shape_assign_to(out, y) != kSuccess)
    return 1;
  return kSuccess;
}
int SdpaCompute(Handle out, void*, char* msg, size_t msg_size, Handle ctx,
                Handle, Handle inputs) {
  const Api& api = *g_api;
  OpArg q, k, v, mask, scratch, y;
  if (!GetOpArg(api, inputs, 0, &q) || !GetOpArg(api, inputs, 1, &k) ||
      !GetOpArg(api, inputs, 2, &v) || !GetOpArg(api, inputs, 3, &mask) ||
      !GetOpArg(api, inputs, 4, &scratch) || !GetOpArg(api, inputs, 5, &y))
    return Fail(msg, msg_size, "amd_sdpa_decode: cannot read the arguments");
  const bool out_f16 = y.type == api.types.k_half,
             out_f32 = y.type == api.types.k_float;
  if (q.dims.size() != 4 || k.dims.size() != 4 || v.dims.size() != 4 ||
      mask.dims.size() != 4 || y.dims.size() != 4 ||
      q.type != api.types.k_float || k.type != api.types.k_half ||
      v.type != api.types.k_half || mask.type != api.types.k_bool ||
      scratch.type != api.types.k_float || (!out_f16 && !out_f32) ||
      q.strides.size() != 4 || k.strides.size() != 4 || v.strides.size() != 4 ||
      mask.strides.size() != 4 || y.strides.size() != 4 || q.strides[3] != 1 ||
      k.strides[3] != 1 || v.strides[3] != 1 || y.strides[3] != 1)
    return Fail(msg, msg_size, "amd_sdpa_decode: unsupported types or strides");
  const int hq = static_cast<int>(q.dims[1]), hkv = static_cast<int>(k.dims[1]);
  const int S = static_cast<int>(k.dims[2]), D = static_cast<int>(q.dims[3]);
  const int num_blocks =
      (S + kSdpaDecodeBlockSlots - 1) / kSdpaDecodeBlockSlots;
  if (q.dims[0] != 1 || q.dims[2] != 1 || hkv < 1 || hq % hkv != 0 ||
      hq / hkv > 8 || D > 256 || k.dims[0] != 1 || k.dims[3] != q.dims[3] ||
      v.dims[0] != 1 || v.dims[1] != k.dims[1] || v.dims[2] != q.dims[3] ||
      v.dims[3] != k.dims[2] || mask.elements != k.dims[2] ||
      mask.dims[3] != k.dims[2] || y.dims != q.dims ||
      scratch.elements < static_cast<size_t>(hq) * num_blocks * (D + 2))
    return Fail(msg, msg_size, "amd_sdpa_decode: unsupported shapes");
  SdpaParams p{hq,
               hkv,
               S,
               D,
               num_blocks,
               static_cast<int>(q.strides[1]),
               static_cast<int>(k.strides[1]),
               static_cast<int>(k.strides[2]),
               static_cast<int>(v.strides[1]),
               static_cast<int>(v.strides[2]),
               static_cast<int>(mask.strides[3]),
               static_cast<int>(y.strides[1])};
  std::string err;
  void* stream = nullptr;
  if (!EnsureKernels(api, &err))
    return Fail(msg, msg_size, "amd_sdpa_decode: " + err);
  if (api.context_get_queue(&stream, ctx) != kSuccess)
    return Fail(msg, msg_size, "amd_sdpa_decode: no HIP stream");
  void* part_args[] = {&q.data,    &k.data,       &v.data,
                       &mask.data, &scratch.data, &p};
  const bool g4 = D == 256 && hq / hkv == 4;
  const bool wide = g4 && num_blocks <= 256 && WideGpu(api);
  void* part_fn = wide ? K().sdpa_part_w16
                  : g4 ? K().sdpa_part_g4_d256
                       : K().sdpa_part;
  if (int s = K().launch(part_fn, static_cast<unsigned>(num_blocks),
                         static_cast<unsigned>(hkv), 1, wide ? 512 : 256, 1, 1,
                         0, stream, part_args, nullptr);
      s != 0)
    return Fail(msg, msg_size,
                "amd_sdpa_decode: part launch failed " + std::to_string(s));
  void* merge_args[] = {&scratch.data, &y.data, &p};
  void* merge_fn =
      wide ? (out_f16 ? K().sdpa_merge_wide_f16 : K().sdpa_merge_wide_f32)
           : (out_f16 ? K().sdpa_merge_f16 : K().sdpa_merge_f32);
  if (int s = K().launch(merge_fn, static_cast<unsigned>(hq), 1, 1, 256, 1, 1,
                         0, stream, merge_args, nullptr);
      s != 0)
    return Fail(msg, msg_size,
                "amd_sdpa_decode: merge launch failed " + std::to_string(s));
  CHandle result = nullptr;
  if (api.arguments_get(&result, inputs, 5) != kSuccess ||
      api.argument_assign_to(out, result) != kSuccess)
    return 1;
  return kSuccess;
}

// amd_sdpa_prefill(q f32 [1, Hq, T, D], k f16 [1, Hkv, S, D], v f16 [1, Hkv, D,
// S],
//                  mask bool [1, 1, T, S], out [1, Hq, T, D]) -> out. Output
//                  aliases `out`.
int PrefillAlias(size_t* out, size_t* out_size, void*, char*, size_t, Handle) {
  out[0] = 4;
  *out_size = 1;
  return kSuccess;
}
int PrefillShape(Handle out, void*, char* msg, size_t msg_size, Handle shapes) {
  size_t n = 0;
  CHandle y = nullptr;
  if (g_api->shapes_size(&n, shapes) != kSuccess || n != 5)
    return Fail(msg, msg_size,
                "amd_sdpa_prefill expects 5 inputs (q, k, v, mask, out)");
  if (g_api->shapes_get(&y, shapes, 4) != kSuccess ||
      g_api->shape_assign_to(out, y) != kSuccess)
    return 1;
  return kSuccess;
}
int PrefillCompute(Handle out, void*, char* msg, size_t msg_size, Handle ctx,
                   Handle, Handle inputs) {
  const Api& api = *g_api;
  OpArg q, k, v, mask, y;
  if (!GetOpArg(api, inputs, 0, &q) || !GetOpArg(api, inputs, 1, &k) ||
      !GetOpArg(api, inputs, 2, &v) || !GetOpArg(api, inputs, 3, &mask) ||
      !GetOpArg(api, inputs, 4, &y))
    return Fail(msg, msg_size, "amd_sdpa_prefill: cannot read the arguments");
  const bool out_f16 = y.type == api.types.k_half,
             out_f32 = y.type == api.types.k_float;
  if (q.dims.size() != 4 || k.dims.size() != 4 || v.dims.size() != 4 ||
      mask.dims.size() != 4 || y.dims.size() != 4 ||
      q.type != api.types.k_float || k.type != api.types.k_half ||
      v.type != api.types.k_half || mask.type != api.types.k_bool ||
      (!out_f16 && !out_f32) || q.strides.size() != 4 ||
      k.strides.size() != 4 || v.strides.size() != 4 ||
      mask.strides.size() != 4 || y.strides.size() != 4 || q.strides[3] != 1 ||
      k.strides[3] != 1 || v.strides[3] != 1 || y.strides[3] != 1)
    return Fail(msg, msg_size,
                "amd_sdpa_prefill: unsupported types or strides");
  // v is [1, Hkv, D, S]: slots are the innermost dimension (stride 1), D is
  // strides[2].
  const int hq = static_cast<int>(q.dims[1]), hkv = static_cast<int>(k.dims[1]);
  const int T = static_cast<int>(q.dims[2]), D = static_cast<int>(q.dims[3]);
  const int S = static_cast<int>(k.dims[2]);
  if (q.dims[0] != 1 || hkv < 1 || hq % hkv != 0 || hq / hkv > 8 || D != 256 ||
      T < 1 || k.dims[3] != static_cast<size_t>(D) ||
      v.dims[1] != static_cast<size_t>(hkv) ||
      v.dims[2] != static_cast<size_t>(D) ||
      v.dims[3] != static_cast<size_t>(S) || mask.dims[0] != 1 ||
      mask.dims[1] != 1 || mask.dims[2] != static_cast<size_t>(T) ||
      mask.dims[3] != static_cast<size_t>(S) ||
      y.dims[1] != static_cast<size_t>(hq) ||
      y.dims[2] != static_cast<size_t>(T) ||
      y.dims[3] != static_cast<size_t>(D))
    return Fail(msg, msg_size, "amd_sdpa_prefill: unsupported shapes");
  if (S > kSdpaPrefillMaxSlots)
    return Fail(msg, msg_size, "amd_sdpa_prefill: S > 32768");
  const int G = hq / hkv, rows = G * T;
  SdpaPrefillParams p{hq,
                      hkv,
                      T,
                      rows,
                      S,
                      (S + 255) / 256,
                      static_cast<int>(q.strides[1]),
                      static_cast<int>(q.strides[2]),
                      static_cast<int>(k.strides[1]),
                      static_cast<int>(k.strides[2]),
                      static_cast<int>(v.strides[1]),
                      static_cast<int>(v.strides[2]),
                      static_cast<int>(mask.strides[2]),
                      static_cast<int>(mask.strides[3]),
                      static_cast<int>(y.strides[1]),
                      static_cast<int>(y.strides[2])};
  std::string err;
  void* stream = nullptr;
  if (!EnsureKernels(api, &err))
    return Fail(msg, msg_size, "amd_sdpa_prefill: " + err);
  if (api.context_get_queue(&stream, ctx) != kSuccess)
    return Fail(msg, msg_size, "amd_sdpa_prefill: no HIP stream");
  void* args[] = {&q.data, &k.data, &v.data, &mask.data, &y.data, &p};
  const bool wide = S >= 256 && mask.strides[3] == 1 && WideGpu(api);
  void* fn =
      wide ? (out_f16 ? K().sdpa_prefill_wide_f16 : K().sdpa_prefill_wide_f32)
           : (out_f16 ? K().sdpa_prefill_f16 : K().sdpa_prefill_f32);
  const int row_tile = wide ? kPrefillWideRowTile : kPrefillRowTile;
  const unsigned row_tiles =
      static_cast<unsigned>((rows + row_tile - 1) / row_tile);
  if (int s = K().launch(fn, static_cast<unsigned>(hkv), row_tiles, 1, 256, 1,
                         1, 0, stream, args, nullptr);
      s != 0)
    return Fail(msg, msg_size,
                "amd_sdpa_prefill: launch failed " + std::to_string(s));
  CHandle result = nullptr;
  if (api.arguments_get(&result, inputs, 4) != kSuccess ||
      api.argument_assign_to(out, result) != kSuccess)
    return 1;
  return kSuccess;
}

template <size_t kInput>
int AliasInput(size_t* out, size_t* out_size, void*, char*, size_t, Handle) {
  out[0] = kInput;
  *out_size = 1;
  return kSuccess;
}
template <size_t kInput, size_t kCount>
int ShapeOfInput(Handle out, void*, char* msg, size_t msg_size, Handle shapes) {
  size_t n = 0;
  CHandle y = nullptr;
  if (g_api->shapes_size(&n, shapes) != kSuccess || n != kCount)
    return Fail(msg, msg_size, "unexpected number of inputs");
  if (g_api->shapes_get(&y, shapes, kInput) != kSuccess ||
      g_api->shape_assign_to(out, y) != kSuccess)
    return 1;
  return kSuccess;
}
template <size_t kInput>
int ReturnInput(Handle out, Handle inputs) {
  CHandle result = nullptr;
  return g_api->arguments_get(&result, inputs, kInput) == kSuccess &&
                 g_api->argument_assign_to(out, result) == kSuccess
             ? kSuccess
             : 1;
}
int AfterCompute(Handle out, void*, char*, size_t, Handle, Handle,
                 Handle inputs) {
  return ReturnInput<0>(out, inputs);
}
int GatedDeltaCompute(Handle out, void*, char* msg, size_t msg_size, Handle ctx,
                      Handle, Handle inputs) {
  const Api& api = *g_api;
  OpArg a[10];
  for (size_t i = 0; i < 10; ++i) {
    if (!GetOpArg(api, inputs, i, &a[i]) || a[i].type != api.types.k_float ||
        a[i].strides.size() != a[i].dims.size() || a[i].dims.empty() ||
        (i != 6 && a[i].strides.back() != 1))
      return Fail(msg, msg_size,
                  "amd_gated_delta: unsupported argument " + std::to_string(i));
  }
  const OpArg &qkv = a[0], &zba = a[1], &mask = a[6], &state = a[7],
              &state_out = a[8], &y = a[9];
  if (qkv.dims.size() != 3 || zba.dims.size() != 3 || y.dims.size() != 3 ||
      mask.dims.size() != 1 || state.dims.size() != 4 ||
      state_out.dims != state.dims)
    return Fail(msg, msg_size, "amd_gated_delta: unsupported ranks");
  const size_t T = qkv.dims[1], h = state.dims[1], dk = state.dims[2],
               dv = state.dims[3];
  if (qkv.dims[2] <= h * dv || (qkv.dims[2] - h * dv) % 2 != 0)
    return Fail(msg, msg_size, "amd_gated_delta: unsupported qkv width");
  const size_t key = (qkv.dims[2] - h * dv) / 2;
  auto packed = [&](const OpArg& s) {
    return s.strides[2] == dv && s.strides[1] == dk * dv;
  };
  if (dk != 128 || dv != 128 || T < 1 || T > 256 || qkv.dims[0] != 1 ||
      state.dims[0] != 1 || !packed(state) || !packed(state_out) || key < dk ||
      key % dk != 0 || h % (key / dk) != 0 || zba.dims[1] != T ||
      zba.dims[2] != h * dv + 2 * h || y.dims[1] != T || y.dims[2] != h * dv ||
      mask.elements != T || a[2].elements != h || a[3].elements != h ||
      a[4].elements != dv || a[5].elements != 3)
    return Fail(msg, msg_size, "amd_gated_delta: unsupported shapes");
  GdnParams p{static_cast<int>(h),
              static_cast<int>(key / dk),
              static_cast<int>(T),
              static_cast<int>(dk),
              static_cast<int>(dv),
              static_cast<int>(qkv.strides[1]),
              static_cast<int>(zba.strides[1]),
              static_cast<int>(y.strides[1]),
              static_cast<int>(mask.strides[0])};
  std::string err;
  void* stream = nullptr;
  if (!EnsureKernels(api, &err))
    return Fail(msg, msg_size, "amd_gated_delta: " + err);
  if (api.context_get_queue(&stream, ctx) != kSuccess)
    return Fail(msg, msg_size, "amd_gated_delta: no HIP stream");
  void* args[11];
  for (size_t i = 0; i < 10; ++i) args[i] = &a[i].data;
  args[10] = &p;
  if (int s = K().launch(K().gated_delta, static_cast<unsigned>(h), 1, 1, 1024,
                         1, 1, 0, stream, args, nullptr);
      s != 0)
    return Fail(msg, msg_size,
                "amd_gated_delta: launch failed " + std::to_string(s));
  return ReturnInput<9>(out, inputs);
}

bool RegisterOp(const Api& api, const char* obj_type, const char* name,
                void* compute, void* shape, void* alias) {
  Handle op = nullptr;
  if (api.experimental_custom_op_create(&op, reinterpret_cast<void*>(&g_api),
                                        reinterpret_cast<void*>(&OpCopy),
                                        reinterpret_cast<void*>(&OpDelete),
                                        obj_type, name) != kSuccess ||
      !op)
    return false;
  const bool ok =
      api.experimental_custom_op_set_compute(op, compute) == kSuccess &&
      api.experimental_custom_op_set_compute_shape(op, shape) == kSuccess &&
      api.experimental_custom_op_set_output_alias(op, alias) == kSuccess &&
      api.experimental_custom_op_set_runs_on_offload_target(
          op, reinterpret_cast<void*>(&OpRunsOnOffloadTarget)) == kSuccess &&
      api.experimental_custom_op_register(op) == kSuccess;
  api.experimental_custom_op_destroy(op);
  return ok;
}

}  // namespace

bool KvOpsAvailable() { return g_registered.load(); }

bool RegisterKvOps(const Api& api) {
  static std::mutex mu;
  std::lock_guard<std::mutex> lock(mu);
  if (g_registered.load()) return true;
#ifndef AMD_HAS_CUSTOM_KERNELS
  return false;
#endif
  if (!api.experimental_custom_op_create ||
      !api.experimental_custom_op_register ||
      !api.experimental_custom_op_set_compute ||
      !api.experimental_custom_op_set_compute_shape ||
      !api.experimental_custom_op_set_output_alias ||
      !api.experimental_custom_op_set_runs_on_offload_target ||
      !api.experimental_custom_op_destroy || !api.context_get_queue ||
      !api.argument_assign_to || !api.shape_assign_to || !api.shape_lengths ||
      !api.shape_strides || !api.shape_type)
    return false;
  g_api = &api;
  g_registered = RegisterOp(api, "amd_kv_update_op", kKvUpdateOpName,
                            reinterpret_cast<void*>(&UpdateCompute),
                            reinterpret_cast<void*>(&UpdateShape),
                            reinterpret_cast<void*>(&UpdateAlias)) &&
                 RegisterOp(api, "amd_sdpa_decode_op", kSdpaDecodeOpName,
                            reinterpret_cast<void*>(&SdpaCompute),
                            reinterpret_cast<void*>(&SdpaShape),
                            reinterpret_cast<void*>(&SdpaAlias)) &&
                 RegisterOp(api, "amd_sdpa_prefill_op", kSdpaPrefillOpName,
                            reinterpret_cast<void*>(&PrefillCompute),
                            reinterpret_cast<void*>(&PrefillShape),
                            reinterpret_cast<void*>(&PrefillAlias)) &&
                 RegisterOp(api, "amd_gated_delta_op", kGatedDeltaOpName,
                            reinterpret_cast<void*>(&GatedDeltaCompute),
                            reinterpret_cast<void*>(&ShapeOfInput<9, 10>),
                            reinterpret_cast<void*>(&AliasInput<9>)) &&
                 RegisterOp(api, "amd_after_op", kAfterOpName,
                            reinterpret_cast<void*>(&AfterCompute),
                            reinterpret_cast<void*>(&ShapeOfInput<0, 2>),
                            reinterpret_cast<void*>(&AliasInput<0>));
  return g_registered.load();
}

bool PrepareKvOpsKernels(const Api& api, std::string* error) {
  std::string err;
  const bool ok = EnsureKernels(api, &err);
  if (!ok && error) *error = err;
  return ok;
}

}  // namespace amd::mgx
