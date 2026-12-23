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

// libLiteRtDispatch_AMD.so: runs MIGraphX programs produced by
// libLiteRtCompilerPlugin_AMD.so. Mirrors the TensorRT-based vendors/nvidia
// dispatch: the plugin builds and compiles the engine, this library loads it
// (serialized bytecode or live JIT handle) and executes it.

#include <dlfcn.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "litert/c/internal/litert_abi_header.h"
#include "litert/c/internal/litert_custom_tensor_buffer_handlers_def.h"
#include "litert/c/internal/litert_logging.h"
#include "litert/c/internal/litert_logging_helper_with_runtime_context.h"
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_custom_tensor_buffer.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/vendors/amd/amd_buffer_type.h"
#include "litert/vendors/amd/amd_bytecode.h"
#include "litert/vendors/amd/amd_common.h"
#include "litert/vendors/amd/amd_int4_gemv_op.h"
#include "litert/vendors/amd/amd_kv_ops.h"
#include "litert/vendors/amd/migraphx_api.h"
#include "litert/vendors/c/litert_dispatch.h"
#include "litert/vendors/c/litert_dispatch_api.h"

struct LiteRtDispatchDeviceContextT {
  struct Buffer {
    LiteRtTensorBuffer buffer = nullptr;
    void* device_ptr =
        nullptr;  // HIP device buffers: the memory a program can use directly
    size_t device_bytes = 0;
  };
  const LiteRtRuntimeContext* runtime_context = nullptr;
  uint64_t next_handle = 1;
  std::unordered_map<LiteRtTensorBufferHandle, Buffer> buffers;
};

namespace amd::dev {

enum CopyKind {
  kHostToDevice = 1,
  kDeviceToHost = 2,
  kDeviceToDevice = 3
};  // hipMemcpyKind

// Memory the MIGraphX programs read and write (they are compiled with
// offload_copy off): host memory for the "ref" target, HIP device memory for
// "gpu".
class Device {
 public:
  virtual ~Device() = default;
  virtual bool IsHip() const = 0;
  virtual void* Alloc(size_t bytes) = 0;
  virtual void Free(void* p) = 0;
  virtual bool Copy(void* dst, const void* src, size_t bytes,
                    CopyKind kind) = 0;
  virtual bool Clear(void* p, size_t bytes) = 0;
  // Waits for all work on the device.
  virtual bool Sync() = 0;

  // Host memory for copies to and from the device; pinned (page-locked) when
  // the device has it.
  virtual void* AllocHost(size_t bytes, bool* pinned) {
    *pinned = false;
    return std::malloc(bytes ? bytes : 1);
  }
  virtual void FreeHost(void* p, bool) { std::free(p); }

  // Stream-ordered work. CreateStream returns nullptr when the device has no
  // streams (the host device, or a HIP runtime without the entry points);
  // callers then use the calls above.
  virtual void* CreateStream() { return nullptr; }
  virtual void DestroyStream(void*) {}
  virtual bool CopyAsync(void*, const void*, size_t, CopyKind, void*) {
    return false;
  }
  virtual bool SyncStream(void*) { return false; }

  // Stream capture: the work queued on `stream` between BeginCapture and
  // EndCapture is recorded, not run; EndCapture instantiates it as an
  // executable graph (*exec) that LaunchGraph runs on a stream. False from
  // GraphsAvailable when the HIP runtime lacks the entry points.
  virtual bool GraphsAvailable() const { return false; }
  virtual bool BeginCapture(void*) { return false; }
  virtual bool EndCapture(void*, void**) { return false; }
  virtual bool LaunchGraph(void*, void*) { return false; }
  virtual void DestroyGraph(void*) {}
};

class HostDevice final : public Device {
 public:
  bool IsHip() const override { return false; }
  void* Alloc(size_t bytes) override { return std::malloc(bytes ? bytes : 1); }
  void Free(void* p) override { std::free(p); }
  bool Copy(void* dst, const void* src, size_t bytes, CopyKind) override {
    std::memcpy(dst, src, bytes);
    return true;
  }
  bool Clear(void* p, size_t bytes) override {
    std::memset(p, 0, bytes);
    return true;
  }
  bool Sync() override { return true; }
};

// HIP is reached through the library MIGraphX already loaded, so both use the
// same runtime.
void* HipSymbol(const mgx::Api& api, const char* name) {
  if (api.handle) {
    if (void* s = dlsym(api.handle, name)) return s;
  }
  if (void* s = dlsym(RTLD_DEFAULT, name)) return s;
  static void* lib = [] {
    if (const char* env = GetEnv("LITERT_AMD_DISPATCH_HIP_LIB"); env && *env)
      return dlopen(env, RTLD_NOW | RTLD_GLOBAL);
    for (const char* n : {"libamdhip64.so", "libamdhip64.so.7",
                          "libamdhip64.so.6", "/opt/rocm/lib/libamdhip64.so"}) {
      if (void* h = dlopen(n, RTLD_NOW | RTLD_GLOBAL)) return h;
    }
    return static_cast<void*>(nullptr);
  }();
  return lib ? dlsym(lib, name) : nullptr;
}

class HipDevice final : public Device {
 public:
  static std::unique_ptr<HipDevice> Create(const mgx::Api& api) {
    std::unique_ptr<HipDevice> d(new HipDevice());
    d->malloc_ = reinterpret_cast<MallocFn>(HipSymbol(api, "hipMalloc"));
    d->free_ = reinterpret_cast<FreeFn>(HipSymbol(api, "hipFree"));
    d->memcpy_ = reinterpret_cast<MemcpyFn>(HipSymbol(api, "hipMemcpy"));
    d->sync_ = reinterpret_cast<SyncFn>(HipSymbol(api, "hipDeviceSynchronize"));
    if (!d->malloc_ || !d->free_ || !d->memcpy_ || !d->sync_) return nullptr;
    // The optional entry points are looked up only in the library that provides
    // hipMalloc, so a missing one never loads a second HIP runtime.
    Dl_info info{};
    void* lib = nullptr;
    if (dladdr(reinterpret_cast<void*>(d->malloc_), &info) && info.dli_fname) {
      lib = dlopen(info.dli_fname, RTLD_NOW | RTLD_NOLOAD);
    }
    auto optional = [lib](const char* name) {
      return lib ? dlsym(lib, name) : nullptr;
    };
    d->memset_ = reinterpret_cast<MemsetFn>(optional("hipMemset"));
    d->host_malloc_ = reinterpret_cast<HostMallocFn>(optional("hipHostMalloc"));
    d->host_free_ = reinterpret_cast<FreeFn>(optional("hipHostFree"));
    if (!d->host_free_) d->host_malloc_ = nullptr;
    d->stream_create_flags_ = reinterpret_cast<StreamCreateFlagsFn>(
        optional("hipStreamCreateWithFlags"));
    d->stream_create_ =
        reinterpret_cast<StreamCreateFn>(optional("hipStreamCreate"));
    d->stream_destroy_ = reinterpret_cast<FreeFn>(optional("hipStreamDestroy"));
    d->memcpy_async_ =
        reinterpret_cast<MemcpyAsyncFn>(optional("hipMemcpyAsync"));
    d->stream_sync_ =
        reinterpret_cast<FreeFn>(optional("hipStreamSynchronize"));
    d->begin_capture_ =
        reinterpret_cast<BeginCaptureFn>(optional("hipStreamBeginCapture"));
    d->end_capture_ =
        reinterpret_cast<EndCaptureFn>(optional("hipStreamEndCapture"));
    d->graph_instantiate_ = reinterpret_cast<GraphInstantiateFn>(
        optional("hipGraphInstantiateWithFlags"));
    d->graph_launch_ =
        reinterpret_cast<GraphLaunchFn>(optional("hipGraphLaunch"));
    d->graph_destroy_ = reinterpret_cast<FreeFn>(optional("hipGraphDestroy"));
    d->graph_exec_destroy_ =
        reinterpret_cast<FreeFn>(optional("hipGraphExecDestroy"));
    return d;
  }

  bool GraphsAvailable() const override {
    return begin_capture_ && end_capture_ && graph_instantiate_ &&
           graph_launch_ && graph_destroy_ && graph_exec_destroy_;
  }
  // hipStreamCaptureModeRelaxed: allocations during the capture are allowed.
  bool BeginCapture(void* stream) override {
    return begin_capture_(stream, kCaptureModeRelaxed) == 0;
  }
  bool EndCapture(void* stream, void** exec) override {
    *exec = nullptr;
    void* graph = nullptr;
    // Always ends the capture, so the stream is usable again on failure.
    if (end_capture_(stream, &graph) != 0 || !graph) return false;
    const bool ok = graph_instantiate_(exec, graph, 0) == 0 && *exec;
    graph_destroy_(graph);
    return ok;
  }
  bool LaunchGraph(void* exec, void* stream) override {
    return graph_launch_(exec, stream) == 0;
  }
  void DestroyGraph(void* exec) override {
    if (exec) graph_exec_destroy_(exec);
  }

  bool IsHip() const override { return true; }
  void* Alloc(size_t bytes) override {
    void* p = nullptr;
    return malloc_(&p, bytes ? bytes : 1) == 0 ? p : nullptr;
  }
  void Free(void* p) override { free_(p); }
  bool Copy(void* dst, const void* src, size_t bytes, CopyKind kind) override {
    return memcpy_(dst, src, bytes, kind) == 0;
  }
  bool Clear(void* p, size_t bytes) override {
    if (memset_) return memset_(p, 0, bytes) == 0 && Sync();
    const std::vector<char> zeros(bytes);
    return Copy(p, zeros.data(), bytes, kHostToDevice);
  }
  // MIGraphX launches asynchronously, so results are only valid after this.
  bool Sync() override { return sync_() == 0; }

  void* AllocHost(size_t bytes, bool* pinned) override {
    void* p = nullptr;
    if (host_malloc_ && host_malloc_(&p, bytes ? bytes : 1, 0) == 0 && p) {
      *pinned = true;
      return p;
    }
    return Device::AllocHost(bytes, pinned);
  }
  void FreeHost(void* p, bool pinned) override {
    if (pinned)
      host_free_(p);
    else
      std::free(p);
  }

  void* CreateStream() override {
    if (!memcpy_async_ || !stream_sync_ || !stream_destroy_) return nullptr;
    void* s = nullptr;
    if (stream_create_flags_ &&
        stream_create_flags_(&s, kStreamNonBlocking) == 0 && s)
      return s;
    s = nullptr;
    if (stream_create_ && stream_create_(&s) == 0 && s) return s;
    return nullptr;
  }
  void DestroyStream(void* s) override { stream_destroy_(s); }
  bool CopyAsync(void* dst, const void* src, size_t bytes, CopyKind kind,
                 void* stream) override {
    return memcpy_async_(dst, src, bytes, kind, stream) == 0;
  }
  bool SyncStream(void* stream) override { return stream_sync_(stream) == 0; }

 private:
  using MallocFn = int (*)(void**, size_t);
  using FreeFn =
      int (*)(void*);  // also hipStreamDestroy / hipStreamSynchronize
  using MemcpyFn = int (*)(void*, const void*, size_t, int);
  using MemsetFn = int (*)(void*, int, size_t);
  using SyncFn = int (*)();
  using HostMallocFn = int (*)(void**, size_t, unsigned);
  using StreamCreateFlagsFn = int (*)(void**, unsigned);
  using StreamCreateFn = int (*)(void**);
  using MemcpyAsyncFn = int (*)(void*, const void*, size_t, int, void*);
  using BeginCaptureFn = int (*)(void*, int);
  using EndCaptureFn = int (*)(void*, void**);
  using GraphInstantiateFn = int (*)(void**, void*, unsigned long long);
  using GraphLaunchFn = int (*)(void*, void*);
  static constexpr unsigned kStreamNonBlocking = 1;  // hipStreamNonBlocking
  static constexpr int kCaptureModeRelaxed = 2;  // hipStreamCaptureModeRelaxed
  BeginCaptureFn begin_capture_ = nullptr;
  EndCaptureFn end_capture_ = nullptr;
  GraphInstantiateFn graph_instantiate_ = nullptr;
  GraphLaunchFn graph_launch_ = nullptr;
  FreeFn graph_destroy_ = nullptr;
  FreeFn graph_exec_destroy_ = nullptr;
  MallocFn malloc_ = nullptr;
  FreeFn free_ = nullptr;
  MemcpyFn memcpy_ = nullptr;
  SyncFn sync_ = nullptr;
  MemsetFn memset_ = nullptr;
  HostMallocFn host_malloc_ = nullptr;
  FreeFn host_free_ = nullptr;
  StreamCreateFlagsFn stream_create_flags_ = nullptr;
  StreamCreateFn stream_create_ = nullptr;
  FreeFn stream_destroy_ = nullptr;
  MemcpyAsyncFn memcpy_async_ = nullptr;
  FreeFn stream_sync_ = nullptr;
};

// nullptr if the target needs HIP and it cannot be found.
Device* GetDevice(const mgx::Api& api, std::string_view target) {
  static HostDevice host;
  if (target != "gpu") return &host;
  static const std::unique_ptr<HipDevice> hip = HipDevice::Create(api);
  return hip.get();
}

// The device of the HIP tensor buffers; nullptr without MIGraphX or HIP.
Device* HipBufferDevice() {
  const mgx::Api* api = mgx::GetApi();
  return api ? GetDevice(*api, "gpu") : nullptr;
}

// The weights of one module resident on a device. Every invocation context of
// the module shares one set, so a weight used by the prefill and the decode
// program is uploaded once.
class WeightSet {
 public:
  static std::shared_ptr<WeightSet> Acquire(Device* device,
                                            std::string_view target,
                                            const DecodedModule& module) {
    static std::mutex mutex;
    static std::map<std::tuple<uint64_t, uint64_t, size_t, std::string>,
                    std::weak_ptr<WeightSet>>
        sets;
    const auto key = std::make_tuple(
        module.id[0], module.id[1], module.weights.size(), std::string(target));
    std::lock_guard<std::mutex> lock(mutex);
    if (auto it = sets.find(key); it != sets.end()) {
      if (auto live = it->second.lock()) return live;
    }
    std::shared_ptr<WeightSet> set(new WeightSet(device));
    if (!set->Upload(module)) return nullptr;
    sets[key] = set;
    return set;
  }

  ~WeightSet() {
    for (void* p : pointers_) {
      if (p) device_->Free(p);
    }
  }

  const void* Pointer(uint32_t i) const { return pointers_[i]; }
  size_t Size(uint32_t i) const { return sizes_[i]; }

 private:
  explicit WeightSet(Device* device) : device_(device) {}

  bool Upload(const DecodedModule& module) {
    for (std::string_view w : module.weights) {
      void* p = device_->Alloc(w.size());
      pointers_.push_back(p);
      sizes_.push_back(w.size());
      if (!p || (!w.empty() &&
                 !device_->Copy(p, w.data(), w.size(), kHostToDevice))) {
        AMD_LOG("cannot upload a %zu byte weight", w.size());
        return false;
      }
    }
    return true;
  }

  Device* device_;
  std::vector<void*> pointers_;
  std::vector<size_t> sizes_;
};

// Host memory from Device::AllocHost and whether it is pinned.
struct HostBuffer {
  void* ptr = nullptr;
  bool pinned = false;
};

}  // namespace amd::dev

struct LiteRtDispatchInvocationContextT {
  // One program parameter that is bound at run time: an input ("in<i>") or an
  // output parameter the "gpu" target asks for ("main:#output_...").
  struct Param {
    std::string name;
    amd::mgx::CHandle shape = nullptr;  // owned by param_shapes
    size_t bytes = 0;
    void* staging =
        nullptr;            // device memory used when no device buffer is bound
    void* bound = nullptr;  // what the parameter points to now
    amd::mgx::Owned argument;
  };

  const LiteRtRuntimeContext* runtime_context = nullptr;
  LiteRtDispatchDeviceContext device_context = nullptr;
  const amd::mgx::Api* api = nullptr;
  amd::dev::Device* device = nullptr;
  amd::mgx::Owned owned_program;  // AOT: loaded from the module
  amd::mgx::Handle program =
      nullptr;  // owned_program, or the plugin's JIT program
  std::mutex* run_mutex = nullptr;  // set for shared JIT programs
  std::shared_ptr<amd::dev::WeightSet> weights;
  amd::mgx::Owned param_shapes;  // keeps the parameter shapes alive
  amd::mgx::Owned params;        // every program parameter
  std::vector<amd::mgx::Owned>
      arguments;                     // keeps the weight argument handles alive
  std::vector<Param> input_params;   // by input index
  std::vector<Param> output_params;  // "main:#output_..." parameters
  // The output parameter each output is written to, learnt from the results of
  // the first run; -1 when it is none of them.
  std::vector<int> output_param_of;
  // The input an output aliases (a KV cache the program updates in place), or
  // -1. Also learnt from the first run.
  std::vector<int> output_input_of;
  bool outputs_mapped = false;
  std::vector<size_t> output_bytes;
  void* stream = nullptr;  // non-blocking HIP stream of the asynchronous path;
                           // nullptr = synchronous
  int prof_id = 0;
  int num_inputs = 0;
  int num_outputs = 0;
  std::vector<LiteRtTensorBufferHandle> inputs;
  std::vector<LiteRtTensorBufferHandle> outputs;
  // LITERT_AMD_HIP_GRAPH=1: the program run, captured once per set of bound
  // buffer addresses (the KV caches alternate between two sets) and replayed.
  std::map<std::vector<void*>, void*> graphs;
  bool graph_failed = false;

  ~LiteRtDispatchInvocationContextT() {
    if (!device) return;
    if (stream) {
      device->SyncStream(stream);
      device->DestroyStream(stream);
    }
    for (auto& g : graphs) device->DestroyGraph(g.second);
    for (auto* group : {&input_params, &output_params}) {
      for (Param& p : *group) {
        if (p.staging) device->Free(p.staging);
      }
    }
  }
};

namespace {

using amd::mgx::kSuccess;
using amd::mgx::Owned;
using Param = LiteRtDispatchInvocationContextT::Param;
using RegisteredBuffer = LiteRtDispatchDeviceContextT::Buffer;

constexpr char kBuildId[] = "amd-migraphx-dispatch-0.2.0";
constexpr size_t kBufferAlignment = 64;

// The C ABI must not leak C++ exceptions (only std::bad_alloc is realistic
// here).
template <class F>
LiteRtStatus Guard(F&& f) {
  try {
    return f();
  } catch (...) {
    return kLiteRtStatusErrorRuntimeFailure;
  }
}

bool EnvFlag(const char* name, bool fallback) {
  const char* e = amd::GetEnv(name);
  if (!e || !*e) return fallback;
  return *e != '0';
}

// Locks each buffer once for the whole run, with the union of the modes it is
// needed in: a buffer that is both an input and an output (a KV cache used in
// place) is locked read-write, as LiteRT does not allow a second lock. Unlocks
// on all exit paths.
class HostLocks {
 public:
  explicit HostLocks(const LiteRtRuntimeContext* rc) : rc_(rc) {}
  ~HostLocks() { Release(); }
  // Returns the index for Address().
  size_t Want(LiteRtTensorBuffer buffer, bool read, bool write) {
    for (size_t i = 0; i < entries_.size(); ++i) {
      if (entries_[i].buffer == buffer) {
        entries_[i].read |= read;
        entries_[i].write |= write;
        return i;
      }
    }
    entries_.push_back({buffer, nullptr, read, write, false});
    return entries_.size() - 1;
  }
  LiteRtStatus LockAll() {
    for (Entry& e : entries_) {
      const LiteRtTensorBufferLockMode mode =
          e.read && e.write ? kLiteRtTensorBufferLockModeReadWrite
          : e.read          ? kLiteRtTensorBufferLockModeRead
                            : kLiteRtTensorBufferLockModeWrite;
      if (LiteRtStatus s = rc_->lock_tensor_buffer(e.buffer, &e.addr, mode);
          s != kLiteRtStatusOk)
        return s;
      e.locked = true;
    }
    return kLiteRtStatusOk;
  }
  void* Address(size_t i) const { return entries_[i].addr; }
  void Release() {
    for (Entry& e : entries_) {
      if (e.locked) rc_->unlock_tensor_buffer(e.buffer);
      e.locked = false;
    }
  }

 private:
  struct Entry {
    LiteRtTensorBuffer buffer;
    void* addr;
    bool read, write, locked;
  };
  const LiteRtRuntimeContext* rc_;
  std::vector<Entry> entries_;
};

// Waits for the stream on early returns, so no queued copy still uses a buffer
// being unlocked.
class StreamDrain {
 public:
  StreamDrain(amd::dev::Device* device, void* stream)
      : device_(device), stream_(stream) {}
  ~StreamDrain() {
    if (stream_) device_->SyncStream(stream_);
  }
  void Disarm() { stream_ = nullptr; }

 private:
  amd::dev::Device* device_;
  void* stream_;
};

// ---- HIP device tensor buffers (amd::kHipTensorBufferType) ----
//
// LiteRT creates, locks and destroys buffers of this type through the handlers
// below, which it gets from the second interface of this library
// (kLiteRtInterfaceCustomTensorBufferHandlers). Dispatch binds their device
// memory to the programs without a copy.

struct HipBufferInfo
    : HwMemoryInfo {  // memory_handle and raw_handle are the device pointer
  size_t bytes = 0;   // device allocation
  size_t packed_bytes = 0;  // tensor contents
  bool owns_memory = false;
  // Host copy for lock/unlock, allocated on the first lock.
  amd::dev::HostBuffer cache;
  bool locked = false;
  LiteRtTensorBufferLockMode lock_mode = kLiteRtTensorBufferLockModeRead;
};

size_t CopyBytes(const HipBufferInfo& info) {
  return std::min(info.bytes, info.packed_bytes);
}

LiteRtStatus NewHipBufferInfo(void* ptr, size_t bytes, size_t packed_bytes,
                              bool owns, HwMemoryInfoPtr* out) {
  auto* info = new (std::nothrow) HipBufferInfo();
  if (!info) return kLiteRtStatusErrorMemoryAllocationFailure;
  info->memory_handle = ptr;
  info->raw_handle = ptr;
  info->bytes = bytes;
  info->packed_bytes = packed_bytes ? packed_bytes : bytes;
  info->owns_memory = owns;
  *out = info;
  return kLiteRtStatusOk;
}

LiteRtStatus CreateHipBuffer(LiteRtGpuDeviceId, LiteRtGpuQueueId,
                             const LiteRtRankedTensorType*,
                             LiteRtTensorBufferType type, size_t bytes,
                             size_t packed_bytes, HwMemoryInfoPtr* out) {
  if (!out || type != amd::kHipTensorBufferType)
    return kLiteRtStatusErrorInvalidArgument;
  if (bytes == 0) bytes = packed_bytes;
  if (bytes == 0) return kLiteRtStatusErrorInvalidArgument;
  amd::dev::Device* device = amd::dev::HipBufferDevice();
  if (!device) {
    AMD_LOG("HIP tensor buffer: the HIP runtime is not available");
    return kLiteRtStatusErrorRuntimeFailure;
  }
  void* ptr = device->Alloc(bytes);
  if (!ptr) return kLiteRtStatusErrorMemoryAllocationFailure;
  const LiteRtStatus s =
      NewHipBufferInfo(ptr, bytes, packed_bytes, /*owns=*/true, out);
  if (s != kLiteRtStatusOk) device->Free(ptr);
  return s;
}

// Wraps device memory the application owns; it is not freed here.
LiteRtStatus ImportHipBuffer(LiteRtGpuDeviceId, LiteRtGpuQueueId,
                             const LiteRtRankedTensorType*,
                             LiteRtTensorBufferType type, HwMemoryHandle handle,
                             size_t bytes, size_t packed_bytes,
                             HwMemoryInfoPtr* out) {
  if (!out || !handle || type != amd::kHipTensorBufferType)
    return kLiteRtStatusErrorInvalidArgument;
  if (bytes == 0) bytes = packed_bytes;
  if (bytes == 0 || !amd::dev::HipBufferDevice())
    return kLiteRtStatusErrorInvalidArgument;
  return NewHipBufferInfo(handle, bytes, packed_bytes, /*owns=*/false, out);
}

LiteRtStatus DestroyHipBuffer(HwMemoryInfoPtr hw) {
  auto* info = static_cast<HipBufferInfo*>(hw);
  if (!info) return kLiteRtStatusOk;
  if (amd::dev::Device* device = amd::dev::HipBufferDevice()) {
    if (info->cache.ptr) device->FreeHost(info->cache.ptr, info->cache.pinned);
    if (info->owns_memory && info->memory_handle)
      device->Free(info->memory_handle);
  }
  delete info;
  return kLiteRtStatusOk;
}

// The device memory cannot be mapped, so the CPU gets a host copy: filled from
// the device for the read modes, written back by unlock for the write modes.
// Every invoke ends with its stream synchronized, so the device memory is
// current here.
LiteRtStatus LockHipBuffer(HwMemoryInfoPtr hw, LiteRtTensorBufferLockMode mode,
                           void** host) {
  auto* info = static_cast<HipBufferInfo*>(hw);
  amd::dev::Device* device = amd::dev::HipBufferDevice();
  if (!info || !host || !device) return kLiteRtStatusErrorInvalidArgument;
  if (info->locked) return kLiteRtStatusErrorRuntimeFailure;
  if (!info->cache.ptr) {
    info->cache.ptr = device->AllocHost(CopyBytes(*info), &info->cache.pinned);
    if (!info->cache.ptr) return kLiteRtStatusErrorMemoryAllocationFailure;
  }
  if ((mode == kLiteRtTensorBufferLockModeRead ||
       mode == kLiteRtTensorBufferLockModeReadWrite) &&
      !device->Copy(info->cache.ptr, info->memory_handle, CopyBytes(*info),
                    amd::dev::kDeviceToHost)) {
    return kLiteRtStatusErrorRuntimeFailure;
  }
  info->lock_mode = mode;
  info->locked = true;
  *host = info->cache.ptr;
  return kLiteRtStatusOk;
}

LiteRtStatus UnlockHipBuffer(HwMemoryInfoPtr hw) {
  auto* info = static_cast<HipBufferInfo*>(hw);
  amd::dev::Device* device = amd::dev::HipBufferDevice();
  if (!info || !device || !info->locked)
    return kLiteRtStatusErrorInvalidArgument;
  info->locked = false;
  if (info->lock_mode == kLiteRtTensorBufferLockModeWrite ||
      info->lock_mode == kLiteRtTensorBufferLockModeReadWrite) {
    // Synchronized so that work on the non-blocking invoke streams sees the
    // data.
    if (!device->Copy(info->memory_handle, info->cache.ptr, CopyBytes(*info),
                      amd::dev::kHostToDevice) ||
        !device->Sync()) {
      return kLiteRtStatusErrorRuntimeFailure;
    }
  }
  return kLiteRtStatusOk;
}

LiteRtStatus ClearHipBuffer(HwMemoryInfoPtr hw) {
  auto* info = static_cast<HipBufferInfo*>(hw);
  amd::dev::Device* device = amd::dev::HipBufferDevice();
  if (!info || !device) return kLiteRtStatusErrorInvalidArgument;
  return device->Clear(info->memory_handle, info->bytes)
             ? kLiteRtStatusOk
             : kLiteRtStatusErrorRuntimeFailure;
}

const LiteRtCustomTensorBufferHandlersDef_V1 kHipBufferHandlers = {
    .abi_header =
        {
            .struct_size = sizeof(LiteRtCustomTensorBufferHandlersDef_V1),
            .major_version = 1,
            .minor_version = 0,
            .reserved = 0,
        },
    .create_func = CreateHipBuffer,
    .destroy_func = DestroyHipBuffer,
    .lock_func = LockHipBuffer,
    .unlock_func = UnlockHipBuffer,
    .clear_func = ClearHipBuffer,
    .import_func = ImportHipBuffer,
    // Buffers live on the current HIP device (HIP_VISIBLE_DEVICES), not one
    // LiteRT passes in.
    .device_tag = kLiteRtEnvOptionTagNull,
    .queue_tag = kLiteRtEnvOptionTagNull,
    .num_supported_buffer_types = 1,
    .supported_buffer_types = {amd::kHipTensorBufferType},
};

// ---- Dispatch interface ----

LiteRtStatus AmdInitialize(const LiteRtRuntimeContext* runtime_context,
                           LiteRtEnvironment environment, LiteRtOptions) {
  // Take the host's minimum log severity; a host without the option keeps the
  // default.
  LiteRtEnvironmentOptions env_options = nullptr;
  if (LITERT_ABI_HAS_API(runtime_context, 1, get_environment_options) &&
      LITERT_ABI_HAS_API(runtime_context, 1, get_environment_options_value) &&
      runtime_context->get_environment_options(environment, &env_options) ==
          kLiteRtStatusOk) {
    LiteRtPropagateMinLoggerSeverityWithRuntimeContext(runtime_context,
                                                       env_options);
  }
  if (!amd::mgx::GetApi()) {
    AMD_LOG("MIGraphX unavailable: %s", amd::mgx::ApiError().c_str());
    return kLiteRtStatusErrorRuntimeFailure;
  }
  return kLiteRtStatusOk;
}

LiteRtStatus AmdGetVendorId(const char** vendor_id) {
  if (!vendor_id) return kLiteRtStatusErrorInvalidArgument;
  *vendor_id = amd::kVendorId;
  return kLiteRtStatusOk;
}

LiteRtStatus AmdGetBuildId(const char** build_id) {
  if (!build_id) return kLiteRtStatusErrorInvalidArgument;
  *build_id = kBuildId;
  return kLiteRtStatusOk;
}

LiteRtStatus AmdGetCapabilities(int* capabilities) {
  if (!capabilities) return kLiteRtStatusErrorInvalidArgument;
  *capabilities = kLiteRtDispatchCapabilitiesBasic;
  return kLiteRtStatusOk;
}

LiteRtStatus AmdCheckRuntimeCompatibility(LiteRtApiVersion,
                                          LiteRtEnvironmentOptions,
                                          LiteRtOptions) {
  return amd::mgx::GetApi() ? kLiteRtStatusOk
                            : kLiteRtStatusErrorRuntimeFailure;
}

LiteRtStatus AmdDeviceContextCreate(
    const LiteRtRuntimeContext* runtime_context, LiteRtOptions,
    LiteRtDispatchDeviceContext* device_context) {
  if (!runtime_context || !device_context)
    return kLiteRtStatusErrorInvalidArgument;
  auto* ctx = new (std::nothrow) LiteRtDispatchDeviceContextT();
  if (!ctx) return kLiteRtStatusErrorMemoryAllocationFailure;
  ctx->runtime_context = runtime_context;
  *device_context = ctx;
  return kLiteRtStatusOk;
}

LiteRtStatus AmdDeviceContextDestroy(
    LiteRtDispatchDeviceContext device_context) {
  delete device_context;
  return kLiteRtStatusOk;
}

LiteRtStatus CreateRequirements(const LiteRtDispatchInvocationContextT& inv,
                                const LiteRtRankedTensorType* tensor_type,
                                LiteRtTensorBufferRequirements* out) {
  const LiteRtRuntimeContext* rc = inv.runtime_context;
  if (!rc || !tensor_type || !out) return kLiteRtStatusErrorInvalidArgument;
  size_t bytes = 0;
  if (!amd::PackedByteSize(*tensor_type, &bytes))
    return kLiteRtStatusErrorUnsupported;
  // "gpu" programs read and write device memory: a HIP device buffer is used
  // without a copy, and host memory is copied by invoke.
  // LITERT_AMD_DISPATCH_HIP_BUFFERS=0 offers host memory only.
  static const bool hip_buffers =
      EnvFlag("LITERT_AMD_DISPATCH_HIP_BUFFERS", true);
  static constexpr LiteRtTensorBufferType kHipFirst[] = {
      amd::kHipTensorBufferType, kLiteRtTensorBufferTypeHostMemory};
  static constexpr LiteRtTensorBufferType kHostOnly[] = {
      kLiteRtTensorBufferTypeHostMemory};
  const bool hip = hip_buffers && inv.device && inv.device->IsHip();
  const LiteRtTensorBufferType* types = hip ? kHipFirst : kHostOnly;
  const int n = hip ? 2 : 1;
  if (LITERT_ABI_HAS_API(rc, /*req_major=*/1,
                         create_tensor_buffer_requirements_with_alignment)) {
    return rc->create_tensor_buffer_requirements_with_alignment(
        n, types, bytes, /*num_strides=*/0, /*strides=*/nullptr,
        kBufferAlignment, out);
  }
  return rc->create_tensor_buffer_requirements(n, types, bytes, 0, nullptr,
                                               out);
}

LiteRtStatus AmdGetInputRequirements(
    LiteRtDispatchInvocationContext inv, int,
    const LiteRtRankedTensorType* tensor_type,
    LiteRtTensorBufferRequirements* requirements) {
  if (!inv) return kLiteRtStatusErrorInvalidArgument;
  return CreateRequirements(*inv, tensor_type, requirements);
}

LiteRtStatus AmdGetOutputRequirements(
    LiteRtDispatchInvocationContext inv, int,
    const LiteRtRankedTensorType* tensor_type,
    LiteRtTensorBufferRequirements* requirements) {
  if (!inv) return kLiteRtStatusErrorInvalidArgument;
  return CreateRequirements(*inv, tensor_type, requirements);
}

// Finds the device memory of a HIP tensor buffer (which may be a view into a
// larger allocation).
LiteRtStatus ResolveHipBuffer(const LiteRtRuntimeContext* rc,
                              RegisteredBuffer* record) {
  if (!LITERT_ABI_HAS_API(rc, 1,
                          get_tensor_buffer_custom_tensor_buffer_handle) ||
      !LITERT_ABI_HAS_API(rc, 1, get_tensor_buffer_size) ||
      !LITERT_ABI_HAS_API(rc, 1, get_tensor_buffer_offset)) {
    return kLiteRtStatusErrorUnsupported;
  }
  HwMemoryHandle allocation = nullptr;
  size_t allocation_bytes = 0, offset = 0, packed = 0;
  if (rc->get_tensor_buffer_custom_tensor_buffer_handle(
          record->buffer, &allocation) != kLiteRtStatusOk ||
      rc->get_tensor_buffer_size(record->buffer, &allocation_bytes) !=
          kLiteRtStatusOk ||
      rc->get_tensor_buffer_offset(record->buffer, &offset) !=
          kLiteRtStatusOk ||
      !allocation || offset > allocation_bytes) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  size_t bytes = allocation_bytes - offset;
  if (rc->get_tensor_buffer_packed_size(record->buffer, &packed) ==
      kLiteRtStatusOk) {
    bytes = std::min(bytes, packed);
  }
  record->device_ptr = static_cast<char*>(allocation) + offset;
  record->device_bytes = bytes;
  return kLiteRtStatusOk;
}

LiteRtStatus AmdRegisterTensorBuffer(LiteRtDispatchDeviceContext dev,
                                     LiteRtTensorBuffer buffer,
                                     LiteRtTensorBufferHandle* handle) {
  if (!dev || !buffer || !handle) return kLiteRtStatusErrorInvalidArgument;
  const LiteRtRuntimeContext* rc = dev->runtime_context;
  LiteRtTensorBufferType type = kLiteRtTensorBufferTypeUnknown;
  if (rc->get_tensor_buffer_type(buffer, &type) != kLiteRtStatusOk ||
      (type != kLiteRtTensorBufferTypeHostMemory &&
       type != amd::kHipTensorBufferType)) {
    return kLiteRtStatusErrorUnsupported;
  }
  RegisteredBuffer record;
  record.buffer = buffer;
  if (type == amd::kHipTensorBufferType) {
    if (LiteRtStatus s = ResolveHipBuffer(rc, &record); s != kLiteRtStatusOk)
      return s;
  }
  return Guard([&] {
    const LiteRtTensorBufferHandle h = dev->next_handle++;
    dev->buffers.emplace(h, record);
    *handle = h;
    return kLiteRtStatusOk;
  });
}

LiteRtStatus AmdUnregisterTensorBuffer(LiteRtDispatchDeviceContext dev,
                                       LiteRtTensorBufferHandle handle) {
  if (!dev) return kLiteRtStatusErrorInvalidArgument;
  return dev->buffers.erase(handle) ? kLiteRtStatusOk
                                    : kLiteRtStatusErrorNotFound;
}

// The index after `prefix` in "in<i>" and "w<i>", or false.
bool ParamIndex(std::string_view name, std::string_view prefix,
                uint32_t* index) {
  if (name.substr(0, prefix.size()) != prefix) return false;
  name.remove_prefix(prefix.size());
  if (name.empty() || name.size() > 9) return false;
  uint32_t v = 0;
  for (char c : name) {
    if (c < '0' || c > '9') return false;
    v = v * 10 + static_cast<uint32_t>(c - '0');
  }
  *index = v;
  return true;
}

// Points a program parameter at `ptr` (program_parameters_add replaces an
// earlier binding).
bool BindParam(const amd::mgx::Api& api, amd::mgx::Handle params, Param& p,
               void* ptr) {
  if (p.bound == ptr) return true;
  Owned argument(api.argument_destroy);
  if (api.argument_create(argument.out(), p.shape, ptr) != kSuccess ||
      api.program_parameters_add(params, p.name.c_str(), argument.get()) !=
          kSuccess) {
    return false;
  }
  p.argument = std::move(argument);
  p.bound = ptr;
  return true;
}

// Reads the program's parameters: weights are bound once to the shared weight
// set, output parameters to staging buffers allocated here; inputs are bound by
// each invoke.
LiteRtStatus BindProgram(LiteRtDispatchInvocationContextT& inv,
                         std::string_view target,
                         const amd::DecodedModule& module,
                         const std::vector<uint32_t>& weight_ids) {
  const amd::mgx::Api& api = *inv.api;
  inv.device = amd::dev::GetDevice(api, target);
  if (!inv.device) {
    AMD_LOG("the HIP runtime is not available for target '%.*s'",
            static_cast<int>(target.size()), target.data());
    return kLiteRtStatusErrorRuntimeFailure;
  }
  inv.weights = amd::dev::WeightSet::Acquire(inv.device, target, module);
  if (!inv.weights) return kLiteRtStatusErrorMemoryAllocationFailure;

  inv.param_shapes = Owned(api.program_parameter_shapes_destroy);
  size_t n_params = 0;
  if (api.program_get_parameter_shapes(inv.param_shapes.out(), inv.program) !=
          kSuccess ||
      api.program_parameter_shapes_size(&n_params, inv.param_shapes.get()) !=
          kSuccess) {
    return kLiteRtStatusErrorRuntimeFailure;
  }
  std::vector<const char*> names(n_params);
  if (n_params && api.program_parameter_shapes_names(
                      names.data(), inv.param_shapes.get()) != kSuccess) {
    return kLiteRtStatusErrorRuntimeFailure;
  }
  inv.params = Owned(api.program_parameters_destroy);
  if (api.program_parameters_create(inv.params.out()) != kSuccess)
    return kLiteRtStatusErrorRuntimeFailure;
  inv.input_params.resize(static_cast<size_t>(inv.num_inputs));

  size_t inputs = 0, weights = 0;
  for (const char* name : names) {
    amd::mgx::CHandle shape = nullptr;
    size_t bytes = 0;
    bool standard = false;
    if (api.program_parameter_shapes_get(&shape, inv.param_shapes.get(),
                                         name) != kSuccess ||
        api.shape_bytes(&bytes, shape) != kSuccess ||
        api.shape_standard(&standard, shape) != kSuccess || !standard) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    uint32_t id = 0;
    if (ParamIndex(name, "in", &id)) {
      if (id >= inv.input_params.size() || !inv.input_params[id].name.empty())
        return kLiteRtStatusErrorInvalidArgument;
      Param& p = inv.input_params[id];
      p.name = name;
      p.shape = shape;
      p.bytes = bytes;
      ++inputs;
    } else if (ParamIndex(name, "w", &id)) {
      if (id >= module.weights.size() || inv.weights->Size(id) != bytes ||
          std::find(weight_ids.begin(), weight_ids.end(), id) ==
              weight_ids.end()) {
        return kLiteRtStatusErrorInvalidArgument;
      }
      inv.arguments.emplace_back(api.argument_destroy);
      if (api.argument_create(inv.arguments.back().out(), shape,
                              const_cast<void*>(inv.weights->Pointer(id))) !=
              kSuccess ||
          api.program_parameters_add(inv.params.get(), name,
                                     inv.arguments.back().get()) != kSuccess) {
        return kLiteRtStatusErrorRuntimeFailure;
      }
      ++weights;
    } else if (std::string_view(name).substr(0, 12) == "main:#output") {
      // MIGraphX names these "main:#output_<j>", or "main:#output_:<nnnnn>"
      // when there are several; which result lands in which buffer is read back
      // from the results of the first run.
      inv.output_params.emplace_back();
      Param& p = inv.output_params.back();
      p.name = name;
      p.shape = shape;
      p.bytes = bytes;
      if (!(p.staging = inv.device->Alloc(bytes)))
        return kLiteRtStatusErrorMemoryAllocationFailure;
      if (!BindParam(api, inv.params.get(), p, p.staging))
        return kLiteRtStatusErrorRuntimeFailure;
    } else {
      AMD_LOG("unexpected program parameter '%s'", name);
      return kLiteRtStatusErrorInvalidArgument;
    }
  }
  if (inputs != inv.input_params.size() || weights != weight_ids.size()) {
    AMD_LOG("program parameters do not match %d inputs / %zu weights",
            inv.num_inputs, weight_ids.size());
    return kLiteRtStatusErrorInvalidArgument;
  }

  Owned out_shapes(api.shapes_destroy);
  size_t n_outputs = 0;
  if (api.program_get_output_shapes(out_shapes.out(), inv.program) !=
          kSuccess ||
      api.shapes_size(&n_outputs, out_shapes.get()) != kSuccess ||
      n_outputs != static_cast<size_t>(inv.num_outputs)) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  for (size_t j = 0; j < n_outputs; ++j) {
    amd::mgx::CHandle shape = nullptr;
    size_t bytes = 0;
    bool standard = false;
    if (api.shapes_get(&shape, out_shapes.get(), j) != kSuccess ||
        api.shape_bytes(&bytes, shape) != kSuccess ||
        api.shape_standard(&standard, shape) != kSuccess || !standard) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    inv.output_bytes.push_back(bytes);
  }
  inv.output_param_of.assign(n_outputs, -1);
  inv.output_input_of.assign(n_outputs, -1);

  // The asynchronous path needs a stream and migraphx_program_run_async;
  // LITERT_AMD_DISPATCH_ASYNC=0 keeps the synchronous one.
  static const bool async = EnvFlag("LITERT_AMD_DISPATCH_ASYNC", true);
  if (async && api.program_run_async) inv.stream = inv.device->CreateStream();
  return kLiteRtStatusOk;
}

LiteRtStatus AmdInvocationContextCreate(const LiteRtRuntimeContext* rc,
                                        LiteRtDispatchDeviceContext dev,
                                        LiteRtDispatchExecutableType exec_type,
                                        const LiteRtMemBuffer* buf,
                                        const char* function_name,
                                        int num_inputs, int num_outputs,
                                        LiteRtDispatchInvocationContext* out) {
  if (!rc || !dev || !buf || !out || num_inputs < 0 || num_outputs < 1) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  return Guard([&]() -> LiteRtStatus {
    const amd::mgx::Api* api = amd::mgx::GetApi();
    if (!api) return kLiteRtStatusErrorRuntimeFailure;

    auto inv = std::make_unique<LiteRtDispatchInvocationContextT>();
    inv->runtime_context = rc;
    inv->device_context = dev;
    inv->api = api;
    inv->num_inputs = num_inputs;
    inv->num_outputs = num_outputs;

    amd::DecodedModule decoded;  // views into the host's buffer; only read
                                 // while this call runs
    const amd::DecodedModule* module = nullptr;
    std::string target;
    std::vector<uint32_t> weight_ids;
    if (exec_type == kLiteRtDispatchExecutableTypeJitHandle) {
      auto* jit =
          static_cast<amd::JitProgram*>(const_cast<void*>(buf->base_addr));
      if (!jit || jit->magic != amd::kJitMagic || !jit->program ||
          !jit->module ||
          jit->num_inputs != static_cast<uint32_t>(num_inputs) ||
          jit->num_outputs != static_cast<uint32_t>(num_outputs)) {
        return kLiteRtStatusErrorInvalidArgument;
      }
      inv->program = jit->program;
      inv->run_mutex = &jit->run_mutex;
      module = jit->module;
      target = jit->target;
      weight_ids = jit->weights;
    } else if (exec_type == kLiteRtDispatchExecutableTypeMlModel) {
      // Loading from `fd` alone (mmap) is not implemented; the host passes a
      // mapped base_addr.
      if (!buf->base_addr) return kLiteRtStatusErrorUnsupported;
      if (!amd::DecodeModule(
              static_cast<const char*>(buf->base_addr) + buf->offset, buf->size,
              &decoded)) {
        AMD_LOG("invalid bytecode module");
        return kLiteRtStatusErrorInvalidArgument;
      }
      const amd::ModuleEntry* entry =
          function_name && *function_name
              ? decoded.Find(function_name)
              : (decoded.entries.size() == 1 ? &decoded.entries[0] : nullptr);
      if (!entry || entry->num_inputs != static_cast<uint32_t>(num_inputs) ||
          entry->num_outputs != static_cast<uint32_t>(num_outputs)) {
        AMD_LOG("no program '%s' with %d inputs / %d outputs in the module",
                function_name ? function_name : "", num_inputs, num_outputs);
        return kLiteRtStatusErrorInvalidArgument;
      }
      inv->owned_program = Owned(api->program_destroy);
      if (!amd::mgx::LoadProgram(*api, entry->program, &inv->owned_program)) {
        AMD_LOG("migraphx_load failed");
        return kLiteRtStatusErrorRuntimeFailure;
      }
      inv->program = inv->owned_program.get();
      module = &decoded;
      target = std::string(entry->target);
      weight_ids = entry->weights;
    } else {
      return kLiteRtStatusErrorUnsupported;
    }

    // Load the custom operators' kernels now: it is not possible during a HIP
    // graph capture.
    if (target == "gpu") {
      std::string error;
      if ((amd::mgx::Int4GemvOpAvailable() &&
           !amd::mgx::PrepareInt4GemvKernels(*api, &error)) ||
          (amd::mgx::KvOpsAvailable() &&
           !amd::mgx::PrepareKvOpsKernels(*api, &error))) {
        LITERT_LOG(LITERT_WARNING,
                   "[amd-litert] the custom operators cannot run on this GPU: "
                   "%s",
                   error.c_str());
      }
    }
    if (LiteRtStatus s = BindProgram(*inv, target, *module, weight_ids);
        s != kLiteRtStatusOk)
      return s;
    static std::atomic<int> next_prof_id{0};
    inv->prof_id = next_prof_id++;
    inv->inputs.assign(static_cast<size_t>(num_inputs), 0);
    inv->outputs.assign(static_cast<size_t>(num_outputs), 0);
    *out = inv.release();
    return kLiteRtStatusOk;
  });
}

LiteRtStatus AmdInvocationContextDestroy(LiteRtDispatchInvocationContext inv) {
  delete inv;
  return kLiteRtStatusOk;
}

LiteRtStatus SetSlot(std::vector<LiteRtTensorBufferHandle>& slots, int index,
                     LiteRtTensorBufferHandle handle) {
  if (index < 0 || static_cast<size_t>(index) >= slots.size())
    return kLiteRtStatusErrorIndexOOB;
  slots[static_cast<size_t>(index)] = handle;
  return kLiteRtStatusOk;
}

LiteRtStatus AmdAttachInput(LiteRtDispatchInvocationContext inv, int index,
                            LiteRtTensorBufferHandle handle) {
  return inv ? SetSlot(inv->inputs, index, handle)
             : kLiteRtStatusErrorInvalidArgument;
}

LiteRtStatus AmdAttachOutput(LiteRtDispatchInvocationContext inv, int index,
                             LiteRtTensorBufferHandle handle) {
  return inv ? SetSlot(inv->outputs, index, handle)
             : kLiteRtStatusErrorInvalidArgument;
}

LiteRtStatus AmdDetachInput(LiteRtDispatchInvocationContext inv, int index,
                            LiteRtTensorBufferHandle) {
  return inv ? SetSlot(inv->inputs, index, 0)
             : kLiteRtStatusErrorInvalidArgument;
}

LiteRtStatus AmdDetachOutput(LiteRtDispatchInvocationContext inv, int index,
                             LiteRtTensorBufferHandle) {
  return inv ? SetSlot(inv->outputs, index, 0)
             : kLiteRtStatusErrorInvalidArgument;
}

LiteRtStatus LookupBuffer(const LiteRtDispatchInvocationContextT& inv,
                          LiteRtTensorBufferHandle handle,
                          const RegisteredBuffer** buffer) {
  const auto it = inv.device_context->buffers.find(handle);
  if (handle == 0 || it == inv.device_context->buffers.end()) {
    return kLiteRtStatusErrorMissingInputTensor;
  }
  *buffer = &it->second;
  return kLiteRtStatusOk;
}

// LITERT_AMD_DISPATCH_PROFILE=1 prints one line per run with the CPU time of
// each phase:
//   in_us      locking the host buffers and copying (async: queueing) the host
//   inputs to the device launch_us  the migraphx_program_run(_async) call
//   sync_us    synchronous path: hipDeviceSynchronize; asynchronous path:
//   queueing the output
//              copies plus the one hipStreamSynchronize, i.e. the wait for the
//              program and copies
//   out_us     synchronous path: the output copies and unlocking; asynchronous
//   path: unlocking
// Pinned staging of host buffers on the asynchronous path was measured slower
// (extra CPU copy and slower launch) than the pageable copies, so host buffers
// are copied as they are. in_bytes/out_bytes count the bytes copied between
// host and device; direct_in/direct_out the device buffers bound without a
// copy.
bool ProfileEnabled() {
  static const bool on = EnvFlag("LITERT_AMD_DISPATCH_PROFILE", false);
  return on;
}
bool GraphEnabled() {
  static const bool on = EnvFlag("LITERT_AMD_HIP_GRAPH", false);
  return on;
}
using Clock = std::chrono::steady_clock;
long long Us(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration_cast<std::chrono::microseconds>(b - a).count();
}

bool Overlaps(const void* a, size_t a_bytes, const void* b, size_t b_bytes) {
  const auto* pa = static_cast<const char*>(a);
  const auto* pb = static_cast<const char*>(b);
  return pa < pb + b_bytes && pb < pa + a_bytes;
}

// Host buffers are staged through device memory; HIP device buffers are bound
// to the program as they are. On the asynchronous path every copy and the
// program are queued on the context's stream (H2D -> program -> D2H in stream
// order) and waited for once; host buffers stay locked until then.
LiteRtStatus RunProgram(LiteRtDispatchInvocationContextT& inv) {
  const amd::mgx::Api& api = *inv.api;
  const LiteRtRuntimeContext* rc = inv.runtime_context;
  amd::dev::Device& dev = *inv.device;
  void* const stream = inv.stream;
  const auto t0 = Clock::now();
  const size_t n_in = inv.inputs.size(), n_out = inv.outputs.size();

  auto copy = [&](void* dst, const void* src, size_t bytes,
                  amd::dev::CopyKind kind) {
    return stream ? dev.CopyAsync(dst, src, bytes, kind, stream)
                  : dev.Copy(dst, src, bytes, kind);
  };
  std::vector<const RegisteredBuffer*> in(n_in), out(n_out);
  for (size_t i = 0; i < n_in; ++i) {
    if (LiteRtStatus s = LookupBuffer(inv, inv.inputs[i], &in[i]);
        s != kLiteRtStatusOk)
      return s;
  }
  for (size_t j = 0; j < n_out; ++j) {
    if (LiteRtStatus s = LookupBuffer(inv, inv.outputs[j], &out[j]);
        s != kLiteRtStatusOk)
      return s;
  }
  // HIP buffers on the "ref" target go through lock like host memory.
  auto direct = [&](const RegisteredBuffer* b) {
    return b->device_ptr != nullptr && dev.IsHip();
  };

  HostLocks locks(rc);
  std::vector<size_t> in_lock(n_in), out_lock(n_out);
  for (size_t i = 0; i < n_in; ++i) {
    if (!direct(in[i])) in_lock[i] = locks.Want(in[i]->buffer, true, false);
  }
  for (size_t j = 0; j < n_out; ++j) {
    if (!direct(out[j])) out_lock[j] = locks.Want(out[j]->buffer, false, true);
  }
  for (size_t i = 0; i < n_in; ++i) {
    size_t buffer_bytes = 0;
    if (direct(in[i])) {
      if (in[i]->device_bytes < inv.input_params[i].bytes)
        return kLiteRtStatusErrorInvalidArgument;
    } else if (rc->get_tensor_buffer_packed_size(
                   in[i]->buffer, &buffer_bytes) != kLiteRtStatusOk ||
               buffer_bytes < inv.input_params[i].bytes) {
      return kLiteRtStatusErrorInvalidArgument;
    }
  }
  for (size_t j = 0; j < n_out; ++j) {
    size_t buffer_bytes = 0;
    if (direct(out[j])) {
      if (out[j]->device_bytes < inv.output_bytes[j])
        return kLiteRtStatusErrorInvalidArgument;
    } else if (rc->get_tensor_buffer_packed_size(
                   out[j]->buffer, &buffer_bytes) != kLiteRtStatusOk ||
               buffer_bytes < inv.output_bytes[j]) {
      return kLiteRtStatusErrorInvalidArgument;
    }
  }
  if (LiteRtStatus s = locks.LockAll(); s != kLiteRtStatusOk) return s;
  StreamDrain drain(&dev, stream);  // destroyed before `locks`

  size_t in_bytes = 0, out_bytes = 0;
  int direct_in = 0, direct_out = 0;
  for (size_t i = 0; i < n_in; ++i) {
    Param& p = inv.input_params[i];
    if (direct(in[i])) {
      if (!BindParam(api, inv.params.get(), p, in[i]->device_ptr))
        return kLiteRtStatusErrorRuntimeFailure;
      ++direct_in;
      continue;
    }
    if (!p.staging && !(p.staging = dev.Alloc(p.bytes)))
      return kLiteRtStatusErrorMemoryAllocationFailure;
    if (!BindParam(api, inv.params.get(), p, p.staging))
      return kLiteRtStatusErrorRuntimeFailure;
    if (!copy(p.staging, locks.Address(in_lock[i]), p.bytes,
              amd::dev::kHostToDevice)) {
      return kLiteRtStatusErrorRuntimeFailure;
    }
    in_bytes += p.bytes;
  }

  // Once the parameter of an output is known, a device buffer is bound to it
  // directly unless the buffer overlaps an input of this run (the program would
  // overwrite data it still reads); it then gets the staging buffer and a
  // device-to-device copy after the program.
  if (inv.outputs_mapped) {
    std::vector<void*> target(inv.output_params.size());
    for (size_t k = 0; k < target.size(); ++k)
      target[k] = inv.output_params[k].staging;
    for (size_t j = 0; j < n_out; ++j) {
      const int k = inv.output_param_of[j];
      if (k < 0 || !direct(out[j])) continue;
      bool overlaps = false;
      for (size_t i = 0; i < n_in && !overlaps; ++i) {
        overlaps = direct(in[i]) &&
                   Overlaps(in[i]->device_ptr, inv.input_params[i].bytes,
                            out[j]->device_ptr, inv.output_bytes[j]);
      }
      if (!overlaps) target[static_cast<size_t>(k)] = out[j]->device_ptr;
    }
    for (size_t k = 0; k < target.size(); ++k) {
      if (!BindParam(api, inv.params.get(), inv.output_params[k], target[k]))
        return kLiteRtStatusErrorRuntimeFailure;
    }
  }

  const auto t1 = Clock::now();
  Owned results(api.arguments_destroy);
  auto t2 = t1;
  // HIP graph replay (LITERT_AMD_HIP_GRAPH=1): once the outputs are mapped to
  // output parameters, the run is captured per set of bound addresses and
  // later runs launch the recorded graph. A failed capture turns the feature
  // off for this context and the run goes on as usual.
  bool replayed = false;
  if (stream && inv.outputs_mapped && !inv.graph_failed && GraphEnabled() &&
      dev.GraphsAvailable()) {
    bool mapped = true;
    for (size_t j = 0; j < n_out; ++j) {
      const int k = inv.output_param_of[j];
      if ((k < 0 || static_cast<size_t>(k) >= inv.output_params.size()) &&
          inv.output_input_of[j] < 0)
        mapped = false;
    }
    if (mapped) {
      std::vector<void*> key;
      for (const Param& p : inv.input_params) key.push_back(p.bound);
      for (const Param& p : inv.output_params) key.push_back(p.bound);
      std::unique_lock<std::mutex> lock;
      if (inv.run_mutex) lock = std::unique_lock<std::mutex>(*inv.run_mutex);
      auto it = inv.graphs.find(key);
      if (it == inv.graphs.end()) {
        Owned captured(api.arguments_destroy);
        void* exec = nullptr;
        const bool begun = dev.BeginCapture(stream);
        const int status = begun ? api.program_run_async(
                                       captured.out(), inv.program,
                                       inv.params.get(), stream, "ihipStream_t")
                                 : -1;
        const bool ended = begun && dev.EndCapture(stream, &exec);
        if (status == kSuccess && ended && exec) {
          it = inv.graphs.emplace(key, exec).first;
          AMD_LOG("captured the HIP graph of ctx %d (%zu so far)", inv.prof_id,
                  inv.graphs.size());
        } else {
          if (exec) dev.DestroyGraph(exec);
          inv.graph_failed = true;
          AMD_LOG(
              "HIP graph capture failed (begin=%d status=%d end=%d); "
              "running without graphs",
              begun ? 1 : 0, status, ended ? 1 : 0);
        }
      }
      if (it != inv.graphs.end()) {
        if (!dev.LaunchGraph(it->second, stream)) {
          AMD_LOG("hipGraphLaunch failed");
          return kLiteRtStatusErrorRuntimeFailure;
        }
        replayed = true;
        t2 = Clock::now();
      }
    }
  }
  if (!replayed) {
    std::unique_lock<std::mutex> lock;
    if (inv.run_mutex) lock = std::unique_lock<std::mutex>(*inv.run_mutex);
    const int status =
        stream ? api.program_run_async(results.out(), inv.program,
                                       inv.params.get(), stream, "ihipStream_t")
               : api.program_run(results.out(), inv.program, inv.params.get());
    if (status != kSuccess) {
      AMD_LOG("migraphx_program_run%s failed (%d)", stream ? "_async" : "",
              status);
      return kLiteRtStatusErrorRuntimeFailure;
    }
    t2 = Clock::now();
    if (!stream && !dev.Sync()) return kLiteRtStatusErrorRuntimeFailure;
  }
  auto t3 = Clock::now();

  size_t n_results = 0;
  if (!replayed && (api.arguments_size(&n_results, results.get()) != kSuccess ||
                    n_results != n_out)) {
    return kLiteRtStatusErrorRuntimeFailure;
  }
  for (size_t j = 0; j < n_out; ++j) {
    amd::mgx::CHandle arg = nullptr;
    char* src = nullptr;
    if (replayed) {
      // The results of a replay are the bound output parameters, or the input
      // an output aliases.
      const int k = inv.output_param_of[j];
      src = static_cast<char*>(
          k >= 0 ? inv.output_params[static_cast<size_t>(k)].bound
                 : inv.input_params[static_cast<size_t>(inv.output_input_of[j])]
                       .bound);
    } else if (api.arguments_get(&arg, results.get(), j) != kSuccess ||
               api.argument_buffer(&src, arg) != kSuccess) {
      return kLiteRtStatusErrorRuntimeFailure;
    }
    if (!inv.outputs_mapped) {
      for (size_t k = 0; k < inv.output_params.size(); ++k) {
        if (inv.output_params[k].bound == src)
          inv.output_param_of[j] = static_cast<int>(k);
      }
      for (size_t i = 0; i < inv.input_params.size(); ++i) {
        if (inv.input_params[i].bound == src)
          inv.output_input_of[j] = static_cast<int>(i);
      }
    }
    const size_t bytes = inv.output_bytes[j];
    if (direct(out[j])) {
      if (src == out[j]->device_ptr) {
        ++direct_out;
      } else if (!copy(out[j]->device_ptr, src, bytes,
                       amd::dev::kDeviceToDevice)) {
        return kLiteRtStatusErrorRuntimeFailure;
      }
      continue;
    }
    if (!copy(locks.Address(out_lock[j]), src, bytes, amd::dev::kDeviceToHost))
      return kLiteRtStatusErrorRuntimeFailure;
    out_bytes += bytes;
  }
  inv.outputs_mapped = true;
  if (stream) {
    if (!dev.SyncStream(stream)) return kLiteRtStatusErrorRuntimeFailure;
    drain.Disarm();
    t3 = Clock::now();
  }
  locks.Release();
  if (ProfileEnabled()) {
    LITERT_LOG(LITERT_INFO,
               "[amd-prof] ctx=%d in_us=%lld launch_us=%lld sync_us=%lld "
               "out_us=%lld in_bytes=%zu out_bytes=%zu "
               "direct_in=%d direct_out=%d async=%d",
               inv.prof_id, Us(t0, t1), Us(t1, t2), Us(t2, t3),
               Us(t3, Clock::now()), in_bytes, out_bytes, direct_in, direct_out,
               stream ? 1 : 0);
  }
  return kLiteRtStatusOk;
}

LiteRtStatus AmdInvoke(LiteRtDispatchInvocationContext inv) {
  if (!inv) return kLiteRtStatusErrorInvalidArgument;
  return Guard([&] { return RunProgram(*inv); });
}

const LiteRtDispatchInterface_V1 kAmdDispatchInterfaceV1 = {
    .abi_header =
        {
            .struct_size = sizeof(LiteRtDispatchInterface_V1),
            .major_version = LITERT_DISPATCH_ABI_VERSION_MAJOR,
            .minor_version = LITERT_DISPATCH_ABI_VERSION_MINOR,
            .reserved = 0,
        },
    .initialize = AmdInitialize,
    .get_vendor_id = AmdGetVendorId,
    .get_build_id = AmdGetBuildId,
    .get_capabilities = AmdGetCapabilities,
    .device_context_create = AmdDeviceContextCreate,
    .device_context_destroy = AmdDeviceContextDestroy,
    .get_input_requirements = AmdGetInputRequirements,
    .get_output_requirements = AmdGetOutputRequirements,
    .register_tensor_buffer = AmdRegisterTensorBuffer,
    .unregister_tensor_buffer = AmdUnregisterTensorBuffer,
    .invocation_context_create = AmdInvocationContextCreate,
    .invocation_context_destroy = AmdInvocationContextDestroy,
    .invocation_context_set_scheduling_info = nullptr,
    .attach_input = AmdAttachInput,
    .attach_output = AmdAttachOutput,
    .detach_input = AmdDetachInput,
    .detach_output = AmdDetachOutput,
    .invoke = AmdInvoke,
    .start_metrics_collection = nullptr,
    .stop_metrics_collection = nullptr,
    .get_num_metrics = nullptr,
    .get_metric = nullptr,
    .destroy_metrics = nullptr,
    .check_runtime_compatibility = AmdCheckRuntimeCompatibility,
    .invocation_context_set_options = nullptr,
    .get_hooks = nullptr,
    .attach_edge_buffer = nullptr,
    .detach_edge_buffer = nullptr,
    .device_context_set_expected_functions = nullptr,
};

}  // namespace

extern "C" LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchQueryInterface(
    LiteRtDispatchInterfaceId interface_id,
    LiteRtApiVersion litert_runtime_version, LiteRtInterface* out_interface) {
  if (!out_interface) return kLiteRtStatusErrorInvalidArgument;
  if (litert_runtime_version.major >= 1 &&
      interface_id == kLiteRtInterfaceBasic) {
    *out_interface = &kAmdDispatchInterfaceV1;
    return kLiteRtStatusOk;
  }
  if (litert_runtime_version.major >= 1 &&
      interface_id == kLiteRtInterfaceCustomTensorBufferHandlers) {
    *out_interface = &kHipBufferHandlers;
    return kLiteRtStatusOk;
  }
  return kLiteRtStatusErrorUnsupported;
}
