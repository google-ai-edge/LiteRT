// libLiteRtDispatch_AMD.so: runs MIGraphX programs produced by libLiteRtCompilerPlugin_AMD.so.
// Mirrors the TensorRT-based vendors/nvidia dispatch: the plugin builds and compiles the engine,
// this library loads it (serialized bytecode or live JIT handle) and executes it.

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

#include "litert/vendors/amd/amd_bytecode.h"
#include "litert/vendors/amd/amd_common.h"
#include "litert/vendors/amd/migraphx_api.h"
#include "litert/c/internal/litert_abi_header.h"
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/vendors/c/litert_dispatch.h"
#include "litert/vendors/c/litert_dispatch_api.h"

struct LiteRtDispatchDeviceContextT {
  const LiteRtRuntimeContext* runtime_context = nullptr;
  uint64_t next_handle = 1;
  std::unordered_map<LiteRtTensorBufferHandle, LiteRtTensorBuffer> buffers;
};


namespace amd::dev {

// Memory the MIGraphX programs read and write (they are compiled with offload_copy off): host
// memory for the "ref" target, HIP device memory for "gpu".
class Device {
 public:
  virtual ~Device() = default;
  virtual void* Alloc(size_t bytes) = 0;
  virtual void Free(void* p) = 0;
  virtual bool ToDevice(void* dst, const void* src, size_t bytes) = 0;
  virtual bool ToHost(void* dst, const void* src, size_t bytes) = 0;
  virtual bool Sync() = 0;
};

class HostDevice final : public Device {
 public:
  void* Alloc(size_t bytes) override { return std::malloc(bytes ? bytes : 1); }
  void Free(void* p) override { std::free(p); }
  bool ToDevice(void* dst, const void* src, size_t bytes) override {
    std::memcpy(dst, src, bytes);
    return true;
  }
  bool ToHost(void* dst, const void* src, size_t bytes) override {
    std::memcpy(dst, src, bytes);
    return true;
  }
  bool Sync() override { return true; }
};

// HIP is reached through the library MIGraphX already loaded, so both use the same runtime.
void* HipSymbol(const mgx::Api& api, const char* name) {
  if (api.handle) {
    if (void* s = dlsym(api.handle, name)) return s;
  }
  if (void* s = dlsym(RTLD_DEFAULT, name)) return s;
  static void* lib = [] {
    if (const char* env = GetEnv("AMD_HIP_LIB"); env && *env) return dlopen(env, RTLD_NOW | RTLD_GLOBAL);
    for (const char* n : {"libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6",
                          "/opt/rocm/lib/libamdhip64.so"}) {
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
    return d;
  }
  void* Alloc(size_t bytes) override {
    void* p = nullptr;
    return malloc_(&p, bytes ? bytes : 1) == 0 ? p : nullptr;
  }
  void Free(void* p) override { free_(p); }
  bool ToDevice(void* dst, const void* src, size_t bytes) override {
    return memcpy_(dst, src, bytes, kHostToDevice) == 0;
  }
  bool ToHost(void* dst, const void* src, size_t bytes) override {
    return memcpy_(dst, src, bytes, kDeviceToHost) == 0;
  }
  // MIGraphX launches asynchronously, so results are only valid after this.
  bool Sync() override { return sync_() == 0; }

 private:
  using MallocFn = int (*)(void**, size_t);
  using FreeFn = int (*)(void*);
  using MemcpyFn = int (*)(void*, const void*, size_t, int);
  using SyncFn = int (*)();
  static constexpr int kHostToDevice = 1, kDeviceToHost = 2;  // hipMemcpyKind
  MallocFn malloc_ = nullptr;
  FreeFn free_ = nullptr;
  MemcpyFn memcpy_ = nullptr;
  SyncFn sync_ = nullptr;
};

// nullptr if the target needs HIP and it cannot be found.
Device* GetDevice(const mgx::Api& api, std::string_view target) {
  static HostDevice host;
  if (target != "gpu") return &host;
  static const std::unique_ptr<HipDevice> hip = HipDevice::Create(api);
  return hip.get();
}

// The weights of one module resident on a device. Every invocation context of the module shares
// one set, so a weight used by the prefill and the decode program is uploaded once.
class WeightSet {
 public:
  static std::shared_ptr<WeightSet> Acquire(Device* device, std::string_view target,
                                            const DecodedModule& module) {
    static std::mutex mutex;
    static std::map<std::tuple<uint64_t, uint64_t, size_t, std::string>, std::weak_ptr<WeightSet>> sets;
    const auto key = std::make_tuple(module.id[0], module.id[1], module.weights.size(), std::string(target));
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
      if (!p || (!w.empty() && !device_->ToDevice(p, w.data(), w.size()))) {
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

}  // namespace amd::dev

struct LiteRtDispatchInvocationContextT {
  struct Staging {
    void* ptr = nullptr;
    size_t bytes = 0;
  };

  const LiteRtRuntimeContext* runtime_context = nullptr;
  LiteRtDispatchDeviceContext device_context = nullptr;
  const amd::mgx::Api* api = nullptr;
  amd::dev::Device* device = nullptr;
  amd::mgx::Owned owned_program;       // AOT: loaded from the module
  amd::mgx::Handle program = nullptr;  // owned_program, or the plugin's JIT program
  std::mutex* run_mutex = nullptr;     // set for shared JIT programs
  std::shared_ptr<amd::dev::WeightSet> weights;
  amd::mgx::Owned params;                  // every program parameter, bound once
  std::vector<amd::mgx::Owned> arguments;  // keeps the bound argument handles alive
  std::vector<Staging> input_staging;      // device copies of the inputs
  std::vector<Staging> output_staging;     // output parameters the "gpu" target asks for ("main:#output_...")
  std::vector<size_t> output_bytes;
  int prof_id = 0;
  int num_inputs = 0;
  int num_outputs = 0;
  std::vector<LiteRtTensorBufferHandle> inputs;
  std::vector<LiteRtTensorBufferHandle> outputs;

  ~LiteRtDispatchInvocationContextT() {
    for (auto* group : {&input_staging, &output_staging}) {
      for (Staging& s : *group) {
        if (s.ptr) device->Free(s.ptr);
      }
    }
  }
};

namespace {

using amd::mgx::Owned;
using amd::mgx::kSuccess;

constexpr char kBuildId[] = "amd-migraphx-dispatch-0.1.0";
constexpr size_t kBufferAlignment = 64;

// The C ABI must not leak C++ exceptions (only std::bad_alloc is realistic here).
template <class F>
LiteRtStatus Guard(F&& f) {
  try {
    return f();
  } catch (...) {
    return kLiteRtStatusErrorRuntimeFailure;
  }
}

// Unlocks every buffer it locked, on all exit paths.
class BufferLocks {
 public:
  explicit BufferLocks(const LiteRtRuntimeContext* rc) : rc_(rc) {}
  ~BufferLocks() { Release(); }
  void Release() {
    for (LiteRtTensorBuffer b : locked_) rc_->unlock_tensor_buffer(b);
    locked_.clear();
  }
  LiteRtStatus Lock(LiteRtTensorBuffer buffer, LiteRtTensorBufferLockMode mode, void** addr) {
    const LiteRtStatus s = rc_->lock_tensor_buffer(buffer, addr, mode);
    if (s == kLiteRtStatusOk) locked_.push_back(buffer);
    return s;
  }

 private:
  const LiteRtRuntimeContext* rc_;
  std::vector<LiteRtTensorBuffer> locked_;
};

LiteRtStatus AmdInitialize(const LiteRtRuntimeContext*, LiteRtEnvironment, LiteRtOptions) {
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

LiteRtStatus AmdCheckRuntimeCompatibility(LiteRtApiVersion, LiteRtEnvironmentOptions,
                                          LiteRtOptions) {
  return amd::mgx::GetApi() ? kLiteRtStatusOk : kLiteRtStatusErrorRuntimeFailure;
}

LiteRtStatus AmdDeviceContextCreate(const LiteRtRuntimeContext* runtime_context, LiteRtOptions,
                                    LiteRtDispatchDeviceContext* device_context) {
  if (!runtime_context || !device_context) return kLiteRtStatusErrorInvalidArgument;
  auto* ctx = new (std::nothrow) LiteRtDispatchDeviceContextT();
  if (!ctx) return kLiteRtStatusErrorMemoryAllocationFailure;
  ctx->runtime_context = runtime_context;
  *device_context = ctx;
  return kLiteRtStatusOk;
}

LiteRtStatus AmdDeviceContextDestroy(LiteRtDispatchDeviceContext device_context) {
  delete device_context;
  return kLiteRtStatusOk;
}

LiteRtStatus CreateRequirements(const LiteRtRuntimeContext* rc,
                                const LiteRtRankedTensorType* tensor_type,
                                LiteRtTensorBufferRequirements* out) {
  if (!rc || !tensor_type || !out) return kLiteRtStatusErrorInvalidArgument;
  size_t bytes = 0;
  if (!amd::PackedByteSize(*tensor_type, &bytes)) return kLiteRtStatusErrorUnsupported;
  // Programs are compiled with offload_copy, so MIGraphX reads and writes host memory.
  static constexpr LiteRtTensorBufferType kTypes[] = {kLiteRtTensorBufferTypeHostMemory};
  if (LITERT_ABI_HAS_API(rc, /*req_major=*/1,
                         create_tensor_buffer_requirements_with_alignment)) {
    return rc->create_tensor_buffer_requirements_with_alignment(
        1, kTypes, bytes, /*num_strides=*/0, /*strides=*/nullptr, kBufferAlignment, out);
  }
  return rc->create_tensor_buffer_requirements(1, kTypes, bytes, 0, nullptr, out);
}

LiteRtStatus AmdGetInputRequirements(LiteRtDispatchInvocationContext inv, int,
                                     const LiteRtRankedTensorType* tensor_type,
                                     LiteRtTensorBufferRequirements* requirements) {
  if (!inv) return kLiteRtStatusErrorInvalidArgument;
  return CreateRequirements(inv->runtime_context, tensor_type, requirements);
}

LiteRtStatus AmdGetOutputRequirements(LiteRtDispatchInvocationContext inv, int,
                                      const LiteRtRankedTensorType* tensor_type,
                                      LiteRtTensorBufferRequirements* requirements) {
  if (!inv) return kLiteRtStatusErrorInvalidArgument;
  return CreateRequirements(inv->runtime_context, tensor_type, requirements);
}

LiteRtStatus AmdRegisterTensorBuffer(LiteRtDispatchDeviceContext dev, LiteRtTensorBuffer buffer,
                                     LiteRtTensorBufferHandle* handle) {
  if (!dev || !buffer || !handle) return kLiteRtStatusErrorInvalidArgument;
  LiteRtTensorBufferType type = kLiteRtTensorBufferTypeUnknown;
  if (dev->runtime_context->get_tensor_buffer_type(buffer, &type) != kLiteRtStatusOk ||
      type != kLiteRtTensorBufferTypeHostMemory) {
    return kLiteRtStatusErrorUnsupported;
  }
  return Guard([&] {
    const LiteRtTensorBufferHandle h = dev->next_handle++;
    dev->buffers.emplace(h, buffer);
    *handle = h;
    return kLiteRtStatusOk;
  });
}

LiteRtStatus AmdUnregisterTensorBuffer(LiteRtDispatchDeviceContext dev,
                                       LiteRtTensorBufferHandle handle) {
  if (!dev) return kLiteRtStatusErrorInvalidArgument;
  return dev->buffers.erase(handle) ? kLiteRtStatusOk : kLiteRtStatusErrorNotFound;
}


// The index after `prefix` in "in<i>" and "w<i>", or false.
bool ParamIndex(std::string_view name, std::string_view prefix, uint32_t* index) {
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

// Allocates the device buffers of the inputs and output parameters and binds every parameter of the
// program once: inputs and outputs to their staging buffers, weights to the shared weight set.
LiteRtStatus BindProgram(LiteRtDispatchInvocationContextT& inv, std::string_view target,
                         const amd::DecodedModule& module, const std::vector<uint32_t>& weight_ids) {
  const amd::mgx::Api& api = *inv.api;
  inv.device = amd::dev::GetDevice(api, target);
  if (!inv.device) {
    AMD_LOG("the HIP runtime is not available for target '%.*s'", static_cast<int>(target.size()),
            target.data());
    return kLiteRtStatusErrorRuntimeFailure;
  }
  inv.weights = amd::dev::WeightSet::Acquire(inv.device, target, module);
  if (!inv.weights) return kLiteRtStatusErrorMemoryAllocationFailure;

  Owned shapes(api.program_parameter_shapes_destroy);
  size_t n_params = 0;
  if (api.program_get_parameter_shapes(shapes.out(), inv.program) != kSuccess ||
      api.program_parameter_shapes_size(&n_params, shapes.get()) != kSuccess) {
    return kLiteRtStatusErrorRuntimeFailure;
  }
  std::vector<const char*> names(n_params);
  if (n_params && api.program_parameter_shapes_names(names.data(), shapes.get()) != kSuccess) {
    return kLiteRtStatusErrorRuntimeFailure;
  }
  inv.params = Owned(api.program_parameters_destroy);
  if (api.program_parameters_create(inv.params.out()) != kSuccess) return kLiteRtStatusErrorRuntimeFailure;
  inv.input_staging.assign(static_cast<size_t>(inv.num_inputs), {});

  size_t inputs = 0, weights = 0;
  for (const char* name : names) {
    amd::mgx::CHandle shape = nullptr;
    size_t bytes = 0;
    bool standard = false;
    if (api.program_parameter_shapes_get(&shape, shapes.get(), name) != kSuccess ||
        api.shape_bytes(&bytes, shape) != kSuccess || api.shape_standard(&standard, shape) != kSuccess ||
        !standard) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    void* ptr = nullptr;
    uint32_t id = 0;
    if (amd::mgx::CHandle unused = nullptr; ParamIndex(name, "in", &id)) {
      (void)unused;
      if (id >= inv.input_staging.size() || inv.input_staging[id].ptr) return kLiteRtStatusErrorInvalidArgument;
      if (!(ptr = inv.device->Alloc(bytes))) return kLiteRtStatusErrorMemoryAllocationFailure;
      inv.input_staging[id] = {ptr, bytes};
      ++inputs;
    } else if (ParamIndex(name, "w", &id)) {
      if (id >= module.weights.size() || inv.weights->Size(id) != bytes ||
          std::find(weight_ids.begin(), weight_ids.end(), id) == weight_ids.end()) {
        return kLiteRtStatusErrorInvalidArgument;
      }
      ptr = const_cast<void*>(inv.weights->Pointer(id));
      ++weights;
    } else if (std::string_view(name).substr(0, 12) == "main:#output") {
      // MIGraphX names these "main:#output_<j>", or "main:#output_:<nnnnn>" when there are several;
      // which result lands in which buffer is read back from the results of program_run.
      if (!(ptr = inv.device->Alloc(bytes))) return kLiteRtStatusErrorMemoryAllocationFailure;
      inv.output_staging.push_back({ptr, bytes});
    } else {
      AMD_LOG("unexpected program parameter '%s'", name);
      return kLiteRtStatusErrorInvalidArgument;
    }
    inv.arguments.emplace_back(api.argument_destroy);
    if (api.argument_create(inv.arguments.back().out(), shape, ptr) != kSuccess ||
        api.program_parameters_add(inv.params.get(), name, inv.arguments.back().get()) != kSuccess) {
      return kLiteRtStatusErrorRuntimeFailure;
    }
  }
  if (inputs != inv.input_staging.size() || weights != weight_ids.size()) {
    AMD_LOG("program parameters do not match %d inputs / %zu weights", inv.num_inputs, weight_ids.size());
    return kLiteRtStatusErrorInvalidArgument;
  }

  Owned out_shapes(api.shapes_destroy);
  size_t n_outputs = 0;
  if (api.program_get_output_shapes(out_shapes.out(), inv.program) != kSuccess ||
      api.shapes_size(&n_outputs, out_shapes.get()) != kSuccess ||
      n_outputs != static_cast<size_t>(inv.num_outputs)) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  for (size_t j = 0; j < n_outputs; ++j) {
    amd::mgx::CHandle shape = nullptr;
    size_t bytes = 0;
    bool standard = false;
    if (api.shapes_get(&shape, out_shapes.get(), j) != kSuccess || api.shape_bytes(&bytes, shape) != kSuccess ||
        api.shape_standard(&standard, shape) != kSuccess || !standard) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    inv.output_bytes.push_back(bytes);
  }
  return kLiteRtStatusOk;
}

LiteRtStatus AmdInvocationContextCreate(const LiteRtRuntimeContext* rc,
                                        LiteRtDispatchDeviceContext dev,
                                        LiteRtDispatchExecutableType exec_type,
                                        const LiteRtMemBuffer* buf, const char* function_name,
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

    amd::DecodedModule decoded;  // views into the host's buffer; only read while this call runs
    const amd::DecodedModule* module = nullptr;
    std::string target;
    std::vector<uint32_t> weight_ids;
    if (exec_type == kLiteRtDispatchExecutableTypeJitHandle) {
      auto* jit = static_cast<amd::JitProgram*>(const_cast<void*>(buf->base_addr));
      if (!jit || jit->magic != amd::kJitMagic || !jit->program || !jit->module ||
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
      // Loading from `fd` alone (mmap) is not implemented; the host passes a mapped base_addr.
      if (!buf->base_addr) return kLiteRtStatusErrorUnsupported;
      if (!amd::DecodeModule(static_cast<const char*>(buf->base_addr) + buf->offset, buf->size, &decoded)) {
        AMD_LOG("invalid bytecode module");
        return kLiteRtStatusErrorInvalidArgument;
      }
      const amd::ModuleEntry* entry = function_name && *function_name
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

    if (LiteRtStatus s = BindProgram(*inv, target, *module, weight_ids); s != kLiteRtStatusOk) return s;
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
  if (index < 0 || static_cast<size_t>(index) >= slots.size()) return kLiteRtStatusErrorIndexOOB;
  slots[static_cast<size_t>(index)] = handle;
  return kLiteRtStatusOk;
}

LiteRtStatus AmdAttachInput(LiteRtDispatchInvocationContext inv, int index,
                            LiteRtTensorBufferHandle handle) {
  return inv ? SetSlot(inv->inputs, index, handle) : kLiteRtStatusErrorInvalidArgument;
}

LiteRtStatus AmdAttachOutput(LiteRtDispatchInvocationContext inv, int index,
                             LiteRtTensorBufferHandle handle) {
  return inv ? SetSlot(inv->outputs, index, handle) : kLiteRtStatusErrorInvalidArgument;
}

LiteRtStatus AmdDetachInput(LiteRtDispatchInvocationContext inv, int index,
                            LiteRtTensorBufferHandle) {
  return inv ? SetSlot(inv->inputs, index, 0) : kLiteRtStatusErrorInvalidArgument;
}

LiteRtStatus AmdDetachOutput(LiteRtDispatchInvocationContext inv, int index,
                             LiteRtTensorBufferHandle) {
  return inv ? SetSlot(inv->outputs, index, 0) : kLiteRtStatusErrorInvalidArgument;
}

LiteRtStatus LookupBuffer(const LiteRtDispatchInvocationContextT& inv,
                          LiteRtTensorBufferHandle handle, LiteRtTensorBuffer* buffer) {
  const auto it = inv.device_context->buffers.find(handle);
  if (handle == 0 || it == inv.device_context->buffers.end()) {
    return kLiteRtStatusErrorMissingInputTensor;
  }
  *buffer = it->second;
  return kLiteRtStatusOk;
}

// AMD_DISPATCH_PROFILE=1 prints one line per run with the time of each phase.
bool ProfileEnabled() {
  static const bool on = [] { const char* e = amd::GetEnv("AMD_DISPATCH_PROFILE"); return e && *e && *e != '0'; }();
  return on;
}
using Clock = std::chrono::steady_clock;
long long Us(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration_cast<std::chrono::microseconds>(b - a).count();
}

LiteRtStatus RunProgram(LiteRtDispatchInvocationContextT& inv) {
  const amd::mgx::Api& api = *inv.api;
  const LiteRtRuntimeContext* rc = inv.runtime_context;
  const auto t0 = Clock::now();
  {
    // The inputs are copied to the device and unlocked before the outputs are locked: an in-place
    // buffer (a KV cache) is both.
    BufferLocks locks(rc);
    for (size_t i = 0; i < inv.inputs.size(); ++i) {
      LiteRtTensorBuffer buffer = nullptr;
      if (LiteRtStatus s = LookupBuffer(inv, inv.inputs[i], &buffer); s != kLiteRtStatusOk) return s;
      const auto& stage = inv.input_staging[i];
      size_t buffer_bytes = 0;
      void* host = nullptr;
      if (rc->get_tensor_buffer_packed_size(buffer, &buffer_bytes) != kLiteRtStatusOk ||
          buffer_bytes < stage.bytes) {
        return kLiteRtStatusErrorInvalidArgument;
      }
      if (LiteRtStatus s = locks.Lock(buffer, kLiteRtTensorBufferLockModeRead, &host); s != kLiteRtStatusOk) {
        return s;
      }
      if (!inv.device->ToDevice(stage.ptr, host, stage.bytes)) return kLiteRtStatusErrorRuntimeFailure;
    }
  }

  const auto t1 = Clock::now();
  Owned results(api.arguments_destroy);
  auto t2 = t1;
  {
    std::unique_lock<std::mutex> lock;
    if (inv.run_mutex) lock = std::unique_lock<std::mutex>(*inv.run_mutex);
    if (int status = api.program_run(results.out(), inv.program, inv.params.get()); status != kSuccess) {
      AMD_LOG("migraphx_program_run failed (%d)", status);
      return kLiteRtStatusErrorRuntimeFailure;
    }
    t2 = Clock::now();
    if (!inv.device->Sync()) return kLiteRtStatusErrorRuntimeFailure;
  }
  const auto t3 = Clock::now();

  size_t n_results = 0;
  if (api.arguments_size(&n_results, results.get()) != kSuccess || n_results != inv.outputs.size()) {
    return kLiteRtStatusErrorRuntimeFailure;
  }
  BufferLocks locks(rc);
  for (size_t j = 0; j < inv.outputs.size(); ++j) {
    LiteRtTensorBuffer buffer = nullptr;
    if (LiteRtStatus s = LookupBuffer(inv, inv.outputs[j], &buffer); s != kLiteRtStatusOk) return s;
    amd::mgx::CHandle arg = nullptr;
    char* src = nullptr;
    size_t buffer_bytes = 0;
    void* host = nullptr;
    if (api.arguments_get(&arg, results.get(), j) != kSuccess || api.argument_buffer(&src, arg) != kSuccess ||
        rc->get_tensor_buffer_packed_size(buffer, &buffer_bytes) != kLiteRtStatusOk ||
        buffer_bytes < inv.output_bytes[j]) {
      return kLiteRtStatusErrorRuntimeFailure;
    }
    if (LiteRtStatus s = locks.Lock(buffer, kLiteRtTensorBufferLockModeWrite, &host); s != kLiteRtStatusOk) {
      return s;
    }
    if (!inv.device->ToHost(host, src, inv.output_bytes[j])) return kLiteRtStatusErrorRuntimeFailure;
  }
  if (ProfileEnabled()) {
    size_t in_bytes = 0, out_bytes = 0;
    for (const auto& st : inv.input_staging) in_bytes += st.bytes;
    for (size_t b : inv.output_bytes) out_bytes += b;
    std::fprintf(stderr, "[amd-prof] ctx=%d in_us=%lld launch_us=%lld sync_us=%lld out_us=%lld in_bytes=%zu out_bytes=%zu\n", inv.prof_id,
                 Us(t0, t1), Us(t1, t2), Us(t2, t3), Us(t3, Clock::now()), in_bytes, out_bytes);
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
    LiteRtDispatchInterfaceId interface_id, LiteRtApiVersion litert_runtime_version,
    LiteRtInterface* out_interface) {
  if (!out_interface) return kLiteRtStatusErrorInvalidArgument;
  if (litert_runtime_version.major >= 1 && interface_id == kLiteRtInterfaceBasic) {
    *out_interface = &kAmdDispatchInterfaceV1;
    return kLiteRtStatusOk;
  }
  return kLiteRtStatusErrorUnsupported;
}
