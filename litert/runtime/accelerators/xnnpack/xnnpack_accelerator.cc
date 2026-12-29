// Copyright 2025 Google LLC.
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

#include "litert/runtime/accelerators/xnnpack/xnnpack_accelerator.h"

#include <cstring>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <atomic>
#include <chrono>  // NOLINT(build/c++11)
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "litert/runtime/accelerators/xnnpack/windows_cpu_topology.h"
#include "pthreadpool.h"  // from @pthreadpool
#endif  // defined(_WIN32)

#include "litert/c/internal/litert_accelerator_def.h"
#include "litert/c/internal/litert_runtime_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/options/litert_cpu_options.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/runtime/accelerator.h"
#include "litert/runtime/accelerators/accelerator_implementation_helper.h"
#include "litert/runtime/litert_cpu_options.h"
#include "tflite/c/c_api_types.h"
#include "tflite/core/c/common.h"
#include "tflite/delegates/xnnpack/xnnpack_delegate.h"

namespace litert {
namespace {

constexpr const char kCpuAcceleratorName[] = "CpuAccelerator";

#if defined(_WIN32)
// Process-wide Win32 thread-placement and EcoQoS controls for XNNPACK worker
// pools. Entry points are resolved dynamically from kernel32.dll so builds
// targeting older Windows SDKs continue to compile and load cleanly.
class WindowsXnnpackThreadRuntime {
 public:
  struct PowerThrottlingState {
    ULONG version;
    ULONG control_mask;
    ULONG state_mask;
  };
  static constexpr ULONG kPowerThrottlingVersion = 1;
  static constexpr ULONG kPowerThrottlingExecutionSpeed = 0x1;

  using SetProcessInfoFn = BOOL(WINAPI*)(HANDLE, PROCESS_INFORMATION_CLASS,
                                         LPVOID, DWORD);
  using SetThreadInfoFn = BOOL(WINAPI*)(HANDLE, THREAD_INFORMATION_CLASS,
                                        LPVOID, DWORD);
  using GetSystemCpuSetsFn = BOOL(WINAPI*)(PSYSTEM_CPU_SET_INFORMATION, ULONG,
                                           PULONG, HANDLE, ULONG);
  using SetThreadCpuSetsFn = BOOL(WINAPI*)(HANDLE, const ULONG*, ULONG);
  using SetThreadIdealProcessorExFn = BOOL(WINAPI*)(HANDLE, PPROCESSOR_NUMBER,
                                                    PPROCESSOR_NUMBER);

  static const WindowsXnnpackThreadRuntime& Get() {
    static const WindowsXnnpackThreadRuntime* instance =
        new WindowsXnnpackThreadRuntime();
    return *instance;
  }

  void DisableThreadEcoQos() const {
    if (set_thread_info_ == nullptr) return;
    PowerThrottlingState state{kPowerThrottlingVersion,
                               kPowerThrottlingExecutionSpeed, 0};
    (void)set_thread_info_(GetCurrentThread(), ThreadPowerThrottling, &state,
                           sizeof(state));
  }

  void ApplyThreadPlacement(size_t thread_id, size_t num_threads) const {
    DisableThreadEcoQos();
    // Apply P-core CPU set preferences only to delegate-owned worker threads
    // (thread_id > 0) so we do not alter the caller thread's CPU set policy.
    if (thread_id > 0 && set_thread_cpu_sets_ != nullptr &&
        plan_.HasHybridPCores() && num_threads <= plan_.physical_p_cores) {
      static_assert(sizeof(ULONG) == sizeof(uint32_t),
                    "Windows ULONG must match uint32_t");
      (void)set_thread_cpu_sets_(
          GetCurrentThread(),
          reinterpret_cast<const ULONG*>(plan_.p_core_cpu_set_ids.data()),
          static_cast<ULONG>(plan_.p_core_cpu_set_ids.size()));
    }
    if (set_thread_ideal_processor_ex_ != nullptr &&
        !plan_.physical_cores.empty()) {
      const internal::PhysicalCoreSlot& slot =
          plan_.physical_cores[thread_id % plan_.physical_cores.size()];
      PROCESSOR_NUMBER ideal{};
      ideal.Group = slot.group;
      ideal.Number = slot.logical_processor_index;
      ideal.Reserved = 0;
      (void)set_thread_ideal_processor_ex_(GetCurrentThread(), &ideal, nullptr);
    }
  }

 private:
  WindowsXnnpackThreadRuntime() {
    HMODULE kernel32 = GetModuleHandleA("kernel32.dll");
    if (kernel32 == nullptr) return;
    set_process_info_ = reinterpret_cast<SetProcessInfoFn>(
        GetProcAddress(kernel32, "SetProcessInformation"));
    set_thread_info_ = reinterpret_cast<SetThreadInfoFn>(
        GetProcAddress(kernel32, "SetThreadInformation"));
    get_sys_cpu_sets_ = reinterpret_cast<GetSystemCpuSetsFn>(
        GetProcAddress(kernel32, "GetSystemCpuSetInformation"));
    set_thread_cpu_sets_ = reinterpret_cast<SetThreadCpuSetsFn>(
        GetProcAddress(kernel32, "SetThreadSelectedCpuSets"));
    set_thread_ideal_processor_ex_ =
        reinterpret_cast<SetThreadIdealProcessorExFn>(
            GetProcAddress(kernel32, "SetThreadIdealProcessorEx"));

    if (set_process_info_ != nullptr) {
      PowerThrottlingState state{kPowerThrottlingVersion,
                                 kPowerThrottlingExecutionSpeed, 0};
      (void)set_process_info_(GetCurrentProcess(), ProcessPowerThrottling,
                              &state, sizeof(state));
    }

    if (get_sys_cpu_sets_ == nullptr) return;
    ULONG needed_bytes = 0;
    (void)get_sys_cpu_sets_(nullptr, 0, &needed_bytes, GetCurrentProcess(), 0);
    if (needed_bytes == 0) return;

    std::vector<uint64_t> buffer((needed_bytes + sizeof(uint64_t) - 1) /
                                 sizeof(uint64_t));
    if (!get_sys_cpu_sets_(
            reinterpret_cast<PSYSTEM_CPU_SET_INFORMATION>(buffer.data()),
            needed_bytes, &needed_bytes, GetCurrentProcess(), 0)) {
      return;
    }

    std::vector<internal::CpuSetDescriptor> descriptors;
    const auto* bytes = reinterpret_cast<const uint8_t*>(buffer.data());
    for (ULONG off = 0; off + sizeof(DWORD) * 2 <= needed_bytes;) {
      const auto* info =
          reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(bytes + off);
      if (info->Size == 0 || off + info->Size > needed_bytes) break;
      if (info->Type == CpuSetInformation) {
        descriptors.push_back(internal::CpuSetDescriptor{
            static_cast<uint32_t>(info->CpuSet.Id),
            static_cast<uint16_t>(info->CpuSet.Group),
            static_cast<uint8_t>(info->CpuSet.LogicalProcessorIndex),
            static_cast<uint8_t>(info->CpuSet.CoreIndex),
            static_cast<uint8_t>(info->CpuSet.EfficiencyClass),
        });
      }
      off += info->Size;
    }
    plan_ = internal::BuildWindowsCpuTopologyPlan(descriptors);
  }

  SetProcessInfoFn set_process_info_ = nullptr;
  SetThreadInfoFn set_thread_info_ = nullptr;
  GetSystemCpuSetsFn get_sys_cpu_sets_ = nullptr;
  SetThreadCpuSetsFn set_thread_cpu_sets_ = nullptr;
  SetThreadIdealProcessorExFn set_thread_ideal_processor_ex_ = nullptr;
  internal::WindowsCpuTopologyPlan plan_;
};

// Configures each worker thread in the XNNPACK delegate's pthreadpool to opt
// out of EcoQoS power throttling and hint distinct physical cores via
// SetThreadIdealProcessorEx (plus P-core CPU sets on hybrid CPUs). This
// prevents Windows 10 ThreadSeed shifts from co-scheduling pool workers onto
// SMT siblings when earlier threads were spawned before engine creation.
void ConfigureWindowsXnnpackThreadPool(TfLiteDelegate* delegate) {
  if (delegate == nullptr) return;
  pthreadpool_t pool =
      static_cast<pthreadpool_t>(TfLiteXNNPackDelegateGetThreadPool(delegate));
  if (pool == nullptr) return;
  const size_t num_threads = pthreadpool_get_threads_count(pool);
  if (num_threads <= 1) return;

  struct WorkerInitCtx {
    const WindowsXnnpackThreadRuntime* rt;
    size_t num_threads;
    std::chrono::steady_clock::time_point deadline;
    std::unique_ptr<std::atomic<uint8_t>[]> seen;
    std::atomic<size_t> arrived{0};
  };

  auto seen = std::make_unique<std::atomic<uint8_t>[]>(num_threads);
  for (size_t i = 0; i < num_threads; ++i) {
    seen[i].store(0, std::memory_order_relaxed);
  }
  WorkerInitCtx ctx{
      &WindowsXnnpackThreadRuntime::Get(),
      num_threads,
      std::chrono::steady_clock::now() + std::chrono::milliseconds(10),
      std::move(seen),
  };

  pthreadpool_parallelize_1d_with_thread(
      pool,
      [](void* raw, size_t thread_id, size_t /*item*/) {
        auto* c = static_cast<WorkerInitCtx*>(raw);
        if (thread_id >= c->num_threads ||
            c->seen[thread_id].exchange(1, std::memory_order_acq_rel) != 0) {
          return;
        }
        c->rt->ApplyThreadPlacement(thread_id, c->num_threads);
        c->arrived.fetch_add(1, std::memory_order_acq_rel);
        // Yield briefly so sibling workers pick up their own item instead of
        // one fast thread stealing all items.
        while (c->arrived.load(std::memory_order_acquire) < c->num_threads &&
               std::chrono::steady_clock::now() < c->deadline) {
          SwitchToThread();
        }
      },
      &ctx, num_threads, /*flags=*/0);
}
#endif  // defined(_WIN32)

struct CpuAcceleratorVersion {
  static constexpr int kMajor = 1;
  static constexpr int kMinor = 0;
  static constexpr int kPatch = 0;
  static constexpr LiteRtApiVersion kVersion = {kMajor, kMinor, kPatch};
};

class CpuAccelerator final
    : public internal::AcceleratorImplementationHelper<
          CpuAccelerator, kCpuAcceleratorName, CpuAcceleratorVersion,
          kLiteRtHwAcceleratorCpu> {
 public:
  CpuAccelerator() = default;

  static Expected<Ptr> Create() { return Allocate(); }

  // C API

  // Creates a Dispatch delegate instance.
  static LiteRtStatus CreateDelegate(LiteRtRuntimeContext* runtime_context,
                                     LiteRtEnvironment env,
                                     LiteRtAcceleratorConst accelerator,
                                     LiteRtOptions options,
                                     LiteRtDelegateWrapper* delegate_wrapper) {
    LITERT_RETURN_IF_ERROR(delegate_wrapper != nullptr,
                           ErrorStatusBuilder::InvalidArgument())
        << "Delegate wrapper pointer is null.";
    LITERT_RETURN_IF_ERROR(accelerator != nullptr,
                           ErrorStatusBuilder::InvalidArgument())
        << "Accelerator handle is invalid.";
    LITERT_RETURN_IF_ERROR(accelerator->env != nullptr,
                           ErrorStatusBuilder::InvalidArgument())
        << "Accelerator is not registered to an environment.";

    LiteRtOpaqueOptions opaque_options;
    LITERT_RETURN_IF_ERROR(
        runtime_context->get_opaque_options(options, &opaque_options));
    const void* cpu_options_data = nullptr;
    const auto options_data_status = runtime_context->find_opaque_options_data(
        opaque_options, LrtGetCpuOptionsIdentifier(),
        const_cast<void**>(&cpu_options_data));

    LiteRtCpuOptionsT parsed_options;
    switch (options_data_status) {
      case kLiteRtStatusOk:
        if (cpu_options_data) {
          const char* toml_str = static_cast<const char*>(cpu_options_data);
          LITERT_RETURN_IF_ERROR(litert::internal::ParseLiteRtCpuOptions(
              toml_str, strlen(toml_str), &parsed_options));
        }
        break;
      case kLiteRtStatusErrorNotFound:
        break;
      default:
        return options_data_status;
    }

    if (parsed_options.kernel_mode != kLiteRtCpuKernelModeDelegate) {
      *delegate_wrapper = nullptr;
      return kLiteRtStatusOk;
    }

    auto xnn_options = parsed_options.xnn;
    TfLiteOpaqueDelegate* xnnpack_delegate =
        TfLiteXNNPackDelegateCreate(&xnn_options);
    LITERT_RETURN_IF_ERROR(xnnpack_delegate != nullptr,
                           ErrorStatusBuilder(kLiteRtStatusErrorRuntimeFailure))
        << "XNNPack delegate failed to be created.";

#if defined(_WIN32)
    ConfigureWindowsXnnpackThreadPool(
        reinterpret_cast<TfLiteDelegate*>(xnnpack_delegate));
#endif  // defined(_WIN32)

    const bool use_single_delegate_hint =
        parsed_options.hint_fully_delegated_to_single_delegate &&
        !parsed_options.enable_ynnpack;
    if (use_single_delegate_hint) {
      reinterpret_cast<TfLiteDelegate*>(xnnpack_delegate)->flags |=
          kTfLiteDelegateFlagsHintFullyDelegatedToSingleDelegate;
    }

    LITERT_RETURN_IF_ERROR(runtime_context->wrap_delegate(
        xnnpack_delegate, TfLiteXNNPackDelegateDelete, delegate_wrapper));

    return kLiteRtStatusOk;
  }

  // Returns true to indicate the XNNPack delegate is responsible for JIT
  // compilation.
  static LiteRtStatus IsTfLiteDelegateResponsibleForJitCompilation(
      LiteRtAcceleratorConst accelerator, bool* does_jit_compilation) {
    LITERT_RETURN_IF_ERROR(does_jit_compilation,
                           litert::ErrorStatusBuilder::InvalidArgument())
        << "`does_jit_compilation` pointer is null.";
#if defined(__EMSCRIPTEN__)
    // Xnnpack is always applied to Web.
    *does_jit_compilation = false;
#else
    *does_jit_compilation = true;
#endif  // defined(__EMSCRIPTEN__)
    return kLiteRtStatusOk;
  }
};

}  // namespace
}  // namespace litert

extern "C" {

// Discovery C object for the CPU (XNNPack) accelerator by LiteRT.
// This object is used by the LiteRT environment constructor.
static const LiteRtAcceleratorDef LiteRtCpuAcceleratorImpl = {
    .abi_header =
        {
            .struct_size = sizeof(LiteRtAcceleratorDefV1),
            .major_version = 1,
            .minor_version = 0,
            .reserved = 0,
        },
    .get_name = litert::CpuAccelerator::GetName,
    .get_version = litert::CpuAccelerator::GetVersion,
    .get_hardware_support = litert::CpuAccelerator::GetHardwareSupport,
    .is_tflite_delegate_responsible_for_jit_compilation =
        litert::CpuAccelerator::IsTfLiteDelegateResponsibleForJitCompilation,
    .create_delegate = litert::CpuAccelerator::CreateDelegate,
    .buffer_handlers =
        {
            .create_func = nullptr,
            .destroy_func = nullptr,
            .lock_func = nullptr,
            .unlock_func = nullptr,
            .clear_func = nullptr,
            .import_func = nullptr,
            .device_tag = kLiteRtEnvOptionTagNull,
            .queue_tag = kLiteRtEnvOptionTagNull,
            .num_supported_buffer_types = 0,
        },
};

// Accelerator definition pointer referenced by cpu_registry.cc.
const LiteRtAcceleratorDef* LiteRtStaticLinkedAcceleratorXnnpackDef =
    &LiteRtCpuAcceleratorImpl;

}  // extern "C"
