/* Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "tensor/models/common/tensor_api_decoder.h"

#if defined(__APPLE__)
#include <TargetConditionals.h>
#include <sys/sysctl.h>
#elif defined(__linux__) && defined(__aarch64__)
#include <sys/auxv.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <cinttypes>
#if defined(_WIN32) || defined(__APPLE__)
#include <cstddef>
#endif
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include "absl/base/no_destructor.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/models/common/hf_config.h"
#include "tensor/models/common/text_decoder_runtime.h"
#include "tensor/models/common/weight_hooks.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::models::common {

absl::string_view DecoderHardwareName(DecoderHardware hardware) {
  switch (hardware) {
    case DecoderHardware::kCpu:
      return "cpu";
    case DecoderHardware::kGpu:
      return "gpu";
  }
  return "unknown";
}

RuntimeOptions DecoderOptions::ToRuntimeOptions() const {
  return RuntimeOptions{
      .model_dir = model_dir,
      .gguf_path = gguf_path,
      .tflite_models = tflite_models,
      .max_seq_len = max_seq_len,
      .prefill_buckets = prefill_buckets,
      .weight_quantization = weight_quantization,
      .quantize_tied_head = quantize_tied_head,
      .head_weight_quantization = head_weight_quantization,
      .ple_weight_quantization = ple_weight_quantization,
      .q4_block_size = q4_block_size,
      .moe_q4_block_size = moe_q4_block_size,
      .load_tokenizer = load_tokenizer,
      .weight_cache_path = weight_cache_path,
      .weight_cache_model_token = weight_cache_model_token};
}

absl::Status ValidateDecoderOptions(const DecoderOptions& options) {
  auto is_valid_q4_block_size = [](int block_size) {
    return block_size == 0 || block_size == 32 || block_size == 64 ||
           block_size == 128 || block_size == 256;
  };
  if (!is_valid_q4_block_size(options.q4_block_size)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "invalid q4_block_size ", options.q4_block_size,
        "; expected 0 (default) or one of {32, 64, 128, 256}"));
  }
  if (!is_valid_q4_block_size(options.moe_q4_block_size)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "invalid moe_q4_block_size ", options.moe_q4_block_size,
        "; expected 0 (default) or one of {32, 64, 128, 256}"));
  }
  return absl::OkStatus();
}

absl::StatusOr<int> TensorApiDecoder::AppendNextToken(
    absl::Span<const int> tokens) {
  LRT_TENSOR_ASSIGN_OR_RETURN(const std::vector<float> logits, Append(tokens));
  if (logits.empty()) {
    return absl::InternalError("Append returned no logits");
  }
  return ArgMax(logits);
}

absl::StatusOr<TopKLogits> TensorApiDecoder::AppendTopK(
    absl::Span<const int> tokens, int top_k) {
  if (top_k <= 0) {
    return absl::InvalidArgumentError("AppendTopK requires top_k > 0");
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(const std::vector<float> logits, Append(tokens));
  if (logits.empty()) {
    return absl::InternalError("Append returned no logits");
  }
  return ExtractTopKLogits(logits, top_k);
}

DecoderRegistry& DecoderRegistry::Instance() {
  static absl::NoDestructor<DecoderRegistry> registry;
  return *registry;
}

void DecoderRegistry::Register(absl::string_view model_type,
                               DecoderFactory factory) {
  absl::MutexLock lock(mutex_);
  factories_[model_type] = std::move(factory);
}

absl::Status DecoderRegistry::TryRegister(absl::string_view model_type,
                                          DecoderFactory factory) {
  if (model_type.empty() || factory == nullptr) {
    return absl::InvalidArgumentError(
        "a decoder registration needs a model type and a factory");
  }
  absl::MutexLock lock(mutex_);
  if (!factories_.try_emplace(model_type, std::move(factory)).second) {
    return absl::AlreadyExistsError(absl::StrCat(
        "a decoder is already registered for model_type '", model_type, "'"));
  }
  return absl::OkStatus();
}

absl::Status DecoderRegistry::Unregister(absl::string_view model_type) {
  absl::MutexLock lock(mutex_);
  if (factories_.erase(model_type) == 0) {
    return absl::NotFoundError(absl::StrCat(
        "no decoder is registered for model_type '", model_type, "'"));
  }
  return absl::OkStatus();
}

bool DecoderRegistry::IsRegistered(absl::string_view model_type) const {
  absl::MutexLock lock(mutex_);
  return factories_.contains(model_type);
}

std::vector<std::string> DecoderRegistry::ModelTypes() const {
  std::vector<std::string> types;
  {
    absl::MutexLock lock(mutex_);
    types.reserve(factories_.size());
    for (const auto& [type, factory] : factories_) {
      types.push_back(type);
    }
  }
  std::sort(types.begin(), types.end());
  return types;
}

absl::StatusOr<std::unique_ptr<TensorApiDecoder>> DecoderRegistry::Create(
    absl::string_view model_type, const DecoderOptions& options) const {
  LRT_TENSOR_RETURN_IF_ERROR(ValidateDecoderOptions(options));
  DecoderFactory factory;
  {
    absl::MutexLock lock(mutex_);
    if (auto it = factories_.find(model_type); it != factories_.end()) {
      factory = it->second;
    }
  }
  if (factory == nullptr) {
    return absl::NotFoundError(absl::StrCat(
        "no Tensor API decoder is registered for model_type '", model_type,
        "'; registered: [", absl::StrJoin(ModelTypes(), ", "), "]"));
  }
  return factory(options);
}

absl::StatusOr<std::string> ReadModelType(absl::string_view model_dir) {
  RuntimeOptions options;
  options.model_dir = std::string(model_dir);
  LRT_TENSOR_ASSIGN_OR_RETURN(const std::string json,
                              runtime_internal::ReadConfigJson(options));
  LRT_TENSOR_ASSIGN_OR_RETURN(const HfConfigReader reader,
                              HfConfigReader::Parse(json));
  std::string model_type;
  LRT_TENSOR_RETURN_IF_ERROR(reader.root().Read("model_type", &model_type));
  if (model_type.empty()) {
    LRT_TENSOR_RETURN_IF_ERROR(reader.text().Read("model_type", &model_type));
  }
  if (model_type.empty()) {
    return absl::InvalidArgumentError(
        absl::StrCat(model_dir, " has no model_type"));
  }
  return model_type;
}

DecoderOptions WithDefaultPrefillBuckets(
    DecoderOptions options, absl::Span<const int> default_buckets) {
  if (options.prefill_buckets.empty()) {
    for (const int bucket : default_buckets) {
      if (bucket <= options.max_seq_len) {
        options.prefill_buckets.push_back(bucket);
      }
    }
  }
  return options;
}

DecoderOptions WithDefaultPrefillBuckets(DecoderOptions options) {
  const absl::Span<const int> defaults =
      options.hardware == DecoderHardware::kGpu
          ? absl::MakeConstSpan(kDefaultGpuPrefillBuckets)
          : absl::MakeConstSpan(kDefaultCpuPrefillBuckets);
  return WithDefaultPrefillBuckets(std::move(options), defaults);
}

namespace decoder_internal {

int SelectAppleCpuThreads(int perflevel0_cpus,
                          absl::string_view perflevel1_name,
                          int perflevel1_cpus) {
  if (perflevel0_cpus <= 0) return 0;
  int total_perf = perflevel0_cpus;
  if (perflevel1_name == "Performance" && perflevel1_cpus > 0) {
    total_perf += perflevel1_cpus;
  }
  return std::clamp(total_perf, 1, 16);
}

int SelectWindowsCpuThreads(int physical_cores, int logical_cpus) {
  if (physical_cores > 0) {
    return std::clamp(physical_cores, 1, 16);
  }
  return logical_cpus > 0 ? std::clamp(logical_cpus / 2, 4, 16) : 4;
}

int SelectCpuPrefillThreads(int perf_threads,
                            WeightQuantization weight_quantization, bool is_ios,
                            int total_cpus) {
  if (!is_ios || perf_threads <= 0 || total_cpus <= perf_threads) {
    return perf_threads;
  }
  // XNNPACK blockwise `qb4w` (`q4_0` / default GGUF `kNone`) has no SME/SME2
  // microkernels on Apple Silicon and runs NEON `neondot` with dynamic tile
  // stealing, while warm `CompileBatch()` lowers 6 passes concurrently. Use up
  // to 6 cores on 2P+4E iPhones so efficiency cores help the 2 P-cores.
  if (weight_quantization == WeightQuantization::kQ4_0 ||
      weight_quantization == WeightQuantization::kNone) {
    return std::min(total_cpus, std::max(perf_threads, 6));
  }
  return perf_threads;
}

int SelectCpuDecodeThreads(int num_threads,
                           WeightQuantization weight_quantization,
                           bool is_apple, bool is_ios, bool is_android,
                           bool has_arm_sme2, int total_cpus, bool is_windows,
                           int perf_cores) {
  if (num_threads <= 1) return 0;
  if (is_ios) {
    // iPhones expose 2 performance cores (`num_threads == 2`) plus 4 efficiency
    // cores; memory-bandwidth-bound 1-token decode runs faster on 4 threads
    // (2P+2E) while prefill stays on the 2 performance cores.
    const int target = total_cpus > 0 ? std::min(total_cpus, 4) : 4;
    return target != num_threads ? target : 0;
  }
  int cap = 0;
  if (is_apple) {
    cap = (has_arm_sme2 &&
           weight_quantization == WeightQuantization::kInt4Channel)
              ? 3
              : 4;
  } else if (is_android) {
    cap = 6;
  } else if (is_windows) {
    // Windows pthreadpool synchronizes via condition variables without futex;
    // capping 1-token decode to the performance cluster (up to 4 threads)
    // avoids barrier contention across small per-layer ops.
    cap = perf_cores > 0 ? std::clamp(perf_cores, 2, 4) : 4;
  }
  if (cap <= 0 || num_threads <= cap) return 0;
  return cap;
}

}  // namespace decoder_internal

namespace {

#if defined(_WIN32)
struct WindowsCpuTopology {
  int physical_cores = 0;
  int perf_cores = 0;
};

WindowsCpuTopology DetectWindowsCpuTopology() {
  static const WindowsCpuTopology kTopology = []() {
    WindowsCpuTopology topo;
    HMODULE kernel32 = GetModuleHandleA("kernel32.dll");
    if (kernel32 == nullptr) return topo;
    using GetSystemCpuSetsFn = BOOL(WINAPI*)(PSYSTEM_CPU_SET_INFORMATION, ULONG,
                                             PULONG, HANDLE, ULONG);
    auto get_cpu_sets = reinterpret_cast<GetSystemCpuSetsFn>(
        GetProcAddress(kernel32, "GetSystemCpuSetInformation"));
    if (get_cpu_sets == nullptr) return topo;
    ULONG needed_bytes = 0;
    (void)get_cpu_sets(nullptr, 0, &needed_bytes, GetCurrentProcess(), 0);
    if (needed_bytes == 0) return topo;
    // 8-byte elements keep the 64-bit fields of `SYSTEM_CPU_SET_INFORMATION`
    // aligned.
    std::vector<uint64_t> buffer((needed_bytes + sizeof(uint64_t) - 1) /
                                 sizeof(uint64_t));
    if (!get_cpu_sets(
            reinterpret_cast<PSYSTEM_CPU_SET_INFORMATION>(buffer.data()),
            needed_bytes, &needed_bytes, GetCurrentProcess(), 0)) {
      return topo;
    }
    const auto* const bytes = reinterpret_cast<const std::byte*>(buffer.data());
    // (core key, efficiency class) of each logical processor.
    std::vector<std::pair<uint32_t, BYTE>> cores;
    BYTE min_eff = 255;
    BYTE max_eff = 0;
    for (ULONG off = 0; off + sizeof(DWORD) * 2 <= needed_bytes;) {
      const auto* info =
          reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(bytes + off);
      if (info->Size == 0 || off + info->Size > needed_bytes) break;
      if (info->Type == CpuSetInformation) {
        const uint32_t core_key =
            (static_cast<uint32_t>(info->CpuSet.Group) << 8) |
            static_cast<uint32_t>(info->CpuSet.CoreIndex);
        cores.emplace_back(core_key, info->CpuSet.EfficiencyClass);
        min_eff = std::min(min_eff, info->CpuSet.EfficiencyClass);
        max_eff = std::max(max_eff, info->CpuSet.EfficiencyClass);
      }
      off += info->Size;
    }
    // Logical processors of one physical core share its efficiency class.
    std::sort(cores.begin(), cores.end());
    cores.erase(std::unique(cores.begin(), cores.end()), cores.end());
    topo.physical_cores = static_cast<int>(cores.size());
    if (min_eff < max_eff) {
      topo.perf_cores = static_cast<int>(std::count_if(
          cores.begin(), cores.end(),
          [max_eff](const auto& c) { return c.second == max_eff; }));
    }
    return topo;
  }();
  return kTopology;
}
#endif

}  // namespace

int DefaultCpuThreads() {
#if defined(__APPLE__)
  int perf0 = 0;
  size_t len0 = sizeof(perf0);
  if (sysctlbyname("hw.perflevel0.logicalcpu", &perf0, &len0, nullptr, 0) ==
          0 &&
      perf0 > 0) {
    char level1_name[64] = {};
    size_t name_len = sizeof(level1_name) - 1;
    absl::string_view level1_name_view;
    if (sysctlbyname("hw.perflevel1.name", level1_name, &name_len, nullptr,
                     0) == 0 &&
        name_len > 0) {
      level1_name[name_len] = '\0';
      level1_name_view = absl::string_view(level1_name);
    }
    int perf1 = 0;
    size_t len1 = sizeof(perf1);
    if (sysctlbyname("hw.perflevel1.logicalcpu", &perf1, &len1, nullptr, 0) !=
        0) {
      perf1 = 0;
    }
    const int threads =
        decoder_internal::SelectAppleCpuThreads(perf0, level1_name_view, perf1);
    if (threads > 0) return threads;
  }
#elif defined(_WIN32)
  const WindowsCpuTopology topo = DetectWindowsCpuTopology();
  const int logical_cpus =
      static_cast<int>(std::thread::hardware_concurrency());
  return decoder_internal::SelectWindowsCpuThreads(topo.physical_cores,
                                                   logical_cpus);
#elif defined(__linux__)
  std::vector<uint64_t> freqs;
  uint64_t max_freq = 0;
  for (int cpu = 0; cpu < 128; ++cpu) {
    char path[128];
    std::snprintf(path, sizeof(path),
                  "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq",
                  cpu);
    FILE* fp = std::fopen(path, "r");
    if (fp == nullptr) {
      if (cpu == 0) break;
      continue;
    }
    uint64_t f = 0;
    const int read = std::fscanf(fp, "%" SCNu64, &f);
    std::fclose(fp);
    if (read == 1 && f > 0) {
      freqs.push_back(f);
      max_freq = std::max(max_freq, f);
    }
  }
  if (!freqs.empty()) {
    int perf_cores = 0;
    for (uint64_t f : freqs) {
      if (!(f < 2500000ULL && f * 100 < max_freq * 72)) {
        ++perf_cores;
      }
    }
    if (perf_cores > 0) {
      return std::clamp(perf_cores, 1, 8);
    }
  }
#endif
  const int hw = static_cast<int>(std::thread::hardware_concurrency());
  return hw > 0 ? std::clamp(hw / 2, 4, 8) : 4;
}

int DefaultCpuPrefillThreads(WeightQuantization weight_quantization) {
#if defined(__APPLE__) && defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
  constexpr bool kIsIos = true;
#else
  constexpr bool kIsIos = false;
#endif
  const int perf_threads = DefaultCpuThreads();
  const int total_cpus = static_cast<int>(std::thread::hardware_concurrency());
  return decoder_internal::SelectCpuPrefillThreads(
      perf_threads, weight_quantization, kIsIos, total_cpus);
}

bool HostSupportsArmSme2() {
  static const bool kHasSme2 = []() {
#if defined(__APPLE__) && (defined(__aarch64__) || defined(_M_ARM64))
    int has_sme2 = 0;
    size_t len = sizeof(has_sme2);
    return sysctlbyname("hw.optional.arm.FEAT_SME2", &has_sme2, &len, nullptr,
                        0) == 0 &&
           has_sme2 != 0;
#elif defined(__linux__) && defined(__aarch64__)
    constexpr uint64_t kHwcap2Sme2 = uint64_t{1} << 37;
    return (getauxval(AT_HWCAP2) & kHwcap2Sme2) != 0;
#else
    return false;
#endif
  }();
  return kHasSme2;
}

int DefaultCpuDecodeThreads(int num_threads,
                            WeightQuantization weight_quantization) {
#if defined(__APPLE__)
  constexpr bool kIsApple = true;
#if defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
  constexpr bool kIsIos = true;
#else
  constexpr bool kIsIos = false;
#endif
#else
  constexpr bool kIsApple = false;
  constexpr bool kIsIos = false;
#endif
#if defined(__ANDROID__)
  constexpr bool kIsAndroid = true;
#else
  constexpr bool kIsAndroid = false;
#endif
#if defined(_WIN32)
  constexpr bool kIsWindows = true;
  const int perf_cores = DetectWindowsCpuTopology().perf_cores;
#else
  constexpr bool kIsWindows = false;
  constexpr int perf_cores = 0;
#endif
  const int total_cpus = static_cast<int>(std::thread::hardware_concurrency());
  return decoder_internal::SelectCpuDecodeThreads(
      num_threads, weight_quantization, kIsApple, kIsIos, kIsAndroid,
      HostSupportsArmSme2(), total_cpus, kIsWindows, perf_cores);
}

}  // namespace litert::tensor::models::common
