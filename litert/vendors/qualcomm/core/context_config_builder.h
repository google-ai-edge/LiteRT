// Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef ODML_LITERT_LITERT_VENDORS_QUALCOMM_CORE_CONTEXT_CONFIG_BUILDER_H_
#define ODML_LITERT_LITERT_VENDORS_QUALCOMM_CORE_CONTEXT_CONFIG_BUILDER_H_

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

// clang-format off
#include "QnnCommon.h"  // from @qairt
#include "QnnContext.h"  // from @qairt
#include "GPU/QnnGpuContext.h"  // from @qairt
#include "HTP/QnnHtpContext.h"  // from @qairt
// clang-format on
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/vendors/qualcomm/core/common.h"

namespace qnn {

// Every wrapper below owns the payload that its QnnContext_Config_t points to
// and exposes `QnnContext_Config_t BuildQnnConfig()`. BuildQnnConfig() may
// return pointers into the wrapper itself, so it must only be called once the
// wrapper has reached its final address (see ContextConfigs).

class PriorityConfig {
 public:
  explicit PriorityConfig(Qnn_Priority_t priority) : priority_(priority) {}

  QnnContext_Config_t BuildQnnConfig() {
    QnnContext_Config_t config = QNN_CONTEXT_CONFIG_INIT;
    config.option = QNN_CONTEXT_CONFIG_OPTION_PRIORITY;
    config.priority = priority_;
    return config;
  }

 private:
  Qnn_Priority_t priority_;
};

// Loads only the named graphs of a context binary.
class EnableGraphsConfig {
 public:
  explicit EnableGraphsConfig(std::vector<std::string> names)
      : names_(std::move(names)) {}

  QnnContext_Config_t BuildQnnConfig() {
    name_ptrs_.clear();
    name_ptrs_.reserve(names_.size() + 1);
    for (const std::string& name : names_) {
      name_ptrs_.push_back(name.c_str());
    }
    name_ptrs_.push_back(nullptr);

    QnnContext_Config_t config = QNN_CONTEXT_CONFIG_INIT;
    config.option = QNN_CONTEXT_CONFIG_ENABLE_GRAPHS;
    config.enableGraphs = name_ptrs_.data();
    return config;
  }

 private:
  std::vector<std::string> names_;
  std::vector<const char*> name_ptrs_;
};

class GpuPerformanceConfig {
 public:
  explicit GpuPerformanceConfig(GpuPerformanceMode performance_mode)
      : config_(QNN_GPU_CONTEXT_CUSTOM_CONFIG_INIT) {
    config_.option = QNN_GPU_CONTEXT_CONFIG_OPTION_PERF_HINT;
    config_.perfHint = ToQnnPerfHint(performance_mode);
  }

  QnnContext_Config_t BuildQnnConfig() {
    QnnContext_Config_t config = QNN_CONTEXT_CONFIG_INIT;
    config.option = QNN_CONTEXT_CONFIG_OPTION_CUSTOM;
    config.customConfig = &config_;
    return config;
  }

 private:
  static QnnGpuContext_PerfHint_t ToQnnPerfHint(GpuPerformanceMode mode) {
    switch (mode) {
      case GpuPerformanceMode::kHigh:
        return QNN_GPU_CONTEXT_PERF_HINT_HIGH;
      case GpuPerformanceMode::kNormal:
        return QNN_GPU_CONTEXT_PERF_HINT_NORMAL;
      case GpuPerformanceMode::kLow:
        return QNN_GPU_CONTEXT_PERF_HINT_LOW;
      case GpuPerformanceMode::kDefault:
        return QNN_GPU_CONTEXT_PERF_HINT_HIGH;
    }
    return QNN_GPU_CONTEXT_PERF_HINT_HIGH;
  }

  QnnGpuContext_CustomConfig_t config_;
};

class HtpWeightSharingConfig {
 public:
  explicit HtpWeightSharingConfig(bool enabled)
      : config_(QNN_HTP_CONTEXT_CUSTOM_CONFIG_INIT) {
    config_.option = QNN_HTP_CONTEXT_CONFIG_OPTION_WEIGHT_SHARING_ENABLED;
    config_.weightSharingEnabled = enabled;
  }

  QnnContext_Config_t BuildQnnConfig() {
    QnnContext_Config_t config = QNN_CONTEXT_CONFIG_INIT;
    config.option = QNN_CONTEXT_CONFIG_OPTION_CUSTOM;
    config.customConfig = &config_;
    return config;
  }

 private:
  QnnHtpContext_CustomConfig_t config_;
};

class HtpFileReadMemoryBudgetConfig {
 public:
  explicit HtpFileReadMemoryBudgetConfig(uint32_t budget_mb)
      : config_(QNN_HTP_CONTEXT_CUSTOM_CONFIG_INIT) {
    config_.option = QNN_HTP_CONTEXT_CONFIG_OPTION_FILE_READ_MEMORY_BUDGET;
    config_.fileReadMemoryBudgetInMb = budget_mb;
  }

  QnnContext_Config_t BuildQnnConfig() {
    QnnContext_Config_t config = QNN_CONTEXT_CONFIG_INIT;
    config.option = QNN_CONTEXT_CONFIG_OPTION_CUSTOM;
    config.customConfig = &config_;
    return config;
  }

 private:
  QnnHtpContext_CustomConfig_t config_;
};

class HtpInitAccelerationConfig {
 public:
  explicit HtpInitAccelerationConfig(bool enabled)
      : config_(QNN_HTP_CONTEXT_CUSTOM_CONFIG_INIT) {
    config_.option = QNN_HTP_CONTEXT_CONFIG_OPTION_INIT_ACCELERATION;
    config_.initAcceleration = enabled;
  }

  QnnContext_Config_t BuildQnnConfig() {
    QnnContext_Config_t config = QNN_CONTEXT_CONFIG_INIT;
    config.option = QNN_CONTEXT_CONFIG_OPTION_CUSTOM;
    config.customConfig = &config_;
    return config;
  }

 private:
  QnnHtpContext_CustomConfig_t config_;
};

class HtpConcurrentDeserializationPatchConfig {
 public:
  // Returns nullopt if the file cannot be opened or locked.
  static std::optional<HtpConcurrentDeserializationPatchConfig> Open(
      std::string_view patch_path);
  HtpConcurrentDeserializationPatchConfig(
      HtpConcurrentDeserializationPatchConfig&& other) noexcept
      : config_(other.config_) {
    other.config_.concurrentDeserializationPatchFd = -1;
  }
  HtpConcurrentDeserializationPatchConfig& operator=(
      HtpConcurrentDeserializationPatchConfig&&) = delete;
  ~HtpConcurrentDeserializationPatchConfig();

  QnnContext_Config_t BuildQnnConfig() {
    QnnContext_Config_t config = QNN_CONTEXT_CONFIG_INIT;
    config.option = QNN_CONTEXT_CONFIG_OPTION_CUSTOM;
    config.customConfig = &config_;
    return config;
  }

 private:
  explicit HtpConcurrentDeserializationPatchConfig(int patch_fd)
      : config_(QNN_HTP_CONTEXT_CUSTOM_CONFIG_INIT) {
    config_.option =
        QNN_HTP_CONTEXT_CONFIG_OPTION_CONCURRENT_DESERIALIZATION_PATCH;
    config_.concurrentDeserializationPatchFd = patch_fd;
  }

  QnnHtpContext_CustomConfig_t config_;
};

using ContextConfigVariant =
    std::variant<PriorityConfig, EnableGraphsConfig, GpuPerformanceConfig,
                 HtpWeightSharingConfig, HtpFileReadMemoryBudgetConfig,
                 HtpInitAccelerationConfig,
                 HtpConcurrentDeserializationPatchConfig>;

class ContextConfigsBuilder;

// Immutable, null-terminated QNN context config list. The container owns all
// config payloads referenced by Data().
class ContextConfigs {
 public:
  ContextConfigs(const ContextConfigs&) = delete;
  ContextConfigs& operator=(const ContextConfigs&) = delete;
  ContextConfigs(ContextConfigs&&) = delete;
  ContextConfigs& operator=(ContextConfigs&&) = delete;

  absl::Span<const QnnContext_Config_t* const> NullTerminatedConfigs() const {
    return absl::MakeConstSpan(config_ptrs_);
  }

 private:
  friend class ContextConfigsBuilder;

  explicit ContextConfigs(std::vector<ContextConfigVariant> entries);

  std::vector<ContextConfigVariant> entries_;
  std::vector<QnnContext_Config_t> configs_;
  std::vector<const QnnContext_Config_t*> config_ptrs_;
};

class ContextConfigsBuilder {
 public:
  ContextConfigsBuilder() = default;
  ContextConfigsBuilder(ContextConfigsBuilder&&) = default;
  ContextConfigsBuilder& operator=(ContextConfigsBuilder&&) = default;
  ContextConfigsBuilder(const ContextConfigsBuilder&) = delete;
  ContextConfigsBuilder& operator=(const ContextConfigsBuilder&) = delete;

  template <typename T, typename... Args>
  ContextConfigsBuilder& Emplace(Args&&... args) {
    entries_.emplace_back(std::in_place_type<T>, std::forward<Args>(args)...);
    return *this;
  }

  ContextConfigs Build() && { return ContextConfigs(std::move(entries_)); }

 private:
  std::vector<ContextConfigVariant> entries_;
};

}  // namespace qnn

#endif  // ODML_LITERT_LITERT_VENDORS_QUALCOMM_CORE_CONTEXT_CONFIG_BUILDER_H_
