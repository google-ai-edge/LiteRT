// Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "litert/vendors/qualcomm/core/context_config_builder.h"

#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "HTP/QnnHtpContext.h"  // from @qairt
#include "litert/vendors/qualcomm/core/utils/log.h"

namespace qnn {

HtpConcurrentDeserializationPatchConfig::
    HtpConcurrentDeserializationPatchConfig(std::string_view patch_path)
    : config_(QNN_HTP_CONTEXT_CUSTOM_CONFIG_INIT) {
  config_.option =
      QNN_HTP_CONTEXT_CONFIG_OPTION_CONCURRENT_DESERIALIZATION_PATCH;
  config_.concurrentDeserializationPatchFd = -1;
#if defined(_WIN32)
  QNN_LOG_WARNING("Concurrent deserialization patch is unsupported on Windows");
#else
  const std::string path(patch_path);
  config_.concurrentDeserializationPatchFd =
      open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
  if (!IsOpen()) {
    QNN_LOG_WARNING("Failed to open concurrent deserialization patch: %s",
                    path.c_str());
  }
#endif
}

HtpConcurrentDeserializationPatchConfig::
    ~HtpConcurrentDeserializationPatchConfig() {
#if !defined(_WIN32)
  if (IsOpen()) {
    close(config_.concurrentDeserializationPatchFd);
  }
#endif
}

ContextConfigs::ContextConfigs(std::vector<ContextConfigVariant> entries)
    : entries_(std::move(entries)) {
  // `entries_` is final from here on, so the pointers that BuildQnnConfig()
  // hands out into the wrappers stay valid for the lifetime of this object.
  configs_.reserve(entries_.size());
  for (auto& entry : entries_) {
    configs_.push_back(std::visit(
        [](auto& config) { return config.BuildQnnConfig(); }, entry));
  }

  config_ptrs_.reserve(configs_.size() + 1);
  for (const auto& config : configs_) {
    config_ptrs_.push_back(&config);
  }
  config_ptrs_.push_back(nullptr);
}

}  // namespace qnn
