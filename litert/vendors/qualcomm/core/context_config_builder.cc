// Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "litert/vendors/qualcomm/core/context_config_builder.h"

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <cerrno>
#endif

#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "HTP/QnnHtpContext.h"  // from @qairt
#include "litert/vendors/qualcomm/core/utils/log.h"

namespace qnn {

std::optional<HtpConcurrentDeserializationPatchConfig>
HtpConcurrentDeserializationPatchConfig::Open(std::string_view patch_path) {
#if defined(_WIN32)
  QNN_LOG_WARNING("Concurrent deserialization patch is unsupported on Windows");
  return std::nullopt;
#else
  const std::string path(patch_path);
  const int patch_fd = open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
  if (patch_fd < 0) {
    QNN_LOG_WARNING("Failed to open concurrent deserialization patch: %s",
                    path.c_str());
    return std::nullopt;
  }
  // Serializes loads of the same context binary, which share this file.
  // Released when the fd is closed in the destructor.
  int lock_result = 0;
  do {
    lock_result = flock(patch_fd, LOCK_EX);
  } while (lock_result != 0 && errno == EINTR);
  if (lock_result != 0) {
    QNN_LOG_WARNING("Failed to lock concurrent deserialization patch: %s",
                    path.c_str());
    close(patch_fd);
    return std::nullopt;
  }
  return HtpConcurrentDeserializationPatchConfig(patch_fd);
#endif
}

HtpConcurrentDeserializationPatchConfig::
    ~HtpConcurrentDeserializationPatchConfig() {
#if !defined(_WIN32)
  if (config_.concurrentDeserializationPatchFd >= 0) {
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
