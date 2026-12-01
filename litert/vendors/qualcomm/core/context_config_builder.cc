// Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "litert/vendors/qualcomm/core/context_config_builder.h"

#include <utility>
#include <variant>
#include <vector>

namespace qnn {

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
