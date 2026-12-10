// Copyright 2026 Amlogic, Inc.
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

#ifndef LITERT_VENDORS_AMLOGIC_DISPATCH_REGISTRY_H_
#define LITERT_VENDORS_AMLOGIC_DISPATCH_REGISTRY_H_

#include <cstddef>
#include <vector>

#include "litert/cc/litert_expected.h"

namespace litert::amlogic {

// Handle table for dispatch resources such as tensor buffers. A handle is
// the identity of its registered value: registering an equal value again
// returns the existing handle instead of a new slot, so one Unregister of
// that handle frees the slot for every holder of the same value. Callers
// must therefore register and unregister in matched pairs per value; the
// only caller, the LiteRt runtime dispatch path, already does so — it reuses
// a buffer's existing handle instead of re-registering and releases a handle
// only once no tensor binding or user registration still refers to it.
template <typename H, typename V>
class Registry {
 public:
  Expected<H> Register(const V& value) {
    // Dedup by value: an already-registered value keeps its handle, so the
    // handle stays the stable identity of the registered resource.
    for (size_t i = 0; i < entries_.size(); ++i) {
      if (entries_[i].used && (entries_[i].value == value)) {
        return static_cast<H>(i);
      }
    }
    // TODO: improve this linear search by keeping an index to the first unused
    // element.
    for (size_t i = 0; i < entries_.size(); ++i) {
      auto& entry = entries_[i];
      if (!entry.used) {
        entry.value = value;
        entry.used = true;
        return static_cast<H>(i);
      }
    }
    // Grow the set of entries.
    H handle = static_cast<H>(entries_.size());
    entries_.emplace_back(value);
    return handle;
  }

  Expected<void> Unregister(H handle) {
    if (static_cast<std::ptrdiff_t>(handle) < 0 ||
        static_cast<size_t>(handle) >= entries_.size()) {
      return Unexpected(kLiteRtStatusErrorNotFound, "Unexpected handle");
    }
    entries_[handle].used = false;
    return {};
  }

  Expected<V*> Get(H handle) {
    if (static_cast<std::ptrdiff_t>(handle) < 0 ||
        static_cast<size_t>(handle) >= entries_.size() ||
        !entries_[handle].used) {
      return Unexpected(kLiteRtStatusErrorNotFound, "Unexpected handle");
    }
    return &entries_[handle].value;
  }

 private:
  struct Entry {
    V value;
    bool used;
    explicit Entry(const V& v) : value(v), used(true) {}
  };

  std::vector<Entry> entries_;
};

}  // namespace litert::amlogic

#endif  // LITERT_VENDORS_AMLOGIC_DISPATCH_REGISTRY_H_
