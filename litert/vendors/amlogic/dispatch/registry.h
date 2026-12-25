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

// Handle table for dispatch resources such as tensor buffers. Equal values
// share one handle. Each Register of that value increments a reference count,
// and Unregister frees the slot only after every Register has been matched.
template <typename H, typename V>
class Registry {
 public:
  Expected<H> Register(const V& value) {
    // Dedup by value: an already-registered value keeps its handle.
    for (size_t i = 0; i < entries_.size(); ++i) {
      if (entries_[i].used && (entries_[i].value == value)) {
        ++entries_[i].ref_count;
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
        entry.ref_count = 1;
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
        static_cast<size_t>(handle) >= entries_.size() ||
        !entries_[handle].used) {
      return Unexpected(kLiteRtStatusErrorNotFound, "Unexpected handle");
    }
    Entry& entry = entries_[handle];
    if (entry.ref_count > 1) {
      --entry.ref_count;
      return {};
    }
    entry.used = false;
    entry.ref_count = 0;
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
    int ref_count;
    explicit Entry(const V& v) : value(v), used(true), ref_count(1) {}
  };

  std::vector<Entry> entries_;
};

}  // namespace litert::amlogic

#endif  // LITERT_VENDORS_AMLOGIC_DISPATCH_REGISTRY_H_
