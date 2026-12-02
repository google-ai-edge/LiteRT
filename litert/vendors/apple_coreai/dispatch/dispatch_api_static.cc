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

#include "litert/vendors/c/litert_dispatch_api.h"

namespace {

// Opt-in static registration for binaries that link the Apple CoreAI dispatch
// implementation directly instead of loading a dynamic library at runtime.
class StaticDispatchInitializer {
 public:
  StaticDispatchInitializer() {
    LiteRtStaticLinkedDispatchQueryInterface = LiteRtDispatchQueryInterface;
  }
};

StaticDispatchInitializer g_dispatch_initializer;

}  // namespace
