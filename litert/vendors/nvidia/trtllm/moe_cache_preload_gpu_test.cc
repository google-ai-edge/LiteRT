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

#include "litert/vendors/nvidia/trtllm/moe_cache_gpu_test_util.h"

#include <gtest/gtest.h>

namespace litert::nvidia::moe_cache::test {
namespace {

// Run alone in a fresh process: an earlier test could warm the publisher
// and mask a lazy kernel load behind an already active wait.
TEST_F(MoeCacheGpuTest, FirstPublishUnderAnActiveWaitSucceeds) {
  CheckConcurrentPublication(/*delay_ms=*/20);
}

}  // namespace
}  // namespace litert::nvidia::moe_cache::test
