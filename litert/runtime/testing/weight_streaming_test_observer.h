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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_RUNTIME_TESTING_WEIGHT_STREAMING_TEST_OBSERVER_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_RUNTIME_TESTING_WEIGHT_STREAMING_TEST_OBSERVER_H_

#include <stddef.h>
#include <stdint.h>

#include "litert/c/litert_common.h"

// How a test watches what a compiler plugin and a dispatch library are given
// while a compiled model is created.
//
// LiteRT loads compiler plugins and dispatch libraries from shared libraries,
// so a test cannot hand them a fake. Instead the test attaches an opaque
// options node with the identifier below whose payload is a pointer to this
// struct, and the test plugin (weight_streaming_test_plugin.cc) and the test
// dispatch library (weight_streaming_test_dispatch.cc) call back through it.
// They do nothing else of interest: what they were given is examined by the
// test, in the test, with the regular LiteRT API.

#ifdef __cplusplus
extern "C" {
#endif

#define LITERT_WEIGHT_STREAMING_TEST_OBSERVER_ID \
  "litert.test.weight_streaming_observer"

typedef struct LiteRtWeightStreamingTestObserver {
  // Passed back to every callback.
  void* user_data;

  // The test plugin was created, with these options.
  void (*on_plugin_create)(void* user_data, LiteRtOptions options);

  // The test plugin compiles a partition that reads a constant: the id of
  // the buffer of its weights (LiteRtGetWeightsBufferId) and how many bytes
  // of weights the plugin can see.
  void (*on_compile_constant)(void* user_data, int32_t buffer_id,
                              size_t num_bytes);

  // The test plugin compiled `num_partitions` partitions.
  void (*on_compile)(void* user_data, int num_partitions);

  // The test dispatch library creates a device context, with these options.
  void (*on_device_context_create)(void* user_data, LiteRtOptions options);
} LiteRtWeightStreamingTestObserver;

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_RUNTIME_TESTING_WEIGHT_STREAMING_TEST_OBSERVER_H_
