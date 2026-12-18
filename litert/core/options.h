// Copyright 2025 Google LLC.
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

#ifndef ODML_LITERT_LITERT_CORE_COMPILATION_OPTIONS_H_
#define ODML_LITERT_LITERT_CORE_COMPILATION_OPTIONS_H_

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "litert/c/litert_common.h"
#include "litert/c/litert_custom_op_kernel.h"
#include "litert/c/litert_op_resolver.h"
#include "litert/cc/internal/scoped_weight_source.h"

namespace weight_loader {
class WeightLoader;
class WebWeightUploader;
}  // namespace weight_loader

// New structure to define a binding between a tensor name and an external
// buffer.
struct LiteRtExternalTensorBinding {
  // The name of the signature in the TFLite model.
  std::string signature_name;
  // The name of the tensor in the TFLite model graph.
  std::string tensor_name;
  // Pointer to the external data buffer. The lifetime of this buffer must
  // exceed the lifetime of the CompiledModel.
  void* data;
  // Size of the external data buffer in bytes. This must match the tensor's
  // expected size.
  size_t size_bytes;
};

struct TfLiteRegistration;
struct TfLiteOperator;

namespace tflite {
class MutableOpResolver;
}  // namespace tflite

// The layout of this struct is compiled into client SDKs that are already
// released, so it is part of the client/runtime ABI. Do not reorder, remove or
// resize existing fields. Add new fields at the end only, and update the
// expected offsets in options_test.cc in the same change.
//
// LINT.IfChange(layout)
struct LiteRtOptionsT {
  struct CustomOpOption {
    std::string op_name;
    int op_version;
    void* user_data;
    LiteRtCustomOpKernel op_kernel;
  };

  // Schema version of compilation options, used by CompilationCache as part of
  // the cache key fingerprint (see compilation_cache.cc).
  //
  // Note: While LiteRtOptionsT is represented as an opaque handle in public C
  // APIs, fields accessed directly by inline methods in cc/litert_options.h
  // (such as weight_loader, scoped_weight_source, and weight_in_memory_map)
  // must keep stable offsets across client SDK and runtime builds.
  //
  // This should be updated every time a field is added/edited:
  // - Renaming a field: increment patch;
  // - Adding or deprecating a field: set patch to 0, increment minor.
  // - Breaking layout compatibility or invalidating cached compiled models:
  //   set patch and minor to 0, increment major.
  //
  // Note: Only changes to version.major invalidate the CompilationCache;
  // minor updates do not impact cache keys. Changing a default value does not
  // impact the version.
  LiteRtApiVersion version = {.major = 1, .minor = 1, .patch = 0};
  LiteRtHwAcceleratorSet hardware_accelerators = kLiteRtHwAcceleratorNone;
  LiteRtOpaqueOptions options = nullptr;
  std::vector<CustomOpOption> custom_op_options;
  std::vector<const TfLiteRegistration*> custom_tflite_op_registrations;
  std::vector<const TfLiteOperator*> custom_tflite_op_operators;
  std::vector<LiteRtExternalTensorBinding> external_tensor_bindings;
  // Non-owning pointer used to expose the runtime's WeightLoader to delegates.
  // It may be set by compiled model when scoped_weight_source is set, or by the
  // client if they want to load weights from their own sources.
  weight_loader::WeightLoader* weight_loader = nullptr;
  // Optional scoped weight source when external weights are packed into a
  // single file with group sections.
  std::unique_ptr<litert::ScopedWeightSource> scoped_weight_source;
  // Optional in-memory weight map for heap weight loading.
  // This points to a weight_loader::WeightInMemoryMap. Keep it type-erased so
  // the public no-Abseil C++ headers do not need Abseil merely to describe the
  // otherwise opaque runtime options object.
  const void* weight_in_memory_map = nullptr;
  // When non-empty, only the subgraphs directly referenced by these signatures
  // are active for runtime delegation. An empty container means no selection.
  // The initial implementation does not expand the active set to transitively
  // referenced callee subgraphs.
  std::vector<std::string> selected_signature_keys;
  // Optional uploader of the external weights which are not in host memory to
  // WebGPU buffers on the web, shared with the weight loader of the compiled
  // model. When null, the callback registered with
  // weight_loader::RegisterWebWeightUploadCallback() is used. Ignored when
  // `weight_loader` is set by the client.
  // This holds a weight_loader::WebWeightUploader. Keep it type-erased so that
  // runtimes built without external weight support don't pull in any
  // weight_loader symbols (e.g. via the shared_ptr's destructor).
  std::shared_ptr<void> web_weight_uploader;
  // Optional non-owning pointer to an application-provided TFLite
  // MutableOpResolver. When set, CompiledModel copies its registrations into
  // the runtime's op resolver instead of creating the default builtin op
  // resolver.
  const tflite::MutableOpResolver* op_resolver = nullptr;
  struct OpResolverCallbacks {
    LiteRtFindBuiltinOpFunc find_builtin_op = nullptr;
    LiteRtFindCustomOpFunc find_custom_op = nullptr;
    void* user_data = nullptr;
  };
  // Optional C API callbacks representing an application-provided OpResolver.
  // When set, CompiledModel chains these callbacks ahead of the runtime's
  // default builtin op resolver (when available).
  std::optional<OpResolverCallbacks> op_resolver_callbacks;
};
// LINT.ThenChange(options_test.cc)

#endif  // ODML_LITERT_LITERT_CORE_COMPILATION_OPTIONS_H_
