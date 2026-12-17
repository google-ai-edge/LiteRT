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

#include "litert/vendors/apple_coreai/dispatch/testing/fake_coreai_runtime.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>  // NOLINT
#include <limits>
#include <memory>
#include <string>
#include <system_error>  // NOLINT
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/synchronization/notification.h"  // from @com_google_absl
#include "litert/vendors/apple_coreai/dispatch/coreai_runtime_wrapper.h"

namespace litert::apple_coreai::fake_runtime {

FakeRuntimeState& RuntimeState() {
  static auto* state = new FakeRuntimeState();
  return *state;
}

void ResetRuntimeState() {
  auto& s = RuntimeState();
  absl::MutexLock lock(s.mu);
  s.model_load_count = 0;
  s.model_destroy_count = 0;
  s.last_compute_unit = -1;
  s.last_keep_model_cache = -1;
  s.last_loaded_path.clear();
  s.last_use_borrowed_io = -1;
  s.last_input_names.clear();
  s.last_output_names.clear();
  s.loads_in_progress = 0;
  s.max_concurrent_loads = 0;
  s.load_gate = nullptr;
  s.run_entered = nullptr;
  s.run_gate = nullptr;
}

}  // namespace litert::apple_coreai::fake_runtime

namespace {

// IEEE float16 bits of `value`, rounded to nearest even (test data only: no
// subnormal outputs, which flush to zero).
uint16_t FloatToHalf(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const int32_t exponent =
      static_cast<int32_t>((bits >> 23) & 0xffu) - 127 + 15;
  uint32_t mantissa = bits & 0x7fffffu;
  if (exponent <= 0) return static_cast<uint16_t>(sign);
  if (exponent >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
  uint32_t half = (static_cast<uint32_t>(exponent) << 10) | (mantissa >> 13);
  const uint32_t rest = mantissa & 0x1fffu;
  if (rest > 0x1000u || (rest == 0x1000u && (half & 1u))) ++half;
  return static_cast<uint16_t>(sign | half);
}

using ::litert::apple_coreai::fake_runtime::RuntimeState;

void SetBridgeError(const char** error_msg, absl::string_view message) {
  if (error_msg == nullptr) {
    return;
  }
  char* copy = static_cast<char*>(std::malloc(message.size() + 1));
  if (copy != nullptr) {
    std::memcpy(copy, message.data(), message.size());
    copy[message.size()] = '\0';
  }
  *error_msg = copy;
}

size_t DtypeElementBytes(absl::string_view dtype) {
  if (dtype == "float32" || dtype == "int32" || dtype == "uint32") {
    return 4;
  }
  if (dtype == "float16" || dtype == "int16" || dtype == "uint16") {
    return 2;
  }
  if (dtype == "int64" || dtype == "uint64") {
    return 8;
  }
  if (dtype == "int8" || dtype == "uint8" || dtype == "bool") {
    return 1;
  }
  return 0;
}

// Owned storage may be shared by several buffer views, which different threads
// lock, clear and run concurrently, so its state is guarded by `mu_`.
class FakeOwnedStorage {
 public:
  explicit FakeOwnedStorage(size_t cap) {
    const size_t alloc = cap > 0 ? ((cap + 63) / 64) * 64 : 64;
    void* ptr = nullptr;
    if (posix_memalign(&ptr, 64, alloc) == 0 && ptr != nullptr) {
      data_ = ptr;
      std::memset(data_, 0, alloc);
    }
  }

  FakeOwnedStorage(const FakeOwnedStorage&) = delete;
  FakeOwnedStorage& operator=(const FakeOwnedStorage&) = delete;

  ~FakeOwnedStorage() { std::free(data_); }

  void* data() const { return data_; }

  // Fails while a run or clear is in progress.
  bool LockCpu() {
    absl::MutexLock lock(mu_);
    if (running_) return false;
    ++cpu_locks_;
    return true;
  }

  // Fails if the storage is not CPU locked.
  bool UnlockCpu() {
    absl::MutexLock lock(mu_);
    if (cpu_locks_ <= 0) return false;
    --cpu_locks_;
    return true;
  }

  // Reserves the storage for a run or clear; fails while it is CPU locked or
  // already reserved. `EndRun` releases it.
  bool BeginRun() {
    absl::MutexLock lock(mu_);
    if (cpu_locks_ > 0 || running_) return false;
    running_ = true;
    return true;
  }

  void EndRun() {
    absl::MutexLock lock(mu_);
    running_ = false;
  }

 private:
  void* data_ = nullptr;
  absl::Mutex mu_;
  int cpu_locks_ ABSL_GUARDED_BY(mu_) = 0;
  bool running_ ABSL_GUARDED_BY(mu_) = false;
};

struct FakeBuffer {
  std::vector<int> shape;
  std::string dtype;
  size_t element_bytes = 0;
  size_t byte_count = 0;
  void* data = nullptr;
  std::shared_ptr<FakeOwnedStorage> storage;
  size_t byte_offset = 0;
  size_t capacity = 0;
};

struct FakeModel {
  std::string path;
  int compute_unit = 0;
  int keep_model_cache = 0;
};

struct FakeFunction {
  std::string name;
  // Intentionally stored in reverse-alphabetical order for `sub_ports` so tests
  // prove that `LiteRtDispatchInvocationContextT` binds positional ports using
  // the LCAI manifest order rather than descriptor reflection order.
  std::vector<std::string> descriptor_inputs;
  std::vector<std::string> descriptor_outputs;
};

bool ComputeBufferBytes(const int* shape, int rank, absl::string_view dtype,
                        size_t* out_element_bytes, size_t* out_byte_count,
                        const char** error_msg) {
  if (rank < 0 || rank > 8 || (rank > 0 && shape == nullptr)) {
    SetBridgeError(error_msg, "Invalid rank or shape pointer");
    return false;
  }
  const size_t elem_bytes = DtypeElementBytes(dtype);
  if (elem_bytes == 0) {
    SetBridgeError(error_msg, absl::StrCat("Unsupported dtype: ", dtype));
    return false;
  }
  size_t bytes = elem_bytes;
  for (int i = 0; i < rank; ++i) {
    if (shape[i] < 0) {
      SetBridgeError(error_msg, "Negative dimension");
      return false;
    }
    if (shape[i] == 0) {
      bytes = 0;
      break;
    }
    const size_t dim = static_cast<size_t>(shape[i]);
    if (dim > std::numeric_limits<size_t>::max() / bytes) {
      SetBridgeError(error_msg, "Byte size overflow");
      return false;
    }
    bytes *= dim;
  }
  *out_element_bytes = elem_bytes;
  *out_byte_count = bytes;
  return true;
}

// Returns true if CoreAI would load `dir`: a compiled bundle is a `*.aimodelc`
// directory without `main.mlirb`, any other bundle needs `main.mlirb`.
bool IsLoadableBundle(const std::filesystem::path& dir) {
  std::error_code ec;
  const bool portable =
      std::filesystem::is_regular_file(dir / "main.mlirb", ec);
  if (dir.extension() == ".aimodelc") {
    return std::filesystem::is_directory(dir, ec) && !portable;
  }
  return portable;
}

}  // namespace

// Definitions of the `extern "C"` ABI declared in `coreai_runtime_wrapper.h`
// (included via `fake_coreai_runtime.h`).
extern "C" {

CoreAiModelHandle CoreAiModelLoad(const char* path_utf8, int compute_unit,
                                  int keep_model_cache,
                                  const char** error_msg) {
  if (error_msg != nullptr) {
    *error_msg = nullptr;
  }
  if (path_utf8 == nullptr) {
    SetBridgeError(error_msg, "Null path");
    return nullptr;
  }
  if (compute_unit < 0 || compute_unit > 3) {
    SetBridgeError(error_msg, "Invalid compute unit");
    return nullptr;
  }
  const std::filesystem::path dir(path_utf8);
  if (!IsLoadableBundle(dir)) {
    SetBridgeError(error_msg,
                   absl::StrCat("Missing extracted bundle at ", path_utf8));
    return nullptr;
  }
  {
    auto& s = RuntimeState();
    absl::Notification* gate = nullptr;
    {
      absl::MutexLock lock(s.mu);
      ++s.loads_in_progress;
      s.max_concurrent_loads =
          std::max(s.max_concurrent_loads, s.loads_in_progress);
      gate = s.load_gate;
    }
    if (gate != nullptr) {
      gate->WaitForNotificationWithTimeout(
          litert::apple_coreai::fake_runtime::kLoadGateTimeout);
    }
    absl::MutexLock lock(s.mu);
    --s.loads_in_progress;
    ++s.model_load_count;
    s.last_compute_unit = compute_unit;
    s.last_keep_model_cache = keep_model_cache;
    s.last_loaded_path = path_utf8;
  }
  return new FakeModel{path_utf8, compute_unit, keep_model_cache};
}

void CoreAiModelDestroy(CoreAiModelHandle model) {
  if (model == nullptr) {
    return;
  }
  {
    auto& s = RuntimeState();
    absl::MutexLock lock(s.mu);
    ++s.model_destroy_count;
  }
  delete static_cast<FakeModel*>(model);
}

CoreAiFunctionHandle CoreAiModelLoadFunction(CoreAiModelHandle model,
                                             const char* function_name,
                                             const char** error_msg) {
  if (error_msg != nullptr) {
    *error_msg = nullptr;
  }
  if (model == nullptr || function_name == nullptr) {
    SetBridgeError(error_msg, "Null model or function name");
    return nullptr;
  }
  const absl::string_view name(function_name);
  if (name == "main") {
    return new FakeFunction{"main", {"x"}, {"y"}};
  }
  if (name == "sub_ports") {
    // Descriptor lists inputs as {"z_rhs", "a_lhs"} (reverse of manifest
    // {"a_lhs", "z_rhs"}).
    return new FakeFunction{"sub_ports", {"z_rhs", "a_lhs"}, {"diff"}};
  }
  if (name == "aux_mul") {
    return new FakeFunction{"aux_mul", {"lhs", "rhs"}, {"prod"}};
  }
  SetBridgeError(error_msg, absl::StrCat("Function not found: ", name));
  return nullptr;
}

void CoreAiFunctionDestroy(CoreAiFunctionHandle function) {
  delete static_cast<FakeFunction*>(function);
}

int CoreAiFunctionGetNumInputs(CoreAiFunctionHandle function) {
  if (function == nullptr) {
    return 0;
  }
  return static_cast<int>(
      static_cast<FakeFunction*>(function)->descriptor_inputs.size());
}

int CoreAiFunctionGetInputName(CoreAiFunctionHandle function, int index,
                               char* name_buf, int max_len) {
  if (function == nullptr || name_buf == nullptr || max_len <= 0) {
    return -1;
  }
  const auto& inputs = static_cast<FakeFunction*>(function)->descriptor_inputs;
  if (index < 0 || static_cast<size_t>(index) >= inputs.size()) {
    return -1;
  }
  const std::string& name = inputs[index];
  if (name.size() >= static_cast<size_t>(max_len)) {
    return -1;
  }
  std::memcpy(name_buf, name.c_str(), name.size() + 1);
  return 0;
}

int CoreAiFunctionGetNumOutputs(CoreAiFunctionHandle function) {
  if (function == nullptr) {
    return 0;
  }
  return static_cast<int>(
      static_cast<FakeFunction*>(function)->descriptor_outputs.size());
}

int CoreAiFunctionGetOutputName(CoreAiFunctionHandle function, int index,
                                char* name_buf, int max_len) {
  if (function == nullptr || name_buf == nullptr || max_len <= 0) {
    return -1;
  }
  const auto& outputs =
      static_cast<FakeFunction*>(function)->descriptor_outputs;
  if (index < 0 || static_cast<size_t>(index) >= outputs.size()) {
    return -1;
  }
  const std::string& name = outputs[index];
  if (name.size() >= static_cast<size_t>(max_len)) {
    return -1;
  }
  std::memcpy(name_buf, name.c_str(), name.size() + 1);
  return 0;
}

CoreAiBufferHandle CoreAiBufferCreate(const int* shape, int rank,
                                      const char* dtype, void* data_ptr,
                                      size_t capacity, const char** error_msg) {
  if (error_msg != nullptr) {
    *error_msg = nullptr;
  }
  if (dtype == nullptr) {
    SetBridgeError(error_msg, "Null dtype");
    return nullptr;
  }
  size_t elem_bytes = 0;
  size_t byte_count = 0;
  if (!ComputeBufferBytes(shape, rank, dtype, &elem_bytes, &byte_count,
                          error_msg)) {
    return nullptr;
  }
  if (byte_count > capacity || (byte_count > 0 && data_ptr == nullptr)) {
    SetBridgeError(error_msg, "Buffer capacity too small or null data");
    return nullptr;
  }
  if (byte_count > 0 &&
      reinterpret_cast<uintptr_t>(data_ptr) % elem_bytes != 0) {
    SetBridgeError(error_msg, "Misaligned host pointer");
    return nullptr;
  }
  auto* buf = new FakeBuffer();
  buf->shape.assign(shape, shape + rank);
  buf->dtype = dtype;
  buf->element_bytes = elem_bytes;
  buf->byte_count = byte_count;
  buf->data = data_ptr;
  buf->capacity = capacity;
  return buf;
}

void CoreAiBufferDestroy(CoreAiBufferHandle buffer) {
  delete static_cast<FakeBuffer*>(buffer);
}

CoreAiBufferHandle CoreAiOwnedBufferCreate(const int* shape, int rank,
                                           const char* dtype, size_t capacity,
                                           const char** error_msg) {
  if (error_msg != nullptr) {
    *error_msg = nullptr;
  }
  if (dtype == nullptr) {
    SetBridgeError(error_msg, "Null dtype");
    return nullptr;
  }
  size_t elem_bytes = 0;
  size_t byte_count = 0;
  if (!ComputeBufferBytes(shape, rank, dtype, &elem_bytes, &byte_count,
                          error_msg)) {
    return nullptr;
  }
  if (capacity < byte_count ||
      capacity > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    SetBridgeError(error_msg, "Invalid owned buffer capacity");
    return nullptr;
  }
  auto storage = std::make_shared<FakeOwnedStorage>(capacity);
  if (storage->data() == nullptr) {
    SetBridgeError(error_msg, "Allocation failed");
    return nullptr;
  }
  auto* buf = new FakeBuffer();
  buf->shape.assign(shape, shape + rank);
  buf->dtype = dtype;
  buf->element_bytes = elem_bytes;
  buf->byte_count = byte_count;
  buf->data = storage->data();
  buf->storage = std::move(storage);
  buf->byte_offset = 0;
  buf->capacity = capacity;
  return buf;
}

CoreAiBufferHandle CoreAiOwnedBufferView(CoreAiBufferHandle buffer,
                                         const int* shape, int rank,
                                         const char* dtype, size_t byte_offset,
                                         size_t capacity,
                                         const char** error_msg) {
  if (error_msg != nullptr) {
    *error_msg = nullptr;
  }
  if (buffer == nullptr || dtype == nullptr) {
    SetBridgeError(error_msg, "Null buffer or dtype");
    return nullptr;
  }
  auto* parent = static_cast<FakeBuffer*>(buffer);
  if (parent->storage == nullptr) {
    SetBridgeError(error_msg, "Parent buffer is not owned");
    return nullptr;
  }
  size_t elem_bytes = 0;
  size_t byte_count = 0;
  if (!ComputeBufferBytes(shape, rank, dtype, &elem_bytes, &byte_count,
                          error_msg)) {
    return nullptr;
  }
  if (byte_offset > parent->capacity ||
      capacity > parent->capacity - byte_offset || byte_count > capacity ||
      (parent->byte_offset + byte_offset) % elem_bytes != 0) {
    SetBridgeError(error_msg, "Invalid view offset, alignment, or capacity");
    return nullptr;
  }
  const size_t start = parent->byte_offset + byte_offset;
  auto* view = new FakeBuffer();
  view->shape.assign(shape, shape + rank);
  view->dtype = dtype;
  view->element_bytes = elem_bytes;
  view->byte_count = byte_count;
  view->data = static_cast<char*>(parent->storage->data()) + start;
  view->storage = parent->storage;
  view->byte_offset = start;
  view->capacity = capacity;
  return view;
}

int CoreAiOwnedBufferLock(CoreAiBufferHandle buffer, int mode, void** pointer,
                          const char** error_msg) {
  if (error_msg != nullptr) {
    *error_msg = nullptr;
  }
  if (pointer != nullptr) {
    *pointer = nullptr;
  }
  if (buffer == nullptr || pointer == nullptr || mode < 0 || mode > 2) {
    SetBridgeError(error_msg, "Invalid lock arguments");
    return -1;
  }
  auto* buf = static_cast<FakeBuffer*>(buffer);
  if (buf->storage == nullptr || !buf->storage->LockCpu()) {
    SetBridgeError(error_msg, "Buffer not owned or currently running");
    return -1;
  }
  *pointer = buf->data;
  return 0;
}

int CoreAiOwnedBufferUnlock(CoreAiBufferHandle buffer, const char** error_msg) {
  if (error_msg != nullptr) {
    *error_msg = nullptr;
  }
  if (buffer == nullptr) {
    SetBridgeError(error_msg, "Null buffer");
    return -1;
  }
  auto* buf = static_cast<FakeBuffer*>(buffer);
  if (buf->storage == nullptr || !buf->storage->UnlockCpu()) {
    SetBridgeError(error_msg, "Buffer is not locked");
    return -1;
  }
  return 0;
}

int CoreAiOwnedBufferClear(CoreAiBufferHandle buffer, const char** error_msg) {
  if (error_msg != nullptr) {
    *error_msg = nullptr;
  }
  if (buffer == nullptr) {
    SetBridgeError(error_msg, "Null buffer");
    return -1;
  }
  auto* buf = static_cast<FakeBuffer*>(buffer);
  if (buf->storage == nullptr || !buf->storage->BeginRun()) {
    SetBridgeError(error_msg, "Buffer is locked or running");
    return -1;
  }
  absl::Cleanup end_run = [storage = buf->storage.get()] { storage->EndRun(); };
  if (buf->capacity > 0 && buf->data != nullptr) {
    std::memset(buf->data, 0, buf->capacity);
  }
  return 0;
}

int CoreAiOwnedBufferStorageKind(CoreAiBufferHandle buffer) {
  if (buffer == nullptr) {
    return -1;
  }
  auto* buf = static_cast<FakeBuffer*>(buffer);
  return buf->storage != nullptr ? 1 : -1;
}

int CoreAiFunctionRunBuffers(CoreAiFunctionHandle function,
                             const char* const* input_names,
                             const CoreAiBufferHandle* inputs, int num_inputs,
                             const char* const* output_names,
                             const CoreAiBufferHandle* outputs, int num_outputs,
                             int use_borrowed_io, const char** error_msg) {
  if (error_msg != nullptr) {
    *error_msg = nullptr;
  }
  if (function == nullptr) {
    SetBridgeError(error_msg, "Null function handle");
    return -1;
  }
  auto* fn = static_cast<FakeFunction*>(function);
  // Reserves each owned storage once (views may share one) for the whole run,
  // like the Swift wrapper does, and releases them on return.
  std::vector<FakeOwnedStorage*> reserved;
  absl::Cleanup end_runs = [&reserved] {
    for (FakeOwnedStorage* storage : reserved) storage->EndRun();
  };
  const auto reserve = [&reserved](const FakeBuffer* buf) {
    FakeOwnedStorage* storage = buf->storage.get();
    if (storage == nullptr || absl::c_linear_search(reserved, storage)) {
      return true;
    }
    if (!storage->BeginRun()) return false;
    reserved.push_back(storage);
    return true;
  };
  absl::flat_hash_map<std::string, const FakeBuffer*> in_map;
  std::vector<std::string> recorded_in;
  for (int i = 0; i < num_inputs; ++i) {
    auto* buf = static_cast<const FakeBuffer*>(inputs[i]);
    if (buf == nullptr || !reserve(buf)) {
      SetBridgeError(error_msg, "Input buffer is null, CPU locked or running");
      return -1;
    }
    in_map[input_names[i]] = buf;
    recorded_in.emplace_back(input_names[i]);
  }
  absl::flat_hash_map<std::string, FakeBuffer*> out_map;
  std::vector<std::string> recorded_out;
  for (int i = 0; i < num_outputs; ++i) {
    auto* buf = static_cast<FakeBuffer*>(outputs[i]);
    if (buf == nullptr || !reserve(buf)) {
      SetBridgeError(error_msg, "Output buffer is null, CPU locked or running");
      return -1;
    }
    out_map[output_names[i]] = buf;
    recorded_out.emplace_back(output_names[i]);
  }
  absl::Notification* run_entered = nullptr;
  absl::Notification* run_gate = nullptr;
  {
    auto& s = RuntimeState();
    absl::MutexLock lock(s.mu);
    s.last_use_borrowed_io = use_borrowed_io;
    s.last_input_names = std::move(recorded_in);
    s.last_output_names = std::move(recorded_out);
    run_entered = s.run_entered;
    run_gate = s.run_gate;
  }
  if (run_entered != nullptr && !run_entered->HasBeenNotified()) {
    run_entered->Notify();
  }
  if (run_gate != nullptr) {
    run_gate->WaitForNotificationWithTimeout(
        litert::apple_coreai::fake_runtime::kLoadGateTimeout);
  }

  if (fn->name == "main") {
    // `y = x + x` on float32 `x`; `y` is float32, or float16 when the compiler
    // returns a float16 port that a host CAST converts back to float32.
    const FakeBuffer* x = in_map["x"];
    FakeBuffer* y = out_map["y"];
    const bool fp16_y = y != nullptr && x != nullptr &&
                        2 * y->byte_count == x->byte_count;
    if (x == nullptr || y == nullptr ||
        (x->byte_count != y->byte_count && !fp16_y)) {
      SetBridgeError(error_msg, "Invalid buffers for main");
      return -1;
    }
    const size_t count = x->byte_count / sizeof(float);
    const auto* x_data = static_cast<const float*>(x->data);
    for (size_t i = 0; i < count; ++i) {
      const float sum = x_data[i] + x_data[i];
      if (fp16_y) {
        static_cast<uint16_t*>(y->data)[i] = FloatToHalf(sum);
      } else {
        static_cast<float*>(y->data)[i] = sum;
      }
    }
    return 0;
  }
  if (fn->name == "sub_ports") {
    const FakeBuffer* lhs = in_map["a_lhs"];
    const FakeBuffer* rhs = in_map["z_rhs"];
    FakeBuffer* diff = out_map["diff"];
    if (lhs == nullptr || rhs == nullptr || diff == nullptr ||
        lhs->byte_count != diff->byte_count ||
        rhs->byte_count != diff->byte_count) {
      SetBridgeError(error_msg, "Invalid buffers for sub_ports");
      return -1;
    }
    const size_t count = diff->byte_count / sizeof(float);
    const auto* lhs_data = static_cast<const float*>(lhs->data);
    const auto* rhs_data = static_cast<const float*>(rhs->data);
    auto* out_data = static_cast<float*>(diff->data);
    for (size_t i = 0; i < count; ++i) {
      out_data[i] = lhs_data[i] - rhs_data[i];
    }
    return 0;
  }
  if (fn->name == "aux_mul") {
    const FakeBuffer* lhs = in_map["lhs"];
    const FakeBuffer* rhs = in_map["rhs"];
    FakeBuffer* prod = out_map["prod"];
    if (lhs == nullptr || rhs == nullptr || prod == nullptr ||
        lhs->byte_count != prod->byte_count ||
        rhs->byte_count != prod->byte_count) {
      SetBridgeError(error_msg, "Invalid buffers for aux_mul");
      return -1;
    }
    const size_t count = prod->byte_count / sizeof(float);
    const auto* lhs_data = static_cast<const float*>(lhs->data);
    const auto* rhs_data = static_cast<const float*>(rhs->data);
    auto* out_data = static_cast<float*>(prod->data);
    for (size_t i = 0; i < count; ++i) {
      out_data[i] = lhs_data[i] * rhs_data[i];
    }
    return 0;
  }
  SetBridgeError(error_msg, "Unsupported function");
  return -1;
}

}  // extern "C"
