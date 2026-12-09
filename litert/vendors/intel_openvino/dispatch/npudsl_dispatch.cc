// Copyright 2026 Intel Corporation.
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

#include "litert/vendors/intel_openvino/dispatch/npudsl_dispatch.h"

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include "litert/c/internal/litert_logging.h"
#include "litert/vendors/intel_openvino/dispatch/npudsl/npudsl_host.h"

namespace litert::openvino::npudsl {
namespace {

// ---- the NPU DSL library, loaded once ----

#if defined(_WIN32)
constexpr const char* kLibraryName = "npudsl.dll";
#else
constexpr const char* kLibraryName = "libnpudsl.so";
#endif

// the directory of this dispatch library ("" if unknown)
std::string OwnDirectory() {
#if defined(_WIN32)
  HMODULE self = nullptr;
  if (!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                              GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                          reinterpret_cast<LPCSTR>(&OwnDirectory), &self)) {
    return "";
  }
  char path[MAX_PATH * 4];
  const DWORD n = GetModuleFileNameA(self, path, sizeof(path));
  if (n == 0 || n >= sizeof(path)) return "";
  std::string p(path, n);
  const auto slash = p.find_last_of("\\/");
  return slash == std::string::npos ? "" : p.substr(0, slash + 1);
#else
  Dl_info info;
  if (!dladdr(reinterpret_cast<void*>(&OwnDirectory), &info) ||
      !info.dli_fname) {
    return "";
  }
  std::string p = info.dli_fname;
  const auto slash = p.rfind('/');
  return slash == std::string::npos ? "" : p.substr(0, slash + 1);
#endif
}

void* OpenLibrary(const std::string& path) {
#if defined(_WIN32)
  return reinterpret_cast<void*>(LoadLibraryA(path.c_str()));
#else
  return dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
}

void* Symbol(void* lib, const char* name) {
#if defined(_WIN32)
  return reinterpret_cast<void*>(
      GetProcAddress(reinterpret_cast<HMODULE>(lib), name));
#else
  return dlsym(lib, name);
#endif
}

// The host API table, or nullptr (`why` says why).
const npudsl_host_api* HostApi(std::string& why) {
  static std::mutex mu;
  static const npudsl_host_api* api = nullptr;
  static std::string error;
  std::lock_guard<std::mutex> lock(mu);
  if (api || !error.empty()) {
    why = error;
    return api;
  }
  std::vector<std::string> tried;
  if (const char* env = std::getenv("NPUDSL_LIBRARY"); env && *env) {
    tried.push_back(env);
  } else {
    if (const auto dir = OwnDirectory(); !dir.empty()) {
      tried.push_back(dir + kLibraryName);
    }
    tried.push_back(kLibraryName);
  }
  void* lib = nullptr;
  std::string where;
  for (const auto& path : tried) {
    if ((lib = OpenLibrary(path)) != nullptr) {
      where = path;
      break;
    }
  }
  if (!lib) {
    error = std::string("cannot load the NPU DSL library (") + tried.front() +
            "; set NPUDSL_LIBRARY)";
  } else if (auto get = reinterpret_cast<const npudsl_host_api* (*)(void)>(
                 Symbol(lib, "npudsl_get_host_api"));
             !get) {
    error = where + " exports no npudsl_get_host_api";
  } else if (const npudsl_host_api* table = get();
             !table || table->version != NPUDSL_HOST_API_VERSION ||
             table->struct_size < offsetof(npudsl_host_api, catalog_add_bundle) +
                                      sizeof(table->catalog_add_bundle) ||
             !table->catalog_add_bundle || !table->lm_fill) {
    error = where + " is too old for NPU DSL bytecode (no bundles)";
  } else {
    api = table;
    LITERT_LOG(LITERT_INFO, "NPU DSL library %s", where.c_str());
  }
  why = error;
  return api;
}

void HostLog(void*, int level, const char* message) {
  if (level == NPUDSL_LOG_ERROR) {
    LITERT_LOG(LITERT_ERROR, "%s", message);
  } else if (level == NPUDSL_LOG_WARN) {
    LITERT_LOG(LITERT_WARNING, "%s", message);
  } else {
    LITERT_LOG(LITERT_INFO, "%s", message);
  }
}

// ---- sessions: one per bytecode of a device context, shared by its ops ----

struct Session {
  const npudsl_host_api* api = nullptr;
  npudsl_lm* lm = nullptr;
  std::mutex mu;   // one evaluation at a time
  ~Session() {
    if (lm) api->lm_free(lm);
  }
};

struct Invocation {
  const LiteRtRuntimeContext* runtime_context = nullptr;
  const void* device = nullptr;
  bool decode = false;
  int token_ids_index = 0;
  int positions_index = 1;
  int logits_index = 0;
  std::shared_ptr<Session> session;
  std::vector<LiteRtTensorBufferHandle> inputs, outputs;
  std::vector<bool> has_input, has_output;
};

struct Registry {
  std::mutex mu;
  std::condition_variable cv;
  std::set<const Invocation*> invocations;
  std::map<std::pair<const void*, const void*>, std::weak_ptr<Session>>
      sessions;   // (device, bytecode) -> session
  std::set<std::pair<const void*, const void*>> opening;   // single-flight keys
  std::map<std::pair<const void*, LiteRtTensorBufferHandle>,
           LiteRtTensorBuffer>
      buffers;
};

Registry& registry() {
  static auto* r = new Registry();
  return *r;
}

Invocation* AsInvocation(LiteRtDispatchInvocationContext c) {
  return reinterpret_cast<Invocation*>(c);
}

std::shared_ptr<Session> OpenSession(const void* device,
                                     const std::uint8_t* bytes,
                                     std::uint64_t size, std::string& why) {
  auto& r = registry();
  const std::pair<const void*, const void*> key{device, bytes};
  {
    std::unique_lock<std::mutex> lock(r.mu);
    for (;;) {
      if (auto s = r.sessions[key].lock()) return s;
      if (r.opening.insert(key).second) break;
      r.cv.wait(lock);
    }
  }
  struct Finish {
    Registry& r;
    std::pair<const void*, const void*> key;
    std::shared_ptr<Session> session;
    ~Finish() {
      std::lock_guard<std::mutex> lock(r.mu);
      if (session) r.sessions[key] = session;
      r.opening.erase(key);
      r.cv.notify_all();
    }
  } finish{r, key, nullptr};
  const npudsl_host_api* api = HostApi(why);
  if (!api) return nullptr;
  npudsl_catalog* catalog = api->catalog_create();
  if (!catalog) {
    why = "cannot create an NPU DSL catalog";
    return nullptr;
  }
  const int added =
      api->catalog_add_bundle(catalog, bytes, size, "dispatch bytecode");
  LITERT_LOG(LITERT_INFO, "NPU DSL bytecode: %s", api->catalog_log(catalog));
  auto session = std::make_shared<Session>();
  session->api = api;
  if (added > 0) {
    npudsl_lm_options options{};
    options.struct_size = sizeof(options);
    options.release_source_pages = -1;
    options.log = HostLog;
    char err[2048] = "";
    if (api->lm_open(catalog, nullptr, &options, &session->lm, err,
                     sizeof(err)) != NPUDSL_OK) {
      why = std::string("no NPU DSL package of the bytecode runs here: ") + err;
    }
  } else {
    why = std::string("malformed NPU DSL bytecode: ") +
          api->catalog_log(catalog);
  }
  api->catalog_free(catalog);
  if (!session->lm) return nullptr;
  const npudsl_model_info* info = api->lm_info(session->lm);
  LITERT_LOG(LITERT_INFO, "NPU DSL: running %s from %s (vocabulary %u, context %u)",
             info->name, api->lm_origin(session->lm), info->vocab,
             api->lm_n_ctx(session->lm));
  finish.session = session;
  return session;
}

// the host memory behind an attached handle, and its bytes
LiteRtStatus HostMemory(const Invocation& inv, LiteRtTensorBufferHandle handle,
                        std::uint8_t** data, std::size_t* bytes) {
  LiteRtTensorBuffer buffer = nullptr;
  {
    auto& r = registry();
    std::lock_guard<std::mutex> lock(r.mu);
    const auto it = r.buffers.find({inv.device, handle});
    if (it == r.buffers.end()) {
      LITERT_LOG(LITERT_ERROR, "NPU DSL: tensor buffer handle %llu unknown",
                 static_cast<unsigned long long>(handle));
      return kLiteRtStatusErrorInvalidArgument;
    }
    buffer = it->second;
  }
  void* host = nullptr;
  std::size_t size = 0, offset = 0;
  const auto* rc = inv.runtime_context;
  if (rc->get_tensor_buffer_host_memory(buffer, &host) != kLiteRtStatusOk ||
      !host || rc->get_tensor_buffer_size(buffer, &size) != kLiteRtStatusOk ||
      rc->get_tensor_buffer_offset(buffer, &offset) != kLiteRtStatusOk ||
      offset > size) {
    LITERT_LOG(LITERT_ERROR, "NPU DSL: a tensor buffer is not host memory");
    return kLiteRtStatusErrorInvalidArgument;
  }
  *data = static_cast<std::uint8_t*>(host) + offset;
  *bytes = size - offset;
  return kLiteRtStatusOk;
}

std::size_t ElementBytes(LiteRtElementType t) {
  switch (t) {
    case kLiteRtElementTypeFloat32:
    case kLiteRtElementTypeInt32:
    case kLiteRtElementTypeUInt32:
      return 4;
    case kLiteRtElementTypeFloat16:
    case kLiteRtElementTypeInt16:
      return 2;
    case kLiteRtElementTypeInt8:
    case kLiteRtElementTypeUInt8:
    case kLiteRtElementTypeBool:
      return 1;
    case kLiteRtElementTypeInt64:
    case kLiteRtElementTypeFloat64:
      return 8;
    default:
      return 0;
  }
}

// Parses "decode" / "prefill[_N]" with optional ";tok,pos[,out]" index map.
bool ParseFunctionName(const std::string& name, bool* decode, int* tok_idx,
                       int* pos_idx, int* logits_idx) {
  const auto semi = name.find(';');
  const std::string base = semi == std::string::npos ? name : name.substr(0, semi);
  if (base == "decode") {
    *decode = true;
  } else if (base.rfind("prefill", 0) == 0) {
    *decode = false;
  } else {
    return false;
  }
  *tok_idx = 0;
  *pos_idx = 1;
  *logits_idx = 0;
  if (semi == std::string::npos) return true;
  const std::string rest = name.substr(semi + 1);
  int vals[3] = {0, 1, 0};
  int count = 0;
  std::size_t at = 0;
  while (at <= rest.size() && count < 3) {
    const std::size_t comma = std::min(rest.find(',', at), rest.size());
    if (comma == at) return false;
    char* end = nullptr;
    const long v = std::strtol(rest.substr(at, comma - at).c_str(), &end, 10);
    if (!end || *end != '\0' || v < 0) return false;
    vals[count++] = static_cast<int>(v);
    at = comma + 1;
  }
  if (count < 2 || (*decode && count < 3)) return false;
  *tok_idx = vals[0];
  *pos_idx = vals[1];
  if (count >= 3) *logits_idx = vals[2];
  return true;
}

}  // namespace

bool IsNpuDslBytecode(const LiteRtMemBuffer* bytecode) {
  if (!bytecode || !bytecode->base_addr ||
      bytecode->size < NPUDSL_BUNDLE_MAGIC_BYTES) {
    return false;
  }
  const auto* bytes =
      static_cast<const std::uint8_t*>(bytecode->base_addr) + bytecode->offset;
  return std::memcmp(bytes, NPUDSL_BUNDLE_MAGIC, NPUDSL_BUNDLE_MAGIC_BYTES) ==
         0;
}

LiteRtStatus InvocationContextCreate(
    const LiteRtRuntimeContext* runtime_context, const void* device,
    const LiteRtMemBuffer* bytecode, const char* function_name,
    int num_inputs, int num_outputs,
    LiteRtDispatchInvocationContext* invocation_context) {
  const std::string name = function_name ? function_name : "";
  bool decode = false;
  int tok_idx = 0, pos_idx = 1, logits_idx = 0;
  if (!ParseFunctionName(name, &decode, &tok_idx, &pos_idx, &logits_idx)) {
    LITERT_LOG(LITERT_ERROR,
               "NPU DSL: function \"%s\" is neither prefill nor decode",
               name.c_str());
    return kLiteRtStatusErrorUnsupported;
  }
  if (tok_idx >= num_inputs || pos_idx >= num_inputs ||
      (decode && logits_idx >= num_outputs)) {
    LITERT_LOG(LITERT_ERROR,
               "NPU DSL: %s needs inputs (%d, %d)%s; the op has %d inputs, %d "
               "outputs",
               name.c_str(), tok_idx, pos_idx,
               decode ? " and logits output" : "", num_inputs, num_outputs);
    return kLiteRtStatusErrorInvalidArgument;
  }
  std::string why;
  const auto* bytes =
      static_cast<const std::uint8_t*>(bytecode->base_addr) + bytecode->offset;
  auto session = OpenSession(device, bytes, bytecode->size, why);
  if (!session) {
    LITERT_LOG(LITERT_ERROR, "NPU DSL: %s", why.c_str());
    return kLiteRtStatusErrorRuntimeFailure;
  }
  auto inv = std::make_unique<Invocation>();
  inv->runtime_context = runtime_context;
  inv->device = device;
  inv->decode = decode;
  inv->token_ids_index = tok_idx;
  inv->positions_index = pos_idx;
  inv->logits_index = logits_idx;
  inv->session = std::move(session);
  inv->inputs.assign(num_inputs, 0);
  inv->has_input.assign(num_inputs, false);
  inv->outputs.assign(num_outputs, 0);
  inv->has_output.assign(num_outputs, false);
  auto& r = registry();
  std::lock_guard<std::mutex> lock(r.mu);
  r.invocations.insert(inv.get());
  *invocation_context =
      reinterpret_cast<LiteRtDispatchInvocationContext>(inv.release());
  return kLiteRtStatusOk;
}

bool Owns(LiteRtDispatchInvocationContext invocation_context) {
  auto& r = registry();
  std::lock_guard<std::mutex> lock(r.mu);
  return r.invocations.count(AsInvocation(invocation_context)) != 0;
}

LiteRtStatus InvocationContextDestroy(
    LiteRtDispatchInvocationContext invocation_context) {
  Invocation* inv = AsInvocation(invocation_context);
  {
    auto& r = registry();
    std::lock_guard<std::mutex> lock(r.mu);
    r.invocations.erase(inv);
  }
  delete inv;   // the session goes with its last op
  return kLiteRtStatusOk;
}

LiteRtStatus GetRequirements(LiteRtDispatchInvocationContext invocation_context,
                             const LiteRtRankedTensorType* tensor_type,
                             LiteRtTensorBufferRequirements* requirements) {
  const Invocation* inv = AsInvocation(invocation_context);
  std::size_t bytes = ElementBytes(tensor_type->element_type);
  for (unsigned d = 0; d < tensor_type->layout.rank; ++d) {
    const int32_t n = tensor_type->layout.dimensions[d];
    if (n < 0) {
      LITERT_LOG(LITERT_ERROR, "NPU DSL: a dynamic tensor dimension");
      return kLiteRtStatusErrorInvalidArgument;
    }
    bytes *= static_cast<std::size_t>(n);
  }
  if (!bytes) return kLiteRtStatusErrorInvalidArgument;
  // host memory: the NPU DSL library reads the tokens and writes the logits
  // with the CPU (the weights and the state live in its own NPU allocations)
  const LiteRtTensorBufferType types[] = {kLiteRtTensorBufferTypeHostMemory};
  return inv->runtime_context->create_tensor_buffer_requirements(
      1, types, bytes, 0, nullptr, requirements);
}

LiteRtStatus AttachInput(LiteRtDispatchInvocationContext invocation_context,
                         int index, LiteRtTensorBufferHandle handle) {
  Invocation* inv = AsInvocation(invocation_context);
  if (index < 0 || index >= static_cast<int>(inv->inputs.size()))
    return kLiteRtStatusErrorIndexOOB;
  inv->inputs[index] = handle;
  inv->has_input[index] = true;
  return kLiteRtStatusOk;
}

LiteRtStatus AttachOutput(LiteRtDispatchInvocationContext invocation_context,
                          int index, LiteRtTensorBufferHandle handle) {
  Invocation* inv = AsInvocation(invocation_context);
  if (index < 0 || index >= static_cast<int>(inv->outputs.size()))
    return kLiteRtStatusErrorIndexOOB;
  inv->outputs[index] = handle;
  inv->has_output[index] = true;
  return kLiteRtStatusOk;
}

LiteRtStatus DetachInput(LiteRtDispatchInvocationContext invocation_context,
                         int index, LiteRtTensorBufferHandle) {
  Invocation* inv = AsInvocation(invocation_context);
  if (index < 0 || index >= static_cast<int>(inv->inputs.size()))
    return kLiteRtStatusErrorIndexOOB;
  inv->has_input[index] = false;
  return kLiteRtStatusOk;
}

LiteRtStatus DetachOutput(LiteRtDispatchInvocationContext invocation_context,
                          int index, LiteRtTensorBufferHandle) {
  Invocation* inv = AsInvocation(invocation_context);
  if (index < 0 || index >= static_cast<int>(inv->outputs.size()))
    return kLiteRtStatusErrorIndexOOB;
  inv->has_output[index] = false;
  return kLiteRtStatusOk;
}

LiteRtStatus Invoke(LiteRtDispatchInvocationContext invocation_context) {
  Invocation* inv = AsInvocation(invocation_context);
  if (!inv->has_input[inv->token_ids_index] ||
      !inv->has_input[inv->positions_index] ||
      (inv->decode && !inv->has_output[inv->logits_index])) {
    LITERT_LOG(LITERT_ERROR, "NPU DSL: token_ids, positions%s not attached",
               inv->decode ? " or logits" : "");
    return kLiteRtStatusErrorInvalidArgument;
  }
  std::uint8_t *tok = nullptr, *pos = nullptr;
  std::size_t tok_bytes = 0, pos_bytes = 0;
  if (auto st = HostMemory(*inv, inv->inputs[inv->token_ids_index], &tok,
                           &tok_bytes);
      st != kLiteRtStatusOk)
    return st;
  if (auto st = HostMemory(*inv, inv->inputs[inv->positions_index], &pos,
                           &pos_bytes);
      st != kLiteRtStatusOk)
    return st;
  const std::size_t slots = std::min(tok_bytes, pos_bytes) / 4;
  if (!slots) return kLiteRtStatusErrorInvalidArgument;
  std::vector<int32_t> ids(slots), at(slots);
  std::memcpy(ids.data(), tok, slots * 4);
  std::memcpy(at.data(), pos, slots * 4);
  // the valid tokens: positions ascending by one from the first (LiteRT-LM
  // pads a prefill chunk with position 0)
  std::size_t n = 1;
  while (!inv->decode && n < slots && at[n] == at[0] + static_cast<int32_t>(n))
    ++n;
  if (at[0] < 0) return kLiteRtStatusErrorInvalidArgument;
  Session& s = *inv->session;
  std::lock_guard<std::mutex> lock(s.mu);
  const npudsl_host_api* api = s.api;
  const std::size_t start = static_cast<std::size_t>(at[0]);
  // a batch before the state's position: back to it first (in place for KV
  // caches; recurrent state or an overwritten window evaluates the kept tokens
  // again)
  if (start < api->lm_position(s.lm) &&
      api->lm_rewind(s.lm, start) != NPUDSL_OK) {
    LITERT_LOG(LITERT_ERROR, "NPU DSL: rewind to %zu: %s", start,
               api->lm_error(s.lm));
    return kLiteRtStatusErrorRuntimeFailure;
  }
  if (start != api->lm_position(s.lm)) {
    LITERT_LOG(LITERT_ERROR,
               "NPU DSL: the batch starts at position %zu, the model state is "
               "at %zu (a batch may continue the sequence or go back in it)",
               start, api->lm_position(s.lm));
    return kLiteRtStatusErrorInvalidArgument;
  }
  std::vector<uint32_t> tokens(ids.begin(), ids.begin() + n);
  for (auto t : tokens) {
    if (t >= api->lm_info(s.lm)->vocab) {
      LITERT_LOG(LITERT_ERROR, "NPU DSL: token %u outside the vocabulary", t);
      return kLiteRtStatusErrorInvalidArgument;
    }
  }
  if (!inv->decode) {   // the state only: LiteRT-LM reads no prefill logits
    if (api->lm_fill(s.lm, tokens.data(), n) != NPUDSL_OK) {
      LITERT_LOG(LITERT_ERROR, "NPU DSL: prefill: %s", api->lm_error(s.lm));
      return kLiteRtStatusErrorRuntimeFailure;
    }
    return kLiteRtStatusOk;
  }
  if (api->lm_append(s.lm, tokens.data(), 1) != NPUDSL_OK) {
    LITERT_LOG(LITERT_ERROR, "NPU DSL: decode: %s", api->lm_error(s.lm));
    return kLiteRtStatusErrorRuntimeFailure;
  }
  const float* logits = api->lm_logits(s.lm);
  if (!logits) {
    LITERT_LOG(LITERT_ERROR, "NPU DSL: logits: %s", api->lm_error(s.lm));
    return kLiteRtStatusErrorRuntimeFailure;
  }
  std::uint8_t* out = nullptr;
  std::size_t out_bytes = 0;
  if (auto st = HostMemory(*inv, inv->outputs[inv->logits_index], &out,
                           &out_bytes);
      st != kLiteRtStatusOk)
    return st;
  const std::size_t vocab = api->lm_info(s.lm)->vocab;
  if (out_bytes < vocab * sizeof(float)) {
    LITERT_LOG(LITERT_ERROR,
               "NPU DSL: the logits buffer holds %zu bytes, the vocabulary "
               "is %zu floats",
               out_bytes, vocab);
    return kLiteRtStatusErrorInvalidArgument;
  }
  std::memcpy(out, logits, vocab * sizeof(float));
  return kLiteRtStatusOk;
}

void OnTensorBufferRegistered(const void* device, LiteRtTensorBuffer buffer,
                              LiteRtTensorBufferHandle handle) {
  auto& r = registry();
  std::lock_guard<std::mutex> lock(r.mu);
  r.buffers[{device, handle}] = buffer;
}

void OnTensorBufferUnregistered(const void* device,
                                LiteRtTensorBufferHandle handle) {
  auto& r = registry();
  std::lock_guard<std::mutex> lock(r.mu);
  r.buffers.erase({device, handle});
}

void OnDeviceContextDestroyed(const void* device) {
  auto& r = registry();
  std::lock_guard<std::mutex> lock(r.mu);
  for (auto it = r.buffers.begin(); it != r.buffers.end();) {
    it = it->first.first == device ? r.buffers.erase(it) : std::next(it);
  }
  for (auto it = r.sessions.begin(); it != r.sessions.end();) {
    it = it->first.first == device ? r.sessions.erase(it) : std::next(it);
  }
}

}  // namespace litert::openvino::npudsl
