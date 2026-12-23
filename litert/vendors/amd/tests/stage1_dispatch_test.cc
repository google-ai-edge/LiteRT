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

// Stage 1 - Dispatch only (BUILD_YOUR_OWN_BACKEND.md sec. 1 and 8, step 1).
//
// A binary is compiled offline with the "vendor SDK" (MIGraphX directly, no
// compiler plugin) and only libLiteRtDispatch_AMD.so is exercised, the way
// `build_custom_npu_model_main` + `run_model` would. Runs on Linux with the
// bundled mock MIGraphX or, with --migraphx_lib=system, real ROCm.

#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "litert/c/internal/litert_custom_tensor_buffer_handlers_def.h"
#include "litert/vendors/amd/amd_buffer_type.h"
#include "litert/vendors/amd/amd_bytecode.h"
#include "litert/vendors/amd/amd_common.h"
#include "litert/vendors/amd/migraphx_api.h"
#include "litert/vendors/amd/tests/host/test_common.h"

using namespace amdtest;
namespace mgx = amd::mgx;

namespace {

constexpr int kM = 2, kN = 3;  // stage-1 tensor is {kM, kN}

// AMD_DISPATCH_* switches that are on unless set to 0.
bool EnvOff(const char* name) {
  const char* v = std::getenv(name);
  return v && std::strcmp(v, "0") == 0;
}

// Offline compile: out = relu(in0 * in1) on a {2, 3} fp32 tensor, packaged as
// AMD bytecode.
std::string CompileOfflineBinary(const std::string& target) {
  const mgx::Api* api = mgx::GetApi();
  if (!api)
    std::fprintf(stderr, "MIGraphX unavailable: %s\n", mgx::ApiError().c_str());
  REQUIRE(api != nullptr);

  mgx::Owned program(api->program_destroy);
  mgx::Handle module = nullptr;  // borrowed from the program
  REQUIRE(api->program_create(program.out()) == mgx::kSuccess);
  REQUIRE(api->program_get_main_module(&module, program.get()) ==
          mgx::kSuccess);

  size_t dims[2] = {kM, kN};
  mgx::Owned shape(api->shape_destroy);
  REQUIRE(api->shape_create(shape.out(), api->types.k_float, dims, 2) ==
          mgx::kSuccess);
  mgx::Owned in0(api->instruction_destroy), in1(api->instruction_destroy);
  REQUIRE(api->module_add_parameter(in0.out(), module, "in0", shape.get()) ==
          mgx::kSuccess);
  REQUIRE(api->module_add_parameter(in1.out(), module, "in1", shape.get()) ==
          mgx::kSuccess);

  auto add_op = [&](const char* name, std::vector<mgx::CHandle> args) {
    mgx::Owned op(api->operation_destroy), list(api->instructions_destroy),
        ins(api->instruction_destroy);
    REQUIRE(api->operation_create(op.out(), name, nullptr) == mgx::kSuccess);
    REQUIRE(api->instructions_create(list.out(), args.data(), args.size()) ==
            mgx::kSuccess);
    REQUIRE(api->module_add_instruction(ins.out(), module, op.get(),
                                        list.get()) == mgx::kSuccess);
    return ins;
  };
  mgx::Owned product = add_op("mul", {in0.get(), in1.get()});
  mgx::Owned activated = add_op("relu", {product.get()});
  {
    mgx::CHandle out = activated.get();
    mgx::Owned list(api->instructions_destroy), ret(api->instruction_destroy);
    REQUIRE(api->instructions_create(list.out(), &out, 1) == mgx::kSuccess);
    REQUIRE(api->module_add_return(ret.out(), module, list.get()) ==
            mgx::kSuccess);
  }

  mgx::Owned mgx_target(api->target_destroy),
      options(api->compile_options_destroy);
  REQUIRE(api->target_create(mgx_target.out(), target.c_str()) ==
          mgx::kSuccess);
  REQUIRE(api->compile_options_create(options.out()) == mgx::kSuccess);
  REQUIRE(api->compile_options_set_offload_copy(options.get(), false) ==
          mgx::kSuccess);
  REQUIRE(api->program_compile(program.get(), mgx_target.get(),
                               options.get()) == mgx::kSuccess);

  std::string blob;
  REQUIRE(mgx::SaveProgram(*api, program.get(), &blob));
  amd::ModuleBuilder bytecode;
  bytecode.AddProgram("partition_0", target, 2, 1, {}, blob);
  return bytecode.Build();
}

LiteRtMemBuffer MemOf(const std::string& bytes, size_t offset = 0,
                      size_t size = SIZE_MAX) {
  return LiteRtMemBuffer{-1, bytes.data(), offset,
                         size == SIZE_MAX ? bytes.size() - offset : size, 0};
}

void TestEntryPoint(void* lib) {
  auto query = Symbol<LiteRtDispatchQueryInterfaceT>(
      lib, "LiteRtDispatchQueryInterface");
  LiteRtInterface iface = nullptr;
  CHECK_STATUS(query(kLiteRtInterfaceBasic, {1, 0, 0}, nullptr),
               kLiteRtStatusErrorInvalidArgument);
  CHECK_STATUS(query(kLiteRtInterfaceBasic, {0, 9, 0}, &iface),
               kLiteRtStatusErrorUnsupported);
  CHECK_STATUS(query(kLiteRtInterfaceAsync, {1, 0, 0}, &iface),
               kLiteRtStatusErrorUnsupported);
  CHECK_STATUS(
      query(static_cast<LiteRtDispatchInterfaceId>(99), {1, 0, 0}, &iface),
      kLiteRtStatusErrorUnsupported);
  CHECK_STATUS(
      query(kLiteRtInterfaceCustomTensorBufferHandlers, {1, 0, 0}, &iface),
      kLiteRtStatusOk);
  // A newer host must still get the V1 table.
  CHECK_STATUS(query(kLiteRtInterfaceBasic, {1, 99, 0}, &iface),
               kLiteRtStatusOk);

  const auto* d = static_cast<const LiteRtDispatchInterface_V1*>(iface);
  CHECK(d->abi_header.struct_size == sizeof(LiteRtDispatchInterface_V1));
  CHECK(d->abi_header.major_version == 1 && d->abi_header.reserved == 0);
}

void TestLifecycle(const LiteRtDispatchInterface_V1* d) {
  const LiteRtRuntimeContext* rc = fake::RuntimeContext();
  REQUIRE_OK(d->initialize(rc, nullptr, nullptr));
  const char* id = nullptr;
  REQUIRE_OK(d->get_vendor_id(&id));
  CHECK(std::string(id) == "AMD");
  const char* build = nullptr;
  REQUIRE_OK(d->get_build_id(&build));
  CHECK(build && *build);
  int caps = 0;
  REQUIRE_OK(d->get_capabilities(&caps));
  CHECK(caps == kLiteRtDispatchCapabilitiesBasic);
  CHECK_STATUS(d->check_runtime_compatibility({1, 0, 0}, nullptr, nullptr),
               kLiteRtStatusOk);
  CHECK_STATUS(d->get_vendor_id(nullptr), kLiteRtStatusErrorInvalidArgument);
}

void TestRun(const LiteRtDispatchInterface_V1* d, const std::string& bytecode) {
  const std::vector<LiteRtRankedTensorType> in = {fake::FloatType({kM, kN}),
                                                  fake::FloatType({kM, kN})};
  const std::vector<LiteRtRankedTensorType> out = {fake::FloatType({kM, kN})};
  const std::vector<float> a = {-1, 2, -3, 4, 5, -6}, b = {2, 2, 2, -1, 1, 1};

  std::vector<std::vector<float>> outputs;
  CHECK_STATUS(
      RunDispatch(d, kLiteRtDispatchExecutableTypeMlModel, MemOf(bytecode), in,
                  out, {a, b}, &outputs, /*runs=*/3),
      kLiteRtStatusOk);
  CHECK(outputs.size() == 1 && AllClose(outputs[0], {0, 4, 0, 0, 5, 0}));

  // The host passes the bytecode as base_addr + offset; check the offset is
  // honoured.
  const std::string padded = std::string(16, 'x') + bytecode;
  const std::vector<float> c = {1, 1, 1, 1, 1, 1}, e = {3, -3, 3, -3, 3, -3};
  CHECK_STATUS(RunDispatch(d, kLiteRtDispatchExecutableTypeMlModel,
                           MemOf(padded, 16, bytecode.size()), in, out, {c, e},
                           &outputs),
               kLiteRtStatusOk);
  CHECK(outputs.size() == 1 && AllClose(outputs[0], {3, 0, 3, 0, 3, 0}));
}

void TestBufferHandshake(const LiteRtDispatchInterface_V1* d,
                         const std::string& bytecode) {
  const LiteRtRuntimeContext* rc = fake::RuntimeContext();
  LiteRtDispatchDeviceContext dev = nullptr;
  REQUIRE_OK(d->device_context_create(rc, nullptr, &dev));
  LiteRtDispatchInvocationContext inv = nullptr;
  const LiteRtMemBuffer mem = MemOf(bytecode);
  REQUIRE_OK(d->invocation_context_create(rc, dev,
                                          kLiteRtDispatchExecutableTypeMlModel,
                                          &mem, "partition_0", 2, 1, &inv));

  LiteRtRankedTensorType type = fake::FloatType({kM, kN});
  LiteRtTensorBufferRequirements req = nullptr;
  REQUIRE_OK(d->get_input_requirements(inv, 0, &type, &req));
  const auto& r = fake::Requirements(req);
  CHECK(r.size == kM * kN * sizeof(float));
  CHECK(r.alignment == 64);
  CHECK(r.types.size() == 1 && r.types[0] == kLiteRtTensorBufferTypeHostMemory);

  LiteRtRankedTensorType bad = type;
  bad.element_type = kLiteRtElementTypeComplex64;  // valid LiteRT type this
                                                   // backend does not lower
  CHECK_STATUS(d->get_output_requirements(inv, 0, &bad, &req),
               kLiteRtStatusErrorUnsupported);
  CHECK_STATUS(d->get_input_requirements(inv, 0, nullptr, &req),
               kLiteRtStatusErrorInvalidArgument);

  // Only host memory is accepted: the programs are compiled with offload_copy.
  LiteRtTensorBuffer ahwb = fake::NewBuffer(24, kLiteRtTensorBufferTypeAhwb);
  LiteRtTensorBufferHandle handle = 0;
  CHECK_STATUS(d->register_tensor_buffer(dev, ahwb, &handle),
               kLiteRtStatusErrorUnsupported);
  fake::FreeBuffer(ahwb);

  CHECK_STATUS(d->unregister_tensor_buffer(dev, 9999),
               kLiteRtStatusErrorNotFound);
  CHECK_STATUS(d->attach_input(inv, 5, 1), kLiteRtStatusErrorIndexOOB);
  CHECK_STATUS(d->attach_output(inv, -1, 1), kLiteRtStatusErrorIndexOOB);
  CHECK_STATUS(d->invoke(inv),
               kLiteRtStatusErrorMissingInputTensor);  // nothing attached

  // An input buffer smaller than the program parameter must be rejected, not
  // overrun.
  LiteRtTensorBuffer small = fake::NewBuffer(8), full = fake::NewBuffer(24),
                     out = fake::NewBuffer(24);
  LiteRtTensorBufferHandle h_small = 0, h_full = 0, h_out = 0;
  REQUIRE_OK(d->register_tensor_buffer(dev, small, &h_small));
  REQUIRE_OK(d->register_tensor_buffer(dev, full, &h_full));
  REQUIRE_OK(d->register_tensor_buffer(dev, out, &h_out));
  REQUIRE_OK(d->attach_input(inv, 0, h_small));
  REQUIRE_OK(d->attach_input(inv, 1, h_full));
  REQUIRE_OK(d->attach_output(inv, 0, h_out));
  CHECK_STATUS(d->invoke(inv), kLiteRtStatusErrorInvalidArgument);
  CHECK(fake::OutstandingLocks(small) == 0 &&
        fake::OutstandingLocks(full) == 0 && fake::OutstandingLocks(out) == 0);

  d->invocation_context_destroy(inv);
  for (LiteRtTensorBuffer b : {small, full, out}) fake::FreeBuffer(b);
  d->device_context_destroy(dev);
}

void TestBadBytecode(const LiteRtDispatchInterface_V1* d,
                     const std::string& good) {
  const LiteRtRuntimeContext* rc = fake::RuntimeContext();
  LiteRtDispatchDeviceContext dev = nullptr;
  REQUIRE_OK(d->device_context_create(rc, nullptr, &dev));

  auto create = [&](LiteRtDispatchExecutableType type,
                    const LiteRtMemBuffer& mem, int n_in) {
    LiteRtDispatchInvocationContext inv = nullptr;
    const LiteRtStatus s = d->invocation_context_create(
        rc, dev, type, &mem, "partition_0", n_in, 1, &inv);
    if (s == kLiteRtStatusOk)
      d->invocation_context_destroy(inv);
    else
      CHECK(inv == nullptr);
    return s;
  };
  constexpr auto kMl = kLiteRtDispatchExecutableTypeMlModel;

  std::string bad_magic = good;
  bad_magic[0] = 'X';
  CHECK_STATUS(create(kMl, MemOf(bad_magic), 2),
               kLiteRtStatusErrorInvalidArgument);
  CHECK_STATUS(create(kMl, MemOf(good, 0, good.size() - 1), 2),
               kLiteRtStatusErrorInvalidArgument);
  CHECK_STATUS(create(kMl, MemOf(good, 0, 7), 2),
               kLiteRtStatusErrorInvalidArgument);
  CHECK_STATUS(create(kMl, MemOf(good), 3),
               kLiteRtStatusErrorInvalidArgument);  // wrong arity

  // A well-formed container whose payload is not a MIGraphX program.
  amd::ModuleBuilder garbage_module;
  garbage_module.AddProgram("partition_0", "ref", 2, 1, {}, "not a program");
  const std::string garbage = garbage_module.Build();
  CHECK_STATUS(create(kMl, MemOf(garbage), 2),
               kLiteRtStatusErrorRuntimeFailure);

  // Loading from a file descriptor alone (no mapped base_addr) is not
  // implemented.
  CHECK_STATUS(create(kMl, LiteRtMemBuffer{5, nullptr, 0, 100, 0}, 2),
               kLiteRtStatusErrorUnsupported);
  CHECK_STATUS(create(kLiteRtDispatchExecutableTypeDspLibrary, MemOf(good), 2),
               kLiteRtStatusErrorUnsupported);
  CHECK_STATUS(create(kLiteRtDispatchExecutableTypeJitHandle,
                      LiteRtMemBuffer{-1, nullptr, 0, 0, 0}, 2),
               kLiteRtStatusErrorInvalidArgument);
  d->device_context_destroy(dev);
}

// The HIP buffer handlers of the second interface. The mock's HIP memory is
// host memory, so the device side can be read directly.
void TestHipBufferHandlers(void* lib) {
  auto query = Symbol<LiteRtDispatchQueryInterfaceT>(
      lib, "LiteRtDispatchQueryInterface");
  LiteRtInterface iface = nullptr;
  REQUIRE_OK(
      query(kLiteRtInterfaceCustomTensorBufferHandlers, {1, 0, 0}, &iface));
  const auto* h =
      static_cast<const LiteRtCustomTensorBufferHandlersDef_V1*>(iface);
  CHECK(h->abi_header.major_version == 1 &&
        h->abi_header.struct_size == sizeof(*h));
  CHECK(h->num_supported_buffer_types == 1 &&
        h->supported_buffer_types[0] == amd::kHipTensorBufferType);
  CHECK(h->create_func && h->destroy_func && h->lock_func && h->unlock_func &&
        h->clear_func && h->import_func);

  const float data[6] = {1, -2, 3, -4, 5, -6};
  HwMemoryInfoPtr info = nullptr;
  CHECK_STATUS(h->create_func(nullptr, nullptr, nullptr,
                              kLiteRtTensorBufferTypeHostMemory, 24, 24, &info),
               kLiteRtStatusErrorInvalidArgument);
  REQUIRE_OK(h->create_func(nullptr, nullptr, nullptr,
                            amd::kHipTensorBufferType, 32, 24, &info));
  CHECK(info->memory_handle != nullptr &&
        info->memory_handle == info->raw_handle);
  void* host = nullptr;
  REQUIRE_OK(h->lock_func(info, kLiteRtTensorBufferLockModeWrite, &host));
  CHECK_STATUS(h->lock_func(info, kLiteRtTensorBufferLockModeRead, &host),
               kLiteRtStatusErrorRuntimeFailure);
  std::memcpy(host, data, sizeof(data));
  REQUIRE_OK(h->unlock_func(info));
  CHECK(std::memcmp(info->memory_handle, data, sizeof(data)) ==
        0);  // written back on unlock
  REQUIRE_OK(h->lock_func(info, kLiteRtTensorBufferLockModeRead, &host));
  CHECK(std::memcmp(host, data, sizeof(data)) == 0);
  REQUIRE_OK(h->unlock_func(info));
  CHECK_STATUS(h->unlock_func(info),
               kLiteRtStatusErrorInvalidArgument);  // not locked
  REQUIRE_OK(h->clear_func(info));
  const std::vector<char> zeros(32, 0);
  CHECK(std::memcmp(info->memory_handle, zeros.data(), zeros.size()) == 0);
  REQUIRE_OK(h->destroy_func(info));

  // Imported memory stays the application's.
  std::vector<char> memory(24, 7);
  REQUIRE_OK(h->import_func(nullptr, nullptr, nullptr,
                            amd::kHipTensorBufferType, memory.data(), 24, 24,
                            &info));
  CHECK(info->memory_handle == memory.data());
  REQUIRE_OK(h->destroy_func(info));
  CHECK(memory[0] == 7);
}

// The "gpu" target on the mock: requirements, HIP device buffers bound without
// a copy, buffers used in place, and both the stream (asynchronous) and the
// synchronous run paths.
void TestGpuTarget(const LiteRtDispatchInterface_V1* d, const Config& cfg) {
  setenv("MIGRAPHX_MOCK_GPU", "1", 1);
  const std::string bytecode = CompileOfflineBinary("gpu");
  void* mock = dlopen(cfg.migraphx_lib.c_str(), RTLD_NOW | RTLD_NOLOAD);
  REQUIRE(mock != nullptr);
  auto async_runs = Symbol<int (*)()>(mock, "mock_migraphx_async_run_count");
  const LiteRtRuntimeContext* rc = fake::RuntimeContext();
  const LiteRtMemBuffer mem = MemOf(bytecode);
  const std::vector<float> a = {-1, 2, -3, 4, 5, -6}, b = {2, 2, 2, -1, 1, 1};
  const std::vector<float> ab = {0, 4, 0, 0, 5, 0},
                           abb = {0, 8, 0, 0, 5, 0};  // relu(a*b), relu(ab*b)

  for (const bool streams : {true, false}) {
    if (!streams) setenv("MIGRAPHX_MOCK_NO_STREAMS", "1", 1);
    LiteRtDispatchDeviceContext dev = nullptr;
    REQUIRE_OK(d->device_context_create(rc, nullptr, &dev));
    LiteRtDispatchInvocationContext inv = nullptr;
    REQUIRE_OK(d->invocation_context_create(
        rc, dev, kLiteRtDispatchExecutableTypeMlModel, &mem, "partition_0", 2,
        1, &inv));
    LiteRtRankedTensorType type = fake::FloatType({kM, kN});
    LiteRtTensorBufferRequirements req = nullptr;
    REQUIRE_OK(d->get_output_requirements(inv, 0, &type, &req));
    const auto& r = fake::Requirements(req);
    if (EnvOff("LITERT_AMD_DISPATCH_HIP_BUFFERS")) {
      CHECK(r.types.size() == 1 &&
            r.types[0] == kLiteRtTensorBufferTypeHostMemory);
    } else {
      CHECK(r.types.size() == 2 && r.types[0] == amd::kHipTensorBufferType &&
            r.types[1] == kLiteRtTensorBufferTypeHostMemory);
    }

    struct Io {
      LiteRtTensorBuffer buffer;
      LiteRtTensorBufferHandle handle;
    };
    std::vector<LiteRtTensorBuffer> all;
    auto make = [&](LiteRtTensorBufferType t, const std::vector<float>& v) {
      Io io{fake::NewBuffer(24, t), 0};
      if (!v.empty()) std::memcpy(fake::BufferData(io.buffer), v.data(), 24);
      REQUIRE_OK(d->register_tensor_buffer(dev, io.buffer, &io.handle));
      all.push_back(io.buffer);
      return io;
    };
    auto run = [&](const Io& x, const Io& y, const Io& out) {
      REQUIRE_OK(d->attach_input(inv, 0, x.handle));
      REQUIRE_OK(d->attach_input(inv, 1, y.handle));
      REQUIRE_OK(d->attach_output(inv, 0, out.handle));
      return d->invoke(inv);
    };
    auto read = [](const Io& io) {
      std::vector<float> v(6);
      std::memcpy(v.data(), fake::BufferData(io.buffer), 24);
      return v;
    };
    constexpr auto kHost = kLiteRtTensorBufferTypeHostMemory;
    constexpr auto kHip = amd::kHipTensorBufferType;
    const int async_before = async_runs();

    const Io ha = make(kHost, a), hb = make(kHost, b), hout = make(kHost, {});
    REQUIRE_OK(run(ha, hb, hout));
    CHECK(AllClose(read(hout), ab));
    // The first device run learns which parameter the output is written to and
    // copies; the second binds the output buffer itself.
    const Io da = make(kHip, a), db = make(kHip, b), dout = make(kHip, {});
    for (int k = 0; k < 2; ++k) {
      std::memset(fake::BufferData(dout.buffer), 0, 24);
      REQUIRE_OK(run(da, db, dout));
      CHECK(AllClose(read(dout), ab));
    }
    const Io hout2 = make(kHost, {});
    REQUIRE_OK(run(da, hb, hout2));
    CHECK(AllClose(read(hout2), ab));
    const Io dout2 = make(kHip, {});
    REQUIRE_OK(run(ha, db, dout2));
    CHECK(AllClose(read(dout2), ab));

    // In place: the output buffer is also input 0. A host buffer is locked once
    // (read-write).
    const Io host_place = make(kHost, a);
    REQUIRE_OK(run(host_place, hb, host_place));
    CHECK(AllClose(read(host_place), ab));
    CHECK(fake::MaxLockDepth(host_place.buffer) == 1);
    REQUIRE_OK(run(host_place, hb, host_place));
    CHECK(AllClose(read(host_place), abb));
    // A device buffer is not bound as both: the output goes through staging.
    const Io dev_place = make(kHip, a);
    REQUIRE_OK(run(dev_place, db, dev_place));
    CHECK(AllClose(read(dev_place), ab));
    REQUIRE_OK(run(dev_place, db, dev_place));
    CHECK(AllClose(read(dev_place), abb));

    CHECK(async_runs() - async_before ==
          (streams && !EnvOff("LITERT_AMD_DISPATCH_ASYNC") ? 9 : 0));
    for (LiteRtTensorBuffer buf : all) CHECK(fake::OutstandingLocks(buf) == 0);
    d->invocation_context_destroy(inv);
    for (LiteRtTensorBuffer buf : all) fake::FreeBuffer(buf);
    d->device_context_destroy(dev);
    unsetenv("MIGRAPHX_MOCK_NO_STREAMS");
  }
  unsetenv("MIGRAPHX_MOCK_GPU");
}

}  // namespace

int main(int argc, char** argv) {
  const Config cfg = ParseArgs(argc, argv);
  const char* target = amd::MigraphxTarget(cfg.soc_model);
  REQUIRE(target != nullptr);

  void* lib = OpenLib(cfg.dispatch_lib);
  TestEntryPoint(lib);
  const auto* d = QueryDispatch(lib);
  TestLifecycle(d);

  const std::string bytecode = CompileOfflineBinary(target);
  TestRun(d, bytecode);
  TestBufferHandshake(d, bytecode);
  TestBadBytecode(d, bytecode);
  if (cfg.using_mock) {
    TestHipBufferHandlers(lib);
    TestGpuTarget(d, cfg);
  }

  if (cfg.using_mock)
    CHECK(MockLiveHandles(cfg) == 0);  // no MIGraphX handle leaked
  return Finish("stage1_dispatch");
}
