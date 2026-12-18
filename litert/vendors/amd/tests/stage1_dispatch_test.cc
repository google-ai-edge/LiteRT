// Stage 1 - Dispatch only (BUILD_YOUR_OWN_BACKEND.md sec. 1 and 8, step 1).
//
// A binary is compiled offline with the "vendor SDK" (MIGraphX directly, no compiler plugin) and
// only libLiteRtDispatch_AMD.so is exercised, the way `build_custom_npu_model_main` + `run_model`
// would. Runs on Linux with the bundled mock MIGraphX or, with --migraphx_lib=system, real ROCm.

#include <string>
#include <vector>

#include "litert/vendors/amd/amd_bytecode.h"
#include "litert/vendors/amd/amd_common.h"
#include "litert/vendors/amd/migraphx_api.h"
#include "litert/vendors/amd/tests/host/test_common.h"

using namespace amdtest;
namespace mgx = amd::mgx;

namespace {

constexpr int kM = 2, kN = 3;  // stage-1 tensor is {kM, kN}

// Offline compile: out = relu(in0 * in1) on a {2, 3} fp32 tensor, packaged as AMD bytecode.
std::string CompileOfflineBinary(const std::string& target) {
  const mgx::Api* api = mgx::GetApi();
  if (!api) std::fprintf(stderr, "MIGraphX unavailable: %s\n", mgx::ApiError().c_str());
  REQUIRE(api != nullptr);

  mgx::Owned program(api->program_destroy);
  mgx::Handle module = nullptr;  // borrowed from the program
  REQUIRE(api->program_create(program.out()) == mgx::kSuccess);
  REQUIRE(api->program_get_main_module(&module, program.get()) == mgx::kSuccess);

  size_t dims[2] = {kM, kN};
  mgx::Owned shape(api->shape_destroy);
  REQUIRE(api->shape_create(shape.out(), api->types.k_float, dims, 2) == mgx::kSuccess);
  mgx::Owned in0(api->instruction_destroy), in1(api->instruction_destroy);
  REQUIRE(api->module_add_parameter(in0.out(), module, "in0", shape.get()) == mgx::kSuccess);
  REQUIRE(api->module_add_parameter(in1.out(), module, "in1", shape.get()) == mgx::kSuccess);

  auto add_op = [&](const char* name, std::vector<mgx::CHandle> args) {
    mgx::Owned op(api->operation_destroy), list(api->instructions_destroy),
        ins(api->instruction_destroy);
    REQUIRE(api->operation_create(op.out(), name, nullptr) == mgx::kSuccess);
    REQUIRE(api->instructions_create(list.out(), args.data(), args.size()) == mgx::kSuccess);
    REQUIRE(api->module_add_instruction(ins.out(), module, op.get(), list.get()) ==
            mgx::kSuccess);
    return ins;
  };
  mgx::Owned product = add_op("mul", {in0.get(), in1.get()});
  mgx::Owned activated = add_op("relu", {product.get()});
  {
    mgx::CHandle out = activated.get();
    mgx::Owned list(api->instructions_destroy), ret(api->instruction_destroy);
    REQUIRE(api->instructions_create(list.out(), &out, 1) == mgx::kSuccess);
    REQUIRE(api->module_add_return(ret.out(), module, list.get()) == mgx::kSuccess);
  }

  mgx::Owned mgx_target(api->target_destroy), options(api->compile_options_destroy);
  REQUIRE(api->target_create(mgx_target.out(), target.c_str()) == mgx::kSuccess);
  REQUIRE(api->compile_options_create(options.out()) == mgx::kSuccess);
  REQUIRE(api->compile_options_set_offload_copy(options.get(), false) == mgx::kSuccess);
  REQUIRE(api->program_compile(program.get(), mgx_target.get(), options.get()) == mgx::kSuccess);

  std::string blob;
  REQUIRE(mgx::SaveProgram(*api, program.get(), &blob));
  amd::ModuleBuilder bytecode;
  bytecode.AddProgram("partition_0", target, 2, 1, {}, blob);
  return bytecode.Build();
}

LiteRtMemBuffer MemOf(const std::string& bytes, size_t offset = 0, size_t size = SIZE_MAX) {
  return LiteRtMemBuffer{-1, bytes.data(), offset,
                         size == SIZE_MAX ? bytes.size() - offset : size, 0};
}

void TestEntryPoint(void* lib) {
  auto query = Symbol<LiteRtDispatchQueryInterfaceT>(lib, "LiteRtDispatchQueryInterface");
  LiteRtInterface iface = nullptr;
  CHECK_STATUS(query(kLiteRtInterfaceBasic, {1, 0, 0}, nullptr), kLiteRtStatusErrorInvalidArgument);
  CHECK_STATUS(query(kLiteRtInterfaceBasic, {0, 9, 0}, &iface), kLiteRtStatusErrorUnsupported);
  CHECK_STATUS(query(kLiteRtInterfaceAsync, {1, 0, 0}, &iface), kLiteRtStatusErrorUnsupported);
  CHECK_STATUS(query(static_cast<LiteRtDispatchInterfaceId>(99), {1, 0, 0}, &iface),
               kLiteRtStatusErrorUnsupported);
  // A newer host must still get the V1 table.
  CHECK_STATUS(query(kLiteRtInterfaceBasic, {1, 99, 0}, &iface), kLiteRtStatusOk);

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
  CHECK_STATUS(d->check_runtime_compatibility({1, 0, 0}, nullptr, nullptr), kLiteRtStatusOk);
  CHECK_STATUS(d->get_vendor_id(nullptr), kLiteRtStatusErrorInvalidArgument);
}

void TestRun(const LiteRtDispatchInterface_V1* d, const std::string& bytecode) {
  const std::vector<LiteRtRankedTensorType> in = {fake::FloatType({kM, kN}),
                                                  fake::FloatType({kM, kN})};
  const std::vector<LiteRtRankedTensorType> out = {fake::FloatType({kM, kN})};
  const std::vector<float> a = {-1, 2, -3, 4, 5, -6}, b = {2, 2, 2, -1, 1, 1};

  std::vector<std::vector<float>> outputs;
  CHECK_STATUS(RunDispatch(d, kLiteRtDispatchExecutableTypeMlModel, MemOf(bytecode), in, out,
                           {a, b}, &outputs, /*runs=*/3),
               kLiteRtStatusOk);
  CHECK(outputs.size() == 1 && AllClose(outputs[0], {0, 4, 0, 0, 5, 0}));

  // The host passes the bytecode as base_addr + offset; check the offset is honoured.
  const std::string padded = std::string(16, 'x') + bytecode;
  const std::vector<float> c = {1, 1, 1, 1, 1, 1}, e = {3, -3, 3, -3, 3, -3};
  CHECK_STATUS(RunDispatch(d, kLiteRtDispatchExecutableTypeMlModel,
                           MemOf(padded, 16, bytecode.size()), in, out, {c, e}, &outputs),
               kLiteRtStatusOk);
  CHECK(outputs.size() == 1 && AllClose(outputs[0], {3, 0, 3, 0, 3, 0}));
}

void TestBufferHandshake(const LiteRtDispatchInterface_V1* d, const std::string& bytecode) {
  const LiteRtRuntimeContext* rc = fake::RuntimeContext();
  LiteRtDispatchDeviceContext dev = nullptr;
  REQUIRE_OK(d->device_context_create(rc, nullptr, &dev));
  LiteRtDispatchInvocationContext inv = nullptr;
  const LiteRtMemBuffer mem = MemOf(bytecode);
  REQUIRE_OK(d->invocation_context_create(rc, dev, kLiteRtDispatchExecutableTypeMlModel, &mem,
                                          "partition_0", 2, 1, &inv));

  LiteRtRankedTensorType type = fake::FloatType({kM, kN});
  LiteRtTensorBufferRequirements req = nullptr;
  REQUIRE_OK(d->get_input_requirements(inv, 0, &type, &req));
  const auto& r = fake::Requirements(req);
  CHECK(r.size == kM * kN * sizeof(float));
  CHECK(r.alignment == 64);
  CHECK(r.types.size() == 1 && r.types[0] == kLiteRtTensorBufferTypeHostMemory);

  LiteRtRankedTensorType bad = type;
  bad.element_type = kLiteRtElementTypeInt16;  // valid LiteRT type this backend does not lower
  CHECK_STATUS(d->get_output_requirements(inv, 0, &bad, &req), kLiteRtStatusErrorUnsupported);
  CHECK_STATUS(d->get_input_requirements(inv, 0, nullptr, &req), kLiteRtStatusErrorInvalidArgument);

  // Only host memory is accepted: the programs are compiled with offload_copy.
  LiteRtTensorBuffer ahwb = fake::NewBuffer(24, kLiteRtTensorBufferTypeAhwb);
  LiteRtTensorBufferHandle handle = 0;
  CHECK_STATUS(d->register_tensor_buffer(dev, ahwb, &handle), kLiteRtStatusErrorUnsupported);
  fake::FreeBuffer(ahwb);

  CHECK_STATUS(d->unregister_tensor_buffer(dev, 9999), kLiteRtStatusErrorNotFound);
  CHECK_STATUS(d->attach_input(inv, 5, 1), kLiteRtStatusErrorIndexOOB);
  CHECK_STATUS(d->attach_output(inv, -1, 1), kLiteRtStatusErrorIndexOOB);
  CHECK_STATUS(d->invoke(inv), kLiteRtStatusErrorMissingInputTensor);  // nothing attached

  // An input buffer smaller than the program parameter must be rejected, not overrun.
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
  CHECK(fake::OutstandingLocks(small) == 0 && fake::OutstandingLocks(full) == 0 &&
        fake::OutstandingLocks(out) == 0);

  d->invocation_context_destroy(inv);
  for (LiteRtTensorBuffer b : {small, full, out}) fake::FreeBuffer(b);
  d->device_context_destroy(dev);
}

void TestBadBytecode(const LiteRtDispatchInterface_V1* d, const std::string& good) {
  const LiteRtRuntimeContext* rc = fake::RuntimeContext();
  LiteRtDispatchDeviceContext dev = nullptr;
  REQUIRE_OK(d->device_context_create(rc, nullptr, &dev));

  auto create = [&](LiteRtDispatchExecutableType type, const LiteRtMemBuffer& mem, int n_in) {
    LiteRtDispatchInvocationContext inv = nullptr;
    const LiteRtStatus s =
        d->invocation_context_create(rc, dev, type, &mem, "partition_0", n_in, 1, &inv);
    if (s == kLiteRtStatusOk) d->invocation_context_destroy(inv);
    else CHECK(inv == nullptr);
    return s;
  };
  constexpr auto kMl = kLiteRtDispatchExecutableTypeMlModel;

  std::string bad_magic = good;
  bad_magic[0] = 'X';
  CHECK_STATUS(create(kMl, MemOf(bad_magic), 2), kLiteRtStatusErrorInvalidArgument);
  CHECK_STATUS(create(kMl, MemOf(good, 0, good.size() - 1), 2), kLiteRtStatusErrorInvalidArgument);
  CHECK_STATUS(create(kMl, MemOf(good, 0, 7), 2), kLiteRtStatusErrorInvalidArgument);
  CHECK_STATUS(create(kMl, MemOf(good), 3), kLiteRtStatusErrorInvalidArgument);  // wrong arity

  // A well-formed container whose payload is not a MIGraphX program.
  amd::ModuleBuilder garbage_module;
  garbage_module.AddProgram("partition_0", "ref", 2, 1, {}, "not a program");
  const std::string garbage = garbage_module.Build();
  CHECK_STATUS(create(kMl, MemOf(garbage), 2), kLiteRtStatusErrorRuntimeFailure);

  // Loading from a file descriptor alone (no mapped base_addr) is not implemented.
  CHECK_STATUS(create(kMl, LiteRtMemBuffer{5, nullptr, 0, 100, 0}, 2),
               kLiteRtStatusErrorUnsupported);
  CHECK_STATUS(create(kLiteRtDispatchExecutableTypeDspLibrary, MemOf(good), 2),
               kLiteRtStatusErrorUnsupported);
  CHECK_STATUS(create(kLiteRtDispatchExecutableTypeJitHandle, LiteRtMemBuffer{-1, nullptr, 0, 0, 0}, 2),
               kLiteRtStatusErrorInvalidArgument);
  d->device_context_destroy(dev);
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

  if (cfg.using_mock) CHECK(MockLiveHandles(cfg) == 0);  // no MIGraphX handle leaked
  return Finish("stage1_dispatch");
}
