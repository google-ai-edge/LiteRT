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

#include "ml_drift_delegate/delegate/buffer_handler_opencl.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <utility>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/base/attributes.h"  // from @com_google_absl
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "ml_drift/cl/buffer.h"  // from @ml_drift
#include "ml_drift/cl/cl_command_queue.h"  // from @ml_drift
#include "ml_drift/cl/cl_context.h"  // from @ml_drift
#include "ml_drift/cl/cl_device.h"  // from @ml_drift
#include "ml_drift/cl/environment.h"  // from @ml_drift
#include "ml_drift/cl/opencl_wrapper.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "litert/c/litert_any.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_custom_tensor_buffer.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/cc/litert_any.h"
#include "litert/test/matchers.h"
#include <CL/cl.h>

namespace litert {
namespace {

class BufferHandlerOpenClTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // MSAN does not support GPU tests.
#if defined(MEMORY_SANITIZER) || defined(THREAD_SANITIZER)
    GTEST_SKIP() << "GPU tests are not supported in MSAN";
#endif

    if (!ml_drift::cl::LoadOpenCL().ok()) {
      GTEST_SKIP() << "OpenCL not loaded for ml_drift";
    }

    ASSERT_OK(ml_drift::cl::CreateEnvironment(&env_));

    LITERT_ASSERT_OK_AND_ASSIGN(
        LiteRtAny context_id,
        litert::ToLiteRtAny(litert::LiteRtVariant(
            reinterpret_cast<int64_t>(env_.context().context()))));

    LITERT_ASSERT_OK_AND_ASSIGN(
        LiteRtAny queue_id,
        litert::ToLiteRtAny(litert::LiteRtVariant(
            reinterpret_cast<int64_t>(env_.queue()->queue()))));

    const std::array<LiteRtEnvOption, 2> environment_options = {
        LiteRtEnvOption{
            /*.tag=*/kLiteRtEnvOptionTagOpenClContext,
            /*.value=*/context_id,
        },
        LiteRtEnvOption{
            /*.tag=*/kLiteRtEnvOptionTagOpenClCommandQueue,
            /*.value=*/queue_id,
        },
    };
    ASSERT_EQ(
        LiteRtCreateEnvironment(environment_options.size(),
                                environment_options.data(), &environment_),
        kLiteRtStatusOk);
  }

  void TearDown() override {
    if (environment_) {
      LiteRtDestroyEnvironment(environment_);
    }
  }

  ml_drift::cl::Environment env_;
  LiteRtEnvironment environment_ = nullptr;
};

TEST_F(BufferHandlerOpenClTest, TestCreateOpenClMemory) {
  LiteRtRankedTensorType tensorType;
  tensorType.element_type = kLiteRtElementTypeFloat32;
  tensorType.layout.rank = 2;
  tensorType.layout.dimensions[0] = 4;
  tensorType.layout.dimensions[1] = 4;
  tensorType.layout.has_strides = false;

  size_t bytes = 4 * 4 * sizeof(float);
  HwMemoryInfoPtr memoryInfo = nullptr;

  auto status = LiteRtCreateOpenClMemory(
      env_.context().context(), env_.queue()->queue(), &tensorType,
      kLiteRtTensorBufferTypeOpenClBuffer, bytes, bytes, &memoryInfo);
  ASSERT_EQ(status, kLiteRtStatusOk);
  ASSERT_NE(memoryInfo, nullptr);

  status = LiteRtDestroyOpenClMemory(memoryInfo);
  ASSERT_EQ(status, kLiteRtStatusOk);
}

TEST_F(BufferHandlerOpenClTest, TestLockUnlockOpenClMemory) {
  LiteRtRankedTensorType tensorType;
  tensorType.element_type = kLiteRtElementTypeFloat32;
  tensorType.layout.rank = 1;
  tensorType.layout.dimensions[0] = 4;
  tensorType.layout.has_strides = false;

  size_t bytes = 4 * sizeof(float);
  HwMemoryInfoPtr memoryInfo = nullptr;

  auto status = LiteRtCreateOpenClMemory(
      env_.context().context(), env_.queue()->queue(), &tensorType,
      kLiteRtTensorBufferTypeOpenClBuffer, bytes, bytes, &memoryInfo);
  ASSERT_EQ(status, kLiteRtStatusOk);

  void* hostMemory = nullptr;
  status = LiteRtLockOpenClMemory(memoryInfo, kLiteRtTensorBufferLockModeWrite,
                                  &hostMemory);
  ASSERT_EQ(status, kLiteRtStatusOk);
  ASSERT_NE(hostMemory, nullptr);

  float* floatMemory = static_cast<float*>(hostMemory);
  for (int i = 0; i < 4; ++i) {
    floatMemory[i] = static_cast<float>(i);
  }

  status = LiteRtUnlockOpenClMemory(memoryInfo);
  ASSERT_EQ(status, kLiteRtStatusOk);

  // Read back
  hostMemory = nullptr;
  status = LiteRtLockOpenClMemory(memoryInfo, kLiteRtTensorBufferLockModeRead,
                                  &hostMemory);
  ASSERT_EQ(status, kLiteRtStatusOk);
  ASSERT_NE(hostMemory, nullptr);
  floatMemory = static_cast<float*>(hostMemory);
  for (int i = 0; i < 4; ++i) {
    EXPECT_NEAR(floatMemory[i], static_cast<float>(i), 0.0001f);
  }

  status = LiteRtUnlockOpenClMemory(memoryInfo);
  ASSERT_EQ(status, kLiteRtStatusOk);

  status = LiteRtDestroyOpenClMemory(memoryInfo);
  ASSERT_EQ(status, kLiteRtStatusOk);
}

TEST_F(BufferHandlerOpenClTest, TestClearOpenClMemory) {
  LiteRtRankedTensorType tensorType;
  tensorType.element_type = kLiteRtElementTypeFloat32;
  tensorType.layout.rank = 1;
  tensorType.layout.dimensions[0] = 4;
  tensorType.layout.has_strides = false;

  size_t bytes = 4 * sizeof(float);
  HwMemoryInfoPtr memoryInfo = nullptr;

  auto status = LiteRtCreateOpenClMemory(
      env_.context().context(), env_.queue()->queue(), &tensorType,
      kLiteRtTensorBufferTypeOpenClBuffer, bytes, bytes, &memoryInfo);
  ASSERT_EQ(status, kLiteRtStatusOk);

  // Write some data
  void* hostMemory = nullptr;
  status = LiteRtLockOpenClMemory(memoryInfo, kLiteRtTensorBufferLockModeWrite,
                                  &hostMemory);
  ASSERT_EQ(status, kLiteRtStatusOk);
  float* floatMemory = static_cast<float*>(hostMemory);
  for (int i = 0; i < 4; ++i) {
    floatMemory[i] = static_cast<float>(i + 1);
  }
  status = LiteRtUnlockOpenClMemory(memoryInfo);
  ASSERT_EQ(status, kLiteRtStatusOk);

  // Clear memory
  status = LiteRtClearOpenClMemory(memoryInfo);
  ASSERT_EQ(status, kLiteRtStatusOk);

  // Read back and verify it is zero
  status = LiteRtLockOpenClMemory(memoryInfo, kLiteRtTensorBufferLockModeRead,
                                  &hostMemory);
  ASSERT_EQ(status, kLiteRtStatusOk);
  floatMemory = static_cast<float*>(hostMemory);
  for (int i = 0; i < 4; ++i) {
    EXPECT_EQ(floatMemory[i], 0.0f);
  }
  status = LiteRtUnlockOpenClMemory(memoryInfo);
  ASSERT_EQ(status, kLiteRtStatusOk);

  status = LiteRtDestroyOpenClMemory(memoryInfo);
  ASSERT_EQ(status, kLiteRtStatusOk);
}

TEST_F(BufferHandlerOpenClTest, TestImportOpenClMemory) {
  LiteRtRankedTensorType tensorType;
  tensorType.element_type = kLiteRtElementTypeFloat32;
  tensorType.layout.rank = 1;
  tensorType.layout.dimensions[0] = 4;
  tensorType.layout.has_strides = false;
  size_t bytes = 4 * sizeof(float);

  // Create an explicit OpenCL buffer using ml_drift library backing open_cl
  ml_drift::cl::Buffer cl_buffer;
  ASSERT_OK(
      ml_drift::cl::CreateReadWriteBuffer(bytes, &env_.context(), &cl_buffer));

  HwMemoryInfoPtr memoryInfo = nullptr;

  auto status = LiteRtImportOpenClMemory(
      env_.context().context(), env_.queue()->queue(), &tensorType,
      kLiteRtTensorBufferTypeOpenClBufferPacked,
      reinterpret_cast<void*>(cl_buffer.GetMemoryPtr()), bytes, bytes,
      &memoryInfo);
  ASSERT_EQ(status, kLiteRtStatusOk);
  ASSERT_NE(memoryInfo, nullptr);

  status = LiteRtDestroyOpenClMemory(memoryInfo);
  ASSERT_EQ(status, kLiteRtStatusOk);
}

TEST_F(BufferHandlerOpenClTest, TestLockUnlockOpenClBufferPacked) {
  LiteRtRankedTensorType tensorType;
  tensorType.element_type = kLiteRtElementTypeFloat32;
  tensorType.layout.rank = 1;
  tensorType.layout.dimensions[0] = 4;
  tensorType.layout.has_strides = false;

  size_t bytes = 4 * sizeof(float);
  HwMemoryInfoPtr memoryInfo = nullptr;

  auto status = LiteRtCreateOpenClMemory(
      env_.context().context(), env_.queue()->queue(), &tensorType,
      kLiteRtTensorBufferTypeOpenClBufferPacked, bytes, bytes, &memoryInfo);
  ASSERT_EQ(status, kLiteRtStatusOk);

  void* hostMemory = nullptr;
  status = LiteRtLockOpenClMemory(memoryInfo, kLiteRtTensorBufferLockModeWrite,
                                  &hostMemory);
  ASSERT_EQ(status, kLiteRtStatusOk);
  ASSERT_NE(hostMemory, nullptr);

  float* floatMemory = static_cast<float*>(hostMemory);
  for (int i = 0; i < 4; ++i) {
    floatMemory[i] = static_cast<float>(i);
  }

  status = LiteRtUnlockOpenClMemory(memoryInfo);
  ASSERT_EQ(status, kLiteRtStatusOk);

  // Read back
  hostMemory = nullptr;
  status = LiteRtLockOpenClMemory(memoryInfo, kLiteRtTensorBufferLockModeRead,
                                  &hostMemory);
  ASSERT_EQ(status, kLiteRtStatusOk);
  ASSERT_NE(hostMemory, nullptr);
  floatMemory = static_cast<float*>(hostMemory);
  for (int i = 0; i < 4; ++i) {
    EXPECT_NEAR(floatMemory[i], static_cast<float>(i), 0.0001f);
  }

  status = LiteRtUnlockOpenClMemory(memoryInfo);
  ASSERT_EQ(status, kLiteRtStatusOk);

  status = LiteRtDestroyOpenClMemory(memoryInfo);
  ASSERT_EQ(status, kLiteRtStatusOk);
}

struct OpenClMemoryDeleter {
  void operator()(HwMemoryInfoPtr ptr) const {
    EXPECT_EQ(LiteRtDestroyOpenClMemory(ptr), kLiteRtStatusOk);
  }
};
using ScopedOpenClMemory = std::unique_ptr<HwMemoryInfo, OpenClMemoryDeleter>;

template <typename Fn, typename... Args>
ABSL_ATTRIBUTE_NO_SANITIZE_CFI decltype(auto) CallOpenCl(Fn fn,
                                                         Args&&... args) {
  return fn(std::forward<Args>(args)...);
}

struct FakeOpenClDeviceDescriptor {
  cl_device_id id = nullptr;
  const char* name = nullptr;
  const char* vendor = nullptr;
  cl_device_id parent_device = nullptr;
};

struct FakeOpenClDeviceState {
  cl_context target_context = nullptr;
  cl_platform_id platform_id = nullptr;
  cl_device_id active_device = nullptr;
  std::array<FakeOpenClDeviceDescriptor, 8> devices{};
  int device_info_queries = 0;
  ::ml_drift::cl::PFN_clGetContextInfo real_get_context_info = nullptr;
  ::ml_drift::cl::PFN_clGetDeviceInfo real_get_device_info = nullptr;
};

FakeOpenClDeviceState* g_fake_device_state = nullptr;

cl_int CL_API_CALL FakeGetContextInfo(cl_context context,
                                      cl_context_info param_name,
                                      size_t param_value_size,
                                      void* param_value,
                                      size_t* param_value_size_ret) {
  if (g_fake_device_state != nullptr &&
      context == g_fake_device_state->target_context &&
      param_name == CL_CONTEXT_DEVICES) {
    if (param_value_size_ret != nullptr) {
      *param_value_size_ret = sizeof(cl_device_id);
    }
    if (param_value != nullptr && param_value_size >= sizeof(cl_device_id)) {
      *static_cast<cl_device_id*>(param_value) =
          g_fake_device_state->active_device;
    }
    return CL_SUCCESS;
  }
  return CallOpenCl(g_fake_device_state->real_get_context_info, context,
                    param_name, param_value_size, param_value,
                    param_value_size_ret);
}

cl_int CL_API_CALL FakeGetDeviceInfo(cl_device_id device,
                                     cl_device_info param_name,
                                     size_t param_value_size, void* param_value,
                                     size_t* param_value_size_ret) {
  if (g_fake_device_state != nullptr) {
    for (const FakeOpenClDeviceDescriptor& desc :
         g_fake_device_state->devices) {
      if (desc.id == nullptr || device != desc.id) {
        continue;
      }
      if (param_name == CL_DEVICE_PARENT_DEVICE) {
        if (param_value_size_ret != nullptr) {
          *param_value_size_ret = sizeof(cl_device_id);
        }
        if (param_value != nullptr &&
            param_value_size >= sizeof(cl_device_id)) {
          *static_cast<cl_device_id*>(param_value) = desc.parent_device;
        }
        return CL_SUCCESS;
      }
      if (param_name == CL_DEVICE_PLATFORM) {
        if (param_value_size_ret != nullptr) {
          *param_value_size_ret = sizeof(cl_platform_id);
        }
        if (param_value != nullptr &&
            param_value_size >= sizeof(cl_platform_id)) {
          *static_cast<cl_platform_id*>(param_value) =
              g_fake_device_state->platform_id;
        }
        return CL_SUCCESS;
      }
      const char* str_val = nullptr;
      if (param_name == CL_DEVICE_NAME) {
        ++g_fake_device_state->device_info_queries;
        str_val = desc.name;
      } else if (param_name == CL_DEVICE_VENDOR) {
        str_val = desc.vendor;
      } else if (param_name == CL_DEVICE_OPENCL_C_VERSION) {
        str_val = "OpenCL C 3.0";
      }
      if (str_val != nullptr) {
        const size_t len = std::strlen(str_val) + 1;
        if (param_value_size_ret != nullptr) {
          *param_value_size_ret = len;
        }
        if (param_value != nullptr && param_value_size >= len) {
          std::memcpy(param_value, str_val, len);
        }
        return CL_SUCCESS;
      }
      return CL_INVALID_VALUE;
    }
  }
  return CallOpenCl(g_fake_device_state->real_get_device_info, device,
                    param_name, param_value_size, param_value,
                    param_value_size_ret);
}

class ScopedFakeOpenClDevice {
 public:
  ScopedFakeOpenClDevice(cl_context context, cl_platform_id platform_id,
                         const char* name, const char* vendor) {
    static uintptr_t next_fake_device_id = 0x1000;
    const cl_device_id fake_device =
        reinterpret_cast<cl_device_id>(++next_fake_device_id);
    state_.target_context = context;
    state_.platform_id = platform_id;
    state_.active_device = fake_device;
    state_.devices[0] = {fake_device, name, vendor};
    state_.real_get_context_info = ::ml_drift::cl::clGetContextInfo;
    state_.real_get_device_info = ::ml_drift::cl::clGetDeviceInfo;
    g_fake_device_state = &state_;
    ::ml_drift::cl::clGetContextInfo = &FakeGetContextInfo;
    ::ml_drift::cl::clGetDeviceInfo = &FakeGetDeviceInfo;
  }

  ScopedFakeOpenClDevice(const ScopedFakeOpenClDevice&) = delete;
  ScopedFakeOpenClDevice& operator=(const ScopedFakeOpenClDevice&) = delete;

  ~ScopedFakeOpenClDevice() {
    ::ml_drift::cl::clGetContextInfo = state_.real_get_context_info;
    ::ml_drift::cl::clGetDeviceInfo = state_.real_get_device_info;
    g_fake_device_state = nullptr;
  }

 private:
  FakeOpenClDeviceState state_;
};

class ScopedFakePowerVrDxtDevice : public ScopedFakeOpenClDevice {
 public:
  ScopedFakePowerVrDxtDevice(cl_context context, cl_platform_id platform_id)
      : ScopedFakeOpenClDevice(context, platform_id, "PowerVR DXT-48-1536",
                               "Imagination Technologies") {}
};

TEST_F(BufferHandlerOpenClTest, TestOpenClBufferPackedHostAllocFlag) {
  LiteRtRankedTensorType tensor_type{};
  tensor_type.element_type = kLiteRtElementTypeFloat32;
  tensor_type.layout.rank = 1;
  tensor_type.layout.dimensions[0] = 16;
  tensor_type.layout.has_strides = false;
  const size_t bytes = 16 * sizeof(float);

  HwMemoryInfoPtr default_packed_raw = nullptr;
  ASSERT_EQ(LiteRtCreateOpenClMemory(env_.context().context(),
                                     env_.queue()->queue(), &tensor_type,
                                     kLiteRtTensorBufferTypeOpenClBufferPacked,
                                     bytes, bytes, &default_packed_raw),
            kLiteRtStatusOk);
  ASSERT_NE(default_packed_raw, nullptr);
  ScopedOpenClMemory default_packed_info(default_packed_raw);

  cl_mem default_mem = static_cast<cl_mem>(default_packed_info->raw_handle);
  cl_mem_flags default_flags = 0;
  ASSERT_EQ(
      CallOpenCl(::ml_drift::cl::clGetMemObjectInfo, default_mem, CL_MEM_FLAGS,
                 sizeof(default_flags), &default_flags, nullptr),
      CL_SUCCESS);
  const auto& gpu_info = env_.device().GetInfo();
  const bool expect_host_alloc =
      gpu_info.IsPowerVR() &&
      (gpu_info.powervr_info.IsImgDxx() || gpu_info.powervr_info.IsImgCxx());
  EXPECT_EQ((default_flags & CL_MEM_ALLOC_HOST_PTR) != 0, expect_host_alloc);

  ScopedFakePowerVrDxtDevice fake_powervr(env_.context().context(),
                                          env_.device().platform());

  HwMemoryInfoPtr packed_raw = nullptr;
  ASSERT_EQ(LiteRtCreateOpenClMemory(env_.context().context(),
                                     env_.queue()->queue(), &tensor_type,
                                     kLiteRtTensorBufferTypeOpenClBufferPacked,
                                     bytes, bytes, &packed_raw),
            kLiteRtStatusOk);
  ASSERT_NE(packed_raw, nullptr);
  ScopedOpenClMemory packed_info(packed_raw);

  cl_mem packed_mem = static_cast<cl_mem>(packed_info->raw_handle);
  cl_mem_flags packed_flags = 0;
  ASSERT_EQ(
      CallOpenCl(::ml_drift::cl::clGetMemObjectInfo, packed_mem, CL_MEM_FLAGS,
                 sizeof(packed_flags), &packed_flags, nullptr),
      CL_SUCCESS);
  EXPECT_NE(packed_flags & CL_MEM_ALLOC_HOST_PTR, 0u);
  EXPECT_NE(packed_flags & CL_MEM_READ_WRITE, 0u);

  // Non-packed OpenClBuffer should NOT set CL_MEM_ALLOC_HOST_PTR.
  HwMemoryInfoPtr buffer_raw = nullptr;
  ASSERT_EQ(LiteRtCreateOpenClMemory(
                env_.context().context(), env_.queue()->queue(), &tensor_type,
                kLiteRtTensorBufferTypeOpenClBuffer, bytes, bytes, &buffer_raw),
            kLiteRtStatusOk);
  ASSERT_NE(buffer_raw, nullptr);
  ScopedOpenClMemory buffer_info(buffer_raw);

  cl_mem buffer_mem = static_cast<cl_mem>(buffer_info->raw_handle);
  cl_mem_flags buffer_flags = 0;
  ASSERT_EQ(
      CallOpenCl(::ml_drift::cl::clGetMemObjectInfo, buffer_mem, CL_MEM_FLAGS,
                 sizeof(buffer_flags), &buffer_flags, nullptr),
      CL_SUCCESS);
  EXPECT_EQ(buffer_flags & CL_MEM_ALLOC_HOST_PTR, 0u);
}

TEST_F(BufferHandlerOpenClTest, TestOpenClBufferPackedReadWriteClearCoherence) {
  ScopedFakePowerVrDxtDevice fake_powervr(env_.context().context(),
                                          env_.device().platform());

  constexpr size_t kNumElements = 16;
  constexpr size_t kBytes = kNumElements * sizeof(float);
  LiteRtRankedTensorType tensor_type{};
  tensor_type.element_type = kLiteRtElementTypeFloat32;
  tensor_type.layout.rank = 1;
  tensor_type.layout.dimensions[0] = kNumElements;
  tensor_type.layout.has_strides = false;

  HwMemoryInfoPtr raw_info = nullptr;
  ASSERT_EQ(LiteRtCreateOpenClMemory(env_.context().context(),
                                     env_.queue()->queue(), &tensor_type,
                                     kLiteRtTensorBufferTypeOpenClBufferPacked,
                                     kBytes, kBytes, &raw_info),
            kLiteRtStatusOk);
  ASSERT_NE(raw_info, nullptr);
  ScopedOpenClMemory memory_info(raw_info);

  cl_mem cl_buf = static_cast<cl_mem>(memory_info->raw_handle);

  // 1. Lock(Write) -> Unlock -> GPU clEnqueueReadBuffer sees CPU writes.
  void* host_ptr = nullptr;
  ASSERT_EQ(LiteRtLockOpenClMemory(memory_info.get(),
                                   kLiteRtTensorBufferLockModeWrite, &host_ptr),
            kLiteRtStatusOk);
  ASSERT_NE(host_ptr, nullptr);
  float* cpu_floats = static_cast<float*>(host_ptr);
  for (size_t i = 0; i < kNumElements; ++i) {
    cpu_floats[i] = static_cast<float>(i) * 1.5f + 2.0f;
  }
  // Clearing while locked must be rejected.
  EXPECT_EQ(LiteRtClearOpenClMemory(memory_info.get()),
            kLiteRtStatusErrorRuntimeFailure);
  ASSERT_EQ(LiteRtUnlockOpenClMemory(memory_info.get()), kLiteRtStatusOk);

  std::array<float, kNumElements> gpu_readback{};
  ASSERT_EQ(CallOpenCl(::ml_drift::cl::clEnqueueReadBuffer,
                       env_.queue()->queue(), cl_buf, CL_TRUE, /*offset=*/0,
                       kBytes, gpu_readback.data(), 0, nullptr, nullptr),
            CL_SUCCESS);
  for (size_t i = 0; i < kNumElements; ++i) {
    EXPECT_FLOAT_EQ(gpu_readback[i], static_cast<float>(i) * 1.5f + 2.0f);
  }

  // 2. GPU clEnqueueWriteBuffer -> Lock(Read) sees GPU writes.
  std::array<float, kNumElements> gpu_upload{};
  for (size_t i = 0; i < kNumElements; ++i) {
    gpu_upload[i] = 100.0f - static_cast<float>(i);
  }
  ASSERT_EQ(CallOpenCl(::ml_drift::cl::clEnqueueWriteBuffer,
                       env_.queue()->queue(), cl_buf, CL_TRUE, /*offset=*/0,
                       kBytes, gpu_upload.data(), 0, nullptr, nullptr),
            CL_SUCCESS);

  host_ptr = nullptr;
  ASSERT_EQ(LiteRtLockOpenClMemory(memory_info.get(),
                                   kLiteRtTensorBufferLockModeRead, &host_ptr),
            kLiteRtStatusOk);
  ASSERT_NE(host_ptr, nullptr);
  cpu_floats = static_cast<float*>(host_ptr);
  for (size_t i = 0; i < kNumElements; ++i) {
    EXPECT_FLOAT_EQ(cpu_floats[i], 100.0f - static_cast<float>(i));
  }
  ASSERT_EQ(LiteRtUnlockOpenClMemory(memory_info.get()), kLiteRtStatusOk);

  // 3. LiteRtClearOpenClMemory zeroes buffer contents and calls clFinish.
  {
    struct FinishHookState {
      ::ml_drift::cl::PFN_clFinish real_finish = nullptr;
      int call_count = 0;
    };
    static FinishHookState* g_finish_state = nullptr;
    auto fake_finish = [](cl_command_queue queue) -> cl_int {
      if (g_finish_state != nullptr) {
        ++g_finish_state->call_count;
      }
      return CallOpenCl(g_finish_state->real_finish, queue);
    };
    FinishHookState finish_state;
    finish_state.real_finish = ::ml_drift::cl::clFinish;
    g_finish_state = &finish_state;
    ::ml_drift::cl::clFinish = +fake_finish;
    absl::Cleanup restore_finish = [&finish_state] {
      ::ml_drift::cl::clFinish = finish_state.real_finish;
      g_finish_state = nullptr;
    };
    ASSERT_EQ(LiteRtClearOpenClMemory(memory_info.get()), kLiteRtStatusOk);
    EXPECT_EQ(finish_state.call_count, 1);
  }

  host_ptr = nullptr;
  ASSERT_EQ(LiteRtLockOpenClMemory(memory_info.get(),
                                   kLiteRtTensorBufferLockModeRead, &host_ptr),
            kLiteRtStatusOk);
  ASSERT_NE(host_ptr, nullptr);
  cpu_floats = static_cast<float*>(host_ptr);
  for (size_t i = 0; i < kNumElements; ++i) {
    EXPECT_FLOAT_EQ(cpu_floats[i], 0.0f);
  }
  ASSERT_EQ(LiteRtUnlockOpenClMemory(memory_info.get()), kLiteRtStatusOk);
}

TEST_F(BufferHandlerOpenClTest, TestOpenClBufferPackedZeroBytes) {
  LiteRtRankedTensorType zero_tensor_type{};
  zero_tensor_type.element_type = kLiteRtElementTypeFloat32;
  zero_tensor_type.layout.rank = 1;
  zero_tensor_type.layout.dimensions[0] = 0;
  zero_tensor_type.layout.has_strides = false;

  // Standard allocation path (non-PowerVR).
  {
    ScopedFakeOpenClDevice fake_adreno(env_.context().context(),
                                       env_.device().platform(), "Adreno 830",
                                       "Qualcomm");
    HwMemoryInfoPtr zero_raw = nullptr;
    ASSERT_EQ(LiteRtCreateOpenClMemory(
                  env_.context().context(), env_.queue()->queue(),
                  &zero_tensor_type, kLiteRtTensorBufferTypeOpenClBufferPacked,
                  /*bytes=*/0, /*packed_bytes=*/0, &zero_raw),
              kLiteRtStatusOk);
    ASSERT_NE(zero_raw, nullptr);
    ScopedOpenClMemory zero_info(zero_raw);

    cl_mem_flags flags = 0;
    ASSERT_EQ(CallOpenCl(::ml_drift::cl::clGetMemObjectInfo,
                         static_cast<cl_mem>(zero_info->raw_handle),
                         CL_MEM_FLAGS, sizeof(flags), &flags, nullptr),
              CL_SUCCESS);
    EXPECT_EQ(flags & CL_MEM_ALLOC_HOST_PTR, 0u);

    void* zero_ptr = nullptr;
    ASSERT_EQ(LiteRtLockOpenClMemory(zero_info.get(),
                                     kLiteRtTensorBufferLockModeWrite,
                                     &zero_ptr),
              kLiteRtStatusOk);
    EXPECT_NE(zero_ptr, nullptr);
    ASSERT_EQ(LiteRtUnlockOpenClMemory(zero_info.get()), kLiteRtStatusOk);
    ASSERT_EQ(LiteRtClearOpenClMemory(zero_info.get()), kLiteRtStatusOk);
  }

  // Host-allocated path (PowerVR DXT).
  ScopedFakePowerVrDxtDevice fake_powervr(env_.context().context(),
                                          env_.device().platform());

  HwMemoryInfoPtr zero_raw = nullptr;
  ASSERT_EQ(LiteRtCreateOpenClMemory(
                env_.context().context(), env_.queue()->queue(),
                &zero_tensor_type, kLiteRtTensorBufferTypeOpenClBufferPacked,
                /*bytes=*/0, /*packed_bytes=*/0, &zero_raw),
            kLiteRtStatusOk);
  ASSERT_NE(zero_raw, nullptr);
  ScopedOpenClMemory zero_info(zero_raw);

  void* zero_ptr = nullptr;
  ASSERT_EQ(LiteRtLockOpenClMemory(zero_info.get(),
                                   kLiteRtTensorBufferLockModeWrite, &zero_ptr),
            kLiteRtStatusOk);
  EXPECT_NE(zero_ptr, nullptr);
  ASSERT_EQ(LiteRtUnlockOpenClMemory(zero_info.get()), kLiteRtStatusOk);
  ASSERT_EQ(LiteRtClearOpenClMemory(zero_info.get()), kLiteRtStatusOk);
}

TEST_F(BufferHandlerOpenClTest, TestInvalidArgumentsAndNullQueueErrors) {
  LiteRtRankedTensorType tensor_type{};
  tensor_type.element_type = kLiteRtElementTypeFloat32;
  tensor_type.layout.rank = 1;
  tensor_type.layout.dimensions[0] = 16;
  tensor_type.layout.has_strides = false;
  constexpr size_t kBytes = 16 * sizeof(float);

  HwMemoryInfoPtr out_info = nullptr;
  EXPECT_EQ(
      LiteRtCreateOpenClMemory(env_.context().context(), env_.queue()->queue(),
                               /*tensor_type=*/nullptr,
                               kLiteRtTensorBufferTypeOpenClBufferPacked,
                               kBytes, kBytes, &out_info),
      kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LiteRtCreateOpenClMemory(
                env_.context().context(), env_.queue()->queue(), &tensor_type,
                kLiteRtTensorBufferTypeOpenClBufferPacked, kBytes, kBytes,
                /*opencl_memory_info=*/nullptr),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(
      LiteRtCreateOpenClMemory(
          /*device_id=*/nullptr, env_.queue()->queue(), &tensor_type,
          kLiteRtTensorBufferTypeOpenClBufferPacked, kBytes, kBytes, &out_info),
      kLiteRtStatusErrorInvalidArgument);
  // Oversized packed_bytes exceeding the 4-channel-padded BHWC(16,1,1,1)
  // tensor descriptor capacity (256 bytes).
  EXPECT_EQ(LiteRtCreateOpenClMemory(env_.context().context(),
                                     env_.queue()->queue(), &tensor_type,
                                     kLiteRtTensorBufferTypeOpenClBufferPacked,
                                     kBytes, kBytes * 8, &out_info),
            kLiteRtStatusErrorInvalidArgument);
  if (out_info != nullptr) {
    ScopedOpenClMemory unexpected_info(out_info);
    out_info = nullptr;
  }

  ::ml_drift::cl::Buffer external_buf;
  ASSERT_OK(::ml_drift::cl::CreateReadWriteBuffer(kBytes, &env_.context(),
                                                  &external_buf));
  void* raw_buf_handle = reinterpret_cast<void*>(external_buf.GetMemoryPtr());
  EXPECT_EQ(
      LiteRtImportOpenClMemory(env_.context().context(), env_.queue()->queue(),
                               /*tensor_type=*/nullptr,
                               kLiteRtTensorBufferTypeOpenClBufferPacked,
                               raw_buf_handle, kBytes, kBytes, &out_info),
      kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LiteRtImportOpenClMemory(
                env_.context().context(), env_.queue()->queue(), &tensor_type,
                kLiteRtTensorBufferTypeOpenClBufferPacked,
                /*hw_buffer_handle=*/nullptr, kBytes, kBytes, &out_info),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LiteRtImportOpenClMemory(
                env_.context().context(), env_.queue()->queue(), &tensor_type,
                kLiteRtTensorBufferTypeOpenClBufferPacked, raw_buf_handle,
                kBytes, kBytes, /*hw_memory_info=*/nullptr),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(LiteRtImportOpenClMemory(
                /*device_id=*/nullptr, env_.queue()->queue(), &tensor_type,
                kLiteRtTensorBufferTypeOpenClBufferPacked, raw_buf_handle,
                kBytes, kBytes, &out_info),
            kLiteRtStatusErrorInvalidArgument);

  // Packed buffer created with a null command queue fails cleanly on Lock/Clear
  // and destroys safely.
  HwMemoryInfoPtr null_queue_raw = nullptr;
  ASSERT_EQ(LiteRtCreateOpenClMemory(env_.context().context(),
                                     /*queue_id=*/nullptr, &tensor_type,
                                     kLiteRtTensorBufferTypeOpenClBufferPacked,
                                     kBytes, kBytes, &null_queue_raw),
            kLiteRtStatusOk);
  ASSERT_NE(null_queue_raw, nullptr);
  ScopedOpenClMemory null_queue_info(null_queue_raw);

  void* mapped_ptr = nullptr;
  EXPECT_EQ(
      LiteRtLockOpenClMemory(null_queue_info.get(),
                             kLiteRtTensorBufferLockModeWrite, &mapped_ptr),
      kLiteRtStatusErrorRuntimeFailure);
  EXPECT_EQ(LiteRtClearOpenClMemory(null_queue_info.get()),
            kLiteRtStatusErrorRuntimeFailure);

  // Null `clCreateBuffer` dispatch pointer fails cleanly instead of crashing.
  {
    auto* saved_create_buffer = ::ml_drift::cl::clCreateBuffer;
    ::ml_drift::cl::clCreateBuffer = nullptr;
    absl::Cleanup restore_create_buffer = [saved_create_buffer] {
      ::ml_drift::cl::clCreateBuffer = saved_create_buffer;
    };
    HwMemoryInfoPtr failed_raw = nullptr;
    EXPECT_EQ(LiteRtCreateOpenClMemory(
                  env_.context().context(), env_.queue()->queue(), &tensor_type,
                  kLiteRtTensorBufferTypeOpenClBufferPacked, kBytes, kBytes,
                  &failed_raw),
              kLiteRtStatusErrorRuntimeFailure);
    EXPECT_EQ(failed_raw, nullptr);
  }

  // Null `clEnqueueMapBuffer` and null `clFinish` dispatch pointers are handled
  // safely when the command queue is valid.
  {
    HwMemoryInfoPtr packed_raw = nullptr;
    ASSERT_EQ(LiteRtCreateOpenClMemory(
                  env_.context().context(), env_.queue()->queue(), &tensor_type,
                  kLiteRtTensorBufferTypeOpenClBufferPacked, kBytes, kBytes,
                  &packed_raw),
              kLiteRtStatusOk);
    ASSERT_NE(packed_raw, nullptr);
    ScopedOpenClMemory packed_info(packed_raw);

    {
      auto* saved_map_buffer = ::ml_drift::cl::clEnqueueMapBuffer;
      ::ml_drift::cl::clEnqueueMapBuffer = nullptr;
      absl::Cleanup restore_map_buffer = [saved_map_buffer] {
        ::ml_drift::cl::clEnqueueMapBuffer = saved_map_buffer;
      };
      void* ptr = nullptr;
      EXPECT_EQ(LiteRtLockOpenClMemory(packed_info.get(),
                                       kLiteRtTensorBufferLockModeRead, &ptr),
                kLiteRtStatusErrorRuntimeFailure);
    }
    {
      auto* saved_finish = ::ml_drift::cl::clFinish;
      ::ml_drift::cl::clFinish = nullptr;
      absl::Cleanup restore_finish = [saved_finish] {
        ::ml_drift::cl::clFinish = saved_finish;
      };
      EXPECT_EQ(LiteRtClearOpenClMemory(packed_info.get()), kLiteRtStatusOk);
    }

    // Null `clEnqueueUnmapMemObject` fails cleanly on Unlock.
    {
      void* ptr = nullptr;
      ASSERT_EQ(LiteRtLockOpenClMemory(packed_info.get(),
                                       kLiteRtTensorBufferLockModeRead, &ptr),
                kLiteRtStatusOk);
      ASSERT_NE(ptr, nullptr);
      auto* saved_unmap = ::ml_drift::cl::clEnqueueUnmapMemObject;
      ::ml_drift::cl::clEnqueueUnmapMemObject = nullptr;
      absl::Cleanup restore_unmap = [&] {
        ::ml_drift::cl::clEnqueueUnmapMemObject = saved_unmap;
        CallOpenCl(saved_unmap, env_.queue()->queue(),
                   static_cast<cl_mem>(packed_info->raw_handle), ptr, 0,
                   nullptr, nullptr);
      };
      EXPECT_EQ(LiteRtUnlockOpenClMemory(packed_info.get()),
                kLiteRtStatusErrorRuntimeFailure);
    }

    // OpenCL error from `clEnqueueUnmapMemObject` propagates on Unlock.
    {
      struct UnmapErrorState {
        ::ml_drift::cl::PFN_clEnqueueUnmapMemObject real_unmap = nullptr;
      };
      static UnmapErrorState* g_unmap_state = nullptr;
      auto fail_unmap = [](cl_command_queue queue, cl_mem memobj,
                           void* mapped_ptr, cl_uint num_events,
                           const cl_event* wait_list,
                           cl_event* event) -> cl_int {
        CallOpenCl(g_unmap_state->real_unmap, queue, memobj, mapped_ptr,
                   num_events, wait_list, event);
        return CL_INVALID_VALUE;
      };
      void* ptr = nullptr;
      ASSERT_EQ(LiteRtLockOpenClMemory(packed_info.get(),
                                       kLiteRtTensorBufferLockModeRead, &ptr),
                kLiteRtStatusOk);
      UnmapErrorState unmap_state{::ml_drift::cl::clEnqueueUnmapMemObject};
      g_unmap_state = &unmap_state;
      ::ml_drift::cl::clEnqueueUnmapMemObject = +fail_unmap;
      absl::Cleanup restore_unmap = [&unmap_state] {
        ::ml_drift::cl::clEnqueueUnmapMemObject = unmap_state.real_unmap;
        g_unmap_state = nullptr;
      };
      EXPECT_EQ(LiteRtUnlockOpenClMemory(packed_info.get()),
                kLiteRtStatusErrorRuntimeFailure);
    }

    // OpenCL error from `clFinish` propagates on Clear.
    {
      struct FinishErrorState {
        ::ml_drift::cl::PFN_clFinish real_finish = nullptr;
      };
      static FinishErrorState* g_finish_state = nullptr;
      auto fail_finish = [](cl_command_queue queue) -> cl_int {
        CallOpenCl(g_finish_state->real_finish, queue);
        return CL_OUT_OF_RESOURCES;
      };
      FinishErrorState finish_state{::ml_drift::cl::clFinish};
      g_finish_state = &finish_state;
      ::ml_drift::cl::clFinish = +fail_finish;
      absl::Cleanup restore_finish = [&finish_state] {
        ::ml_drift::cl::clFinish = finish_state.real_finish;
        g_finish_state = nullptr;
      };
      EXPECT_EQ(LiteRtClearOpenClMemory(packed_info.get()),
                kLiteRtStatusErrorRuntimeFailure);
    }
  }
}

TEST_F(BufferHandlerOpenClTest, TestPowerVrContextDetectionAndCache) {
  const cl_device_id kPowerVrDxt =
      reinterpret_cast<cl_device_id>(uintptr_t{0x101});
  const cl_device_id kPowerVrCxtp =
      reinterpret_cast<cl_device_id>(uintptr_t{0x102});
  const cl_device_id kPowerVrBxm =
      reinterpret_cast<cl_device_id>(uintptr_t{0x103});
  const cl_device_id kAdreno = reinterpret_cast<cl_device_id>(uintptr_t{0x104});
  const cl_device_id kSubDevice1 =
      reinterpret_cast<cl_device_id>(uintptr_t{0x105});
  const cl_device_id kSubDevice2 =
      reinterpret_cast<cl_device_id>(uintptr_t{0x106});

  FakeOpenClDeviceState state;
  state.target_context = env_.context().context();
  state.platform_id = env_.device().platform();
  state.devices = {{
      {kPowerVrDxt, "PowerVR DXT-48-1536", "Imagination Technologies"},
      {kPowerVrCxtp, "PowerVR CXTP-48-1536", "Imagination Technologies"},
      {kPowerVrBxm, "PowerVR B-Series BXM-8-256", "Imagination Technologies"},
      {kAdreno, "Adreno 830", "Qualcomm"},
      {kSubDevice1, "SubDevice1", "Imagination Technologies", kPowerVrDxt},
      {kSubDevice2, "SubDevice2", "Imagination Technologies", kPowerVrDxt},
  }};
  state.real_get_context_info = ::ml_drift::cl::clGetContextInfo;
  state.real_get_device_info = ::ml_drift::cl::clGetDeviceInfo;
  g_fake_device_state = &state;
  ::ml_drift::cl::clGetContextInfo = &FakeGetContextInfo;
  ::ml_drift::cl::clGetDeviceInfo = &FakeGetDeviceInfo;
  absl::Cleanup restore_hooks = [&state] {
    ::ml_drift::cl::clGetContextInfo = state.real_get_context_info;
    ::ml_drift::cl::clGetDeviceInfo = state.real_get_device_info;
    g_fake_device_state = nullptr;
  };

  LiteRtRankedTensorType tensor_type{};
  tensor_type.element_type = kLiteRtElementTypeFloat32;
  tensor_type.layout.rank = 1;
  tensor_type.layout.dimensions[0] = 16;
  tensor_type.layout.has_strides = false;
  constexpr size_t kBytes = 16 * sizeof(float);

  auto create_and_get_flags = [&](cl_device_id device) -> cl_mem_flags {
    state.active_device = device;
    HwMemoryInfoPtr raw_info = nullptr;
    EXPECT_EQ(LiteRtCreateOpenClMemory(
                  env_.context().context(), env_.queue()->queue(), &tensor_type,
                  kLiteRtTensorBufferTypeOpenClBufferPacked, kBytes, kBytes,
                  &raw_info),
              kLiteRtStatusOk);
    if (raw_info == nullptr) {
      return 0;
    }
    ScopedOpenClMemory info(raw_info);
    cl_mem_flags flags = 0;
    EXPECT_EQ(CallOpenCl(::ml_drift::cl::clGetMemObjectInfo,
                         static_cast<cl_mem>(info->raw_handle), CL_MEM_FLAGS,
                         sizeof(flags), &flags, nullptr),
              CL_SUCCESS);
    return flags;
  };

  // Verified PowerVR DXT enables host alloc and caches the result per device.
  EXPECT_NE(create_and_get_flags(kPowerVrDxt) & CL_MEM_ALLOC_HOST_PTR, 0u);
  const int queries_after_dxt = state.device_info_queries;
  EXPECT_GT(queries_after_dxt, 0);
  EXPECT_NE(create_and_get_flags(kPowerVrDxt) & CL_MEM_ALLOC_HOST_PTR, 0u);
  EXPECT_EQ(state.device_info_queries, queries_after_dxt);

  // Verified PowerVR CXTP enables host alloc and caches the result per device.
  EXPECT_NE(create_and_get_flags(kPowerVrCxtp) & CL_MEM_ALLOC_HOST_PTR, 0u);
  const int queries_after_cxtp = state.device_info_queries;
  EXPECT_GT(queries_after_cxtp, queries_after_dxt);
  EXPECT_NE(create_and_get_flags(kPowerVrCxtp) & CL_MEM_ALLOC_HOST_PTR, 0u);
  EXPECT_EQ(state.device_info_queries, queries_after_cxtp);

  // Unverified PowerVR generation (B-Series BXM) does NOT enable host alloc
  // and caches negative hits.
  EXPECT_EQ(create_and_get_flags(kPowerVrBxm) & CL_MEM_ALLOC_HOST_PTR, 0u);
  const int queries_after_bxm = state.device_info_queries;
  EXPECT_GT(queries_after_bxm, queries_after_cxtp);
  EXPECT_EQ(create_and_get_flags(kPowerVrBxm) & CL_MEM_ALLOC_HOST_PTR, 0u);
  EXPECT_EQ(state.device_info_queries, queries_after_bxm);

  // Non-PowerVR device (Adreno) does NOT enable host alloc and caches negative
  // hits, evicting the prior single-entry cache slot.
  EXPECT_EQ(create_and_get_flags(kAdreno) & CL_MEM_ALLOC_HOST_PTR, 0u);
  const int queries_after_adreno = state.device_info_queries;
  EXPECT_GT(queries_after_adreno, queries_after_bxm);
  EXPECT_EQ(create_and_get_flags(kAdreno) & CL_MEM_ALLOC_HOST_PTR, 0u);
  EXPECT_EQ(state.device_info_queries, queries_after_adreno);

  // Sub-devices resolve CL_DEVICE_PARENT_DEVICE to the root device; kSubDevice1
  // misses because kAdreno replaced kPowerVrDxt in the single-entry cache,
  // while kSubDevice2 hits the cached kPowerVrDxt root entry.
  EXPECT_NE(create_and_get_flags(kSubDevice1) & CL_MEM_ALLOC_HOST_PTR, 0u);
  const int queries_after_sub1 = state.device_info_queries;
  EXPECT_GT(queries_after_sub1, queries_after_adreno);
  EXPECT_NE(create_and_get_flags(kSubDevice2) & CL_MEM_ALLOC_HOST_PTR, 0u);
  EXPECT_EQ(state.device_info_queries, queries_after_sub1);
}

TEST_F(BufferHandlerOpenClTest,
       TestOpenClBufferPackedHostAllocFallbackOnFailure) {
  ScopedFakePowerVrDxtDevice fake_powervr(env_.context().context(),
                                          env_.device().platform());

  struct CreateHookState {
    ::ml_drift::cl::PFN_clCreateBuffer real_create_buffer = nullptr;
    int host_alloc_attempts = 0;
    int standard_alloc_attempts = 0;
  };
  static CreateHookState* g_state = nullptr;

  auto fake_create_buffer = [](cl_context context, cl_mem_flags flags,
                               size_t size, void* host_ptr,
                               cl_int* errcode_ret) -> cl_mem {
    if (g_state != nullptr && (flags & CL_MEM_ALLOC_HOST_PTR) != 0) {
      ++g_state->host_alloc_attempts;
      if (errcode_ret != nullptr) {
        *errcode_ret = CL_MEM_OBJECT_ALLOCATION_FAILURE;
      }
      return nullptr;
    }
    if (g_state != nullptr) {
      ++g_state->standard_alloc_attempts;
    }
    return CallOpenCl(g_state->real_create_buffer, context, flags, size,
                      host_ptr, errcode_ret);
  };

  CreateHookState state;
  state.real_create_buffer = ::ml_drift::cl::clCreateBuffer;
  g_state = &state;
  ::ml_drift::cl::clCreateBuffer = +fake_create_buffer;
  absl::Cleanup restore_hook = [&state] {
    ::ml_drift::cl::clCreateBuffer = state.real_create_buffer;
    g_state = nullptr;
  };

  LiteRtRankedTensorType tensor_type{};
  tensor_type.element_type = kLiteRtElementTypeFloat32;
  tensor_type.layout.rank = 1;
  tensor_type.layout.dimensions[0] = 16;
  tensor_type.layout.has_strides = false;
  constexpr size_t kBytes = 16 * sizeof(float);

  HwMemoryInfoPtr raw_info = nullptr;
  ASSERT_EQ(LiteRtCreateOpenClMemory(env_.context().context(),
                                     env_.queue()->queue(), &tensor_type,
                                     kLiteRtTensorBufferTypeOpenClBufferPacked,
                                     kBytes, kBytes, &raw_info),
            kLiteRtStatusOk);
  ASSERT_NE(raw_info, nullptr);
  ScopedOpenClMemory info(raw_info);

  EXPECT_EQ(state.host_alloc_attempts, 1);
  EXPECT_EQ(state.standard_alloc_attempts, 1);

  cl_mem_flags mem_flags = 0;
  ASSERT_EQ(CallOpenCl(::ml_drift::cl::clGetMemObjectInfo,
                       static_cast<cl_mem>(info->raw_handle), CL_MEM_FLAGS,
                       sizeof(mem_flags), &mem_flags, nullptr),
            CL_SUCCESS);
  EXPECT_EQ(mem_flags & CL_MEM_ALLOC_HOST_PTR, 0u);

  // Verify the fallback buffer still supports Lock(Write) -> Lock(Read).
  void* host_ptr = nullptr;
  ASSERT_EQ(LiteRtLockOpenClMemory(info.get(), kLiteRtTensorBufferLockModeWrite,
                                   &host_ptr),
            kLiteRtStatusOk);
  ASSERT_NE(host_ptr, nullptr);
  static_cast<float*>(host_ptr)[0] = 42.5f;
  ASSERT_EQ(LiteRtUnlockOpenClMemory(info.get()), kLiteRtStatusOk);

  host_ptr = nullptr;
  ASSERT_EQ(LiteRtLockOpenClMemory(info.get(), kLiteRtTensorBufferLockModeRead,
                                   &host_ptr),
            kLiteRtStatusOk);
  ASSERT_NE(host_ptr, nullptr);
  EXPECT_FLOAT_EQ(static_cast<float*>(host_ptr)[0], 42.5f);
  ASSERT_EQ(LiteRtUnlockOpenClMemory(info.get()), kLiteRtStatusOk);
}

TEST_F(BufferHandlerOpenClTest, TestOpenClBufferPackedMapFlags) {
  ScopedFakePowerVrDxtDevice fake_powervr(env_.context().context(),
                                          env_.device().platform());

  struct MapHookState {
    ::ml_drift::cl::PFN_clEnqueueMapBuffer real_map_buffer = nullptr;
    cl_map_flags last_map_flags = 0;
    int call_count = 0;
  };
  static MapHookState* g_state = nullptr;

  auto fake_map_buffer =
      [](cl_command_queue command_queue, cl_mem buffer, cl_bool blocking_map,
         cl_map_flags map_flags, size_t offset, size_t size,
         cl_uint num_events_in_wait_list, const cl_event* event_wait_list,
         cl_event* event, cl_int* errcode_ret) -> void* {
    if (g_state != nullptr) {
      g_state->last_map_flags = map_flags;
      ++g_state->call_count;
    }
    return CallOpenCl(g_state->real_map_buffer, command_queue, buffer,
                      blocking_map, map_flags, offset, size,
                      num_events_in_wait_list, event_wait_list, event,
                      errcode_ret);
  };

  MapHookState state;
  state.real_map_buffer = ::ml_drift::cl::clEnqueueMapBuffer;
  g_state = &state;
  ::ml_drift::cl::clEnqueueMapBuffer = +fake_map_buffer;
  absl::Cleanup restore_hook = [&state] {
    ::ml_drift::cl::clEnqueueMapBuffer = state.real_map_buffer;
    g_state = nullptr;
  };

  LiteRtRankedTensorType tensor_type{};
  tensor_type.element_type = kLiteRtElementTypeFloat32;
  tensor_type.layout.rank = 1;
  tensor_type.layout.dimensions[0] = 8;
  tensor_type.layout.has_strides = false;
  constexpr size_t kBytes = 8 * sizeof(float);

  HwMemoryInfoPtr raw_info = nullptr;
  ASSERT_EQ(LiteRtCreateOpenClMemory(env_.context().context(),
                                     env_.queue()->queue(), &tensor_type,
                                     kLiteRtTensorBufferTypeOpenClBufferPacked,
                                     kBytes, kBytes, &raw_info),
            kLiteRtStatusOk);
  ASSERT_NE(raw_info, nullptr);
  ScopedOpenClMemory info(raw_info);

  void* mapped_ptr = nullptr;
  ASSERT_EQ(LiteRtLockOpenClMemory(info.get(), kLiteRtTensorBufferLockModeRead,
                                   &mapped_ptr),
            kLiteRtStatusOk);
  EXPECT_EQ(state.last_map_flags, cl_map_flags{CL_MAP_READ});
  ASSERT_EQ(LiteRtUnlockOpenClMemory(info.get()), kLiteRtStatusOk);

  ASSERT_EQ(LiteRtLockOpenClMemory(info.get(), kLiteRtTensorBufferLockModeWrite,
                                   &mapped_ptr),
            kLiteRtStatusOk);
  EXPECT_EQ(state.last_map_flags, cl_map_flags{CL_MAP_WRITE});
  EXPECT_EQ(state.last_map_flags & CL_MAP_WRITE_INVALIDATE_REGION, 0u);
  ASSERT_EQ(LiteRtUnlockOpenClMemory(info.get()), kLiteRtStatusOk);

  ASSERT_EQ(LiteRtLockOpenClMemory(
                info.get(), kLiteRtTensorBufferLockModeReadWrite, &mapped_ptr),
            kLiteRtStatusOk);
  EXPECT_EQ(state.last_map_flags, cl_map_flags{CL_MAP_READ | CL_MAP_WRITE});
  ASSERT_EQ(LiteRtUnlockOpenClMemory(info.get()), kLiteRtStatusOk);
  EXPECT_EQ(state.call_count, 3);
}

TEST_F(BufferHandlerOpenClTest, TestCopyOpenClMemory) {
  LiteRtRankedTensorType tensor_type{};
  tensor_type.element_type = kLiteRtElementTypeFloat32;
  tensor_type.layout.rank = 1;
  tensor_type.layout.dimensions[0] = 4;
  tensor_type.layout.has_strides = false;

  const size_t bytes = 4 * sizeof(float);
  HwMemoryInfoPtr src_info = nullptr;
  HwMemoryInfoPtr dst_info = nullptr;
  absl::Cleanup cleanup = [&] {
    if (dst_info != nullptr) {
      EXPECT_EQ(LiteRtDestroyOpenClMemory(dst_info), kLiteRtStatusOk);
    }
    if (src_info != nullptr) {
      EXPECT_EQ(LiteRtDestroyOpenClMemory(src_info), kLiteRtStatusOk);
    }
  };
  ASSERT_EQ(LiteRtCreateOpenClMemory(
                env_.context().context(), env_.queue()->queue(), &tensor_type,
                kLiteRtTensorBufferTypeOpenClBuffer, bytes, bytes, &src_info),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtCreateOpenClMemory(
                env_.context().context(), env_.queue()->queue(), &tensor_type,
                kLiteRtTensorBufferTypeOpenClBuffer, bytes, bytes, &dst_info),
            kLiteRtStatusOk);

  void* host_memory = nullptr;
  ASSERT_EQ(LiteRtLockOpenClMemory(src_info, kLiteRtTensorBufferLockModeWrite,
                                   &host_memory),
            kLiteRtStatusOk);
  float* src_floats = static_cast<float*>(host_memory);
  for (int i = 0; i < 4; ++i) {
    src_floats[i] = static_cast<float>(i) + 1.5f;
  }
  ASSERT_EQ(LiteRtUnlockOpenClMemory(src_info), kLiteRtStatusOk);

  ASSERT_EQ(LiteRtCopyOpenClMemory(dst_info, src_info), kLiteRtStatusOk);

  host_memory = nullptr;
  ASSERT_EQ(LiteRtLockOpenClMemory(dst_info, kLiteRtTensorBufferLockModeRead,
                                   &host_memory),
            kLiteRtStatusOk);
  const float* dst_floats = static_cast<const float*>(host_memory);
  for (int i = 0; i < 4; ++i) {
    EXPECT_NEAR(dst_floats[i], static_cast<float>(i) + 1.5f, 0.0001f);
  }
  ASSERT_EQ(LiteRtUnlockOpenClMemory(dst_info), kLiteRtStatusOk);
}

TEST_F(BufferHandlerOpenClTest, TestCopyOpenClBufferPackedAndTypeMismatch) {
  LiteRtRankedTensorType tensor_type{};
  tensor_type.element_type = kLiteRtElementTypeFloat32;
  tensor_type.layout.rank = 1;
  tensor_type.layout.dimensions[0] = 4;
  tensor_type.layout.has_strides = false;

  const size_t bytes = 4 * sizeof(float);
  HwMemoryInfoPtr src_packed = nullptr;
  HwMemoryInfoPtr dst_packed = nullptr;
  HwMemoryInfoPtr regular_buf = nullptr;
  absl::Cleanup cleanup = [&] {
    if (regular_buf != nullptr) {
      EXPECT_EQ(LiteRtDestroyOpenClMemory(regular_buf), kLiteRtStatusOk);
    }
    if (dst_packed != nullptr) {
      EXPECT_EQ(LiteRtDestroyOpenClMemory(dst_packed), kLiteRtStatusOk);
    }
    if (src_packed != nullptr) {
      EXPECT_EQ(LiteRtDestroyOpenClMemory(src_packed), kLiteRtStatusOk);
    }
  };
  ASSERT_EQ(
      LiteRtCreateOpenClMemory(env_.context().context(), env_.queue()->queue(),
                               &tensor_type,
                               kLiteRtTensorBufferTypeOpenClBufferPacked, bytes,
                               bytes, &src_packed),
      kLiteRtStatusOk);
  ASSERT_EQ(
      LiteRtCreateOpenClMemory(env_.context().context(), env_.queue()->queue(),
                               &tensor_type,
                               kLiteRtTensorBufferTypeOpenClBufferPacked, bytes,
                               bytes, &dst_packed),
      kLiteRtStatusOk);
  ASSERT_EQ(LiteRtCreateOpenClMemory(
                env_.context().context(), env_.queue()->queue(), &tensor_type,
                kLiteRtTensorBufferTypeOpenClBuffer, bytes, bytes,
                &regular_buf),
            kLiteRtStatusOk);

  void* host_memory = nullptr;
  ASSERT_EQ(LiteRtLockOpenClMemory(src_packed, kLiteRtTensorBufferLockModeWrite,
                                   &host_memory),
            kLiteRtStatusOk);
  float* src_floats = static_cast<float*>(host_memory);
  for (int i = 0; i < 4; ++i) {
    src_floats[i] = static_cast<float>(10 * (i + 1));
  }
  ASSERT_EQ(LiteRtUnlockOpenClMemory(src_packed), kLiteRtStatusOk);

  ASSERT_EQ(LiteRtCopyOpenClMemory(dst_packed, src_packed), kLiteRtStatusOk);
  EXPECT_EQ(LiteRtCopyOpenClMemory(regular_buf, src_packed),
            kLiteRtStatusErrorUnsupported);

  host_memory = nullptr;
  ASSERT_EQ(LiteRtLockOpenClMemory(dst_packed, kLiteRtTensorBufferLockModeRead,
                                   &host_memory),
            kLiteRtStatusOk);
  const float* dst_floats = static_cast<const float*>(host_memory);
  for (int i = 0; i < 4; ++i) {
    EXPECT_NEAR(dst_floats[i], static_cast<float>(10 * (i + 1)), 0.0001f);
  }
  ASSERT_EQ(LiteRtUnlockOpenClMemory(dst_packed), kLiteRtStatusOk);
}

TEST_F(BufferHandlerOpenClTest, TestCopyOpenClTexture) {
  LiteRtRankedTensorType tensor_type{};
  tensor_type.element_type = kLiteRtElementTypeFloat32;
  tensor_type.layout.rank = 4;
  tensor_type.layout.dimensions[0] = 1;
  tensor_type.layout.dimensions[1] = 2;
  tensor_type.layout.dimensions[2] = 2;
  tensor_type.layout.dimensions[3] = 4;
  tensor_type.layout.has_strides = false;

  const size_t bytes = 16 * sizeof(float);
  HwMemoryInfoPtr src_tex = nullptr;
  HwMemoryInfoPtr dst_tex = nullptr;
  absl::Cleanup cleanup = [&] {
    if (dst_tex != nullptr) {
      EXPECT_EQ(LiteRtDestroyOpenClMemory(dst_tex), kLiteRtStatusOk);
    }
    if (src_tex != nullptr) {
      EXPECT_EQ(LiteRtDestroyOpenClMemory(src_tex), kLiteRtStatusOk);
    }
  };
  if (LiteRtCreateOpenClMemory(
          env_.context().context(), env_.queue()->queue(), &tensor_type,
          kLiteRtTensorBufferTypeOpenClTexture, bytes, bytes, &src_tex) !=
      kLiteRtStatusOk) {
    GTEST_SKIP() << "OpenCL float32 2D textures not supported on this device.";
  }
  ASSERT_EQ(LiteRtCreateOpenClMemory(
                env_.context().context(), env_.queue()->queue(), &tensor_type,
                kLiteRtTensorBufferTypeOpenClTexture, bytes, bytes, &dst_tex),
            kLiteRtStatusOk);

  void* host_memory = nullptr;
  ASSERT_EQ(LiteRtLockOpenClMemory(src_tex, kLiteRtTensorBufferLockModeWrite,
                                   &host_memory),
            kLiteRtStatusOk);
  float* src_floats = static_cast<float*>(host_memory);
  for (int i = 0; i < 16; ++i) {
    src_floats[i] = static_cast<float>(i) * 0.5f + 1.0f;
  }
  ASSERT_EQ(LiteRtUnlockOpenClMemory(src_tex), kLiteRtStatusOk);

  ASSERT_EQ(LiteRtCopyOpenClMemory(dst_tex, src_tex), kLiteRtStatusOk);

  host_memory = nullptr;
  ASSERT_EQ(LiteRtLockOpenClMemory(dst_tex, kLiteRtTensorBufferLockModeRead,
                                   &host_memory),
            kLiteRtStatusOk);
  const float* dst_floats = static_cast<const float*>(host_memory);
  for (int i = 0; i < 16; ++i) {
    EXPECT_NEAR(dst_floats[i], static_cast<float>(i) * 0.5f + 1.0f, 0.0001f);
  }
  ASSERT_EQ(LiteRtUnlockOpenClMemory(dst_tex), kLiteRtStatusOk);
}

TEST_F(BufferHandlerOpenClTest,
       TestCopyOpenClValidationCrossContextQueuesAndImportedPacked) {
  LiteRtRankedTensorType tensor_type{};
  tensor_type.element_type = kLiteRtElementTypeFloat32;
  tensor_type.layout.rank = 1;
  tensor_type.layout.dimensions[0] = 4;
  tensor_type.layout.has_strides = false;
  const size_t bytes = 4 * sizeof(float);

  // 1. Strided tensors must return Unsupported.
  LiteRtRankedTensorType strided_type = tensor_type;
  strided_type.layout.has_strides = true;
  strided_type.layout.strides[0] = 1;
  HwMemoryInfoPtr strided_src = nullptr;
  HwMemoryInfoPtr strided_dst = nullptr;
  HwMemoryInfoPtr int32_buf = nullptr;
  HwMemoryInfoPtr normal_src = nullptr;
  HwMemoryInfoPtr null_queue_dst = nullptr;
  HwMemoryInfoPtr distinct_queue_dst = nullptr;
  HwMemoryInfoPtr other_ctx_buf = nullptr;
  HwMemoryInfoPtr imported_packed_src = nullptr;
  HwMemoryInfoPtr imported_packed_dst = nullptr;
  HwMemoryInfoPtr mismatched_packed_dst = nullptr;
  absl::Cleanup cleanup = [&] {
    for (HwMemoryInfoPtr ptr :
         {mismatched_packed_dst, imported_packed_dst, imported_packed_src,
          other_ctx_buf, distinct_queue_dst, null_queue_dst, normal_src,
          int32_buf, strided_dst, strided_src}) {
      if (ptr != nullptr) {
        EXPECT_EQ(LiteRtDestroyOpenClMemory(ptr), kLiteRtStatusOk);
      }
    }
  };

  ASSERT_EQ(LiteRtCreateOpenClMemory(env_.context().context(),
                                     env_.queue()->queue(), &strided_type,
                                     kLiteRtTensorBufferTypeOpenClBuffer, bytes,
                                     bytes, &strided_src),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtCreateOpenClMemory(env_.context().context(),
                                     env_.queue()->queue(), &strided_type,
                                     kLiteRtTensorBufferTypeOpenClBuffer, bytes,
                                     bytes, &strided_dst),
            kLiteRtStatusOk);
  EXPECT_EQ(LiteRtCopyOpenClMemory(strided_dst, strided_src),
            kLiteRtStatusErrorUnsupported);

  // 2. Logical dtype mismatch with equal padded byte size returns InvalidArg.
  LiteRtRankedTensorType int32_type = tensor_type;
  int32_type.element_type = kLiteRtElementTypeInt32;
  ASSERT_EQ(LiteRtCreateOpenClMemory(
                env_.context().context(), env_.queue()->queue(), &tensor_type,
                kLiteRtTensorBufferTypeOpenClBuffer, bytes, bytes, &normal_src),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtCreateOpenClMemory(
                env_.context().context(), env_.queue()->queue(), &int32_type,
                kLiteRtTensorBufferTypeOpenClBuffer, bytes, bytes, &int32_buf),
            kLiteRtStatusOk);
  EXPECT_EQ(LiteRtCopyOpenClMemory(int32_buf, normal_src),
            kLiteRtStatusErrorInvalidArgument);

  // Write test values to normal_src for queue-fallback and distinct-queue
  // tests.
  void* host_memory = nullptr;
  ASSERT_EQ(LiteRtLockOpenClMemory(normal_src, kLiteRtTensorBufferLockModeWrite,
                                   &host_memory),
            kLiteRtStatusOk);
  for (int i = 0; i < 4; ++i) {
    static_cast<float*>(host_memory)[i] = static_cast<float>(i + 1) * 3.0f;
  }
  ASSERT_EQ(LiteRtUnlockOpenClMemory(normal_src), kLiteRtStatusOk);

  // 3. Null destination queue falls back to source queue.
  ASSERT_EQ(LiteRtCreateOpenClMemory(env_.context().context(),
                                     /*queue_id=*/nullptr, &tensor_type,
                                     kLiteRtTensorBufferTypeOpenClBuffer, bytes,
                                     bytes, &null_queue_dst),
            kLiteRtStatusOk);
  EXPECT_EQ(LiteRtCopyOpenClMemory(null_queue_dst, normal_src),
            kLiteRtStatusOk);

  // 4. Distinct command queue drains source queue and copies cleanly.
  ml_drift::cl::CLCommandQueue second_queue;
  ASSERT_OK(ml_drift::cl::CreateCLCommandQueue(env_.device(), env_.context(),
                                               &second_queue));
  ASSERT_EQ(LiteRtCreateOpenClMemory(env_.context().context(),
                                     second_queue.queue(), &tensor_type,
                                     kLiteRtTensorBufferTypeOpenClBuffer, bytes,
                                     bytes, &distinct_queue_dst),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtCopyOpenClMemory(distinct_queue_dst, normal_src),
            kLiteRtStatusOk);
  host_memory = nullptr;
  ASSERT_EQ(
      LiteRtLockOpenClMemory(distinct_queue_dst,
                             kLiteRtTensorBufferLockModeRead, &host_memory),
      kLiteRtStatusOk);
  for (int i = 0; i < 4; ++i) {
    EXPECT_NEAR(static_cast<const float*>(host_memory)[i],
                static_cast<float>(i + 1) * 3.0f, 0.0001f);
  }
  ASSERT_EQ(LiteRtUnlockOpenClMemory(distinct_queue_dst), kLiteRtStatusOk);

  // 5. Cross-context copy returns Unsupported.
  ml_drift::cl::Environment other_env;
  ASSERT_OK(ml_drift::cl::CreateEnvironment(&other_env));
  ASSERT_EQ(LiteRtCreateOpenClMemory(other_env.context().context(),
                                     other_env.queue()->queue(), &tensor_type,
                                     kLiteRtTensorBufferTypeOpenClBuffer, bytes,
                                     bytes, &other_ctx_buf),
            kLiteRtStatusOk);
  EXPECT_EQ(LiteRtCopyOpenClMemory(other_ctx_buf, normal_src),
            kLiteRtStatusErrorUnsupported);

  // 6. Imported packed buffers sized to exact `packed_bytes` (smaller than
  // 4-channel-padded descriptor) copy `packed_bytes`, and mismatched
  // `packed_bytes` is rejected.
  ml_drift::cl::Buffer raw_src_buf;
  ml_drift::cl::Buffer raw_dst_buf;
  ASSERT_OK(ml_drift::cl::CreateReadWriteBuffer(bytes, &env_.context(),
                                                &raw_src_buf));
  ASSERT_OK(ml_drift::cl::CreateReadWriteBuffer(bytes, &env_.context(),
                                                &raw_dst_buf));
  ASSERT_EQ(LiteRtImportOpenClMemory(
                env_.context().context(), env_.queue()->queue(), &tensor_type,
                kLiteRtTensorBufferTypeOpenClBufferPacked,
                raw_src_buf.GetMemoryPtr(), bytes, bytes, &imported_packed_src),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtImportOpenClMemory(
                env_.context().context(), env_.queue()->queue(), &tensor_type,
                kLiteRtTensorBufferTypeOpenClBufferPacked,
                raw_dst_buf.GetMemoryPtr(), bytes, bytes, &imported_packed_dst),
            kLiteRtStatusOk);
  ASSERT_EQ(
      LiteRtImportOpenClMemory(
          env_.context().context(), env_.queue()->queue(), &tensor_type,
          kLiteRtTensorBufferTypeOpenClBufferPacked, raw_dst_buf.GetMemoryPtr(),
          bytes, bytes - sizeof(float), &mismatched_packed_dst),
      kLiteRtStatusOk);

  const std::array<float, 4> packed_vals = {2.0f, 4.0f, 6.0f, 8.0f};
  ASSERT_OK(env_.queue()->EnqueueWriteBuffer(raw_src_buf.GetMemoryPtr(), bytes,
                                             packed_vals.data()));
  ASSERT_EQ(LiteRtCopyOpenClMemory(imported_packed_dst, imported_packed_src),
            kLiteRtStatusOk);
  std::array<float, 4> packed_out = {};
  ASSERT_OK(env_.queue()->EnqueueReadBuffer(raw_dst_buf.GetMemoryPtr(), bytes,
                                            packed_out.data()));
  EXPECT_EQ(packed_out, packed_vals);

  EXPECT_EQ(LiteRtCopyOpenClMemory(mismatched_packed_dst, imported_packed_src),
            kLiteRtStatusErrorInvalidArgument);
}

}  // namespace
}  // namespace litert
