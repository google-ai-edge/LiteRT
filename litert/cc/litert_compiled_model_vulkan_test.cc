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

#include <array>
#include <cstdint>
#include <cstring>
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/debugging/leak_check.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_environment_options.h"
#include "litert/cc/litert_common.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_element_type.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_environment_options.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_layout.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_options.h"
#include "litert/cc/litert_ranked_tensor_type.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "litert/cc/litert_tensor_buffer_types.h"
#include "litert/cc/options/litert_gpu_options.h"
#include "litert/test/common.h"
#include "litert/test/matchers.h"
#include "litert/test/testdata/simple_model_test_vectors.h"
#include "vulkan/vulkan_core.h"  // from @arm_vulkan_ml_dep_vulkan_headers

using testing::FloatNear;
using testing::Pointwise;

namespace litert {
namespace {

struct TestParams {
  using TupleT =
      std::tuple<bool, GpuOptions::Precision, GpuOptions::BufferStorageType>;

  bool external_tensor_mode;
  GpuOptions::Precision precision;
  GpuOptions::BufferStorageType buffer_storage_type;

  explicit TestParams(TupleT tuple)
      : external_tensor_mode(std::get<0>(tuple)),
        precision(std::get<1>(tuple)),
        buffer_storage_type(std::get<2>(tuple)) {}
};

absl::string_view ToString(GpuOptions::Precision precision) {
  switch (precision) {
    case GpuOptions::Precision::kDefault:
      return "Default";
    case GpuOptions::Precision::kFp16:
      return "Fp16";
    case GpuOptions::Precision::kFp32:
      return "Fp32";
    case GpuOptions::Precision::kFp16WithFp32Accum:
      return "Fp16WithFp32Accum";
  }
}

absl::string_view ToString(GpuOptions::BufferStorageType buffer_storage_type) {
  switch (buffer_storage_type) {
    case GpuOptions::BufferStorageType::kDefault:
      return "Default";
    case GpuOptions::BufferStorageType::kBuffer:
      return "Buffer";
    case GpuOptions::BufferStorageType::kTexture2D:
      return "Texture2D";
  }
}

Expected<Options> CreateGpuOptions(const TestParams& params) {
  LITERT_ASSIGN_OR_RETURN(litert::Options options, Options::Create());
  options.SetHardwareAccelerators(HwAccelerators::kGpu);
  LITERT_ASSIGN_OR_RETURN(auto& gpu_options, options.GetGpuOptions());
  LITERT_RETURN_IF_ERROR(
      gpu_options.EnableExternalTensorsMode(params.external_tensor_mode));
  LITERT_RETURN_IF_ERROR(gpu_options.SetPrecision(params.precision));
  LITERT_RETURN_IF_ERROR(
      gpu_options.SetBufferStorageType(params.buffer_storage_type));
  return std::move(options);
}

class ParameterizedTest : public ::testing::TestWithParam<TestParams> {};

TEST_P(ParameterizedTest, Basic) {
  // To workaround the memory leak in Nvidia's driver
  absl::LeakCheckDisabler disable_leak_check;

  auto env = litert::Environment::Create({});
  ASSERT_TRUE(env);

  LITERT_ASSERT_OK_AND_ASSIGN(auto options, CreateGpuOptions(GetParam()));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto compiled_model,
      CompiledModel::Create(*env, testing::GetTestFilePath(kModelFileName),
                            options));

  EXPECT_EQ(compiled_model.GetNumSignatures(), 1);

  LITERT_ASSERT_OK_AND_ASSIGN(auto input_buffers,
                              compiled_model.CreateInputBuffers());

  LITERT_ASSERT_OK_AND_ASSIGN(auto output_buffers,
                              compiled_model.CreateOutputBuffers());

  // Fill model inputs.
  LITERT_ASSERT_OK_AND_ASSIGN(auto input_names,
                              compiled_model.GetSignatureInputNames());
  EXPECT_EQ(input_names.size(), 2);
  EXPECT_EQ(input_names.at(0), "arg0");
  EXPECT_EQ(input_names.at(1), "arg1");
  EXPECT_TRUE(input_buffers[0].IsVulkanMemory());
  ASSERT_TRUE(input_buffers[0].Write<float>(
      absl::MakeConstSpan(kTestInput0Tensor, kTestInput0Size)));
  EXPECT_TRUE(input_buffers[1].IsVulkanMemory());
  ASSERT_TRUE(input_buffers[1].Write<float>(
      absl::MakeConstSpan(kTestInput1Tensor, kTestInput1Size)));

  // Execute model.
  compiled_model.Run(input_buffers, output_buffers);

  // Check model output.
  LITERT_ASSERT_OK_AND_ASSIGN(auto output_names,
                              compiled_model.GetSignatureOutputNames());
  EXPECT_EQ(output_names.size(), 1);
  EXPECT_EQ(output_names.at(0), "tfl.add");
  EXPECT_TRUE(output_buffers[0].IsVulkanMemory());
  {
    auto lock_and_addr = litert::TensorBufferScopedLock::Create<const float>(
        output_buffers[0], TensorBuffer::LockMode::kRead);
    ASSERT_TRUE(lock_and_addr);
    auto output = absl::MakeSpan(lock_and_addr->second, kTestOutputSize);
    for (auto i = 0; i < kTestOutputSize; ++i) {
      ABSL_LOG(INFO) << "Result: " << output[i] << "\t" << kTestOutputTensor[i];
    }
    EXPECT_THAT(output, Pointwise(FloatNear(1e-5), kTestOutputTensor));
  }
}

INSTANTIATE_TEST_SUITE_P(
    CompiledModelWebGpuTest, ParameterizedTest,
    ::testing::ConvertGenerator<TestParams::TupleT>(::testing::Combine(
        ::testing::Bool(),
        ::testing::ValuesIn<GpuOptions::Precision>({
            GpuOptions::Precision::kDefault, GpuOptions::Precision::kFp16,
            GpuOptions::Precision::kFp32}),
        ::testing::ValuesIn<GpuOptions::BufferStorageType>({
            GpuOptions::BufferStorageType::kDefault,
            GpuOptions::BufferStorageType::kBuffer,
            GpuOptions::BufferStorageType::kTexture2D}))),
    [](const ::testing::TestParamInfo<TestParams>& info) {
      return absl::StrCat(info.param.external_tensor_mode ? "external_" : "",
                          ToString(info.param.precision), "_",
                          ToString(info.param.buffer_storage_type));
    });

TEST(CompiledModelVulkanTest, GpuEnvironment) {
  // To workaround the memory leak in Nvidia's driver
  absl::LeakCheckDisabler disable_leak_check;

  auto env_1 = litert::Environment::Create({});
  ASSERT_TRUE(env_1);

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto options_1,
      CreateGpuOptions(TestParams({false, GpuOptions::Precision::kDefault,
                                   GpuOptions::BufferStorageType::kDefault})));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto compiled_model_1,
      CompiledModel::Create(*env_1, testing::GetTestFilePath(kModelFileName),
                            options_1));
  LITERT_ASSERT_OK_AND_ASSIGN(auto env_options_1, env_1->GetOptions());

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto vulkan_env_1,
      env_options_1.GetOption(kLiteRtEnvOptionTagVulkanEnvironment));
  ABSL_LOG(INFO) << "Vulkan env: "
                 << reinterpret_cast<void*>(std::get<int64_t>(vulkan_env_1));

  // Check if the 2nd LiteRT environment can get the same WebGPU device and
  // command queue.
  auto env_2 = litert::Environment::Create({});
  ASSERT_TRUE(env_2);

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto options_2,
      CreateGpuOptions(TestParams({true, GpuOptions::Precision::kFp32,
                                   GpuOptions::BufferStorageType::kBuffer})));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto compiled_model_2,
      CompiledModel::Create(*env_2, testing::GetTestFilePath(kModelFileName),
                            options_2));
  LITERT_ASSERT_OK_AND_ASSIGN(auto env_options_2, env_2->GetOptions());

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto vulkan_env_2,
      env_options_2.GetOption(kLiteRtEnvOptionTagVulkanEnvironment));
  EXPECT_EQ(std::get<int64_t>(vulkan_env_1), std::get<int64_t>(vulkan_env_2));
}

struct ExternalVulkanContext {
  VkInstance instance = VK_NULL_HANDLE;
  VkPhysicalDevice physical_device = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  VkQueue queue = VK_NULL_HANDLE;
  uint32_t queue_family_index = 0;

  ~ExternalVulkanContext() {
    if (device != VK_NULL_HANDLE) {
      vkDestroyDevice(device, nullptr);
    }
    if (instance != VK_NULL_HANDLE) {
      vkDestroyInstance(instance, nullptr);
    }
  }

  bool Init() {
    VkApplicationInfo app_info{};
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName = "litert_compiled_model_vulkan_test";
    app_info.apiVersion = VK_API_VERSION_1_1;

    VkInstanceCreateInfo instance_info{};
    instance_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instance_info.pApplicationInfo = &app_info;
    if (vkCreateInstance(&instance_info, nullptr, &instance) != VK_SUCCESS) {
      return false;
    }

    uint32_t device_count = 0;
    if (vkEnumeratePhysicalDevices(instance, &device_count, nullptr) !=
            VK_SUCCESS ||
        device_count == 0) {
      return false;
    }
    std::vector<VkPhysicalDevice> physical_devices(device_count);
    if (vkEnumeratePhysicalDevices(instance, &device_count,
                                   physical_devices.data()) != VK_SUCCESS) {
      return false;
    }
    physical_device = physical_devices[0];

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical_device, &qf_count,
                                             nullptr);
    std::vector<VkQueueFamilyProperties> qf_props(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(physical_device, &qf_count,
                                             qf_props.data());
    bool found_compute = false;
    for (uint32_t i = 0; i < qf_count; ++i) {
      if (qf_props[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
        queue_family_index = i;
        found_compute = true;
        break;
      }
    }
    if (!found_compute) {
      return false;
    }

    // Enable optional extensions supported by the physical device that ML Drift
    // may use when wrapping an external VkDevice.
    uint32_t ext_count = 0;
    vkEnumerateDeviceExtensionProperties(physical_device, nullptr, &ext_count,
                                         nullptr);
    std::vector<VkExtensionProperties> available_exts(ext_count);
    vkEnumerateDeviceExtensionProperties(physical_device, nullptr, &ext_count,
                                         available_exts.data());
    constexpr std::array<const char*, 3> kOptionalExts = {
        "VK_KHR_storage_buffer_storage_class",
        "VK_KHR_16bit_storage",
        "VK_KHR_shader_float16_int8",
    };
    std::vector<const char*> enabled_exts;
    for (const char* ext : kOptionalExts) {
      for (const auto& prop : available_exts) {
        if (std::strcmp(prop.extensionName, ext) == 0) {
          enabled_exts.push_back(ext);
          break;
        }
      }
    }

    float queue_priority = 1.0f;
    VkDeviceQueueCreateInfo queue_info{};
    queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_info.queueFamilyIndex = queue_family_index;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &queue_priority;

    VkDeviceCreateInfo device_info{};
    device_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    device_info.queueCreateInfoCount = 1;
    device_info.pQueueCreateInfos = &queue_info;
    device_info.enabledExtensionCount =
        static_cast<uint32_t>(enabled_exts.size());
    device_info.ppEnabledExtensionNames = enabled_exts.data();
    if (vkCreateDevice(physical_device, &device_info, nullptr, &device) !=
        VK_SUCCESS) {
      return false;
    }

    vkGetDeviceQueue(device, queue_family_index, 0, &queue);
    return queue != VK_NULL_HANDLE;
  }
};

TEST(CompiledModelVulkanTest, ExternalVulkanEnvironment) {
  // To workaround the memory leak in Nvidia's driver
  absl::LeakCheckDisabler disable_leak_check;

  ExternalVulkanContext vk_ctx;
  ASSERT_TRUE(vk_ctx.Init());

  const std::array<EnvironmentOptions::Option, 4> external_options = {
      EnvironmentOptions::Option{EnvironmentOptions::Tag::kVulkanInstance,
                                 reinterpret_cast<int64_t>(vk_ctx.instance)},
      EnvironmentOptions::Option{
          EnvironmentOptions::Tag::kVulkanPhysicalDevice,
          reinterpret_cast<int64_t>(vk_ctx.physical_device)},
      EnvironmentOptions::Option{EnvironmentOptions::Tag::kVulkanDevice,
                                 reinterpret_cast<int64_t>(vk_ctx.device)},
      EnvironmentOptions::Option{EnvironmentOptions::Tag::kVulkanQueue,
                                 reinterpret_cast<int64_t>(vk_ctx.queue)},
  };
  LITERT_ASSERT_OK_AND_ASSIGN(
      Environment external_env,
      litert::Environment::Create(EnvironmentOptions(external_options)));

  LITERT_ASSERT_OK_AND_ASSIGN(
      Options model_options,
      CreateGpuOptions(TestParams({true, GpuOptions::Precision::kFp32,
                                   GpuOptions::BufferStorageType::kBuffer})));
  LITERT_ASSERT_OK_AND_ASSIGN(
      CompiledModel compiled_model,
      CompiledModel::Create(external_env,
                            testing::GetTestFilePath(kModelFileName),
                            model_options));

  // Verify TensorBuffer::CreateManaged works on external_env after
  // CompiledModel::Create initializes the Vulkan environment.
  LITERT_ASSERT_OK_AND_ASSIGN(
      TensorBuffer managed_buffer,
      TensorBuffer::CreateManaged(
          external_env, TensorBufferType::kVulkanBufferPacked,
          RankedTensorType(ElementType::Float32,
                           Layout(Dimensions({kTestInput0Size}))),
          kTestInput0Size * sizeof(float)));
  LITERT_ASSERT_OK_AND_ASSIGN(void* vk_buffer,
                              managed_buffer.GetVulkanMemory());
  EXPECT_NE(vk_buffer, nullptr);

  LITERT_ASSERT_OK_AND_ASSIGN(std::vector<TensorBuffer> input_buffers,
                              compiled_model.CreateInputBuffers());
  LITERT_ASSERT_OK_AND_ASSIGN(std::vector<TensorBuffer> output_buffers,
                              compiled_model.CreateOutputBuffers());

  ASSERT_TRUE(input_buffers[0].Write<float>(
      absl::MakeConstSpan(kTestInput0Tensor, kTestInput0Size)));
  ASSERT_TRUE(input_buffers[1].Write<float>(
      absl::MakeConstSpan(kTestInput1Tensor, kTestInput1Size)));

  ASSERT_TRUE(compiled_model.Run(input_buffers, output_buffers));

  Expected<std::pair<TensorBufferScopedLock, const float*>> lock_and_address =
      litert::TensorBufferScopedLock::Create<const float>(
          output_buffers[0], TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(lock_and_address);
  EXPECT_THAT(absl::MakeSpan(lock_and_address->second, kTestOutputSize),
              Pointwise(FloatNear(1e-5), kTestOutputTensor));

  // Also verify creating an external Vulkan environment with an explicit
  // VulkanQueueFamilyIndex option.
  const std::array<EnvironmentOptions::Option, 5> explicit_qfi_options = {
      EnvironmentOptions::Option{EnvironmentOptions::Tag::kVulkanInstance,
                                 reinterpret_cast<int64_t>(vk_ctx.instance)},
      EnvironmentOptions::Option{
          EnvironmentOptions::Tag::kVulkanPhysicalDevice,
          reinterpret_cast<int64_t>(vk_ctx.physical_device)},
      EnvironmentOptions::Option{EnvironmentOptions::Tag::kVulkanDevice,
                                 reinterpret_cast<int64_t>(vk_ctx.device)},
      EnvironmentOptions::Option{EnvironmentOptions::Tag::kVulkanQueue,
                                 reinterpret_cast<int64_t>(vk_ctx.queue)},
      EnvironmentOptions::Option{
          EnvironmentOptions::Tag::kVulkanQueueFamilyIndex,
          static_cast<int64_t>(vk_ctx.queue_family_index)},
  };
  LITERT_ASSERT_OK_AND_ASSIGN(
      Environment explicit_queue_family_index_env,
      litert::Environment::Create(EnvironmentOptions(explicit_qfi_options)));
  LITERT_ASSERT_OK_AND_ASSIGN(
      CompiledModel explicit_queue_family_index_model,
      CompiledModel::Create(explicit_queue_family_index_env,
                            testing::GetTestFilePath(kModelFileName),
                            model_options));
  LITERT_ASSERT_OK_AND_ASSIGN(
      std::vector<TensorBuffer> queue_family_index_inputs,
      explicit_queue_family_index_model.CreateInputBuffers());
  LITERT_ASSERT_OK_AND_ASSIGN(
      std::vector<TensorBuffer> queue_family_index_outputs,
      explicit_queue_family_index_model.CreateOutputBuffers());
  ASSERT_TRUE(queue_family_index_inputs[0].Write<float>(
      absl::MakeConstSpan(kTestInput0Tensor, kTestInput0Size)));
  ASSERT_TRUE(queue_family_index_inputs[1].Write<float>(
      absl::MakeConstSpan(kTestInput1Tensor, kTestInput1Size)));
  ASSERT_TRUE(explicit_queue_family_index_model.Run(
      queue_family_index_inputs, queue_family_index_outputs));
  auto queue_family_index_lock =
      litert::TensorBufferScopedLock::Create<const float>(
          queue_family_index_outputs[0], TensorBuffer::LockMode::kRead);
  ASSERT_TRUE(queue_family_index_lock);
  EXPECT_THAT(absl::MakeSpan(queue_family_index_lock->second, kTestOutputSize),
              Pointwise(FloatNear(1e-5), kTestOutputTensor));
}

}  // namespace
}  // namespace litert
