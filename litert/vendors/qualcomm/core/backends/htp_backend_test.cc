// Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "litert/vendors/qualcomm/core/backends/htp_backend.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include "HTP/QnnHtpDevice.h"  // from @qairt
// QAIRT >= 2.47 moves some HTP device definitions from QnnHtpDevice.h to
// QnnHtpDeviceConfigShared.h.
#if __has_include("HTP/QnnHtpDeviceConfigShared.h")
#include "HTP/QnnHtpDeviceConfigShared.h"  // from @qairt
#endif
#include "HTP/QnnHtpGraph.h"  // from @qairt
#include "HTP/QnnHtpPerfInfrastructure.h"  // from @qairt
#include "HTP/QnnHtpProperty.h"  // from @qairt
#include "QnnBackend.h"  // from @qairt
#include "QnnCommon.h"  // from @qairt
#include "QnnDevice.h"  // from @qairt
#include "QnnGraph.h"  // from @qairt
#include "QnnInterface.h"  // from @qairt
#include "QnnProperty.h"  // from @qairt
#include "QnnTypes.h"  // from @qairt
#include <gtest/gtest.h>
#include "absl/base/no_destructor.h"  // from @com_google_absl
#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "litert/vendors/qualcomm/core/backends/backend_utils.h"
#include "litert/vendors/qualcomm/core/common.h"
#include "litert/vendors/qualcomm/core/schema/soc_table.h"
#include "litert/vendors/qualcomm/core/utils/miscs.h"

namespace qnn {
namespace {

constexpr auto kFp16SocInfo = FindSocInfo("SM8750");
static_assert(kFp16SocInfo.has_value());

// HTP PERF CONTROL /////////////////////////////////////////////////////////
QnnDevice_GetInfrastructureFn_t real_device_get_infrastructure = nullptr;
QnnDevice_GetPlatformInfoFn_t real_device_get_platform_info = nullptr;
QnnDevice_FreeFn_t real_device_free = nullptr;
bool backend_create_called = false;
const QnnBackend_Config_t** captured_backend_configs = nullptr;
bool device_create_called = false;
absl::NoDestructor<std::vector<QnnDevice_Config_t>> captured_device_configs;
absl::NoDestructor<
    std::vector<std::vector<QnnHtpPerfInfrastructure_PowerConfig_t>>>
    captured_configs;
std::optional<uint32_t> captured_power_config_device_id;
std::optional<uint32_t> captured_signed_pd_device_id;
bool htp_unsigned_pd_supported = false;

struct CapturedDeviceCreateConfig {
  bool called = false;
  std::optional<uint32_t> platform_device_id;
};

CapturedDeviceCreateConfig captured_device_create_config;
bool platform_info_available = true;

// Test Platform Info structs
QnnHtpDevice_DeviceInfoExtension_t test_htp_device_info_extension = {
    QNN_HTP_DEVICE_TYPE_ON_CHIP,
    {{0 /*vtcmSize*/, 87 /*socModel*/, false /*signedPdSupport*/,
      false /*dlbcSupport*/, QNN_HTP_DEVICE_ARCH_V81 /*arch*/}}};

QnnDevice_CoreInfo_t test_device_core_info = {
    QNN_DEVICE_CORE_INFO_VERSION_1, {{0 /*coreId*/, 0 /*coreType*/, nullptr}}};

QnnDevice_HardwareDeviceInfo_t test_device_hardware_devices[] = {
    {QNN_DEVICE_HARDWARE_DEVICE_INFO_VERSION_1,
     {{0 /*deviceId*/, 0 /*deviceType*/, 1 /*numCores*/, &test_device_core_info,
       (QnnDevice_DeviceInfoExtension_t)&test_htp_device_info_extension}}},
    {QNN_DEVICE_HARDWARE_DEVICE_INFO_VERSION_1,
     {{2 /*deviceId*/, 0 /*deviceType*/, 1 /*numCores*/, &test_device_core_info,
       (QnnDevice_DeviceInfoExtension_t)&test_htp_device_info_extension}}},
};

QnnDevice_PlatformInfo_t test_device_platform_info = {
    QNN_DEVICE_PLATFORM_INFO_VERSION_1,
    {{2 /*numHwDevices*/, test_device_hardware_devices}}};

// Mock Functions
Qnn_ErrorHandle_t MockSetPowerConfig(
    uint32_t power_config_id,
    const QnnHtpPerfInfrastructure_PowerConfig_t** power_configs) {
  std::vector<QnnHtpPerfInfrastructure_PowerConfig_t> local_configs;
  if (power_configs) {
    for (size_t i = 0; power_configs[i] != nullptr; ++i) {
      local_configs.emplace_back(*power_configs[i]);
    }
  }
  captured_configs->emplace_back(std::move(local_configs));
  return QNN_SUCCESS;
}

Qnn_ErrorHandle_t MockCreatePowerConfigId(uint32_t device_id, uint32_t,
                                          uint32_t* power_config_id) {
  captured_power_config_device_id = device_id;
  *power_config_id = 1;
  return QNN_SUCCESS;
}

Qnn_ErrorHandle_t MockDestroyPowerConfigId(uint32_t) { return QNN_SUCCESS; }

Qnn_ErrorHandle_t MockDeviceGetInfrastructure(
    const QnnDevice_Infrastructure_t* infra) {
  if (!real_device_get_infrastructure) {
    return QNN_COMMON_ERROR_GENERAL;
  }

  auto res = real_device_get_infrastructure(infra);
  if (res != QNN_SUCCESS) {
    return res;
  }

  if ((*infra)->infraType == QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF) {
    (*infra)->perfInfra.createPowerConfigId = MockCreatePowerConfigId;
    (*infra)->perfInfra.destroyPowerConfigId = MockDestroyPowerConfigId;
    (*infra)->perfInfra.setPowerConfig = MockSetPowerConfig;
  }

  return QNN_SUCCESS;
}

Qnn_ErrorHandle_t MockDeviceGetPlatformInfo(
    Qnn_LogHandle_t logger, const QnnDevice_PlatformInfo_t** platformInfo) {
  if (!platform_info_available) {
    *platformInfo = nullptr;
    return QNN_DEVICE_ERROR_UNSUPPORTED_FEATURE;
  }
  *platformInfo = &test_device_platform_info;
  return QNN_SUCCESS;
}

Qnn_ErrorHandle_t MockDeviceCreate(Qnn_LogHandle_t,
                                   const QnnDevice_Config_t** configs,
                                   Qnn_DeviceHandle_t* device) {
  device_create_called = true;
  captured_device_create_config = {};
  captured_signed_pd_device_id.reset();
  captured_device_create_config.called = true;
  captured_device_configs->clear();
  if (configs) {
    for (size_t i = 0; configs[i] != nullptr; ++i) {
      captured_device_configs->emplace_back(*configs[i]);
      const auto* config = configs[i];
      if (config->option == QNN_DEVICE_CONFIG_OPTION_PLATFORM_INFO &&
          config->hardwareInfo != nullptr &&
          config->hardwareInfo->v1.numHwDevices == 1 &&
          config->hardwareInfo->v1.hwDevices != nullptr) {
        captured_device_create_config.platform_device_id =
            config->hardwareInfo->v1.hwDevices[0].v1.deviceId;
      }
      if (config->option == QNN_DEVICE_CONFIG_OPTION_CUSTOM &&
          config->customConfig != nullptr) {
        const auto* htp_config =
            static_cast<const QnnHtpDevice_CustomConfig_t*>(
                config->customConfig);
        if (htp_config->option == QNN_HTP_DEVICE_CONFIG_OPTION_SIGNEDPD) {
          captured_signed_pd_device_id =
              htp_config->useSignedProcessDomain.deviceId;
        }
      }
    }
  }
  static int fake_device_handle;
  *device = &fake_device_handle;
  return QNN_SUCCESS;
}

Qnn_ErrorHandle_t MockDeviceFree(Qnn_DeviceHandle_t) { return QNN_SUCCESS; }

Qnn_ErrorHandle_t MockDeviceFreePlatformInfo(
    Qnn_LogHandle_t, const QnnDevice_PlatformInfo_t*) {
  return QNN_SUCCESS;
}

Qnn_ErrorHandle_t MockBackendCreateNoConfigs(
    Qnn_LogHandle_t, const QnnBackend_Config_t** configs,
    Qnn_BackendHandle_t* backend) {
  backend_create_called = true;
  captured_backend_configs = configs;
  static int fake_backend_handle;
  *backend = &fake_backend_handle;
  return QNN_SUCCESS;
}

Qnn_ErrorHandle_t MockBackendFree(Qnn_BackendHandle_t) { return QNN_SUCCESS; }

Qnn_ErrorHandle_t MockPropertyHasCapability(QnnProperty_Key_t key) {
  return key == QNN_PROPERTY_CUSTOM_HTP_UNSIGNED_PD_SUPPORT &&
                 htp_unsigned_pd_supported
             ? QNN_PROPERTY_SUPPORTED
             : QNN_PROPERTY_NOT_SUPPORTED;
}

struct HtpPerfParams {
  HtpPerformanceMode mode;
  uint32_t sleep_latency;
  uint32_t dcvs_enable;
  QnnHtpPerfInfrastructure_PowerMode_t power_mode;
  QnnHtpPerfInfrastructure_VoltageCorner_t voltage_corner;
};

const QnnHtpPerfInfrastructure_DcvsV3_t* LastDcvsConfig() {
  if (captured_configs->empty()) return nullptr;
  for (const auto& cfg : captured_configs->back()) {
    if (cfg.option == QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3) {
      return &cfg.dcvsV3Config;
    }
  }
  return nullptr;
}

bool LastVoteIsUpVoteTo(QnnHtpPerfInfrastructure_VoltageCorner_t corner) {
  const auto* dcvs = LastDcvsConfig();
  return dcvs != nullptr &&
         dcvs->sleepLatency != PowerConfig::kSleepMaxLatency &&
         dcvs->busVoltageCornerTarget == corner;
}

bool LastVoteIsDownVote() {
  const auto* dcvs = LastDcvsConfig();
  return dcvs != nullptr && dcvs->sleepLatency == PowerConfig::kSleepMaxLatency;
}

class HtpBackendPerfBaseTest : public testing::TestWithParam<HtpPerfParams> {
 public:
  void SetUp() override {
    // Clean the previous captured configs.
    captured_configs->clear();
    captured_device_create_config = {};
    captured_power_config_device_id.reset();
    captured_signed_pd_device_id.reset();
    platform_info_available = true;
    test_device_platform_info.v1.hwDevices = test_device_hardware_devices;

    handle_ = CreateDLHandle(HtpBackend::GetLibraryName());
    if (!handle_) GTEST_SKIP();

    auto* qnn_api =
        ResolveQnnApi(handle_.get(), HtpBackend::GetExpectedBackendVersion());
    ASSERT_TRUE(qnn_api);

    qnn_api_copy_ = *qnn_api;

    real_device_get_infrastructure = qnn_api_copy_.deviceGetInfrastructure;
    qnn_api_copy_.deviceGetInfrastructure = MockDeviceGetInfrastructure;

    real_device_get_platform_info = qnn_api_copy_.deviceGetPlatformInfo;
    qnn_api_copy_.deviceGetPlatformInfo = MockDeviceGetPlatformInfo;
    qnn_api_copy_.deviceCreate = MockDeviceCreate;

    real_device_free = qnn_api_copy_.deviceFree;
    qnn_api_copy_.deviceFree = MockDeviceFree;
    qnn_api_copy_.deviceFreePlatformInfo = MockDeviceFreePlatformInfo;
  }

  void TearDown() override {
    real_device_get_infrastructure = nullptr;
    real_device_get_platform_info = nullptr;
    real_device_free = nullptr;
  }

 protected:
  DLHandle handle_;
  QNN_INTERFACE_VER_TYPE qnn_api_copy_{};
};

class HtpBackendRPCPollingPerfParamTest : public HtpBackendPerfBaseTest {};

TEST_P(HtpBackendRPCPollingPerfParamTest, InitWithPerfMode) {
  const auto& params = GetParam();

  Options options;
  options.SetHtpPerformanceMode(params.mode);
  HtpBackend backend(&qnn_api_copy_);

#if defined(__x86_64__) || defined(_M_X64)
  EXPECT_TRUE(backend.Init(options, kFp16SocInfo));
#else
  EXPECT_TRUE(backend.Init(options, std::nullopt));
#endif

  const auto& configs = *captured_configs;
  ASSERT_EQ(configs.size(), 2);

  const auto& rpc_configs = configs[0];
  ASSERT_EQ(rpc_configs.size(), 2);
  EXPECT_EQ(rpc_configs[0].option,
            QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_POLLING_TIME);
  EXPECT_EQ(rpc_configs[0].rpcPollingTimeConfig,
            PowerConfig::kRpcPollingTimeHighPower);

  EXPECT_EQ(rpc_configs[1].option,
            QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY);
  EXPECT_EQ(rpc_configs[1].rpcControlLatencyConfig, 0);

  const auto& dcvs_configs = configs[1];
  ASSERT_EQ(dcvs_configs.size(), 1);
  EXPECT_EQ(dcvs_configs[0].option,
            QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3);

  const auto& dcvs = dcvs_configs[0].dcvsV3Config;
  EXPECT_EQ(dcvs.sleepLatency, params.sleep_latency);
  EXPECT_EQ(dcvs.dcvsEnable, params.dcvs_enable);
  EXPECT_EQ(dcvs.powerMode, params.power_mode);
  EXPECT_EQ(dcvs.busVoltageCornerMin, params.voltage_corner);
  EXPECT_EQ(dcvs.busVoltageCornerTarget, params.voltage_corner);
  EXPECT_EQ(dcvs.busVoltageCornerMax, params.voltage_corner);
  EXPECT_EQ(dcvs.coreVoltageCornerMin, params.voltage_corner);
  EXPECT_EQ(dcvs.coreVoltageCornerTarget, params.voltage_corner);
  EXPECT_EQ(dcvs.coreVoltageCornerMax, params.voltage_corner);
}

INSTANTIATE_TEST_SUITE_P(
    HtpBackendRPCPollingTests, HtpBackendRPCPollingPerfParamTest,
    testing::Values(
        HtpPerfParams{HtpPerformanceMode::kBurst, PowerConfig::kSleepMinLatency,
                      PowerConfig::kDcvsDisable,
                      QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_ADJUST_UP_DOWN,
                      DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER},
        HtpPerfParams{HtpPerformanceMode::kSustainedHighPerformance,
                      PowerConfig::kSleepLowLatency, PowerConfig::kDcvsDisable,
                      QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_ADJUST_UP_DOWN,
                      DCVS_VOLTAGE_VCORNER_TURBO},
        HtpPerfParams{HtpPerformanceMode::kHighPerformance,
                      PowerConfig::kSleepLowLatency, PowerConfig::kDcvsDisable,
                      QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_ADJUST_UP_DOWN,
                      DCVS_VOLTAGE_VCORNER_TURBO}));

class HtpBackendRPCControlPerfParamTest : public HtpBackendPerfBaseTest {};

TEST_P(HtpBackendRPCControlPerfParamTest, InitWithPerfMode) {
  const auto& params = GetParam();

  Options options;
  options.SetHtpPerformanceMode(params.mode);
  HtpBackend backend(&qnn_api_copy_);

#if defined(__x86_64__) || defined(_M_X64)
  EXPECT_TRUE(backend.Init(options, kFp16SocInfo));
#else
  EXPECT_TRUE(backend.Init(options, std::nullopt));
#endif

  const auto& configs = *captured_configs;
  ASSERT_EQ(configs.size(), 2);

  const auto& rpc_configs = configs[0];
  ASSERT_EQ(rpc_configs.size(), 1);
  EXPECT_EQ(rpc_configs[0].option,
            QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY);
  EXPECT_EQ(rpc_configs[0].rpcControlLatencyConfig,
            PowerConfig::kRpcControlLatency);

  const auto& dcvs_configs = configs[1];
  ASSERT_EQ(dcvs_configs.size(), 1);
  EXPECT_EQ(dcvs_configs[0].option,
            QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3);

  const auto& dcvs = dcvs_configs[0].dcvsV3Config;
  EXPECT_EQ(dcvs.sleepLatency, params.sleep_latency);
  EXPECT_EQ(dcvs.dcvsEnable, params.dcvs_enable);
  EXPECT_EQ(dcvs.powerMode, params.power_mode);
  EXPECT_EQ(dcvs.busVoltageCornerMin, params.voltage_corner);
  EXPECT_EQ(dcvs.busVoltageCornerTarget, params.voltage_corner);
  EXPECT_EQ(dcvs.busVoltageCornerMax, params.voltage_corner);
  EXPECT_EQ(dcvs.coreVoltageCornerMin, params.voltage_corner);
  EXPECT_EQ(dcvs.coreVoltageCornerTarget, params.voltage_corner);
  EXPECT_EQ(dcvs.coreVoltageCornerMax, params.voltage_corner);
}

INSTANTIATE_TEST_SUITE_P(
    HtpBackendRPCControlTests, HtpBackendRPCControlPerfParamTest,
    testing::Values(
        HtpPerfParams{HtpPerformanceMode::kPowerSaver,
                      PowerConfig::kSleepMediumLatency,
                      PowerConfig::kDcvsEnable,
                      QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE,
                      DCVS_VOLTAGE_VCORNER_SVS},
        HtpPerfParams{HtpPerformanceMode::kLowPowerSaver,
                      PowerConfig::kSleepMediumLatency,
                      PowerConfig::kDcvsEnable,
                      QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE,
                      DCVS_VOLTAGE_VCORNER_SVS2},
        HtpPerfParams{HtpPerformanceMode::kHighPowerSaver,
                      PowerConfig::kSleepMediumLatency,
                      PowerConfig::kDcvsEnable,
                      QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE,
                      DCVS_VOLTAGE_VCORNER_SVS_PLUS},
        HtpPerfParams{HtpPerformanceMode::kLowBalanced,
                      PowerConfig::kSleepMediumLatency,
                      PowerConfig::kDcvsEnable,
                      QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE,
                      DCVS_VOLTAGE_VCORNER_NOM},
        HtpPerfParams{HtpPerformanceMode::kBalanced,
                      PowerConfig::kSleepMediumLatency,
                      PowerConfig::kDcvsEnable,
                      QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE,
                      DCVS_VOLTAGE_VCORNER_NOM_PLUS},
        HtpPerfParams{HtpPerformanceMode::kExtremePowerSaver,
                      PowerConfig::kSleepMediumLatency,
                      PowerConfig::kDcvsEnable,
                      QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE,
                      DCVS_VOLTAGE_CORNER_DISABLE}));

// HTP BACKEND /////////////////////////////////////////////////////////
class HtpBackendTest : public testing::Test {
 public:
  void SetUp() override {
    handle_ = CreateDLHandle(HtpBackend::GetLibraryName());
    if (!handle_) GTEST_SKIP();

    auto* qnn_api =
        ResolveQnnApi(handle_.get(), HtpBackend::GetExpectedBackendVersion());
    ASSERT_TRUE(qnn_api);
    backend_ = std::make_unique<HtpBackend>(qnn_api);
  }

  DLHandle handle_;
  std::unique_ptr<HtpBackend> backend_;
};

TEST_F(HtpBackendTest, DISABLED_InitializeWithLogLevelOffTest) {
  Options options;
  options.SetLogLevel(LogLevel::kOff);

#if defined(__x86_64__) || defined(_M_X64)
  ASSERT_TRUE(backend_->Init(options, kFp16SocInfo));
#else
  ASSERT_TRUE(backend_->Init(options, std::nullopt));
#endif
  ASSERT_TRUE(backend_->GetDeviceHandle());

  ASSERT_TRUE(backend_->GetBackendHandle());
  ASSERT_FALSE(backend_->GetLogHandle());
#if defined(__x86_64__) || defined(_M_X64)
  EXPECT_EQ(backend_->GetSocInfo().soc_model, kFp16SocInfo->soc_model);
#endif
}

TEST_F(HtpBackendTest, DISABLED_InitializeWithLogLevelVerboseTest) {
  Options options;
  options.SetLogLevel(LogLevel::kVerbose);

  // Use V75 to test with HTP backend.
  ASSERT_TRUE(backend_->Init(options, kFp16SocInfo));
  ASSERT_TRUE(backend_->GetDeviceHandle());

  ASSERT_TRUE(backend_->GetBackendHandle());
  ASSERT_TRUE(backend_->GetLogHandle());
  EXPECT_EQ(backend_->GetSocInfo().soc_model, kFp16SocInfo->soc_model);
}

TEST(HtpBackendInitTest, CreatesBackendAndDevice) {
  backend_create_called = false;
  captured_backend_configs = nullptr;
  device_create_called = false;
  captured_device_configs->clear();

  QNN_INTERFACE_VER_TYPE api{};
  api.backendCreate = MockBackendCreateNoConfigs;
  api.backendFree = MockBackendFree;
  api.deviceCreate = MockDeviceCreate;
  api.deviceFree = MockDeviceFree;

  Options options;
  options.SetLogLevel(LogLevel::kOff);
  HtpBackend backend(&api);

#if defined(__x86_64__) || defined(_M_X64)
  ASSERT_TRUE(backend.Init(options, kFp16SocInfo));
#else
  ASSERT_TRUE(backend.Init(options, std::nullopt));
#endif

  EXPECT_TRUE(backend_create_called);
  EXPECT_EQ(captured_backend_configs, nullptr);
  EXPECT_TRUE(device_create_called);
#if defined(__x86_64__) || defined(_M_X64)
  ASSERT_EQ(captured_device_configs->size(), 1);
  EXPECT_EQ(captured_device_configs->at(0).option,
            QNN_DEVICE_CONFIG_OPTION_CUSTOM);
  const auto* htp_config = static_cast<const QnnHtpDevice_CustomConfig_t*>(
      captured_device_configs->at(0).customConfig);
  ASSERT_NE(htp_config, nullptr);
  EXPECT_EQ(htp_config->option, QNN_HTP_DEVICE_CONFIG_OPTION_SOC);
  EXPECT_EQ(htp_config->socModel, kFp16SocInfo->soc_model);
#else
  EXPECT_TRUE(captured_device_configs->empty());
#endif
}

TEST_F(HtpBackendPerfBaseTest,
       HtpDeviceIdConfiguresDeviceAndPerformanceControl) {
  Options options;
  options.SetEnableJustInTime(true);
  options.SetHtpDeviceId(2);  // Mock platform info exposes IDs 0 and 2.
  options.SetHtpPerformanceMode(HtpPerformanceMode::kBurst);
  HtpBackend backend(&qnn_api_copy_);

#if defined(__x86_64__) || defined(_M_X64)
  ASSERT_TRUE(backend.Init(options, kFp16SocInfo));
#else
  ASSERT_TRUE(backend.Init(options, std::nullopt));
#endif
  ASSERT_TRUE(captured_device_create_config.called);
  ASSERT_TRUE(captured_device_create_config.platform_device_id.has_value());
  EXPECT_EQ(*captured_device_create_config.platform_device_id, 2);
  ASSERT_TRUE(captured_power_config_device_id.has_value());
  EXPECT_EQ(*captured_power_config_device_id, 2);
}

TEST_F(HtpBackendPerfBaseTest, SignedPdUsesSelectedHtpDeviceId) {
  Options options;
  options.SetEnableJustInTime(true);
  options.SetHtpDeviceId(2);  // Mock platform info exposes IDs 0 and 2.
  options.SetHtpPdSession(HtpPdSession::kSigned);
  HtpBackend backend(&qnn_api_copy_);

#if defined(__x86_64__) || defined(_M_X64)
  ASSERT_TRUE(backend.Init(options, kFp16SocInfo));
#else
  ASSERT_TRUE(backend.Init(options, std::nullopt));
#endif

  ASSERT_TRUE(captured_device_create_config.platform_device_id.has_value());
  EXPECT_EQ(*captured_device_create_config.platform_device_id, 2);
  ASSERT_TRUE(captured_signed_pd_device_id.has_value());
  EXPECT_EQ(*captured_signed_pd_device_id, 2);
}

TEST(HtpBackendInitTest, AdaptivePdUsesUnsignedWhenSupported) {
  device_create_called = false;
  captured_device_configs->clear();
  htp_unsigned_pd_supported = true;

  QNN_INTERFACE_VER_TYPE api{};
  api.backendCreate = MockBackendCreateNoConfigs;
  api.backendFree = MockBackendFree;
  api.deviceCreate = MockDeviceCreate;
  api.deviceFree = MockDeviceFree;
  api.propertyHasCapability = MockPropertyHasCapability;

  Options options;
  options.SetLogLevel(LogLevel::kOff);
  options.SetHtpPdSession(HtpPdSession::kAdaptive);
  HtpBackend backend(&api);

#if defined(__x86_64__) || defined(_M_X64)
  ASSERT_TRUE(backend.Init(options, kFp16SocInfo));
  ASSERT_EQ(captured_device_configs->size(), 1);
  const auto* config = static_cast<const QnnHtpDevice_CustomConfig_t*>(
      captured_device_configs->front().customConfig);
  ASSERT_NE(config, nullptr);
  EXPECT_EQ(config->option, QNN_HTP_DEVICE_CONFIG_OPTION_SOC);
#else
  ASSERT_TRUE(backend.Init(options, std::nullopt));
  EXPECT_TRUE(captured_device_configs->empty());
#endif
}

TEST(HtpBackendInitTest, AdaptivePdUsesSignedWhenUnsignedUnsupported) {
  device_create_called = false;
  captured_device_configs->clear();
  htp_unsigned_pd_supported = false;

  QNN_INTERFACE_VER_TYPE api{};
  api.backendCreate = MockBackendCreateNoConfigs;
  api.backendFree = MockBackendFree;
  api.deviceCreate = MockDeviceCreate;
  api.deviceFree = MockDeviceFree;
  api.propertyHasCapability = MockPropertyHasCapability;

  Options options;
  options.SetLogLevel(LogLevel::kOff);
  options.SetHtpPdSession(HtpPdSession::kAdaptive);
  HtpBackend backend(&api);

#if defined(__x86_64__) || defined(_M_X64)
  ASSERT_TRUE(backend.Init(options, kFp16SocInfo));
  ASSERT_EQ(captured_device_configs->size(), 2);
#else
  ASSERT_TRUE(backend.Init(options, std::nullopt));
  ASSERT_EQ(captured_device_configs->size(), 1);
#endif
  const auto* signed_pd_config =
      static_cast<const QnnHtpDevice_CustomConfig_t*>(
          captured_device_configs->back().customConfig);
  ASSERT_NE(signed_pd_config, nullptr);
  EXPECT_EQ(signed_pd_config->option, QNN_HTP_DEVICE_CONFIG_OPTION_SIGNEDPD);
  EXPECT_TRUE(signed_pd_config->useSignedProcessDomain.useSignedProcessDomain);
}

TEST(HtpBackendInitTest, AdaptivePdUsesSignedWithoutCapabilityQuery) {
  device_create_called = false;
  captured_device_configs->clear();

  QNN_INTERFACE_VER_TYPE api{};
  api.backendCreate = MockBackendCreateNoConfigs;
  api.backendFree = MockBackendFree;
  api.deviceCreate = MockDeviceCreate;
  api.deviceFree = MockDeviceFree;

  Options options;
  options.SetLogLevel(LogLevel::kOff);
  options.SetHtpPdSession(HtpPdSession::kAdaptive);
  HtpBackend backend(&api);

#if defined(__x86_64__) || defined(_M_X64)
  ASSERT_TRUE(backend.Init(options, kFp16SocInfo));
  ASSERT_EQ(captured_device_configs->size(), 2);
#else
  ASSERT_TRUE(backend.Init(options, std::nullopt));
  ASSERT_EQ(captured_device_configs->size(), 1);
#endif
  const auto* signed_pd_config =
      static_cast<const QnnHtpDevice_CustomConfig_t*>(
          captured_device_configs->back().customConfig);
  ASSERT_NE(signed_pd_config, nullptr);
  EXPECT_EQ(signed_pd_config->option, QNN_HTP_DEVICE_CONFIG_OPTION_SIGNEDPD);
}

TEST_F(HtpBackendPerfBaseTest, UnknownHtpDeviceIdFailsInit) {
  Options options;
  options.SetEnableJustInTime(true);
  options.SetHtpDeviceId(1);  // Mock platform info exposes IDs 0 and 2.
  HtpBackend backend(&qnn_api_copy_);

#if defined(__x86_64__) || defined(_M_X64)
  EXPECT_FALSE(backend.Init(options, kFp16SocInfo));
#else
  EXPECT_FALSE(backend.Init(options, std::nullopt));
#endif
  EXPECT_FALSE(captured_device_create_config.called);
}

TEST_F(HtpBackendPerfBaseTest, NonzeroHtpDeviceIdRequiresPlatformInfo) {
  platform_info_available = false;
  Options options;
  options.SetEnableJustInTime(true);
  options.SetHtpDeviceId(2);
  HtpBackend backend(&qnn_api_copy_);

#if defined(__x86_64__) || defined(_M_X64)
  EXPECT_FALSE(backend.Init(options, kFp16SocInfo));
#else
  EXPECT_FALSE(backend.Init(options, std::nullopt));
#endif
  EXPECT_FALSE(captured_device_create_config.called);
}

TEST_F(HtpBackendPerfBaseTest, NullHardwareDeviceArrayFailsSelection) {
  test_device_platform_info.v1.hwDevices = nullptr;
  Options options;
  options.SetEnableJustInTime(true);
  options.SetHtpDeviceId(2);
  HtpBackend backend(&qnn_api_copy_);

#if defined(__x86_64__) || defined(_M_X64)
  EXPECT_FALSE(backend.Init(options, kFp16SocInfo));
#else
  EXPECT_FALSE(backend.Init(options, std::nullopt));
#endif
  EXPECT_FALSE(captured_device_create_config.called);
}

TEST_F(HtpBackendPerfBaseTest,
       AotHtpDeviceIdConfiguresDeviceAndPerformanceControl) {
  Options options;
  options.SetHtpDeviceId(2);
  options.SetHtpPerformanceMode(HtpPerformanceMode::kBurst);
  HtpBackend backend(&qnn_api_copy_);

#if defined(__x86_64__) || defined(_M_X64)
  ASSERT_TRUE(backend.Init(options, kFp16SocInfo));
#else
  ASSERT_TRUE(backend.Init(options, std::nullopt));
#endif
  ASSERT_TRUE(captured_device_create_config.called);
  ASSERT_TRUE(captured_device_create_config.platform_device_id.has_value());
  EXPECT_EQ(*captured_device_create_config.platform_device_id, 2);
  ASSERT_TRUE(captured_power_config_device_id.has_value());
  EXPECT_EQ(*captured_power_config_device_id, 2);
}

// SETPERFORMANCEMODE /////////////////////////////////////////////////////////
TEST_P(HtpBackendRPCPollingPerfParamTest, ManualSameModeSkipsRevote) {
  const auto& params = GetParam();
  Options options;
  options.SetHtpPerformanceMode(params.mode);
  options.SetHtpPerfCtrlMode(HtpPerfCtrlMode::kManual);
  HtpBackend backend(&qnn_api_copy_);

#if defined(__x86_64__) || defined(_M_X64)
  ASSERT_TRUE(backend.Init(options, kSocInfos[8]));
#else
  ASSERT_TRUE(backend.Init(options, std::nullopt));
#endif

  const size_t configs_after_init = captured_configs->size();

  EXPECT_TRUE(backend.SetPerformanceMode(options));
  EXPECT_EQ(captured_configs->size(), configs_after_init);
}

TEST_P(HtpBackendRPCPollingPerfParamTest, AutoSchedulesVotePerInference) {
  const auto& params = GetParam();
  Options options;
  options.SetHtpPerformanceMode(params.mode);
  options.SetHtpPerfCtrlMode(HtpPerfCtrlMode::kAuto);
  HtpBackend backend(&qnn_api_copy_);

#if defined(__x86_64__) || defined(_M_X64)
  ASSERT_TRUE(backend.Init(options, kSocInfos[8]));
#else
  ASSERT_TRUE(backend.Init(options, std::nullopt));
#endif

  const size_t configs_after_init = captured_configs->size();
  EXPECT_TRUE(backend.SetPerformanceMode(options));
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  EXPECT_EQ(captured_configs->size(), configs_after_init);

  backend.ScheduleUpVote();
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  EXPECT_EQ(captured_configs->size(), configs_after_init + 1);
  EXPECT_TRUE(LastVoteIsUpVoteTo(params.voltage_corner));
}

TEST_P(HtpBackendRPCPollingPerfParamTest,
       AutoUpVoteIsSynchronousForContextLoad) {
  const auto& params = GetParam();
  Options options;
  options.SetHtpPerformanceMode(params.mode);
  options.SetHtpPerfCtrlMode(HtpPerfCtrlMode::kAuto);
  HtpBackend backend(&qnn_api_copy_);

#if defined(__x86_64__) || defined(_M_X64)
  ASSERT_TRUE(backend.Init(options, kFp16SocInfo));
#else
  ASSERT_TRUE(backend.Init(options, std::nullopt));
#endif

  const size_t configs_after_init = captured_configs->size();
  backend.UpVote();

  EXPECT_EQ(captured_configs->size(), configs_after_init + 1);
  EXPECT_TRUE(LastVoteIsUpVoteTo(params.voltage_corner));
}

TEST_F(HtpBackendPerfBaseTest, ManualModeChangeRevotes) {
  Options options;
  options.SetHtpPerformanceMode(HtpPerformanceMode::kPowerSaver);
  options.SetHtpPerfCtrlMode(HtpPerfCtrlMode::kManual);
  HtpBackend backend(&qnn_api_copy_);

#if defined(__x86_64__) || defined(_M_X64)
  ASSERT_TRUE(backend.Init(options, kSocInfos[8]));
#else
  ASSERT_TRUE(backend.Init(options, std::nullopt));
#endif
  const size_t configs_after_init = captured_configs->size();

  options.SetHtpPerformanceMode(HtpPerformanceMode::kBurst);
  EXPECT_TRUE(backend.SetPerformanceMode(options));
  EXPECT_GT(captured_configs->size(), configs_after_init);
  EXPECT_TRUE(LastVoteIsUpVoteTo(DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER));
}

TEST_F(HtpBackendPerfBaseTest, DefaultModeSchedulesDownvote) {
  Options options;
  options.SetHtpPerformanceMode(HtpPerformanceMode::kBurst);
  options.SetHtpPerfCtrlMode(HtpPerfCtrlMode::kManual);
  HtpBackend backend(&qnn_api_copy_);

#if defined(__x86_64__) || defined(_M_X64)
  ASSERT_TRUE(backend.Init(options, kSocInfos[8]));
#else
  ASSERT_TRUE(backend.Init(options, std::nullopt));
#endif
  const size_t configs_after_init = captured_configs->size();

  Options default_options;  // kDefault
  EXPECT_TRUE(backend.SetPerformanceMode(default_options));
  EXPECT_GT(captured_configs->size(), configs_after_init);
  EXPECT_TRUE(LastVoteIsDownVote());
}

TEST_F(HtpBackendPerfBaseTest, AutoDefaultModeSchedulesDownvote) {
  Options options;
  options.SetHtpPerformanceMode(HtpPerformanceMode::kBurst);
  options.SetHtpPerfCtrlMode(HtpPerfCtrlMode::kAuto);
  HtpBackend backend(&qnn_api_copy_);

#if defined(__x86_64__) || defined(_M_X64)
  ASSERT_TRUE(backend.Init(options, kSocInfos[8]));
#else
  ASSERT_TRUE(backend.Init(options, std::nullopt));
#endif
  backend.ScheduleUpVote();
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  const size_t configs_after_upvote = captured_configs->size();

  Options default_options;
  default_options.SetHtpPerfCtrlMode(HtpPerfCtrlMode::kAuto);
  EXPECT_TRUE(backend.SetPerformanceMode(default_options));
  std::this_thread::sleep_for(std::chrono::milliseconds(400));
  EXPECT_GT(captured_configs->size(), configs_after_upvote);
  EXPECT_TRUE(LastVoteIsDownVote());
}

TEST_F(HtpBackendPerfBaseTest, ManualBurstDefaultBurstRevotes) {
  Options options;
  options.SetHtpPerformanceMode(HtpPerformanceMode::kBurst);
  options.SetHtpPerfCtrlMode(HtpPerfCtrlMode::kManual);
  HtpBackend backend(&qnn_api_copy_);

#if defined(__x86_64__) || defined(_M_X64)
  ASSERT_TRUE(backend.Init(options, kSocInfos[8]));
#else
  ASSERT_TRUE(backend.Init(options, std::nullopt));
#endif

  Options default_options;
  default_options.SetHtpPerfCtrlMode(HtpPerfCtrlMode::kManual);
  EXPECT_TRUE(backend.SetPerformanceMode(default_options));
  const size_t configs_after_downvote = captured_configs->size();
  EXPECT_TRUE(LastVoteIsDownVote());

  EXPECT_TRUE(backend.SetPerformanceMode(options));
  EXPECT_GT(captured_configs->size(), configs_after_downvote);
  EXPECT_TRUE(LastVoteIsUpVoteTo(DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER));
}

TEST_F(HtpBackendPerfBaseTest, AutoSchedulesUpAndDownVotes) {
  Options options;
  options.SetHtpPerformanceMode(HtpPerformanceMode::kPowerSaver);
  options.SetHtpPerfCtrlMode(HtpPerfCtrlMode::kAuto);
  HtpBackend backend(&qnn_api_copy_);

#if defined(__x86_64__) || defined(_M_X64)
  ASSERT_TRUE(backend.Init(options, kSocInfos[8]));
#else
  ASSERT_TRUE(backend.Init(options, std::nullopt));
#endif
  const size_t configs_after_init = captured_configs->size();

  backend.ScheduleUpVote();
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  const size_t configs_after_upvote = captured_configs->size();
  EXPECT_GT(configs_after_upvote, configs_after_init);
  EXPECT_TRUE(LastVoteIsUpVoteTo(DCVS_VOLTAGE_VCORNER_SVS));

  backend.ScheduleDownVote();
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  EXPECT_GT(captured_configs->size(), configs_after_upvote);
  EXPECT_TRUE(LastVoteIsDownVote());
}

// GRAPH CONFIG CHARACTERIZATION ///////////////////////////////////////////////

struct ExtractedConfigs {
  // - N × {QNN_GRAPH_CONFIG_OPTION_CUSTOM → QnnGraph_Config_t*}
  // - 1 × {QNN_GRAPH_CONFIG_OPTION_PRIORITY → QnnGraph_Config_t*}
  std::multimap<QnnGraph_ConfigOption_t, const QnnGraph_Config_t*>
      graph_configs;

  std::multimap<QnnHtpGraph_ConfigOption_t, const QnnHtpGraph_CustomConfig_t*>
      custom_configs;

  size_t size() const { return graph_configs.size(); }
};

ExtractedConfigs ExtractConfigs(
    const std::vector<const QnnGraph_Config_t*>& configs) {
  ExtractedConfigs result;
  for (const QnnGraph_Config_t* c : configs) {
    if (c == nullptr) break;
    result.graph_configs.emplace(c->option, c);
    if (c->option == QNN_GRAPH_CONFIG_OPTION_CUSTOM && c->customConfig) {
      const auto* cc =
          static_cast<const QnnHtpGraph_CustomConfig_t*>(c->customConfig);
      result.custom_configs.emplace(cc->option, cc);
    }
  }
  return result;
}

const QnnHtpGraph_CustomConfig_t* FindOptimization(
    const ExtractedConfigs& ext, QnnHtpGraph_OptimizationType_t type) {
  auto [b, e] =
      ext.custom_configs.equal_range(QNN_HTP_GRAPH_CONFIG_OPTION_OPTIMIZATION);
  for (auto it = b; it != e; ++it) {
    if (it->second->optimizationOption.type == type) return it->second;
  }
  return nullptr;
}

const QnnHtpGraph_CustomConfig_t* FindCustom(const ExtractedConfigs& ext,
                                             QnnHtpGraph_ConfigOption_t opt) {
  auto it = ext.custom_configs.find(opt);
  return it == ext.custom_configs.end() ? nullptr : it->second;
}

const QnnHtpGraph_CustomConfig_t* FindFinalizeConfig(
    const ExtractedConfigs& ext, const char* key) {
  auto [begin, end] =
      ext.custom_configs.equal_range(
          QNN_HTP_GRAPH_CONFIG_OPTION_FINALIZE_CONFIG);
  for (auto it = begin; it != end; ++it) {
    const QnnHtpGraph_CustomConfig_t* config = it->second;
    if (config->finalizeConfig.key != nullptr &&
        std::strcmp(config->finalizeConfig.key, key) == 0) {
      return config;
    }
  }
  return nullptr;
}

const QnnGraph_Config_t* FindPriority(const ExtractedConfigs& ext) {
  auto it = ext.graph_configs.find(QNN_GRAPH_CONFIG_OPTION_PRIORITY);
  return it == ext.graph_configs.end() ? nullptr : it->second;
}

TEST(HtpBackendGraphConfigTest, DefaultConfigsIncludePrecisionAndPriority) {
  QNN_INTERFACE_VER_TYPE api{};
  HtpBackend backend(&api);

  Options options;

  auto config_builder = backend.BuildGraphConfigs(options, "graph");
  auto configs = config_builder.GetNullTerminatedConfigs();

  ASSERT_GE(configs.size(), 2u);
  ASSERT_EQ(configs.back(), nullptr);

  auto ext = ExtractConfigs(configs);

  const auto* priority = FindPriority(ext);
  ASSERT_NE(priority, nullptr);
}

// --- Default path (fp16 supported) ---
class HtpBackendDefaultGraphConfigTest : public testing::Test {
 protected:
  QNN_INTERFACE_VER_TYPE api_{};
  HtpBackend backend_{&api_};
};

TEST_F(HtpBackendDefaultGraphConfigTest, DefaultOptionsProduceExpectedKinds) {
  Options options;
  auto config_builder = backend_.BuildGraphConfigs(options, "graph");
  auto configs = config_builder.GetNullTerminatedConfigs();

  ASSERT_EQ(configs.back(), nullptr);

  auto ext = ExtractConfigs(configs);
  ASSERT_EQ(ext.size(), 5u);
  EXPECT_TRUE(
      ext.custom_configs.count(QNN_HTP_GRAPH_CONFIG_OPTION_OPTIMIZATION));
  EXPECT_TRUE(ext.custom_configs.count(QNN_HTP_GRAPH_CONFIG_OPTION_VTCM_SIZE));
  EXPECT_TRUE(ext.custom_configs.count(
      QNN_HTP_GRAPH_CONFIG_OPTION_FOLD_RELU_ACTIVATION_INTO_CONV_OFF));
  EXPECT_TRUE(ext.custom_configs.count(
      QNN_HTP_GRAPH_CONFIG_OPTION_SHORT_DEPTH_CONV_ON_HMX_OFF));
  EXPECT_TRUE(ext.graph_configs.count(QNN_GRAPH_CONFIG_OPTION_PRIORITY));
}

TEST_F(HtpBackendDefaultGraphConfigTest, PPointAndHvxInsertedWhenSet) {
  Options options;
  options.SetHtpPPoint(3);
  options.SetNumHvxThreads(4);
  auto config_builder = backend_.BuildGraphConfigs(options, "graph");
  auto configs = config_builder.GetNullTerminatedConfigs();

  ASSERT_EQ(configs.back(), nullptr);

  auto ext = ExtractConfigs(configs);
  ASSERT_EQ(ext.size(), 7u);
  EXPECT_TRUE(
      ext.custom_configs.count(QNN_HTP_GRAPH_CONFIG_OPTION_FINALIZE_CONFIG));
  EXPECT_TRUE(
      ext.custom_configs.count(QNN_HTP_GRAPH_CONFIG_OPTION_NUM_HVX_THREADS));
  EXPECT_TRUE(ext.graph_configs.count(QNN_GRAPH_CONFIG_OPTION_PRIORITY));

  // P-point value and key.
  const auto* p_point_config =
      FindCustom(ext, QNN_HTP_GRAPH_CONFIG_OPTION_FINALIZE_CONFIG);
  ASSERT_NE(p_point_config, nullptr);
  ASSERT_STREQ(p_point_config->finalizeConfig.key, "P");
  EXPECT_EQ(p_point_config->finalizeConfig.value.dataType,
            QNN_DATATYPE_INT_32);
  EXPECT_EQ(p_point_config->finalizeConfig.value.int32Value, 3);

  // HVX thread count.
  const auto* hvx_cc =
      FindCustom(ext, QNN_HTP_GRAPH_CONFIG_OPTION_NUM_HVX_THREADS);
  ASSERT_NE(hvx_cc, nullptr);
  EXPECT_EQ(hvx_cc->numHvxThreads, 4u);
}

TEST_F(HtpBackendDefaultGraphConfigTest,
       WeightSharingChannelTileSizeInsertedWhenSet) {
  Options options;
  options.SetHtpWeightSharingChannelTileSize(64);
  auto config_builder = backend_.BuildGraphConfigs(options, "graph");
  auto configs = config_builder.GetNullTerminatedConfigs();

  ASSERT_EQ(configs.back(), nullptr);

  auto ext = ExtractConfigs(configs);
  ASSERT_EQ(
      ext.custom_configs.count(QNN_HTP_GRAPH_CONFIG_OPTION_FINALIZE_CONFIG),
      1u);

  const auto* tile_size_config =
      FindFinalizeConfig(ext, "weight_sharing_channel_tile_size");
  ASSERT_NE(tile_size_config, nullptr);
  EXPECT_EQ(tile_size_config->finalizeConfig.value.dataType,
            QNN_DATATYPE_INT_32);
  EXPECT_EQ(tile_size_config->finalizeConfig.value.int32Value, 64);
}

TEST_F(HtpBackendDefaultGraphConfigTest,
       PPointAndWeightSharingChannelTileSizeCanBothBeInserted) {
  Options options;
  options.SetHtpPPoint(3);
  options.SetHtpWeightSharingChannelTileSize(64);
  auto config_builder = backend_.BuildGraphConfigs(options, "graph");
  auto configs = config_builder.GetNullTerminatedConfigs();

  ASSERT_EQ(configs.back(), nullptr);

  auto ext = ExtractConfigs(configs);
  ASSERT_EQ(
      ext.custom_configs.count(QNN_HTP_GRAPH_CONFIG_OPTION_FINALIZE_CONFIG),
      2u);

  const auto* p_point_config = FindFinalizeConfig(ext, "P");
  ASSERT_NE(p_point_config, nullptr);
  EXPECT_EQ(p_point_config->finalizeConfig.value.dataType,
            QNN_DATATYPE_INT_32);
  EXPECT_EQ(p_point_config->finalizeConfig.value.int32Value, 3);

  const auto* tile_size_config =
      FindFinalizeConfig(ext, "weight_sharing_channel_tile_size");
  ASSERT_NE(tile_size_config, nullptr);
  EXPECT_EQ(tile_size_config->finalizeConfig.value.dataType,
            QNN_DATATYPE_INT_32);
  EXPECT_EQ(tile_size_config->finalizeConfig.value.int32Value, 64);
}

TEST_F(HtpBackendDefaultGraphConfigTest,
       DlbcOptionsAppendOptimizationConfigsWithWeightSharing) {
  Options options;
  options.SetEnableWeightSharing(true);
  options.SetHtpDlbc(true);
  options.SetHtpDlbcWeights(true);
  auto config_builder = backend_.BuildGraphConfigs(options, "graph");
  auto configs = config_builder.GetNullTerminatedConfigs();

  ASSERT_EQ(configs.back(), nullptr);

  auto ext = ExtractConfigs(configs);
  ASSERT_EQ(ext.size(), 7u);
  EXPECT_EQ(ext.custom_configs.count(QNN_HTP_GRAPH_CONFIG_OPTION_OPTIMIZATION),
            3u);
  EXPECT_TRUE(ext.graph_configs.count(QNN_GRAPH_CONFIG_OPTION_PRIORITY));

  const auto* dlbc_cc =
      FindOptimization(ext, QNN_HTP_GRAPH_OPTIMIZATION_TYPE_ENABLE_DLBC);
  ASSERT_NE(dlbc_cc, nullptr);
  EXPECT_FLOAT_EQ(dlbc_cc->optimizationOption.floatValue, 1.0f);

  const auto* dlbc_w_cc = FindOptimization(
      ext, QNN_HTP_GRAPH_OPTIMIZATION_TYPE_ENABLE_DLBC_WEIGHTS);
  ASSERT_NE(dlbc_w_cc, nullptr);
  EXPECT_FLOAT_EQ(dlbc_w_cc->optimizationOption.floatValue, 1.0f);
}

TEST_F(HtpBackendDefaultGraphConfigTest, NegativePPointSkipped) {
  Options options;
  options.SetHtpPPoint(-1);
  auto config_builder = backend_.BuildGraphConfigs(options, "graph");
  auto configs = config_builder.GetNullTerminatedConfigs();

  auto ext = ExtractConfigs(configs);
  EXPECT_FALSE(
      ext.custom_configs.count(QNN_HTP_GRAPH_CONFIG_OPTION_FINALIZE_CONFIG))
      << "P-point config should be absent for negative HtpPPoint";
}

TEST_F(HtpBackendDefaultGraphConfigTest,
       NonPositiveWeightSharingChannelTileSizeSkipped) {
  Options options;
  options.SetHtpWeightSharingChannelTileSize(0);
  {
    auto config_builder = backend_.BuildGraphConfigs(options, "graph");
    auto configs = config_builder.GetNullTerminatedConfigs();

    auto ext = ExtractConfigs(configs);
    EXPECT_EQ(FindFinalizeConfig(ext, "weight_sharing_channel_tile_size"),
              nullptr)
        << "Weight sharing channel tile size config should be absent for zero";
  }

  options.SetHtpWeightSharingChannelTileSize(-1);
  {
    auto config_builder = backend_.BuildGraphConfigs(options, "graph");
    auto configs = config_builder.GetNullTerminatedConfigs();

    auto ext = ExtractConfigs(configs);
    EXPECT_EQ(FindFinalizeConfig(ext, "weight_sharing_channel_tile_size"),
              nullptr)
        << "Weight sharing channel tile size config should be absent for "
           "negative values";
  }
}

TEST_F(HtpBackendDefaultGraphConfigTest, ValuesReflectOptions) {
  Options options;
  options.SetVtcmSize(8);
  options.SetUseFoldReLU(true);
  options.SetUseConvHMX(false);
  options.SetOptimizationLevel(OptimizationLevel::kHtpOptimizeForPrepare);
  options.SetGraphPriority(GraphPriority::kHigh);
  auto config_builder = backend_.BuildGraphConfigs(options, "graph");
  auto configs = config_builder.GetNullTerminatedConfigs();

  ASSERT_EQ(configs.back(), nullptr);
  auto ext = ExtractConfigs(configs);
  ASSERT_EQ(ext.size(), 5u);

  const auto* vtcm_cc = FindCustom(ext, QNN_HTP_GRAPH_CONFIG_OPTION_VTCM_SIZE);
  ASSERT_NE(vtcm_cc, nullptr);
  EXPECT_EQ(vtcm_cc->vtcmSizeInMB, 8u);

  const auto* relu_cc = FindCustom(
      ext, QNN_HTP_GRAPH_CONFIG_OPTION_FOLD_RELU_ACTIVATION_INTO_CONV_OFF);
  ASSERT_NE(relu_cc, nullptr);
  EXPECT_FALSE(relu_cc->foldReluActivationIntoConvOff);

  const auto* conv_cc =
      FindCustom(ext, QNN_HTP_GRAPH_CONFIG_OPTION_SHORT_DEPTH_CONV_ON_HMX_OFF);
  ASSERT_NE(conv_cc, nullptr);
  EXPECT_TRUE(conv_cc->shortDepthConvOnHmxOff);

  const auto* opt_cc =
      FindCustom(ext, QNN_HTP_GRAPH_CONFIG_OPTION_OPTIMIZATION);
  ASSERT_NE(opt_cc, nullptr);
  EXPECT_FLOAT_EQ(opt_cc->optimizationOption.floatValue, 1.0f);

  const QnnGraph_Config_t* prio = FindPriority(ext);
  ASSERT_NE(prio, nullptr);
  EXPECT_EQ(prio->priority, QNN_PRIORITY_HIGH);
}

// Thread-safe fake HTP infrastructure for host-runnable concurrency & lazy-init
// tests (independent of dynamic libQnnHtp.so availability).
struct FakeHtpPerfState {
  bool HasUpVote() const ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex) {
    return upvote_calls >= 1;
  }

  absl::Mutex mutex;
  std::optional<uint32_t> created_device_id ABSL_GUARDED_BY(mutex);
  int create_calls ABSL_GUARDED_BY(mutex) = 0;
  int destroy_calls ABSL_GUARDED_BY(mutex) = 0;
  int upvote_calls ABSL_GUARDED_BY(mutex) = 0;
  int downvote_calls ABSL_GUARDED_BY(mutex) = 0;
  QnnHtpPerfInfrastructure_DcvsV3_t last_dcvs ABSL_GUARDED_BY(mutex){};
  bool has_dcvs ABSL_GUARDED_BY(mutex) = false;
  bool last_is_downvote ABSL_GUARDED_BY(mutex) = false;
  struct _QnnDevice_Infrastructure_t infra{};
};

FakeHtpPerfState*& ActiveFakeHtpPerfState() {
  static FakeHtpPerfState* state = nullptr;
  return state;
}

Qnn_ErrorHandle_t FakeHtpCreatePowerConfigId(uint32_t device_id, uint32_t,
                                             uint32_t* power_config_id) {
  auto* state = ActiveFakeHtpPerfState();
  absl::MutexLock lock(state->mutex);
  state->created_device_id = device_id;
  ++state->create_calls;
  *power_config_id = 42;
  return QNN_SUCCESS;
}

Qnn_ErrorHandle_t FakeHtpDestroyPowerConfigId(uint32_t) {
  auto* state = ActiveFakeHtpPerfState();
  absl::MutexLock lock(state->mutex);
  ++state->destroy_calls;
  return QNN_SUCCESS;
}

Qnn_ErrorHandle_t FakeHtpSetPowerConfig(
    uint32_t, const QnnHtpPerfInfrastructure_PowerConfig_t** power_configs) {
  auto* state = ActiveFakeHtpPerfState();
  absl::MutexLock lock(state->mutex);
  if (power_configs != nullptr) {
    for (size_t i = 0; power_configs[i] != nullptr; ++i) {
      if (power_configs[i]->option ==
          QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3) {
        state->last_dcvs = power_configs[i]->dcvsV3Config;
        state->has_dcvs = true;
        state->last_is_downvote =
            state->last_dcvs.sleepLatency == PowerConfig::kSleepMaxLatency;
        if (state->last_is_downvote) {
          ++state->downvote_calls;
        } else {
          ++state->upvote_calls;
        }
      }
    }
  }
  return QNN_SUCCESS;
}

Qnn_ErrorHandle_t FakeHtpGetInfrastructure(
    const QnnDevice_Infrastructure_t* infra) {
  *const_cast<QnnDevice_Infrastructure_t*>(infra) =
      &ActiveFakeHtpPerfState()->infra;
  return QNN_SUCCESS;
}

struct ScopedFakeHtpPerfState {
  explicit ScopedFakeHtpPerfState(QNN_INTERFACE_VER_TYPE& api) {
    state.infra.infraType = QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF;
    state.infra.perfInfra.createPowerConfigId = FakeHtpCreatePowerConfigId;
    state.infra.perfInfra.destroyPowerConfigId = FakeHtpDestroyPowerConfigId;
    state.infra.perfInfra.setPowerConfig = FakeHtpSetPowerConfig;
    ActiveFakeHtpPerfState() = &state;

    platform_info_available = true;
    test_device_platform_info.v1.hwDevices = test_device_hardware_devices;
    api.backendCreate = MockBackendCreateNoConfigs;
    api.backendFree = MockBackendFree;
    api.deviceGetPlatformInfo = MockDeviceGetPlatformInfo;
    api.deviceFreePlatformInfo = MockDeviceFreePlatformInfo;
    api.deviceCreate = MockDeviceCreate;
    api.deviceFree = MockDeviceFree;
    api.deviceGetInfrastructure = FakeHtpGetInfrastructure;
  }

  ~ScopedFakeHtpPerfState() { ActiveFakeHtpPerfState() = nullptr; }

  FakeHtpPerfState state;
};

TEST(HtpBackendConcurrencyTest, LazySetPerformanceModePreservesInitDeviceId) {
  QNN_INTERFACE_VER_TYPE api{};
  ScopedFakeHtpPerfState fake(api);

  Options init_options;
  init_options.SetLogLevel(LogLevel::kOff);
  init_options.SetHtpDeviceId(2);
  init_options.SetHtpPerformanceMode(HtpPerformanceMode::kDefault);

  HtpBackend backend(&api);
#if defined(__x86_64__) || defined(_M_X64)
  ASSERT_TRUE(backend.Init(init_options, kFp16SocInfo));
#else
  ASSERT_TRUE(backend.Init(init_options, std::nullopt));
#endif
  {
    absl::MutexLock lock(fake.state.mutex);
    EXPECT_EQ(fake.state.create_calls, 0);
  }

  // Re-init options leave HtpDeviceId at 0; lazy HtpPerfControl creation must
  // still use init-time device_id=2.
  Options reinit_options;
  reinit_options.SetHtpPerformanceMode(HtpPerformanceMode::kBurst);
  reinit_options.SetHtpPerfCtrlMode(HtpPerfCtrlMode::kManual);
  EXPECT_TRUE(backend.SetPerformanceMode(reinit_options));

  absl::MutexLock lock(fake.state.mutex);
  EXPECT_EQ(fake.state.create_calls, 1);
  ASSERT_TRUE(fake.state.created_device_id.has_value());
  EXPECT_EQ(*fake.state.created_device_id, 2u);
  EXPECT_TRUE(fake.state.has_dcvs);
  EXPECT_FALSE(fake.state.last_is_downvote);
  EXPECT_EQ(fake.state.last_dcvs.busVoltageCornerTarget,
            DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER);
}

TEST(HtpBackendConcurrencyTest,
     AutoToManualCancelsPendingDownvoteAndAppliesManualUpVote) {
  QNN_INTERFACE_VER_TYPE api{};
  ScopedFakeHtpPerfState fake(api);

  Options auto_burst;
  auto_burst.SetLogLevel(LogLevel::kOff);
  auto_burst.SetHtpPerformanceMode(HtpPerformanceMode::kBurst);
  auto_burst.SetHtpPerfCtrlMode(HtpPerfCtrlMode::kAuto);

  HtpBackend backend(&api);
#if defined(__x86_64__) || defined(_M_X64)
  ASSERT_TRUE(backend.Init(auto_burst, kFp16SocInfo));
#else
  ASSERT_TRUE(backend.Init(auto_burst, std::nullopt));
#endif

  backend.ScheduleUpVote();
  {
    absl::MutexLock lock(fake.state.mutex);
    ASSERT_TRUE(fake.state.mutex.AwaitWithTimeout(
        absl::Condition(&fake.state, &FakeHtpPerfState::HasUpVote),
        absl::Seconds(2)));
  }

  backend.ScheduleDownVote();  // Debounced 300ms in burst mode.

  Options manual_burst = auto_burst;
  manual_burst.SetHtpPerfCtrlMode(HtpPerfCtrlMode::kManual);
  EXPECT_TRUE(backend.SetPerformanceMode(manual_burst));

  std::this_thread::sleep_for(std::chrono::milliseconds(400));
  absl::MutexLock lock(fake.state.mutex);
  EXPECT_EQ(fake.state.downvote_calls, 0);
  EXPECT_GE(fake.state.upvote_calls, 2);
  EXPECT_FALSE(fake.state.last_is_downvote);
  EXPECT_EQ(fake.state.last_dcvs.busVoltageCornerTarget,
            DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER);
}

TEST(HtpBackendConcurrencyTest, ConcurrentSetPerformanceModeAndVotingThread) {
  QNN_INTERFACE_VER_TYPE api{};
  ScopedFakeHtpPerfState fake(api);

  {
    Options init_options;
    init_options.SetLogLevel(LogLevel::kOff);
    init_options.SetHtpPerformanceMode(HtpPerformanceMode::kPowerSaver);
    init_options.SetHtpPerfCtrlMode(HtpPerfCtrlMode::kAuto);

    HtpBackend backend(&api);
#if defined(__x86_64__) || defined(_M_X64)
    ASSERT_TRUE(backend.Init(init_options, kFp16SocInfo));
#else
    ASSERT_TRUE(backend.Init(init_options, std::nullopt));
#endif

    std::atomic<bool> stop{false};
    std::thread voter([&]() {
      while (!stop.load(std::memory_order_acquire)) {
        backend.ScheduleUpVote();
        backend.ScheduleDownVote();
        std::this_thread::yield();
      }
    });

    std::thread reconfigurer([&]() {
      const HtpPerformanceMode modes[] = {
          HtpPerformanceMode::kPowerSaver,
          HtpPerformanceMode::kBalanced,
          HtpPerformanceMode::kBurst,
          HtpPerformanceMode::kDefault,
      };
      for (int i = 0; i < 40; ++i) {
        Options opt;
        opt.SetHtpPerformanceMode(modes[i % 4]);
        opt.SetHtpPerfCtrlMode((i % 2 == 0) ? HtpPerfCtrlMode::kAuto
                                            : HtpPerfCtrlMode::kManual);
        EXPECT_TRUE(backend.SetPerformanceMode(opt));
      }
    });

    reconfigurer.join();
    stop.store(true, std::memory_order_release);
    voter.join();

    Options final_manual_burst;
    final_manual_burst.SetHtpPerformanceMode(HtpPerformanceMode::kBurst);
    final_manual_burst.SetHtpPerfCtrlMode(HtpPerfCtrlMode::kManual);
    ASSERT_TRUE(backend.SetPerformanceMode(final_manual_burst));

    absl::MutexLock lock(fake.state.mutex);
    EXPECT_FALSE(fake.state.last_is_downvote);
    EXPECT_EQ(fake.state.last_dcvs.busVoltageCornerTarget,
              DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER);
  }

  absl::MutexLock lock(fake.state.mutex);
  EXPECT_EQ(fake.state.destroy_calls, 1);
  EXPECT_TRUE(fake.state.last_is_downvote);
}

}  // namespace
}  // namespace qnn
