// Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "litert/vendors/qualcomm/core/backends/dsp_backend.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <thread>  // NOLINT(build/c++11)
#include <vector>

#include "DSP/QnnDspBackend.h"  // from @qairt
#include "DSP/QnnDspDevice.h"  // from @qairt
#include "DSP/QnnDspGraph.h"  // from @qairt
#include "DSP/QnnDspPerfInfrastructure.h"  // from @qairt
#include "DSP/QnnDspProperty.h"  // from @qairt
#include "QnnBackend.h"  // from @qairt
#include "QnnCommon.h"  // from @qairt
#include "QnnDevice.h"  // from @qairt
#include "QnnGraph.h"  // from @qairt
#include "QnnInterface.h"  // from @qairt
#include "QnnProperty.h"  // from @qairt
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

constexpr auto kDefaultSocInfo = FindSocInfo("SM8750");
static_assert(kDefaultSocInfo.has_value());

// DSP PERF CONTROL /////////////////////////////////////////////////////////
QnnDevice_GetInfrastructureFn_t real_device_get_infrastructure = nullptr;
absl::NoDestructor<std::vector<QnnDspPerfInfrastructure_PowerConfig_t>>
    captured_configs;
std::atomic<int> set_power_config_call_count{0};

struct BackendCreateCall {
  std::vector<QnnDspBackend_CustomConfig_t> custom_configs;
};

BackendCreateCall& GetBackendCreateCall() {
  static absl::NoDestructor<BackendCreateCall> call;
  return *call;
}

bool& GetDspUnsignedPdSupported() {
  static bool supported = false;
  return supported;
}

// Mock Functions
Qnn_ErrorHandle_t MockSetPowerConfig(
    uint32_t power_config_id,
    const QnnDspPerfInfrastructure_PowerConfig_t** power_configs) {
  if (power_configs) {
    captured_configs->clear();
    for (size_t i = 0; power_configs[i] != nullptr; ++i) {
      captured_configs->emplace_back(*power_configs[i]);
    }
  }
  set_power_config_call_count.fetch_add(1, std::memory_order_acq_rel);
  return QNN_SUCCESS;
}

Qnn_ErrorHandle_t MockDeviceGetInfrastructure(
    const QnnDevice_Infrastructure_t* infra) {
  if (!real_device_get_infrastructure) {
    return QNN_COMMON_ERROR_GENERAL;
  }

  auto res = real_device_get_infrastructure(infra);
  if (res != QNN_SUCCESS) {
    return res;
  }

  (*infra)->setPowerConfig = MockSetPowerConfig;

  return QNN_SUCCESS;
}

Qnn_ErrorHandle_t MockBackendCreate(Qnn_LogHandle_t,
                                    const QnnBackend_Config_t** configs,
                                    Qnn_BackendHandle_t* backend) {
  auto& backend_create_call = GetBackendCreateCall();
  backend_create_call.custom_configs.clear();
  if (configs != nullptr) {
    for (size_t i = 0; configs[i] != nullptr; ++i) {
      if (configs[i]->option == QNN_BACKEND_CONFIG_OPTION_CUSTOM &&
          configs[i]->customConfig != nullptr) {
        backend_create_call.custom_configs.emplace_back(
            *static_cast<const QnnDspBackend_CustomConfig_t*>(
                configs[i]->customConfig));
      }
    }
  }
  static int fake_backend_handle{};
  *backend = &fake_backend_handle;
  return QNN_SUCCESS;
}

Qnn_ErrorHandle_t MockBackendFree(Qnn_BackendHandle_t) { return QNN_SUCCESS; }

Qnn_ErrorHandle_t MockPropertyHasCapability(QnnProperty_Key_t key) {
  return key == QNN_PROPERTY_CUSTOM_DSP_UNSIGNED_PD_SUPPORT &&
                 GetDspUnsignedPdSupported()
             ? QNN_PROPERTY_SUPPORTED
             : QNN_PROPERTY_NOT_SUPPORTED;
}

struct DspPerfParams {
  DspPerformanceMode mode;
  uint32_t expected_sleep;
  QnnDspPerfInfrastructure_VoltageCorner_t expected_min_voltage;
  QnnDspPerfInfrastructure_VoltageCorner_t expected_target_voltage;
  QnnDspPerfInfrastructure_VoltageCorner_t expected_max_voltage;
};

bool LastVoteIsUpVoteTo(QnnDspPerfInfrastructure_VoltageCorner_t corner) {
  const auto& configs = *captured_configs;
  bool power_mode_ok = false;
  bool target_ok = false;
  for (const auto& cfg : configs) {
    const bool is_power_mode =
        cfg.config ==
        QNN_DSP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_POWER_MODE;
    const bool is_corner =
        cfg.config ==
        QNN_DSP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_VOLTAGE_CORNER;
    if (is_power_mode) {
      power_mode_ok = cfg.dcvsPowerModeConfig ==
                      QNN_DSP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE;
    }
    if (is_corner && cfg.dcvsVoltageCornerTargetConfig == corner) {
      target_ok = true;
    }
  }
  return power_mode_ok && target_ok;
}

bool LastVoteIsDownVote() {
  const auto& configs = *captured_configs;
  for (const auto& cfg : configs) {
    if (cfg.config ==
            QNN_DSP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_POWER_MODE &&
        cfg.dcvsPowerModeConfig ==
            QNN_DSP_PERF_INFRASTRUCTURE_POWERMODE_POWER_SAVER_MODE) {
      return true;
    }
  }
  return false;
}

class DspBackendPerfParamTest : public testing::TestWithParam<DspPerfParams> {
 public:
  void SetUp() override {
    captured_configs->clear();
    set_power_config_call_count.store(0, std::memory_order_release);
    handle_ = CreateDLHandle(DspBackend::GetLibraryName());
    if (!handle_) GTEST_SKIP();

    auto* qnn_api =
        ResolveQnnApi(handle_.get(), DspBackend::GetExpectedBackendVersion());
    ASSERT_TRUE(qnn_api);

    qnn_api_copy_ = *qnn_api;

    real_device_get_infrastructure = qnn_api_copy_.deviceGetInfrastructure;
    qnn_api_copy_.deviceGetInfrastructure = MockDeviceGetInfrastructure;
  }

  void TearDown() override { real_device_get_infrastructure = nullptr; }

 protected:
  DLHandle handle_;
  QNN_INTERFACE_VER_TYPE qnn_api_copy_{};
};

TEST_P(DspBackendPerfParamTest, DISABLED_InitWithPerfMode) {
  const auto& params = GetParam();

  Options options;
  options.SetDspPerformanceMode(params.mode);
  DspBackend backend(&qnn_api_copy_);

  EXPECT_TRUE(backend.Init(options, std::nullopt));

  const auto& configs = *captured_configs;
  ASSERT_FALSE(configs.empty());
  ASSERT_EQ(configs.size(), 6);

  EXPECT_EQ(configs[0].config,
            QNN_DSP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_SLEEP_LATENCY);
  EXPECT_EQ(configs[0].sleepLatencyConfig, params.expected_sleep);
  EXPECT_EQ(configs[1].config,
            QNN_DSP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_VOLTAGE_CORNER);
  EXPECT_EQ(configs[1].dcvsVoltageCornerMinConfig, params.expected_min_voltage);
  EXPECT_EQ(configs[2].config,
            QNN_DSP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_VOLTAGE_CORNER);
  EXPECT_EQ(configs[2].dcvsVoltageCornerTargetConfig,
            params.expected_target_voltage);
  EXPECT_EQ(configs[3].config,
            QNN_DSP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_VOLTAGE_CORNER);
  EXPECT_EQ(configs[3].dcvsVoltageCornerMaxConfig, params.expected_max_voltage);
  EXPECT_EQ(configs[4].config,
            QNN_DSP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_ENABLE);
  EXPECT_EQ(configs[4].dcvsEnableConfig, PowerConfig::kDcvsDisable);
  EXPECT_EQ(configs[5].config,
            QNN_DSP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_POWER_MODE);
  EXPECT_EQ(configs[5].dcvsPowerModeConfig,
            QNN_DSP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE);
}

INSTANTIATE_TEST_SUITE_P(
    DspBackendPerfTests, DspBackendPerfParamTest,
    testing::Values(
        DspPerfParams{DspPerformanceMode::kBurst, PowerConfig::kSleepMinLatency,
                      DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER,
                      DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER,
                      DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER},
        DspPerfParams{DspPerformanceMode::kSustainedHighPerformance,
                      PowerConfig::kSleepLowLatency, DCVS_VOLTAGE_VCORNER_TURBO,
                      DCVS_VOLTAGE_VCORNER_TURBO,
                      DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER},
        DspPerfParams{DspPerformanceMode::kHighPerformance,
                      PowerConfig::kSleepLowLatency, DCVS_VOLTAGE_VCORNER_TURBO,
                      DCVS_VOLTAGE_VCORNER_TURBO,
                      DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER},
        DspPerfParams{DspPerformanceMode::kPowerSaver,
                      PowerConfig::kSleepMediumLatency,
                      DCVS_VOLTAGE_VCORNER_SVS, DCVS_VOLTAGE_VCORNER_SVS,
                      DCVS_VOLTAGE_VCORNER_SVS},
        DspPerfParams{DspPerformanceMode::kLowPowerSaver,
                      PowerConfig::kSleepMediumLatency,
                      DCVS_VOLTAGE_VCORNER_SVS2, DCVS_VOLTAGE_VCORNER_SVS2,
                      DCVS_VOLTAGE_VCORNER_SVS2},
        DspPerfParams{
            DspPerformanceMode::kHighPowerSaver,
            PowerConfig::kSleepMediumLatency, DCVS_VOLTAGE_VCORNER_SVS_PLUS,
            DCVS_VOLTAGE_VCORNER_SVS_PLUS, DCVS_VOLTAGE_VCORNER_SVS_PLUS},
        DspPerfParams{DspPerformanceMode::kLowBalanced,
                      PowerConfig::kSleepMediumLatency,
                      DCVS_VOLTAGE_VCORNER_NOM, DCVS_VOLTAGE_VCORNER_NOM,
                      DCVS_VOLTAGE_VCORNER_NOM},
        DspPerfParams{
            DspPerformanceMode::kBalanced, PowerConfig::kSleepMediumLatency,
            DCVS_VOLTAGE_VCORNER_NOM_PLUS, DCVS_VOLTAGE_VCORNER_NOM_PLUS,
            DCVS_VOLTAGE_VCORNER_NOM_PLUS}));

// DSP BACKEND /////////////////////////////////////////////////////////
class DspBackendTest : public testing::Test {
 public:
  void SetUp() override {
    handle_ = CreateDLHandle(DspBackend::GetLibraryName());
    if (!handle_) GTEST_SKIP();

    auto* qnn_api =
        ResolveQnnApi(handle_.get(), DspBackend::GetExpectedBackendVersion());
    ASSERT_TRUE(qnn_api);
    backend_ = std::make_unique<DspBackend>(qnn_api);
  }

  DLHandle handle_;
  std::unique_ptr<DspBackend> backend_;
};

TEST_F(DspBackendTest, DISABLED_InitializeWithLogLevelOffTest) {
  Options options;
  options.SetLogLevel(LogLevel::kOff);

  ASSERT_TRUE(backend_->Init(options, kDefaultSocInfo));
  ASSERT_FALSE(backend_->GetDeviceHandle());

  ASSERT_TRUE(backend_->GetBackendHandle());
  ASSERT_FALSE(backend_->GetLogHandle());
  EXPECT_EQ(backend_->GetSocInfo().soc_model, kDefaultSocInfo->soc_model);
}

TEST_F(DspBackendTest, DISABLED_InitializeWithLogLevelVerboseTest) {
  Options options;
  options.SetLogLevel(LogLevel::kVerbose);

  ASSERT_TRUE(backend_->Init(options, kDefaultSocInfo));
  ASSERT_FALSE(backend_->GetDeviceHandle());

  ASSERT_TRUE(backend_->GetBackendHandle());
  ASSERT_TRUE(backend_->GetLogHandle());
  EXPECT_EQ(backend_->GetSocInfo().soc_model, kDefaultSocInfo->soc_model);
}

TEST(DspBackendInitTest, DefaultUnsignedPdHasNoBackendConfig) {
  GetBackendCreateCall().custom_configs.clear();
  QNN_INTERFACE_VER_TYPE api{};
  api.backendCreate = MockBackendCreate;
  api.backendFree = MockBackendFree;

  Options options;
  options.SetLogLevel(LogLevel::kOff);
  DspBackend backend(&api);
  ASSERT_TRUE(backend.Init(options, std::nullopt));
  EXPECT_TRUE(GetBackendCreateCall().custom_configs.empty());
}

TEST(DspBackendInitTest, SignedPdAddsSignedProcessDomainConfig) {
  GetBackendCreateCall().custom_configs.clear();
  QNN_INTERFACE_VER_TYPE api{};
  api.backendCreate = MockBackendCreate;
  api.backendFree = MockBackendFree;

  Options options;
  options.SetLogLevel(LogLevel::kOff);
  options.SetDspPdSession(DspPdSession::kSigned);
  DspBackend backend(&api);
  ASSERT_TRUE(backend.Init(options, std::nullopt));

  ASSERT_EQ(GetBackendCreateCall().custom_configs.size(), 1);
  const auto& config = GetBackendCreateCall().custom_configs.front();
  EXPECT_EQ(config.option,
            QNN_DSP_BACKEND_CONFIG_OPTION_USE_SIGNED_PROCESS_DOMAIN);
  EXPECT_TRUE(config.useSignedProcessDomain);
}

TEST(DspBackendInitTest, AdaptivePdUsesUnsignedWhenSupported) {
  GetBackendCreateCall().custom_configs.clear();
  GetDspUnsignedPdSupported() = true;
  QNN_INTERFACE_VER_TYPE api{};
  api.backendCreate = MockBackendCreate;
  api.backendFree = MockBackendFree;
  api.propertyHasCapability = MockPropertyHasCapability;

  Options options;
  options.SetLogLevel(LogLevel::kOff);
  options.SetDspPdSession(DspPdSession::kAdaptive);
  DspBackend backend(&api);
  ASSERT_TRUE(backend.Init(options, std::nullopt));
  EXPECT_TRUE(GetBackendCreateCall().custom_configs.empty());
}

TEST(DspBackendInitTest, AdaptivePdUsesSignedWhenUnsignedUnsupported) {
  GetBackendCreateCall().custom_configs.clear();
  GetDspUnsignedPdSupported() = false;
  QNN_INTERFACE_VER_TYPE api{};
  api.backendCreate = MockBackendCreate;
  api.backendFree = MockBackendFree;
  api.propertyHasCapability = MockPropertyHasCapability;

  Options options;
  options.SetLogLevel(LogLevel::kOff);
  options.SetDspPdSession(DspPdSession::kAdaptive);
  DspBackend backend(&api);
  ASSERT_TRUE(backend.Init(options, std::nullopt));

  ASSERT_EQ(GetBackendCreateCall().custom_configs.size(), 1);
  EXPECT_EQ(GetBackendCreateCall().custom_configs.front().option,
            QNN_DSP_BACKEND_CONFIG_OPTION_USE_SIGNED_PROCESS_DOMAIN);
}

TEST(DspBackendInitTest, AdaptivePdUsesSignedWithoutCapabilityQuery) {
  GetBackendCreateCall().custom_configs.clear();
  QNN_INTERFACE_VER_TYPE api{};
  api.backendCreate = MockBackendCreate;
  api.backendFree = MockBackendFree;

  Options options;
  options.SetLogLevel(LogLevel::kOff);
  options.SetDspPdSession(DspPdSession::kAdaptive);
  DspBackend backend(&api);
  ASSERT_TRUE(backend.Init(options, std::nullopt));

  ASSERT_EQ(GetBackendCreateCall().custom_configs.size(), 1);
  EXPECT_EQ(GetBackendCreateCall().custom_configs.front().option,
            QNN_DSP_BACKEND_CONFIG_OPTION_USE_SIGNED_PROCESS_DOMAIN);
}

// BUILDGRAPHCONFIGS //////////////////////////////////////////////////////////
TEST(DspBackendGraphConfigTest, DspEncodingMapsToGraphConfig) {
  QNN_INTERFACE_VER_TYPE api{};
  DspBackend backend(&api);

  Options options;
  auto config_builder = backend.BuildGraphConfigs(options, "graph");
  auto configs = config_builder.GetNullTerminatedConfigs();

  ASSERT_EQ(configs.size(), 2u);
  ASSERT_NE(configs[0], nullptr);
  EXPECT_EQ(configs[1], nullptr);
  EXPECT_EQ(configs[0]->option, QNN_GRAPH_CONFIG_OPTION_CUSTOM);

  auto* custom_config =
      static_cast<QnnDspGraph_CustomConfig_t*>(configs[0]->customConfig);
  ASSERT_NE(custom_config, nullptr);
  EXPECT_EQ(custom_config->option, QNN_DSP_GRAPH_CONFIG_OPTION_ENCODING);
  EXPECT_EQ(custom_config->encoding, QNN_DSP_GRAPH_ENCODING_STATIC);

  options.SetDspEncoding(DspEncoding::kDynamic);
  config_builder = backend.BuildGraphConfigs(options, "graph");
  configs = config_builder.GetNullTerminatedConfigs();

  ASSERT_EQ(configs.size(), 2u);
  ASSERT_NE(configs[0], nullptr);
  EXPECT_EQ(configs[1], nullptr);
  custom_config =
      static_cast<QnnDspGraph_CustomConfig_t*>(configs[0]->customConfig);
  ASSERT_NE(custom_config, nullptr);
  EXPECT_EQ(custom_config->option, QNN_DSP_GRAPH_CONFIG_OPTION_ENCODING);
  EXPECT_EQ(custom_config->encoding, QNN_DSP_GRAPH_ENCODING_DYNAMIC);
}

// SETPERFORMANCEMODE /////////////////////////////////////////////////////////
TEST_P(DspBackendPerfParamTest, ManualSameModeSkipsRevote) {
  const auto& params = GetParam();
  Options options;
  options.SetDspPerformanceMode(params.mode);
  options.SetDspPerfCtrlMode(DspPerfCtrlMode::kManual);
  DspBackend backend(&qnn_api_copy_);

  ASSERT_TRUE(backend.Init(options, std::nullopt));
  const int calls_after_init =
      set_power_config_call_count.load(std::memory_order_acquire);

  EXPECT_TRUE(backend.SetPerformanceMode(options));
  EXPECT_EQ(set_power_config_call_count.load(std::memory_order_acquire),
            calls_after_init);
}

TEST_P(DspBackendPerfParamTest, AutoSchedulesVotePerInference) {
  const auto& params = GetParam();
  Options options;
  options.SetDspPerformanceMode(params.mode);
  options.SetDspPerfCtrlMode(DspPerfCtrlMode::kAuto);
  DspBackend backend(&qnn_api_copy_);

  ASSERT_TRUE(backend.Init(options, std::nullopt));

  const int calls_after_init =
      set_power_config_call_count.load(std::memory_order_acquire);
  EXPECT_TRUE(backend.SetPerformanceMode(options));
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  EXPECT_EQ(set_power_config_call_count.load(std::memory_order_acquire),
            calls_after_init);

  backend.ScheduleUpVote();
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  EXPECT_EQ(set_power_config_call_count.load(std::memory_order_acquire),
            calls_after_init + 1);
  EXPECT_TRUE(LastVoteIsUpVoteTo(params.expected_target_voltage));
}

class DspBackendPerfTest : public testing::Test {
 public:
  void SetUp() override {
    captured_configs->clear();
    set_power_config_call_count.store(0, std::memory_order_release);
    handle_ = CreateDLHandle(DspBackend::GetLibraryName());
    if (!handle_) GTEST_SKIP();

    auto* qnn_api =
        ResolveQnnApi(handle_.get(), DspBackend::GetExpectedBackendVersion());
    ASSERT_TRUE(qnn_api);

    qnn_api_copy_ = *qnn_api;
    real_device_get_infrastructure = qnn_api_copy_.deviceGetInfrastructure;
    qnn_api_copy_.deviceGetInfrastructure = MockDeviceGetInfrastructure;
  }

  void TearDown() override { real_device_get_infrastructure = nullptr; }

 protected:
  DLHandle handle_;
  QNN_INTERFACE_VER_TYPE qnn_api_copy_{};
};

TEST_F(DspBackendPerfTest, ManualModeChangeRevotes) {
  Options options;
  options.SetDspPerformanceMode(DspPerformanceMode::kPowerSaver);
  options.SetDspPerfCtrlMode(DspPerfCtrlMode::kManual);
  DspBackend backend(&qnn_api_copy_);

  ASSERT_TRUE(backend.Init(options, std::nullopt));
  const int calls_after_init =
      set_power_config_call_count.load(std::memory_order_acquire);

  options.SetDspPerformanceMode(DspPerformanceMode::kBurst);
  EXPECT_TRUE(backend.SetPerformanceMode(options));
  EXPECT_GT(set_power_config_call_count.load(std::memory_order_acquire),
            calls_after_init);
  EXPECT_TRUE(LastVoteIsUpVoteTo(DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER));
}

TEST_F(DspBackendPerfTest, DefaultModeSchedulesDownvote) {
  Options options;
  options.SetDspPerformanceMode(DspPerformanceMode::kBurst);
  options.SetDspPerfCtrlMode(DspPerfCtrlMode::kManual);
  DspBackend backend(&qnn_api_copy_);

  ASSERT_TRUE(backend.Init(options, std::nullopt));
  const int calls_after_init =
      set_power_config_call_count.load(std::memory_order_acquire);

  Options default_options;  // kDefault
  EXPECT_TRUE(backend.SetPerformanceMode(default_options));
  EXPECT_GT(set_power_config_call_count.load(std::memory_order_acquire),
            calls_after_init);
  EXPECT_TRUE(LastVoteIsDownVote());
}

TEST_F(DspBackendPerfTest, AutoDefaultModeSchedulesDownvote) {
  Options options;
  options.SetDspPerformanceMode(DspPerformanceMode::kBurst);
  options.SetDspPerfCtrlMode(DspPerfCtrlMode::kAuto);
  DspBackend backend(&qnn_api_copy_);

  ASSERT_TRUE(backend.Init(options, std::nullopt));
  backend.ScheduleUpVote();
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  const int calls_after_upvote =
      set_power_config_call_count.load(std::memory_order_acquire);

  Options default_options;
  default_options.SetDspPerfCtrlMode(DspPerfCtrlMode::kAuto);
  EXPECT_TRUE(backend.SetPerformanceMode(default_options));
  std::this_thread::sleep_for(std::chrono::milliseconds(400));
  EXPECT_GT(set_power_config_call_count.load(std::memory_order_acquire),
            calls_after_upvote);
  EXPECT_TRUE(LastVoteIsDownVote());
}

TEST_F(DspBackendPerfTest, ManualBurstDefaultBurstRevotes) {
  Options options;
  options.SetDspPerformanceMode(DspPerformanceMode::kBurst);
  options.SetDspPerfCtrlMode(DspPerfCtrlMode::kManual);
  DspBackend backend(&qnn_api_copy_);

  ASSERT_TRUE(backend.Init(options, std::nullopt));

  Options default_options;
  default_options.SetDspPerfCtrlMode(DspPerfCtrlMode::kManual);
  EXPECT_TRUE(backend.SetPerformanceMode(default_options));
  const int calls_after_downvote =
      set_power_config_call_count.load(std::memory_order_acquire);
  EXPECT_TRUE(LastVoteIsDownVote());

  EXPECT_TRUE(backend.SetPerformanceMode(options));
  EXPECT_GT(set_power_config_call_count.load(std::memory_order_acquire),
            calls_after_downvote);
  EXPECT_TRUE(LastVoteIsUpVoteTo(DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER));
}

TEST_F(DspBackendPerfTest, AutoSchedulesUpAndDownVotes) {
  Options options;
  options.SetDspPerformanceMode(DspPerformanceMode::kPowerSaver);
  options.SetDspPerfCtrlMode(DspPerfCtrlMode::kAuto);
  DspBackend backend(&qnn_api_copy_);

  ASSERT_TRUE(backend.Init(options, std::nullopt));
  const int calls_after_init =
      set_power_config_call_count.load(std::memory_order_acquire);

  backend.ScheduleUpVote();
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  const int calls_after_upvote =
      set_power_config_call_count.load(std::memory_order_acquire);
  EXPECT_GT(calls_after_upvote, calls_after_init);
  EXPECT_TRUE(LastVoteIsUpVoteTo(DCVS_VOLTAGE_VCORNER_SVS));

  backend.ScheduleDownVote();
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  EXPECT_GT(set_power_config_call_count.load(std::memory_order_acquire),
            calls_after_upvote);
  EXPECT_TRUE(LastVoteIsDownVote());
}

// Thread-safe fake DSP infrastructure for host-runnable concurrency tests
// (independent of dynamic libQnnDsp.so availability).
struct FakeDspPerfState {
  bool HasUpVote() const ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex) {
    return upvote_calls >= 1;
  }

  absl::Mutex mutex;
  int create_calls ABSL_GUARDED_BY(mutex) = 0;
  int destroy_calls ABSL_GUARDED_BY(mutex) = 0;
  int upvote_calls ABSL_GUARDED_BY(mutex) = 0;
  int downvote_calls ABSL_GUARDED_BY(mutex) = 0;
  bool last_is_downvote ABSL_GUARDED_BY(mutex) = false;
  QnnDspPerfInfrastructure_VoltageCorner_t last_target_corner
      ABSL_GUARDED_BY(mutex) = DCVS_VOLTAGE_CORNER_DISABLE;
  struct _QnnDevice_Infrastructure_t infra{};
};

FakeDspPerfState*& ActiveFakeDspPerfState() {
  static FakeDspPerfState* state = nullptr;
  return state;
}

Qnn_ErrorHandle_t FakeDspCreatePowerConfigId(uint32_t* power_config_id) {
  auto* state = ActiveFakeDspPerfState();
  absl::MutexLock lock(state->mutex);
  ++state->create_calls;
  *power_config_id = 77;
  return QNN_SUCCESS;
}

Qnn_ErrorHandle_t FakeDspDestroyPowerConfigId(uint32_t) {
  auto* state = ActiveFakeDspPerfState();
  absl::MutexLock lock(state->mutex);
  ++state->destroy_calls;
  return QNN_SUCCESS;
}

Qnn_ErrorHandle_t FakeDspSetPowerConfig(
    uint32_t, const QnnDspPerfInfrastructure_PowerConfig_t** power_configs) {
  auto* state = ActiveFakeDspPerfState();
  absl::MutexLock lock(state->mutex);
  bool saw_power_mode = false;
  bool is_downvote = false;
  if (power_configs != nullptr) {
    for (size_t i = 0; power_configs[i] != nullptr; ++i) {
      constexpr auto kVoltageCornerConfig =
          QNN_DSP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_VOLTAGE_CORNER;
      const auto cfg = power_configs[i]->config;
      if (cfg == kVoltageCornerConfig) {
        // Index 2 is the target corner in DspPerfControl::SetPowerConfigs.
        if (i == 2) {
          state->last_target_corner =
              power_configs[i]->dcvsVoltageCornerTargetConfig;
        }
      } else if (
          cfg ==
          QNN_DSP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_POWER_MODE) {
        saw_power_mode = true;
        is_downvote = power_configs[i]->dcvsPowerModeConfig ==
                      QNN_DSP_PERF_INFRASTRUCTURE_POWERMODE_POWER_SAVER_MODE;
      }
    }
  }
  if (saw_power_mode) {
    state->last_is_downvote = is_downvote;
    if (is_downvote) {
      ++state->downvote_calls;
    } else {
      ++state->upvote_calls;
    }
  }
  return QNN_SUCCESS;
}

Qnn_ErrorHandle_t FakeDspGetInfrastructure(
    const QnnDevice_Infrastructure_t* infra) {
  *const_cast<QnnDevice_Infrastructure_t*>(infra) =
      &ActiveFakeDspPerfState()->infra;
  return QNN_SUCCESS;
}

struct ScopedFakeDspPerfState {
  explicit ScopedFakeDspPerfState(QNN_INTERFACE_VER_TYPE& api) {
    state.infra.createPowerConfigId = FakeDspCreatePowerConfigId;
    state.infra.destroyPowerConfigId = FakeDspDestroyPowerConfigId;
    state.infra.setPowerConfig = FakeDspSetPowerConfig;
    ActiveFakeDspPerfState() = &state;

    api.backendCreate = MockBackendCreate;
    api.backendFree = MockBackendFree;
    api.deviceGetInfrastructure = FakeDspGetInfrastructure;
  }

  ~ScopedFakeDspPerfState() { ActiveFakeDspPerfState() = nullptr; }

  FakeDspPerfState state;
};

TEST(DspBackendConcurrencyTest,
     AutoToManualCancelsPendingDownvoteAndAppliesManualUpVote) {
  QNN_INTERFACE_VER_TYPE api{};
  ScopedFakeDspPerfState fake(api);

  Options auto_burst;
  auto_burst.SetLogLevel(LogLevel::kOff);
  auto_burst.SetDspPerformanceMode(DspPerformanceMode::kBurst);
  auto_burst.SetDspPerfCtrlMode(DspPerfCtrlMode::kAuto);

  DspBackend backend(&api);
  ASSERT_TRUE(backend.Init(auto_burst, std::nullopt));

  backend.ScheduleUpVote();
  {
    absl::MutexLock lock(fake.state.mutex);
    ASSERT_TRUE(fake.state.mutex.AwaitWithTimeout(
        absl::Condition(&fake.state, &FakeDspPerfState::HasUpVote),
        absl::Seconds(2)));
  }

  backend.ScheduleDownVote();  // Debounced 300ms in burst mode.

  Options manual_burst = auto_burst;
  manual_burst.SetDspPerfCtrlMode(DspPerfCtrlMode::kManual);
  EXPECT_TRUE(backend.SetPerformanceMode(manual_burst));

  std::this_thread::sleep_for(std::chrono::milliseconds(400));
  absl::MutexLock lock(fake.state.mutex);
  EXPECT_EQ(fake.state.downvote_calls, 0);
  EXPECT_GE(fake.state.upvote_calls, 2);
  EXPECT_FALSE(fake.state.last_is_downvote);
  EXPECT_EQ(fake.state.last_target_corner,
            DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER);
}

TEST(DspBackendConcurrencyTest, ConcurrentSetPerformanceModeAndVotingThread) {
  QNN_INTERFACE_VER_TYPE api{};
  ScopedFakeDspPerfState fake(api);

  {
    Options init_options;
    init_options.SetLogLevel(LogLevel::kOff);
    init_options.SetDspPerformanceMode(DspPerformanceMode::kPowerSaver);
    init_options.SetDspPerfCtrlMode(DspPerfCtrlMode::kAuto);

    DspBackend backend(&api);
    ASSERT_TRUE(backend.Init(init_options, std::nullopt));

    std::atomic<bool> stop{false};
    std::thread voter([&]() {
      while (!stop.load(std::memory_order_acquire)) {
        backend.ScheduleUpVote();
        backend.ScheduleDownVote();
        std::this_thread::yield();
      }
    });

    std::thread reconfigurer([&]() {
      const DspPerformanceMode modes[] = {
          DspPerformanceMode::kPowerSaver,
          DspPerformanceMode::kBalanced,
          DspPerformanceMode::kBurst,
          DspPerformanceMode::kDefault,
      };
      for (int i = 0; i < 40; ++i) {
        Options opt;
        opt.SetDspPerformanceMode(modes[i % 4]);
        opt.SetDspPerfCtrlMode((i % 2 == 0) ? DspPerfCtrlMode::kAuto
                                            : DspPerfCtrlMode::kManual);
        EXPECT_TRUE(backend.SetPerformanceMode(opt));
      }
    });

    reconfigurer.join();
    stop.store(true, std::memory_order_release);
    voter.join();

    Options final_manual_burst;
    final_manual_burst.SetDspPerformanceMode(DspPerformanceMode::kBurst);
    final_manual_burst.SetDspPerfCtrlMode(DspPerfCtrlMode::kManual);
    ASSERT_TRUE(backend.SetPerformanceMode(final_manual_burst));

    absl::MutexLock lock(fake.state.mutex);
    EXPECT_FALSE(fake.state.last_is_downvote);
    EXPECT_EQ(fake.state.last_target_corner,
              DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER);
  }

  absl::MutexLock lock(fake.state.mutex);
  EXPECT_EQ(fake.state.destroy_calls, 1);
  EXPECT_TRUE(fake.state.last_is_downvote);
}

}  // namespace
}  // namespace qnn
