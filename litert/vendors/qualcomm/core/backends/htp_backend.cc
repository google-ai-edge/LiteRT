// Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "litert/vendors/qualcomm/core/backends/htp_backend.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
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
#include "QnnCommon.h"  // from @qairt
#include "QnnDevice.h"  // from @qairt
#include "QnnGraph.h"  // from @qairt
#include "QnnInterface.h"  // from @qairt
#include "QnnProperty.h"  // from @qairt
#include "QnnTypes.h"  // from @qairt
#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/vendors/qualcomm/core/backends/backend_utils.h"
#include "litert/vendors/qualcomm/core/backends/graph_config_builder.h"
#include "litert/vendors/qualcomm/core/backends/qnn_backend.h"
#include "litert/vendors/qualcomm/core/common.h"
#include "litert/vendors/qualcomm/core/schema/soc_table.h"
#include "litert/vendors/qualcomm/core/utils/log.h"

namespace qnn {

namespace {

float GetOptimizationValue(OptimizationLevel level) {
  // Default optimization level value is 2
  switch (level) {
    case OptimizationLevel::kHtpOptimizeForInference:
      return 2.0f;
    case OptimizationLevel::kHtpOptimizeForPrepare:
      return 1.0f;
    case OptimizationLevel::kHtpOptimizeForInferenceO3:
      return 3.0f;
    default:
      return 2.0f;
  }
}

}  // namespace

// HTP PERF CONTROL /////////////////////////////////////////////////////////
class HtpBackend::HtpPerfControl {
 public:
  explicit HtpPerfControl(const QNN_INTERFACE_VER_TYPE* api,
                          std::uint32_t device_id)
      : api_(api), device_id_(device_id) {}

  ~HtpPerfControl() {
    std::unique_ptr<VotingThread> voting_thread;
    {
      absl::MutexLock lock(mutex_);
      voting_thread = std::move(voting_thread_);
    }
    // Join and destroy VotingThread outside mutex_ so any in-flight callback
    // can acquire mutex_ and finish without deadlocking.
    voting_thread.reset();
    {
      absl::MutexLock lock(mutex_);
      DownVoteLocked();
      if (htp_perf_infra_ != nullptr && power_config_id_ != 0) {
        htp_perf_infra_->perfInfra.destroyPowerConfigId(power_config_id_);
      }
    }
  }

  bool Init(HtpPerformanceMode performance_mode,
            HtpPerfCtrlMode perf_ctrl_mode = HtpPerfCtrlMode::kManual) {
    absl::MutexLock lock(mutex_);
    return InitLocked(performance_mode, perf_ctrl_mode);
  }

  bool SetRpcPolling(HtpPerformanceMode performance_mode) {
    absl::MutexLock lock(mutex_);
    return SetRpcPollingLocked(performance_mode);
  }

  void UpVote() {
    absl::MutexLock lock(mutex_);
    UpVoteLocked();
  }

  void DownVote() {
    absl::MutexLock lock(mutex_);
    DownVoteLocked();
  }

  void ScheduleUpVote() {
    absl::MutexLock lock(mutex_);
    EnsureVotingThreadLocked();
    voting_thread_->Enqueue(VotingThread::VoteType::kUpVote);
  }

  // Debounce the downvote only for burst/sustained modes to avoid thrashing
  // the high-perf vote between back-to-back inferences.
  void ScheduleDownVote() {
    absl::MutexLock lock(mutex_);
    ScheduleDownVoteLocked();
  }

  bool SetPerfModeAndApplyIfManual(const Options& options) {
    absl::MutexLock lock(mutex_);
    const auto new_mode = options.GetHtpPerformanceMode();
    const auto new_ctrl_mode = options.GetHtpPerfCtrlMode();
    if (new_mode == current_mode_ && new_ctrl_mode == current_ctrl_mode_) {
      QNN_LOG_DEBUG("SetPerfModeAndApplyIfManual: Perf mode doesn't change.");
      return true;
    }
    if (new_mode == HtpPerformanceMode::kDefault) {
      if (htp_perf_infra_ != nullptr) {
        InitDownVotePowerConfigs(HtpPerformanceMode::kDefault);
        if (new_ctrl_mode == HtpPerfCtrlMode::kManual) {
          if (voting_thread_) {
            voting_thread_->CancelPending();
          }
          current_mode_ = HtpPerformanceMode::kDefault;
          current_ctrl_mode_ = new_ctrl_mode;
          DownVoteLocked();
        } else {
          ScheduleDownVoteLocked();
          current_mode_ = HtpPerformanceMode::kDefault;
          current_ctrl_mode_ = new_ctrl_mode;
        }
      } else {
        current_mode_ = HtpPerformanceMode::kDefault;
        current_ctrl_mode_ = new_ctrl_mode;
      }
      return true;
    }
    if (new_mode != current_mode_) {
      QNN_LOG_DEBUG("SetPerfModeAndApplyIfManual: Init new mode.");
      if (!InitLocked(new_mode, current_ctrl_mode_)) return false;
      // TODO(jiunkaiy): Enable RPC polling only on SoCs v69 and later. For now,
      // rely on the QAIRT SDK to disable it on unsupported platforms.
      if (!SetRpcPollingLocked(new_mode)) {
        QNN_LOG_ERROR(
            "Failed to set RPC polling in SetPerfModeAndApplyIfManual.");
        return false;
      }
    }
    current_ctrl_mode_ = new_ctrl_mode;
    if (new_ctrl_mode == HtpPerfCtrlMode::kManual) {
      QNN_LOG_DEBUG("SetPerfModeAndApplyIfManual: Work for kManual.");
      if (voting_thread_) {
        voting_thread_->CancelPending();
      }
      UpVoteLocked();
    } else {
      QNN_LOG_DEBUG("SetPerfModeAndApplyIfManual: Ignore due to kAuto.");
    }
    return true;
  }

 private:
  bool InitLocked(HtpPerformanceMode performance_mode,
                  HtpPerfCtrlMode perf_ctrl_mode)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_) {
    Qnn_ErrorHandle_t error = QNN_SUCCESS;

    // Acquire infra & power-config id once, then reuse across mode changes.
    if (htp_perf_infra_ == nullptr) {
      if (error = api_->deviceGetInfrastructure(&htp_perf_infra_);
          error != QNN_SUCCESS) {
        QNN_LOG_ERROR(
            "HTP backend unable to create device infrastructure. Error %d",
            QNN_GET_ERROR_CODE(error));
        return false;
      }

      if (htp_perf_infra_ == nullptr) {
        QNN_LOG_ERROR(
            "HTP backend failed to create device infrastructure but reported "
            "no error.");
        return false;
      }

      if (htp_perf_infra_->infraType !=
          QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF) {
        QNN_LOG_ERROR("HTP infra type = %d, which is not perf infra type.",
                      htp_perf_infra_->infraType);
        return false;
      }
    }

    if (power_config_id_ == 0) {
      if (error = htp_perf_infra_->perfInfra.createPowerConfigId(
              device_id_, /*core_id=*/0, &power_config_id_);
          error != QNN_SUCCESS) {
        QNN_LOG_ERROR("HTP backend unable to create power config. Error %d",
                      QNN_GET_ERROR_CODE(error));
        return false;
      }
    }

    // Rebuild the power configurations for the requested mode. Both are needed:
    // 1. UpVote config: for entering performance mode.
    // 2. DownVote config: for resetting/cleanup.
    InitUpVotePowerConfigs(performance_mode);
    InitDownVotePowerConfigs(performance_mode);
    current_mode_ = performance_mode;
    current_ctrl_mode_ = perf_ctrl_mode;

    return true;
  }

  bool SetRpcPollingLocked(HtpPerformanceMode performance_mode)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_) {
    if (!InitRpcPollingPowerConfig(performance_mode)) {
      QNN_LOG_ERROR("Failed to init RPC polling power config.");
      return false;
    }

    if (htp_perf_infra_) {
      htp_perf_infra_->perfInfra.setPowerConfig(power_config_id_,
                                                rpc_power_configs_ptr_.data());
    }

    return true;
  }

  void UpVoteLocked() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_) {
    if (htp_perf_infra_) {
      htp_perf_infra_->perfInfra.setPowerConfig(
          power_config_id_, up_vote_power_configs_ptr_.data());
    }
  }

  void DownVoteLocked() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_) {
    if (htp_perf_infra_) {
      htp_perf_infra_->perfInfra.setPowerConfig(
          power_config_id_, down_vote_power_configs_ptr_.data());
    }
  }

  void ScheduleDownVoteLocked() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_) {
    EnsureVotingThreadLocked();
    const bool debounce =
        current_mode_ == HtpPerformanceMode::kBurst ||
        current_mode_ == HtpPerformanceMode::kSustainedHighPerformance;
    voting_thread_->Enqueue(VotingThread::VoteType::kDownVote, debounce);
  }

  void ApplyScheduledVote(VotingThread::VoteType vote)
      ABSL_LOCKS_EXCLUDED(mutex_) {
    absl::MutexLock lock(mutex_);
    if (vote == VotingThread::VoteType::kDownVote &&
        current_mode_ != HtpPerformanceMode::kDefault &&
        current_ctrl_mode_ == HtpPerfCtrlMode::kManual) {
      return;
    }
    if (vote == VotingThread::VoteType::kUpVote &&
        current_mode_ == HtpPerformanceMode::kDefault) {
      return;
    }
    if (vote == VotingThread::VoteType::kUpVote) {
      UpVoteLocked();
    } else {
      DownVoteLocked();
    }
  }

  void EnsureVotingThreadLocked() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_) {
    if (!voting_thread_) {
      voting_thread_ = std::make_unique<VotingThread>(
          [this](VotingThread::VoteType v) { ApplyScheduledVote(v); });
    }
  }

  static constexpr size_t kNumPowerConfigs = 1;
  static constexpr size_t kNumRpcPollingPowerConfigs = 2;

  void SetPowerConfigs(
      std::array<QnnHtpPerfInfrastructure_PowerConfig_t, kNumPowerConfigs>&
          power_configs,
      uint32_t context_id, uint32_t dcvs_enable,
      QnnHtpPerfInfrastructure_PowerMode_t power_mode, uint32_t sleep_latency,
      QnnHtpPerfInfrastructure_VoltageCorner_t bus_voltage_corner_min,
      QnnHtpPerfInfrastructure_VoltageCorner_t bus_voltage_corner_max,
      QnnHtpPerfInfrastructure_VoltageCorner_t bus_voltage_corner_target,
      QnnHtpPerfInfrastructure_VoltageCorner_t core_voltage_corner_min,
      QnnHtpPerfInfrastructure_VoltageCorner_t core_voltage_corner_max,
      QnnHtpPerfInfrastructure_VoltageCorner_t core_voltage_corner_target) {
    QnnHtpPerfInfrastructure_PowerConfig_t& dcvs_config = power_configs[0];
    dcvs_config.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
    QnnHtpPerfInfrastructure_DcvsV3_t& dcvs_v3 = dcvs_config.dcvsV3Config;

    dcvs_v3.contextId = context_id;
    dcvs_v3.powerMode = power_mode;

    dcvs_v3.setDcvsEnable = 1;
    dcvs_v3.dcvsEnable = dcvs_enable;

    dcvs_v3.setSleepDisable = 0;
    dcvs_v3.sleepDisable = 0;
    dcvs_v3.setSleepLatency = 1;
    dcvs_v3.sleepLatency = sleep_latency;

    dcvs_v3.setBusParams = 1;
    dcvs_v3.busVoltageCornerMin = bus_voltage_corner_min;
    dcvs_v3.busVoltageCornerTarget = bus_voltage_corner_target;
    dcvs_v3.busVoltageCornerMax = bus_voltage_corner_max;

    dcvs_v3.setCoreParams = 1;
    dcvs_v3.coreVoltageCornerMin = core_voltage_corner_min;
    dcvs_v3.coreVoltageCornerTarget = core_voltage_corner_target;
    dcvs_v3.coreVoltageCornerMax = core_voltage_corner_max;
  }
  void InitUpVotePowerConfigs(HtpPerformanceMode performance_mode)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_) {
    switch (performance_mode) {
      case HtpPerformanceMode::kBurst:
        SetPowerConfigs(up_vote_power_configs_, power_config_id_,
                        PowerConfig::kDcvsDisable,
                        QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_ADJUST_UP_DOWN,
                        PowerConfig::kSleepMinLatency,
                        DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER,
                        DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER,
                        DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER,
                        DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER,
                        DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER,
                        DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER);
        break;
      case HtpPerformanceMode::kSustainedHighPerformance:
      case HtpPerformanceMode::kHighPerformance:
        SetPowerConfigs(up_vote_power_configs_, power_config_id_,
                        PowerConfig::kDcvsDisable,
                        QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_ADJUST_UP_DOWN,
                        PowerConfig::kSleepLowLatency,
                        DCVS_VOLTAGE_VCORNER_TURBO, DCVS_VOLTAGE_VCORNER_TURBO,
                        DCVS_VOLTAGE_VCORNER_TURBO, DCVS_VOLTAGE_VCORNER_TURBO,
                        DCVS_VOLTAGE_VCORNER_TURBO, DCVS_VOLTAGE_VCORNER_TURBO);
        break;
      case HtpPerformanceMode::kPowerSaver:
        SetPowerConfigs(up_vote_power_configs_, power_config_id_,
                        PowerConfig::kDcvsEnable,
                        QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE,
                        PowerConfig::kSleepMediumLatency,
                        DCVS_VOLTAGE_VCORNER_SVS, DCVS_VOLTAGE_VCORNER_SVS,
                        DCVS_VOLTAGE_VCORNER_SVS, DCVS_VOLTAGE_VCORNER_SVS,
                        DCVS_VOLTAGE_VCORNER_SVS, DCVS_VOLTAGE_VCORNER_SVS);
        break;
      case HtpPerformanceMode::kLowPowerSaver:
        SetPowerConfigs(up_vote_power_configs_, power_config_id_,
                        PowerConfig::kDcvsEnable,
                        QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE,
                        PowerConfig::kSleepMediumLatency,
                        DCVS_VOLTAGE_VCORNER_SVS2, DCVS_VOLTAGE_VCORNER_SVS2,
                        DCVS_VOLTAGE_VCORNER_SVS2, DCVS_VOLTAGE_VCORNER_SVS2,
                        DCVS_VOLTAGE_VCORNER_SVS2, DCVS_VOLTAGE_VCORNER_SVS2);
        break;
      case HtpPerformanceMode::kHighPowerSaver:
        SetPowerConfigs(
            up_vote_power_configs_, power_config_id_, PowerConfig::kDcvsEnable,
            QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE,
            PowerConfig::kSleepMediumLatency, DCVS_VOLTAGE_VCORNER_SVS_PLUS,
            DCVS_VOLTAGE_VCORNER_SVS_PLUS, DCVS_VOLTAGE_VCORNER_SVS_PLUS,
            DCVS_VOLTAGE_VCORNER_SVS_PLUS, DCVS_VOLTAGE_VCORNER_SVS_PLUS,
            DCVS_VOLTAGE_VCORNER_SVS_PLUS);
        break;
      case HtpPerformanceMode::kLowBalanced:
        SetPowerConfigs(up_vote_power_configs_, power_config_id_,
                        PowerConfig::kDcvsEnable,
                        QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE,
                        PowerConfig::kSleepMediumLatency,
                        DCVS_VOLTAGE_VCORNER_NOM, DCVS_VOLTAGE_VCORNER_NOM,
                        DCVS_VOLTAGE_VCORNER_NOM, DCVS_VOLTAGE_VCORNER_NOM,
                        DCVS_VOLTAGE_VCORNER_NOM, DCVS_VOLTAGE_VCORNER_NOM);
        break;
      case HtpPerformanceMode::kBalanced:
        SetPowerConfigs(
            up_vote_power_configs_, power_config_id_, PowerConfig::kDcvsEnable,
            QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE,
            PowerConfig::kSleepMediumLatency, DCVS_VOLTAGE_VCORNER_NOM_PLUS,
            DCVS_VOLTAGE_VCORNER_NOM_PLUS, DCVS_VOLTAGE_VCORNER_NOM_PLUS,
            DCVS_VOLTAGE_VCORNER_NOM_PLUS, DCVS_VOLTAGE_VCORNER_NOM_PLUS,
            DCVS_VOLTAGE_VCORNER_NOM_PLUS);
        break;
      case HtpPerformanceMode::kExtremePowerSaver:
        SetPowerConfigs(
            up_vote_power_configs_, power_config_id_, PowerConfig::kDcvsEnable,
            QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE,
            PowerConfig::kSleepMediumLatency, DCVS_VOLTAGE_CORNER_DISABLE,
            DCVS_VOLTAGE_CORNER_DISABLE, DCVS_VOLTAGE_CORNER_DISABLE,
            DCVS_VOLTAGE_CORNER_DISABLE, DCVS_VOLTAGE_CORNER_DISABLE,
            DCVS_VOLTAGE_CORNER_DISABLE);
        break;
      default:
        QNN_LOG_ERROR(
            "Invalid performance profile %d to set power configs during "
            "upvote.",
            performance_mode);
        break;
    }
    SetNullTermPtrArray(absl::MakeConstSpan(up_vote_power_configs_),
                        up_vote_power_configs_ptr_);
  }

  void InitDownVotePowerConfigs(HtpPerformanceMode performance_mode)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_) {
    switch (performance_mode) {
      case HtpPerformanceMode::kBurst:
      case HtpPerformanceMode::kSustainedHighPerformance:
      case HtpPerformanceMode::kHighPerformance:
      case HtpPerformanceMode::kBalanced:
        SetPowerConfigs(down_vote_power_configs_, power_config_id_,
                        PowerConfig::kDcvsEnable,
                        QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_ADJUST_UP_DOWN,
                        PowerConfig::kSleepMaxLatency,
                        DCVS_VOLTAGE_VCORNER_SVS2, DCVS_VOLTAGE_VCORNER_SVS,
                        DCVS_VOLTAGE_VCORNER_SVS, DCVS_VOLTAGE_VCORNER_SVS2,
                        DCVS_VOLTAGE_VCORNER_SVS, DCVS_VOLTAGE_VCORNER_SVS);
        break;
      case HtpPerformanceMode::kPowerSaver:
      case HtpPerformanceMode::kLowPowerSaver:
      case HtpPerformanceMode::kHighPowerSaver:
        SetPowerConfigs(down_vote_power_configs_, power_config_id_,
                        PowerConfig::kDcvsEnable,
                        QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_POWER_SAVER_MODE,
                        PowerConfig::kSleepMaxLatency,
                        DCVS_VOLTAGE_VCORNER_MIN_VOLTAGE_CORNER,
                        DCVS_VOLTAGE_VCORNER_MIN_VOLTAGE_CORNER,
                        DCVS_VOLTAGE_VCORNER_MIN_VOLTAGE_CORNER,
                        DCVS_VOLTAGE_VCORNER_MIN_VOLTAGE_CORNER,
                        DCVS_VOLTAGE_VCORNER_MIN_VOLTAGE_CORNER,
                        DCVS_VOLTAGE_VCORNER_MIN_VOLTAGE_CORNER);
        break;
      case HtpPerformanceMode::kLowBalanced:
        SetPowerConfigs(down_vote_power_configs_, power_config_id_,
                        PowerConfig::kDcvsEnable,
                        QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_POWER_SAVER_MODE,
                        PowerConfig::kSleepMaxLatency,
                        DCVS_VOLTAGE_VCORNER_SVS2, DCVS_VOLTAGE_VCORNER_SVS,
                        DCVS_VOLTAGE_VCORNER_SVS, DCVS_VOLTAGE_VCORNER_SVS2,
                        DCVS_VOLTAGE_VCORNER_SVS, DCVS_VOLTAGE_VCORNER_SVS);
        break;
      case HtpPerformanceMode::kExtremePowerSaver:
        SetPowerConfigs(
            down_vote_power_configs_, power_config_id_,
            PowerConfig::kDcvsEnable,
            QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_POWER_SAVER_MODE,
            PowerConfig::kSleepMaxLatency, DCVS_VOLTAGE_CORNER_DISABLE,
            DCVS_VOLTAGE_CORNER_DISABLE, DCVS_VOLTAGE_CORNER_DISABLE,
            DCVS_VOLTAGE_CORNER_DISABLE, DCVS_VOLTAGE_CORNER_DISABLE,
            DCVS_VOLTAGE_CORNER_DISABLE);
        break;
      case HtpPerformanceMode::kDefault:
        // Follow Hexagon SDK design
        SetPowerConfigs(down_vote_power_configs_, power_config_id_,
                        PowerConfig::kDcvsEnable,
                        QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_POWER_SAVER_MODE,
                        PowerConfig::kSleepMaxLatency,
                        DCVS_VOLTAGE_VCORNER_NOM, DCVS_VOLTAGE_VCORNER_NOM,
                        DCVS_VOLTAGE_VCORNER_NOM, DCVS_VOLTAGE_VCORNER_NOM,
                        DCVS_VOLTAGE_VCORNER_NOM, DCVS_VOLTAGE_VCORNER_NOM);
        break;
      default:
        QNN_LOG_ERROR(
            "Invalid performance profile %d to set power configs "
            "during downvote.",
            performance_mode);
        break;
    }
    SetNullTermPtrArray(absl::MakeConstSpan(down_vote_power_configs_),
                        down_vote_power_configs_ptr_);
  }

  bool InitRpcPollingPowerConfig(HtpPerformanceMode performance_mode)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_) {
    rpc_power_configs_ = {
        {{QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_UNKNOWN},
         {QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_UNKNOWN}}};
    size_t config_count = 0;

    QnnHtpPerfInfrastructure_PowerConfig_t rpc_control_latency;
    rpc_control_latency.option =
        QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_UNKNOWN;
    QnnHtpPerfInfrastructure_PowerConfig_t rpc_polling_time;
    rpc_polling_time.option =
        QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_UNKNOWN;

    switch (performance_mode) {
      case HtpPerformanceMode::kBurst:
      case HtpPerformanceMode::kSustainedHighPerformance:
      case HtpPerformanceMode::kHighPerformance:
        rpc_polling_time.option =
            QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_POLLING_TIME;
        rpc_polling_time.rpcPollingTimeConfig =
            PowerConfig::kRpcPollingTimeHighPower;
        rpc_power_configs_[config_count++] = rpc_polling_time;
        [[fallthrough]];
      case HtpPerformanceMode::kPowerSaver:
      case HtpPerformanceMode::kLowPowerSaver:
      case HtpPerformanceMode::kHighPowerSaver:
      case HtpPerformanceMode::kLowBalanced:
      case HtpPerformanceMode::kBalanced:
      case HtpPerformanceMode::kDefault:
      case HtpPerformanceMode::kExtremePowerSaver:
        rpc_control_latency.option =
            QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY;
        rpc_control_latency.rpcControlLatencyConfig =
            PowerConfig::kRpcControlLatency;
        rpc_power_configs_[config_count++] = rpc_control_latency;
        break;
      default:
        QNN_LOG_ERROR("Invalid performance profile %d to set power configs",
                      performance_mode);
        return false;
    }
    SetNullTermPtrArray(
        absl::MakeConstSpan(rpc_power_configs_.data(), config_count),
        rpc_power_configs_ptr_);

    return true;
  }

  // Performance control
  mutable absl::Mutex mutex_;
  const QNN_INTERFACE_VER_TYPE* api_{nullptr};
  std::uint32_t device_id_{0};
  std::uint32_t power_config_id_ ABSL_GUARDED_BY(mutex_){0};
  QnnDevice_Infrastructure_t htp_perf_infra_ ABSL_GUARDED_BY(mutex_){nullptr};
  // Last successfully-applied mode, used to skip a redundant re-vote.
  HtpPerformanceMode current_mode_ ABSL_GUARDED_BY(mutex_){
      HtpPerformanceMode::kDefault};
  HtpPerfCtrlMode current_ctrl_mode_ ABSL_GUARDED_BY(mutex_){
      HtpPerfCtrlMode::kManual};
  std::array<QnnHtpPerfInfrastructure_PowerConfig_t, kNumPowerConfigs>
      up_vote_power_configs_ ABSL_GUARDED_BY(mutex_);
  std::array<QnnHtpPerfInfrastructure_PowerConfig_t, kNumPowerConfigs>
      down_vote_power_configs_ ABSL_GUARDED_BY(mutex_);
  std::array<QnnHtpPerfInfrastructure_PowerConfig_t, kNumRpcPollingPowerConfigs>
      rpc_power_configs_ ABSL_GUARDED_BY(mutex_);
  std::array<const QnnHtpPerfInfrastructure_PowerConfig_t*,
             kNumRpcPollingPowerConfigs + 1>
      rpc_power_configs_ptr_ ABSL_GUARDED_BY(mutex_);
  std::array<const QnnHtpPerfInfrastructure_PowerConfig_t*,
             kNumPowerConfigs + 1>
      up_vote_power_configs_ptr_ ABSL_GUARDED_BY(mutex_);
  std::array<const QnnHtpPerfInfrastructure_PowerConfig_t*,
             kNumPowerConfigs + 1>
      down_vote_power_configs_ptr_ ABSL_GUARDED_BY(mutex_);
  // Declared last — destroyed first, before power-config arrays are freed.
  std::unique_ptr<VotingThread> voting_thread_ ABSL_GUARDED_BY(mutex_);
};

// HTP BACKEND /////////////////////////////////////////////////////////
HtpBackend::HtpBackend(const QNN_INTERFACE_VER_TYPE* qnn_api)
    : QnnBackend(qnn_api) {}

HtpBackend::~HtpBackend() = default;

HtpBackend::QnnDevicePlatformInfo HtpBackend::CreateDevicePlatformInfo() {
  const QnnDevice_PlatformInfo_t* local_qnn_device_platform_info = nullptr;
  auto error =
      QnnApi()->deviceGetPlatformInfo(nullptr, &local_qnn_device_platform_info);
  if (error != QNN_SUCCESS) {
    QNN_LOG_ERROR("failed to get device platform info, %d", error);
    return QnnDevicePlatformInfo{nullptr, PlatformInfoDeleter{QnnApi()}};
  }
  return QnnDevicePlatformInfo{local_qnn_device_platform_info,
                               PlatformInfoDeleter{QnnApi()}};
}

bool HtpBackend::CreateDevicePlatformConfigs(
    std::uint32_t htp_device_id,
    std::vector<const QnnDevice_Config_t*>& device_configs) {
  auto device_platform_info = CreateDevicePlatformInfo();
  if (!device_platform_info) {
    QNN_LOG_ERROR("Cannot select HTP device_id=%u without platform info.",
                  htp_device_id);
    return false;
  }

  const std::uint32_t num_hw_devices = device_platform_info->v1.numHwDevices;
  if (device_platform_info->v1.hwDevices == nullptr) {
    QNN_LOG_ERROR(
        "HTP platform info reports %u devices but has no device array.",
        num_hw_devices);
    return false;
  }

  QnnDevice_HardwareDeviceInfo_t* selected_hw_device = nullptr;
  for (std::uint32_t i = 0; i < num_hw_devices; ++i) {
    auto* hw_device = &device_platform_info->v1.hwDevices[i];
    if (hw_device->v1.deviceId == htp_device_id) {
      selected_hw_device = hw_device;
      break;
    }
  }
  if (selected_hw_device == nullptr) {
    QNN_LOG_ERROR("HTP device_id=%u was not found among %u devices.",
                  htp_device_id, num_hw_devices);
    return false;
  }

  QNN_LOG_INFO("Using HTP device_id=%u.", htp_device_id);
  qnn_device_platform_info_ = std::move(device_platform_info);
  auto& selected_platform_info = AllocateDevicePlatformInfo();
  selected_platform_info.v1.numHwDevices = 1;
  selected_platform_info.v1.hwDevices = selected_hw_device;

  auto& platform_info_config = AllocateDeviceConfig();
  platform_info_config.option = QNN_DEVICE_CONFIG_OPTION_PLATFORM_INFO;
  platform_info_config.hardwareInfo = &selected_platform_info;
  device_configs.emplace_back(&platform_info_config);
  return true;
}

bool HtpBackend::CreateDeviceConfigs(
    const Options& options,
    std::vector<const QnnDevice_Config_t*>& device_configs) {
  const std::uint32_t htp_device_id = options.GetHtpDeviceId();
  if (htp_device_id != 0 &&
      !CreateDevicePlatformConfigs(htp_device_id, device_configs)) {
    return false;
  }

#if defined(__x86_64__) || defined(_M_X64)
  std::vector<QnnDevice_CustomConfig_t> device_custom_configs;
  auto* htp_device_custom_config = &AllocateHtpDeviceConfig();
  htp_device_custom_config->option = QNN_HTP_DEVICE_CONFIG_OPTION_SOC;
  htp_device_custom_config->socModel = soc_info_.soc_model;
  device_custom_configs.emplace_back(
      static_cast<QnnDevice_CustomConfig_t>(htp_device_custom_config));

  // +1 for null terminated.
  device_configs.reserve(device_configs.size() + device_custom_configs.size() +
                         1);
  for (std::size_t i = 0; i < device_custom_configs.size(); ++i) {
    auto* device_custom_config = &AllocateDeviceConfig();
    device_custom_config->option = QNN_DEVICE_CONFIG_OPTION_CUSTOM;
    device_custom_config->customConfig = device_custom_configs[i];
    device_configs.emplace_back(device_custom_config);
  }
#endif

  bool use_signed_pd = false;
  switch (options.GetHtpPdSession()) {
    case HtpPdSession::kUnsigned:
      break;
    case HtpPdSession::kSigned:
      use_signed_pd = true;
      break;
    case HtpPdSession::kAdaptive: {
      const bool unsigned_pd_supported =
          QnnApi()->propertyHasCapability != nullptr &&
          QnnApi()->propertyHasCapability(
              QNN_PROPERTY_CUSTOM_HTP_UNSIGNED_PD_SUPPORT) ==
              QNN_PROPERTY_SUPPORTED;
      use_signed_pd = !unsigned_pd_supported;
      QNN_LOG_INFO("HTP adaptive PD selected %s PD.",
                   use_signed_pd ? "signed" : "unsigned");
      break;
    }
  }

  if (use_signed_pd) {
    auto* signed_pd_config = &AllocateHtpDeviceConfig();
    signed_pd_config->option = QNN_HTP_DEVICE_CONFIG_OPTION_SIGNEDPD;
    signed_pd_config->useSignedProcessDomain.deviceId = htp_device_id;
    signed_pd_config->useSignedProcessDomain.useSignedProcessDomain = true;
    auto* signed_pd_device_config = &AllocateDeviceConfig();
    signed_pd_device_config->option = QNN_DEVICE_CONFIG_OPTION_CUSTOM;
    signed_pd_device_config->customConfig =
        static_cast<QnnDevice_CustomConfig_t>(signed_pd_config);
    device_configs.emplace_back(signed_pd_device_config);
  }

  if (!device_configs.empty()) {
    device_configs.emplace_back(nullptr);
  }
  return true;
}

bool HtpBackend::Init(const Options& options, std::optional<SocInfo> soc_info) {
  // Log Handle
  auto local_log_handle = CreateLogHandle(options.GetLogLevel());
  if (!local_log_handle && options.GetLogLevel() != LogLevel::kOff) {
    QNN_LOG_ERROR("Failed to create log handle.");
    return false;
  }

  // Backend Handle
  auto local_backend_handle = CreateBackendHandle(local_log_handle.get(), {});
  if (!local_backend_handle) {
    QNN_LOG_ERROR("Failed to create backend handle.");
    return false;
  }

  // Device Handle
  if (soc_info.has_value()) {
    QNN_LOG_INFO("Using provided SoC info. SoC name: %s.",
                 soc_info->soc_name.data());
    soc_info_ = *soc_info;
  }
#if defined(__x86_64__) || defined(_M_X64)
  if (soc_info_.soc_model == 0) {
    QNN_LOG_ERROR("SoC info was not configured successfully.");
    return false;
  }
  QNN_LOG_INFO("Initializing QNN backend for SoC model: %d",
               soc_info_.soc_model);
#endif
  const std::uint32_t htp_device_id = options.GetHtpDeviceId();
  htp_device_id_ = htp_device_id;
  std::vector<const QnnDevice_Config_t*> device_configs;
  if (!CreateDeviceConfigs(options, device_configs)) {
    return false;
  }
  auto local_device_handle = CreateDeviceHandle(local_log_handle.get(),
                                                absl::MakeSpan(device_configs));
  if (!local_device_handle) {
    QNN_LOG_ERROR("Failed to create device handle.");
    return false;
  }

  // HTP Performance Settings
  HtpPerformanceMode performance_mode = options.GetHtpPerformanceMode();
  if (performance_mode != HtpPerformanceMode::kDefault) {
    QNN_LOG_INFO("Set HTP performance mode: %d", performance_mode);

    absl::MutexLock lock(perf_control_mutex_);
    htp_perf_control_ =
        std::make_unique<HtpPerfControl>(QnnApi(), htp_device_id_);
    if (!htp_perf_control_->Init(performance_mode,
                                 options.GetHtpPerfCtrlMode())) {
      QNN_LOG_ERROR(
          "Failed to initialize HTP performance Control, using default "
          "performance mode.");
      return false;
    } else {
      // TODO(jiunkaiy): Enable RPC polling only on SoCs v69 and later.
      // For now, rely on the QAIRT SDK to disable it on unsupported
      // platforms.
      if (!htp_perf_control_->SetRpcPolling(performance_mode)) {
        QNN_LOG_ERROR("Failed to initialize HTP RPC polling.");
        return false;
      }
      // Manual mode upvotes at init. Auto defers the upvote to Execute().
      if (options.GetHtpPerfCtrlMode() == HtpPerfCtrlMode::kManual) {
        htp_perf_control_->UpVote();
      }
    }
  }

  // Follow RAII pattern to manage handles.
  log_handle_ = std::move(local_log_handle);
  backend_handle_ = std::move(local_backend_handle);
  device_handle_ = std::move(local_device_handle);

  return true;
}

bool HtpBackend::SetPerformanceMode(const Options& options) {
  absl::MutexLock lock(perf_control_mutex_);
  const auto perf_mode = options.GetHtpPerformanceMode();
  if (perf_mode != HtpPerformanceMode::kDefault) {
    if (!htp_perf_control_) {
      htp_perf_control_ =
          std::make_unique<HtpPerfControl>(QnnApi(), htp_device_id_);
    }
  }
  if (htp_perf_control_ &&
      !htp_perf_control_->SetPerfModeAndApplyIfManual(options)) {
    QNN_LOG_ERROR("Failed to set HTP performance mode in SetPerformanceMode");
    return false;
  }
  return true;
}

void HtpBackend::UpVote() {
  absl::MutexLock lock(perf_control_mutex_);
  if (htp_perf_control_) {
    htp_perf_control_->UpVote();
  } else {
    QNN_LOG_WARNING(
        "UpVote called but HTP performance control is not initialized.");
  }
}

void HtpBackend::ScheduleUpVote() {
  absl::MutexLock lock(perf_control_mutex_);
  if (htp_perf_control_) {
    htp_perf_control_->ScheduleUpVote();
  } else {
    QNN_LOG_WARNING(
        "ScheduleUpVote called but HTP performance control is not "
        "initialized.");
  }
}

void HtpBackend::ScheduleDownVote() {
  absl::MutexLock lock(perf_control_mutex_);
  if (htp_perf_control_) {
    htp_perf_control_->ScheduleDownVote();
  } else {
    QNN_LOG_WARNING(
        "ScheduleDownVote called but HTP performance control is not "
        "initialized.");
  }
}

GraphConfigBuilder HtpBackend::BuildGraphConfigs(
    const Options& options, absl::string_view /*qnn_graph_name*/) {
  GraphConfigBuilder config_builder;

  // Default use O3 for now.
  QnnHtpGraph_CustomConfig_t optimization = QNN_HTP_GRAPH_CUSTOM_CONFIG_INIT;
  optimization.option = QNN_HTP_GRAPH_CONFIG_OPTION_OPTIMIZATION;
  optimization.optimizationOption.type =
      QNN_HTP_GRAPH_OPTIMIZATION_TYPE_FINALIZE_OPTIMIZATION_FLAG;
  optimization.optimizationOption.floatValue =
      GetOptimizationValue(options.GetOptimizationLevel());
  config_builder.AddCustomConfig(optimization);

  // VTCM — default value is 0 which means the MAX value.
  QnnHtpGraph_CustomConfig_t vtcm = QNN_HTP_GRAPH_CUSTOM_CONFIG_INIT;
  vtcm.option = QNN_HTP_GRAPH_CONFIG_OPTION_VTCM_SIZE;
  vtcm.vtcmSizeInMB = options.GetVtcmSize();
  config_builder.AddCustomConfig(vtcm);

  // FoldRelu Off
  QnnHtpGraph_CustomConfig_t fold_relu = QNN_HTP_GRAPH_CUSTOM_CONFIG_INIT;
  fold_relu.option =
      QNN_HTP_GRAPH_CONFIG_OPTION_FOLD_RELU_ACTIVATION_INTO_CONV_OFF;
  fold_relu.foldReluActivationIntoConvOff = !options.GetUseFoldReLU();
  config_builder.AddCustomConfig(fold_relu);

  // ConvHMX Off
  QnnHtpGraph_CustomConfig_t conv_hmx = QNN_HTP_GRAPH_CUSTOM_CONFIG_INIT;
  conv_hmx.option = QNN_HTP_GRAPH_CONFIG_OPTION_SHORT_DEPTH_CONV_ON_HMX_OFF;
  conv_hmx.shortDepthConvOnHmxOff = !options.GetUseConvHMX();
  config_builder.AddCustomConfig(conv_hmx);

  const std::int32_t htp_p_point = options.GetHtpPPoint();
  if (htp_p_point > 0) {
    QnnHtpGraph_CustomConfig_t p_point = QNN_HTP_GRAPH_CUSTOM_CONFIG_INIT;
    p_point.option = QNN_HTP_GRAPH_CONFIG_OPTION_FINALIZE_CONFIG;
    p_point.finalizeConfig.key = "P";
    p_point.finalizeConfig.value = {QNN_DATATYPE_INT_32,
                                    {.int32Value = htp_p_point}};
    config_builder.AddCustomConfig(p_point);
  } else if (htp_p_point < 0) {
    QNN_LOG_WARNING(
        "Invalid P point (%d): negative values not supported, skipping "
        "P point config.",
        htp_p_point);
  }

  const std::int32_t htp_weight_sharing_channel_tile_size =
      options.GetHtpWeightSharingChannelTileSize();
  if (htp_weight_sharing_channel_tile_size > 0) {
    QnnHtpGraph_CustomConfig_t tile_size = QNN_HTP_GRAPH_CUSTOM_CONFIG_INIT;
    tile_size.option = QNN_HTP_GRAPH_CONFIG_OPTION_FINALIZE_CONFIG;
    tile_size.finalizeConfig.key = "weight_sharing_channel_tile_size";
    tile_size.finalizeConfig.value = {
        QNN_DATATYPE_INT_32,
        {.int32Value = htp_weight_sharing_channel_tile_size}};
    config_builder.AddCustomConfig(tile_size);
  } else if (htp_weight_sharing_channel_tile_size < 0) {
    QNN_LOG_WARNING(
        "Invalid weight sharing channel tile size (%d): negative values not "
        "supported, skipping weight sharing channel tile size config.",
        htp_weight_sharing_channel_tile_size);
  }

  // Hvx Thread
  if (const std::uint32_t num_hvx_threads = options.GetNumHvxThreads();
      num_hvx_threads > 0) {
    QnnHtpGraph_CustomConfig_t hvx_threads = QNN_HTP_GRAPH_CUSTOM_CONFIG_INIT;
    hvx_threads.option = QNN_HTP_GRAPH_CONFIG_OPTION_NUM_HVX_THREADS;
    hvx_threads.numHvxThreads = num_hvx_threads;
    config_builder.AddCustomConfig(hvx_threads);
  }

  // DLBC input compression.
  if (options.GetHtpDlbc()) {
    QnnHtpGraph_CustomConfig_t dlbc = QNN_HTP_GRAPH_CUSTOM_CONFIG_INIT;
    dlbc.option = QNN_HTP_GRAPH_CONFIG_OPTION_OPTIMIZATION;
    dlbc.optimizationOption.type = QNN_HTP_GRAPH_OPTIMIZATION_TYPE_ENABLE_DLBC;
    dlbc.optimizationOption.floatValue = 1.0f;
    config_builder.AddCustomConfig(dlbc);
  }

  // DLBC weight compression.
  if (options.GetHtpDlbcWeights()) {
    QnnHtpGraph_CustomConfig_t dlbc_weights = QNN_HTP_GRAPH_CUSTOM_CONFIG_INIT;
    dlbc_weights.option = QNN_HTP_GRAPH_CONFIG_OPTION_OPTIMIZATION;
    dlbc_weights.optimizationOption.type =
        QNN_HTP_GRAPH_OPTIMIZATION_TYPE_ENABLE_DLBC_WEIGHTS;
    dlbc_weights.optimizationOption.floatValue = 1.0f;
    config_builder.AddCustomConfig(dlbc_weights);
  }

  // Graph Priority
  QnnGraph_Config_t priority = QNN_GRAPH_CONFIG_INIT;
  priority.option = QNN_GRAPH_CONFIG_OPTION_PRIORITY;
  priority.priority = GetGraphPriorityValue(options.GetGraphPriority());
  config_builder.AddGraphConfig(priority);

  return config_builder;
}

}  // namespace qnn
