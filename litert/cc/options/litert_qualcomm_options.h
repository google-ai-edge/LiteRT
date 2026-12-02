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
// Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_CC_OPTIONS_LITERT_QUALCOMM_OPTIONS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_CC_OPTIONS_LITERT_QUALCOMM_OPTIONS_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "litert/c/litert_common.h"
#include "litert/c/options/litert_qualcomm_options.h"
#include "litert/cc/litert_api_types.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/options/litert_concrete_options_base.h"

namespace litert::qualcomm {

/// @brief Defines the C++ wrapper for Qualcomm-specific LiteRT options.
class QualcommOptions : public ConcreteOptionsBase {
 public:
  QualcommOptions() : options_(nullptr) {}
  explicit QualcommOptions(LrtQualcommOptions options) : options_(options) {}
  ~QualcommOptions() override {
    if (options_) {
      LrtDestroyQualcommOptions(options_);
    }
  }

  QualcommOptions(QualcommOptions&& other) noexcept : options_(other.options_) {
    other.options_ = nullptr;
  }
  QualcommOptions& operator=(QualcommOptions&& other) noexcept {
    if (this != &other) {
      if (options_) LrtDestroyQualcommOptions(options_);
      options_ = other.options_;
      other.options_ = nullptr;
    }
    return *this;
  }

  // Delete copy constructor and assignment
  QualcommOptions(const QualcommOptions&) = delete;
  QualcommOptions& operator=(const QualcommOptions&) = delete;

  LrtQualcommOptions Get() const { return options_; }
  LrtQualcommOptions Release() {
    auto* res = options_;
    options_ = nullptr;
    return res;
  }

  static const char* Discriminator() {
    return LrtQualcommOptionsGetIdentifier();
  }

  LiteRtStatus GetOpaqueOptionsData(
      const char** identifier, void** payload,
      void (**payload_deleter)(void*)) const override {
    return LrtGetOpaqueQualcommOptionsData(Get(), identifier, payload,
                                           payload_deleter);
  }

  static Expected<QualcommOptions> Create() {
    LrtQualcommOptions c_options;
    LITERT_RETURN_IF_ERROR(LrtCreateQualcommOptions(&c_options));
    return QualcommOptions(c_options);
  }

  /// @brief Determines the logging level of all underlying Qualcomm SDK
  /// libraries.
  ///
  /// This does not affect LiteRT logging. Defaults to `kInfo`.
  enum class LogLevel : int {
    kOff = kLiteRtQualcommLogOff,
    kError = kLiteRtQualcommLogLevelError,
    kWarn = kLiteRtQualcommLogLevelWarn,
    kInfo = kLiteRtQualcommLogLevelInfo,
    kVerbose = kLiteRtQualcommLogLevelVerbose,
    kDebug = kLiteRtQualcommLogLevelDebug,
  };

  void SetLogLevel(LogLevel log_level) {
    LrtQualcommOptionsSetLogLevel(
        options_, static_cast<LrtQualcommOptionsLogLevel>(log_level));
  }
  LogLevel GetLogLevel() {
    LrtQualcommOptionsLogLevel val;
    auto status = LrtQualcommOptionsGetLogLevel(options_, &val);
    if (status == kLiteRtStatusErrorNotFound) {
      return LogLevel::kInfo;
    }
    return static_cast<LogLevel>(val);
  }

  /// @brief This option controls whether to convert a LiteRT operation to QNN
  /// operations that are preferred by the HTP backend. Defaults to `false`.
  enum class HtpPerformanceMode : int {
    kDefault = kLiteRtQualcommHtpPerformanceModeDefault,
    kSustainedHighPerformance =
        kLiteRtQualcommHtpPerformanceModeSustainedHighPerformance,
    kBurst = kLiteRtQualcommHtpPerformanceModeBurst,
    kHighPerformance = kLiteRtQualcommHtpPerformanceModeHighPerformance,
    kPowerSaver = kLiteRtQualcommHtpPerformanceModePowerSaver,
    kLowPowerSaver = kLiteRtQualcommHtpPerformanceModeLowPowerSaver,
    kHighPowerSaver = kLiteRtQualcommHtpPerformanceModeHighPowerSaver,
    kLowBalanced = kLiteRtQualcommHtpPerformanceModeLowBalanced,
    kBalanced = kLiteRtQualcommHtpPerformanceModeBalanced,
    kExtremePowerSaver = kLiteRtQualcommHtpPerformanceModeExtremePowerSaver,
  };

  void SetHtpPerformanceMode(HtpPerformanceMode htp_performance_mode) {
    LrtQualcommOptionsSetHtpPerformanceMode(
        options_, static_cast<LrtQualcommOptionsHtpPerformanceMode>(
                      htp_performance_mode));
  }
  HtpPerformanceMode GetHtpPerformanceMode() {
    LrtQualcommOptionsHtpPerformanceMode val;
    auto status = LrtQualcommOptionsGetHtpPerformanceMode(options_, &val);
    if (status == kLiteRtStatusErrorNotFound) {
      return HtpPerformanceMode::kDefault;
    }
    return static_cast<HtpPerformanceMode>(val);
  }

  enum class DspPerformanceMode : int {
    kDefault = kLiteRtQualcommDspPerformanceModeDefault,
    kSustainedHighPerformance =
        kLiteRtQualcommDspPerformanceModeSustainedHighPerformance,
    kBurst = kLiteRtQualcommDspPerformanceModeBurst,
    kHighPerformance = kLiteRtQualcommDspPerformanceModeHighPerformance,
    kPowerSaver = kLiteRtQualcommDspPerformanceModePowerSaver,
    kLowPowerSaver = kLiteRtQualcommDspPerformanceModeLowPowerSaver,
    kHighPowerSaver = kLiteRtQualcommDspPerformanceModeHighPowerSaver,
    kLowBalanced = kLiteRtQualcommDspPerformanceModeLowBalanced,
    kBalanced = kLiteRtQualcommDspPerformanceModeBalanced,
  };

  void SetDspPerformanceMode(DspPerformanceMode dsp_performance_mode) {
    LrtQualcommOptionsSetDspPerformanceMode(
        options_, static_cast<LrtQualcommOptionsDspPerformanceMode>(
                      dsp_performance_mode));
  }
  DspPerformanceMode GetDspPerformanceMode() {
    LrtQualcommOptionsDspPerformanceMode val;
    auto status = LrtQualcommOptionsGetDspPerformanceMode(options_, &val);
    if (status == kLiteRtStatusErrorNotFound) {
      return DspPerformanceMode::kDefault;
    }
    return static_cast<DspPerformanceMode>(val);
  }

  enum class HtpPerfCtrlMode : int {
    kManual = kLiteRtQualcommHtpPerfCtrlModeManual,
    kAuto = kLiteRtQualcommHtpPerfCtrlModeAuto,
  };

  void SetHtpPerfCtrlMode(HtpPerfCtrlMode htp_perf_ctrl_mode) {
    LrtQualcommOptionsSetHtpPerfCtrlMode(
        options_,
        static_cast<LrtQualcommOptionsHtpPerfCtrlMode>(htp_perf_ctrl_mode));
  }
  HtpPerfCtrlMode GetHtpPerfCtrlMode() {
    LrtQualcommOptionsHtpPerfCtrlMode val;
    auto status = LrtQualcommOptionsGetHtpPerfCtrlMode(options_, &val);
    if (status == kLiteRtStatusErrorNotFound) {
      return HtpPerfCtrlMode::kManual;
    }
    return static_cast<HtpPerfCtrlMode>(val);
  }

  enum class HtpPdSession : int {
    kUnsigned = kLiteRtQualcommHtpUnsignedPd,
    kSigned = kLiteRtQualcommHtpSignedPd,
    kAdaptive = kLiteRtQualcommHtpAdaptivePd,
  };

  void SetHtpPdSession(HtpPdSession htp_pd_session) {
    LrtQualcommOptionsSetHtpPdSession(
        options_, static_cast<LrtQualcommOptionsHtpPdSession>(htp_pd_session));
  }

  HtpPdSession GetHtpPdSession() {
    LrtQualcommOptionsHtpPdSession val;
    auto status = LrtQualcommOptionsGetHtpPdSession(options_, &val);
    if (status == kLiteRtStatusErrorNotFound) {
      return HtpPdSession::kUnsigned;
    }
    return static_cast<HtpPdSession>(val);
  }

  enum class DspPerfCtrlMode : int {
    kManual = kLiteRtQualcommDspPerfCtrlModeManual,
    kAuto = kLiteRtQualcommDspPerfCtrlModeAuto,
  };

  void SetDspPerfCtrlMode(DspPerfCtrlMode dsp_perf_ctrl_mode) {
    LrtQualcommOptionsSetDspPerfCtrlMode(
        options_,
        static_cast<LrtQualcommOptionsDspPerfCtrlMode>(dsp_perf_ctrl_mode));
  }
  DspPerfCtrlMode GetDspPerfCtrlMode() {
    LrtQualcommOptionsDspPerfCtrlMode val;
    auto status = LrtQualcommOptionsGetDspPerfCtrlMode(options_, &val);
    if (status == kLiteRtStatusErrorNotFound) {
      return DspPerfCtrlMode::kManual;
    }
    return static_cast<DspPerfCtrlMode>(val);
  }

  enum class DspPdSession : int {
    kUnsigned = kLiteRtQualcommDspUnsignedPd,
    kSigned = kLiteRtQualcommDspSignedPd,
    kAdaptive = kLiteRtQualcommDspAdaptivePd,
  };

  void SetDspPdSession(DspPdSession dsp_pd_session) {
    LrtQualcommOptionsSetDspPdSession(
        options_, static_cast<LrtQualcommOptionsDspPdSession>(dsp_pd_session));
  }

  DspPdSession GetDspPdSession() {
    LrtQualcommOptionsDspPdSession val;
    auto status = LrtQualcommOptionsGetDspPdSession(options_, &val);
    if (status == kLiteRtStatusErrorNotFound) {
      return DspPdSession::kUnsigned;
    }
    return static_cast<DspPdSession>(val);
  }

  enum class DspEncoding : int {
    kStatic = kLiteRtQualcommDspEncodingStatic,
    kDynamic = kLiteRtQualcommDspEncodingDynamic,
  };

  void SetDspEncoding(DspEncoding dsp_encoding) {
    LrtQualcommOptionsSetDspEncoding(
        options_, static_cast<LrtQualcommOptionsDspEncoding>(dsp_encoding));
  }
  DspEncoding GetDspEncoding() const {
    LrtQualcommOptionsDspEncoding val;
    auto status = LrtQualcommOptionsGetDspEncoding(options_, &val);
    if (status == kLiteRtStatusErrorNotFound) {
      return DspEncoding::kStatic;
    }
    return static_cast<DspEncoding>(val);
  }

  [[deprecated("This option is deprecated and will be no-op.")]]
  void SetUseHtpPreference(bool use_htp_preference) {
    LrtQualcommOptionsSetUseHtpPreference(options_, use_htp_preference);
  }
  [[deprecated("This option is deprecated and will be no-op.")]]
  bool GetUseHtpPreference() {
    bool val;
    auto status = LrtQualcommOptionsGetUseHtpPreference(options_, &val);
    if (status == kLiteRtStatusErrorNotFound) {
      return false;
    }
    return val;
  }

  /// @brief This option controls whether to convert a quantized int16 model to
  /// a quantized uint16 model. Defaults to `false`.
  [[deprecated("This option is deprecated and will be no-op.")]]
  void SetUseQint16AsQuint16(bool use_qin16_as_quint16) {
    LrtQualcommOptionsSetUseQint16AsQuint16(options_, use_qin16_as_quint16);
  }
  [[deprecated("This option is deprecated and will be no-op.")]]
  bool GetUseQint16AsQuint16() {
    bool val;
    auto status = LrtQualcommOptionsGetUseQint16AsQuint16(options_, &val);
    if (status == kLiteRtStatusErrorNotFound) {
      return false;
    }
    return val;
  }

  /// @brief This option controls whether to convert bias tensors of
  /// FullyConnected and Conv2D Ops from int64 to int32. Defaults to `true`.
  void SetUseInt64BiasAsInt32(bool use_int64_bias_as_int32) {
    LrtQualcommOptionsSetUseInt64BiasAsInt32(options_, use_int64_bias_as_int32);
  }
  bool GetUseInt64BiasAsInt32() {
    bool val;
    auto status = LrtQualcommOptionsGetUseInt64BiasAsInt32(options_, &val);
    if (status == kLiteRtStatusErrorNotFound) {
      return true;
    }
    return val;
  }

  /// @brief Indicates whether different subgraphs may share weight tensors.
  ///
  /// This is only supported on x86 AOT. Defaults to `false`.
  void SetEnableWeightSharing(bool weight_sharing_enabled) {
    LrtQualcommOptionsSetEnableWeightSharing(options_, weight_sharing_enabled);
  }
  bool GetEnableWeightSharing() {
    bool val;
    auto status = LrtQualcommOptionsGetEnableWeightSharing(options_, &val);
    if (status == kLiteRtStatusErrorNotFound) {
      return false;
    }
    return val;
  }

  /// @brief Just-In-Time allows passing the QNN Context directly from the
  /// compiler plugin to the dispatcher in-memory, bypassing graph finalization.
  /// Defaults to `false`.
  void SetEnableJustInTime(bool enable_just_in_time) {
    LrtQualcommOptionsSetEnableJustInTime(options_, enable_just_in_time);
  }
  bool GetEnableJustInTime() {
    bool val;
    auto status = LrtQualcommOptionsGetEnableJustInTime(options_, &val);
    if (status == kLiteRtStatusErrorNotFound) {
      return false;
    }
    return val;
  }

  /// @brief When using short conv hmx, one might have better performance, but
  /// convolutions with short depth and/or non-symmetric weights could exhibit
  /// inaccurate results.
  void SetUseConvHMX(bool use_conv_hmx) {
    LrtQualcommOptionsSetUseConvHMX(options_, use_conv_hmx);
  }
  bool GetUseConvHMX() {
    bool val;
    auto status = LrtQualcommOptionsGetUseConvHMX(options_, &val);
    if (status == kLiteRtStatusErrorNotFound) {
      return true;
    }
    return val;
  }

  /// @brief When using fold relu, one might have better performance.
  ///
  /// This optimization is correct when quantization ranges for convolution are
  /// equal to or are a subset of the Relu operation.
  void SetUseFoldReLU(bool use_fold_relu) {
    LrtQualcommOptionsSetUseFoldReLU(options_, use_fold_relu);
  }
  bool GetUseFoldReLU() {
    bool val;
    auto status = LrtQualcommOptionsGetUseFoldReLU(options_, &val);
    if (status == kLiteRtStatusErrorNotFound) {
      return true;
    }
    return val;
  }

  /// @brief When enabled, detailed op information is omitted from QNN graph
  /// op names.
  enum class OpNameFormat : int {
    kBasic = kLiteRtQualcommOpNameFormatBasic,
    kDetailed = kLiteRtQualcommOpNameFormatDetailed,
  };

  void SetOpNameFormat(OpNameFormat op_name_format) {
    LrtQualcommOptionsSetOpNameFormat(
        options_,
        static_cast<LrtQualcommOptionsOpNameFormat>(op_name_format));
  }
  OpNameFormat GetOpNameFormat() {
    LrtQualcommOptionsOpNameFormat val;
    auto status = LrtQualcommOptionsGetOpNameFormat(options_, &val);
    if (status == kLiteRtStatusErrorNotFound) {
      return OpNameFormat::kBasic;
    }
    return static_cast<OpNameFormat>(val);
  }

  /// @brief Enables HTP DLBC input compression.
  void SetHtpDlbc(bool htp_dlbc) {
    LrtQualcommOptionsSetHtpDlbc(options_, htp_dlbc);
  }
  bool GetHtpDlbc() {
    bool val;
    auto status = LrtQualcommOptionsGetHtpDlbc(options_, &val);
    if (status == kLiteRtStatusErrorNotFound) {
      return false;
    }
    return val;
  }

  /// @brief Enables HTP DLBC weight compression.
  void SetHtpDlbcWeights(bool htp_dlbc_weights) {
    LrtQualcommOptionsSetHtpDlbcWeights(options_, htp_dlbc_weights);
  }
  bool GetHtpDlbcWeights() {
    bool val;
    auto status = LrtQualcommOptionsGetHtpDlbcWeights(options_, &val);
    if (status == kLiteRtStatusErrorNotFound) {
      return false;
    }
    return val;
  }

  /// @brief This option controls P point to change compiler configurations.
  ///
  /// P points are experimental (HTP backend with O3 only) and map to predefined
  /// compiler configurations affecting latency and DRAM bandwidth.
  void SetHtpPPoint(std::int32_t p_point) {
    LrtQualcommOptionsSetHtpPPoint(options_, p_point);
  }
  std::int32_t GetHtpPPoint() {
    std::int32_t val;
    auto status = LrtQualcommOptionsGetHtpPPoint(options_, &val);
    if (status == kLiteRtStatusErrorNotFound) {
      return 0;
    }
    return val;
  }

  /// @brief Controls the channel tile size used by weight sharing during graph
  /// finalization.
  void SetHtpWeightSharingChannelTileSize(std::int32_t tile_size) {
    LrtQualcommOptionsSetHtpWeightSharingChannelTileSize(options_, tile_size);
  }
  std::int32_t GetHtpWeightSharingChannelTileSize() {
    std::int32_t val;
    auto status =
        LrtQualcommOptionsGetHtpWeightSharingChannelTileSize(options_, &val);
    if (status == kLiteRtStatusErrorNotFound) {
      return 0;
    }
    return val;
  }

  /// @brief This option controls the profiling level.
  ///
  /// A higher level results in a more detailed report after execution.
  /// Defaults to `kOff`.
  enum class Profiling : int {
    kOff = kLiteRtQualcommProfilingOff,
    kBasic = kLiteRtQualcommProfilingBasic,
    kDetailed = kLiteRtQualcommProfilingDetailed,
    kLinting = kLiteRtQualcommProfilingLinting,
    kOptrace = kLiteRtQualcommProfilingOptrace,
  };

  void SetProfiling(Profiling profiling) {
    LrtQualcommOptionsSetProfiling(
        options_, static_cast<LrtQualcommOptionsProfiling>(profiling));
  }
  Profiling GetProfiling() {
    LrtQualcommOptionsProfiling val;
    auto status = LrtQualcommOptionsGetProfiling(options_, &val);
    if (status == kLiteRtStatusErrorNotFound) {
      return Profiling::kOff;
    }
    return static_cast<Profiling>(val);
  }

  void SetDumpTensorIds(const std::vector<std::int32_t>& ids) {
    LrtQualcommOptionsSetDumpTensorIds(options_, ids.data(), ids.size());
  }
  std::vector<std::int32_t> GetDumpTensorIds() {
    const std::int32_t* ids;
    size_t number_of_ids;
    auto status =
        LrtQualcommOptionsGetDumpTensorIds(options_, &ids, &number_of_ids);
    if (status == kLiteRtStatusErrorNotFound) {
      return {};
    }
    return std::vector<std::int32_t>(ids, ids + number_of_ids);
  }

  // Sets the initial output directory for tensor dumps.
  // An empty string uses the default directory.
  void SetTensorDumpDir(const std::string& tensor_dump_dir) {
    LrtQualcommOptionsSetTensorDumpDir(options_, tensor_dump_dir.c_str());
  }
  StringView GetTensorDumpDir() const {
    const char* val = "";
    LrtQualcommOptionsGetTensorDumpDir(options_, &val);
    return val;
  }

  void SetIrJsonDir(const std::string& ir_json_dir) {
    LrtQualcommOptionsSetIrJsonDir(options_, ir_json_dir.c_str());
  }
  StringView GetIrJsonDir() {
    const char* val;
    auto status = LrtQualcommOptionsGetIrJsonDir(options_, &val);
    if (status == kLiteRtStatusErrorNotFound) {
      return "";
    }
    return val;
  }

  void SetDlcDir(const std::string& dlc_dir) {
    LrtQualcommOptionsSetDlcDir(options_, dlc_dir.c_str());
  }
  StringView GetDlcDir() {
    const char* val;
    auto status = LrtQualcommOptionsGetDlcDir(options_, &val);
    if (status == kLiteRtStatusErrorNotFound) {
      return "";
    }
    return val;
  }

  void SetGraphTransform(const std::string& graph_transform) {
    LrtQualcommOptionsSetGraphTransform(options_, graph_transform.c_str());
  }
  StringView GetGraphTransform() {
    const char* val;
    auto status = LrtQualcommOptionsGetGraphTransform(options_, &val);
    if (status == kLiteRtStatusErrorNotFound) {
      return "";
    }
    return val;
  }

  void SetVtcmSize(std::uint32_t vtcm_size) {
    LrtQualcommOptionsSetVtcmSize(options_, vtcm_size);
  }
  std::uint32_t GetVtcmSize() {
    std::uint32_t val;
    auto status = LrtQualcommOptionsGetVtcmSize(options_, &val);
    if (status == kLiteRtStatusErrorNotFound) {
      return 0;
    }
    return val;
  }

  void SetHtpDeviceId(std::uint32_t htp_device_id) {
    LrtQualcommOptionsSetHtpDeviceId(options_, htp_device_id);
  }
  std::uint32_t GetHtpDeviceId() {
    std::uint32_t val;
    LrtQualcommOptionsGetHtpDeviceId(options_, &val);
    return val;
  }

  void SetHtpFileReadMemoryBudgetMB(std::uint32_t budget_mb) {
    LrtQualcommOptionsSetHtpFileReadMemoryBudgetMB(options_, budget_mb);
  }
  std::uint32_t GetHtpFileReadMemoryBudgetMB() {
    std::uint32_t val;
    auto status =
        LrtQualcommOptionsGetHtpFileReadMemoryBudgetMB(options_, &val);
    if (status == kLiteRtStatusErrorNotFound) {
      return 0;
    }
    return val;
  }

  void SetHtpContextInitAcceleration(bool enabled) {
    LrtQualcommOptionsSetHtpContextInitAcceleration(options_, enabled);
  }
  bool GetHtpContextInitAcceleration() {
    bool val = false;
    if (LrtQualcommOptionsGetHtpContextInitAcceleration(options_, &val) !=
        kLiteRtStatusOk) {
      return false;
    }
    return val;
  }

  void SetNumHvxThreads(std::uint32_t num_hvx_threads) {
    LrtQualcommOptionsSetNumHvxThreads(options_, num_hvx_threads);
  }
  std::uint32_t GetNumHvxThreads() {
    std::uint32_t val;
    auto status = LrtQualcommOptionsGetNumHvxThreads(options_, &val);
    if (status == kLiteRtStatusErrorNotFound) {
      return 0;
    }
    return val;
  }

  enum class OptimizationLevel : int {
    kOptimizeForInference = kHtpOptimizeForInference,
    kOptimizeForPrepare = kHtpOptimizeForPrepare,
    kOptimizeForInferenceO3 = kHtpOptimizeForInferenceO3,
  };

  void SetOptimizationLevel(OptimizationLevel optimization_level) {
    LrtQualcommOptionsSetOptimizationLevel(
        options_,
        static_cast<LrtQualcommOptionsOptimizationLevel>(optimization_level));
  }
  OptimizationLevel GetOptimizationLevel() {
    LrtQualcommOptionsOptimizationLevel val;
    auto status = LrtQualcommOptionsGetOptimizationLevel(options_, &val);
    if (status == kLiteRtStatusErrorNotFound) {
      return OptimizationLevel::kOptimizeForInferenceO3;
    }
    return static_cast<OptimizationLevel>(val);
  }

  enum class GraphPriority : int {
    kDefault = kLiteRTQualcommGraphPriorityDefault,
    kLow = kLiteRTQualcommGraphPriorityLow,
    kNormal = kLiteRTQualcommGraphPriorityNormal,
    kNormalHigh = kLiteRTQualcommGraphPriorityNormalHigh,
    kHigh = kLiteRTQualcommGraphPriorityHigh,
  };

  void SetGraphPriority(GraphPriority graph_priority) {
    LrtQualcommOptionsSetGraphPriority(
        options_, static_cast<LrtQualcommOptionsGraphPriority>(graph_priority));
  }
  GraphPriority GetGraphPriority() {
    LrtQualcommOptionsGraphPriority val;
    auto status = LrtQualcommOptionsGetGraphPriority(options_, &val);
    if (status == kLiteRtStatusErrorNotFound) {
      return GraphPriority::kDefault;
    }
    return static_cast<GraphPriority>(val);
  }

  enum class Backend : int {
    kUndefined = kLiteRtQualcommBackendUndefined,
    kGpu = kLiteRtQualcommBackendGpu,
    kHtp = kLiteRtQualcommBackendHtp,
    kDsp = kLiteRtQualcommBackendDsp,
    kIr = kLiteRtQualcommBackendIr,
    kLpai = kLiteRtQualcommBackendLpai,
  };

  void SetBackend(Backend backend) {
    LrtQualcommOptionsSetBackend(
        options_, static_cast<LrtQualcommOptionsBackend>(backend));
  }
  Backend GetBackend() {
    LrtQualcommOptionsBackend val;
    auto status = LrtQualcommOptionsGetBackend(options_, &val);
    if (status == kLiteRtStatusErrorNotFound) {
      return Backend::kHtp;
    }
    return static_cast<Backend>(val);
  }

  void SetSaverOutputDir(const std::string& saver_output_dir) {
    LrtQualcommOptionsSetSaverOutputDir(options_, saver_output_dir.c_str());
  }
  StringView GetSaverOutputDir() {
    const char* val;
    auto status = LrtQualcommOptionsGetSaverOutputDir(options_, &val);
    if (status == kLiteRtStatusErrorNotFound) {
      return "";
    }
    return val;
  }

  void SetSchematicDir(const std::string& schematic_dir) {
    LrtQualcommOptionsSetSchematicDir(options_, schematic_dir.c_str());
  }
  StringView GetSchematicDir() {
    const char* val;
    auto status = LrtQualcommOptionsGetSchematicDir(options_, &val);
    if (status == kLiteRtStatusErrorNotFound) {
      return "";
    }
    return val;
  }

  enum class GraphIOTensorMemType : int {
    kRaw = kLiteRtQualcommGraphIOTensorMemTypeRaw,
    kMemHandle = kLiteRtQualcommGraphIOTensorMemTypeMemHandle,
  };

  void SetGraphIOTensorMemType(GraphIOTensorMemType mem_type) {
    LrtQualcommOptionsSetGraphIOTensorMemType(
        options_,
        static_cast<LrtQualcommOptionsGraphIOTensorMemType>(mem_type));
  }

  GraphIOTensorMemType GetGraphIOTensorMemType() const {
    LrtQualcommOptionsGraphIOTensorMemType val;
    auto status = LrtQualcommOptionsGetGraphIOTensorMemType(options_, &val);
    if (status != kLiteRtStatusOk) {
      return GraphIOTensorMemType::kMemHandle;
    }
    return static_cast<GraphIOTensorMemType>(val);
  }

  struct CustomOpPackage {
    std::string name;
    std::string interface_provider;
    std::string compile_package_path;
    std::string dispatch_package_path;
    std::string target;
  };

  LiteRtStatus SetCustomOpPackage(const CustomOpPackage& custom_op_package) {
    return LrtQualcommOptionsSetCustomOpPackage(
        options_, custom_op_package.name.c_str(),
        custom_op_package.interface_provider.c_str(),
        custom_op_package.compile_package_path.c_str(),
        custom_op_package.dispatch_package_path.c_str(),
        custom_op_package.target.c_str());
  }

  CustomOpPackage GetCustomOpPackage() const {
    const char* name = "";
    const char* interface_provider = "";
    const char* compile_package_path = "";
    const char* dispatch_package_path = "";
    const char* target = "";
    auto status = LrtQualcommOptionsGetCustomOpPackage(
        options_, &name, &interface_provider, &compile_package_path,
        &dispatch_package_path, &target);
    if (status != kLiteRtStatusOk) {
      return {};
    }
    CustomOpPackage custom_op_package;
    custom_op_package.name = name;
    custom_op_package.interface_provider = interface_provider;
    custom_op_package.compile_package_path = compile_package_path;
    custom_op_package.dispatch_package_path = dispatch_package_path;
    custom_op_package.target = target;
    return custom_op_package;
  }

  // LPAI options.

  enum class LpaiTarget : int {
    kX86 = kLiteRtQualcommLpaiTargetX86,
    kArm = kLiteRtQualcommLpaiTargetArm,
    kAdsp = kLiteRtQualcommLpaiTargetAdsp,
    kTensilica = kLiteRtQualcommLpaiTargetTensilica,
  };

  void SetLpaiTarget(LpaiTarget lpai_target) {
    LrtQualcommOptionsSetLpaiTarget(
        options_, static_cast<LrtQualcommOptionsLpaiTarget>(lpai_target));
  }
  LpaiTarget GetLpaiTarget() {
    LrtQualcommOptionsLpaiTarget val;
    auto status = LrtQualcommOptionsGetLpaiTarget(options_, &val);
    if (status == kLiteRtStatusErrorNotFound) {
      return LpaiTarget::kAdsp;
    }
    return static_cast<LpaiTarget>(val);
  }

  void SetLpaiFps(std::uint32_t lpai_fps) {
    LrtQualcommOptionsSetLpaiFps(options_, lpai_fps);
  }
  std::uint32_t GetLpaiFps() {
    std::uint32_t val;
    auto status = LrtQualcommOptionsGetLpaiFps(options_, &val);
    if (status == kLiteRtStatusErrorNotFound) {
      return 1;
    }
    return val;
  }

  void SetLpaiFtrtRatio(std::uint32_t lpai_ftrt_ratio) {
    LrtQualcommOptionsSetLpaiFtrtRatio(options_, lpai_ftrt_ratio);
  }
  std::uint32_t GetLpaiFtrtRatio() {
    std::uint32_t val;
    auto status = LrtQualcommOptionsGetLpaiFtrtRatio(options_, &val);
    if (status == kLiteRtStatusErrorNotFound) {
      return 10;
    }
    return val;
  }

  enum class LpaiClientPerfType : int {
    kDefault = kLiteRtQualcommLpaiClientPerfTypeDefault,
    kRealTime = kLiteRtQualcommLpaiClientPerfTypeRealTime,
    kNonRealTime = kLiteRtQualcommLpaiClientPerfTypeNonRealTime,
  };

  void SetLpaiClientPerfType(LpaiClientPerfType lpai_client_perf_type) {
    LrtQualcommOptionsSetLpaiClientPerfType(
        options_, static_cast<LrtQualcommOptionsLpaiClientPerfType>(
                      lpai_client_perf_type));
  }
  LpaiClientPerfType GetLpaiClientPerfType() {
    LrtQualcommOptionsLpaiClientPerfType val;
    auto status = LrtQualcommOptionsGetLpaiClientPerfType(options_, &val);
    if (status == kLiteRtStatusErrorNotFound) {
      return LpaiClientPerfType::kDefault;
    }
    return static_cast<LpaiClientPerfType>(val);
  }

  enum class LpaiCoreAffinityType : int {
    kDefault = kLiteRtQualcommLpaiCoreAffinityTypeDefault,
    kSoft = kLiteRtQualcommLpaiCoreAffinityTypeSoft,
    kHard = kLiteRtQualcommLpaiCoreAffinityTypeHard,
  };

  void SetLpaiCoreAffinityType(LpaiCoreAffinityType lpai_core_affinity_type) {
    LrtQualcommOptionsSetLpaiCoreAffinityType(
        options_, static_cast<LrtQualcommOptionsLpaiCoreAffinityType>(
                      lpai_core_affinity_type));
  }
  LpaiCoreAffinityType GetLpaiCoreAffinityType() {
    LrtQualcommOptionsLpaiCoreAffinityType val;
    auto status = LrtQualcommOptionsGetLpaiCoreAffinityType(options_, &val);
    if (status == kLiteRtStatusErrorNotFound) {
      return LpaiCoreAffinityType::kDefault;
    }
    return static_cast<LpaiCoreAffinityType>(val);
  }

  void SetLpaiCoreSelection(std::uint32_t lpai_core_selection) {
    LrtQualcommOptionsSetLpaiCoreSelection(options_, lpai_core_selection);
  }
  std::uint32_t GetLpaiCoreSelection() {
    std::uint32_t val;
    auto status = LrtQualcommOptionsGetLpaiCoreSelection(options_, &val);
    if (status == kLiteRtStatusErrorNotFound) {
      return 0;
    }
    return val;
  }

  // Sets the directory where CPU host QNN SDK shared libraries
  // (libQnnSystem.so, libQnnHtp.so, etc.) are located. When set, this directory
  // takes top priority when loading QNN host libraries. If not set (or if
  // loading from this path fails), library loading falls back to the plugin
  // directory (shared_library_dir), and finally to standard system dynamic
  // loader search paths (preserving backward compatibility). Also acts as a
  // fallback directory for configuring ADSP_LIBRARY_PATH if dsp_skel_dir is not
  // explicitly set.
  void SetQnnLibDir(const std::string& qnn_lib_dir) {
    LrtQualcommOptionsSetQnnLibDir(options_, qnn_lib_dir.c_str());
  }

  // Retrieves the configured CPU host QNN shared library directory.
  // Returns an empty string if not set.
  // The returned view points into storage owned by the underlying options
  // object. It is invalidated by a subsequent call to SetQnnLibDir() or by the
  // destruction of the options object.
  StringView GetQnnLibDir() const {
    const char* val;
    auto status = LrtQualcommOptionsGetQnnLibDir(options_, &val);
    if (status == kLiteRtStatusErrorNotFound) {
      return "";
    }
    return val;
  }

  // Sets the directory where Hexagon DSP Skel shared libraries
  // (libQnnHtpV*Skel.so) are located. Used to configure ADSP_LIBRARY_PATH for
  // FastRPC.
  // When set, this directory takes top priority for ADSP_LIBRARY_PATH.
  // If not set, ADSP_LIBRARY_PATH falls back to qnn_lib_dir (if provided), and
  // finally to the plugin directory (shared_library_dir), preserving backward
  // compatibility.
  void SetDspSkelDir(const std::string& dsp_skel_dir) {
    LrtQualcommOptionsSetDspSkelDir(options_, dsp_skel_dir.c_str());
  }

  // Retrieves the configured DSP Skel shared library directory.
  // Returns an empty string if not set.
  // The returned view points into storage owned by the underlying options
  // object. It is invalidated by a subsequent call to SetDspSkelDir() or by the
  // destruction of the options object.
  StringView GetDspSkelDir() const {
    const char* val;
    auto status = LrtQualcommOptionsGetDspSkelDir(options_, &val);
    if (status == kLiteRtStatusErrorNotFound) {
      return "";
    }
    return val;
  }

  // Sets the desired input color encodings. Each entry is a colon-separated
  // string "tensor_name:encoding_in:encoding_out", e.g. "data:nv21:bgr".
  // Multiple entries may be provided as a comma-separated list via the
  // command-line flag or as a vector here.
  void SetDesiredInputColorEncodings(const std::vector<std::string>& entries) {
    std::vector<const char*> ptrs;
    ptrs.reserve(entries.size());
    for (const auto& e : entries) ptrs.push_back(e.c_str());
    LrtQualcommOptionsSetDesiredInputColorEncodings(options_, ptrs.data(),
                                                    ptrs.size());
  }

  std::vector<std::string> GetDesiredInputColorEncodings() const {
    const char** entries;
    size_t count;
    auto status = LrtQualcommOptionsGetDesiredInputColorEncodings(
        options_, &entries, &count);
    if (status != kLiteRtStatusOk || count == 0) return {};
    return std::vector<std::string>(entries, entries + count);
  }

 private:
  LrtQualcommOptions options_;
};

}  // namespace litert::qualcomm

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_CC_OPTIONS_LITERT_QUALCOMM_OPTIONS_H_
