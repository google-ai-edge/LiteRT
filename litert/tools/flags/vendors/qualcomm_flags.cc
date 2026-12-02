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

#include "litert/tools/flags/vendors/qualcomm_flags.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "absl/flags/flag.h"  // from @com_google_absl
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_options.h"
#include "litert/cc/options/litert_qualcomm_options.h"
#include "litert/tools/flags/flag_types.h"
#include "litert/tools/flags/options_parser_registry.h"

// NOLINTBEGIN(*alien-types*)
// TODO: Move absl parse/unparse function to same file as enum types if
// it becomes an issue.

ABSL_FLAG(litert::qualcomm::QualcommOptions::LogLevel, qualcomm_log_level,
          litert::qualcomm::QualcommOptions::LogLevel::kInfo,
          "Log level for Qualcomm.");

namespace litert::qualcomm {

bool AbslParseFlag(absl::string_view text, QualcommOptions::LogLevel* options,
                   std::string* error) {
  if (text == "off") {
    *options = QualcommOptions::LogLevel::kOff;
    return true;
  }
  if (text == "error") {
    *options = QualcommOptions::LogLevel::kError;
    return true;
  }
  if (text == "warn") {
    *options = QualcommOptions::LogLevel::kWarn;
    return true;
  }
  if (text == "info") {
    *options = QualcommOptions::LogLevel::kInfo;
    return true;
  }
  if (text == "verbose") {
    *options = QualcommOptions::LogLevel::kVerbose;
    return true;
  }
  if (text == "debug") {
    *options = QualcommOptions::LogLevel::kDebug;
    return true;
  }
  *error = "Unknown log level";
  return false;
}

std::string AbslUnparseFlag(QualcommOptions::LogLevel options) {
  switch (options) {
    case QualcommOptions::LogLevel::kOff:
      return "off";
    case QualcommOptions::LogLevel::kError:
      return "error";
    case QualcommOptions::LogLevel::kWarn:
      return "warn";
    case QualcommOptions::LogLevel::kInfo:
      return "info";
    case QualcommOptions::LogLevel::kVerbose:
      return "verbose";
    case QualcommOptions::LogLevel::kDebug:
      return "debug";
  }
}

}  // namespace litert::qualcomm

ABSL_FLAG(bool, qualcomm_enable_weight_sharing, false,
          "Whether to enable weight sharing, this is unsupported on mobile "
          "platforms.");

ABSL_FLAG(bool, qualcomm_enable_just_in_time, false,
          "Whether to enable Just-In-Time in QNN, bypassing serialization.");

ABSL_RETIRED_FLAG(
    bool, qualcomm_use_htp_preference, false,
    "DEPRECATED: Whether to transform a litert op into the HTP prefered "
    "pattern.");

ABSL_RETIRED_FLAG(
    bool, qualcomm_use_qint16_as_quint16, false,
    "DEPRECATED: Whether to automatically convert a quantized int16 "
    "model into a quantized uin16 model.");

ABSL_FLAG(bool, qualcomm_use_int64_bias_as_int32, true,
          "Whether to convert bias tensors of FullyConnected "
          "and Conv2D Ops from int64 to int32. Defaults to true.");

// Default should be
// litert::qualcomm::QualcommOptions::HtpPerformanceMode::kDefault since we need
// default performance model during compilation.
ABSL_FLAG(litert::qualcomm::QualcommOptions::HtpPerformanceMode,
          qualcomm_htp_performance_mode,
          litert::qualcomm::QualcommOptions::HtpPerformanceMode::kDefault,
          "HTP performance mode.");

ABSL_FLAG(litert::qualcomm::QualcommOptions::DspPerformanceMode,
          qualcomm_dsp_performance_mode,
          litert::qualcomm::QualcommOptions::DspPerformanceMode::kDefault,
          "DSP performance mode.");

ABSL_FLAG(litert::qualcomm::QualcommOptions::HtpPerfCtrlMode,
          qualcomm_htp_perf_ctrl_mode,
          litert::qualcomm::QualcommOptions::HtpPerfCtrlMode::kManual,
          "HTP performance control mode. 'manual' (default): upvote once when "
          "the context is ready and hold it for the context's lifetime. "
          "'auto': per-inference upvote with a 300ms debounced downvote. "
          "Only single-threaded (serialized) execution is supported: "
          "concurrent inferences share one device power vote and would "
          "interfere with each other.");

ABSL_FLAG(litert::qualcomm::QualcommOptions::HtpPdSession,
          qualcomm_htp_pd_session,
          litert::qualcomm::QualcommOptions::HtpPdSession::kUnsigned,
          "HTP Process Domain session. 'unsigned' (default) preserves the "
          "existing HTP device configuration. 'signed' is required on "
          "platforms that load signed HTP Skel libraries. 'adaptive' uses "
          "unsigned PD when supported, otherwise signed PD.");

ABSL_FLAG(litert::qualcomm::QualcommOptions::DspPerfCtrlMode,
          qualcomm_dsp_perf_ctrl_mode,
          litert::qualcomm::QualcommOptions::DspPerfCtrlMode::kManual,
          "DSP performance control mode. 'manual' (default): upvote once when "
          "the context is ready and hold it for the context's lifetime. "
          "'auto': per-inference upvote with a 300ms debounced downvote. "
          "Only single-threaded (serialized) execution is supported: "
          "concurrent inferences share one device power vote and would "
          "interfere with each other.");

ABSL_FLAG(litert::qualcomm::QualcommOptions::DspPdSession,
          qualcomm_dsp_pd_session,
          litert::qualcomm::QualcommOptions::DspPdSession::kUnsigned,
          "DSP Process Domain session. 'unsigned' (default) uses unsigned "
          "PD. 'signed' uses signed PD. 'adaptive' uses unsigned PD when "
          "supported, otherwise signed PD.");

ABSL_FLAG(litert::qualcomm::QualcommOptions::DspEncoding, qualcomm_dsp_encoding,
          litert::qualcomm::QualcommOptions::DspEncoding::kStatic,
          "DSP graph encoding. 'static' (default): more performant, less "
          "precise. 'dynamic': more precise, less performant.");

ABSL_FLAG(::litert::tools::IntList, qualcomm_dump_tensor_ids, {},
          "Debug Feature. Ids to dump as outputs. Comma-separated list of "
          "string. Use -1 to dump all op outputs.");
ABSL_FLAG(
    std::string, qualcomm_tensor_dump_dir, "",
    "Directory for tensor dumps during inference. Select tensors at compile "
    "time with --qualcomm_dump_tensor_ids. Empty uses dumped_tensors/ in the "
    "current working directory.");
namespace litert::qualcomm {

bool AbslParseFlag(absl::string_view text,
                   QualcommOptions::HtpPerformanceMode* options,
                   std::string* error) {
  if (text == "default") {
    *options = QualcommOptions::HtpPerformanceMode::kDefault;
    return true;
  }
  if (text == "sustained_high_performance") {
    *options = QualcommOptions::HtpPerformanceMode::kSustainedHighPerformance;
    return true;
  }
  if (text == "burst") {
    *options = QualcommOptions::HtpPerformanceMode::kBurst;
    return true;
  }
  if (text == "high_performance") {
    *options = QualcommOptions::HtpPerformanceMode::kHighPerformance;
    return true;
  }
  if (text == "power_saver") {
    *options = QualcommOptions::HtpPerformanceMode::kPowerSaver;
    return true;
  }
  if (text == "low_power_saver") {
    *options = QualcommOptions::HtpPerformanceMode::kLowPowerSaver;
    return true;
  }
  if (text == "high_power_saver") {
    *options = QualcommOptions::HtpPerformanceMode::kHighPowerSaver;
    return true;
  }
  if (text == "low_balanced") {
    *options = QualcommOptions::HtpPerformanceMode::kLowBalanced;
    return true;
  }
  if (text == "balanced") {
    *options = QualcommOptions::HtpPerformanceMode::kBalanced;
    return true;
  }
  if (text == "extreme_power_saver") {
    *options = QualcommOptions::HtpPerformanceMode::kExtremePowerSaver;
    return true;
  }
  *error = "Unknown htp performance mode";
  return false;
}

std::string AbslUnparseFlag(QualcommOptions::HtpPerformanceMode options) {
  switch (options) {
    case QualcommOptions::HtpPerformanceMode::kDefault:
      return "default";
    case QualcommOptions::HtpPerformanceMode::kSustainedHighPerformance:
      return "sustained_high_performance";
    case QualcommOptions::HtpPerformanceMode::kBurst:
      return "burst";
    case QualcommOptions::HtpPerformanceMode::kHighPerformance:
      return "high_performance";
    case QualcommOptions::HtpPerformanceMode::kPowerSaver:
      return "power_saver";
    case QualcommOptions::HtpPerformanceMode::kLowPowerSaver:
      return "low_power_saver";
    case QualcommOptions::HtpPerformanceMode::kHighPowerSaver:
      return "high_power_saver";
    case QualcommOptions::HtpPerformanceMode::kLowBalanced:
      return "low_balanced";
    case QualcommOptions::HtpPerformanceMode::kBalanced:
      return "balanced";
    case QualcommOptions::HtpPerformanceMode::kExtremePowerSaver:
      return "extreme_power_saver";
  }
}

bool AbslParseFlag(absl::string_view text,
                   QualcommOptions::DspPerformanceMode* options,
                   std::string* error) {
  if (text == "default") {
    *options = QualcommOptions::DspPerformanceMode::kDefault;
    return true;
  }
  if (text == "sustained_high_performance") {
    *options = QualcommOptions::DspPerformanceMode::kSustainedHighPerformance;
    return true;
  }
  if (text == "burst") {
    *options = QualcommOptions::DspPerformanceMode::kBurst;
    return true;
  }
  if (text == "high_performance") {
    *options = QualcommOptions::DspPerformanceMode::kHighPerformance;
    return true;
  }
  if (text == "power_saver") {
    *options = QualcommOptions::DspPerformanceMode::kPowerSaver;
    return true;
  }
  if (text == "low_power_saver") {
    *options = QualcommOptions::DspPerformanceMode::kLowPowerSaver;
    return true;
  }
  if (text == "high_power_saver") {
    *options = QualcommOptions::DspPerformanceMode::kHighPowerSaver;
    return true;
  }
  if (text == "low_balanced") {
    *options = QualcommOptions::DspPerformanceMode::kLowBalanced;
    return true;
  }
  if (text == "balanced") {
    *options = QualcommOptions::DspPerformanceMode::kBalanced;
    return true;
  }
  *error = "Unknown dsp performance mode";
  return false;
}

std::string AbslUnparseFlag(QualcommOptions::DspPerformanceMode options) {
  switch (options) {
    case QualcommOptions::DspPerformanceMode::kDefault:
      return "default";
    case QualcommOptions::DspPerformanceMode::kSustainedHighPerformance:
      return "sustained_high_performance";
    case QualcommOptions::DspPerformanceMode::kBurst:
      return "burst";
    case QualcommOptions::DspPerformanceMode::kHighPerformance:
      return "high_performance";
    case QualcommOptions::DspPerformanceMode::kPowerSaver:
      return "power_saver";
    case QualcommOptions::DspPerformanceMode::kLowPowerSaver:
      return "low_power_saver";
    case QualcommOptions::DspPerformanceMode::kHighPowerSaver:
      return "high_power_saver";
    case QualcommOptions::DspPerformanceMode::kLowBalanced:
      return "low_balanced";
    case QualcommOptions::DspPerformanceMode::kBalanced:
      return "balanced";
  }
}

bool AbslParseFlag(absl::string_view text,
                   QualcommOptions::HtpPerfCtrlMode* options,
                   std::string* error) {
  if (text == "manual") {
    *options = QualcommOptions::HtpPerfCtrlMode::kManual;
    return true;
  }
  if (text == "auto") {
    *options = QualcommOptions::HtpPerfCtrlMode::kAuto;
    return true;
  }
  *error = "Unknown htp_perf_ctrl_mode; valid values: manual, auto";
  return false;
}

std::string AbslUnparseFlag(QualcommOptions::HtpPerfCtrlMode options) {
  switch (options) {
    case QualcommOptions::HtpPerfCtrlMode::kManual:
      return "manual";
    case QualcommOptions::HtpPerfCtrlMode::kAuto:
      return "auto";
    default:
      return "manual";
  }
}

bool AbslParseFlag(absl::string_view text, QualcommOptions::HtpPdSession* out,
                   std::string* error) {
  if (text == "unsigned") {
    *out = QualcommOptions::HtpPdSession::kUnsigned;
    return true;
  }
  if (text == "signed") {
    *out = QualcommOptions::HtpPdSession::kSigned;
    return true;
  }
  if (text == "adaptive") {
    *out = QualcommOptions::HtpPdSession::kAdaptive;
    return true;
  }
  *error = "Unknown htp_pd_session; valid values: unsigned, signed, adaptive";
  return false;
}

std::string AbslUnparseFlag(QualcommOptions::HtpPdSession value) {
  switch (value) {
    case QualcommOptions::HtpPdSession::kUnsigned:
      return "unsigned";
    case QualcommOptions::HtpPdSession::kSigned:
      return "signed";
    case QualcommOptions::HtpPdSession::kAdaptive:
      return "adaptive";
  }
  ABSL_CHECK(false) << "Unknown HtpPdSession: " << static_cast<int>(value);
}

bool AbslParseFlag(absl::string_view text,
                   QualcommOptions::DspPerfCtrlMode* options,
                   std::string* error) {
  if (text == "manual") {
    *options = QualcommOptions::DspPerfCtrlMode::kManual;
    return true;
  }
  if (text == "auto") {
    *options = QualcommOptions::DspPerfCtrlMode::kAuto;
    return true;
  }
  *error = "Unknown dsp_perf_ctrl_mode; valid values: manual, auto";
  return false;
}

std::string AbslUnparseFlag(QualcommOptions::DspPerfCtrlMode options) {
  switch (options) {
    case QualcommOptions::DspPerfCtrlMode::kManual:
      return "manual";
    case QualcommOptions::DspPerfCtrlMode::kAuto:
      return "auto";
    default:
      return "manual";
  }
}

bool AbslParseFlag(absl::string_view text, QualcommOptions::DspPdSession* out,
                   std::string* error) {
  if (text == "unsigned") {
    *out = QualcommOptions::DspPdSession::kUnsigned;
    return true;
  }
  if (text == "signed") {
    *out = QualcommOptions::DspPdSession::kSigned;
    return true;
  }
  if (text == "adaptive") {
    *out = QualcommOptions::DspPdSession::kAdaptive;
    return true;
  }
  *error = "Unknown dsp_pd_session; valid values: unsigned, signed, adaptive";
  return false;
}

std::string AbslUnparseFlag(QualcommOptions::DspPdSession value) {
  switch (value) {
    case QualcommOptions::DspPdSession::kUnsigned:
      return "unsigned";
    case QualcommOptions::DspPdSession::kSigned:
      return "signed";
    case QualcommOptions::DspPdSession::kAdaptive:
      return "adaptive";
  }
  ABSL_CHECK(false) << "Unknown DspPdSession: " << static_cast<int>(value);
}

bool AbslParseFlag(absl::string_view text,
                   QualcommOptions::DspEncoding* dsp_encoding,
                   std::string* error) {
  if (text == "static") {
    *dsp_encoding = QualcommOptions::DspEncoding::kStatic;
    return true;
  }
  if (text == "dynamic") {
    *dsp_encoding = QualcommOptions::DspEncoding::kDynamic;
    return true;
  }
  *error = "Unknown dsp_encoding; valid values: static, dynamic";
  return false;
}

std::string AbslUnparseFlag(QualcommOptions::DspEncoding dsp_encoding) {
  switch (dsp_encoding) {
    case QualcommOptions::DspEncoding::kStatic:
      return "static";
    case QualcommOptions::DspEncoding::kDynamic:
      return "dynamic";
    default:
      return "static";
  }
}

}  // namespace litert::qualcomm

ABSL_FLAG(litert::qualcomm::QualcommOptions::GraphIOTensorMemType,
          qualcomm_graph_io_tensor_mem_type,
          litert::qualcomm::QualcommOptions::GraphIOTensorMemType::kMemHandle,
          "Specifies mem type to be used for input and output tensors during "
          "graph creation. Valid settings:\"raw\" and \"memhandle\"");

namespace litert::qualcomm {

bool AbslParseFlag(absl::string_view text,
                   QualcommOptions::GraphIOTensorMemType* memory_type,
                   std::string* error) {
  if (text == "raw") {
    *memory_type = QualcommOptions::GraphIOTensorMemType::kRaw;
    return true;
  }
  if (text == "memhandle") {
    *memory_type = QualcommOptions::GraphIOTensorMemType::kMemHandle;
    return true;
  }
  *error = "Unknown graph input output tensor mem type";
  return false;
}

std::string AbslUnparseFlag(QualcommOptions::GraphIOTensorMemType memory_type) {
  switch (memory_type) {
    case QualcommOptions::GraphIOTensorMemType::kRaw:
      return "raw";
    case QualcommOptions::GraphIOTensorMemType::kMemHandle:
      return "memhandle";
    default:
      ABSL_CHECK(false) << "Unknown GraphIOTensorMemType: "
                        << static_cast<int>(memory_type);
  }
}
}  // namespace litert::qualcomm

ABSL_FLAG(litert::qualcomm::QualcommOptions::Profiling, qualcomm_profiling,
          litert::qualcomm::QualcommOptions::Profiling::kOff,
          "QNN profiling mode");

namespace litert::qualcomm {

bool AbslParseFlag(absl::string_view text, QualcommOptions::Profiling* options,
                   std::string* error) {
  if (text == "off") {
    *options = QualcommOptions::Profiling::kOff;
    return true;
  }
  if (text == "basic") {
    *options = QualcommOptions::Profiling::kBasic;
    return true;
  }
  if (text == "detailed") {
    *options = QualcommOptions::Profiling::kDetailed;
    return true;
  }
  if (text == "linting") {
    *options = QualcommOptions::Profiling::kLinting;
    return true;
  }
  if (text == "optrace") {
    *options = QualcommOptions::Profiling::kOptrace;
    return true;
  }
  *error = "Unknown htp performance mode";
  return false;
}

std::string AbslUnparseFlag(QualcommOptions::Profiling options) {
  switch (options) {
    case QualcommOptions::Profiling::kOff:
      return "off";
    case QualcommOptions::Profiling::kBasic:
      return "basic";
    case QualcommOptions::Profiling::kDetailed:
      return "detailed";
    case QualcommOptions::Profiling::kLinting:
      return "linting";
    case QualcommOptions::Profiling::kOptrace:
      return "optrace";
  }
}

}  // namespace litert::qualcomm

ABSL_FLAG(
    std::string, qualcomm_ir_json_dir, "",
    "Qnn IR JSON directory. If provided, you can obtain Qnn IR in Qnn JSON "
    "format.");

ABSL_FLAG(
    std::string, qualcomm_dlc_dir, "",
    "DLC directory. If provided, you can obtain Qnn graphs in DLC format.");

ABSL_FLAG(litert::qualcomm::QualcommOptions::IrExportFormat,
          qualcomm_ir_export_format,
          litert::qualcomm::QualcommOptions::IrExportFormat::kDefault,
          "QNN IR DLC export format. Valid settings: 'default', "
          "'strip_quant'. 'strip_quant' requires the IR backend.");

ABSL_FLAG(std::string, qualcomm_graph_transform, "",
          "Comma-separated list of graph transform options to apply, e.g. "
          "\"option1,option2\".");

ABSL_FLAG(uint32_t, qualcomm_vtcm_size, 0,
          "The vtcm size of the target device. If this option is set to 0, the "
          "max size of vtcm size will be used.");

ABSL_FLAG(uint32_t, qualcomm_htp_device_id, 0,
          "The HTP device ID to select from QNN platform information. "
          "A nonzero value requires a matching platform-reported device; 0 "
          "leaves device selection to QNN's default configuration.");

ABSL_FLAG(uint32_t, qualcomm_htp_file_read_memory_budget_mb, 0,
          "Caps the host memory (MB) used to read a context binary during HTP "
          "deserialization. 0 disables the feature (default). A smaller budget "
          "may reduce peak host RSS and increase initialization time.");

ABSL_FLAG(
    bool, qualcomm_htp_context_init_acceleration, false,
    "Use all HTP hardware threads to accelerate context-binary "
    "deserialization. This can contend with concurrent HTP graph execution.");

ABSL_FLAG(uint32_t, qualcomm_num_hvx_thread, 0,
          "The number of hvx threads for the target device. If this option is "
          "set to 0, the max number of hvx threads will be used.");

ABSL_FLAG(litert::qualcomm::QualcommOptions::OptimizationLevel,
          qualcomm_optimization_level,
          litert::qualcomm::QualcommOptions::OptimizationLevel::
              kOptimizeForInferenceO3,
          "QNN optimization level");

ABSL_FLAG(litert::qualcomm::QualcommOptions::GraphPriority,
          qualcomm_graph_priority,
          litert::qualcomm::QualcommOptions::GraphPriority::kDefault,
          "QNN graph priority. 'default' maps to QNN_PRIORITY_NORMAL. "
          "Effective at both compile and dispatch time; on HTP the "
          "dispatch-time value wins.");

ABSL_FLAG(std::string, qualcomm_saver_output_dir, "",
          "Saver output directory. If provided, you can obtain saver_output.c "
          "and params.bin. Saver records all QNN API calls into files which "
          "can be replayed on any QNN backend. See Qualcomm "
          "AI Runtime (QAIRT) SDK document for more details.");

ABSL_FLAG(std::string, qualcomm_schematic_dir, "",
          "Qualcomm schematic directory. If provided, you can obtain "
          "schematic.bin for optrace.");

ABSL_FLAG(std::string, qualcomm_qnn_lib_dir, "",
          "Path to directory containing CPU host QNN shared libraries "
          "(libQnnSystem.so, libQnnHtp.so, etc.). If not set, falls back to "
          "the plugin directory (shared_library_dir), then to standard system "
          "loader paths.");

ABSL_FLAG(std::string, qualcomm_dsp_skel_dir, "",
          "Path to directory containing Hexagon DSP Skel shared libraries "
          "(libQnnHtpV*Skel.so) used to configure ADSP_LIBRARY_PATH for "
          "FastRPC. If not set, falls back to qualcomm_qnn_lib_dir, then to "
          "the plugin directory (shared_library_dir).");

namespace litert::qualcomm {

bool AbslParseFlag(absl::string_view text,
                   QualcommOptions::OptimizationLevel* optimization_level,
                   std::string* error) {
  if (text == "O1") {
    *optimization_level =
        QualcommOptions::OptimizationLevel::kOptimizeForInference;
    return true;
  }
  if (text == "O2") {
    *optimization_level =
        QualcommOptions::OptimizationLevel::kOptimizeForPrepare;
    return true;
  }
  if (text == "O3") {
    *optimization_level =
        QualcommOptions::OptimizationLevel::kOptimizeForInferenceO3;
    return true;
  }
  *error = "Unknown optimization level";
  return false;
}

bool AbslParseFlag(absl::string_view text,
                   QualcommOptions::GraphPriority* graph_priority,
                   std::string* error) {
  if (text == "default") {
    *graph_priority = QualcommOptions::GraphPriority::kDefault;
    return true;
  }
  if (text == "low") {
    *graph_priority = QualcommOptions::GraphPriority::kLow;
    return true;
  }
  if (text == "normal") {
    *graph_priority = QualcommOptions::GraphPriority::kNormal;
    return true;
  }
  if (text == "normal_high") {
    *graph_priority = QualcommOptions::GraphPriority::kNormalHigh;
    return true;
  }
  if (text == "high") {
    *graph_priority = QualcommOptions::GraphPriority::kHigh;
    return true;
  }
  *error = "Unknown graph priority";
  return false;
}

std::string AbslUnparseFlag(QualcommOptions::GraphPriority graph_priority) {
  switch (graph_priority) {
    case QualcommOptions::GraphPriority::kDefault:
      return "default";
    case QualcommOptions::GraphPriority::kLow:
      return "low";
    case QualcommOptions::GraphPriority::kNormal:
      return "normal";
    case QualcommOptions::GraphPriority::kNormalHigh:
      return "normal_high";
    case QualcommOptions::GraphPriority::kHigh:
      return "high";
  }
  return "default";
}

bool AbslParseFlag(absl::string_view text,
                   QualcommOptions::IrExportFormat* ir_export_format,
                   std::string* error) {
  if (text == "default") {
    *ir_export_format = QualcommOptions::IrExportFormat::kDefault;
    return true;
  }
  if (text == "strip_quant") {
    *ir_export_format = QualcommOptions::IrExportFormat::kStripQuant;
    return true;
  }
  *error = "Unknown IR export format";
  return false;
}

std::string AbslUnparseFlag(
    QualcommOptions::IrExportFormat ir_export_format) {
  switch (ir_export_format) {
    case QualcommOptions::IrExportFormat::kDefault:
      return "default";
    case QualcommOptions::IrExportFormat::kStripQuant:
      return "strip_quant";
  }
  return "default";
}

std::string AbslUnparseFlag(
    QualcommOptions::OptimizationLevel optimization_level) {
  switch (optimization_level) {
    case QualcommOptions::OptimizationLevel::kOptimizeForInference:
      return "O1";
    case QualcommOptions::OptimizationLevel::kOptimizeForPrepare:
      return "O2";
    case QualcommOptions::OptimizationLevel::kOptimizeForInferenceO3:
      return "O3";
  }
  return "O1";
}

}  // namespace litert::qualcomm

ABSL_FLAG(bool, qualcomm_use_conv_hmx, true,
          "When using short conv hmx, one might have better performance, but "
          "convolution that have short depth and/or weights that are not "
          "symmetric could exhibit inaccurate results.");

ABSL_FLAG(bool, qualcomm_use_fold_relu, true,
          "When using fold relu, one might have better performance. This "
          "optimization is correct when quantization ranges for convolution "
          "are equal to or are subset of the Relu operation.");

namespace litert::qualcomm {

bool AbslParseFlag(absl::string_view text, QualcommOptions::OpNameFormat* out,
                   std::string* error) {
  if (text == "basic") {
    *out = QualcommOptions::OpNameFormat::kBasic;
    return true;
  }
  if (text == "detailed") {
    *out = QualcommOptions::OpNameFormat::kDetailed;
    return true;
  }
  *error = "Unknown op_name_format; expected \"detailed\" or \"basic\"";
  return false;
}

std::string AbslUnparseFlag(QualcommOptions::OpNameFormat v) {
  switch (v) {
    case QualcommOptions::OpNameFormat::kBasic:
      return "basic";
    case QualcommOptions::OpNameFormat::kDetailed:
      return "detailed";
  }
  return "basic";
}

}  // namespace litert::qualcomm

ABSL_FLAG(
    litert::qualcomm::QualcommOptions::OpNameFormat, qualcomm_op_name_format,
    litert::qualcomm::QualcommOptions::OpNameFormat::kBasic,
    "Op name format for QNN graph ops. \"detailed\" includes the "
    "tensor-path namespace prefix and LiteRt op ID suffix, giving "
    "full traceability at the cost of longer op names. \"basic\" "
    "omits them, producing shorter op names.");

ABSL_FLAG(bool, qualcomm_htp_dlbc, false,
          "Enable HTP DLBC input compression.");

ABSL_FLAG(bool, qualcomm_htp_dlbc_weights, false,
          "Enable HTP DLBC weight compression.");

ABSL_FLAG(
    std::int32_t, qualcomm_htp_p_point, 0,
    "P points are experimental (HTP backend with O3 only) and map to "
    "predefined compiler configurations affecting latency and DRAM bandwidth.");

ABSL_FLAG(std::int32_t, qualcomm_htp_weight_sharing_channel_tile_size, 0,
          "Channel tile size used by weight sharing during graph finalization. "
          "A value of 0 disables this config.");

ABSL_FLAG(litert::qualcomm::QualcommOptions::Backend, qualcomm_backend,
          litert::qualcomm::QualcommOptions::Backend::kHtp,
          "QNN backend to use.");

namespace litert::qualcomm {

bool AbslParseFlag(absl::string_view text, QualcommOptions::Backend* options,
                   std::string* error) {
  if (text == "gpu") {
    *options = QualcommOptions::Backend::kGpu;
    return true;
  }
  if (text == "htp") {
    *options = QualcommOptions::Backend::kHtp;
    return true;
  }
  if (text == "dsp") {
    *options = QualcommOptions::Backend::kDsp;
    return true;
  }
  if (text == "ir") {
    *options = QualcommOptions::Backend::kIr;
    return true;
  }
  if (text == "lpai") {
    *options = QualcommOptions::Backend::kLpai;
    return true;
  }
  *error = "Unknown QNN backend";
  return false;
}

std::string AbslUnparseFlag(QualcommOptions::Backend options) {
  switch (options) {
    case QualcommOptions::Backend::kUndefined:
      return "undefined";
    case QualcommOptions::Backend::kGpu:
      return "gpu";
    case QualcommOptions::Backend::kHtp:
      return "htp";
    case QualcommOptions::Backend::kDsp:
      return "dsp";
    case QualcommOptions::Backend::kIr:
      return "ir";
    case QualcommOptions::Backend::kLpai:
      return "lpai";
  }
}

}  // namespace litert::qualcomm
// NOLINTEND(*alien-types*)

// LPAI OPTIONS ////////////////////////////////////////////////////////////////

// NOLINTBEGIN(*alien-types*)
ABSL_FLAG(litert::qualcomm::QualcommOptions::LpaiTarget, qualcomm_lpai_target,
          litert::qualcomm::QualcommOptions::LpaiTarget::kAdsp,
          "LPAI target environment. Valid settings: \"x86\", "
          "\"arm\", \"adsp\", \"tensilica\".");

ABSL_FLAG(uint32_t, qualcomm_lpai_fps, 1,
          "LPAI target inference rate (invocations per second).");

ABSL_FLAG(uint32_t, qualcomm_lpai_ftrt_ratio, 10,
          "LPAI faster-than-real-time ratio.");

ABSL_FLAG(litert::qualcomm::QualcommOptions::LpaiClientPerfType,
          qualcomm_lpai_client_perf_type,
          litert::qualcomm::QualcommOptions::LpaiClientPerfType::kDefault,
          "LPAI client perf type. Valid settings: \"default\", \"real_time\", "
          "\"non_real_time\".");

ABSL_FLAG(litert::qualcomm::QualcommOptions::LpaiCoreAffinityType,
          qualcomm_lpai_core_affinity_type,
          litert::qualcomm::QualcommOptions::LpaiCoreAffinityType::kDefault,
          "LPAI core affinity. Valid settings: \"default\", \"soft\", "
          "\"hard\".");

ABSL_FLAG(uint32_t, qualcomm_lpai_core_selection, 0,
          "LPAI core selection bitmask: 0x01 = core 0, 0x02 = core 1, 0 = no "
          "preference.");

namespace litert::qualcomm {

bool AbslParseFlag(absl::string_view text, QualcommOptions::LpaiTarget* options,
                   std::string* error) {
  if (text == "x86") {
    *options = QualcommOptions::LpaiTarget::kX86;
    return true;
  }
  if (text == "arm") {
    *options = QualcommOptions::LpaiTarget::kArm;
    return true;
  }
  if (text == "adsp") {
    *options = QualcommOptions::LpaiTarget::kAdsp;
    return true;
  }
  if (text == "tensilica") {
    *options = QualcommOptions::LpaiTarget::kTensilica;
    return true;
  }
  *error = "Unknown LPAI target environment";
  return false;
}

std::string AbslUnparseFlag(QualcommOptions::LpaiTarget options) {
  switch (options) {
    case QualcommOptions::LpaiTarget::kX86:
      return "x86";
    case QualcommOptions::LpaiTarget::kArm:
      return "arm";
    case QualcommOptions::LpaiTarget::kAdsp:
      return "adsp";
    case QualcommOptions::LpaiTarget::kTensilica:
      return "tensilica";
  }
}

bool AbslParseFlag(absl::string_view text,
                   QualcommOptions::LpaiClientPerfType* options,
                   std::string* error) {
  if (text == "default") {
    *options = QualcommOptions::LpaiClientPerfType::kDefault;
    return true;
  }
  if (text == "real_time") {
    *options = QualcommOptions::LpaiClientPerfType::kRealTime;
    return true;
  }
  if (text == "non_real_time") {
    *options = QualcommOptions::LpaiClientPerfType::kNonRealTime;
    return true;
  }
  *error = "Unknown LPAI client perf type";
  return false;
}

std::string AbslUnparseFlag(QualcommOptions::LpaiClientPerfType options) {
  switch (options) {
    case QualcommOptions::LpaiClientPerfType::kDefault:
      return "default";
    case QualcommOptions::LpaiClientPerfType::kRealTime:
      return "real_time";
    case QualcommOptions::LpaiClientPerfType::kNonRealTime:
      return "non_real_time";
  }
}

bool AbslParseFlag(absl::string_view text,
                   QualcommOptions::LpaiCoreAffinityType* options,
                   std::string* error) {
  if (text == "default") {
    *options = QualcommOptions::LpaiCoreAffinityType::kDefault;
    return true;
  }
  if (text == "soft") {
    *options = QualcommOptions::LpaiCoreAffinityType::kSoft;
    return true;
  }
  if (text == "hard") {
    *options = QualcommOptions::LpaiCoreAffinityType::kHard;
    return true;
  }
  *error = "Unknown LPAI core affinity type";
  return false;
}

std::string AbslUnparseFlag(QualcommOptions::LpaiCoreAffinityType options) {
  switch (options) {
    case QualcommOptions::LpaiCoreAffinityType::kDefault:
      return "default";
    case QualcommOptions::LpaiCoreAffinityType::kSoft:
      return "soft";
    case QualcommOptions::LpaiCoreAffinityType::kHard:
      return "hard";
  }
}

}  // namespace litert::qualcomm

ABSL_FLAG(
    litert::qualcomm::QualcommOptions::CustomOpPackage,
    qualcomm_custom_op_package, {},
    "Custom op package settings as key:value pairs separated by ';'. "
    "Required keys: name, interface_provider, compile_package_path, "
    "dispatch_package_path, target. "
    "target MUST match the chosen QNN backend (e.g., 'HTP' for the HTP "
    "backend, 'GPU' for the GPU backend). "
    "For compiler plugin, name/interface_provider/compile_package_path are "
    "used. For dispatch plugin, name/interface_provider/"
    "dispatch_package_path/target are used. Example: "
    "\"name:TestPackage;interface_provider:Provider;compile_package_path:"
    "libQnnTestPackage.so;dispatch_package_path:"
    "libQnnTestPackage.so;target:HTP;\"");

namespace litert::qualcomm {

bool AbslParseFlag(absl::string_view text,
                   QualcommOptions::CustomOpPackage* options,
                   std::string* error) {
  if (!text.empty()) {
    size_t start = 0;
    while (start <= text.size()) {
      const size_t end = text.find(';', start);
      const size_t token_end =
          end == absl::string_view::npos ? text.size() : end;
      const absl::string_view token = text.substr(start, token_end - start);
      start = token_end + 1;

      if (token.empty()) {
        continue;
      }

      const size_t colon_pos = token.find(':');
      if (colon_pos == absl::string_view::npos) {
        *error = "Invalid custom op package flag.";
        return false;
      }

      const absl::string_view key = token.substr(0, colon_pos);
      const absl::string_view value = token.substr(colon_pos + 1);
      if (key == "name") {
        options->name = value;
      } else if (key == "interface_provider") {
        options->interface_provider = value;
      } else if (key == "compile_package_path") {
        options->compile_package_path = value;
      } else if (key == "dispatch_package_path") {
        options->dispatch_package_path = value;
      } else if (key == "target") {
        options->target = value;
      } else {
        *error = "Unsupported key in custom op package flag.";
        return false;
      }
    }
  }
  return true;
}

std::string AbslUnparseFlag(QualcommOptions::CustomOpPackage options) {
  std::string value;
  value.reserve(256);
  auto append_pair = [&value](absl::string_view key, absl::string_view val) {
    value.append(key).append(":").append(val).append(";");
  };

  append_pair("name", options.name);
  append_pair("interface_provider", options.interface_provider);
  append_pair("compile_package_path", options.compile_package_path);
  append_pair("dispatch_package_path", options.dispatch_package_path);
  append_pair("target", options.target);
  return value;
}

}  // namespace litert::qualcomm

// NOLINTEND(*alien-types*)

namespace litert::qualcomm {

Expected<void> UpdateQualcommOptionsFromFlags(QualcommOptions& opts) {
  const auto weight_share = absl::GetFlag(FLAGS_qualcomm_enable_weight_sharing);
  opts.SetEnableWeightSharing(weight_share);

  const auto just_in_time = absl::GetFlag(FLAGS_qualcomm_enable_just_in_time);
  opts.SetEnableJustInTime(just_in_time);

  const auto log_level = absl::GetFlag(FLAGS_qualcomm_log_level);
  opts.SetLogLevel(log_level);

  const auto use_int64_bias_as_int32 =
      absl::GetFlag(FLAGS_qualcomm_use_int64_bias_as_int32);
  opts.SetUseInt64BiasAsInt32(use_int64_bias_as_int32);

  const auto htp_performance_mode =
      absl::GetFlag(FLAGS_qualcomm_htp_performance_mode);
  opts.SetHtpPerformanceMode(htp_performance_mode);

  const auto dsp_performance_mode =
      absl::GetFlag(FLAGS_qualcomm_dsp_performance_mode);
  opts.SetDspPerformanceMode(dsp_performance_mode);

  const auto htp_perf_ctrl_mode =
      absl::GetFlag(FLAGS_qualcomm_htp_perf_ctrl_mode);
  opts.SetHtpPerfCtrlMode(htp_perf_ctrl_mode);

  const auto htp_pd_session = absl::GetFlag(FLAGS_qualcomm_htp_pd_session);
  opts.SetHtpPdSession(htp_pd_session);

  const auto dsp_perf_ctrl_mode =
      absl::GetFlag(FLAGS_qualcomm_dsp_perf_ctrl_mode);
  opts.SetDspPerfCtrlMode(dsp_perf_ctrl_mode);

  const auto dsp_pd_session = absl::GetFlag(FLAGS_qualcomm_dsp_pd_session);
  opts.SetDspPdSession(dsp_pd_session);

  const auto dsp_encoding = absl::GetFlag(FLAGS_qualcomm_dsp_encoding);
  opts.SetDspEncoding(dsp_encoding);

  const auto profiling = absl::GetFlag(FLAGS_qualcomm_profiling);
  opts.SetProfiling(profiling);

  const auto dump_tensor_ids =
      absl::GetFlag(FLAGS_qualcomm_dump_tensor_ids).elements;
  opts.SetDumpTensorIds(dump_tensor_ids);
  opts.SetTensorDumpDir(absl::GetFlag(FLAGS_qualcomm_tensor_dump_dir));

  const std::string ir_json_dir = absl::GetFlag(FLAGS_qualcomm_ir_json_dir);
  opts.SetIrJsonDir(ir_json_dir);

  const std::string dlc_dir = absl::GetFlag(FLAGS_qualcomm_dlc_dir);
  opts.SetDlcDir(dlc_dir);

  const auto ir_export_format =
      absl::GetFlag(FLAGS_qualcomm_ir_export_format);
  opts.SetIrExportFormat(ir_export_format);

  const std::string graph_transform =
      absl::GetFlag(FLAGS_qualcomm_graph_transform);
  opts.SetGraphTransform(graph_transform);

  const auto vtcm_size = absl::GetFlag(FLAGS_qualcomm_vtcm_size);
  opts.SetVtcmSize(vtcm_size);

  const auto htp_device_id = absl::GetFlag(FLAGS_qualcomm_htp_device_id);
  opts.SetHtpDeviceId(htp_device_id);

  const auto htp_file_read_memory_budget_mb =
      absl::GetFlag(FLAGS_qualcomm_htp_file_read_memory_budget_mb);
  opts.SetHtpFileReadMemoryBudgetMB(htp_file_read_memory_budget_mb);

  const auto htp_context_init_acceleration =
      absl::GetFlag(FLAGS_qualcomm_htp_context_init_acceleration);
  opts.SetHtpContextInitAcceleration(htp_context_init_acceleration);

  const auto num_hvx_threads = absl::GetFlag(FLAGS_qualcomm_num_hvx_thread);
  opts.SetNumHvxThreads(num_hvx_threads);

  const auto optimization_level =
      absl::GetFlag(FLAGS_qualcomm_optimization_level);
  opts.SetOptimizationLevel(optimization_level);

  const auto graph_priority = absl::GetFlag(FLAGS_qualcomm_graph_priority);
  opts.SetGraphPriority(graph_priority);

  const auto use_conv_hmx = absl::GetFlag(FLAGS_qualcomm_use_conv_hmx);
  opts.SetUseConvHMX(use_conv_hmx);

  const auto use_fold_relu = absl::GetFlag(FLAGS_qualcomm_use_fold_relu);
  opts.SetUseFoldReLU(use_fold_relu);

  const auto op_name_format = absl::GetFlag(FLAGS_qualcomm_op_name_format);
  opts.SetOpNameFormat(op_name_format);

  const auto htp_dlbc = absl::GetFlag(FLAGS_qualcomm_htp_dlbc);
  opts.SetHtpDlbc(htp_dlbc);

  const auto htp_dlbc_weights = absl::GetFlag(FLAGS_qualcomm_htp_dlbc_weights);
  opts.SetHtpDlbcWeights(htp_dlbc_weights);

  const auto htp_p_point = absl::GetFlag(FLAGS_qualcomm_htp_p_point);
  opts.SetHtpPPoint(htp_p_point);

  const auto htp_weight_sharing_channel_tile_size =
      absl::GetFlag(FLAGS_qualcomm_htp_weight_sharing_channel_tile_size);
  opts.SetHtpWeightSharingChannelTileSize(
      htp_weight_sharing_channel_tile_size);

  const auto qnn_backend = absl::GetFlag(FLAGS_qualcomm_backend);
  opts.SetBackend(qnn_backend);

  const std::string saver_output_dir =
      absl::GetFlag(FLAGS_qualcomm_saver_output_dir);
  opts.SetSaverOutputDir(saver_output_dir);

  const auto graph_io_tensor_mem_type =
      absl::GetFlag(FLAGS_qualcomm_graph_io_tensor_mem_type);
  opts.SetGraphIOTensorMemType(graph_io_tensor_mem_type);

  const std::string schematic_dir = absl::GetFlag(FLAGS_qualcomm_schematic_dir);
  opts.SetSchematicDir(schematic_dir);

  const std::string qnn_lib_dir = absl::GetFlag(FLAGS_qualcomm_qnn_lib_dir);
  if (!qnn_lib_dir.empty()) {
    opts.SetQnnLibDir(qnn_lib_dir);
  }

  const std::string dsp_skel_dir = absl::GetFlag(FLAGS_qualcomm_dsp_skel_dir);
  if (!dsp_skel_dir.empty()) {
    opts.SetDspSkelDir(dsp_skel_dir);
  }

  const auto custom_op_package =
      absl::GetFlag(FLAGS_qualcomm_custom_op_package);
  LITERT_RETURN_IF_ERROR(opts.SetCustomOpPackage(custom_op_package));

  const auto lpai_target = absl::GetFlag(FLAGS_qualcomm_lpai_target);
  opts.SetLpaiTarget(lpai_target);

  const auto lpai_fps = absl::GetFlag(FLAGS_qualcomm_lpai_fps);
  opts.SetLpaiFps(lpai_fps);

  const auto lpai_ftrt_ratio = absl::GetFlag(FLAGS_qualcomm_lpai_ftrt_ratio);
  opts.SetLpaiFtrtRatio(lpai_ftrt_ratio);

  const auto lpai_client_perf_type =
      absl::GetFlag(FLAGS_qualcomm_lpai_client_perf_type);
  opts.SetLpaiClientPerfType(lpai_client_perf_type);

  const auto lpai_core_affinity_type =
      absl::GetFlag(FLAGS_qualcomm_lpai_core_affinity_type);
  opts.SetLpaiCoreAffinityType(lpai_core_affinity_type);

  const auto lpai_core_selection =
      absl::GetFlag(FLAGS_qualcomm_lpai_core_selection);
  opts.SetLpaiCoreSelection(lpai_core_selection);

  return {};
}

}  // namespace litert::qualcomm

namespace litert::qualcomm {

LITERT_REGISTER_OPTIONS_PARSER([](Options& options) -> Expected<void> {
  LITERT_ASSIGN_OR_RETURN(auto& qualcomm_opts,
                          options.GetOptions<QualcommOptions>());
  return UpdateQualcommOptionsFromFlags(qualcomm_opts);
});

}  // namespace litert::qualcomm
