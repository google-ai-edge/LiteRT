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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_C_OPTIONS_LITERT_QUALCOMM_OPTIONS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_C_OPTIONS_LITERT_QUALCOMM_OPTIONS_H_

#include <stddef.h>
#include <stdint.h>

#include "litert/c/litert_common.h"

// User-facing options for Qualcomm. This is not built as part of
// libLiteRt_QualcommXXX.so, and should not include `vendor/` or qnn sdk
// headers.

// C-API for an opaque options type relevant to Qualcomm (both dspatch and
// plugin).
#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

LITERT_DEFINE_HANDLE(LrtQualcommOptions);

// The string identifier that discriminates qualcomm options within
// type erased options.
const char* LrtQualcommOptionsGetIdentifier();

// Create a qualcomm options object.
LiteRtStatus LrtCreateQualcommOptions(LrtQualcommOptions* options);

#ifdef __cplusplus
// Create a qualcomm options object mapped from a TOML payload.
LiteRtStatus LrtCreateQualcommOptionsFromToml(const char* toml_payload,
                                              LrtQualcommOptions* options);
#endif  // __cplusplus

// Destroy a qualcomm options object.
void LrtDestroyQualcommOptions(LrtQualcommOptions options);

LiteRtStatus LrtGetOpaqueQualcommOptionsData(LrtQualcommOptions options,
                                             const char** identifier,
                                             void** payload,
                                             void (**payload_deleter)(void*));

// GENERAL SDK SETTINGS ////////////////////////////////////////////////////////

// log_level

// This determines the logging level of all underlying qualcomm sdk libraries.
// Does not effect litert logging. Defaults to INFO.

typedef enum LrtQualcommOptionsLogLevel {
  kLiteRtQualcommLogOff = 0,
  kLiteRtQualcommLogLevelError = 1,
  kLiteRtQualcommLogLevelWarn = 2,
  kLiteRtQualcommLogLevelInfo = 3,
  kLiteRtQualcommLogLevelVerbose = 4,
  kLiteRtQualcommLogLevelDebug = 5,
} LrtQualcommOptionsLogLevel;

LiteRtStatus LrtQualcommOptionsSetLogLevel(
    LrtQualcommOptions options, LrtQualcommOptionsLogLevel log_level);

LiteRtStatus LrtQualcommOptionsGetLogLevel(
    LrtQualcommOptions options, LrtQualcommOptionsLogLevel* log_level);

typedef enum LrtQualcommOptionsGraphPriority {
  kLiteRTQualcommGraphPriorityDefault = 0,
  kLiteRTQualcommGraphPriorityLow,
  kLiteRTQualcommGraphPriorityNormal,
  kLiteRTQualcommGraphPriorityNormalHigh,
  kLiteRTQualcommGraphPriorityHigh,
} LrtQualcommOptionsGraphPriority;

LiteRtStatus LrtQualcommOptionsSetGraphPriority(
    LrtQualcommOptions options, LrtQualcommOptionsGraphPriority graph_priority);

LiteRtStatus LrtQualcommOptionsGetGraphPriority(
    LrtQualcommOptions options,
    LrtQualcommOptionsGraphPriority* graph_priority);

// profiling

// This option controls the profiling level. A higher level results in a more
// detailed report after execution. Defaults to off. Read at both compile time
// (context creation) and dispatch time (graph execution).

typedef enum LrtQualcommOptionsProfiling {
  kLiteRtQualcommProfilingOff = 0,
  kLiteRtQualcommProfilingBasic,
  kLiteRtQualcommProfilingDetailed,
  kLiteRtQualcommProfilingLinting,
  kLiteRtQualcommProfilingOptrace,
} LrtQualcommOptionsProfiling;

LiteRtStatus LrtQualcommOptionsSetProfiling(
    LrtQualcommOptions options, LrtQualcommOptionsProfiling profiling);

LiteRtStatus LrtQualcommOptionsGetProfiling(
    LrtQualcommOptions options, LrtQualcommOptionsProfiling* profiling);

// COMPILATION OPTIONS /////////////////////////////////////////////////////////

// use_htp_preference
// @deprecated This option is deprecated and will be no-op.

// This option controls whether to convert a LiteRt operation to QNN operations
// which are preferred by the HTP backend. Defaults to false.

LiteRtStatus LrtQualcommOptionsSetUseHtpPreference(LrtQualcommOptions options,
                                                   bool use_htp_preference);

LiteRtStatus LrtQualcommOptionsGetUseHtpPreference(LrtQualcommOptions options,
                                                   bool* use_htp_preference);

// use_qint16_as_quint16
// @deprecated This option is deprecated and will be no-op.

// This option controls whether to convert a quantized int16 model to a
// quantized uint16 model. Defaults to false.

LiteRtStatus LrtQualcommOptionsSetUseQint16AsQuint16(
    LrtQualcommOptions options, bool use_qint16_as_quint16);

LiteRtStatus LrtQualcommOptionsGetUseQint16AsQuint16(
    LrtQualcommOptions options, bool* use_qint16_as_quint16);

// use_int64_bias_as_int32

// This option controls whether to convert bias tensors of FullyConnected
// and Conv2D Ops from int64 to int32 . Defaults to true.

LiteRtStatus LrtQualcommOptionsSetUseInt64BiasAsInt32(
    LrtQualcommOptions options, bool use_int64_bias_as_int32);

LiteRtStatus LrtQualcommOptionsGetUseInt64BiasAsInt32(
    LrtQualcommOptions options, bool* use_int64_bias_as_int32);

// enable_weight_sharing

// Weight sharing indicates whether different subgraphs may share weight
// tensors. This is only supported on x86 AOT. Defaults to false.

LiteRtStatus LrtQualcommOptionsSetEnableWeightSharing(
    LrtQualcommOptions options, bool enable_weight_sharing);

LiteRtStatus LrtQualcommOptionsGetEnableWeightSharing(
    LrtQualcommOptions options, bool* enable_weight_sharing);

// enable_just_in_time

// Just-In-Time allows passing the QNN Context directly from the compiler plugin
// to the dispatcher in-memory, bypassing graph finalization and serialization.
// Defaults to false.

LiteRtStatus LrtQualcommOptionsSetEnableJustInTime(LrtQualcommOptions options,
                                                   bool enable_just_in_time);

LiteRtStatus LrtQualcommOptionsGetEnableJustInTime(LrtQualcommOptions options,
                                                   bool* enable_just_in_time);

LiteRtStatus LrtQualcommOptionsSetDumpTensorIds(LrtQualcommOptions options,
                                                const int32_t* ids,
                                                size_t number_of_ids);

LiteRtStatus LrtQualcommOptionsGetDumpTensorIds(LrtQualcommOptions options,
                                                const int32_t** ids,
                                                size_t* number_of_ids);

// When using short conv hmx, one might have better performance, but convolution
// that have short depth and/or weights that are not symmetric could exhibit
// inaccurate results.

LiteRtStatus LrtQualcommOptionsSetUseConvHMX(LrtQualcommOptions options,
                                             bool use_conv_hmx);

LiteRtStatus LrtQualcommOptionsGetUseConvHMX(LrtQualcommOptions options,
                                             bool* use_conv_hmx);

// When using fold relu, one might have better performance. This optimization is
// correct when quantization ranges for convolution are equal to or are subset
// of the Relu operation.

LiteRtStatus LrtQualcommOptionsSetUseFoldReLU(LrtQualcommOptions options,
                                              bool use_fold_relu);

LiteRtStatus LrtQualcommOptionsGetUseFoldReLU(LrtQualcommOptions options,
                                              bool* use_fold_relu);

// op_name_format
// Reduces op-name length for models with long tensor names.

typedef enum LrtQualcommOptionsOpNameFormat {
  kLiteRtQualcommOpNameFormatBasic = 0,
  kLiteRtQualcommOpNameFormatDetailed = 1,
} LrtQualcommOptionsOpNameFormat;

LiteRtStatus LrtQualcommOptionsSetOpNameFormat(
    LrtQualcommOptions options, LrtQualcommOptionsOpNameFormat op_name_format);

LiteRtStatus LrtQualcommOptionsGetOpNameFormat(
    LrtQualcommOptions options,
    LrtQualcommOptionsOpNameFormat* op_name_format);

// htp_dlbc

// Enables HTP DLBC input compression. Defaults to false.

LiteRtStatus LrtQualcommOptionsSetHtpDlbc(LrtQualcommOptions options,
                                          bool htp_dlbc);

LiteRtStatus LrtQualcommOptionsGetHtpDlbc(LrtQualcommOptions options,
                                          bool* htp_dlbc);

// htp_dlbc_weights

// Enables HTP DLBC weight compression. Defaults to false.

LiteRtStatus LrtQualcommOptionsSetHtpDlbcWeights(LrtQualcommOptions options,
                                                 bool htp_dlbc_weights);

LiteRtStatus LrtQualcommOptionsGetHtpDlbcWeights(LrtQualcommOptions options,
                                                 bool* htp_dlbc_weights);

// graph_io_tensor_mem_type

// This controls whether graph inputs and outputs use MemHandle or Raw buffers
// during compilation.

typedef enum LrtQualcommOptionsGraphIOTensorMemType {
  kLiteRtQualcommGraphIOTensorMemTypeRaw = 0,
  kLiteRtQualcommGraphIOTensorMemTypeMemHandle,
} LrtQualcommOptionsGraphIOTensorMemType;

LiteRtStatus LrtQualcommOptionsSetGraphIOTensorMemType(
    LrtQualcommOptions options,
    LrtQualcommOptionsGraphIOTensorMemType mem_type);

LiteRtStatus LrtQualcommOptionsGetGraphIOTensorMemType(
    LrtQualcommOptions options,
    LrtQualcommOptionsGraphIOTensorMemType* mem_type);

// P points are experimental (HTP backend with O3 only) and map to predefined
// compiler configurations affecting latency and DRAM bandwidth.

LiteRtStatus LrtQualcommOptionsSetHtpPPoint(LrtQualcommOptions options,
                                            int32_t htp_p_point);

LiteRtStatus LrtQualcommOptionsGetHtpPPoint(LrtQualcommOptions options,
                                            int32_t* htp_p_point);
// htp_weight_sharing_channel_tile_size
//
// Controls the channel tile size used by weight sharing during graph
// finalization.

LiteRtStatus LrtQualcommOptionsSetHtpWeightSharingChannelTileSize(
    LrtQualcommOptions options, int32_t htp_weight_sharing_channel_tile_size);

LiteRtStatus LrtQualcommOptionsGetHtpWeightSharingChannelTileSize(
    LrtQualcommOptions options,
    int32_t* htp_weight_sharing_channel_tile_size);

// DISPATCH OPTIONS ////////////////////////////////////////////////////////////

// Sets the initial output directory for tensor dumps.
// An empty string uses the default directory.
LiteRtStatus LrtQualcommOptionsSetTensorDumpDir(LrtQualcommOptions options,
                                             const char* tensor_dump_dir);

// Returns a borrowed string, empty if unset, valid until this option changes
// or the options object is destroyed.
LiteRtStatus LrtQualcommOptionsGetTensorDumpDir(LrtQualcommOptions options,
                                             const char** tensor_dump_dir);

// htp_performance_mode

// Configures the HTP device to optimize for performance or power efficiency.
// See QnnHtpPerfInfrastructure_SetPowerConfigFn_t in qnn_sdk. By default, it
// will be decided by the backend (unknown).

typedef enum LrtQualcommOptionsHtpPerformanceMode {
  kLiteRtQualcommHtpPerformanceModeDefault = 0,
  kLiteRtQualcommHtpPerformanceModeSustainedHighPerformance = 1,
  kLiteRtQualcommHtpPerformanceModeBurst = 2,
  kLiteRtQualcommHtpPerformanceModeHighPerformance = 3,
  kLiteRtQualcommHtpPerformanceModePowerSaver = 4,
  kLiteRtQualcommHtpPerformanceModeLowPowerSaver = 5,
  kLiteRtQualcommHtpPerformanceModeHighPowerSaver = 6,
  kLiteRtQualcommHtpPerformanceModeLowBalanced = 7,
  kLiteRtQualcommHtpPerformanceModeBalanced = 8,
  kLiteRtQualcommHtpPerformanceModeExtremePowerSaver = 9,
} LrtQualcommOptionsHtpPerformanceMode;

LiteRtStatus LrtQualcommOptionsSetHtpPerformanceMode(
    LrtQualcommOptions options,
    LrtQualcommOptionsHtpPerformanceMode htp_performance_mode);

LiteRtStatus LrtQualcommOptionsGetHtpPerformanceMode(
    LrtQualcommOptions options,
    LrtQualcommOptionsHtpPerformanceMode* htp_performance_mode);

// dsp_performance_mode

typedef enum LrtQualcommOptionsDspPerformanceMode {
  kLiteRtQualcommDspPerformanceModeDefault = 0,
  kLiteRtQualcommDspPerformanceModeSustainedHighPerformance = 1,
  kLiteRtQualcommDspPerformanceModeBurst = 2,
  kLiteRtQualcommDspPerformanceModeHighPerformance = 3,
  kLiteRtQualcommDspPerformanceModePowerSaver = 4,
  kLiteRtQualcommDspPerformanceModeLowPowerSaver = 5,
  kLiteRtQualcommDspPerformanceModeHighPowerSaver = 6,
  kLiteRtQualcommDspPerformanceModeLowBalanced = 7,
  kLiteRtQualcommDspPerformanceModeBalanced = 8,
} LrtQualcommOptionsDspPerformanceMode;

LiteRtStatus LrtQualcommOptionsSetDspPerformanceMode(
    LrtQualcommOptions options,
    LrtQualcommOptionsDspPerformanceMode dsp_performance_mode);

LiteRtStatus LrtQualcommOptionsGetDspPerformanceMode(
    LrtQualcommOptions options,
    LrtQualcommOptionsDspPerformanceMode* dsp_performance_mode);

// perf_ctrl_mode

// Controls whether per-inference performance voting with a 300ms debounce
// timer is enabled (auto) or whether the caller manages voting manually
// (manual, the default).
typedef enum LrtQualcommOptionsHtpPerfCtrlMode {
  kLiteRtQualcommHtpPerfCtrlModeManual = 0,
  kLiteRtQualcommHtpPerfCtrlModeAuto = 1,
} LrtQualcommOptionsHtpPerfCtrlMode;

LiteRtStatus LrtQualcommOptionsSetHtpPerfCtrlMode(
    LrtQualcommOptions options,
    LrtQualcommOptionsHtpPerfCtrlMode htp_perf_ctrl_mode);

LiteRtStatus LrtQualcommOptionsGetHtpPerfCtrlMode(
    LrtQualcommOptions options,
    LrtQualcommOptionsHtpPerfCtrlMode* htp_perf_ctrl_mode);

// Selects the HTP Process Domain session. The default is unsigned, preserving
// the existing HTP device configuration and performance behavior.
typedef enum LrtQualcommOptionsHtpPdSession {
  kLiteRtQualcommHtpUnsignedPd = 0,
  kLiteRtQualcommHtpSignedPd = 1,
  kLiteRtQualcommHtpAdaptivePd = 2,
} LrtQualcommOptionsHtpPdSession;

LiteRtStatus LrtQualcommOptionsSetHtpPdSession(
    LrtQualcommOptions options, LrtQualcommOptionsHtpPdSession htp_pd_session);

LiteRtStatus LrtQualcommOptionsGetHtpPdSession(
    LrtQualcommOptions options, LrtQualcommOptionsHtpPdSession* htp_pd_session);

typedef enum LrtQualcommOptionsDspPerfCtrlMode {
  kLiteRtQualcommDspPerfCtrlModeManual = 0,
  kLiteRtQualcommDspPerfCtrlModeAuto = 1,
} LrtQualcommOptionsDspPerfCtrlMode;

LiteRtStatus LrtQualcommOptionsSetDspPerfCtrlMode(
    LrtQualcommOptions options,
    LrtQualcommOptionsDspPerfCtrlMode dsp_perf_ctrl_mode);

LiteRtStatus LrtQualcommOptionsGetDspPerfCtrlMode(
    LrtQualcommOptions options,
    LrtQualcommOptionsDspPerfCtrlMode* dsp_perf_ctrl_mode);

// Selects the DSP Process Domain session. The default is unsigned. Adaptive
// selects unsigned only when the DSP advertises unsigned PD support.
typedef enum LrtQualcommOptionsDspPdSession {
  kLiteRtQualcommDspUnsignedPd = 0,
  kLiteRtQualcommDspSignedPd = 1,
  kLiteRtQualcommDspAdaptivePd = 2,
} LrtQualcommOptionsDspPdSession;

LiteRtStatus LrtQualcommOptionsSetDspPdSession(
    LrtQualcommOptions options, LrtQualcommOptionsDspPdSession dsp_pd_session);

LiteRtStatus LrtQualcommOptionsGetDspPdSession(
    LrtQualcommOptions options, LrtQualcommOptionsDspPdSession* dsp_pd_session);

typedef enum LrtQualcommOptionsDspEncoding {
  kLiteRtQualcommDspEncodingStatic = 0,
  kLiteRtQualcommDspEncodingDynamic = 1,
} LrtQualcommOptionsDspEncoding;

LiteRtStatus LrtQualcommOptionsSetDspEncoding(
    LrtQualcommOptions options, LrtQualcommOptionsDspEncoding dsp_encoding);

LiteRtStatus LrtQualcommOptionsGetDspEncoding(
    LrtQualcommOptions options, LrtQualcommOptionsDspEncoding* dsp_encoding);

LiteRtStatus LrtQualcommOptionsSetIrJsonDir(LrtQualcommOptions options,
                                            const char* ir_json_dir);

LiteRtStatus LrtQualcommOptionsGetIrJsonDir(LrtQualcommOptions options,
                                            const char** ir_json_dir);

LiteRtStatus LrtQualcommOptionsSetDlcDir(LrtQualcommOptions options,
                                         const char* dlc_dir);

LiteRtStatus LrtQualcommOptionsGetDlcDir(LrtQualcommOptions options,
                                         const char** dlc_dir);

LiteRtStatus LrtQualcommOptionsSetGraphTransform(LrtQualcommOptions options,
                                                 const char* graph_transform);

LiteRtStatus LrtQualcommOptionsGetGraphTransform(LrtQualcommOptions options,
                                                 const char** graph_transform);

LiteRtStatus LrtQualcommOptionsSetVtcmSize(LrtQualcommOptions options,
                                           uint32_t vtcm_size);

LiteRtStatus LrtQualcommOptionsGetVtcmSize(LrtQualcommOptions options,
                                           uint32_t* vtcm_size);

LiteRtStatus LrtQualcommOptionsSetHtpDeviceId(LrtQualcommOptions options,
                                              uint32_t htp_device_id);

LiteRtStatus LrtQualcommOptionsGetHtpDeviceId(LrtQualcommOptions options,
                                              uint32_t* htp_device_id);

LiteRtStatus LrtQualcommOptionsSetHtpFileReadMemoryBudgetMB(
    LrtQualcommOptions options, uint32_t budget_mb);

LiteRtStatus LrtQualcommOptionsGetHtpFileReadMemoryBudgetMB(
    LrtQualcommOptions options, uint32_t* budget_mb);

LiteRtStatus LrtQualcommOptionsSetHtpContextInitAcceleration(
    LrtQualcommOptions options, bool htp_context_init_acceleration);

LiteRtStatus LrtQualcommOptionsGetHtpContextInitAcceleration(
    LrtQualcommOptions options, bool* htp_context_init_acceleration);

LiteRtStatus LrtQualcommOptionsSetNumHvxThreads(LrtQualcommOptions options,
                                                uint32_t num_hvx_threads);

LiteRtStatus LrtQualcommOptionsGetNumHvxThreads(LrtQualcommOptions options,
                                                uint32_t* num_hvx_threads);

typedef enum LrtQualcommOptionsOptimizationLevel {
  kHtpOptimizeForInference = 0,
  kHtpOptimizeForPrepare,
  kHtpOptimizeForInferenceO3,
} LrtQualcommOptionsOptimizationLevel;

LiteRtStatus LrtQualcommOptionsSetOptimizationLevel(
    LrtQualcommOptions options,
    LrtQualcommOptionsOptimizationLevel optimization_level);

LiteRtStatus LrtQualcommOptionsGetOptimizationLevel(
    LrtQualcommOptions options,
    LrtQualcommOptionsOptimizationLevel* optimization_level);

typedef enum LrtQualcommOptionsBackend {
  kLiteRtQualcommBackendUndefined = 0,
  kLiteRtQualcommBackendGpu,
  kLiteRtQualcommBackendHtp,
  kLiteRtQualcommBackendDsp,
  kLiteRtQualcommBackendIr,
  kLiteRtQualcommBackendLpai,
} LrtQualcommOptionsBackend;

LiteRtStatus LrtQualcommOptionsSetBackend(
    LrtQualcommOptions options, LrtQualcommOptionsBackend qnn_backend);

LiteRtStatus LrtQualcommOptionsGetBackend(
    LrtQualcommOptions options, LrtQualcommOptionsBackend* qnn_backend);

LiteRtStatus LrtQualcommOptionsSetSaverOutputDir(LrtQualcommOptions options,
                                                 const char* saver_output_dir);

LiteRtStatus LrtQualcommOptionsGetSaverOutputDir(LrtQualcommOptions options,
                                                 const char** saver_output_dir);

LiteRtStatus LrtQualcommOptionsSetSchematicDir(LrtQualcommOptions options,
                                               const char* schematic_dir);

LiteRtStatus LrtQualcommOptionsGetSchematicDir(LrtQualcommOptions options,
                                               const char** schematic_dir);

LiteRtStatus LrtQualcommOptionsSetCustomOpPackage(
    LrtQualcommOptions options, const char* name,
    const char* interface_provider, const char* compile_package_path,
    const char* dispatch_package_path, const char* target);

LiteRtStatus LrtQualcommOptionsGetCustomOpPackage(
    LrtQualcommOptions options, const char** name,
    const char** interface_provider, const char** compile_package_path,
    const char** dispatch_package_path, const char** target);

// LPAI OPTIONS ////////////////////////////////////////////////////////////////

typedef enum LrtQualcommOptionsLpaiTarget {
  kLiteRtQualcommLpaiTargetX86 = 0,
  kLiteRtQualcommLpaiTargetArm = 1,
  kLiteRtQualcommLpaiTargetAdsp = 2,
  kLiteRtQualcommLpaiTargetTensilica = 3,
} LrtQualcommOptionsLpaiTarget;

LiteRtStatus LrtQualcommOptionsSetLpaiTarget(
    LrtQualcommOptions options, LrtQualcommOptionsLpaiTarget lpai_target);

LiteRtStatus LrtQualcommOptionsGetLpaiTarget(
    LrtQualcommOptions options, LrtQualcommOptionsLpaiTarget* lpai_target);

LiteRtStatus LrtQualcommOptionsSetLpaiFps(LrtQualcommOptions options,
                                          uint32_t lpai_fps);

LiteRtStatus LrtQualcommOptionsGetLpaiFps(LrtQualcommOptions options,
                                          uint32_t* lpai_fps);

LiteRtStatus LrtQualcommOptionsSetLpaiFtrtRatio(LrtQualcommOptions options,
                                                uint32_t lpai_ftrt_ratio);

LiteRtStatus LrtQualcommOptionsGetLpaiFtrtRatio(LrtQualcommOptions options,
                                                uint32_t* lpai_ftrt_ratio);
typedef enum LrtQualcommOptionsLpaiClientPerfType {
  kLiteRtQualcommLpaiClientPerfTypeDefault = 0,
  kLiteRtQualcommLpaiClientPerfTypeRealTime = 1,
  kLiteRtQualcommLpaiClientPerfTypeNonRealTime = 2,
} LrtQualcommOptionsLpaiClientPerfType;

LiteRtStatus LrtQualcommOptionsSetLpaiClientPerfType(
    LrtQualcommOptions options,
    LrtQualcommOptionsLpaiClientPerfType lpai_client_perf_type);

LiteRtStatus LrtQualcommOptionsGetLpaiClientPerfType(
    LrtQualcommOptions options,
    LrtQualcommOptionsLpaiClientPerfType* lpai_client_perf_type);

typedef enum LrtQualcommOptionsLpaiCoreAffinityType {
  kLiteRtQualcommLpaiCoreAffinityTypeDefault = 0,
  kLiteRtQualcommLpaiCoreAffinityTypeSoft = 1,
  kLiteRtQualcommLpaiCoreAffinityTypeHard = 2,
} LrtQualcommOptionsLpaiCoreAffinityType;

LiteRtStatus LrtQualcommOptionsSetLpaiCoreAffinityType(
    LrtQualcommOptions options,
    LrtQualcommOptionsLpaiCoreAffinityType lpai_core_affinity_type);

LiteRtStatus LrtQualcommOptionsGetLpaiCoreAffinityType(
    LrtQualcommOptions options,
    LrtQualcommOptionsLpaiCoreAffinityType* lpai_core_affinity_type);

LiteRtStatus LrtQualcommOptionsSetLpaiCoreSelection(
    LrtQualcommOptions options, uint32_t lpai_core_selection);

LiteRtStatus LrtQualcommOptionsGetLpaiCoreSelection(
    LrtQualcommOptions options, uint32_t* lpai_core_selection);

// qnn_lib_dir

// Sets the directory where CPU host QNN SDK shared libraries (libQnnSystem.so,
// libQnnHtp.so, etc.) are located.
// When set, this directory takes top priority when loading QNN host libraries.
// If not set (or if loading from this path fails), library loading falls back
// to the plugin directory (shared_library_dir), and finally to standard system
// dynamic loader search paths (preserving backward compatibility).
// Also acts as a fallback directory for configuring ADSP_LIBRARY_PATH if
// dsp_skel_dir is not explicitly set.
// The `qnn_lib_dir` string is copied into the `options` object, so the caller
// retains ownership of it and does not need to keep it alive.
LiteRtStatus LrtQualcommOptionsSetQnnLibDir(LrtQualcommOptions options,
                                            const char* qnn_lib_dir);

// Retrieves the configured CPU host QNN shared library directory.
// Returns an empty string if not set.
// The returned string pointer is owned by the `options` object. It remains
// valid until the value is overwritten by LrtQualcommOptionsSetQnnLibDir() or
// until `options` is destroyed, whichever comes first. Callers that need the
// value beyond that point must make their own copy.
LiteRtStatus LrtQualcommOptionsGetQnnLibDir(LrtQualcommOptions options,
                                            const char** qnn_lib_dir);

// dsp_skel_dir

// Sets the directory where Hexagon DSP Skel shared libraries
// (libQnnHtpV*Skel.so) are located. Used to configure ADSP_LIBRARY_PATH for
// FastRPC.
// When set, this directory takes top priority for ADSP_LIBRARY_PATH.
// If not set, ADSP_LIBRARY_PATH falls back to qnn_lib_dir (if provided), and
// finally to the plugin directory (shared_library_dir), preserving backward
// compatibility.
// The `dsp_skel_dir` string is copied into the `options` object, so the caller
// retains ownership of it and does not need to keep it alive.
LiteRtStatus LrtQualcommOptionsSetDspSkelDir(LrtQualcommOptions options,
                                             const char* dsp_skel_dir);

// Retrieves the configured DSP Skel shared library directory.
// Returns an empty string if not set.
// The returned string pointer is owned by the `options` object. It remains
// valid until the value is overwritten by LrtQualcommOptionsSetDspSkelDir() or
// until `options` is destroyed, whichever comes first. Callers that need the
// value beyond that point must make their own copy.
LiteRtStatus LrtQualcommOptionsGetDspSkelDir(LrtQualcommOptions options,
                                             const char** dsp_skel_dir);

// desired_input_color_encoding
// Each entry is a colon-separated string "tensor_name:encoding_in:encoding_out"
// where encoding_in is one of "nv21", "nv12", "argb32", "rgba" and
// encoding_out is one of "rgb", "bgr".
// Example: "data:nv21:bgr"
// Multiple entries may be provided by passing a comma-separated list via the
// command-line flag or as an array here.
//
// The strings are copied into the `options` object.
LiteRtStatus LrtQualcommOptionsSetDesiredInputColorEncodings(
    LrtQualcommOptions options, const char** entries, size_t count);

// Returns the number of entries via `count` and a pointer to the internal
// array of C strings via `entries`. Both are valid until the option is
// overwritten or `options` is destroyed.
LiteRtStatus LrtQualcommOptionsGetDesiredInputColorEncodings(
    LrtQualcommOptions options, const char*** entries, size_t* count);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_C_OPTIONS_LITERT_QUALCOMM_OPTIONS_H_
