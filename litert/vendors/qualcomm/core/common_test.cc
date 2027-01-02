// Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "litert/vendors/qualcomm/core/common.h"

#include "LPAI/QnnLpaiGraph.h"  // from @qairt
#include <gtest/gtest.h>

namespace qnn {
namespace {

TEST(QnnOptionTest, LogLevel) {
  Options options;
  static constexpr LogLevel kLogOff = LogLevel::kOff;
  options.SetLogLevel(kLogOff);
  EXPECT_EQ(options.GetLogLevel(), kLogOff);

  static constexpr LogLevel kLogError = LogLevel::kError;
  options.SetLogLevel(kLogError);
  EXPECT_EQ(options.GetLogLevel(), kLogError);

  static constexpr LogLevel kLogWarn = LogLevel::kWarn;
  options.SetLogLevel(kLogWarn);
  EXPECT_EQ(options.GetLogLevel(), kLogWarn);

  static constexpr LogLevel kLogInfo = LogLevel::kInfo;
  options.SetLogLevel(kLogInfo);
  EXPECT_EQ(options.GetLogLevel(), kLogInfo);

  static constexpr LogLevel kLogVerbose = LogLevel::kVerbose;
  options.SetLogLevel(kLogVerbose);
  EXPECT_EQ(options.GetLogLevel(), kLogVerbose);

  static constexpr LogLevel kLogDebug = LogLevel::kDebug;
  options.SetLogLevel(kLogDebug);
  EXPECT_EQ(options.GetLogLevel(), kLogDebug);
}

TEST(QnnOptionTest, BackendType) {
  Options options;
  static constexpr BackendType kUndefined = BackendType::kUndefinedBackend;
  options.SetBackendType(kUndefined);
  EXPECT_EQ(options.GetBackendType(), kUndefined);

  static constexpr BackendType kHtp = BackendType::kHtpBackend;
  options.SetBackendType(kHtp);
  EXPECT_EQ(options.GetBackendType(), kHtp);

  static constexpr BackendType kIr = BackendType::kIrBackend;
  options.SetBackendType(kIr);
  EXPECT_EQ(options.GetBackendType(), kIr);

  static constexpr BackendType kDsp = BackendType::kDspBackend;
  options.SetBackendType(kDsp);
  EXPECT_EQ(options.GetBackendType(), kDsp);

  static constexpr BackendType kGpu = BackendType::kGpuBackend;
  options.SetBackendType(kGpu);
  EXPECT_EQ(options.GetBackendType(), kGpu);

  static constexpr BackendType kLpai = BackendType::kLpaiBackend;
  options.SetBackendType(kLpai);
  EXPECT_EQ(options.GetBackendType(), kLpai);
}

TEST(BackendTypeToIrNameTest, MapsAllEnumerators) {
  EXPECT_STREQ(BackendTypeToIrName(BackendType::kGpuBackend), "GPU");
  EXPECT_STREQ(BackendTypeToIrName(BackendType::kDspBackend), "DSP");
  EXPECT_STREQ(BackendTypeToIrName(BackendType::kLpaiBackend), "LPAI");
  EXPECT_STREQ(BackendTypeToIrName(BackendType::kHtpBackend), "HTP");
  EXPECT_STREQ(BackendTypeToIrName(BackendType::kIrBackend), "HTP");
  EXPECT_STREQ(BackendTypeToIrName(BackendType::kUndefinedBackend), "HTP");
}

TEST(QnnOptionTest, HtpPerformanceMode) {
  Options options;

  static constexpr HtpPerformanceMode kDefault = HtpPerformanceMode::kDefault;
  options.SetHtpPerformanceMode(kDefault);
  EXPECT_EQ(options.GetHtpPerformanceMode(), kDefault);

  static constexpr HtpPerformanceMode kSustainedHighPerformance =
      HtpPerformanceMode::kSustainedHighPerformance;
  options.SetHtpPerformanceMode(kSustainedHighPerformance);
  EXPECT_EQ(options.GetHtpPerformanceMode(), kSustainedHighPerformance);

  static constexpr HtpPerformanceMode kBurst = HtpPerformanceMode::kBurst;
  options.SetHtpPerformanceMode(kBurst);
  EXPECT_EQ(options.GetHtpPerformanceMode(), kBurst);

  static constexpr HtpPerformanceMode kHighPerformance =
      HtpPerformanceMode::kHighPerformance;
  options.SetHtpPerformanceMode(kHighPerformance);
  EXPECT_EQ(options.GetHtpPerformanceMode(), kHighPerformance);

  static constexpr HtpPerformanceMode kPowerSaver =
      HtpPerformanceMode::kPowerSaver;
  options.SetHtpPerformanceMode(kPowerSaver);
  EXPECT_EQ(options.GetHtpPerformanceMode(), kPowerSaver);

  static constexpr HtpPerformanceMode kLowPowerSaver =
      HtpPerformanceMode::kLowPowerSaver;
  options.SetHtpPerformanceMode(kLowPowerSaver);
  EXPECT_EQ(options.GetHtpPerformanceMode(), kLowPowerSaver);

  static constexpr HtpPerformanceMode kHighPowerSaver =
      HtpPerformanceMode::kHighPowerSaver;
  options.SetHtpPerformanceMode(kHighPowerSaver);
  EXPECT_EQ(options.GetHtpPerformanceMode(), kHighPowerSaver);

  static constexpr HtpPerformanceMode kLowBalanced =
      HtpPerformanceMode::kLowBalanced;
  options.SetHtpPerformanceMode(kLowBalanced);
  EXPECT_EQ(options.GetHtpPerformanceMode(), kLowBalanced);

  static constexpr HtpPerformanceMode kBalanced = HtpPerformanceMode::kBalanced;
  options.SetHtpPerformanceMode(kBalanced);
  EXPECT_EQ(options.GetHtpPerformanceMode(), kBalanced);

  static constexpr HtpPerformanceMode kExtremePowerSaver =
      HtpPerformanceMode::kExtremePowerSaver;
  options.SetHtpPerformanceMode(kExtremePowerSaver);
  EXPECT_EQ(options.GetHtpPerformanceMode(), kExtremePowerSaver);
}

TEST(QnnOptionTest, DspPerformanceMode) {
  Options options;

  static constexpr DspPerformanceMode kDefault = DspPerformanceMode::kDefault;
  options.SetDspPerformanceMode(kDefault);
  EXPECT_EQ(options.GetDspPerformanceMode(), kDefault);

  static constexpr DspPerformanceMode kSustainedHighPerformance =
      DspPerformanceMode::kSustainedHighPerformance;
  options.SetDspPerformanceMode(kSustainedHighPerformance);
  EXPECT_EQ(options.GetDspPerformanceMode(), kSustainedHighPerformance);

  static constexpr DspPerformanceMode kBurst = DspPerformanceMode::kBurst;
  options.SetDspPerformanceMode(kBurst);
  EXPECT_EQ(options.GetDspPerformanceMode(), kBurst);

  static constexpr DspPerformanceMode kHighPerformance =
      DspPerformanceMode::kHighPerformance;
  options.SetDspPerformanceMode(kHighPerformance);
  EXPECT_EQ(options.GetDspPerformanceMode(), kHighPerformance);

  static constexpr DspPerformanceMode kPowerSaver =
      DspPerformanceMode::kPowerSaver;
  options.SetDspPerformanceMode(kPowerSaver);
  EXPECT_EQ(options.GetDspPerformanceMode(), kPowerSaver);

  static constexpr DspPerformanceMode kLowPowerSaver =
      DspPerformanceMode::kLowPowerSaver;
  options.SetDspPerformanceMode(kLowPowerSaver);
  EXPECT_EQ(options.GetDspPerformanceMode(), kLowPowerSaver);

  static constexpr DspPerformanceMode kHighPowerSaver =
      DspPerformanceMode::kHighPowerSaver;
  options.SetDspPerformanceMode(kHighPowerSaver);
  EXPECT_EQ(options.GetDspPerformanceMode(), kHighPowerSaver);

  static constexpr DspPerformanceMode kLowBalanced =
      DspPerformanceMode::kLowBalanced;
  options.SetDspPerformanceMode(kLowBalanced);
  EXPECT_EQ(options.GetDspPerformanceMode(), kLowBalanced);

  static constexpr DspPerformanceMode kBalanced = DspPerformanceMode::kBalanced;
  options.SetDspPerformanceMode(kBalanced);
  EXPECT_EQ(options.GetDspPerformanceMode(), kBalanced);
}

TEST(QnnOptionTest, HtpPerfCtrlMode) {
  Options options;

  EXPECT_EQ(options.GetHtpPerfCtrlMode(), HtpPerfCtrlMode::kManual);

  options.SetHtpPerfCtrlMode(HtpPerfCtrlMode::kAuto);
  EXPECT_EQ(options.GetHtpPerfCtrlMode(), HtpPerfCtrlMode::kAuto);
}

TEST(QnnOptionTest, HtpPdSession) {
  Options options;

  EXPECT_EQ(options.GetHtpPdSession(), HtpPdSession::kUnsigned);

  options.SetHtpPdSession(HtpPdSession::kSigned);
  EXPECT_EQ(options.GetHtpPdSession(), HtpPdSession::kSigned);

  options.SetHtpPdSession(HtpPdSession::kAdaptive);
  EXPECT_EQ(options.GetHtpPdSession(), HtpPdSession::kAdaptive);
}

TEST(QnnOptionTest, DspPerfCtrlMode) {
  Options options;

  EXPECT_EQ(options.GetDspPerfCtrlMode(), DspPerfCtrlMode::kManual);

  options.SetDspPerfCtrlMode(DspPerfCtrlMode::kAuto);
  EXPECT_EQ(options.GetDspPerfCtrlMode(), DspPerfCtrlMode::kAuto);
}

TEST(QnnOptionTest, DspPdSession) {
  Options options;

  EXPECT_EQ(options.GetDspPdSession(), DspPdSession::kUnsigned);

  options.SetDspPdSession(DspPdSession::kSigned);
  EXPECT_EQ(options.GetDspPdSession(), DspPdSession::kSigned);

  options.SetDspPdSession(DspPdSession::kAdaptive);
  EXPECT_EQ(options.GetDspPdSession(), DspPdSession::kAdaptive);
}

TEST(QnnOptionTest, DspEncoding) {
  Options options;

  EXPECT_EQ(options.GetDspEncoding(), DspEncoding::kStatic);

  options.SetDspEncoding(DspEncoding::kDynamic);
  EXPECT_EQ(options.GetDspEncoding(), DspEncoding::kDynamic);
}

TEST(QnnOptionTest, UseInt64BiasAsInt32) {
  Options options;
  options.SetUseInt64BiasAsInt32(true);
  EXPECT_EQ(options.GetUseInt64BiasAsInt32(), true);
  options.SetUseInt64BiasAsInt32(false);
  EXPECT_EQ(options.GetUseInt64BiasAsInt32(), false);
}

TEST(QnnOptionTest, EnableWeightSharing) {
  Options options;
  options.SetEnableWeightSharing(true);
  EXPECT_EQ(options.GetEnableWeightSharing(), true);
  options.SetEnableWeightSharing(false);
  EXPECT_EQ(options.GetEnableWeightSharing(), false);
}

TEST(QnnOptionTest, UseConvHMX) {
  Options options;
  options.SetUseConvHMX(true);
  EXPECT_EQ(options.GetUseConvHMX(), true);
  options.SetUseConvHMX(false);
  EXPECT_EQ(options.GetUseConvHMX(), false);
}

TEST(QnnOptionTest, UseFoldReLU) {
  Options options;
  options.SetUseFoldReLU(true);
  EXPECT_EQ(options.GetUseFoldReLU(), true);
  options.SetUseFoldReLU(false);
  EXPECT_EQ(options.GetUseFoldReLU(), false);
}

TEST(QnnOptionTest, OpNameFormat) {
  Options options;
  EXPECT_EQ(options.GetOpNameFormat(), OpNameFormat::kBasic);
  options.SetOpNameFormat(OpNameFormat::kDetailed);
  EXPECT_EQ(options.GetOpNameFormat(), OpNameFormat::kDetailed);
  options.SetOpNameFormat(OpNameFormat::kBasic);
  EXPECT_EQ(options.GetOpNameFormat(), OpNameFormat::kBasic);
}

TEST(QnnOptionTest, HtpPPoint) {
  Options options;
  EXPECT_EQ(options.GetHtpPPoint(), 0);
  options.SetHtpPPoint(2);
  EXPECT_EQ(options.GetHtpPPoint(), 2);
  options.SetHtpPPoint(0);
  EXPECT_EQ(options.GetHtpPPoint(), 0);
}

TEST(QnnOptionTest, HtpWeightSharingChannelTileSize) {
  Options options;
  EXPECT_EQ(options.GetHtpWeightSharingChannelTileSize(), 0);
  options.SetHtpWeightSharingChannelTileSize(64);
  EXPECT_EQ(options.GetHtpWeightSharingChannelTileSize(), 64);
  options.SetHtpWeightSharingChannelTileSize(0);
  EXPECT_EQ(options.GetHtpWeightSharingChannelTileSize(), 0);
}

TEST(QnnOptionTest, HtpDlbc) {
  Options options;
  EXPECT_FALSE(options.GetHtpDlbc());
  options.SetHtpDlbc(true);
  EXPECT_TRUE(options.GetHtpDlbc());
  options.SetHtpDlbc(false);
  EXPECT_FALSE(options.GetHtpDlbc());
}

TEST(QnnOptionTest, HtpDlbcWeights) {
  Options options;
  EXPECT_FALSE(options.GetHtpDlbcWeights());
  options.SetHtpDlbcWeights(true);
  EXPECT_TRUE(options.GetHtpDlbcWeights());
  options.SetHtpDlbcWeights(false);
  EXPECT_FALSE(options.GetHtpDlbcWeights());
}

TEST(QnnOptionTest, SetIrJsonDir) {
  Options options;
  options.SetIrJsonDir("tmp/");
  EXPECT_FALSE(options.GetIrJsonDir().empty());
  EXPECT_EQ(options.GetIrJsonDir(), "tmp/");
  options.SetIrJsonDir("");
  EXPECT_TRUE(options.GetIrJsonDir().empty());
}

TEST(QnnOptionTest, SetDlcDir) {
  Options options;
  options.SetDlcDir("tmp/");
  EXPECT_FALSE(options.GetDlcDir().empty());
  EXPECT_EQ(options.GetDlcDir(), "tmp/");
  options.SetDlcDir("");
  EXPECT_TRUE(options.GetDlcDir().empty());
}

TEST(QnnOptionTest, SetGraphTransform) {
  Options options;
  options.SetGraphTransform("option1,option2");
  EXPECT_FALSE(options.GetGraphTransform().empty());
  EXPECT_EQ(options.GetGraphTransform(), "option1,option2");
  options.SetGraphTransform("");
  EXPECT_TRUE(options.GetGraphTransform().empty());
}

TEST(QnnOptionTest, SetVtcmSize) {
  Options options;
  options.SetVtcmSize(4);
  EXPECT_NE(options.GetVtcmSize(), 0);
  EXPECT_EQ(options.GetVtcmSize(), 4);
  options.SetVtcmSize(0);
  EXPECT_EQ(options.GetVtcmSize(), 0);
}

TEST(QnnOptionTest, SetHtpDeviceId) {
  Options options;
  EXPECT_EQ(options.GetHtpDeviceId(), 0);
  options.SetHtpDeviceId(1);
  EXPECT_EQ(options.GetHtpDeviceId(), 1);
  options.SetHtpDeviceId(0);
  EXPECT_EQ(options.GetHtpDeviceId(), 0);
}

TEST(QnnOptionTest, SetHtpFileReadMemoryBudgetMB) {
  Options options;
  EXPECT_EQ(options.GetHtpFileReadMemoryBudgetMB(), 0);
  options.SetHtpFileReadMemoryBudgetMB(16);
  EXPECT_EQ(options.GetHtpFileReadMemoryBudgetMB(), 16);
  options.SetHtpFileReadMemoryBudgetMB(0);
  EXPECT_EQ(options.GetHtpFileReadMemoryBudgetMB(), 0);
}

TEST(QnnOptionTest, HtpContextInitAcceleration) {
  Options options;
  EXPECT_FALSE(options.GetHtpContextInitAcceleration());
  options.SetHtpContextInitAcceleration(true);
  EXPECT_TRUE(options.GetHtpContextInitAcceleration());
}

TEST(QnnOptionTest, HtpConcurrentDeserializationPatchDir) {
  Options options;
  EXPECT_TRUE(options.GetHtpConcurrentDeserializationPatchDir().empty());
  options.SetHtpConcurrentDeserializationPatchDir("context.patch");
  EXPECT_EQ(options.GetHtpConcurrentDeserializationPatchDir(), "context.patch");
}

TEST(QnnOptionTest, SetHvxThread) {
  Options options;
  options.SetNumHvxThreads(4);
  EXPECT_NE(options.GetNumHvxThreads(), 0);
  EXPECT_EQ(options.GetNumHvxThreads(), 4);
  options.SetNumHvxThreads(0);
  EXPECT_EQ(options.GetNumHvxThreads(), 0);
}

TEST(QnnOptionTest, SetOptimizationLevel) {
  Options options;
  options.SetOptimizationLevel(OptimizationLevel::kHtpOptimizeForPrepare);
  EXPECT_NE(options.GetOptimizationLevel(),
            OptimizationLevel::kHtpOptimizeForInferenceO3);
  EXPECT_EQ(options.GetOptimizationLevel(),
            OptimizationLevel::kHtpOptimizeForPrepare);
  options.SetOptimizationLevel(OptimizationLevel::kHtpOptimizeForInferenceO3);
  EXPECT_EQ(options.GetOptimizationLevel(),
            OptimizationLevel::kHtpOptimizeForInferenceO3);
}

TEST(QnnOptionTest, SetGraphPriority) {
  Options options;
  options.SetGraphPriority(GraphPriority::kHigh);
  EXPECT_NE(options.GetGraphPriority(), GraphPriority::kDefault);
  EXPECT_EQ(options.GetGraphPriority(), GraphPriority::kHigh);
  options.SetGraphPriority(GraphPriority::kDefault);
  EXPECT_EQ(options.GetGraphPriority(), GraphPriority::kDefault);
}

TEST(QnnOptionTest, SetCustomOpPackage) {
  Options options;
  const std::string name = "TestPackage";
  const std::string interface_provider = "TestInterfaceProvider";
  const std::string compile_package_path = "/tmp/compile_pkg.so";
  const std::string dispatch_package_path = "/tmp/dispatch_pkg.so";
  const std::string target = "HTP";

  options.SetCustomOpPackage(name, interface_provider, compile_package_path,
                             dispatch_package_path, target);

  const CustomOpPackage& package = options.GetCustomOpPackage();
  EXPECT_EQ(package.name, name);
  EXPECT_EQ(package.interface_provider, interface_provider);
  EXPECT_EQ(package.compile_package_path, compile_package_path);
  EXPECT_EQ(package.dispatch_package_path, dispatch_package_path);
  EXPECT_EQ(package.target, target);
}

TEST(QnnOptionTest, SetGpuPrecision) {
  Options options;
  options.SetGpuPrecision(GpuPrecision::kHybrid);
  EXPECT_NE(options.GetGpuPrecision(), GpuPrecision::kFp16);
  EXPECT_EQ(options.GetGpuPrecision(), GpuPrecision::kHybrid);
  options.SetGpuPrecision(GpuPrecision::kFp16);
  EXPECT_EQ(options.GetGpuPrecision(), GpuPrecision::kFp16);
}

TEST(QnnOptionTest, SetGpuPerformanceMode) {
  Options options;
  options.SetGpuPerformanceMode(GpuPerformanceMode::kHigh);
  EXPECT_NE(options.GetGpuPerformanceMode(), GpuPerformanceMode::kDefault);
  EXPECT_EQ(options.GetGpuPerformanceMode(), GpuPerformanceMode::kHigh);
  options.SetGpuPerformanceMode(GpuPerformanceMode::kDefault);
  EXPECT_EQ(options.GetGpuPerformanceMode(), GpuPerformanceMode::kDefault);
}

TEST(QnnOptionTest, SetGraphIOTensorMemType) {
  Options options;
  EXPECT_EQ(options.GetGraphIOTensorMemType(),
            GraphIOTensorMemType::kMemHandle);

  options.SetGraphIOTensorMemType(GraphIOTensorMemType::kRaw);
  EXPECT_EQ(options.GetGraphIOTensorMemType(), GraphIOTensorMemType::kRaw);

  options.SetGraphIOTensorMemType(GraphIOTensorMemType::kMemHandle);
  EXPECT_EQ(options.GetGraphIOTensorMemType(),
            GraphIOTensorMemType::kMemHandle);
}

TEST(QnnOptionTest, TensorDumpDir) {
  Options options;
  EXPECT_TRUE(options.GetTensorDumpDir().empty());
  options.SetTensorDumpDir("/tmp/tensor_dumps");
  EXPECT_EQ(options.GetTensorDumpDir(), "/tmp/tensor_dumps");
  EXPECT_NE(options.Dump().find("/tmp/tensor_dumps"), std::string::npos);
  options.SetTensorDumpDir("");
  EXPECT_TRUE(options.GetTensorDumpDir().empty());
}

TEST(QnnOptionTest, Default) {
  Options options;
  EXPECT_EQ(options.GetLogLevel(), LogLevel::kInfo);
  EXPECT_EQ(options.GetBackendType(), BackendType::kHtpBackend);
  EXPECT_EQ(options.GetProfiling(), Profiling::kOff);
  EXPECT_TRUE(options.GetUseInt64BiasAsInt32());
  EXPECT_FALSE(options.GetEnableWeightSharing());
  EXPECT_TRUE(options.GetUseConvHMX());
  EXPECT_TRUE(options.GetUseFoldReLU());
  EXPECT_EQ(options.GetOpNameFormat(), OpNameFormat::kBasic);
  EXPECT_EQ(options.GetHtpPPoint(), 0);
  EXPECT_EQ(options.GetHtpWeightSharingChannelTileSize(), 0);
  EXPECT_FALSE(options.GetHtpDlbc());
  EXPECT_FALSE(options.GetHtpDlbcWeights());
  EXPECT_EQ(options.GetHtpPerformanceMode(), HtpPerformanceMode::kDefault);
  EXPECT_EQ(options.GetDspPerformanceMode(), DspPerformanceMode::kDefault);
  EXPECT_EQ(options.GetHtpPerfCtrlMode(), HtpPerfCtrlMode::kManual);
  EXPECT_EQ(options.GetHtpPdSession(), HtpPdSession::kUnsigned);
  EXPECT_EQ(options.GetDspPerfCtrlMode(), DspPerfCtrlMode::kManual);
  EXPECT_EQ(options.GetDspPdSession(), DspPdSession::kUnsigned);
  EXPECT_EQ(options.GetDspEncoding(), DspEncoding::kStatic);
  EXPECT_TRUE(options.GetIrJsonDir().empty());
  EXPECT_TRUE(options.GetDlcDir().empty());
  EXPECT_TRUE(options.GetLpaiPrepareConfig().empty());
  EXPECT_TRUE(options.GetGraphTransform().empty());
  EXPECT_EQ(options.GetVtcmSize(), 0);
  EXPECT_EQ(options.GetHtpDeviceId(), 0);
  EXPECT_FALSE(options.GetHtpContextInitAcceleration());
  EXPECT_TRUE(options.GetHtpConcurrentDeserializationPatchDir().empty());
  EXPECT_EQ(options.GetNumHvxThreads(), 0);
  EXPECT_EQ(options.GetHtpFileReadMemoryBudgetMB(), 0);
  EXPECT_EQ(options.GetOptimizationLevel(),
            OptimizationLevel::kHtpOptimizeForInferenceO3);
  EXPECT_EQ(options.GetGraphPriority(), GraphPriority::kDefault);
  EXPECT_EQ(options.GetGraphIOTensorMemType(),
            GraphIOTensorMemType::kMemHandle);
  const CustomOpPackage& custom_op_package = options.GetCustomOpPackage();
  EXPECT_TRUE(custom_op_package.name.empty());
  EXPECT_TRUE(custom_op_package.interface_provider.empty());
  EXPECT_TRUE(custom_op_package.compile_package_path.empty());
  EXPECT_TRUE(custom_op_package.dispatch_package_path.empty());
  EXPECT_TRUE(custom_op_package.target.empty());
  EXPECT_EQ(options.GetGpuPrecision(), GpuPrecision::kFp16);
  EXPECT_EQ(options.GetGpuPerformanceMode(), GpuPerformanceMode::kHigh);
  EXPECT_EQ(options.GetLpaiTarget(), LpaiTarget::kAdsp);
  EXPECT_EQ(options.GetLpaiFps(), QNN_LPAI_GRAPH_DEFAULT_FPS);
  EXPECT_EQ(options.GetLpaiFtrtRatio(), QNN_LPAI_GRAPH_DEFAULT_FTRT_RATIO);
  EXPECT_EQ(options.GetLpaiClientPerfType(), LpaiClientPerfType::kDefault);
  EXPECT_EQ(options.GetLpaiCoreAffinityType(), LpaiCoreAffinityType::kDefault);
  EXPECT_EQ(options.GetLpaiCoreSelection(), 0);
}

TEST(QnnOptionTest, LpaiOptions) {
  Options options;

  options.SetLpaiTarget(LpaiTarget::kX86);
  EXPECT_EQ(options.GetLpaiTarget(), LpaiTarget::kX86);

  options.SetLpaiFps(30);
  EXPECT_EQ(options.GetLpaiFps(), 30);

  options.SetLpaiFtrtRatio(10);
  EXPECT_EQ(options.GetLpaiFtrtRatio(), 10);

  options.SetLpaiClientPerfType(LpaiClientPerfType::kRealTime);
  EXPECT_EQ(options.GetLpaiClientPerfType(), LpaiClientPerfType::kRealTime);

  options.SetLpaiCoreAffinityType(LpaiCoreAffinityType::kHard);
  EXPECT_EQ(options.GetLpaiCoreAffinityType(), LpaiCoreAffinityType::kHard);

  options.SetLpaiCoreSelection(0x01);
  EXPECT_EQ(options.GetLpaiCoreSelection(), 0x01u);

  options.SetLpaiPrepareConfig("/tmp/lpai_prepare.json");
  EXPECT_EQ(options.GetLpaiPrepareConfig(), "/tmp/lpai_prepare.json");
}

struct SdkVersionTest : public ::testing::Test {
  const SdkVersion v1_0_0{1, 0, 0};
  const SdkVersion v1_0_1{1, 0, 1};
  const SdkVersion v1_1_0{1, 1, 0};
  const SdkVersion v2_0_0{2, 0, 0};
};

TEST_F(SdkVersionTest, HandlesEquality) {
  SdkVersion v1_0_0_copy = v1_0_0;
  EXPECT_EQ(v1_0_0, v1_0_0_copy);
  EXPECT_NE(v1_0_0, v1_0_1);
  EXPECT_NE(v1_0_0, v1_1_0);
  EXPECT_NE(v1_0_0, v2_0_0);

  EXPECT_TRUE(v1_0_0 == v1_0_0_copy);
  EXPECT_FALSE(v1_0_0 == v1_0_1);

  EXPECT_TRUE(v1_0_0 != v1_0_1);
  EXPECT_FALSE(v1_0_0 != v1_0_0_copy);
}

TEST_F(SdkVersionTest, HandlesLessThan) {
  EXPECT_LT(v1_0_0, v1_0_1);
  EXPECT_LT(v1_0_1, v1_1_0);
  EXPECT_LT(v1_1_0, v2_0_0);
  EXPECT_FALSE(v1_0_0 < v1_0_0);
  EXPECT_FALSE(v1_0_1 < v1_0_0);
}

TEST_F(SdkVersionTest, HandlesGreaterThan) {
  EXPECT_GT(v1_0_1, v1_0_0);
  EXPECT_GT(v1_1_0, v1_0_1);
  EXPECT_GT(v2_0_0, v1_1_0);
  EXPECT_FALSE(v1_0_0 > v1_0_0);
  EXPECT_FALSE(v1_0_0 > v1_0_1);
}

TEST_F(SdkVersionTest, HandlesLessThanOrEqual) {
  SdkVersion v1_0_0_copy = v1_0_0;
  EXPECT_LE(v1_0_0, v1_0_0_copy);
  EXPECT_LE(v1_0_0, v1_0_1);
  EXPECT_LE(v1_0_1, v1_1_0);
  EXPECT_LE(v1_1_0, v2_0_0);
  EXPECT_FALSE(v1_0_1 <= v1_0_0);
}

TEST_F(SdkVersionTest, HandlesGreaterThanOrEqual) {
  SdkVersion v1_0_0_copy = v1_0_0;
  EXPECT_GE(v1_0_0, v1_0_0_copy);
  EXPECT_GE(v1_0_1, v1_0_0);
  EXPECT_GE(v1_1_0, v1_0_1);
  EXPECT_GE(v2_0_0, v1_1_0);
  EXPECT_FALSE(v1_0_0 >= v1_0_1);
}

TEST(QnnOptionTest, QnnLibDir) {
  Options options;
  EXPECT_EQ(options.GetQnnLibDir(), "");
  options.SetQnnLibDir("/path/to/qnn/lib");
  EXPECT_EQ(options.GetQnnLibDir(), "/path/to/qnn/lib");
}

TEST(QnnOptionTest, DspSkelDir) {
  Options options;
  EXPECT_EQ(options.GetDspSkelDir(), "");
  options.SetDspSkelDir("/path/to/dsp/skel");
  EXPECT_EQ(options.GetDspSkelDir(), "/path/to/dsp/skel");
}

}  // namespace
}  // namespace qnn
