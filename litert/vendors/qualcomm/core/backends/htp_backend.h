// Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef ODML_LITERT_LITERT_VENDORS_QUALCOMM_CORE_BACKENDS_HTP_BACKEND_H_
#define ODML_LITERT_LITERT_VENDORS_QUALCOMM_CORE_BACKENDS_HTP_BACKEND_H_

#include <cstdint>
#include <list>
#include <memory>
#include <optional>
#include <vector>

#include "HTP/QnnHtpCommon.h"  // from @qairt
#include "HTP/QnnHtpDevice.h"  // from @qairt
// QAIRT >= 2.47 moves some HTP device definitions from QnnHtpDevice.h to
// QnnHtpDeviceConfigShared.h.
#if __has_include("HTP/QnnHtpDeviceConfigShared.h")
#include "HTP/QnnHtpDeviceConfigShared.h"  // from @qairt
#endif
#include "QnnDevice.h"  // from @qairt
#include "QnnInterface.h"  // from @qairt
#include "QnnTypes.h"  // from @qairt
#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "litert/vendors/qualcomm/core/backends/graph_config_builder.h"
#include "litert/vendors/qualcomm/core/backends/qnn_backend.h"
#include "litert/vendors/qualcomm/core/common.h"
#include "litert/vendors/qualcomm/core/schema/soc_table.h"

namespace qnn {

class HtpBackend : public QnnBackend {
 public:
  struct PlatformInfoDeleter {
    const QNN_INTERFACE_VER_TYPE* api_;
    void operator()(const QnnDevice_PlatformInfo_t* ptr) const {
      if (ptr) api_->deviceFreePlatformInfo(nullptr, ptr);
    }
  };

  using QnnDevicePlatformInfo =
      std::unique_ptr<const QnnDevice_PlatformInfo_t, PlatformInfoDeleter>;

  static const char* GetLibraryName() {
#if defined(_WIN32)
    return "QnnHtp.dll";
#else
    return "libQnnHtp.so";
#endif
  }

  static Qnn_Version_t GetExpectedBackendVersion() {
    Qnn_Version_t backend_version;
    backend_version.major = QNN_HTP_API_VERSION_MAJOR;
    backend_version.minor = QNN_HTP_API_VERSION_MINOR;
    backend_version.patch = QNN_HTP_API_VERSION_PATCH;
    return backend_version;
  }

  explicit HtpBackend(const QNN_INTERFACE_VER_TYPE* qnn_api);

  // Declared here, defined in .cc so the unique_ptr to the incomplete
  // HtpPerfControl (pimpl) is destroyed where its type is complete.
  ~HtpBackend();

  HtpBackend(const HtpBackend&) = delete;
  HtpBackend& operator=(const HtpBackend&) = delete;
  HtpBackend(HtpBackend&&) = delete;
  HtpBackend& operator=(HtpBackend&&) = delete;

  bool Init(const Options& options, std::optional<SocInfo> soc_info) override;

  bool SetPerformanceMode(const Options& options) override;
  void UpVote() override;
  void ScheduleUpVote() override;
  void ScheduleDownVote() override;

  GraphConfigBuilder BuildGraphConfigs(
      const Options& options, absl::string_view qnn_graph_name) override;

  SocInfo GetSocInfo() { return soc_info_; }

 private:
  QnnHtpDevice_CustomConfig_t& AllocateHtpDeviceConfig() {
    auto& back = htp_device_configs_.emplace_back();
    back.option = QNN_HTP_DEVICE_CONFIG_OPTION_UNKNOWN;
    return back;
  }

  QnnHtpDevice_DeviceInfoExtension_t& AllocHtpDeviceInfoExtension() {
    auto& back = htp_device_info_extensions_.emplace_back();
    back.devType = QNN_HTP_DEVICE_TYPE_UNKNOWN;
    return back;
  }

  QnnDevicePlatformInfo CreateDevicePlatformInfo();

  bool CreateDevicePlatformConfigs(
      std::uint32_t htp_device_id,
      std::vector<const QnnDevice_Config_t*>& device_configs);

  bool CreateDeviceConfigs(
      const Options& options,
      std::vector<const QnnDevice_Config_t*>& device_configs);

  // The qnn_device_platform_info_ is referenced by device configurations
  // managed in the lists below. It must be destructed after the configs to
  // ensure valid references during destruction.
  QnnDevicePlatformInfo qnn_device_platform_info_;
  std::list<QnnHtpDevice_CustomConfig_t> htp_device_configs_;
  std::list<QnnHtpDevice_DeviceInfoExtension_t> htp_device_info_extensions_;
  std::uint32_t htp_device_id_{0};
  mutable absl::Mutex perf_control_mutex_;
  class HtpPerfControl;
  std::unique_ptr<HtpPerfControl> htp_perf_control_
      ABSL_GUARDED_BY(perf_control_mutex_){nullptr};
};
}  // namespace qnn

#endif  // ODML_LITERT_LITERT_VENDORS_QUALCOMM_CORE_BACKENDS_HTP_BACKEND_H_
