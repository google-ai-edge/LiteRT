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

#ifndef ODML_LITERT_LITERT_VENDORS_NVIDIA_TENSORRT_VERSION_H_
#define ODML_LITERT_LITERT_VENDORS_NVIDIA_TENSORRT_VERSION_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <tuple>

// The version of the TensorRT-RTX runtime a process loaded against the
// version of the headers the NVIDIA backend was compiled with: the line that
// reports both, and whether the pair may run. No TensorRT types and no calls
// into the library, so the policy has a test that needs neither.

namespace litert::nvidia {

struct TensorRtVersion {
  int32_t major = 0;
  int32_t minor = 0;
  int32_t patch = 0;
  // Printed, never compared: a release keeps its major.minor.patch when its
  // build is renumbered (an early-access build against the final one).
  int32_t build = 0;

  friend bool operator==(const TensorRtVersion& a, const TensorRtVersion& b) {
    return std::tie(a.major, a.minor, a.patch, a.build) ==
           std::tie(b.major, b.minor, b.patch, b.build);
  }
};

// Whether the release of `a` (major, minor, patch) precedes the release of
// `b`. The build number does not count.
inline bool TensorRtReleaseIsOlder(const TensorRtVersion& a,
                                   const TensorRtVersion& b) {
  return std::tie(a.major, a.minor, a.patch) <
         std::tie(b.major, b.minor, b.patch);
}

// The version a loaded runtime reports: `library_version` is
// getInferLibVersion(), major * 10000 + minor * 100 + patch, and
// `build_version` is getInferLibBuildVersion().
inline TensorRtVersion TensorRtVersionFromRuntime(int32_t library_version,
                                                  int32_t build_version) {
  return {library_version / 10000, library_version / 100 % 100,
          library_version % 100, build_version};
}

// "major.minor.patch.build".
inline std::string TensorRtVersionString(const TensorRtVersion& version) {
  return std::to_string(version.major) + "." + std::to_string(version.minor) +
         "." + std::to_string(version.patch) + "." +
         std::to_string(version.build);
}

// The line the compiler plugin and the dispatch library each log once per
// process. `library_path` is the file the loader opened; empty prints as
// "unknown".
inline std::string TensorRtRuntimeVersionLine(const TensorRtVersion& runtime,
                                              const TensorRtVersion& headers,
                                              const std::string& library_path) {
  return "NVIDIA TensorRT-RTX runtime version " +
         TensorRtVersionString(runtime) + " (headers " +
         TensorRtVersionString(headers) +
         ") library=" + (library_path.empty() ? "unknown" : library_path);
}

// Why `runtime` may not serve code compiled against `headers`, or an empty
// string when it may. A runtime of another major version is refused, and so is
// one of an older release than the headers (major, minor, patch): the code
// may call entries the library does not have. Everything else is accepted: a
// newer release of the same major version, which is what lets a build against
// the 1.7.1 headers run on a 1.8.1 runtime, and any build of the headers'
// release.
inline std::string TensorRtRuntimeIncompatibility(
    const TensorRtVersion& runtime, const TensorRtVersion& headers) {
  const std::string versions = "runtime version " +
                               TensorRtVersionString(runtime) + ", headers " +
                               TensorRtVersionString(headers);
  if (runtime.major != headers.major) {
    return "the TensorRT-RTX runtime has another major version than the "
           "headers this library was built with (" +
           versions + ")";
  }
  if (TensorRtReleaseIsOlder(runtime, headers)) {
    return "the TensorRT-RTX runtime is older than the headers this library "
           "was built with (" +
           versions + ")";
  }
  return "";
}

// How well `file_name`, the last component of a loaded object's path, names
// the TensorRT-RTX runtime library, for picking that library among the loaded
// objects: 2 when it is the file LITERT_NVIDIA_TENSORRT_RTX_LIBRARY names
// (`override_value`, null or empty when unset; only its last component
// counts), 1 when it contains "tensorrt_rtx" as the library's own names do
// (libtensorrt_rtx.so.1; the SDK's ONNX parser and shim libraries do not),
// 0 otherwise. Directories never count: the caller passes the file name.
inline int TensorRtRtxLibraryFileNameRank(const std::string& file_name,
                                          const char* override_value) {
  if (file_name.empty()) {
    return 0;
  }
  if (override_value != nullptr && override_value[0] != '\0') {
    const std::string override_path(override_value);
    const size_t slash = override_path.rfind('/');
    if (file_name == (slash == std::string::npos
                          ? override_path
                          : override_path.substr(slash + 1))) {
      return 2;
    }
  }
  return file_name.find("tensorrt_rtx") != std::string::npos ? 1 : 0;
}

}  // namespace litert::nvidia

#endif  // ODML_LITERT_LITERT_VENDORS_NVIDIA_TENSORRT_VERSION_H_
