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

#ifndef ODML_LITERT_LITERT_VENDORS_NVIDIA_TENSORRT_RUNTIME_H_
#define ODML_LITERT_LITERT_VENDORS_NVIDIA_TENSORRT_RUNTIME_H_

#if defined(__linux__)
#include <link.h>

#include <cstdlib>
#include <cstring>
#endif

#include <cstddef>
#include <mutex>  // NOLINT(build/c++11)
#include <string>

#include "litert/c/internal/litert_logging.h"
#include "litert/c/litert_common.h"
#include "NvInferRuntime.h"
#include "NvInferVersion.h"
#include "litert/vendors/nvidia/tensorrt_version.h"

// The TensorRT-RTX runtime library this process loaded: which file, which
// version, and whether it may serve this build (tensorrt_version.h). Calls
// into the library, so the code that includes this links it.

namespace litert::nvidia {

// The version the loaded runtime reports.
inline TensorRtVersion LoadedTensorRtVersion() {
  return TensorRtVersionFromRuntime(getInferLibVersion(),
                                    getInferLibBuildVersion());
}

// The version of the headers this code was compiled with.
inline TensorRtVersion TensorRtHeadersVersion() {
  return {NV_TENSORRT_MAJOR, NV_TENSORRT_MINOR, NV_TENSORRT_PATCH,
          NV_TENSORRT_BUILD};
}

// The file of the TensorRT-RTX runtime library loaded in this process, with
// symbolic links resolved: among the loaded objects, the one whose file name
// ranks highest (TensorRtRtxLibraryFileNameRank: the file
// LITERT_NVIDIA_TENSORRT_RTX_LIBRARY names, else a file called *tensorrt_rtx*),
// the first loaded of equals. Empty when there is none, which is the case
// before the first call into the library when it is opened on demand, and on
// platforms other than Linux. For reporting only.
inline std::string LoadedTensorRtRtxLibraryPath() {
#if defined(__linux__)
  struct Search {
    // The variable the Linux dynamic-loading stub reads
    // (tensorrt_rtx/library_name.h). A build that links the SDK library
    // directly has no such loader; the name match then decides.
    const char* override_value =
        std::getenv("LITERT_NVIDIA_TENSORRT_RTX_LIBRARY");
    int rank = 0;
    std::string path;
  } search;
  dl_iterate_phdr(
      [](struct dl_phdr_info* info, size_t /*size*/, void* data) -> int {
        const char* name = info->dlpi_name;
        if (name == nullptr || name[0] == '\0') {
          return 0;
        }
        auto* search = static_cast<Search*>(data);
        const char* slash = std::strrchr(name, '/');
        const int rank = TensorRtRtxLibraryFileNameRank(
            slash != nullptr ? slash + 1 : name, search->override_value);
        if (rank > search->rank) {
          search->rank = rank;
          search->path = name;
        }
        return 0;
      },
      &search);
  if (search.path.empty()) {
    return search.path;
  }
  if (char* resolved = realpath(search.path.c_str(), nullptr);
      resolved != nullptr) {
    search.path = resolved;
    std::free(resolved);
  }
  return search.path;
#else
  return "";
#endif
}

// Logs, once per process for each library that holds this function, the line
//   NVIDIA TensorRT-RTX runtime version <runtime> (headers <headers>)
//   library=<file>
// and returns an error, after logging why, when the runtime may not serve
// this build (another major version, or an older release than the headers). The
// compiler plugin calls it when a plugin is created and the dispatch library
// when it is initialized.
inline LiteRtStatus CheckTensorRtRuntimeVersion() {
  const TensorRtVersion runtime = LoadedTensorRtVersion();
  const TensorRtVersion headers = TensorRtHeadersVersion();
  static std::once_flag logged;
  std::call_once(logged, [&] {
    LITERT_LOG(LITERT_INFO, "%s",
               TensorRtRuntimeVersionLine(runtime, headers,
                                          LoadedTensorRtRtxLibraryPath())
                   .c_str());
  });
  const std::string problem = TensorRtRuntimeIncompatibility(runtime, headers);
  if (!problem.empty()) {
    LITERT_LOG(LITERT_ERROR, "NVIDIA TensorRT-RTX: %s", problem.c_str());
    return kLiteRtStatusErrorRuntimeFailure;
  }
  return kLiteRtStatusOk;
}

}  // namespace litert::nvidia

#endif  // ODML_LITERT_LITERT_VENDORS_NVIDIA_TENSORRT_RUNTIME_H_
