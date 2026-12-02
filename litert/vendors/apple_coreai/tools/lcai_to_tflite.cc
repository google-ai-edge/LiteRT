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

// Turns an LCAI container (see `aimodel_to_lcai`) into a LiteRT model that
// runs every function of the container through the Apple CoreAI dispatch
// library:
//
//   lcai_to_tflite --lcai=model.lcai --output=model.tflite

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "absl/flags/flag.h"  // from @com_google_absl
#include "absl/flags/parse.h"  // from @com_google_absl
#include "absl/flags/usage.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/vendors/apple_coreai/tools/lcai_dispatch_model.h"

ABSL_FLAG(std::string, lcai, "", "Path of the LCAI container to convert.");
ABSL_FLAG(std::string, output, "",
          "Path of the LiteRT model to write (e.g. model.tflite).");

namespace {

using ::litert::Error;
using ::litert::Expected;
using ::litert::OwningBufferRef;

// Cap individual POSIX read/write calls below INT_MAX (required on macOS).
constexpr size_t kMaxIoChunkBytes = size_t{1} << 30;

Expected<OwningBufferRef<uint8_t>> ReadRegularFile(const std::string& path) {
  const int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    return Error(kLiteRtStatusErrorFileIO, absl::StrCat("Cannot open ", path));
  }
  struct stat st;
  if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
    close(fd);
    return Error(kLiteRtStatusErrorFileIO,
                 absl::StrCat("Not a readable regular file: ", path));
  }
  const size_t size = static_cast<size_t>(st.st_size);
  OwningBufferRef<uint8_t> buffer(size);
  bool ok = true;
  for (size_t done = 0; ok && done < size;) {
    const size_t chunk = std::min(size - done, kMaxIoChunkBytes);
    const ssize_t bytes_read = read(fd, buffer.Data() + done, chunk);
    if (bytes_read > 0) {
      done += static_cast<size_t>(bytes_read);
    } else {
      ok = bytes_read < 0 && errno == EINTR;
    }
  }
  ok = close(fd) == 0 && ok;
  if (!ok) {
    return Error(kLiteRtStatusErrorFileIO, absl::StrCat("Cannot read ", path));
  }
  return buffer;
}

// Writes `data` to a new temporary file next to `path` and renames it over
// `path`, so that `path` is either complete, with mode 0666 minus the umask,
// or untouched.
Expected<void> WriteFileAtomically(const std::string& path,
                                   litert::BufferRef<uint8_t> data) {
  std::string temporary = absl::StrCat(path, ".XXXXXX");
  const int fd = mkstemp(temporary.data());
  if (fd < 0) {
    return Error(kLiteRtStatusErrorFileIO,
                 absl::StrCat("Cannot create ", temporary));
  }
  const mode_t mask = umask(0);
  umask(mask);
  bool ok = fchmod(fd, 0666 & ~mask) == 0;
  for (size_t done = 0; ok && done < data.Size();) {
    const size_t chunk = std::min(data.Size() - done, kMaxIoChunkBytes);
    const ssize_t bytes_written = write(fd, data.StrData() + done, chunk);
    if (bytes_written > 0) {
      done += static_cast<size_t>(bytes_written);
    } else {
      ok = bytes_written < 0 && errno == EINTR;
    }
  }
  ok = close(fd) == 0 && ok;
  if (!ok || std::rename(temporary.c_str(), path.c_str()) != 0) {
    std::remove(temporary.c_str());
    return Error(kLiteRtStatusErrorFileIO, absl::StrCat("Cannot write ", path));
  }
  return {};
}

Expected<size_t> Convert(const std::string& lcai_path,
                         const std::string& output_path) {
  LITERT_ASSIGN_OR_RETURN(OwningBufferRef<uint8_t> lcai,
                          ReadRegularFile(lcai_path));
  LITERT_ASSIGN_OR_RETURN(
      OwningBufferRef<uint8_t> model,
      litert::apple_coreai::BuildDispatchModelFromLcai(lcai.Span()));
  LITERT_RETURN_IF_ERROR(WriteFileAtomically(output_path, model));
  return model.Size();
}

}  // namespace

int main(int argc, char** argv) {
  absl::SetProgramUsageMessage(
      "Builds a LiteRT Apple CoreAI dispatch model from an LCAI container.\n"
      "Usage: lcai_to_tflite --lcai=model.lcai --output=model.tflite");
  const std::vector<char*> positional = absl::ParseCommandLine(argc, argv);
  if (positional.size() > 1) {
    std::cerr << "lcai_to_tflite: unexpected argument '" << positional[1]
              << "'\n";
    return 2;
  }
  const std::string lcai_path = absl::GetFlag(FLAGS_lcai);
  const std::string output_path = absl::GetFlag(FLAGS_output);
  if (lcai_path.empty() || output_path.empty()) {
    std::cerr << "lcai_to_tflite: --lcai and --output are required\n";
    return 2;
  }
  const Expected<size_t> written = Convert(lcai_path, output_path);
  if (!written) {
    std::cerr << "lcai_to_tflite: error: " << written.Error().Message() << "\n";
    return 1;
  }
  std::cout << "Wrote " << output_path << " (" << *written << " bytes)\n";
  return 0;
}
