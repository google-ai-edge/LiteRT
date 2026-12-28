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

#ifndef THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_TESTING_DIRECT_IO_PROBE_H_
#define THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_TESTING_DIRECT_IO_PROBE_H_

#include <string>

namespace weight_loader::streaming::stream_testing {

// Probes `dir` once (cached per directory path) by writing a 4 KiB scratch
// file and running one aligned direct read through DirectIoFile::Open(...,
// DirectIoMode::kRequired). Logs `direct_io_supported=<0|1> dir=<dir>` once
// per probed directory.
bool DirectorySupportsDirectIo(const std::string& dir);

// Returns true when LITERT_WEIGHT_STREAMING_TEST_REQUIRE_DIRECT_IO is "1".
bool RequireDirectIoEnv();

}  // namespace weight_loader::streaming::stream_testing

#endif  // THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_TESTING_DIRECT_IO_PROBE_H_
