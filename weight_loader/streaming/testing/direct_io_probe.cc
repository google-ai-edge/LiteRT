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

#include "weight_loader/streaming/testing/direct_io_probe.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>  // NOLINT(build/c++11)
#include <new>
#include <string>
#include <unordered_map>
#include <vector>

#include "litert/c/litert_common.h"
#include "weight_loader/streaming/direct_io_file.h"
#include "weight_loader/streaming/expert_record_source.h"
#include "weight_loader/weight_file_range.h"

namespace weight_loader::streaming::stream_testing {
namespace {

struct AlignedDeleter {
  void operator()(void* ptr) const {
    if (ptr != nullptr) {
      ::operator delete(ptr, std::align_val_t(kDirectIoBlockSize));
    }
  }
};

bool ProbeDirectory(const std::string& dir) {
  static std::atomic<uint64_t> counter{0};
  const uint64_t id = counter.fetch_add(1, std::memory_order_relaxed);
  const std::string sep =
      (!dir.empty() && (dir.back() == '/' || dir.back() == '\\')) ? "" : "/";
  const std::string path =
      dir + sep + "litert_direct_io_probe_" + std::to_string(id) + ".bin";

  std::vector<uint8_t> expected(kDirectIoBlockSize);
  for (size_t i = 0; i < expected.size(); ++i) {
    expected[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xffu);
  }
  std::FILE* fp = std::fopen(path.c_str(), "wb");
  if (fp == nullptr) return false;
  const size_t written = std::fwrite(expected.data(), 1, expected.size(), fp);
  const int closed = std::fclose(fp);
  if (written != expected.size() || closed != 0) {
    std::remove(path.c_str());
    return false;
  }

  bool supported = false;
  {
    WeightFileRange range{};
    range.struct_size = sizeof(range);
    range.path = path.c_str();
    range.offset = 0;
    range.length = kDirectIoBlockSize;
    auto file = DirectIoFile::Open(range, DirectIoMode::kRequired);
    if (file.HasValue() && (*file)->direct_io()) {
      std::unique_ptr<void, AlignedDeleter> buf(
          ::operator new(kDirectIoBlockSize,
                         std::align_val_t(kDirectIoBlockSize)));
      if ((*file)->ReadAt(0, buf.get(), kDirectIoBlockSize) ==
              kLiteRtStatusOk &&
          std::memcmp(buf.get(), expected.data(), kDirectIoBlockSize) == 0) {
        supported = true;
      }
    }
  }
  std::remove(path.c_str());
  return supported;
}

}  // namespace

bool DirectorySupportsDirectIo(const std::string& dir) {
  static auto& mu = *new std::mutex();
  static auto& cache = *new std::unordered_map<std::string, bool>();
  std::lock_guard<std::mutex> lock(mu);  // NOLINT(build/c++11)
  auto it = cache.find(dir);
  if (it != cache.end()) return it->second;
  const bool supported = ProbeDirectory(dir);
  cache.emplace(dir, supported);
  std::fprintf(stderr, "direct_io_supported=%d dir=%s\n", supported ? 1 : 0,
               dir.c_str());
  std::fflush(stderr);
  return supported;
}

bool RequireDirectIoEnv() {
  const char* value =
      std::getenv("LITERT_WEIGHT_STREAMING_TEST_REQUIRE_DIRECT_IO");
  return value != nullptr && std::strcmp(value, "1") == 0;
}

}  // namespace weight_loader::streaming::stream_testing
