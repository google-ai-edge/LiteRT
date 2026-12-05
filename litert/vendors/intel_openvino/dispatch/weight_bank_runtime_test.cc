// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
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

// Host-only tests of the NPU weight bank: how the pool's file is taken from a
// LiteRtMemBuffer, the NPUW handle provider and the chunked staging, against a
// temp file that stands in for the model. No NPU or OpenVINO device needed.

#include "litert/vendors/intel_openvino/dispatch/weight_bank_runtime.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>  // NOLINT
#include <fstream>
#include <ios>
#include <iterator>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "openvino/runtime/file_handle.hpp"
#include "litert/c/litert_common.h"
#include "litert/vendors/c/litert_dispatch.h"
#include "litert/vendors/c/litert_dispatch_api.h"

#ifdef LITERT_WINDOWS_OS
#include <fcntl.h>
#include <io.h>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace litert::openvino {
namespace {

// Two full 16 MiB staging chunks plus a short tail, at an offset that is not a
// multiple of any page or mapping granularity, so staging's chunking and the
// alignment gap of the handle provider's probe are both exercised.
constexpr size_t kPoolSize = (size_t{32} << 20) + 4097;
constexpr uint64_t kPoolOffset = 3 * 65536 + 123;
constexpr size_t kTrailer = 777;

#ifdef LITERT_WINDOWS_OS
constexpr LiteRtApiVersion kRuntimeAbi_1_0 = {1, 0, 0};
#endif
constexpr LiteRtApiVersion kRuntimeAbiCurrent = {
    LITERT_DISPATCH_ABI_VERSION_MAJOR, LITERT_DISPATCH_ABI_VERSION_MINOR,
    LITERT_DISPATCH_ABI_VERSION_PATCH};

uint8_t PatternByte(uint64_t i) {
  return static_cast<uint8_t>((i * 2654435761u) >> 13);
}

// A model-like file: kPoolOffset bytes of header, the pool, a trailer. The
// pool is also kept in memory, standing in for the model mapping the
// dispatch sees.
class ModelFile {
 public:
  ModelFile() {
    path_ = std::filesystem::temp_directory_path() /
            ("weight_bank_runtime_test_" +
             std::to_string(std::random_device{}()) + ".bin");
    pool_.resize(kPoolSize);
    for (size_t i = 0; i < kPoolSize; ++i) pool_[i] = PatternByte(i + 1);
    std::ofstream out(path_, std::ios::binary | std::ios::trunc);
    const std::vector<char> header(kPoolOffset, 'H');
    out.write(header.data(), header.size());
    out.write(reinterpret_cast<const char*>(pool_.data()), pool_.size());
    const std::vector<char> trailer(kTrailer, 'T');
    out.write(trailer.data(), trailer.size());
  }
  ~ModelFile() {
    CloseRuntimeDescriptor();
    std::error_code ec;
    std::filesystem::remove(path_, ec);
  }

  // Opens the file the way the runtime does: a C runtime descriptor (the
  // tflite::MMAPAllocation one), from which compiled_model.cc derives the OS
  // handle on Windows.
  void OpenAsRuntime() {
#ifdef LITERT_WINDOWS_OS
    fd_ = _wopen(path_.c_str(), _O_RDONLY | _O_BINARY);
    ASSERT_GE(fd_, 0);
    os_handle_ = reinterpret_cast<void*>(_get_osfhandle(fd_));
#else
    fd_ = ::open(path_.c_str(), O_RDONLY);
    ASSERT_GE(fd_, 0);
#endif
  }
  void CloseRuntimeDescriptor() {
    if (fd_ < 0) return;
#ifdef LITERT_WINDOWS_OS
    _close(fd_);
#else
    ::close(fd_);
#endif
    fd_ = -1;
    os_handle_ = nullptr;
  }

  // What the runtime passes to the dispatch for a model mapped at |base_addr|
  // whose first byte is at file offset 0: fd on POSIX, OS handle on Windows.
  LiteRtMemBuffer RuntimeBuffer(const void* base_addr) const {
    LiteRtMemBuffer buffer{};
#ifdef LITERT_WINDOWS_OS
    buffer.fd = -1;
    buffer.os_file_handle = os_handle_;
#else
    buffer.fd = fd_;
#endif
    buffer.base_addr = base_addr;
    buffer.alloc_base_file_offset = 0;
    return buffer;
  }

  // The source the bank gets for the file-backed pool, with an optional
  // offset error.
  PoolSource Source(int64_t offset_error = 0) const {
    PoolSource src;
    src.data = pool_.data();
    src.size = pool_.size();
    src.file_offset = kPoolOffset + offset_error;
    src.file_backed = true;
#ifdef LITERT_WINDOWS_OS
    src.os_file_handle = os_handle_;
#else
    src.fd = fd_;
#endif
    return src;
  }

  const std::vector<uint8_t>& pool() const { return pool_; }
  // Position of the runtime's own descriptor; the bank must never move it.
  uint64_t RuntimePosition() const {
#ifdef LITERT_WINDOWS_OS
    return static_cast<uint64_t>(_lseeki64(fd_, 0, SEEK_CUR));
#else
    return static_cast<uint64_t>(::lseek(fd_, 0, SEEK_CUR));
#endif
  }

 private:
  std::filesystem::path path_;
  std::vector<uint8_t> pool_;
  int fd_ = -1;
  void* os_handle_ = nullptr;
};

bool IsValid(ov::FileHandle handle) {
#ifdef LITERT_WINDOWS_OS
  return handle != nullptr && handle != INVALID_HANDLE_VALUE;
#else
  return handle >= 0;
#endif
}

uint64_t Position(ov::FileHandle handle) {
#ifdef LITERT_WINDOWS_OS
  LARGE_INTEGER zero{};
  LARGE_INTEGER position{};
  EXPECT_TRUE(SetFilePointerEx(handle, zero, &position, FILE_CURRENT));
  return static_cast<uint64_t>(position.QuadPart);
#else
  return static_cast<uint64_t>(::lseek(handle, 0, SEEK_CUR));
#endif
}

// Reads |size| bytes from the handle's current position.
std::vector<uint8_t> ReadFromPosition(ov::FileHandle handle, size_t size) {
  std::vector<uint8_t> bytes(size);
  size_t got = 0;
  while (got < size) {
#ifdef LITERT_WINDOWS_OS
    DWORD n = 0;
    if (!::ReadFile(handle, bytes.data() + got, static_cast<DWORD>(size - got),
                  &n, nullptr) ||
        n == 0) {
      break;
    }
#else
    const ssize_t n = ::read(handle, bytes.data() + got, size - got);
    if (n <= 0) break;
#endif
    got += static_cast<size_t>(n);
  }
  bytes.resize(got);
  return bytes;
}

void Close(ov::FileHandle handle) {
#ifdef LITERT_WINDOWS_OS
  CloseHandle(handle);
#else
  ::close(handle);
#endif
}

std::vector<uint8_t> ReadWholeFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  return std::vector<uint8_t>(std::istreambuf_iterator<char>(in), {});
}

class WeightBankRuntimeTest : public ::testing::Test {
 protected:
  void SetUp() override {
#ifdef LITERT_WINDOWS_OS
    _putenv_s("LITERT_OV_WEIGHTS_PATH", "");
#else
    ::unsetenv("LITERT_OV_WEIGHTS_PATH");
#endif
    SetRuntimeDispatchAbiVersion(kRuntimeAbiCurrent);
  }
  void TearDown() override {
    SetRuntimeDispatchAbiVersion(kRuntimeAbiCurrent);
  }
};

TEST_F(WeightBankRuntimeTest, MakePoolSourceTakesTheFileFromTheRuntime) {
  ModelFile model;
  model.OpenAsRuntime();
  // A model "mapping" whose pool starts at kPoolOffset.
  std::vector<uint8_t> mapping(kPoolOffset + 16);
  const uint8_t* pool = mapping.data() + kPoolOffset;

  const LiteRtMemBuffer buffer = model.RuntimeBuffer(mapping.data());
  const PoolSource src = MakePoolSource(buffer, pool, 16);
  EXPECT_EQ(src.data, pool);
  EXPECT_EQ(src.size, 16u);
  EXPECT_TRUE(src.file_backed);
  EXPECT_EQ(src.file_offset, kPoolOffset);
#ifdef LITERT_WINDOWS_OS
  EXPECT_EQ(src.fd, -1);
  EXPECT_EQ(src.os_file_handle, buffer.os_file_handle);
#else
  EXPECT_EQ(src.fd, buffer.fd);
  EXPECT_EQ(src.os_file_handle, nullptr);
#endif
}

TEST_F(WeightBankRuntimeTest, MakePoolSourceAddsAllocBaseFileOffset) {
  ModelFile model;
  model.OpenAsRuntime();
  std::vector<uint8_t> mapping(64);
  LiteRtMemBuffer buffer = model.RuntimeBuffer(mapping.data());
  buffer.alloc_base_file_offset = 1000;  // model embedded in a larger file
  const PoolSource src = MakePoolSource(buffer, mapping.data() + 24, 8);
  EXPECT_EQ(src.file_offset, 1024u);
}

TEST_F(WeightBankRuntimeTest, MakePoolSourceNotFileBacked) {
  std::vector<uint8_t> mapping(64);
  LiteRtMemBuffer buffer{};
  buffer.fd = -1;
  buffer.base_addr = mapping.data();
  const PoolSource src = MakePoolSource(buffer, mapping.data(), 64);
  EXPECT_FALSE(src.file_backed);
  EXPECT_EQ(src.fd, -1);
  EXPECT_EQ(src.os_file_handle, nullptr);
}

#ifdef LITERT_WINDOWS_OS
// A runtime with Dispatch ABI 1.0 passes a LiteRtMemBuffer without
// os_file_handle (whatever is there must not be read) and its C runtime
// descriptor, which must never be used here.
TEST_F(WeightBankRuntimeTest, MakePoolSourceIgnoresOldRuntimeFields) {
  SetRuntimeDispatchAbiVersion(kRuntimeAbi_1_0);
  std::vector<uint8_t> mapping(64);
  LiteRtMemBuffer buffer{};
  buffer.fd = 3;
  buffer.base_addr = mapping.data();
  buffer.os_file_handle = reinterpret_cast<void*>(0x1234);  // out-of-bounds
  const PoolSource src = MakePoolSource(buffer, mapping.data(), 64);
  EXPECT_EQ(src.fd, -1);
  EXPECT_EQ(src.os_file_handle, nullptr);
  EXPECT_TRUE(src.file_backed);  // the descriptor still says "file-backed"
}

TEST_F(WeightBankRuntimeTest, MakePoolSourceIgnoresOtherAbiMajor) {
  SetRuntimeDispatchAbiVersion({LITERT_DISPATCH_ABI_VERSION_MAJOR + 1, 5, 0});
  std::vector<uint8_t> mapping(64);
  LiteRtMemBuffer buffer{};
  buffer.fd = -1;
  buffer.base_addr = mapping.data();
  buffer.os_file_handle = reinterpret_cast<void*>(0x1234);
  EXPECT_EQ(MakePoolSource(buffer, mapping.data(), 64).os_file_handle,
            nullptr);
}
#endif  // LITERT_WINDOWS_OS

TEST_F(WeightBankRuntimeTest, HandleProviderServesThePoolFromTheModelFile) {
  ModelFile model;
  model.OpenAsRuntime();
  NpuSharedBank bank;
  ov::FileHandleProvider provider = bank.MakeHandleProvider(model.Source());
  ASSERT_TRUE(provider);
  // The runtime's own handle is only borrowed: the provider must keep working
  // after the runtime closes it.
  model.CloseRuntimeDescriptor();

  // NPUW calls the provider once per weight and owns each result.
  for (int call = 0; call < 3; ++call) {
    const ov::FileHandle handle = provider();
    ASSERT_TRUE(IsValid(handle));
    EXPECT_EQ(Position(handle), kPoolOffset);
    const std::vector<uint8_t> head = ReadFromPosition(handle, 4096);
    EXPECT_EQ(head, std::vector<uint8_t>(model.pool().begin(),
                                         model.pool().begin() + 4096));
    Close(handle);
  }
  // Later partitions get a provider over the same resolved file.
  EXPECT_TRUE(bank.MakeHandleProvider(PoolSource{}));
}

TEST_F(WeightBankRuntimeTest, HandleProviderHandlesHaveIndependentPositions) {
  ModelFile model;
  model.OpenAsRuntime();
  NpuSharedBank bank;
  ov::FileHandleProvider provider = bank.MakeHandleProvider(model.Source());
  ASSERT_TRUE(provider);
  const ov::FileHandle first = provider();
  const ov::FileHandle second = provider();
  ASSERT_TRUE(IsValid(first));
  ASSERT_TRUE(IsValid(second));
  ReadFromPosition(first, 100);  // moves |first| only
  EXPECT_EQ(Position(first), kPoolOffset + 100);
  EXPECT_EQ(Position(second), kPoolOffset);
  // ... and never the runtime's descriptor.
  EXPECT_EQ(model.RuntimePosition(), 0u);
  Close(first);
  Close(second);
}

TEST_F(WeightBankRuntimeTest, HandleProviderRejectsWrongOffset) {
  ModelFile model;
  model.OpenAsRuntime();
  NpuSharedBank bank;
  EXPECT_FALSE(bank.MakeHandleProvider(model.Source(/*offset_error=*/1)));
  // Resolve-once: the failed probe is not repeated.
  EXPECT_FALSE(bank.MakeHandleProvider(model.Source()));
}

TEST_F(WeightBankRuntimeTest, HandleProviderNeedsAFile) {
  ModelFile model;
  NpuSharedBank bank;
  PoolSource src;
  src.data = model.pool().data();
  src.size = model.pool().size();
  EXPECT_FALSE(bank.MakeHandleProvider(src));
}

TEST_F(WeightBankRuntimeTest, EnsureOnDiskStagesThePoolFromMemory) {
  ModelFile model;
  model.OpenAsRuntime();
  std::string path;
  {
    NpuSharedBank bank;
    // The model file is reachable, but its bytes at the claimed offset differ
    // from the pool: staging must copy the in-memory pool, never the file.
    path = bank.EnsureOnDisk(model.Source(/*offset_error=*/1));
    ASSERT_FALSE(path.empty());
    EXPECT_EQ(ReadWholeFile(path), model.pool());
    EXPECT_EQ(bank.EnsureOnDisk(PoolSource{}), path);  // write once
  }
  EXPECT_FALSE(std::filesystem::exists(path));  // the bank owned it
}

TEST_F(WeightBankRuntimeTest, EnsureOnDiskWithoutAFile) {
  ModelFile model;
  NpuSharedBank bank;
  PoolSource src;
  src.data = model.pool().data();
  src.size = model.pool().size();
  const std::string path = bank.EnsureOnDisk(src);
  ASSERT_FALSE(path.empty());
  EXPECT_EQ(ReadWholeFile(path), model.pool());
}

#ifdef LITERT_WINDOWS_OS
// The case LiteRT-LM #4023 crashed on, seen from the dispatch: a runtime older
// than Dispatch ABI 1.1 passes only its C runtime descriptor. The bank must
// stage from memory without ever touching it.
TEST_F(WeightBankRuntimeTest, EnsureOnDiskFromOldRuntimeNeverUsesTheFd) {
  ModelFile model;
  SetRuntimeDispatchAbiVersion(kRuntimeAbi_1_0);
  LiteRtMemBuffer buffer{};
  buffer.fd = 1000;  // not open in this CRT: using it would fail-fast
  buffer.base_addr = model.pool().data();
  const PoolSource src =
      MakePoolSource(buffer, model.pool().data(), model.pool().size());
  NpuSharedBank bank;
  EXPECT_FALSE(bank.MakeHandleProvider(src));
  NpuSharedBank staging_bank;
  const std::string path = staging_bank.EnsureOnDisk(src);
  ASSERT_FALSE(path.empty());
  EXPECT_EQ(ReadWholeFile(path), model.pool());
}
#endif  // LITERT_WINDOWS_OS

}  // namespace
}  // namespace litert::openvino
