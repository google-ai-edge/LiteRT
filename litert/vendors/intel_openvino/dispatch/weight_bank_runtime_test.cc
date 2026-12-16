// Copyright 2026 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Host-only tests of the NPU weight bank: the handle provider that serves the
// weights pool straight from the model file, and staging, against a temp file
// standing in for the model. No NPU or OpenVINO device needed.

#include "litert/vendors/intel_openvino/dispatch/weight_bank_runtime.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>  // NOLINT
#include <fstream>
#include <ios>
#include <iterator>
#include <string>
#include <system_error>  // NOLINT
#include <vector>

#include <gtest/gtest.h>
#include "openvino/runtime/file_handle.hpp"

#ifdef LITERT_WINDOWS_OS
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

// The pool sits at an offset that is not a multiple of any page or mapping
// granularity, inside a model buffer that itself starts at kModelOffset in the
// file (a model embedded in a larger file, like a .litertlm section).
constexpr uint64_t kModelOffset = 65536 + 4096 + 7;
constexpr uint64_t kPoolOffsetInModel = 2 * 65536 + 123;
constexpr size_t kPoolSize = (size_t{1} << 20) + 4097;
constexpr size_t kTrailer = 777;

uint8_t PatternByte(uint64_t i) {
  return static_cast<uint8_t>((i * 2654435761u) >> 13);
}

// A model-like file: kModelOffset + kPoolOffsetInModel header bytes, the pool,
// a trailer. The pool is also kept in memory, standing in for the model
// mapping the dispatch library sees.
class ModelFile {
 public:
  ModelFile() {
    path_ = std::filesystem::path(::testing::TempDir()) /
            (std::string("weight_bank_runtime_test_") +
             ::testing::UnitTest::GetInstance()->current_test_info()->name() +
             ".bin");
    pool_.resize(kPoolSize);
    for (size_t i = 0; i < kPoolSize; ++i) pool_[i] = PatternByte(i + 1);
    std::ofstream out(path_, std::ios::binary | std::ios::trunc);
    const std::vector<char> header(kModelOffset + kPoolOffsetInModel, 'H');
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    out.write(reinterpret_cast<const char*>(pool_.data()),
              static_cast<std::streamsize>(pool_.size()));
    const std::vector<char> trailer(kTrailer, 'T');
    out.write(trailer.data(), static_cast<std::streamsize>(trailer.size()));
  }
  ~ModelFile() {
    CloseRuntimeHandle();
    std::error_code ec;
    std::filesystem::remove(path_, ec);
  }

  // Opens the file the way the runtime holds it.
  void OpenAsRuntime() {
#ifdef LITERT_WINDOWS_OS
    handle_ = ::CreateFileW(
        path_.c_str(), GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    ASSERT_NE(handle_, INVALID_HANDLE_VALUE);
#else
    fd_ = ::open(path_.c_str(), O_RDONLY);
    ASSERT_GE(fd_, 0);
#endif
  }
  void CloseRuntimeHandle() {
#ifdef LITERT_WINDOWS_OS
    if (handle_ != INVALID_HANDLE_VALUE) ::CloseHandle(handle_);
    handle_ = INVALID_HANDLE_VALUE;
#else
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
#endif
  }

  // Gives the bank the model file the way the runtime does on this platform:
  // on Windows through SetModelFile, on POSIX through PoolSource::fd.
  PoolSource Source(NpuSharedBank& bank, int64_t offset_error = 0) {
    PoolSource src;
    src.data = pool_.data();
    src.size = pool_.size();
    src.offset_in_model = kPoolOffsetInModel + offset_error;
#ifdef LITERT_WINDOWS_OS
    bank.SetModelFile(handle_, kModelOffset);
#else
    src.fd = fd_;
    src.file_offset = kModelOffset + kPoolOffsetInModel + offset_error;
#endif
    return src;
  }

  const std::vector<uint8_t>& pool() const { return pool_; }

 private:
  std::filesystem::path path_;
  std::vector<uint8_t> pool_;
#ifdef LITERT_WINDOWS_OS
  HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
  int fd_ = -1;
#endif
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
  EXPECT_TRUE(::SetFilePointerEx(handle, zero, &position, FILE_CURRENT));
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
    if (!::ReadFile(handle, bytes.data() + got,
                    static_cast<DWORD>(size - got), &n, nullptr) ||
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
  ::CloseHandle(handle);
#else
  ::close(handle);
#endif
}

// Closes a handle from the provider the way OpenVINO does: not at all when the
// provider shares the bank's handle (see ProviderSharesModelFileHandle).
void CloseProvided(ov::FileHandle handle) {
  if (!ProviderSharesModelFileHandle()) Close(handle);
}

std::vector<uint8_t> ReadWholeFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  return std::vector<uint8_t>(std::istreambuf_iterator<char>(in), {});
}

TEST(NpuSharedBankTest, HandleProviderServesThePoolFromTheModelFile) {
  ModelFile model;
  model.OpenAsRuntime();
  NpuSharedBank bank;
  ov::FileHandleProvider provider = bank.MakeHandleProvider(model.Source(bank));
  ASSERT_TRUE(provider);
  // The runtime's handle is only borrowed: the provider must keep working
  // after the runtime closes it.
  model.CloseRuntimeHandle();

  // NPUW calls the provider once per weight and owns each result.
  for (int call = 0; call < 3; ++call) {
    const ov::FileHandle handle = provider();
    ASSERT_TRUE(IsValid(handle));
    EXPECT_EQ(Position(handle), kModelOffset + kPoolOffsetInModel);
    const std::vector<uint8_t> head = ReadFromPosition(handle, 4096);
    EXPECT_EQ(head, std::vector<uint8_t>(model.pool().begin(),
                                         model.pool().begin() + 4096));
    CloseProvided(handle);
  }
  // Later partitions get a provider over the same resolved file.
  EXPECT_TRUE(bank.MakeHandleProvider(PoolSource{}));
}

TEST(NpuSharedBankTest, HandleProviderHandlesArePositionedAtThePool) {
  ModelFile model;
  model.OpenAsRuntime();
  NpuSharedBank bank;
  ov::FileHandleProvider provider = bank.MakeHandleProvider(model.Source(bank));
  ASSERT_TRUE(provider);
  const ov::FileHandle first = provider();
  ASSERT_TRUE(IsValid(first));
  ReadFromPosition(first, 100);  // Moves |first|.
  const ov::FileHandle second = provider();
  ASSERT_TRUE(IsValid(second));
  if (ProviderSharesModelFileHandle()) {
    // One handle, re-seeked to the pool on every call.
    EXPECT_EQ(first, second);
    EXPECT_EQ(Position(second), kModelOffset + kPoolOffsetInModel);
    return;
  }
  EXPECT_EQ(Position(first), kModelOffset + kPoolOffsetInModel + 100);
  EXPECT_EQ(Position(second), kModelOffset + kPoolOffsetInModel);
  Close(first);
  Close(second);
}

TEST(NpuSharedBankTest, HandleProviderRejectsWrongOffset) {
  ModelFile model;
  model.OpenAsRuntime();
  NpuSharedBank bank;
  EXPECT_FALSE(bank.MakeHandleProvider(model.Source(bank, /*offset_error=*/1)));
  // Resolve-once: the failed probe is not repeated, and setting the model
  // file again afterwards doesn't bring back an unprobed provider.
  EXPECT_FALSE(bank.MakeHandleProvider(model.Source(bank)));
}

TEST(NpuSharedBankTest, HandleProviderNeedsTheModelFile) {
  ModelFile model;
  NpuSharedBank bank;
  PoolSource src;
  src.data = model.pool().data();
  src.size = model.pool().size();
  src.offset_in_model = kPoolOffsetInModel;
  EXPECT_FALSE(bank.MakeHandleProvider(src));
}

TEST(NpuSharedBankTest, SetModelFileIgnoresNullHandle) {
  ModelFile model;
  NpuSharedBank bank;
  bank.SetModelFile(nullptr, kModelOffset);
  PoolSource src;
  src.data = model.pool().data();
  src.size = model.pool().size();
  src.offset_in_model = kPoolOffsetInModel;
  EXPECT_FALSE(bank.MakeHandleProvider(src));
}

TEST(NpuSharedBankTest, HandleProviderStaysOffAfterAFallback) {
  ModelFile model;
  model.OpenAsRuntime();
  NpuSharedBank bank;
  // The first partition has no pool in memory, so the bank falls back to
  // staging even though it has the model file...
  PoolSource empty = model.Source(bank);
  empty.data = nullptr;
  empty.size = 0;
  EXPECT_FALSE(bank.MakeHandleProvider(empty));
  // ...and later partitions must not get a provider over the unprobed file.
  EXPECT_FALSE(bank.MakeHandleProvider(model.Source(bank)));
}

#ifdef LITERT_WINDOWS_OS
TEST(NpuSharedBankTest, SetModelFileIgnoresInvalidHandle) {
  ModelFile model;
  NpuSharedBank bank;
  // INVALID_HANDLE_VALUE is also the current-process pseudo handle, which
  // DuplicateHandle would accept.
  bank.SetModelFile(INVALID_HANDLE_VALUE, kModelOffset);
  PoolSource src;
  src.data = model.pool().data();
  src.size = model.pool().size();
  src.offset_in_model = kPoolOffsetInModel;
  EXPECT_FALSE(bank.MakeHandleProvider(src));
}
#endif  // LITERT_WINDOWS_OS

TEST(NpuSharedBankTest, EnsureOnDiskStagesThePoolFromMemory) {
  ModelFile model;
  std::string path;
  {
    NpuSharedBank bank;
    PoolSource src;
    src.data = model.pool().data();
    src.size = model.pool().size();
    path = bank.EnsureOnDisk(src);
    ASSERT_FALSE(path.empty());
    EXPECT_EQ(ReadWholeFile(path), model.pool());
    EXPECT_EQ(bank.EnsureOnDisk(PoolSource{}), path);  // Write once.
  }
  EXPECT_FALSE(std::filesystem::exists(path));  // The bank owned it.
}

}  // namespace
}  // namespace litert::openvino
