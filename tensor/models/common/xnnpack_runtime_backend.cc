/* Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "tensor/models/common/xnnpack_runtime_backend.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <malloc.h>
#include <process.h>
#include <windows.h>
#elif defined(__linux__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#endif
#if defined(__linux__)
#include <sched.h>
#elif defined(__APPLE__)
#include <TargetConditionals.h>
#endif

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <ios>
#include <limits>
#include <memory>
#include <optional>
#include <ostream>
#include <streambuf>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "experimental.h"  // from @XNNPACK
#include "xnnpack.h"  // from @XNNPACK
#if defined(_WIN32)
#include "absl/base/no_destructor.h"  // from @com_google_absl
#endif
#include "absl/base/thread_annotations.h"  // from @com_google_absl
#if defined(__linux__) || defined(__APPLE__)
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#endif
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#if defined(__linux__) || defined(__APPLE__)
#include "absl/status/statusor.h"  // from @com_google_absl
#endif
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_split.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/arithmetic.h"
#include "tensor/arithmetic_graph.h"
#include "tensor/backends/xnnpack/arithmetic.h"
#include "tensor/backends/xnnpack/conversion.h"
#include "tensor/backends/xnnpack/graph.h"
#include "tensor/backends/xnnpack/utils.h"
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/internal/graph.h"
#include "tensor/internal/tensor_hash.h"
#include "tensor/models/common/decoder_forward_pass.h"
#include "tensor/models/common/transformer_blocks.h"
#include "tensor/models/common/weight_cache_hash.h"
#include "tensor/runners/ml_drift/cache_file_util.h"
#include "tensor/runners/xnnpack/runner.h"
#include "tensor/tensor.h"
#include "tensor/utils/anonymous_memory.h"
#include "tensor/utils/macros.h"
#include "pthreadpool.h"  // from @pthreadpool

#if !defined(__linux__) && !defined(__APPLE__)
#include <fstream>
#endif

namespace litert::tensor::models::common::xnnpack_internal {

namespace {

using ::litert::tensor::graph::hash_internal::ComputeConstantTensorHash;
using ::litert::tensor::graph::hash_internal::FnvMixScalar;
using ::litert::tensor::graph::hash_internal::HashConstantTensorInfo;
using ::litert::tensor::graph::hash_internal::kFnvOffsetBasis;

#if defined(__linux__) || defined(__APPLE__)
// Minimal buffered output `std::streambuf` over an owned POSIX file
// descriptor, so the weight cache temp file can be created with
// `O_EXCL | O_NOFOLLOW` and still be written through `std::ostream`. Supports
// `tellp()`; any write error makes `Close()` return false.
class FdOutputStreamBuf : public std::streambuf {
 public:
  explicit FdOutputStreamBuf(int fd) : fd_(fd), buffer_(size_t{1} << 16) {
    setp(buffer_.data(), buffer_.data() + buffer_.size());
  }
  FdOutputStreamBuf(const FdOutputStreamBuf&) = delete;
  FdOutputStreamBuf& operator=(const FdOutputStreamBuf&) = delete;
  ~FdOutputStreamBuf() override { Close(); }

  // Flushes buffered bytes and closes the descriptor. Returns false if any
  // write (or the close) failed. Every later write fails.
  bool Close() {
    if (fd_ < 0) return ok_;
    ok_ = FlushBuffer() && ok_;
    ok_ = close(fd_) == 0 && ok_;
    fd_ = -1;
    // Drop the put area so later writes reach `overflow()` and fail instead
    // of being buffered.
    setp(nullptr, nullptr);
    return ok_;
  }

 protected:
  int_type overflow(int_type ch) override {
    if (fd_ < 0 || !FlushBuffer()) return traits_type::eof();
    if (!traits_type::eq_int_type(ch, traits_type::eof())) {
      *pptr() = traits_type::to_char_type(ch);
      pbump(1);
    }
    return traits_type::not_eof(ch);
  }
  std::streamsize xsputn(const char* s, std::streamsize n) override {
    if (fd_ < 0) return 0;
    if (n < static_cast<std::streamsize>(buffer_.size())) {
      return std::streambuf::xsputn(s, n);
    }
    if (!FlushBuffer() || !WriteAll(s, static_cast<size_t>(n))) return 0;
    return n;
  }
  int sync() override { return FlushBuffer() ? 0 : -1; }
  pos_type seekoff(off_type off, std::ios_base::seekdir dir,
                   std::ios_base::openmode which) override {
    if (off != 0 || dir != std::ios_base::cur ||
        (which & std::ios_base::out) == 0) {
      return pos_type(off_type(-1));
    }
    return pos_type(static_cast<off_type>(written_ + (pptr() - pbase())));
  }

 private:
  bool WriteAll(const char* data, size_t n) {
    while (n > 0) {
      if (fd_ < 0 || !ok_) return false;
      const ssize_t w = write(fd_, data, n);
      if (w < 0) {
        if (errno == EINTR) continue;
        ok_ = false;
        return false;
      }
      if (w == 0) {
        ok_ = false;
        return false;
      }
      data += w;
      n -= static_cast<size_t>(w);
      written_ += static_cast<uint64_t>(w);
    }
    return true;
  }
  bool FlushBuffer() {
    // Fails after `Close()` (so `sync()` does too); never re-arms the put
    // area.
    if (fd_ < 0) return false;
    const bool flushed =
        WriteAll(pbase(), static_cast<size_t>(pptr() - pbase()));
    setp(buffer_.data(), buffer_.data() + buffer_.size());
    return flushed;
  }

  int fd_;
  bool ok_ = true;
  uint64_t written_ = 0;
  std::vector<char> buffer_;
};
#endif  // defined(__linux__) || defined(__APPLE__)

// Visits reachable TensorGroups in left-to-right post-order without recursion
// (iOS GCD worker threads have 512 KiB stacks that overflow on 40+ layer DAGs).
// Stops immediately and returns false if `fn(group)` returns false.
//
// Invariant: each frame points into `root.group` or a parent
// `producer->inputs[i].group`, so callers must not mutate `producer` or
// `producer->inputs` during the walk; `top` is invalidated by `push_back`.
template <typename Fn>
bool VisitSubgraphPostOrder(
    const graph::Tensor& root,
    absl::flat_hash_set<const graph::TensorGroup*>* visited, Fn&& fn) {
  if (root.group == nullptr || !visited->insert(root.group.get()).second) {
    return true;
  }
  struct Frame {
    const std::shared_ptr<graph::TensorGroup>* group;
    size_t next_input;
  };
  std::vector<Frame> stack;
  stack.push_back({&root.group, 0});
  while (!stack.empty()) {
    Frame& top = stack.back();
    const std::shared_ptr<graph::TensorGroup>& group = *top.group;
    const std::shared_ptr<graph::Operation>& op = group->producer;
    if (op != nullptr && top.next_input < op->inputs.size()) {
      const graph::Tensor& input = op->inputs[top.next_input++];
      if (input.group != nullptr && visited->insert(input.group.get()).second) {
        stack.push_back({&input.group, 0});
      }
      continue;
    }
    stack.pop_back();
    if constexpr (std::is_invocable_v<
                      Fn&, const std::shared_ptr<graph::TensorGroup>&>) {
      if (!fn(group)) {
        return false;
      }
    } else {
      if (!fn(group.get())) {
        return false;
      }
    }
  }
  return true;
}

struct AliasedWeight {
  std::string name;
  const void* data = nullptr;
};

void CollectSubgraphWeightPointers(
    const graph::Tensor& t,
    const absl::flat_hash_set<SharedXnnpackState::WeightIdentity>&
        known_source_weights,
    bool skip_unmaterialized,
    absl::flat_hash_set<const graph::TensorGroup*>* visited,
    std::vector<AliasedWeight>* weight_ptrs) {
  VisitSubgraphPostOrder(t, visited, [&](const graph::TensorGroup* group) {
    if (group->producer != nullptr) {
      return true;
    }
    for (const graph::TensorInformation& info : group->tensor_infos) {
      if (info.buffer == nullptr || info.name.empty()) continue;
      // Skip buffers already cached by `SourceCacheKey` (or unmaterialized lazy
      // buffers under `--low_memory`) so we do not eagerly materialize all
      // layers up front.
      if (known_source_weights.contains(
              SharedXnnpackState::MakeWeightIdentity(info))) {
        continue;
      }
      if (skip_unmaterialized && !info.buffer->IsMaterialized()) continue;
      auto locked = info.buffer->Lock();
      const void* ptr = locked.data();
      if (ptr == nullptr) continue;
      weight_ptrs->push_back(AliasedWeight{.name = info.name, .data = ptr});
    }
    return true;
  });
}

}  // namespace

SharedXnnpackState::WeightSlab SharedXnnpackState::AllocateStreamingScratchSlab(
    size_t n) {
  const size_t req = std::max<size_t>(1, n);
  if (req > std::numeric_limits<size_t>::max() - 2 * kAlignment) {
    return WeightSlab{};
  }
  size_t step = (req + kAlignment - 1) & ~(kAlignment - 1);
  if (req >= 512 && (step & 511) == 0) {
    step += kAlignment;
  }
  WeightSlab slab;
  // Large scratch slabs come straight from the OS so that freeing them after
  // the flush returns their pages instead of growing the heap.
  constexpr size_t kMmapThreshold = 64ULL << 10;
  if (step >= kMmapThreshold) {
    const size_t page_align = SystemPageSize();
    if (step > std::numeric_limits<size_t>::max() - (page_align - 1)) {
      return WeightSlab{};
    }
    const size_t cap = (step + page_align - 1) / page_align * page_align;
    if (void* mapped = AllocateAnonymousMemory(cap); mapped != nullptr) {
      slab.ptr = static_cast<std::byte*>(mapped);
      slab.cap = cap;
      slab.used = 0;
      slab.uses_mmap = true;
      return slab;
    }
  }
  AlignedBuffer buf = AllocateAligned(step);
  if (buf) {
    slab.ptr = buf.release();
    slab.cap = step;
    slab.used = 0;
    slab.uses_mmap = false;
  }
  return slab;
}

namespace {

struct StreamingEntry {
  size_t offset = 0;
  std::byte* ptr = nullptr;
  size_t size = 0;
};

}  // namespace

struct StreamingTaskSink {
  SharedXnnpackState* state = nullptr;
  std::vector<SharedXnnpackState::WeightSlab> scratch_slabs;
  std::vector<StreamingEntry> entries;
};

namespace {

thread_local StreamingTaskSink* tls_streaming_sink = nullptr;

class ScopedStreamingTaskSink {
 public:
  explicit ScopedStreamingTaskSink(SharedXnnpackState* state)
      : prev_(tls_streaming_sink) {
    sink_.state = state;
    tls_streaming_sink = &sink_;
  }
  ~ScopedStreamingTaskSink() { tls_streaming_sink = prev_; }
  StreamingTaskSink& sink() { return sink_; }
  ScopedStreamingTaskSink(const ScopedStreamingTaskSink&) = delete;
  ScopedStreamingTaskSink& operator=(const ScopedStreamingTaskSink&) = delete;

 private:
  StreamingTaskSink sink_;
  StreamingTaskSink* prev_ = nullptr;
};

thread_local const SharedXnnpackState* tls_pending_state = nullptr;
thread_local std::byte* tls_pending_ptr = nullptr;
thread_local size_t tls_pending_size = 0;

void ClearThreadPendingBuffer() {
  tls_pending_state = nullptr;
  tls_pending_ptr = nullptr;
  tls_pending_size = 0;
}

// Identifies the CPU architecture packed XNNPACK weights were produced for.
std::string XnnpackArchKey() {
#if defined(__aarch64__) || defined(_M_ARM64)
  constexpr absl::string_view kArch = "arm64";
#elif defined(__x86_64__) || defined(_M_X64)
  constexpr absl::string_view kArch = "x86_64";
#else
  constexpr absl::string_view kArch = "other";
#endif
  return absl::StrCat(kArch, "|ptr=", sizeof(void*));
}

bool HasCheckableXnnpackFingerprint(uint32_t fingerprint_id) {
  if (fingerprint_id == 0) return false;
  const absl::string_view name(
      xnn_fingerprint_id_to_string_u32(fingerprint_id));
  return name != "xnn_fingerprint_id_unknown" &&
         name != "xnn_fingerprint_id_no_fingerprint";
}

uint32_t GetXnnpackFingerprintValue(uint32_t fingerprint_id) {
  if (!HasCheckableXnnpackFingerprint(fingerprint_id)) return 0;
  const struct xnn_fingerprint* fp = xnn_get_fingerprint(fingerprint_id);
  if (fp == nullptr) {
    (void)xnn_check_fingerprint(xnn_fingerprint{fingerprint_id, 0});
    fp = xnn_get_fingerprint(fingerprint_id);
  }
  return fp != nullptr ? fp->value : 0;
}

constexpr uint32_t kMaxDiskCacheStringBytes = 1u << 20;

// Writes `s` as a `uint32_t` length followed by its bytes. Strings longer than
// `ReadDiskCacheString` accepts set `failbit` instead, so the save is aborted
// rather than producing a cache file that can never be loaded.
void WriteDiskCacheString(std::ostream& out, absl::string_view s) {
  if (s.size() > kMaxDiskCacheStringBytes) {
    out.setstate(std::ios::failbit);
    return;
  }
  const uint32_t len = static_cast<uint32_t>(s.size());
  out.write(reinterpret_cast<const char*>(&len), sizeof(len));
  if (len > 0) {
    out.write(s.data(), static_cast<std::streamsize>(len));
  }
}

bool WriteDiskCacheHeader(std::ostream& out, uint32_t magic, uint32_t version,
                          uint64_t model_hash, uint64_t count,
                          absl::string_view arch_key,
                          absl::string_view model_token,
                          std::streamoff* count_pos = nullptr) {
  out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
  out.write(reinterpret_cast<const char*>(&version), sizeof(version));
  out.write(reinterpret_cast<const char*>(&model_hash), sizeof(model_hash));
  const std::streamoff pos = out.tellp();
  if (count_pos != nullptr) *count_pos = pos;
  out.write(reinterpret_cast<const char*>(&count), sizeof(count));
  WriteDiskCacheString(out, arch_key);
  WriteDiskCacheString(out, model_token);
  return out.good() && pos >= 0;
}

#if !defined(__linux__) && !defined(__APPLE__)
std::string MakeDiskCacheTempPath(absl::string_view base_path,
                                  absl::string_view tag = ".tmp.") {
  return absl::StrCat(base_path, tag, RandomTempSuffix());
}
#endif

#if defined(__linux__) || defined(__APPLE__)
// Returns true if non-empty `name` (without embedded NUL bytes) in validated
// directory `dir_fd` does not exist or is a regular file owned by the current
// effective user and not writable by group or other users (without following
// symlinks).
bool IsSafeExistingCacheTargetPosix(int dir_fd, const std::string& name) {
  if (name.empty() || absl::StrContains(name, '\0')) return false;
  struct stat st{};
  if (::fstatat(dir_fd, name.c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0) {
    return errno == ENOENT;
  }
  return S_ISREG(st.st_mode) && st.st_uid == ::geteuid() &&
         (st.st_mode & (S_IWGRP | S_IWOTH)) == 0;
}
#endif

#if defined(_WIN32)
// Replaces `dst_path` with `src_path` on Windows. When `allow_rename_aside` is
// true and the initial `MoveFileExA` fails (for example because a reader holds
// a mapped view opened with `FILE_SHARE_DELETE`), renames `dst_path` aside to a
// unique `.stale.` path, retries the install, and rolls back if the retry
// fails. On success with a rename-aside, writes the stale path to
// `*stale_path_out`.
bool ReplaceDiskCacheFileWin32(const std::string& src_path,
                               const std::string& dst_path,
                               bool allow_rename_aside,
                               std::string* stale_path_out) {
  stale_path_out->clear();
  if (MoveFileExA(src_path.c_str(), dst_path.c_str(),
                  MOVEFILE_REPLACE_EXISTING) != 0) {
    return true;
  }
  if (!allow_rename_aside) return false;
  std::string stale_path = MakeDiskCacheTempPath(dst_path, ".stale.");
  if (MoveFileExA(dst_path.c_str(), stale_path.c_str(), /*dwFlags=*/0) == 0) {
    return false;
  }
  if (MoveFileExA(src_path.c_str(), dst_path.c_str(),
                  MOVEFILE_REPLACE_EXISTING) != 0) {
    *stale_path_out = std::move(stale_path);
    return true;
  }
  (void)MoveFileExA(stale_path.c_str(), dst_path.c_str(), /*dwFlags=*/0);
  return false;
}
#endif

#if defined(__linux__) || defined(__APPLE__) || defined(_WIN32)
// Reads a string written by `WriteDiskCacheString` from `[base, base + size)`
// at `*pos`, advancing `*pos`.
bool ReadDiskCacheString(const std::byte* base, size_t size, size_t* pos,
                         std::string* out) {
  uint32_t len = 0;
  if (size - *pos < sizeof(len)) return false;
  std::memcpy(&len, base + *pos, sizeof(len));
  *pos += sizeof(len);
  if (len > kMaxDiskCacheStringBytes || len > size - *pos) return false;
  out->assign(reinterpret_cast<const char*>(base + *pos), len);
  *pos += len;
  return true;
}
#else
// Stream variant of `ReadDiskCacheString`, used when mmap is unavailable.
bool ReadDiskCacheString(std::ifstream& in, std::streamoff file_size,
                         std::string* out) {
  uint32_t len = 0;
  if (!in.read(reinterpret_cast<char*>(&len), sizeof(len))) return false;
  const std::streamoff pos = in.tellg();
  if (pos < 0 || pos > file_size || len > kMaxDiskCacheStringBytes ||
      static_cast<uint64_t>(len) > static_cast<uint64_t>(file_size - pos)) {
    return false;
  }
  out->assign(len, '\0');
  return len == 0 || static_cast<bool>(in.read(
                         out->data(), static_cast<std::streamsize>(len)));
}
#endif  // defined(__linux__) || defined(__APPLE__) || defined(_WIN32)

uint64_t ComputeMinPackedBytesForTensorInfo(
    const graph::TensorInformation& info) {
  uint64_t num_elems = 1;
  for (int32_t d : info.shape) {
    if (d <= 0) return 0;
    const uint64_t ud = static_cast<uint64_t>(d);
    if (num_elems > std::numeric_limits<uint64_t>::max() / ud) return 0;
    num_elems *= ud;
  }
  switch (info.type) {
    case Type::kI2:
    case Type::kU2:
      return (num_elems + 3) / 4;
    case Type::kI4:
    case Type::kU4:
      return (num_elems + 1) / 2;
    case Type::kI8:
    case Type::kU8:
      return num_elems;
    case Type::kFP16:
    case Type::kBF16:
    case Type::kI16:
    case Type::kU16:
      return num_elems <= std::numeric_limits<uint64_t>::max() / 2
                 ? num_elems * 2
                 : 0;
    case Type::kFP32:
    case Type::kI32:
    case Type::kU32:
      return num_elems <= std::numeric_limits<uint64_t>::max() / 4
                 ? num_elems * 4
                 : 0;
    case Type::kFP64:
    case Type::kI64:
    case Type::kU64:
      return num_elems <= std::numeric_limits<uint64_t>::max() / 8
                 ? num_elems * 8
                 : 0;
    default:
      return 0;
  }
}

// Records leaf `TensorGroup`s that have any consumer outside a weights-cache-
// backed weight operand (`FullyConnectedOperation` input 1 with static bias if
// present), mirroring `BuildXnnpackGraph` and `ScanGraphBufferUsages`.
void CollectNonFcLeafUses(
    const graph::Tensor& t, bool is_external_output,
    const absl::flat_hash_set<const graph::TensorGroup*>& external_inputs,
    const absl::flat_hash_set<const Buffer*>& allocated_sentinel_buffers,
    absl::flat_hash_set<const graph::TensorGroup*>* visited,
    absl::flat_hash_set<const graph::TensorGroup*>* non_fc_weight_groups) {
  if (t.group == nullptr) return;
  if (is_external_output && t.group->producer == nullptr &&
      !external_inputs.contains(t.group.get())) {
    non_fc_weight_groups->insert(t.group.get());
  }
  VisitSubgraphPostOrder(t, visited, [&](graph::TensorGroup* group) {
    const std::shared_ptr<graph::Operation>& op = group->producer;
    if (op == nullptr) return true;
    // In XNNPACK, a non-static bias sets `has_non_static_weights = true` and
    // lowers to `dynamic_fully_connected`, bypassing `weights_cache` and
    // reading `filter_value->data` directly. Only treat FC input 1 as
    // weights-cache-backed when any optional bias operand (`op->inputs[2]`) is
    // a static buffer.
    bool is_static_fc =
        op->As<graph::FullyConnectedOperation>().ok() && op->inputs.size() >= 2;
    if (is_static_fc && op->inputs.size() > 2 &&
        op->inputs[2].group != nullptr) {
      const graph::Tensor& bias = op->inputs[2];
      const auto bias_info = graph::GetInfo(bias);
      is_static_fc =
          bias.group->producer == nullptr &&
          !external_inputs.contains(bias.group.get()) && bias_info.ok() &&
          bias_info->buffer != nullptr &&
          !allocated_sentinel_buffers.contains(bias_info->buffer.get());
    }
    for (size_t i = 0; i < op->inputs.size(); ++i) {
      const graph::Tensor& input = op->inputs[i];
      if (input.group != nullptr && input.group->producer == nullptr &&
          !external_inputs.contains(input.group.get())) {
        const bool is_fc_weight_use =
            is_static_fc && i == 1 && input.group->tensor_infos.size() == 1;
        if (!is_fc_weight_use) {
          non_fc_weight_groups->insert(input.group.get());
        }
      }
    }
    return true;
  });
}

// Attaches 1-byte sentinel buffers to bufferless named leaf weights reachable
// from `t` whose names are in `cached_exact_names` and whose only graph uses
// are weights-cache-backed FC weight operands.
bool AttachSubgraphSentinels(
    const graph::Tensor& t,
    const absl::flat_hash_set<const graph::TensorGroup*>& external_inputs,
    const absl::flat_hash_set<const graph::TensorGroup*>& non_fc_weight_groups,
    absl::flat_hash_set<const graph::TensorGroup*>* visited,
    const absl::flat_hash_set<std::string>& cached_exact_names,
    absl::flat_hash_map<std::string, std::shared_ptr<Buffer>>* sentinel_buffers,
    absl::flat_hash_set<const Buffer*>* allocated_sentinel_buffers,
    std::vector<std::pair<std::weak_ptr<graph::TensorGroup>, size_t>>*
        pending_sentinel_slots,
    absl::flat_hash_map<const void*, uint64_t>* sentinel_min_packed_bytes) {
  return VisitSubgraphPostOrder(
      t, visited, [&](const std::shared_ptr<graph::TensorGroup>& group) {
        if (group->producer != nullptr ||
            external_inputs.contains(group.get())) {
          return true;
        }
        for (size_t idx = 0; idx < group->tensor_infos.size(); ++idx) {
          graph::TensorInformation& info = group->tensor_infos[idx];
          const bool is_sentinel =
              info.buffer != nullptr &&
              allocated_sentinel_buffers->contains(info.buffer.get());
          if (info.buffer != nullptr && !is_sentinel) continue;
          if (!is_sentinel && info.name.empty()) continue;
          if (non_fc_weight_groups.contains(group.get()) ||
              !cached_exact_names.contains(info.name)) {
            return false;
          }
          const uint64_t min_packed_bytes =
              ComputeMinPackedBytesForTensorInfo(info);
          if (min_packed_bytes == 0) return false;
          std::shared_ptr<Buffer> buf = info.buffer;
          if (!is_sentinel) {
            std::shared_ptr<Buffer>& cached_buf =
                (*sentinel_buffers)[info.name];
            if (cached_buf == nullptr) {
              cached_buf = OwningCpuBuffer::Allocate<Type::kI8>(1);
            }
            if (cached_buf == nullptr) return false;
            allocated_sentinel_buffers->insert(cached_buf.get());
            info.buffer = cached_buf;
            pending_sentinel_slots->emplace_back(group, idx);
            buf = cached_buf;
          }
          LockedBufferSpan<const std::byte> locked = buf->Lock();
          auto [it, inserted] = sentinel_min_packed_bytes->try_emplace(
              locked.data(), min_packed_bytes);
          if (!inserted) {
            it->second = std::max(it->second, min_packed_bytes);
          }
        }
        return true;
      });
}

#if defined(__ANDROID__)
// The online CPU cores, and the subset of them that are performance cores.
struct PerformanceCpuCores {
  std::vector<int> ids;
  int total_cores = 0;
};

PerformanceCpuCores DetectPerformanceCpuCoreIds() {
  PerformanceCpuCores cores;
  struct CoreFreq {
    int id;
    uint64_t freq_khz;
  };
  std::vector<CoreFreq> freqs;
  uint64_t max_freq = 0;
  for (int cpu = 0; cpu < 128; ++cpu) {
    char path[128];
    std::snprintf(path, sizeof(path),
                  "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq",
                  cpu);
    FILE* fp = std::fopen(path, "r");
    if (fp == nullptr) {
      if (cpu == 0) break;
      continue;
    }
    uint64_t f = 0;
    const int read = std::fscanf(fp, "%" SCNu64, &f);
    std::fclose(fp);
    if (read == 1 && f > 0) {
      freqs.push_back({cpu, f});
      max_freq = std::max(max_freq, f);
    }
  }
  if (!freqs.empty()) {
    cores.total_cores = static_cast<int>(freqs.size());
    // Exclude low-frequency in-order efficiency cores (`< 2.5 GHz` and
    // `< 0.72 * max_freq`) while keeping both Prime and Big/Performance
    // clusters (e.g. Oryon Prime + Performance on Snapdragon 8 Elite).
    for (const CoreFreq& cf : freqs) {
      if (!(cf.freq_khz < 2500000ULL && cf.freq_khz * 100 < max_freq * 72)) {
        cores.ids.push_back(cf.id);
      }
    }
    if (cores.ids.empty()) {
      for (const CoreFreq& cf : freqs) cores.ids.push_back(cf.id);
    }
  }
  return cores;
}
#endif  // defined(__ANDROID__)

uint64_t CurrentThreadTag() {
  static std::atomic<uint64_t> next_tid{1};
  thread_local uint64_t tid = 0;
  if (tid == 0) {
    tid = next_tid.fetch_add(1, std::memory_order_relaxed);
  }
  return tid;
}

}  // namespace

uint64_t ComputeModelCompatibilityHash(
    const DecoderLayout& layout,
    absl::Span<const TensorHandle> output_handles) {
  uint64_t h = kFnvOffsetBasis;
  weight_cache_internal::HashDecoderLayoutAndWeights(layout, output_handles,
                                                     &h);
  return h == 0 ? 1ULL : h;
}

void SharedXnnpackState::AlignedDeleter::operator()(std::byte* ptr) const {
  if (ptr == nullptr) return;
#if defined(_WIN32)
  _aligned_free(ptr);
#else
  std::free(ptr);
#endif
}

SharedXnnpackState::WeightSlab::WeightSlab(WeightSlab&& other) noexcept
    : ptr(std::exchange(other.ptr, nullptr)),
      cap(std::exchange(other.cap, 0)),
      used(std::exchange(other.used, 0)),
      uses_mmap(std::exchange(other.uses_mmap, false)) {}

SharedXnnpackState::WeightSlab& SharedXnnpackState::WeightSlab::operator=(
    WeightSlab&& other) noexcept {
  if (this != &other) {
    Reset();
    ptr = std::exchange(other.ptr, nullptr);
    cap = std::exchange(other.cap, 0);
    used = std::exchange(other.used, 0);
    uses_mmap = std::exchange(other.uses_mmap, false);
  }
  return *this;
}

SharedXnnpackState::WeightSlab::~WeightSlab() { Reset(); }

void SharedXnnpackState::WeightSlab::Reset() {
  if (ptr == nullptr) return;
  if (uses_mmap) {
    FreeAnonymousMemory(ptr, cap);
    ptr = nullptr;
    cap = 0;
    used = 0;
    uses_mmap = false;
    return;
  }
#if defined(_WIN32)
  _aligned_free(ptr);
#else
  std::free(ptr);
#endif
  ptr = nullptr;
  cap = 0;
  used = 0;
  uses_mmap = false;
}

SharedXnnpackState::SharedXnnpackState(std::string weight_cache_path,
                                       int kv_stride_alignment,
                                       std::string weight_cache_model_token)
    : kv_stride_alignment_(std::max(1, kv_stride_alignment)),
      weight_cache_path_(std::move(weight_cache_path)),
      weight_cache_model_token_(std::move(weight_cache_model_token)) {}

SharedXnnpackState::~SharedXnnpackState() {
  if (tls_pending_state == this) {
    ClearThreadPendingBuffer();
  }
  if (initialized_) {
    UnregisterXnnWeightsCacheFingerprintSink(&provider_);
    UnregisterXnnWeightsCacheAliasAcquireSink(&provider_);
    UnregisterXnnWeightsCacheAliasReleaseSink(&provider_);
  }
  if (workspace_ != nullptr) {
    xnn_release_workspace(workspace_);
  }
  // Closes and unlinks the temp file of a stream left open.
  AbortColdDiskCacheStream();
  absl::MutexLock lock(mu_);
  JoinDiskSyncThreadLocked();
  for (const auto& [threads, pool] : threadpools_) {
    if (pool != nullptr) {
      pthreadpool_destroy(pool);
    }
  }
  UnmapDiskCacheLocked();
}

#if defined(__linux__) || defined(__APPLE__)
bool WriteAllFd(int fd, const void* data, size_t size) {
  const auto* ptr = static_cast<const char*>(data);
  size_t remaining = size;
  while (remaining > 0) {
    const ssize_t n = ::write(fd, ptr, remaining);
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (n == 0) return false;
    ptr += static_cast<size_t>(n);
    remaining -= static_cast<size_t>(n);
  }
  return true;
}

bool PwriteAllFd(int fd, const void* data, size_t size, off_t offset) {
  const auto* ptr = static_cast<const char*>(data);
  size_t remaining = size;
  while (remaining > 0) {
    const ssize_t n = ::pwrite(fd, ptr, remaining, offset);
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (n == 0) return false;
    ptr += static_cast<size_t>(n);
    offset += static_cast<off_t>(n);
    remaining -= static_cast<size_t>(n);
  }
  return true;
}

bool FsyncFd(int fd) {
  while (::fsync(fd) != 0) {
    if (errno == EINTR) continue;
    return false;
  }
  return true;
}

class BufferedPosixWriter {
 public:
  static constexpr size_t kBufferBytes = 1ULL << 20;

  BufferedPosixWriter() = default;
  BufferedPosixWriter(const BufferedPosixWriter&) = delete;
  BufferedPosixWriter& operator=(const BufferedPosixWriter&) = delete;
  ~BufferedPosixWriter() { Close(); }

  bool OpenAt(int dir_fd, const std::string& name) {
    Close();
    fd_ = ::openat(dir_fd, name.c_str(),
                   O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd_ < 0) return false;
    buf_.resize(kBufferBytes);
    buf_used_ = 0;
    total_written_ = 0;
    return true;
  }

  bool Write(const void* data, size_t size) {
    if (fd_ < 0) return false;
    if (size == 0) return true;
    if (size >= buf_.size()) {
      if (!Flush()) return false;
      if (!WriteAllFd(fd_, data, size)) return false;
      total_written_ += size;
      return true;
    }
    if (buf_used_ + size > buf_.size() && !Flush()) {
      return false;
    }
    std::memcpy(buf_.data() + buf_used_, data, size);
    buf_used_ += size;
    total_written_ += size;
    return true;
  }

  bool WriteString(absl::string_view s) {
    if (s.size() > kMaxDiskCacheStringBytes) return false;
    const uint32_t len = static_cast<uint32_t>(s.size());
    if (!Write(&len, sizeof(len))) return false;
    return s.empty() || Write(s.data(), s.size());
  }

  bool Flush() {
    if (fd_ < 0) return false;
    if (buf_used_ == 0) return true;
    const bool ok = WriteAllFd(fd_, buf_.data(), buf_used_);
    buf_used_ = 0;
    return ok;
  }

  bool PatchAndSync(uint64_t count_offset, uint64_t entry_count) {
    const int fd = PatchAndRelease(count_offset, entry_count);
    if (fd < 0) return false;
    if (!FsyncFd(fd)) {
      ::close(fd);
      return false;
    }
    return ::close(fd) == 0;
  }

  // Like `PatchAndSync`, but neither syncs nor closes: returns the released
  // descriptor (caller owns it), or -1 on failure.
  int PatchAndRelease(uint64_t count_offset, uint64_t entry_count) {
    if (fd_ < 0) return -1;
    if (!Flush()) return -1;
    if (!PwriteAllFd(fd_, &entry_count, sizeof(entry_count),
                     static_cast<off_t>(count_offset))) {
      return -1;
    }
    const int fd = fd_;
    fd_ = -1;
    return fd;
  }

  void Close() {
    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }
    buf_used_ = 0;
  }

  uint64_t total_written() const { return total_written_; }

 private:
  int fd_ = -1;
  std::vector<char> buf_;
  size_t buf_used_ = 0;
  uint64_t total_written_ = 0;
};
#elif defined(_WIN32)
bool WriteAllHandle(HANDLE handle, const void* data, size_t size) {
  const auto* ptr = static_cast<const char*>(data);
  size_t remaining = size;
  constexpr size_t kMaxChunk = 1ULL << 30;  // 1 GiB (< DWORD max).
  while (remaining > 0) {
    const DWORD to_write = static_cast<DWORD>(std::min(remaining, kMaxChunk));
    DWORD written = 0;
    if (!WriteFile(handle, ptr, to_write, &written, nullptr) || written == 0) {
      return false;
    }
    ptr += written;
    remaining -= written;
  }
  return true;
}

class BufferedWin32Writer {
 public:
  static constexpr size_t kBufferBytes = 1ULL << 20;

  BufferedWin32Writer() = default;
  BufferedWin32Writer(const BufferedWin32Writer&) = delete;
  BufferedWin32Writer& operator=(const BufferedWin32Writer&) = delete;
  ~BufferedWin32Writer() { Close(); }

  bool Open(const std::string& path) {
    Close();
    // Like `O_CREAT | O_EXCL | O_NOFOLLOW` on POSIX: fail on any existing
    // entry (including a planted symlink or junction) instead of following or
    // truncating it. Shared for reading: `FinishColdDiskCacheStream()` maps
    // the file while this handle is still open, then hands the handle to
    // `disk_sync_thread_`, which flushes and closes it before renaming the
    // file. Shared for deletion so the file can be deleted or renamed even
    // while a handle is open. Writers stay exclusive.
    handle_ = CreateFileA(path.c_str(), GENERIC_WRITE,
                          FILE_SHARE_READ | FILE_SHARE_DELETE,
                          /*lpSecurityAttributes=*/nullptr, CREATE_NEW,
                          FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT,
                          /*hTemplateFile=*/nullptr);
    if (handle_ == INVALID_HANDLE_VALUE) return false;
    buf_.resize(kBufferBytes);
    buf_used_ = 0;
    total_written_ = 0;
    return true;
  }

  bool Write(const void* data, size_t size) {
    if (handle_ == INVALID_HANDLE_VALUE) return false;
    if (size == 0) return true;
    if (size >= buf_.size()) {
      if (!Flush()) return false;
      if (!WriteAllHandle(handle_, data, size)) return false;
      total_written_ += size;
      return true;
    }
    if (buf_used_ + size > buf_.size() && !Flush()) {
      return false;
    }
    std::memcpy(buf_.data() + buf_used_, data, size);
    buf_used_ += size;
    total_written_ += size;
    return true;
  }

  bool WriteString(absl::string_view s) {
    if (s.size() > kMaxDiskCacheStringBytes) return false;
    const uint32_t len = static_cast<uint32_t>(s.size());
    if (!Write(&len, sizeof(len))) return false;
    return s.empty() || Write(s.data(), s.size());
  }

  bool Flush() {
    if (handle_ == INVALID_HANDLE_VALUE) return false;
    if (buf_used_ == 0) return true;
    const bool ok = WriteAllHandle(handle_, buf_.data(), buf_used_);
    buf_used_ = 0;
    return ok;
  }

  bool PatchAndSync(uint64_t count_offset, uint64_t entry_count) {
    HANDLE handle = PatchAndRelease(count_offset, entry_count);
    if (handle == INVALID_HANDLE_VALUE) return false;
    if (!FlushFileBuffers(handle)) {
      CloseHandle(handle);
      return false;
    }
    return CloseHandle(handle) != 0;
  }

  // Like `PatchAndSync`, but neither flushes nor closes: returns the released
  // handle (caller owns it), or `INVALID_HANDLE_VALUE` on failure.
  HANDLE PatchAndRelease(uint64_t count_offset, uint64_t entry_count) {
    if (handle_ == INVALID_HANDLE_VALUE) return INVALID_HANDLE_VALUE;
    if (!Flush()) return INVALID_HANDLE_VALUE;
    LARGE_INTEGER offset{};
    offset.QuadPart = static_cast<LONGLONG>(count_offset);
    if (!SetFilePointerEx(handle_, offset, nullptr, FILE_BEGIN) ||
        !WriteAllHandle(handle_, &entry_count, sizeof(entry_count))) {
      return INVALID_HANDLE_VALUE;
    }
    HANDLE handle = handle_;
    handle_ = INVALID_HANDLE_VALUE;
    return handle;
  }

  void Close() {
    if (handle_ != INVALID_HANDLE_VALUE) {
      CloseHandle(handle_);
      handle_ = INVALID_HANDLE_VALUE;
    }
    buf_used_ = 0;
  }

  uint64_t total_written() const { return total_written_; }

 private:
  HANDLE handle_ = INVALID_HANDLE_VALUE;
  std::vector<char> buf_;
  size_t buf_used_ = 0;
  uint64_t total_written_ = 0;
};
#endif

struct SharedXnnpackState::ColdDiskStreamState {
  absl::Mutex write_mu;
#if defined(__linux__) || defined(__APPLE__)
  int dir_fd = -1;
  std::string final_name;
  std::string tmp_name;
  BufferedPosixWriter writer;
  ~ColdDiskStreamState() {
    writer.Close();
    if (dir_fd >= 0) ::close(dir_fd);
  }
#elif defined(_WIN32)
  std::string tmp_path;
  BufferedWin32Writer writer;
#else
  std::string tmp_path;
#endif
  uint64_t count_pos = 0;
  uint64_t entry_count ABSL_GUARDED_BY(write_mu) = 0;
  bool write_ok ABSL_GUARDED_BY(write_mu) = true;
  // Entries claimed by `FlushColdStreamEntry()`. Only accessed with
  // `SharedXnnpackState::mu_` held.
  uint64_t claimed_count = 0;
  // Claimed entries whose write finished (or was skipped or failed); signals
  // `flushed_cv`.
  uint64_t finished_count ABSL_GUARDED_BY(write_mu) = 0;
  absl::CondVar flushed_cv;
};

void SharedXnnpackState::SetFinalized(bool finalized) {
  absl::MutexLock lock(mu_);
  finalized_ = finalized;
}

bool SharedXnnpackState::is_finalized() const {
  absl::MutexLock lock(mu_);
  return finalized_;
}

void SharedXnnpackState::SetRecordingPassOrder(bool recording) {
  absl::MutexLock lock(mu_);
  recording_pass_order_ = recording;
}

bool SharedXnnpackState::CanStreamColdDiskCache() const {
#if defined(__linux__) || defined(__APPLE__) || defined(_WIN32)
  if (weight_cache_path_.empty()) return false;
  absl::MutexLock lock(mu_);
  return disk_cache_checked_ && disk_loaded_count_ == 0 && model_hash_ != 0 &&
         entry_ptrs_.empty() && slabs_.empty();
#else
  return false;
#endif
}

bool SharedXnnpackState::HasPreloadedDiskCache() const {
  absl::MutexLock lock(mu_);
  return disk_loaded_count_ > 0;
}

bool SharedXnnpackState::AreWeightStubsDisabled() const {
  absl::MutexLock lock(mu_);
  return stubs_disabled_;
}

bool SharedXnnpackState::NeedsModelHash() const {
  if (weight_cache_path_.empty()) return false;
  absl::MutexLock lock(mu_);
  return !disk_cache_checked_ || (disk_loaded_count_ == 0 && model_hash_ == 0);
}

SharedXnnpackState::WeightIdentity SharedXnnpackState::MakeWeightIdentity(
    const graph::TensorInformation& info) {
  WeightIdentity id;
  if (info.buffer == nullptr) return id;
  id.type = info.type;
  id.rows = !info.shape.empty() && info.shape[0] > 0
                ? static_cast<size_t>(info.shape[0])
                : 0;
  id.cols = info.shape.size() >= 2 && info.shape[1] > 0
                ? static_cast<size_t>(info.shape[1])
                : 0;
  if (info.buffer->HasDeterministicRawHash()) {
    id.has_deterministic_content = true;
    id.content_hash =
        ComputeConstantTensorHash(info, /*raw_data=*/nullptr, /*raw_size=*/0);
    id.name = info.name;
  } else {
    id.has_deterministic_content = false;
    id.buffer_id = info.buffer->id();
    id.quantization_id =
        info.quantization != nullptr ? info.quantization->id() : 0;
  }
  return id;
}

// While a cold stream is open, written-out entries miss in `LookUp()` until
// `FinishColdDiskCacheStream()` reloads the cache, so the presence queries,
// cached-name queries, sentinels and `SaveWeightCacheIfNeeded()` all treat the
// cache as empty instead of disagreeing with lookups.

bool SharedXnnpackState::ContainsKernel(const void* kernel) const {
  if (kernel == nullptr) return false;
  absl::MutexLock lock(mu_);
  return cold_stream_ == nullptr &&
         known_kernels_.contains(ResolveAliasLocked(kernel));
}

bool SharedXnnpackState::ContainsSourceWeight(
    const WeightIdentity& weight) const {
  if (weight.empty()) return false;
  absl::MutexLock lock(mu_);
  return cold_stream_ == nullptr && known_source_weights_.contains(weight);
}

bool SharedXnnpackState::ContainsPrepackedFc(const PrepackedFcKey& key) const {
  if (key.weight.empty()) return false;
  absl::MutexLock lock(mu_);
  return cold_stream_ == nullptr && prepacked_weight_meta_.contains(key);
}

size_t SharedXnnpackState::look_up_hits() const {
  absl::MutexLock lock(mu_);
  return look_up_hits_;
}

size_t SharedXnnpackState::inserts() const {
  absl::MutexLock lock(mu_);
  return inserts_;
}

XnnpackWeightCacheStats SharedXnnpackState::SnapshotWeightCacheStats() const {
  XnnpackWeightCacheStats out;
  absl::MutexLock lock(mu_);
  out.look_up_hits = look_up_hits_;
  out.inserts = inserts_;
  out.disk_loaded_count = disk_loaded_count_;
  out.disk_loaded_bytes = disk_loaded_bytes_;
  out.disk_load_us = disk_load_us_;
  out.preloaded = disk_preloaded_;
  out.disk_saved_entries = disk_saved_entries_;
  out.disk_save_us = disk_save_us_;
  out.disk_save_join_us = disk_save_join_us_;
  out.disk_sync_succeeded =
      disk_sync_succeeded_.load(std::memory_order_acquire);
  if (out.disk_sync_succeeded >= 0) {
    out.disk_sync_flush_us =
        disk_sync_flush_us_.load(std::memory_order_relaxed);
  }
  return out;
}

std::string FormatXnnpackPerformanceReportJson(
    const XnnpackCompileStats& compile, const XnnpackWeightCacheStats& cache) {
  const auto bool_str = [](bool v) -> const char* {
    return v ? "true" : "false";
  };
  const std::string sync_flush =
      cache.disk_sync_flush_us >= 0 ? absl::StrCat(cache.disk_sync_flush_us)
                                    : "null";
  const char* sync_ok = cache.disk_sync_succeeded < 0
                            ? "null"
                            : (cache.disk_sync_succeeded > 0 ? "true"
                                                             : "false");
  return absl::StrCat(
      R"({"schema_version":1,"backend":"xnnpack","compile":{"batch":)",
      bool_str(compile.batch), R"(,"used_stubs":)",
      bool_str(compile.used_stubs), R"(,"retried_without_stubs":)",
      bool_str(compile.retried_without_stubs), R"(,"pass_threads":)",
      compile.pass_threads, R"(,"num_values":)", compile.num_values,
      R"(,"build_us":)", compile.build_us, R"(,"prepack_us":)",
      compile.prepack_us, R"(,"create_us":)", compile.create_us,
      R"(,"prepare_us":)", compile.prepare_us, R"(,"finish_us":)",
      compile.finish_us, R"(,"total_us":)", compile.total_us,
      R"(,"prepack":{"tasks":)", compile.prepack.tasks, R"(,"workers":)",
      compile.prepack.workers, R"(,"streamed_to_disk":)",
      bool_str(compile.prepack.streamed_to_disk), R"(,"wall_us":)",
      compile.prepack.wall_us, R"(,"sum_us":)", compile.prepack.sum_us,
      R"(,"max_task_us":)", compile.prepack.max_task_us,
      R"(,"finish_stream_us":)", compile.prepack.finish_stream_us,
      R"(}},"weight_cache":{"look_up_hits":)", cache.look_up_hits,
      R"(,"inserts":)", cache.inserts, R"(,"disk_loaded_count":)",
      cache.disk_loaded_count, R"(,"disk_loaded_bytes":)",
      cache.disk_loaded_bytes, R"(,"disk_load_us":)", cache.disk_load_us,
      R"(,"preloaded":)", bool_str(cache.preloaded),
      R"(,"disk_saved_entries":)", cache.disk_saved_entries,
      R"(,"disk_save_us":)", cache.disk_save_us, R"(,"disk_save_join_us":)",
      cache.disk_save_join_us, R"(,"disk_sync_flush_us":)", sync_flush,
      R"(,"disk_sync_succeeded":)", sync_ok, "}}");
}

#if defined(__ANDROID__)
void SharedXnnpackState::EnsurePerfMaskInitialized() const {
  absl::call_once(perf_mask_once_, [this] {
    const PerformanceCpuCores perf_cores = DetectPerformanceCpuCoreIds();
    const std::vector<int>& perf_ids = perf_cores.ids;
    if (!perf_ids.empty() &&
        static_cast<int>(perf_ids.size()) < perf_cores.total_cores) {
      CPU_ZERO(&perf_mask_);
      for (int id : perf_ids) {
        if (id >= 0 && id < CPU_SETSIZE) CPU_SET(id, &perf_mask_);
      }
      perf_core_count_ = static_cast<int>(perf_ids.size());
      has_perf_mask_ = true;
    }
  });
}
#elif defined(_WIN32)
namespace {

// Process-wide Win32 performance controls for XNNPACK: EcoQoS (power
// throttling) opt-out, hybrid performance-core CPU sets, and memory prefetch.
// The entry points are resolved with `GetProcAddress` so the binary still
// loads on Windows versions (and builds with SDKs) that lack them; the structs
// below mirror the SDK definitions for the same reason.
class WindowsXnnpackPerfRuntime {
 public:
  struct PowerThrottlingState {
    ULONG version;
    ULONG control_mask;
    ULONG state_mask;
  };
  struct MemoryRangeEntry {
    PVOID virtual_address;
    SIZE_T number_of_bytes;
  };
  static constexpr ULONG kPowerThrottlingVersion = 1;
  static constexpr ULONG kPowerThrottlingExecutionSpeed = 0x1;

  using SetProcessInfoFn = BOOL(WINAPI*)(HANDLE, PROCESS_INFORMATION_CLASS,
                                         LPVOID, DWORD);
  using SetThreadInfoFn = BOOL(WINAPI*)(HANDLE, THREAD_INFORMATION_CLASS,
                                        LPVOID, DWORD);
  using GetSystemCpuSetsFn = BOOL(WINAPI*)(PSYSTEM_CPU_SET_INFORMATION, ULONG,
                                           PULONG, HANDLE, ULONG);
  using GetThreadCpuSetsFn = BOOL(WINAPI*)(HANDLE, PULONG, ULONG, PULONG);
  using SetThreadCpuSetsFn = BOOL(WINAPI*)(HANDLE, const ULONG*, ULONG);
  using PrefetchVirtualMemoryFn = BOOL(WINAPI*)(HANDLE, ULONG_PTR,
                                                MemoryRangeEntry*, ULONG);

  static const WindowsXnnpackPerfRuntime& Get() {
    static const absl::NoDestructor<WindowsXnnpackPerfRuntime> instance;
    return *instance;
  }

  void DisableThreadEcoQos() const {
    if (set_thread_info_ == nullptr) return;
    PowerThrottlingState state{kPowerThrottlingVersion,
                               kPowerThrottlingExecutionSpeed, 0};
    (void)set_thread_info_(GetCurrentThread(), ThreadPowerThrottling, &state,
                           sizeof(state));
  }

  bool HasHybridPCores() const {
    return !p_core_ids_.empty() && physical_p_cores_ > 0 &&
           set_thread_cpu_sets_ != nullptr;
  }

  const std::vector<ULONG>& p_core_ids() const { return p_core_ids_; }
  size_t physical_p_cores() const { return physical_p_cores_; }
  GetThreadCpuSetsFn get_thread_cpu_sets() const {
    return get_thread_cpu_sets_;
  }
  SetThreadCpuSetsFn set_thread_cpu_sets() const {
    return set_thread_cpu_sets_;
  }

  void PrefetchRange(void* ptr, size_t size) const {
    if (prefetch_virtual_memory_ == nullptr || ptr == nullptr || size == 0) {
      return;
    }
    MemoryRangeEntry entry{ptr, size};
    (void)prefetch_virtual_memory_(GetCurrentProcess(), 1, &entry, 0);
  }

 private:
  friend class absl::NoDestructor<WindowsXnnpackPerfRuntime>;

  WindowsXnnpackPerfRuntime() {
    HMODULE kernel32 = GetModuleHandleA("kernel32.dll");
    if (kernel32 == nullptr) return;
    set_process_info_ = reinterpret_cast<SetProcessInfoFn>(
        GetProcAddress(kernel32, "SetProcessInformation"));
    set_thread_info_ = reinterpret_cast<SetThreadInfoFn>(
        GetProcAddress(kernel32, "SetThreadInformation"));
    get_sys_cpu_sets_ = reinterpret_cast<GetSystemCpuSetsFn>(
        GetProcAddress(kernel32, "GetSystemCpuSetInformation"));
    get_thread_cpu_sets_ = reinterpret_cast<GetThreadCpuSetsFn>(
        GetProcAddress(kernel32, "GetThreadSelectedCpuSets"));
    set_thread_cpu_sets_ = reinterpret_cast<SetThreadCpuSetsFn>(
        GetProcAddress(kernel32, "SetThreadSelectedCpuSets"));
    prefetch_virtual_memory_ = reinterpret_cast<PrefetchVirtualMemoryFn>(
        GetProcAddress(kernel32, "PrefetchVirtualMemory"));

    if (set_process_info_ != nullptr) {
      PowerThrottlingState state{kPowerThrottlingVersion,
                                 kPowerThrottlingExecutionSpeed, 0};
      (void)set_process_info_(GetCurrentProcess(), ProcessPowerThrottling,
                              &state, sizeof(state));
    }
    if (get_sys_cpu_sets_ == nullptr) return;
    ULONG needed_bytes = 0;
    (void)get_sys_cpu_sets_(nullptr, 0, &needed_bytes, GetCurrentProcess(), 0);
    if (needed_bytes == 0) return;
    // 8-byte elements keep the 64-bit fields of `SYSTEM_CPU_SET_INFORMATION`
    // aligned.
    std::vector<uint64_t> buffer((needed_bytes + sizeof(uint64_t) - 1) /
                                 sizeof(uint64_t));
    if (!get_sys_cpu_sets_(
            reinterpret_cast<PSYSTEM_CPU_SET_INFORMATION>(buffer.data()),
            needed_bytes, &needed_bytes, GetCurrentProcess(), 0)) {
      return;
    }
    const auto* const bytes = reinterpret_cast<const std::byte*>(buffer.data());
    // Single pass: `p_core_ids_` keeps the CPU sets of the highest efficiency
    // class seen so far, while `p_physical_cores` deduplicates SMT siblings by
    // `(Group, CoreIndex)` so pinning is gated on physical P-core count.
    BYTE min_eff = 255;
    BYTE max_eff = 0;
    absl::flat_hash_set<uint32_t> p_physical_cores;
    for (ULONG off = 0; off + sizeof(DWORD) * 2 <= needed_bytes;) {
      const auto* info =
          reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(bytes + off);
      if (info->Size == 0 || off + info->Size > needed_bytes) break;
      if (info->Type == CpuSetInformation) {
        const BYTE eff = info->CpuSet.EfficiencyClass;
        min_eff = std::min(min_eff, eff);
        if (p_core_ids_.empty() || eff > max_eff) {
          p_core_ids_.clear();
          p_physical_cores.clear();
          max_eff = eff;
        }
        if (eff == max_eff) {
          p_core_ids_.push_back(info->CpuSet.Id);
          const uint32_t core_key =
              (static_cast<uint32_t>(info->CpuSet.Group) << 8) |
              static_cast<uint32_t>(info->CpuSet.CoreIndex);
          p_physical_cores.insert(core_key);
        }
      }
      off += info->Size;
    }
    // Homogeneous CPUs have no performance cluster to pin to.
    if (min_eff >= max_eff) {
      p_core_ids_.clear();
      physical_p_cores_ = 0;
    } else {
      physical_p_cores_ = p_physical_cores.size();
    }
  }

  SetProcessInfoFn set_process_info_ = nullptr;
  SetThreadInfoFn set_thread_info_ = nullptr;
  GetSystemCpuSetsFn get_sys_cpu_sets_ = nullptr;
  GetThreadCpuSetsFn get_thread_cpu_sets_ = nullptr;
  SetThreadCpuSetsFn set_thread_cpu_sets_ = nullptr;
  PrefetchVirtualMemoryFn prefetch_virtual_memory_ = nullptr;
  std::vector<ULONG> p_core_ids_;
  size_t physical_p_cores_ = 0;
};

// Runs `num_threads` tasks on `pool` (each yielding briefly until all distinct
// threads have arrived or a short deadline expires) to disable EcoQoS on the
// worker threads and, when `num_threads` fits in the physical performance
// cluster, pin them to the performance-core CPU sets.
void ConfigureWindowsPoolWorkers(pthreadpool_t pool, int num_threads) {
  if (pool == nullptr || num_threads <= 1) return;
  struct WorkerInitCtx {
    const WindowsXnnpackPerfRuntime* rt;
    int num_threads;
    bool pin_p_cores;
    absl::Time deadline;
    std::unique_ptr<std::atomic<uint8_t>[]> seen;
    std::atomic<int> arrived{0};
  };
  const WindowsXnnpackPerfRuntime& rt = WindowsXnnpackPerfRuntime::Get();
  const bool pin_p_cores =
      rt.HasHybridPCores() &&
      static_cast<size_t>(num_threads) <= rt.physical_p_cores();
  auto seen = std::make_unique<std::atomic<uint8_t>[]>(
      static_cast<size_t>(num_threads));
  for (int i = 0; i < num_threads; ++i) {
    seen[i].store(0, std::memory_order_relaxed);
  }
  WorkerInitCtx ctx{&rt, num_threads, pin_p_cores,
                    absl::Now() + absl::Milliseconds(10), std::move(seen)};
  pthreadpool_parallelize_1d_with_thread(
      pool,
      [](void* raw, size_t thread_id, size_t /*item*/) {
        auto* c = static_cast<WorkerInitCtx*>(raw);
        if (thread_id >= static_cast<size_t>(c->num_threads) ||
            c->seen[thread_id].exchange(1, std::memory_order_acq_rel) != 0) {
          return;
        }
        c->rt->DisableThreadEcoQos();
        if (c->pin_p_cores) {
          const std::vector<ULONG>& ids = c->rt->p_core_ids();
          (void)c->rt->set_thread_cpu_sets()(GetCurrentThread(), ids.data(),
                                             static_cast<ULONG>(ids.size()));
        }
        c->arrived.fetch_add(1, std::memory_order_acq_rel);
        // Yield briefly so newly spawned sibling workers start and pick up
        // their own item instead of one fast thread stealing every item.
        while (c->arrived.load(std::memory_order_acquire) < c->num_threads &&
               absl::Now() < c->deadline) {
          SwitchToThread();
        }
      },
      &ctx, static_cast<size_t>(num_threads), /*flags=*/0);
}

}  // namespace
#endif

SharedXnnpackState::ScopedPerfCorePin::ScopedPerfCorePin(
    const SharedXnnpackState* state, int num_threads) {
#if defined(__ANDROID__)
  if (state == nullptr || num_threads <= 0) return;
  state->EnsurePerfMaskInitialized();
  if (!state->has_perf_mask_ || num_threads > state->perf_core_count_) return;
  CPU_ZERO(&prev_mask_);
  const bool have_prev =
      sched_getaffinity(0, sizeof(prev_mask_), &prev_mask_) == 0;
  if (have_prev && CPU_EQUAL(&prev_mask_, &state->perf_mask_)) return;
  if (sched_setaffinity(0, sizeof(state->perf_mask_), &state->perf_mask_) ==
          0 &&
      have_prev) {
    restore_ = true;
  }
#elif defined(_WIN32)
  if (state == nullptr || num_threads <= 0) return;
  const WindowsXnnpackPerfRuntime& rt = WindowsXnnpackPerfRuntime::Get();
  rt.DisableThreadEcoQos();
  if (!rt.HasHybridPCores() ||
      static_cast<size_t>(num_threads) > rt.physical_p_cores()) {
    return;
  }
  // Like the Android branch, only restore a previous state that was read:
  // a successful size query means no CPU sets were selected (empty state).
  bool have_prev = false;
  if (rt.get_thread_cpu_sets() != nullptr) {
    ULONG required = 0;
    if (rt.get_thread_cpu_sets()(GetCurrentThread(), nullptr, 0, &required)) {
      have_prev = true;
    } else if (required > 0) {
      std::vector<ULONG> prev(required);
      if (rt.get_thread_cpu_sets()(GetCurrentThread(), prev.data(), required,
                                   &required)) {
        prev_cpu_sets_.assign(prev.begin(), prev.begin() + required);
        have_prev = true;
      }
    }
  }
  const std::vector<ULONG>& ids = rt.p_core_ids();
  if (rt.set_thread_cpu_sets()(GetCurrentThread(), ids.data(),
                               static_cast<ULONG>(ids.size())) &&
      have_prev) {
    restore_ = true;
  }
#else
  (void)state;
  (void)num_threads;
#endif
}

SharedXnnpackState::ScopedPerfCorePin::~ScopedPerfCorePin() {
#if defined(__ANDROID__)
  if (restore_) {
    (void)sched_setaffinity(0, sizeof(prev_mask_), &prev_mask_);
  }
#elif defined(_WIN32)
  if (restore_) {
    const WindowsXnnpackPerfRuntime& rt = WindowsXnnpackPerfRuntime::Get();
    if (rt.set_thread_cpu_sets() != nullptr) {
      std::vector<ULONG> prev(prev_cpu_sets_.begin(), prev_cpu_sets_.end());
      (void)rt.set_thread_cpu_sets()(GetCurrentThread(),
                                     prev.empty() ? nullptr : prev.data(),
                                     static_cast<ULONG>(prev.size()));
    }
  }
#endif
}

pthreadpool_t SharedXnnpackState::EnsureThreadpool(int num_threads) {
  if (num_threads <= 1) return nullptr;
  absl::MutexLock lock(mu_);
  if (auto it = threadpools_.find(num_threads); it != threadpools_.end()) {
    return it->second;
  }
  const ScopedPerfCorePin pin(this, num_threads);
  pthreadpool_t pool = pthreadpool_create(static_cast<size_t>(num_threads));
#if defined(_WIN32)
  ConfigureWindowsPoolWorkers(pool, num_threads);
#endif
  threadpools_.emplace(num_threads, pool);
  return pool;
}

absl::Status SharedXnnpackState::EnsureInitialized() {
  if (initialized_) return absl::OkStatus();
#if defined(_WIN32)
  (void)WindowsXnnpackPerfRuntime::Get();
#endif
  LRT_TENSOR_RETURN_IF_ERROR(
      XnnStatusToAbsl(xnn_initialize(/*allocator=*/nullptr), "xnn_initialize"));
  LRT_TENSOR_RETURN_IF_ERROR(XnnStatusToAbsl(xnn_create_workspace(&workspace_),
                                             "xnn_create_workspace"));

  provider_.context = this;
  provider_.look_up = &SharedXnnpackState::LookUp;
  provider_.reserve_space = &SharedXnnpackState::ReserveSpace;
  provider_.look_up_or_insert = &SharedXnnpackState::LookUpOrInsert;
  provider_.is_finalized = &SharedXnnpackState::IsFinalized;
  provider_.offset_to_addr = &SharedXnnpackState::OffsetToAddr;
  provider_.delete_cache = &SharedXnnpackState::DeleteCache;
  provider_.alias_data = &SharedXnnpackState::AliasData;
  RegisterXnnWeightsCacheFingerprintSink(
      &provider_, &SharedXnnpackState::RegisterConstantFingerprints);
  RegisterXnnWeightsCacheAliasAcquireSink(&provider_,
                                          &SharedXnnpackState::AcquireAlias);
  RegisterXnnWeightsCacheAliasReleaseSink(&provider_,
                                          &SharedXnnpackState::ReleaseAliases);
  initialized_ = true;
  return absl::OkStatus();
}

absl::Status SharedXnnpackState::EnsureStateAllocated(
    const DecoderLayout& layout, int target_max_seq_len) {
  if (target_max_seq_len <= 0) {
    return absl::InvalidArgumentError(
        "SharedXnnpackState::EnsureStateAllocated: max_seq_len must be > 0");
  }
  const int num_layers = layout.num_layers();
  if (max_seq_len_ == target_max_seq_len && num_layers_ == num_layers) {
    return absl::OkStatus();
  }
  max_seq_len_ = target_max_seq_len;
  num_layers_ = num_layers;
  state_bank_ = 0;
  kv_sequence_len_ = 0;

  key_caches_.clear();
  value_caches_.clear();
  key_cache_floats_.assign(num_layers, 0);
  value_cache_floats_.assign(num_layers, 0);
  key_caches_.resize(num_layers);
  value_caches_.resize(num_layers);

  for (int b = 0; b < 2; ++b) {
    conv_states_[b].clear();
    recurrent_states_[b].clear();
    conv_states_[b].resize(num_layers);
    recurrent_states_[b].resize(num_layers);
  }
  conv_state_floats_.assign(num_layers, 0);
  recurrent_state_floats_.assign(num_layers, 0);

  for (int l = 0; l < num_layers; ++l) {
    const LayerStateSpec& spec = layout.layers[l];
    if (spec.IsNone()) continue;
    if (spec.IsKvCache()) {
      const int cap_l = spec.EffectiveCacheLen(target_max_seq_len);
      const size_t k_floats = static_cast<size_t>(spec.KvCacheSize(cap_l));
      const size_t v_floats = static_cast<size_t>(spec.ValueCacheSize(cap_l));
      key_cache_floats_[l] = k_floats;
      value_cache_floats_[l] = v_floats;
      if (k_floats > 0) {
        key_caches_[l] = AllocateAlignedFloats(k_floats);
        if (!key_caches_[l]) {
          return absl::ResourceExhaustedError(
              "Failed to allocate aligned XNNPACK KV cache buffer");
        }
      }
      if (v_floats > 0) {
        value_caches_[l] = AllocateAlignedFloats(v_floats);
        if (!value_caches_[l]) {
          return absl::ResourceExhaustedError(
              "Failed to allocate aligned XNNPACK KV cache buffer");
        }
      }
    } else {
      const size_t conv_floats = static_cast<size_t>(spec.ConvStateSize());
      conv_state_floats_[l] = conv_floats;
      if (conv_floats > 0) {
        for (int b = 0; b < 2; ++b) {
          conv_states_[b][l] = AllocateAlignedFloats(conv_floats);
          if (!conv_states_[b][l]) {
            return absl::ResourceExhaustedError(
                "Failed to allocate aligned XNNPACK conv_state buffer");
          }
        }
      }
      if (spec.HasRecurrentState()) {
        const size_t rec_floats =
            static_cast<size_t>(spec.RecurrentStateSize());
        recurrent_state_floats_[l] = rec_floats;
        if (rec_floats > 0) {
          for (int b = 0; b < 2; ++b) {
            recurrent_states_[b][l] = AllocateAlignedFloats(rec_floats);
            if (!recurrent_states_[b][l]) {
              return absl::ResourceExhaustedError(
                  "Failed to allocate aligned XNNPACK recurrent_state buffer");
            }
          }
        }
      }
    }
  }
  return absl::OkStatus();
}

absl::Status SharedXnnpackState::ResetState(const DecoderLayout& layout,
                                            int target_max_seq_len) {
  LRT_TENSOR_RETURN_IF_ERROR(EnsureStateAllocated(layout, target_max_seq_len));
  state_bank_ = 0;
  kv_sequence_len_ = 0;
  kv_layout_fixed_ = false;
  for (int l = 0; l < num_layers_; ++l) {
    if (key_caches_[l] && key_cache_floats_[l] > 0) {
      std::memset(key_caches_[l].get(), 0,
                  key_cache_floats_[l] * sizeof(float));
    }
    if (value_caches_[l] && value_cache_floats_[l] > 0) {
      std::memset(value_caches_[l].get(), 0,
                  value_cache_floats_[l] * sizeof(float));
    }
    for (int b = 0; b < 2; ++b) {
      if (conv_states_[b][l] && conv_state_floats_[l] > 0) {
        std::memset(conv_states_[b][l].get(), 0,
                    conv_state_floats_[l] * sizeof(float));
      }
      if (recurrent_states_[b][l] && recurrent_state_floats_[l] > 0) {
        std::memset(recurrent_states_[b][l].get(), 0,
                    recurrent_state_floats_[l] * sizeof(float));
      }
    }
  }
  return absl::OkStatus();
}

void SharedXnnpackState::AppendKvTokens(int layer, const LayerStateSpec& spec,
                                        int start_pos, int seq_len,
                                        absl::Span<const float> new_k,
                                        absl::Span<const float> new_v,
                                        bool contiguous_active_prefix) {
  AppendKvTokensPrefix(layer, spec, start_pos, seq_len, seq_len, new_k, new_v,
                       contiguous_active_prefix);
}

void SharedXnnpackState::AppendKvTokensPrefix(
    int layer, const LayerStateSpec& spec, int start_pos, int src_seq_len,
    int commit_len, absl::Span<const float> new_k,
    absl::Span<const float> new_v, bool contiguous_active_prefix) {
  const int cap_l = spec.EffectiveCacheLen(max_seq_len_);
  commit_len = std::clamp(commit_len, 0, src_seq_len);
  if (cap_l <= 0 || commit_len <= 0 || src_seq_len <= 0 || start_pos < 0) {
    return;
  }
  // `AppendSingleKvBuffer` reads `[num_heads, src_seq_len, head_dim]`.
  const int v_heads = spec.EffectiveValueNumKvHeads();
  const size_t src_k_floats =
      static_cast<size_t>(std::max(spec.num_kv_heads, 0)) *
      static_cast<size_t>(src_seq_len) *
      static_cast<size_t>(std::max(spec.head_dim, 0));
  const size_t src_v_floats =
      static_cast<size_t>(std::max(v_heads, 0)) *
      static_cast<size_t>(src_seq_len) *
      static_cast<size_t>(std::max(spec.head_dim, 0));
  if (new_k.size() < src_k_floats || new_v.size() < src_v_floats) return;
  AppendSingleKvBuffer(key_cache_ptr(layer), spec, spec.num_kv_heads, cap_l,
                       start_pos, src_seq_len, commit_len, new_k,
                       contiguous_active_prefix);
  AppendSingleKvBuffer(value_cache_ptr(layer), spec, v_heads, cap_l, start_pos,
                       src_seq_len, commit_len, new_v,
                       contiguous_active_prefix);
  kv_sequence_len_ = start_pos + commit_len;
}

void SharedXnnpackState::TruncateKvTokens(const DecoderLayout& layout,
                                          int sequence_len,
                                          bool contiguous_active_prefix) {
  if (sequence_len < 0 || sequence_len >= kv_sequence_len_) return;
  const int stored_len = kv_sequence_len_;
  kv_sequence_len_ = sequence_len;
  if (!contiguous_active_prefix || sequence_len == 0) return;
  const int num_layers = std::min(num_layers_, layout.num_layers());
  for (int l = 0; l < num_layers; ++l) {
    const LayerStateSpec& spec = layout.layers[l];
    const int cap_l = spec.EffectiveCacheLen(max_seq_len_);
    if (!spec.IsKvCache() || (spec.sliding_window > 0 && stored_len > cap_l)) {
      continue;
    }
    const size_t old_stride =
        static_cast<size_t>(KvStride(std::min(stored_len, cap_l), cap_l));
    const size_t new_stride =
        static_cast<size_t>(KvStride(sequence_len, cap_l));
    if (new_stride >= old_stride) continue;
    const size_t head_dim = static_cast<size_t>(spec.head_dim);
    const size_t kept = static_cast<size_t>(sequence_len);
    const std::pair<float*, int> bufs[2] = {
        {key_cache_ptr(l), spec.num_kv_heads},
        {value_cache_ptr(l), spec.EffectiveValueNumKvHeads()},
    };
    for (const auto& [cache_buf, n_heads] : bufs) {
      if (cache_buf == nullptr) continue;
      // Head 0 stays in place; the destination of every later head starts
      // before its source, so a forward copy never overwrites unread data.
      for (int h = 1; h < n_heads; ++h) {
        const float* src =
            cache_buf + static_cast<size_t>(h) * old_stride * head_dim;
        std::copy(src, src + kept * head_dim,
                  cache_buf + static_cast<size_t>(h) * new_stride * head_dim);
      }
    }
  }
}

int SharedXnnpackState::KvStride(int len, int cap) const {
  if (len <= 0) return 1;
  const int padded = (len + kv_stride_alignment_ - 1) / kv_stride_alignment_ *
                     kv_stride_alignment_;
  return std::max(1, std::min(cap, padded));
}

SharedXnnpackState::AlignedBuffer SharedXnnpackState::AllocateAligned(
    size_t n) {
  const size_t alloc_size = std::max<size_t>(1, n);
#if defined(_WIN32)
  void* raw = _aligned_malloc(alloc_size, kAlignment);
  return AlignedBuffer(static_cast<std::byte*>(raw));
#else
  void* raw = nullptr;
  if (posix_memalign(&raw, kAlignment, alloc_size) != 0) {
    return AlignedBuffer(nullptr);
  }
  return AlignedBuffer(static_cast<std::byte*>(raw));
#endif
}

namespace {

thread_local int tls_prepack_worker_id = -1;

}  // namespace

SharedXnnpackState::WeightSlab SharedXnnpackState::AllocateNewSlab(
    size_t step, size_t slab_idx) {
  constexpr size_t kTwoMiB = 2ULL << 20;
  const size_t initial_stagger = (slab_idx % 64) * kAlignment;
  if (step >
      std::numeric_limits<size_t>::max() - 2 * kTwoMiB - initial_stagger) {
    return WeightSlab{};
  }
  const size_t needed = initial_stagger + step;
  size_t target_min = 64ULL << 20;
  if (slab_idx == 0) {
    target_min = 1ULL << 20;
  } else if (slab_idx == 1) {
    target_min = 4ULL << 20;
  } else if (slab_idx == 2) {
    target_min = 16ULL << 20;
  }
  size_t cap = std::max(target_min, needed);
  if (cap >= kTwoMiB) {
    cap = (cap + kTwoMiB - 1) & ~(kTwoMiB - 1);
  } else {
    constexpr size_t kPageAlign = 64ULL << 10;
    cap = (cap + kPageAlign - 1) & ~(kPageAlign - 1);
  }

  WeightSlab slab;
#if defined(__linux__) || defined(__APPLE__)
  // Anonymous slabs isolate packed XNNPACK weights from the general allocator
  // heap. When `cap >= 2 MiB`, a 2 MiB-aligned `slab.ptr` makes every interior
  // PMD eligible for `AnonHugePages` without passing `MADV_HUGEPAGE` (which
  // triggers synchronous compaction stalls under `defrag=madvise`).
  if (void* mapped = AllocateAnonymousMemory(cap, cap >= kTwoMiB ? kTwoMiB : 0);
      mapped != nullptr) {
    slab.ptr = static_cast<std::byte*>(mapped);
    slab.cap = cap;
    slab.used = initial_stagger;
    slab.uses_mmap = true;
  }
#endif
  if (slab.ptr == nullptr) {
    AlignedBuffer fallback = AllocateAligned(cap);
    if (!fallback) return slab;
    slab.ptr = fallback.release();
    slab.cap = cap;
    slab.used = initial_stagger;
    slab.uses_mmap = false;
  }
  return slab;
}

std::byte* SharedXnnpackState::AllocateFromSlabLocked(size_t n) {
  constexpr size_t kTwoMiB = 2ULL << 20;
  if (n > std::numeric_limits<size_t>::max() - 2 * kTwoMiB) {
    return nullptr;
  }
  const size_t req = std::max<size_t>(1, n);
  size_t step = (req + kAlignment - 1) & ~(kAlignment - 1);
  // Stagger multiples of 512 bytes by one 64-byte cache line so consecutive
  // packed matrices distribute across all L1d (4 KiB) and L2 (32 KiB) cache
  // sets rather than aliasing on set 0.
  if (req >= 512 && (step & 511) == 0) {
    step += kAlignment;
  }
  const int worker_id = tls_prepack_worker_id;
  if (worker_id >= 0) {
    const size_t w = static_cast<size_t>(worker_id);
    if (worker_active_slab_.size() <= w) {
      worker_active_slab_.resize(w + 1, SIZE_MAX);
    }
    const size_t active_idx = worker_active_slab_[w];
    if (active_idx < slabs_.size() &&
        slabs_[active_idx].cap - slabs_[active_idx].used >= step) {
      std::byte* out = slabs_[active_idx].ptr + slabs_[active_idx].used;
      slabs_[active_idx].used += step;
      return out;
    }
    // Use `slabs_.size() + 3` so parallel prepack workers immediately allocate
    // full `64 MiB` (`2 MiB`-aligned) slabs rather than small ramp-up slabs.
    WeightSlab slab = AllocateNewSlab(step, slabs_.size() + 3);
    if (slab.ptr == nullptr) return nullptr;
    std::byte* out = slab.ptr + slab.used;
    slab.used += step;
    slabs_.push_back(std::move(slab));
    worker_active_slab_[w] = slabs_.size() - 1;
    return out;
  }

  for (WeightSlab& slab : slabs_) {
    if (slab.cap - slab.used >= step) {
      std::byte* out = slab.ptr + slab.used;
      slab.used += step;
      return out;
    }
  }
  WeightSlab slab = AllocateNewSlab(step, slabs_.size());
  if (slab.ptr == nullptr) return nullptr;
  std::byte* out = slab.ptr + slab.used;
  slab.used += step;
  slabs_.push_back(std::move(slab));
  return out;
}

SharedXnnpackState::AlignedBuffer SharedXnnpackState::AllocateAlignedFloats(
    size_t n_floats) {
  const size_t n_bytes = n_floats * sizeof(float) + XNN_EXTRA_BYTES;
  AlignedBuffer buf = AllocateAligned(n_bytes);
  if (buf) {
    std::memset(buf.get(), 0, n_bytes);
  }
  return buf;
}

void SharedXnnpackState::AppendSingleKvBuffer(
    float* cache_buf, const LayerStateSpec& spec, int num_kv_heads, int cap_l,
    int start_pos, int src_seq_len, int commit_len,
    absl::Span<const float> new_kv, bool contiguous_active_prefix) const {
  const size_t head_dim = static_cast<size_t>(spec.head_dim);
  const size_t src_stride = static_cast<size_t>(src_seq_len);
  if (contiguous_active_prefix && start_pos + commit_len <= cap_l) {
    // Each head's tokens are stored at a stride of `KvStride` tokens, which
    // only grows (moving heads apart) once every `kv_stride_alignment_` tokens.
    const size_t prev_active = static_cast<size_t>(start_pos);
    const size_t add_len = static_cast<size_t>(commit_len);
    const size_t next_active = prev_active + add_len;
    const size_t old_stride = static_cast<size_t>(KvStride(start_pos, cap_l));
    const size_t new_stride =
        static_cast<size_t>(KvStride(start_pos + commit_len, cap_l));
    for (int h = num_kv_heads - 1; h >= 0; --h) {
      if (h > 0 && prev_active > 0 && new_stride != old_stride) {
        std::copy_backward(
            cache_buf + static_cast<size_t>(h) * old_stride * head_dim,
            cache_buf +
                (static_cast<size_t>(h) * old_stride + prev_active) * head_dim,
            cache_buf +
                (static_cast<size_t>(h) * new_stride + prev_active) * head_dim);
      }
      std::copy_n(
          new_kv.data() + static_cast<size_t>(h) * src_stride * head_dim,
          add_len * head_dim,
          cache_buf +
              (static_cast<size_t>(h) * new_stride + prev_active) * head_dim);
      if (new_stride != old_stride && next_active < new_stride) {
        std::fill_n(
            cache_buf +
                (static_cast<size_t>(h) * new_stride + next_active) * head_dim,
            (new_stride - next_active) * head_dim, 0.0f);
      }
    }
    return;
  }

  if (contiguous_active_prefix && start_pos > 0 && start_pos < cap_l) {
    const size_t prev_active = static_cast<size_t>(start_pos);
    const size_t old_stride = static_cast<size_t>(KvStride(start_pos, cap_l));
    const size_t full_cap = static_cast<size_t>(cap_l);
    if (old_stride != full_cap) {
      for (int h = num_kv_heads - 1; h >= 1; --h) {
        std::copy_backward(
            cache_buf + static_cast<size_t>(h) * old_stride * head_dim,
            cache_buf +
                (static_cast<size_t>(h) * old_stride + prev_active) * head_dim,
            cache_buf +
                (static_cast<size_t>(h) * full_cap + prev_active) * head_dim);
      }
    }
  }

  const int keep = std::min(commit_len, cap_l);
  const int start_t = commit_len - keep;
  for (int h = 0; h < num_kv_heads; ++h) {
    for (int t = start_t; t < commit_len; ++t) {
      const int slot = spec.RingBufferSlot(start_pos + t, cap_l);
      if (slot < 0 || slot >= cap_l) continue;
      const size_t src = (static_cast<size_t>(h) * src_stride + t) * head_dim;
      const size_t dst = (static_cast<size_t>(h) * cap_l + slot) * head_dim;
      std::copy_n(new_kv.data() + src, head_dim, cache_buf + dst);
    }
  }
}

namespace {

class ScopedPrepackWorkerGuard {
 public:
  explicit ScopedPrepackWorkerGuard(int worker_id) {
    tls_prepack_worker_id = worker_id;
  }
  ~ScopedPrepackWorkerGuard() {
    tls_prepack_worker_id = -1;
    ClearThreadPendingBuffer();
  }
  ScopedPrepackWorkerGuard(const ScopedPrepackWorkerGuard&) = delete;
  ScopedPrepackWorkerGuard& operator=(const ScopedPrepackWorkerGuard&) = delete;
};

bool IsStreamingProtectedWeightName(absl::string_view name,
                                    absl::string_view protected_tensor_name) {
  if (name.empty()) return true;
  if (!protected_tensor_name.empty() && name == protected_tensor_name) {
    return true;
  }
  return absl::StrContains(name, "embed_tokens") ||
         absl::StrContains(name, "token_embd");
}

bool IsProtectedWeightName(absl::string_view name,
                           absl::string_view protected_tensor_name) {
  return IsStreamingProtectedWeightName(name, protected_tensor_name);
}

bool HasAffineBlockwiseInt4Fallback(Type type,
                                    const BlockwiseQuantization& bwq) {
  return type == Type::kI4 && (bwq.HasCachedCpuSymmetricFallback() ||
                               (bwq.zero_points.Data<float>().ok() &&
                                !bwq.zero_points.Scalar<int32_t>().ok()));
}

bool UsesCpuSymmetricFallback(Type type, const BlockwiseQuantization& bwq) {
  return type == Type::kI8 || HasAffineBlockwiseInt4Fallback(type, bwq);
}

std::shared_ptr<Quantization> MakeStubBlockwiseQuantization(
    const std::shared_ptr<Quantization>& quantization,
    bool require_non_empty_scales) {
  if (quantization == nullptr) return nullptr;
  auto bwq = quantization->As<const BlockwiseQuantization>();
  if (!bwq.ok()) return nullptr;
  if (require_non_empty_scales && bwq->IsMaterialized() &&
      bwq->scales.empty()) {
    return nullptr;
  }
  // A uniform integer zero point (e.g. 8) is kept exactly, so the stub defines
  // the same XNNPACK zero point as the full weight; a 1-element `1` marker
  // flags non-uniform affine zero points.
  ZeroPoints stub_zp;
  if (bwq->IsMaterialized()) {
    const absl::StatusOr<int32_t> uniform =
        !bwq->zero_points.IsSymmetric()
            ? bwq->zero_points.Scalar<int32_t>()
            : absl::StatusOr<int32_t>(absl::NotFoundError(""));
    if (uniform.ok()) {
      if (bwq->zero_points.Data<float>().ok()) {
        stub_zp =
            ZeroPoints::Float(std::vector<float>{static_cast<float>(*uniform)});
      } else {
        stub_zp = ZeroPoints::From(std::vector<int64_t>{*uniform});
      }
    } else if (!bwq->zero_points.IsSymmetric()) {
      if (bwq->zero_points.Data<float>().ok()) {
        stub_zp = ZeroPoints::Float(std::vector<float>{1.0f});
      } else {
        stub_zp = ZeroPoints::From(std::vector<int64_t>{1});
      }
    }
  } else if (bwq->MayHaveFloatZeroPoints()) {
    stub_zp = ZeroPoints::Float(std::vector<float>{1.0f});
  } else if (bwq->HasIntegerZeroPoints()) {
    stub_zp = ZeroPoints::From(std::vector<int64_t>{1});
  }
  return std::make_shared<BlockwiseQuantization>(
      std::vector<float>{}, std::move(stub_zp), bwq->block_size,
      bwq->quantized_dimension);
}

void ReleaseMaterializedWeightAndTransientCaches(
    const std::shared_ptr<Buffer>& weight_buffer,
    const std::shared_ptr<Quantization>& weight_quantization,
    SharedXnnpackState* state = nullptr) {
  if (state != nullptr && weight_buffer != nullptr &&
      weight_buffer->IsMaterialized()) {
    auto locked = weight_buffer->Lock();
    const void* data_ptr = locked.data();
    locked = LockedBufferSpan<const std::byte>::Empty();
    state->InvalidateEvictedPointer(data_ptr);
  }
  if (weight_buffer != nullptr) {
    weight_buffer->ReleaseMaterializedData();
  }
  if (weight_quantization != nullptr) {
    if (auto bwq = weight_quantization->As<BlockwiseQuantization>(); bwq.ok()) {
      bwq->InvalidateBf16ScalesCache();
      bwq->ReleaseMaterializedData();
    }
  }
}

struct BufferUsageStats {
  absl::flat_hash_map<const Buffer*, int> non_fc_weight_uses;
  absl::flat_hash_map<const Buffer*, int> fc_weight_uses;
};

void RecordBufferAndConstituentUsage(const Buffer& buffer, bool is_fc_weight,
                                     BufferUsageStats* stats) {
  auto record = [&](const Buffer* b) {
    if (b == nullptr) return;
    if (is_fc_weight) {
      ++stats->fc_weight_uses[b];
    } else {
      ++stats->non_fc_weight_uses[b];
    }
  };
  record(&buffer);
  std::vector<const Buffer*> constituents;
  buffer.AppendConstituentBuffers(&constituents);
  for (const Buffer* part : constituents) {
    record(part);
  }
}

bool HasExclusiveSingleFcOwnership(const Buffer& buffer,
                                   const BufferUsageStats& usage_stats) {
  auto is_single_fc_only = [&](const Buffer* b) {
    if (b == nullptr) return true;
    const auto non_fc_it = usage_stats.non_fc_weight_uses.find(b);
    const auto fc_it = usage_stats.fc_weight_uses.find(b);
    return (non_fc_it == usage_stats.non_fc_weight_uses.end() ||
            non_fc_it->second == 0) &&
           fc_it != usage_stats.fc_weight_uses.end() && fc_it->second == 1;
  };
  if (!is_single_fc_only(&buffer)) {
    return false;
  }
  std::vector<const Buffer*> constituents;
  buffer.AppendConstituentBuffers(&constituents);
  for (const Buffer* part : constituents) {
    if (!is_single_fc_only(part)) {
      return false;
    }
  }
  return true;
}

absl::flat_hash_set<const graph::TensorGroup*> CollectExternalOutputGroups(
    absl::Span<const TensorHandle> output_handles) {
  absl::flat_hash_set<const graph::TensorGroup*> groups;
  groups.reserve(output_handles.size());
  for (const TensorHandle& out : output_handles) {
    if (out.GetRaw().group != nullptr) {
      groups.insert(out.GetRaw().group.get());
    }
  }
  return groups;
}

bool HasStaticFcBias(const graph::Operation& op,
                     const absl::flat_hash_set<const graph::TensorGroup*>&
                         external_output_groups) {
  if (op.inputs.size() < 3) {
    return true;
  }
  const graph::Tensor& b_t = op.inputs[2];
  if (b_t.group == nullptr || b_t.group->producer != nullptr ||
      external_output_groups.contains(b_t.group.get())) {
    return false;
  }
  auto b_info = graph::GetInfo(b_t);
  return b_info.ok() && b_info->buffer != nullptr;
}

void ScanSubgraphBufferUsages(
    const graph::Tensor& t, bool is_external_output,
    const absl::flat_hash_set<const graph::TensorGroup*>&
        external_output_groups,
    absl::flat_hash_set<const graph::TensorGroup*>* visited,
    BufferUsageStats* stats) {
  if (t.group == nullptr) return;
  if (is_external_output) {
    for (const graph::TensorInformation& info : t.group->tensor_infos) {
      if (info.buffer != nullptr) {
        RecordBufferAndConstituentUsage(*info.buffer, /*is_fc_weight=*/false,
                                        stats);
      }
    }
  }
  VisitSubgraphPostOrder(t, visited, [&](const graph::TensorGroup* group) {
    const std::shared_ptr<graph::Operation>& op = group->producer;
    if (op == nullptr) {
      return true;
    }
    // XNNPACK lowers `FullyConnected` with a dynamic or external-output bias to
    // `dynamic_fully_connected`, which bypasses `weights_cache` and reads
    // `kernel_value->data` live on every `Run()`; never mark such weights
    // evictable.
    const bool is_static_bias_fc =
        op->As<graph::FullyConnectedOperation>().ok() &&
        HasStaticFcBias(*op, external_output_groups);
    for (size_t i = 0; i < op->inputs.size(); ++i) {
      const graph::Tensor& input = op->inputs[i];
      if (input.group != nullptr && input.group->producer == nullptr) {
        for (const graph::TensorInformation& info : input.group->tensor_infos) {
          if (info.buffer == nullptr) continue;
          const bool is_fc_weight = is_static_bias_fc && i == 1 &&
                                    input.group->tensor_infos.size() == 1;
          RecordBufferAndConstituentUsage(*info.buffer, is_fc_weight, stats);
        }
      }
    }
    return true;
  });
}

BufferUsageStats ScanGraphBufferUsages(
    absl::Span<const TensorHandle> output_handles,
    const absl::flat_hash_set<const graph::TensorGroup*>&
        external_output_groups) {
  BufferUsageStats stats;
  absl::flat_hash_set<const graph::TensorGroup*> visited;
  for (const TensorHandle& out : output_handles) {
    ScanSubgraphBufferUsages(out.GetRaw(), /*is_external_output=*/true,
                             external_output_groups, &visited, &stats);
  }
  return stats;
}

BufferUsageStats ScanGraphBufferUsages(
    absl::Span<const TensorHandle> output_handles) {
  return ScanGraphBufferUsages(output_handles,
                               CollectExternalOutputGroups(output_handles));
}

struct FcPrepackTask {
  Type input_type = Type::kFP32;
  int32_t in_cols = 0;
  std::string weight_name;
  Type weight_type = Type::kUnknown;
  Shape weight_shape;
  std::shared_ptr<Buffer> weight_buffer;
  std::shared_ptr<Quantization> weight_quantization;
  bool is_blockwise = false;
  bool has_bias = false;
  std::string bias_name;
  Type bias_type = Type::kUnknown;
  Shape bias_shape;
  std::shared_ptr<Buffer> bias_buffer;
  std::shared_ptr<Quantization> bias_quantization;
  FusedActivation activation = FusedActivation::kActNone;
  bool keep_num_dims = true;
  bool asymmetric_quantize_inputs = false;
  FullyConnectedWeightsFormat weights_format = kWeightsFormatDefault;
  SharedXnnpackState::PrepackedFcKey fc_key;
  bool evict_after_prepack = false;
  graph::Operation* target_fc_op = nullptr;
  bool is_protected = false;
  std::shared_ptr<Buffer> sentinel_buffer;
  std::shared_ptr<Quantization> stub_quantization;
};

void CollectFcPrepackTasks(
    const graph::Tensor& t, SharedXnnpackState* state, bool low_memory,
    bool lock_buffers, const BufferUsageStats* usage_stats,
    bool allow_sentinel_release, absl::string_view protected_tensor_name,
    const absl::flat_hash_set<const graph::TensorGroup*>&
        external_output_groups,
    absl::flat_hash_set<const graph::TensorGroup*>* visited,
    absl::flat_hash_set<SharedXnnpackState::PrepackedFcKey>* seen_fc_keys,
    std::vector<FcPrepackTask>* tasks) {
  VisitSubgraphPostOrder(t, visited, [&](graph::TensorGroup* group) {
    const std::shared_ptr<graph::Operation>& op = group->producer;
    if (op == nullptr) {
      return true;
    }
    auto fc = op->As<graph::FullyConnectedOperation>();
    if (!fc.ok() || op->inputs.size() < 2 || group->tensor_infos.empty()) {
      return true;
    }
    const graph::Tensor& in_t = op->inputs[0];
    const graph::Tensor& w_t = op->inputs[1];
    if (w_t.group == nullptr || w_t.group->producer != nullptr) {
      return true;
    }
    auto in_info = graph::GetInfo(in_t);
    auto w_info = graph::GetInfo(w_t);
    const graph::TensorInformation& out_info = group->tensor_infos[0];
    if (!in_info.ok() || !w_info.ok() || w_info->buffer == nullptr ||
        state->IsAllocatedSentinelBuffer(w_info->buffer.get()) ||
        w_info->shape.size() != 2 || w_info->shape[0] <= 0 ||
        w_info->shape[1] <= 0 || in_info->shape.empty() ||
        in_info->shape.back() != w_info->shape[1] ||
        in_info->quantization != nullptr || out_info.quantization != nullptr ||
        (in_info->type != Type::kFP32 && in_info->type != Type::kFP16) ||
        out_info.type != in_info->type) {
      return true;
    }

    FcPrepackTask task;
    std::optional<SharedXnnpackState::WeightIdentity> bias_identity;
    if (op->inputs.size() >= 3) {
      if (!HasStaticFcBias(*op, external_output_groups)) {
        return true;
      }
      auto b_info = graph::GetInfo(op->inputs[2]);
      if (!b_info.ok() || b_info->buffer == nullptr) {
        return true;
      }
      bias_identity = SharedXnnpackState::MakeWeightIdentity(*b_info);
      task.has_bias = true;
      task.bias_name = b_info->name;
      task.bias_type = b_info->type;
      task.bias_shape = b_info->shape;
      task.bias_buffer = b_info->buffer;
      task.bias_quantization = b_info->quantization;
    }

    SharedXnnpackState::PrepackedFcKey fc_key{
        .weight = SharedXnnpackState::MakeWeightIdentity(*w_info),
        .bias = std::move(bias_identity),
        .input_type = in_info->type,
        .output_type = out_info.type,
        .rows = static_cast<size_t>(w_info->shape[0]),
        .cols = static_cast<size_t>(w_info->shape[1]),
        .activation = fc->activation,
        .asymmetric_quantize_inputs = fc->asymmetric_quantize_inputs,
        .weights_format = fc->weights_format,
    };
    if (state->ContainsPrepackedFc(fc_key)) {
      return true;
    }
    if (lock_buffers) {
      auto w_locked = w_info->buffer->Lock();
      const void* kernel_ptr = w_locked.data();
      if (kernel_ptr == nullptr) {
        return true;
      }
      if (w_info->quantization != nullptr) {
        if (auto bwq = w_info->quantization->As<BlockwiseQuantization>();
            bwq.ok() && UsesCpuSymmetricFallback(w_info->type, *bwq)) {
          auto fb = bwq->GetOrCreateCpuSymmetricFallback(
              w_info->type, w_info->shape[0], w_info->shape[1], w_locked.data(),
              w_locked.size());
          if (!fb.ok() || (*fb)->data == nullptr) return true;
          kernel_ptr = (*fb)->data->data();
        }
      }
      if (kernel_ptr == nullptr || state->ContainsKernel(kernel_ptr)) {
        return true;
      }
    }
    if (!seen_fc_keys->insert(fc_key).second) {
      return true;
    }

    task.input_type = in_info->type;
    task.in_cols = w_info->shape[1];
    task.weight_name = w_info->name;
    task.weight_type = w_info->type;
    task.weight_shape = w_info->shape;
    task.weight_buffer = w_info->buffer;
    task.weight_quantization = w_info->quantization;
    task.is_blockwise = w_info->quantization != nullptr &&
                        w_info->quantization->As<BlockwiseQuantization>().ok();
    task.activation = fc->activation;
    task.keep_num_dims = fc->keep_num_dims;
    task.asymmetric_quantize_inputs = fc->asymmetric_quantize_inputs;
    task.weights_format = fc->weights_format;
    task.fc_key = std::move(fc_key);
    if (low_memory && usage_stats != nullptr &&
        w_t.group->tensor_infos.size() == 1 &&
        !IsProtectedWeightName(w_info->name, protected_tensor_name)) {
      task.evict_after_prepack =
          HasExclusiveSingleFcOwnership(*w_info->buffer, *usage_stats);
    }
    if (allow_sentinel_release && usage_stats != nullptr &&
        w_t.group->tensor_infos.size() == 1 &&
        (!task.has_bias || !task.bias_name.empty())) {
      // XNNPACK reads `value.data` before `weights_cache->look_up` for these
      // weights, so they must keep real data instead of a 1-byte sentinel
      // (mirrors `TryDefinePrepackedFcSentinel` in `conversion.cc`):
      // - `[1, 1]` scalars: `get_scalar_value_as_float` in
      //   `xnn_subgraph_optimize_common_subgraphs`.
      // - FP16/BF16: the FP32 fallback conversion on CPUs without native
      //   FP16/BF16 GEMM.
      // - Per-channel affine weights with non-symmetric zero points, which
      //   `DefineValue` dequantizes on the host.
      bool keeps_source_data =
          (w_info->shape[0] == 1 && w_info->shape[1] == 1) ||
          w_info->type == Type::kFP16 || w_info->type == Type::kBF16;
      if (w_info->quantization != nullptr) {
        if (auto bwq = w_info->quantization->As<BlockwiseQuantization>();
            bwq.ok()) {
          keeps_source_data |=
              HasAffineBlockwiseInt4Fallback(w_info->type, *bwq);
        } else if (auto pcq =
                       w_info->quantization->As<PerChannelAffineQuantization>();
                   pcq.ok()) {
          keeps_source_data |= !pcq->zero_points.IsSymmetric();
        }
      }
      if (!keeps_source_data &&
          HasExclusiveSingleFcOwnership(*w_info->buffer, *usage_stats)) {
        task.target_fc_op = op.get();
        task.is_protected =
            IsStreamingProtectedWeightName(w_info->name, protected_tensor_name);
      }
    }
    tasks->push_back(std::move(task));
    return true;
  });
}

void RunSinglePrepackTask(FcPrepackTask* task, SharedXnnpackState* state,
                          bool low_memory, bool stream_to_disk,
                          std::atomic<bool>* stream_failed) {
  if (task == nullptr || task->weight_buffer == nullptr) return;
  if (state->ContainsPrepackedFc(task->fc_key)) return;

  std::optional<ScopedStreamingTaskSink> sink_guard;
  const void* weight_alias_ptr = nullptr;
  const void* fallback_alias_ptr = nullptr;
  const void* bias_alias_ptr = nullptr;
  const Buffer* const weight_buf_owner = task->weight_buffer.get();
  const Buffer* fallback_buf_owner = nullptr;
  const Buffer* const bias_buf_owner = task->bias_buffer.get();
  struct StreamingAliasCleanup {
    SharedXnnpackState* state;
    const void** weight_ptr;
    const Buffer* weight_owner;
    const void** fallback_ptr;
    const Buffer** fallback_owner;
    const void** bias_ptr;
    const Buffer* bias_owner;
    ~StreamingAliasCleanup() {
      if (state == nullptr) return;
      if (*weight_ptr != nullptr) {
        state->UnregisterWeightAlias(*weight_ptr, weight_owner);
        *weight_ptr = nullptr;
      }
      if (*fallback_ptr != nullptr) {
        state->UnregisterWeightAlias(*fallback_ptr, *fallback_owner);
        *fallback_ptr = nullptr;
      }
      if (*bias_ptr != nullptr) {
        state->UnregisterWeightAlias(*bias_ptr, bias_owner);
        *bias_ptr = nullptr;
      }
    }
  } alias_cleanup{state,
                  &weight_alias_ptr,
                  weight_buf_owner,
                  &fallback_alias_ptr,
                  &fallback_buf_owner,
                  &bias_alias_ptr,
                  bias_buf_owner};
  if (stream_to_disk) {
    weight_alias_ptr =
        state->RegisterWeightAlias(task->weight_name, task->weight_buffer);
    if (task->weight_type == Type::kI8 && task->is_blockwise &&
        task->weight_quantization != nullptr &&
        task->weight_shape.size() == 2) {
      if (auto bwq = task->weight_quantization->As<BlockwiseQuantization>();
          bwq.ok()) {
        auto locked = task->weight_buffer->Lock();
        auto fb = bwq->GetOrCreateCpuSymmetricFallback(
            task->weight_type, task->weight_shape[0], task->weight_shape[1],
            locked.data(), locked.size());
        if (fb.ok() && (*fb)->data != nullptr) {
          fallback_buf_owner = (*fb)->data.get();
          fallback_alias_ptr =
              state->RegisterWeightAlias(task->weight_name, (*fb)->data);
        }
      }
    }
    if (task->has_bias && task->bias_buffer != nullptr) {
      bias_alias_ptr =
          state->RegisterWeightAlias(task->bias_name, task->bias_buffer);
    }
    sink_guard.emplace(state);
  }
  {
    Tensor<XnnpackMixinTag> dummy_in(
        TensorInit{.type = task->input_type, .shape = {1, task->in_cols}});
    Tensor<XnnpackMixinTag> w_tensor(
        TensorInit{.name = task->weight_name,
                   .type = task->weight_type,
                   .shape = task->weight_shape,
                   .buffer = task->weight_buffer,
                   .quantization = task->weight_quantization});
    std::optional<Tensor<XnnpackMixinTag>> bias_opt;
    if (task->has_bias) {
      bias_opt.emplace(TensorInit{.name = task->bias_name,
                                  .type = task->bias_type,
                                  .shape = task->bias_shape,
                                  .buffer = task->bias_buffer,
                                  .quantization = task->bias_quantization});
    }
    Tensor<XnnpackMixinTag> out = FullyConnected(
        dummy_in, w_tensor, bias_opt, task->activation, task->keep_num_dims,
        task->asymmetric_quantize_inputs, task->weights_format);
    if (!out.GetStatus().ok()) {
      task->weight_buffer.reset();
      task->weight_quantization.reset();
      return;
    }
    absl::StatusOr<XnnpackRunner> runner =
        XnnpackRunner::Create({TensorHandle(out)});
    if (!runner.ok()) {
      task->weight_buffer.reset();
      task->weight_quantization.reset();
      return;
    }
    runner->SetWeightsCache(state->weights_cache());
    (void)runner->PrepareRuntime();
  }
  if (sink_guard.has_value()) {
    StreamingTaskSink& sink = sink_guard->sink();
    bool task_streamed = !sink.entries.empty();
    for (const StreamingEntry& entry : sink.entries) {
      if (!state->FlushColdStreamEntry(entry.offset, entry.ptr)) {
        task_streamed = false;
        if (stream_failed != nullptr) {
          stream_failed->store(true, std::memory_order_relaxed);
        }
        break;
      }
    }
    sink.scratch_slabs.clear();
    sink.entries.clear();
    // Unregister raw-pointer aliases before freeing source buffers so recycled
    // heap addresses in subsequent tasks cannot resolve to this layer.
    if (weight_alias_ptr != nullptr) {
      state->UnregisterWeightAlias(weight_alias_ptr, weight_buf_owner);
      weight_alias_ptr = nullptr;
    }
    if (fallback_alias_ptr != nullptr) {
      state->UnregisterWeightAlias(fallback_alias_ptr, fallback_buf_owner);
      fallback_alias_ptr = nullptr;
    }
    if (bias_alias_ptr != nullptr) {
      state->UnregisterWeightAlias(bias_alias_ptr, bias_buf_owner);
      bias_alias_ptr = nullptr;
    }
    if (task_streamed && task->target_fc_op != nullptr &&
        task->sentinel_buffer != nullptr) {
      std::shared_ptr<Quantization> sentinel_q =
          task->stub_quantization != nullptr
              ? std::move(task->stub_quantization)
              : task->weight_quantization;
      TensorHandle sentinel_handle(
          TensorInit{.name = task->weight_name,
                     .type = task->weight_type,
                     .shape = task->weight_shape,
                     .buffer = std::move(task->sentinel_buffer),
                     .quantization = std::move(sentinel_q)});
      if (sentinel_handle.GetStatus().ok()) {
        task->target_fc_op->inputs[1] = sentinel_handle.GetRaw();
        if (!task->is_protected) {
          ReleaseMaterializedWeightAndTransientCaches(
              task->weight_buffer, task->weight_quantization, state);
        } else if (task->weight_quantization != nullptr) {
          if (auto bwq = task->weight_quantization->As<BlockwiseQuantization>();
              bwq.ok()) {
            bwq->InvalidateBf16ScalesCache();
          }
        }
      }
    }
    task->weight_buffer.reset();
    task->weight_quantization.reset();
    task->bias_buffer.reset();
    task->bias_quantization.reset();
    task->sentinel_buffer.reset();
    task->stub_quantization.reset();
  } else if (low_memory && task->evict_after_prepack &&
             state->ContainsPrepackedFc(task->fc_key)) {
    ReleaseMaterializedWeightAndTransientCaches(
        task->weight_buffer, task->weight_quantization, state);
  }
}

void EvictSubgraphPackedWeights(
    const graph::Tensor& t, SharedXnnpackState* state,
    absl::string_view protected_tensor_name,
    const BufferUsageStats& usage_stats,
    absl::flat_hash_set<const graph::TensorGroup*>* visited) {
  VisitSubgraphPostOrder(t, visited, [&](const graph::TensorGroup* group) {
    const std::shared_ptr<graph::Operation>& op = group->producer;
    if (op == nullptr) return true;
    if (!op->As<graph::FullyConnectedOperation>().ok() ||
        op->inputs.size() < 2) {
      return true;
    }
    const graph::Tensor& w_t = op->inputs[1];
    if (w_t.group == nullptr || w_t.group->producer != nullptr ||
        w_t.group->tensor_infos.size() != 1) {
      return true;
    }
    auto w_info = graph::GetInfo(w_t);
    if (!w_info.ok() || w_info->buffer == nullptr ||
        IsProtectedWeightName(w_info->name, protected_tensor_name)) {
      return true;
    }
    if (!HasExclusiveSingleFcOwnership(*w_info->buffer, usage_stats)) {
      return true;
    }
    if (state->ContainsSourceWeight(
            SharedXnnpackState::MakeWeightIdentity(*w_info))) {
      ReleaseMaterializedWeightAndTransientCaches(w_info->buffer,
                                                  w_info->quantization, state);
      return true;
    }
    if (!w_info->buffer->IsMaterialized()) {
      return true;
    }
    auto w_locked = w_info->buffer->Lock();
    const void* kernel_ptr = w_locked.data();
    if (kernel_ptr != nullptr && w_info->quantization != nullptr &&
        w_info->shape.size() == 2) {
      if (auto bwq = w_info->quantization->As<BlockwiseQuantization>();
          bwq.ok() && UsesCpuSymmetricFallback(w_info->type, *bwq)) {
        auto fb = bwq->GetOrCreateCpuSymmetricFallback(
            w_info->type, w_info->shape[0], w_info->shape[1], w_locked.data(),
            w_locked.size());
        if (!fb.ok() || (*fb)->data == nullptr) return true;
        kernel_ptr = (*fb)->data->data();
      }
    }
    w_locked = LockedBufferSpan<const std::byte>::Empty();
    if (kernel_ptr != nullptr && state->ContainsKernel(kernel_ptr)) {
      ReleaseMaterializedWeightAndTransientCaches(w_info->buffer,
                                                  w_info->quantization, state);
    }
    return true;
  });
}

void DetachSubgraphProducers(
    const graph::Tensor& t, absl::flat_hash_set<graph::TensorGroup*>* visited) {
  if (t.group == nullptr || !visited->insert(t.group.get()).second) {
    return;
  }
  std::vector<graph::TensorGroup*> stack = {t.group.get()};
  std::vector<std::shared_ptr<graph::Operation>> detached_ops;
  while (!stack.empty()) {
    graph::TensorGroup* group = stack.back();
    stack.pop_back();
    if (group->producer != nullptr) {
      std::shared_ptr<graph::Operation> op = std::move(group->producer);
      for (const graph::Tensor& input : op->inputs) {
        if (input.group != nullptr &&
            visited->insert(input.group.get()).second) {
          stack.push_back(input.group.get());
        }
      }
      // Keep detached ops alive until every group's `producer` is null so
      // dropping `op` neither frees a stacked `TensorGroup*` nor recurses
      // down the remaining producer chain on a small (512 KiB) stack.
      detached_ops.push_back(std::move(op));
    }
    for (graph::TensorInformation& info : group->tensor_infos) {
      info.consumers.clear();
      info.consumers.shrink_to_fit();
    }
  }
}

struct BlockwisePrepItem {
  const graph::TensorInformation* info = nullptr;
  const BlockwiseQuantization* bwq = nullptr;
};

void CollectSubgraphBlockwiseQuantizations(
    const graph::Tensor& t,
    absl::flat_hash_set<const graph::TensorGroup*>* visited,
    absl::flat_hash_set<const BlockwiseQuantization*>* seen_bwq,
    std::vector<BlockwisePrepItem>* items) {
  VisitSubgraphPostOrder(t, visited, [&](const graph::TensorGroup* group) {
    if (group->producer != nullptr) {
      return true;
    }
    for (const graph::TensorInformation& info : group->tensor_infos) {
      if (info.quantization == nullptr) continue;
      auto bwq = info.quantization->As<BlockwiseQuantization>();
      if (bwq.ok() && !bwq->scales.empty() && seen_bwq->insert(&*bwq).second) {
        items->push_back(BlockwisePrepItem{.info = &info, .bwq = &*bwq});
      }
    }
    return true;
  });
}

pthreadpool_t GetPrepackThreadpool() {
  static pthreadpool_t pool = []() {
    pthreadpool_t p = pthreadpool_create(0);
    if (p != nullptr && pthreadpool_get_threads_count(p) > 24) {
      pthreadpool_destroy(p);
      p = pthreadpool_create(24);
    }
    return p;
  }();
  return pool;
}

void PrepareSingleBlockwiseItem(const BlockwisePrepItem& item) {
  if (item.info != nullptr &&
      UsesCpuSymmetricFallback(item.info->type, *item.bwq)) {
    if (item.info->buffer != nullptr && item.info->shape.size() == 2) {
      auto locked = item.info->buffer->Lock();
      (void)item.bwq->GetOrCreateCpuSymmetricFallback(
          item.info->type, item.info->shape[0], item.info->shape[1],
          locked.data(), locked.size());
    }
    return;
  }
  (void)item.bwq->GetOrCreateBf16Scales();
}

void PrepareBlockwiseBf16ScalesParallel(
    absl::Span<const TensorHandle> output_handles, int num_threads) {
  absl::flat_hash_set<const graph::TensorGroup*> visited;
  absl::flat_hash_set<const BlockwiseQuantization*> seen_bwq;
  std::vector<BlockwisePrepItem> items;
  for (const TensorHandle& out : output_handles) {
    CollectSubgraphBlockwiseQuantizations(out.GetRaw(), &visited, &seen_bwq,
                                          &items);
  }
  if (items.empty()) return;
  std::vector<BlockwisePrepItem> bf16_items;
  bf16_items.reserve(items.size());
  for (const BlockwisePrepItem& item : items) {
    if (item.info != nullptr &&
        UsesCpuSymmetricFallback(item.info->type, *item.bwq)) {
      // `GetOrCreateCpuSymmetricFallback()` parallelizes internally across
      // rows, so run it on the calling thread to avoid nested pool contention.
      PrepareSingleBlockwiseItem(item);
    } else {
      bf16_items.push_back(item);
    }
  }
  if (bf16_items.empty()) return;
  pthreadpool_t pool = num_threads > 1 ? GetPrepackThreadpool() : nullptr;
  const size_t pool_threads =
      pool != nullptr ? pthreadpool_get_threads_count(pool) : 1;
  const size_t workers = num_threads <= 1
                             ? 1
                             : std::min({bf16_items.size(), pool_threads,
                                         static_cast<size_t>(num_threads)});
  if (workers <= 1) {
    for (const BlockwisePrepItem& item : bf16_items) {
      PrepareSingleBlockwiseItem(item);
    }
    return;
  }
  std::atomic<size_t> next_idx{0};
  pthreadpool_parallelize_1d(
      pool,
      [&](size_t /*worker_id*/) {
        while (true) {
          const size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
          if (idx >= bf16_items.size()) break;
          PrepareSingleBlockwiseItem(bf16_items[idx]);
        }
      },
      workers, /*flags=*/0);
}

SharedXnnpackState::WeightIdentity MakeWeightIdentityFromFields(
    bool has_deterministic_raw_hash, uint64_t buffer_id,
    uint64_t quantization_id, uint64_t content_hash, absl::string_view name,
    Type type, size_t rows, size_t cols) {
  SharedXnnpackState::WeightIdentity id;
  id.type = type;
  id.rows = rows;
  id.cols = cols;
  if (has_deterministic_raw_hash) {
    id.has_deterministic_content = true;
    id.content_hash = content_hash;
    id.name = std::string(name);
  } else {
    id.has_deterministic_content = false;
    id.buffer_id = buffer_id;
    id.quantization_id = quantization_id;
  }
  return id;
}

SharedXnnpackState::WeightIdentity MakeWeightIdentityFromFingerprint(
    const XnnConstantFingerprint& fp) {
  return MakeWeightIdentityFromFields(
      fp.has_deterministic_raw_hash, fp.source_buffer_id,
      fp.source_quantization_id, fp.content_hash, fp.tensor_name,
      fp.tensor_type, fp.rows, fp.cols);
}

std::optional<SharedXnnpackState::WeightIdentity> MakeBiasIdentityFromFcUsage(
    const XnnFcUsageInfo& usage) {
  if (usage.bias_data_ptr == nullptr) return std::nullopt;
  return MakeWeightIdentityFromFields(
      usage.bias_has_deterministic_raw_hash, usage.bias_buffer_id,
      usage.bias_quantization_id, usage.bias_content_hash, usage.bias_name,
      usage.bias_type, usage.bias_rows, usage.bias_cols);
}

void RunTimedPrepackTask(FcPrepackTask* task, SharedXnnpackState* state,
                         bool low_memory, bool stream_to_disk,
                         std::atomic<bool>* stream_failed,
                         int64_t* elapsed_us) {
  const absl::Time start =
      elapsed_us != nullptr ? absl::Now() : absl::InfinitePast();
  RunSinglePrepackTask(task, state, low_memory, stream_to_disk, stream_failed);
  if (elapsed_us != nullptr) {
    *elapsed_us =
        std::max<int64_t>(0, absl::ToInt64Microseconds(absl::Now() - start));
  }
}

}  // namespace

absl::Status PrepackGraphWeights(absl::Span<const TensorHandle> output_handles,
                                 int num_threads, SharedXnnpackState* state,
                                 bool low_memory,
                                 absl::string_view protected_tensor_name,
                                 bool release_streamed_fc_sources,
                                 XnnpackPrepackStats* stats) {
  if (stats != nullptr) *stats = XnnpackPrepackStats{};
  if (state == nullptr) return absl::OkStatus();
  const bool can_stream = (!low_memory || release_streamed_fc_sources) &&
                          state->CanStreamColdDiskCache();
  if (!can_stream && !low_memory && num_threads <= 1) {
    return absl::OkStatus();
  }
  if (!can_stream && !low_memory) {
    PrepareBlockwiseBf16ScalesParallel(output_handles, num_threads);
    if (state->HasPreloadedDiskCache()) {
      return absl::OkStatus();
    }
  }
  // Under `--low_memory`, even when `HasPreloadedDiskCache()` is true, stream
  // single-FC activation + immediate eviction here: each `RunSinglePrepackTask`
  // hits `FindOrActivateDiskEntryLocked` (0 fresh packing inserts), promotes
  // `prepacked_weight_meta_` for `XnnpackRunner::Create` sentinels, and evicts
  // immediately so peak RAM stays O(1 layer) instead of materializing all
  // layers simultaneously during `XnnpackRunner::Create`.
  const absl::flat_hash_set<const graph::TensorGroup*> external_output_groups =
      CollectExternalOutputGroups(output_handles);

  const bool stream_to_disk = can_stream && state->BeginColdDiskCacheStream();
  if (can_stream && !stream_to_disk) {
    // `CompileOnce` deferred `RegisterSubgraphWeightAliases` because
    // `CanStreamColdDiskCache()` was true. Restore the non-streaming
    // registration and early-exit invariants when opening the stream fails.
    state->RegisterSubgraphWeightAliases(output_handles,
                                         /*skip_unmaterialized=*/low_memory);
    if (!low_memory) {
      if (num_threads <= 1) {
        return absl::OkStatus();
      }
      PrepareBlockwiseBf16ScalesParallel(output_handles, num_threads);
      if (state->HasPreloadedDiskCache()) {
        return absl::OkStatus();
      }
    }
  }
  struct ColdStreamGuard {
    SharedXnnpackState* state = nullptr;
    bool active = false;
    bool commit = false;
    ~ColdStreamGuard() {
      if (active && !commit && state != nullptr) {
        state->AbortColdDiskCacheStream();
      }
    }
  } stream_guard{state, stream_to_disk, false};

  const bool release_sources = stream_to_disk && release_streamed_fc_sources;
  std::optional<BufferUsageStats> usage_stats;
  if (low_memory || release_sources) {
    usage_stats = ScanGraphBufferUsages(output_handles, external_output_groups);
  }

  absl::flat_hash_set<const graph::TensorGroup*> visited;
  absl::flat_hash_set<SharedXnnpackState::PrepackedFcKey> seen_fc_keys;
  std::vector<FcPrepackTask> tasks;
  for (const TensorHandle& out : output_handles) {
    CollectFcPrepackTasks(out.GetRaw(), state, low_memory,
                          /*lock_buffers=*/!low_memory && !stream_to_disk,
                          usage_stats.has_value() ? &*usage_stats : nullptr,
                          /*allow_sentinel_release=*/release_sources,
                          protected_tensor_name, external_output_groups,
                          &visited, &seen_fc_keys, &tasks);
  }
  if (tasks.empty() || (!stream_to_disk && !low_memory && tasks.size() <= 1)) {
    if (stream_to_disk) {
      stream_guard.commit = true;
      (void)state->FinishColdDiskCacheStream();
    }
    return absl::OkStatus();
  }

  if (release_sources) {
    absl::flat_hash_map<absl::string_view, int> name_counts;
    for (const FcPrepackTask& task : tasks) {
      if (!task.weight_name.empty()) {
        ++name_counts[task.weight_name];
      }
    }
    for (FcPrepackTask& task : tasks) {
      if (task.target_fc_op == nullptr) continue;
      if (name_counts[task.weight_name] != 1 ||
          (task.has_bias && task.bias_name.empty())) {
        task.target_fc_op = nullptr;
        continue;
      }
      task.sentinel_buffer = state->GetOrCreateSentinelBuffer(
          task.weight_name,
          ComputeMinPackedBytesForTensorInfo(graph::TensorInformation{
              .type = task.weight_type, .shape = task.weight_shape}));
      if (task.sentinel_buffer == nullptr) {
        task.target_fc_op = nullptr;
        continue;
      }
      if (task.weight_type == Type::kI8 && task.is_blockwise &&
          task.weight_shape.size() == 2 && task.weight_shape[0] > 0) {
        // Blockwise INT8 weights are packed through XNNPACK's symmetric
        // per-channel `qcint8` fallback; a unit-scale per-channel stub
        // matches the cached entry without rebuilding the fallback.
        task.stub_quantization = std::make_shared<PerChannelAffineQuantization>(
            std::vector<float>(static_cast<size_t>(task.weight_shape[0]), 1.0f),
            ZeroPoints{}, /*quantized_dimension=*/0);
      } else {
        task.stub_quantization = MakeStubBlockwiseQuantization(
            task.weight_quantization, /*require_non_empty_scales=*/false);
      }
    }
  }

  state->SetFinalized(false);
  state->SetRecordingPassOrder(false);
  std::atomic<bool> stream_failed{false};

  auto task_elements = [&](size_t idx) -> uint64_t {
    const Shape& s = tasks[idx].weight_shape;
    return s.size() == 2
               ? static_cast<uint64_t>(s[0]) * static_cast<uint64_t>(s[1])
               : 0ULL;
  };

  // Warm up the smallest task per operator configuration shared by 2+ tasks so
  // XNNPACK's `pthread_once` config initializers finish before workers call
  // `xnn_create_runtime_v4` concurrently. Singleton configs (e.g. a lone Q8_0
  // tied `lm_head`) skip single-threaded warmup so they never block the pool
  // or spike peak memory before smaller layer weights are released.
  using ConfigSig = std::tuple<int, int, bool, bool, bool, int>;
  struct ConfigGroup {
    size_t count = 0;
    size_t smallest_idx = 0;
    uint64_t smallest_elems = std::numeric_limits<uint64_t>::max();
  };
  absl::flat_hash_map<ConfigSig, ConfigGroup> config_groups;
  for (size_t i = 0; i < tasks.size(); ++i) {
    const FcPrepackTask& task = tasks[i];
    const ConfigSig sig{static_cast<int>(task.input_type),
                        static_cast<int>(task.weight_type),
                        task.is_blockwise,
                        task.has_bias,
                        task.asymmetric_quantize_inputs,
                        static_cast<int>(task.weights_format)};
    ConfigGroup& grp = config_groups[sig];
    const uint64_t elems = task_elements(i);
    if (grp.count == 0 || elems < grp.smallest_elems) {
      grp.smallest_idx = i;
      grp.smallest_elems = elems;
    }
    ++grp.count;
  }
  const bool timing = std::getenv("LRT_INIT_TIMING") != nullptr;
  const bool record_tasks = timing || stats != nullptr;
  const absl::Time prepack_start =
      record_tasks ? absl::Now() : absl::InfinitePast();
  std::vector<int64_t> task_us(record_tasks ? tasks.size() : 0, 0);
  size_t active_workers = 1;

  std::vector<bool> warmed_mask(tasks.size(), false);
  for (const auto& [sig, grp] : config_groups) {
    if (grp.count >= 2) {
      warmed_mask[grp.smallest_idx] = true;
      RunTimedPrepackTask(
          &tasks[grp.smallest_idx], state, low_memory, stream_to_disk,
          &stream_failed,
          record_tasks ? &task_us[grp.smallest_idx] : nullptr);
      ClearThreadPendingBuffer();
    }
  }
  std::vector<size_t> remaining;
  remaining.reserve(tasks.size());
  for (size_t i = 0; i < tasks.size(); ++i) {
    if (!warmed_mask[i]) {
      remaining.push_back(i);
    }
  }
  if (!remaining.empty()) {
    constexpr uint64_t kLargeMatrixElements = 256ULL << 20;
    std::vector<size_t> large_indices;
    std::vector<size_t> normal_indices;
    normal_indices.reserve(remaining.size());
    for (size_t idx : remaining) {
      if (task_elements(idx) >= kLargeMatrixElements) {
        large_indices.push_back(idx);
      } else {
        normal_indices.push_back(idx);
      }
    }
    pthreadpool_t pool = num_threads > 1 ? GetPrepackThreadpool() : nullptr;
    const size_t pool_threads =
        pool != nullptr ? pthreadpool_get_threads_count(pool) : 1;
    size_t max_threads =
        num_threads <= 1
            ? 1
            : std::min(pool_threads, static_cast<size_t>(num_threads));
#if defined(__APPLE__) && defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
    // Bound concurrent streaming scratch slabs on memory-tight iOS devices so
    // large checkpoints (e.g. Gemma 4 E4B q4_0) preserve Jetsam headroom even
    // when prefill uses all cores.
    if (stream_to_disk && release_sources) {
      max_threads = std::min<size_t>(max_threads, 2);
    }
#endif
    const size_t workers = std::min(remaining.size(), max_threads);
    // On low-core streaming runs (e.g. mobile/iOS), drain normal layer weights
    // before oversized `lm_head` projections so host layer buffers are freed
    // prior to allocating `lm_head`'s CPU fallback and streaming scratch slab.
    // On wide desktop pools, schedule large matrices first to maximize overlap.
    const bool defer_large_tasks = release_sources && workers <= 4;
    if (num_threads <= 1 || workers <= 1) {
      if (defer_large_tasks) {
        for (size_t idx : normal_indices) {
          RunTimedPrepackTask(&tasks[idx], state, low_memory, stream_to_disk,
                              &stream_failed,
                              record_tasks ? &task_us[idx] : nullptr);
        }
        for (size_t idx : large_indices) {
          RunTimedPrepackTask(&tasks[idx], state, low_memory, stream_to_disk,
                              &stream_failed,
                              record_tasks ? &task_us[idx] : nullptr);
        }
      } else {
        for (size_t idx : remaining) {
          RunTimedPrepackTask(&tasks[idx], state, low_memory, stream_to_disk,
                              &stream_failed,
                              record_tasks ? &task_us[idx] : nullptr);
        }
      }
      ClearThreadPendingBuffer();
    } else {
      const size_t block_size = defer_large_tasks ? 4 : 8;
      // Medium matrices (e.g. row blocks of a sharded `lm_head`) each get
      // their own work unit so they pack on different workers instead of
      // being serialized within one block of consecutive tasks.
      constexpr uint64_t kStandaloneMatrixElements = 16ULL << 20;
      std::vector<size_t> standalone_indices;
      std::vector<size_t> small_indices;
      small_indices.reserve(normal_indices.size());
      for (size_t idx : normal_indices) {
        (task_elements(idx) >= kStandaloneMatrixElements ? standalone_indices
                                                         : small_indices)
            .push_back(idx);
      }
      std::vector<std::vector<size_t>> work_units;
      if (!defer_large_tasks) {
        for (size_t idx : large_indices) {
          work_units.push_back({idx});
        }
        for (size_t idx : standalone_indices) {
          work_units.push_back({idx});
        }
      }
      for (size_t base = 0; base < small_indices.size(); base += block_size) {
        const size_t end = std::min(small_indices.size(), base + block_size);
        work_units.emplace_back(small_indices.begin() + base,
                                small_indices.begin() + end);
      }
      if (defer_large_tasks) {
        for (size_t idx : standalone_indices) {
          work_units.push_back({idx});
        }
        for (size_t idx : large_indices) {
          work_units.push_back({idx});
        }
      }

      active_workers = std::min(workers, work_units.size());
      std::atomic<size_t> next_unit{0};
      pthreadpool_parallelize_1d(
          pool,
          [&](size_t worker_id) {
            const ScopedPrepackWorkerGuard guard(static_cast<int>(worker_id));
            while (true) {
              const size_t u =
                  next_unit.fetch_add(1, std::memory_order_relaxed);
              if (u >= work_units.size()) break;
              for (size_t idx : work_units[u]) {
                RunTimedPrepackTask(&tasks[idx], state, low_memory,
                                    stream_to_disk, &stream_failed,
                                    record_tasks ? &task_us[idx] : nullptr);
              }
            }
          },
          active_workers, /*flags=*/0);
    }
  }
  if (record_tasks) {
    const absl::Duration wall = absl::Now() - prepack_start;
    int64_t sum_us = 0;
    int64_t max_us = 0;
    for (int64_t us : task_us) {
      sum_us += us;
      max_us = std::max(max_us, us);
    }
    if (stats != nullptr) {
      stats->tasks = tasks.size();
      stats->workers = active_workers;
      stats->streamed_to_disk = stream_to_disk;
      stats->wall_us = absl::ToInt64Microseconds(wall);
      stats->sum_us = sum_us;
      stats->max_task_us = max_us;
    }
    if (timing) {
      std::vector<std::pair<int64_t, size_t>> ranked;
      ranked.reserve(tasks.size());
      for (size_t i = 0; i < tasks.size(); ++i) {
        ranked.emplace_back(task_us[i], i);
      }
      std::sort(
          ranked.begin(), ranked.end(),
          [](const auto& a, const auto& b) { return a.first > b.first; });
      std::string top3;
      for (size_t k = 0; k < std::min<size_t>(3, ranked.size()); ++k) {
        const size_t idx = ranked[k].second;
        absl::StrAppend(&top3, k ? ", " : "", tasks[idx].weight_name, "=",
                        static_cast<double>(ranked[k].first) / 1000.0, "ms");
      }
      ABSL_LOG(INFO) << "LRT_INIT_TIMING xnn_prepack tasks=" << tasks.size()
                     << " workers=" << active_workers
                     << " stream=" << stream_to_disk
                     << " wall_ms=" << absl::ToDoubleMilliseconds(wall)
                     << " sum_ms=" << (static_cast<double>(sum_us) / 1000.0)
                     << " top3=[" << top3 << "]";
    }
  }
  if (stream_to_disk) {
    // On a write failure, `stream_guard` aborts the stream and deletes its
    // temporary file.
    if (stream_failed.load(std::memory_order_relaxed)) {
      return absl::InternalError(
          "XnnpackRuntimeBackend: failed to write cold streamed weight cache");
    }
    const absl::Time finish_start = absl::Now();
    stream_guard.commit = true;
    const bool finished = state->FinishColdDiskCacheStream();
    const absl::Duration finish_elapsed = absl::Now() - finish_start;
    if (stats != nullptr) {
      stats->streamed_to_disk = true;
      stats->finish_stream_us = absl::ToInt64Microseconds(finish_elapsed);
    }
    if (std::getenv("LRT_INIT_TIMING") != nullptr) {
      ABSL_LOG(INFO) << "LRT_INIT_TIMING xnn_finish_disk_stream wall_ms="
                     << absl::ToDoubleMilliseconds(finish_elapsed);
    }
    if (!finished) {
      return absl::InternalError(
          "XnnpackRuntimeBackend: failed to finish cold streamed weight cache");
    }
  }
  return absl::OkStatus();
}

void EvictPackedGraphWeights(absl::Span<const TensorHandle> output_handles,
                             SharedXnnpackState* state,
                             absl::string_view protected_tensor_name) {
  if (state == nullptr) return;
  const BufferUsageStats usage_stats = ScanGraphBufferUsages(output_handles);
  absl::flat_hash_set<const graph::TensorGroup*> visited;
  for (const TensorHandle& out : output_handles) {
    EvictSubgraphPackedWeights(out.GetRaw(), state, protected_tensor_name,
                               usage_stats, &visited);
  }
}

void DetachCompiledGraphProducers(
    absl::Span<const TensorHandle> output_handles) {
  absl::flat_hash_set<graph::TensorGroup*> visited;
  for (const TensorHandle& out : output_handles) {
    DetachSubgraphProducers(out.GetRaw(), &visited);
  }
}

void SharedXnnpackState::RecordPassOrderLocked(size_t offset) {
  if (recording_pass_order_ && pass_order_seen_.insert(offset).second) {
    pass_entry_order_.push_back(offset);
  }
}

void SharedXnnpackState::PrepareWeightCacheForModel(uint64_t model_hash) {
  absl::MutexLock lock(mu_);
  const uint64_t normalized_hash = model_hash == 0 ? 1ULL : model_hash;
  if (model_hash_ == 0) {
    model_hash_ = normalized_hash;
  }
  if (disk_cache_checked_) return;
  disk_cache_checked_ = true;
  LoadWeightCacheFromDiskLocked(model_hash_, /*use_model_token=*/false);
}

bool SharedXnnpackState::BeginColdDiskCacheStream() {
#if defined(__linux__) || defined(__APPLE__) || defined(_WIN32)
  absl::MutexLock lock(mu_);
  if (weight_cache_path_.empty() || !disk_cache_checked_ ||
      disk_loaded_count_ > 0 || model_hash_ == 0 || cold_stream_ != nullptr ||
      !entry_ptrs_.empty() || !slabs_.empty()) {
    return false;
  }
  auto stream = std::make_shared<ColdDiskStreamState>();
#if defined(__linux__) || defined(__APPLE__)
  if (absl::StrContains(weight_cache_path_, '\0')) return false;
  absl::StatusOr<ValidatedParentDir> dir =
      OpenValidatedParentDir(weight_cache_path_);
  if (!dir.ok()) return false;
  if (!IsSafeExistingCacheTargetPosix(dir->fd, dir->file_name)) {
    ::close(dir->fd);
    return false;
  }
  stream->dir_fd = dir->fd;
  stream->final_name = std::move(dir->file_name);
  stream->tmp_name = absl::StrCat(stream->final_name, ".tmp.",
                                  RandomTempSuffix());
  if (!stream->writer.OpenAt(stream->dir_fd, stream->tmp_name)) return false;
#else
  stream->tmp_path = MakeDiskCacheTempPath(weight_cache_path_);
  if (!stream->writer.Open(stream->tmp_path)) return false;
#endif
  const uint32_t magic = kDiskCacheMagic;
  const uint32_t version = kDiskCacheVersion;
  const uint64_t model_hash = model_hash_;
  const uint64_t zero_count = 0;
  bool ok = stream->writer.Write(&magic, sizeof(magic)) &&
            stream->writer.Write(&version, sizeof(version)) &&
            stream->writer.Write(&model_hash, sizeof(model_hash));
  stream->count_pos = stream->writer.total_written();
  ok = ok && stream->writer.Write(&zero_count, sizeof(zero_count)) &&
       stream->writer.WriteString(XnnpackArchKey()) &&
       stream->writer.WriteString(weight_cache_model_token_);
  if (!ok) {
    stream->writer.Close();
#if defined(__linux__) || defined(__APPLE__)
    ::unlinkat(stream->dir_fd, stream->tmp_name.c_str(), 0);
#else
    std::remove(stream->tmp_path.c_str());
#endif
    return false;
  }
  cold_stream_ = std::move(stream);
  return true;
#else
  return false;
#endif
}

bool SharedXnnpackState::FlushColdStreamEntry(size_t offset,
                                              const std::byte* payload) {
#if defined(__linux__) || defined(__APPLE__) || defined(_WIN32)
  DiskEntryMeta meta;
  std::shared_ptr<ColdDiskStreamState> stream;
  {
    absl::MutexLock lock(mu_);
    stream = cold_stream_;
    if (stream == nullptr || payload == nullptr ||
        offset >= entry_meta_.size() || offset >= entry_ptrs_.size() ||
        entry_ptrs_[offset] != payload) {
      return false;
    }
    meta = entry_meta_[offset];
    if (meta.kernel_hash == 0 || meta.size == 0 ||
        meta.size < meta.min_packed_bytes) {
      return false;
    }
    // Claim `offset` before releasing `mu_`, so a repeated or concurrent flush
    // of the same entry fails the `entry_ptrs_[offset] != payload` check
    // instead of writing a duplicate record, and `FinishColdDiskCacheStream()`
    // waits for this write. The caller may free `payload` once this returns:
    // lookups treat the null entry as a miss (`IsColdStreamedLocked()`) until
    // `FinishColdDiskCacheStream()` reloads it from disk.
    entry_ptrs_[offset] = nullptr;
    ++stream->claimed_count;
  }
  bool ok = false;
  {
    absl::MutexLock write_lock(stream->write_mu);
    // `write_ok` is cleared under `write_mu` when the stream is finished,
    // aborted, or torn down, so nothing is written after `Close()`.
    if (stream->write_ok) {
      static constexpr char kZeroPad[kAlignment] = {};
      bool entry_ok =
          stream->writer.WriteString(meta.weight_name) &&
          stream->writer.WriteString(meta.bias_name) &&
          stream->writer.Write(&meta.seed, sizeof(meta.seed)) &&
          stream->writer.Write(&meta.fingerprint_id,
                               sizeof(meta.fingerprint_id)) &&
          stream->writer.Write(&meta.fingerprint_value,
                               sizeof(meta.fingerprint_value)) &&
          stream->writer.Write(&meta.kernel_hash, sizeof(meta.kernel_hash)) &&
          stream->writer.Write(&meta.bias_hash, sizeof(meta.bias_hash)) &&
          stream->writer.Write(&meta.min_packed_bytes,
                               sizeof(meta.min_packed_bytes)) &&
          stream->writer.Write(&meta.size, sizeof(meta.size));
      if (entry_ok) {
        const size_t pad =
            (kAlignment - (static_cast<size_t>(stream->writer.total_written()) %
                           kAlignment)) %
            kAlignment;
        if (pad > 0) {
          entry_ok = stream->writer.Write(kZeroPad, pad);
        }
      }
      if (entry_ok && meta.size > 0) {
        entry_ok =
            stream->writer.Write(payload, static_cast<size_t>(meta.size));
      }
      stream->write_ok = entry_ok;
      if (stream->write_ok) {
        ++stream->entry_count;
      }
    }
    ok = stream->write_ok;
    ++stream->finished_count;
    stream->flushed_cv.SignalAll();
  }
  return ok;
#else
  (void)offset;
  (void)payload;
  return false;
#endif
}

void SharedXnnpackState::ClearColdStreamIndexLocked() {
  entry_ptrs_.clear();
  slabs_.clear();
  worker_active_slab_.clear();
  entry_meta_.clear();
  pass_entry_order_.clear();
  pass_order_seen_.clear();
  content_to_offset_.clear();
  disk_name_to_offset_.clear();
  ClearKeyOffsetsLocked();
  source_key_to_offset_.clear();
  prepacked_weight_meta_.clear();
  prepacked_sentinels_.clear();
  sentinel_ptrs_.clear();
  known_source_weights_.clear();
  cached_exact_names_.clear();
  cached_fused_component_names_.clear();
  disk_loaded_count_ = 0;
  disk_loaded_bytes_ = 0;
  saved_entries_count_ = 0;
}

bool SharedXnnpackState::FinishColdDiskCacheStream() {
#if defined(__linux__) || defined(__APPLE__) || defined(_WIN32)
  // `mu_` is held throughout, so `BeginColdDiskCacheStream()`, `DeleteCache()`
  // and lookups can't interleave with closing, clearing and reloading. Lock
  // order is `mu_` -> `write_mu`; `FlushColdStreamEntry()` never holds both.
  absl::MutexLock lock(mu_);
  std::shared_ptr<ColdDiskStreamState> stream = std::move(cold_stream_);
  if (stream == nullptr) return true;
  // No entry can be claimed once `cold_stream_` is cleared under `mu_`.
  const bool empty = stream->claimed_count == 0;
  bool ok = false;
  bool write_ok = true;
  // Map the unsynced temporary file right away and `fsync` (POSIX) /
  // `FlushFileBuffers` (Windows) + rename it into place on
  // `disk_sync_thread_`, so the cold start never blocks on flushing hundreds
  // of MB to storage (~1.5 s for Gemma 4 E2B on Linux, ~0.5 s on Windows).
  // The rename still only happens after the data is durable, so a crash can't
  // leave a torn cache under `weight_cache_path_`.
#if defined(_WIN32)
  HANDLE pending_handle = INVALID_HANDLE_VALUE;
#else
  [[maybe_unused]] int pending_fd = -1;
#endif
  {
    absl::MutexLock write_lock(stream->write_mu);
    // Wait until every claimed entry is written (or failed), so none is
    // dropped from the cache file.
    while (stream->finished_count < stream->claimed_count) {
      stream->flushed_cv.Wait(&stream->write_mu);
    }
    write_ok = stream->write_ok;
    ok = stream->write_ok && stream->entry_count > 0;
    if (ok) {
#if defined(__linux__) || defined(__APPLE__)
      pending_fd =
          stream->writer.PatchAndRelease(stream->count_pos, stream->entry_count);
      ok = pending_fd >= 0;
#else
      pending_handle = stream->writer.PatchAndRelease(stream->count_pos,
                                                      stream->entry_count);
      ok = pending_handle != INVALID_HANDLE_VALUE;
#endif
    }
    // No-op after a successful `PatchAndRelease()`; otherwise releases the
    // handle so `std::remove()` below deletes the temporary file right away.
    stream->writer.Close();
    // Fails any `FlushColdStreamEntry()` still waiting on `write_mu`.
    stream->write_ok = false;
  }
  if (!ok) {
#if defined(__linux__) || defined(__APPLE__)
    if (stream->dir_fd >= 0 && !stream->tmp_name.empty()) {
      ::unlinkat(stream->dir_fd, stream->tmp_name.c_str(), 0);
    }
#else
    std::remove(stream->tmp_path.c_str());
#endif
    // Nothing was claimed, so the in-memory index is still complete.
    if (empty && write_ok) {
      return true;
    }
    ClearColdStreamIndexLocked();
    return false;
  }
#if defined(__linux__) || defined(__APPLE__)
  ClearColdStreamIndexLocked();
  LoadWeightCacheFromDiskLocked(model_hash_, /*use_model_token=*/false,
                                /*path=*/{}, pending_fd);
  if (disk_loaded_count_ == 0) {
    ::close(pending_fd);
    ::unlinkat(stream->dir_fd, stream->tmp_name.c_str(), 0);
    return false;
  }
  JoinDiskSyncThreadLocked();
  disk_sync_flush_us_.store(-1, std::memory_order_relaxed);
  disk_sync_succeeded_.store(-1, std::memory_order_relaxed);
  const int dir_fd = std::exchange(stream->dir_fd, -1);
  disk_sync_thread_ = std::thread([this, fd = pending_fd, dir_fd,
                                   tmp_name = stream->tmp_name,
                                   final_name = stream->final_name]() {
    const absl::Time start = absl::Now();
    const bool synced = FsyncFd(fd);
    const bool closed = ::close(fd) == 0;
    const bool renamed =
        synced && closed &&
        IsSafeExistingCacheTargetPosix(dir_fd, final_name) &&
        ::renameat(dir_fd, tmp_name.c_str(), dir_fd, final_name.c_str()) == 0;
    if (!renamed) {
      ::unlinkat(dir_fd, tmp_name.c_str(), 0);
    }
    ::close(dir_fd);
    disk_sync_flush_us_.store(
        std::max<int64_t>(0, absl::ToInt64Microseconds(absl::Now() - start)),
        std::memory_order_relaxed);
    disk_sync_succeeded_.store(renamed ? 1 : 0, std::memory_order_release);
  });
  return true;
#else  // defined(_WIN32)
  ClearColdStreamIndexLocked();
  const std::string final_path = weight_cache_path_;
  // The loader opens the temporary file with `FILE_SHARE_WRITE`, since
  // `pending_handle` still has it open for writing.
  LoadWeightCacheFromDiskLocked(model_hash_, /*use_model_token=*/false,
                                stream->tmp_path);
  if (disk_loaded_count_ == 0) {
    CloseHandle(pending_handle);
    std::remove(stream->tmp_path.c_str());
    // A concurrent writer may already have published a valid cache file.
    LoadWeightCacheFromDiskLocked(model_hash_, /*use_model_token=*/false);
    return disk_loaded_count_ > 0;
  }
  JoinDiskSyncThreadLocked();
  disk_sync_flush_us_.store(-1, std::memory_order_relaxed);
  disk_sync_succeeded_.store(-1, std::memory_order_relaxed);
  // Read on this thread: `std::getenv()` may race with environment updates.
  const bool log_timing = std::getenv("LRT_INIT_TIMING") != nullptr;
  disk_sync_thread_ = std::thread([this, handle = pending_handle,
                                   tmp = stream->tmp_path, dst = final_path,
                                   log_timing]() {
    const absl::Time start = absl::Now();
    const bool flushed = FlushFileBuffers(handle) != 0;
    const bool closed = CloseHandle(handle) != 0;
    // The mapped temporary file can be renamed (every handle to it shares
    // deletion), and `dst` is not mapped by this state (a streamed cold cache
    // only starts when nothing was loaded from disk). If another process maps
    // `dst`, it is renamed aside first, like `SaveWeightCacheIfNeeded()`.
    std::string stale_path;
    const bool renamed =
        flushed && closed &&
        ReplaceDiskCacheFileWin32(tmp, dst, /*allow_rename_aside=*/true,
                                  &stale_path);
    if (!renamed) {
      if (std::remove(tmp.c_str()) != 0) {
        // Still mapped by this state; retried once this thread is joined and
        // the cache is unmapped.
        disk_sync_stale_path_ = tmp;
      }
    } else if (!stale_path.empty() && std::remove(stale_path.c_str()) != 0) {
      // Still mapped by another process; retried once this thread is joined.
      disk_sync_stale_path_ = std::move(stale_path);
    }
    const absl::Duration flush_elapsed = absl::Now() - start;
    disk_sync_flush_us_.store(
        std::max<int64_t>(0, absl::ToInt64Microseconds(flush_elapsed)),
        std::memory_order_relaxed);
    disk_sync_succeeded_.store(renamed ? 1 : 0, std::memory_order_release);
    if (log_timing) {
      ABSL_LOG(INFO) << "LRT_INIT_TIMING xnn_disk_sync flush_ms="
                     << absl::ToDoubleMilliseconds(flush_elapsed)
                     << " renamed=" << renamed;
    }
  });
  return true;
#endif
#else
  return true;
#endif
}

void SharedXnnpackState::AbortColdDiskCacheStream() {
  absl::MutexLock lock(mu_);
  AbortColdDiskCacheStreamLocked();
}

void SharedXnnpackState::AbortColdDiskCacheStreamLocked() {
  std::shared_ptr<ColdDiskStreamState> stream = std::move(cold_stream_);
  if (stream == nullptr) return;
#if defined(__linux__) || defined(__APPLE__) || defined(_WIN32)
  {
    // Waits for an in-flight write; later flushes skip writing (and never read
    // their payload).
    absl::MutexLock write_lock(stream->write_mu);
    stream->write_ok = false;
    stream->writer.Close();
  }
#endif
#if defined(__linux__) || defined(__APPLE__)
  if (stream->dir_fd >= 0 && !stream->tmp_name.empty()) {
    ::unlinkat(stream->dir_fd, stream->tmp_name.c_str(), 0);
  }
#else
  std::remove(stream->tmp_path.c_str());
#endif
  ClearColdStreamIndexLocked();
}

bool SharedXnnpackState::IsColdStreamedLocked(size_t offset) const {
  return offset < entry_ptrs_.size() && entry_ptrs_[offset] == nullptr;
}

const void* SharedXnnpackState::RegisterWeightAlias(
    absl::string_view name, const std::shared_ptr<Buffer>& buffer) {
  if (name.empty() || buffer == nullptr) return nullptr;
  auto locked = buffer->Lock();
  const void* ptr = locked.data();
  if (ptr == nullptr) return nullptr;
  absl::MutexLock lock(mu_);
  AcquireRefcountedAliasLocked(ptr, GetOrCreateCanonicalPtrLocked(name));
  return ptr;
}

void SharedXnnpackState::UnregisterWeightAlias(const void* data_ptr,
                                               const Buffer* /*buffer_owner*/) {
  if (data_ptr == nullptr) return;
  absl::MutexLock lock(mu_);
  if (auto it = alias_ref_counts_.find(data_ptr);
      it != alias_ref_counts_.end()) {
    if (--it->second == 0) {
      alias_ref_counts_.erase(it);
      aliases_.erase(data_ptr);
      uncounted_aliases_.erase(data_ptr);
      constant_fingerprints_.erase(data_ptr);
      InvalidateRawPointerLocked(data_ptr);
    }
  } else {
    aliases_.erase(data_ptr);
    uncounted_aliases_.erase(data_ptr);
    constant_fingerprints_.erase(data_ptr);
    InvalidateRawPointerLocked(data_ptr);
  }
}

void SharedXnnpackState::InvalidateEvictedPointer(const void* data_ptr) {
  if (data_ptr == nullptr) return;
  absl::MutexLock lock(mu_);
  if (canonical_ptr_to_name_.contains(data_ptr) ||
      sentinel_ptrs_.contains(data_ptr) ||
      sentinel_min_packed_bytes_.contains(data_ptr)) {
    return;
  }
  if (!alias_ref_counts_.contains(data_ptr)) {
    aliases_.erase(data_ptr);
    uncounted_aliases_.erase(data_ptr);
  }
  if (!uncounted_aliases_.empty()) {
    for (auto it = uncounted_aliases_.begin();
         it != uncounted_aliases_.end();) {
      auto alias_it = aliases_.find(*it);
      if (alias_it != aliases_.end() && alias_it->second == data_ptr) {
        const void* stale_alias = *it;
        uncounted_aliases_.erase(it++);
        if (!alias_ref_counts_.contains(stale_alias)) {
          aliases_.erase(alias_it);
        }
        constant_fingerprints_.erase(stale_alias);
        InvalidateRawPointerLocked(stale_alias);
      } else {
        ++it;
      }
    }
  }
  constant_fingerprints_.erase(data_ptr);
  InvalidateRawPointerLocked(data_ptr);
}

std::shared_ptr<Buffer> SharedXnnpackState::GetOrCreateSentinelBuffer(
    absl::string_view name, uint64_t min_packed_bytes) {
  if (name.empty() || min_packed_bytes == 0) return nullptr;
  absl::MutexLock lock(mu_);
  std::shared_ptr<Buffer>& buf = sentinel_buffers_[name];
  if (buf == nullptr) {
    buf = OwningCpuBuffer::Allocate<Type::kI8>(1);
  }
  if (buf != nullptr) {
    allocated_sentinel_buffers_.insert(buf.get());
    LockedBufferSpan<const std::byte> locked = buf->Lock();
    auto [it, inserted] =
        sentinel_min_packed_bytes_.try_emplace(locked.data(), min_packed_bytes);
    if (!inserted) {
      it->second = std::max(it->second, min_packed_bytes);
    }
  }
  return buf;
}

void SharedXnnpackState::RegisterSubgraphWeightAliases(
    absl::Span<const TensorHandle> output_handles, bool skip_unmaterialized,
    bool clear_existing) {
  absl::flat_hash_set<WeightIdentity> known_source_weights;
  {
    absl::MutexLock lock(mu_);
    known_source_weights = known_source_weights_;
  }
  absl::flat_hash_set<const graph::TensorGroup*> visited;
  std::vector<AliasedWeight> weight_ptrs;
  for (const TensorHandle& out : output_handles) {
    CollectSubgraphWeightPointers(out.GetRaw(), known_source_weights,
                                  skip_unmaterialized, &visited, &weight_ptrs);
  }
  absl::MutexLock lock(mu_);
  if (clear_existing) {
    aliases_.clear();
    uncounted_aliases_.clear();
    alias_ref_counts_.clear();
  }
  for (const auto& [name, ptr] : weight_ptrs) {
    uncounted_aliases_.erase(ptr);
    aliases_[ptr] = GetOrCreateCanonicalPtrLocked(name);
  }
}

const void* SharedXnnpackState::GetOrCreateCanonicalPtrLocked(
    absl::string_view name) {
  auto it = canonical_name_ptrs_.find(name);
  if (it != canonical_name_ptrs_.end()) {
    return it->second;
  }
  canonical_sentinels_.push_back(0);
  const void* canonical_ptr = &canonical_sentinels_.back();
  canonical_name_ptrs_.emplace(std::string(name), canonical_ptr);
  canonical_ptr_to_name_.emplace(canonical_ptr, std::string(name));
  return canonical_ptr;
}

std::string SharedXnnpackState::CanonicalNameLocked(const void* ptr) const {
  if (ptr == nullptr) return "";
  auto it = canonical_ptr_to_name_.find(ResolveAliasLocked(ptr));
  return it != canonical_ptr_to_name_.end() ? it->second : "";
}

void SharedXnnpackState::RecordCachedWeightNameLocked(absl::string_view name,
                                                      bool is_preloaded) {
  if (name.empty()) return;
  cached_exact_names_.emplace(name);
  if (is_preloaded) {
    preloaded_exact_names_.emplace(name);
  }
  if (absl::StrContains(name, '+')) {
    for (absl::string_view part : absl::StrSplit(name, '+')) {
      if (!part.empty() &&
          !transformer_blocks_internal::IsZeroPaddingComponent(part)) {
        cached_fused_component_names_.emplace(part);
        if (is_preloaded) {
          preloaded_fused_component_names_.emplace(part);
        }
      }
    }
  }
}

void SharedXnnpackState::PreloadWeightCache() {
  if (weight_cache_path_.empty() || weight_cache_model_token_.empty()) {
    return;
  }
  // Initialize XNNPACK before loading the v6 disk cache so
  // `xnn_check_fingerprint()` does not fail with `xnn_status_uninitialized` on
  // fresh-process warm starts.
  if (!EnsureInitialized().ok()) return;
  absl::MutexLock lock(mu_);
  if (disk_cache_checked_) {
    return;
  }
  disk_cache_checked_ = true;
  LoadWeightCacheFromDiskLocked(/*expected_model_hash=*/0,
                                /*use_model_token=*/true);
}

bool SharedXnnpackState::HasPreloadedWeight(absl::string_view name) const {
  if (!allow_preloaded_stubs_ || name.empty()) return false;
  absl::MutexLock lock(mu_);
  if (stubs_disabled_) return false;
  if (preloaded_exact_names_.contains(name)) return true;
  return allow_preloaded_fused_stubs_ &&
         preloaded_fused_component_names_.contains(name);
}

bool SharedXnnpackState::HasCachedWeightExact(absl::string_view name) const {
  if (name.empty()) return false;
  absl::MutexLock lock(mu_);
  // See `ContainsKernel()`: no cached weights while a cold stream is open.
  return cold_stream_ == nullptr && cached_exact_names_.contains(name);
}

bool SharedXnnpackState::HasCachedFusedComponent(absl::string_view name) const {
  if (name.empty()) return false;
  absl::MutexLock lock(mu_);
  return cold_stream_ == nullptr &&
         cached_fused_component_names_.contains(name);
}

bool SharedXnnpackState::AttachSentinelsForCachedWeights(
    absl::Span<const TensorHandle> output_handles,
    absl::Span<const TensorHandle> input_handles, bool allow_sentinels) {
  absl::flat_hash_set<const graph::TensorGroup*> external_inputs;
  external_inputs.reserve(input_handles.size());
  for (const TensorHandle& in : input_handles) {
    if (in.GetStatus().ok() && in.GetRaw().group != nullptr) {
      external_inputs.insert(in.GetRaw().group.get());
    }
  }
  absl::flat_hash_set<const graph::TensorGroup*> scan_visited;
  absl::flat_hash_set<const graph::TensorGroup*> non_fc_weight_groups;
  absl::flat_hash_set<const graph::TensorGroup*> visited;
  // Without sentinels, any remaining bufferless leaf weight fails the check.
  const absl::flat_hash_set<std::string> no_names;
  absl::MutexLock lock(mu_);
  for (const TensorHandle& out : output_handles) {
    CollectNonFcLeafUses(out.GetRaw(), /*is_external_output=*/true,
                         external_inputs, allocated_sentinel_buffers_,
                         &scan_visited, &non_fc_weight_groups);
  }
  // No sentinels while a cold stream is open (see `ContainsKernel()`).
  const absl::flat_hash_set<std::string>& names =
      allow_sentinels && cold_stream_ == nullptr ? cached_exact_names_
                                                 : no_names;
  for (const TensorHandle& out : output_handles) {
    if (!AttachSubgraphSentinels(
            out.GetRaw(), external_inputs, non_fc_weight_groups, &visited,
            names, &sentinel_buffers_, &allocated_sentinel_buffers_,
            &pending_sentinel_slots_, &sentinel_min_packed_bytes_)) {
      RollbackAttachedSentinelsLocked();
      return false;
    }
  }
  return true;
}

bool SharedXnnpackState::IsAllocatedSentinelBuffer(const Buffer* buffer) const {
  if (buffer == nullptr) return false;
  absl::MutexLock lock(mu_);
  return allocated_sentinel_buffers_.contains(buffer);
}

void SharedXnnpackState::ReplaceCachedWarmFcWeightsWithSentinels(
    absl::Span<const TensorHandle> output_handles,
    absl::Span<const TensorHandle> input_handles) {
  absl::flat_hash_set<const graph::TensorGroup*> external_inputs;
  external_inputs.reserve(input_handles.size());
  for (const TensorHandle& in : input_handles) {
    if (in.GetStatus().ok() && in.GetRaw().group != nullptr) {
      external_inputs.insert(in.GetRaw().group.get());
    }
  }
  absl::flat_hash_set<const Buffer*> existing_sentinels;
  absl::flat_hash_set<std::string> cached_names;
  {
    absl::MutexLock lock(mu_);
    if (cold_stream_ != nullptr || disk_loaded_count_ == 0 ||
        cached_exact_names_.empty()) {
      return;
    }
    existing_sentinels = allocated_sentinel_buffers_;
    cached_names = cached_exact_names_;
  }
  absl::flat_hash_set<const graph::TensorGroup*> scan_visited;
  absl::flat_hash_set<const graph::TensorGroup*> non_fc_weight_groups;
  for (const TensorHandle& out : output_handles) {
    CollectNonFcLeafUses(out.GetRaw(), /*is_external_output=*/true,
                         external_inputs, existing_sentinels, &scan_visited,
                         &non_fc_weight_groups);
  }

  struct Replacement {
    graph::Operation* fc_op = nullptr;
    TensorHandle sentinel_handle = TensorHandle::Invalid();
  };
  std::vector<Replacement> replacements;
  absl::flat_hash_set<const graph::TensorGroup*> visited;
  for (const TensorHandle& out : output_handles) {
    VisitSubgraphPostOrder(
        out.GetRaw(), &visited, [&](const graph::TensorGroup* group) {
          const std::shared_ptr<graph::Operation>& op = group->producer;
          if (op == nullptr || !op->As<graph::FullyConnectedOperation>().ok() ||
              op->inputs.size() < 2 || group->tensor_infos.empty()) {
            return true;
          }
          const graph::Tensor& in_t = op->inputs[0];
          const graph::Tensor& w_t = op->inputs[1];
          if (w_t.group == nullptr || w_t.group->producer != nullptr ||
              w_t.group->tensor_infos.size() != 1 ||
              external_inputs.contains(w_t.group.get()) ||
              non_fc_weight_groups.contains(w_t.group.get())) {
            return true;
          }
          auto in_info = graph::GetInfo(in_t);
          auto w_info = graph::GetInfo(w_t);
          const graph::TensorInformation& out_info = group->tensor_infos[0];
          if (!in_info.ok() || !w_info.ok() || w_info->buffer == nullptr ||
              existing_sentinels.contains(w_info->buffer.get()) ||
              w_info->name.empty() || !cached_names.contains(w_info->name) ||
              in_info->type != Type::kFP32 || out_info.type != Type::kFP32 ||
              in_info->quantization != nullptr ||
              out_info.quantization != nullptr || w_info->shape.size() != 2 ||
              w_info->shape[0] <= 0 || w_info->shape[1] <= 0 ||
              (w_info->shape[0] == 1 && w_info->shape[1] == 1) ||
              w_info->type == Type::kFP16 || w_info->type == Type::kBF16) {
            return true;
          }
          if (op->inputs.size() > 2) {
            const graph::Tensor& bias = op->inputs[2];
            if (bias.group == nullptr || bias.group->producer != nullptr ||
                external_inputs.contains(bias.group.get())) {
              return true;
            }
            auto b_info = graph::GetInfo(bias);
            if (!b_info.ok() || b_info->buffer == nullptr ||
                existing_sentinels.contains(b_info->buffer.get()) ||
                b_info->name.empty()) {
              return true;
            }
          }
          std::shared_ptr<Quantization> stub_q = w_info->quantization;
          if (w_info->quantization != nullptr) {
            if (auto bwq = w_info->quantization->As<BlockwiseQuantization>();
                bwq.ok()) {
              if (w_info->type == Type::kU4 && !bwq->IsMaterialized() &&
                  bwq->HasIntegerZeroPoints()) {
                return true;
              }
              stub_q = MakeStubBlockwiseQuantization(
                  w_info->quantization, /*require_non_empty_scales=*/false);
              if (stub_q == nullptr) return true;
            } else if (auto pcq = w_info->quantization
                                      ->As<PerChannelAffineQuantization>();
                       pcq.ok()) {
              if (!pcq->zero_points.IsSymmetric()) return true;
            } else {
              return true;
            }
          }
          const uint64_t min_packed_bytes =
              ComputeMinPackedBytesForTensorInfo(*w_info);
          if (min_packed_bytes == 0) return true;
          std::shared_ptr<Buffer> sentinel_buf =
              GetOrCreateSentinelBuffer(w_info->name, min_packed_bytes);
          if (sentinel_buf == nullptr) return true;
          TensorHandle sentinel_handle(
              TensorInit{.name = w_info->name,
                         .type = w_info->type,
                         .shape = w_info->shape,
                         .buffer = std::move(sentinel_buf),
                         .quantization = std::move(stub_q)});
          if (!sentinel_handle.GetStatus().ok()) return true;
          replacements.push_back(
              Replacement{.fc_op = op.get(),
                          .sentinel_handle = std::move(sentinel_handle)});
          return true;
        });
  }
  for (Replacement& r : replacements) {
    r.fc_op->inputs[1] = r.sentinel_handle.GetRaw();
  }
}

void SharedXnnpackState::ClearCompilePassTracking() {
  absl::MutexLock lock(mu_);
  sentinel_min_packed_bytes_.clear();
  pending_sentinel_slots_.clear();
  sentinel_miss_ = false;
  cache_insert_rejected_ = false;
}

void SharedXnnpackState::RollbackAttachedSentinelsLocked() {
  for (const auto& [weak_group, idx] : pending_sentinel_slots_) {
    if (std::shared_ptr<graph::TensorGroup> group = weak_group.lock();
        group != nullptr && idx < group->tensor_infos.size()) {
      std::shared_ptr<Buffer>& buf = group->tensor_infos[idx].buffer;
      if (buf != nullptr && allocated_sentinel_buffers_.contains(buf.get())) {
        buf.reset();
      }
    }
  }
  pending_sentinel_slots_.clear();
}

void SharedXnnpackState::RollbackAttachedSentinels() {
  absl::MutexLock lock(mu_);
  RollbackAttachedSentinelsLocked();
}

void SharedXnnpackState::CommitAttachedSentinels() {
  absl::MutexLock lock(mu_);
  pending_sentinel_slots_.clear();
}

bool SharedXnnpackState::ConsumeSentinelMiss() {
  absl::MutexLock lock(mu_);
  const bool missed = sentinel_miss_;
  sentinel_miss_ = false;
  return missed;
}

void SharedXnnpackState::SetAllowCacheInserts(bool allow) {
  absl::MutexLock lock(mu_);
  allow_cache_inserts_ = allow;
}

bool SharedXnnpackState::ConsumeCacheInsertRejected() {
  absl::MutexLock lock(mu_);
  const bool rejected = cache_insert_rejected_;
  cache_insert_rejected_ = false;
  return rejected;
}

void SharedXnnpackState::DisableWeightStubs() {
  {
    absl::MutexLock lock(mu_);
    RollbackAttachedSentinelsLocked();
    stubs_disabled_ = true;
    preloaded_exact_names_.clear();
    preloaded_fused_component_names_.clear();
    sentinel_min_packed_bytes_.clear();
    sentinel_miss_ = false;
  }
  cached_weight_stubs_.clear();
  cached_fused_component_stubs_.clear();
}

bool SharedXnnpackState::weight_stubs_disabled() const {
  absl::MutexLock lock(mu_);
  return stubs_disabled_;
}

bool SharedXnnpackState::WriteDiskEntry(std::ostream& stream,
                                        const DiskEntryMeta& meta,
                                        const std::byte* payload) {
  static constexpr char kZeroPad[kAlignment] = {};
  WriteDiskCacheString(stream, meta.weight_name);
  WriteDiskCacheString(stream, meta.bias_name);
  stream.write(reinterpret_cast<const char*>(&meta.seed), sizeof(meta.seed));
  stream.write(reinterpret_cast<const char*>(&meta.fingerprint_id),
               sizeof(meta.fingerprint_id));
  stream.write(reinterpret_cast<const char*>(&meta.fingerprint_value),
               sizeof(meta.fingerprint_value));
  stream.write(reinterpret_cast<const char*>(&meta.kernel_hash),
               sizeof(meta.kernel_hash));
  stream.write(reinterpret_cast<const char*>(&meta.bias_hash),
               sizeof(meta.bias_hash));
  stream.write(reinterpret_cast<const char*>(&meta.min_packed_bytes),
               sizeof(meta.min_packed_bytes));
  stream.write(reinterpret_cast<const char*>(&meta.size), sizeof(meta.size));
  const std::streamoff pos = stream.tellp();
  if (!stream || pos < 0) return false;
  const size_t pad =
      (kAlignment - (static_cast<size_t>(pos) % kAlignment)) % kAlignment;
  if (pad > 0) {
    stream.write(kZeroPad, static_cast<std::streamsize>(pad));
  }
  if (meta.size > 0) {
    stream.write(reinterpret_cast<const char*>(payload),
                 static_cast<std::streamsize>(meta.size));
  }
  return stream.good();
}
void SharedXnnpackState::SaveWeightCacheIfNeeded() {
  absl::MutexLock lock(mu_);
  // An open cold stream owns the cache file; `FinishColdDiskCacheStream()`
  // installs it.
  if (cold_stream_ != nullptr || weight_cache_path_.empty() ||
      entry_ptrs_.size() <= saved_entries_count_ ||
      entry_meta_.size() != entry_ptrs_.size()) {
    return;
  }
  auto is_persistable = [](const std::vector<std::byte*>& ptrs,
                           const std::vector<DiskEntryMeta>& metas,
                           size_t idx) {
    if (idx >= ptrs.size() || ptrs[idx] == nullptr) return false;
    const DiskEntryMeta& meta = metas[idx];
    return meta.kernel_hash != 0 && meta.size > 0 &&
           meta.size >= meta.min_packed_bytes;
  };
  bool has_new_persistable = false;
  for (size_t i = saved_entries_count_; i < entry_ptrs_.size(); ++i) {
    if (is_persistable(entry_ptrs_, entry_meta_, i)) {
      has_new_persistable = true;
      break;
    }
  }
  if (!has_new_persistable) {
    saved_entries_count_ = entry_ptrs_.size();
    return;
  }

  std::vector<size_t> write_order;
  write_order.reserve(entry_ptrs_.size());
  for (size_t idx : pass_entry_order_) {
    if (is_persistable(entry_ptrs_, entry_meta_, idx)) {
      write_order.push_back(idx);
    }
  }
  for (size_t i = 0; i < entry_ptrs_.size(); ++i) {
    if (!pass_order_seen_.contains(i) &&
        is_persistable(entry_ptrs_, entry_meta_, i)) {
      write_order.push_back(i);
    }
  }
  if (write_order.empty()) {
    saved_entries_count_ = entry_ptrs_.size();
    return;
  }
  // A streamed cold cache may still be syncing / renaming into
  // `weight_cache_path_`; finish it first so it can't overwrite this save.
  const absl::Time save_start = absl::Now();
  struct SaveTimeGuard {
    int64_t* target;
    absl::Time start;
    ~SaveTimeGuard() {
      *target +=
          std::max<int64_t>(0, absl::ToInt64Microseconds(absl::Now() - start));
    }
  } save_time_guard{&disk_save_us_, save_start};
  JoinDiskSyncThreadLocked();
  const absl::Duration join_elapsed = absl::Now() - save_start;
  disk_save_join_us_ +=
      std::max<int64_t>(0, absl::ToInt64Microseconds(join_elapsed));
  if (std::getenv("LRT_INIT_TIMING") != nullptr) {
    ABSL_LOG(INFO) << "LRT_INIT_TIMING xnn_save entries=" << write_order.size()
                   << " join_ms=" << absl::ToDoubleMilliseconds(join_elapsed);
  }

  // Always write to a unique temporary file and atomically replace
  // `weight_cache_path_` rather than mutating a file that may be
  // memory-mapped by `disk_mmap_ptr_`.
#if defined(__linux__) || defined(__APPLE__)
  if (absl::StrContains(weight_cache_path_, '\0')) return;
  absl::StatusOr<ValidatedParentDir> dir =
      OpenValidatedParentDir(weight_cache_path_);
  if (!dir.ok()) return;
  const absl::Cleanup close_dir = [dir_fd = dir->fd] { ::close(dir_fd); };
  if (!IsSafeExistingCacheTargetPosix(dir->fd, dir->file_name)) return;
  const std::string tmp_name =
      absl::StrCat(dir->file_name, ".tmp.", RandomTempSuffix());
  // Create the temp file exclusively and without following symlinks relative to
  // the validated parent directory descriptor.
  const int tmp_fd =
      ::openat(dir->fd, tmp_name.c_str(),
               O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
  if (tmp_fd < 0) return;
  FdOutputStreamBuf out_buf(tmp_fd);
  std::ostream out(&out_buf);
#else
  const std::string tmp_path = MakeDiskCacheTempPath(weight_cache_path_);
  std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
  if (!out) return;
#endif
  bool ok =
      WriteDiskCacheHeader(out, kDiskCacheMagic, kDiskCacheVersion, model_hash_,
                           static_cast<uint64_t>(write_order.size()),
                           XnnpackArchKey(), weight_cache_model_token_);
  for (size_t idx : write_order) {
    if (!ok) break;
    ok = WriteDiskEntry(out, entry_meta_[idx], entry_ptrs_[idx]);
  }
  out.flush();
  ok = ok && out.good();
#if defined(__linux__) || defined(__APPLE__)
  ok = out_buf.Close() && ok;
#else
  out.close();
#endif
  if (!ok) {
#if defined(__linux__) || defined(__APPLE__)
    ::unlinkat(dir->fd, tmp_name.c_str(), 0);
#else
    std::remove(tmp_path.c_str());
#endif
    return;
  }
#if defined(_WIN32)
  std::string stale_path;
  const bool replaced = ReplaceDiskCacheFileWin32(
      tmp_path, weight_cache_path_,
      /*allow_rename_aside=*/disk_mmap_ptr_ != nullptr, &stale_path);
  if (replaced) {
    if (!stale_path.empty()) {
      stale_disk_cache_paths_.push_back(std::move(stale_path));
    }
    saved_entries_count_ = entry_ptrs_.size();
    disk_saved_entries_ += write_order.size();
  } else {
    std::remove(tmp_path.c_str());
  }
#elif defined(__linux__) || defined(__APPLE__)
  if (IsSafeExistingCacheTargetPosix(dir->fd, dir->file_name) &&
      ::renameat(dir->fd, tmp_name.c_str(), dir->fd,
                 dir->file_name.c_str()) == 0) {
    saved_entries_count_ = entry_ptrs_.size();
    disk_saved_entries_ += write_order.size();
  } else {
    ::unlinkat(dir->fd, tmp_name.c_str(), 0);
  }
#else
  if (std::rename(tmp_path.c_str(), weight_cache_path_.c_str()) == 0) {
    saved_entries_count_ = entry_ptrs_.size();
    disk_saved_entries_ += write_order.size();
  } else {
    std::remove(tmp_path.c_str());
  }
#endif
}

void SharedXnnpackState::JoinDiskSyncThreadLocked() {
#if defined(__linux__) || defined(__APPLE__) || defined(_WIN32)
  if (disk_sync_thread_.joinable()) {
    disk_sync_thread_.join();
  }
#endif
#if defined(_WIN32)
  // `disk_sync_thread_`, which writes it, was joined above.
  if (disk_sync_stale_path_.empty()) return;
  if (std::remove(disk_sync_stale_path_.c_str()) != 0) {
    stale_disk_cache_paths_.push_back(std::move(disk_sync_stale_path_));
  }
  disk_sync_stale_path_.clear();
#endif
}

void SharedXnnpackState::UnmapDiskCacheLocked() {
#if defined(__linux__) || defined(__APPLE__) || defined(_WIN32)
  if (disk_prefetch_thread_.joinable()) {
    disk_prefetch_thread_.join();
  }
  if (disk_mmap_ptr_ != nullptr && disk_mmap_size_ > 0) {
#if defined(_WIN32)
    (void)UnmapViewOfFile(disk_mmap_ptr_);
#else
    (void)munmap(disk_mmap_ptr_, disk_mmap_size_);
#endif
  }
#endif
  disk_mmap_ptr_ = nullptr;
  disk_mmap_size_ = 0;
#if defined(_WIN32)
  for (const std::string& stale_path : stale_disk_cache_paths_) {
    std::remove(stale_path.c_str());
  }
  stale_disk_cache_paths_.clear();
#endif
}

void SharedXnnpackState::InvalidateLoadedDiskCacheLocked() {
  entry_ptrs_.clear();
  slabs_.clear();
  worker_active_slab_.clear();
  UnmapDiskCacheLocked();
  entry_meta_.clear();
  pass_entry_order_.clear();
  pass_order_seen_.clear();
  content_to_offset_.clear();
  disk_name_to_offset_.clear();
  ClearKeyOffsetsLocked();
  source_key_to_offset_.clear();
  known_source_weights_.clear();
  pending_fc_by_thread_.clear();
  prepacked_weight_meta_.clear();
  prepacked_sentinels_.clear();
  sentinel_ptrs_.clear();
  disk_loaded_count_ = 0;
  disk_loaded_bytes_ = 0;
  saved_entries_count_ = 0;
}

void SharedXnnpackState::LoadWeightCacheFromDiskLocked(
    uint64_t expected_model_hash, bool use_model_token,
    absl::string_view path, int pinned_fd) {
  if (weight_cache_path_.empty()) return;
  const absl::Time start = absl::Now();
  LoadWeightCacheEntriesFromDiskLocked(expected_model_hash, use_model_token,
                                       path, pinned_fd);
  if (disk_loaded_count_ == 0) return;
  uint64_t total_bytes = 0;
  for (size_t i = 0; i < entry_meta_.size(); ++i) {
    const DiskEntryMeta& meta = entry_meta_[i];
    total_bytes += meta.size;
    if (meta.weight_name.empty()) continue;
    // Entries with an unnamed bias (`bias_hash != 0` with empty `bias_name`)
    // must not be indexed under `DiskNameKey` (which uses empty `bias_name`
    // for absent bias) or advertised as stub-resolvable by name.
    if (meta.bias_hash != 0 && meta.bias_name.empty()) continue;
    disk_name_to_offset_.try_emplace(
        DiskNameKey{meta.seed, meta.weight_name, meta.bias_name,
                    meta.fingerprint_id},
        i);
    RecordCachedWeightNameLocked(meta.weight_name, use_model_token);
  }
  const absl::Duration load_elapsed = absl::Now() - start;
  disk_loaded_bytes_ = total_bytes;
  disk_load_us_ += absl::ToInt64Microseconds(load_elapsed);
  disk_preloaded_ = disk_preloaded_ || use_model_token;
  ABSL_LOG(INFO) << "XNNPACK weight cache loaded " << disk_loaded_count_
                 << " entries (" << static_cast<double>(total_bytes) / (1 << 20)
                 << " MB) from '" << weight_cache_path_ << "' in "
                 << absl::ToDoubleMilliseconds(load_elapsed)
                 << " ms (preloaded=" << use_model_token << ")";
}

void SharedXnnpackState::LoadWeightCacheEntriesFromDiskLocked(
    uint64_t expected_model_hash, bool use_model_token,
    absl::string_view path, int pinned_fd) {
  const std::string load_path =
      path.empty() ? weight_cache_path_ : std::string(path);
  // Fixed-size header and per-entry metadata; v5 additionally stores
  // length-prefixed strings (architecture key and model token after the header,
  // weight and bias names before each entry's metadata).
  constexpr size_t kHeaderBytes =
      sizeof(uint32_t) * 2 + sizeof(uint64_t) * 2;  // 24 bytes.
  constexpr size_t kEntryMetaBytes =
      sizeof(uint32_t) * 3 + sizeof(uint64_t) * 4;  // 44 bytes.
  const auto header_matches =
      [&](uint32_t magic, uint32_t version, uint64_t file_model_hash,
          absl::string_view file_arch_key, absl::string_view file_model_token) {
        if (magic != kDiskCacheMagic || version != kDiskCacheVersion ||
            file_arch_key != XnnpackArchKey()) {
          return false;
        }
        if (use_model_token) {
          return !file_model_token.empty() &&
                 file_model_token == weight_cache_model_token_;
        }
        return file_model_hash == expected_model_hash;
      };
#if defined(__linux__) || defined(__APPLE__) || defined(_WIN32)
  void* mapped = nullptr;
  size_t file_size = 0;
#if defined(_WIN32)
  (void)pinned_fd;
  // A streamed cold cache maps its temporary file while the writer still
  // holds it open for writing (`FinishColdDiskCacheStream()`).
  const DWORD share_mode = FILE_SHARE_READ | FILE_SHARE_DELETE |
                           (path.empty() ? 0 : FILE_SHARE_WRITE);
  HANDLE file = CreateFileA(load_path.c_str(), GENERIC_READ, share_mode,
                            /*lpSecurityAttributes=*/nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL, /*hTemplateFile=*/nullptr);
  if (file == INVALID_HANDLE_VALUE) return;
  LARGE_INTEGER win_size{};
  if (!GetFileSizeEx(file, &win_size) ||
      win_size.QuadPart <= static_cast<LONGLONG>(kHeaderBytes) ||
      static_cast<uint64_t>(win_size.QuadPart) >
          static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
    CloseHandle(file);
    return;
  }
  file_size = static_cast<size_t>(win_size.QuadPart);
  HANDLE mapping =
      CreateFileMappingA(file, /*lpFileMappingAttributes=*/nullptr,
                         PAGE_READONLY, /*dwMaximumSizeHigh=*/0,
                         /*dwMaximumSizeLow=*/0, /*lpName=*/nullptr);
  CloseHandle(file);
  if (mapping == nullptr) return;
  mapped = MapViewOfFile(mapping, FILE_MAP_READ, /*dwFileOffsetHigh=*/0,
                         /*dwFileOffsetLow=*/0, /*dwNumberOfBytesToMap=*/0);
  CloseHandle(mapping);
  if (mapped == nullptr) return;
  const auto unmap_local = [](void* ptr, size_t /*sz*/) {
    (void)UnmapViewOfFile(ptr);
  };
#else
  int fd = -1;
  bool owns_fd = false;
  if (pinned_fd >= 0) {
    fd = pinned_fd;
  } else {
    if (absl::StrContains(load_path, '\0')) return;
    absl::StatusOr<ValidatedParentDir> dir = OpenValidatedParentDir(load_path);
    if (!dir.ok()) return;
    const absl::Cleanup close_dir = [dir_fd = dir->fd] { ::close(dir_fd); };
    absl::StatusOr<int> fd_or =
        OpenValidatedCacheFileForRead(dir->fd, dir->file_name, load_path);
    if (!fd_or.ok()) return;
    fd = *fd_or;
    owns_fd = true;
  }
  absl::Cleanup close_fd = [fd, owns_fd] {
    if (owns_fd) ::close(fd);
  };
  struct stat st{};
  if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
      st.st_size <= static_cast<off_t>(kHeaderBytes) ||
      static_cast<uint64_t>(st.st_size) >
          static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
    return;
  }
  file_size = static_cast<size_t>(st.st_size);
  mapped = mmap(nullptr, file_size, PROT_READ, MAP_SHARED, fd, 0);
  std::move(close_fd).Invoke();
  if (mapped == MAP_FAILED) return;
  const auto unmap_local = [](void* ptr, size_t sz) { (void)munmap(ptr, sz); };
#endif

  auto* base = static_cast<std::byte*>(mapped);
  uint32_t magic = 0;
  uint32_t version = 0;
  uint64_t file_model_hash = 0;
  uint64_t count = 0;
  std::memcpy(&magic, base, 4);
  std::memcpy(&version, base + 4, 4);
  std::memcpy(&file_model_hash, base + 8, 8);
  std::memcpy(&count, base + 16, 8);
  const uint64_t max_possible_entries =
      static_cast<uint64_t>((file_size - kHeaderBytes) / kEntryMetaBytes);
  size_t pos = kHeaderBytes;
  std::string file_arch_key;
  std::string file_model_token;
  if (count == 0 || count > 1000000ULL || count > max_possible_entries ||
      !ReadDiskCacheString(base, file_size, &pos, &file_arch_key) ||
      !ReadDiskCacheString(base, file_size, &pos, &file_model_token) ||
      !header_matches(magic, version, file_model_hash, file_arch_key,
                      file_model_token)) {
    unmap_local(mapped, file_size);
    return;
  }
  disk_mmap_ptr_ = mapped;
  disk_mmap_size_ = file_size;

  std::vector<std::byte*> loaded_ptrs;
  std::vector<DiskEntryMeta> loaded_meta;
  absl::flat_hash_map<DiskLookupKey, size_t> content_map;
  loaded_ptrs.reserve(static_cast<size_t>(count));
  loaded_meta.reserve(static_cast<size_t>(count));
  content_map.reserve(static_cast<size_t>(count));
  absl::flat_hash_set<uint64_t> checked_fingerprints;
  for (uint64_t i = 0; i < count; ++i) {
    DiskEntryMeta meta{};
    if (!ReadDiskCacheString(base, file_size, &pos, &meta.weight_name) ||
        !ReadDiskCacheString(base, file_size, &pos, &meta.bias_name) ||
        file_size - pos < kEntryMetaBytes) {
      InvalidateLoadedDiskCacheLocked();
      return;
    }
    std::memcpy(&meta.seed, base + pos, 4);
    std::memcpy(&meta.fingerprint_id, base + pos + 4, 4);
    std::memcpy(&meta.fingerprint_value, base + pos + 8, 4);
    std::memcpy(&meta.kernel_hash, base + pos + 12, 8);
    std::memcpy(&meta.bias_hash, base + pos + 20, 8);
    std::memcpy(&meta.min_packed_bytes, base + pos + 28, 8);
    std::memcpy(&meta.size, base + pos + 36, 8);
    pos += kEntryMetaBytes;
    if (HasCheckableXnnpackFingerprint(meta.fingerprint_id)) {
      const uint64_t fp_key =
          (static_cast<uint64_t>(meta.fingerprint_id) << 32) |
          meta.fingerprint_value;
      if (checked_fingerprints.insert(fp_key).second &&
          xnn_check_fingerprint(
              xnn_fingerprint{meta.fingerprint_id, meta.fingerprint_value}) !=
              xnn_status_success) {
        InvalidateLoadedDiskCacheLocked();
        return;
      }
    }
    const size_t pad = (kAlignment - (pos % kAlignment)) % kAlignment;
    if (pad > file_size - pos) {
      InvalidateLoadedDiskCacheLocked();
      return;
    }
    pos += pad;
    if (meta.kernel_hash == 0 || meta.size == 0 ||
        meta.size < meta.min_packed_bytes ||
        meta.size > static_cast<uint64_t>(file_size - pos)) {
      InvalidateLoadedDiskCacheLocked();
      return;
    }
    std::byte* buf = base + pos;
    if ((reinterpret_cast<uintptr_t>(buf) % kAlignment) != 0) {
      InvalidateLoadedDiskCacheLocked();
      return;
    }
    pos += static_cast<size_t>(meta.size);
    const size_t offset = loaded_ptrs.size();
    loaded_ptrs.push_back(buf);
    loaded_meta.push_back(meta);
    content_map.try_emplace(
        DiskLookupKey{.seed = meta.seed,
                      .fingerprint_id = meta.fingerprint_id,
                      .kernel_hash = meta.kernel_hash,
                      .bias_hash = meta.bias_hash,
                      .min_packed_bytes = meta.min_packed_bytes},
        offset);
  }
  entry_ptrs_ = std::move(loaded_ptrs);
  entry_meta_ = std::move(loaded_meta);
  content_to_offset_ = std::move(content_map);
  disk_loaded_count_ = entry_ptrs_.size();
  saved_entries_count_ = entry_ptrs_.size();
  // Keep the compatibility hash of a token-validated cache so rewriting it
  // (after new inserts) does not reset the header's model hash.
  if (use_model_token) model_hash_ = file_model_hash;
#if defined(MADV_WILLNEED) || defined(_WIN32)
  // Prefetch packed weight pages asynchronously so the first multi-threaded
  // prefill pass avoids concurrent minor-fault contention on the process VM
  // lock without adding latency to warm init. `UnmapDiskCacheLocked()` always
  // joins `disk_prefetch_thread_` before unmapping.
  constexpr size_t kAsyncPrefetchMinBytes = 16ULL << 20;
  if (disk_mmap_ptr_ != nullptr && disk_mmap_size_ > 0) {
    if (disk_prefetch_thread_.joinable()) {
      disk_prefetch_thread_.join();
    }
    auto prefetch_fn = [](void* ptr, size_t size) {
#if defined(_WIN32)
      WindowsXnnpackPerfRuntime::Get().PrefetchRange(ptr, size);
#else
      (void)madvise(ptr, size, MADV_WILLNEED);
#endif
    };
    if (disk_mmap_size_ >= kAsyncPrefetchMinBytes) {
      void* const prefetch_ptr = disk_mmap_ptr_;
      const size_t prefetch_size = disk_mmap_size_;
      disk_prefetch_thread_ =
          std::thread([prefetch_fn, prefetch_ptr, prefetch_size]() {
            prefetch_fn(prefetch_ptr, prefetch_size);
          });
    } else {
      prefetch_fn(disk_mmap_ptr_, disk_mmap_size_);
    }
  }
#endif
#else
  (void)pinned_fd;
  std::ifstream in(load_path, std::ios::binary | std::ios::ate);
  if (!in) return;
  const std::streamoff file_size = in.tellg();
  if (file_size <= static_cast<std::streamoff>(kHeaderBytes) ||
      static_cast<uint64_t>(file_size) >
          static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
    return;
  }
  in.seekg(0, std::ios::beg);

  uint32_t magic = 0;
  uint32_t version = 0;
  uint64_t file_model_hash = 0;
  uint64_t count = 0;
  const uint64_t max_possible_entries =
      (static_cast<uint64_t>(file_size) - kHeaderBytes) / kEntryMetaBytes;
  std::string file_arch_key;
  std::string file_model_token;
  if (!in.read(reinterpret_cast<char*>(&magic), sizeof(magic)) ||
      !in.read(reinterpret_cast<char*>(&version), sizeof(version)) ||
      !in.read(reinterpret_cast<char*>(&file_model_hash),
               sizeof(file_model_hash)) ||
      !in.read(reinterpret_cast<char*>(&count), sizeof(count)) || count == 0 ||
      count > 1000000ULL || count > max_possible_entries ||
      !ReadDiskCacheString(in, file_size, &file_arch_key) ||
      !ReadDiskCacheString(in, file_size, &file_model_token) ||
      !header_matches(magic, version, file_model_hash, file_arch_key,
                      file_model_token)) {
    return;
  }
  std::vector<std::byte*> loaded_ptrs;
  std::vector<DiskEntryMeta> loaded_meta;
  absl::flat_hash_map<DiskLookupKey, size_t> content_map;
  loaded_ptrs.reserve(static_cast<size_t>(count));
  loaded_meta.reserve(static_cast<size_t>(count));
  content_map.reserve(static_cast<size_t>(count));
  absl::flat_hash_set<uint64_t> checked_fingerprints;
  for (uint64_t i = 0; i < count; ++i) {
    DiskEntryMeta meta{};
    if (!ReadDiskCacheString(in, file_size, &meta.weight_name) ||
        !ReadDiskCacheString(in, file_size, &meta.bias_name) ||
        !in.read(reinterpret_cast<char*>(&meta.seed), sizeof(meta.seed)) ||
        !in.read(reinterpret_cast<char*>(&meta.fingerprint_id),
                 sizeof(meta.fingerprint_id)) ||
        !in.read(reinterpret_cast<char*>(&meta.fingerprint_value),
                 sizeof(meta.fingerprint_value)) ||
        !in.read(reinterpret_cast<char*>(&meta.kernel_hash),
                 sizeof(meta.kernel_hash)) ||
        !in.read(reinterpret_cast<char*>(&meta.bias_hash),
                 sizeof(meta.bias_hash)) ||
        !in.read(reinterpret_cast<char*>(&meta.min_packed_bytes),
                 sizeof(meta.min_packed_bytes)) ||
        !in.read(reinterpret_cast<char*>(&meta.size), sizeof(meta.size))) {
      InvalidateLoadedDiskCacheLocked();
      return;
    }
    if (HasCheckableXnnpackFingerprint(meta.fingerprint_id)) {
      const uint64_t fp_key =
          (static_cast<uint64_t>(meta.fingerprint_id) << 32) |
          meta.fingerprint_value;
      if (checked_fingerprints.insert(fp_key).second &&
          xnn_check_fingerprint(
              xnn_fingerprint{meta.fingerprint_id, meta.fingerprint_value}) !=
              xnn_status_success) {
        InvalidateLoadedDiskCacheLocked();
        return;
      }
    }
    const std::streamoff meta_end = in.tellg();
    if (meta_end < 0) {
      InvalidateLoadedDiskCacheLocked();
      return;
    }
    const size_t pad =
        (kAlignment - (static_cast<size_t>(meta_end) % kAlignment)) %
        kAlignment;
    if (pad > 0) {
      in.ignore(static_cast<std::streamsize>(pad));
      if (!in || in.gcount() != static_cast<std::streamsize>(pad)) {
        InvalidateLoadedDiskCacheLocked();
        return;
      }
    }
    const std::streamoff pos = in.tellg();
    if (pos < 0 || pos > file_size || meta.kernel_hash == 0 || meta.size == 0 ||
        meta.size < meta.min_packed_bytes ||
        meta.size > static_cast<uint64_t>(file_size - pos)) {
      InvalidateLoadedDiskCacheLocked();
      return;
    }
    std::byte* buf = AllocateFromSlabLocked(static_cast<size_t>(meta.size));
    if (buf == nullptr) {
      InvalidateLoadedDiskCacheLocked();
      return;
    }
    if (!in.read(reinterpret_cast<char*>(buf),
                 static_cast<std::streamsize>(meta.size))) {
      InvalidateLoadedDiskCacheLocked();
      return;
    }
    const size_t offset = loaded_ptrs.size();
    loaded_ptrs.push_back(buf);
    loaded_meta.push_back(meta);
    content_map.try_emplace(
        DiskLookupKey{.seed = meta.seed,
                      .fingerprint_id = meta.fingerprint_id,
                      .kernel_hash = meta.kernel_hash,
                      .bias_hash = meta.bias_hash,
                      .min_packed_bytes = meta.min_packed_bytes},
        offset);
  }
  entry_ptrs_ = std::move(loaded_ptrs);
  entry_meta_ = std::move(loaded_meta);
  content_to_offset_ = std::move(content_map);
  disk_loaded_count_ = entry_ptrs_.size();
  saved_entries_count_ = entry_ptrs_.size();
  // Keep the compatibility hash of a token-validated cache so rewriting it
  // (after new inserts) does not reset the header's model hash.
  if (use_model_token) model_hash_ = file_model_hash;
#endif
}

const void* SharedXnnpackState::ResolveAliasLocked(const void* ptr) const {
  if (ptr == nullptr) return nullptr;
  const void* cur = ptr;
  for (int depth = 0; depth < 8; ++depth) {
    auto it = aliases_.find(cur);
    if (it == aliases_.end() || it->second == cur) break;
    cur = it->second;
  }
  return cur;
}

void SharedXnnpackState::InsertKeyOffsetLocked(const CacheKey& key,
                                               size_t offset) {
  auto [it, inserted] = key_to_offset_.emplace(key, offset);
  if (!inserted) {
    it->second = offset;
    return;
  }
  const void* kernel = std::get<1>(key);
  const void* bias = std::get<2>(key);
  if (kernel != nullptr) {
    ptr_to_cache_keys_[kernel].push_back(key);
    known_kernels_.insert(kernel);
  }
  if (bias != nullptr && bias != kernel) {
    ptr_to_cache_keys_[bias].push_back(key);
  }
}

void SharedXnnpackState::RemoveKeyFromPtrIndexLocked(const void* ptr,
                                                     const CacheKey& key) {
  if (ptr == nullptr) return;
  auto p_it = ptr_to_cache_keys_.find(ptr);
  if (p_it == ptr_to_cache_keys_.end()) return;
  auto& vec = p_it->second;
  vec.erase(std::remove(vec.begin(), vec.end(), key), vec.end());
  if (vec.empty()) {
    ptr_to_cache_keys_.erase(p_it);
    known_kernels_.erase(ptr);
    return;
  }
  if (std::get<1>(key) == ptr) {
    const bool still_kernel =
        std::any_of(vec.begin(), vec.end(),
                    [ptr](const CacheKey& k) { return std::get<1>(k) == ptr; });
    if (!still_kernel) {
      known_kernels_.erase(ptr);
    }
  }
}

void SharedXnnpackState::EraseKeyOffsetLocked(CacheKey key) {
  if (key_to_offset_.erase(key) == 0) return;
  const void* kernel = std::get<1>(key);
  const void* bias = std::get<2>(key);
  RemoveKeyFromPtrIndexLocked(kernel, key);
  if (bias != nullptr && bias != kernel) {
    RemoveKeyFromPtrIndexLocked(bias, key);
  }
}

void SharedXnnpackState::ClearKeyOffsetsLocked() {
  key_to_offset_.clear();
  ptr_to_cache_keys_.clear();
  known_kernels_.clear();
}

void SharedXnnpackState::InvalidateRawPointerLocked(const void* ptr) {
  if (ptr == nullptr) return;
  if (auto it = ptr_to_cache_keys_.find(ptr); it != ptr_to_cache_keys_.end()) {
    std::vector<CacheKey> keys = std::move(it->second);
    ptr_to_cache_keys_.erase(it);
    for (const CacheKey& key : keys) {
      key_to_offset_.erase(key);
      const void* kernel = std::get<1>(key);
      const void* bias = std::get<2>(key);
      if (kernel != nullptr && kernel != ptr) {
        RemoveKeyFromPtrIndexLocked(kernel, key);
      }
      if (bias != nullptr && bias != ptr && bias != kernel) {
        RemoveKeyFromPtrIndexLocked(bias, key);
      }
    }
  }
  known_kernels_.erase(ptr);
}

void SharedXnnpackState::AcquireRefcountedAliasLocked(const void* alias,
                                                      const void* resolved) {
  uncounted_aliases_.erase(alias);
  auto [rc_it, inserted] = alias_ref_counts_.try_emplace(alias, 1);
  auto alias_it = aliases_.find(alias);
  const bool target_changed =
      alias_it == aliases_.end() || alias_it->second != resolved;
  if (inserted || target_changed) {
    aliases_[alias] = resolved;
    constant_fingerprints_.erase(alias);
    InvalidateRawPointerLocked(alias);
  }
  if (!inserted) {
    ++rc_it->second;
  }
}

void SharedXnnpackState::ClearUncountedAliasLocked(const void* ptr) {
  if (ptr == nullptr || uncounted_aliases_.erase(ptr) == 0) return;
  if (!alias_ref_counts_.contains(ptr)) {
    aliases_.erase(ptr);
  }
  constant_fingerprints_.erase(ptr);
  InvalidateRawPointerLocked(ptr);
}

bool SharedXnnpackState::EntryMatchesSourceKeyLocked(
    size_t offset, const SourceCacheKey& source_key) const {
  if (offset >= entry_meta_.size()) return false;
  const DiskEntryMeta& meta = entry_meta_[offset];
  return meta.kernel_hash == source_key.kernel_content_hash &&
         meta.bias_hash == source_key.bias_content_hash;
}

SharedXnnpackState::CacheKey SharedXnnpackState::MakeKeyLocked(
    const xnn_weights_cache_look_up_key* key) const {
  return CacheKey{key->seed, ResolveAliasLocked(key->kernel),
                  ResolveAliasLocked(key->bias), key->fingerprint_id};
}

std::optional<SharedXnnpackState::SourceCacheKey>
SharedXnnpackState::MakeSourceKeyLocked(
    const xnn_weights_cache_look_up_key* key) const {
  if (key == nullptr || key->kernel == nullptr) return std::nullopt;
  auto k_it = constant_fingerprints_.find(key->kernel);
  if (k_it == constant_fingerprints_.end()) {
    k_it = constant_fingerprints_.find(ResolveAliasLocked(key->kernel));
  }
  if (k_it == constant_fingerprints_.end() || k_it->second.weight.empty()) {
    return std::nullopt;
  }
  std::optional<WeightIdentity> bias_id;
  uint64_t b_content_hash = 0;
  if (key->bias != nullptr) {
    auto b_it = constant_fingerprints_.find(key->bias);
    if (b_it == constant_fingerprints_.end()) {
      b_it = constant_fingerprints_.find(ResolveAliasLocked(key->bias));
    }
    if (b_it == constant_fingerprints_.end()) {
      return std::nullopt;
    }
    b_content_hash = b_it->second.content_hash;
    if (!b_it->second.weight.empty()) {
      bias_id = b_it->second.weight;
    }
  }
  return SourceCacheKey{
      .seed = key->seed,
      .weight = k_it->second.weight,
      .kernel_content_hash = k_it->second.content_hash,
      .bias = std::move(bias_id),
      .bias_content_hash = b_content_hash,
      .fingerprint_id = key->fingerprint_id,
  };
}

std::optional<SharedXnnpackState::DiskLookupKey>
SharedXnnpackState::MakeDiskLookupKeyLocked(
    const xnn_weights_cache_look_up_key* key) const {
  if (key == nullptr || key->kernel == nullptr) return std::nullopt;
  auto k_it = constant_fingerprints_.find(key->kernel);
  if (k_it == constant_fingerprints_.end()) {
    k_it = constant_fingerprints_.find(ResolveAliasLocked(key->kernel));
  }
  if (k_it == constant_fingerprints_.end() || k_it->second.content_hash == 0) {
    return std::nullopt;
  }
  uint64_t bias_hash = 0;
  if (key->bias != nullptr) {
    auto b_it = constant_fingerprints_.find(key->bias);
    if (b_it == constant_fingerprints_.end()) {
      b_it = constant_fingerprints_.find(ResolveAliasLocked(key->bias));
    }
    if (b_it == constant_fingerprints_.end() ||
        b_it->second.content_hash == 0) {
      return std::nullopt;
    }
    bias_hash = b_it->second.content_hash;
  }
  return DiskLookupKey{
      .seed = key->seed,
      .fingerprint_id = key->fingerprint_id,
      .kernel_hash = k_it->second.content_hash,
      .bias_hash = bias_hash,
      .min_packed_bytes = k_it->second.min_packed_bytes,
  };
}

void SharedXnnpackState::RegisterConstantFingerprints(
    void* context, absl::Span<const XnnConstantFingerprint> fingerprints) {
  auto* self = static_cast<SharedXnnpackState*>(context);
  if (self == nullptr) return;
  const uint64_t tid = CurrentThreadTag();
  absl::MutexLock lock(self->mu_);
  // Scope pending FC promotion metadata strictly to the calling thread's
  // synchronous `xnn_create_runtime_v4` invocation. An empty span clears any
  // remaining entries when `CreateRuntime` exits.
  if (fingerprints.empty()) {
    self->pending_fc_by_thread_.erase(tid);
    return;
  }
  PendingFcMap& thread_pending = self->pending_fc_by_thread_[tid];
  thread_pending.clear();
  absl::flat_hash_set<const void*> ambiguous_fc_kernels;
  for (const XnnConstantFingerprint& fp : fingerprints) {
    if (fp.data_ptr == nullptr || fp.content_hash == 0) continue;
    const WeightIdentity weight_id = MakeWeightIdentityFromFingerprint(fp);
    const ConstantMeta meta{
        .weight = weight_id,
        .content_hash = fp.content_hash,
        .min_packed_bytes = fp.min_packed_bytes,
    };
    self->ClearUncountedAliasLocked(fp.data_ptr);
    const void* aliased_ptr = self->ResolveAliasLocked(fp.data_ptr);
    const void* targets[2] = {
        fp.data_ptr, aliased_ptr != fp.data_ptr ? aliased_ptr : nullptr};
    for (const void* ptr : targets) {
      if (ptr == nullptr) continue;
      if (fp.fc_usage_ambiguous) {
        ambiguous_fc_kernels.insert(ptr);
      }
      auto [it, inserted] = self->constant_fingerprints_.try_emplace(ptr, meta);
      if (inserted) {
        if (!self->canonical_ptr_to_name_.contains(ptr)) {
          self->InvalidateRawPointerLocked(ptr);
        }
      } else {
        if (it->second.content_hash != meta.content_hash ||
            (!self->canonical_ptr_to_name_.contains(ptr) &&
             !(it->second.weight == meta.weight))) {
          self->InvalidateRawPointerLocked(ptr);
        }
        it->second = meta;
      }
    }
    if (fp.is_sentinel) {
      self->sentinel_ptrs_.insert(fp.data_ptr);
    } else {
      self->sentinel_ptrs_.erase(fp.data_ptr);
    }
    if (!fp.is_sentinel && !fp.fc_usage_ambiguous && !weight_id.empty() &&
        fp.defined_dtype != xnn_datatype_invalid && fp.fc_usage.has_value()) {
      const XnnFcUsageInfo& usage = *fp.fc_usage;
      const PendingFcPrepack pending{
          .key =
              PrepackedFcKey{
                  .weight = weight_id,
                  .bias = MakeBiasIdentityFromFcUsage(usage),
                  .input_type = usage.input_type,
                  .output_type = usage.output_type,
                  .rows = fp.rows,
                  .cols = fp.cols,
                  .activation = usage.activation,
                  .asymmetric_quantize_inputs =
                      usage.asymmetric_quantize_inputs,
                  .weights_format = usage.weights_format,
              },
          .info =
              XnnPrepackedWeightInfo{
                  .defined_dtype = fp.defined_dtype,
                  .content_hash = fp.content_hash,
                  .min_packed_bytes = fp.min_packed_bytes,
                  .zero_point = fp.zero_point,
                  .quantized_dimension = fp.quantized_dimension,
                  .block_size = fp.block_size,
              },
          .ambiguous = false,
      };
      const void* bias_ptr = usage.bias_data_ptr;
      const void* aliased_bias = self->ResolveAliasLocked(bias_ptr);
      const void* bias_targets[2] = {
          bias_ptr, (bias_ptr != nullptr && aliased_bias != bias_ptr)
                        ? aliased_bias
                        : nullptr};
      for (const void* k_ptr : targets) {
        if (k_ptr == nullptr) continue;
        for (size_t bi = 0; bi < 2; ++bi) {
          if (bi == 1 && bias_targets[bi] == nullptr) continue;
          const std::pair<const void*, const void*> pair_key{k_ptr,
                                                             bias_targets[bi]};
          auto [p_it, inserted] = thread_pending.try_emplace(pair_key, pending);
          if (!inserted && !(p_it->second.key == pending.key)) {
            p_it->second.ambiguous = true;
          }
        }
      }
    }
  }
  if (!ambiguous_fc_kernels.empty()) {
    for (auto& [pair_key, pending_entry] : thread_pending) {
      if (ambiguous_fc_kernels.contains(pair_key.first)) {
        pending_entry.ambiguous = true;
      }
    }
  }
  if (thread_pending.empty()) {
    self->pending_fc_by_thread_.erase(tid);
  }
}

void SharedXnnpackState::PromotePendingFcLocked(
    const void* kernel_ptr, const void* bias_ptr,
    const std::optional<SourceCacheKey>& source_key) {
  if (kernel_ptr == nullptr || !source_key.has_value()) {
    return;
  }
  auto t_it = pending_fc_by_thread_.find(CurrentThreadTag());
  if (t_it == pending_fc_by_thread_.end() || t_it->second.empty()) {
    return;
  }
  const PendingFcMap& thread_pending = t_it->second;
  auto it = thread_pending.find({kernel_ptr, bias_ptr});
  if (it == thread_pending.end()) {
    it = thread_pending.find(
        {ResolveAliasLocked(kernel_ptr), ResolveAliasLocked(bias_ptr)});
  }
  if (it == thread_pending.end() || it->second.ambiguous) {
    return;
  }
  if (!(it->second.key.weight == source_key->weight) ||
      !(it->second.key.bias == source_key->bias)) {
    return;
  }
  auto [meta_it, inserted] =
      prepacked_weight_meta_.try_emplace(it->second.key, it->second.info);
  if (inserted) {
    prepacked_sentinels_.push_back(0);
    const void* sentinel = &prepacked_sentinels_.back();
    meta_it->second.sentinel_ptr = sentinel;
    sentinel_ptrs_.insert(sentinel);
  }
}

std::optional<XnnPrepackedWeightInfo> SharedXnnpackState::LookupPrepackedWeight(
    const XnnPrepackedWeightQuery& query) const {
  if (query.weight == nullptr || query.weight->buffer == nullptr) {
    return std::nullopt;
  }
  PrepackedFcKey key{
      .weight = MakeWeightIdentity(*query.weight),
      .bias = query.bias != nullptr ? std::optional<WeightIdentity>(
                                          MakeWeightIdentity(*query.bias))
                                    : std::nullopt,
      .input_type = query.input_type,
      .output_type = query.output_type,
      .rows = query.rows,
      .cols = query.cols,
      .activation = query.activation,
      .asymmetric_quantize_inputs = query.asymmetric_quantize_inputs,
      .weights_format = query.weights_format,
  };
  if (key.weight.empty()) {
    return std::nullopt;
  }
  absl::MutexLock lock(mu_);
  // While a cold stream is open, streamed entries have no in-memory payload
  // until `FinishColdDiskCacheStream()` reloads them, so a sentinel would miss
  // in `LookUp()`: define real weights instead.
  if (cold_stream_ != nullptr) {
    return std::nullopt;
  }
  auto it = prepacked_weight_meta_.find(key);
  if (it == prepacked_weight_meta_.end()) {
    return std::nullopt;
  }
  return it->second;
}

std::optional<size_t> SharedXnnpackState::FindOrActivateSourceEntryLocked(
    const SourceCacheKey& source_key, const CacheKey& key) {
  auto s_it = source_key_to_offset_.find(source_key);
  if (s_it == source_key_to_offset_.end()) {
    return std::nullopt;
  }
  const size_t offset = s_it->second;
  if (offset >= entry_ptrs_.size() || IsColdStreamedLocked(offset)) {
    return std::nullopt;
  }
  InsertKeyOffsetLocked(key, offset);
  ++look_up_hits_;
  RecordPassOrderLocked(offset);
  return offset;
}

std::optional<size_t> SharedXnnpackState::FindOrActivateDiskEntryLocked(
    const DiskLookupKey& disk_key, const CacheKey& key,
    const std::optional<SourceCacheKey>& source_key) {
  if (disk_loaded_count_ == 0) {
    return std::nullopt;
  }
  auto c_it = content_to_offset_.find(disk_key);
  if (c_it == content_to_offset_.end()) {
    return std::nullopt;
  }
  const size_t offset = c_it->second;
  if (offset >= disk_loaded_count_ || offset >= entry_meta_.size() ||
      entry_meta_[offset].size < disk_key.min_packed_bytes) {
    return std::nullopt;
  }
  InsertKeyOffsetLocked(key, offset);
  if (source_key.has_value()) {
    source_key_to_offset_[*source_key] = offset;
    known_source_weights_.insert(source_key->weight);
  }
  ++look_up_hits_;
  RecordPassOrderLocked(offset);
  return offset;
}

std::optional<size_t> SharedXnnpackState::FindOrActivateNamedDiskEntryLocked(
    const xnn_weights_cache_look_up_key* cache_key, const CacheKey& key,
    uint64_t min_packed_bytes) {
  if (disk_loaded_count_ == 0 || cache_key == nullptr ||
      min_packed_bytes == 0) {
    return std::nullopt;
  }
  std::string weight_name = CanonicalNameLocked(cache_key->kernel);
  if (weight_name.empty()) return std::nullopt;
  std::string bias_name = CanonicalNameLocked(cache_key->bias);
  if (cache_key->bias != nullptr && bias_name.empty()) return std::nullopt;
  auto it = disk_name_to_offset_.find(
      DiskNameKey{cache_key->seed, std::move(weight_name), std::move(bias_name),
                  cache_key->fingerprint_id});
  if (it == disk_name_to_offset_.end()) return std::nullopt;
  const size_t offset = it->second;
  if (offset >= disk_loaded_count_ || offset >= entry_ptrs_.size() ||
      offset >= entry_meta_.size()) {
    return std::nullopt;
  }
  const DiskEntryMeta& meta = entry_meta_[offset];
  const bool has_bias = cache_key->bias != nullptr;
  if (has_bias != (meta.bias_hash != 0)) {
    return std::nullopt;
  }
  if (meta.size < min_packed_bytes ||
      (meta.min_packed_bytes != 0 &&
       meta.min_packed_bytes != min_packed_bytes)) {
    return std::nullopt;
  }
  InsertKeyOffsetLocked(key, offset);
  ++look_up_hits_;
  RecordPassOrderLocked(offset);
  return offset;
}

size_t SharedXnnpackState::LookUp(
    void* context, const xnn_weights_cache_look_up_key* cache_key) {
  auto* self = static_cast<SharedXnnpackState*>(context);
  if (cache_key == nullptr) return kXnnCacheNotFound;
  absl::MutexLock lock(self->mu_);
  const CacheKey key = self->MakeKeyLocked(cache_key);
  const auto sentinel_it =
      self->sentinel_min_packed_bytes_.find(cache_key->kernel);
  const bool is_sentinel =
      sentinel_it != self->sentinel_min_packed_bytes_.end();
  const std::optional<SourceCacheKey> source_key =
      is_sentinel ? std::nullopt : self->MakeSourceKeyLocked(cache_key);
  auto it = self->key_to_offset_.find(key);
  // A cold-streamed entry has no payload until it is reloaded: a miss.
  if (it != self->key_to_offset_.end() &&
      !self->IsColdStreamedLocked(it->second)) {
    if (source_key.has_value() &&
        !self->EntryMatchesSourceKeyLocked(it->second, *source_key)) {
      // Stale raw-pointer hit after a host buffer address was recycled.
      self->EraseKeyOffsetLocked(it->first);
    } else {
      if (is_sentinel) {
        const size_t offset = it->second;
        if (offset >= self->entry_meta_.size() ||
            self->entry_meta_[offset].size < sentinel_it->second ||
            (self->entry_meta_[offset].min_packed_bytes != 0 &&
             self->entry_meta_[offset].min_packed_bytes !=
                 sentinel_it->second)) {
          self->sentinel_miss_ = true;
          return kXnnCacheNotFound;
        }
      }
      if (source_key.has_value()) {
        self->source_key_to_offset_.try_emplace(*source_key, it->second);
        self->known_source_weights_.insert(source_key->weight);
      }
      self->PromotePendingFcLocked(cache_key->kernel, cache_key->bias,
                                   source_key);
      ++self->look_up_hits_;
      self->RecordPassOrderLocked(it->second);
      return it->second;
    }
  }
  if (is_sentinel) {
    // Bufferless weight stubs carry no content: resolve them by name only, and
    // flag a miss so the pass is recompiled with real weights.
    if (const std::optional<size_t> offset =
            self->FindOrActivateNamedDiskEntryLocked(cache_key, key,
                                                     sentinel_it->second);
        offset.has_value()) {
      return *offset;
    }
    self->sentinel_miss_ = true;
    return kXnnCacheNotFound;
  }
  if (source_key.has_value()) {
    if (const std::optional<size_t> offset =
            self->FindOrActivateSourceEntryLocked(*source_key, key);
        offset.has_value()) {
      self->PromotePendingFcLocked(cache_key->kernel, cache_key->bias,
                                   source_key);
      return *offset;
    }
  }
  if (self->disk_loaded_count_ > 0) {
    if (const std::optional<DiskLookupKey> disk_key =
            self->MakeDiskLookupKeyLocked(cache_key);
        disk_key.has_value()) {
      if (const std::optional<size_t> offset =
              self->FindOrActivateDiskEntryLocked(*disk_key, key, source_key);
          offset.has_value()) {
        self->PromotePendingFcLocked(cache_key->kernel, cache_key->bias,
                                     source_key);
        return *offset;
      }
    }
  }
  ABSL_QCHECK(!self->sentinel_ptrs_.contains(cache_key->kernel))
      << "Prepacked sentinel weight missed XNNPACK weights cache; refusing to "
         "let XNNPACK dereference a non-materialized sentinel pointer.";
  return kXnnCacheNotFound;
}

void* SharedXnnpackState::ReserveSpace(void* context, size_t n) {
  auto* self = static_cast<SharedXnnpackState*>(context);
  if (tls_streaming_sink != nullptr && tls_streaming_sink->state == self) {
    {
      absl::MutexLock lock(self->mu_);
      if (self->sentinel_miss_) return nullptr;
    }
    WeightSlab slab = AllocateStreamingScratchSlab(n);
    if (slab.ptr == nullptr) return nullptr;
    std::byte* ptr = slab.ptr + slab.used;
    slab.used = slab.cap;
    tls_streaming_sink->scratch_slabs.push_back(std::move(slab));
    tls_pending_state = self;
    tls_pending_ptr = ptr;
    tls_pending_size = std::max<size_t>(1, n);
    return ptr;
  }
  absl::MutexLock lock(self->mu_);
  // Never pack from a 1-byte sentinel stub, and reject slab allocations when
  // `CompileBatch()` Phase 2 disables concurrent inserts so uncached real
  // weights fall back sequentially instead of leaking duplicate slabs.
  if (self->sentinel_miss_) return nullptr;
  if (!self->allow_cache_inserts_) {
    self->cache_insert_rejected_ = true;
    return nullptr;
  }
  std::byte* ptr = self->AllocateFromSlabLocked(n);
  if (ptr == nullptr) return nullptr;
  tls_pending_state = self;
  tls_pending_ptr = ptr;
  tls_pending_size = std::max<size_t>(1, n);
  return ptr;
}

size_t SharedXnnpackState::LookUpOrInsert(
    void* context, const xnn_weights_cache_look_up_key* cache_key, void* ptr,
    size_t size) {
  auto* self = static_cast<SharedXnnpackState*>(context);
  std::byte* pending_ptr =
      tls_pending_state == self ? tls_pending_ptr : nullptr;
  const size_t pending_cap = tls_pending_state == self ? tls_pending_size : 0;
  if (pending_ptr != nullptr && pending_ptr == ptr) {
    ClearThreadPendingBuffer();
  }
  absl::MutexLock lock(self->mu_);
  std::optional<CacheKey> key;
  std::optional<SourceCacheKey> source_key;
  if (cache_key != nullptr) {
    key = self->MakeKeyLocked(cache_key);
    const auto sentinel_it =
        self->sentinel_min_packed_bytes_.find(cache_key->kernel);
    const bool is_sentinel =
        sentinel_it != self->sentinel_min_packed_bytes_.end();
    source_key =
        is_sentinel ? std::nullopt : self->MakeSourceKeyLocked(cache_key);
    auto it = self->key_to_offset_.find(*key);
    // A cold-streamed entry has no payload until it is reloaded: a miss.
    if (it != self->key_to_offset_.end() &&
        !self->IsColdStreamedLocked(it->second)) {
      if (source_key.has_value() &&
          !self->EntryMatchesSourceKeyLocked(it->second, *source_key)) {
        self->EraseKeyOffsetLocked(it->first);
      } else {
        if (is_sentinel) {
          const size_t offset = it->second;
          if (offset >= self->entry_meta_.size() ||
              self->entry_meta_[offset].size < sentinel_it->second ||
              (self->entry_meta_[offset].min_packed_bytes != 0 &&
               self->entry_meta_[offset].min_packed_bytes !=
                   sentinel_it->second)) {
            self->sentinel_miss_ = true;
            return kXnnCacheNotFound;
          }
        }
        if (source_key.has_value()) {
          self->source_key_to_offset_.try_emplace(*source_key, it->second);
          self->known_source_weights_.insert(source_key->weight);
        }
        self->PromotePendingFcLocked(cache_key->kernel, cache_key->bias,
                                     source_key);
        ++self->look_up_hits_;
        self->RecordPassOrderLocked(it->second);
        return it->second;
      }
    }
    if (is_sentinel) {
      if (const std::optional<size_t> offset =
              self->FindOrActivateNamedDiskEntryLocked(cache_key, *key,
                                                       sentinel_it->second);
          offset.has_value()) {
        return *offset;
      }
      self->sentinel_miss_ = true;
      return kXnnCacheNotFound;
    }
    if (source_key.has_value()) {
      if (const std::optional<size_t> offset =
              self->FindOrActivateSourceEntryLocked(*source_key, *key);
          offset.has_value()) {
        self->PromotePendingFcLocked(cache_key->kernel, cache_key->bias,
                                     source_key);
        return *offset;
      }
    }
  }
  const std::optional<DiskLookupKey> disk_key =
      cache_key != nullptr ? self->MakeDiskLookupKeyLocked(cache_key)
                           : std::nullopt;
  if (self->disk_loaded_count_ > 0 && disk_key.has_value() && key.has_value()) {
    if (const std::optional<size_t> offset =
            self->FindOrActivateDiskEntryLocked(*disk_key, *key, source_key);
        offset.has_value()) {
      self->PromotePendingFcLocked(cache_key->kernel, cache_key->bias,
                                   source_key);
      return *offset;
    }
  }
  if (ptr == nullptr || pending_ptr != ptr || size == 0 || size > pending_cap) {
    return kXnnCacheNotFound;
  }
  if (disk_key.has_value() && size < disk_key->min_packed_bytes) {
    return kXnnCacheNotFound;
  }
  std::string weight_name;
  std::string bias_name;
  if (cache_key != nullptr) {
    weight_name = self->CanonicalNameLocked(cache_key->kernel);
    bias_name = self->CanonicalNameLocked(cache_key->bias);
  }
  self->RecordCachedWeightNameLocked(weight_name, /*is_preloaded=*/false);
  const size_t offset = self->entry_ptrs_.size();
  const uint32_t fp_id = cache_key != nullptr ? cache_key->fingerprint_id : 0u;
  const uint32_t fp_val = GetXnnpackFingerprintValue(fp_id);
  DiskEntryMeta meta{
      .seed = cache_key != nullptr ? cache_key->seed : 0u,
      .fingerprint_id = fp_id,
      .fingerprint_value = fp_val,
      .kernel_hash = disk_key.has_value() ? disk_key->kernel_hash : 0u,
      .bias_hash = disk_key.has_value() ? disk_key->bias_hash : 0u,
      .min_packed_bytes =
          disk_key.has_value() ? disk_key->min_packed_bytes : 0u,
      .size = static_cast<uint64_t>(size),
      .weight_name = std::move(weight_name),
      .bias_name = std::move(bias_name)};
  std::byte* stored_ptr = static_cast<std::byte*>(ptr);
  bool is_transient_stream_entry = false;
  if (tls_streaming_sink != nullptr && tls_streaming_sink->state == self) {
    if (meta.kernel_hash != 0 && meta.size >= meta.min_packed_bytes) {
      is_transient_stream_entry = true;
      tls_streaming_sink->entries.push_back(
          StreamingEntry{.offset = offset, .ptr = stored_ptr, .size = size});
    } else {
      std::byte* perm_ptr = self->AllocateFromSlabLocked(size);
      if (perm_ptr == nullptr) return kXnnCacheNotFound;
      std::memcpy(perm_ptr, ptr, size);
      stored_ptr = perm_ptr;
    }
  }
  self->entry_ptrs_.push_back(stored_ptr);
  self->entry_meta_.push_back(std::move(meta));
  // Never publish transient thread-local streaming scratch pointers into shared
  // lookup tables: another streaming worker sharing a canonical weight name
  // could otherwise read a concurrently unmapped scratch slab or null slot.
  if (!is_transient_stream_entry) {
    if (key.has_value()) {
      self->InsertKeyOffsetLocked(*key, offset);
    }
    if (source_key.has_value()) {
      self->source_key_to_offset_[*source_key] = offset;
      self->known_source_weights_.insert(source_key->weight);
    }
    if (cache_key != nullptr) {
      self->PromotePendingFcLocked(cache_key->kernel, cache_key->bias,
                                   source_key);
    }
  }
  ++self->inserts_;
  self->RecordPassOrderLocked(offset);
  return offset;
}

bool SharedXnnpackState::IsFinalized(void* context) {
  auto* self = static_cast<SharedXnnpackState*>(context);
  absl::MutexLock lock(self->mu_);
  return self->finalized_;
}

void* SharedXnnpackState::OffsetToAddr(void* context, size_t offset) {
  auto* self = static_cast<SharedXnnpackState*>(context);
  absl::MutexLock lock(self->mu_);
  if (offset >= self->entry_ptrs_.size()) return nullptr;
  return self->entry_ptrs_[offset];
}

xnn_status SharedXnnpackState::DeleteCache(void* context) {
  auto* self = static_cast<SharedXnnpackState*>(context);
  if (tls_pending_state == self) {
    ClearThreadPendingBuffer();
  }
  absl::MutexLock lock(self->mu_);
  // Discard an open cold stream first: this waits for an in-flight
  // `FlushColdStreamEntry()` to finish writing before `slabs_` is cleared,
  // fails later flushes, and unlinks the temp file.
  self->AbortColdDiskCacheStreamLocked();
  // An in-flight rename into `weight_cache_path_` must finish before the
  // cache is unmapped and a later cold stream can reload it.
  self->JoinDiskSyncThreadLocked();
  self->entry_ptrs_.clear();
  self->slabs_.clear();
  self->worker_active_slab_.clear();
  self->UnmapDiskCacheLocked();
  self->entry_meta_.clear();
  self->pass_entry_order_.clear();
  self->pass_order_seen_.clear();
  self->content_to_offset_.clear();
  self->disk_name_to_offset_.clear();
  self->constant_fingerprints_.clear();
  self->pending_fc_by_thread_.clear();
  self->prepacked_weight_meta_.clear();
  self->prepacked_sentinels_.clear();
  self->sentinel_ptrs_.clear();
  self->ClearKeyOffsetsLocked();
  self->source_key_to_offset_.clear();
  self->known_source_weights_.clear();
  self->aliases_.clear();
  self->uncounted_aliases_.clear();
  self->alias_ref_counts_.clear();
  self->canonical_name_ptrs_.clear();
  self->canonical_ptr_to_name_.clear();
  self->canonical_sentinels_.clear();
  self->cached_exact_names_.clear();
  self->cached_fused_component_names_.clear();
  self->preloaded_exact_names_.clear();
  self->preloaded_fused_component_names_.clear();
  self->sentinel_buffers_.clear();
  self->allocated_sentinel_buffers_.clear();
  self->pending_sentinel_slots_.clear();
  self->sentinel_min_packed_bytes_.clear();
  self->sentinel_miss_ = false;
  self->disk_loaded_count_ = 0;
  self->disk_loaded_bytes_ = 0;
  self->saved_entries_count_ = 0;
  self->finalized_ = false;
  return xnn_status_success;
}

xnn_status SharedXnnpackState::AcquireAlias(void* context, void* alias,
                                            void* original) {
  auto* self = static_cast<SharedXnnpackState*>(context);
  if (alias != nullptr && original != nullptr) {
    absl::MutexLock lock(self->mu_);
    self->ClearUncountedAliasLocked(original);
    self->AcquireRefcountedAliasLocked(alias,
                                       self->ResolveAliasLocked(original));
  }
  return xnn_status_success;
}

xnn_status SharedXnnpackState::AliasData(void* context, void* alias,
                                         void* original) {
  auto* self = static_cast<SharedXnnpackState*>(context);
  if (alias != nullptr && original != nullptr) {
    absl::MutexLock lock(self->mu_);
    // XNNPACK's internal `cvt_to_fp32` fallback buffers invoke `alias_data`
    // without a paired `ReleaseAliases` call on runtime teardown. Do not bump
    // `alias_ref_counts_` here, and clear any stale fingerprint or raw-pointer
    // cache entry from a recycled heap address.
    self->aliases_[alias] = self->ResolveAliasLocked(original);
    if (!self->alias_ref_counts_.contains(alias)) {
      self->uncounted_aliases_.insert(alias);
    }
    self->constant_fingerprints_.erase(alias);
    self->InvalidateRawPointerLocked(alias);
  }
  return xnn_status_success;
}

void SharedXnnpackState::ReleaseAliases(void* context,
                                        absl::Span<const void* const> aliases) {
  auto* self = static_cast<SharedXnnpackState*>(context);
  if (self == nullptr || aliases.empty()) return;
  absl::MutexLock lock(self->mu_);
  for (const void* alias : aliases) {
    if (alias == nullptr) continue;
    if (auto it = self->alias_ref_counts_.find(alias);
        it != self->alias_ref_counts_.end()) {
      if (--it->second > 0) continue;
      self->alias_ref_counts_.erase(it);
    }
    self->aliases_.erase(alias);
    self->uncounted_aliases_.erase(alias);
    self->constant_fingerprints_.erase(alias);
    self->InvalidateRawPointerLocked(alias);
  }
}

class XnnpackCompileWeightSession::Impl
    : public ::litert::tensor::examples::TensorMapping {
 public:
  static constexpr size_t kMaxRetainedTinyBufferBytes = 65536;

  // True for blockwise INT8 (`Q8_0` / `Q6_K`) weights, which
  // `DefineTensorValue` re-quantizes to per-channel `qcint8` through
  // `GetOrCreateCpuSymmetricFallback` from their real scales and payload.
  // (Affine INT4 stubs are served directly by `DefineTensorValue`.)
  static bool NeedsCpuSymmetricFallback(
      Type type, const std::shared_ptr<Quantization>& quantization) {
    return type == Type::kI8 && quantization != nullptr &&
           quantization->As<const BlockwiseQuantization>().ok();
  }

  Impl(SharedXnnpackState* state,
       ::litert::tensor::examples::TensorMapping* weights, bool kv_only_prefix,
       bool use_stubs)
      : state_(state),
        weights_(weights),
        kv_only_prefix_(kv_only_prefix),
        use_stubs_(use_stubs &&
                   (state == nullptr || !state->weight_stubs_disabled())),
        scope_retention_(std::in_place, /*retain_leaf_tensors=*/false),
        fused_stub_filter_(std::in_place, [state, stubs = use_stubs_](
                                              absl::string_view fused_name) {
          return !stubs || state == nullptr ||
                 state->HasCachedWeightExact(fused_name);
        }) {
    if (state_ != nullptr) {
      prev_allow_stubs_ = state_->allow_preloaded_stubs_;
      prev_allow_fused_stubs_ = state_->allow_preloaded_fused_stubs_;
      state_->allow_preloaded_stubs_ = use_stubs_;
      state_->allow_preloaded_fused_stubs_ = use_stubs_ && !kv_only_prefix_;
      if (state_->stub_cache_source_ != weights_) {
        state_->cached_weight_stubs_.clear();
        state_->cached_fused_component_stubs_.clear();
        state_->stub_cache_source_ = weights_;
      }
    }
    lazy_ =
        dynamic_cast<::litert::tensor::examples::LazyTensorMapping*>(weights_);
    if (lazy_ != nullptr) {
      prev_cache_loaded_ = lazy_->cache_loaded_tensors();
      lazy_->SetCacheLoadedTensors(false);
    }
  }

  ~Impl() override { EndScope(); }

  void EndScope() {
    if (scope_ended_) return;
    scope_ended_ = true;
    if (state_ != nullptr) {
      state_->allow_preloaded_stubs_ = prev_allow_stubs_;
      state_->allow_preloaded_fused_stubs_ = prev_allow_fused_stubs_;
    }
    if (lazy_ != nullptr) {
      lazy_->SetCacheLoadedTensors(prev_cache_loaded_);
    }
    fused_stub_filter_.reset();
    scope_retention_.reset();
  }

  absl::StatusOr<TensorHandle> Get(absl::string_view model_name) override {
    const bool stubs_enabled =
        state_ != nullptr && use_stubs_ && !state_->weight_stubs_disabled();
    if (stubs_enabled) {
      if (auto it = state_->cached_weight_stubs_.find(model_name);
          it != state_->cached_weight_stubs_.end()) {
        return it->second.Materialize();
      }
      if (!kv_only_prefix_) {
        if (auto it = state_->cached_fused_component_stubs_.find(model_name);
            it != state_->cached_fused_component_stubs_.end()) {
          return it->second.Materialize();
        }
      }
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(TensorHandle tensor, weights_->Get(model_name));
    if (stubs_enabled) {
      if (auto info = graph::GetInfo(tensor.GetRaw()); info.ok()) {
        SharedXnnpackState::CachedWeightStub rec;
        rec.tensor_name = info->name;
        rec.type = info->type;
        rec.shape = info->shape;
        rec.quantization = info->quantization;
        if (info->buffer != nullptr) {
          if (auto bytes = info->buffer->ByteSize();
              bytes.ok() && *bytes <= kMaxRetainedTinyBufferBytes) {
            rec.buffer = info->buffer;
          }
        }
        // A bufferless stub of a weight that needs the CPU symmetric
        // fallback would fail `DefineTensorValue` on Pass 2 and force
        // `DisableWeightStubs()`; keep loading such weights from `weights_`.
        if (rec.buffer == nullptr &&
            NeedsCpuSymmetricFallback(rec.type, rec.quantization)) {
          return tensor;
        }
        recorded_.insert_or_assign(std::string(model_name), std::move(rec));
        if (info->buffer == nullptr && tensor.GetRaw().group != nullptr &&
            tensor.GetRaw().group->producer == nullptr) {
          // Return a pass-local clone so `AttachSubgraphSentinels()` never
          // mutates a caller-owned bufferless `TensorHandle` in place.
          TensorHandle cloned(TensorInit{
              .name = info->name,
              .type = info->type,
              .shape = info->shape,
              .quantization = info->quantization,
          });
          if (cloned.GetStatus().ok()) {
            return cloned;
          }
        }
      }
    }
    return tensor;
  }

  absl::Status Set(absl::string_view model_name, TensorHandle tensor) override {
    if (state_ != nullptr) {
      state_->cached_weight_stubs_.erase(model_name);
      state_->cached_fused_component_stubs_.erase(model_name);
    }
    return weights_->Set(model_name, std::move(tensor));
  }

  void Commit() {
    if (state_ == nullptr || !use_stubs_ || state_->weight_stubs_disabled() ||
        recorded_.empty()) {
      recorded_.clear();
      return;
    }
    for (auto& [model_name, rec] : recorded_) {
      if (rec.buffer != nullptr ||
          state_->HasCachedWeightExact(rec.tensor_name)) {
        if (rec.buffer == nullptr) StripStubQuantization(rec);
        state_->cached_weight_stubs_.insert_or_assign(model_name,
                                                      std::move(rec));
      } else if (state_->HasCachedFusedComponent(rec.tensor_name)) {
        if (rec.buffer == nullptr) StripStubQuantization(rec);
        state_->cached_fused_component_stubs_.insert_or_assign(model_name,
                                                               std::move(rec));
      }
    }
    recorded_.clear();
  }

 private:
  static void StripStubQuantization(SharedXnnpackState::CachedWeightStub& rec) {
    if (std::shared_ptr<Quantization> stub_q = MakeStubBlockwiseQuantization(
            rec.quantization, /*require_non_empty_scales=*/true);
        stub_q != nullptr) {
      rec.quantization = std::move(stub_q);
    }
  }
  SharedXnnpackState* state_ = nullptr;
  ::litert::tensor::examples::TensorMapping* weights_ = nullptr;
  ::litert::tensor::examples::LazyTensorMapping* lazy_ = nullptr;
  bool prev_cache_loaded_ = true;
  bool prev_allow_stubs_ = true;
  bool prev_allow_fused_stubs_ = true;
  bool kv_only_prefix_ = false;
  bool use_stubs_ = true;
  bool scope_ended_ = false;
  std::optional<graph::ScopeBoundaryRetentionGuard> scope_retention_;
  std::optional<BufferlessFcFusionFilter> fused_stub_filter_;
  absl::flat_hash_map<std::string, SharedXnnpackState::CachedWeightStub>
      recorded_;
};

XnnpackCompileWeightSession::XnnpackCompileWeightSession(
    SharedXnnpackState* state,
    ::litert::tensor::examples::TensorMapping* weights, bool kv_only_prefix,
    bool use_stubs)
    : impl_(std::make_unique<Impl>(state, weights, kv_only_prefix, use_stubs)) {
}

XnnpackCompileWeightSession::~XnnpackCompileWeightSession() = default;

::litert::tensor::examples::TensorMapping&
XnnpackCompileWeightSession::mapping() {
  return *impl_;
}

void XnnpackCompileWeightSession::EndScope() { impl_->EndScope(); }

void XnnpackCompileWeightSession::Commit() { impl_->Commit(); }

}  // namespace litert::tensor::models::common::xnnpack_internal
