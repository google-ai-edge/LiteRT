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

#ifndef ODML_LITERT_LITERT_VENDORS_INTEL_OPENVINO_DISPATCH_WEIGHT_BANK_RUNTIME_H_
#define ODML_LITERT_LITERT_VENDORS_INTEL_OPENVINO_DISPATCH_WEIGHT_BANK_RUNTIME_H_

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "openvino/runtime/compiled_model.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/file_handle.hpp"
#include "openvino/runtime/remote_tensor.hpp"
#include "openvino/runtime/tensor.hpp"
#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/cc/litert_expected.h"
#include "litert/vendors/c/litert_dispatch.h"
#include "litert/vendors/intel_openvino/compiler/global_graph.h"

namespace litert::openvino {

// Binds one weight-Parameter to a view into the shared buffer.
struct BoundWeight {
  size_t input_index;  // port on the compiled model
  ov::Tensor view;     // view into the shared usm-host buffer (zero-copy)
};

// One shared usm-host buffer holding a model's deduplicated weight pool, owned
// by the model's device context (so the pool is allocated once and shared by
// the prefill and decode partitions, but distinct across models). The first
// partition to Bind() allocates and fills the buffer; later partitions bind
// views into it. Thread-safe: Bind() serializes concurrent partitions.
class GpuSharedBank {
 public:
  GpuSharedBank() = default;
  ~GpuSharedBank() = default;
  GpuSharedBank(const GpuSharedBank&) = delete;
  GpuSharedBank& operator=(const GpuSharedBank&) = delete;
  GpuSharedBank(GpuSharedBank&&) = delete;
  GpuSharedBank& operator=(GpuSharedBank&&) = delete;

  // Allocates the pool once (on first call) from |global_graph|.buffers, then
  // returns a zero-copy view into it for each of |compiled_model|'s
  // weight-Parameters named in |const_map| (friendly_name -> BufferId). Weights
  // are matched by the Parameter's friendly_name, so binding is robust to input
  // reordering across import_model. The caller sets each view on the infer
  // request and keeps the views alive for its lifetime.
  litert::Expected<std::vector<BoundWeight>> Bind(
      ov::Core& core, const OpenVinoGlobalGraph& global_graph,
      const ov::CompiledModel& compiled_model,
      const std::map<std::string, uint32_t>& const_map);

 private:
  absl::Mutex gpu_bank_mutex_;
  ov::RemoteTensor gpu_usm_
      ABSL_GUARDED_BY(gpu_bank_mutex_);  // usm-host buffer for the pool
  void* base_ ABSL_GUARDED_BY(gpu_bank_mutex_) =
      nullptr;  // usm host pointer into usm_
  // buffer_id -> byte offset in the pool.
  std::map<uint32_t, size_t> weight_offset_ ABSL_GUARDED_BY(gpu_bank_mutex_);
  bool bank_ready_ ABSL_GUARDED_BY(gpu_bank_mutex_) = false;
};

// Where a model's weight pool bytes come from. |data|/|size| are always set:
// the in-memory view of the pool the caller has already bounds-checked. When
// the model file can be reached, it is through |fd| (POSIX) or
// |os_file_handle| (Windows), and |file_offset| is the pool's absolute byte
// offset in it; MakeHandleProvider then lets NPUW map the pool straight out of
// that file. Staging (EnsureOnDisk) only ever copies from |data|.
struct PoolSource {
  const void* data = nullptr;
  size_t size = 0;
  // POSIX only: the runtime's model file descriptor, -1 if none. Never set on
  // Windows, where a C runtime descriptor from another module is meaningless.
  int fd = -1;
  // Windows only: the runtime's model file HANDLE, borrowed for the duration
  // of the call it is passed to (the bank reopens it to keep it), or null.
  void* os_file_handle = nullptr;
  uint64_t file_offset = 0;
  // The model is mapped from a file (|data| points into that mapping), even
  // when neither |fd| nor |os_file_handle| is usable here: on Windows a LiteRT
  // runtime older than Dispatch ABI 1.1 only passes a descriptor. Staging
  // then releases each chunk of |data| from the working set once written.
  bool file_backed = false;
};

// Records the Dispatch ABI version of the LiteRT runtime that loaded this
// library, as passed to LiteRtDispatchQueryInterface. It decides whether
// LiteRtMemBuffer::os_file_handle may be read: older runtimes pass a shorter
// LiteRtMemBuffer.
void SetRuntimeDispatchAbiVersion(const LiteRtApiVersion& version);

// Describes the weight pool [pool, pool + pool_size), which lies inside
// |bytecode_buffer|, for staging or for the handle provider: fills the file
// fields from the buffer's fd (POSIX) or OS file handle (Windows, only from a
// runtime with Dispatch ABI >= 1.1; see SetRuntimeDispatchAbiVersion).
PoolSource MakePoolSource(const LiteRtMemBuffer& bytecode_buffer,
                          const uint8_t* pool, size_t pool_size);

// One on-disk copy of a model's deduplicated weight pool, owned by the model's
// device context (so it is staged once and shared by the prefill and decode
// partitions, but distinct across models -- a process-wide bank would hand the
// first model's path to every later model, whose bin_offsets index a different
// pool). NPUW mmaps the file and resolves each weightless Constant as
// mmap->data() + bin_offset.
class NpuSharedBank {
 public:
  NpuSharedBank() = default;
  ~NpuSharedBank();
  NpuSharedBank(const NpuSharedBank&) = delete;
  NpuSharedBank& operator=(const NpuSharedBank&) = delete;
  NpuSharedBank(NpuSharedBank&&) = delete;
  NpuSharedBank& operator=(NpuSharedBank&&) = delete;

  // Stages the pool described by |src| to a temp file and returns its path
  // (empty on failure). Thread-safe and write-once: later calls return the
  // cached path, ignoring their arguments, so the multi-GB pool is written
  // once. Portable across Windows / Linux / Android: POSIX targets stage with
  // mkstemp, Windows with std::filesystem. The copy is from |src.data| only,
  // in chunks; when |src.file_backed| each chunk is released from the working
  // set once written, so the pool does not stay resident through the model's
  // mapping. Only meant for when MakeHandleProvider fails, which also covers
  // every case where the model file could not be read reliably.
  std::string EnsureOnDisk(const PoolSource& src);

  // Returns a provider handing NPUW a file descriptor (Windows: a HANDLE) of
  // the model file whose seek position is |src.file_offset| -- the first byte
  // of the weight pool.
  // NPUW reads that position back (ov::util::get_file_position) and maps
  // [pool, EOF) directly out of the model, so the pool is neither copied to a
  // temp file nor faulted into this process: NPUW's per-weight mappings and
  // the page cache do the paging. Preferred over EnsureOnDisk when available.
  //
  // Returns an empty provider -- caller must fall back to EnsureOnDisk -- when
  // the model file is not reachable (no |src.fd| / |src.os_file_handle|), when
  // it cannot be reopened, or when the bytes at |src.file_offset| do not match
  // |src.data| (a wrong alloc_base_file_offset would otherwise shift every
  // weight silently).
  //
  // Thread-safe and resolve-once: the first successful call opens the
  // descriptor (handle) the bank owns until it is destroyed, so the returned
  // provider stays valid for every model imported from this device context,
  // including after the runtime closes the model's own descriptor.
  ov::FileHandleProvider MakeHandleProvider(const PoolSource& src);

  // The cached bank path, or empty if EnsureOnDisk has not yet succeeded.
  std::string Path() const;

 private:
  // Builds the provider over the already-resolved model file
  // (model_fd_ / model_handle_) and pool_file_offset_.
  ov::FileHandleProvider MakeProviderLocked()
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(npu_bank_mutex_);

  mutable absl::Mutex npu_bank_mutex_;
  std::string bank_path_ ABSL_GUARDED_BY(npu_bank_mutex_);
  // False when bank_path_ came from LITERT_OV_WEIGHTS_PATH: that file is the
  // deployment's, not ours to unlink.
  bool owns_bank_file_ ABSL_GUARDED_BY(npu_bank_mutex_) = false;
  // Bank-owned descriptor of the model file handed out by MakeHandleProvider,
  // and the pool's absolute offset in it. -1 until the first successful
  // MakeHandleProvider; closed by the destructor.
  int model_fd_ ABSL_GUARDED_BY(npu_bank_mutex_) = -1;
#ifdef LITERT_WINDOWS_OS
  // Windows counterpart of model_fd_: a HANDLE (null until resolved).
  void* model_handle_ ABSL_GUARDED_BY(npu_bank_mutex_) = nullptr;
#endif  // LITERT_WINDOWS_OS
  uint64_t pool_file_offset_ ABSL_GUARDED_BY(npu_bank_mutex_) = 0;
  // True once MakeHandleProvider has decided, either way, so a failed probe is
  // not repeated for every partition.
  bool handle_resolved_ ABSL_GUARDED_BY(npu_bank_mutex_) = false;
};

}  // namespace litert::openvino

#endif  // ODML_LITERT_LITERT_VENDORS_INTEL_OPENVINO_DISPATCH_WEIGHT_BANK_RUNTIME_H_
