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

#include "litert/vendors/nvidia/dispatch/moe_stream_cache.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>  // NOLINT(build/c++11)
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <list>
#include <memory>
#include <mutex>  // NOLINT(build/c++11)
#include <new>
#include <optional>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <unordered_set>
#include <utility>
#include <vector>

#include "litert/c/litert_common.h"
#include "litert/cc/litert_expected.h"
#include "litert/vendors/nvidia/dispatch/moe_stream_budget.h"
#include "litert/vendors/nvidia/dispatch/moe_stream_session.h"
#include "litert/vendors/nvidia/trtllm/lut_linear_formats.h"
#include "litert/vendors/nvidia/trtllm/moe_cache_class_lru.h"
#include "litert/vendors/nvidia/trtllm/moe_cache_layout.h"
#include "litert/vendors/nvidia/trtllm/moe_stream_mailbox.h"
#include "weight_loader/streaming/async_expert_bank_reader.h"
#include "weight_loader/streaming/expert_record_source.h"
#include "weight_loader/streaming/io_executor.h"
#include "weight_loader/streaming/io_uring_expert_record_source.h"
#include "weight_loader/streaming/lut_moe_record_layout.h"
#include "weight_loader/streaming/memory_availability.h"
#include "weight_loader/streaming/overlapped_expert_record_source.h"
#include "weight_loader/streaming/pinned_io_ring.h"
#include "weight_loader/weight_file_range.h"

namespace litert::nvidia {
namespace {

namespace streaming = weight_loader::streaming;
using moe_cache::Fill;
using streaming::DirectIoMode;
using streaming::ExpertRecordSource;
using streaming::LutMoeRecordLayout;
using streaming::PinnedIoRing;

constexpr size_t kPage = 4096;
constexpr int kReadDepth = 128;
// The ring of the versions before the default grew: what a session falls back
// to when its host budget or the host cannot hold the default one.
constexpr size_t kLegacyRingBytes = 64 << 20;

static_assert(kMoeStreamCacheRingGranuleBytes ==
              PinnedIoRing::kDefaultGranuleBytes);
static_assert(kMoeStreamMaxCacheRingGranuleBytes <=
              PinnedIoRing::kBaseAlignmentBytes);

static_assert(offsetof(moe_cache::Mailbox, host_status) ==
              offsetof(moe_cache::Mailbox, heartbeat) + 4);

uint8_t* AlignUpPage(uint8_t* ptr) {
  const auto addr = reinterpret_cast<uintptr_t>(ptr);
  return reinterpret_cast<uint8_t*>((addr + kPage - 1) & ~(kPage - 1));
}

bool SameLayout(const LutMoeRecordLayout& a, const LutMoeRecordLayout& b) {
  // Compare every serialized field but no struct padding.
  std::array<uint8_t, streaming::kLutMoeBankHeaderStructBytes> x, y;
  streaming::SerializeLutMoeBankHeader(a, x.data());
  streaming::SerializeLutMoeBankHeader(b, y.data());
  return x == y;
}

Expected<void> ReadTensorScales(ExpertRecordSource& source,
                                const LutMoeRecordLayout& layout, float* out) {
  if (!layout.has_tensor_scales()) {
    std::fill_n(out, 2 * layout.num_experts, 1.0f);
    return {};
  }
  // Read only the pages covering the table, even for a large header_bytes.
  const uint64_t start = layout.tensor_scales_offset;
  const size_t skip = start % kPage;
  const size_t size = layout.tensor_scales_bytes();
  const size_t pages = (skip + size + kPage - 1) / kPage;
  std::vector<uint8_t> raw(pages * kPage + kPage);
  uint8_t* data = AlignUpPage(raw.data());
  if (source.ReadRegionZero(start - skip, data, pages * kPage) !=
      kLiteRtStatusOk) {
    return Error(kLiteRtStatusErrorFileIO, "Cannot read LUT tensor scales");
  }
  std::memcpy(out, data + skip, size);
  for (uint32_t i = 0; i < 2 * layout.num_experts; ++i) {
    if (!std::isfinite(out[i])) {
      return Error(kLiteRtStatusErrorFileIO, "Non-finite LUT tensor scale");
    }
  }
  return {};
}

template <lut::LutCodeFormat kCode, lut::LutScaleFormat kScale>
bool ValidScaleSlice(const uint8_t* data, size_t bytes) {
  uint8_t bad = 0;
  for (size_t i = 0; i < bytes; ++i) {
    bad |= lut::LutScaleCodeIsValid(kCode, kScale, data[i]) ? 0u : 1u;
  }
  return bad == 0;
}

bool ValidScales(const LutMoeRecordLayout& layout, const uint8_t* record) {
  const auto check = [&](auto fn) {
    return fn(record + layout.up_scales_offset, layout.up_scales_bytes()) &&
           fn(record + layout.down_scales_offset, layout.down_scales_bytes());
  };
  const auto code = static_cast<lut::LutCodeFormat>(layout.code_format);
  const auto scale = static_cast<lut::LutScaleFormat>(layout.scale_format);
  if (code == lut::LutCodeFormat::kE2m1 &&
      scale == lut::LutScaleFormat::kE4m3) {
    return check(ValidScaleSlice<lut::LutCodeFormat::kE2m1,
                                 lut::LutScaleFormat::kE4m3>);
  }
  if (code == lut::LutCodeFormat::kE2m1 &&
      scale == lut::LutScaleFormat::kUe8m0) {
    return check(ValidScaleSlice<lut::LutCodeFormat::kE2m1,
                                 lut::LutScaleFormat::kUe8m0>);
  }
  if (code == lut::LutCodeFormat::kE4m3 &&
      scale == lut::LutScaleFormat::kUe8m0) {
    return check(ValidScaleSlice<lut::LutCodeFormat::kE4m3,
                                 lut::LutScaleFormat::kUe8m0>);
  }
  return false;
}

}  // namespace

Expected<LutMoeRecordLayout> ReadCacheBankLayout(
    const MoeStreamCacheBank& bank,
    const MoeStreamCacheSourceFactory& factory) {
  if (!factory || bank.bank_length < 2 * kPage || bank.bank_length % kPage) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "LUT bank needs a source, header and whole records");
  }
  // Before the layout is known, the final page stands for a single record.
  // All earlier bytes (including the first page) are in region zero. No
  // record is ever read through this temporary source.
  streaming::RecordGeometry probe{bank.bank_length - kPage, kPage, kPage, 1,
                                  kPage};
  auto source = factory(bank.external_buffer_id, probe, bank.bank_length,
                        nullptr, DirectIoMode::kOff);
  if (!source) return source.Error();
  std::vector<uint8_t> raw(2 * kPage);
  uint8_t* bytes = AlignUpPage(raw.data());
  if (!*source || (*source)->ReadRegionZero(0, bytes, kPage) !=
                      kLiteRtStatusOk) {
    return Error(kLiteRtStatusErrorFileIO, "Cannot read LUT bank header");
  }
  LutMoeRecordLayout layout;
  std::string message;
  const auto status = streaming::ParseLutMoeBankHeader(
      bytes, kPage, bank.bank_length, &layout, &message);
  if (status != kLiteRtStatusOk) return Error(status, message);
  return layout;
}

Expected<std::optional<LutMoeRecordLayout>> ProbeSidecarCacheBank(
    const MoeStreamCacheBank& bank, const MoeStreamCacheSourceFactory& factory,
    const LutBankLayerExpectation& expected, const char* group_name) {
  if (!factory || bank.bank_length < 2 * kPage || bank.bank_length % kPage) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "LUT bank needs a source, header and whole records");
  }
  streaming::RecordGeometry probe{bank.bank_length - kPage, kPage, kPage, 1,
                                  kPage};
  auto source = factory(bank.external_buffer_id, probe, bank.bank_length,
                        nullptr, DirectIoMode::kOff);
  if (!source) return source.Error();
  std::vector<uint8_t> raw(2 * kPage);
  uint8_t* bytes = AlignUpPage(raw.data());
  if (!*source ||
      (*source)->ReadRegionZero(0, bytes, kPage) != kLiteRtStatusOk) {
    return Error(kLiteRtStatusErrorFileIO, "Cannot read LUT bank header");
  }
  LutMoeRecordLayout layout;
  std::string message;
  // Parse without constraining bank_length so a valid sidecar bank from a
  // different model still reports its experts and record_stride.
  const auto status = streaming::ParseLutMoeBankHeader(
      bytes, kPage, /*bank_length=*/0, &layout, &message);
  if (status != kLiteRtStatusOk) return Error(status, message);
  const bool mismatch =
      (expected.experts != 0 && layout.num_experts != expected.experts) ||
      (expected.record_stride != 0 &&
       layout.record_stride != expected.record_stride) ||
      (expected.model_dim != 0 && layout.model_dim != expected.model_dim) ||
      (expected.hidden_dim != 0 && layout.hidden_dim != expected.hidden_dim) ||
      (expected.code_format != 0 &&
       layout.code_format != expected.code_format) ||
      (expected.scale_format != 0 &&
       layout.scale_format != expected.scale_format) ||
      (expected.block != 0 && layout.block != expected.block) ||
      (bank.bank_length != 0 && layout.bank_bytes() != bank.bank_length);
  if (mismatch) {
    std::fprintf(
        stderr,
        "MoeStreamSession: ignoring mismatched sidecar LUT bank for group "
        "'%s' (external_buffer_id=%u): header has experts=%u record_stride=%u "
        "(%llu bytes), expected experts=%u record_stride=%u (%llu bytes)\n",
        group_name != nullptr ? group_name : "", bank.external_buffer_id,
        layout.num_experts, layout.record_stride,
        static_cast<unsigned long long>(layout.bank_bytes()), expected.experts,
        expected.record_stride,
        static_cast<unsigned long long>(bank.bank_length));
    return std::optional<LutMoeRecordLayout>{std::nullopt};
  }
  return std::optional<LutMoeRecordLayout>{layout};
}

Expected<std::unique_ptr<ExpertRecordSource>> OpenCacheRecordSource(
    const weight_loader::WeightFileRange& range,
    const streaming::RecordGeometry& geometry,
    const streaming::FileSourceOptions& options, bool use_io_uring,
    bool* used_io_uring) {
  if (used_io_uring) *used_io_uring = false;
  if (options.executor != nullptr) {
#ifdef _WIN32
    static_cast<void>(use_io_uring);
    auto source = streaming::OpenOverlappedRecordSource(range, geometry,
                                                        options);
    if (source || source.Error().Status() != kLiteRtStatusErrorUnsupported) {
      return source;
    }
#else
    if (use_io_uring) {
      auto source =
          streaming::OpenIoUringRecordSource(range, geometry, options);
      if (source) {
        if (used_io_uring) *used_io_uring = true;
        return std::unique_ptr<ExpertRecordSource>(std::move(*source));
      }
      if (source.Error().Status() != kLiteRtStatusErrorUnsupported) {
        return source.Error();
      }
    }
#endif
  }
  return streaming::OpenFileRecordSource(range, geometry, options);
}

// A single pinned ring serves all the session's cache groups. Keep it until
// the last group releases its registered buffers, even after Stop().
struct MoeStreamSession::CacheRing {
  CacheRing(std::shared_ptr<MoeStreamDeviceBackend> be,
            MoeStreamMappedAllocation mapped, size_t bytes, size_t granule)
      : backend(std::move(be)),
        allocation(mapped),
        ring(static_cast<uint8_t*>(mapped.host_ptr), bytes, granule) {}
  ~CacheRing() { backend->FreeMapped(allocation); }

  // Pins the ring that `config` asks for. The default size falls back to the
  // legacy one if the session's explicit host budget is smaller than it, or
  // if the host cannot pin it: what fit a smaller ring still fits.
  static Expected<std::shared_ptr<CacheRing>> Create(
      const MoeStreamSessionConfig& config,
      std::shared_ptr<MoeStreamDeviceBackend> backend) {
    const size_t granule = config.cache_ring_granule_bytes;
    const bool fixed = config.cache_ring_bytes > 0;
    size_t bytes = fixed ? static_cast<size_t>(config.cache_ring_bytes)
                         : PinnedIoRing::kDefaultBytes;
    if (!fixed && config.host_staging_bytes >= 0 &&
        static_cast<uint64_t>(config.host_staging_bytes) < bytes) {
      bytes = kLegacyRingBytes;
    }
    auto mapped =
        backend->AllocateMapped(bytes, PinnedIoRing::kBaseAlignmentBytes);
    if (!mapped && !fixed && bytes > kLegacyRingBytes) {
      bytes = kLegacyRingBytes;
      mapped =
          backend->AllocateMapped(bytes, PinnedIoRing::kBaseAlignmentBytes);
    }
    if (!mapped) return mapped.Error();
    return std::make_shared<CacheRing>(std::move(backend), *mapped, bytes,
                                       granule);
  }

  std::shared_ptr<MoeStreamDeviceBackend> backend;
  MoeStreamMappedAllocation allocation;
  PinnedIoRing ring;
};

// All mutable serving state belongs to the server. Async callbacks hand it
// completions; none reads a slot map. The group and all its allocations are
// retained by the session until the readers and transfer stream have stopped.
struct MoeStreamSession::CacheGroupState {
  struct Bank {
    std::unique_ptr<ExpertRecordSource> ring;
    // Null if reads into pinned records use the same policy as ring reads.
    std::unique_ptr<ExpertRecordSource> tier;
  };
  struct Slot {
    uint8_t* host;
    uint8_t* mapped;
    int key = -1;
    bool reading = false;
    int uploads = 0;
    std::list<int>::iterator position;
  };
  struct Buffer {
    int slot = -1;
    PinnedIoRing::Span span;
    uint8_t* data = nullptr;
    uint8_t* mapped = nullptr;
    // The fill is of a wave of a prefill batch (moe_cache::kRequestBank).
    bool bank = false;
  };
  struct PendingFill {
    Fill fill;
    std::shared_ptr<CacheFillTiming> timing;
    bool bank = false;
  };

  CacheGroupState(MoeStreamSession& owner, const CacheGroupSpec& group)
      : session(owner), backend(owner.backend_), spec(group) {}

  ~CacheGroupState() {
    allocator.reset();
    banks.clear();
    if (next_chunk.raw_alloc) backend->FreeMapped(next_chunk);
    for (const auto& chunk : chunks) backend->FreeMapped(chunk);
    for (const auto& block : device) backend->FreeDevice(block);
    if (mapped.raw_alloc) backend->FreeMapped(mapped);
  }

  MoeStreamSession& session;  // Serving only, not used in teardown.
  std::shared_ptr<MoeStreamDeviceBackend> backend;
  CacheGroupSpec spec;
  LutMoeRecordLayout layout;
  std::shared_ptr<CacheRing> staging;
  std::vector<Bank> banks;
  std::vector<MoeStreamDeviceAllocation> device;
  MoeStreamMappedAllocation mapped;
  moe_cache::Mailbox* mailbox = nullptr;
  moe_cache::View view{};
  uint8_t* dedicated = nullptr;
  float* scales = nullptr;
  uint64_t device_bytes = 0;
  std::mutex region_mutex;  // NOLINT(build/c++11)
  uint8_t* borrowed = nullptr;
  int borrowed_slots = 0;
  std::mutex status_mutex;  // NOLINT(build/c++11)

  // Host slots are immutable after validation unless the host tier is LRU.
  // No LRU address is ever published to the device directory.
  bool lru = false;
  int capacity = 0;
  int used = 0;
  std::vector<int> slot_of;
  std::vector<Slot> slots;
  std::list<int> age;
  std::vector<MoeStreamMappedAllocation> chunks;
  std::atomic<uint64_t> pinned_bytes{0};
  // Pinning may block. A separate worker grows the pool while misses can
  // still be served via the ring. Never wait on it to satisfy a request.
  std::unique_ptr<streaming::IoExecutor> allocator;
  MoeStreamMappedAllocation next_chunk;
  std::atomic<bool> chunk_ready{false};
  int growing = 0;
  // The growth of the tier, on the session's clock (microseconds): when the
  // chunk that is being pinned was asked for, the earliest start of the next
  // one after a chunk (its pace) and after a chunk that could not be pinned
  // (with the wait that it took, 0 if the last chunk was pinned), and when
  // the group last had a request.
  uint64_t grow_started_us = 0;
  uint64_t grow_paced_us = 0;
  uint64_t grow_retry_us = 0;
  uint64_t grow_backoff_us = 0;
  uint64_t last_request_us = 0;
  int warm_key = 0;
  bool warming = false;
  int reads = 0;
  // Copies to the device that have started and not completed.
  int uploads = 0;
  // The ring had no span for a record when it was last asked, at this
  // release epoch: it has none until the epoch changes.
  bool ring_full = false;
  uint64_t ring_full_epoch = 0;
  uint32_t last_request = 0;
  std::deque<PendingFill> pending;
  std::vector<ExpertRecordSource*> polling;
  std::atomic<bool> ingested{false};

  Expected<void> Initialize();
  Expected<void> OpenBanks(std::vector<float>& tensor_scales);
  Expected<void> InitializeDevice(const std::vector<float>& tensor_scales);
  Expected<void*> Allocate(size_t bytes);
  void AddChunk(MoeStreamMappedAllocation chunk, int count);
  int ChunkSlots() const;
  void Grow();
  void MaybeGrow();
  void ChunkDone(bool pinned);
  int Reserve(int key);
  bool Serve(bool* polling_in_flight);
  void Read(Fill fill, Buffer buffer,
            std::shared_ptr<CacheFillTiming> timing = nullptr);
  void Upload(Fill fill, Buffer buffer,
              std::shared_ptr<CacheFillTiming> timing = nullptr);
  void Queue(MigrationTask task, Buffer buffer);
  void Complete(std::function<void()> done);
  void Fail(moe_cache::Error error, int key, int slot = 0);
};

Expected<void> MoeStreamSession::CacheGroupState::Initialize() {
  uint64_t bytes = 0;
  for (const auto& bank : spec.banks) {
    auto parsed = ReadCacheBankLayout(bank, session.cache_source_factory_);
    if (!parsed) return parsed.Error();
    if (bytes && !SameLayout(layout, *parsed)) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "LUT cache bank layouts do not match");
    }
    layout = *parsed;
    if (layout.num_experts > moe_cache::kMaxFills ||
        spec.banks.size() > moe_cache::kMaxKeys / layout.num_experts ||
        spec.top_k > static_cast<int>(layout.num_experts)) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "LUT cache geometry exceeds planner capacity");
    }
    bytes += bank.bank_length;
  }
  // The session's ring, pinned by its first cache group. A record is read
  // into it whole, at its alignment.
  staging = session.cache_ring_;
  if (!staging) {
    auto ring = CacheRing::Create(session.config_, backend);
    if (!ring) return ring.Error();
    staging = *ring;
  }
  const size_t slack = layout.record_alignment > staging->ring.granule_bytes()
                           ? layout.record_alignment - 1
                           : 0;
  if (layout.record_stride + slack > staging->ring.capacity_bytes()) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "A LUT record of " + std::to_string(layout.record_stride) +
                     " bytes aligned to " +
                     std::to_string(layout.record_alignment) +
                     " does not fit the cache I/O ring of " +
                     std::to_string(staging->ring.capacity_bytes()) +
                     " bytes");
  }
  const int keys = spec.banks.size() * layout.num_experts;
  const auto memory = spec.memory ? *spec.memory
                                  : streaming::QueryMemoryAvailability();
  const uint64_t total = std::max(bytes, spec.total_bank_bytes);
  lru = streaming::IsRamPoor(total, memory.available_bytes);
  const int64_t limit = session.config_.host_staging_bytes;
  const auto requested = limit < 0 ? std::nullopt
                                   : std::optional<uint64_t>(limit);
  const uint64_t budget = streaming::HostTierBudgetBytes(total, memory,
                                                          requested);
  const uint64_t reserved = session.reserved_cache_host_bytes_ +
                            session.allocated_host_ring_bytes_;
  if (budget > reserved) {
    capacity = std::min<uint64_t>(keys, (budget - reserved) /
                                            layout.record_stride);
  }
  // An explicit partial host tier paired with required direct I/O has no page
  // cache backing the unpinned remainder, so manage it as an evicting LRU tier.
  if (!lru && limit > 0 && capacity > 0 && capacity < keys &&
      spec.direct_io == DirectIoMode::kRequired) {
    lru = true;
  }
  if (capacity) {
    // A first chunk that cannot be pinned now, because the host is short of
    // memory or the pin fails, is not a failed read and not the end of the
    // tier: the ring serves, and the chunk is tried again (ChunkDone()).
    const int count = std::min(capacity, ChunkSlots());
    bool pinned = false;
    if (streaming::CanGrowHostTier(memory.available_bytes)) {
      auto chunk = backend->AllocateMapped(
          size_t(count) * layout.record_stride, layout.record_alignment);
      if (chunk) {
        AddChunk(*chunk, count);
        pinned = true;
      }
    }
    if (!pinned || count < capacity) {
      allocator = std::make_unique<streaming::IoExecutor>(1);
    }
    if (!pinned) ChunkDone(false);
  }
  slot_of.assign(keys, -1);
  if (!session.config_.prefetch_initial_window || lru) warm_key = keys;
  std::vector<float> tensor_scales(2 * keys);
  auto opened = OpenBanks(tensor_scales);
  if (!opened) return opened.Error();
  return InitializeDevice(tensor_scales);
}

Expected<void> MoeStreamSession::CacheGroupState::OpenBanks(
    std::vector<float>& tensor_scales) {
  const auto geometry = layout.geometry();
  const auto ring_mode = streaming::CacheDirectIoMode(spec.direct_io, lru,
                                                      false);
  const auto tier_mode = streaming::CacheDirectIoMode(spec.direct_io, lru,
                                                      true);
  for (const auto& bank : spec.banks) {
    const auto open = [&](DirectIoMode mode,
                          std::unique_ptr<ExpertRecordSource>& dst)
        -> Expected<void> {
      auto source = session.cache_source_factory_(
          bank.external_buffer_id, geometry, bank.bank_length,
          session.io_executor_.get(), mode);
      if (!source) return source.Error();
      if (!*source) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "Record source factory returned null");
      }
      const auto actual = (*source)->geometry();
      if (actual.base_offset != geometry.base_offset ||
          actual.record_stride != geometry.record_stride ||
          actual.record_alignment != geometry.record_alignment ||
          actual.num_records != geometry.num_records) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "Record source does not match LUT bank geometry");
      }
      dst = std::move(*source);
      return {};
    };
    Bank sources;
    auto opened = open(ring_mode, sources.ring);
    if (!opened) return opened.Error();
    if (capacity && tier_mode != ring_mode) {
      opened = open(tier_mode, sources.tier);
      if (!opened) return opened.Error();
    }
    auto read = ReadTensorScales(
        *sources.ring, layout,
        tensor_scales.data() + banks.size() * 2 * layout.num_experts);
    if (!read) return read.Error();
    sources.ring->HintDestinationRange(staging->allocation.host_ptr,
                                       staging->ring.capacity_bytes());
    banks.push_back(std::move(sources));
  }
  return {};
}

Expected<void*> MoeStreamSession::CacheGroupState::Allocate(size_t bytes) {
  auto block = backend->AllocateDevice(bytes, alignof(moe_cache::Control));
  if (!block) return block.Error();
  device.push_back(*block);
  device_bytes += bytes;
  return block->device_ptr;
}

Expected<void> MoeStreamSession::CacheGroupState::InitializeDevice(
    const std::vector<float>& tensor_scales) {
  const int layers = banks.size();
  const int experts = layout.num_experts;
  const int n = spec.n0 + spec.nb_max;
  const int minimum = moe_stream_budget::MinimumSlots(spec.top_k);
  // What a prefill batch may take of the pool for its misses: what the pool
  // has beyond its minimum, but at least a row's experts, and two slots for
  // the two halves that the waves of a batch alternate between.
  const int width =
      std::min(experts, std::max({spec.n0 - minimum, spec.top_k, 2}));
  const size_t bytes = moe_cache::StorageBytes(layers, experts, n, width);
  if (!bytes || spec.n0 > SIZE_MAX / layout.record_stride) {
    return Error(kLiteRtStatusErrorInvalidArgument, "Invalid cache capacity");
  }
  auto box = backend->AllocateMapped(sizeof(moe_cache::Mailbox),
                                     alignof(moe_cache::Mailbox));
  if (!box) return box.Error();
  mapped = *box;
  mailbox = new (mapped.host_ptr) moe_cache::Mailbox{};
  mailbox->wait_timeout_ticks = session.wait_timeout_ticks_.load();
  mailbox->stale_poll_limit = session.stale_poll_limit_.load();

  auto storage = Allocate(bytes);
  if (!storage) return storage.Error();
  auto region = Allocate(size_t(spec.n0) * layout.record_stride);
  if (!region) return region.Error();
  dedicated = static_cast<uint8_t*>(*region);
  const size_t scale_bytes = tensor_scales.size() * sizeof(float);
  auto table = Allocate(scale_bytes);
  if (!table) return table.Error();
  scales = static_cast<float*>(*table);
  auto copied =
      backend->UploadInitial(scales, tensor_scales.data(), scale_bytes);
  if (!copied) return copied.Error();
  float decay[moe_cache::kDecaySize];
  moe_cache::InitDecay(decay);
  auto decay_device = Allocate(sizeof(decay));
  if (!decay_device) return decay_device.Error();
  copied = backend->UploadInitial(*decay_device, decay, sizeof(decay));
  if (!copied) return copied.Error();

  view = moe_cache::MakeView(*storage, layers, experts, n, width,
                             layout.record_stride,
                             static_cast<float*>(*decay_device),
                             static_cast<moe_cache::Mailbox*>(box->device_ptr));
  // Build an aligned host image, including the initially detached range.
  // Only the device plans, attaches and detaches slots after this upload.
  using Block = moe_cache::Control;
  std::vector<Block> image((bytes + sizeof(Block) - 1) / sizeof(Block));
  auto initial = moe_cache::MakeView(image.data(), layers, experts, n, width,
                                      layout.record_stride, decay, mailbox);
  moe_cache::Init(initial);
  moe_cache::DetachRange(initial, spec.n0, n);
  initial.control->base[0] = dedicated;
  initial.control->slots[0] = spec.n0;
  initial.control->inline_fill_max = spec.inline_fill_max;
  return backend->UploadInitial(*storage, image.data(), bytes);
}

void MoeStreamSession::CacheGroupState::AddChunk(
    MoeStreamMappedAllocation chunk, int count) {
  chunks.push_back(chunk);
  for (int i = 0; i < count; ++i) {
    const size_t offset = size_t(i) * layout.record_stride;
    Slot slot{};
    slot.host = static_cast<uint8_t*>(chunk.host_ptr) + offset;
    slot.mapped = static_cast<uint8_t*>(chunk.device_ptr) + offset;
    slots.push_back(slot);
  }
  pinned_bytes.fetch_add(size_t(count) * layout.record_stride,
                         std::memory_order_relaxed);
}

// The slots of one chunk of the host tier: at least one record.
int MoeStreamSession::CacheGroupState::ChunkSlots() const {
  const uint64_t slots_per_chunk =
      static_cast<uint64_t>(session.config_.cache_host_chunk_bytes) /
      layout.record_stride;
  return static_cast<int>(std::clamp<uint64_t>(slots_per_chunk, 1, 1 << 20));
}

// Pinning a chunk holds a lock of the device's driver for as long as it
// takes, and every launch of the transfer thread waits for it: a fill that is
// under way while a chunk is pinned arrives that much later, with a layer
// waiting for it. So:
//   - The tier grows a chunk at a time, ahead of need (when less than a
//     chunk of it is free), and a chunk is started only at a moment when
//     this group has no fill under way.
//   - A group in use spends a bounded share of its time pinning: after a
//     chunk that took t, the next starts no sooner than
//     t * (100 - duty) / duty later. Until then the misses that the tier
//     has no slot for go through the ring. A group that has had no request
//     for cache_host_grow_idle_us stalls nobody and does not wait.
//   - A chunk that could not be pinned is tried again later (ChunkDone()).
void MoeStreamSession::CacheGroupState::MaybeGrow() {
  if (growing || !allocator || slots.size() >= static_cast<size_t>(capacity)) {
    return;
  }
  if (!pending.empty() || reads || uploads) return;
  if (static_cast<int>(slots.size()) - used >= ChunkSlots()) return;
  const uint64_t now = session.ElapsedUs();
  if (now < grow_retry_us) return;
  const bool idle =
      now - last_request_us >=
      static_cast<uint64_t>(session.config_.cache_host_grow_idle_us);
  if (now < grow_paced_us && !idle) return;
  Grow();
}

// The chunk that was being pinned is there (`pinned`), or it is not: the
// host had too little memory left, or the pin failed. Then the tier keeps
// its capacity and tries again, after a wait that doubles from
// cache_host_grow_retry_ms up to kMoeStreamCacheHostGrowRetryCap times it.
void MoeStreamSession::CacheGroupState::ChunkDone(bool pinned) {
  const uint64_t now = session.ElapsedUs();
  const MoeStreamSessionConfig& config = session.config_;
  if (pinned) {
    const uint64_t took = now - grow_started_us;
    const uint64_t duty = config.cache_host_grow_duty_pct;
    grow_paced_us = now + took * (100 - duty) / duty;
    if (grow_backoff_us) {
      std::fprintf(stderr,
                   "MoeStreamSession: LUT cache group %u: the host tier grows "
                   "again, at %zu of %d records\n",
                   spec.banks.empty() ? 0u : spec.banks[0].external_buffer_id,
                   slots.size(), capacity);
    }
    grow_backoff_us = 0;
    return;
  }
  const uint64_t first =
      static_cast<uint64_t>(config.cache_host_grow_retry_ms) * 1000;
  if (grow_backoff_us == 0) {
    // Once per run of failures, as the session reports its other trouble.
    std::fprintf(stderr,
                 "MoeStreamSession: LUT cache group %u: cannot pin more of the "
                 "host tier now, at %zu of %d records; the I/O ring serves the "
                 "rest and the tier is tried again\n",
                 spec.banks.empty() ? 0u : spec.banks[0].external_buffer_id,
                 slots.size(), capacity);
    grow_backoff_us = first;
  } else {
    grow_backoff_us = std::min(2 * grow_backoff_us,
                               first * kMoeStreamCacheHostGrowRetryCap);
  }
  grow_retry_us = now + grow_backoff_us;
}

void MoeStreamSession::CacheGroupState::Grow() {
  if (growing || slots.size() >= static_cast<size_t>(capacity)) return;
  growing = std::min<int>(capacity - slots.size(), ChunkSlots());
  grow_started_us = session.ElapsedUs();
  allocator->Submit([this, count = growing](bool cancelled) {
    const auto memory = spec.memory ? *spec.memory
                                    : streaming::QueryMemoryAvailability();
    if (!cancelled && streaming::CanGrowHostTier(memory.available_bytes)) {
      auto chunk = backend->AllocateMapped(size_t(count) * layout.record_stride,
                                           layout.record_alignment);
      if (chunk) next_chunk = *chunk;
    }
    chunk_ready.store(true, std::memory_order_release);
  });
}

// Reserve a read target. Prefer unused slots. On a memory-poor host only,
// take the oldest slot that is neither being read nor a live copy source.
int MoeStreamSession::CacheGroupState::Reserve(int key) {
  int index = -1;
  if (used < static_cast<int>(slots.size())) {
    index = used++;
  } else if (lru) {
    for (int candidate : age) {
      const auto& slot = slots[candidate];
      if (slot.reading || slot.uploads) continue;
      index = candidate;
      slot_of[slot.key] = -1;
      age.erase(slot.position);
      break;
    }
  }
  if (index < 0) return -1;
  auto& slot = slots[index];
  if (lru) slot.position = age.insert(age.end(), index);
  slot.key = key;
  slot.reading = true;
  slot_of[key] = index;
  return index;
}

void MoeStreamSession::CacheGroupState::Fail(moe_cache::Error error, int key,
                                             int slot) {
  std::lock_guard<std::mutex> lock(status_mutex);  // NOLINT(build/c++11)
  if (MoeStreamLoadAcquireU32(&mailbox->host_status)) return;
  const bool io =
      error == moe_cache::kIoError || error == moe_cache::kBadRecord;
  const char* name = "host_failed";
  switch (error) {
    case moe_cache::kIoError: name = "io_error"; break;
    case moe_cache::kBadRecord: name = "bad_record"; break;
    case moe_cache::kHostStopped: name = "host_stopped"; break;
    case moe_cache::kProtocol: name = "protocol_error"; break;
    default: break;
  }
  if (session.LatchError(io ? kLiteRtStatusErrorFileIO
                            : kLiteRtStatusErrorRuntimeFailure,
                         std::string("MoeStreamSession cache error: ") + name +
                             " key=" + std::to_string(key)) &&
      error != moe_cache::kHostStopped) {
    session.errors_.fetch_add(1, std::memory_order_relaxed);
  }
  const uint32_t packed = MoeStreamPackStatus(
      error, slot >= 0 ? static_cast<uint32_t>(slot) : 0u);
  MoeStreamStoreReleaseU32(&mailbox->host_status, packed);
}

void MoeStreamSession::CacheGroupState::Complete(std::function<void()> done) {
  Completion completion;
  completion.kind = Completion::kCacheDone;
  completion.cache_done = std::move(done);
  session.PushCompletion(std::move(completion));
}

void MoeStreamSession::CacheGroupState::Queue(MigrationTask task,
                                               Buffer buffer) {
  task.cache_done = [this, buffer, key = task.expert, slot = task.slot,
                     bytes = task.bytes](LiteRtStatus status) {
    Complete([this, buffer, key, slot, bytes, status] {
      if (status != kLiteRtStatusOk) {
        // A failed start or event query doesn't prove the copy stopped.
        // Leave its buffer pinned until transfer stream teardown.
        Fail(moe_cache::kHostFailed, key, bytes ? slot : 0);
        return;
      }
      if (!bytes) return;  // Directory publication, no upload.
      --uploads;
      session.h2d_copies_.fetch_add(1, std::memory_order_relaxed);
      session.h2d_bytes_.fetch_add(bytes, std::memory_order_relaxed);
      if (buffer.slot >= 0) {
        --slots[buffer.slot].uploads;
      } else {
        staging->ring.Release(buffer.span);
      }
    });
  };
  {
    std::lock_guard<std::mutex> lock(  // NOLINT(build/c++11)
        session.transfer_mutex_);
    session.pending_migrations_.push_back(std::move(task));
  }
  session.transfer_cv_.notify_one();
}

void MoeStreamSession::CacheGroupState::Upload(
    Fill fill, Buffer buffer, std::shared_ptr<CacheFillTiming> timing) {
  MigrationTask task;
  task.expert = fill.key;
  task.slot = fill.slot;
  task.bytes = layout.record_stride;
  task.src_host = buffer.data;
  if (fill.slot < spec.n0) {
    task.dst_device = dedicated + fill.slot * view.slot_stride;
  } else {
    const int offset = fill.slot - spec.n0;
    std::lock_guard<std::mutex> lock(region_mutex);  // NOLINT(build/c++11)
    if (borrowed == nullptr || offset >= borrowed_slots) {
      if (buffer.slot < 0) staging->ring.Release(buffer.span);
      Fail(moe_cache::kProtocol, fill.key, fill.slot);
      return;
    }
    task.dst_device = borrowed + offset * view.slot_stride;
  }
  task.ready_table = view.ready;
  task.ready_expected = fill.ready_word;
  task.ready_desired = moe_cache::Published(fill.ready_word);
  task.is_cache_push = true;
  task.cache_view = view;
  task.cache_fill = fill;
  task.cache_bank = buffer.bank;
  task.src_mapped = buffer.mapped;
  task.fill_timing = std::move(timing);
  ++uploads;
  if (buffer.slot >= 0) {
    ++slots[buffer.slot].uploads;
  } else {
    staging->ring.BeginUpload(buffer.span);
  }
  Queue(std::move(task), buffer);
}

void MoeStreamSession::CacheGroupState::Read(
    Fill fill, Buffer buffer, std::shared_ptr<CacheFillTiming> timing) {
  auto& bank = banks[fill.key / view.experts];
  auto* source = buffer.slot >= 0 && bank.tier ? bank.tier.get()
                                              : bank.ring.get();
  if (source->is_polling() &&
      std::find(polling.begin(), polling.end(), source) == polling.end()) {
    polling.push_back(source);
  }
  ++reads;
  source->ReadRecordAsync(fill.key % view.experts, buffer.data,
                          [this, fill, buffer, timing = std::move(timing)](
                              LiteRtStatus status) {
    const bool valid = status == kLiteRtStatusOk &&
                       ValidScales(layout, buffer.data);
    if (timing) {
      timing->read_done_us.store(session.ElapsedUs(),
                                 std::memory_order_relaxed);
      timing->read_done_hb.store(MoeStreamLoadAcquireU32(&mailbox->heartbeat),
                                 std::memory_order_relaxed);
      timing->has_read_done.store(true, std::memory_order_release);
    }
    Complete([this, fill, buffer, status, valid, timing] {
      --reads;
      if (MoeStreamLoadAcquireU32(&mailbox->host_status)) {
        if (buffer.slot < 0) staging->ring.Release(buffer.span);
        return;
      }
      if (!valid) {
        if (buffer.slot < 0) staging->ring.Release(buffer.span);
        Fail(status == kLiteRtStatusOk ? moe_cache::kBadRecord
                                       : moe_cache::kIoError,
             fill.key, fill.slot);
        return;
      }
      if (buffer.slot >= 0) {
        auto& slot = slots[buffer.slot];
        slot.reading = false;
        if (!lru) {
          // Publish once, before the ready CAS for this key. The address
          // stays valid even while the corresponding device slot is reused.
          MigrationTask publish;
          publish.expert = publish.slot = fill.key;
          publish.ready_table = view.t1_dir;
          publish.ready_desired = reinterpret_cast<uintptr_t>(slot.mapped);
          Queue(std::move(publish), {});
        }
      }
      if (fill.slot < 0) {
        warming = false;
      } else {
        Upload(fill, buffer, timing);
      }
    });
  });
}

bool MoeStreamSession::CacheGroupState::Serve(bool* polling_in_flight) {
  bool work = false;
  // Only poll sources with live reads. An idle session need not visit each
  // layer or enter the kernel just to check the request sequence.
  const auto poll_active = [&]() {
    for (size_t i = 0; i < polling.size();) {
      auto* source = polling[i];
      if (source->PollCompletions() > 0u) work = true;
      if (source->in_flight() > 0u) {
        ++i;
      } else {
        polling[i] = polling.back();
        polling.pop_back();
      }
    }
  };
  poll_active();
  if (MoeStreamLoadAcquireU32(&mailbox->host_status) ||
      MoeStreamLoadAcquireU32(&mailbox->device_status)) {
    if (!polling.empty() && polling_in_flight != nullptr) {
      *polling_in_flight = true;
    }
    return work;
  }
  if (chunk_ready.exchange(false, std::memory_order_acquire)) {
    const bool pinned = next_chunk.raw_alloc != nullptr;
    if (pinned) {
      AddChunk(next_chunk, growing);
      next_chunk = {};
    }
    ChunkDone(pinned);
    growing = 0;
  }
  const uint32_t seq = MoeStreamLoadAcquireU32(&mailbox->request_seq);
  if (seq != last_request) {
    // Validate and copy the complete batch before queuing any work or
    // publication: a malformed fill must leave nothing copied or published,
    // and a ready CAS may let the device overwrite this mailbox before its
    // event is polled.
    const uint32_t count = mailbox->count;
    const bool bank = (mailbox->flags & moe_cache::kRequestBank) != 0;
    if (!pending.empty() || seq != last_request + 1 || count == 0 ||
        count > moe_cache::kMaxFills) {
      Fail(moe_cache::kProtocol, -1, 0);
      return true;
    }
    int mirrored_slots = spec.n0;
    {
      std::lock_guard<std::mutex> lock(region_mutex);  // NOLINT(build/c++11)
      if (borrowed != nullptr && borrowed_slots > 0) {
        mirrored_slots += borrowed_slots;
      }
    }
    const uint64_t seen_us = session.ElapsedUs();
    last_request_us = seen_us;
    const uint32_t seen_hb = MoeStreamLoadAcquireU32(&mailbox->heartbeat);
    std::vector<Fill> batch;
    batch.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
      const Fill f = mailbox->fills[i];
      if (f.key < 0 || f.key >= view.layers * view.experts || f.slot < 0 ||
          f.slot >= mirrored_slots || moe_cache::Key(f.ready_word) != f.key ||
          moe_cache::GetState(f.ready_word) != moe_cache::kPending) {
        Fail(moe_cache::kProtocol, f.key, f.slot);
        return true;
      }
      batch.push_back(f);
    }
    for (const Fill& f : batch) {
      auto timing = std::make_shared<CacheFillTiming>();
      timing->request_seq = seq;
      timing->key = f.key;
      timing->slot = f.slot;
      timing->seen_us = seen_us;
      timing->seen_hb = seen_hb;
      timing->mailbox = mailbox;
      session.NoteCacheFillSeen(timing);
      pending.push_back(PendingFill{f, std::move(timing), bank});
    }
    last_request = seq;
    MoeStreamStoreReleaseU32(&mailbox->served_seq, seq);
    work = true;
  }
  // Serve the pending fills in order, but let none hold up one behind it
  // that needs less: a fill whose record a host slot already holds is a copy
  // with no read, which starts even while the fills before it wait for a read
  // of their key to finish or for the ring to have room.
  for (auto it = pending.begin(); it != pending.end();) {
    const Fill f = it->fill;
    Buffer buffer;
    buffer.bank = it->bank;
    buffer.slot = slot_of[f.key];
    if (buffer.slot >= 0) {
      auto& slot = slots[buffer.slot];
      if (slot.reading) {  // A background read already owns the key.
        ++it;
        continue;
      }
      if (lru) age.splice(age.end(), age, slot.position);
      buffer.data = slot.host;
      buffer.mapped = slot.mapped;
      session.victim_host_hits_.fetch_add(1, std::memory_order_relaxed);
      auto timing = std::move(it->timing);
      if (timing) {
        timing->read_done_us.store(session.ElapsedUs(),
                                   std::memory_order_relaxed);
        timing->read_done_hb.store(MoeStreamLoadAcquireU32(&mailbox->heartbeat),
                                   std::memory_order_relaxed);
        timing->has_read_done.store(true, std::memory_order_release);
      }
      Upload(f, buffer, std::move(timing));
    } else {
      if (reads >= kReadDepth) {
        ++it;
        continue;
      }
      buffer.slot = Reserve(f.key);
      if (buffer.slot >= 0) {
        buffer.data = slots[buffer.slot].host;
        buffer.mapped = slots[buffer.slot].mapped;
      } else {
        // Every record of the group asks the ring for the same size. Once it
        // has none, it has none until a span is released: do not ask again
        // before, here or for the fills behind this one.
        PinnedIoRing& ring = staging->ring;
        const uint64_t epoch = ring.release_epoch();
        if (ring_full && epoch == ring_full_epoch) {
          ++it;
          continue;
        }
        const size_t alignment = layout.record_alignment;
        const size_t extra =
            alignment > ring.granule_bytes() ? alignment - 1 : 0;
        buffer.span = ring.TryAcquire(layout.record_stride + extra);
        ring_full = buffer.span.empty();
        if (ring_full) {  // Backpressure until an upload ends.
          ring_full_epoch = epoch;
          ++it;
          continue;
        }
        auto address = reinterpret_cast<uintptr_t>(buffer.span.data);
        buffer.data = reinterpret_cast<uint8_t*>((address + alignment - 1) &
                                                 ~(alignment - 1));
        const size_t ring_offset = static_cast<size_t>(
            buffer.data -
            static_cast<const uint8_t*>(staging->allocation.host_ptr));
        buffer.mapped =
            static_cast<uint8_t*>(staging->allocation.device_ptr) + ring_offset;
      }
      Read(f, buffer, std::move(it->timing));
    }
    it = pending.erase(it);
    work = true;
  }
  MaybeGrow();
  // Warm one immutable record at a time, only behind demand reads. A warm
  // fill publishes the directory entry but owns no device slot.
  if (pending.empty() && !warming && !reads && used < capacity) {
    const int keys = view.layers * view.experts;
    while (warm_key < keys && slot_of[warm_key] >= 0) ++warm_key;
    if (warm_key < keys) {
      const int slot = Reserve(warm_key);
      if (slot >= 0) {
        warming = true;
        Read({warm_key++, -1, 0}, {slot, {}, slots[slot].host});
        session.prefetches_.fetch_add(1, std::memory_order_relaxed);
        work = true;
      }
    }
  }
  if (!polling.empty()) {
    poll_active();
    if (!polling.empty() && polling_in_flight != nullptr) {
      *polling_in_flight = true;
    }
  }
  return work;
}

Expected<MoeStreamSession::CacheGroupHandle> MoeStreamSession::AttachCacheGroup(
    const CacheGroupSpec& spec) {
  if (spec.banks.empty() || spec.top_k < 1 || spec.top_k > 32 ||
      spec.nb_max < 0 || spec.nb_max > moe_cache::kMaxKeys ||
      spec.n0 > moe_cache::kMaxKeys - spec.nb_max || spec.inline_fill_max < 0 ||
      spec.inline_fill_max > moe_cache::kMaxFills || !cache_source_factory_) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Invalid cache group specification or missing source");
  }
  const int minimum = moe_stream_budget::MinimumSlots(spec.top_k);
  if (spec.n0 < minimum) {
    return Error(kLiteRtStatusErrorMemoryAllocationFailure,
                 "Dedicated cache is below the minimum of " +
                     std::to_string(minimum) + " slots");
  }
  std::unordered_set<uint32_t> ids;
  std::shared_ptr<CacheGroupState> state;
  CacheGroupHandle cache;
  bool trigger_calibration = false;
  {
    std::lock_guard<std::mutex> lock(groups_mutex_);  // NOLINT(build/c++11)
    if (stop_called_.load(std::memory_order_acquire)) {
      return Error(kLiteRtStatusErrorRuntimeFailure, "Session is stopped");
    }
    if (!backend_->SupportsDeviceTier() || !backend_->SupportsReadyTable()) {
      return Error(kLiteRtStatusErrorUnsupported,
                   "Cache groups require device storage and ready publication");
    }
    CacheGroupHandle existing;
    for (const auto& bank : spec.banks) {
      const auto id = bank.external_buffer_id;
      if (!ids.insert(id).second || groups_by_id_.count(id) ||
          pool_groups_by_id_.count(id)) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "Duplicate cache bank or bank attached as another kind");
      }
      auto found = cache_groups_by_id_.find(id);
      if (found != cache_groups_by_id_.end()) existing = found->second;
    }
    if (existing) {
      const auto& old = existing.state_->spec;
      bool same = spec.banks.size() == old.banks.size() &&
                  old.top_k == spec.top_k && old.n0 == spec.n0 &&
                  old.nb_max == spec.nb_max &&
                  old.direct_io == spec.direct_io &&
                  old.inline_fill_max == spec.inline_fill_max &&
                  old.total_bank_bytes == spec.total_bank_bytes;
      for (const auto& bank : spec.banks) {
        const int layer = existing.layer(bank.external_buffer_id);
        if (layer < 0 || old.banks[layer].bank_length != bank.bank_length) {
          same = false;
        }
      }
      if (same) return existing;
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Conflicting cache group for an attached bank");
    }
    state = std::make_shared<CacheGroupState>(*this, spec);
    auto initialized = state->Initialize();
    if (!initialized) return initialized.Error();
    if (stop_called_.load(std::memory_order_acquire)) {
      return Error(kLiteRtStatusErrorRuntimeFailure, "Session is stopped");
    }
    // Commit all the banks together. A failed attachment leaves no partial
    // class, no debit to the staging budget and no work on either thread.
    cache = CacheGroupHandle(state);
    cache_ring_ = state->staging;
    cache_ring_bytes_ = cache_ring_->ring.capacity_bytes();
    reserved_cache_host_bytes_ +=
        uint64_t{static_cast<uint32_t>(state->capacity)} *
        cache.record_stride();
    cache_groups_.push_back(cache);
    for (uint32_t id : ids) cache_groups_by_id_.emplace(id, cache);
    trigger_calibration = config_.enable_calibration;
  }

  bool stopped_before_push = false;
  {
    std::unique_lock<std::mutex> handoff(  // NOLINT(build/c++11)
        new_groups_mutex_);
    if (stop_server_.load(std::memory_order_acquire)) {
      stopped_before_push = true;
    } else {
      pending_new_cache_groups_.push_back(cache);
      has_new_groups_.store(true, std::memory_order_release);
      attach_cv_.wait(handoff, [this, &cache] {
        return cache.ingested() ||
               stop_server_.load(std::memory_order_acquire) ||
               paused_.load(std::memory_order_acquire);
      });
    }
  }
  if (stopped_before_push) {
    std::lock_guard<std::mutex> glock(groups_mutex_);  // NOLINT(build/c++11)
    const uint64_t reserved_delta =
        uint64_t{static_cast<uint32_t>(state->capacity)} *
        cache.record_stride();
    if (reserved_cache_host_bytes_ >= reserved_delta) {
      reserved_cache_host_bytes_ -= reserved_delta;
    }
    for (uint32_t id : ids) {
      auto it = cache_groups_by_id_.find(id);
      if (it != cache_groups_by_id_.end() && it->second.state_ == state) {
        cache_groups_by_id_.erase(it);
      }
    }
    cache_groups_.erase(
        std::remove_if(cache_groups_.begin(), cache_groups_.end(),
                       [&](const CacheGroupHandle& h) {
                         return h.state_ == state;
                       }),
        cache_groups_.end());
    return Error(kLiteRtStatusErrorRuntimeFailure, "Session is stopped");
  }

  if (trigger_calibration) {
    std::lock_guard<std::mutex> transfer(  // NOLINT(build/c++11)
        transfer_mutex_);
    if (!stop_transfer_.load(std::memory_order_acquire) &&
        !calibration_requested_) {
      calibration_requested_ = true;
      calibration_owner_ = state;
      calibration_heartbeat_dev_ = &cache.device_mailbox()->heartbeat;
      calibration_host_status_host_ = &state->mailbox->host_status;
      calibration_stale_limit_host_ = &state->mailbox->stale_poll_limit;
      transfer_cv_.notify_one();
    }
  }
  return cache;
}

Expected<MoeStreamSession::CacheGroupHandle> MoeStreamSession::FindCacheGroup(
    uint32_t external_buffer_id) const {
  std::lock_guard<std::mutex> lock(groups_mutex_);  // NOLINT(build/c++11)
  auto it = cache_groups_by_id_.find(external_buffer_id);
  if (it == cache_groups_by_id_.end()) {
    return Error(kLiteRtStatusErrorNotFound, "LUT cache bank not attached");
  }
  return it->second;
}

bool MoeStreamSession::has_cache_groups() const {
  std::lock_guard<std::mutex> lock(groups_mutex_);  // NOLINT(build/c++11)
  return !cache_groups_.empty();
}

moe_cache::View MoeStreamSession::CacheGroupHandle::view() const {
  return state_ ? state_->view : moe_cache::View{};
}

LutMoeRecordLayout MoeStreamSession::CacheGroupHandle::layout() const {
  return state_ ? state_->layout : LutMoeRecordLayout{};
}

moe_cache::Mailbox* MoeStreamSession::CacheGroupHandle::host_mailbox() const {
  return state_ ? state_->mailbox : nullptr;
}

uint8_t* MoeStreamSession::CacheGroupHandle::dedicated() const {
  return state_ ? state_->dedicated : nullptr;
}

int MoeStreamSession::CacheGroupHandle::n0() const {
  return state_ ? state_->spec.n0 : 0;
}

int MoeStreamSession::CacheGroupHandle::inline_fill_max() const {
  return state_ ? state_->spec.inline_fill_max : 0;
}

int MoeStreamSession::CacheGroupHandle::layer(uint32_t id) const {
  if (!state_) return -1;
  for (int i = 0; i < state_->view.layers; ++i) {
    if (state_->spec.banks[i].external_buffer_id == id) return i;
  }
  return -1;
}

const float* MoeStreamSession::CacheGroupHandle::device_tensor_scales(
    int layer) const {
  if (!state_ || layer < 0 || layer >= state_->view.layers) return nullptr;
  return state_->scales + 2 * layer * state_->view.experts;
}

Expected<void> MoeStreamSession::CacheGroupHandle::SetBorrowedRegion(
    uint8_t* base, int slots) const {
  if (!state_ || slots < 0 || slots > state_->spec.nb_max ||
      (slots && (!base || reinterpret_cast<uintptr_t>(base) % 16))) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Invalid borrowed cache region");
  }
  std::lock_guard<std::mutex> lock(  // NOLINT(build/c++11)
      state_->region_mutex);
  state_->borrowed = base;
  state_->borrowed_slots = slots;
  return {};
}

bool MoeStreamSession::CacheGroupHandle::Serve(bool* polling_in_flight) const {
  return state_->Serve(polling_in_flight);
}

void MoeStreamSession::CacheGroupHandle::MarkIngested() const {
  state_->ingested.store(true, std::memory_order_release);
}

bool MoeStreamSession::CacheGroupHandle::ingested() const {
  return state_->ingested.load(std::memory_order_acquire);
}

void MoeStreamSession::CacheGroupHandle::PublishStopped() const {
  state_->Fail(moe_cache::kHostStopped, -1, 0);
}

void MoeStreamSession::CacheGroupHandle::Drain() const {
  state_->allocator.reset();
  for (const auto& bank : state_->banks) {
    for (auto* source : {bank.ring.get(), bank.tier.get()}) {
      if (!source) continue;
      while (source->in_flight() > 0u) {
        if (source->PollCompletions() == 0u) {
          std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
      }
    }
  }
}

bool MoeStreamSession::CacheGroupHandle::AddMetrics(
    MoeStreamMetricsSnapshot& out, int64_t hb_us) const {
  out.pinned_host_bytes += sizeof(moe_cache::Mailbox) +
                           state_->pinned_bytes.load(std::memory_order_relaxed);
  out.device_bytes += state_->device_bytes;
  bool direct = true;
  for (const auto& bank : state_->banks) {
    for (auto* source : {bank.ring.get(), bank.tier.get()}) {
      if (!source) continue;
      const auto sc = source->counters();
      out.reads += sc.reads;
      out.bytes_read += sc.bytes_read;
      out.io_wait_us += sc.io_wait_us;
      out.os_read_syscalls += sc.os_read_syscalls;
      out.short_reads += sc.short_reads;
      if (!source->direct_io()) direct = false;
    }
  }
  moe_cache::Control control{};
  if (state_->backend->ReadCacheControl(state_->view.control, &control)) {
    out.cache_hits += control.cache_hits;
    out.cache_misses += control.cache_misses;
    out.doorbells += control.doorbells;
    out.bypassed_doorbells += control.bypassed_doorbells;
    out.stalls += control.stalls;
    out.stall_us += control.stall_ticks * hb_us;
    out.victim_host_hits += control.inline_fills;
    out.inline_fills += control.inline_fills;
    out.evictions += control.evictions;
    out.bank_fills += control.bank_fills;
    out.bank_hits += control.bank_hits;
  }
  {
    std::lock_guard<std::mutex> lock(  // NOLINT(build/c++11)
        state_->region_mutex);
    out.borrowed_device_bytes +=
        static_cast<int64_t>(state_->borrowed_slots) *
        state_->layout.record_stride;
  }
  return direct;
}

MoeStreamSession::CacheRingStats MoeStreamSession::cache_ring_stats_for_test()
    const {
  std::shared_ptr<CacheRing> ring;
  {
    std::lock_guard<std::mutex> lock(groups_mutex_);  // NOLINT(build/c++11)
    ring = cache_ring_;
  }
  CacheRingStats out;
  if (!ring) return out;
  const auto c = ring->ring.counters();
  out.capacity_bytes = ring->ring.capacity_bytes();
  out.granule_bytes = ring->ring.granule_bytes();
  out.bytes_in_flight = c.bytes_in_flight;
  out.peak_bytes_in_flight = c.peak_bytes_in_flight;
  out.acquisitions = c.acquisitions;
  out.failed_acquisitions = c.failed_acquisitions;
  out.releases = c.releases;
  return out;
}

}  // namespace litert::nvidia
