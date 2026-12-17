/* Copyright 2025 Google LLC.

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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_BUFFER_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_BUFFER_H_

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <numeric>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/datatypes.h"
#include "tensor/internal/type_id.h"

namespace litert::tensor {

static constexpr size_t kCpuBufferAlignment = 64;

// Provides access to data stored in a buffer.
//
// Unlocks the buffer when destroyed.
template <class T>
class LockedBufferSpan {
 public:
  using value_type = T;
  using pointer = T*;
  using const_pointer = const T*;
  using reference = T&;
  using const_reference = const T&;
  using iterator = T*;
  using const_iterator = const T*;

  template <class Unlock>
  LockedBufferSpan(T* data, Unlock&& unlock, size_t count)
      : data_(data, std::forward<Unlock>(unlock)), bytes_(count * sizeof(T)) {}

  template <class Y, class Deleter>
  LockedBufferSpan(std::unique_ptr<Y, Deleter> data, size_t count)
      : data_(data.release(), data.get_deleter()), bytes_(count * sizeof(T)) {}

  // Returns a span over `count` elements at `data` that doesn't own or keep
  // alive the data; the caller must keep `data` valid while the span is used.
  static LockedBufferSpan Unowned(T* data, size_t count) noexcept {
    return LockedBufferSpan(std::shared_ptr<T>(), data, count);
  }

  // Returns a span over `count` elements at `data` that keeps `owner` (which
  // must own `data`) alive, without allocating a control block.
  template <class U>
  static LockedBufferSpan Aliasing(const std::shared_ptr<U>& owner, T* data,
                                   size_t count) noexcept {
    return LockedBufferSpan(owner, data, count);
  }

  static LockedBufferSpan Empty() noexcept { return Unowned(nullptr, 0); }

  // Casts the span to a specific type.
  template <class U>
  [[nodiscard]] LockedBufferSpan<U> As() const {
    static_assert(
        std::is_const_v<U> || !std::is_const_v<T>,
        "Cannot cast from a constant buffer span to a non constant one.");
    return LockedBufferSpan<U>(data_, reinterpret_cast<U*>(data_.get()),
                               bytes_ / sizeof(U));
  }

  [[nodiscard]] LockedBufferSpan SubSpan(size_t offset,
                                         size_t count = SIZE_MAX) const {
    if (offset >= size()) {
      return Empty();
    }
    const size_t sub_count = std::min(count, size() - offset);
    return LockedBufferSpan(data_, data_.get() + offset, sub_count);
  }

  T* data() const& { return data_.get(); }
  size_t size() const { return bytes_ / sizeof(T); }
  T* begin() & { return data(); }
  T* end() & { return data() + size(); }
  const T* begin() const& { return data(); }
  const T* end() const& { return data() + size(); }
  const T* cbegin() const& { return data(); }
  const T* cend() const& { return data() + size(); }

  // We delete these overloads to prevent users from keeping dangling references
  // to data by using one-liners that lock a buffer and get the data at once.
  T* data() const&& = delete;
  const T* begin() const&& = delete;
  const T* end() const&& = delete;
  const T* cbegin() const&& = delete;
  const T* cend() const&& = delete;

 private:
  template <class>
  friend class LockedBufferSpan;

  template <class U>
  LockedBufferSpan(const std::shared_ptr<U>& data, T* ptr, size_t count)
      : data_(data, ptr), bytes_(count * sizeof(T)) {}

  std::shared_ptr<T> data_;
  size_t bytes_ = 0;
};

// The main interface for buffers.
class Buffer {
 public:
  Buffer() : id_(NextBufferId()) {}
  virtual ~Buffer() = default;

  // Returns a process-unique monotonic identifier for this `Buffer` instance
  // (never reused after destruction), allowing caches to key on buffer identity
  // without raw-pointer ABA hazards.
  uint64_t id() const { return id_; }

  // Returns the type identifier of the buffer.
  //
  // This should generally be implemented as:
  //
  // ```cpp
  // internal::TypeId GetTypeId() const override {
  //   return internal::TypeId::Get<TYPE_OF_BUFFER_DERIVED_CLASS>();
  // }
  // ```
  virtual internal::TypeId GetTypeId() const = 0;

  // Returns true if the buffer concrete type corresponds to the given type
  // identifier.
  //
  // This should generally be implemented as:
  //
  // ```cpp
  // bool IsA(internal::TypeId id) const override {
  //   return id == internal::TypeId::Get<TYPE_OF_BUFFER_DERIVED_CLASS>() ||
  //      BASE_CLASS::IsA(id);
  // }
  // ```
  virtual bool IsA(internal::TypeId id) const = 0;

  // Returns the size of the buffer in bytes.
  //
  // This is the size of the span returned by `Lock()` and `LockMutable()`.
  //
  // Note: implementations should be able to answer this **without locking**.
  // The size is metadata that is expected to be available without making the
  // data accessible from the CPU, which may be costly for non-CPU buffers.
  virtual absl::StatusOr<size_t> ByteSize() const = 0;

  // Locks the buffer so that it's accessible from the CPU and returns an RAII
  // object that allows reading the data.
  //
  // Warning: the RAII object may not manage the data lifetime, only whether
  // it's accessible from the cpu or not.
  virtual LockedBufferSpan<const std::byte> Lock() = 0;

  // Locks the buffer so that it's accessible from the CPU and returns an RAII
  // object that allows reading and writing the data.
  //
  // On error, returns an empty span.
  virtual LockedBufferSpan<std::byte> LockMutable() {
    return LockedBufferSpan<std::byte>::Empty();
  }

  // Lazy unpack / repack / evict lifecycle hooks:
  //
  // Large quantized weights (such as mmap-backed GGUF matrices or deferred
  // fused weight concatenations) can stay unmaterialized until a backend needs
  // CPU bytes. Backends that repack weights into their own packed layout or
  // GPU storage can:
  //   1. Hash immutable backing bytes without unpacking via
  //      `HashDeterministicContent` (when `HasDeterministicRawHash()` is true).
  //   2. Stream quantized payload + scales/zero-points directly into
  //      fused/permuted destination buffers via `TryUnpackQuantizedInto`
  //      without allocating a full intermediate host buffer.
  //   3. Decode individual 2-D embedding rows on demand via `TryReadRowAsFp32`.
  //   4. Evict materialized host RAM (and advise `MADV_DONTNEED` on mmap pages)
  //      via `ReleaseMaterializedData` once the backend finishes repacking.
  //
  // Returns false when backed by an unmaterialized lazy source that has not
  // yet allocated host CPU storage.
  virtual bool IsMaterialized() const { return true; }

  // Returns true when `HashDeterministicContent` hashes an immutable raw
  // representation identically whether or not the buffer is materialized,
  // allowing weight caches to key on raw backing bytes without unpacking.
  virtual bool HasDeterministicRawHash() const { return false; }

  // Mixes deterministic raw content bytes into `state` via `mix_fn` without
  // materializing unpacked CPU buffers.
  virtual void HashDeterministicContent(void (* /*mix_fn*/)(uint64_t*,
                                                            const std::byte*,
                                                            size_t),
                                        uint64_t* /*state*/) const {}

  // Decodes a single 2-D row (e.g. an embedding lookup row) directly into
  // `out` as FP32 without materializing the full matrix when supported by the
  // underlying lazy buffer.
  virtual bool TryReadRowAsFp32(int /*row*/, absl::Span<float> /*out*/) const {
    return false;
  }

  // Streams a lazy quantized matrix directly into caller-provided buffers
  // (`dst`, `scales_dst`, and optional `float_zps_dst`)—for example when
  // constructing fused or permuted weights—without allocating an intermediate
  // materialized `OwningCpuBuffer`.
  virtual bool TryUnpackQuantizedInto(
      absl::Span<std::byte> /*dst*/, absl::Span<float> /*scales_dst*/,
      absl::Span<float> /*float_zps_dst*/) const {
    return false;
  }

  // Releases materialized host memory (and advises the OS via `MADV_DONTNEED`
  // where applicable) once a backend has repacked the weight, provided the
  // buffer can be deterministically re-materialized on demand. No-op for eager
  // caller-owned CPU buffers.
  virtual void ReleaseMaterializedData() {}

  // Appends all underlying constituent `Buffer`s owned by a composite lazy
  // buffer (e.g. `LazyConcatBuffer`, `LazyPermutedBlockwiseBuffer`) so callers
  // performing buffer usage analysis or concurrent eviction can account for
  // shared parts. No-op for leaf buffers.
  virtual void AppendConstituentBuffers(
      std::vector<const Buffer*>* /*out*/) const {}

  // Returns true when `ReleaseMaterializedData()` evicts physical backing
  // pages (e.g., `MADV_DONTNEED` on a file-backed mmap) while keeping the
  // buffer's virtual address range stably reserved and backed by the same
  // immutable bytes for the buffer's lifetime. Heap- or anonymous-mmap-backed
  // buffers must return false so backends with pointer-keyed constant caches
  // (such as YNNPACK) do not free virtual addresses that the allocator could
  // later recycle.
  virtual bool HasStableAddressAfterRelease() const { return false; }
  // Returns true when the buffer owns its immutable storage or
  // deterministically materializes from an immutable backing store, making it
  // safe for derived weight-concatenation caches to key entries by buffer
  // identity (`weak_ptr<Buffer>`).
  virtual bool SupportsConcatMemoization() const { return false; }

  // Tries to cast the buffer to the given type T.
  template <typename T>
  absl::StatusOr<T&> As() {
    if (IsA(internal::TypeId::Get<T>())) {
      return *static_cast<T*>(this);
    }
    return absl::InvalidArgumentError("Wrong buffer type.");
  }

  // Tries to cast the buffer to the given type T.
  template <typename T>
  absl::StatusOr<const T&> As() const {
    if (IsA(internal::TypeId::Get<T>())) {
      return *static_cast<const T*>(this);
    }
    return absl::InvalidArgumentError("Wrong buffer type.");
  }

 protected:
  Buffer(const Buffer&) : id_(NextBufferId()) {}
  Buffer(Buffer&&) noexcept : id_(NextBufferId()) {}
  Buffer& operator=(const Buffer& other) {
    if (this != &other) {
      id_ = NextBufferId();
    }
    return *this;
  }
  Buffer& operator=(Buffer&& other) noexcept {
    if (this != &other) {
      id_ = NextBufferId();
    }
    return *this;
  }

 private:
  static uint64_t NextBufferId() {
    static std::atomic<uint64_t> next_id{1};
    return next_id.fetch_add(1, std::memory_order_relaxed);
  }

  uint64_t id_;
};

// Provides a view to constant data.
class SpanCpuBuffer : public Buffer {
 public:
  SpanCpuBuffer() = default;
  ~SpanCpuBuffer() override = default;

  // Creates a viewing buffer holding `data` of size `bytes`.
  SpanCpuBuffer(const std::byte* data, size_t bytes)
      : bytes_(bytes), data_(const_cast<std::byte*>(data)) {}

  // Creates a viewing buffer from a vector.
  template <class T>
  explicit SpanCpuBuffer(const std::vector<T>& vec)
      : SpanCpuBuffer(reinterpret_cast<const std::byte*>(vec.data()),
                      sizeof(T) * vec.size()) {}

  // Creates a viewing buffer from a C++ array.
  template <class T, size_t N>
  explicit SpanCpuBuffer(const std::array<T, N>& array)
      : SpanCpuBuffer(reinterpret_cast<const std::byte*>(array.data()),
                      sizeof(T) * N) {}

  // Creates a viewing buffer from a C array.
  template <class T, size_t N>
  explicit SpanCpuBuffer(const T (&arr)[N])
      : SpanCpuBuffer(reinterpret_cast<const std::byte*>(arr), sizeof(arr)) {}

  // Returns the type id for this class.
  static internal::TypeId TypeId() {
    return internal::TypeId::Get<SpanCpuBuffer>();
  }

  // Returns the type id for this instance.
  internal::TypeId GetTypeId() const override { return TypeId(); }

  // Checks if this instance is of the given type id.
  bool IsA(internal::TypeId id) const override { return id == TypeId(); }

  // Returns the size of the buffer in bytes.
  absl::StatusOr<size_t> ByteSize() const override { return size(); }

  // Locks the buffer so that it's accessible from the CPU and returns an RAII
  // object that allows reading the data.
  //
  // Note: For CPU buffers, (un)locking is a no-op.
  LockedBufferSpan<const std::byte> Lock() override {
    return LockedBufferSpan<const std::byte>::Unowned(data_, bytes_);
  }

  // Rebinds this view to `bytes` bytes at `data` without reallocating.
  void ResetSpan(const std::byte* data, size_t bytes) noexcept {
    data_ = const_cast<std::byte*>(data);
    bytes_ = bytes;
  }

  // Because we know that a CPU buffer is always accessible, we can provide
  // direct accessors to the underlying data.

  const std::byte* data() const { return data_; }
  const std::byte* begin() const { return data_; }
  const std::byte* cbegin() const { return data_; }
  const std::byte* end() const { return data_ + bytes_; }
  const std::byte* cend() const { return data_ + bytes_; }
  size_t size() const { return bytes_; }

  template <class T>
  absl::Span<T> Span() const {
    static_assert(std::is_const_v<T>, "SpanCpuBuffer data is not mutable.");
    return absl::Span<T>(reinterpret_cast<T*>(data_), bytes_ / sizeof(T));
  }

 protected:
  size_t bytes_ = 0;
  std::byte* data_ = nullptr;
};

// Provides a view to mutable data.
class MutableSpanCpuBuffer : public SpanCpuBuffer {
 public:
  MutableSpanCpuBuffer() = default;
  ~MutableSpanCpuBuffer() override = default;

  // Creates a viewing buffer holding `data` of size `bytes`.
  MutableSpanCpuBuffer(std::byte* data, size_t bytes)
      : SpanCpuBuffer(data, bytes) {}

  // Creates a viewing buffer from a C array.
  template <class T, size_t N>
  explicit MutableSpanCpuBuffer(T (&arr)[N]) : SpanCpuBuffer(arr) {}

  // Don't create a mutable span buffer over constant data.
  template <class T, size_t N>
  explicit MutableSpanCpuBuffer(const T (&arr)[N]) = delete;

  // Don't rebind a mutable span buffer to constant data either; use
  // `ResetMutableSpan()`.
  void ResetSpan(const std::byte* data, size_t bytes) = delete;

  // Returns the type id for this class.
  static internal::TypeId TypeId() {
    return internal::TypeId::Get<MutableSpanCpuBuffer>();
  }

  // Returns the type id for this instance.
  internal::TypeId GetTypeId() const override { return TypeId(); }

  // Checks if this instance is of the given type id.
  bool IsA(internal::TypeId id) const override {
    return id == TypeId() || SpanCpuBuffer::IsA(id);
  }

  // Locks the buffer so that it's accessible from the CPU and returns an RAII
  // object that allows reading the data.
  //
  // Note: For CPU buffers, (un)locking is a no-op.
  LockedBufferSpan<std::byte> LockMutable() override {
    return LockedBufferSpan<std::byte>::Unowned(data_, bytes_);
  }

  // Rebinds this view to `bytes` mutable bytes at `data` without reallocating.
  void ResetMutableSpan(std::byte* data, size_t bytes) noexcept {
    data_ = data;
    bytes_ = bytes;
  }

  // Because we know that a CPU buffer is always accessible, we can provide
  // direct accessors to the underlying data.

  std::byte* data() const { return data_; }
  std::byte* begin() const { return data_; }
  std::byte* end() const { return data_ + bytes_; }

  template <class T>
  absl::Span<T> Span() const {
    return absl::Span<T>(reinterpret_cast<T*>(data_), bytes_ / sizeof(T));
  }
};

namespace internal {

// Detects sequences that store their elements contiguously, i.e. the ones that
// can be viewed through an `absl::Span`.
template <class Sequence, class = void>
struct IsContiguousSequence : std::false_type {};

template <class Sequence>
struct IsContiguousSequence<
    Sequence, std::void_t<decltype(std::data(std::declval<const Sequence&>()))>>
    : std::true_type {};

// Detects the span type that contiguous sequences are narrowed down to before
// the run time type dispatch happens.
template <class Sequence>
struct IsConstAbslSpan : std::false_type {};

template <class T>
struct IsConstAbslSpan<absl::Span<const T>> : std::true_type {};

}  // namespace internal

// Manages tensor data.
class OwningCpuBuffer : public Buffer {
 protected:
  static constexpr struct PassKey {
  } kPass{};

 public:
  using CustomAllocPtr = std::unique_ptr<std::byte, void (*)(std::byte*)>;

  ~OwningCpuBuffer() override = default;

  // Builds an owning cpu buffer.
  //
  // Note: This is an internal constructor that is made public to allow building
  // smart pointers in the factory functions that are below by using the passkey
  // idiom.
  OwningCpuBuffer(PassKey, std::shared_ptr<std::byte> data, size_t bytes)
      : data_(std::move(data)), bytes_(bytes) {}

  // We want to avoid unintentional copies.
  OwningCpuBuffer(const OwningCpuBuffer&) = delete;
  OwningCpuBuffer& operator=(const OwningCpuBuffer&) = delete;

  OwningCpuBuffer(OwningCpuBuffer&& other)
      : data_(std::move(other.data_)), bytes_(std::exchange(other.bytes_, 0)) {}

  OwningCpuBuffer& operator=(OwningCpuBuffer&& other) {
    if (this != &other) {
      Buffer::operator=(std::move(other));
      data_ = std::move(other.data_);
      bytes_ = std::exchange(other.bytes_, 0);
    }
    return *this;
  }

  // Returns the type id for this class.
  static internal::TypeId TypeId() {
    return internal::TypeId::Get<OwningCpuBuffer>();
  }

  // Returns the type id for this instance.
  internal::TypeId GetTypeId() const override { return TypeId(); }

  // Checks if this instance is of the given type id.
  bool IsA(internal::TypeId id) const override { return id == TypeId(); }

  // Returns the size of the buffer in bytes.
  absl::StatusOr<size_t> ByteSize() const override { return size(); }

  // Locks the buffer so that it's accessible from the CPU and returns an RAII
  // object that allows reading the data.
  LockedBufferSpan<const std::byte> Lock() override {
    return LockedBufferSpan<const std::byte>::Aliasing(data_, data(), size());
  }

  // Locks the buffer so that it's accessible from the CPU and returns an RAII
  // object that allows reading and writing the data.
  LockedBufferSpan<std::byte> LockMutable() override {
    return LockedBufferSpan<std::byte>::Aliasing(data_, data(), size());
  }

  // Owning buffers hold dedicated, stable storage whose lifetime is tied to
  // this instance, so weight concatenation caches can safely key on them.
  bool SupportsConcatMemoization() const override { return true; }

  template <class T, class = std::enable_if_t<std::is_const_v<T>>>
  absl::Span<T> Span() const {
    return absl::Span<T>(reinterpret_cast<T*>(data()), size() / sizeof(T));
  }

  template <class T>
  absl::Span<T> Span() {
    return absl::Span<T>(reinterpret_cast<T*>(data()), size() / sizeof(T));
  }

  // Because we know that a CPU buffer is always accessible, we can provide
  // direct accessors to the underlying data.

  std::byte* data() { return data_.get(); }
  const std::byte* data() const { return data_.get(); }
  size_t size() const { return bytes_; }
  std::byte* begin() { return data_.get(); }
  std::byte* end() { return data_.get() + bytes_; }
  const std::byte* begin() const { return data_.get(); }
  const std::byte* end() const { return data_.get() + bytes_; }
  const std::byte* cbegin() const { return begin(); }
  const std::byte* cend() const { return end(); }

  // Transfers ownership of `data` to a new `OwningCpuBuffer`.
  static absl::StatusOr<std::shared_ptr<OwningCpuBuffer>> Own(
      CustomAllocPtr data, size_t bytes);

  // Transfers ownership of `data` to a new `OwningCpuBuffer`.
  static absl::StatusOr<std::shared_ptr<OwningCpuBuffer>> Own(
      std::shared_ptr<std::byte> data, size_t bytes);

#define LITERT_TENSOR_BUFFER_OP_AS_CASE(OP, TYPE, ...) \
  case Type::k##TYPE:                                  \
    return OP<Type::k##TYPE>(__VA_ARGS__)

#define LITERT_TENSOR_BUFFER_OP_AS_SWITCH(OP, ...)          \
  switch (type) {                                           \
    LITERT_TENSOR_BUFFER_OP_AS_CASE(OP, BOOL, __VA_ARGS__); \
    LITERT_TENSOR_BUFFER_OP_AS_CASE(OP, I2, __VA_ARGS__);   \
    LITERT_TENSOR_BUFFER_OP_AS_CASE(OP, I4, __VA_ARGS__);   \
    LITERT_TENSOR_BUFFER_OP_AS_CASE(OP, I8, __VA_ARGS__);   \
    LITERT_TENSOR_BUFFER_OP_AS_CASE(OP, I16, __VA_ARGS__);  \
    LITERT_TENSOR_BUFFER_OP_AS_CASE(OP, I32, __VA_ARGS__);  \
    LITERT_TENSOR_BUFFER_OP_AS_CASE(OP, I64, __VA_ARGS__);  \
    LITERT_TENSOR_BUFFER_OP_AS_CASE(OP, U2, __VA_ARGS__);   \
    LITERT_TENSOR_BUFFER_OP_AS_CASE(OP, U4, __VA_ARGS__);   \
    LITERT_TENSOR_BUFFER_OP_AS_CASE(OP, U8, __VA_ARGS__);   \
    LITERT_TENSOR_BUFFER_OP_AS_CASE(OP, U16, __VA_ARGS__);  \
    LITERT_TENSOR_BUFFER_OP_AS_CASE(OP, U32, __VA_ARGS__);  \
    LITERT_TENSOR_BUFFER_OP_AS_CASE(OP, U64, __VA_ARGS__);  \
    LITERT_TENSOR_BUFFER_OP_AS_CASE(OP, FP16, __VA_ARGS__); \
    LITERT_TENSOR_BUFFER_OP_AS_CASE(OP, FP32, __VA_ARGS__); \
    LITERT_TENSOR_BUFFER_OP_AS_CASE(OP, FP64, __VA_ARGS__); \
    LITERT_TENSOR_BUFFER_OP_AS_CASE(OP, BF16, __VA_ARGS__); \
    case Type::kUnknown:                                    \
      return nullptr;                                       \
  }                                                         \
  return nullptr;  // Some compilers complain even if we handle all cases.

  // Allocates a buffer that can hold `count` elements.
  template <Type type>
  static std::shared_ptr<OwningCpuBuffer> Allocate(size_t count) {
    const size_t bytes = NativeStorage<type>::BufferSize(count);
    CustomAllocPtr copied_data = AlignedAlloc(bytes);
    return std::make_shared<OwningCpuBuffer>(kPass, std::move(copied_data),
                                             bytes);
  }

  template <Type type>
  static std::shared_ptr<OwningCpuBuffer> Allocate(std::vector<int32_t> shape) {
    // `std::accumulate` deduces its accumulator type from `init`; `size_t{1}`
    // prevents 32-bit overflow when the product of `shape` exceeds 2^31 - 1.
    return Allocate<type>(std::accumulate(shape.begin(), shape.end(), size_t{1},
                                          std::multiplies<>()));
  }

  static std::shared_ptr<OwningCpuBuffer> AllocateAs(Type type, size_t count) {
    LITERT_TENSOR_BUFFER_OP_AS_SWITCH(Allocate, count);
  }

  static std::shared_ptr<OwningCpuBuffer> AllocateAs(
      Type type, std::vector<int32_t> shape) {
    LITERT_TENSOR_BUFFER_OP_AS_SWITCH(Allocate, std::move(shape));
  }

  // Builds an `OwningCpuBuffer` and copy the given data to it.
  //
  // Note: This is not done with a constructor to force copies to be explicit.
  static std::shared_ptr<OwningCpuBuffer> Copy(const char* data, size_t bytes);

  // Builds an `OwningCpuBuffer` by copying the elements in the given sequence.
  //
  // - `type`: The underlying storage type.
  template <Type type, class Sequence>
  static std::shared_ptr<OwningCpuBuffer> Copy(Sequence&& seq) {
    using std::begin;
    using std::end;
    using std::size;
    using NativeType = typename NativeStorage<type>::type;
    constexpr Type seq_type =
        ApiType<std::decay_t<decltype(*std::begin(seq))>>::value;
    const size_t num_elements =
        size(seq) * NativeStorage<seq_type>::kNumElements;
    std::shared_ptr<OwningCpuBuffer> copied_data = Allocate<type>(num_elements);
    if constexpr (type == seq_type) {
      std::copy(begin(seq), end(seq), copied_data->Span<NativeType>().data());
    } else {
      Convert(seq, copied_data->Span<NativeType>()).IgnoreError();
    }
    return copied_data;
  }

  // Builds an `OwningCpuBuffer` by copying the elements of the given
  // initializer list.
  template <Type type, class T>
  static std::shared_ptr<OwningCpuBuffer> Copy(std::initializer_list<T>&& seq) {
    return OwningCpuBuffer::Copy<type>(seq);
  }

  // Builds an `OwningCpuBuffer` by copying the elements in the given sequence
  // with run time type dispatching.
  template <class Sequence>
  static std::shared_ptr<OwningCpuBuffer> CopyAs(Type type, Sequence&& seq) {
    using DecayedSequence = std::decay_t<Sequence>;
    if constexpr (internal::IsContiguousSequence<DecayedSequence>::value &&
                  !internal::IsConstAbslSpan<DecayedSequence>::value) {
      // Narrowing to a span lets contiguous containers share a single dispatch
      // table per element type instead of instantiating one per container type.
      return CopyAs(type, absl::MakeConstSpan(seq));
    } else {
      LITERT_TENSOR_BUFFER_OP_AS_SWITCH(Copy, std::forward<Sequence>(seq));
    }
  }

  // Builds an `OwningCpuBuffer` by copying the elements of the given
  // initializer list with run time dispatching.
  template <class T>
  static std::shared_ptr<OwningCpuBuffer> CopyAs(Type type,
                                                 std::initializer_list<T> seq) {
    return CopyAs(type, absl::Span<const T>(seq.begin(), seq.size()));
  }

  // Builds an `OwningCpuBuffer` by applying the given `transform` to elements
  // of a sequence.
  template <Type type, class Sequence, class F>
  static std::shared_ptr<OwningCpuBuffer> Transform(Sequence&& seq,
                                                    F&& transform) {
    using NativeType = typename NativeStorage<type>::type;
    using std::begin;
    using std::end;
    using std::size;
    constexpr Type seq_type =
        ApiType<std::decay_t<decltype(*std::begin(seq))>>::value;
    const size_t num_elements =
        size(seq) * NativeStorage<seq_type>::kNumElements;
    std::shared_ptr<OwningCpuBuffer> copied_data = Allocate<type>(num_elements);
    std::transform(begin(seq), end(seq), copied_data->Span<NativeType>().data(),
                   std::forward<F>(transform));
    return copied_data;
  }

  // Builds an `OwningCpuBuffer` by applying the given `transform` to elements
  // of a sequence with run time type dispatching.
  template <class Sequence, class F>
  static std::shared_ptr<OwningCpuBuffer> TransformAs(Type type, Sequence&& seq,
                                                      F&& transform) {
    LITERT_TENSOR_BUFFER_OP_AS_SWITCH(Transform, std::forward<Sequence>(seq),
                                      std::forward<F>(transform));
  }

  // Allocations at or above this size use anonymous OS virtual memory (`mmap`
  // on POSIX, `VirtualAlloc` on Windows) so freeing large transient weight or
  // staging buffers returns physical pages to the OS immediately instead of
  // sitting in delayed allocator purge caches.
  static constexpr size_t kMmapAllocationThresholdBytes = 256 * 1024;

  // Allocates an array with an alignment of `kCpuBufferAlignment`.
  //
  // Note: This is different from `std::aligned_alloc` because it doesn't
  // require the array size to be a multiple of the alignment. Buffers of at
  // least `kMmapAllocationThresholdBytes` use anonymous virtual memory so
  // `AlignedFree` returns their pages immediately to the OS.
  static CustomAllocPtr AlignedAlloc(size_t bytes);

  // Frees an array allocated with `AlignedAlloc`.
  static void AlignedFree(std::byte* ptr);

  // Returns true if the given pointer is aligned to `kBufferAlignment`.
  static bool IsAligned(const void* ptr) {
    return !(reinterpret_cast<uintptr_t>(ptr) % kCpuBufferAlignment);
  }

 protected:
  // We use a shared_ptr to be able to lock the buffer and keep the data alive.
  std::shared_ptr<std::byte> data_;
  size_t bytes_;
};

}  // namespace litert::tensor

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_BUFFER_H_
