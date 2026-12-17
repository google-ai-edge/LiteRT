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

#include "tensor/models/common/weight_map.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/internal/type_id.h"
#include "tensor/tensor.h"
#include "tensor/utils/parallel.h"

namespace litert::tensor::models::common {

int64_t WeightDecl::NumElements() const {
  int64_t count = 1;
  for (int d : shape) count *= d;
  return count;
}

WeightMap& WeightMap::Add(
    std::string name, std::vector<int> shape, float init_scale,
    float init_offset, std::vector<std::vector<std::string>> alt_name_groups) {
  ABSL_CHECK(!index_.contains(name)) << "duplicate weight declaration " << name;
  index_.emplace(name, decls_.size());
  decls_.push_back(WeightDecl{.name = std::move(name),
                              .shape = std::move(shape),
                              .init_scale = init_scale,
                              .init_offset = init_offset,
                              .alt_name_groups = std::move(alt_name_groups)});
  return *this;
}

const WeightDecl* WeightMap::Find(absl::string_view name) const {
  auto it = index_.find(name);
  return it == index_.end() ? nullptr : &decls_[it->second];
}

std::vector<std::string> WeightMap::Names() const {
  std::vector<std::string> names;
  names.reserve(decls_.size());
  for (const WeightDecl& d : decls_) names.push_back(d.name);
  return names;
}

int64_t WeightMap::NumParameters() const {
  int64_t total = 0;
  for (const WeightDecl& d : decls_) total += d.NumElements();
  return total;
}

namespace {

bool IsDeclSatisfied(const WeightDecl& d,
                     const absl::flat_hash_set<absl::string_view>& have) {
  if (have.contains(d.name)) return true;
  for (const std::vector<std::string>& group : d.alt_name_groups) {
    if (group.empty()) continue;
    bool all_present = true;
    for (const std::string& alt : group) {
      if (!have.contains(alt)) {
        all_present = false;
        break;
      }
    }
    if (all_present) return true;
  }
  return false;
}

}  // namespace

std::vector<std::string> WeightMap::Missing(
    absl::Span<const std::string> available) const {
  absl::flat_hash_set<absl::string_view> have(available.begin(),
                                              available.end());
  std::vector<std::string> missing;
  for (const WeightDecl& d : decls_) {
    if (!IsDeclSatisfied(d, have)) missing.push_back(d.name);
  }
  return missing;
}

std::vector<std::string> WeightMap::Missing(
    const absl::flat_hash_map<std::string, std::string>& name_mapping) const {
  absl::flat_hash_set<absl::string_view> have;
  have.reserve(name_mapping.size());
  for (const auto& [checkpoint_name, graph_name] : name_mapping) {
    have.insert(graph_name);
  }
  std::vector<std::string> missing;
  for (const WeightDecl& d : decls_) {
    if (!IsDeclSatisfied(d, have)) missing.push_back(d.name);
  }
  return missing;
}

namespace {

void FillSyntheticRange(float* dst, size_t begin, size_t end, uint32_t seed,
                        float scale, float offset) {
  const uint32_t state0 = seed * 2654435761u + 12345u;
  constexpr uint32_t kA = 1664525u;
  constexpr uint32_t kC = 1013904223u;
  uint32_t mul = 1, add = 0;  // state_{n} = mul * state_0 + add
  uint32_t a = kA, c = kC;
  for (uint64_t n = begin; n > 0; n >>= 1) {
    if (n & 1) {
      mul *= a;
      add = add * a + c;
    }
    c = (a + 1u) * c;
    a *= a;
  }
  uint32_t state = mul * state0 + add;
  for (size_t i = begin; i < end; ++i) {
    state = state * kA + kC;
    dst[i - begin] =
        (static_cast<float>(state >> 8) / 16777216.0f - 0.5f) * scale + offset;
  }
}

void FillSyntheticRandom(float* values, int64_t count, uint32_t seed,
                         float scale, float offset) {
  if (count <= 0) return;
  constexpr size_t kMinElementsPerTile = size_t{1} << 20;
  ParallelFor(static_cast<size_t>(count), kMinElementsPerTile,
              [&](size_t begin, size_t end) {
                FillSyntheticRange(values + begin, begin, end, seed, scale,
                                   offset);
              });
}

// Lazy, deterministically hashable FP32 buffer for
// `WeightMap::SyntheticWeights` that avoids eagerly allocating multi-GB FP32
// tensors during graph build, supports zero-allocation row reads
// (`TryReadRowAsFp32`) for embedding tables and streaming quantizers, and
// releases its anonymous-mmap pages immediately in `ReleaseMaterializedData()`.
class LazySyntheticFloatBuffer final : public Buffer {
 public:
  LazySyntheticFloatBuffer(int64_t count, int row_width, uint32_t seed,
                           float scale, float offset)
      : count_(count),
        row_width_(row_width),
        seed_(seed),
        scale_(scale),
        offset_(offset) {}

  static internal::TypeId TypeId() {
    return internal::TypeId::Get<LazySyntheticFloatBuffer>();
  }
  internal::TypeId GetTypeId() const override { return TypeId(); }
  bool IsA(internal::TypeId id) const override { return id == TypeId(); }

  absl::StatusOr<size_t> ByteSize() const override {
    return static_cast<size_t>(count_) * sizeof(float);
  }

  bool IsMaterialized() const override {
    return materialized_.load(std::memory_order_acquire);
  }

  bool HasDeterministicRawHash() const override { return true; }

  void HashDeterministicContent(void (*mix_fn)(uint64_t*, const std::byte*,
                                               size_t),
                                uint64_t* state) const override {
    if (mix_fn == nullptr || state == nullptr) return;
    struct RawKey {
      uint64_t tag = 0x53594e4633325631ULL;  // "SYNF32V1"
      int64_t count;
      uint32_t seed;
      float scale;
      float offset;
      uint32_t reserved = 0;
    };
    static_assert(sizeof(RawKey) == 32);
    const RawKey key{
        .count = count_, .seed = seed_, .scale = scale_, .offset = offset_};
    mix_fn(state, reinterpret_cast<const std::byte*>(&key), sizeof(key));
  }

  bool TryReadRowAsFp32(int row, absl::Span<float> out) const override {
    if (row < 0 || row_width_ <= 0 ||
        out.size() != static_cast<size_t>(row_width_)) {
      return false;
    }
    const int64_t begin = static_cast<int64_t>(row) * row_width_;
    if (begin + row_width_ > count_) return false;
    FillSyntheticRange(out.data(), static_cast<size_t>(begin),
                       static_cast<size_t>(begin + row_width_), seed_, scale_,
                       offset_);
    return true;
  }

  LockedBufferSpan<const std::byte> Lock() override {
    std::shared_ptr<OwningCpuBuffer> buf = EnsureMaterialized();
    if (buf == nullptr) return LockedBufferSpan<const std::byte>::Empty();
    return buf->Lock();
  }

  void ReleaseMaterializedData() override {
    absl::MutexLock lock(mu_);
    materialized_.store(false, std::memory_order_release);
    buffer_.reset();
  }

  bool SupportsConcatMemoization() const override { return true; }

 private:
  std::shared_ptr<OwningCpuBuffer> EnsureMaterialized() {
    absl::MutexLock lock(mu_);
    if (buffer_ != nullptr) return buffer_;
    std::shared_ptr<OwningCpuBuffer> dst =
        OwningCpuBuffer::Allocate<Type::kFP32>(static_cast<size_t>(count_));
    if (dst == nullptr) return nullptr;
    FillSyntheticRandom(dst->Span<float>().data(), count_, seed_, scale_,
                        offset_);
    buffer_ = std::move(dst);
    materialized_.store(true, std::memory_order_release);
    return buffer_;
  }

  int64_t count_ = 0;
  int row_width_ = 0;
  uint32_t seed_ = 0;
  float scale_ = 1.0f;
  float offset_ = 0.0f;
  mutable absl::Mutex mu_;
  std::shared_ptr<OwningCpuBuffer> buffer_ ABSL_GUARDED_BY(mu_);
  std::atomic<bool> materialized_{false};
};

}  // namespace

std::vector<float> SyntheticRandom(int64_t count, uint32_t seed, float scale,
                                   float offset) {
  std::vector<float> values(count);
  FillSyntheticRandom(values.data(), count, seed, scale, offset);
  return values;
}

::litert::tensor::examples::LazyTensorMapping WeightMap::SyntheticWeights(
    uint32_t seed,
    std::shared_ptr<std::function<bool(absl::string_view)>> skip_weight_data)
    const {
  struct Spec {
    std::vector<int> shape;
    uint32_t seed;
    float scale;
    float offset;
  };
  auto specs = std::make_shared<absl::flat_hash_map<std::string, Spec>>();
  absl::flat_hash_map<std::string, std::string> name_mapping;
  for (const WeightDecl& d : decls_) {
    name_mapping.emplace(d.name, d.name);
    specs->emplace(d.name, Spec{.shape = d.shape,
                                .seed = seed++,
                                .scale = d.init_scale,
                                .offset = d.init_offset});
  }
  return ::litert::tensor::examples::LazyTensorMapping(
      name_mapping,
      [specs, skip_weight_data](
          absl::string_view name) -> absl::StatusOr<TensorHandle> {
        auto it = specs->find(name);
        if (it == specs->end()) {
          return absl::NotFoundError(
              absl::StrCat("Synthetic tensor not found: ", name));
        }
        const Spec& s = it->second;
        if (skip_weight_data != nullptr && *skip_weight_data &&
            (*skip_weight_data)(name)) {
          return TensorHandle(TensorInit{.name = std::string(name),
                                         .type = Type::kFP32,
                                         .shape = s.shape});
        }
        int64_t count = 1;
        for (int d : s.shape) count *= d;
        const int row_width = s.shape.empty() ? 0 : s.shape.back();
        return TensorHandle(TensorInit{
            .name = std::string(name),
            .type = Type::kFP32,
            .shape = s.shape,
            .buffer = std::make_shared<LazySyntheticFloatBuffer>(
                count, row_width, s.seed, s.scale, s.offset)});
      });
}

}  // namespace litert::tensor::models::common
