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

#include "litert/vendors/amd/amd_bytecode.h"

#include <cstring>
#include <utility>

namespace amd {
namespace {

static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__,
              "bytecode container is little endian");

constexpr size_t kMagicSize = sizeof(kBytecodeFormat) - 1;
constexpr size_t kHeaderSize = 8 + 16 + 4 + 4 + 8 + 8;
constexpr size_t kWeightEntrySize = 16;
constexpr size_t kProgramEntrySize = 6 * 4 + 2 * 8;
constexpr uint32_t kMaxCount = 1u << 20;
constexpr uint32_t kMaxNameLen = 256;
constexpr uint32_t kMaxTargetLen = 64;
constexpr size_t kWeightAlign = 64;

template <class T>
void Put(std::string& out, T v) {
  out.append(reinterpret_cast<const char*>(&v), sizeof(v));
}

template <class T>
T Get(const char* p) {
  T v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

bool InRange(uint64_t offset, uint64_t length, uint64_t total) {
  return offset <= total && length <= total - offset;
}

size_t AlignUp(size_t v, size_t a) { return (v + a - 1) / a * a; }

uint64_t Rotl(uint64_t v, int r) { return (v << r) | (v >> (64 - r)); }

// Not cryptographic: it only identifies weights, and equal hashes are confirmed
// with memcmp.
void Hash128(const void* data, size_t n, uint64_t out[2]) {
  const char* p = static_cast<const char*>(data);
  uint64_t a = 0x9E3779B97F4A7C15ull ^ n, b = 0xC2B2AE3D27D4EB4Full + n;
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const uint64_t w = Get<uint64_t>(p + i);
    a = Rotl((a ^ w) * 0x100000001B3ull, 29);
    b = (b + w) * 0x9FB21C651E98DF25ull;
    b ^= b >> 32;
  }
  uint64_t tail = 0;
  std::memcpy(&tail, p + i, n - i);
  a = Rotl((a ^ tail) * 0x100000001B3ull, 29);
  b = (b + tail) * 0x9FB21C651E98DF25ull;
  out[0] = a ^ (a >> 31);
  out[1] = b ^ (b >> 29);
}

}  // namespace

const ModuleEntry* DecodedModule::Find(std::string_view name) const {
  for (const ModuleEntry& e : entries) {
    if (e.name == name) return &e;
  }
  return nullptr;
}

bool DecodeModule(const void* data, size_t size, DecodedModule* out) {
  if (!data || !out || size < kHeaderSize) return false;
  const char* base = static_cast<const char*>(data);
  if (std::memcmp(base, kBytecodeFormat, kMagicSize) != 0) return false;
  DecodedModule m;
  m.id[0] = Get<uint64_t>(base + 8);
  m.id[1] = Get<uint64_t>(base + 16);
  const uint32_t num_weights = Get<uint32_t>(base + 24),
                 num_programs = Get<uint32_t>(base + 28);
  const uint64_t weights_offset = Get<uint64_t>(base + 32),
                 weights_size = Get<uint64_t>(base + 40);
  if (num_weights > kMaxCount || num_programs == 0 ||
      num_programs > kMaxCount ||
      !InRange(weights_offset, weights_size, size)) {
    return false;
  }
  size_t pos = kHeaderSize;
  if (static_cast<uint64_t>(num_weights) * kWeightEntrySize > size - pos)
    return false;
  m.weights.reserve(num_weights);
  for (uint32_t i = 0; i < num_weights; ++i, pos += kWeightEntrySize) {
    const uint64_t offset = Get<uint64_t>(base + pos),
                   length = Get<uint64_t>(base + pos + 8);
    if (!InRange(offset, length, weights_size)) return false;
    m.weights.emplace_back(base + weights_offset + offset, length);
  }
  m.entries.reserve(num_programs);
  for (uint32_t i = 0; i < num_programs; ++i) {
    if (size - pos < kProgramEntrySize) return false;
    const char* e = base + pos;
    const uint32_t name_len = Get<uint32_t>(e),
                   target_len = Get<uint32_t>(e + 4);
    const uint32_t num_inputs = Get<uint32_t>(e + 8),
                   num_outputs = Get<uint32_t>(e + 12);
    const uint32_t num_params = Get<uint32_t>(e + 16);
    const uint64_t program_offset = Get<uint64_t>(e + 24),
                   program_size = Get<uint64_t>(e + 32);
    pos += kProgramEntrySize;
    if (name_len > kMaxNameLen || target_len == 0 ||
        target_len > kMaxTargetLen || num_params > num_weights ||
        !InRange(program_offset, program_size, size) ||
        static_cast<uint64_t>(name_len) + target_len + 4ull * num_params >
            size - pos) {
      return false;
    }
    ModuleEntry entry;
    entry.name = std::string_view(base + pos, name_len);
    entry.target = std::string_view(base + pos + name_len, target_len);
    entry.program = std::string_view(base + program_offset, program_size);
    entry.num_inputs = num_inputs;
    entry.num_outputs = num_outputs;
    const char* list = base + pos + name_len + target_len;
    for (uint32_t k = 0; k < num_params; ++k) {
      const uint32_t index = Get<uint32_t>(list + 4 * k);
      if (index >= num_weights) return false;
      entry.weights.push_back(index);
    }
    pos += name_len + target_len + 4ull * num_params;
    m.entries.push_back(std::move(entry));
  }
  *out = std::move(m);
  return true;
}

uint32_t ModuleBuilder::AddWeight(const void* data, size_t size) {
  Weight w{static_cast<const char*>(data), size, {0, 0}};
  Hash128(data, size, w.hash);
  auto range = by_hash_.equal_range(w.hash[0]);
  for (auto it = range.first; it != range.second; ++it) {
    const Weight& other = weights_[it->second];
    if (other.hash[1] == w.hash[1] && other.size == size &&
        (size == 0 || std::memcmp(other.data, data, size) == 0)) {
      return it->second;
    }
  }
  weights_.push_back(w);
  by_hash_.emplace(w.hash[0], static_cast<uint32_t>(weights_.size() - 1));
  return static_cast<uint32_t>(weights_.size() - 1);
}

void ModuleBuilder::AddProgram(std::string name, std::string target,
                               uint32_t num_inputs, uint32_t num_outputs,
                               std::vector<uint32_t> weights,
                               std::string program) {
  programs_.push_back({std::move(name), std::move(target), std::move(program),
                       num_inputs, num_outputs, std::move(weights)});
}

std::string ModuleBuilder::Build() const {
  // The id folds every weight's size and hashes, so it is cheap and does not
  // re-read the data.
  std::vector<uint64_t> digest;
  for (const Weight& w : weights_)
    digest.insert(digest.end(), {w.size, w.hash[0], w.hash[1]});
  uint64_t id[2];
  Hash128(digest.data(), digest.size() * sizeof(uint64_t), id);

  size_t table = kHeaderSize + weights_.size() * kWeightEntrySize;
  for (const Program& p : programs_) {
    table += kProgramEntrySize + p.name.size() + p.target.size() +
             4 * p.weights.size();
  }
  size_t programs_end = table;
  for (const Program& p : programs_) programs_end += p.program.size();
  const size_t weights_offset = AlignUp(programs_end, kWeightAlign);
  size_t weights_size = 0;
  for (const Weight& w : weights_)
    weights_size += AlignUp(w.size, kWeightAlign);

  std::string out;
  out.reserve(weights_offset + weights_size);
  out.append(kBytecodeFormat, kMagicSize);
  Put<uint64_t>(out, id[0]);
  Put<uint64_t>(out, id[1]);
  Put<uint32_t>(out, static_cast<uint32_t>(weights_.size()));
  Put<uint32_t>(out, static_cast<uint32_t>(programs_.size()));
  Put<uint64_t>(out, weights_offset);
  Put<uint64_t>(out, weights_size);
  uint64_t at = 0;
  for (const Weight& w : weights_) {
    Put<uint64_t>(out, at);
    Put<uint64_t>(out, w.size);
    at += AlignUp(w.size, kWeightAlign);
  }
  uint64_t program_at = table;
  for (const Program& p : programs_) {
    Put<uint32_t>(out, static_cast<uint32_t>(p.name.size()));
    Put<uint32_t>(out, static_cast<uint32_t>(p.target.size()));
    Put<uint32_t>(out, p.num_inputs);
    Put<uint32_t>(out, p.num_outputs);
    Put<uint32_t>(out, static_cast<uint32_t>(p.weights.size()));
    Put<uint32_t>(out, 0);
    Put<uint64_t>(out, program_at);
    Put<uint64_t>(out, p.program.size());
    out.append(p.name);
    out.append(p.target);
    for (uint32_t w : p.weights) Put<uint32_t>(out, w);
    program_at += p.program.size();
  }
  for (const Program& p : programs_) out.append(p.program);
  out.resize(weights_offset, '\0');
  for (const Weight& w : weights_) {
    out.append(w.data, w.size);
    out.resize(
        AlignUp(out.size() - weights_offset, kWeightAlign) + weights_offset,
        '\0');
  }
  return out;
}

}  // namespace amd
