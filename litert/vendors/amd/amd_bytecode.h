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

#ifndef LITERT_VENDORS_AMD_AMD_BYTECODE_H_
#define LITERT_VENDORS_AMD_AMD_BYTECODE_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace amd {

// Magic of the module below; a change of the layout bumps the number.
inline constexpr char kBytecodeFormat[] = "AMDMGX02";

// Bytecode module shared by the compiler plugin and Dispatch (little endian).
// One module holds the compiled MIGraphX program of every partition plus the
// weights they share, so a weight used by several partitions or signatures is
// stored, and uploaded, once:
//   "AMDMGX02" | u64 id[2] | u32 num_weights | u32 num_programs | u64
//   weights_offset | u64 weights_size | num_weights x { u64 offset (in the
//   weight area), u64 size } | num_programs x { u32 name_len, target_len,
//   num_inputs, num_outputs, num_weight_params, reserved;
//                      u64 program_offset, program_size; name; target; u32
//                      weight_index[num_weight_params] }
//   | program bytes | padding | weight area (64-byte aligned)
// A program reads weight `i` through its parameter "w<i>"; `id` is a content
// hash of the weights.
struct ModuleEntry {
  std::string_view name;
  std::string_view target;
  std::string_view program;  // serialized MIGraphX program
  uint32_t num_inputs = 0;
  uint32_t num_outputs = 0;
  std::vector<uint32_t> weights;  // indices into DecodedModule::weights
};

struct DecodedModule {
  uint64_t id[2] = {0, 0};
  std::vector<std::string_view> weights;
  std::vector<ModuleEntry> entries;

  const ModuleEntry* Find(std::string_view name) const;
};

// Bounds-checked; `out` views into `data`, which must outlive it.
bool DecodeModule(const void* data, size_t size, DecodedModule* out);

class ModuleBuilder {
 public:
  // Records a weight once per distinct content and returns its index. The bytes
  // must stay valid until Build().
  uint32_t AddWeight(const void* data, size_t size);
  void AddProgram(std::string name, std::string target, uint32_t num_inputs,
                  uint32_t num_outputs, std::vector<uint32_t> weights,
                  std::string program);
  std::string Build() const;

 private:
  struct Weight {
    const char* data;
    size_t size;
    uint64_t hash[2];
  };
  struct Program {
    std::string name, target, program;
    uint32_t num_inputs, num_outputs;
    std::vector<uint32_t> weights;
  };
  std::vector<Weight> weights_;
  std::unordered_multimap<uint64_t, uint32_t> by_hash_;
  std::vector<Program> programs_;
};

}  // namespace amd

#endif  // LITERT_VENDORS_AMD_AMD_BYTECODE_H_
