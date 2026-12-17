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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_QSA_SELECT_PLAN_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_QSA_SELECT_PLAN_H_

#include <cstdint>

// How the QSA indexer's selection in registers (qsa_indexer.cu,
// QsaSelectInRegistersKernel) shares the keys of a row among the threads of
// its CTAs. Plain integer arithmetic that the launches and the kernel share,
// so that a host test (qsa_select_plan_test.cc) can hold every launch to the
// kernel's one requirement: a thread reads the first keys of its run only, as
// many as it holds, so its run must be no longer.
namespace litert::nvidia::qsa {

// The threads of a selection CTA, at most.
inline constexpr int32_t kSelectThreads = 1024;
// The keys a thread holds of a whole row or of a long list of candidates
// (32 x 1024: the row of a 128k context), and of a first-stage chunk or a
// short list.
inline constexpr int32_t kKeysPerThread = 32;
inline constexpr int32_t kStageKeys = 8;
// Rows of more than twice this many blocks select in two stages, a chunk of
// at least this many blocks per CTA first: the counting passes then run over
// a few keys per thread on many multiprocessors instead of 32 keys per
// thread on one.
inline constexpr int32_t kSelectChunk = 2048;

// Threads of a CTA that selects among `count` keys: enough warps for runs of
// at most `keys` keys, as far as a CTA has them.
constexpr int32_t SelectThreads(int32_t count, int32_t keys) {
  const int32_t threads = (count + keys - 1) / keys;
  const int32_t whole_warps = (threads + 31) / 32 * 32;
  return whole_warps < 32               ? 32
         : whole_warps > kSelectThreads ? kSelectThreads
                                        : whole_warps;
}

// The length of a thread's run when the `threads` threads of a CTA share
// `count` keys in order: a multiple of 4, so that a run starts 16-byte
// aligned. The kernel calls it too, and nvcc takes a call from a kernel only
// of a function marked for the device.
#if defined(__CUDACC__)
__host__ __device__
#endif
    constexpr int32_t SelectRun(int32_t count, int32_t threads) {
  return (count + 4 * threads - 1) / (4 * threads) * 4;
}

// The blocks of a first-stage chunk for rows of max_blocks blocks: the
// smallest chunk (kSelectChunk, doubled) that leaves the second stage no more
// candidates than one CTA holds, block_topk of each chunk. 0 for rows that do
// not select in two stages: short rows, selections of more than a quarter of
// the smallest chunk, and rows so long that no chunk a first-stage CTA holds
// leaves few enough candidates (those select from the scores in memory).
constexpr int32_t SelectChunkBlocks(int32_t max_blocks, int32_t block_topk) {
  if (max_blocks <= 2 * kSelectChunk || block_topk < 1 ||
      int64_t{4} * block_topk > kSelectChunk) {
    return 0;
  }
  for (int32_t chunk = kSelectChunk; chunk <= kStageKeys * kSelectThreads;
       chunk *= 2) {
    const int64_t chunks = (int64_t{max_blocks} + chunk - 1) / chunk;
    if (chunks * block_topk <= kKeysPerThread * kSelectThreads) return chunk;
  }
  return 0;
}

// The first-stage chunks of such a row, 0 for a row of one stage.
constexpr int32_t SelectChunks(int32_t max_blocks, int32_t block_topk) {
  const int32_t chunk = SelectChunkBlocks(max_blocks, block_topk);
  return chunk == 0
             ? 0
             : static_cast<int32_t>((int64_t{max_blocks} + chunk - 1) / chunk);
}

// The candidates the first stage leaves per row: block_topk of every chunk.
constexpr int32_t SelectCandidates(int32_t max_blocks, int32_t block_topk) {
  return SelectChunks(max_blocks, block_topk) * block_topk;
}

// The keys a thread of the second stage holds of `candidates` candidates.
constexpr int32_t SelectListKeys(int32_t candidates) {
  return candidates <= kStageKeys * kSelectThreads ? kStageKeys
                                                   : kKeysPerThread;
}

// Streaming single-CTA selection (QsaSelectStreamKernel) for long rows up to
// 65,536 blocks: 512 threads share 2,048 strided groups (4 per thread) and a
// 2,048-entry survivor buffer, covering block_topk up to 1,024.
inline constexpr int32_t kStreamThreads = 512;
inline constexpr int32_t kStreamGroups = 2048;
inline constexpr int32_t kStreamBuf = 2048;
inline constexpr int32_t kStreamMaxBlocks = 65536;
inline constexpr int32_t kStreamMaxTopk = 1024;

// Whether rows of max_blocks blocks selecting block_topk places take the
// single-CTA streaming selection kernel.
constexpr bool SelectsByStream(int32_t max_blocks, int32_t block_topk) {
  return max_blocks > 2 * kSelectChunk && max_blocks <= kStreamMaxBlocks &&
         block_topk >= 1 && block_topk <= kStreamMaxTopk;
}

// The rows of a context of 2^20 tokens (2^18 blocks) with 512 places: 64
// chunks of 4,096 blocks fill the second stage. Chunks of 2,048 blocks would
// leave twice the candidates it holds.
static_assert(SelectChunkBlocks(1 << 18, 512) == 4096);
static_assert(SelectCandidates(1 << 18, 512) ==
              kKeysPerThread * kSelectThreads);
static_assert(SelectChunkBlocks(1 << 17, 512) == kSelectChunk);
static_assert(kStreamGroups % kStreamThreads == 0);
static_assert(kStreamMaxBlocks % (32 * kStreamThreads) == 0);
static_assert(kStreamMaxTopk <= kStreamBuf && kStreamMaxTopk <= kStreamGroups);
static_assert(!SelectsByStream(4096, 512));
static_assert(SelectsByStream(4097, 512));
static_assert(SelectsByStream(65536, 512));
static_assert(SelectsByStream(65536, 1024));
static_assert(!SelectsByStream(65536, 1025));
static_assert(!SelectsByStream(65537, 512));

}  // namespace litert::nvidia::qsa

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_QSA_SELECT_PLAN_H_
