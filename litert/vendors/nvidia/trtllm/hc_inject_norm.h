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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_HC_INJECT_NORM_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_HC_INJECT_NORM_H_

#include <cstdint>

#include "cuda_runtime_api.h"

// The float steps between two sublayers of a model whose residual is several
// streams (a hyper-connection): a sublayer's output injected into every
// stream, and the grouped RMS norm of the streams that the next mixer reads,
// in one launch. Per row, stream c and element j, with fl16 the rounding to
// nearest even BF16 wherever the model's graph holds a FLOAT16 tensor:
//
//   g[c]     = 2 * fl16(sigmoid(inject_logits[c]))
//   inj      = fl16(sub[j] * g[c])
//   h'[c][j] = fl16(streams[c][j] + inj)                  (the new streams)
//   r[c]     = 1 / sqrt(mean_j(h'[c][j]^2) + eps)         (FP32)
//   z[c][j]  = fl16(fl16(h'[c][j] * r[c]) * scale[c][j])  (the normed streams)
//
// With kLiteRtNvidiaHcInjectMoe the injected values are a mixture-of-experts
// sublayer's, put together from its routed experts' output and its gated
// shared expert's first:
//
//   sub[j] = fl16(experts[j] + fl16(fl16(sigmoid(fl16(gate_logit))) *
//                                   shared[j]))
//
// The sums of squares are FP32 sums in an order the width alone decides (the
// same bits from every launch geometry and device): elements are grouped in
// fours (group q holds 4*q .. 4*q + 3), group q goes to virtual lane
// q mod 256, a lane adds the squares of its groups in ascending element order
// from 0, the 32 lanes of each group of lanes [32 g, 32 g + 32) add as a
// warp's shuffle tree does (16, 8, 4, 2, 1 apart), and the eight groups add
// in ascending order from 0. The squares are exact in FP32 (the values are
// BF16), as are the products of two BF16 values, so a multiply-add and a
// product and a sum give the same bits. A sigmoid is computed in double
// precision and rounded once. hc_inject_norm_reference.h is the host model of
// the same arithmetic.
enum LiteRtNvidiaHcInject : int32_t {
  // No injection: the streams are normed as they are.
  kLiteRtNvidiaHcInjectNone = 0,
  // `sub` is the sublayer's output.
  kLiteRtNvidiaHcInjectSub = 1,
  // `sub` is the routed experts' output, `shared` and `gate_logit` the shared
  // expert's.
  kLiteRtNvidiaHcInjectMoe = 2,
};

// The widest stream of LiteRtNvidiaLaunchHcInjectNorm.
constexpr int32_t kLiteRtNvidiaHcInjectNormMaxWidth = 8192;
// Its most streams.
constexpr int32_t kLiteRtNvidiaHcInjectNormMaxStreams = 8;

struct LiteRtNvidiaHcInjectNormParams {
  int32_t rows;     // at least 1
  int32_t streams;  // 1 to kLiteRtNvidiaHcInjectNormMaxStreams
  int32_t width;    // values a stream, 1 to kLiteRtNvidiaHcInjectNormMaxWidth
  int32_t inject;   // LiteRtNvidiaHcInject
  int32_t norm;     // nonzero: the normed streams are computed
  // The inject logits of row r are the `streams` BF16 values at
  // inject_logits[r * logits_stride + logits_offset]: a slice of a wider
  // tensor is read in place. logits_stride at least logits_offset + streams.
  int32_t logits_stride;
  int32_t logits_offset;
  // kLiteRtNvidiaHcInjectMoe: nonzero, gate_logit is FP32 (a sum the graph
  // narrows to FLOAT16 before the sigmoid); zero, BF16.
  int32_t gate_logit_fp32;
  float eps;
};

// The buffers of a launch; BF16 unless said otherwise. Those a launch does
// not use (by `inject` and `norm`) are ignored.
struct LiteRtNvidiaHcInjectNormBuffers {
  const void* streams;        // [rows, streams, width]
  const void* sub;            // [rows, width]
  const void* shared;         // [rows, width]
  const void* gate_logit;     // [rows], BF16 or FP32 (gate_logit_fp32)
  const void* inject_logits;  // [rows, logits_stride]
  const void* scale;          // [streams, width]
  // The new streams [rows, streams, width], with an injection. Null where
  // nothing reads them; may be `streams` itself (in place).
  void* streams_out;
  // The normed streams [rows, streams, width], with `norm`. Not one of the
  // inputs.
  void* normed_out;
};

// Whether the launch takes the parameters: the ranges above, an injection or
// a norm (or both), and logits_stride and logits_offset within each other.
extern "C" bool LiteRtNvidiaHcInjectNormSupports(
    const LiteRtNvidiaHcInjectNormParams* params);

// One launch of `rows * streams` blocks, each a stream of a row, or, for many
// rows of four streams, of `rows` blocks, each a row (its sublayer's values
// are then read once for its streams): a choice by the parameters and the
// buffers' alignment alone, and the same bits either way. No workspace and no
// state: a launch may be captured into a CUDA graph and replayed.
extern "C" cudaError_t LiteRtNvidiaLaunchHcInjectNorm(
    const LiteRtNvidiaHcInjectNormParams* params,
    const LiteRtNvidiaHcInjectNormBuffers* buffers, cudaStream_t stream);

// The threads of a block, for tests: 128 or 256 (the default, also with any
// other value). The sums' order does not depend on it, so neither do the
// bits.
extern "C" void LiteRtNvidiaSetHcInjectNormThreadsForTest(int32_t threads);

// The blocks of a launch, for tests: 1, a block for each stream of a row; 2,
// a block for each row wherever a launch has one (four streams of at most
// 2048 values, a multiple of four, in buffers aligned to 8 bytes, and blocks
// of 256 threads), whatever its rows; anything else (the default), the
// launch's own choice by its rows. The sums' order does not depend on it, so
// neither do the bits.
extern "C" void LiteRtNvidiaSetHcInjectNormGeometryForTest(int32_t geometry);

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_HC_INJECT_NORM_H_
