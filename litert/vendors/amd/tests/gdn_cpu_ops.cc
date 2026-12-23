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

// CPU reference kernels for the Qwen3.5 custom ops `gated_delta_update` and
// `gdn_tril_inv`, registered through the LiteRT C API so that amd_llm_bench can
// run such a model with --accelerator=cpu. The math is the Eigen implementation
// in litert/experimental/custom_ops/gated_delta_net/; this file only adapts it
// to LiteRtCustomOpKernel. It is a test/reference aid and is not linked into
// the AMD dispatch or compiler plugin.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "litert/c/litert_common.h"
#include "litert/c/litert_custom_op_kernel.h"
#include "litert/c/litert_layout.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/experimental/custom_ops/gated_delta_net/gated_delta_update_impl.h"

namespace {

namespace gdn = litert::gated_delta_net;

#define GDN_CHECK(expr)                                                       \
  do {                                                                        \
    const LiteRtStatus gdn_status = (expr);                                   \
    if (gdn_status != kLiteRtStatusOk) {                                      \
      std::fprintf(stderr, "gdn_cpu_ops: %s failed (%d) at line %d\n", #expr, \
                   static_cast<int>(gdn_status), __LINE__);                   \
      return gdn_status;                                                      \
    }                                                                         \
  } while (0)

// Maps a buffer for the lifetime of the object.
class Mapped {
 public:
  Mapped(LiteRtTensorBuffer buf, LiteRtTensorBufferLockMode mode) : buf_(buf) {
    status_ = LiteRtLockTensorBuffer(buf, &ptr_, mode);
  }
  ~Mapped() {
    if (status_ == kLiteRtStatusOk) LiteRtUnlockTensorBuffer(buf_);
  }
  Mapped(const Mapped&) = delete;
  Mapped& operator=(const Mapped&) = delete;
  bool ok() const { return status_ == kLiteRtStatusOk && ptr_ != nullptr; }
  float* f32() const { return static_cast<float*>(ptr_); }
  const int32_t* i32() const { return static_cast<const int32_t*>(ptr_); }

 private:
  LiteRtTensorBuffer buf_;
  void* ptr_ = nullptr;
  LiteRtStatus status_ = kLiteRtStatusErrorRuntimeFailure;
};

LiteRtStatus NoInit(void*, const void*, size_t) { return kLiteRtStatusOk; }
LiteRtStatus NoDestroy(void*) { return kLiteRtStatusOk; }

// ---- gdn_tril_inv: 1 input, 1 output of the same shape
// ---------------------------------------
LiteRtStatus TrilInvLayouts(void*, size_t num_in, const LiteRtLayout* in,
                            size_t num_out, LiteRtLayout* out) {
  if (num_in != 1 || num_out != 1) return kLiteRtStatusErrorInvalidArgument;
  out[0] = in[0];
  return kLiteRtStatusOk;
}

LiteRtStatus TrilInvRun(void*, size_t num_in, const LiteRtTensorBuffer* in,
                        size_t num_out, LiteRtTensorBuffer* out) {
  if (num_in != 1 || num_out != 1) return kLiteRtStatusErrorInvalidArgument;
  LiteRtRankedTensorType t;
  GDN_CHECK(LiteRtGetTensorBufferTensorType(in[0], &t));
  const unsigned rank = t.layout.rank;
  if (rank < 2) return kLiteRtStatusErrorInvalidArgument;
  const int c = t.layout.dimensions[rank - 1];
  if (t.layout.dimensions[rank - 2] != c)
    return kLiteRtStatusErrorInvalidArgument;
  size_t total = 1;
  for (unsigned i = 0; i < rank; ++i)
    total *= static_cast<size_t>(t.layout.dimensions[i]);
  Mapped src(in[0], kLiteRtTensorBufferLockModeRead);
  Mapped dst(out[0], kLiteRtTensorBufferLockModeWrite);
  if (!src.ok() || !dst.ok()) return kLiteRtStatusErrorRuntimeFailure;
  gdn::ComputeTrilInv(src.f32(), dst.f32(), static_cast<int>(total), c);
  return kLiteRtStatusOk;
}

// ---- gated_delta_update: 6 or 7 inputs (q,k,v,beta,g,rec_state[,valid_len]),
// 2 outputs ---------
LiteRtStatus GdnLayouts(void*, size_t num_in, const LiteRtLayout* in,
                        size_t num_out, LiteRtLayout* out) {
  if ((num_in != 6 && num_in != 7) || num_out != 2)
    return kLiteRtStatusErrorInvalidArgument;
  out[0] = in[2];  // v shape
  out[1] = in[5];  // recurrent state shape
  return kLiteRtStatusOk;
}

LiteRtStatus GdnRun(void*, size_t num_in, const LiteRtTensorBuffer* in,
                    size_t num_out, LiteRtTensorBuffer* out) {
  if ((num_in != 6 && num_in != 7) || num_out != 2)
    return kLiteRtStatusErrorInvalidArgument;
  LiteRtRankedTensorType q_t, v_t;
  GDN_CHECK(LiteRtGetTensorBufferTensorType(in[0], &q_t));
  GDN_CHECK(LiteRtGetTensorBufferTensorType(in[2], &v_t));
  if (q_t.layout.rank < 4 || v_t.layout.rank < 4)
    return kLiteRtStatusErrorInvalidArgument;
  const int B = v_t.layout.dimensions[0];
  const int H = v_t.layout.dimensions[1];
  const int H_k = q_t.layout.dimensions[1];
  const int N = v_t.layout.dimensions[2];
  const int D_k = q_t.layout.dimensions[3];
  const int D_v = v_t.layout.dimensions[3];

  std::vector<int> valid_len;
  const int* valid_len_ptr = nullptr;
  if (num_in == 7) {
    LiteRtRankedTensorType vl_t;
    GDN_CHECK(LiteRtGetTensorBufferTensorType(in[6], &vl_t));
    Mapped vl(in[6], kLiteRtTensorBufferLockModeRead);
    if (!vl.ok()) return kLiteRtStatusErrorRuntimeFailure;
    valid_len.resize(B);
    for (int b = 0; b < B; ++b) {
      if (vl_t.element_type == kLiteRtElementTypeInt32) {
        valid_len[b] = vl.i32()[b];
      } else if (vl_t.element_type == kLiteRtElementTypeFloat32) {
        valid_len[b] = static_cast<int>(vl.f32()[b]);
      } else {
        return kLiteRtStatusErrorInvalidArgument;
      }
    }
    valid_len_ptr = valid_len.data();
  }

  Mapped q(in[0], kLiteRtTensorBufferLockModeRead);
  Mapped k(in[1], kLiteRtTensorBufferLockModeRead);
  Mapped v(in[2], kLiteRtTensorBufferLockModeRead);
  Mapped beta(in[3], kLiteRtTensorBufferLockModeRead);
  Mapped g(in[4], kLiteRtTensorBufferLockModeRead);
  Mapped rec(in[5], kLiteRtTensorBufferLockModeRead);
  Mapped core(out[0], kLiteRtTensorBufferLockModeWrite);
  Mapped new_rec(out[1], kLiteRtTensorBufferLockModeWrite);
  if (!q.ok() || !k.ok() || !v.ok() || !beta.ok() || !g.ok() || !rec.ok() ||
      !core.ok() || !new_rec.ok()) {
    return kLiteRtStatusErrorRuntimeFailure;
  }
  gdn::ComputeGatedDeltaUpdateRecurrent(
      q.f32(), k.f32(), v.f32(), beta.f32(), g.f32(), rec.f32(), core.f32(),
      new_rec.f32(), B, H, N, D_k, D_v, H_k, valid_len_ptr);
  return kLiteRtStatusOk;
}

const LiteRtCustomOpKernel kTrilInvKernel = {NoInit, TrilInvLayouts, TrilInvRun,
                                             NoDestroy};
const LiteRtCustomOpKernel kGdnKernel = {NoInit, GdnLayouts, GdnRun, NoDestroy};

}  // namespace

// Registers both kernels on `options` (the kernel structs have static storage
// duration).
extern "C" LiteRtStatus AmdBenchRegisterGdnCpuOps(LiteRtOptions options) {
  GDN_CHECK(LiteRtAddCustomOpKernelOption(options, "gdn_tril_inv", 1,
                                          &kTrilInvKernel, nullptr));
  GDN_CHECK(LiteRtAddCustomOpKernelOption(options, "gated_delta_update", 1,
                                          &kGdnKernel, nullptr));
  return kLiteRtStatusOk;
}
