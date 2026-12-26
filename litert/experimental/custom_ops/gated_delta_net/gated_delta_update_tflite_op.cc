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

#include "litert/experimental/custom_ops/gated_delta_net/gated_delta_update_tflite_op.h"

#include <cstdint>
#include <limits>
#include <vector>

#include "litert/experimental/custom_ops/gated_delta_net/gated_delta_update_impl.h"
#include "tflite/c/c_api_types.h"
#include "tflite/c/common.h"
#include "tflite/kernels/internal/tensor_ctypes.h"
#include "tflite/kernels/kernel_util.h"
#include "tflite/mutable_op_resolver.h"

namespace litert_torch {
namespace gdn_kernels {

// ============================================================================
// 1. Lower Triangular Inversion Kernel (gdn_tril_inv)
// ============================================================================

TfLiteStatus PrepareTrilInv(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE_EQ(context, node->inputs->size, 1);
  TF_LITE_ENSURE_EQ(context, node->outputs->size, 1);
  const TfLiteTensor* input = tflite::GetInput(context, node, 0);
  TfLiteTensor* output = tflite::GetOutput(context, node, 0);
  TF_LITE_ENSURE_TYPES_EQ(context, output->type, input->type);
  TF_LITE_ENSURE_EQ(context, input->type, kTfLiteFloat32);
  TfLiteIntArray* output_shape = TfLiteIntArrayCopy(input->dims);
  return context->ResizeTensor(context, output, output_shape);
}

TfLiteStatus EvalTrilInv(TfLiteContext* context, TfLiteNode* node) {
  const TfLiteTensor* input = tflite::GetInput(context, node, 0);
  TfLiteTensor* output = tflite::GetOutput(context, node, 0);

  const float* in_data = input->data.f;
  float* out_data = output->data.f;
  const int dims_count = input->dims->size;
  TF_LITE_ENSURE(context, dims_count >= 2);
  const int C = input->dims->data[dims_count - 1];
  TF_LITE_ENSURE_EQ(context, input->dims->data[dims_count - 2], C);

  const int total_elements = tflite::GetTensorShape(input).FlatSize();
  ::litert::gated_delta_net::ComputeTrilInv(in_data, out_data, total_elements,
                                            C);
  return kTfLiteOk;
}

TfLiteRegistration* GetTrilInvRegistration() {
  static TfLiteRegistration reg = {nullptr, nullptr, PrepareTrilInv,
                                   EvalTrilInv};
  return &reg;
}

// ============================================================================
// 2. GatedDeltaUpdate Kernel (gated_delta_update)
// ============================================================================

TfLiteStatus PrepareGatedDeltaUpdate(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE(context, node->inputs->size == 6 || node->inputs->size == 7);
  TF_LITE_ENSURE_EQ(context, node->outputs->size, 2);
  const TfLiteTensor* q_t = tflite::GetInput(context, node, 0);
  const TfLiteTensor* k_t = tflite::GetInput(context, node, 1);
  const TfLiteTensor* v_t = tflite::GetInput(context, node, 2);
  const TfLiteTensor* rec_state = tflite::GetInput(context, node, 5);
  TfLiteTensor* core_out = tflite::GetOutput(context, node, 0);
  TfLiteTensor* new_rec = tflite::GetOutput(context, node, 1);

  TF_LITE_ENSURE_EQ(context, q_t->type, kTfLiteFloat32);
  TF_LITE_ENSURE_EQ(context, k_t->type, kTfLiteFloat32);
  TF_LITE_ENSURE_EQ(context, v_t->type, kTfLiteFloat32);
  TF_LITE_ENSURE_EQ(context, rec_state->type, kTfLiteFloat32);

  // EvalGatedDeltaUpdate indexes every operand with strides derived from the
  // B / H / H_k / N / D_k / D_v scalars taken from q_t and v_t, so each
  // operand must hold exactly the number of elements those strides produce.
  const TfLiteTensor* beta_t = tflite::GetInput(context, node, 3);
  const TfLiteTensor* g_t = tflite::GetInput(context, node, 4);
  TF_LITE_ENSURE(context, q_t->dims->size >= 4 && k_t->dims->size >= 4 &&
                              v_t->dims->size >= 4 &&
                              rec_state->dims->size >= 4);
  const int B = v_t->dims->data[0];
  const int H = v_t->dims->data[1];
  const int H_k = q_t->dims->data[1];
  const int N = v_t->dims->data[2];
  const int D_k = q_t->dims->data[3];
  const int D_v = v_t->dims->data[3];
  TF_LITE_ENSURE(context, B > 0 && H > 0 && H_k > 0 && N > 0 && D_k > 0 &&
                              D_v > 0 && H % H_k == 0);
  // 64-bit products, so the recurrent-state extent B * H * D_k * D_v is not
  // truncated for real decoder geometries before it is compared against the
  // declared tensor extents.
  const int64_t expected_q_64 = static_cast<int64_t>(B) * H_k * N * D_k;
  const int64_t expected_v_64 = static_cast<int64_t>(B) * H * N * D_v;
  const int64_t expected_scalar_64 = static_cast<int64_t>(B) * H * N;
  const int64_t expected_rec_64 = static_cast<int64_t>(B) * H * D_k * D_v;
  const int64_t max_flat = std::numeric_limits<int>::max();
  TF_LITE_ENSURE(context, expected_q_64 <= max_flat &&
                              expected_v_64 <= max_flat &&
                              expected_scalar_64 <= max_flat &&
                              expected_rec_64 <= max_flat);
  const int expected_q = static_cast<int>(expected_q_64);
  const int expected_v = static_cast<int>(expected_v_64);
  const int expected_scalar = static_cast<int>(expected_scalar_64);
  const int expected_rec = static_cast<int>(expected_rec_64);
  TF_LITE_ENSURE_EQ(context, tflite::GetTensorShape(q_t).FlatSize(),
                    expected_q);
  TF_LITE_ENSURE_EQ(context, tflite::GetTensorShape(k_t).FlatSize(),
                    expected_q);
  TF_LITE_ENSURE_EQ(context, tflite::GetTensorShape(v_t).FlatSize(),
                    expected_v);
  TF_LITE_ENSURE_EQ(context, tflite::GetTensorShape(beta_t).FlatSize(),
                    expected_scalar);
  TF_LITE_ENSURE_EQ(context, tflite::GetTensorShape(g_t).FlatSize(),
                    expected_scalar);
  TF_LITE_ENSURE_EQ(context, tflite::GetTensorShape(rec_state).FlatSize(),
                    expected_rec);
  TF_LITE_ENSURE_EQ(context, tflite::GetTensorShape(new_rec).FlatSize(),
                    expected_rec);
  if (node->inputs->size == 7) {
    const TfLiteTensor* valid_len = tflite::GetInput(context, node, 6);
    TF_LITE_ENSURE(context, valid_len->type == kTfLiteInt32 ||
                                valid_len->type == kTfLiteFloat32);
    TF_LITE_ENSURE_EQ(context, tflite::GetTensorShape(valid_len).FlatSize(),
                      B);
  }

  TfLiteIntArray* out_shape0 = TfLiteIntArrayCopy(v_t->dims);
  TF_LITE_ENSURE_OK(context,
                    context->ResizeTensor(context, core_out, out_shape0));

  TfLiteIntArray* out_shape1 = TfLiteIntArrayCopy(rec_state->dims);
  TF_LITE_ENSURE_OK(context,
                    context->ResizeTensor(context, new_rec, out_shape1));

  return kTfLiteOk;
}

TfLiteStatus EvalGatedDeltaUpdate(TfLiteContext* context, TfLiteNode* node) {
  const TfLiteTensor* q_t = tflite::GetInput(context, node, 0);
  const TfLiteTensor* k_t = tflite::GetInput(context, node, 1);
  const TfLiteTensor* v_t = tflite::GetInput(context, node, 2);
  const TfLiteTensor* beta_t = tflite::GetInput(context, node, 3);
  const TfLiteTensor* g_t = tflite::GetInput(context, node, 4);
  const TfLiteTensor* rec_state = tflite::GetInput(context, node, 5);
  TfLiteTensor* core_out = tflite::GetOutput(context, node, 0);
  TfLiteTensor* new_rec = tflite::GetOutput(context, node, 1);

  TF_LITE_ENSURE(context, q_t->dims->size >= 4);
  const int B = v_t->dims->data[0];
  const int H = v_t->dims->data[1];
  const int H_k = q_t->dims->data[1];
  const int N = v_t->dims->data[2];
  const int D_k = q_t->dims->data[3];
  const int D_v = v_t->dims->data[3];

  std::vector<int> valid_len_vec;
  const int* valid_len_ptr = nullptr;
  if (node->inputs->size == 7) {
    const TfLiteTensor* valid_len_tensor = tflite::GetInput(context, node, 6);
    const int num_elems = tflite::GetTensorShape(valid_len_tensor).FlatSize();
    TF_LITE_ENSURE_EQ(context, num_elems, B);
    valid_len_vec.resize(B);
    for (int b = 0; b < B; ++b) {
      valid_len_vec[b] = (valid_len_tensor->type == kTfLiteInt32)
                             ? valid_len_tensor->data.i32[b]
                             : static_cast<int>(valid_len_tensor->data.f[b]);
    }
    valid_len_ptr = valid_len_vec.data();
  }

  // Dispatch to only recurrent implementation for now
  ::litert::gated_delta_net::ComputeGatedDeltaUpdateRecurrent(
      q_t->data.f, k_t->data.f, v_t->data.f, beta_t->data.f, g_t->data.f,
      rec_state->data.f, core_out->data.f, new_rec->data.f, B, H, N, D_k, D_v,
      H_k, valid_len_ptr);
  return kTfLiteOk;
}

TfLiteRegistration* GetGatedDeltaUpdateRegistration() {
  static TfLiteRegistration reg = {nullptr, nullptr, PrepareGatedDeltaUpdate,
                                   EvalGatedDeltaUpdate};
  return &reg;
}

void TfLiteRegisterer(tflite::MutableOpResolver* resolver) {
  resolver->AddCustom("custom_call.gdn_tril_inv", GetTrilInvRegistration());
  resolver->AddCustom("gdn_tril_inv", GetTrilInvRegistration());
  resolver->AddCustom("custom_call.gated_delta_update",
                      GetGatedDeltaUpdateRegistration());
  resolver->AddCustom("gated_delta_update", GetGatedDeltaUpdateRegistration());
}

}  // namespace gdn_kernels
}  // namespace litert_torch
