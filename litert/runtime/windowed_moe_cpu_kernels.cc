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

#include "litert/runtime/windowed_moe_cpu_kernels.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "litert/c/internal/litert_logging.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_custom_op_kernel.h"
#include "litert/c/litert_layout.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer.h"
#include "weight_loader/streaming/expert_record_layout.h"
#include "weight_loader/streaming/windowed_moe_reference.h"
#include "weight_loader/streaming/windowed_op_schema.h"
#include "weight_loader/streaming/windowed_router.h"

namespace litert::internal {
namespace {

using ::weight_loader::streaming::ExpertRecordLayout;
using ::weight_loader::streaming::kWindowedMoeOp;
using ::weight_loader::streaming::kWindowedRouterSelectOp;
using ::weight_loader::streaming::ParseWindowedMoe;
using ::weight_loader::streaming::ParseWindowedRouterSelect;
using ::weight_loader::streaming::WindowedMoeParams;
using ::weight_loader::streaming::WindowedMoeReference;
using ::weight_loader::streaming::WindowedRouterParams;
using ::weight_loader::streaming::WindowedRouterSelect;

constexpr int kOpVersion = 1;

// What a run needs of the attributes of a node, `rows` aside. Two nodes whose
// operands have the same shapes must agree on it.
bool SameRouter(const WindowedRouterParams& a, const WindowedRouterParams& b) {
  return a.num_experts == b.num_experts && a.window_size == b.window_size &&
         a.combine == b.combine &&
         a.initial_window_ids == b.initial_window_ids &&
         a.max_active_experts == b.max_active_experts;
}

bool SameMoe(const WindowedMoeParams& a, const WindowedMoeParams& b) {
  const ExpertRecordLayout& x = a.layout;
  const ExpertRecordLayout& y = b.layout;
  // The zero points are compared as bits: both are finite.
  return x.num_experts == y.num_experts && x.ffw_dim == y.ffw_dim &&
         x.latent_dim == y.latent_dim && x.weight_bits == y.weight_bits &&
         std::memcmp(&x.weight_zero_point_offset, &y.weight_zero_point_offset,
                     sizeof(float)) == 0 &&
         x.record_stride == y.record_stride &&
         x.record_alignment == y.record_alignment &&
         x.gate_packed_offset == y.gate_packed_offset &&
         x.down_packed_offset == y.down_packed_offset &&
         x.gate_scale_offset == y.gate_scale_offset &&
         x.down_scale_offset == y.down_scale_offset &&
         a.window_size == b.window_size &&
         a.activation_quant == b.activation_quant;
}

// The attributes of the nodes of the two ops, in every model created with the
// options that the kernels were added to. One object serves both kernels. It
// is shared by the options (their opaque node) and by the nodes: each Init()
// takes a reference that the Destroy() of the node returns.
class KernelState {
 public:
  void Ref() { refs_.fetch_add(1, std::memory_order_relaxed); }
  void Unref() {
    if (refs_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
      delete this;
    }
  }

  void AddRouter(const void* attrs, size_t attrs_size) {
    WindowedRouterParams params;
    std::string error;
    const LiteRtStatus status = ParseWindowedRouterSelect(
        static_cast<const uint8_t*>(attrs), attrs_size, &params, &error);
    absl::MutexLock lock(&mutex_);
    if (status != kLiteRtStatusOk) {
      LITERT_LOG(LITERT_ERROR, "%s", error.c_str());
      if (router_error_.empty()) {
        router_error_ = std::move(error);
      }
      return;
    }
    for (const WindowedRouterParams& known : routers_) {
      if (SameRouter(known, params)) {
        return;
      }
    }
    routers_.push_back(std::move(params));
  }

  void AddMoe(const void* attrs, size_t attrs_size) {
    WindowedMoeParams params;
    std::string error;
    const LiteRtStatus status = ParseWindowedMoe(
        static_cast<const uint8_t*>(attrs), attrs_size, &params, &error);
    absl::MutexLock lock(&mutex_);
    if (status != kLiteRtStatusOk) {
      LITERT_LOG(LITERT_ERROR, "%s", error.c_str());
      if (moe_error_.empty()) {
        moe_error_ = std::move(error);
      }
      return;
    }
    for (const WindowedMoeParams& known : moes_) {
      if (SameMoe(known, params)) {
        return;
      }
    }
    moes_.push_back(std::move(params));
  }

  // The attributes of the router node whose operands have these shapes.
  LiteRtStatus FindRouter(int64_t num_experts, int64_t window_size,
                          WindowedRouterParams* params,
                          std::string* error) const {
    absl::MutexLock lock(&mutex_);
    if (!router_error_.empty()) {
      *error = router_error_;
      return kLiteRtStatusErrorInvalidArgument;
    }
    const WindowedRouterParams* found = nullptr;
    for (const WindowedRouterParams& known : routers_) {
      if (known.num_experts != num_experts ||
          known.window_size != window_size) {
        continue;
      }
      if (found != nullptr) {
        *error = std::string(kWindowedRouterSelectOp) +
                 ": nodes with the same operand shapes (" +
                 std::to_string(num_experts) + " experts, window " +
                 std::to_string(window_size) + ") have different attributes";
        return kLiteRtStatusErrorInvalidArgument;
      }
      found = &known;
    }
    if (found == nullptr) {
      *error = std::string(kWindowedRouterSelectOp) +
               ": no node has attributes for operands of " +
               std::to_string(num_experts) + " experts and a window of " +
               std::to_string(window_size);
      return kLiteRtStatusErrorInvalidArgument;
    }
    *params = *found;
    return kLiteRtStatusOk;
  }

  // The attributes of the experts node whose operands have these shapes.
  LiteRtStatus FindMoe(int64_t num_experts, int64_t window_size,
                       int64_t latent_dim, int64_t record_stride,
                       WindowedMoeParams* params, std::string* error) const {
    absl::MutexLock lock(&mutex_);
    if (!moe_error_.empty()) {
      *error = moe_error_;
      return kLiteRtStatusErrorInvalidArgument;
    }
    const WindowedMoeParams* found = nullptr;
    for (const WindowedMoeParams& known : moes_) {
      if (known.layout.num_experts != num_experts ||
          known.window_size != window_size ||
          known.layout.latent_dim != latent_dim ||
          known.layout.record_stride != record_stride) {
        continue;
      }
      if (found != nullptr) {
        *error = std::string(kWindowedMoeOp) +
                 ": nodes with the same operand shapes (" +
                 std::to_string(num_experts) + " experts, window " +
                 std::to_string(window_size) + ", latent " +
                 std::to_string(latent_dim) + ", record stride " +
                 std::to_string(record_stride) + ") have different attributes";
        return kLiteRtStatusErrorInvalidArgument;
      }
      found = &known;
    }
    if (found == nullptr) {
      *error = std::string(kWindowedMoeOp) +
               ": no node has attributes for operands of " +
               std::to_string(num_experts) + " experts, a window of " +
               std::to_string(window_size) + ", latent " +
               std::to_string(latent_dim) + " and a record stride of " +
               std::to_string(record_stride);
      return kLiteRtStatusErrorInvalidArgument;
    }
    *params = *found;
    return kLiteRtStatusOk;
  }

 private:
  ~KernelState() = default;

  std::atomic<int> refs_{1};
  mutable absl::Mutex mutex_;
  // Distinct attribute sets, and the first attributes that did not parse.
  std::vector<WindowedRouterParams> routers_ ABSL_GUARDED_BY(mutex_);
  std::vector<WindowedMoeParams> moes_ ABSL_GUARDED_BY(mutex_);
  std::string router_error_ ABSL_GUARDED_BY(mutex_);
  std::string moe_error_ ABSL_GUARDED_BY(mutex_);
};

// ---------------------------------------------------------------------------
// Operands.

// The elements of a layout; -1 if a dimension is not static or the count does
// not fit 64 bits. (A bank is E * record_stride bytes: more than 32 bits can
// count.)
int64_t NumElements(const LiteRtLayout& layout) {
  int64_t count = 1;
  for (unsigned int i = 0; i < layout.rank; ++i) {
    const int64_t dim = layout.dimensions[i];
    if (dim < 0) {
      return -1;
    }
    if (dim != 0 && count > std::numeric_limits<int64_t>::max() / dim) {
      return -1;
    }
    count *= dim;
  }
  return count;
}

int64_t LastDim(const LiteRtLayout& layout) {
  return layout.rank == 0 ? -1 : layout.dimensions[layout.rank - 1];
}

LiteRtLayout MatrixLayout(int64_t rows, int64_t columns) {
  LiteRtLayout layout = {};
  layout.rank = 2;
  layout.has_strides = false;
  layout.dimensions[0] = static_cast<int32_t>(rows);
  layout.dimensions[1] = static_cast<int32_t>(columns);
  return layout;
}

// An operand of a run, locked while this object lives.
class Operand {
 public:
  Operand() = default;
  Operand(const Operand&) = delete;
  Operand& operator=(const Operand&) = delete;
  ~Operand() {
    if (locked_ != nullptr) {
      LiteRtUnlockTensorBuffer(locked_);
    }
  }

  // Locks `buffer`, whose elements must be of `element_type`. `name` is for
  // messages.
  LiteRtStatus Lock(LiteRtTensorBuffer buffer, LiteRtElementType element_type,
                    LiteRtTensorBufferLockMode mode, const char* op,
                    const char* name, std::string* error) {
    LiteRtRankedTensorType type = {};
    if (buffer == nullptr ||
        LiteRtGetTensorBufferTensorType(buffer, &type) != kLiteRtStatusOk) {
      *error = std::string(op) + ": " + name + " has no tensor type";
      return kLiteRtStatusErrorInvalidArgument;
    }
    if (type.element_type != element_type) {
      *error = std::string(op) + ": " + name + " has the wrong element type";
      return kLiteRtStatusErrorInvalidArgument;
    }
    layout_ = type.layout;
    num_elements_ = NumElements(layout_);
    if (num_elements_ < 0) {
      *error = std::string(op) + ": " + name + " has no static shape";
      return kLiteRtStatusErrorInvalidArgument;
    }
    if (const LiteRtStatus status =
            LiteRtLockTensorBuffer(buffer, &data_, mode);
        status != kLiteRtStatusOk || data_ == nullptr) {
      *error = std::string(op) + ": " + name + " cannot be locked";
      data_ = nullptr;
      return status != kLiteRtStatusOk ? status
                                       : kLiteRtStatusErrorRuntimeFailure;
    }
    locked_ = buffer;
    return kLiteRtStatusOk;
  }

  const LiteRtLayout& layout() const { return layout_; }
  int64_t num_elements() const { return num_elements_; }
  template <typename T>
  T* data() const {
    return static_cast<T*>(data_);
  }

 private:
  LiteRtTensorBuffer locked_ = nullptr;
  LiteRtLayout layout_ = {};
  int64_t num_elements_ = 0;
  void* data_ = nullptr;
};

// Fills a floating point output with NaN, if it can be locked: the mark of a
// run that failed.
void Poison(LiteRtTensorBuffer buffer) {
  std::string ignored;
  Operand operand;
  if (operand.Lock(buffer, kLiteRtElementTypeFloat32,
                   kLiteRtTensorBufferLockModeWrite, "", "",
                   &ignored) != kLiteRtStatusOk) {
    return;
  }
  std::fill_n(operand.data<float>(), operand.num_elements(),
              std::numeric_limits<float>::quiet_NaN());
}

// ---------------------------------------------------------------------------
// odml.windowed_router_select

LiteRtStatus RouterInit(void* user_data, const void* init_data,
                        size_t init_data_size) {
  auto* state = static_cast<KernelState*>(user_data);
  state->Ref();
  state->AddRouter(init_data, init_data_size);
  return kLiteRtStatusOk;
}

LiteRtStatus RouterGetOutputLayouts(void* user_data, size_t num_inputs,
                                    const LiteRtLayout* input_layouts,
                                    size_t num_outputs,
                                    LiteRtLayout* output_layouts) {
  if (num_inputs != 2 || num_outputs != 3 || input_layouts == nullptr ||
      output_layouts == nullptr) {
    LITERT_LOG(LITERT_ERROR, "%s: expected 2 inputs and 3 outputs",
               kWindowedRouterSelectOp);
    return kLiteRtStatusErrorInvalidArgument;
  }
  // router_logits [..., E], window_state_in [1, K + 1].
  const int64_t num_experts = LastDim(input_layouts[0]);
  const int64_t logits = NumElements(input_layouts[0]);
  const int64_t window = NumElements(input_layouts[1]) - 1;
  if (num_experts < 1 || logits < 1 || window < 1) {
    LITERT_LOG(LITERT_ERROR, "%s: the operands have no usable static shape",
               kWindowedRouterSelectOp);
    return kLiteRtStatusErrorInvalidArgument;
  }
  const int64_t rows = logits / num_experts;
  output_layouts[0] = input_layouts[1];
  output_layouts[0].has_strides = false;
  output_layouts[1] = MatrixLayout(rows, window + 1);
  output_layouts[2] = MatrixLayout(rows, window);
  return kLiteRtStatusOk;
}

LiteRtStatus RouterRunOrError(const KernelState& state,
                              const LiteRtTensorBuffer* inputs,
                              LiteRtTensorBuffer* outputs, std::string* error) {
  const char* const op = kWindowedRouterSelectOp;
  Operand logits;
  Operand state_in;
  Operand state_out;
  Operand trace;
  Operand weights;
  LiteRtStatus status =
      logits.Lock(inputs[0], kLiteRtElementTypeFloat32,
                  kLiteRtTensorBufferLockModeRead, op, "router_logits", error);
  if (status == kLiteRtStatusOk) {
    status = state_in.Lock(inputs[1], kLiteRtElementTypeInt32,
                           kLiteRtTensorBufferLockModeRead, op,
                           "window_state_in", error);
  }
  if (status == kLiteRtStatusOk) {
    status = state_out.Lock(outputs[0], kLiteRtElementTypeInt32,
                            kLiteRtTensorBufferLockModeWrite, op,
                            "window_state_out", error);
  }
  if (status == kLiteRtStatusOk) {
    status =
        trace.Lock(outputs[1], kLiteRtElementTypeInt32,
                   kLiteRtTensorBufferLockModeWrite, op, "window_trace", error);
  }
  if (status == kLiteRtStatusOk) {
    status = weights.Lock(outputs[2], kLiteRtElementTypeFloat32,
                          kLiteRtTensorBufferLockModeWrite, op,
                          "combine_weights", error);
  }
  if (status != kLiteRtStatusOk) {
    return status;
  }

  const int64_t num_experts = LastDim(logits.layout());
  const int64_t window = state_in.num_elements() - 1;
  if (num_experts < 1 || window < 1 || logits.num_elements() < 1) {
    *error = std::string(op) + ": the operands have no usable shape";
    return kLiteRtStatusErrorInvalidArgument;
  }
  WindowedRouterParams params;
  if (status = state.FindRouter(num_experts, window, &params, error);
      status != kLiteRtStatusOk) {
    return status;
  }
  if (status = ::weight_loader::streaming::SetRouterRowsFromShape(
          logits.layout().dimensions, logits.layout().rank, &params, error);
      status != kLiteRtStatusOk) {
    return status;
  }
  const int64_t rows = params.rows;
  if (state_out.num_elements() != window + 1 ||
      trace.num_elements() != rows * (window + 1) ||
      weights.num_elements() != rows * window) {
    *error = std::string(op) + ": the outputs do not have the shapes of " +
             std::to_string(rows) + " rows and a window of " +
             std::to_string(window);
    return kLiteRtStatusErrorInvalidArgument;
  }
  WindowedRouterSelect(params, logits.data<const float>(),
                       /*logits_stride=*/static_cast<size_t>(num_experts),
                       state_in.data<const int32_t>(),
                       state_out.data<int32_t>(), trace.data<int32_t>(),
                       weights.data<float>());
  return kLiteRtStatusOk;
}

LiteRtStatus RouterRun(void* user_data, size_t num_inputs,
                       const LiteRtTensorBuffer* inputs, size_t num_outputs,
                       LiteRtTensorBuffer* outputs) {
  if (num_inputs != 2 || num_outputs != 3 || inputs == nullptr ||
      outputs == nullptr) {
    LITERT_LOG(LITERT_ERROR, "%s: expected 2 inputs and 3 outputs",
               kWindowedRouterSelectOp);
    return kLiteRtStatusErrorInvalidArgument;
  }
  std::string error;
  const LiteRtStatus status = RouterRunOrError(
      *static_cast<const KernelState*>(user_data), inputs, outputs, &error);
  if (status == kLiteRtStatusOk) {
    return status;
  }
  LITERT_LOG(LITERT_ERROR, "%s", error.c_str());
  // The window stays as it was, as far as it can be copied, and the weights
  // are not numbers.
  {
    std::string ignored;
    Operand state_in;
    Operand state_out;
    if (state_in.Lock(inputs[1], kLiteRtElementTypeInt32,
                      kLiteRtTensorBufferLockModeRead, "", "",
                      &ignored) == kLiteRtStatusOk &&
        state_out.Lock(outputs[0], kLiteRtElementTypeInt32,
                       kLiteRtTensorBufferLockModeWrite, "", "",
                       &ignored) == kLiteRtStatusOk &&
        state_in.num_elements() == state_out.num_elements()) {
      std::copy_n(state_in.data<const int32_t>(), state_in.num_elements(),
                  state_out.data<int32_t>());
    }
  }
  Poison(outputs[2]);
  return status;
}

// ---------------------------------------------------------------------------
// odml.windowed_moe

LiteRtStatus MoeInit(void* user_data, const void* init_data,
                     size_t init_data_size) {
  auto* state = static_cast<KernelState*>(user_data);
  state->Ref();
  state->AddMoe(init_data, init_data_size);
  return kLiteRtStatusOk;
}

LiteRtStatus MoeGetOutputLayouts(void* user_data, size_t num_inputs,
                                 const LiteRtLayout* input_layouts,
                                 size_t num_outputs,
                                 LiteRtLayout* output_layouts) {
  if (num_inputs != 4 || num_outputs != 1 || input_layouts == nullptr ||
      output_layouts == nullptr) {
    LITERT_LOG(LITERT_ERROR, "%s: expected 4 inputs and 1 output",
               kWindowedMoeOp);
    return kLiteRtStatusErrorInvalidArgument;
  }
  // z_out has the type and the shape of z_in.
  output_layouts[0] = input_layouts[0];
  output_layouts[0].has_strides = false;
  return kLiteRtStatusOk;
}

LiteRtStatus MoeRunOrError(const KernelState& state,
                           const LiteRtTensorBuffer* inputs,
                           LiteRtTensorBuffer* outputs, std::string* error) {
  const char* const op = kWindowedMoeOp;
  Operand z_in;
  Operand trace;
  Operand weights;
  Operand bank;
  Operand z_out;
  LiteRtStatus status =
      z_in.Lock(inputs[0], kLiteRtElementTypeFloat32,
                kLiteRtTensorBufferLockModeRead, op, "z_in", error);
  if (status == kLiteRtStatusOk) {
    status =
        trace.Lock(inputs[1], kLiteRtElementTypeInt32,
                   kLiteRtTensorBufferLockModeRead, op, "window_trace", error);
  }
  if (status == kLiteRtStatusOk) {
    status = weights.Lock(inputs[2], kLiteRtElementTypeFloat32,
                          kLiteRtTensorBufferLockModeRead, op,
                          "combine_weights", error);
  }
  if (status == kLiteRtStatusOk) {
    status =
        bank.Lock(inputs[3], kLiteRtElementTypeUInt8,
                  kLiteRtTensorBufferLockModeRead, op, "expert_bank", error);
  }
  if (status == kLiteRtStatusOk) {
    status = z_out.Lock(outputs[0], kLiteRtElementTypeFloat32,
                        kLiteRtTensorBufferLockModeWrite, op, "z_out", error);
  }
  if (status != kLiteRtStatusOk) {
    return status;
  }

  // z_in [..., L], window_trace [T, K + 1], combine_weights [T, K],
  // expert_bank [E, record_stride].
  const int64_t latent = LastDim(z_in.layout());
  if (latent < 1 || z_in.num_elements() < 1) {
    *error = std::string(op) + ": z_in has no usable shape";
    return kLiteRtStatusErrorInvalidArgument;
  }
  const int64_t rows = z_in.num_elements() / latent;
  const int64_t window = trace.num_elements() / rows - 1;
  if (window < 1 || trace.num_elements() != rows * (window + 1) ||
      weights.num_elements() != rows * window) {
    *error = std::string(op) +
             ": window_trace and combine_weights do not have the " +
             std::to_string(rows) + " rows of z_in";
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (bank.layout().rank != 2 || bank.layout().dimensions[0] < 1 ||
      bank.layout().dimensions[1] < 1) {
    *error =
        std::string(op) + ": expert_bank is not [experts, record_stride] bytes";
    return kLiteRtStatusErrorInvalidArgument;
  }
  const int64_t num_experts = bank.layout().dimensions[0];
  const int64_t record_stride = bank.layout().dimensions[1];
  if (z_out.num_elements() != z_in.num_elements()) {
    *error = std::string(op) + ": z_out does not have the shape of z_in";
    return kLiteRtStatusErrorInvalidArgument;
  }
  WindowedMoeParams params;
  if (status = state.FindMoe(num_experts, window, latent, record_stride,
                             &params, error);
      status != kLiteRtStatusOk) {
    return status;
  }
  if (status = ::weight_loader::streaming::SetMoeRowsFromShape(
          z_in.layout().dimensions, z_in.layout().rank, &params, error);
      status != kLiteRtStatusOk) {
    return status;
  }
  const uint8_t* const records = bank.data<const uint8_t>();
  const size_t stride = static_cast<size_t>(record_stride);
  WindowedMoeReference(
      params,
      [records, stride](uint32_t expert) { return records + expert * stride; },
      z_in.data<const float>(), trace.data<const int32_t>(),
      weights.data<const float>(), z_out.data<float>());
  return kLiteRtStatusOk;
}

LiteRtStatus MoeRun(void* user_data, size_t num_inputs,
                    const LiteRtTensorBuffer* inputs, size_t num_outputs,
                    LiteRtTensorBuffer* outputs) {
  if (num_inputs != 4 || num_outputs != 1 || inputs == nullptr ||
      outputs == nullptr) {
    LITERT_LOG(LITERT_ERROR, "%s: expected 4 inputs and 1 output",
               kWindowedMoeOp);
    return kLiteRtStatusErrorInvalidArgument;
  }
  std::string error;
  const LiteRtStatus status = MoeRunOrError(
      *static_cast<const KernelState*>(user_data), inputs, outputs, &error);
  if (status != kLiteRtStatusOk) {
    LITERT_LOG(LITERT_ERROR, "%s", error.c_str());
    Poison(outputs[0]);
  }
  return status;
}

LiteRtStatus KernelDestroy(void* user_data) {
  static_cast<KernelState*>(user_data)->Unref();
  return kLiteRtStatusOk;
}

// The node only keeps the kernels alive: it says nothing that a compiled
// model depends on, and its payload is not a string.
uint64_t HashKernelsNode(const void* /*payload*/) {
  return 0x6f646d6c2e776d6fULL;
}

}  // namespace

LiteRtStatus AddWindowedMoeCpuKernels(LiteRtOptions options) {
  if (options == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  LiteRtOpaqueOptions opaque = nullptr;
  if (LiteRtGetOpaqueOptions(options, &opaque) == kLiteRtStatusOk &&
      opaque != nullptr) {
    void* payload = nullptr;
    if (LiteRtFindOpaqueOptionsData(opaque, kWindowedMoeCpuKernelsOptionsId,
                                    &payload) == kLiteRtStatusOk) {
      return kLiteRtStatusOk;  // These options have the kernels.
    }
  }

  // The options own the first reference, through their node.
  auto* state = new KernelState();
  LiteRtOpaqueOptions node = nullptr;
  if (const LiteRtStatus status = LiteRtCreateOpaqueOptions(
          kWindowedMoeCpuKernelsOptionsId, state,
          [](void* payload) { static_cast<KernelState*>(payload)->Unref(); },
          &node);
      status != kLiteRtStatusOk) {
    state->Unref();
    return status;
  }
  if (const LiteRtStatus status =
          LiteRtSetOpaqueOptionsHash(node, &HashKernelsNode);
      status != kLiteRtStatusOk) {
    LiteRtDestroyOpaqueOptions(node);
    return status;
  }
  if (const LiteRtStatus status = LiteRtAddOpaqueOptions(options, node);
      status != kLiteRtStatusOk) {
    LiteRtDestroyOpaqueOptions(node);
    return status;
  }

  const LiteRtCustomOpKernel router = {
      /*.Init=*/RouterInit,
      /*.GetOutputLayouts=*/RouterGetOutputLayouts,
      /*.Run=*/RouterRun,
      /*.Destroy=*/KernelDestroy,
  };
  const LiteRtCustomOpKernel moe = {
      /*.Init=*/MoeInit,
      /*.GetOutputLayouts=*/MoeGetOutputLayouts,
      /*.Run=*/MoeRun,
      /*.Destroy=*/KernelDestroy,
  };
  if (const LiteRtStatus status = LiteRtAddCustomOpKernelOption(
          options, kWindowedRouterSelectOp, kOpVersion, &router, state);
      status != kLiteRtStatusOk) {
    return status;
  }
  return LiteRtAddCustomOpKernelOption(options, kWindowedMoeOp, kOpVersion,
                                       &moe, state);
}

}  // namespace litert::internal
