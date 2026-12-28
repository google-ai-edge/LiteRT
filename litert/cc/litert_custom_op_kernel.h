// Copyright 2025 Google LLC.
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

#ifndef ODML_LITERT_LITERT_CC_LITERT_CUSTOM_OP_KERNEL_H_
#define ODML_LITERT_LITERT_CC_LITERT_CUSTOM_OP_KERNEL_H_

// copybara:uncomment(internal) #include <atomic>
#include <cstddef>
// copybara:uncomment(internal) #include <memory>
// copybara:uncomment(internal) #include <optional>
#include <string>
// copybara:uncomment(internal) #include <utility>
#include <vector>

#include "litert/c/internal/litert_logging.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_custom_op_kernel.h"
#include "litert/c/litert_layout.h"
// copybara:uncomment(internal) #include "litert/c/litert_model_types.h"
#include "litert/cc/internal/litert_handle.h"
// copybara:uncomment(internal) #include "litert/cc/internal/litert_runtime_proxy.h"
#include "litert/cc/litert_common.h"
// copybara:uncomment(internal) #include "litert/cc/litert_environment.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_layout.h"
// copybara:uncomment(internal) #include "litert/cc/litert_macros.h"
// copybara:uncomment(internal) #include "litert/cc/litert_ranked_tensor_type.h"
#include "litert/cc/litert_tensor_buffer.h"
// copybara:uncomment(internal) #include "litert/cc/litert_tensor_buffer_requirements.h"
// copybara:uncomment(internal) #include "litert/cc/litert_tensor_buffer_types.h"

namespace litert {

/// @brief Defines the C++ interface for custom operator kernels in LiteRT.
class CustomOpKernel {
 public:
  virtual ~CustomOpKernel() = default;

  LiteRtCustomOpKernel& GetLiteRtCustomOpKernel() { return custom_op_kernel_; }

  virtual const std::string& OpName() const = 0;
  virtual int OpVersion() const = 0;

  virtual Expected<void> Init(const void* init_data, size_t init_data_size) = 0;

  virtual Expected<void> GetOutputLayouts(
      const std::vector<Layout>& input_layouts,
      std::vector<Layout>& output_layouts) = 0;

  virtual Expected<void> Run(const std::vector<TensorBuffer>& inputs,
                             std::vector<TensorBuffer>& outputs) = 0;

  virtual Expected<void> Destroy() = 0;

 protected:
  CustomOpKernel() {
    custom_op_kernel_.Init = InitHelper;
    custom_op_kernel_.GetOutputLayouts = GetOutputLayoutsHelper;
    custom_op_kernel_.Run = RunHelper;
    custom_op_kernel_.Destroy = DestroyHelper;
  }

 private:
  static LiteRtStatus InitHelper(void* user_data, const void* init_data,
                                 size_t init_data_size) {
    auto* self = static_cast<CustomOpKernel*>(user_data);
    if (auto status = self->Init(init_data, init_data_size); !status) {
      LITERT_LOG(LITERT_ERROR, "%s", status.Error().Message().c_str());
      return litert::ToLiteRtStatus(status.Error().StatusCC());
    }
    return kLiteRtStatusOk;
  }
  static LiteRtStatus GetOutputLayoutsHelper(void* user_data, size_t num_inputs,
                                             const LiteRtLayout* input_layouts,
                                             size_t num_outputs,
                                             LiteRtLayout* output_layouts) {
    auto* self = static_cast<CustomOpKernel*>(user_data);

    std::vector<Layout> input_layouts_vector;
    input_layouts_vector.reserve(num_inputs);
    for (auto i = 0; i < num_inputs; ++i) {
      input_layouts_vector.push_back(Layout(input_layouts[i]));
    }

    std::vector<Layout> output_layouts_vector(num_outputs);

    if (auto status =
            self->GetOutputLayouts(input_layouts_vector, output_layouts_vector);
        !status) {
      LITERT_LOG(LITERT_ERROR, "%s", status.Error().Message().c_str());
      return litert::ToLiteRtStatus(status.Error().StatusCC());
    }

    for (auto i = 0; i < num_outputs; ++i) {
      output_layouts[i] = static_cast<LiteRtLayout>(output_layouts_vector[i]);
    }

    return kLiteRtStatusOk;
  }
  static LiteRtStatus RunHelper(void* user_data, size_t num_inputs,
                                const LiteRtTensorBuffer* inputs,
                                size_t num_outputs,
                                LiteRtTensorBuffer* outputs) {
    auto* self = static_cast<CustomOpKernel*>(user_data);

    std::vector<TensorBuffer> inputs_;
    inputs_.reserve(num_inputs);
    for (auto i = 0; i < num_inputs; ++i) {
      inputs_.push_back(TensorBuffer::WrapCObject(inputs[i], OwnHandle::kNo));
    }

    std::vector<TensorBuffer> outputs_;
    outputs_.reserve(num_outputs);
    for (auto i = 0; i < num_outputs; ++i) {
      outputs_.push_back(TensorBuffer::WrapCObject(outputs[i], OwnHandle::kNo));
    }

    if (auto status = self->Run(inputs_, outputs_); !status) {
      LITERT_LOG(LITERT_ERROR, "%s", status.Error().Message().c_str());
      return litert::ToLiteRtStatus(status.Error().StatusCC());
    }

    return kLiteRtStatusOk;
  }
  static LiteRtStatus DestroyHelper(void* user_data) {
    auto* self = static_cast<CustomOpKernel*>(user_data);
    if (auto status = self->Destroy(); !status) {
      LITERT_LOG(LITERT_ERROR, "%s", status.Error().Message().c_str());
      return litert::ToLiteRtStatus(status.Error().StatusCC());
    }
    return kLiteRtStatusOk;
  }

  LiteRtCustomOpKernel custom_op_kernel_;
};

// copybara:uncomment_begin(internal)
// class Options;
// 
// /// @brief Defines the C++ interface for version 2 custom operator kernels.
// ///
// /// Compared to `CustomOpKernel`, a version 2 kernel
// ///
// /// - gets the `Environment` of the compiled model in `Init()`, e.g. to read
// ///   the GPU device and command queue that are shared with the accelerators
// ///   (via `Environment::GetOptions()` with
// ///   `EnvironmentOptions::Tag::kMetalDevice` and `kMetalCommandQueue`);
// /// - can have one instance per node of the model (see `NewNodeInstance()`);
// /// - can ask for other tensor buffer types than host memory, so that it can
// ///   exchange GPU buffers with its neighbors without a round trip through host
// ///   memory (see `SupportedBufferTypes()`).
// ///
// /// A kernel for a single node only overrides `OpName()`, `Init()`,
// /// `GetOutputLayouts()` and `Run()`:
// ///
// /// @code
// /// class MyKernel : public litert::CustomOpKernelV2 { ... };
// /// MyKernel kernel;
// /// options.AddCustomOpKernel(kernel);  // `kernel` must outlive the model.
// /// @endcode
// ///
// /// A kernel for a model with several nodes of the op, each with its own state
// /// and custom options, also overrides `NewNodeInstance()`. The registered
// /// object then acts as a factory that typically holds what the nodes share
// /// (e.g. a cache of compiled GPU pipelines) and passes it to the objects it
// /// creates:
// ///
// /// @code
// /// std::unique_ptr<litert::CustomOpKernelV2> NewNodeInstance() override {
// ///   return std::make_unique<MyKernel>(shared_cache_);
// /// }
// /// @endcode
// ///
// /// Notes for kernels that run on a GPU:
// ///
// /// - A node with a version 2 kernel is always run by that kernel. No
// ///   accelerator takes it, even one that implements an op of the same name;
// ///   the GPU accelerator takes the ops before and after the node.
// /// - The kernel shares the command queue of the environment with the GPU
// ///   accelerator. Work that is committed to the queue runs in the order of
// ///   the commits, so a kernel only encodes and commits its work in `Run()`.
// ///   It does not wait for the GPU and does not attach events to its outputs:
// ///   LiteRT waits for the queue before the CPU reads an output that the
// ///   kernel wrote as a GPU buffer.
// /// - The exception is a kernel that reads GPU buffers and writes an output in
// ///   host memory: it has to wait for its own work before it returns, since the
// ///   CPU reads that memory right away.
// /// - A kernel whose `UsesSharedGpuCommands()` returns true does not create
// ///   and commit a command buffer per node: it encodes into the command
// ///   encoder or command buffer that LiteRT shares with all the GPU users of a
// ///   run (see `SharedMetalComputeCommandEncoder()`), which costs less CPU
// ///   time per node.
// /// - With Metal, tensors are exchanged as `TensorBufferType::kMetalBufferPacked`
// ///   buffers: the `id<MTLBuffer>` of `TensorBuffer::GetMetalBuffer()`, with
// ///   shared storage and the data at offset 0, holding the elements of the
// ///   tensor densely packed in row-major order in the element type of the
// ///   tensor (`TensorBuffer::PackedSize()` bytes; the buffer may be longer).
// /// - Inputs in host memory are read through `TensorBuffer::Lock()`. A constant
// ///   input is the memory of the model itself, without a copy: it may be
// ///   aligned to 16 bytes only, and several nodes that use the same constant
// ///   get the same address.
// ///
// /// Version 2 kernels run custom ops (`kTfLiteBuiltinCustom`) and composite ops
// /// (`kTfLiteBuiltinStablehloComposite`): a kernel also runs the composite
// /// nodes whose composite name is its `OpName()`. `Init()` then gets the
// /// attributes of the composite, a FlexBuffers map, as its init data; the
// /// inputs and outputs are those of the composite node; and the decomposition
// /// of the composite is not run: its subgraph is neither prepared nor given to
// /// an accelerator, unless something else in the model calls it.
// class CustomOpKernelV2 {
//  public:
//   virtual ~CustomOpKernelV2() = default;
// 
//   LiteRtCustomOpKernelV2& GetLiteRtCustomOpKernelV2() {
//     custom_op_kernel_.RunWithContext =
//         UsesSharedGpuCommands() ? RunWithContextHelper : nullptr;
//     return custom_op_kernel_;
//   }
// 
//   virtual const std::string& OpName() const = 0;
//   virtual int OpVersion() const { return 1; }
// 
//   /// @brief Whether `Run()` encodes its GPU work into the GPU objects that
//   /// LiteRT shares (see `SharedMetalComputeCommandEncoder()`), rather than
//   /// committing command buffers of its own.
//   ///
//   /// It is read once, on the registered object, when the kernel is added to
//   /// the options; the objects of `NewNodeInstance()` follow the registered
//   /// one. A kernel that returns true follows the rules of
//   /// `LiteRtCustomOpKernelV2::RunWithContext`.
//   virtual bool UsesSharedGpuCommands() const { return false; }
// 
//   /// @brief Creates the object that serves one node of the model.
//   ///
//   /// Called once per node, before `Init()`. The returned object only receives
//   /// the calls for that node; LiteRT owns it and deletes it after its
//   /// `Destroy()`. Returning `nullptr` (the default) lets this object serve the
//   /// node itself, which is what a kernel without per-node state wants.
//   virtual std::unique_ptr<CustomOpKernelV2> NewNodeInstance() {
//     return nullptr;
//   }
// 
//   /// @brief Initializes the kernel for a node.
//   /// @param env The environment of the compiled model. It stays valid until
//   /// `Destroy()` returns.
//   /// @param init_data The custom options of the node, or the attributes of
//   /// the composite for a composite node. They are only valid during the call.
//   virtual Expected<void> Init(Environment& env, const void* init_data,
//                               size_t init_data_size) = 0;
// 
//   virtual Expected<void> GetOutputLayouts(
//       const std::vector<Layout>& input_layouts,
//       std::vector<Layout>& output_layouts) = 0;
// 
//   /// @brief Tier 1 of the buffer negotiation: the tensor buffer types this
//   /// kernel reads and writes, in order of preference, for all its inputs and
//   /// outputs.
//   ///
//   /// When the first type is not host memory, LiteRT gives `Run()` buffers of a
//   /// type that both this kernel and the other users of each tensor support,
//   /// and converts from and to host memory where the neighbor runs on the CPU.
//   ///
//   /// A GPU accelerator converts a densely packed buffer from or to the layout
//   /// of its own tensors in every run. A kernel that can read and write that
//   /// layout lists its buffer type (e.g. `kMetalBufferFp16`) before the packed
//   /// type, without strides: where the accelerator agrees, `Run()` gets such a
//   /// buffer and nothing is converted; elsewhere it gets the packed one. The
//   /// kernel tells them apart with `TensorBuffer::BufferType()`.
//   virtual std::vector<TensorBufferType> SupportedBufferTypes() const {
//     return {TensorBufferType::kHostMemory};
//   }
// 
//   /// @brief Tier 2 of the buffer negotiation: the requirements of one input.
//   ///
//   /// Override it when the inputs differ, e.g. when weights are read from host
//   /// memory while activations stay on the GPU, or to set a size or strides.
//   /// The default uses `SupportedBufferTypes()` and the byte size of the
//   /// tensor. Whether the first type is host memory or not must not change over
//   /// the lifetime of the node.
//   virtual Expected<TensorBufferRequirements> GetInputBufferRequirements(
//       size_t input_index, const RankedTensorType& tensor_type) {
//     return DefaultBufferRequirements(tensor_type);
//   }
// 
//   /// @brief Like `GetInputBufferRequirements()`, for the outputs.
//   virtual Expected<TensorBufferRequirements> GetOutputBufferRequirements(
//       size_t output_index, const RankedTensorType& tensor_type) {
//     return DefaultBufferRequirements(tensor_type);
//   }
// 
//   /// @brief Runs the node. The buffer of an omitted optional tensor wraps a
//   /// null handle.
//   ///
//   /// A kernel that runs on a GPU should only enqueue its work on the command
//   /// queue of the environment and return without waiting for its completion:
//   /// LiteRT waits for the queue wherever the CPU reads the results.
//   virtual Expected<void> Run(const std::vector<TensorBuffer>& inputs,
//                              std::vector<TensorBuffer>& outputs) = 0;
// 
//   /// @brief Lets the kernel do the work that only depends on its constant
//   /// inputs, e.g. upload or wrap its weights, before the first `Run()`.
//   ///
//   /// Called whenever the node is prepared, after the buffer requirements were
//   /// negotiated: when the compiled model is created, and again when the node
//   /// is prepared anew, e.g. after a resize. It must be idempotent.
//   ///
//   /// @param constant_inputs One entry per input of the node: the buffer of a
//   /// constant input that the kernel reads as host memory (the memory of the
//   /// model, as in `Run()`), and a buffer that wraps a null handle for every
//   /// other input. The buffers are only valid during the call; the constant
//   /// memory stays valid and unchanged for the lifetime of the compiled model.
//   ///
//   /// A runtime that does not know this function never calls it: a kernel that
//   /// overrides it still does the same work in its first `Run()` then.
//   virtual Expected<void> PrepareConstants(
//       const std::vector<TensorBuffer>& constant_inputs) {
//     return {};
//   }
// 
//   virtual Expected<void> Destroy() { return {}; }
// 
//  protected:
//   CustomOpKernelV2() {
//     custom_op_kernel_.struct_size = sizeof(LiteRtCustomOpKernelV2);
//     custom_op_kernel_.Init = InitHelper;
//     custom_op_kernel_.GetOutputLayouts = GetOutputLayoutsHelper;
//     custom_op_kernel_.GetInputBufferRequirements =
//         GetInputBufferRequirementsHelper;
//     custom_op_kernel_.GetOutputBufferRequirements =
//         GetOutputBufferRequirementsHelper;
//     custom_op_kernel_.Run = RunHelper;
//     custom_op_kernel_.Destroy = DestroyHelper;
//     custom_op_kernel_.PrepareConstants = PrepareConstantsHelper;
//   }
// 
//   /// @brief The open `id<MTLComputeCommandEncoder>` that the GPU users of this
//   /// run encode into, for a kernel whose `UsesSharedGpuCommands()` is true.
//   ///
//   /// Only available inside `Run()`, on the thread that `Run()` was called on.
//   /// `Status::kErrorNotFound` means that this run shares no GPU commands
//   /// (another GPU backend, the feature is turned off, an older runtime): the
//   /// kernel then creates and commits its own command buffer.
//   ///
//   /// The kernel sets all the state its dispatches use and never ends the
//   /// encoder. The handle is borrowed. It is valid until the kernel calls
//   /// `SharedMetalCommandBuffer()`, locks a tensor buffer, or returns from
//   /// `Run()`; call this function again after the first two.
//   Expected<void*> SharedMetalComputeCommandEncoder() const {
//     return SharedGpuObject(kLiteRtCustomOpGpuObjectMetalComputeCommandEncoder);
//   }
// 
//   /// @brief The `id<MTLCommandBuffer>` that the GPU users of this run encode
//   /// into, for a kernel that needs encoders of its own.
//   ///
//   /// Like `SharedMetalComputeCommandEncoder()`. The kernel ends every encoder
//   /// it creates on the command buffer before it returns from `Run()`, also
//   /// when `Run()` fails. It never commits the command buffer or waits for it.
//   Expected<void*> SharedMetalCommandBuffer() const {
//     return SharedGpuObject(kLiteRtCustomOpGpuObjectMetalCommandBuffer);
//   }
// 
//  private:
//   friend class Options;
// 
//   Expected<TensorBufferRequirements> DefaultBufferRequirements(
//       const RankedTensorType& tensor_type) const {
//     const std::vector<TensorBufferType> buffer_types = SupportedBufferTypes();
//     size_t buffer_size = 0;
//     // The byte size of e.g. a string tensor is not known from its type.
//     if (auto bytes = tensor_type.Bytes()) {
//       buffer_size = *bytes;
//     } else {
//       internal::expected_detail::ClearLastError();
//     }
//     return TensorBufferRequirements::Create(
//         internal::MakeLiteRtConstSpan(buffer_types), buffer_size);
//   }
// 
//   static LiteRtStatus LogAndConvert(const Error& error) {
//     LITERT_LOG(LITERT_ERROR, "%s", error.Message().c_str());
//     return litert::ToLiteRtStatus(error.StatusCC());
//   }
// 
//   static LiteRtStatus InitHelper(void* user_data, LiteRtEnvironment env,
//                                  const void* init_data, size_t init_data_size,
//                                  void** instance_data) {
//     auto* registered = static_cast<CustomOpKernelV2*>(user_data);
//     std::unique_ptr<CustomOpKernelV2> node_instance =
//         registered->NewNodeInstance();
//     CustomOpKernelV2* self =
//         node_instance != nullptr ? node_instance.get() : registered;
//     if (registered->runtime_ != nullptr) {
//       self->env_.emplace(Environment::WrapCObject(
//           internal::EnvironmentHolder{registered->runtime_, env},
//           OwnHandle::kNo));
//     } else {
//       // Registered through the C API: the kernel runs in the builtin runtime.
//       self->env_.emplace(Environment::WrapCObject(env, OwnHandle::kNo));
//     }
//     if (auto status = self->Init(*self->env_, init_data, init_data_size);
//         !status) {
//       return LogAndConvert(status.Error());
//     }
//     if (node_instance != nullptr) {
//       node_instance->owned_by_runtime_ = true;
//       *instance_data = node_instance.release();
//     }
//     return kLiteRtStatusOk;
//   }
// 
//   static LiteRtStatus GetOutputLayoutsHelper(void* instance_data,
//                                              size_t num_inputs,
//                                              const LiteRtLayout* input_layouts,
//                                              size_t num_outputs,
//                                              LiteRtLayout* output_layouts) {
//     auto* self = static_cast<CustomOpKernelV2*>(instance_data);
// 
//     std::vector<Layout> input_layouts_vector;
//     input_layouts_vector.reserve(num_inputs);
//     for (size_t i = 0; i < num_inputs; ++i) {
//       input_layouts_vector.push_back(Layout(input_layouts[i]));
//     }
// 
//     std::vector<Layout> output_layouts_vector(num_outputs);
// 
//     if (auto status =
//             self->GetOutputLayouts(input_layouts_vector, output_layouts_vector);
//         !status) {
//       return LogAndConvert(status.Error());
//     }
//     if (output_layouts_vector.size() != num_outputs) {
//       LITERT_LOG(LITERT_ERROR,
//                  "GetOutputLayouts() must not change the number of outputs");
//       return kLiteRtStatusErrorInvalidArgument;
//     }
// 
//     for (size_t i = 0; i < num_outputs; ++i) {
//       output_layouts[i] = static_cast<LiteRtLayout>(output_layouts_vector[i]);
//     }
// 
//     return kLiteRtStatusOk;
//   }
// 
//   // Hands `requirements` over to the runtime, unless they ask for host memory,
//   // which is what leaving `*c_requirements` null means.
//   LiteRtStatus ExportBufferRequirements(
//       const Expected<TensorBufferRequirements>& requirements,
//       LiteRtTensorBufferRequirements* c_requirements) const {
//     if (!requirements) {
//       return LogAndConvert(requirements.Error());
//     }
//     auto buffer_types = requirements->SupportedTypes();
//     if (!buffer_types) {
//       return LogAndConvert(buffer_types.Error());
//     }
//     if (buffer_types->empty() ||
//         buffer_types->front() == TensorBufferType::kHostMemory) {
//       return kLiteRtStatusOk;
//     }
//     auto exported =
//         internal::tensor_buffer_detail::ToLiteRtTensorBufferRequirements(
//             env_->GetHolder(), *requirements);
//     if (!exported) {
//       return LogAndConvert(exported.Error());
//     }
//     *c_requirements = *exported;
//     return kLiteRtStatusOk;
//   }
// 
//   static LiteRtStatus GetInputBufferRequirementsHelper(
//       void* instance_data, size_t input_index,
//       const LiteRtRankedTensorType* tensor_type,
//       LiteRtTensorBufferRequirements* requirements) {
//     auto* self = static_cast<CustomOpKernelV2*>(instance_data);
//     return self->ExportBufferRequirements(
//         self->GetInputBufferRequirements(input_index,
//                                          RankedTensorType(*tensor_type)),
//         requirements);
//   }
// 
//   static LiteRtStatus GetOutputBufferRequirementsHelper(
//       void* instance_data, size_t output_index,
//       const LiteRtRankedTensorType* tensor_type,
//       LiteRtTensorBufferRequirements* requirements) {
//     auto* self = static_cast<CustomOpKernelV2*>(instance_data);
//     return self->ExportBufferRequirements(
//         self->GetOutputBufferRequirements(output_index,
//                                           RankedTensorType(*tensor_type)),
//         requirements);
//   }
// 
//   static LiteRtStatus RunHelper(void* instance_data, size_t num_inputs,
//                                 const LiteRtTensorBuffer* inputs,
//                                 size_t num_outputs,
//                                 LiteRtTensorBuffer* outputs) {
//     return RunWithContextHelper(instance_data, /*context=*/nullptr, num_inputs,
//                                 inputs, num_outputs, outputs);
//   }
// 
//   // The call of Run() that a thread is in: the kernel object and what LiteRT
//   // shares with it. The scopes of a thread form a stack, since Run() of a
//   // kernel may run a model that has kernels of its own.
//   struct RunScope {
//     const CustomOpKernelV2* kernel;
//     const LiteRtCustomOpRunContext* context;
//     RunScope* outer;
//   };
// 
//   // Not part of the value of a kernel: copies start with vectors of their own.
//   struct RunScratch {
//     RunScratch() = default;
//     RunScratch(const RunScratch&) {}
//     RunScratch& operator=(const RunScratch&) { return *this; }
// 
//     std::vector<TensorBuffer> inputs;
//     std::vector<TensorBuffer> outputs;
//     std::atomic_flag in_use = ATOMIC_FLAG_INIT;
//   };
// 
//   // Per thread rather than per object: the registered object of a kernel
//   // without NewNodeInstance() serves all the nodes of the op, which may run
//   // on several threads at once.
//   static RunScope*& CurrentRunScope() {
//     static thread_local RunScope* scope = nullptr;
//     return scope;
//   }
// 
//   Expected<void*> SharedGpuObject(LiteRtCustomOpGpuObject object) const {
//     const auto not_found = [] {
//       // Without a message: this is the regular answer of a run that shares
//       // nothing, and it must not cost an allocation.
//       return Unexpected(
//           Error::FromExistingMessage(Status::kErrorNotFound, std::string()));
//     };
//     const RunScope* scope = CurrentRunScope();
//     if (scope == nullptr || scope->kernel != this ||
//         scope->context == nullptr) {
//       return not_found();
//     }
//     const LiteRtCustomOpRunContext& context = *scope->context;
//     if (context.struct_size < offsetof(LiteRtCustomOpRunContext, GetGpuObject) +
//                                   sizeof(context.GetGpuObject) ||
//         context.GetGpuObject == nullptr) {
//       return not_found();
//     }
//     void* handle = nullptr;
//     const LiteRtStatus status =
//         context.GetGpuObject(context.runtime_data, object, &handle);
//     if (status == kLiteRtStatusErrorNotFound ||
//         (status == kLiteRtStatusOk && handle == nullptr)) {
//       return not_found();
//     }
//     if (status != kLiteRtStatusOk) {
//       return Unexpected(Error::FromExistingMessage(
//           status, "Failed to get the GPU object that LiteRT shares"));
//     }
//     return handle;
//   }
// 
//   static LiteRtStatus RunWithContextHelper(
//       void* instance_data, const LiteRtCustomOpRunContext* context,
//       size_t num_inputs, const LiteRtTensorBuffer* inputs, size_t num_outputs,
//       LiteRtTensorBuffer* outputs) {
//     auto* self = static_cast<CustomOpKernelV2*>(instance_data);
//     const internal::EnvironmentHolder env = self->env_->GetHolder();
// 
//     // The vectors of the object are reused from run to run, so that a run
//     // allocates nothing. A call that finds them in use (the object runs on
//     // another thread, or runs a model that has a node of the same object)
//     // uses vectors of its own.
//     std::vector<TensorBuffer> local_inputs;
//     std::vector<TensorBuffer> local_outputs;
//     const bool owns_scratch =
//         !self->scratch_.in_use.test_and_set(std::memory_order_acquire);
//     std::vector<TensorBuffer>& inputs_ =
//         owns_scratch ? self->scratch_.inputs : local_inputs;
//     std::vector<TensorBuffer>& outputs_ =
//         owns_scratch ? self->scratch_.outputs : local_outputs;
// 
//     inputs_.clear();
//     inputs_.reserve(num_inputs);
//     for (size_t i = 0; i < num_inputs; ++i) {
//       inputs_.push_back(
//           TensorBuffer::WrapCObject(env, inputs[i], OwnHandle::kNo));
//     }
// 
//     outputs_.clear();
//     outputs_.reserve(num_outputs);
//     for (size_t i = 0; i < num_outputs; ++i) {
//       outputs_.push_back(
//           TensorBuffer::WrapCObject(env, outputs[i], OwnHandle::kNo));
//     }
// 
//     RunScope*& current_scope = CurrentRunScope();
//     RunScope scope = {self, context, current_scope};
//     current_scope = &scope;
//     auto status = self->Run(inputs_, outputs_);
//     current_scope = scope.outer;
// 
//     // The borrowed handles are not kept beyond the call.
//     inputs_.clear();
//     outputs_.clear();
//     if (owns_scratch) {
//       self->scratch_.in_use.clear(std::memory_order_release);
//     }
// 
//     if (!status) {
//       return LogAndConvert(status.Error());
//     }
//     return kLiteRtStatusOk;
//   }
// 
//   static LiteRtStatus PrepareConstantsHelper(void* instance_data,
//                                              size_t num_inputs,
//                                              const LiteRtTensorBuffer* inputs) {
//     auto* self = static_cast<CustomOpKernelV2*>(instance_data);
//     const internal::EnvironmentHolder env = self->env_->GetHolder();
//     std::vector<TensorBuffer> constant_inputs;
//     constant_inputs.reserve(num_inputs);
//     for (size_t i = 0; i < num_inputs; ++i) {
//       constant_inputs.push_back(
//           TensorBuffer::WrapCObject(env, inputs[i], OwnHandle::kNo));
//     }
//     if (auto status = self->PrepareConstants(constant_inputs); !status) {
//       return LogAndConvert(status.Error());
//     }
//     return kLiteRtStatusOk;
//   }
// 
//   static LiteRtStatus DestroyHelper(void* instance_data) {
//     auto* self = static_cast<CustomOpKernelV2*>(instance_data);
//     LiteRtStatus result = kLiteRtStatusOk;
//     if (auto status = self->Destroy(); !status) {
//       result = LogAndConvert(status.Error());
//     }
//     if (self->owned_by_runtime_) {
//       delete self;
//     }
//     return result;
//   }
// 
//   LiteRtCustomOpKernelV2 custom_op_kernel_ = {};
//   // The runtime of the environment the kernel was registered for. Set by
//   // `Options` on the registered object.
//   internal::RuntimeProxy* runtime_ = nullptr;
//   // The environment of the node(s) this object serves.
//   std::optional<Environment> env_;
//   // Whether this object was returned by `NewNodeInstance()`.
//   bool owned_by_runtime_ = false;
//   // The vectors that Run() gets, kept to reuse their memory, and whether a
//   // call of Run() is using them.
//   RunScratch scratch_;
// };
// copybara:uncomment_end

}  // namespace litert

#endif  // ODML_LITERT_LITERT_CC_LITERT_CUSTOM_OP_KERNEL_H_
