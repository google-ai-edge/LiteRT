// Copyright 2024 Google LLC.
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

#ifndef ODML_LITERT_LITERT_C_LITERT_COMPILED_MODEL_H_
#define ODML_LITERT_LITERT_C_LITERT_COMPILED_MODEL_H_

#include <stddef.h>
#include <stdint.h>

#include "litert/c/internal/litert_scheduling_info.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_layout.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// The LiteRtCompiledModel is a higher level inference API. It is created by
// provided model with compilation options. Internally, it instantiates runtime
// and applies Delegates mapped to the compilation options.
// It also supports getting LiteRtTensorBufferRequirements to create
// input/output TensorBuffers, and it allows to invoke the model with the
// input/output TensorBuffers.
//
// Example user flow:
//
// 1. Create LiteRtCompiledModel
// 2. Query the model input/output LiteRtTensorBufferRequirements
// 3. Create input/output LiteRtTensorBuffer
// 4. Fill the input LiteRtTensorBuffer with input data
// 5. Invoke the model with the input/output LiteRtTensorBuffer
// 6. Evaluate the output LiteRtTensorBuffer

// Creates a LiteRtCompiledModel from a LiteRtModel object. Parameter
// `compilation_options` is optional and can be null, and is owned by the
// caller.  The model is loaded into memory and the caller takes ownership of
// the returned object.
//
// Thread safety:
// - GPU creation is serialized internally and is mutually exclusive with
//   concurrent CPU creation.
// - CPU creation may run concurrently, provided each call uses its own
//   `LiteRtModel` and `LiteRtOptions` (`LiteRtCreateCompiledModel` mutates
//   options in place during compilation).
// - Concurrent NPU creation is not verified; callers must serialize it.
//
// Caller owns the returned LiteRtCompiledModel. The owner is responsible for
// calling LiteRtDestroyCompiledModel() to release the object.
LiteRtStatus LiteRtCreateCompiledModel(LiteRtEnvironment environment,
                                       LiteRtModel model,
                                       LiteRtOptions compilation_options,
                                       LiteRtCompiledModel* compiled_model);

// Returns the buffer requirements for the given n-th input tensor. The returned
// LiteRtTensorBufferRequirements is used to create the input tensor
// buffer.
//
// Parameters:
// - compiled_model: the target `LiteRtCompiledModel` object.
// - signature_index: the index of the signature in `LiteRtModel`.
// - input_index: the index of the input tensor in the signature (subgraph).
// - buffer_requirements: the returned `LiteRtTensorBufferRequirements`.
//
// Note: The returned LiteRtTensorBufferRequirements is still owned by the
// LiteRtCompiledModel and is only valid during the LiteRtCompileModel's
// lifetime.
LiteRtStatus LiteRtGetCompiledModelInputBufferRequirements(
    LiteRtCompiledModel compiled_model, LiteRtParamIndex signature_index,
    LiteRtParamIndex input_index,
    LiteRtTensorBufferRequirements* buffer_requirements);

// Returns the buffer requirements for the given n-th output tensor. The
// returned LiteRtTensorBufferRequirements is used to create the output tensor
// buffer.
//
// Parameters:
// - compiled_model: the target `LiteRtCompiledModel` object.
// - signature_index: the index of the signature in `LiteRtModel`.
// - input_index: the index of the input tensor in the signature (subgraph).
// - buffer_requirements: the returned `LiteRtTensorBufferRequirements`.
//
// Note: The returned LiteRtTensorBufferRequirements is still owned by the
// LiteRtCompiledModel and is only valid during the LiteRtCompileModel's
// lifetime.
LiteRtStatus LiteRtGetCompiledModelOutputBufferRequirements(
    LiteRtCompiledModel compiled_model, LiteRtParamIndex signature_index,
    LiteRtParamIndex output_index,
    LiteRtTensorBufferRequirements* buffer_requirements);

// Returns the tensor layout for the given input tensor. This reflects the most
// recent shape requested via LiteRtCompiledModelResizeInputTensor or automatic
// resizing during execution.
//
// Parameters:
// - compiled_model: the target `LiteRtCompiledModel` object.
// - signature_index: the index of the signature in `LiteRtModel`.
// - input_index: the index of the input tensor in the signature (subgraph).
// - layout: user provided storage to receive the `LiteRtLayout`.
LiteRtStatus LiteRtGetCompiledModelInputTensorLayout(
    LiteRtCompiledModel compiled_model, LiteRtParamIndex signature_index,
    LiteRtParamIndex input_index, LiteRtLayout* layout);

// Returns the tensor layouts for all output tensors.
//
// Parameters:
// - compiled_model: the target `LiteRtCompiledModel` object.
// - signature_index: the index of the signature in `LiteRtModel`.
// - num_layouts: the number of output tensor layouts.
// - layouts: user allocated memory to store `LiteRtLayout` for tensor outputs.
// - update_allocation: whether to update the tensor allocation. Set to true
//   for dynamic models after resize input tensors.
//
// Note: This function usually should be called after resizing input tensors
// to get the new output tensor layouts. User should be responsible for
// allocation and deallocating of the layouts memory.
LiteRtStatus LiteRtGetCompiledModelOutputTensorLayouts(
    LiteRtCompiledModel compiled_model, LiteRtParamIndex signature_index,
    size_t num_layouts, LiteRtLayout* layouts, bool update_allocation);

// Returns the associated environment of the given compiled model.
LiteRtStatus LiteRtGetCompiledModelEnvironment(
    LiteRtCompiledModel compiled_model, LiteRtEnvironment* environment);

// Returns the serialized size of the source model in bytes (including external
// weights), captured at init for calls where LiteRtModel may be gone (e.g.
// inference). Internal API; not in LiteRtRuntimeCApiStruct.
LiteRtStatus LiteRtGetCompiledModelSize(LiteRtCompiledModelConst compiled_model,
                                        uint64_t* model_size_bytes);

// Runs the model of the given signature synchronously, with the provided
// input/output LiteRtTensorBuffer.
//
// Parameters:
// - compiled_model: the target `LiteRtCompiledModel` object.
// - signature_index: the index of the signature in `LiteRtModel`.
// - num_input_buffers: the number of input `LiteRtTensorBuffer`.
// - input_buffers: the array of input `LiteRtTensorBuffer`.
// - num_output_buffers: the number of output `LiteRtTensorBuffer`.
// - output_buffers: the array of output LiteRtTensorBuffer.
LiteRtStatus LiteRtRunCompiledModel(LiteRtCompiledModel compiled_model,
                                    LiteRtParamIndex signature_index,
                                    size_t num_input_buffers,
                                    LiteRtTensorBuffer* input_buffers,
                                    size_t num_output_buffers,
                                    LiteRtTensorBuffer* output_buffers);

// Runs the model of the given signature synchronously, with the provided
// input/output LiteRtTensorBuffer, and applies the provided runtime `options`
// for this invocation.
//
// `options` is optional; when nullptr, the model is run with the compiled
// options only.
LiteRtStatus LiteRtRunCompiledModelWithOptions(
    LiteRtCompiledModel compiled_model, LiteRtParamIndex signature_index,
    size_t num_input_buffers, LiteRtTensorBuffer* input_buffers,
    size_t num_output_buffers, LiteRtTensorBuffer* output_buffers,
    LiteRtOptions options);

// Runs the model of the given signature asynchronously, if possible, with the
// provided input/output LiteRtTensorBuffers. If asynchronous execution is
// possible, then the function sets parameter `async` to true; if asynchronous
// execution is not possible, then the function runs the model synchronously and
// sets parameter `async` to false. Note that:
//
// - Asynchronous execution is possible only in certain cases, based on the ops
//   included in the model, the selected HW accelerator(s), and the capability
//   of the user device hardware.
//
// - If asynchronous execution is indeed possible, it may be that only some
//   parts of the model are run asynchronously (e.g., ops mapped to the GPU)
//   while other parts of the model are still run synchronously with the
//   invocation of this call (e.g., ops mapped to the CPU).
//
// - In case of asynchronous execution some or all of the output tensor buffers
//   will have a synchronization event attached to them and the caller is
//   responsible for passing such events to a downstream processing step.
//
// Parameters:
// - async: optional boolean to let the caller know if the model is being run
//   asynchronously.
LiteRtStatus LiteRtRunCompiledModelAsync(
    LiteRtCompiledModel compiled_model, LiteRtParamIndex signature_index,
    size_t num_input_buffers, LiteRtTensorBuffer* input_buffers,
    size_t num_output_buffers, LiteRtTensorBuffer* output_buffers, bool* async);

// Runs the model of the given signature asynchronously, if possible, with the
// provided input/output LiteRtTensorBuffers, and applies the provided runtime
// `options` for this invocation.
//
// `options` is optional; when nullptr, the model is run with the compiled
// options only.
LiteRtStatus LiteRtRunCompiledModelAsyncWithOptions(
    LiteRtCompiledModel compiled_model, LiteRtParamIndex signature_index,
    size_t num_input_buffers, LiteRtTensorBuffer* input_buffers,
    size_t num_output_buffers, LiteRtTensorBuffer* output_buffers, bool* async,
    LiteRtOptions options);

// Sets default scheduling information for all future requests on this compiled
// model.
//
// This is the "set once per model" scenario. If `scheduling_info` is null, the
// compiled model resets to default scheduling behavior.
LiteRtStatus LiteRtCompiledModelSetSchedulingInfo(
    LiteRtCompiledModel compiled_model,
    const LiteRtSchedulingInfo* scheduling_info);

// Runs the model for a given signature synchronously with per-request
// scheduling info. This is the "set once per request" scenario.
//
// If `scheduling_info` is null, the compiled model's default scheduling info
// (set via `LiteRtCompiledModelSetSchedulingInfo`) will be used.
LiteRtStatus LiteRtRunCompiledModelWithSchedulingInfo(
    LiteRtCompiledModel compiled_model, LiteRtParamIndex signature_index,
    size_t num_input_buffers, LiteRtTensorBuffer* input_buffers,
    size_t num_output_buffers, LiteRtTensorBuffer* output_buffers,
    const LiteRtSchedulingInfo* scheduling_info);

// Runs the model for a given signature asynchronously, if possible, with
// per-request scheduling info. This is the "set once per request" scenario.
//
// If `scheduling_info` is null, the compiled model's default scheduling info
// (set via `LiteRtCompiledModelSetSchedulingInfo`) will be used.
LiteRtStatus LiteRtRunCompiledModelAsyncWithSchedulingInfo(
    LiteRtCompiledModel compiled_model, LiteRtParamIndex signature_index,
    size_t num_input_buffers, LiteRtTensorBuffer* input_buffers,
    size_t num_output_buffers, LiteRtTensorBuffer* output_buffers, bool* async,
    const LiteRtSchedulingInfo* scheduling_info);

// Returns the duration of the last native inference in nanoseconds.
// If no inference has been executed yet, or if the last inference failed,
// *duration_nanoseconds will be set to -1.
//
// Note: When running asynchronously (`async == true`), output buffer
// synchronization is bypassed, so the recorded duration reflects the host
// dispatch latency rather than the full accelerator completion time.
//
// Parameters:
// - compiled_model: the target `LiteRtCompiledModel` object.
// - duration_nanoseconds: pointer to int64_t to receive the duration in ns.
LiteRtStatus LiteRtGetCompiledModelLastInferenceDuration(
    LiteRtCompiledModelConst compiled_model, int64_t* duration_nanoseconds);

// Sets a callback function that will be called periodically during model
// execution to check if the execution should be cancelled.
//
// Parameters:
// - compiled_model: the target `LiteRtCompiledModel` object.
// - data: user-provided data that will be passed to the callback function.
// - check_cancelled_func: callback function that returns true if execution
//   should be cancelled, false otherwise.
//
// Note: Either use this callback-based mechanism or the non callback version
// with LiteRtEnableCompiledModelCancellation/LiteRtCancelCompiledModel, but not
// both.
LiteRtStatus LiteRtSetCompiledModelCancellationFunction(
    LiteRtCompiledModel compiled_model, void* data,
    bool (*check_cancelled_func)(void*));

// Destroy an owned LiteRtCompiledModel object.
void LiteRtDestroyCompiledModel(LiteRtCompiledModel compiled_model);

// Start collection of HW-specific metrics at a specific level of detail (>= 0).
LiteRtStatus LiteRtCompiledModelStartMetricsCollection(
    LiteRtCompiledModel compiled_model, int detail_level);

// Stop collection of HW-specific metrics and report the collected metrics.
LiteRtStatus LiteRtCompiledModelStopMetricsCollection(
    LiteRtCompiledModel compiled_model, LiteRtMetrics metrics);

// Returns true if the model is fully accelerated for all the selected HW
// accelerator(s). For example, if both GPU and NPU are selected and the model
// is only delegated to GPU, this method will still return true.
LiteRtStatus LiteRtCompiledModelIsFullyAccelerated(
    LiteRtCompiledModel compiled_model, bool* fully_accelerated);

// Returns true if the model is fully accelerated on non-CPU accelerators
// (e.g. 100% delegated on GPU or NPU with zero CPU execution).
LiteRtStatus LiteRtCompiledModelIsNonCpuFullyAccelerated(
    LiteRtCompiledModel compiled_model, bool* non_cpu_fully_accelerated);

// Returns an opaque handle to delegation metrics (total node count and
// per-accelerator delegated node counts and partition counts) for the compiled
// model.
//
// Note: CompiledModel owns the returned delegation_metrics handle, any
// accelerator metrics handles obtained from it, and their accelerator name
// strings. They are only valid during the compiled_model's lifetime.
LiteRtStatus LiteRtCompiledModelGetDelegationMetrics(
    LiteRtCompiledModelConst compiled_model,
    LiteRtDelegationMetricsConst* delegation_metrics);

// Returns the total number of operations in the graph across active subgraphs
// before delegation.
LiteRtStatus LiteRtGetDelegationMetricsTotalNodeCount(
    LiteRtDelegationMetricsConst metrics, int* total_node_count);

// Returns the number of per-accelerator delegation metrics entries.
LiteRtStatus LiteRtGetNumDelegationMetricsAccelerators(
    LiteRtDelegationMetricsConst metrics, LiteRtParamIndex* num_accelerators);

// Returns the per-accelerator delegation metrics handle at the given index.
LiteRtStatus LiteRtGetDelegationMetricsAccelerator(
    LiteRtDelegationMetricsConst metrics, LiteRtParamIndex index,
    LiteRtAcceleratorDelegationMetricsConst* accelerator_metrics);

// Returns the name of the registered hardware accelerator (e.g.
// "NpuAccelerator", "LiteRT GPU", "CpuAccelerator").
LiteRtStatus LiteRtGetAcceleratorDelegationMetricsName(
    LiteRtAcceleratorDelegationMetricsConst metrics, const char** name);

// Returns the bitfield of hardware accelerator types supported by this
// accelerator.
LiteRtStatus LiteRtGetAcceleratorDelegationMetricsHardwareType(
    LiteRtAcceleratorDelegationMetricsConst metrics,
    LiteRtHwAcceleratorSet* hardware_type);

// Returns the number of original model operations absorbed/delegated to this
// accelerator.
LiteRtStatus LiteRtGetAcceleratorDelegationMetricsDelegatedNodeCount(
    LiteRtAcceleratorDelegationMetricsConst metrics, int* delegated_node_count);

// Returns the number of contiguous delegated subgraphs (delegate kernel nodes
// in the execution plan) created for this accelerator. Multiple original model
// operations may be fused into a single partition.
LiteRtStatus LiteRtGetAcceleratorDelegationMetricsPartitionCount(
    LiteRtAcceleratorDelegationMetricsConst metrics, int* partition_count);

// Gets the profiler for the model. CompiledModel owns the profiler.
LiteRtStatus LiteRtCompiledModelGetProfiler(LiteRtCompiledModel compiled_model,
                                            LiteRtProfiler* profiler);

// Resizes the specified input tensor to support dynamic shapes.
//
// This function allows resizing input tensors at runtime, similar to TFLite's
// ResizeInputTensorStrict API. After calling this function, the compiled model
// will reallocate internal buffers as needed to accommodate the new tensor
// shape.
//
// Parameters:
// - compiled_model: the target `LiteRtCompiledModel` object.
// - signature_index: the index of the signature in `LiteRtModel`.
// - input_index: the index of the input tensor in the signature (subgraph).
// - dims: A span containing the new dimensions for the input tensor.
//
// Note: After resizing, the previously obtained buffer requirements may be
// invalidated. Callers should re-query buffer requirements if needed. After
// resizing, LiteRtGetCompiledModelAllOutputTensorLayouts can be used to get
// the new output tensor layouts.
//
// Returns:
// - kLiteRtStatusOk: Success.
// - kLiteRtStatusErrorInvalidArgument: Invalid parameters.
// - kLiteRtStatusErrorRuntimeFailure: Failed to resize tensor.
// - kLiteRtStatusErrorUnimplemented: Dynamic shape is not supported for the
//   given model or delegate.
LiteRtStatus LiteRtCompiledModelResizeInputTensor(
    LiteRtCompiledModel compiled_model, LiteRtParamIndex signature_index,
    LiteRtParamIndex input_index, const int* dims, size_t dims_size);

// Resizes the specified input tensor without requiring dynamic dimensions in
// the tensor signature. This mirrors TFLite's non-strict resize API and should
// be paired with LiteRtGetCompiledModelOutputTensorLayouts(...,
// /*update_allocation=*/true) to propagate shape changes to outputs.
//
// Parameters are identical to LiteRtCompiledModelResizeInputTensor.
LiteRtStatus LiteRtCompiledModelResizeInputTensorNonStrict(
    LiteRtCompiledModel compiled_model, LiteRtParamIndex signature_index,
    LiteRtParamIndex input_index, const int* dims, size_t dims_size);

// Sets a dispatch annotation on the compiled model. These annotations will be
// propagated to dispatch graphs when they are created during model execution.
// The annotations provide runtime hints and metadata that can be used by
// hardware accelerators for optimization.
//
// Parameters:
// - compiled_model: the target `LiteRtCompiledModel` object.
// - signature_index: the index of the signature (zero-based).
// - key: the annotation key (must not be null).
// - value: the annotation value (must not be null).
//
// Example annotations:
// - "priority": "high|medium|low" - execution priority hints
// - "memory_type": "shared|dedicated" - memory allocation preferences
// - "accelerator": "npu|gpu|dsp" - preferred hardware accelerator
// - "precision": "fp32|fp16|int8" - computation precision requirements
LiteRtStatus LiteRtCompiledModelSetDispatchAnnotation(
    LiteRtCompiledModel compiled_model, LiteRtParamIndex signature_index,
    const char* key, const char* value);

// Gets a dispatch annotation from the compiled model.
//
// Parameters:
// - compiled_model: the target `LiteRtCompiledModel` object.
// - signature_index: the index of the signature (zero-based).
// - key: the annotation key to look up (must not be null).
// - value: pointer to store the annotation value (will be set to null if key
//   not found).
//
// Returns:
// - kLiteRtStatusOk if successful (even if key not found).
// - kLiteRtStatusErrorInvalidArgument if inputs are invalid.
//
// Note: The returned value pointer is owned by the compiled model and should
// not be freed or outlive the compiled model.
LiteRtStatus LiteRtCompiledModelGetDispatchAnnotation(
    LiteRtCompiledModel compiled_model, LiteRtParamIndex signature_index,
    const char* key, const char** value);

// Removes a dispatch annotation from the compiled model.
//
// Parameters:
// - compiled_model: the target `LiteRtCompiledModel` object.
// - key: the annotation key to remove (must not be null).
//
// Returns:
// - kLiteRtStatusOk if successful (even if key not found).
// - kLiteRtStatusErrorInvalidArgument if inputs are invalid.
LiteRtStatus LiteRtCompiledModelRemoveDispatchAnnotation(
    LiteRtCompiledModel compiled_model, LiteRtParamIndex signature_index,
    const char* key);

// Registers a tensor buffer with the NPU (Dispatch API) of the compiled model
// right away, so that runs reuse the registration whichever tensors the buffer
// is bound to. Registrations are counted. Other accelerators ignore them, and
// a buffer that the NPU fails to register is registered when it is bound
// instead. Thread safety: this function must not be called concurrently with
// other functions on the same `compiled_model` (such as
// `LiteRtRunCompiledModel` or `LiteRtRunCompiledModelAsync`).
//
// Parameters:
// - compiled_model: the target `LiteRtCompiledModel` object.
// - tensor_buffer: the tensor buffer to register.
//
// Returns:
// - kLiteRtStatusOk if successful.
// - kLiteRtStatusErrorInvalidArgument if inputs are invalid.
LiteRtStatus LiteRtCompiledModelRegisterTensorBuffer(
    LiteRtCompiledModel compiled_model, LiteRtTensorBuffer tensor_buffer);

// Releases a registration made by LiteRtCompiledModelRegisterTensorBuffer().
// Once the buffer has been unregistered as many times as it was registered, it
// is unregistered from the NPU right away, or once it is no longer bound to an
// I/O tensor (from the latest run, until a subsequent run binds a different
// buffer to that tensor) nor in use by an in-flight asynchronous run started
// by `LiteRtRunCompiledModelAsync()`. Thread safety: this function must not be
// called concurrently with other functions on the same `compiled_model` (such
// as `LiteRtRunCompiledModel` or `LiteRtRunCompiledModelAsync`).
//
// Parameters:
// - compiled_model: the target `LiteRtCompiledModel` object.
// - tensor_buffer: the tensor buffer to unregister.
//
// Returns:
// - kLiteRtStatusOk if successful (even if the buffer is not registered).
// - kLiteRtStatusErrorInvalidArgument if inputs are invalid.
LiteRtStatus LiteRtCompiledModelUnregisterTensorBuffer(
    LiteRtCompiledModel compiled_model, LiteRtTensorBuffer tensor_buffer);

// Error reporter APIs

// Reports an error to the compiled model's error reporter.
// Note: This function accepts printf-style format strings.
LiteRtStatus LiteRtCompiledModelReportError(LiteRtCompiledModel compiled_model,
                                            const char* format, ...);

// Clears all errors (only available with buffer error reporter mode).
LiteRtStatus LiteRtCompiledModelClearErrors(LiteRtCompiledModel compiled_model);

// Gets all error messages as a single string (only available with buffer error
// reporter mode). The caller is responsible for freeing the returned
// `error_messages` buffer using `free`.
LiteRtStatus LiteRtCompiledModelGetErrorMessages(
    LiteRtCompiledModel compiled_model, char** error_messages);
#ifdef __cplusplus
}
#endif  // __cplusplus

#endif  // ODML_LITERT_LITERT_C_LITERT_COMPILED_MODEL_H_
