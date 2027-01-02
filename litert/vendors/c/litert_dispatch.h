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

#ifndef ODML_LITERT_LITERT_VENDORS_C_LITERT_DISPATCH_H_
#define ODML_LITERT_LITERT_VENDORS_C_LITERT_DISPATCH_H_

#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>

#include "litert/c/internal/litert_abi_header.h"
#include "litert/c/internal/litert_scheduling_info.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_metrics.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_profiler_types.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// /////////////////////////////////////////////////////////////////////////////
// Basic Execution API
// /////////////////////////////////////////////////////////////////////////////

LITERT_DEFINE_HANDLE(LiteRtDispatchDeviceContext);
LITERT_DEFINE_HANDLE(LiteRtDispatchInvocationContext);
LITERT_DEFINE_HANDLE(LiteRtDispatchMetrics);

typedef struct LiteRtRuntimeContext LiteRtRuntimeContext;

typedef uint64_t LiteRtTensorBufferHandle;

typedef enum LiteRtDispatchCapabilities {
  kLiteRtDispatchCapabilitiesNone = 0,
  kLiteRtDispatchCapabilitiesBasic = 1,  // The vendor supports the Basic API
  kLiteRtDispatchCapabilitiesAsync = 2,  // The vendor supports the Async API
  kLiteRtDispatchCapabilitiesGraph = 4,  // The vendor supports the Graph API
#if defined(LITERT_ENABLE_FABRIC_INTEGRATION)
  // The vendor supports binding buffers to internal graph edges by edge_id.
  kLiteRtDispatchCapabilitiesEdgeBufferBinding = 8,
  // The vendor supports querying and attaching scratchpad buffers.
  kLiteRtDispatchCapabilitiesScratchpad = 16,
#endif  // defined(LITERT_ENABLE_FABRIC_INTEGRATION)
  // The vendor supports multiple in-flight async invocations simultaneously.
  // If not set, the runtime falls back to sequential async execution (waiting
  // for any previous async invocation's output events to complete before
  // preparing and scheduling the next invocation).
  kLiteRtDispatchCapabilitiesMultiInflightAsync = 32,
} LiteRtDispatchCapabilities;

// Types of executable that can run on the HW accelerators.
typedef enum LiteRtDispatchExecutableType {
  kLiteRtDispatchExecutableTypeUnknown = 0,
  kLiteRtDispatchExecutableTypeDspLibrary = 1,  // DSP library
  kLiteRtDispatchExecutableTypeMlModel = 2,     // Vendor-specific ML model
  kLiteRtDispatchExecutableTypeJitHandle = 3,   // JIT execution graph
  kLiteRtDispatchExecutableTypeTfliteModel = 4,  // TFLite model
} LiteRtDispatchExecutableType;

/// @note This concrete type is part of the public API and is ABI stable.
///
/// The layout is frozen: do not add, remove, reorder or resize fields. The
/// struct has no size or version field, so a Dispatch library built against a
/// larger definition cannot tell how many bytes an older runtime passed, and
/// reading or copying the extra bytes is out of bounds. Pass new information
/// through a separate struct that starts with LiteRtAbiHeader instead.
typedef struct LiteRtMemBuffer {
  int fd;  // File descriptor for an mmapped buffer, -1 if unused.
  const void* base_addr;  // Base address of the buffer.
  size_t offset;          // Offset of the buffer from the base address.
  size_t size;            // Buffer size.
  // Offset of base_addr in fd. Use alloc_base_file_offset + offset for the
  // absolute fd offset when fd-backed loading is used.
  size_t alloc_base_file_offset;
} LiteRtMemBuffer;

// ABI compatibility check for LiteRtMemBuffer.
//
// Note: Please get review from the LiteRT ABI compatibility team when you make
// changes to this struct.
#if defined(__cplusplus) && defined(__SIZEOF_POINTER__) && \
    __SIZEOF_POINTER__ == 8
static_assert(sizeof(LiteRtMemBuffer) == 40, "LiteRtMemBuffer size mismatch");
static_assert(offsetof(LiteRtMemBuffer, fd) == 0,
              "LiteRtMemBuffer fd offset mismatch");
static_assert(offsetof(LiteRtMemBuffer, base_addr) == 8,
              "LiteRtMemBuffer base_addr offset mismatch");
static_assert(offsetof(LiteRtMemBuffer, offset) == 16,
              "LiteRtMemBuffer offset offset mismatch");
static_assert(offsetof(LiteRtMemBuffer, size) == 24,
              "LiteRtMemBuffer size offset mismatch");
static_assert(offsetof(LiteRtMemBuffer, alloc_base_file_offset) == 32,
              "LiteRtMemBuffer alloc_base_file_offset offset mismatch");
#endif  // __cplusplus

/// Describes the file that backs a model, for Dispatch libraries that read or
/// map the model file themselves. See
/// `LiteRtDispatchDeviceContextSetModelFile()`.
///
/// The caller sets `abi_header.struct_size` to its own
/// `sizeof(LiteRtDispatchModelFile)`, `abi_header.major_version` to 1 and
/// `abi_header.minor_version` to 0. New fields are only appended. A reader
/// must check `LITERT_ABI_HAS_MEMBER(model_file, 1, field)` before it reads a
/// field, and must not copy more than `abi_header.struct_size` bytes.
///
/// @note This concrete type is part of the public API and is ABI stable.
typedef struct LiteRtDispatchModelFile {
  LiteRtAbiHeader abi_header;
  // Windows: the OS file HANDLE of the model file, NULL if there is none.
  // Other platforms: NULL; the file descriptor is in `LiteRtMemBuffer::fd`.
  //
  // A C runtime file descriptor is only valid in the modules that share the C
  // runtime that issued it, so on Windows it cannot be passed to a Dispatch
  // library; the HANDLE can.
  //
  // Owned by the caller and only valid during the call that receives this
  // struct. A Dispatch library that keeps using the file must reopen or
  // duplicate the handle before it returns, and must never close it.
  void* os_file_handle;
  // Offset in the file of the first byte of the model buffer, i.e. of
  // `LiteRtMemBuffer::base_addr` for the buffers passed with this device
  // context.
  uint64_t file_offset;
  // Size in bytes of the model buffer in the file, 0 if unknown.
  uint64_t size;
} LiteRtDispatchModelFile;

// ABI compatibility check for LiteRtDispatchModelFile.
//
// Note: Please get review from the LiteRT ABI compatibility team when you make
// changes to this struct.
#if defined(__cplusplus) && defined(__SIZEOF_POINTER__) && \
    __SIZEOF_POINTER__ == 8
static_assert(sizeof(LiteRtDispatchModelFile) == 32,
              "LiteRtDispatchModelFile size mismatch");
static_assert(offsetof(LiteRtDispatchModelFile, abi_header) == 0,
              "LiteRtDispatchModelFile abi_header must be at offset 0");
static_assert(offsetof(LiteRtDispatchModelFile, os_file_handle) == 8,
              "LiteRtDispatchModelFile os_file_handle offset mismatch");
static_assert(offsetof(LiteRtDispatchModelFile, file_offset) == 16,
              "LiteRtDispatchModelFile file_offset offset mismatch");
static_assert(offsetof(LiteRtDispatchModelFile, size) == 24,
              "LiteRtDispatchModelFile size offset mismatch");
#endif  // __cplusplus

// Initialize the Dispatch API runtime.
//
// This function should be called before calling any other Dispatch API
// functions.
LITERT_CAPI_EXPORT LiteRtStatus
LiteRtDispatchInitialize(const LiteRtRuntimeContext* runtime_context,
                         LiteRtEnvironment environment, LiteRtOptions options);

// Return the version of the Dispatch API runtime.
LITERT_CAPI_EXPORT LiteRtStatus
LiteRtDispatchGetApiVersion(LiteRtApiVersion* api_version);

// Return the vendor id of the Dispatch API runtime.
//
// This function returns a pointer to a statically allocated string that is the
// ID of vendor providing the Dispatch API runtime.
LITERT_CAPI_EXPORT LiteRtStatus
LiteRtDispatchGetVendorId(const char** vendor_id);

// Return the build ID of the Dispatch API runtime.
//
// This function returns a pointer to a statically allocated string that is the
// ID of the Dispatch API runtime build.
LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchGetBuildId(const char** build_id);

// Return the capabilities supported by the Dispatch API runtime as a set of the
// values specified in LiteRtDispatchCapabilities.
LITERT_CAPI_EXPORT LiteRtStatus
LiteRtDispatchGetCapabilities(int* capabilities);

// Create a `LiteRtDispatchDeviceContext` object.
//
// The returned object is used to talk with the underlying HW. The caller owns
// the memory associated with the context and should call
// LiteRtDispatchDeviceContextDestroy() to release it. Return NULL in case of
// error.
LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchDeviceContextCreate(
    const LiteRtRuntimeContext* runtime_context, LiteRtOptions options,
    LiteRtDispatchDeviceContext* device_context);

// Release a `LiteRtDispatchDeviceContext` object.
//
// The given context should be release only after releasing all associated
// objects.
LITERT_CAPI_EXPORT LiteRtStatus
LiteRtDispatchDeviceContextDestroy(LiteRtDispatchDeviceContext device_context);

// Informs the Dispatch API runtime that only the given functions (see
// `function_name` in `LiteRtDispatchInvocationContextCreate()`) will be used
// with `device_context`, e.g. because only a subset of the model signatures is
// selected. It must be called before any invocation context is created on
// `device_context`. This is only a hint: runtimes may use it to avoid loading
// the other functions of an executable that holds several functions, and must
// still accept invocation contexts for other functions. Runtimes that don't
// implement it ignore the call.
LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchDeviceContextSetExpectedFunctions(
    LiteRtDispatchDeviceContext device_context,
    const char* const* function_names, int num_function_names);

// Tells the Dispatch API runtime which file backs the model whose executables
// will be used with `device_context`, so that it can read or map the file
// itself. It must be called before any invocation context is created on
// `device_context`. `model_file` and the handle it holds are only valid during
// the call. Runtimes that don't implement it ignore the call, and the function
// then returns `kLiteRtStatusOk`.
LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchDeviceContextSetModelFile(
    LiteRtDispatchDeviceContext device_context,
    const LiteRtDispatchModelFile* model_file);

// Tells the Dispatch API runtime how the memory holding the model whose
// executables will be used with `device_context` was allocated, so vendor
// runtimes know whether resident bytecode pages may be discarded after use
// (e.g. with `madvise(MADV_DONTNEED)`). It must be called before any invocation
// context is created on `device_context`. Vendors must only discard bytecode
// pages when `allocation_type` is `kLiteRtModelAllocationTypeFileBackedMmap`;
// for any other value (or when this function is never called, e.g. by older
// runtimes) pages must not be discarded. Runtimes that don't implement it
// ignore the call, and the function then returns `kLiteRtStatusOk`.
LITERT_CAPI_EXPORT LiteRtStatus
LiteRtDispatchDeviceContextSetModelAllocationType(
    LiteRtDispatchDeviceContext device_context,
    LiteRtModelAllocationType allocation_type);

// Given a tensor type for an invocation context input, obtain the attributes
// the HW requires for the associated tensor buffer. The returned
// `tensor_buffer_requirements` object is owned by the caller.
LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchGetInputRequirements(
    LiteRtDispatchInvocationContext invocation_context, int input_index,
    const LiteRtRankedTensorType* tensor_type,
    LiteRtTensorBufferRequirements* tensor_buffer_requirements);

// Given a tensor type for an invocation context output, obtain the attributes
// the HW requires for the associated tensor buffer. The returned
// `tensor_buffer_requirements` object is owned by the caller.
LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchGetOutputRequirements(
    LiteRtDispatchInvocationContext invocation_context, int output_index,
    const LiteRtRankedTensorType* tensor_type,
    LiteRtTensorBufferRequirements* tensor_buffer_requirements);

// Registers a buffer with the given device context.
// Note: The memory backing the buffer should be valid until
// `LiteRtDispatchUnregisterTensorBuffer` is called.
LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchRegisterTensorBuffer(
    LiteRtDispatchDeviceContext device_context,
    LiteRtTensorBuffer tensor_buffer,
    LiteRtTensorBufferHandle* tensor_buffer_handle);

// Unregisters the registered buffer associated with the given
// `LiteRtTensorBufferHandle`.
// Note: The registered `LiteRtTensorBufferHandle` is supposed to be
// unregistered with this function before the associated `ThrContext` is deleted
// by calling `LiteRtDispatchDeviceContextDestroy`.
LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchUnregisterTensorBuffer(
    LiteRtDispatchDeviceContext device_context,
    LiteRtTensorBufferHandle tensor_buffer_handle);

// Create an invocation context to run a given function from a given
// executable. Parameter `function_name` is required if the provided executable
// includes multiple functions.
LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchInvocationContextCreate(
    const LiteRtRuntimeContext* runtime_context,
    LiteRtDispatchDeviceContext device_context,
    LiteRtDispatchExecutableType exec_type,
    const LiteRtMemBuffer* exec_bytecode_buffer, const char* function_name,
    int num_inputs, int num_outputs,
    LiteRtDispatchInvocationContext* invocation_context);

LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchInvocationContextDestroy(
    LiteRtDispatchInvocationContext invocation_context);

// Provides per-invocation options to the runtime associated with a
// `LiteRtDispatchInvocationContext`.
//
// `options` is optional and may be null. The dispatch runtime may ignore some
// or all options, or return an error if it cannot apply them for the next
// invocation. If the loaded dispatch runtime does not implement this hook,
// LiteRT returns `kLiteRtStatusErrorUnsupported`.
LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchInvocationContextSetOptions(
    LiteRtDispatchInvocationContext invocation_context, LiteRtOptions options);

// Sets scheduling information for subsequent invocations of the given
// invocation context.
//
// If `scheduling_info` is null, the implementation should clear any previously
// applied override and reset to the backend's default scheduling behavior.
// If the backend (for example, an NPU runtime) does not support scheduling
// controls, it should return `kLiteRtStatusErrorUnsupported`.
LITERT_CAPI_EXPORT LiteRtStatus
LiteRtDispatchInvocationContextSetSchedulingInfo(
    LiteRtDispatchInvocationContext invocation_context,
    const LiteRtSchedulingInfo* scheduling_info);

LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchAttachInput(
    LiteRtDispatchInvocationContext invocation_context, int graph_input_index,
    LiteRtTensorBufferHandle tensor_buffer_handle);

LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchAttachOutput(
    LiteRtDispatchInvocationContext invocation_context, int graph_output_index,
    LiteRtTensorBufferHandle tensor_buffer_handle);

LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchDetachInput(
    LiteRtDispatchInvocationContext invocation_context, int graph_input_index,
    LiteRtTensorBufferHandle tensor_buffer_handle);

LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchDetachOutput(
    LiteRtDispatchInvocationContext invocation_context, int graph_output_index,
    LiteRtTensorBufferHandle tensor_buffer_handle);

LITERT_CAPI_EXPORT LiteRtStatus
LiteRtDispatchInvoke(LiteRtDispatchInvocationContext invocation_context);

// Start collection of HW-specific metrics at a specific level of detail (>= 0).
LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchStartMetricsCollection(
    LiteRtDispatchInvocationContext invocation_context, int detail_level);

// Stop collection of HW-specific metrics and report the collected
// metrics. Note: The caller is responsible for deallocating the returned
// metrics by calling `LiteRtDispatchDestroyMetrics`.
LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchStopMetricsCollection(
    LiteRtDispatchInvocationContext invocation_context,
    LiteRtDispatchMetrics* metrics);

LITERT_CAPI_EXPORT LiteRtStatus
LiteRtDispatchGetNumMetrics(LiteRtDispatchMetrics metrics, int* num_metrics);

// Fetch a specific metric. The runtime owns the returned object.
LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchGetMetric(
    LiteRtDispatchMetrics metrics, int metric_index, LiteRtMetric* metric);

LITERT_CAPI_EXPORT LiteRtStatus
LiteRtDispatchDestroyMetrics(LiteRtDispatchMetrics metrics);

LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchCheckRuntimeCompatibility(
    LiteRtApiVersion api_version, LiteRtEnvironmentOptions env,
    LiteRtOptions options);

LITERT_CAPI_EXPORT LiteRtStatus
LiteRtDispatchGetHooks(LiteRtDispatchDeviceContext device_context,
                       LiteRtHook* hook, void** user_data);

// /////////////////////////////////////////////////////////////////////////////
// Async Execution API
// /////////////////////////////////////////////////////////////////////////////

LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchAttachInputEvent(
    LiteRtDispatchInvocationContext invocation_context, int graph_input_index,
    LiteRtEvent input_event);

// Run an invocation context asynchronously. The user must pass a sufficiently
// large output_events array, where this function will return newly created
// LiteRtEvents, one for each invocation context output. The caller takes
// ownership for the LiteRtEvents returned in output_events.
LITERT_CAPI_EXPORT LiteRtStatus
LiteRtDispatchInvokeAsync(LiteRtDispatchInvocationContext invocation_context,
                          int num_output_events, LiteRtEvent* output_events);

// /////////////////////////////////////////////////////////////////////////////
// Graph Execution API
// /////////////////////////////////////////////////////////////////////////////

typedef uint64_t LiteRtDispatchNodeId;
typedef uint64_t LiteRtDispatchEdgeId;
typedef uint64_t LiteRtDispatchExecutableHandle;

LITERT_DEFINE_HANDLE(LiteRtDispatchGraph);

// Types of graph nodes.
typedef enum LiteRtDispatchNodeType {
  kLiteRtDispatchNodeTypeUnknown = 0,
  kLiteRtDispatchNodeTypeDsp =
      1,  // Can execute both ML models and Dsp libraries
  kLiteRtDispatchNodeTypeNpu = 2,  // Can execute only ML models
  kLiteRtDispatchNodeTypeCpu = 3,  // Can execute CPU/TFLite models
} LiteRtDispatchNodeType;

LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchGraphCreate(
    LiteRtDispatchDeviceContext device_context, LiteRtDispatchGraph* graph);

LITERT_CAPI_EXPORT LiteRtStatus
LiteRtDispatchGraphDestroy(LiteRtDispatchGraph graph);

// Add a compute node to a given graph. Parameter node_id should be unique to
// the graph.
LITERT_CAPI_EXPORT LiteRtStatus
LiteRtDispatchAddNode(LiteRtDispatchGraph graph, LiteRtDispatchNodeId node_id,
                      LiteRtDispatchNodeType node_type);

// Add an edge a given graph. Parameter edge_id should be unique to the graph.
LITERT_CAPI_EXPORT LiteRtStatus
LiteRtDispatchAddEdge(LiteRtDispatchGraph graph, LiteRtDispatchEdgeId edge_id);

// Connect a given node's input.
LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchConnectNodeInput(
    LiteRtDispatchGraph graph, LiteRtDispatchNodeId node_id, int input_index,
    LiteRtDispatchEdgeId edge_id);

// Connect a given node's output.
LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchConnectNodeOutput(
    LiteRtDispatchGraph graph, LiteRtDispatchNodeId node_id, int output_index,
    LiteRtDispatchEdgeId edge_id);

// Connect a given graph's input.
LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchConnectGraphInput(
    LiteRtDispatchGraph graph, int input_index, LiteRtDispatchEdgeId edge_id);

// Connect a given graph's output.
LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchConnectGraphOutput(
    LiteRtDispatchGraph graph, int output_index, LiteRtDispatchEdgeId edge_id);

LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchLoadExecutable(
    LiteRtDispatchDeviceContext device_context,
    LiteRtDispatchExecutableType type, const LiteRtMemBuffer* bytecode_buffer,
    LiteRtDispatchExecutableHandle* exec_handle);

LITERT_CAPI_EXPORT LiteRtStatus
LiteRtDispatchUnloadExecutable(LiteRtDispatchDeviceContext device_context,
                               LiteRtDispatchExecutableHandle exec_handle);

// Query scratchpad buffer requirements for a specific executable function.
//
// The returned `scratchpad_requirements` object is owned by the caller.
LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchGetScratchpadRequirements(
    LiteRtDispatchDeviceContext device_context,
    LiteRtDispatchExecutableHandle exec_handle, const char* function_name,
    LiteRtTensorBufferRequirements* scratchpad_requirements);

// Attach a scratchpad buffer to a specific executable function.
LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchAttachScratchpadBuffer(
    LiteRtDispatchDeviceContext device_context,
    LiteRtDispatchExecutableHandle exec_handle, const char* function_name,
    LiteRtTensorBufferHandle scratchpad_buffer_handle);

// Assign an executable function to a graph node. Parameter `function_name` is
// mandatory if the given executable includes multiple functions.
LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchAssignNodeFunction(
    LiteRtDispatchGraph graph, LiteRtDispatchNodeId node_id,
    LiteRtDispatchExecutableHandle exec_handle, const char* function_name);

// Add an annotation to an entire graph.
LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchAnnotateGraph(
    LiteRtDispatchGraph graph, const char* key, const char* value);

// Add an annotation to a specified node.
LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchAnnotateNode(
    LiteRtDispatchGraph graph, LiteRtDispatchNodeId node_id, const char* key,
    const char* value);

// Add an annotation to a specified edge.
LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchAnnotateEdge(
    LiteRtDispatchGraph graph, LiteRtDispatchEdgeId edge_id, const char* key,
    const char* value);

// Create an invocation context from a given graph.
LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchInvocationContextCreateFromGraph(
    LiteRtDispatchDeviceContext device_context, LiteRtDispatchGraph graph,
    LiteRtDispatchInvocationContext* invocation_context);

#if defined(LITERT_ENABLE_FABRIC_INTEGRATION)
// Attach a buffer to an internal graph edge by edge id.
//
// This is intended for advanced runtimes that want to provide buffers for
// intermediate edges (and other internal edges) based on an external memory
// plan (e.g., northbound).
LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchAttachEdgeBuffer(
    LiteRtDispatchInvocationContext invocation_context,
    LiteRtDispatchEdgeId edge_id,
    LiteRtTensorBufferHandle tensor_buffer_handle);

// Detach a buffer from an internal graph edge by edge id.
LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchDetachEdgeBuffer(
    LiteRtDispatchInvocationContext invocation_context,
    LiteRtDispatchEdgeId edge_id,
    LiteRtTensorBufferHandle tensor_buffer_handle);
#endif  // defined(LITERT_ENABLE_FABRIC_INTEGRATION)

// Get the dispatch graph associated with an invocation context.
// Note:
// - This may return null if the invocation context doesn't have an
//   associated graph (e.g., for invocation contexts created for bytecode
//   execution that don't use the Graph API).
// - The returned `LiteRtDispatchGraph` object is owned by the
//   `invocation_context` and should not be freed by the caller.
LiteRtStatus LiteRtDispatchInvocationContextGetGraph(
    LiteRtDispatchInvocationContext invocation_context,
    LiteRtDispatchGraph* graph);

#ifdef __cplusplus
}
#endif  // __cplusplus

#endif  // ODML_LITERT_LITERT_VENDORS_C_LITERT_DISPATCH_H_
