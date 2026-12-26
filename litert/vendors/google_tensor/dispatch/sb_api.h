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

#ifndef THIRD_PARTY_ODML_INFRA_SOUTHBOUND_SB_API_H_
#define THIRD_PARTY_ODML_INFRA_SOUTHBOUND_SB_API_H_

#include <cstddef>
#include <cstdint>

#if __ANDROID_API__ >= 26 || defined(__ANDROID_UNAVAILABLE_SYMBOLS_ARE_WEAK__)
#include <android/hardware_buffer.h>
#else
extern "C" {
typedef struct AHardwareBuffer AHardwareBuffer;
}  // extern "C"
#endif  // #if __ANDROID_API__ >= 26 ||
        // defined(__ANDROID_UNAVAILABLE_SYMBOLS_ARE_WEAK__)

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// --------------------------------------------------------------------------
// Data types used in SouthBound APIs.

// Opaque object to store SouthBound runtime information.
// It's needed to create `ThrGraph`, `ThrSqContainerHandle`,
// `ThrBufferHandle`.
// The `ThrContext` must be valid while using these objects.
typedef struct ThrContext ThrContext;

// Opaque object to represents a SouthBound graph. This object is needed for
// Graph Builder APIs.
typedef struct ThrGraph ThrGraph;

// Opaque object to use for the ThrGraph. This object is needed for Graph
// Invocation APIs.
typedef struct ThrInvocationContext ThrInvocationContext;

// Handle that represents a SchedulingQuantum container.
typedef uint64_t ThrSqContainerHandle;

// Handle that represent a Buffer.
typedef uint64_t ThrBufferHandle;

// Handle that represents a Fence.
typedef uint64_t ThrFenceHandle;

// String ID of a graph edge.
// The `ThrEdgeId` used in SB APIs does not require persistent memory after API
// usage.
typedef const char* ThrEdgeId;

// String ID of a graph node.
// The `ThrNodeId` used in SB APIs does not require persistent memory after API
// usage.
typedef const char* ThrNodeId;

// String ID of a node interface's input or output.
typedef const char* ThrNodeInterfaceId;

enum ThrEdgeType : int {
  kThrEdgeNoType = 0,
  kThrEdgeTypeTensor = 1,
  kThrEdgeTypeImage = 2,
};

enum ThrNodeType : int {
  kThrNodeNoType = 0,
  kThrNodeTypeDsp = 1,  // Node for DSP. a function SQ is supported.
  kThrNodeTypeNpu = 2,  // Node for NPU. a ML model SQ is supported.
  kThrNodeTypeCpu = 3,  // Node for CPU. a TFLite model SQ is supported.
};

// Indicates the type of fence referred to by a file descriptor (fd).
//
// In general, `kThrFenceTypeVendorPreferred` should be used by default to
// afford implementations maximum flexibility with respect to the underlying
// fence implementation. For example, specifying this type may allow an
// implementation to utilize a proprietary fence, which generally have superior
// performance characteristics.
//
// However, support for other fence types is maintained for cases where
// compatibility with external libraries is mandatory.
enum ThrFenceType : int {
  kThrFenceNoType = 0,  // Invalid value.
  kThrFenceTypeDma = 1,
  kThrFenceTypeEventFd = 2,
  kThrFenceTypeVendorPreferred = 3,
};

// Describes how arguments passed to this node should be internally mapped to
// the invocation interface.
enum ThrNodeInterfaceBindingMode : int {
  kThrNodeInterfaceBindingModeNoType = 0,      // invalid value.
  kThrNodeInterfaceBindingModePositional = 1,  // e.g. `d, e = f(a, b, c)`
  kThrNodeInterfaceBindingModeNamed =
      2,  // e.g. `d = f(arg2=b, arg1=a)['out_y23']`
  kThrNodeInterfaceBindingModeIndexed =
      3,  // e.g. `(0)d, (1)e = f((0)a, (1)b, (2)c)`
};

enum ThrStatus : int {
  kThrStatusSuccess = 0,
  kThrStatusFail = -1,
};

// Content types of a SQ container.
enum ThrSqContainerType : int {
  kThrSqContainerNoType = 0,
  kThrSqContainerTypeFunctionLibrary = 1,  // Shared Library
  kThrSqContainerTypeMlModel = 2,          // Vendor specific ML model
  kThrSqContainerTypeTflite = 1000,        // TFLite model.
};

// Loading types of a SQ container.
// Current behavior is that the loading type will override the system attribute.
enum ThrSqContainerLoadingType : int {
  kThrSqContainerLoadingTypeNone = 0,    // Not set specifically, use default
  kThrSqContainerLoadingTypeMmap = 1,    // Mmap the file
  kThrSqContainerLoadingTypeDmaBuf = 2,  // DmaBuf
};

// Buffer type.
enum ThrBufferType : int {
  kThrBufferTypeHostMemory = 0,       // Host side memory
  kThrBufferTypeAHardwareBuffer = 1,  // Android Hardware Buffer
  kThrBufferTypeFastRpcMem =
      2,  // Shared memory used for FastRPC.
          // https://android.googlesource.com/platform/external/fastrpc/
  kThrBufferTypeDmaBuf = 3,
};

// Version of the `ThrInvocationMetrics` struct defined in this header file.
// Increment this value whenever the struct's binary layout changes.
//
// This constant is used by clients to set the `version` field of the
// `ThrInvocationMetrics` struct. The backend maintains its own internal
// versioning scheme and does not access this constant. The backend typically
// supports all past struct versions for backward compatibility, selecting the
// correct one based on the client-set `version` field.
static const int kThrInvocationMetricsStructVersion = 0;

// Structure holding a read-only summary of invocation metrics.
//
// Clients must initialize the `version` field of this struct to
// `kThrInvocationMetricsStructVersion` and pass the struct to
// `thrInvocationContextStopMetricsCollection()`. The function will read the
// version and populate the corresponding remaining fields.
//
// Note: The backend owns the memory pointed to by `metric_keys` and
// `metric_values`. Clients should use the returned data promptly because it
// becomes invalid when any of these functions are called:
// `thrInvocationContextDelete()`,
// `thrInvocationContextStartMetricsCollection()`, or
// `thrInvocationContextStopMetricsCollection()`.
//
// The specific metrics provided are vendor-dependent. For example,
// one vendor might populate the struct as follows:
// ```
//   * num_metrics = 3
//   * metric_keys = {"npu_execution_time_us", "avg_power_usage_mw",
//                    "num_invocations"}
//   * metric_values = {1500, 45, 10}
// ```
// Other vendors may provide different metrics. Consult vendor documentation for
// details.
struct ThrInvocationMetrics {
  // Struct version. Must be set to `kThrInvocationMetricsStructVersion`.
  int version;

  // The number of metrics collected. This will be the number of elements in
  // `metric_keys` and `metric_values`.
  int num_metrics;

  // Array of null-terminated strings identifying each metric. The backend
  // owns the memory for these strings.
  const char** metric_keys;

  // Array of int64_t values corresponding to `metric_keys`. The backend owns
  // the memory for this array.
  const int64_t* metric_values;
};

// --------------------------------------------------------------------------
// --------------------------------------------------------------------------
// SouthBound APIs.
//
// Here are SouthBound APIs to delegate compute graph to a THR runtime.
// - Management
// - Graph Builder
// - SchedulingQuantum Management
// - Buffer Management
// - Fence Management
// - InvocationContext
//
// Note: SouthBound API doesn't provide thread-safety except async API which
// ending with "Async"
// --------------------------------------------------------------------------

// --------------------------------------------------------------------------
// Management APIs.

// Initialize SouthBound API.
// This API should be called to use remaining SouthBound APIs.
ThrStatus thrInitialize();

// Returns version of SouthBound API.
//
// This API returns a pointer to a statically allocated string that is the
// version number of SouthBound API vendor implemented. The return value should
// be in semver 2 format <http://semver.org>, starting with MAJOR.MINOR.PATCH,
// e.g. "1.1.0" or "0.1.0-rc2".
const char* thrGetVendorApiVersion();

// Returns string id of vendor's SouthBound API.
//
// This API returns a pointer to a statically allocated string that is the
// id of SouthBound API vendor implementation. The returned value is used to
// determine the vendor of runtime SouthBound APIs.
const char* thrGetVendorId();

// Creates `ThrContext` object.
//
// These objects are used by Vendor's SouthBound implementation to manage
// objects such as `ThrGraph`, `ThrSqContainerHandle`, `ThrBufferHandle`
// Caller owns memory and should call thrContextDelete() to release it.
ThrContext* thrContextCreate();

// Releases the ThrContext object.
//
// The given `ThrContext` should be deleted after all associated objects are
// released.
// Note: Associated `ThrGraph`, `ThrSqContainerHandle`, `ThrBufferHandle`
// and `ThrInvocationContext` should be cleaned up before calling this API.
// If this API is called without proper cleanup, the API will either clean up
// automatically or return an error depending on SB implementation.
ThrStatus thrContextDelete(ThrContext* context);

// --------------------------------------------------------------------------
// Graph Builder APIs.
//
// These APIs are used to construct the `ThrGraph`. `ThrGraph` represents a
// user's compute pipeline. A `ThrGraph` has edges and nodes. Edges are mapped
// to data buffers and nodes are mapped to compute logic (SchedulingQuantum).
// You can get `ThrInvocationContext` to run the graph.
// Once a `ThrInvocationContext` object is
// obtained, the graph becomes immutable, and the graph management APIs will no
// longer function until the `ThrInvocationContext` object is deleted.

// Creates `ThrGraph` object.
//
// You need to provide `ThrContext` to create a `ThrGraph` object. Once it's
// created, you can add edges and nodes to the graph.
// The created `ThrGraph` object is belong to the given `ThrContext`. So it must
// be valid while using the `ThrGraph` object.
ThrGraph* thrGraphCreate(ThrContext* context);

// Deletes the given `ThrGraph` object.
// The associated `ThrContext` must be valid.
// Note: Created `ThrGraph` is supposed to be delete with this API before the
// associated `ThrContext` is deleted by `thrContextDelete` API.
ThrStatus thrGraphDelete(ThrGraph* graph);

// Adds an edge to the given `ThrGraph` object. The given `ThrEdgeId` should be
// unique on the given `ThrGraph` object.
ThrStatus thrGraphAddEdge(ThrGraph* graph, ThrEdgeId edge_id, ThrEdgeType type);

// Adds a node to the given `ThrGraph` object.
//
// The given `ThrNodeId` must be unique on the given `ThrGraph` object.
//
// The node is implicitly assigned a binding mode of
// `kThrNodeInterfaceBindingModePositional`.
ThrStatus thrGraphAddSqNode(ThrGraph* graph, ThrNodeId node_id,
                            ThrNodeType type);

// Has identical semantics to `thrGraphAddSqNode`, but allows for the
// specification of the node's binding mode.
ThrStatus thrGraphAddSqNodeWithInterfaceBindingMode(
    ThrGraph* graph, ThrNodeId node_id, ThrNodeType type,
    ThrNodeInterfaceBindingMode binding_mode);

// Set an input edge of the given node.
//
// This API must be called once for each input edge of the given node.
//
// NOTE: the given node must have binding mode
// `kThrNodeInterfaceBindingModePositional`.
ThrStatus thrGraphConnectNodeInput(ThrGraph* graph, ThrNodeId node_id,
                                   ThrEdgeId edge_id);

// Has identical semantics to `thrGraphConnectNodeInput`, except that the given
// node must have binding mode `kThrNodeInterfaceBindingModeNamed`.
ThrStatus thrGraphConnectNodeInputWithPortName(ThrGraph* graph,
                                               ThrNodeId node_id,
                                               ThrEdgeId edge_id,
                                               ThrNodeInterfaceId port_id);

// Has identical semantics to `thrGraphConnectNodeInput`, except that the given
// node must have binding mode `kThrNodeInterfaceBindingModeIndexed`.
ThrStatus thrGraphConnectNodeInputWithPortIndex(ThrGraph* graph,
                                                ThrNodeId node_id,
                                                ThrEdgeId edge_id,
                                                unsigned int port_index);

// Set an output edge of the given node.
//
// This API must be called once for each output edge of the given node.
//
// NOTE: the given node must have binding mode
// `kThrNodeInterfaceBindingModePositional`.
ThrStatus thrGraphConnectNodeOutput(ThrGraph* graph, ThrNodeId node_id,
                                    ThrEdgeId edge_id);

// Has identical semantics to `thrGraphConnectNodeOutput`, except that the given
// node must have binding mode `kThrNodeInterfaceBindingModeNamed`.
ThrStatus thrGraphConnectNodeOutputWithPortName(ThrGraph* graph,
                                                ThrNodeId node_id,
                                                ThrEdgeId edge_id,
                                                ThrNodeInterfaceId port_id);

// Has identical semantics to `thrGraphConnectNodeOutput`, except that the given
// node must have binding mode `kThrNodeInterfaceBindingModeIndexed`.
ThrStatus thrGraphConnectNodeOutputWithPortIndex(ThrGraph* graph,
                                                 ThrNodeId node_id,
                                                 ThrEdgeId edge_id,
                                                 unsigned int port_index);

// Set input edges of the given `ThrGraph`.
// Can be called multiple time for multiple inputs.
ThrStatus thrGraphSetInputEdge(ThrGraph* graph, ThrEdgeId edge_id);

// Set output edges of the given `ThrGraph`.
// Can be called multiple time for multiple outputs.
ThrStatus thrGraphSetOutputEdge(ThrGraph* graph, ThrEdgeId edge_id);

// --------------------------------------------------------------------------
// Graph Annotation APIs.
//
// These APIs are used to provide annotation to nodes/edges, which allow
// users to specify QoS to the certain nodes/edges.

// Adds an annotation to the entire graph. No additional settings are required
// by default.
ThrStatus thrGraphAnnotateGraph(ThrGraph* graph, const char* key,
                                const char* value);

// Adds an annotation to the specified edge. No additional settings are required
// by default.
ThrStatus thrGraphAnnotateEdge(ThrGraph* graph, ThrEdgeId edge_id,
                               const char* key, const char* value);

// Adds an annotation to the specified node.
ThrStatus thrGraphAnnotateNode(ThrGraph* graph, ThrNodeId node_id,
                               const char* key, const char* value);

// --------------------------------------------------------------------------
// SchedulingQuantum Management APIs.
//
// This API are used to upload and assign SchedulingQuantum to a compute graph
// node which is mapped to a actual compute H/W such as a DSP or NPU.

// Uploads SchedulingQuantumContainer in `ThrSqContainerType`
// and returns `ThrSqContainerHandle`.
// Note: The memory of `sq_bytecode` should be valid until
// `thrUnloadSqContainer` is called.
ThrStatus thrLoadSqContainer(ThrContext* context, ThrSqContainerType type,
                             const void* sq_bytecode, size_t size,
                             ThrSqContainerHandle* sq_handle);

// Uploads SchedulingQuantumContainer in `ThrSqContainerType`
// with a file descriptor and returns `ThrSqContainerHandle`.
// `lazy_loading` tells the implementation to actually load the container
// contents when `thrInvocationContextPrepareForInvoke` is called.
// Note: The file descriptor should be remain open until
// `thrUnloadSqContainer` is called.
// Note: Return kThrStatusFail if this function is called multiple times with
// the same 'fd'.
ThrStatus thrLoadSqContainerFd(ThrContext* context, ThrSqContainerType type,
                               int fd, size_t size, bool lazy_loading,
                               ThrSqContainerHandle* sq_handle);

// Uploads SchedulingQuantumContainer in `ThrSqContainerType`
// with a file descriptor and returns `ThrSqContainerHandle`.
// `lazy_loading` tells the implementation to actually load the container
// contents when `thrInvocationContextPrepareForInvoke` is called.
// `loading_type` tells the implementation how to load the container contents.
// Note: The file descriptor should be remain open until
// `thrUnloadSqContainer` is called.
// Note: Return kThrStatusFail if this function is called multiple times with
// the same 'fd'.
ThrStatus thrLoadSqContainerFdWithLoadingType(
    ThrContext* context, ThrSqContainerType type, int fd, size_t size,
    bool lazy_loading, ThrSqContainerHandle* sq_handle,
    ThrSqContainerLoadingType loading_type);

// The same with `thrLoadSqContainerFd` with additional `offset` parameter.
// This API enables to use part of the given `fd` memory as a
// SchedulingQuantumContainer.
// Note: Unlike thrLoadSqContainerFd, this function can be called multiple times
// with the same 'fd'.
// Note: The file descriptor should be remain open until `thrUnloadSqContainer`
// is called for all ThrSqContainerHandle created from the same fd.
ThrStatus thrLoadSqContainerFdWithOffset(ThrContext* context,
                                         ThrSqContainerType type, int fd,
                                         size_t size, size_t offset,
                                         bool lazy_loading,
                                         ThrSqContainerHandle* sq_handle);

// Uploads SchedulingQuantumContainer for NPU ML models from the given file
// and returns `ThrSqContainerHandle`.
// WARNING: Experimental. Valid only for testing.
ThrStatus thrLoadSqContainerFile(ThrContext* context, ThrSqContainerType type,
                                 const char* filename,

                                 ThrSqContainerHandle* sq_handle);

// Unloads SchedulingQuantumContainer associated with the given
// `ThrSqContainerHandle`.
// Note: Loaded `ThrSqContainerHandle` is supposed to be unloaded with this API
// before the associated `ThrContext` is deleted by `thrContextDelete` API.
ThrStatus thrUnloadSqContainer(ThrContext* context,
                               ThrSqContainerHandle handle);

// Triggers asynchronous acquisition of resources consumed by all "active"
// functions in the SQ container referred to by `handle`.
//
// In this context, "active" functions are functions that are currently being
// consumed by at least one live invocation context.
//
// NOTE: pinning an active SQ function is not cumulative.
ThrStatus thrPinSqContainer(ThrContext* context, ThrSqContainerHandle handle);

// Triggers asynchronous release of resources consumed by all pinned functions
// in the SQ container referred to by `handle`.
ThrStatus thrUnpinSqContainer(ThrContext* context, ThrSqContainerHandle handle);

// Triggers asynchronous acquisition of resources consumed by `func_name`.
//
// Conceptually, this API increments a reference count associated with
// `func_name`s resources. A 0 -> 1 transition will trigger resource
// acquisition, and conversely, a 1 -> 0 transition will trigger resource
// release. This implies that repeated calls to this API are cumulative.
ThrStatus thrPinSqFunction(ThrContext* context, ThrSqContainerHandle handle,
                           const char* func_name);

// Triggers asynchronous release of resources consumed by `func_name`.
ThrStatus thrUnpinSqFunction(ThrContext* context, ThrSqContainerHandle handle,
                             const char* func_name);

// Assigns a SchedulingQuantum for the node of `ThrNodeId`.
// `func_name` needs to be provided for a DSP function.
//
// Example:
//   auto status = thrGraphAssignSq(thr_graph, "node_id", sq_handle,
//       "dsp_function");
ThrStatus thrGraphAssignSq(ThrGraph* graph, ThrNodeId node_id,
                           ThrSqContainerHandle sq_handle,
                           const char* func_name);

// SchedulingQuantum ScratchPad APIs
// Scratchpad is a temporary memory for intermediate data during computation of
// a SqNode. User might need to provide scratchpad memory for the SQ execution.
//
// Steps:
// 1. A user query the required scratchpad buffer size
//    via `thrSqQueryScratchPad` API.
//    Note: When the returned size is zero, you can skip the remaining steps.
// 2. The user allocates the scratchpad buffer with the required size
//    via `thrRegisterBuffer` API.
// 3. The user attaches the scratchpad buffer to the SQ
//    via `thrSqAttachScratchPadBuffer` API.

//
// WARNING: These APIs are experimental and subject to change.

// Query the required scratchpad buffer size of the given ThrNodeId `node_id`.
// The returned `buffer_size` could be 0 if the node doesn't require scratchpad
// memory.
// Parameters:
// - context: ThrContext holds the target SchedulingQuantumContainer.
// - sq_handle: ThrSqContainerHandle of the target SQ which the scratchpad
//              buffer needs to be attached.
// - func_name: If the target SchedulingQuantumContainer has multiple SQ,
//              `func_name` is used to identify the target SQ
//              otherwise it should be nullptr.
// - buffer_size: Pointer to the required buffer size of the scratchpad memory.
//                It returns 0 if the node doesn't require scratchpad memory.
//
// WARNING: This API is experimental and subject to change.
ThrStatus thrSqQueryScratchPad(ThrContext* context,
                               ThrSqContainerHandle sq_handle,
                               const char* func_name, uint64_t* buffer_size);

// Attaches the given ThrBufferHandle `handle` to the given ThrNodeId `node_id`
// for ScratchPad memory.
//
// Parameters:
// - context: ThrContext holds the target SchedulingQuantumContainer.
// - sq_handle: ThrSqContainerHandle of the target SQ which the scratchpad
//              buffer will be attached.
// - func_name: If the target SchedulingQuantumContainer has multiple SQ,
//              `func_name` is used to identify the target SQ
//              otherwise it should be nullptr.
// - handle: The ThrBufferHandle to be used as scratchpad buffer for the node.
//
// WARNING: This API is experimental and subject to change.
ThrStatus thrSqAttachScratchPadBuffer(ThrContext* context,
                                      ThrSqContainerHandle sq_handle,
                                      const char* func_name,
                                      ThrBufferHandle handle);
// --------------------------------------------------------------------------
// Buffer Management APIs.
//
// These APIs register / unregister buffers to SouthBound runtime.
// Registered buffers will be assigned to an edge of a `ThrGraph` via
// `thrInvocationContextAttachBuffer` API.
// To execute a `ThrGraph` with InvocationContext APIs, all edges of the
// `ThrGraph` should have assign buffers.
// After the execution, buffers can be detached by
// `thrInvocationContextDetachBuffer` API when they're not used anymore.
//
// Colocated I/O pairs: A model may declare that an input and an output of a
// node share one buffer, such as an LLM's KV cache. The TPU updates the buffer
// in place. Like the node's inputs and outputs, the colocated pairs are part of
// the model's contract. Southbound doesn't report them. For each colocated
// pair:
//  - Connect the input and the output to two edges. Register the buffer once,
//    and attach its `ThrBufferHandle` to both edges. Separate registrations,
//    even of one dma-buf, can fail the invocation.
//  - Give both edges the same "cache_policy" edge annotation, or none.
//    `thrInvocationContextGet` fails if their cache policies differ.
//  - The input's edge holds valid data only until the node starts. Any other
//    node that reads it must finish before then. Connect other readers to the
//    output's edge, and don't make the input's edge a graph output.
//
// Clients may also attach one buffer to an input and an output that aren't a
// declared pair. Correctness is then the client's responsibility.

// Registers `buffer` to the given `ThrContext`, assuming an offset of 0.
//
// `type` determines the meaning of `buffer`:
//  - kThrBufferTypeHostMemory -> pointer to valid region in the calling
//                                process's virtual address space.
//  - kThrBufferTypeAHardwareBuffer -> pointer to `AHardwareBuffer` struct.
//  - kThrBufferTypeFastRpcMem -> pointer returned from a call to `RpcMemAlloc`.
//  - kThrBufferTypeDmaBuf -> pointer to file descriptor that refers to a
//                            dma-buf.
//
// `size` is the size of `buffer`s underlying memory in bytes. It can be
// set to 0 when `type == kThrBufferTypeAHardwareBuffer`, which will register
// the entire AhardwareBuffer.
//
// Note: `buffer`s underlying memory must remain valid until it is unregistered
// via `thrUnregisterBuffer`.
ThrStatus thrRegisterBuffer(ThrContext* context, ThrBufferType type,
                            void* buffer, size_t size, ThrBufferHandle* handle);

// A variant of `thrRegisterBuffer` specialized for `AHardwareBuffer`s that
// registers the entire `AHardwareBuffer`.
inline ThrStatus thrRegisterBufferAhwb(ThrContext* context,
                                       AHardwareBuffer* ahwb,
                                       ThrBufferHandle* handle) {
  return thrRegisterBuffer(context, kThrBufferTypeAHardwareBuffer, ahwb,
                           /*size=*/0, handle);
}

// A variant of `thrRegisterBuffer` specialized for `dma-buf`s.
inline ThrStatus thrRegisterBufferDmaBuf(ThrContext* context, int fd,
                                         size_t size, ThrBufferHandle* handle) {
  return thrRegisterBuffer(context, kThrBufferTypeDmaBuf, &fd, size, handle);
}

// A variant of `thrRegisterBuffer` that allows for specifying a non-zero
// offset. This enables "partial registration" of buffers.
//
// Warning: `offset + size` must be less than or equal to the size of `buffer`s
// underlying memory.
ThrStatus thrRegisterBufferWithOffset(ThrContext* context, ThrBufferType type,
                                      void* buffer, size_t offset, size_t size,
                                      ThrBufferHandle* handle);

// A variant of `thrRegisterBufferWithOffset` specialized for
// `AHardwareBuffer`s that registers the entire `AHardwareBuffer` starting at
// `offset`.
inline ThrStatus thrRegisterBufferAhwbWithOffset(ThrContext* context,
                                                 AHardwareBuffer* ahwb,
                                                 size_t offset,
                                                 ThrBufferHandle* handle) {
  return thrRegisterBufferWithOffset(context, kThrBufferTypeAHardwareBuffer,
                                     ahwb, offset,
                                     /*size=*/0, handle);
}

// A variant of `thrRegisterBufferWithOffset` specialized for `dma-buf`s.
inline ThrStatus thrRegisterBufferDmaBufWithOffset(ThrContext* context, int fd,
                                                   size_t offset, size_t size,
                                                   ThrBufferHandle* handle) {
  return thrRegisterBufferWithOffset(context, kThrBufferTypeDmaBuf, &fd, offset,
                                     size, handle);
}

// Unregisters the buffer associated with `handle` from the given `ThrContext`.
//
// Note: `handle` must be unregistered via `thrUnregisterBuffer` before the
// `ThrContext` is deleted.
ThrStatus thrUnregisterBuffer(ThrContext* context, ThrBufferHandle handle);

// --------------------------------------------------------------------------
// Fence Management APIs.

// Registers the given `fence_fd` of type `type` to the given `ThrContext`.
//
// Implementations are required to dup `fence_fd` internally. Accordingly, the
// caller must close `fence_fd`.
ThrStatus thrRegisterFence(ThrContext* context, ThrFenceType type, int fence_fd,
                           ThrFenceHandle* handle);

// Unregisters the registered fence associated with the given `ThrFenceHandle`.
//
// Implementations are required to close the duped fd internally.
//
// Note: the registered `ThrFenceHandle` must be unregistered via this API prior
// to deleting `context`.
ThrStatus thrUnregisterFence(ThrContext* context, ThrFenceHandle handle);

// Get a dup of the fence's fd.
ThrStatus thrFenceGetDupFd(ThrContext* context, ThrFenceHandle handle,
                           int* fence_fd);

// --------------------------------------------------------------------------
// InvocationContext APIs
// These APIs are used to control the execution of the graph.
//
// Once the InvocationContext object is obtained, the graph becomes frozen so
// graph management APIs won't work anymore until the
// `thrInvocationContextDelete` is called.
ThrInvocationContext* thrInvocationContextGet(ThrGraph* graph,
                                              ThrContext* context);

// Releases the ThrInvocationContext object, enabling modifications to the
// graph.
// Note: Acquired `ThrInvocationContext` is supposed to be deleted with this API
// before the associated `ThrContext` is deleted by `thrContextDelete` API.
ThrStatus thrInvocationContextDelete(ThrGraph* graph,
                                     ThrInvocationContext* icontext);

// Attaches buffer to the ThrInvocationContext for execution. The provided
// `ThrEdgeId` and `ThrBufferHandle` must be valid.
// Note: The attached buffer should be detached via
// `thrInvocationContextDetachBuffer` when it's not used anymore.
ThrStatus thrInvocationContextAttachBuffer(ThrInvocationContext* icontext,
                                           ThrContext* context,
                                           ThrEdgeId edge_id,
                                           ThrBufferHandle handle);

// Detaches the previously attached buffer `ThrBufferHandle` from the
// ThrInvocationContext. The provided `ThrEdgeId` and `ThrBufferHandle` must be
// valid. If the `ThrBufferHandle` does not match the attached buffer, the
// function will still detach the attached buffer but also log a warning.
ThrStatus thrInvocationContextDetachBuffer(ThrInvocationContext* icontext,
                                           ThrContext* context,
                                           ThrEdgeId edge_id,
                                           ThrBufferHandle handle);

// Sets a dynamic dimension size of a graph input edge.
//
// This operation persists across dynamic shape resolutions.
//
// This operation will fail if:
//  - The edge is not a graph input.
//  - The edge's dimension is not dynamic.
ThrStatus thrInvocationContextSetDynamicDimensionSize(
    ThrInvocationContext* icontext, ThrEdgeId edge_id, int dimension,
    int64_t size);

// Resolves all dynamic shapes expressed by the underlying graph.
//
// If any dynamic dimension sizes have been set since the prior invocation,
// this operation must be performed.
//
// This operation will fail if:
//  - All dynamic graph input edge dimensions must be set.
ThrStatus thrInvocationContextResolveDynamicShapes(
    ThrInvocationContext* icontext);

// Returns the size of a resolved dynamic dimension.
//
// This operation will fail if:
//  - The edge's dimension is not dynamic.
//  - The edge's dimension has not been resolved.
ThrStatus thrInvocationContextGetDynamicDimensionSize(
    ThrInvocationContext* icontext, ThrEdgeId edge_id, int dimension,
    int64_t* size);

// Let THR Proxy Scheduler prepare resources for execution.
// At this moment, all the required buffers must be attached. All the used
// SchedulingQuantum must be assigned.
// When `create_output_sync_fence` is true, an output fence will be created for
// synchronization and you can get it with
// thrInvocationContextGetOutputBufferSyncFence() API.
ThrStatus thrInvocationContextPrepareForInvoke(ThrInvocationContext* icontext,
                                               bool create_output_sync_fence);

// Has identical semantics to `thrInvocationContextPrepareForInvoke`, but allows
// for the specification of the output fence type. As such,
// `thrInvocationContextGetOutputBufferFence` must be used to retrieve the
// output fence.
//
// Notes on `output_fence_type`:
//  - cannot be `kThrFenceTypeEventFd`.
//  - if `kThrFenceNoType`, then no output fence is created.
ThrStatus thrInvocationContextPrepareForInvoke2(ThrInvocationContext* icontext,
                                                ThrFenceType output_fence_type);

// Triggers asynchronous execution of the invocation context's graph.
//
// This operation will fail if:
//  - There exists an edge without an attached buffer.
//  - There exists an edge with an unresolved dynamic shape.
ThrStatus thrInvocationContextInvokeOnce(ThrInvocationContext* icontext);

// Blocks until all scheduled executions of the invocation context's graph have
// completed.
//
// If no executions have been scheduled, this operation is a nop.
//
// This operation is thread-safe with respect to `thrInvocationContextCancel`.
ThrStatus thrInvocationContextWait(ThrInvocationContext* icontext);

// Cancels all scheduled executions of the invocation context's graph.
//
// This operation is best-effort, and thus does not guarantee that scheduled
// executions will not complete.
//
// If no executions have been scheduled, this operation is a nop.
//
// This operation is thread-safe with respect to `thrInvocationContextWait`.
ThrStatus thrInvocationContextCancel(ThrInvocationContext* icontext);

// Attaches the given sync fence to the graph input edge. The graph execution
// will be resumed after the sync fence is fired.
//
// Note: User must keep `fence_fd` alive and valid for the duration of the
// invocation.
// Note: User should detach `fence_fd` using
// `thrInvocationContextDetachInputBufferSyncFence` and then can close it when
// the invocation is complete (output sync from
// `thrInvocationContextGetOutputBufferSyncFence` is signaled or
// `thrInvocationContextWait` returns)
ThrStatus thrInvocationContextAttachInputBufferSyncFence(
    ThrInvocationContext* icontext, ThrEdgeId edge_id, int fence_fd);

// Has identical semantics to `thrInvocationContextAttachInputBufferSyncFence`,
// but takes a fence handle rather than a raw fd. As such, `handle` must
// be detached via `thrInvocationContextDetachInputBufferFence`.
ThrStatus thrInvocationContextAttachInputBufferFence(
    ThrInvocationContext* icontext, ThrEdgeId edge_id, ThrFenceHandle handle);

// Detaches the given sync fence from the graph input edge.
ThrStatus thrInvocationContextDetachInputBufferSyncFence(
    ThrInvocationContext* icontext, ThrEdgeId edge_id, int fence_fd);

// Detaches the given fence from the graph input edge.
ThrStatus thrInvocationContextDetachInputBufferFence(
    ThrInvocationContext* icontext, ThrEdgeId edge_id, ThrFenceHandle handle);

// Returns a dma-buf fence fd for the specified edge. This fence will be
// signaled when the node producing the edge's data has completed execution.
//
// This function strictly returns a fence of type `kThrFenceTypeDma` because
// "Sync Fence" refers specifically to a DMA fence. Other fence types (e.g.,
// `eventfd` or `VendorPreferred`) cannot be retrieved via this API. Use
// `thrInvocationContextGetOutputBufferFence` for generic fence retrieval.
//
// This function can be used to retrieve fences for graph output edges or for
// any edge configured to produce a fence (e.g. via vendor-specific
// annotations). Regardless of the edge type,
// `thrInvocationContextPrepareForInvoke` must be called with
// `create_output_sync_fence=true`, or `thrInvocationContextPrepareForInvoke2`
// must be called with a valid `output_fence_type` (not `kThrFenceNoType`) to
// enable fence generation.
//
// If the edge is for a graph output edge, the `output_fence_type` must be
// `kThrFenceTypeDma` (or `create_output_sync_fence=true`). If the edge is for
// an intermediate edge, it must be configured to produce a fence of type
// `kThrFenceTypeDma`.
//
// If no fence is available for retrieval for the edge, this function will
// return `kThrStatusFail`.
//
// Note: User needs to close the returned fd when no longer in use.
ThrStatus thrInvocationContextGetOutputBufferSyncFence(
    ThrInvocationContext* icontext, ThrEdgeId edge_id, int* fence_fd);

// Returns a fence handle for the specified edge. This fence will be signaled
// when the node producing the edge's data has completed execution.
//
// This function can be used to retrieve fences for graph output edges or for
// any edge configured to produce a fence (e.g. via vendor-specific
// annotations). Regardless of the edge type,
// `thrInvocationContextPrepareForInvoke` must be called with
// `create_output_sync_fence=true`, or `thrInvocationContextPrepareForInvoke2`
// must be called with a valid `output_fence_type` (not `kThrFenceNoType`) to
// enable fence generation.
//
// If the edge is for a graph output edge,
// `thrInvocationContextPrepareForInvoke2` must be called with a valid
// `output_fence_type` (not `kThrFenceNoType`). If the edge is for an
// intermediate edge, it must be configured to produce a fence of a valid
// `ThrFenceType` (not `kThrFenceNoType`), and the returned fence will be of
// the requested type.
//
// If no fence is available for retrieval for the edge, this function will
// return `kThrStatusFail`.
//
// Note: The returned fence handle must be unregistered via
// `thrUnregisterFence`.
ThrStatus thrInvocationContextGetOutputBufferFence(
    ThrInvocationContext* icontext, ThrEdgeId edge_id, ThrFenceHandle* handle);

// InvocationContext ScratchPad APIs
//
// WARNING: APIs are obsolete and will be removed soon.
// TODO(b/360930144): Remove these APIs.

// Query the required scratchpad buffer size of the given ThrNodeId `node_id`.
// The returned `buffer_size` could be 0 if the node doesn't require scratchpad
// memory.
// Parameters:
// - icontext: Target ThrInvocationContext that controls the graph execution.
// - context: ThrContext holds the target Southbound Graph.
// - node_id: ThrNodeId of the target node which the scratchpad buffer is
//            attached.
// - buffer_size: Pointer to the required buffer size of the scratchpad memory.
//                It returns 0 if the node doesn't require scratchpad memory.
//
// WARNING: This API is obsolete and will be removed soon.
ThrStatus thrInvocationContextQueryNodeScratchPad(
    ThrInvocationContext* icontext, ThrContext* context, ThrNodeId node_id,
    uint64_t* buffer_size);

// Attaches the given ThrBufferHandle `handle` to the given ThrNodeId `node_id`
// for ScratchPad memory.
//
// Parameters:
// - icontext: Target ThrInvocationContext that controls the graph execution.
// - context: ThrContext holds the target Southbound Graph.
// - node_id: ThrNodeId of the target node which the scratchpad buffer is
//            attached.
// - handle: The ThrBufferHandle to be used as scratchpad buffer for the node.
//
// WARNING: This API is obsolete and will be removed soon.
ThrStatus thrInvocationContextAttachScratchPadBuffer(
    ThrInvocationContext* icontext, ThrContext* context, ThrNodeId node_id,
    ThrBufferHandle handle);

// Starts the metrics collection for the given `ThrInvocationContext`.
//
// Parameters:
//   - icontext: The `ThrInvocationContext` for which to start metrics
//     collection.
//   - detail_level: The detail level of the metrics collection.
//     The exact meaning of detail level is vendor-dependent.
ThrStatus thrInvocationContextStartMetricsCollection(
    ThrInvocationContext* icontext, int detail_level);

// Stops the metrics collection for the given `ThrInvocationContext` and returns
// the collected metrics.
//
// Parameters:
//   - icontext: The `ThrInvocationContext` for which to stop metrics
//     collection.
//   - metrics: A pointer to a `ThrInvocationMetrics` struct, where
//     the `version` field is used as input and other fields are used as output.
//     On success, the remaining fields of `metrics` are filled with
//     data. See the `ThrInvocationMetrics` struct comment for details about the
//     lifetime of returned pointers and example values.
ThrStatus thrInvocationContextStopMetricsCollection(
    ThrInvocationContext* icontext, ThrInvocationMetrics* metrics);

// --------------------------------------------------------------------------
// Vendor APIs.
//
// These APIs are used to retrieve and set vendor-specific attributes on the
// SouthBound runtime context.
//
// WARNING: APIs are experimental and subject to change.

// Sets the given string `key` attribute of the vendor SouthBound
// implementation associated with the given `context`.
//
// System attributes typically fall into two categories depending on the vendor
// implementation:
//   - Initialization attributes: Attributes that configure the underlying
//     driver, hardware device, or runtime initialization (such as driver
//     backend selection, memory partition configurations, execution groups, or
//     allowlist checks). These must be set immediately after context creation
//     and before any scheduling quantums (SQs) are loaded or graphs are
//     prepared. Attempting to alter an initialization attribute after
//     runtime/driver initialization returns `kThrStatusFail`.
//   - Mutable attributes: Attributes that configure dynamic or operational
//     policies (such as QoS boosting or container loading mechanisms). These
//     can be set or updated even after scheduling quantum (SQ) loading.
//
// The supported keys, valid values, and mutability semantics are defined by the
// respective vendor SouthBound implementation. For Google Tensor TPU (a.k.a.
// DarwiNN), refer to the SystemAttribute key/annotation definitions within
// `hardware/gchips/hetero_runtime/star_ship/south_bound/`.
//
// WARNING: This API is experimental and subject to change.
ThrStatus thrVendorSetSystemAttributeStr(ThrContext* context, const char* key,
                                         const char* value);

// Sets the given int64_t `key` attribute of the vendor SouthBound
// implementation associated with the given `context`.
//
// Follows the same initialization vs. mutable lifecycle semantics as
// `thrVendorSetSystemAttributeStr`.
//
// WARNING: This API is experimental and subject to change.
ThrStatus thrVendorSetSystemAttributeInt64(ThrContext* context, const char* key,
                                           int64_t value);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // THIRD_PARTY_ODML_INFRA_SOUTHBOUND_SB_API_H_
