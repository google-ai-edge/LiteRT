# dispatch: design

<!-- disableFinding(LINK_RELATIVE_G3DOC) -->

This directory builds `libLiteRtDispatch_AppleCoreAI`, the LiteRT dispatch
library for Apple CoreAI. The dispatch C API is implemented in portable C++ on
top of a thin Swift wrapper, which is the only code that calls CoreAI.

## Where it fits

```mermaid
flowchart LR
  litert["LiteRT runtime"] --> api["dispatch_api.cc (LiteRtDispatchQueryInterface)"]
  api --> dev["LiteRtDispatchDeviceContextT"]
  api --> inv["LiteRtDispatchInvocationContextT"]
  dev --> utils["utils/ ExtractedAiModel"]
  dev --> abi["coreai_runtime_wrapper.h (C ABI)"]
  inv --> abi
  abi --> swift["coreai_runtime_wrapper.swift"]
  abi --> fake["testing/ fake_coreai_runtime"]
  swift --> coreai["CoreAI framework"]
```

Each `DISPATCH_OP`'s bytecode is an LCAI container (see
[schema](../schema/README.md)). `utils/` validates and extracts it; this
directory loads and runs the resulting `.aimodel`.

## Layout

| File | Role |
|---|---|
| `dispatch_api.cc` | Dispatch API table and entry point; forwards to the contexts. |
| `dispatch_api_static.cc` | Opt-in static registration for binaries that link the library directly. |
| `litert_dispatch_device_context.{h,cc}` | Options, buffer registration, per-device model cache. |
| `litert_dispatch_invocation_context.{h,cc}` | Function lookup, port checks, buffers, `Invoke`. |
| `coreai_tensor_buffer.{h,cc}` | Element-type mapping, tensor size checks, runtime-owned buffer handlers. |
| `coreai_runtime_wrapper.h` | C ABI between C++ and Swift: handles, ownership, errors, threading. |
| `coreai_runtime_wrapper.swift` | Swift implementation of that ABI over CoreAI and `IOSurface`. |
| `dispatch_api_apple_coreai_test.cc` | Tests of the whole dispatch layer against the fake runtime. |
| `coreai_runtime_wrapper_darwin_test.cc` | Regression tests for Objective-C class realization and pre-27 OS availability guards in the Swift wrapper. |
| `testing/` | The fake runtime; see [testing design](testing/DESIGN.md). |

Build targets in `BUILD`:

| Target | Contents |
|---|---|
| `:dispatch_api_cc` | Portable C++ layer (`alwayslink`) for Linux and macOS; no `CoreAi*` symbols. |
| `:dispatch_api_static_cc` | `dispatch_api_static.cc`. |
| `:coreai_runtime_wrapper_swift` | Swift wrapper, module `CoreAiRuntimeWrapper`; iOS and macOS devices only. |
| `:dispatch_api_AppleCoreAI` | C++ layer plus Swift wrapper, linked with CoreAI. |
| `:dispatch_api_AppleCoreAI_static` | The above plus static registration. |
| `:libLiteRtDispatch_AppleCoreAI_dylib` | The macOS dylib (minimum OS 27.0, install name `@rpath/...`); exports only `LiteRtDispatchQueryInterface`. |
| `:build_libLiteRtDispatch_AppleCoreAI_framework` | The same library as an iOS framework, for devices only (the simulator SDK has no CoreAI). |

## Key concepts and data flow

1. **Query.** The library reports vendor id `"Apple"`, basic capabilities and
   custom tensor buffer handlers. Scheduling info and metrics are not
   supported.
2. **Device context.** Reads the Apple CoreAI options (a TOML payload). If it
   is created without options, the ones given to `LiteRtInitialize` are used.

   | Option | Default |
   |---|---|
   | `compute_unit` | auto |
   | `model_cache_directory` | system temp directory |
   | `use_runtime_owned_buffers` | true |
   | `use_borrowed_io` | true |
   | `keep_model_cache` | false |

3. **Model loading.** An invocation context looks up the op's bytecode range in
   the device context's model cache (`AcquireModel`). On a miss it extracts the
   container and loads the directory through the C ABI. The cached model owns
   both the extraction and the CoreAI handle.
4. **Function binding.** The function name comes from the op (`"main"` if
   empty). With a port contract, the function must be declared, input and
   output counts must match, every port type must be bindable, and CoreAI must
   report the same set of port names. Ports are then bound in manifest order,
   because CoreAI does not preserve TFLite's operand order. Port errors fail at
   context creation and name the port. Older containers without a contract
   only work for functions with at most one input and one output.
5. **Buffers.** Buffer requirements check the tensor type against the port.
   Runtime-owned CoreAI buffers are offered ahead of host memory when enabled;
   otherwise only host memory is offered. An owned buffer can be imported as a
   view of a smaller tensor type onto its first bytes (the handlers'
   `import_func`, used by `TensorBuffer::CreateFromCustomHandle`), e.g. for
   LiteRT-LM context buckets whose KV caches alias the largest bucket's. A view
   retains the storage itself, so it may outlive the source buffer.
6. **Invoke.** Each buffer is passed to CoreAI by port name, along with the
   `use_borrowed_io` setting.

The Swift wrapper loads the extracted bundle (see
[bundle directory name](../schema/README.md#bundle-directory-name)) with
`AIModel(contentsOf:options:)` into CoreAI's
default model cache, using the requested compute unit (auto, CPU only, or
preferred GPU or Neural Engine). Without `keep_model_cache`, destroying the
model evicts its cache entry. With borrowed I/O and no overlapping outputs,
buffers are handed to CoreAI as raw views; otherwise data is copied. Owned
storage is a 64-byte-aligned `IOSurface`, falling back to `posix_memalign`, and
cannot be CPU-locked during inference. Stateful functions are rejected.

## Design decisions and invariants

- **One C ABI, two implementations.** `:dispatch_api_cc` must be linked with
  exactly one of the Swift wrapper or the fake runtime. This keeps all the C++
  logic testable on Linux.
- **Pre-27 OS compatibility.** Binaries that statically link
  `:dispatch_api_AppleCoreAI` weak-link `CoreAI.framework` so they can launch on
  macOS and iOS older than 27.0 (where the framework resolves to `NULL`).
  Because XCTest and other tools call `objc_copyClassList()` at startup—which
  eagerly realizes every non-generic Swift class emitted into
  `__DATA,__objc_classlist`—non-generic classes in
  `coreai_runtime_wrapper.swift` must never store `CoreAI` types. Instead,
  `AIModel`, `InferenceFunctionWrapper` and `BufferWrapper` are value types
  boxed inside the generic `HandleBox<T>` class (with runtime type-checked
  unboxing in `borrowHandle<T>`), and `@_cdecl` ABI entry points guard
  availability at runtime with `#available(macOS 27.0, iOS 27.0, *)` before
  calling `@inline(never)` helpers.
- **Model cache keyed by bytecode address and size.** Several dispatch ops (one
  per signature) usually share one container. The cache holds models weakly,
  so a model and its directory are released with the last invocation context
  that uses them. Concurrent requests for the same container share one load;
  loads of other containers, buffer registration and inference do not wait on
  it. This relies on LiteRT keeping the bytecode mapped while any invocation
  context created from it is alive.
- **Destruction order.** The CoreAI model handle is destroyed before its
  directory is removed.
- **Errors across the ABI.** Failing calls return null or non-zero and set a
  `malloc`ed message that the C++ side frees. Calls can be concurrent, but
  never on the same function handle.
- **Blocking calls.** CoreAI's async work runs on a dedicated dispatch queue
  and the C entry points block until it finishes. Do not call them from Swift
  concurrency code; the blocked cooperative thread would starve other tasks.
- **Bindable element types** are `float32`, `float16`, `int64`, `int32`,
  `int16`, `int8`, `uint64`, `uint32`, `uint16`, `uint8` and `bool`. `INT4` and
  `INT2` exist in the schema but cannot be bound.
- **Dense tensors only.** Dynamic or negative dimensions, non-dense strides and
  size overflow are rejected.

## Extending

- **New C ABI function:** declare it in `coreai_runtime_wrapper.h`, implement
  it with `@_cdecl` in the Swift wrapper (checking
  `#available(macOS 27.0, iOS 27.0, *)` before calling an `@inline(never)`
  helper, without adding `CoreAI` stored properties to non-generic Swift
  classes), and add it to the fake runtime so the C++ layer still links on
  Linux.
- **New bindable element type:** update `coreai_tensor_buffer.cc`, the dtype
  tables in the Swift wrapper and the fake runtime,
  `tools/dispatch_element_types.txt`, and `ELEMENT_TYPES` in
  `tools/aimodel_manifest.py`.
- **New runtime option:** add it to
  `litert/c/options/litert_apple_coreai_options.h`, read it in
  `LiteRtDispatchDeviceContextT::Create`, and pass it down.

## Testing

```shell
bazel test //litert/vendors/apple_coreai/dispatch:dispatch_api_apple_coreai_test
```

This test runs the C++ layer against the fake runtime on Linux and macOS. It
covers options, buffers, model caching, port binding and its errors, legacy
containers, concurrency, and an end-to-end compiled model.
`//litert/vendors/apple_coreai/tools:lcai_dispatch_model_e2e_test` also runs
built models through this library.

The real library builds for macOS and iOS devices and needs an Apple-silicon
device on macOS or iOS 27 or later to run (see the
[tools README](../tools/README.md); C++ runners built with
`commandline_flag_copts()` preserve `--apple_coreai_*` runtime flag names on
macOS by default and on iOS with
`--//litert/build_common:enable_ios_commandline_flags=true`):

```shell
bazel build -c opt --config=macos_arm64 \
  //litert/vendors/apple_coreai/dispatch:libLiteRtDispatch_AppleCoreAI_dylib
bazel build -c opt --config=ios_arm64 \
  //litert/vendors/apple_coreai/dispatch:build_libLiteRtDispatch_AppleCoreAI_framework
```

To verify the Swift wrapper's Objective-C class realization and pre-27 OS
availability guards on macOS (built against an Xcode 27+ SDK, runnable on both
pre-27 and 27+ macOS hosts):

```shell
bazel test -c opt --config=macos_arm64 \
  //litert/vendors/apple_coreai/dispatch:coreai_runtime_wrapper_darwin_test
```

## Related

- [testing design](testing/DESIGN.md), [utils design](../utils/DESIGN.md),
  [schema design](../schema/DESIGN.md), [tools design](../tools/DESIGN.md),
  [Apple CoreAI vendor design](../DESIGN.md)
- [LCAI format](../schema/README.md), [LCAI tools](../tools/README.md)
