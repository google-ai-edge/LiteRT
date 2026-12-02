# dispatch/testing: design

<!-- disableFinding(LINK_RELATIVE_G3DOC) -->

This directory provides `fake_coreai_runtime`, an in-process implementation of
the C ABI in `dispatch/coreai_runtime_wrapper.h`. It lets the C++ dispatch
layer run end to end without CoreAI, including on Linux.

## Where it fits

```mermaid
flowchart LR
  tests["dispatch and tools tests"] --> cc["dispatch:dispatch_api_cc"]
  cc --> abi["coreai_runtime_wrapper.h"]
  abi --> fake["fake_coreai_runtime (this directory)"]
  abi -. "production only" .-> swift["dispatch:coreai_runtime_wrapper_swift"]
```

The fake replaces the Swift wrapper at link time. Everything above the C ABI
(options, LCAI extraction, model caching, port binding, buffers) is production
code.

## Layout

| File | Role |
|---|---|
| `fake_coreai_runtime.h` | Documents the fake; exposes the state tests inspect. |
| `fake_coreai_runtime.cc` | Definitions of every `CoreAi*` symbol of the ABI. |
| `fake_dispatch_lib_test.cc` | Checks the symbols the test dispatch library exports. |
| `BUILD` | `:fake_coreai_runtime`, a loadable test dispatch library, and `:fake_dispatch_lib_test`. |

The test library, `:libLiteRtDispatch_AppleCoreAI_Test.so`, pairs the C++
dispatch layer with the fake, and LiteRT discovers it like a real one. It is
built with `litert_dynamic_lib(..., export_litert_only = True)`, like the
production dispatch libraries, so it exports only
`LiteRtDispatchQueryInterface`.

## Key concepts and data flow

- **Model loading.** Succeeds only for a `*.aimodelc` directory without
  `main.mlirb` or another directory with a regular file `main.mlirb` (see
  [bundle directory name](../../schema/README.md#bundle-directory-name)).
  The compute unit must be 0 to 3. Each load is recorded (count, compute
  unit, `keep_model_cache`, path).
- **Functions.** Three functions on `float32` tensors whose inputs and outputs
  have the same byte size:
  - `main`: input `x`, output `y`; `y = x + x`.
  - `sub_ports`: reports inputs `{z_rhs, a_lhs}`, the reverse of the manifest
    order `{a_lhs, z_rhs}`; output `diff = a_lhs - z_rhs`.
  - `aux_mul`: inputs `{lhs, rhs}`, output `prod = lhs * rhs`.

  Any other name fails with `Function not found: <name>`.
- **Buffers.** Follow the header contract. Owned storage is 64-byte-aligned
  host memory and reports storage kind 1. It is thread-safe: a run or clear
  reserves it, and CPU locks, runs and clears overlapping that reservation fail.
- **Runs.** Bind buffers by port name and record the names and
  `use_borrowed_io` of the last run.
- **Observations.** `FakeRuntimeState` (guarded by `mu`) holds load and destroy
  counts, the last arguments, and current and peak concurrent loads.
- **Load gate.** A test can make loads block until it notifies a gate, so it
  can observe a load in progress and prove that concurrent requests share one
  load. The wait times out after 10 seconds, so a test that forgets to notify
  fails instead of hanging.

## Design decisions and invariants

- **Never link with the real wrapper.** Both define the same `extern "C"`
  symbols; a binary links exactly one of them.
- **Reversed port order on purpose.** `sub_ports` proves that the dispatch
  layer binds ports in manifest order, not in the order CoreAI reports.
- **Process-wide state.** The state is a leaked singleton shared by all
  threads. Tests call `ResetRuntimeState()` first and hold `mu` while
  accessing fields.
- **`alwayslink`.** Only `dispatch_api_cc` references the ABI symbols, so the
  library must be force-linked.
- **Export only the LiteRT entry point.** The test dispatch library links absl,
  LiteRT internals and the fake statically. Those symbols must stay local:
  exported copies interpose with the copies already loaded in the test process
  (for example by the Python LiteRT extension), which AddressSanitizer reports
  as an ODR violation when LiteRT `dlopen`s the library. Do not build it as a
  plain `cc_binary(linkshared = True)`, which exports everything.
  `fake_dispatch_lib_test` enforces this.

## Extending

- When a function is added to the C ABI, implement it here, record what tests
  need in `FakeRuntimeState`, and reset the new fields in
  `ResetRuntimeState()`.
- To add a fake function, extend the function table in
  `fake_coreai_runtime.cc` and document it in the header.
- Keep the fake's dtype table in sync with `MapElementType` in
  `dispatch/coreai_tensor_buffer.cc`.

## Testing

The fake is used by these tests, which run on Linux and macOS:

```shell
bazel test //litert/vendors/apple_coreai/dispatch:dispatch_api_apple_coreai_test \
  //litert/vendors/apple_coreai/tools:lcai_dispatch_model_e2e_test
```

The test dispatch library is loaded by the Python AOT test
(`//litert/python/aot/vendors/apple_coreai:apple_coreai_backend_test`), which
also runs under `--config=asan`. `fake_dispatch_lib_test` checks its exported
symbols:

```shell
bazel test //litert/vendors/apple_coreai/dispatch/testing:fake_dispatch_lib_test
```

## Related

- [dispatch design](../DESIGN.md), [Apple CoreAI vendor design](../../DESIGN.md),
  [tools design](../../tools/DESIGN.md)
