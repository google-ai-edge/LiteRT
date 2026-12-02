# tools: design

<!-- disableFinding(LINK_RELATIVE_G3DOC) -->

This directory turns compiled CoreAI `.aimodel` bundles into LCAI containers,
and LCAI containers into runnable LiteRT models. It also holds the Python
libraries every LCAI producer shares: the only LCAI writer and the only reader
of a bundle's port contract.

## Where it fits

```mermaid
flowchart LR
  sdk["CoreAI SDK: .aimodel"] --> manifest["aimodel_manifest.py"]
  manifest --> writer["lcai_writer.py"]
  sdk --> writer
  writer --> lcai[".lcai container"]
  lcai --> builder["lcai_dispatch_model.cc / lcai_to_tflite"]
  builder --> tflite[".tflite with DISPATCH_OP"]
  tflite --> dispatch["dispatch/ runtime"]
```

`aimodel_to_lcai` and `lcai_to_tflite` turn any `.aimodel` into a model laid
out the way an AOT compiler for Apple CoreAI would produce it, so the runtime
sees the same contract either way. A compiler that targets this runtime calls
the same Python libraries, so the two cannot disagree about ports or bytes.
For usage, see the [README](README.md).

## Layout

| File | Role |
|---|---|
| `lcai_writer.py` | The LCAI writer, its data classes, and a validating reader. |
| `lcai_writer_test.py` | Layout, determinism, and every writer and reader rejection. |
| `aimodel_manifest.py` | Reads a bundle's port contract from the public CoreAI SDK summary. |
| `aimodel_manifest_test.py` | Manifests of SDK-built bundles, rejections, element-type table. |
| `aimodel_test_util.py` | Test-only: builds small `.aimodel` bundles with the CoreAI SDK. |
| `aimodel_to_lcai.py` | CLI: `.aimodel` to `.lcai`; prints the port contract. |
| `aimodel_device_compiler.py` | `SOC_PLATFORMS` and `compile_for_device`: runs `coreai-build compile` for one Apple SoC on a Mac and verifies the `.aimodelc` it writes. |
| `fake_coreai_build.py` | Test-only: a fake `coreai-build` with Apple's output layout and failure modes. |
| `lcai_dispatch_model.{h,cc}` | `BuildDispatchModelFromLcai`: LCAI container to dispatch `.tflite`. |
| `lcai_dispatch_model_test.cc` | Layout and errors of built models. |
| `lcai_dispatch_model_e2e_test.cc` | Runs built models on the fake runtime; checks the element-type list. |
| `lcai_to_tflite.cc` | CLI: `.lcai` to `.tflite`; writes atomically. |
| `lcai_test_util.{h,cc}` | Test-only C++ container builder without validation, for malformed inputs. |
| `aimodel_to_tflite_test.py` | Both CLIs end to end. |
| `dispatch_element_types.txt` | Element types the runtime can bind; shared by Python and C++ tests. |
| `README.md` | User guide. |

## Key concepts and data flow

- **Port contract from the SDK.** `manifest_from_asset` loads the bundle with
  the CoreAI SDK and reads each function's inputs and outputs from its summary.
  Port types arrive as display strings such as `NDArray (Int8, 2 × 3)`
  (U+00D7 separator, `?` for a dynamic dimension). State handles are not
  listed among the ports, so the module queries a function's states
  separately to reject stateful functions; that call is dynamic because the
  method is missing from the SDK's type stub.
- **Writing.** The writer walks the bundle, rejects symlinks, special files and
  empty directories, validates paths and sorts them by UTF-8 bytes. It streams
  the manifest, padding and file contents in chunks, so the bundle never has
  to fit in memory. The in-memory variant parses its result back before
  returning it. The file variant writes a temporary file next to the output,
  parses it back, checks that the port contract round-trips, and renames it
  into place.
- **Building a model.** `BuildDispatchModelFromLcai` copies the container into
  an 8-byte-aligned buffer and parses it. For each function, in manifest
  order, it adds a subgraph and a signature named after the function, with one
  `DISPATCH_OP` that takes every input and produces every output. The
  container is stored once and shared by all ops, and serialization pads it
  to 8-byte alignment. The build stamp is `Apple` / `APPLE_SILICON`.

## Design decisions and invariants

- **Single sources of truth.** At run time the C++ reader in `utils/` is the
  authority; the Python reader mirrors its rules so tests need no native code.
- **Determinism.** Identical bundles produce identical containers, and
  identical containers produce byte-identical models.
- **Only bindable, static, stateless tensors.** The manifest reader accepts
  exactly the types listed in `dispatch_element_types.txt`. It rejects dynamic
  dimensions, `Int4` and `Int2` (no runtime binding), types without an LCAI
  counterpart (`BFloat16`, `Float64`, ...), non-tensor ports such as images,
  stateful functions, and unknown, duplicate or empty `--functions`
  selections.
- **TFLite limits enforced late.** The model builder accepts every LCAI element
  type, but rejects containers without functions, functions without outputs,
  ranks above `LITERT_TENSOR_MAX_RANK` and dimensions above `INT32_MAX`.
- **Outputs are all-or-nothing.** Both CLIs leave `--output` untouched on
  failure and exit with status 1.
- **Hosts.** The CoreAI SDK ships only Linux and macOS libraries and the LCAI
  reader needs POSIX, so the Python targets and the reader do not support
  Windows. Python executables use the [build_defs](../build_defs/DESIGN.md)
  macros so they also build on macOS.

## Extending

- **New bindable element type:** update `ELEMENT_TYPES` in
  `aimodel_manifest.py`, `dispatch_element_types.txt`, and the runtime (see
  [dispatch design](../dispatch/DESIGN.md)). `aimodel_manifest_test` and
  `lcai_dispatch_model_e2e_test` fail until all three agree.
- **New manifest field:** follow the [schema design](../schema/DESIGN.md).
  Here that means the writer's manifest builder, its reader and data classes,
  and `lcai_test_util.cc`.
- **New tool:** add a `coreai_py_binary` or `coreai_pytype_strict_binary`
  (Python) or a `cc_binary` (C++), keep the logic in a tested library, and
  document the tool in the [README](README.md).

## Testing

```shell
bazel test //litert/vendors/apple_coreai/tools/...
```

| Target | Covers |
|---|---|
| `:lcai_writer_test` | Container layout, determinism, writer and reader rejections. |
| `:aimodel_manifest_test` | SDK-built bundles (all types, ranks 0 to 8), rejections. |
| `:lcai_dispatch_model_test` | Dispatch model layout and errors. |
| `:lcai_dispatch_model_e2e_test` | Built models on the fake runtime via the static dispatch API. |
| `:aimodel_to_tflite_test` | `aimodel_to_lcai` and `lcai_to_tflite` end to end. |
| `:aimodel_device_compiler_test` | `coreai-build` arguments per SoC and output checks, with `fake_coreai_build`. |

All of them run on Linux and none uses the real CoreAI framework. To validate
on an Apple-silicon Mac with macOS 27 or later, follow the
[README](README.md).

## Related

- [README](README.md), [LCAI format](../schema/README.md)
- [schema design](../schema/DESIGN.md), [utils design](../utils/DESIGN.md),
  [dispatch design](../dispatch/DESIGN.md),
  [build_defs design](../build_defs/DESIGN.md),
  [Apple CoreAI vendor design](../DESIGN.md)
