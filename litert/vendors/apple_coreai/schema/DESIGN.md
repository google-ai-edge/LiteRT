# schema: design

<!-- disableFinding(LINK_RELATIVE_G3DOC) -->

This directory owns the LCAI (LiteRT CoreAI) container format: the FlatBuffers
schema for the manifest, and the [README](README.md) that specifies the byte
layout, validation rules and compatibility policy. Every LCAI writer and reader
follows it.

## Where it fits

```mermaid
flowchart LR
  fbs["lcai_manifest.fbs"] --> cc[":lcai_manifest_schema (C++)"]
  fbs --> py[":lcai_manifest_schema_py (Python)"]
  py --> writer["tools/ lcai_writer.py, aimodel_manifest.py"]
  cc --> reader["utils/ lcai_extraction_util"]
  cc --> dispatch["dispatch/"]
  cc --> builder["tools/ lcai_dispatch_model"]
```

The schema is the contract between the producers in `tools/` (and any AOT
compiler that uses them) and the consumers in `utils/` and `dispatch/`.

## Layout

| File | Role |
|---|---|
| `lcai_manifest.fbs` | Source of truth for the manifest. Identifier `"LCAI"`, extension `lcai`. |
| `README.md` | Format spec: layout, path rules, port contract, limits, versioning, example. |
| `BUILD` | C++ (`:lcai_manifest_schema`) and Python (`:lcai_manifest_schema_py`) bindings. |

Generated bindings are not checked in; depend on the two build targets.

## Key concepts and data flow

- **Byte layout.** A 4-byte size prefix and the FlatBuffer manifest, padding up
  to `data_offset`, then the raw contents of every file at 8-byte-aligned
  offsets.
- **Only the manifest is a FlatBuffer.** File contents are addressed with
  64-bit offsets outside it, so containers are not bound by the 2 GiB
  FlatBuffers limit, and readers verify only the manifest no matter how large
  the weights are.
- **`files`.** One entry (path, offset, size) per regular file of the bundle.
  Paths are relative and cannot escape the bundle or collide; the README has
  the exact rules. Writers sort entries by path so identical bundles produce
  identical containers.
- **`functions` (port contract).** A function's name equals the dispatch op's
  `name` option. Its `j`-th input or output describes the port bound to the
  op's `j`-th input or output tensor: name, static shape (empty for a scalar)
  and element type.
- **Element types** reuse TFLite's `TensorType` values, limited to the types
  the compiler can expose as ports.
- **Limits.** At most 65536 files, 4096 functions, and 4096 inputs and 4096
  outputs per function; names and path components at most 255 bytes.

## Design decisions and invariants

- **Minimal format.** No compression, checksums or metadata beyond what
  restoring the files needs. File contents are stored verbatim so they could
  be used in place; integrity is left to the enclosing model.
- **8-byte alignment** of the container base, `data_offset` and every file
  offset keeps the manifest's scalars naturally aligned for FlatBuffers. The
  reader rejects a misaligned base address instead of copying the payload.
- **`version` is always written** (`ForceDefaults`), even though it equals the
  default `1`, so readers never have to guess an old writer's intent.
- **Versioning.** The identifier and size-prefixed layout never change.
  Compatible changes append optional fields and keep `version` at 1;
  `functions` was added this way, and containers without it declare no
  functions. Incompatible changes bump `version`. Readers reject unknown
  versions with `kLiteRtStatusErrorIncompatibleByteCodeVersion` and structural
  errors with `kLiteRtStatusErrorInvalidArgument`.
- **Tolerated slack.** Readers ignore bytes between the manifest and
  `data_offset` and after the last file. The writer in `tools/` pads with
  zeros.
- **Stateless only.** The schema carries no model state. A future revision
  that needs it should add optional fields to `LcaiFunction` or `LcaiPort`.

## Extending

To add a field:

1. Append it as the last field of its table in `lcai_manifest.fbs`; never
   reorder or remove fields. Decide whether old readers can ignore it or it
   needs a `version` bump.
2. Document it in `README.md`: field table, rules, limits and versioning.
3. Update the writer and Python reader in `tools/lcai_writer.py`, the C++
   reader in `utils/` (including its limits), and the test container builder
   `tools/lcai_test_util.cc`.
4. Add rejection tests on both sides (`tools/lcai_writer_test.py`,
   `utils/lcai_extraction_util_test.cc`).

A new element type must use the `TensorType` value of the same type. Both
readers take their list of known types from the generated enum, so they accept
it automatically. Whether the runtime can *bind* it is a separate decision
(see [dispatch design](../dispatch/DESIGN.md)).

## Testing

The schema has no tests of its own. These tests exercise it, all on Linux:

- `//litert/vendors/apple_coreai/utils:lcai_extraction_util_test`
- `//litert/vendors/apple_coreai/tools:lcai_writer_test`
- `//litert/vendors/apple_coreai/tools:lcai_dispatch_model_test`
- `//litert/vendors/apple_coreai/dispatch:dispatch_api_apple_coreai_test`

## Related

- [LCAI format (README)](README.md)
- [Apple CoreAI vendor design](../DESIGN.md), [utils design](../utils/DESIGN.md),
  [tools design](../tools/DESIGN.md), [dispatch design](../dispatch/DESIGN.md)
