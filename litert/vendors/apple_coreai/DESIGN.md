# Apple CoreAI vendor: design

This directory is the LiteRT runtime side of the Apple CoreAI backend. It
defines how a compiled CoreAI `.aimodel` bundle is carried inside a `.tflite`
model (the LCAI container), and how LiteRT reads it back and runs it through
CoreAI behind the standard dispatch API.

## Where it fits

An ahead-of-time (AOT) compiler for Apple CoreAI turns subgraphs of a `.tflite`
model into an `.aimodel` bundle, packs the bundle into an LCAI container, and
replaces each compiled subgraph with a `DISPATCH_OP` whose bytecode is that
container. The compiler lives elsewhere but uses the LCAI writer and
port-contract reader in `tools/`. The tools can also build the same kind of
model from any `.aimodel` made with the CoreAI SDK.

```mermaid
flowchart LR
  aimodel[".aimodel bundle"] --> writer["tools/ lcai_writer.py + aimodel_manifest.py"]
  writer --> lcai["LCAI container (schema/)"]
  lcai --> tflite[".tflite with DISPATCH_OP bytecode"]
  tflite --> runtime["LiteRT runtime"]
  runtime --> dispatch["dispatch/ libLiteRtDispatch_AppleCoreAI"]
  dispatch --> utils["utils/ ExtractedAiModel"]
  utils --> disk["main.aimodel on disk"]
  dispatch --> swift["dispatch/ Swift wrapper"]
  swift --> coreai["CoreAI framework"]
```

At run time:

1. LiteRT loads the dispatch library and creates one invocation context per
   `DISPATCH_OP`. The op's options name the function and locate the bytecode
   in the model file.
2. The reader in `utils/` validates the container in memory, then writes the
   bundle to `<dir>/litert_coreai_XXXXXX/main.aimodel/`.
3. The dispatch library loads that directory with CoreAI through a small C ABI
   implemented in Swift, and binds the op's tensors to the function's ports by
   position, using the port contract stored in the container.
4. Each `LiteRtInvoke` runs the function synchronously, without copies when
   possible.

## Layout

| Directory | Role |
|---|---|
| `schema/` | LCAI manifest schema, format spec (`README.md`), C++ and Python bindings. |
| `utils/` | C++ LCAI reader and extractor (`ExtractedAiModel`). |
| `dispatch/` | The dispatch library: C++ dispatch API and the Swift wrapper over CoreAI. |
| `dispatch/testing/` | Fake CoreAI runtime so the C++ layer runs on Linux. |
| `tools/` | Python LCAI writer and port-contract reader, `.aimodel` to `.tflite` tools. |
| `build_defs/` | Python test and binary macros that also build on macOS. |

## Key concepts and data flow

- **LCAI container.** A size-prefixed FlatBuffer manifest followed by the raw
  contents of every file in the bundle, 8-byte aligned. Offsets are relative
  to the container, not the `.tflite` file. See the
  [schema README](schema/README.md).
- **Port contract.** For each function, the manifest lists the name, static
  shape and element type of every input and output, in the dispatch op's
  operand order. CoreAI does not keep TFLite's operand order, so the runtime
  binds by this contract and only cross-checks names and counts with CoreAI.
- **One writer, two readers.** `tools/lcai_writer.py` is the only writer and
  has a Python reader for tests; the C++ reader in `utils/` is used in
  production. Both enforce the same rules.
- **Element types.** `tools/dispatch_element_types.txt` lists the types the
  runtime can bind, and tests check both the Python and C++ sides against it.

## Design decisions and invariants

- **Container instead of a directory.** CoreAI loads bundles from a directory,
  but dispatch bytecode is one read-only byte range. The container has no
  compression or checksums, so reading it is a plain copy and integrity is left
  to the enclosing `.tflite`.
- **Validate before writing.** A malformed container never creates files, and
  extraction never overwrites or follows existing entries.
- **Kept caches are checked.** With `keep_model_cache`, a directory named by
  the payload's SHA-256 is reused only if it is private to the current user
  and complete; see the [utils design](utils/DESIGN.md).
- **Alignment.** A `.tflite` writer must place the container at an
  8-byte-aligned offset; the reader rejects a misaligned one rather than
  copying it.
- **Platform split.** Only the Swift wrapper links CoreAI; everything else is
  portable C++ and Python, built and tested on Linux. The dispatch dylib needs
  macOS 27.0 or later.
- **Stateless only.** The manifest reader and the Swift wrapper both reject
  stateful functions.

## Extending

- Format changes start in `schema/`, then go to the writer and both readers.
  Follow the versioning rules in the schema README.
- A new bindable element type touches the dispatch library, the Swift wrapper,
  the fake runtime and `tools/` together; see the
  [dispatch design](dispatch/DESIGN.md).
- A new runtime option is declared in
  `litert/c/options/litert_apple_coreai_options.h` and read when the dispatch
  device context is created.

## Testing

All tests run on Linux; none uses the real CoreAI framework:

```shell
bazel test //litert/vendors/apple_coreai/...
```

To validate on an Apple-silicon Mac with macOS 27 or later, build
`//litert/vendors/apple_coreai/dispatch:libLiteRtDispatch_AppleCoreAI_dylib`
and run a model as described in the [tools README](tools/README.md).

## Related

- [schema design](schema/DESIGN.md), [utils design](utils/DESIGN.md),
  [dispatch design](dispatch/DESIGN.md),
  [dispatch testing design](dispatch/testing/DESIGN.md),
  [tools design](tools/DESIGN.md), [build_defs design](build_defs/DESIGN.md)
- [LCAI format](schema/README.md), [LCAI tools](tools/README.md)
- Agent skills for this backend live in
  `litert/python/aot/vendors/apple_coreai/_agents/skills/`.
