# Apple CoreAI compiler test support: design

<!-- disableFinding(LINK_RELATIVE_G3DOC) -->

`litert/python/aot/vendors/apple_coreai/core/testing/` holds test-only helpers
for the Apple CoreAI compiler: an in-memory `.tflite` model builder and a
compile-and-run harness that executes compiled models on the CoreAI host
runtime. Operator tests and compiler integration tests build on these; nothing
here ships in production binaries (the package is `testonly`).

## Where it fits

Tests start from the same input real users have, a `.tflite` flatbuffer, and
end with numbers computed by the CoreAI runtime, so they check numerics rather
than IR structure. The harness offers two paths:

```mermaid
flowchart LR
  Builder["tflite_model_builder.ModelBuilder"] -->|".tflite bytes"| A["compile_model (one subgraph)"]
  Builder -->|".tflite bytes"| B["compile_dispatch_model (full compiler)"]
  A --> Asset[".aimodel"]
  Asset --> RunA["run_graph"]
  B --> Dispatch["dispatch model bytes"]
  Dispatch --> Extract["extract_dispatch_model: LCAI -> .aimodel"]
  Extract --> RunB["run_dispatch_model"]
  RunA --> CPU["CoreAI CPU runtime"]
  RunB --> CPU
```

- `compile_model` (operator tests) lowers one subgraph directly, so errors
  surface straight from the lowering and any subgraph can be lowered.
- `compile_dispatch_model` (end-to-end tests) runs `compiler.compile_model` and
  restores the `.aimodel` from the LCAI container embedded in the serialized
  dispatch model.

## Layout

| File | Role |
|---|---|
| `tflite_model_builder.py` | `ModelBuilder` (single- or multi-subgraph models), plus `quantization()` and `stablehlo_composite_options()` helpers and the `ABSENT` input marker. Test: `tflite_model_builder_test.py`. |
| `op_test_harness.py` | `compile_model`/`run_graph`, `compile_dispatch_model`/`extract_dispatch_model`/`run_dispatch_model`, `CompiledGraph`, `DispatchModel`, tolerances and `assert_arrays_close`, and the `OpTestCase` base class. Test: `op_test_harness_test.py`. |

## Key concepts and data flow

### `ModelBuilder`

Builds a TFLite flatbuffer the way the TFLite converter lays it out: buffer 0
is empty and every constant owns one buffer; operator codes carry both
`builtinCode` and `deprecatedBuiltinCode` (saturated at
`PLACEHOLDER_FOR_GREATER_OP_CODES`) and are shared per `(built-in, custom code,
version)`; `INT4`/`INT2` constants are given as `int8` arrays and stored
bit-packed.

Tensors are appended in call order and addressed by the indices the `add_*`
methods return (`add_tensor`, `add_input`, `add_output`, `add_constant`,
`mark_input`, `mark_output`). `add_operator` takes a built-in name or value (any
other string becomes a custom code), options from the `BuiltinOptions` or
`BuiltinOptions2` unions, raw custom options, and `ABSENT` (-1) for absent
optional inputs. `add_subgraph` returns a builder for an extra subgraph (e.g. a
`STABLEHLO_COMPOSITE` decomposition) sharing the buffer and opcode tables.
Element types are `litert_model.ElementType` members.

Models leave the builder as `.tflite` bytes (`to_bytes`) or as a loaded
`ir.Model` (`build`). An optional `signature_key` adds a signature over the
main subgraph's ports, named by their tensor names.

### Operator path: `compile_model` and `run_graph`

`compile_model(model, registry, directory, *, options, transforms,
infer_shapes, subgraph_index, graph_name, input_names, output_names)` mirrors
the compiler up to the asset: `compiler.load_model` (bytes, a path or an
`ir.Model`, which is modified in place), `infer_shapes()`,
`pipeline.run_transforms` with exactly the given transforms, `lower_subgraph`
into a fresh module, and `compile_to_asset` to `directory/model.aimodel`. Port
names default to the tensor names (unnamed ports need explicit names).
`CompiledGraph` carries the asset path, the `LoweredGraph`, the module text
(for structural assertions) and the warnings.

`run_graph(compiled, inputs)` takes inputs by name or position, checks names,
dtypes and shapes, and runs the graph with `coreai_adapter.run_asset`.

### End-to-end path: dispatch models

- `compile_dispatch_model(model, registry, directory, *, options, transforms,
  **kwargs)` runs `compiler.compile_model` in `directory/work` (forwarding
  `signatures` and `subgraph_indices`) and restores the bundle to
  `directory/restored.aimodel`. Unlike `compile_model`, it runs the
  compiler's default transforms (the precision and layout passes) when
  `transforms` is `None`, the default; `()` runs none.
- `extract_dispatch_model(model_bytes, destination)` finds every dispatch op,
  requires that they all reference one bytecode range (the compiler emits one
  shared container), slices the container out of the model bytes and extracts
  it with `lcai_writer.extract_lcai_container`.
- `DispatchModel` records the model bytes, subgraph index to function name,
  the container and its offset, the restored bundle path, the compiler's
  report, and `functions` (the port contract parsed from the container).
- `run_dispatch_model(dispatch_model, calls)` validates each call's function
  name, input names, shapes and dtypes against the container's port contract,
  then runs all functions with one runtime load
  (`coreai_adapter.run_asset_functions`).

Because the bundle is restored from the serialized model rather than taken
from the compiler's work directory, these tests check what a runtime would
actually receive.

### Tolerances

| Constant | `rtol` | `atol` | Use |
|---|---|---|---|
| `FLOAT32_TOLERANCE` | 1e-5 | 1e-6 | Values computed in float32. |
| `FLOAT16_TOLERANCE` | 5e-3 | 5e-3 | Values computed in float16. |
| `EXACT` | 0 | 0 | Integer and boolean results. |
| `QUANTIZED_TOLERANCE` | 0 | 1 | Re-quantized integers: one quantization step. |

`tolerance_for(options, dtype)` judges floating outputs by the precision they
were *computed* in: under `Precision.FP16` even a float32 port gets
`FLOAT16_TOLERANCE`. `assert_arrays_close` requires equal shapes and dtype
kinds (integer widths may differ), compares booleans exactly, integers with
`atol` only, and floats in float64.

### `OpTestCase`

A `googletest.TestCase` base that gives every compilation its own temporary
directory: `compile_model`, `compile_and_run`, `compile_dispatch_model`,
`assert_outputs_close` (expected names must match the outputs exactly; default
tolerance per output dtype) and `assert_lowering_fails` (returns the
exception).

## Design decisions and invariants

- **Start from `.tflite` bytes.** Tests go through the LiteRT loader like user
  models do, so they see the converter's conventions (buffer 0, deprecated
  opcodes, packed sub-byte data, dropped absent inputs). Only trailing absent
  inputs can be told apart by position, because the loader drops them.
- **Share the compiler's entry points.** `ModelSource`, `Transform`,
  `ASSET_NAME` and `load_model` are the compiler's and pipeline's own, so the
  harness cannot drift from the compiler.
- **Explicit transforms for operator tests.** `compile_model` runs exactly the
  transforms it is given, so an operator test controls which IR passes shape
  its input (pass `transforms.defaults.default_transforms()` to check numerics
  after the precision and layout passes). `compile_dispatch_model`
  defaults to the compiler's pipeline, because end-to-end tests should see
  what users get.
- **Real numerics.** Every path compiles a real asset and executes it on the
  SDK's CPU runtime.
- **Tolerance by compute precision.** Defaults follow
  `CompilerOptions.fp16_activation`, not the port dtype.

## Extending

- **Write an operator test.** Subclass `OpTestCase` (and
  `parameterized.TestCase`), build the model with `ModelBuilder`, call
  `compile_and_run`, and compare with a NumPy reference via
  `assert_outputs_close`. Use `assert_lowering_fails` for rejected
  configurations.
- **Write a compiler test.** Use `compile_dispatch_model` and
  `run_dispatch_model`, and assert on `DispatchModel.report` and `functions`.
- **Need a new model feature?** Add it to `ModelBuilder` the way the converter
  writes it, and cover it in `tflite_model_builder_test.py`.

## Testing

```sh
bazel test //litert/python/aot/vendors/apple_coreai/core/testing:tflite_model_builder_test
bazel test //litert/python/aot/vendors/apple_coreai/core/testing:op_test_harness_test
```

`tflite_model_builder_test` checks the converter layout, shared opcodes,
constant dtypes, multi-subgraph and `STABLEHLO_COMPOSITE` models, and error
cases. `op_test_harness_test` covers both paths, including a dispatch model
compiled end to end, call validation, and the assertion helpers. Both need the
CoreAI SDK and are incompatible with Windows.

## Related

- [Compiler core design](../DESIGN.md).
- [Apple CoreAI AOT backend design](../../DESIGN.md).
- [IR transforms design](../transforms/DESIGN.md).
- LCAI container tools: [tools
  README](../../../../../../vendors/apple_coreai/tools/README.md).
