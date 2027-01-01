# Apple CoreAI compiler core: design

<!-- disableFinding(LINK_RELATIVE_G3DOC) -->

`litert/python/aot/vendors/apple_coreai/core/` holds the Apple CoreAI
ahead-of-time compiler: `compiler.compile_model`, which turns a LiteRT model
into a LiteRT dispatch model whose dispatch ops carry an LCAI container, and
the modules it is built from (the only seam to the `coreai` Python SDK,
options, dtype/quantization/layout helpers, the operator registration contract
and the subgraph lowering).

## Where it fits

The compiler holds one Python LiteRT IR model (`litert/python/litert_model/`, a
view of the C++ `LiteRtModelT`) in process for the whole compilation.
Graph-level decisions are made on that IR before lowering, so lowering is a
stateless one-to-one walk over `subgraph.ops`. The AOT backend in the parent
directory (`apple_coreai_backend.py`, see [backend design](../DESIGN.md)) calls
`compile_model` in process and reports `CompileReport.partition_stats()`.

```mermaid
flowchart TD
  In[".tflite bytes, path or litert_model.Model"] --> Load["load_model + infer_shapes"]
  Load --> Pipe["pipeline.run_transforms: transforms/ default_transforms()"]
  Pipe --> Units["select_units + per-unit pre-checks"]
  Units --> Lower["lowering.lower_subgraph per unit (one module)"]
  Reg["ops/all_ops.default_registry()"] --> Lower
  Lower --> Asset["coreai_adapter.compile_to_asset: one .aimodel"]
  Asset --> Manifest["aimodel_manifest.manifest_from_asset + check_manifest"]
  Manifest --> Pack["lcai_writer.write_lcai_container"]
  Pack --> Outline["outline_to_dispatch_op + attach_asset per unit"]
  Outline --> Prune["prune unreferenced decomposition subgraphs"]
  Prune --> Out["serialize: dispatch model bytes + CompileReport"]
```

Operator translators live in `ops/` (see [ops design](ops/DESIGN.md)); each
family module exports a `REGISTRATIONS` mapping, and
`ops/all_ops.default_registry()` merges every family into the registry
`compile_model` uses when none is given. The IR passes live in `transforms/`
(see [transforms design](transforms/DESIGN.md)); `transforms/defaults.py`
defines the default pipeline: composite inlining, pattern rewrites, precision,
then layout. The
LCAI container format and the manifest reader live in
`litert/vendors/apple_coreai/schema/` and `litert/vendors/apple_coreai/tools/`.

## Layout

| File | Role |
|---|---|
| `compiler.py` | `compile_model`, `select_units`, `load_model`, `check_manifest`, `lcai_element_type`; `CompileUnit`, `CompileResult`, `CompileReport`, `SubgraphReport`; `UnsupportedPortError`, `ManifestMismatchError`. Test: `compiler_test.py`. |
| `pipeline.py` | The `Transform` signature `(model, options, registry) -> None` and `run_transforms`. Test: `pipeline_test.py`. |
| `lowering.py` | `LoweringContext`, `lower_subgraph`, `LoweredGraph`, `WarningLog`, and the lowering errors (`UnsupportedOpError`, `UnsupportedConfigurationError`, `QuantizedOperandError`). Test: `lowering_test.py`. |
| `registry.py` | `OpRegistration`, `LayoutClass`, `AxisRemap`, `op_name`, `build_registry`, and `STABLEHLO_COMPOSITE` option helpers. Test: `registry_test.py`. |
| `coreai_adapter.py` | The only module that imports `coreai`: facade re-export `ca`, SDK version pin, `ModuleScope`/`GraphHandle`, packed sub-byte constants, deterministic `compile_to_asset`, host-runtime helpers. Test: `coreai_adapter_test.py`. |
| `options.py` | `CompilerOptions`: validated, immutable configuration (precision, port dtype/layout, activation layout, layout planner, re-quantization, per-operator lowering choices). No SDK dependency. Test: `options_test.py`. |
| `dtypes.py` | `litert_model.ElementType` / NumPy / CoreAI dtype tables, sub-byte packing, constant decoding and materialization. Test: `dtypes_test.py`. |
| `quantization.py` | Affine and block-wise parameters from IR tensors and the `dequantize`/`quantize` lowerings. Test: `quantization_test.py`. |
| `layout.py` | Rank-four `Layout` (`NHWC`, `NCHW`) and permutation math. Test: `layout_test.py`. |
| `fused_activation.py` | TFLite fused activations on floating values. Test: `fused_activation_test.py`. |
| `composites.py` | `#coreai.composite_declaration` text and the per-module `CompositeCache`. Test: `composites_test.py`. |
| `ops/` | Operator translators, one module per family, each exporting `REGISTRATIONS`. See [ops design](ops/DESIGN.md). |
| `transforms/` | In-place IR passes (composite inlining, pattern rewrites, precision, layout) and `default_transforms()`. See [transforms design](transforms/DESIGN.md). |
| `testing/` | Test-only model builder and compile-and-run harness. See [testing design](testing/DESIGN.md). |

## Key concepts and data flow

### The "CoreAI-lowering-ready" IR contract

`lower_subgraph` accepts a subgraph only when shapes are inferred and every
port is static; precision, re-quantization and layout changes are explicit IR
operators (`CAST`, `QUANTIZE`/`DEQUANTIZE`, `TRANSPOSE`); and quantized integer
tensors only reach registrations marked `natively_quantized`. In return every
IR tensor maps to exactly one CoreAI `Value` with the tensor's shape and
element type. The one exception: `INT2` constants with at least 1024 elements
are emitted as `si4` (`dtypes.constant_storage_type`). The default transforms
produce this form; because their output may no longer be valid TFLite (e.g.
NCHW spatial operators), shapes are never re-inferred after them, and the
rewritten IR is never executed by the TFLite runtime.

### Options that drive the passes

`CompilerOptions` separates computation (`precision`, `requantize`,
`lowerings`), the public interface (`io_dtype`, `io_layout`) and source
declarations (`source_*_layout`, NHWC unless declared). `activation_layout`
defaults to `NCHW`, letting the layout pass extend the NCHW regions of spatial
operators (planned by `layout_planner`, `COST` by default); `PRESERVE` or
`NHWC` keep non-spatial operators in source order. Under `precision=FP16`,
re-quantization is effectively `BOUNDARY` (`effective_requantize`).

### `compile_model`

`compile_model(model, *, options, registry=None, work_dir, signatures=None,
subgraph_indices=None, transforms=None, soc_model=None)` (a `None` registry
means `all_ops.default_registry()`):

1. Loads the model (bytes, a path, or an `ir.Model`, which is transformed in
   place and consumed by serialization), runs `infer_shapes()` and then the
   transforms: `None` runs `defaults.default_transforms()` (composite
   inlining, pattern rewrites, precision, then layout), `()` runs none, and
   any other sequence runs as given.
2. Selects the compile units (`select_units`). The unit is the subgraph: by
   default every subgraph a signature exposes (once, however many signatures
   expose it), or the main subgraph of a model without signatures; the
   loader's placeholder signature is ignored. `signatures` and
   `subgraph_indices` are mutually exclusive selectors, and selecting a
   `STABLEHLO_COMPOSITE` decomposition subgraph is an error.
3. Pre-checks *every* unit before compiling anything (`_check_unit`):
   registered operators, static port shapes, port element types the dispatch
   runtime can bind (`BINDABLE_ELEMENT_TYPES`, from
   `aimodel_manifest.ELEMENT_TYPES`), no rank-0 `BOOL` inputs, and valid LCAI
   names. The result is the expected `LcaiFunction` per unit.
4. Opens one module, reserves all function names, and lowers every unit into a
   public graph with one shared `CompositeCache` and `WarningLog`; compiles the
   module into `work_dir/model.aimodel`.
5. Reads the port contract back from the bundle
   (`aimodel_manifest.manifest_from_asset`, shared with the `aimodel_to_lcai`
   tool) and compares it with the expected one (`check_manifest`).
6. Packs the bundle into one LCAI container, registers it as a model buffer,
   outlines each unit to a dispatch op (`subgraph.outline_to_dispatch_op()`)
   whose asset is the container under the unit's function name, prunes the
   decomposition subgraphs nothing references any more (see below), stamps
   the model `Apple`/`APPLE_SILICON`, and serializes with 8-byte bytecode
   alignment.
   With `soc_model` (an Apple SoC), the host is checked before step 1, and
   after step 5 the bundle is compiled for that SoC
   (`aimodel_device_compiler.compile_for_device` with `options.compute_unit`);
   the container holds the `.aimodelc`, and the stamp is `Apple`/`<soc_model>`.

This is the layout the dispatch runtime expects from the AOT plugin flow:
function name equals asset name, and ports are bound by order.
`CompileResult` holds the model bytes, the report and the `.aimodel` path.
`CompileReport` carries one `SubgraphReport` per unit (operator counts and the
port contract), the warnings, the build stamp, the container size and the
composite count; `partition_stats()` converts it to the AOT framework's
`PartitionStats` (`litert/python/aot/core/aot_types.py`), and `summary()`
renders it as text.

### Naming

Naming depends on the model alone. A function is named by its signature key
when exactly one signature exposes the subgraph, otherwise by the subgraph name
or `subgraph_<index>`; clashing names get `_<subgraph index>` appended until
unique. Ports take names from the single exposing signature (matched by
tensor), else the tensor name, else `input_<i>`/`output_<i>`; a repeated output
name becomes `<name>_<position>` (then `_<n>`). This is the rule
`outline_to_dispatch_op` applies to the placeholder signature, so the
function's ports and the compiled model's signature agree.

### `STABLEHLO_COMPOSITE` operators

Two different things are called composites here. A TFLite
`STABLEHLO_COMPOSITE` operator names a decomposition subgraph of the source
model; its registry key is `STABLEHLO_COMPOSITE:<name>`. A CoreAI composite is
a private graph with a `#coreai.composite_declaration` attribute, created by
`composites.CompositeCache` through `LoweringContext.composite`. The composite
inlining pass (`transforms/composites.py`) inlines the decomposition of every
`STABLEHLO_COMPOSITE` that has no registration, whose lowering choice is
`decomposition`, or (for `odml.rms_norm`) whose decomposition is not the plain
RMSNorm form. Registered ones reach a translator in `ops/composite.py`; by
default `odml.rms_norm` becomes a CoreAI `rms_norm` composite. Its
alternatives are a `LOWERING_CHOICES` entry keyed by the registry key
(`composite`, `primitive`, `decomposition`).

Decomposition subgraphs are never compile units. The compiler collects them
before the transforms and again after them, because a transform may add
composites with decomposition subgraphs of their own (the pattern pass folds
unfused RMSNorm and expanded LayerNorm chains into `odml.rms_norm`). After
outlining, it removes them with `ir.Model.prune_unreachable_subgraphs`, but only
when every subgraph that call would remove is a decomposition subgraph (a unit
selected by index, or a subgraph left out of the compilation, must survive);
otherwise they are kept, dead but harmless. `SubgraphReport.subgraph_index`
refers to the output model, after pruning.

### Lowering a unit

`lower_subgraph` raises `UnsupportedOpError` listing every unregistered
operator before emitting anything, then lowers each operator in order: it
checks `parameter_inputs` are constant, rejects quantized operands unless
`natively_quantized`, runs the translator under a debug location
`graph_name:op.index + 1`, applies the fused activation unless
`handles_fused_activation`, and binds each result after checking its dtype and
shape against the IR. A failed graph is removed from the module. Translators
use `LoweringContext` to fetch operands, read host constants
(`required_constant`), invoke CoreAI composites (`composite(..., key=...)`) and
report compromises (`warn_once`).

### Registration traits

`OpRegistration` pairs a translator with the traits IR passes rely on:
`layout_class` (`OPAQUE` default, `AGNOSTIC`, `AXIS`, `SPATIAL`),
`parameter_inputs`, `data_inputs`, `axis_remap`, `precision_sensitive_inputs`,
`narrowable_inputs` (must not overlap `parameter_inputs`),
`handles_fused_activation` and `natively_quantized`. The registry key
(`registry.op_name`) is the custom code for `CUSTOM`,
`STABLEHLO_COMPOSITE:<name>` for named composites, else the built-in name.

## Design decisions and invariants

- **Whole-unit offload, all or nothing.** There is no partitioning: a unit is
  compiled completely or the compilation fails, and all units are checked
  before anything is compiled.
- **One module, one bundle, one container.** All units share one CoreAI module
  (and composite graphs), one `.aimodel` and one LCAI container referenced by
  every dispatch op. Function names are reserved before lowering so composite
  helpers are renamed around them.
- **Trust but verify the bundle.** The port contract is read back from the
  compiled asset and must equal the IR's; a difference is a
  `ManifestMismatchError` (an internal error), not a user error.
- **Deterministic output.** `compile_to_asset` clears the asset's creation
  timestamp and sorts its metadata keys, and naming depends only on the model,
  so identical inputs give byte-identical dispatch models.
- **`pipeline` breaks a cycle.** The compiler, the test harness and the passes
  share `Transform` and `run_transforms` from `pipeline.py` instead of
  importing each other.
- **One SDK seam.** Only `coreai_adapter.py` imports `coreai` (including private
  modules); any SDK other than `SUPPORTED_SDK_VERSION` fails at import.
  `options.py` stays SDK-free so a plugin can validate options without loading
  the SDK.
- **Lowering is stateless and 1:1.** Translators never cast, dequantize or
  transpose behind the IR's back; mismatches are errors. A graph whose body
  failed is discarded, because a graph without outputs would make the SDK's
  exit-time rewrite fail and mask the real error.
- **Selection-matrix rewrites need finite inputs.** A rewrite that replaces
  data movement with a `{0, 1}` matrix multiply (pattern P10, the float16
  one-hot `EMBEDDING_LOOKUP`) is exact only for finite values (`0 * inf` is
  `NaN`), so P10 matches only matmul-fed chains and the lookup checks its table.
- **Explicit registry.** Operator modules export `REGISTRATIONS`;
  `build_registry` rejects duplicates and returns a read-only mapping. Unknown
  operators default to `LayoutClass.OPAQUE`.

## Extending

- **Add an operator lowering.** Write a translator that returns exactly the IR
  output types, add it to the `REGISTRATIONS` mapping of the matching family
  module in `ops/` with the traits IR passes need (a new family module must
  also be listed in `ops/all_ops.py`), and test it with
  `testing/op_test_harness.py`. Raise `UnsupportedConfigurationError` for
  valid TFLite configurations you cannot lower. A dedicated lowering for a
  `STABLEHLO_COMPOSITE` is registered under `STABLEHLO_COMPOSITE:<name>`;
  without one, the composite is inlined. The
  [ops design](ops/DESIGN.md) describes the shared translator helpers.
- **Add an IR pass.** Implement a `pipeline.Transform` in `transforms/` that
  rewrites the model in place into lowering-ready form, consulting
  registration traits rather than operator names where possible. Add it to
  `transforms/defaults.py` if every compilation needs it; the order there
  matters (see [transforms design](transforms/DESIGN.md)).
- **Add a compiler option.** Add the field to `CompilerOptions`, register enum
  fields in `_FIELD_ENUMS`, validate in `__post_init__`, keep the module
  SDK-free. Per-operator alternatives go in `LOWERING_CHOICES` (first is the
  default).
- **Use a new SDK feature.** Wrap it in `coreai_adapter.py`; upgrading the SDK
  means re-verifying every seam and bumping `SUPPORTED_SDK_VERSION`.

## Testing

Every module has a `pytype_strict_contrib_test` (the
`coreai_pytype_strict_contrib_test` macro from
`litert/vendors/apple_coreai/build_defs/macos_py.bzl`, which also builds on
macOS). Tests compile real CoreAI assets and run them on the SDK's CPU runtime;
SDK-dependent tests are incompatible with Windows. `compiler_test` (4 shards,
`litert/test` model data) covers naming, selection, determinism, pre-check
failures, the manifest check, the default pipeline and registry, and
decomposition-subgraph pruning (including composites added by transforms);
end-to-end cases run the dispatch model through
`testing/op_test_harness.py`.

```sh
bazel test //litert/python/aot/vendors/apple_coreai/core:all
bazel test //litert/python/aot/vendors/apple_coreai/core:compiler_test
```

## Related

- [Apple CoreAI AOT backend design](../DESIGN.md).
- [Operator lowerings design](ops/DESIGN.md).
- [IR transforms design](transforms/DESIGN.md).
- [Test support design](testing/DESIGN.md).
- Python LiteRT IR: `litert/python/litert_model/`.
- LCAI container schema: [schema
  README](../../../../../vendors/apple_coreai/schema/README.md).
- Apple CoreAI tools: [tools
  README](../../../../../vendors/apple_coreai/tools/README.md).
- Agent skills: `../_agents/skills/` (start with `apple-coreai`).
