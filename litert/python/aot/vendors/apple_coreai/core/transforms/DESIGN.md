# IR transforms (`core/transforms`): design

<!-- disableFinding(LINK_RELATIVE_G3DOC) -->

`core/transforms` holds the LiteRT IR passes of the Apple CoreAI compiler.
They run between shape inference and lowering and rewrite the model in place
into the "CoreAI-lowering-ready" form: quantization, float16 precision, and
NCHW layout become explicit IR operators. That way the operator translators in
`core/ops` stay stateless and 1:1.

Paths written as `core/...` are relative to
`litert/python/aot/vendors/apple_coreai/`.

## Where it fits

```mermaid
flowchart LR
  load["compiler: load + infer_shapes"] --> composite["composite_pass"]
  composite --> pattern["pattern_pass"]
  pattern --> precision["precision_pass"]
  precision --> layout["layout_pass"]
  layout --> lower["lowering.lower_subgraph + core/ops"]
```

A transform is a `pipeline.Transform`, `transform(model, options, registry) ->
None` (`core/pipeline.py`). Passes read the registry's operator traits
(`core/registry.py`) instead of hard-coding operator lists.
`compiler.compile_model(..., transforms=None)` runs
`defaults.default_transforms()`, and `transforms=()` runs none. The
composite and pattern passes re-infer shapes after they rewrite, which is
safe because both run before the precision and layout passes. Nothing
re-infers shapes after the layout pass, because NCHW spatial operators are
not valid TFLite.

## Layout

| File | Role |
|---|---|
| `defaults.py` | `default_transforms()`: the compiler's pass order. |
| `composites.py` | `composite_pass`: inlines `STABLEHLO_COMPOSITE` decomposition subgraphs where required. |
| `patterns.py` | `pattern_pass`: algebraic and structural rewrites P1–P10. |
| `precision.py` | `precision_pass`: explicit (de)quantization, float16, integer narrowing. |
| `layout.py` | `layout_pass` and the planner `plan_layouts`: spatial operators to NCHW with explicit `TRANSPOSE`s. |
| `axis_remap.py` | `BUILTIN_REMAPS`: how each built-in `AXIS` operator follows a layout permutation. |
| `ir_utils.py` | IR editing helpers shared by the passes. |
| `test_util.py` | Test-only: `TRAITS`, `make_registry`, structural inspection helpers. |
| `*_test.py` | Structural tests per module; `defaults_test.py` and `numerics_test.py` compile and run. |

## Key concepts and data flow

### Pass order

`default_transforms()` returns `(composites.composite_pass,
patterns.pattern_pass, precision.precision_pass, layout.layout_pass)`. The
order matters:

- Inlined composites expose their operators to the later passes.
- Pattern rewrites collapse multi-op expansions before precision and layout
  decisions are made.
- The layout pass relies on quantized weights already being explicitly
  dequantized, so it can permute them at their constant.
- The precision pass never has to understand NCHW operators.

Every pass iterates `ir_utils.compute_subgraphs(model)`, which skips the
subgraphs that `STABLEHLO_COMPOSITE` operators validly reference as
decompositions. A reference must be in range and must not point at the
composite's own subgraph. The compiler refuses to compile a decomposition
subgraph as a unit. After outlining, it removes the decomposition subgraphs
that nothing references any more, provided no other subgraph would be lost.

### Composite pass (`composites.py`)

For each `STABLEHLO_COMPOSITE` operator in a compute subgraph,
`_inline_decision` keeps it for dedicated lowering or inlines its
decomposition subgraph in place. It inlines when:

1. `options.lowerings[name] == "decomposition"`;
2. the composite is unregistered (`registry.lookup(...) is None`); or
3. it is `odml.rms_norm` with a non-standard body. This also issues a
   `LoweringWarning`.

The standard RMSNorm check (`_is_supported_rms_norm_decomposition`) is
structural. The output must be a `MUL` tree of exactly `x`,
`RSQRT(MEAN(square(x), last axis) [+ eps])`, and `scale`, with constant
all-ones factors ignored. `RESHAPE`, `CAST`, and `DEQUANTIZE` may sit along
the way. A composite without a valid decomposition index is left in place,
so lowering reports it as unsupported.

`inline_composite` clones the decomposition's operators and tensors into the
caller at the composite's position. Cloned tensors are named
`<first output name>/<tensor name>`, block-wise quantization parameters are
cloned too, and the composite's outputs are rewired to the clones. Composites
exposed by inlining are handled in the next round, for up to
`MAX_INLINE_DEPTH` (8) rounds. Anything still pending after that (deep
nesting or cyclic references) stays in place with a `LoweringWarning`. If
anything was inlined, the pass calls `model.infer_shapes()`, so a
decomposition shared by differently shaped call sites gets correct shapes.

### Pattern pass (`patterns.py`)

The pattern rewrites are numbered P1–P10 in the code. These numbers are
unrelated to the precision invariants P1–P4 below.

| Rewrite | From | To |
|---|---|---|
| P1 | `ONE_HOT` → [`SELECT_V2` out-of-bounds mask] → `FULLY_CONNECTED` | `EMBEDDING_LOOKUP` on the transposed table, plus zero/NaN masking. |
| P2 | Integer floor-division expansion (`DIV` + `SIGN`/`LESS` + `FLOOR_MOD` + `SELECT`) | One `FLOOR_DIV`. |
| P3 | `CAST(BOOL → INT32/INT64)` → `TILE` → `CAST(→ BOOL)` along singleton axes | `BROADCAST_TO` on `BOOL`. |
| P4 | `NOT_EQUAL` → `LOGICAL_NOT` | `EQUAL`. |
| P5 | Nested single-use same-axis `CONCATENATION`s | One flat `CONCATENATION`. |
| P6 | `TRANSPOSE` after a single-root `SLICE` → elementwise → `CONCATENATION` DAG (e.g. RoPE) | The transpose hoisted upstream when side inputs broadcast without data movement. |
| P7 | Rank-3 `[B, S, C]` `GELU` → [`MUL`] next to `FULLY_CONNECTED`/`BATCH_MATMUL` | Rank-4 `[B, C, 1, S]`, so ANE does not wrap the chain in transposes. Only under `activation_layout=NCHW` and a non-`GREEDY` planner. |
| P8 | Unfused last-axis RMSNorm (`x * RSQRT(MEAN(square(x)) + eps) [* scale]`, plus `SUM`-scaled variants) and expanded `SQUARED_DIFFERENCE`-based last-axis LayerNorm (centered `SUB`, affine `x * inv -/+ mean * inv`, fused-gamma `x * s - mean * s`, and `keep_dims=False` reductions that drop only singleton axes alongside the last axis) | `STABLEHLO_COMPOSITE` `odml.rms_norm` (preceded by `MEAN(axis=-1, keep_dims=True) → SUB` for expanded LayerNorm, reusing the existing `MEAN` when already `keep_dims=True` or still live). Only when it is registered and not configured for `decomposition`. |
| P9 | `[PAD]` → block `RESHAPE` → K window `SLICE`s → `CONCATENATION(axis=1)` | Direct window `SLICE`s on `[1, T, ...]` concatenated along axis 0. |
| P10 | [`TRANSPOSE` → `RESHAPE` → `TRANSPOSE` →] `PAD`/`PADV2`(0) → `RESHAPE` → `SLICE` → `RESHAPE` (Conformer relative-position skew shift) fed by a `BATCH_MATMUL` or `FULLY_CONNECTED` through a few `RESHAPE`, `TRANSPOSE`, `CAST`, `DEQUANTIZE`, or `ADD`/`MUL` ops with a finite constant | `RESHAPE` → `FULLY_CONNECTED` with a `{0, 1}` selection matrix → `RESHAPE`, avoiding `ANECCompileOffline` `memref.transpose` errors. Only when `FULLY_CONNECTED` is registered and a slab's input (`Q * R`) and output (`Q * K`) columns are within `_MAX_REL_SHIFT_COLS`. |

Per compute subgraph, `pattern_pass` runs P1–P5, P9, and P10 operator by
operator, with dead-code elimination after each rewrite family, then P8, P6,
and P7.
It calls `model.infer_shapes()` if anything changed. P8 appends a small
decomposition subgraph for each new composite, so shape inference
understands it. The compiler collects decomposition subgraphs again after
the transforms, so it prunes these too. The rewrites guard on structure:
single internal use, static shapes, no fused activation, constant operands.
They exist to avoid ANE compiler and `MPSGraph` failure modes, such as
transposes around multi-op `GELU` chains, batch-splitting `RESHAPE`s, and
float32 variance-cone fallbacks.

P10 is a matrix multiply, not data movement: one non-finite value in a
`[Q, R]` slab makes the whole slab `NaN` (`0 * inf`), hence the matmul-source
rule. The selection matrix grows as `L^4` with the sequence length, so the
column cap limits P10 to short sequences; longer chains keep their ops. Chains
with the same geometry and element type in a subgraph share one matrix.

### Precision pass (`precision.py`)

`precision_pass` establishes these invariants in every compute subgraph:

- **P1, quantized activations.** A non-constant quantized tensor is consumed
  only by `natively_quantized` registrations, by `DEQUANTIZE`, or by
  `STORAGE_CONSUMERS` (`CAST`, `BITCAST`, which read raw storage). Any other
  producer of a quantized result now produces float32. What follows depends on
  `options.effective_requantize`:
  - `RequantizePolicy.PER_OP`: a `QUANTIZE` back to the original tensor
    follows the producer, and consumers read it through `DEQUANTIZE`. This
    emulates TFLite's per-operator rounding.
  - `RequantizePolicy.BOUNDARY` (always in effect under `Precision.FP16`):
    consumers read the float tensor directly. `QUANTIZE` appears only where
    storage is needed: graph outputs, `DEQUANTIZE`, and raw-storage consumers.

  Graph ports keep their declared dtype. Source `QUANTIZE`/`DEQUANTIZE` ops are
  kept.
- **P2, compressed constants.** Each quantized constant (per-tensor,
  per-channel, or block-wise; `INT8`, `INT4`, `INT2`, ...) consumed by a float
  operator gets one shared explicit `DEQUANTIZE`. Nothing is dequantized
  offline.
- **P3, float16** (`Precision.FP16` only). Float32 activations become float16
  and float32 constants are re-encoded as float16. Finite constants outside the
  float16 range are clamped and reported with a `PrecisionWarning`. Explicit
  `CAST`s sit at every float16/float32 boundary, including float32 ports when
  `io_dtype=PRESERVE`. `protected_ops` selects the operators that stay
  float32, based on `precision_sensitive_inputs`:

  | Case | Seed | Protected |
  |---|---|---|
  | P3a, angle cone | `SIN`, `COS`, any other sensitive operator | The operator plus the producer cone over `CONE_OPERATORS` (`CAST`, `RESHAPE`, `MUL`, `CONCATENATION`), at most `MAX_CONE_DEPTH` deep. |
  | P3b, variance cone | `RSQRT` of a statistic | The `RSQRT`, the statistic arithmetic, the `MEAN`/`SUM` reductions, and the squared terms. Only when float16 is unsafe: a `SUM`, a `keep_dims` `MEAN`, or a `MEAN` that reduces at least `MIN_FLOAT32_REDUCTION` (256) elements. |
  | P3c, forward cone | Protected reductions and `RSQRT`s | The `MUL`/`DIV`/`SUB`/`ADD` ops that apply the statistic (`_ForwardNormCone`), so a LayerNorm or RMSNorm costs two `CAST`s. |
  | P3d | `L2_NORMALIZATION` | Only the operator. |
  | P3e | `SUM`/`MEAN` | Not protected by themselves. A constant-scaled `SUM` is rewritten into a `MEAN` with the scale multiplied by N (`_rewrite_scaled_sum`). |

- **P4, narrowing** (`Precision.FP16` only). `INT32`/`INT64` constants that
  fit `int16` and are used only at `narrowable_inputs` positions become
  `INT16`.

Under FP16, the pass also bypasses redundant float → `QUANTIZE` →
`DEQUANTIZE` → float staircases and moves preamble conversions next to their
consumers. In subgraphs that combine sub-byte quantized weights with quantized
activations, under `requantize=PER_OP`, it keeps the bypassed saturation bounds
as floating `MAXIMUM`/`MINIMUM` clamps. `strip_internal_activation_qdq(model)`
offers the staircase bypass on its own. The pass is idempotent.

### Layout pass (`layout.py`)

`layout_pass` establishes L1–L6:

- **L1.** Every `SPATIAL` operator consumes and produces rank-four NCHW
  tensors.
- **L2.** Spatial weights are in the CoreAI layout given by `SPATIAL_SPECS`.
  `CONV_2D` filters go `[O, KH, KW, I] → [O, I, KH, KW]`. `DEPTHWISE_CONV_2D`
  filters go `[1, KH, KW, C*M] → [C*M, 1, KH, KW]`. `TRANSPOSE_CONV` filters
  go `[O, KH, KW, I] → [I, O, KH, KW]`, and its output-shape vector is
  reordered to NCHW. A weight behind `DEQUANTIZE`/`CAST` is permuted at its
  constant, with the per-channel `quantized_dimension` remapped. Block-wise
  quantized and runtime weights get an explicit `TRANSPOSE` instead.
- **L3.** Layout changes are TFLite `TRANSPOSE`s with constant permutations
  `[0, 3, 1, 2]` or `[0, 2, 3, 1]`. Ports keep `CompilerOptions.public_layout`.
- **L4.** `AXIS` operators inside NCHW regions have their axes remapped.
- **L5.** `OPAQUE` and unregistered operators see source-layout tensors only.
- **L6.** Fused activations and other options are left untouched.

The planner (`_Planner`, exposed as `plan_layouts` → `LayoutPlan`, with
`describe()` for diagnostics) classifies each operator by its `LayoutClass`:

| Class | Decision |
|---|---|
| `SPATIAL` | Always NCHW. Raises `LayoutError` unless its data operands and results are rank-four, declared NHWC, and not block-wise quantized. |
| `AGNOSTIC` | Feasible when its data operands (non-parameter inputs by default) are rank four, or lower rank and broadcasting. |
| `AXIS` | Feasible when `axis_remap.remap_for` finds a remap whose `check` passes. Lower-rank results from `dropped_axes` get an axis-order-restoring `TRANSPOSE`. |
| `OPAQUE`, unregistered, or all-constant inputs | Keep source order. |

`activation_layout=NCHW` (the default) lets feasible
operators join NCHW regions. `layout_planner=COST` (default) converts a
region of rank-four-connected operators when it borders the target layout and
converting does not increase the predicted number of `TRANSPOSE`s.
`GREEDY` converts every feasible operator. `PRESERVE` and `NHWC` keep
non-spatial operators in source order, giving one `TRANSPOSE` pair per spatial
island. The cost counts exactly what `_Rewriter` emits. Foldable constants
(`is_foldable`: a constant, or a `DEQUANTIZE`/`CAST` chain from one, not
block-wise) are permuted offline, and broadcasts that move only size-one axes
become `RESHAPE`s; both are free.

Converted and created operators carry `MARKER` in their custom options
(`is_layout_ready`). A subgraph that already has tagged operators is skipped,
which makes the pass idempotent. The tags never reach a serialized model,
because the compiler outlines every lowered subgraph into a dispatch operator.

### Axis remaps (`axis_remap.py`)

With `perm` such that NCHW axis `i` is source axis `perm[i]`, an axis `a`
maps to `perm.index(a)`, and a per-axis vector `v` becomes
`[v[perm[i]] for i in range(4)]`. `BUILTIN_REMAPS` covers `CONCATENATION` and
`GATHER` (the `axis` option); `SUM`, `MEAN`, and `REDUCE_*` (axes constant);
`ARG_MAX`, `ARG_MIN`, `REVERSE_V2`, `CUMSUM`, `SPLIT`, and `SPLIT_V` (axis
constant); `PAD`, `PADV2`, and `MIRROR_PAD` (padding rows); `SLICE`, `TILE`,
and `STRIDED_SLICE` (vectors and masks). `remap_for` prefers a registration's
`axis_remap` override. A non-constant parameter or an unsupported feature
makes `check` fail, and the operator becomes a boundary.

### `ir_utils`

| Helper | Use |
|---|---|
| `insert_op`, `insertion_index` | Insert right after the producer of the first input (or at the start of the subgraph). |
| `add_tensor_like`, `derived_name` | New tensors named `<name>/<suffix>`. |
| `add_constant`, `encode_array`, `constant_array` | Constants, with sub-byte types packed and unpacked. |
| `reencode_constant`, `replace_constant_input`, `remove_if_dead` | Replace constants with fresh ones, never in place, and remove dead conversion chains. |
| `constant_chain`, `is_constant_derived` | Constant provenance through `CONVERSION_OPS` (`DEQUANTIZE`, `CAST`). |
| `is_float`, `is_quantized`, `rank`, `shape`, `preserves_linear_order` | Predicates. |
| `decomposition_subgraph_indices`, `compute_subgraphs` | Separate composite decompositions from compute subgraphs (also used by the compiler). |

## Design decisions and invariants

- **Decisions are explicit IR.** Lowering keeps no layout or precision state,
  so each translator can be tested alone and each pass checked structurally.
- **Traits, not operator lists.** Passes ask the registry. An unregistered
  operator is `OPAQUE` and never protected or narrowed.
- **Weights stay compressed.** Quantized constants keep their storage behind
  one shared `DEQUANTIZE`. The layout pass permutes the constant itself and
  remaps the per-channel axis. Block-wise blocks cannot be permuted, so those
  weights get a runtime `TRANSPOSE`.
- **Raw-storage readers are not dequantized.** `CAST` and `BITCAST` read
  stored integers. They never get a `DEQUANTIZE`, so lowering rejects them
  with a precise error rather than silently changing their meaning.
- **Minimal float32.** On ANE, float32 regions next to rank-reducing
  reductions break partitioning, so variance cones are protected only when
  float16 is unsafe. `(1,)`-shaped `RSQRT`s stay float16.
- **Rewrites before decisions.** Pattern rewrites run before the precision
  and layout passes, so the cones, regions, and transposes those passes plan
  apply to the collapsed form. For example, a folded RMSNorm lowers as one
  composite instead of needing a float32 variance cone.
- **Composites lower natively or decompose.** A registered composite such
  as `odml.rms_norm` reaches its dedicated translator. Everything else is
  inlined before precision and layout decisions, so those passes and the
  primitive translators see ordinary operators.
- **Shared constants are never edited.** Passes create fresh constants and
  drop dead ones with `remove_if_dead`. New operators always precede the
  consumers they are rewired to.
- **Idempotence.** The precision pass is idempotent by construction. The
  layout pass uses `MARKER`. `defaults_test` checks the whole pipeline.

## Extending

To add a pass:

1. Write `my_pass(model, options, registry) -> None` in a new module. Iterate
   `ir_utils.compute_subgraphs(model)` and edit with `ir_utils`. Nothing
   re-infers shapes after the passes. A pass placed before the precision pass
   may call `model.infer_shapes()` itself, as the composite and pattern passes
   do.
2. If the pass needs per-operator knowledge, add a trait to
   `OpRegistration` in `core/registry.py` and declare it in the `core/ops`
   modules, rather than listing operator codes.
3. Insert the pass in `defaults.default_transforms()` at the right position.
   Update `defaults_test.test_order`.
4. Add a `BUILD` library and test target, plus structural tests with
   `test_util.make_registry()`.

To support a new `AXIS` built-in, add it to `BUILTIN_REMAPS`. A custom
operator sets `OpRegistration.axis_remap` instead. A spatial operator with
weights or NHWC shape vectors needs a `SPATIAL_SPECS` entry.

## Testing

Structural tests build models with `core/testing/tflite_model_builder`, run
one pass with `test_util.make_registry()` (every translator is
`must_not_lower`), and inspect the IR (`structure`, `fingerprint`,
`perm_of`). `numerics_test` compiles transformed NHWC/quantized models on the
CoreAI host runtime and compares them with a NumPy reference of the original
semantics. It uses the real `core/ops` translators, plus small NCHW-only
spatial translators defined in the test.

| Target | Covers |
|---|---|
| `//litert/python/aot/vendors/apple_coreai/core/transforms:composites_test` | Inline decisions, `odml.rms_norm` body checks, nesting, depth limit, re-inference, idempotence. |
| `//litert/python/aot/vendors/apple_coreai/core/transforms:patterns_test` | Each of P1–P10 (rewrite plus numerics, and the cases left alone), idempotence, decomposition subgraphs skipped. |
| `//litert/python/aot/vendors/apple_coreai/core/transforms:precision_test` | P1–P4, cones, QAT clamps, idempotence. |
| `//litert/python/aot/vendors/apple_coreai/core/transforms:layout_test` | Planner decisions, rewrites, port layouts, `MARKER` tags. |
| `//litert/python/aot/vendors/apple_coreai/core/transforms:axis_remap_test` | Every built-in remap. |
| `//litert/python/aot/vendors/apple_coreai/core/transforms:ir_utils_test` | Editing helpers. |
| `//litert/python/aot/vendors/apple_coreai/core/transforms:defaults_test` | Order, composite inlining plus pattern rewrites in the pipeline, quantized convolution end to end, idempotence. |
| `//litert/python/aot/vendors/apple_coreai/core/transforms:numerics_test` | Compile-and-run numerics (4 shards). |

```sh
bazel test //litert/python/aot/vendors/apple_coreai/core/transforms:all
```

Tests need the CoreAI Python SDK and are marked incompatible with Windows.

## Related

- [Apple CoreAI AOT backend design](../../DESIGN.md)
- [Core compiler design](../DESIGN.md)
- [Operator lowerings design](../ops/DESIGN.md)
- [Test support design](../testing/DESIGN.md)
- Agent skills: `litert/python/aot/vendors/apple_coreai/_agents/skills/`
  (`apple-coreai-ir-transforms` for working on these passes,
  `apple-coreai-optimize` for precision, layout, and composite choices).
