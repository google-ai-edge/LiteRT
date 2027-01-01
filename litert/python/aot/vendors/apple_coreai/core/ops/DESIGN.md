# Operator lowerings (`core/ops`): design

<!-- disableFinding(LINK_RELATIVE_G3DOC) -->

`core/ops` holds the TFLite operator translators of the Apple CoreAI
ahead-of-time compiler, one module per operator family. Each module exports
`REGISTRATIONS`, a mapping from TFLite operator name to
`registry.OpRegistration`: a translator plus the traits that the IR passes
running before lowering rely on.

Paths written as `core/...` are relative to
`litert/python/aot/vendors/apple_coreai/`.

## Where it fits

```mermaid
flowchart LR
  model["LiteRT IR model (shapes inferred)"] --> passes["core/transforms: composites, patterns, precision, layout"]
  passes --> lower["core/lowering.py: lower_subgraph"]
  registry["all_ops.default_registry()"] --> lower
  lower --> ops["core/ops translators"]
  ops --> graph["CoreAI graph in a module scope"]
```

`core/compiler.py` loads the model, infers shapes, runs the IR passes of
`core/transforms` (by default composite inlining, pattern rewrites, the
precision pass, then the layout pass; see the
[transforms design](../transforms/DESIGN.md)), and lowers each selected
subgraph with `lowering.lower_subgraph`, which walks the operators in order
and calls the translator registered for each one. There is
no import-time registration. `all_ops.FAMILIES` maps each module name to its
`REGISTRATIONS`, and `all_ops.default_registry()` merges them once with
`registry.build_registry`. `compiler.compile_model` uses that registry when
`registry` is `None`. Tests and callers can pass a smaller registry.

## Layout

| File | Role |
|---|---|
| `common.py` | Helpers shared by every translator: validation, constants, casts, integer widening, `register`. |
| `elementwise.py` | Binary arithmetic, activations, unary math, `CAST`, comparisons, logical ops, selections, `SOFTMAX`, `L2_NORMALIZATION`. |
| `shape.py` | Operators that move, reshape, gather, or combine elements. |
| `reduce.py` | Reductions, `ARG_MAX`, and `TOPK_V2`. |
| `quant.py` | `QUANTIZE` and `DEQUANTIZE`, the only operators that see quantized tensors. |
| `conv.py` | `CONV_2D`, `DEPTHWISE_CONV_2D`, `TRANSPOSE_CONV` (NCHW). |
| `linalg.py` | `FULLY_CONNECTED`, `BATCH_MATMUL`. |
| `pool_resize.py` | `MAX_POOL_2D`, `AVERAGE_POOL_2D`, `RESIZE_BILINEAR`, `RESIZE_NEAREST_NEIGHBOR` (NCHW). |
| `composite.py` | `STABLEHLO_COMPOSITE:odml.rms_norm`. |
| `space_depth.py` | `SPACE_TO_DEPTH`, `DEPTH_TO_SPACE` (NCHW). |
| `all_ops.py` | `FAMILIES` and `default_registry()`: every operator of this package. |
| `spatial.py` | Helpers for NCHW translators: `Window`, TFLite `SAME`/`VALID` padding (`axis_padding`, `window_padding`, `pad_hw`), `valid_counts`, `check_output`. |
| `test_util.py` | Test-only: the registry and passes the spatial and linear-algebra tests compile with, plus NumPy NHWC references. |
| `*_test.py` | One compile-and-run test per module; `common_test.py` unit-tests the helpers. |
| `BUILD` | One library and one test target per module. |

## Key concepts and data flow

### Translator contract

A translator is `translate(ctx: lowering.LoweringContext, op: ir.Op)`, and it
returns one CoreAI `Value` or a sequence with one value per operator output.
The IR it receives is "CoreAI-lowering-ready": shapes are inferred, and
layout, precision, and re-quantization decisions are already explicit IR
operators. Translators are therefore stateless and 1:1. They emit exactly the
computation the operator describes, in the element types the IR declares, and
never cast, dequantize, or transpose on their own.

`lowering._lower_op` runs each operator in this order:

1. Every present `parameter_inputs` operand must be a constant tensor
   (`ValueError` otherwise).
2. Unless the registration is `natively_quantized`, any quantized integer
   operand or result that is not a parameter raises
   `lowering.QuantizedOperandError`.
3. The translator runs inside an op-location scope, so the CoreAI operations
   it emits can be traced back to IR operator `op.index`.
4. If the operator has a fused activation and the registration does not
   declare `handles_fused_activation`, the activation is applied to every
   result (`core/fused_activation.py`).
5. `LoweringContext.bind` checks each result against the IR tensor's element
   type and shape (dynamic IR dimensions are not compared), then records it.

`lower_subgraph` raises `UnsupportedOpError` before it emits anything when any
operator has no registration. The error lists every unsupported operator in
the subgraph.

`LoweringContext` gives translators CoreAI values (`operand(op, i)`,
`optional_operand`, `value(tensor)`; a constant is materialized once, then
shared, in the element type `dtypes.constant_storage_type` picks), read-only
host arrays (`constant`, `required_constant(op, i, purpose)`), `options`
(including `options.lowering(name)`), named composites from the module-wide
cache (`composite(name, operands, body, key=...)`, see `core/composites.py`),
and `warn_once(operator, reason, message)`.

### `common` helpers

| Group | Helpers |
|---|---|
| Diagnostics | `describe`, `type_name`, `shape`, `rank` |
| Type tests | `is_floating`, `is_integer`, `is_bool`, `is_quantized_storage`, `INDEX_TYPES` |
| Validation | `check_inputs(ctx, op, min, max)`, `single_output`, `require_same_type`, `require_type`, `reject_activation`, `normalize_axis` |
| Host constants | `constant_vector` (flat `int64`), `constant_scalar` |
| Emitted values | `scalar_like`, `int32_vector`, `uint32_vector`, `reshape` (skips no-ops), `cast_to` |
| Integer width | `widest_integer_type`, `widened` (lossless widening of narrowed operands) |
| Options | `options_of` (an empty object when the options table is absent) |
| Registration | `register(translator, *, layout_class, ...)`: keyword-only traits |

`common` also re-exports `UnsupportedConfigurationError`, the error to raise
for a valid TFLite configuration that this compiler does not lower. Malformed
operators raise `ValueError`.

### Registration traits

| Trait | Meaning | Read by |
|---|---|---|
| `layout_class` | `OPAQUE` (default; operands stay in source order), `AGNOSTIC` (elementwise), `AXIS` (correct once axis attributes or constants are remapped), `SPATIAL` (computes in NCHW). | Layout pass |
| `parameter_inputs` | Operands that must be constant (axes, shapes, paddings). | Lowering (checked), precision pass (keeps their storage dtype) |
| `narrowable_inputs` | Integer operands the translator accepts at any width. Under `Precision.FP16`, `INT32`/`INT64` constants that fit `int16` and are used only at such positions become `INT16`. Must not overlap `parameter_inputs`. | Precision pass; translator uses `widened` |
| `natively_quantized` | The translator consumes and produces quantized storage itself, so no `DEQUANTIZE`/`QUANTIZE` is inserted around it. | Lowering, precision pass |
| `handles_fused_activation` | The translator applies (or rejects) the fused activation itself. | Lowering |
| `precision_sensitive_inputs` | Floating operands whose precision matters under `Precision.FP16`. The operator and its operand's cone stay float32. | Precision pass |
| `data_inputs`, `axis_remap` | Overrides for the layout pass's defaults. No module here sets them. | Layout pass |

### Operator coverage

`elementwise.py` (40 operators). The `_agnostic` helper registers most of them
as `AGNOSTIC`.

| Operators | Traits / notes |
|---|---|
| `ADD`, `SUB`, `MUL`, `DIV`, `SQUARED_DIFFERENCE`, `MAXIMUM`, `MINIMUM`, `FLOOR_DIV`, `FLOOR_MOD` | Floating or integer, `narrowable_inputs=(0, 1)`. A fused activation on integer results is rejected. |
| `POW`, `RELU`, `RELU_0_TO_1`, `LEAKY_RELU`, `ELU`, `LOGISTIC`, `TANH`, `GELU`, `HARD_SWISH`, `EXP`, `LOG`, `SQRT` | Floating only (FLOAT32 or FLOAT16). |
| `RSQRT`, `SIN`, `COS` | Floating only, `precision_sensitive_inputs=(0,)`. |
| `ABS`, `SIGN`; `CAST` | Floating or signed integer; `CAST` between plain types (float-to-int truncates). |
| `EQUAL`, `NOT_EQUAL`, `GREATER`, `LESS`, `GREATER_EQUAL`, `LESS_EQUAL` | `BOOL` result, `narrowable_inputs=(0, 1)`. |
| `LOGICAL_AND`, `LOGICAL_OR`, `LOGICAL_NOT` | `BOOL` only. |
| `SELECT_V2` / `SELECT` | `AGNOSTIC` / `OPAQUE`, both `narrowable_inputs=(1, 2)`. |
| `SOFTMAX`, `L2_NORMALIZATION` | `OPAQUE`. `L2_NORMALIZATION` also `handles_fused_activation` and `precision_sensitive_inputs=(0,)`. |

`shape.py` (16 operators):

| Operators | Class | Parameters / notes |
|---|---|---|
| `SLICE`, `PAD`, `PADV2`, `REVERSE_V2`, `CUMSUM`, `TILE`, `CONCATENATION` | `AXIS` | `SLICE (1, 2)` (simplifies non-native rank > 4 slices to rank ≤ 4; see below), `PAD (1,)`, `PADV2 (1, 2)`, `REVERSE_V2`/`CUMSUM`/`TILE (1,)`. |
| `TRANSPOSE` | `OPAQUE` | `(1,)`, `natively_quantized`; simplifies non-quantized non-native rank > 4 transposes to rank ≤ 4 (or pure reshape). |
| `RESHAPE`, `PACK`, `UNPACK` | `OPAQUE` | The `RESHAPE` target comes from a constant operand, then `new_shape`, then the output shape. |
| `BROADCAST_TO`, `ONE_HOT` | `OPAQUE` | `(1,)`. |
| `GATHER_ND`, `EMBEDDING_LOOKUP`, `DYNAMIC_UPDATE_SLICE` | `OPAQUE` | Index operands are narrowable: `(1,)`, `(0,)`, `(2,)`. |

`reduce.py` (9 operators): `SUM`, `MEAN`, `REDUCE_MAX`, `REDUCE_MIN`,
`REDUCE_PROD`, `REDUCE_ALL`, `REDUCE_ANY`, `ARG_MAX`, and `TOPK_V2`. All declare
`parameter_inputs=(1,)`. `TOPK_V2` is `OPAQUE`; the remaining 8 are `AXIS`.
`SUM` and `MEAN` declare `precision_sensitive_inputs=(0,)`.

`quant.py` (2 operators): `QUANTIZE` and `DEQUANTIZE`. Both are `AGNOSTIC`
and `natively_quantized`.

`conv.py` (3), `pool_resize.py` (4), `space_depth.py` (2), and `linalg.py`
(2):

| Operators | Class | Notes |
|---|---|---|
| `CONV_2D`, `DEPTHWISE_CONV_2D` | `SPATIAL` | Filters `[O, I, KH, KW]` (`groups = C_in / I`) and `[C * M, 1, KH, KW]` (`groups = C_in`). Filter and bias are ordinary operands. |
| `TRANSPOSE_CONV` | `SPATIAL` | `parameter_inputs=(0,)` (`output_shape`, in `[N, C, H, W]` order); data is input 2; filter `[I, O, KH, KW]`. |
| `MAX_POOL_2D`, `AVERAGE_POOL_2D` | `SPATIAL` | `SAME` windows padded with `-inf` for max; average excludes padding. |
| `RESIZE_BILINEAR`, `RESIZE_NEAREST_NEIGHBOR` | `SPATIAL` | `parameter_inputs=(1,)` (size). |
| `SPACE_TO_DEPTH`, `DEPTH_TO_SPACE` | `SPATIAL` | TFLite "DCR" channel packing: block channel `(by * b + bx) * C + c`. |
| `FULLY_CONNECTED`, `BATCH_MATMUL` | `OPAQUE` | Floating only. `keep_num_dims`, `adj_x`/`adj_y`, broadcast batch dimensions. Shuffled weights formats are rejected. |

`SPATIAL` translators assume the layout pass ran: NCHW activations and CoreAI
weight layouts, with no transposes of their own.

`composite.py` (1): `STABLEHLO_COMPOSITE:odml.rms_norm`, `OPAQUE`. The
registry key of a named `STABLEHLO_COMPOSITE` operator is
`registry.COMPOSITE_PREFIX` + its name (`registry.op_name`). The translator
computes `x * rsqrt(mean(x * x, last axis) + eps) * scale` in float32,
casting a FLOAT16 `x` in and out. It reads `epsilon` from the FlexBuffers
composite attributes (`registry.composite_attributes`; default `1e-6`; must
be finite and positive; other attributes are rejected). `scale` must match
the last dimension of `x`, with unit leading dimensions. Besides converter
output, the pattern pass in `core/transforms` folds unfused last-axis RMSNorm
and expanded LayerNorm chains into this composite when it is registered and not
configured for `decomposition`.

The default registry holds 79 operators.

### Quantized operands

- Quantized integer tensors (an integer type with quantization parameters)
  reach only `natively_quantized` registrations: `QUANTIZE`, `DEQUANTIZE`, and
  `TRANSPOSE`. Constant parameter operands, which are read on the host, are
  exempt. Every other operator sees floating or plain integer tensors, and the
  precision pass expresses quantized arithmetic with explicit
  `DEQUANTIZE` → op → `QUANTIZE`.
- `DEQUANTIZE` accepts per-tensor, per-channel, and block-wise parameters on
  `INT8`/`UINT8`/`INT16`/`INT32`/`INT4`/`INT2` storage. It converts a floating
  input directly and rejects a plain integer one (use `CAST`). `QUANTIZE`
  takes a floating input, or re-quantizes a quantized one through float32.
- `TRANSPOSE` moves quantized storage only when input and output carry the
  same parameters, with per-channel parameters following the permutation.
  Anything else must be an explicit `QUANTIZE`.

### Alternative lowerings

`CompilerOptions.lowerings` (`options.LOWERING_CHOICES`; the first choice is
the default) selects:

- `HARD_SWISH=composite|primitive`: the cached `hard_sigmoid` composite, or
  inline arithmetic.
- `SOFTMAX=guarded|primitive`: `guarded` appends `maximum(y, 0.0)` (an exact
  identity on softmax output) to block buggy `MPSGraph` SDPA fusion on macOS
  27.2.1 / Xcode 27.2; `primitive` emits bare `softmax`.
- `DEQUANTIZE=dequantize|blockwise_shift_scale`.
- `AVERAGE_POOL_2D=primitive|composite`: the composite wraps the computation
  in the `avg_pool_2d` composite (`AVG_POOL_2D_COMPOSITE`).
- `DEPTH_TO_SPACE=primitive|composite`: the composite is `pixel_shuffle`
  (`PIXEL_SHUFFLE_COMPOSITE`, PyTorch's "CRD" packing).
- `FULLY_CONNECTED=matmul|conv` and `BATCH_MATMUL=matmul|conv`:
  `broadcasting_batch_matmul`, or a 1x1 `conv2d` over `[rows, K, 1, 1]`.
- `EMBEDDING_LOOKUP=auto|gather|one_hot`: `gather_nd`, or float16 one-hot
  `batch_matmul`s (see below); `auto` picks one-hot only under its cost gate.
- `STABLEHLO_COMPOSITE:odml.rms_norm=composite|primitive|decomposition`:
  - `composite`: the CoreAI `rms_norm` composite, with ports `input` and
    `scale` and attributes `axes=-1` and `eps`.
  - `primitive`: the same body inline.
  - `decomposition`: `core/transforms` inlines the decomposition subgraph
    before lowering. The translator rejects an operator that still reaches it
    with this choice.

## Design decisions and invariants

- **Decisions live in the IR, not in translators.** Translators only check
  types (`require_same_type`) and never resolve a mismatch. That keeps each
  translator 1:1 and lets the passes before lowering own precision and layout.
  The only implicit conversion is `widened`, for `narrowable_inputs`.
- **Safe defaults.** `OPAQUE` is the default layout class, so an operator
  without a declared class is always a layout boundary. `build_registry`
  rejects duplicate names and returns a read-only `MappingProxyType`.
- **Implicit axes are layout boundaries.** `SOFTMAX` and `L2_NORMALIZATION`
  work on the last axis, which TFLite does not state as an attribute. A
  vector `SELECT` condition indexes the first axis instead of broadcasting
  trailing-aligned. All three are `OPAQUE`.
- **float16 safety.** `HARD_SWISH` computes the hard sigmoid before it
  multiplies, because TFLite's `x * min(max(x + 3, 0), 6)` overflows float16
  for `x > 65504 / 6`. `REDUCE_ALL` and `REDUCE_ANY` reduce through float16
  to avoid `i1` reductions on the Apple Neural Engine (ANE).
- **Weights stay compressed.** For a constant `DEQUANTIZE` on byte-wide or
  sub-byte storage, the default is `blockwise_shift_scale` so CoreAI fuses the
  weights into consumers on ANE. Dynamic activations use `dequantize`, except
  where `_use_affine_arithmetic_dequantize` selects explicit affine
  arithmetic. It always does for internal FLOAT32 results, because ANE lacks
  `dequantize` on dynamic intermediates; graph inputs and constants never use
  it. `INT16`/`INT32` storage always uses affine arithmetic.
- **TFLite rounding.** `QUANTIZE` emits divide, round half away from zero,
  add zero point, and saturate, because the `quantize` primitive rounds ties
  to even.
- **Explicit padding.** CoreAI convolutions and poolings take no padding
  scheme, so TFLite `SAME` padding becomes an explicit `pad`, computed in
  `spatial.axis_padding` exactly like TFLite's `ComputePaddingHeightWidth`.
  `TRANSPOSE_CONV` maps a symmetric crop onto `conv_transpose2d` padding and
  uses an explicit slice (and pad) otherwise.
- **Weights may be computed at runtime.** Quantized models reach `conv` and
  `linalg` with explicitly dequantized or transposed weights, so filters,
  biases, and matrix operands are not parameters. `linalg` rearranges weights
  with runtime `transpose`/`reshape`, which CoreAI folds for constants, so
  compressed weights stay compressed.
- **Graceful fallbacks.** When the `avg_pool_2d` composite meets asymmetric
  `SAME` padding, or the `conv` lowering of `BATCH_MATMUL` meets a batched
  right-hand side, the translator uses the primitive lowering and calls
  `ctx.warn_once`.
- **Exact resize semantics.** `RESIZE_BILINEAR` maps TFLite's coordinate
  modes onto `interpolate`'s affine `scale`/`offset`, and tests pin the
  mapping. `RESIZE_NEAREST_NEIGHBOR` computes source indices on the host
  with TFLite's float32 arithmetic, then repeats elements (`broadcast_to`)
  for integer factors or gathers rows and columns.
- **ANE-friendly block rearrangements.** `space_depth` writes each
  rearrangement as two rank-five transposes, because ANE may fail to allocate
  one rank-six transpose. The `pixel_shuffle` composite expects CRD packing,
  so the translator permutes TFLite's DCR channels locally in front of it
  rather than in an IR pass. That works whatever produces the operand
  (runtime, dequantized, or grouped weights, graph inputs), needs no new IR
  vocabulary, and stays a `reshape`/`transpose` that CoreAI can fold into a
  constant filter.
- **ANE-friendly high-rank `TRANSPOSE` and `SLICE`.** ANE natively supports up
  to 4D tensors and 5D tensors whose leading batch dimension stays 1, whereas
  rank-6 ops and rank-5 ops with `in_shape[0] != 1` or `target_shape[0] != 1`
  fall off ANE. For non-quantized rank > 4 `TRANSPOSE`, `shape.py` drops unit
  axes and merges adjacent contiguous axis runs: unit-only permutations collapse
  directly to `common.reshape`, and non-native rank > 4 transposes whose
  reduced rank is at most 4 emit `reshape → transpose → reshape` (preserving
  native 5D `[1, ...]` transposes for `MPSGraph` fusion). Non-native rank > 4
  `SLICE` similarly drops full unit axes and coalesces contiguous full runs into
  a rank ≤ 4 slice wrapped in `common.reshape` (or returns the input directly on
  a full slice). Both derive `target_shape` from the input shape and constant
  parameters so `LoweringContext` output-shape validation still runs.
- **Float16 embedding lookups can run on ANE.** `coreai.gather_nd` takes
  integer indices and cannot run on ANE. A finite rank-2 `FLOAT16` constant
  table instead selects rows with exact float16 one-hot masks: factored into
  block and offset masks for deep tables, split into rank-2 `batch_matmul`
  chunks, each working around wrong results seen on ANE or the host runtime.
  `auto` uses it only on a non-GPU `compute_unit` and within the cost gate in
  `shape.py` (`depth <= 16384`, `depth <= 32 * tokens`, and
  `tokens * depth * width <= 2^34`); `one_hot` whenever it is exact. Indices
  are always clamped into `[0, depth - 1]`.
- **Composites lower natively or decompose.** Only registered composites
  reach `core/ops`. The composite pass in `core/transforms` inlines the
  decomposition subgraph of an unregistered composite, and of an
  `odml.rms_norm` whose decomposition is not the standard RMSNorm, so the
  primitive translators lower them instead.
- **Integers compare like the source.** Comparisons widen both integer
  operands to their common type. Index operands become `int32`: `INT64` is
  narrowed because shapes are static, and narrower types are widened.
- **Tolerant option reading.** Converters may omit an options table whose
  fields are all defaults, so translators use `options_of` with `getattr`
  defaults. The loader drops absent optional inputs, so `check_inputs` can only
  tell trailing optional inputs apart, by count.

## Extending

To add an operator:

1. Choose the module for its family, or add a module with its own
   `REGISTRATIONS` and a `BUILD` library plus test target.
2. Write `translate_<name>(ctx, op)` with the `common` helpers. Validate
   arity, types, and constant parameters. Raise
   `UnsupportedConfigurationError` for valid but unsupported configurations.
3. Register it with `common.register(..., layout_class=...)` and declare
   `parameter_inputs`, `narrowable_inputs`, `precision_sensitive_inputs`,
   `handles_fused_activation`, and `natively_quantized` as they apply.
4. For a configurable lowering, add the operator to
   `options.LOWERING_CHOICES` and branch on `ctx.options.lowering(name)`.
5. Add tests (see below) and extend the module's `test_registration_traits`.
6. Add a new module to `all_ops.FAMILIES`, and update `_EXPECTED` and the
   operator count in `all_ops_test.py`.

A `STABLEHLO_COMPOSITE` operator is registered under
`registry.COMPOSITE_PREFIX + "<name>"` and decodes its attributes with
`registry.composite_attributes`. Without a registration, a composite with a
valid decomposition subgraph is still compiled through its decomposition.

A `SPATIAL` operator computes in NCHW with CoreAI weight layouts. If its
weights or shape vectors need permuting, add it to `layout.SPATIAL_SPECS` in
`core/transforms`.

## Testing

Each module's test builds a TFLite model with
`core/testing/tflite_model_builder.ModelBuilder` and uses
`op_test_harness.OpTestCase`. `compile_and_run(model, registry, inputs)`
lowers one subgraph with a registry of the modules under test (for example
`registry.build_registry(reduce.REGISTRATIONS, quant.REGISTRATIONS)`),
compiles it to an `.aimodel` asset, and runs it on the CoreAI host runtime.
`assert_outputs_close` compares the outputs with a NumPy reference using
per-dtype tolerances (`tolerance_for`; float16 bounds under
`Precision.FP16`). `assert_lowering_fails(model, registry, error, regex)` pins
errors, for example `QuantizedOperandError` for a quantized `ADD` operand.
Quantized cases build the explicit form the precision pass produces, for
example `DEQUANTIZE` → `ADD` → `QUANTIZE`.

The spatial and linear-algebra tests build models in TFLite's own conventions
(NHWC data, OHWI filters, quantized tensors) and compile them with
`test_util.REGISTRY` (`all_ops.default_registry()`) and `test_util.TRANSFORMS`
(`defaults.default_transforms()`). Their NumPy references in `test_util`
implement TFLite's NHWC semantics independently of the translators.

| Target | Covers |
|---|---|
| `//litert/python/aot/vendors/apple_coreai/core/ops:common_test` | Helpers, and `register` forwarding every trait. |
| `//litert/python/aot/vendors/apple_coreai/core/ops:elementwise_test` | Numerics, error cases, traits (8 shards). |
| `//litert/python/aot/vendors/apple_coreai/core/ops:shape_test` | Numerics, quantized `TRANSPOSE`, traits (8 shards). |
| `//litert/python/aot/vendors/apple_coreai/core/ops:reduce_test` | Reductions, `ARG_MAX`, traits (4 shards). |
| `//litert/python/aot/vendors/apple_coreai/core/ops:quant_test` | `DEQUANTIZE` and `QUANTIZE` per storage type and scheme (4 shards). |
| `//litert/python/aot/vendors/apple_coreai/core/ops:conv_test` | Convolutions, padding, quantized and block-wise weights (8 shards). |
| `//litert/python/aot/vendors/apple_coreai/core/ops:linalg_test` | Both lowerings of `FULLY_CONNECTED` and `BATCH_MATMUL` (8 shards). |
| `//litert/python/aot/vendors/apple_coreai/core/ops:pool_resize_test` | Pooling, both average-pool lowerings, resize modes (8 shards). |
| `//litert/python/aot/vendors/apple_coreai/core/ops:space_depth_test` | Both rearrangements and both `DEPTH_TO_SPACE` lowerings (4 shards). |
| `//litert/python/aot/vendors/apple_coreai/core/ops:composite_test` | `odml.rms_norm` lowerings, attributes, and error cases (4 shards). |
| `//litert/python/aot/vendors/apple_coreai/core/ops:all_ops_test` | Pins the complete operator set and every trait. Checks that families are disjoint and read-only, and that every `LOWERING_CHOICES` operator is registered. |

```sh
bazel test //litert/python/aot/vendors/apple_coreai/core/ops:all
```

Tests need the CoreAI Python SDK and are marked incompatible with Windows.
They also build on macOS through
`litert/vendors/apple_coreai/build_defs/macos_py.bzl`.

## Related

- [Apple CoreAI AOT backend design](../../DESIGN.md)
- [Core compiler design](../DESIGN.md)
- [IR transforms design](../transforms/DESIGN.md)
- [Test support design](../testing/DESIGN.md)
- Agent skills: `litert/python/aot/vendors/apple_coreai/_agents/skills/`
  (`apple-coreai-add-op-lowering` for adding or changing a lowering,
  `apple-coreai-debug` for compile failures and numerics mismatches).
