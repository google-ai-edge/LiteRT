# Diffusion Partition Policy

Setting `LITERT_NVIDIA_TENSORRT_PARTITION_POLICY=diffusion` selects the
TensorRT-RTX compiler plugin's partition and lowering rules for image-generation
graphs (text encoders, diffusion transformers, and image decoders). All
policy-specific decisions live in `compiler/` (principally
`diffusion_lowering.h`, `compiler_plugin.cc`, and `tensorrt_graph_builder.cc`);
`dispatch/` never reads the policy or any `LITERT_NVIDIA_TENSORRT_DIFFUSION_*`
variable, and every other partition policy keeps its existing selection and
lowering unchanged.

## Policy Defaults and Cache Keys

When `LITERT_NVIDIA_TENSORRT_PARTITION_POLICY=diffusion` is set:

- **SDK version string**: appends `diffusion-schema=<n>` (currently
  `kDiffusionLoweringVersion = 16` in `diffusion_lowering.h`) to the compiler
  plugin SDK version so compilation caches separate plans across lowering
  revisions. Other policies omit this suffix.
- **Activations default to FP32 (opt-in BF16)**: when
  `LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS` is unset or empty, activations stay
  in FP32 so elementwise norms (`MEAN`, `SQUARED_DIFFERENCE`, `RSQRT`) do not
  overflow FP16 or lose precision in BF16. Setting
  `LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS=bf16` enables full-range BF16
  activations while keeping the diffusion FP8 Q/DQ, FP16 `CONV_2D`, folded
  INT8, blockwise INT4, and FP16-constant lowerings active (and skipping
  LLM-only CUDA GEMV plugins). Setting `0` or `1` overrides the default under
  every policy.
- **Self-contained plans**: weight-stripped shared-weight plans
  (`LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS`) and direct model-path AOT lookup
  (`LITERT_NVIDIA_TENSORRT_AOT_MODEL_PATH` / `G4MODEL`) are disabled so chunks
  that share structure while carrying different weights never collide. LiteRT's
  compilation cache and `LITERT_NVIDIA_TENSORRT_AOT_CACHE_DIR` locators remain
  supported.
- **Process-wide activation arena**: plans are wrapped in bytecode version 9
  (`kTensorRtBytecodeVersionWithFlags`) with
  `kTensorRtBytecodeFlagShareProcessArena` set so dispatch shares one
  process-wide activation arena across engines instead of allocating a separate
  activation arena per device context. Dispatch inspects only the bytecode flag;
  setting `LITERT_NVIDIA_DISPATCH_PROCESS_ARENA=0` disables process-arena
  sharing and restores per-context arenas.

## Accepted Ops and Weight Forms

Under `LITERT_NVIDIA_TENSORRT_PARTITION_POLICY=diffusion`, the plugin
additionally accepts and lowers:

- **`SQUARED_DIFFERENCE`**: static float operands and output of the same
  element type with at least one runtime operand; lowers to `(a - b) * (a - b)`.
- **`RESIZE_NEAREST_NEIGHBOR`**: rank-4 NHWC static float tensors with a
  constant `[H, W]` target size and `align_corners` and `half_pixel_centers`
  not both true; lowers to a TensorRT `IResizeLayer` matching TFLite's
  coordinate transformation and rounding (`kASYMMETRIC`/`kFLOOR`,
  `kHALF_PIXEL`/`kHALF_UP`, or `kALIGN_CORNERS`/`kHALF_UP`).
- **`CONV_2D` filter-type cast and default FP16 lowering**: casts the
  NHWC-transposed input to the filter's float type when activation precision
  differs from filter precision. Under diffusion with FP32 or BF16 activations,
  constant `FLOAT32` filters and biases are converted to `FLOAT16` on the host
  and executed in `FLOAT16` by default
  (`LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_CONV=0` rolls back to FP32).
- **`CONV_2D` filter sources (schema v16)**: besides a constant `FLOAT32` or
  `FLOAT16` filter, which every policy takes, the kernel is read on the host
  from a constant `INT8` filter `[O, KH, KW, I]` quantized per output channel
  (`quantized_dimension == 0`, every zero point 0, every scale finite and not
  negative), dequantized to `FLOAT32` as `scale[o] * q`, and from the
  `FLOAT16` constant behind a `DEQUANTIZE` the plugin takes (below). The
  kernel and the bias are then given one type: `FLOAT16` where convolutions
  compute in it (`FP16_CONV`), else `FLOAT32`, to which a `FLOAT16` filter
  widens exactly. Under every policy a `CONV_2D` is left on the CPU when its
  filter is none of these or does not store every element of its four
  dimensions, and when its bias is not a constant `FLOAT32` or `FLOAT16` of
  one element per output channel: the engine of such an op would not build
  (`diffusion_conv_weights.h`).
- **`TRANSPOSE_CONV` and one-channel `DEPTHWISE_CONV_2D` (schema v16)**:
  `TRANSPOSE_CONV` with `VALID` padding, no fused activation, a constant
  rank-1 output shape equal to `(in - 1) * stride + kernel` and an absent or
  constant rank-1 `FLOAT32` bias lowers to one deconvolution layer (kernel
  `[I, O, KH, KW]`, taps in place). `DEPTHWISE_CONV_2D` over an input of one
  channel, which is the convolution of that channel into depth-multiplier
  channels, lowers to one convolution layer with the strides, dilations and
  `SAME` or `VALID` padding of the op and the same bias. Both read a `FLOAT32`
  or `FLOAT16` constant filter or a `FLOAT16` constant behind a `DEQUANTIZE`.
  `SAME` transposed convolutions and depthwise convolutions over several input
  channels are declined.
- **Tensor ops of encoders and decoders (schema v16)**, each over unquantized
  `FLOAT32` data of a static shape computed at run time
  (`diffusion_tensor_ops.h`): `FLOOR` and `CEIL` (a unary layer, in FP32);
  `LEAKY_RELU` with `alpha` in `[0, 1]` (`max(x, alpha * x)`); `PAD` by
  constant non-negative amounts (a concatenation with zero constants);
  `STRIDED_SLICE` with constant rank-1 begin, end and strides of at least 1
  that stays within its input, without ellipsis, new-axis or shrink masks (a
  slice layer); `REVERSE_V2` along constant rank-1 axes (a gather of reversed
  positions); `AVERAGE_POOL_2D` whose `VALID` windows tile the input, stride
  equal to window (a reshape and a mean). `PADV2`, `MIRROR_PAD`, negative
  strides and overlapping or padded pooling windows are declined. These
  lowerings read NHWC FP32 tensors and take no part in FP16 islands or NCHW
  twins.
- **Blockwise INT4 `FULLY_CONNECTED` (any block size)**: constant rank-2 INT4
  weights `[O, K]` with symmetric blockwise quantization (no zero points) and
  constant `FLOAT16` or `FLOAT32` scales `[O, K / block]` where `block` divides
  `K` and `block < K`; lowers to native TensorRT `Constant(INT4) ->
  Dequantize(axis=1) -> MatrixMultiply` with no custom CUDA plugin.
- **`FLOAT16` constant `DEQUANTIZE`**: unquantized `FLOAT16` constant widened
  to unquantized `FLOAT32` of identical positive static shape; folded lazily so
  a consuming `FULLY_CONNECTED` multiplies directly on the `FLOAT16` constant
  without inflating weights to FP32 in the serialized plan, while any other
  consumer receives a lazy cast.
- **`EMBEDDING_LOOKUP` (FLOAT32 and INT8 tables)**: runtime `INT32` ids `[N]`
  in a constant table `[rows, columns]` (`rows * columns <= 2^30`) with an
  unquantized `FLOAT32` result `[N, columns]`. The table is unquantized
  `FLOAT32`, or `INT8` with one scale, or `INT8` with one scale per row
  (`quantized_dimension == 0`); every scale is finite (zero and negative
  scales are taken: the scales are multiplied by, no dequantize layer sees
  them) and every zero point is 0. Lowers to TensorRT layers only, where the
  other policies gather an FP32 table with a CUDA plugin: `Gather` of the
  table (an `INT8` table is a `FLOAT16` constant of its integers, exact, two
  bytes per element in the plan), `Cast` to FP32, and one FP32 multiply by the
  scale, which for a scale per row is a `Gather` of the scales. The result is
  `float(q) * scale`, the multiply of the TFLite kernel. An id outside
  `[0, rows)` yields a row of zeros, where the TFLite kernel fails the invoke.
  INT4, INT2, UINT8 and FLOAT16 tables, blockwise quantization, scales along
  the columns and non-zero zero points are declined.
- **Direct `FLOAT8_E4M3FN` `FULLY_CONNECTED` and default Q/DQ fusion**:
  constant rank-2 `FLOAT8_E4M3FN` weights `[O, K]` with symmetric (zero point
  0) per-tensor or per-row (`quantized_dimension == 0`) finite positive scales,
  `FLOAT32` input and output, and optional constant `FLOAT32` bias. Rejects
  IEEE/OFP8 E4M3FN NaN encodings (`0x7F`, `0xFF`) at build time naming the
  tensor; keeps weights packed in `kFP8`. By default under diffusion with FP32
  or BF16 activations (`LITERT_NVIDIA_TENSORRT_DIFFUSION_FP8_QDQ=0` rolls
  back; `=narrow` fuses only narrow private-input products with `rows <= cols`
  and leaves wide chains unfused on the FP16 product path), a single-consumer
  per-tensor symmetric FP8 `QUANTIZE -> DEQUANTIZE`
  activation chain feeding the FC fuses into TensorRT's Q/DQ FP8 matmul
  topology, quantizing `FLOAT32` directly into `kFP8` and dequantizing both
  operands to `kFLOAT` (with no FP16 shift) so large per-channel raw dot
  products do not overflow FP16.
- **Additional default optimizations**: constant symmetric per-channel INT8
  `FULLY_CONNECTED` weights are host-folded into exact `FLOAT32` constants by
  default under FP32 or BF16 activations
  (`LITERT_NVIDIA_TENSORRT_DIFFUSION_FOLD_INT8_WEIGHTS=0` rolls back), and
  runtime `FLOAT32` `BATCH_MATMUL` ops (both operands non-constant) compute in
  FP16 with the `GEMM_SHIFT` scale on the second operand by default under FP32
  activations (`LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_ATTENTION=0` rolls back).

## Environment Variables (`LITERT_NVIDIA_TENSORRT_DIFFUSION_*`)

All variables below are read only when
`LITERT_NVIDIA_TENSORRT_PARTITION_POLICY=diffusion` is set and are included in
the compiler plugin's opt-in cache-key switch list
(`kSwitchEnvironmentVariables` in `compiler_plugin.cc`) when set:

| Variable | Default | Values | Scope | Effect |
|---|---|---|---|---|
| `LITERT_NVIDIA_TENSORRT_DIFFUSION_GEMM_TYPE` | `fp16` (or `bf16` if activations are BF16) | `fp16`, `bf16`, `fp32` | Blockwise INT4, folded FP16-const, and direct FP8 FCs | Element type for the dequantize and matrix multiply. `fp32` is an opt-in diagnostic mode that keeps blockwise INT4 weights packed (`INT4 -> HALF -> FLOAT`) while accumulating in FP32/TF32 with no shift. Unrecognized values warn and fall back to default. |
| `LITERT_NVIDIA_TENSORRT_DIFFUSION_GEMM_SHIFT` | `4` | Integer `0`..`8` | FP16 products with FP32 activations | Scales FP32 input by `2^-k` before FP16 cast and scales output by `2^k` after casting back to FP32 (raising the FP16 overflow limit by `2^k`). `0` inserts no scaling layers; ignored for BF16/FP32 products or 16-bit activations. Unrecognized values warn and use `4`. |
| `LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_ATTENTION` | enabled (on) | `0` to disable | Runtime `FLOAT32` `BATCH_MATMUL` (both operands non-constant), FP32 activations | Computes `BATCH_MATMUL` (e.g. `QK^T`, `PV`) in FP16 with the `GEMM_SHIFT` scale on the second operand; `SOFTMAX` and constant-operand ops stay FP32. Set to `0` to roll back to FP32 `BATCH_MATMUL`. |
| `LITERT_NVIDIA_TENSORRT_DIFFUSION_FOLD_INT8_WEIGHTS` | enabled (on) | `0` to disable | Constant per-channel (axis 0, symmetric) INT8 FCs, FP32/BF16 activations | Dequantizes INT8 FC weights on the host into an exact `FLOAT32` constant (`scale[o] * q[o, k]`, cast to BF16 under BF16 activations) instead of `Constant(INT8) -> Dequantize`. Composes with `HYBRID_INPUTS=1`. Set to `0` to roll back. |
| `LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_CONV` | enabled (on) | `0` to disable | `CONV_2D` with constant `FLOAT32` filter (and optional `FLOAT32` bias), FP32/BF16 activations | Converts constant `FLOAT32` filter and bias weights to `FLOAT16` on the host, casts the NHWC-transposed input to `FLOAT16`, and casts the output back to the activation type. Set to `0` to roll back. |
| `LITERT_NVIDIA_TENSORRT_DIFFUSION_FP8_QDQ` | enabled (on) | `0` to disable, `narrow` for narrow private-input products only | Direct `FLOAT8_E4M3FN` constant FCs fed by single-consumer per-tensor symmetric FP8 `QUANTIZE -> DEQUANTIZE`, FP32/BF16 activations | Fuses the activation Q/DQ chain with the weight `Dequantize` into TensorRT's Q/DQ FP8 matmul topology, quantizing directly from `FLOAT32` into `kFP8` and dequantizing to `kFLOAT` with no shift. `narrow` fuses only narrow private-input products (`rows <= cols`, single FC consumer of the source tensor), leaving wide chains as separate `QUANTIZE`/`DEQUANTIZE` layers feeding FP16 products with `kHALF` results. Set to `0` to roll back. |
| `LITERT_NVIDIA_TENSORRT_DIFFUSION_HYBRID_INPUTS` | unset (off) | `1` to enable | Blockwise INT4 and per-channel INT8 FCs, FP32 activations | Emulates XNNPack's per-row dynamic asymmetric int8 input quantization (`xnn_qd8_asymmetric_quantization_params`) in FP32 before the matmul and rescales per row by `1 / inv_scale` before bias. Leaves FP16-constant and direct FP8 FCs untouched. |
| `LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_ISLANDS` | enabled (on) | `0` to disable | Subgraphs with a `CONV_2D` that computes in FP16 (`FP16_CONV` on), FP32 activations | Enabled by default (schema v11), see "FP16 Islands" below: the values between FP16 convolutions stay FP16, the statistics of op-by-op norms stay FP32. Set to `0` to roll back; 16-bit activations, `FP16_CONV=0`, and a subgraph without such a convolution leave the plan unchanged. |
| `LITERT_NVIDIA_TENSORRT_DIFFUSION_NCHW_TWINS` | auto (on without frame re-indexing, schema v14) | `0` to force off, `1` to force on | Subgraphs with a `CONV_2D`, FP32 activations | Enabled by default (schema v14) for subgraphs with an FP16 convolution and no `SLICE` or `CONCATENATION` along axis 0 of a rank-4 float tensor with batch > 1 (image decoders), see "NCHW Twins" below: NHWC tensors between convolutions are held in NCHW so no transpose layer surrounds a convolution. Frames-as-batch subgraphs stay off by default (`1` forces on, `0` forces off); unrecognized values warn and use the default. |
| `LITERT_NVIDIA_TENSORRT_DIFFUSION_FP8_QDQ_SHARED` | unset (off) | `1` or `2` to enable | Per-tensor symmetric FP8 `QUANTIZE -> DEQUANTIZE` whose `DEQUANTIZE` feeds several direct `FLOAT8_E4M3FN` constant FCs and nothing else, where `FP8_QDQ` is on | Candidate (measured: no gain, -1.8 dB PSNR lost; do not enable), see "Shared FP8 Q/DQ" below: each of the FCs is fused as a single-consumer chain is, with one TensorRT quantize for the chain (`1`) or one per FC (`2`). Any other value, `FP8_QDQ=0`, 16-bit activations, and a chain with any other reader leave the plan unchanged. |
| `LITERT_NVIDIA_TENSORRT_DIFFUSION_FP8_DYNAMIC_INPUTS` | `1` (on) | `0` to disable, `1` or `2` | Direct `FLOAT8_E4M3FN` constant FCs with runtime `FLOAT32` input and no static FP8 Q/DQ chain, FP32/BF16 activations | Enabled by default as `1` (schema v12), see "Dynamic Per-Row FP8 Inputs" below: dynamically quantizes each activation row by `s = max(max|x_row| / 448, 1e-12)` into TensorRT Q/DQ FP8 matmul with unit activation scale and rescales output rows by `s`, with one TensorRT quantize per input tensor (`1`) or one per FC (`2`). Set to `0` to roll back; FP16 activations, static Q/DQ chains, and other policies are unchanged. |
| `LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_RUNTIME_FC` | enabled (on) | `0` to disable | Runtime `FLOAT32` `FULLY_CONNECTED` whose weights are a runtime rank-2 `FLOAT32` tensor `[rows, cols]`, no bias, no fused activation, FP32 activations, `FP16_ATTENTION` enabled | Enabled by default (schema v13): computes runtime-weight `FULLY_CONNECTED` (such as an image decoder attention score product `QK^T`) in FP16 with `GEMM_SHIFT` scaling (`2^-k` on the weight operand, `2^k` after casting back to FP32), matching `FP16_ATTENTION` on `BATCH_MATMUL`. Set to `0` to roll back. Logs `diffusion FP16 runtime FC: fcs=<n>` when engaged. |
| `LITERT_NVIDIA_TENSORRT_DIFFUSION_GROUP_NORM` | `native` (on) | `native`, `core` (rollback), `native32` | Matched 4-D GroupNorm cores (`[N, C, H, W] -> [N, G, C/G, H*W] -> core over {2, 3} -> [N, C, H, W]`) under FP16 islands | Enabled by default as `native` (schema v13), see "4-D Spatial GroupNorm" below: lowers matched GroupNorm cores directly on the 4-D `[N, C, H, W]` tensor via TensorRT `INormalizationLayer` (`native`: on `x` as-is; `native32`: in FP32; `core`: rolls back to the reshaped norm core). Unrecognized values warn and use `native`. |
| `LITERT_NVIDIA_TENSORRT_DIFFUSION_HALF_SCORES` | enabled (on, schema v15) | `0` to disable | Attention score chains `P1 -> [RESHAPE] -> [MUL(scalar)] -> [ADD(mask)] -> SOFTMAX(beta=1) -> [RESHAPE] -> P2` where `P1` and `P2` take FP16 attention lowering (including W1c runtime-weight `FULLY_CONNECTED` for `P1`), FP32 activations | Enabled by default (schema v15), see "Half-Precision Attention Scores" below: keeps scores, optional mask add, and softmax in `kHALF` end to end while keeping `P2`'s FP32 cast/post-shift unchanged. Set to `0` to roll back. Logs `diffusion half scores: chains=<n>`. |
| `LITERT_NVIDIA_TENSORRT_DIFFUSION_NARROW_PRODUCTS` | unset (off) | `int8` or `fp8` to enable | Eligible constant direct `FLOAT8_E4M3FN` or `FLOAT16`-behind-`DEQUANTIZE` FCs (`rows * cols >= 2^16`, `rows <= cols`, private effective input with no other FC consumer), FP32 activations | Opt-in per-stage candidate (transformer stage only — **never enable on text encoders**: measured -5 dB PSNR for 0.5 ms), see "Narrow Products" below: dynamically quantizes only narrow private-input products (e.g. attention-out, MLP-out) using per-token dynamic INT8 x per-row INT8 (`int8`) or dynamic per-row FP8 (`fp8`, host-requantizing `FLOAT16` weights per row to E4M3FN), bypassing preceding static FP8 Q/DQ pairs while keeping wide/shared products untouched. Logs `diffusion narrow products: mode=<m> fcs=<n> bypassed_pairs=<k>`. |
| `LITERT_NVIDIA_TENSORRT_DIFFUSION_FOLD_INT4_WEIGHTS` | unset (off) | `1` to enable | Constant blockwise INT4 `FULLY_CONNECTED` ops under the diffusion policy | Candidate: folds blockwise INT4 weights on the host (`int4 * block_scale` in FP32, rounded once to `FLOAT16`) into a `FLOAT16` constant and lowers through the FP16 product path instead of in-kernel INT4 dequantization. Trade-off: folded weights occupy 2 bytes per weight in the serialized plan instead of 0.5 bytes. Logs `diffusion folded INT4 weights: fcs=<n>`. |

### FP16 Islands (default on, schema v11)

Without the switch a `CONV_2D` computes in FP16 and casts its result back to
FP32, so the op-by-op group norm, the SiLU, the residual add and the upsampling
between two convolutions of an image decoder run on FP32 tensors of activation
size. By default (schema v11; `LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_ISLANDS=0`
rolls back), in a subgraph
that has such a convolution:

- The result of an FP16 convolution is not cast back: it is an *island value*,
  a `FLOAT32` tensor of the model held in FP16. Only an unquantized `FLOAT32`
  result is ever one: an op whose result the model states in another type
  (`BFLOAT16`, `FLOAT16`) reads and gives the types it does without the
  switch, and a convolution with such a result does not engage the switch.
- **Norm core.** The chain `m = MEAN(a, axes, keep_dims)`, `d = SUB(a, m)`,
  `MUL(d, d)` (or `SQUARED_DIFFERENCE(a, m)`), `MEAN` over the same axes (with
  or without `keep_dims`), `ADD` of a one-element epsilon and at most one
  `RESHAPE` in either order, `RSQRT`, `MUL(d, r)` is matched before lowering
  and lowered as one unit at its last op: mean, variance and reciprocal square
  root in FP32, the result `a * r + (-(m * r))` cast to FP16. Each tensor of
  the chain must have exactly the readers drawn and none may be a subgraph
  output; no op of the chain may state a fused activation; a statistic
  reduces at most `2^30` elements. The squares are never
  formed in FP16. The compile log reports
  `diffusion norm cores: matched=<k> rsqrt=<n> spatial=<s>`; an unmatched norm still
  computes correctly, in FP32 from its first `MEAN` on.
- **Elementwise ops** with an island value compute in FP16 only where the
  result cannot overflow beyond what an FP16 convolution result already can:
  `ADD`/`SUB`/`MAXIMUM`/`MINIMUM` of two island values; `MUL` of two island
  values when one is the result of `LOGISTIC` or `TANH` (SiLU); `ADD`/`SUB`
  with a `FLOAT32` constant that converts to FP16 (finite, at most 65504, and
  not tiny throughout); `MUL` with such a constant when the island value
  carries a bound `B` with `B * max|c| <= 65504`. Bounds are recorded for the
  result of a norm core (the square root of the reduced count) and of
  `LOGISTIC`/`TANH` (1), and follow through `RESHAPE`, `TRANSPOSE`, constant
  `SLICE`, `RESIZE_NEAREST_NEIGHBOR`, `CONCATENATION` and the ops above.
  Everything else (`DIV`, a product of two unbounded values, an island value
  next to an FP32 value computed at run time) computes in FP32 as before. The
  compile log reports `fp16 islands: norm_cores=<n> elementwise_fp16=<k>
  elementwise_fp32=<n> fp32_views=<n>` and one line for each elementwise op
  that went back to FP32.
- `LOGISTIC`, `TANH`, `RESHAPE`, `TRANSPOSE`, `RESIZE_NEAREST_NEIGHBOR`,
  `CONCATENATION`, constant-offset `SLICE` and `CONV_2D` take an island value
  as it is. Every other op (`FULLY_CONNECTED`, `BATCH_MATMUL`, `SOFTMAX`,
  `MEAN`, `SUM`, ...) reads an FP32 view of it (one cast per value), and a
  `FLOAT32` subgraph output that is an island value is cast to FP32, so the
  types those ops and the caller see are the ones they see without the switch.

Promoted to default ON in `kDiffusionLoweringVersion = 11`; setting
`LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_ISLANDS=0` rolls back to the pre-island
plan.

### 4-D Spatial GroupNorm (default `native`, schema v13)

When a matched norm core under FP16 islands is wrapped by
`x [N, C, H, W] -> RESHAPE [N, G, C/G, H*W] -> core over axes {2, 3} -> RESHAPE [N, C, H, W]`
(where `a` is read only by the core and the core's output has only the trailing
`RESHAPE` as consumer), `LITERT_NVIDIA_TENSORRT_DIFFUSION_GROUP_NORM` absorbs
both `RESHAPE` ops and lowers the GroupNorm directly on the 4-D tensor `x`
(reporting `spatial=<n>` on the `diffusion norm cores` log line):

- unset or `native` (default, schema v13): TensorRT `INormalizationLayer`
  (`addNormalization` with `[1, G, 1, 1]` ones/zeros, `setNbGroups(G)`,
  `setEpsilon(eps)`) directly on `x` as it is (`kHALF` in an island).
- `native32`: casts `x` to `kFLOAT`, runs the same `INormalizationLayer`, and
  casts the output to `kHALF`.
- `core`: rolls back to the reshaped norm core (`spatial=0`).
- Unrecognized values log a warning and fall back to `native`.

Both spatial modes record the same island output bound as the core and compose
with `LITERT_NVIDIA_TENSORRT_DIFFUSION_NCHW_TWINS`. Promoted to default
`native` alongside `LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_RUNTIME_FC` in
`kDiffusionLoweringVersion = 13`.

### Half-Precision Attention Scores (default on, schema v15)

By default under diffusion with FP32 activations and `FP16_ATTENTION` enabled
(schema v15; `LITERT_NVIDIA_TENSORRT_DIFFUSION_HALF_SCORES=0` rolls back), a
single-consumer attention chain `P1 -> [RESHAPE] -> [MUL(scalar)] ->
[ADD(mask)] -> SOFTMAX(last axis, beta=1) -> [RESHAPE] -> P2` (where `P1` is an
FP16-attention `BATCH_MATMUL` or W1c runtime-weight `FULLY_CONNECTED`, `P2` is
an FP16-attention `BATCH_MATMUL` taking the probabilities as operand 0, and no
intermediate tensor is a subgraph output) lowers `P1`'s post-shift `Mul(2^k)`,
optional reshape/scale/mask add, softmax, and optional trailing reshape
directly in `kHALF`, feeding `kHALF` probabilities into `P2` without an
intermediate cast. Constant masks are converted to `kHALF` on the host with
values below `-65504` clamped to `-65504`; runtime masks are clamped at
`-65504` before casting to `kHALF`. `P2`'s output cast to `kFLOAT` and `2^k`
post-shift remain unchanged.

**Range contract**: attention scores must fit `kHALF` (`|score| <= 65504`).
Default FP16 attention already requires `|score| <= 65504 * 2^k`. In diffusion
transformers with RMS-normed `q` and `k`, scores are bounded by
`D * (sqrt(D) * max|w| * c)^2`; image decoder attentions carry no such static
bound and rely on device numerical checks (no NaN, PSNR) to admit the switch.
When engaged, the compile log reports `diffusion half scores: chains=<n>`.
Promoted to default ON in `kDiffusionLoweringVersion = 15`.

### NCHW Twins (default on without frame re-indexing, schema v14)

A model is NHWC, a TensorRT convolution is NCHW, and an image decoder export
writes its group norm in NCHW between a `TRANSPOSE {0, 3, 1, 2}` and a
`TRANSPOSE {0, 2, 3, 1}`. Without twins every convolution has a transpose
layer on each side, and they do not cancel against the norm's own: the SiLU
and the residual add lie between them. By default under diffusion with FP32
activations (schema v14), NCHW twins engage for a subgraph that has an FP16
`CONV_2D` and no `SLICE` or `CONCATENATION` along axis 0 of a rank-4 float
tensor whose batch dimension (on input or output) is above 1; setting
`LITERT_NVIDIA_TENSORRT_DIFFUSION_NCHW_TWINS=1` forces twins on for any
`CONV_2D` subgraph (including frames-as-batch video graphs and FP32
convolutions) and `=0` forces them off. When engaged, a rank-4 NHWC tensor may
be held as its *twin*, the same values in NCHW order, with no NHWC tensor in
the network:

- **Producers of a twin**: `CONV_2D` (its own NCHW result);
  `TRANSPOSE {0, 2, 3, 1}` (its operand is the twin of its result, no layer);
  `LOGISTIC` and `TANH` of a twin; `ADD`, `SUB` and `MUL` of two twins of one
  shape, or of a twin and a one-element constant of rank at most 4;
  `RESIZE_NEAREST_NEIGHBOR` of a twin; `SLICE` at a constant offset of a twin
  (begin and size in the twin's axis order); `CONCATENATION` of run-time
  operands that are all twins (axis 0 -> 0, 1 -> 2, 2 -> 3, 3 -> 1).
- **Readers of a twin**: the ops above; `CONV_2D` (no transpose in front);
  `TRANSPOSE {0, 3, 1, 2}` (its result is the twin, no layer).
- **Every other op** reads the NHWC tensor, which is transposed from the twin
  once, on first use; a subgraph output held as a twin leaves in NHWC the
  same way. Since a transpose between the layouts adds no layer, one TensorRT
  tensor can stand for several tensors of the model: an output that would be
  an input of the network, or a tensor that already is an output, gets an
  identity layer of its own.

The switch is independent of FP16 islands and composes with it: with both, a
convolution, group norm, SiLU, convolution run has no transpose layer, and
its only FP32 values of activation size are the casts inside the norm core
that feed the FP32 statistics. The compile log reports
`diffusion nchw twins: twins=<n> nhwc_transposes=<k>`. Promoted to default ON
for subgraphs without frame re-indexing in `kDiffusionLoweringVersion = 14`.

### Shared FP8 Q/DQ (candidate, default off — measured no gain, -1.8 dB lost)

**Measured status:** On RTX 4090 device evaluation, `FP8_QDQ_SHARED` produced no
latency gain and lost 1.8 dB PSNR. Leave it unset; it is retained only because
shared FP8 Q/DQ chain infrastructure is shared with `FP8_QDQ=narrow`.

An FP8 export with static activation quantization writes one
`QUANTIZE -> DEQUANTIZE` pair in front of the q, k and v products of an
attention stream, so the `DEQUANTIZE` output has three readers. `FP8_QDQ`
fuses a chain only when that output has one reader: here the pair is lowered
as two layers of its own and each product takes the FP16 path, with a cast
and the `GEMM_SHIFT` scale on each side. With
`LITERT_NVIDIA_TENSORRT_DIFFUSION_FP8_QDQ_SHARED` set to `1` or `2`, a chain
that `FP8_QDQ` would fuse but for the number of readers is fused into every
product behind it, when each reader of the `DEQUANTIZE` output is the input
of a direct `FLOAT8_E4M3FN` constant `FULLY_CONNECTED` (one other reader, or
the output leaving the subgraph, keeps the whole chain as it is without the
switch):

- `1`: the flatten, the cast to `kFLOAT` and the TensorRT quantize are added
  once for the chain; each product adds its own dequantize and matrix
  multiply.
- `2`: each product adds its own quantize and dequantize, as if it had a
  chain of its own.

In both, nothing lies between a dequantize and its matrix multiply, the form
the single-consumer fusion has. Which of the two TensorRT-RTX runs as FP8
kernels is for the device to tell (`SharedFp8QdqProductsMatchReference` in
`flux_lowering_gpu_test` prints the engine information of each). A chain with
one product builds the same plan under every value. For each subgraph with a
fused chain the compile log reports, with or without the switch,
`diffusion FP8 Q/DQ: chains=<n> fused_fcs=<m> shared_chains=<k>`: the chains
fused, the products fused into them, and the chains with more than one
product. The switch does not change `kDiffusionLoweringVersion`.

### Dynamic Per-Row FP8 Inputs (default `1`, schema v12)

By default under diffusion with FP32 or BF16 activations (schema v12;
`LITERT_NVIDIA_TENSORRT_DIFFUSION_FP8_DYNAMIC_INPUTS=0` rolls back to the FP16
weight-dequantize path, `=2` adds one quantize per FC), each direct
`FLOAT8_E4M3FN` constant `FULLY_CONNECTED` with a runtime
unquantized `FLOAT32` input and no preceding `FLOAT8_E4M3FN` `DEQUANTIZE`
dynamically quantizes each token row in `kFLOAT`:

- `s = max(ReduceMax(Abs(x), last axis) / 448, 1e-12)` (computed once per
  distinct input tensor `[M, K]`, matching per-token dynamic FP8 quantization);
- `xq = IQuantize(x / s, scale 1.0, kFP8)`: added once per input tensor under
  `1`, or once per FC under `2`;
- private `IDequantize(xq, scale 1.0, kFLOAT)` and
  `IDequantize(W_fp8, w_scale, kFLOAT)` feeding `MatrixMultiply` directly with
  nothing between either dequantize and the product;
- `out = product * s` before unflatten, cast, bias, and fused activation.

When engaged, the compile log reports
`diffusion FP8 dynamic inputs: inputs=<n> quantizes=<q> fused_fcs=<m>`.
Promoted to default `1` in `kDiffusionLoweringVersion = 12`.

### Narrow Products (opt-in per stage, default off)

With `LITERT_NVIDIA_TENSORRT_DIFFUSION_NARROW_PRODUCTS` set to `int8` or `fp8`
(under the diffusion policy with FP32 activations), eligible narrow
private-input constant-weight `FULLY_CONNECTED` ops (direct `FLOAT8_E4M3FN` or
`FLOAT16` behind `DEQUANTIZE`, `rows * cols >= 65536`, `rows <= cols`, single
`FULLY_CONNECTED` consumer of the effective input tensor, runtime unquantized
`FLOAT32` input and output — such as attention-out and MLP-out projections) are
dynamically quantized while wide or shared-input products stay untouched:

- **`int8`**: weights are requantized on the host per row (`s_w[r] =
  max|w_real[r, :]| / 127`, `1.0` for all-zero rows; `round_half_even` clamped
  to `[-127, 127]`), activations compute `a = max(ReduceMax(Abs(x), last axis) /
  127, 1e-12)` and `IQuantize(x / a, scale 1.0, kINT8)`, each product feeds
  `IDequantize(scale 1.0, kFLOAT)` and `IDequantize(q, s_w, axis 0, kFLOAT)^T`
  directly into `MatrixMultiply`, and rescales the output by `a` before
  unflatten, bias, and activation.
- **`fp8`**: uses dynamic per-row FP8 activation quantization (`448` scale),
  host-requantizing `FLOAT16` weights per row to E4M3FN and keeping direct FP8
  weights as-is.
- Preceding static FP8 `QUANTIZE -> DEQUANTIZE` pairs are bypassed when every
  consumer of their `DEQUANTIZE` is taken (and otherwise stay lowered for the
  remaining consumers).

**Stage restriction:** Opt-in per stage on diffusion transformer stages only.
**Never enable `NARROW_PRODUCTS` on text encoders**: device measurement showed
a 5 dB PSNR loss for only 0.5 ms saved.

When engaged, the compile log reports
`diffusion narrow products: mode=<m> fcs=<n> bypassed_pairs=<k>`.
The switch does not change `kDiffusionLoweringVersion`.

Separately, dispatch honors `LITERT_NVIDIA_DISPATCH_PROCESS_ARENA=0` (default
enabled) to disable process-wide activation arena sharing for plans carrying
`kTensorRtBytecodeFlagShareProcessArena`.

## Building and Running Tests

Pass your platform's CUDA / TensorRT-RTX Bazel build flags when building
TensorRT-RTX test binaries or shared libraries (for example, `GPUFLAGS=(-c opt)`
plus any target SM architecture flags).

### 1. Pure-CPU Unit Tests (No GPU or TensorRT Runtime Required)

```bash
bazel test \
  //litert/vendors/nvidia:bytecode_test \
  //litert/vendors/nvidia/compiler:diffusion_conv_weights_test \
  //litert/vendors/nvidia/compiler:diffusion_lowering_test \
  //litert/vendors/nvidia/compiler:diffusion_tensor_ops_test \
  //litert/vendors/nvidia/dispatch:cuda_buffer_host_cache_test
```

`diffusion_partition_report_host_test` (a manual target: it compiles the graph
builder, which needs the CUDA build flags, but links no TensorRT-RTX and runs
on a CPU host) partitions a graph of each schema v16 op between other ops
under every policy. With `LITERT_NVIDIA_PARTITION_REPORT_MODELS` set to a
comma-separated list of `.tflite` files it also prints, for each file, the ops
the plugin selects, the islands they form and the ops left on the CPU under
the policy of the environment; `LITERT_NVIDIA_PARTITION_REPORT_EXPECT_FULL=1`
makes it fail unless every graph is selected whole in one island:

```bash
bazel build "${GPUFLAGS[@]}" \
  //litert/vendors/nvidia/compiler:diffusion_partition_report_host_test

LITERT_NVIDIA_TENSORRT_PARTITION_POLICY=diffusion \
  LITERT_NVIDIA_PARTITION_REPORT_MODELS=<a.tflite>,<b.tflite> \
  bazel-bin/litert/vendors/nvidia/compiler/diffusion_partition_report_host_test
```

### 2. Plugin Cache-Key and Build-Only Engine Tests (No GPU Required)

These manual targets link the TensorRT-RTX runtime stub and run on a CPU host
with `libtensorrt_rtx.so.1` on `LD_LIBRARY_PATH`:

```bash
bazel build "${GPUFLAGS[@]}" \
  //litert/vendors/nvidia/compiler:diffusion_ops_build_test \
  //litert/vendors/nvidia/compiler:diffusion_plugin_test \
  //litert/vendors/nvidia/compiler:flux_lowering_build_test

LD_LIBRARY_PATH=<trt_rtx_sdk>/lib \
  bazel-bin/litert/vendors/nvidia/compiler/diffusion_ops_build_test
LD_LIBRARY_PATH=<trt_rtx_sdk>/lib \
  bazel-bin/litert/vendors/nvidia/compiler/diffusion_plugin_test
LD_LIBRARY_PATH=<trt_rtx_sdk>/lib \
  bazel-bin/litert/vendors/nvidia/compiler/flux_lowering_build_test
```

### 3. Device Numeric and Dispatch Tests (Requires GPU)

`flux_lowering_gpu_test` executes single-op plans on GPU and compares outputs
against scalar C++ references (`1e-5` relative for FP32 elementwise, resize,
and dequantize ops; `2e-3` relative for FP32 `CONV_2D` and matmul ops to cover
TF32 tensor-core accumulation; `3e-2` relative for 16-bit products). Pass
`--known_answer_dir=<dir>` to also run external `.tflite` + `.input.npy` +
`.output.npy` known-answer cases (`ka_fc_fp16`, `ka_fc_fp8_w_pertensor`,
`ka_fc_fp8_w_perchannel`, and `ka_fc_fp8_qdq_static` under both default fused
and `FP8_QDQ=0` rollback; skipped when the flag is empty).

`diffusion_ops_gpu_test` does the same, with the same tolerances, for the
schema v16 tensor ops and convolutions: each alone in every activation mode,
the convolutions with `FLOAT16` and with `FLOAT32` kernels, and each behind a
convolution whose result is an FP16 island value and an NCHW twin.

`capture_fallback_dispatch_test` compiles FP32-activation FC, 3x3 `CONV_2D`,
and INT8 per-channel FC graphs through the compiler plugin and invokes each
four times through the dispatch C API with default dispatch settings, plus
verifies multi-invocation host-cache coherence across aliased subview buffers.

`process_arena_dispatch_test` verifies that plans carrying
`kTensorRtBytecodeFlagShareProcessArena` share a single process-wide
activation arena across independent device contexts and that
`LITERT_NVIDIA_DISPATCH_PROCESS_ARENA=0` rolls back to per-context arenas.

`diffusion_block_bench_gpu_test` is a bench, not a check of values: it builds
either one or two blocks of a single-stream diffusion transformer, rebuilt op
for op from an export (`SingleStreamBlockGraph` in
`flux_lowering_test_graphs.h`), or subgraph 0 of one or more real `.tflite`
models passed via `--bench_model=<file>[,<file>...]`, and runs each case on the
device. For built-in blocks, a case is a size (`t80+i4096`: 80 text and 4096
image tokens; `t512+i256`), one or two blocks in the graph (`x1`, `x2`), a form
of the weights (`fp16`: `FLOAT16` constants behind `DEQUANTIZE`; `fp8_per_row`:
direct FP8 with a scale per row; `fp8_static_qdq`: FP8 with one scale and a
static `QUANTIZE -> DEQUANTIZE` in front of every product input, q, k, v and
MLP-in reading one pair; `int4_block32`: blockwise INT4 weights with block size
32 and `FLOAT16` block scales) and an environment set next to the diffusion
policy (`base`: none; `aux0`: `LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS=0`; `half`:
`LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS=1`; `aux0_half`: one stream and
kHALF; `half_scores0`: one stream and `HALF_SCORES=0` rollback (`aux0` has
default `HALF_SCORES` on); `shift0`: `GEMM_SHIFT=0`; for the static form also `qdq_shared1` and
`qdq_shared2`: `FP8_QDQ_SHARED=1` and `=2`; for `fp8_per_row` also `fp8_dyn0`
(`FP8_DYNAMIC_INPUTS=0` rollback) and `fp8_dyn2` (`=2`; `base` uses default
`=1`); for `fp16` and `fp8_per_row` also `narrow_int8` and `narrow_fp8`: one
stream with `NARROW_PRODUCTS=int8` and `=fp8`; and for `int4_block32` also
`fold_int4`: one stream with `FOLD_INT4_WEIGHTS=1`). Passing
`--bench_env="<name>:<VAR>=<v>,<VAR>=<v>;<name>:..."` defines runtime
environment sets for built-in graphs and `--bench_model` alike (an empty list
after `:` sets no overrides; an empty value `VAR=` unsets `VAR`). Model runs
generate deterministic inputs (unit-normal floats from a fixed seed, zero
integers) and name cases `"<file-stem> <set>"`. For each case it prints
`FLUX_BENCH_BUILD` (plan bytes, build time), `FLUX_BENCH` (median, minimum and
maximum of 30 executions after 5 warm-up ones, engine bytes,
`device_memory_bytes` from `ICudaEngine::getDeviceMemorySizeV2()`, auxiliary
streams, non-finite outputs), up to `--bench_layers=<n|all>` (default `16`)
`FLUX_BENCH_LAYER` lines of one more execution under a profiler, slowest first,
and the engine inspector's JSON between `FLUX_ENGINE_INFO` markers. It asserts
only that the outputs are finite (not when `FP16_ACTIVATIONS=1` is set).
`--bench_cases=<substring>` runs the cases whose name contains it;
`--bench_build_only` stops after the builds and needs no GPU. Any other
variable of the caller's environment reaches every case, which is how a
further candidate switch is timed.

```bash
bazel build "${GPUFLAGS[@]}" \
  //litert/vendors/nvidia/compiler:flux_lowering_gpu_test \
  //litert/vendors/nvidia/compiler:diffusion_ops_gpu_test \
  //litert/vendors/nvidia/compiler:diffusion_block_bench_gpu_test \
  //litert/vendors/nvidia/dispatch:capture_fallback_dispatch_test \
  //litert/vendors/nvidia/dispatch:process_arena_dispatch_test

LD_LIBRARY_PATH=<trt_rtx_sdk>/lib \
  bazel-bin/litert/vendors/nvidia/compiler/flux_lowering_gpu_test \
  --known_answer_dir=<dir>

LD_LIBRARY_PATH=<trt_rtx_sdk>/lib \
  bazel-bin/litert/vendors/nvidia/compiler/diffusion_ops_gpu_test

LD_LIBRARY_PATH=<trt_rtx_sdk>/lib \
  bazel-bin/litert/vendors/nvidia/compiler/diffusion_block_bench_gpu_test \
  --bench_cases="t80+i4096x1 "

LD_LIBRARY_PATH=<trt_rtx_sdk>/lib \
  bazel-bin/litert/vendors/nvidia/dispatch/capture_fallback_dispatch_test

LD_LIBRARY_PATH=<trt_rtx_sdk>/lib \
  bazel-bin/litert/vendors/nvidia/dispatch/process_arena_dispatch_test
```

### 4. Full-Graph Partition and AOT Compilation Check (No GPU Required)

Build `apply_plugin_main` and `compiler_plugin_so`, then verify strict
single-partition acceptance and AOT plan emission on each `.tflite` graph:

```bash
bazel build "${GPUFLAGS[@]}" \
  //litert/tools:apply_plugin_main \
  //litert/vendors/nvidia/compiler:compiler_plugin_so

PLUGIN_DIR=bazel-bin/litert/vendors/nvidia/compiler

env LD_LIBRARY_PATH=<trt_rtx_sdk>/lib \
  LITERT_NVIDIA_TENSORRT_PARTITION_POLICY=diffusion \
  bazel-bin/litert/tools/apply_plugin_main \
  --cmd=partition \
  --compiler_options_reject_partial_compilation=true \
  --soc_manufacturer=NVIDIA \
  --soc_model=tensorrt-rtx \
  --libs="${PLUGIN_DIR}" \
  --model=<graph.tflite> \
  --o=none

env LD_LIBRARY_PATH=<trt_rtx_sdk>/lib \
  LITERT_NVIDIA_TENSORRT_PARTITION_POLICY=diffusion \
  LITERT_NVIDIA_TENSORRT_AOT_CACHE_DIR=<aot_out_dir> \
  bazel-bin/litert/tools/apply_plugin_main \
  --cmd=apply \
  --soc_manufacturer=NVIDIA \
  --soc_model=tensorrt-rtx \
  --libs="${PLUGIN_DIR}" \
  --model=<graph.tflite> \
  --o=<out.applied.tflite>
```
