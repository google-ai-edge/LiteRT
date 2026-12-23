# AMD (MIGraphX) backend

`libLiteRtCompilerPlugin_AMD.so` partitions a LiteRT model and lowers each partition to a MIGraphX
program; `libLiteRtDispatch_AMD.so` loads that program (serialized bytecode, or a live handle in JIT
mode) and runs it. It plays the role `vendors/nvidia` plays with TensorRT. MIGraphX is loaded with
`dlopen`, so neither library links ROCm.

- Targets (SoC models): `AmdGpu` (MIGraphX `gpu`, ROCm) and `AmdRef` (MIGraphX `ref`, CPU reference).
  There is no AMD NPU (XDNA) path; the plugin claims GPU and NPU only so the runtime routes the model
  through its NPU dispatch path, as `vendors/nvidia` does.
- Ops (fp32 and fp16 unless noted, static shapes): relu, relu6, relu_n1_to_1, logistic, tanh, exp, log,
  sqrt, rsqrt, neg, abs, sin, cos, add, sub, mul, div, maximum, minimum, fully_connected, conv_2d,
  depthwise_conv_2d, average/max pool, softmax (beta 1), reshape, squeeze, expand_dims, concatenation,
  mean, sum, transpose, pad, batch_matmul, slice, broadcast_to, dynamic_update_slice, and the index and
  mask arithmetic of an LLM's attention setup: embedding_lookup, gather_nd (int32 or int64 indices),
  pack (rank-0 scalars too), cast between fp32, fp16, int32, int64 and bool, less, greater, equal,
  not_equal, less_equal, greater_equal, logical_and, select, select_v2, reduce_all. int32 is supported
  for add, sub, mul, maximum and minimum (no fused activation), and reshape, squeeze, expand_dims and
  slice accept int32, int64 and bool tensors. A rank-0 tensor is a `[1]` tensor in MIGraphX. Unsupported
  ops stay on the CPU.
- More element-wise ops: square (also int32), squared_difference, pow, floor, ceil, round (half to
  even), sign, floor_div and floor_mod (also int32; an integer division by zero gives 0 where TFLite
  fails), add_n (also int32), logical_not, logical_or, gelu (exact and tanh approximation),
  hard_swish, elu, leaky_relu, prelu (alpha broadcast to the input), relu_0_to_1, log_softmax,
  l2_normalization (last axis).
- Constant results: zeros_like and fill (any type; fill's value may be a runtime scalar), shape
  (int32 or int64) and range (constant start, limit and delta).
- Reductions and scans over constant axes: reduce_max, reduce_min, reduce_prod (also int32),
  reduce_any, arg_max and arg_min (int32 or int64 result), cumsum (exclusive and reverse, also int32),
  topk_v2 (last axis, constant k).
- Data movement with constant operands (fp, int32 and int64 data unless noted; strided_slice, split,
  split_v, unpack, tile, gather and one_hot also bool): strided_slice
  (begin, end and shrink-axis masks; no ellipsis or new-axis masks), split, split_v, unpack, tile,
  reverse_v2, padv2 (fp or int32, constant value), mirror_pad, gather (batch_dims 0; runtime
  indices), one_hot, scatter_nd (fp or int32; out-of-range index tuples are dropped), segment_sum and
  unsorted_segment_sum/max/min/prod (fp32; rows with an out-of-range id are dropped).
- Spatial (NHWC): transpose_conv, l2_pool_2d, resize_bilinear and resize_nearest_neighbor (align
  corners or half-pixel centers; lowered as gathers), space_to_depth, depth_to_space,
  space_to_batch_nd and batch_to_space_nd.
- Element types (in addition to the above): int8, uint8, int16, uint16, uint32, uint64, bf16 and fp64
  through cast (any pair), element-wise integer arithmetic, compare, select and
  the data-movement ops (reshape family, concatenation, transpose, pad, slice, broadcast_to, pack,
  gather, gather_nd, tile, reverse, space/depth/batch moves, ...). fp16/fp32 rules apply to bf16 and
  fp64 for floating-point ops; fully_connected, conv, pooling, batch_matmul, transpose_conv and
  resize run them in fp32. fp8 (e4m3fn, e5m2) is accepted only by cast and data movement.
- Quantization (read through the compiler context's quantization getters): quantize (fp or
  requantize to int8, uint8, int16), dequantize (int8, uint8, int16, int4/uint4 constants, or fp16),
  per-tensor, per-channel and block-wise (last axis) parameters. Quantized weights of fully_connected,
  conv_2d, depthwise_conv_2d, batch_matmul, transpose_conv and embedding_lookup (int8/uint8, and int4/
  uint4 packed constants with an even last dim) are dequantized in the program (dequantizelinear of the
  weight parameter, int4 through unpack_int4); embedding_lookup dequantizes only the gathered rows.
  Ops with quantized activations run in fp32 between dequantizelinear and quantizelinear, except data
  movement whose operands share one per-tensor quantization, which moves the stored values. MIGraphX
  rounds halves to even where TFLite rounds them away from zero. Not supported: fake_quant (no option
  getters), int4 runtime tensors, quantized padv2 that requantizes.
- Weights are stored in the bytecode and uploaded once per module; programs are compiled without
  `offload_copy`, so they read and write device memory.
- Tensor buffers: for the `gpu` target the dispatch asks for an AMD HIP device buffer first
  (`amd::kHipTensorBufferType` = `kLiteRtTensorBufferTypeUserCustomBuffer + 2`, in `amd_buffer_type.h`)
  and host memory second. LiteRT creates, locks and frees HIP buffers through the custom tensor buffer
  handlers the dispatch library exports (`kLiteRtInterfaceCustomTensorBufferHandlers`); a lock copies
  through a host cache. A HIP buffer is bound to the program without a copy (an output that overlaps an
  input of the same invoke is written through staging memory instead). Host buffers are staged
  through device memory. The `ref` target uses host memory only.
- Invoke queues the host-to-device copies, `migraphx_program_run_async` and the device-to-host copies on
  a non-blocking HIP stream of the invocation context and synchronizes once; without
  `migraphx_program_run_async` or HIP streams it runs synchronously (copy, `migraphx_program_run`,
  `hipDeviceSynchronize`, copy).

## Op coverage

Every op code that `MakePlan` in `compiler/amd_lowering.cc` accepts (subject to the type and shape
rules above); anything else, or any op that fails these checks, stays on the CPU.

- TFLite: abs, add, add_n, arg_max, arg_min, atan2, average_pool_2d, batch_matmul,
  batch_to_space_nd, bitcast (same element size), bitwise_xor (int32), broadcast_args, broadcast_to,
  cast, ceil, concatenation, conv_2d, conv_3d, conv_3d_transpose, cos, cumsum, custom
  (`gated_delta_update` and `gdn_tril_inv`, also with the `custom_call.` prefix), depth_to_space,
  depthwise_conv_2d, dilate (constant dilations), div, dynamic_update_slice, elu, embedding_lookup,
  equal, exp, expand_dims, fill, floor, floor_div, floor_mod, fully_connected, gather, gather_nd,
  gelu, greater, greater_equal, hard_swish, l2_normalization, l2_pool_2d, leaky_relu, less,
  less_equal, local_response_normalization, log, logical_and, logical_not, logical_or, logistic,
  log_softmax, matrix_diag, matrix_set_diag, maximum, max_pool_2d, mean, minimum, mirror_pad, mul,
  neg, non_max_suppression_v4 and _v5 (hard NMS, constant max_output_size, padded results), not_equal,
  one_hot, pack, pad, padv2, pow, prelu, range, rank, reduce_all, reduce_any, reduce_max, reduce_min,
  reduce_prod, relu, relu_0_to_1, relu6, relu_n1_to_1, reshape, resize_bilinear,
  resize_nearest_neighbor, reverse_v2, right_shift (int32), round, rsqrt, scatter_nd, segment_sum,
  select, select_v2, shape, sign, sin, slice, softmax, space_to_batch_nd, space_to_depth,
  sparse_to_dense (constant output shape), split, split_v, sqrt, square, squared_difference,
  squeeze, strided_slice, sub, sum, tanh, tile, topk_v2, transpose, transpose_conv, unique and where
  (constant input only), unpack, unsorted_segment_max/min/prod/sum, zeros_like.
- `gated_delta_update` (Qwen3.5 linear attention, fp32): q/k `[B, Hk, N, Dk]`, v `[B, H, N, Dv]`,
  beta, g, state `[B, H, Dk, Dv]`, optional valid_len; FlexBuffer options `mode` (0 recurrent, unrolled
  for N <= 256; 1 chunked: 64-token chunks through a triangular inverse plus a recurrent tail) and
  `state_dtype` (`float32` only). `gdn_tril_inv`: `(I - strictly_lower(x))^-1 + upper(x)` (fp32).
- StableHLO composite, when the name is one of `odml.rms_norm`, `odml.swiglu`, `odml.short_conv_step`
  (ungated, one token, 2 to 8 taps), `odml.cache_update` (not a ring buffer; key time on axis 2 and
  value time on axis 3, or the same axes named in the attributes), `odml.sdpa_transposed` (key time
  on axis 2, value time on axis 3, no softcap), `odml.gated_delta_block` (fp32, silu or sigmoid
  output gate) and `odml.qkv_norm_rope` (fp32, at least one KV head). Any other composite is left
  unselected, so LiteRT inlines its decomposition and partitions that instead.
- StableHLO (only the ops whose semantics need no attributes): abs, add, and, cbrt, clamp,
  concatenate (axis inferred from the shapes), convert, cosine, divide, dynamic_slice,
  dynamic_update_slice (one partial axis), exponential, floor, iota (rank 1), log, logistic, maximum,
  minimum, multiply, negate, or, power, remainder, reshape, rsqrt, select, shift_left (int32),
  subtract, tanh.

Intentionally unsupported:

| Ops | Reason |
|---|---|
| lstm, unidirectional/bidirectional_sequence_lstm and _rnn, rnn, svdf | No option getters in `LiteRtCompilerContext` (activation, clipping, time-major, rank), so the op cannot be reproduced. |
| reverse_sequence, bucketize, reduce_window | Their options (seq/batch dims, boundaries, reduce function) are not exposed. |
| if, while, call, call_once, delegate | Subgraph indices are not exposed; a partition is one straight-line program. |
| random_uniform, random_standard_normal, multinomial, stablehlo rng_bit_generator | Seeds are not exposed, and the results cannot match TFLite's stateful Philox streams. |
| rfft2d, real, imag, complex_abs | MIGraphX has no complex element type. |
| var_handle, read_variable, assign_variable, hashtable, hashtable_find/import/size | Resource state that lives across invocations. |
| hashtable_lookup, skip_gram, lsh_projection, concat_embeddings, embedding_lookup_sparse | String or hash ops, legacy ops without a TFLite kernel, or an output shape taken from runtime values. |
| densify | The sparsity metadata is not exposed. |
| unique, where with a runtime input | The output shape depends on the data. |
| non_max_suppression_v5 with soft_nms_sigma > 0, or a runtime max_output_size | Soft NMS rescoring is not lowered; a runtime max_output_size gives a dynamic shape. |
| stablehlo compare, slice, pad, transpose, broadcast_in_dim, gather, scatter, convolution, dot_general, reduce, reduce_window, sort, while, case, custom_call | Their attributes (direction, indices, dimension numbers, regions) have no getters. |
| stablehlo composite, other names | Not claimed: LiteRT inlines a composite the plugin does not select, so its decomposition is partitioned instead. The `odml.*` names listed above are selected and lowered directly. |

## Run-time configuration

| Variable | Meaning |
|---|---|
| `LITERT_AMD_MIGRAPHX_LIB` | Path of `libmigraphx_c.so`. Default: `libmigraphx_c.so.3`, then `/opt/rocm/lib`. |
| `LITERT_AMD_MIGRAPHX_TARGET` | `gpu` (default) or `ref`; used when the host passes no SoC model (JIT). |
| `LITERT_AMD_DISPATCH_HIP_LIB` | Path of `libamdhip64.so`, used when HIP cannot be reached through the loaded MIGraphX library. Default: `libamdhip64.so`, `.so.7`, `.so.6`, then `/opt/rocm/lib/libamdhip64.so`. |
| `LITERT_AMD_FP16` | `1` runs all float ops in fp16 (`migraphx_quantize_fp16`); a comma-separated list of MIGraphX op names converts only those. |
| `LITERT_AMD_FC_FP16` | `1` runs the FULLY_CONNECTED matrix products in fp16. |
| `LITERT_AMD_ATTN_FP16` | `1` runs the attention matrix products in fp16. |
| `LITERT_AMD_INT4_GEMV` | `1` uses `amd_int4_gemv` for block-32 INT4 FULLY_CONNECTED ops with one activation row (decode). Needs `AMD_KERNEL_DIR`, see below. |
| `LITERT_AMD_KV_INPLACE` | `1` updates the KV cache (and the GDN state) in place. The caller must bind the same buffer as cache input and output. Needs `AMD_KERNEL_DIR`. |
| `LITERT_AMD_SDPA_DECODE`, `LITERT_AMD_SDPA_PREFILL` | `1` uses the custom attention kernels for a single-token or a multi-token step over an fp16 KV cache. Needs `AMD_KERNEL_DIR`. |
| `LITERT_AMD_GDN` | `1` runs `odml.gated_delta_block` as one custom kernel. Needs `AMD_KERNEL_DIR`. |
| `LITERT_AMD_HIP_GRAPH` | `1` captures a program run as a HIP graph and replays it. |
| `LITERT_AMD_WIDE_GPU` | `0` or `1` overrides the kernel tuning choice, by default made from the compute unit count (16 or more is wide). |
| `LITERT_AMD_LOG_UNSUPPORTED_OPS` | `1` makes the partitioner log, at info level, one line per op it leaves on the CPU: the op index, its op code and, for a composite, its name. |
| `LITERT_AMD_DISPATCH_ASYNC` | `0` forces the synchronous invoke path. |
| `LITERT_AMD_DISPATCH_HIP_BUFFERS` | `0` offers host memory only in the buffer requirements. |
| `LITERT_AMD_DISPATCH_PROFILE` | `1` logs, at info level, one `[amd-prof]` line per invoke with the CPU time of each phase (see `dispatch/dispatch_api.cc`). |
| `TMPDIR` | Directory for the temporary `.mxr` files MIGraphX needs. Android has no `/tmp`: set it to a writable directory (`/data/local/tmp` is tried when it is unset). |

The flags that change the lowering (`FP16`, `FC_FP16`, `ATTN_FP16`, `INT4_GEMV`, `KV_INPLACE`, `SDPA_*`,
`GDN`) take effect when the model is compiled: use a new compilation cache directory after changing one.

The GPU code objects of the custom operators are not part of this repository. Configure CMake with
`-DAMD_KERNEL_DIR=<dir>` to embed them from `amd_int4_gemv_hsaco.inc` and `amd_kv_ops_hsaco.inc`. Without
them, or on a GPU they were not built for, those flags have no effect and the generic MIGraphX lowering is
used.

The plugin and the dispatch library log through LiteRT's logger (`LITERT_LOG`): errors at error level, the two
diagnostics above at info level. Both take the host's minimum log severity from the LiteRT environment options
when it sets one (the default is info), and on Android the messages go to logcat.

## Build and test on Linux

```bash
cmake -S litert/vendors/amd -B build_amd -G Ninja && cmake --build build_amd
(cd build_amd && ctest --output-on-failure)
```

The tests run against a bundled mock of `libmigraphx_c`. Stages 1-4 drive the libraries through a fake
host; stage 5 runs a whole `.tflite` through the prebuilt `libLiteRt.so` in `litert/prebuilt/` and
compares the AMD result with LiteRT's CPU result. On a machine with ROCm:

```bash
build_amd/out/amd_stage4_ops_test --migraphx_lib=system --soc_model=AmdRef
build_amd/out/amd_stage5_model_test --model=litert/test/testdata/mobilenet_v2_1.0_224.tflite \
    --migraphx_lib=system        # LITERT_AMD_MIGRAPHX_TARGET=ref selects the CPU reference target
```

## Build and test on Android

```bash
cmake -S litert/vendors/amd -B build_amd_android -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=x86_64 -DANDROID_PLATFORM=android-26 -DCMAKE_BUILD_TYPE=Release   # or arm64-v8a
cmake --build build_amd_android

D=/data/local/tmp/amd
adb shell mkdir -p $D
adb push build_amd_android/out/. $D/
adb push litert/prebuilt/android_x86_64/libLiteRt.so litert/test/testdata/mobilenet_v2_1.0_224.tflite $D/
adb shell "cd $D && chmod +x amd_* && LD_LIBRARY_PATH=$D TMPDIR=$D ./amd_stage4_ops_test"   # mock
adb shell "cd $D && LD_LIBRARY_PATH=$D:<rocm lib dir> TMPDIR=$D ./amd_stage5_model_test \
  --model=$D/mobilenet_v2_1.0_224.tflite --migraphx_lib=<rocm lib dir>/libmigraphx_c.so.3"
```

Omitting `--migraphx_lib` runs the same test on the mock, which checks the Android build but not MIGraphX.
