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
- Weights become MIGraphX literals when the program is built and are stored in the bytecode. Inputs and
  outputs are host-memory tensor buffers handed to MIGraphX with `offload_copy`.

## Run-time configuration

| Variable | Meaning |
|---|---|
| `AMD_MIGRAPHX_LIB` | Path of `libmigraphx_c.so`. Default: `libmigraphx_c.so.3`, then `/opt/rocm/lib`. |
| `AMD_MIGRAPHX_TARGET` | `gpu` (default) or `ref`; used when the host passes no SoC model (JIT). |
| `TMPDIR` | Directory for the temporary `.mxr` files MIGraphX needs. Android has no `/tmp`: set it to a writable directory (`/data/local/tmp` is tried when it is unset). |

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
    --migraphx_lib=system        # AMD_MIGRAPHX_TARGET=ref selects the CPU reference target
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
