# GPU custom operator sample

This sample runs a model with a custom operator on the GPU. The GPU
implementation of the operator is part of the sample, not of LiteRT. The sample
hands it to LiteRT through an environment option, so no LiteRT source or build
file is changed.

The operator is `litert_custom_scale`, a made-up operator that computes
`y = alpha * x`.

| File                         | Content                                      |
| :--------------------------- | :------------------------------------------- |
| `custom_scale_op.h`          | The GPU operator and the function that reads |
:                              : `alpha`                                      :
| `main.cc`                    | Registers the operator, runs the model,      |
:                              : checks the output                            :
| `models/custom_scale.tflite` | A model with one `litert_custom_scale` node, |
:                              : `alpha` = 2.5                                :
| `models/custom_scale.mlir`   | The source that the model file is generated  |
:                              : from                                         :
| `BUILD`                      | The `gpu_custom_op` binary and a test that   |
:                              : runs it                                      :

The sample takes the path of the model file as its only argument. It exits with
0 if the GPU output matches the values computed on the CPU.

To run it, build the `gpu_custom_op` target in this directory and run it with
the path of `models/custom_scale.tflite`, on a machine with a GPU:

```bash
bazel build -c opt //litert/samples/gpu_custom_op:gpu_custom_op
bazel-bin/litert/samples/gpu_custom_op/gpu_custom_op \
  litert/samples/gpu_custom_op/models/custom_scale.tflite
```

The GPU accelerator must be built from source together with the sample. A
prebuilt accelerator does not work. The `BUILD` file links the accelerator for
the target platform:

Platform   | Accelerator
:--------- | :----------------
Linux      | WebGPU
macOS, iOS | Metal
Android    | OpenCL and OpenGL

On Linux the WebGPU accelerator loads the Dawn library at run time. See the
[GPU build instructions](https://github.com/google-ai-edge/LiteRT/blob/main/docs/instructions/GPU_BUILD_INSTRUCTIONS.md)
for how to get it. Windows is not set up in this sample.

For an explanation of each step, see
[Adding a Custom GPU Operator](https://github.com/google-ai-edge/LiteRT/blob/main/ml_drift_delegate/ADDING_CUSTOM_GPU_OP.md).
