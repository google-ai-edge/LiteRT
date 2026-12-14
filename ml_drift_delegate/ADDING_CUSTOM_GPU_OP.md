# Adding a Custom GPU Operator

A custom operator is one that is not in the TFLite built-in set. The model
identifies it by name, and its attributes travel as an opaque byte buffer.

This guide explains how to run such an operator on the GPU without changing any
LiteRT source. You write the operator in your application, put it in a registry,
and pass the registry to LiteRT when you create the environment.

The running example is `litert_custom_scale`, a made-up operator that computes
`y = alpha * x`. The snippets are taken from a test that runs it on a GPU:
[`delegate/ml_drift_custom_op_registry_gpu_test.cc`](delegate/ml_drift_custom_op_registry_gpu_test.cc).

<!-- disableFinding(LINK_RELATIVE_G3DOC) -->

A complete application that does this is in
[`litert/samples/gpu_custom_op/`](../litert/samples/gpu_custom_op/).

If you are adding GPU support for a TFLite built-in operator instead, see
[`ADDING_BUILTIN_GPU_OP.md`](ADDING_BUILTIN_GPU_OP.md).

## Before you start

-   **Build from source.** The registry holds C++ objects from ML Drift, so your
    application and the GPU accelerator must be built together from the same
    source tree. A prebuilt GPU accelerator does not work.
-   **Use the C++ API.** The registry is a C++ class.
-   **The whole model must run on the GPU.** See [Limits](#limits).

## Overview

Step                           | Where
:----------------------------- | :------------------------------------------
1. Write the operator          | Your code, against ML Drift's `OpBase`
2. Read the attributes         | Your code, one function
3. Register and pass to LiteRT | Your code, where you create the environment

The registry is declared in `delegate/ml_drift_custom_op_registry.h`, in the
build target `delegate:ml_drift_custom_op_registry`. Paths are relative to this
directory.

## Step 1: Write the operator

An operator is a class that derives from ML Drift's `OpBase` and implements
`Build()`. `Build()` receives the input tensors and the attributes, adds one or
more GPU kernels to the graph, and returns the output tensors.

```cpp
#include "ml_drift/common/op_api.h"

// output = alpha * input
class CustomScaleOp : public ::ml_drift::OpBase<CustomScaleOp> {
 public:
  MLD_OP_ATTRS(MLD_OP_ATTR(float, alpha, 1.0f);)

  absl::Status Build(::ml_drift::GpuModelBuilder& graph,
                     const std::vector<::ml_drift::TensorHandle>& inputs,
                     Attrs& attrs,
                     std::vector<::ml_drift::TensorHandle>& outputs) const {
    if (inputs.size() != 1) {
      return absl::InvalidArgumentError("CustomScaleOp expects 1 input.");
    }
    auto* op = AppendNewOp(graph, attrs);
    AddSrcTensor(graph, op, "src", inputs[0]);
    outputs = graph.AddTensors({inputs[0].tensor_desc});
    AddDstTensor(graph, op, "dst", outputs[0]);
    op->tensor_to_grid_ = ::ml_drift::TensorToGrid::kWBToX_HDToY_SToZ;
    op->code_ = R"(
MAIN_FUNCTION($0) {
  int X = ucl::GetGlobalId<0>();
  int Y = ucl::GetGlobalId<1>();
  int S = ucl::GetGlobalId<2>();
  if (X >= args.dst.Width() || Y >= args.dst.Height() ||
      S >= args.dst.Slices()) return;
  float4 value = ucl::Convert<float4>(args.src.Read(X, Y, S)) *
                 ucl::Init<float4>(args.alpha);
  args.dst.Write(ucl::Convert<args.dst::type>(value), X, Y, S);
}
)";
    return absl::OkStatus();
  }
};
```

Three things to note:

-   **Attributes are declared once.** `MLD_OP_ATTR(float, alpha, 1.0f)` declares
    the attribute, gives it a default, and makes it available to the shader as
    `args.alpha`.
-   **`Build()` must return one output per output of the node.** Creating the
    model fails otherwise.
-   **The shader above ignores the batch axis** to stay short. The test linked
    at the top shows the version that handles it.

The header comment of `ml_drift/common/op_api.h` documents the `OpBase` API.
Writing the shader itself is covered by the
[ML Drift guide to adding a kernel](https://github.com/google-ai-edge/ml-drift/blob/main/docs/skills/add-new-kernel/SKILL.md).

## Step 2: Read the attributes

The model stores the attributes of a custom operator as raw bytes, usually a
FlexBuffer map. LiteRT cannot know their layout, so you supply a function that
turns the bytes into the attributes that `Build()` receives.

```cpp
absl::StatusOr<::ml_drift::OpAttrs> ReadCustomScaleAttrs(
    absl::Span<const uint8_t> custom_options) {
  if (custom_options.empty()) {
    return absl::InvalidArgumentError("Missing custom options.");
  }
  // The bytes come from the model file, so check them before reading.
  if (!flexbuffers::VerifyBuffer(custom_options.data(),
                                 custom_options.size())) {
    return absl::InvalidArgumentError("Malformed custom options.");
  }
  const auto root =
      flexbuffers::GetRoot(custom_options.data(), custom_options.size());
  if (!root.IsMap()) {
    return absl::InvalidArgumentError("Custom options are not a map.");
  }
  const auto alpha = root.AsMap()["alpha"];
  if (!alpha.IsNumeric()) {
    return absl::InvalidArgumentError("Missing or non-numeric alpha.");
  }
  return ::ml_drift::OpAttrs{{"alpha", alpha.AsFloat()}};
}
```

The bytes come from the model file, so treat them as untrusted: verify the
buffer and check the types before you read a value, as the example does.

Two rules apply to the returned attributes:

-   **Each name must be one the operator declares.** An unknown name is an
    error.
-   **Each value must have exactly the declared type.** For an attribute
    declared as `float`, pass a `float`. A `double` or an `int` is an error.

If the function returns an error, the GPU does not take the node.

You can leave this function out. The operator then gets no attributes from the
model, and each attribute keeps its default.

## Step 3: Register and pass the registry to LiteRT

Register the operator under the name the model uses for it, then pass the
address of the registry in the environment options.

```cpp
litert::ml_drift::MlDriftCustomOpRegistry registry;
auto status = registry.Register<CustomScaleOp>(
    "litert_custom_scale", {.read_attrs = ReadCustomScaleAttrs});
if (!status.ok()) { /* Empty or duplicate name. */ }

const std::vector<litert::EnvironmentOptions::Option> env_options = {
    {litert::EnvironmentOptions::Tag::kMlDriftCustomOpRegistry,
     static_cast<const void*>(&registry)},
};
LITERT_ASSIGN_OR_RETURN(
    auto env,
    litert::Environment::Create(litert::EnvironmentOptions(env_options)));

LITERT_ASSIGN_OR_RETURN(auto options, litert::Options::Create());
options.SetHardwareAccelerators(litert::HwAccelerators::kGpu);
auto model = litert::CompiledModel::Create(env, "model.tflite", options);
```

No GPU option is needed. Lifetimes matter:

-   **Finish every `Register` call before creating the environment.** After that
    the registry is only read.
-   **The registry must outlive the environment.**
-   **The environment must outlive every model created from it.**

### Which nodes the GPU takes

The GPU takes every node with a registered name. To refuse a node, for example
because of its tensor shape, return an error from `Build()`. The node cannot run
anywhere else, so creating the model fails.

## Limits

-   **The whole model must run on the GPU.** The LiteRT runtime has no
    implementation of your operator, so nothing can be left for the CPU. If the
    GPU cannot take a node, creating the model fails. This includes built-in
    operators the GPU does not support.
-   **Passing a registry changes how every model in that environment is
    compiled.** The GPU accelerator switches to its IrModel graph pipeline and
    assumes full delegation, whatever the GPU options say. Use a separate
    environment for models that do not need the registry.
-   **Inputs must be runtime tensors.** A node with a constant input or an
    omitted optional input is rejected.
-   **A registered name replaces the built-in operator of that name.** If the
    GPU accelerator already supports a custom or composite operator with the
    name you register, your operator is used instead, for every model in that
    environment. Pick a name of your own unless you mean to replace one.
-   **Backends.** The path is tested on WebGPU and Vulkan. OpenCL, Metal, and
    OpenGL use the same code but are not covered by a test yet.

## Testing

Run the operator on a real GPU. Build a small model that contains only your
operator, create a compiled model as in step 3, and compare the output with
values computed on the CPU in the test. Run it in both FP32 and FP16 precision.

The test linked at the top does this. It builds the model in memory, so it needs
no model file.

If creating the model fails, the log says why:

-   **"Encountered unresolved custom op"** means the environment the model was
    created with does not carry the registry, or the GPU accelerator was not
    built from the same source tree.
-   **"The registered GPU custom operator ... replaces the operator of that
    name"** is a warning that your operator took the place of one the GPU
    accelerator supports.
-   **A failure that names another operator** means the model has a node the GPU
    cannot run, so the model cannot be fully delegated.
