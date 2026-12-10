// Copyright 2025 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "ml_drift_delegate/tflite/model_builder.h"

#include <stddef.h>

#include <any>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <optional>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <gmock/gmock.h>  // copybara:comment_replace(gmock) #include "testing/base/public/gmock.h"
#include <gtest/gtest.h>  // copybara:comment_replace(gunit) #include "testing/base/public/gunit.h"
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift_delegate/tflite/model_builder_internal.h"
#include "ml_drift_delegate/tflite/object_reader.h"
#include "ml_drift_delegate/tflite/operation_parser.h"
#include "ml_drift_delegate/tflite/shared_const_tensor_map.h"
#include "ml_drift_delegate/tflite/stub_tflite_context.h"
#include "tflite/builtin_ops.h"
#include "tflite/c/c_api_types.h"
#include "tflite/c/common.h"
#include "tflite/core/c/builtin_op_data.h"
#include "tflite/core/subgraph.h"
#include "tflite/interpreter.h"

// The open-source gtest/gmock don't provide these status macros.
#if !defined(EXPECT_OK)
#define EXPECT_OK(status) EXPECT_THAT(status, ::absl_testing::IsOk())
#endif  // !defined(EXPECT_OK)
#if !defined(ASSERT_OK)
#define ASSERT_OK(status) ASSERT_THAT(status, ::absl_testing::IsOk())
#endif  // !defined(ASSERT_OK)

namespace litert::ml_drift {
namespace {

using ::absl_testing::StatusIs;
using ::testing::_;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::HasSubstr;

class DelegatedInterpreter {
 public:
  explicit DelegatedInterpreter(int num_nodes) {
    exec_plan_ = TfLiteIntArrayCreate(num_nodes);
  }
  virtual ~DelegatedInterpreter() {
    TfLiteIntArrayFree(exec_plan_);
    for (auto params : delegate_params_) {
      TfLiteIntArrayFree(params.nodes_to_replace);
      TfLiteIntArrayFree(params.input_tensors);
      TfLiteIntArrayFree(params.output_tensors);
    }
  }

  // Get the TfLiteContext to be mocked for swapping out functions that have to
  // be called inside delegate (i.e. in delegate kernel mode).
  TfLiteContext* context() { return interpreter_.primary_subgraph().context(); }

  // node(int) and registration(int) are used to implement
  // GetNodeAndRegistration.  We can't implement those using
  //   TfLiteContext *context = interpreter_.primary_subgraph().context();
  //   context->GetNodeAndRegistration(context, &node, &registration);
  // here, because calling GetNodeAndRegistration from within it's own
  // implementation would lead to an infinite loop.
  // Instead, we just call node_and_registration and use a const_cast.
  // These const_casts are a bit ugly, but I think less ugly than exposing
  // the private GetNodeAndRegistration method in Subgraph as public,
  // or making this class a friend of Subgraph.
  TfLiteNode* node(int index) {
    const std::pair<TfLiteNode, TfLiteRegistration>* node_and_registration =
        interpreter_.primary_subgraph().node_and_registration(index);
    return const_cast<TfLiteNode*>(&node_and_registration->first);
  }
  TfLiteRegistration* registration(int index) {
    const std::pair<TfLiteNode, TfLiteRegistration>* node_and_registration =
        interpreter_.primary_subgraph().node_and_registration(index);
    return const_cast<TfLiteRegistration*>(&node_and_registration->second);
  }

  TfLiteIntArray* exec_plan() {
    // This simulates how TFLite's GetExecutionPlan invalidates previous
    // output before returning new data.
    const int num_nodes = exec_plan_->size;
    TfLiteIntArray* new_array = TfLiteIntArrayCreate(num_nodes);
    std::memcpy(new_array->data, exec_plan_->data, num_nodes * sizeof(int32_t));
    TfLiteIntArrayFree(exec_plan_);
    exec_plan_ = new_array;
    return exec_plan_;
  }
  TfLiteDelegateParams* add_delegate_params() {
    delegate_params_.push_back(TfLiteDelegateParams());
    return &delegate_params_.back();
  }
  TfLiteDelegateParams* delegate_params() { return &delegate_params_.front(); }
  int num_delegate_params() { return delegate_params_.size(); }
  tflite::Interpreter& interpreter() { return interpreter_; }

 protected:
  tflite::Interpreter interpreter_;

 private:
  // The manually-set execution plan for this delegated interpreter.
  TfLiteIntArray* exec_plan_ = nullptr;

  // The TfLiteDelegateParams object that's manually populated inside the mocked
  // TfLiteContext::PreviewDelegatePartitioning.
  std::vector<TfLiteDelegateParams> delegate_params_;
};

// TODO: b/350098405 - Fix this test when shared tensors are supported.
TEST(DISABLED_ModelBuilderTest, SharedTensorsTest) {
  DelegatedInterpreter interpreter = DelegatedInterpreter(0);
  ::ml_drift::GraphFloat32 graph;
  SharedConstTensorsMap shared_tensors;
  TfLiteContext* context = interpreter.context();
  EXPECT_NE(context, nullptr);

  TfLiteDelegateParams* params = interpreter.add_delegate_params();
  params->nodes_to_replace = TfLiteIntArrayCreate(1);
  params->nodes_to_replace->data[0] = 2;
  params->input_tensors = TfLiteIntArrayCreate(2);
  params->input_tensors->data[0] = 1;
  params->input_tensors->data[1] = 3;
  params->output_tensors = TfLiteIntArrayCreate(1);
  params->output_tensors->data[0] = 4;

  const TfLiteRegistration reg = {nullptr, nullptr, nullptr,
                                  nullptr, nullptr, kTfLiteBuiltinDequantize};
  EXPECT_EQ(interpreter.interpreter().AddNodeWithParameters(
                /*inputs=*/{0}, /*outputs=*/{1}, /*init_data=*/nullptr,
                /*init_data_size=*/0, /*builtin_data=*/nullptr,
                /*registration=*/&reg),
            kTfLiteError);
  EXPECT_FALSE(BuildFinalModel(context, params, /*options=*/{}, &graph,
                               /*quant_conversion_map=*/nullptr,
                               &shared_tensors)
                   .ok());
  TfLiteIntArrayFree(params->nodes_to_replace);
  TfLiteIntArrayFree(params->input_tensors);
  TfLiteIntArrayFree(params->output_tensors);
}

void* alloc_builtin_data(TfLiteBuiltinOperator op) {
  switch (op) {
    case kTfLiteBuiltinAdd:
      return static_cast<void*>(new TfLiteAddParams());
    case kTfLiteBuiltinMul:
      return static_cast<void*>(new TfLiteMulParams());
    case kTfLiteBuiltinSub:
      return static_cast<void*>(new TfLiteSubParams());
    case kTfLiteBuiltinDiv:
      return static_cast<void*>(new TfLiteDivParams());
    case kTfLiteBuiltinSplit: {
      TfLiteSplitParams* params = new TfLiteSplitParams();
      params->num_splits = 2;
      return static_cast<void*>(params);
    }
    default:
      return malloc(sizeof(int));
  }
}

class InterpreterFp16 : public DelegatedInterpreter {
 public:
  explicit InterpreterFp16(TfLiteBuiltinOperator op,
                           bool const_dequantize_inputs = true)
      : DelegatedInterpreter(3) {
    void* builtin_data = alloc_builtin_data(op);

    EXPECT_EQ(interpreter_.AddTensors(5), kTfLiteOk);
    EXPECT_EQ(interpreter_.SetInputs({0, 2}), kTfLiteOk);
    EXPECT_EQ(interpreter_.SetOutputs({4}), kTfLiteOk);

    // Add a Dequantize Node.
    const TfLiteRegistration reg_dequant0 = {
        nullptr, nullptr, nullptr, nullptr, nullptr, kTfLiteBuiltinDequantize};
    EXPECT_EQ(interpreter_.AddNodeWithParameters(
                  /*inputs=*/{0}, /*outputs=*/{1}, /*init_data=*/nullptr,
                  /*init_data_size=*/0, /*builtin_data=*/nullptr,
                  /*registration=*/&reg_dequant0),
              kTfLiteOk);

    // Add a Dequantize Node.
    const TfLiteRegistration reg_dequant1 = {
        nullptr, nullptr, nullptr, nullptr, nullptr, kTfLiteBuiltinDequantize};
    EXPECT_EQ(interpreter_.AddNodeWithParameters(
                  /*inputs=*/{2}, /*outputs=*/{3}, /*init_data=*/nullptr,
                  /*init_data_size=*/0, /*builtin_data=*/nullptr,
                  /*registration=*/&reg_dequant1),
              kTfLiteOk);

    // Add a node that GPU delegate can parse.
    const TfLiteRegistration reg_op0 = {
        [](TfLiteContext* context, const char* buffer, size_t length) {
          return reinterpret_cast<void*>(new int(1));
        },
        [](TfLiteContext* context, void* buffer) {
          delete reinterpret_cast<int*>(buffer);
        },
        nullptr,
        nullptr,
        nullptr,
        op};

    EXPECT_EQ(interpreter_.AddNodeWithParameters(
                  /*inputs=*/{1, 3}, /*outputs=*/{4}, /*init_data=*/nullptr,
                  /*init_data_size=*/0,
                  /*builtin_data=*/builtin_data,
                  /*registration=*/&reg_op0),
              kTfLiteOk);

    // Set inputs to Dequantize node to the fp16 type, and outputs
    // to fp32 type.
    const std::vector<int> dims = {1};
    TfLiteQuantization quantization;
    quantization.type = kTfLiteNoQuantization;
    EXPECT_EQ(
        interpreter_.SetTensorParametersReadWrite(
            0, TfLiteType::kTfLiteFloat16, "t0", dims, quantization, false),
        kTfLiteOk);
    EXPECT_EQ(
        interpreter_.SetTensorParametersReadWrite(
            2, TfLiteType::kTfLiteFloat16, "t2", dims, quantization, false),
        kTfLiteOk);
    if (const_dequantize_inputs) {
      // This simulates the dequantize inputs being constants in the graph.
      // If this is not true, FP16GraphPartitionHelper should not consider the
      // corresponding DEQUANTIZE ops.
      auto* tensor0 = interpreter_.tensor(0);
      auto* tensor2 = interpreter_.tensor(2);
      tensor0->allocation_type = kTfLiteMmapRo;
      tensor0->data.raw_const = reinterpret_cast<const char*>(&fp16_const_);
      tensor0->bytes = sizeof(fp16_const_);
      tensor2->allocation_type = kTfLiteMmapRo;
      tensor2->data.raw_const = reinterpret_cast<const char*>(&fp16_const_);
      tensor2->bytes = sizeof(fp16_const_);
    }
    EXPECT_EQ(
        interpreter_.SetTensorParametersReadWrite(
            1, TfLiteType::kTfLiteFloat32, "t1", dims, quantization, false),
        kTfLiteOk);
    EXPECT_EQ(
        interpreter_.SetTensorParametersReadWrite(
            3, TfLiteType::kTfLiteFloat32, "t3", dims, quantization, false),
        kTfLiteOk);

    EXPECT_EQ(
        interpreter_.SetTensorParametersReadWrite(
            4, TfLiteType::kTfLiteFloat32, "t4", dims, quantization, false),
        kTfLiteOk);

    exec_plan()->data[0] = 0;
    exec_plan()->data[1] = 1;
    exec_plan()->data[2] = 2;
  }

 private:
  uint16_t fp16_const_ = 0;
};

// **NOTE**: we have several interpreter instances created at global scope to
// test *exactly* the GetOpsToReplace function alone, and not the sequence of
// function calls that includes GetOpsToReplace when calling
// ModifyGraphWithDelegate. A TfLiteContext is needed to test GetOpsToReplace,
// but TfLiteContexts intentionally make it difficult to call certain functions
// in a non-delegate context (see tensorflow/lite/subgraph/subgraph.cc for
// details) We create our own GetExecutionPlan, GetNodeAndRegistration and
// PreviewDelegatePartitioning lambdas inside each test, but we can't use local
// captures without changing the function signature. Therefore, this test data
// lives at global scope in order to be accessible inside the lambda.

InterpreterFp16* interpreter_fp16_add_op =
    new InterpreterFp16(kTfLiteBuiltinAdd);

TEST(ModelBuilderTest, GetOpsToReplaceAcceptsFp16DequantizeNodes) {
  // Before pruning, the graph has three nodes:
  //
  //   t0 (FP16) -> DequantNode -> t1 (FP32) -> Add -> t4
  //   t2 (FP16) -> DequantNode -> t3 (FP32) --/
  //
  // OpsToReplace should choose all three nodes for replacement, and
  // the graph on the GPU will look like this (no Dequants):
  //
  //   t0 (FP16) --> Add -> t4
  //   t2 (FP16) --/
  //
  TfLiteContext* context = interpreter_fp16_add_op->context();

  // These functions are meant to be called inside delegates. Swap out
  // for similar functions to permit direct calling of GetOpsToReplace.
  context->GetExecutionPlan = [](struct TfLiteContext* context,
                                 TfLiteIntArray** execution_plan) {
    *execution_plan = interpreter_fp16_add_op->exec_plan();
    return kTfLiteOk;
  };
  context->GetNodeAndRegistration = [](struct TfLiteContext*, int node_index,
                                       TfLiteNode** node,
                                       TfLiteRegistration** registration) {
    *node = interpreter_fp16_add_op->node(node_index);
    *registration = interpreter_fp16_add_op->registration(node_index);
    return kTfLiteOk;
  };
  context->PreviewDelegatePartitioning =
      [](struct TfLiteContext* context, const TfLiteIntArray* nodes_to_replace,
         TfLiteDelegateParams** partition_params_array, int* num_partitions) {
        // The partitioner should accept only the Add op initially.
        EXPECT_EQ(nodes_to_replace->size, 1);
        // Single partition output.
        auto params = interpreter_fp16_add_op->add_delegate_params();
        params->nodes_to_replace = TfLiteIntArrayCreate(1);
        params->nodes_to_replace->data[0] = 2;
        params->input_tensors = TfLiteIntArrayCreate(2);
        params->input_tensors->data[0] = 1;
        params->input_tensors->data[1] = 3;
        params->output_tensors = TfLiteIntArrayCreate(1);
        params->output_tensors->data[0] = 4;

        *partition_params_array = interpreter_fp16_add_op->delegate_params();
        *num_partitions = interpreter_fp16_add_op->num_delegate_params();
        return kTfLiteOk;
      };

  TfLiteIntArray* ops_to_replace = GetOpsToReplace(context);

  // Ensure all nodes are delegated, and the ADD op has FP16 inputs.
  EXPECT_EQ(ops_to_replace->size, 3);
  TfLiteNode* node = nullptr;
  TfLiteRegistration* registration = nullptr;
  context->GetNodeAndRegistration(context, /**node_id**/ 2, &node,
                                  &registration);
  EXPECT_EQ(context->tensors[node->inputs->data[0]].type,
            TfLiteType::kTfLiteFloat16);
  EXPECT_EQ(context->tensors[node->inputs->data[1]].type,
            TfLiteType::kTfLiteFloat16);
  TfLiteIntArrayFree(ops_to_replace);
}

InterpreterFp16* interpreter_fp16_non_constant =
    new InterpreterFp16(kTfLiteBuiltinAdd, /*const_dequantize_inputs=*/false);

// Same as GetOpsToReplaceAcceptsFp16DequantizeNodes, but the DEQUANTIZE inputs
// are not constant. As a result, we don't allow the delegate to accept them.
TEST(ModelBuilderTest, GetOpsToReplaceRejectsNonConstantFp16DequantizeNodes) {
  TfLiteContext* context = interpreter_fp16_non_constant->context();

  // These functions are meant to be called inside delegates. Swap out
  // for similar functions to permit direct calling of GetOpsToReplace.
  context->GetExecutionPlan = [](struct TfLiteContext* context,
                                 TfLiteIntArray** execution_plan) {
    *execution_plan = interpreter_fp16_non_constant->exec_plan();
    return kTfLiteOk;
  };
  context->GetNodeAndRegistration = [](struct TfLiteContext*, int node_index,
                                       TfLiteNode** node,
                                       TfLiteRegistration** registration) {
    *node = interpreter_fp16_non_constant->node(node_index);
    *registration = interpreter_fp16_non_constant->registration(node_index);
    return kTfLiteOk;
  };
  context->PreviewDelegatePartitioning =
      [](struct TfLiteContext* context, const TfLiteIntArray* nodes_to_replace,
         TfLiteDelegateParams** partition_params_array, int* num_partitions) {
        // The partitioner should accept only the Add op initially.
        EXPECT_EQ(nodes_to_replace->size, 1);
        // Single partition output.
        auto params = interpreter_fp16_non_constant->add_delegate_params();
        params->nodes_to_replace = TfLiteIntArrayCreate(1);
        params->nodes_to_replace->data[0] = 2;
        params->input_tensors = TfLiteIntArrayCreate(2);
        params->input_tensors->data[0] = 1;
        params->input_tensors->data[1] = 3;
        params->output_tensors = TfLiteIntArrayCreate(1);
        params->output_tensors->data[0] = 4;

        *partition_params_array =
            interpreter_fp16_non_constant->delegate_params();
        *num_partitions = interpreter_fp16_non_constant->num_delegate_params();
        return kTfLiteOk;
      };

  TfLiteIntArray* ops_to_replace = GetOpsToReplace(context);

  // Only ADD is delegated, with FP32 (dequantized) inputs.
  EXPECT_EQ(ops_to_replace->size, 1);
  TfLiteNode* node = nullptr;
  TfLiteRegistration* registration = nullptr;
  context->GetNodeAndRegistration(context, ops_to_replace->data[0], &node,
                                  &registration);
  EXPECT_EQ(context->tensors[node->inputs->data[0]].type,
            TfLiteType::kTfLiteFloat32);
  EXPECT_EQ(context->tensors[node->inputs->data[1]].type,
            TfLiteType::kTfLiteFloat32);
  TfLiteIntArrayFree(ops_to_replace);
}

InterpreterFp16* interpreter_fp16_unsupported_op =
    new InterpreterFp16(kTfLiteBuiltinSegmentSum);

TEST(ModelBuilderTest, GetOpsToReplaceRejectsFp16DequantizeNodes) {
  // Before pruning, the graph has three nodes:
  //
  //   t0 (FP16) -> DequantNode -> t1 (FP32) -> SegmentSum Op -> t4
  //   t2 (FP16) -> DequantNode -> t3 (FP32) --/
  //
  // Because there is no GPU equivalent for the SegmentSum op, we don't choose
  // any nodes.

  TfLiteContext* context = interpreter_fp16_unsupported_op->context();
  // These functions are meant to be called inside delegates. Swap out
  // for similar functions to permit direct calling of GetOpsToReplace.
  context->GetExecutionPlan = [](struct TfLiteContext* context,
                                 TfLiteIntArray** execution_plan) {
    *execution_plan = interpreter_fp16_unsupported_op->exec_plan();
    return kTfLiteOk;
  };
  context->GetNodeAndRegistration = [](struct TfLiteContext*, int node_index,
                                       TfLiteNode** node,
                                       TfLiteRegistration** registration) {
    *node = interpreter_fp16_unsupported_op->node(node_index);
    *registration = interpreter_fp16_unsupported_op->registration(node_index);
    return kTfLiteOk;
  };
  context->PreviewDelegatePartitioning =
      [](struct TfLiteContext* context, const TfLiteIntArray* nodes_to_replace,
         TfLiteDelegateParams** partition_params_array, int* num_partitions) {
        // No selected nodes.
        EXPECT_EQ(nodes_to_replace->size, 0);
        *partition_params_array = nullptr;
        *num_partitions = 0;
        return kTfLiteOk;
      };

  TfLiteIntArray* ops_to_replace = GetOpsToReplace(context);

  // No nodes were found to replace.
  EXPECT_EQ(ops_to_replace->size, 0);
  // Inputs to the SegmentSum op are still fp32.
  TfLiteNode* node = nullptr;
  TfLiteRegistration* registration = nullptr;
  const int kUnsupportedOpIndex = 2;
  context->GetNodeAndRegistration(context, kUnsupportedOpIndex, &node,
                                  &registration);
  EXPECT_EQ(context->tensors[node->inputs->data[0]].type,
            TfLiteType::kTfLiteFloat32);
  EXPECT_EQ(context->tensors[node->inputs->data[1]].type,
            TfLiteType::kTfLiteFloat32);
  TfLiteIntArrayFree(ops_to_replace);
}

class InterpreterFp32 : public DelegatedInterpreter {
 public:
  InterpreterFp32() : DelegatedInterpreter(2) {
    void* builtin_data = alloc_builtin_data(kTfLiteBuiltinAdd);
    EXPECT_EQ(interpreter_.AddTensors(4), kTfLiteOk);
    EXPECT_EQ(interpreter_.SetInputs({0, 2}), kTfLiteOk);
    EXPECT_EQ(interpreter_.SetOutputs({3}), kTfLiteOk);

    // Add a Dequantize Node with uint8 input.
    const TfLiteRegistration reg_dequant0 = {/*init=*/nullptr,
                                             /*free=*/nullptr,
                                             /*prepare=*/nullptr,
                                             /*invoke=*/nullptr,
                                             /*profiling_string=*/nullptr,
                                             kTfLiteBuiltinDequantize};
    EXPECT_EQ(interpreter_.AddNodeWithParameters(
                  /*inputs=*/{0}, /*outputs=*/{1}, /*init_data=*/nullptr,
                  /*init_data_size=*/0, /*builtin_data=*/nullptr,
                  /*registration=*/&reg_dequant0),
              kTfLiteOk);

    // Add a node that GPU delegate can parse.
    const TfLiteRegistration reg_add0 = {
        [](TfLiteContext* context, const char* buffer, size_t length) {
          return reinterpret_cast<void*>(new int(1));
        },
        [](TfLiteContext* context, void* buffer) {
          delete reinterpret_cast<int*>(buffer);
        },
        nullptr,
        nullptr,
        nullptr,
        kTfLiteBuiltinAdd};
    EXPECT_EQ(interpreter_.AddNodeWithParameters(
                  /*inputs=*/{1, 2}, /*outputs=*/{3}, /*init_data=*/nullptr,
                  /*init_data_size=*/0,
                  /*builtin_data=*/builtin_data,
                  /*registration=*/&reg_add0),
              kTfLiteOk);

    const std::vector<int> dims = {1};
    TfLiteQuantization quantization;
    quantization.type = kTfLiteNoQuantization;
    EXPECT_EQ(interpreter_.SetTensorParametersReadWrite(
                  0, TfLiteType::kTfLiteUInt8, "t0", dims, quantization, false),
              kTfLiteOk);
    EXPECT_EQ(
        interpreter_.SetTensorParametersReadWrite(
            1, TfLiteType::kTfLiteFloat32, "t1", dims, quantization, false),
        kTfLiteOk);
    EXPECT_EQ(
        interpreter_.SetTensorParametersReadWrite(
            2, TfLiteType::kTfLiteFloat32, "t2", dims, quantization, false),
        kTfLiteOk);

    EXPECT_EQ(
        interpreter_.SetTensorParametersReadWrite(
            3, TfLiteType::kTfLiteFloat32, "t3", dims, quantization, false),
        kTfLiteOk);

    exec_plan()->data[0] = 0;
    exec_plan()->data[1] = 1;
  }
};

InterpreterFp32* interpreter_fp32 = new InterpreterFp32();

TEST(ModelBuilderTest, GetOpsToReplaceDoesNotPruneUint8) {
  // A graph with a Dequant node with uint8 input is not pruned. As this op is
  // currently not supported on the GPU. Therefore, the Dequant op will be
  // scheduled to run on the CPU while the remaining supported op Add on the
  // GPU.
  //
  //   t0 (uint8) --> Dequant --> t1 (FP32) --> Add -> t3
  //                              t2 (FP32) --/
  //
  TfLiteContext* context = interpreter_fp32->context();

  // These functions are meant to be called inside delegates. Swap out
  // for similar functions to permit direct calling of GetOpsToReplace.
  context->GetExecutionPlan = [](struct TfLiteContext* context,
                                 TfLiteIntArray** execution_plan) {
    *execution_plan = interpreter_fp32->exec_plan();
    return kTfLiteOk;
  };
  context->GetNodeAndRegistration = [](struct TfLiteContext*, int node_index,
                                       TfLiteNode** node,
                                       TfLiteRegistration** registration) {
    *node = interpreter_fp32->node(node_index);
    *registration = interpreter_fp32->registration(node_index);
    return kTfLiteOk;
  };
  context->PreviewDelegatePartitioning =
      [](struct TfLiteContext* context, const TfLiteIntArray* nodes_to_replace,
         TfLiteDelegateParams** partition_params_array, int* num_partitions) {
        auto params = interpreter_fp32->add_delegate_params();
        params->nodes_to_replace = TfLiteIntArrayCreate(1);
        params->nodes_to_replace->data[0] = 1;
        params->input_tensors = TfLiteIntArrayCreate(2);
        params->input_tensors->data[0] = 1;
        params->input_tensors->data[1] = 2;
        params->output_tensors = TfLiteIntArrayCreate(1);
        params->output_tensors->data[0] = 3;

        *partition_params_array = interpreter_fp32->delegate_params();
        *num_partitions = interpreter_fp32->num_delegate_params();
        return kTfLiteOk;
      };

  TfLiteIntArray* ops_to_replace = GetOpsToReplace(context);

  // As the Dequant op is not pruned and the ADD op could run on GPU, we have
  // 1 partition.
  EXPECT_EQ(ops_to_replace->size, 1);
  // ADD at index 1.
  EXPECT_EQ(1, ops_to_replace->data[0]);

  TfLiteIntArrayFree(ops_to_replace);
}

class Interpreter2Fp32 : public DelegatedInterpreter {
 public:
  Interpreter2Fp32() : DelegatedInterpreter(4) {
    void* builtin_data = alloc_builtin_data(kTfLiteBuiltinAdd);
    EXPECT_EQ(interpreter_.AddTensors(8), kTfLiteOk);
    EXPECT_EQ(interpreter_.SetInputs({0, 2, 4, 6}), kTfLiteOk);
    EXPECT_EQ(interpreter_.SetOutputs({7}), kTfLiteOk);

    // Add a Dequantize Node with uint8 input.
    const TfLiteRegistration reg_dequant = {/*init=*/nullptr,
                                            /*free=*/nullptr,
                                            /*prepare=*/nullptr,
                                            /*invoke=*/nullptr,
                                            /*profiling_string=*/nullptr,
                                            kTfLiteBuiltinDequantize};
    EXPECT_EQ(interpreter_.AddNodeWithParameters(
                  /*inputs=*/{0}, /*outputs=*/{1}, /*init_data=*/nullptr,
                  /*init_data_size=*/0, /*builtin_data=*/nullptr,
                  /*registration=*/&reg_dequant),
              kTfLiteOk);

    // Add an ADD node that GPU delegate can parse.
    const TfLiteRegistration reg_add0 = {
        [](TfLiteContext* context, const char* buffer, size_t length) {
          return reinterpret_cast<void*>(new int(1));
        },
        [](TfLiteContext* context, void* buffer) {
          delete reinterpret_cast<int*>(buffer);
        },
        nullptr,
        nullptr,
        nullptr,
        kTfLiteBuiltinAdd};
    EXPECT_EQ(interpreter_.AddNodeWithParameters(
                  /*inputs=*/{1, 2}, /*outputs=*/{3}, /*init_data=*/nullptr,
                  /*init_data_size=*/0,
                  /*builtin_data=*/builtin_data,
                  /*registration=*/&reg_add0),
              kTfLiteOk);

    // Add a Pack Node that GPU delegate doesn't support
    const TfLiteRegistration reg_pack = {/*init=*/nullptr,
                                         /*free=*/nullptr,
                                         /*prepare=*/nullptr,
                                         /*invoke=*/nullptr,
                                         /*profiling_string=*/nullptr,
                                         kTfLiteBuiltinPack};
    EXPECT_EQ(interpreter_.AddNodeWithParameters(
                  /*inputs=*/{3, 4}, /*outputs=*/{5}, /*init_data=*/nullptr,
                  /*init_data_size=*/0, /*builtin_data=*/nullptr,
                  /*registration=*/&reg_pack),
              kTfLiteOk);

    const TfLiteRegistration reg_add1 = {
        [](TfLiteContext* context, const char* buffer, size_t length) {
          return reinterpret_cast<void*>(new int[2]);
        },
        [](TfLiteContext* context, void* buffer) {
          delete reinterpret_cast<int*>(buffer);
        },
        nullptr,
        nullptr,
        nullptr,
        kTfLiteBuiltinAdd};
    EXPECT_EQ(interpreter_.AddNodeWithParameters(
                  /*inputs=*/{5, 6}, /*outputs=*/{7}, /*init_data=*/nullptr,
                  /*init_data_size=*/0,
                  /*builtin_data=*/builtin_data,
                  /*registration=*/&reg_add1),
              kTfLiteOk);

    std::vector<int> dims = {1};
    TfLiteQuantization quantization;
    quantization.type = kTfLiteNoQuantization;
    EXPECT_EQ(interpreter_.SetTensorParametersReadWrite(
                  0, TfLiteType::kTfLiteUInt8, "t0", dims, quantization, false),
              kTfLiteOk);
    EXPECT_EQ(
        interpreter_.SetTensorParametersReadWrite(
            1, TfLiteType::kTfLiteFloat32, "t1", dims, quantization, false),
        kTfLiteOk);
    EXPECT_EQ(
        interpreter_.SetTensorParametersReadWrite(
            2, TfLiteType::kTfLiteFloat32, "t2", dims, quantization, false),
        kTfLiteOk);
    EXPECT_EQ(
        interpreter_.SetTensorParametersReadWrite(
            3, TfLiteType::kTfLiteFloat32, "t3", dims, quantization, false),
        kTfLiteOk);
    EXPECT_EQ(
        interpreter_.SetTensorParametersReadWrite(
            4, TfLiteType::kTfLiteFloat32, "t4", dims, quantization, false),
        kTfLiteOk);

    dims.push_back(2);
    EXPECT_EQ(
        interpreter_.SetTensorParametersReadWrite(
            5, TfLiteType::kTfLiteFloat32, "t5", dims, quantization, false),
        kTfLiteOk);
    EXPECT_EQ(
        interpreter_.SetTensorParametersReadWrite(
            6, TfLiteType::kTfLiteFloat32, "t6", dims, quantization, false),
        kTfLiteOk);

    EXPECT_EQ(
        interpreter_.SetTensorParametersReadWrite(
            7, TfLiteType::kTfLiteFloat32, "t7", dims, quantization, false),
        kTfLiteOk);

    exec_plan()->data[0] = 0;
    exec_plan()->data[1] = 1;
    exec_plan()->data[2] = 2;
    exec_plan()->data[3] = 3;
  }
};

Interpreter2Fp32* interpreter2_fp32 = new Interpreter2Fp32();

TEST(ModelBuilderTest, GetOpsToReplaceMultiplePartitions) {
  // A graph with a Dequant node with uint8 input, a Pack node are not pruned.
  // As these ops are currently not supported on the GPU, they will be scheduled
  // to run on the CPU while the remaining supported op Add on the GPU.
  //
  //   t0 (uint8) -> Dequant(0) -> t1 (FP32) -> Add(1) -> t3 (FP32) -> PACK (2)
  //                               t2 (FP32) -/           t4 (FP32) -/
  //   PACK (2) -> t5 (FP32) -> Add(3) -> t7
  //            -> t6 (FP32) -/
  //
  TfLiteContext* context = interpreter2_fp32->context();

  // These functions are meant to be called inside delegates. Swap out
  // for similar functions to permit direct calling of GetOpsToReplace.
  context->GetExecutionPlan = [](struct TfLiteContext* context,
                                 TfLiteIntArray** execution_plan) {
    *execution_plan = interpreter2_fp32->exec_plan();
    return kTfLiteOk;
  };
  context->GetNodeAndRegistration = [](struct TfLiteContext*, int node_index,
                                       TfLiteNode** node,
                                       TfLiteRegistration** registration) {
    *node = interpreter2_fp32->node(node_index);
    *registration = interpreter2_fp32->registration(node_index);
    return kTfLiteOk;
  };
  context->PreviewDelegatePartitioning =
      [](struct TfLiteContext* context, const TfLiteIntArray* nodes_to_replace,
         TfLiteDelegateParams** partition_params_array, int* num_partitions) {
        auto params = interpreter2_fp32->add_delegate_params();
        params->nodes_to_replace = TfLiteIntArrayCreate(1);
        params->nodes_to_replace->data[0] = 1;
        params->input_tensors = TfLiteIntArrayCreate(2);
        params->input_tensors->data[0] = 1;
        params->input_tensors->data[1] = 2;
        params->output_tensors = TfLiteIntArrayCreate(1);
        params->output_tensors->data[0] = 3;

        params = interpreter2_fp32->add_delegate_params();
        params->nodes_to_replace = TfLiteIntArrayCreate(1);
        params->nodes_to_replace->data[0] = 3;
        params->input_tensors = TfLiteIntArrayCreate(2);
        params->input_tensors->data[0] = 5;
        params->input_tensors->data[1] = 6;
        params->output_tensors = TfLiteIntArrayCreate(1);
        params->output_tensors->data[0] = 7;

        *partition_params_array = interpreter2_fp32->delegate_params();
        *num_partitions = interpreter2_fp32->num_delegate_params();
        return kTfLiteOk;
      };

  TfLiteIntArray* ops_to_replace = GetOpsToReplace(
      context, /*allow_quant_ops=*/false, /*max_delegated_partitions*/ 2);

  // As the Dequant op is not pruned and the ADD op could run on GPU, we have
  // 2 partitions with an ADD each (op #1 and op #3).
  ASSERT_EQ(ops_to_replace->size, 2);
  EXPECT_THAT(absl::MakeConstSpan(ops_to_replace->data, 2),
              testing::UnorderedElementsAre(1, 3));

  TfLiteIntArrayFree(ops_to_replace);
}

class InterpreterMultiNode : public DelegatedInterpreter {
 public:
  explicit InterpreterMultiNode(bool both_ops_supported = true)
      : DelegatedInterpreter(5) {
    void* builtin_data = alloc_builtin_data(kTfLiteBuiltinAdd);
    EXPECT_EQ(interpreter_.AddTensors(8), kTfLiteOk);
    EXPECT_EQ(interpreter_.SetInputs({0, 1, 2}), kTfLiteOk);
    EXPECT_EQ(interpreter_.SetOutputs({6, 7}), kTfLiteOk);

    // Add 3 Dequantize Nodes with float16 input.
    for (int i = 0; i < 3; ++i) {
      const TfLiteRegistration reg_dequant = {/*init=*/nullptr,
                                              /*free=*/nullptr,
                                              /*prepare=*/nullptr,
                                              /*invoke=*/nullptr,
                                              /*profiling_string=*/nullptr,
                                              kTfLiteBuiltinDequantize};
      EXPECT_EQ(interpreter_.AddNodeWithParameters(
                    /*inputs=*/{i}, /*outputs=*/{i + 3}, /*init_data=*/nullptr,
                    /*init_data_size=*/0, /*builtin_data=*/nullptr,
                    /*registration=*/&reg_dequant),
                kTfLiteOk);
    }

    if (both_ops_supported) {
      // Add 2 ADD ops.
      const TfLiteRegistration reg_add0 = {
          [](TfLiteContext* context, const char* buffer, size_t length) {
            return reinterpret_cast<void*>(new int(1));
          },
          [](TfLiteContext* context, void* buffer) {
            delete reinterpret_cast<int*>(buffer);
          },
          nullptr,
          nullptr,
          nullptr,
          kTfLiteBuiltinAdd};
      EXPECT_EQ(interpreter_.AddNodeWithParameters(
                    /*inputs=*/{4, 5}, /*outputs=*/{7}, /*init_data=*/nullptr,
                    /*init_data_size=*/0,
                    /*builtin_data=*/builtin_data,
                    /*registration=*/&reg_add0),
                kTfLiteOk);

      const TfLiteRegistration reg_add1 = {
          [](TfLiteContext* context, const char* buffer, size_t length) {
            return reinterpret_cast<void*>(new int(1));
          },
          [](TfLiteContext* context, void* buffer) {
            delete reinterpret_cast<int*>(buffer);
          },
          nullptr,
          nullptr,
          nullptr,
          kTfLiteBuiltinAdd};
      EXPECT_EQ(interpreter_.AddNodeWithParameters(
                    /*inputs=*/{3, 4}, /*outputs=*/{6}, /*init_data=*/nullptr,
                    /*init_data_size=*/0,
                    /*builtin_data=*/builtin_data,
                    /*registration=*/&reg_add1),
                kTfLiteOk);
    } else {
      // Add the SEGMENT_SUM op node that GPU delegate doesn't support.
      const TfLiteRegistration reg_unsupported = {
          [](TfLiteContext* context, const char* buffer, size_t length) {
            return reinterpret_cast<void*>(new int(1));
          },
          [](TfLiteContext* context, void* buffer) {
            delete reinterpret_cast<int*>(buffer);
          },
          nullptr,
          nullptr,
          nullptr,
          kTfLiteBuiltinSegmentSum};
      EXPECT_EQ(interpreter_.AddNodeWithParameters(
                    /*inputs=*/{3, 4}, /*outputs=*/{6}, /*init_data=*/nullptr,
                    /*init_data_size=*/0,
                    /*builtin_data=*/builtin_data,
                    /*registration=*/&reg_unsupported),
                kTfLiteOk);

      // Add the ADD op node that GPU delegate supports.
      const TfLiteRegistration reg_add0 = {
          [](TfLiteContext* context, const char* buffer, size_t length) {
            return reinterpret_cast<void*>(new int(1));
          },
          [](TfLiteContext* context, void* buffer) {
            delete reinterpret_cast<int*>(buffer);
          },
          nullptr,
          nullptr,
          nullptr,
          kTfLiteBuiltinAdd};
      EXPECT_EQ(interpreter_.AddNodeWithParameters(
                    /*inputs=*/{4, 5}, /*outputs=*/{7}, /*init_data=*/nullptr,
                    /*init_data_size=*/0,
                    /*builtin_data=*/builtin_data,
                    /*registration=*/&reg_add0),
                kTfLiteOk);
    }
    const std::vector<int> dims = {1};
    TfLiteQuantization quantization;
    quantization.type = kTfLiteNoQuantization;
    EXPECT_EQ(
        interpreter_.SetTensorParametersReadWrite(
            0, TfLiteType::kTfLiteFloat16, "t0", dims, quantization, false),
        kTfLiteOk);
    EXPECT_EQ(
        interpreter_.SetTensorParametersReadWrite(
            1, TfLiteType::kTfLiteFloat16, "t1", dims, quantization, false),
        kTfLiteOk);
    EXPECT_EQ(
        interpreter_.SetTensorParametersReadWrite(
            2, TfLiteType::kTfLiteFloat16, "t2", dims, quantization, false),
        kTfLiteOk);
    // Simulate DEQUANTIZE inputs being constants.
    auto* tensor0 = interpreter_.tensor(0);
    auto* tensor1 = interpreter_.tensor(1);
    auto* tensor2 = interpreter_.tensor(2);
    tensor0->allocation_type = kTfLiteMmapRo;
    tensor0->data.raw_const = reinterpret_cast<const char*>(&fp16_const_);
    tensor0->bytes = sizeof(fp16_const_);
    tensor1->allocation_type = kTfLiteMmapRo;
    tensor1->data.raw_const = reinterpret_cast<const char*>(&fp16_const_);
    tensor1->bytes = sizeof(fp16_const_);
    tensor2->allocation_type = kTfLiteMmapRo;
    tensor2->data.raw_const = reinterpret_cast<const char*>(&fp16_const_);
    tensor2->bytes = sizeof(fp16_const_);
    EXPECT_EQ(
        interpreter_.SetTensorParametersReadWrite(
            3, TfLiteType::kTfLiteFloat32, "t3", dims, quantization, false),
        kTfLiteOk);
    EXPECT_EQ(
        interpreter_.SetTensorParametersReadWrite(
            4, TfLiteType::kTfLiteFloat32, "t4", dims, quantization, false),
        kTfLiteOk);
    EXPECT_EQ(
        interpreter_.SetTensorParametersReadWrite(
            5, TfLiteType::kTfLiteFloat32, "t5", dims, quantization, false),
        kTfLiteOk);
    EXPECT_EQ(
        interpreter_.SetTensorParametersReadWrite(
            6, TfLiteType::kTfLiteFloat32, "t6", dims, quantization, false),
        kTfLiteOk);
    EXPECT_EQ(
        interpreter_.SetTensorParametersReadWrite(
            7, TfLiteType::kTfLiteFloat32, "t7", dims, quantization, false),
        kTfLiteOk);

    exec_plan()->data[0] = 0;
    exec_plan()->data[1] = 1;
    exec_plan()->data[2] = 2;
    exec_plan()->data[3] = 3;
    exec_plan()->data[4] = 4;
  }

 private:
  uint16_t fp16_const_ = 0;
};

InterpreterMultiNode* interpreter_mn =
    new InterpreterMultiNode(/*both_ops_supported*/ false);

TEST(ModelBuilderTest,
     GetOpsToReplaceSelectsCorrectFp16Nodes_SingleDelegatedPartition) {
  // A graph with three Dequant nodes feeding two ops, 'Add' and 'SegmentSum'.
  // 'Add' can be replaced by the GPU delegate, but 'SegmentSum' can not.
  //   t0 (FP16) --> Dequant(0) --> t3 (FP32) --> SegmentSum(3) -> t6
  //   t1 (FP16) --> Dequant(1) --> t4 (FP32) --/
  //                                          --\
  //   t3 (FP16) --> Dequant(2) --> t5 (FP32) --> Add(4) -> t7
  //
  //  OpsToReplace should ONLY accept 'Add'.
  TfLiteContext* context = interpreter_mn->context();

  // These functions are meant to be called inside delegates. Swap out
  // for similar functions to permit direct calling of GetOpsToReplace.
  context->GetExecutionPlan = [](struct TfLiteContext* context,
                                 TfLiteIntArray** execution_plan) {
    *execution_plan = interpreter_mn->exec_plan();
    return kTfLiteOk;
  };
  context->GetNodeAndRegistration = [](struct TfLiteContext*, int node_index,
                                       TfLiteNode** node,
                                       TfLiteRegistration** registration) {
    *node = interpreter_mn->node(node_index);
    *registration = interpreter_mn->registration(node_index);
    return kTfLiteOk;
  };
  context->PreviewDelegatePartitioning =
      [](struct TfLiteContext* context, const TfLiteIntArray* nodes_to_replace,
         TfLiteDelegateParams** partition_params_array, int* num_partitions) {
        // The FP16GraphPartitioner should only mark the ADD op as accepted.
        EXPECT_EQ(nodes_to_replace->size, 1);
        EXPECT_EQ(nodes_to_replace->data[0], 4);
        // Single partition.
        auto params = interpreter_mn->add_delegate_params();
        params->nodes_to_replace = TfLiteIntArrayCreate(1);
        params->nodes_to_replace->data[0] = 4;
        params->input_tensors = TfLiteIntArrayCreate(2);
        params->input_tensors->data[0] = 1;
        params->input_tensors->data[1] = 3;
        params->output_tensors = TfLiteIntArrayCreate(1);
        params->output_tensors->data[0] = 7;

        *partition_params_array = interpreter_mn->delegate_params();
        *num_partitions = interpreter_mn->num_delegate_params();
        return kTfLiteOk;
      };

  TfLiteIntArray* ops_to_replace = GetOpsToReplace(context);

  EXPECT_EQ(ops_to_replace->size, 1);
  // Op at index 4 is the Add op.
  EXPECT_EQ(ops_to_replace->data[0], 4);
  // Verify that Add op has fp16 inputs.
  TfLiteNode* node = nullptr;
  TfLiteRegistration* registration = nullptr;
  context->GetNodeAndRegistration(context, ops_to_replace->data[0], &node,
                                  &registration);
  EXPECT_EQ(context->tensors[node->inputs->data[0]].type,
            TfLiteType::kTfLiteFloat16);
  EXPECT_EQ(context->tensors[node->inputs->data[1]].type,
            TfLiteType::kTfLiteFloat16);
  TfLiteIntArrayFree(ops_to_replace);
}

InterpreterMultiNode* interpreter_mn2 =
    new InterpreterMultiNode(/*both_ops_supported*/ true);

TEST(ModelBuilderTest,
     GetOpsToReplaceSelectsCorrectFp16Nodes_MultiDelegatePartitions) {
  // A graph with three Dequant nodes feeding two Add ops.
  //   t0 (FP16) --> Dequant(0) --> t3 (FP32) --> Add(3) -> t6
  //   t1 (FP16) --> Dequant(1) --> t4 (FP32) --/
  //                                          --\
  //   t3 (FP16) --> Dequant(2) --> t5 (FP32) --> Add(4) -> t7
  //
  // In this test case, we purposely partition Add(3) & Add(4) into different
  // partitions from the runtime. However, since all non-DEQUANT ops are
  // delegated, the partitioner suggests delegating the DEQUANTs too.

  TfLiteContext* context = interpreter_mn2->context();

  // These functions are meant to be called inside delegates. Swap out
  // for similar functions to permit direct calling of GetOpsToReplace.
  context->GetExecutionPlan = [](struct TfLiteContext* context,
                                 TfLiteIntArray** execution_plan) {
    *execution_plan = interpreter_mn2->exec_plan();
    return kTfLiteOk;
  };
  context->GetNodeAndRegistration = [](struct TfLiteContext*, int node_index,
                                       TfLiteNode** node,
                                       TfLiteRegistration** registration) {
    *node = interpreter_mn2->node(node_index);
    *registration = interpreter_mn2->registration(node_index);
    return kTfLiteOk;
  };

  context->PreviewDelegatePartitioning =
      [](struct TfLiteContext* context, const TfLiteIntArray* nodes_to_replace,
         TfLiteDelegateParams** partition_params_array, int* num_partitions) {
        // The FP16GraphPartitioner should only mark both ADD ops as accepted.
        EXPECT_EQ(nodes_to_replace->size, 2);
        EXPECT_EQ(nodes_to_replace->data[0], 3);
        EXPECT_EQ(nodes_to_replace->data[1], 4);
        // Technically, both ADD ops should end up in the same partition.
        // But we put them in different partitions to test post-processing with
        // DEQUANTIZE nodes.
        // First partition with Add(3).
        auto params = interpreter_mn2->add_delegate_params();
        params->nodes_to_replace = TfLiteIntArrayCreate(1);
        params->nodes_to_replace->data[0] = 3;
        params->input_tensors = TfLiteIntArrayCreate(2);
        params->input_tensors->data[0] = 3;
        params->input_tensors->data[1] = 4;
        params->output_tensors = TfLiteIntArrayCreate(1);
        params->output_tensors->data[0] = 6;
        // Second partition with Add(4).
        params = interpreter_mn2->add_delegate_params();
        params->nodes_to_replace = TfLiteIntArrayCreate(1);
        params->nodes_to_replace->data[0] = 4;
        params->input_tensors = TfLiteIntArrayCreate(2);
        params->input_tensors->data[0] = 4;
        params->input_tensors->data[1] = 5;
        params->output_tensors = TfLiteIntArrayCreate(1);
        params->output_tensors->data[0] = 7;

        *partition_params_array = interpreter_mn2->delegate_params();
        *num_partitions = interpreter_mn2->num_delegate_params();
        return kTfLiteOk;
      };

  TfLiteIntArray* ops_to_replace = GetOpsToReplace(
      context, /*allow_quant_ops*/ false, /*max_delegated_partitions*/ 2);

  // All ops should be selected.
  EXPECT_EQ(ops_to_replace->size, 5);

  TfLiteNode* node = nullptr;
  TfLiteRegistration* registration = nullptr;
  // Verify that both Add ops have fp16 inputs.
  context->GetNodeAndRegistration(context, /**node_index**/ 3, &node,
                                  &registration);
  EXPECT_EQ(context->tensors[node->inputs->data[0]].type,
            TfLiteType::kTfLiteFloat16);
  EXPECT_EQ(context->tensors[node->inputs->data[1]].type,
            TfLiteType::kTfLiteFloat16);
  context->GetNodeAndRegistration(context, /**node_index**/ 4, &node,
                                  &registration);
  EXPECT_EQ(context->tensors[node->inputs->data[0]].type,
            TfLiteType::kTfLiteFloat16);
  EXPECT_EQ(context->tensors[node->inputs->data[1]].type,
            TfLiteType::kTfLiteFloat16);
  TfLiteIntArrayFree(ops_to_replace);
}

// Adds the pattern:
//
// float -> QUANTIZE -> ADD -> DEQUANTIZE -> float
// float -> QUANTIZE ----^
//
// The tensors between the QUANTIZE & DEQUANTIZE nodes are int8.
class InterpreterQuantized : public DelegatedInterpreter {
 public:
  InterpreterQuantized() : DelegatedInterpreter(4) {
    void* builtin_data = alloc_builtin_data(kTfLiteBuiltinAdd);
    EXPECT_EQ(interpreter_.AddTensors(6), kTfLiteOk);
    EXPECT_EQ(interpreter_.SetInputs({0, 3}), kTfLiteOk);
    EXPECT_EQ(interpreter_.SetOutputs({5}), kTfLiteOk);

    // QUANTIZE 1
    const TfLiteRegistration reg_quant0 = {/*init=*/nullptr,
                                           /*free=*/nullptr,
                                           /*prepare=*/nullptr,
                                           /*invoke=*/nullptr,
                                           /*profiling_string=*/nullptr,
                                           kTfLiteBuiltinQuantize};
    EXPECT_EQ(interpreter_.AddNodeWithParameters(
                  /*inputs=*/{0}, /*outputs=*/{1}, /*init_data=*/nullptr,
                  /*init_data_size=*/0, /*builtin_data=*/nullptr,
                  /*registration=*/&reg_quant0),
              kTfLiteOk);

    // QUANTIZE 2
    const TfLiteRegistration reg_quant1 = {/*init=*/nullptr,
                                           /*free=*/nullptr,
                                           /*prepare=*/nullptr,
                                           /*invoke=*/nullptr,
                                           /*profiling_string=*/nullptr,
                                           kTfLiteBuiltinQuantize};
    EXPECT_EQ(interpreter_.AddNodeWithParameters(
                  /*inputs=*/{3}, /*outputs=*/{2}, /*init_data=*/nullptr,
                  /*init_data_size=*/0, /*builtin_data=*/nullptr,
                  /*registration=*/&reg_quant1),
              kTfLiteOk);

    // ADD
    const TfLiteRegistration reg_add0 = {
        [](TfLiteContext* context, const char* buffer, size_t length) {
          return reinterpret_cast<void*>(new int(1));
        },
        [](TfLiteContext* context, void* buffer) {
          delete reinterpret_cast<int*>(buffer);
        },
        nullptr,
        nullptr,
        nullptr,
        kTfLiteBuiltinAdd};
    EXPECT_EQ(interpreter_.AddNodeWithParameters(
                  /*inputs=*/{1, 2}, /*outputs=*/{4}, /*init_data=*/nullptr,
                  /*init_data_size=*/0,
                  /*builtin_data=*/builtin_data,
                  /*registration=*/&reg_add0),
              kTfLiteOk);

    // DEQUANTIZE
    const TfLiteRegistration reg_dequant0 = {/*init=*/nullptr,
                                             /*free=*/nullptr,
                                             /*prepare=*/nullptr,
                                             /*invoke=*/nullptr,
                                             /*profiling_string=*/nullptr,
                                             kTfLiteBuiltinDequantize};
    EXPECT_EQ(interpreter_.AddNodeWithParameters(
                  /*inputs=*/{4}, /*outputs=*/{5}, /*init_data=*/nullptr,
                  /*init_data_size=*/0, /*builtin_data=*/nullptr,
                  /*registration=*/&reg_dequant0),
              kTfLiteOk);

    const std::vector<int> dims = {1, 3, 3, 2};

    // Input & output tensors are floating-point.
    TfLiteQuantization no_quantization;
    no_quantization.type = kTfLiteNoQuantization;
    EXPECT_EQ(
        interpreter_.SetTensorParametersReadWrite(
            0, TfLiteType::kTfLiteFloat32, "t0", dims, no_quantization, false),
        kTfLiteOk);
    EXPECT_EQ(
        interpreter_.SetTensorParametersReadWrite(
            3, TfLiteType::kTfLiteFloat32, "t3", dims, no_quantization, false),
        kTfLiteOk);
    EXPECT_EQ(
        interpreter_.SetTensorParametersReadWrite(
            5, TfLiteType::kTfLiteFloat32, "t5", dims, no_quantization, false),
        kTfLiteOk);
    // Other tensors are int8.
    float scale = 0.5f;
    int32_t zero_point = 12;
    TfLiteQuantization rw_quantization;
    rw_quantization.type = kTfLiteAffineQuantization;
    auto* rw_affine_quantization = static_cast<TfLiteAffineQuantization*>(
        malloc(sizeof(TfLiteAffineQuantization)));
    rw_affine_quantization->scale = TfLiteFloatArrayCreate(1);
    rw_affine_quantization->zero_point = TfLiteIntArrayCreate(1);
    rw_affine_quantization->scale->data[0] = scale;
    rw_affine_quantization->zero_point->data[0] = zero_point;
    rw_quantization.params = rw_affine_quantization;
    EXPECT_EQ(
        interpreter_.SetTensorParametersReadWrite(
            1, TfLiteType::kTfLiteInt8, "t1", dims, rw_quantization, false),
        kTfLiteOk);
    EXPECT_EQ(
        interpreter_.SetTensorParametersReadWrite(
            2, TfLiteType::kTfLiteInt8, "t2", dims, rw_quantization, false),
        kTfLiteOk);

    EXPECT_EQ(
        interpreter_.SetTensorParametersReadWrite(
            4, TfLiteType::kTfLiteInt8, "t4", dims, rw_quantization, false),
        kTfLiteOk);

    exec_plan()->data[0] = 0;
    exec_plan()->data[1] = 1;
    exec_plan()->data[2] = 2;
    exec_plan()->data[3] = 3;
  }
};

class InterpreterSimpleAdd : public DelegatedInterpreter {
 public:
  InterpreterSimpleAdd() : DelegatedInterpreter(1) {
    void* builtin_data = alloc_builtin_data(kTfLiteBuiltinAdd);
    EXPECT_EQ(interpreter_.AddTensors(3), kTfLiteOk);
    EXPECT_EQ(interpreter_.SetInputs({0, 1}), kTfLiteOk);
    EXPECT_EQ(interpreter_.SetOutputs({2}), kTfLiteOk);

    const TfLiteRegistration reg_add = {nullptr, nullptr, nullptr,
                                        nullptr, nullptr, kTfLiteBuiltinAdd};
    EXPECT_EQ(interpreter_.AddNodeWithParameters(
                  /*inputs=*/{0, 1}, /*outputs=*/{2}, /*init_data=*/nullptr,
                  /*init_data_size=*/0, builtin_data,
                  /*registration=*/&reg_add),
              kTfLiteOk);

    const std::vector<int> dims = {1, 1, 1, 1};
    TfLiteQuantization quantization;
    quantization.type = kTfLiteNoQuantization;
    for (int i = 0; i < 3; ++i) {
      EXPECT_EQ(interpreter_.SetTensorParametersReadWrite(
                    i, TfLiteType::kTfLiteFloat32, "t", dims, quantization),
                kTfLiteOk);
    }
    exec_plan()->data[0] = 0;
  }
};

InterpreterSimpleAdd* interpreter_simple_add = new InterpreterSimpleAdd();

TEST(ModelBuilderTest, BuildModel_SimpleAdd) {
  TfLiteContext* context = interpreter_simple_add->context();

  ::ml_drift::GraphFloat32 graph;
  TfLiteDelegateParams params;
  params.nodes_to_replace = TfLiteIntArrayCreate(1);
  params.nodes_to_replace->data[0] = 0;
  params.input_tensors = TfLiteIntArrayCreate(2);
  params.input_tensors->data[0] = 0;
  params.input_tensors->data[1] = 1;
  params.output_tensors = TfLiteIntArrayCreate(1);
  params.output_tensors->data[0] = 2;

  context->GetExecutionPlan = [](struct TfLiteContext* context,
                                 TfLiteIntArray** execution_plan) {
    *execution_plan = interpreter_simple_add->exec_plan();
    return kTfLiteOk;
  };
  context->GetNodeAndRegistration = [](struct TfLiteContext*, int node_index,
                                       TfLiteNode** node,
                                       TfLiteRegistration** registration) {
    *node = interpreter_simple_add->node(node_index);
    *registration = interpreter_simple_add->registration(node_index);
    return kTfLiteOk;
  };

  EXPECT_TRUE(BuildModel(context, &params, /*options=*/{}, &graph).ok());
  EXPECT_EQ(graph.nodes().size(), 1);
  EXPECT_EQ(
      ::ml_drift::OperationTypeFromString(graph.nodes()[0]->operation.type),
      ::ml_drift::OperationType::kAdd);

  TfLiteIntArrayFree(params.nodes_to_replace);
  TfLiteIntArrayFree(params.input_tensors);
  TfLiteIntArrayFree(params.output_tensors);
}

class InterpreterEmbeddingLookupBlockwise : public DelegatedInterpreter {
 public:
  InterpreterEmbeddingLookupBlockwise() : DelegatedInterpreter(1) {
    EXPECT_EQ(interpreter_.AddTensors(4), kTfLiteOk);
    EXPECT_EQ(interpreter_.SetInputs({0}), kTfLiteOk);
    EXPECT_EQ(interpreter_.SetOutputs({3}), kTfLiteOk);

    const TfLiteRegistration reg_op = {nullptr, nullptr,
                                       nullptr, nullptr,
                                       nullptr, kTfLiteBuiltinEmbeddingLookup};
    EXPECT_EQ(interpreter_.AddNodeWithParameters(
                  /*inputs=*/{0, 1}, /*outputs=*/{3}, /*init_data=*/nullptr,
                  /*init_data_size=*/0, /*builtin_data=*/nullptr,
                  /*registration=*/&reg_op),
              kTfLiteOk);

    const std::vector<int> indices_dims = {1, 10};
    const std::vector<int> weights_dims = {100, 64};
    const std::vector<int> scale_dims = {100, 2};
    const std::vector<int> output_dims = {1, 10, 64};

    TfLiteQuantization no_quantization;
    no_quantization.type = kTfLiteNoQuantization;

    EXPECT_EQ(interpreter_.SetTensorParametersReadWrite(
                  0, TfLiteType::kTfLiteInt32, "indices", indices_dims,
                  no_quantization, false),
              kTfLiteOk);

    EXPECT_EQ(interpreter_.SetTensorParametersReadWrite(
                  2, TfLiteType::kTfLiteFloat32, "scale", scale_dims,
                  no_quantization, false),
              kTfLiteOk);
    interpreter_.tensor(2)->allocation_type = kTfLiteMmapRo;
    interpreter_.tensor(2)->bytes = 100 * 2 * sizeof(float);
    interpreter_.tensor(2)->data.raw =
        static_cast<char*>(malloc(interpreter_.tensor(2)->bytes));

    TfLiteQuantization blockwise_quantization;
    blockwise_quantization.type = kTfLiteBlockwiseQuantization;
    auto* blockwise_params = static_cast<TfLiteBlockwiseQuantization*>(
        malloc(sizeof(TfLiteBlockwiseQuantization)));
    blockwise_params->scale = 2;
    blockwise_params->zero_point = -1;
    blockwise_params->blocksize = 32;
    blockwise_quantization.params = blockwise_params;

    EXPECT_EQ(interpreter_.SetTensorParametersReadWrite(
                  1, TfLiteType::kTfLiteInt8, "weights", weights_dims,
                  blockwise_quantization, false),
              kTfLiteOk);
    interpreter_.tensor(1)->allocation_type = kTfLiteMmapRo;
    interpreter_.tensor(1)->bytes = 100 * 64;
    interpreter_.tensor(1)->data.raw =
        static_cast<char*>(malloc(interpreter_.tensor(1)->bytes));

    EXPECT_EQ(interpreter_.SetTensorParametersReadWrite(
                  3, TfLiteType::kTfLiteFloat32, "output", output_dims,
                  no_quantization, false),
              kTfLiteOk);

    exec_plan()->data[0] = 0;
  }

  ~InterpreterEmbeddingLookupBlockwise() override {
    free(interpreter_.tensor(2)->data.raw);
    free(interpreter_.tensor(1)->data.raw);
  }
};

TEST(ModelBuilderTest, BuildModel_EmbeddingLookupBlockwiseQuantized) {
  static auto* interpreter = new InterpreterEmbeddingLookupBlockwise();
  TfLiteContext* context = interpreter->context();

  ::ml_drift::GraphFloat32 graph;
  TfLiteDelegateParams params;
  params.nodes_to_replace = TfLiteIntArrayCreate(1);
  params.nodes_to_replace->data[0] = 0;
  params.input_tensors = TfLiteIntArrayCreate(1);
  params.input_tensors->data[0] = 0;
  params.output_tensors = TfLiteIntArrayCreate(1);
  params.output_tensors->data[0] = 3;

  context->GetExecutionPlan = [](struct TfLiteContext* context,
                                 TfLiteIntArray** execution_plan) {
    *execution_plan = interpreter->exec_plan();
    return kTfLiteOk;
  };
  context->GetNodeAndRegistration = [](struct TfLiteContext*, int node_index,
                                       TfLiteNode** node,
                                       TfLiteRegistration** registration) {
    *node = interpreter->node(node_index);
    *registration = interpreter->registration(node_index);
    return kTfLiteOk;
  };

  SharedConstTensorsMap shared_tensors;
  TensorIndexToBufferIdMap tensor_to_buffer_id_map;
  tensor_to_buffer_id_map[1] =
      100;  // weights tensor (index 1) is shared with buffer ID 100

  EXPECT_TRUE(BuildFinalModel(context, &params, /*options=*/{}, &graph,
                              /*quant_conversion_map=*/nullptr, &shared_tensors,
                              &tensor_to_buffer_id_map,
                              /*tensor_to_external_buffer_id_map=*/nullptr)
                  .ok());

  ASSERT_EQ(graph.nodes().size(), 1);
  EXPECT_EQ(
      ::ml_drift::OperationTypeFromString(graph.nodes()[0]->operation.type),
      ::ml_drift::OperationType::kEmbeddingLookup);

  auto attr = std::any_cast<::ml_drift::EmbeddingLookupAttributes>(
      graph.nodes()[0]->operation.attributes);
  EXPECT_EQ(attr.weights_type,
            ::ml_drift::EmbeddingLookupAttributes::WeightsType::kInt8);
  EXPECT_EQ(attr.original_weights_shape.o, 100);
  EXPECT_EQ(attr.original_weights_shape.i, 64);
  EXPECT_EQ(attr.scale_zp_shape.o, 100);
  EXPECT_EQ(attr.scale_zp_shape.i, 2);  // 64 / 32 = 2

  ASSERT_EQ(shared_tensors.size(), 1);
  auto shared_tensor_info = shared_tensors.begin()->second;
  EXPECT_EQ(shared_tensor_info.tflite_tensor_id, 1);
  EXPECT_EQ(shared_tensor_info.global_id, 100);

  TfLiteIntArrayFree(params.nodes_to_replace);
  TfLiteIntArrayFree(params.input_tensors);
  TfLiteIntArrayFree(params.output_tensors);

  delete interpreter;
  interpreter = nullptr;
}

// Consumes input 1, a constant shared across subgraphs, through a value it adds
// to the graph itself instead of reading it through the ObjectReader, as the
// moe_experts parser does for its expert weights and block scales.
class SharedConstantInputParser : public TFLiteOperationParser {
 public:
  void Parse(const TfLiteNode* tflite_node,
             const TfLiteRegistration* registration,
             ::ml_drift::GraphFloat32* graph, ObjectReader* reader) final {
    ::ml_drift::Node* node = graph->NewNode();
    node->operation.type = "shared_constant_consumer";
    reader->AddInput(node, 0);
    reader->AllowSharingInput(1);
    const ObjectReader::ConstantInputSharingInfo share =
        reader->GetSharingInfoByNodeInputIndex(1);
    ASSERT_TRUE(share.IsShared());
    const TfLiteTensor* tensor = reader->GetInputTensor(1);
    ::ml_drift::Value* value = graph->NewValue();
    value->tensor.type = ::ml_drift::DataType::kInt8;
    value->tensor.shape =
        ::ml_drift::BHWC(tensor->dims->data[0], 1, 1, tensor->dims->data[1]);
    value->tensor.ref = reader->GetTensorId(1);
    graph->AddConsumer(node->id, value->id);
    reader->SetSharedTensor(value->id, share.PreferredId(),
                            reader->GetTensorId(1), /*dequant_forced=*/false,
                            /*layout=*/std::nullopt);
    reader->AddOutputs(node);
  }

  absl::Status IsSupported(const TfLiteContext* context,
                           const TfLiteNode* tflite_node,
                           const TfLiteRegistration* registration) final {
    return absl::OkStatus();
  }
};

class SharedConstantInputParserFactory
    : public TFLiteStablehloCompositeParserFactory {
 public:
  std::unique_ptr<TFLiteOperationParser> Create(
      std::string_view op_name) override {
    return std::make_unique<SharedConstantInputParser>();
  }
  bool SupportsIntegerTypes(std::string_view op_name) override {
    return op_name == kOpName;
  }
  bool SupportsBoolTypes(std::string_view op_name) override { return false; }

  static constexpr char kOpName[] = "shared_constant_consumer";
};

class InterpreterSharedConstantInput : public DelegatedInterpreter {
 public:
  InterpreterSharedConstantInput() : DelegatedInterpreter(1) {
    EXPECT_EQ(interpreter_.AddTensors(3), kTfLiteOk);
    EXPECT_EQ(interpreter_.SetInputs({0}), kTfLiteOk);
    EXPECT_EQ(interpreter_.SetOutputs({2}), kTfLiteOk);

    TfLiteRegistration reg_op = {};
    reg_op.builtin_code = kTfLiteBuiltinCustom;
    reg_op.custom_name = SharedConstantInputParserFactory::kOpName;
    EXPECT_EQ(interpreter_.AddNodeWithParameters(
                  /*inputs=*/{0, 1}, /*outputs=*/{2}, /*init_data=*/nullptr,
                  /*init_data_size=*/0, /*builtin_data=*/nullptr,
                  /*registration=*/&reg_op),
              kTfLiteOk);

    TfLiteQuantization no_quantization;
    no_quantization.type = kTfLiteNoQuantization;
    EXPECT_EQ(interpreter_.SetTensorParametersReadWrite(
                  0, TfLiteType::kTfLiteFloat32, "src", {1, 1, 1, 8},
                  no_quantization, false),
              kTfLiteOk);
    EXPECT_EQ(interpreter_.SetTensorParametersReadWrite(
                  1, TfLiteType::kTfLiteInt8, "weights", {4, 8},
                  no_quantization, false),
              kTfLiteOk);
    interpreter_.tensor(1)->allocation_type = kTfLiteMmapRo;
    interpreter_.tensor(1)->bytes = 4 * 8;
    interpreter_.tensor(1)->data.raw =
        static_cast<char*>(calloc(interpreter_.tensor(1)->bytes, 1));
    EXPECT_EQ(interpreter_.SetTensorParametersReadWrite(
                  2, TfLiteType::kTfLiteFloat32, "dst", {1, 1, 1, 4},
                  no_quantization, false),
              kTfLiteOk);

    exec_plan()->data[0] = 0;
  }

  ~InterpreterSharedConstantInput() override {
    free(interpreter_.tensor(1)->data.raw);
  }
};

TEST(ModelBuilderTest,
     BuildModel_SharedConstantAddedByParserGetsNoValueOfItsOwn) {
  static auto* interpreter = new InterpreterSharedConstantInput();
  TfLiteContext* context = interpreter->context();

  TfLiteDelegateParams params;
  params.nodes_to_replace = TfLiteIntArrayCreate(1);
  params.nodes_to_replace->data[0] = 0;
  params.input_tensors = TfLiteIntArrayCreate(1);
  params.input_tensors->data[0] = 0;
  params.output_tensors = TfLiteIntArrayCreate(1);
  params.output_tensors->data[0] = 2;

  context->GetExecutionPlan = [](struct TfLiteContext* context,
                                 TfLiteIntArray** execution_plan) {
    *execution_plan = interpreter->exec_plan();
    return kTfLiteOk;
  };
  context->GetNodeAndRegistration = [](struct TfLiteContext*, int node_index,
                                       TfLiteNode** node,
                                       TfLiteRegistration** registration) {
    *node = interpreter->node(node_index);
    *registration = interpreter->registration(node_index);
    return kTfLiteOk;
  };

  SharedConstTensorsMap shared_tensors;
  TensorIndexToBufferIdMap tensor_to_buffer_id_map;
  tensor_to_buffer_id_map[1] = 100;  // The weights are shared.
  SharedConstantInputParserFactory parser_factory;
  ::ml_drift::GraphFloat32 graph;
  ASSERT_OK(BuildFinalModel(context, &params, /*options=*/{}, &graph,
                            /*quant_conversion_map=*/nullptr, &shared_tensors,
                            &tensor_to_buffer_id_map,
                            /*tensor_to_external_buffer_id_map=*/nullptr,
                            &parser_factory));

  // The weights have exactly one value, the parser's, and every value is used:
  // a value with neither producer nor consumer would be a graph input and
  // output that the GPU backend allocates memory for.
  int num_weights_values = 0;
  for (const ::ml_drift::Value* value : graph.values()) {
    if (value->tensor.ref == 1) ++num_weights_values;
    EXPECT_TRUE(graph.FindProducer(value->id) != nullptr ||
                !graph.FindConsumers(value->id).empty())
        << "value " << value->id << " (tensor " << value->tensor.ref
        << ") is not used";
  }
  EXPECT_EQ(num_weights_values, 1);
  ASSERT_EQ(shared_tensors.size(), 1);
  EXPECT_EQ(shared_tensors.begin()->second.tflite_tensor_id, 1);
  EXPECT_EQ(shared_tensors.begin()->second.global_id, 100);

  TfLiteIntArrayFree(params.nodes_to_replace);
  TfLiteIntArrayFree(params.input_tensors);
  TfLiteIntArrayFree(params.output_tensors);

  delete interpreter;
  interpreter = nullptr;
}

class VariableInputOpParser : public TFLiteOperationParser {
 public:
  explicit VariableInputOpParser(bool provide_new_value)
      : provide_new_value_(provide_new_value) {}

  void Parse(const TfLiteNode* tflite_node,
             const TfLiteRegistration* registration,
             ::ml_drift::GraphFloat32* graph, ObjectReader* reader) final {
    ::ml_drift::Node* node = graph->NewNode();
    node->operation.type = "variable_input_op";
    reader->AddInput(node, 0);
    reader->AddInput(node, 1);
    reader->AddOutputs(node);
    if (provide_new_value_) {
      new_variable_input_values_[1] = graph->FindOutputs(node->id)[0]->id;
    }
  }

  absl::Status IsSupported(const TfLiteContext* context,
                           const TfLiteNode* tflite_node,
                           const TfLiteRegistration* registration) final {
    return absl::OkStatus();
  }

  absl::flat_hash_map<int, ::ml_drift::ValueId>
  GetNewValueIdsForVariableInputNodes() final {
    return new_variable_input_values_;
  }

 private:
  bool provide_new_value_;
  absl::flat_hash_map<int, ::ml_drift::ValueId> new_variable_input_values_;
};

class VariableInputOpParserFactory
    : public TFLiteStablehloCompositeParserFactory {
 public:
  explicit VariableInputOpParserFactory(bool provide_new_value)
      : provide_new_value_(provide_new_value) {}

  std::unique_ptr<TFLiteOperationParser> Create(
      std::string_view op_name) override {
    return std::make_unique<VariableInputOpParser>(provide_new_value_);
  }
  bool SupportsIntegerTypes(std::string_view op_name) override {
    return op_name == kOpName;
  }
  bool SupportsBoolTypes(std::string_view op_name) override { return false; }

  static constexpr char kOpName[] = "variable_input_op";

 private:
  bool provide_new_value_;
};

class InterpreterVariableInput : public DelegatedInterpreter {
 public:
  InterpreterVariableInput() : DelegatedInterpreter(1) {
    EXPECT_EQ(interpreter_.AddTensors(3), kTfLiteOk);
    EXPECT_EQ(interpreter_.SetInputs({0, 1}), kTfLiteOk);
    EXPECT_EQ(interpreter_.SetOutputs({2}), kTfLiteOk);

    TfLiteRegistration reg_op = {};
    reg_op.builtin_code = kTfLiteBuiltinCustom;
    reg_op.custom_name = VariableInputOpParserFactory::kOpName;
    EXPECT_EQ(interpreter_.AddNodeWithParameters(
                  /*inputs=*/{0, 1}, /*outputs=*/{2}, /*init_data=*/nullptr,
                  /*init_data_size=*/0, /*builtin_data=*/nullptr,
                  /*registration=*/&reg_op),
              kTfLiteOk);

    TfLiteQuantization no_quantization;
    no_quantization.type = kTfLiteNoQuantization;
    EXPECT_EQ(interpreter_.SetTensorParametersReadWrite(
                  0, TfLiteType::kTfLiteFloat32, "src", {1, 1, 1, 8},
                  no_quantization, /*is_variable=*/false),
              kTfLiteOk);
    EXPECT_EQ(interpreter_.SetTensorParametersReadWrite(
                  1, TfLiteType::kTfLiteFloat32, "state", {1, 1, 1, 4},
                  no_quantization, /*is_variable=*/true),
              kTfLiteOk);
    EXPECT_EQ(interpreter_.SetTensorParametersReadWrite(
                  2, TfLiteType::kTfLiteFloat32, "dst", {1, 1, 1, 4},
                  no_quantization, /*is_variable=*/false),
              kTfLiteOk);

    exec_plan()->data[0] = 0;
  }
};

absl::Status BuildVariableInputModel(bool provide_new_value,
                                     ::ml_drift::GraphFloat32* graph) {
  static InterpreterVariableInput* active_interpreter = nullptr;
  InterpreterVariableInput interpreter;
  active_interpreter = &interpreter;
  TfLiteContext* context = interpreter.context();

  TfLiteDelegateParams params;
  params.nodes_to_replace = TfLiteIntArrayCreate(1);
  params.nodes_to_replace->data[0] = 0;
  params.input_tensors = TfLiteIntArrayCreate(2);
  params.input_tensors->data[0] = 0;
  params.input_tensors->data[1] = 1;
  params.output_tensors = TfLiteIntArrayCreate(1);
  params.output_tensors->data[0] = 2;

  context->GetExecutionPlan = [](struct TfLiteContext* context,
                                 TfLiteIntArray** execution_plan) {
    *execution_plan = active_interpreter->exec_plan();
    return kTfLiteOk;
  };
  context->GetNodeAndRegistration = [](struct TfLiteContext*, int node_index,
                                       TfLiteNode** node,
                                       TfLiteRegistration** registration) {
    *node = active_interpreter->node(node_index);
    *registration = active_interpreter->registration(node_index);
    return kTfLiteOk;
  };

  VariableInputOpParserFactory parser_factory(provide_new_value);
  absl::Status status = BuildFinalModel(
      context, &params, /*options=*/{}, graph,
      /*quant_conversion_map=*/nullptr, /*shared_tensors=*/nullptr,
      /*tensor_to_buffer_id_map=*/nullptr,
      /*tensor_to_external_buffer_id_map=*/nullptr, &parser_factory);

  TfLiteIntArrayFree(params.nodes_to_replace);
  TfLiteIntArrayFree(params.input_tensors);
  TfLiteIntArrayFree(params.output_tensors);
  active_interpreter = nullptr;
  return status;
}

TEST(ModelBuilderTest, BuildModel_VariableInputAddsCopyNode) {
  ::ml_drift::GraphFloat32 graph;
  ASSERT_OK(BuildVariableInputModel(/*provide_new_value=*/true, &graph));

  const ::ml_drift::Node* copy_node = nullptr;
  for (const ::ml_drift::Node* node : graph.nodes()) {
    if (node->operation.type ==
        ::ml_drift::ToString(::ml_drift::OperationType::kCopy)) {
      copy_node = node;
    }
  }
  ASSERT_NE(copy_node, nullptr);
  const std::vector<::ml_drift::Value*> copy_outputs =
      graph.FindOutputs(copy_node->id);
  ASSERT_EQ(copy_outputs.size(), 1);
  EXPECT_EQ(copy_outputs[0]->tensor.ref, 1);
  EXPECT_TRUE(copy_outputs[0]->tensor.is_variable_input);
  EXPECT_TRUE(graph.IsGraphOutput(copy_outputs[0]->id));
}

TEST(ModelBuilderTest,
     BuildModel_VariableInputWithoutNewValueReturnsInvalidArgument) {
  ::ml_drift::GraphFloat32 graph;
  EXPECT_THAT(BuildVariableInputModel(/*provide_new_value=*/false, &graph),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("did not provide a new value")));
}

class InterpreterBroadcastMul : public DelegatedInterpreter {
 public:
  InterpreterBroadcastMul() : DelegatedInterpreter(1) {
    void* builtin_data = alloc_builtin_data(kTfLiteBuiltinMul);
    EXPECT_EQ(interpreter_.AddTensors(3), kTfLiteOk);
    EXPECT_EQ(interpreter_.SetInputs({0, 1}), kTfLiteOk);
    EXPECT_EQ(interpreter_.SetOutputs({2}), kTfLiteOk);

    const TfLiteRegistration reg_mul = {nullptr, nullptr, nullptr,
                                        nullptr, nullptr, kTfLiteBuiltinMul};
    EXPECT_EQ(interpreter_.AddNodeWithParameters(
                  /*inputs=*/{0, 1}, /*outputs=*/{2}, /*init_data=*/nullptr,
                  /*init_data_size=*/0, builtin_data,
                  /*registration=*/&reg_mul),
              kTfLiteOk);

    const std::vector<int> dims0 = {8};
    const std::vector<int> dims1 = {5, 1};
    const std::vector<int> dims2 = {5, 8};
    TfLiteQuantization quantization;
    quantization.type = kTfLiteNoQuantization;
    EXPECT_EQ(interpreter_.SetTensorParametersReadWrite(
                  0, TfLiteType::kTfLiteFloat32, "t0", dims0, quantization),
              kTfLiteOk);
    EXPECT_EQ(interpreter_.SetTensorParametersReadWrite(
                  1, TfLiteType::kTfLiteFloat32, "t1", dims1, quantization),
              kTfLiteOk);
    EXPECT_EQ(interpreter_.SetTensorParametersReadWrite(
                  2, TfLiteType::kTfLiteFloat32, "t2", dims2, quantization),
              kTfLiteOk);
    exec_plan()->data[0] = 0;
  }
};

InterpreterBroadcastMul* interpreter_broadcast_mul =
    new InterpreterBroadcastMul();

TEST(ModelBuilderTest, BuildModel_BroadcastMul) {
  TfLiteContext* context = interpreter_broadcast_mul->context();

  ::ml_drift::GraphFloat32 graph;
  TfLiteDelegateParams params;
  params.nodes_to_replace = TfLiteIntArrayCreate(1);
  params.nodes_to_replace->data[0] = 0;
  params.input_tensors = TfLiteIntArrayCreate(2);
  params.input_tensors->data[0] = 0;
  params.input_tensors->data[1] = 1;
  params.output_tensors = TfLiteIntArrayCreate(1);
  params.output_tensors->data[0] = 2;

  context->GetExecutionPlan = [](struct TfLiteContext* context,
                                 TfLiteIntArray** execution_plan) {
    *execution_plan = interpreter_broadcast_mul->exec_plan();
    return kTfLiteOk;
  };
  context->GetNodeAndRegistration = [](struct TfLiteContext*, int node_index,
                                       TfLiteNode** node,
                                       TfLiteRegistration** registration) {
    *node = interpreter_broadcast_mul->node(node_index);
    *registration = interpreter_broadcast_mul->registration(node_index);
    return kTfLiteOk;
  };

  EXPECT_TRUE(BuildModel(context, &params, /*options=*/{}, &graph).ok());
  EXPECT_EQ(graph.nodes().size(), 4);
  EXPECT_EQ(
      ::ml_drift::OperationTypeFromString(graph.nodes()[0]->operation.type),
      ::ml_drift::OperationType::kReshape);
  EXPECT_EQ(
      ::ml_drift::OperationTypeFromString(graph.nodes()[1]->operation.type),
      ::ml_drift::OperationType::kReshape);
  EXPECT_EQ(
      ::ml_drift::OperationTypeFromString(graph.nodes()[2]->operation.type),
      ::ml_drift::OperationType::kMul);
  EXPECT_EQ(
      ::ml_drift::OperationTypeFromString(graph.nodes()[3]->operation.type),
      ::ml_drift::OperationType::kReshape);

  const auto& reshape_attr0 =
      std::any_cast<const ::ml_drift::ReshapeAttributes&>(
          graph.nodes()[0]->operation.attributes);
  EXPECT_EQ(reshape_attr0.new_shape, ::ml_drift::BHWC(1, 1, 1, 8));

  const auto& reshape_attr1 =
      std::any_cast<const ::ml_drift::ReshapeAttributes&>(
          graph.nodes()[1]->operation.attributes);
  EXPECT_EQ(reshape_attr1.new_shape, ::ml_drift::BHWC(1, 1, 5, 1));

  // Verifies that the reshape nodes consume the correct unswapped input
  // tensors. This ensures AddOpWithBroadcastReshape correctly matches the
  // incoming Value* containers with their corresponding broadcast reshape
  // dimensions, preventing dimension scrambling and silent tensor corruption.
  EXPECT_EQ(graph.FindInputs(graph.nodes()[0]->id)[0]->tensor.shape,
            ::ml_drift::BHWC(8, 1, 1, 1));
  EXPECT_EQ(graph.FindInputs(graph.nodes()[1]->id)[0]->tensor.shape,
            ::ml_drift::BHWC(5, 1, 1, 1));

  TfLiteIntArrayFree(params.nodes_to_replace);
  TfLiteIntArrayFree(params.input_tensors);
  TfLiteIntArrayFree(params.output_tensors);
}

TEST(ModelBuilderTest, GetOpsToReplace_SimpleAdd) {
  TfLiteContext* context = interpreter_simple_add->context();

  context->GetExecutionPlan = [](struct TfLiteContext* context,
                                 TfLiteIntArray** execution_plan) {
    *execution_plan = interpreter_simple_add->exec_plan();
    return kTfLiteOk;
  };
  context->GetNodeAndRegistration = [](struct TfLiteContext*, int node_index,
                                       TfLiteNode** node,
                                       TfLiteRegistration** registration) {
    *node = interpreter_simple_add->node(node_index);
    *registration = interpreter_simple_add->registration(node_index);
    return kTfLiteOk;
  };
  context->PreviewDelegatePartitioning =
      [](struct TfLiteContext* context, const TfLiteIntArray* nodes_to_replace,
         TfLiteDelegateParams** partition_params_array, int* num_partitions) {
        if (nodes_to_replace->size == 0) {
          *num_partitions = 0;
          return kTfLiteOk;
        }
        auto params = interpreter_simple_add->add_delegate_params();
        params->nodes_to_replace = TfLiteIntArrayCreate(1);
        params->nodes_to_replace->data[0] = 0;
        params->input_tensors = TfLiteIntArrayCreate(2);
        params->input_tensors->data[0] = 0;
        params->input_tensors->data[1] = 1;
        params->output_tensors = TfLiteIntArrayCreate(1);
        params->output_tensors->data[0] = 2;

        *partition_params_array = interpreter_simple_add->delegate_params();
        *num_partitions = interpreter_simple_add->num_delegate_params();
        return kTfLiteOk;
      };

  TfLiteIntArray* ops_to_replace = GetOpsToReplace(context);
  EXPECT_EQ(ops_to_replace->size, 1);
  EXPECT_EQ(ops_to_replace->data[0], 0);

  TfLiteIntArrayFree(ops_to_replace);
}

InterpreterQuantized* interpreter_quant = new InterpreterQuantized();
TEST(ModelBuilderTest, GetOpsToReplace_AllowQuantOps) {
  TfLiteContext* context = interpreter_quant->context();

  // These functions are meant to be called inside delegates. Swap out
  // for similar functions to permit direct calling of GetOpsToReplace.
  context->GetExecutionPlan = [](struct TfLiteContext* context,
                                 TfLiteIntArray** execution_plan) {
    *execution_plan = interpreter_quant->exec_plan();
    return kTfLiteOk;
  };
  context->GetNodeAndRegistration = [](struct TfLiteContext*, int node_index,
                                       TfLiteNode** node,
                                       TfLiteRegistration** registration) {
    *node = interpreter_quant->node(node_index);
    *registration = interpreter_quant->registration(node_index);
    return kTfLiteOk;
  };
  context->PreviewDelegatePartitioning =
      [](struct TfLiteContext* context, const TfLiteIntArray* nodes_to_replace,
         TfLiteDelegateParams** partition_params_array, int* num_partitions) {
        if (nodes_to_replace->size == 0) {
          *num_partitions = 0;
          return kTfLiteOk;
        } else if (nodes_to_replace->size == 4) {
          auto params = interpreter_quant->add_delegate_params();
          params->nodes_to_replace = TfLiteIntArrayCreate(4);
          params->nodes_to_replace->data[0] = 0;
          params->nodes_to_replace->data[1] = 1;
          params->nodes_to_replace->data[2] = 2;
          params->nodes_to_replace->data[3] = 3;
          params->input_tensors = TfLiteIntArrayCreate(2);
          params->input_tensors->data[0] = 0;
          params->input_tensors->data[1] = 3;
          params->output_tensors = TfLiteIntArrayCreate(1);
          params->output_tensors->data[0] = 5;

          *partition_params_array = interpreter_quant->delegate_params();
          *num_partitions = interpreter_quant->num_delegate_params();
          return kTfLiteOk;
        } else {
          // Shouldn't happen!
          return kTfLiteError;
        }
      };

  TfLiteIntArray* ops_to_replace =
      GetOpsToReplace(context, /**allow_quant_ops=*/true);
  // If we allow quant ops, all ops should get delegated.
  EXPECT_EQ(ops_to_replace->size, 4);

  TfLiteIntArray* ops_to_replace_without_quant =
      GetOpsToReplace(context, /**allow_quant_ops=*/false);
  // No ops should be accepted.
  EXPECT_EQ(ops_to_replace_without_quant->size, 0);

  TfLiteIntArrayFree(ops_to_replace);
  TfLiteIntArrayFree(ops_to_replace_without_quant);
}

InterpreterFp16* interpreter_fp16_split_op =
    new InterpreterFp16(kTfLiteBuiltinSplit);

TEST(ModelBuilderTest, GetOpsToReplaceAcceptsSplitOpCl) {
  // Before pruning, the graph has three nodes:
  //
  //   t0 (FP16) -> DequantNode -> t1 (FP32) -> Split -> t4
  //   t2 (FP16) -> DequantNode -> t3 (FP32) --/
  //
  // OpsToReplace should choose all three nodes for replacement, and
  // the graph on the GPU will look like this (no Dequants):
  //
  //   t0 (FP16) --> Split -> t4
  //   t2 (FP16) --/
  //
  TfLiteContext* context = interpreter_fp16_split_op->context();

  // These functions are meant to be called inside delegates. Swap out
  // for similar functions to permit direct calling of GetOpsToReplace.
  context->GetExecutionPlan = [](struct TfLiteContext* context,
                                 TfLiteIntArray** execution_plan) {
    *execution_plan = interpreter_fp16_split_op->exec_plan();
    return kTfLiteOk;
  };
  context->GetNodeAndRegistration = [](struct TfLiteContext*, int node_index,
                                       TfLiteNode** node,
                                       TfLiteRegistration** registration) {
    *node = interpreter_fp16_split_op->node(node_index);
    *registration = interpreter_fp16_split_op->registration(node_index);
    return kTfLiteOk;
  };
  context->PreviewDelegatePartitioning =
      [](struct TfLiteContext* context, const TfLiteIntArray* nodes_to_replace,
         TfLiteDelegateParams** partition_params_array, int* num_partitions) {
        // The partitioner should accept only the Add op initially.
        EXPECT_EQ(nodes_to_replace->size, 1);
        // Single partition output.
        auto params = interpreter_fp16_split_op->add_delegate_params();
        params->nodes_to_replace = TfLiteIntArrayCreate(1);
        params->nodes_to_replace->data[0] = 2;
        params->input_tensors = TfLiteIntArrayCreate(2);
        params->input_tensors->data[0] = 1;
        params->input_tensors->data[1] = 3;
        params->output_tensors = TfLiteIntArrayCreate(1);
        params->output_tensors->data[0] = 4;

        *partition_params_array = interpreter_fp16_split_op->delegate_params();
        *num_partitions = interpreter_fp16_split_op->num_delegate_params();
        return kTfLiteOk;
      };

  context->tensors[0].data.i32 = new int[1];
  context->tensors[0].data.i32[0] = 0;

  TfLiteIntArray* ops_to_replace = GetOpsToReplace(context);

  delete[] context->tensors[0].data.i32;
  context->tensors[0].data.i32 = nullptr;

  // Ensure all nodes are delegated, and the SPLIT op has FP16 inputs.
  EXPECT_EQ(ops_to_replace->size, 3);
  TfLiteNode* node = nullptr;
  TfLiteRegistration* registration = nullptr;
  context->GetNodeAndRegistration(context, /**node_id**/ 2, &node,
                                  &registration);
  EXPECT_EQ(context->tensors[node->inputs->data[0]].type,
            TfLiteType::kTfLiteFloat16);
  EXPECT_EQ(context->tensors[node->inputs->data[1]].type,
            TfLiteType::kTfLiteFloat16);
  TfLiteIntArrayFree(ops_to_replace);
}

InterpreterFp16* interpreter_fp16_split_op2 =
    new InterpreterFp16(kTfLiteBuiltinSplit);
TEST(ModelBuilderTest, GetOpsToReplaceRejectsSplitOpGl) {
  // Same graph as that in the test case `GetOpsToReplaceAcceptsSplitOpCl`,
  // while OpenCL is not available when calling GetOpsToReplace.
  // OpenGL does not support SPLIT op, so we don't choose any nodes.

  TfLiteContext* context = interpreter_fp16_split_op2->context();
  // These functions are meant to be called inside delegates. Swap out
  // for similar functions to permit direct calling of GetOpsToReplace.
  context->GetExecutionPlan = [](struct TfLiteContext* context,
                                 TfLiteIntArray** execution_plan) {
    *execution_plan = interpreter_fp16_split_op2->exec_plan();
    return kTfLiteOk;
  };
  context->GetNodeAndRegistration = [](struct TfLiteContext*, int node_index,
                                       TfLiteNode** node,
                                       TfLiteRegistration** registration) {
    *node = interpreter_fp16_split_op2->node(node_index);
    *registration = interpreter_fp16_split_op2->registration(node_index);
    return kTfLiteOk;
  };
  context->PreviewDelegatePartitioning =
      [](struct TfLiteContext* context, const TfLiteIntArray* nodes_to_replace,
         TfLiteDelegateParams** partition_params_array, int* num_partitions) {
        // No selected nodes.
        EXPECT_EQ(nodes_to_replace->size, 0);
        *partition_params_array = nullptr;
        *num_partitions = 0;
        return kTfLiteOk;
      };
  absl::flat_hash_set<TfLiteBuiltinOperator> excluded_ops = {
      kTfLiteBuiltinSplit};
  TfLiteIntArray* ops_to_replace =
      GetOpsToReplace(context, /*allow_quant_ops=*/false,
                      /*max_delegated_partitions=*/1, &excluded_ops);

  // No nodes were found to replace.
  EXPECT_EQ(ops_to_replace->size, 0);
  // Inputs to Split op are still fp32.
  TfLiteNode* node = nullptr;
  TfLiteRegistration* registration = nullptr;
  context->GetNodeAndRegistration(context, /**node_id**/ 2, &node,
                                  &registration);
  EXPECT_EQ(context->tensors[node->inputs->data[0]].type,
            TfLiteType::kTfLiteFloat32);
  EXPECT_EQ(context->tensors[node->inputs->data[1]].type,
            TfLiteType::kTfLiteFloat32);
  TfLiteIntArrayFree(ops_to_replace);
}

TEST(AddOperationParserTest, TestIsSupported) {
  // Invalid op_version
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinAdd,
      /*op_version=*/7,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid (version 2)
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinAdd,
      /*op_version=*/2,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid (version 6)
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinAdd,
      /*op_version=*/6,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid Data Type - IsTwoArgumentOperationWithConst: Float16
  context->SetTensorType(2, kTfLiteFloat16, kTfLiteMmapRo);
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid Data Type - IsTwoArgumentOperationWithConst: Int32
  context->SetTensorType(2, kTfLiteInt32, kTfLiteMmapRo);
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid Data Type - IsTwoArgumentOperationWithConst: Int16
  context->SetTensorType(2, kTfLiteInt16, kTfLiteMmapRo);
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid Data Type - IsTwoArgumentOperationWithConst: Int8
  context->SetTensorType(2, kTfLiteInt8, kTfLiteMmapRo);
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(ArgMaxOperationParserTest, TestIsSupported) {
  // Invalid num_inputs
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinArgMax,
      /*op_version=*/1,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinArgMax,
      /*op_version=*/1,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  // Axis must be constant
  context->SetTensorType(2, kTfLiteInt32, kTfLiteMmapRo);
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(BatchMatMulOperationParserTest, TestIsSupported) {
  // Invalid num_inputs
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinBatchMatmul,
      /*op_version=*/1,
      /*num_inputs=*/3,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinBatchMatmul,
      /*op_version=*/1,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // invalid input tensor
  context->node()->inputs->data[0] = kTfLiteOptionalTensor;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  context->node()->inputs->data[0] = 1;

  // Reject 1D and 5D tensors on each operand individually in GraphFloat32
  // parser.
  context->ChangeTensorShape(1, {4});
  context->ChangeTensorShape(2, {4, 2});
  context->ChangeTensorShape(3, {2, 2});
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  context->ChangeTensorShape(1, {1, 1, 2, 3, 4});
  context->ChangeTensorShape(2, {2, 4, 5});
  context->ChangeTensorShape(3, {2, 3, 5});
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  context->ChangeTensorShape(1, {2, 3, 4});
  context->ChangeTensorShape(2, {4});
  context->ChangeTensorShape(3, {2, 3});
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  context->ChangeTensorShape(1, {1, 2, 3, 4});
  context->ChangeTensorShape(2, {1, 1, 2, 4, 5});
  context->ChangeTensorShape(3, {1, 2, 3, 5});
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  context->ChangeTensorShape(1, {2, 3, 4});
  context->ChangeTensorShape(2, {2, 4, 1});
  context->ChangeTensorShape(3, {2});
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  context->ChangeTensorShape(1, {1, 2, 3, 4});
  context->ChangeTensorShape(2, {1, 2, 4, 5});
  context->ChangeTensorShape(3, {1, 1, 2, 3, 5});
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // Validate adj_x and adj_y dimension checks.
  auto* params =
      static_cast<TfLiteBatchMatMulParams*>(context->node()->builtin_data);
  context->ChangeTensorShape(1, {2, 4, 3});
  context->ChangeTensorShape(2, {2, 5, 4});
  context->ChangeTensorShape(3, {2, 3, 5});
  params->adj_x = false;
  params->adj_y = false;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  params->adj_x = true;
  params->adj_y = false;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  params->adj_x = true;
  params->adj_y = true;
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // Reject batch-broadcasted shapes on runtime BatchedMatMul while accepting
  // implicit unit leading batch dims (e.g. [1, 3, 5] x [5, 4] -> [1, 3, 4]).
  params->adj_x = false;
  params->adj_y = false;
  context->ChangeTensorShape(1, {2, 3, 5});
  context->ChangeTensorShape(2, {1, 5, 4});
  context->ChangeTensorShape(3, {2, 3, 4});
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  context->ChangeTensorShape(1, {2, 3, 5});
  context->ChangeTensorShape(2, {5, 4});
  context->ChangeTensorShape(3, {2, 3, 4});
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  context->ChangeTensorShape(1, {1, 3, 5});
  context->ChangeTensorShape(2, {5, 4});
  context->ChangeTensorShape(3, {1, 3, 4});
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  context->ChangeTensorShape(1, {3, 5});
  context->ChangeTensorShape(2, {5, 4});
  context->ChangeTensorShape(3, {1, 3, 4});
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // Constant 2D RHS supports batch > 1 on LHS when output batch matches,
  // and rejects mismatched output rank/batch or non-positive dimensions.
  context->ChangeTensorShape(1, {2, 3, 5});
  context->ChangeTensorShape(2, {5, 4});
  context->SetTensorType(2, kTfLiteFloat32, kTfLiteMmapRo);
  context->ChangeTensorShape(3, {2, 3, 4});
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  context->ChangeTensorShape(3, {1, 2, 3, 4});
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  context->ChangeTensorShape(3, {4, 3, 4});
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  context->SetTensorType(2, kTfLiteFloat32, kTfLiteArenaRw);
  context->ChangeTensorShape(1, {2, 3, 5});
  context->ChangeTensorShape(2, {2, 5, 4});
  context->ChangeTensorShape(3, {2, 3, 4});
  context->tensor(1)->dims->data[2] = -1;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  context->ChangeTensorShape(1, {2, 3, 5});
  context->tensor(2)->dims->data[0] = 0;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  context->ChangeTensorShape(2, {2, 5, 4});
  context->tensor(3)->dims->data[2] = -1;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(BatchMatMulOperationParserTest, ParseFullyConnectedAdjCombinations) {
  for (bool is_3d_lhs : {false, true}) {
    for (bool adj_x : {false, true}) {
      for (bool adj_y : {false, true}) {
        auto context = std::make_unique<StubTfLiteContext>(
            kTfLiteBuiltinBatchMatmul, /*op_version=*/1, /*num_inputs=*/2,
            /*shape=*/std::vector<int>({1, 1, 1, 1}));
        // M = 3, K = 4, N = 2.
        if (is_3d_lhs) {
          context->ChangeTensorShape(1, adj_x ? std::vector<int>({2, 4, 3})
                                              : std::vector<int>({2, 3, 4}));
          context->ChangeTensorShape(3, {2, 3, 2});
        } else {
          context->ChangeTensorShape(1, adj_x ? std::vector<int>({4, 3})
                                              : std::vector<int>({3, 4}));
          context->ChangeTensorShape(3, {3, 2});
        }
        context->ChangeTensorShape(2, adj_y ? std::vector<int>({2, 4})
                                            : std::vector<int>({4, 2}));
        context->SetTensorType(2, kTfLiteFloat32, kTfLiteMmapRo);
        const std::vector<float> raw_weights = {1.0f, 2.0f, 3.0f, 4.0f,
                                                5.0f, 6.0f, 7.0f, 8.0f};
        std::memcpy(context->tensor(2)->data.f, raw_weights.data(),
                    raw_weights.size() * sizeof(float));

        auto* params = static_cast<TfLiteBatchMatMulParams*>(
            context->node()->builtin_data);
        params->adj_x = adj_x;
        params->adj_y = adj_y;

        auto parser =
            NewOperationParser(context->node(), context->registration());
        ASSERT_OK(parser->IsSupported(context.get(), context->node(),
                                      context->registration()));

        ::ml_drift::GraphFloat32 graph;
        absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value;
        if (adj_x) {
          ::ml_drift::Value* quant_lhs = graph.NewValue();
          quant_lhs->tensor.type = ::ml_drift::DataType::kFloat32;
          quant_lhs->tensor.shape =
              is_3d_lhs ? ::ml_drift::BHWC(2, 1, 4, 3)
                        : ::ml_drift::BHWC(4, 1, 1, 3);
          quant_lhs->tensor.ref = 1;
          quant_lhs->quant_params =
              ::ml_drift::QuantizationParams{-1.0f, 1.0f, 0.01f};
          tensor_to_value[1] = quant_lhs;
        }
        ObjectReader reader(&graph, context.get(), context->node(),
                            &tensor_to_value, /*quant_conversion_map=*/nullptr,
                            /*tensor_to_buffer_id_map=*/nullptr,
                            /*shared_tensor_map=*/nullptr);
        parser->Parse(context->node(), context->registration(), &graph,
                      &reader);

        ASSERT_EQ(graph.nodes().size(), adj_x ? 2 : 1);
        const ::ml_drift::Node* fc_node = graph.nodes().back();
        EXPECT_EQ(fc_node->operation.type,
                  ToString(::ml_drift::OperationType::kFullyConnected));
        if (adj_x) {
          const ::ml_drift::Node* transpose_node = graph.nodes().front();
          EXPECT_EQ(transpose_node->operation.type,
                    ToString(::ml_drift::OperationType::kTranspose));
          const auto transpose_outputs = graph.FindOutputs(transpose_node->id);
          ASSERT_EQ(transpose_outputs.size(), 1);
          EXPECT_FALSE(transpose_outputs[0]->quant_params.has_value());
          const auto& transpose_attr =
              std::any_cast<const ::ml_drift::TransposeAttributes&>(
                  transpose_node->operation.attributes);
          EXPECT_EQ(transpose_attr.perm, is_3d_lhs
                                             ? ::ml_drift::BHWC(0, 1, 3, 2)
                                             : ::ml_drift::BHWC(3, 1, 2, 0));
        }

        const auto& fc_attr =
            std::any_cast<const ::ml_drift::FullyConnectedAttributes&>(
                fc_node->operation.attributes);
        EXPECT_EQ(fc_attr.weights.shape, ::ml_drift::OHWI(2, 1, 1, 4));
        const std::vector<float> expected_weights =
            adj_y ? raw_weights
                  : std::vector<float>{1.0f, 3.0f, 5.0f, 7.0f,
                                       2.0f, 4.0f, 6.0f, 8.0f};
        ASSERT_GE(fc_attr.weights.data.size(), expected_weights.size());
        for (size_t i = 0; i < expected_weights.size(); ++i) {
          EXPECT_EQ(fc_attr.weights.data[i], expected_weights[i]);
        }
      }
    }
  }
}

TEST(BatchMatMulOperationParserTest, ParseBatchedMatMulAdjCombinations) {
  for (bool adj_x : {false, true}) {
    for (bool adj_y : {false, true}) {
      auto context = std::make_unique<StubTfLiteContext>(
          kTfLiteBuiltinBatchMatmul, /*op_version=*/1, /*num_inputs=*/2,
          /*shape=*/std::vector<int>({1, 1, 1, 1}));
      context->ChangeTensorShape(1, adj_x ? std::vector<int>({2, 4, 3})
                                          : std::vector<int>({2, 3, 4}));
      context->ChangeTensorShape(2, adj_y ? std::vector<int>({2, 5, 4})
                                          : std::vector<int>({2, 4, 5}));
      context->ChangeTensorShape(3, {2, 3, 5});

      auto* params =
          static_cast<TfLiteBatchMatMulParams*>(context->node()->builtin_data);
      params->adj_x = adj_x;
      params->adj_y = adj_y;

      auto parser =
          NewOperationParser(context->node(), context->registration());
      ASSERT_OK(parser->IsSupported(context.get(), context->node(),
                                    context->registration()));

      ::ml_drift::GraphFloat32 graph;
      absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value;
      ObjectReader reader(&graph, context.get(), context->node(),
                          &tensor_to_value, /*quant_conversion_map=*/nullptr,
                          /*tensor_to_buffer_id_map=*/nullptr,
                          /*shared_tensor_map=*/nullptr);
      parser->Parse(context->node(), context->registration(), &graph, &reader);
      // 3D batch size 2 != 1 emits pre-reshapes on both inputs, BatchedMatmul,
      // and a post-reshape on the output.
      ASSERT_EQ(graph.nodes().size(), 4);
      EXPECT_EQ(graph.nodes()[0]->operation.type,
                ToString(::ml_drift::OperationType::kReshape));
      EXPECT_EQ(graph.nodes()[1]->operation.type,
                ToString(::ml_drift::OperationType::kReshape));
      EXPECT_EQ(graph.nodes()[2]->operation.type,
                ToString(::ml_drift::OperationType::kBatchedMatmul));
      EXPECT_EQ(graph.nodes()[3]->operation.type,
                ToString(::ml_drift::OperationType::kReshape));
      const auto& attr =
          std::any_cast<const ::ml_drift::BatchedMatMulAttributes&>(
              graph.nodes()[2]->operation.attributes);
      EXPECT_EQ(attr.transpose_left, adj_x);
      EXPECT_EQ(attr.transpose_right, adj_y);
    }
  }

  // Also verify null builtin_data defaults both transpose flags to false
  // (using b == 1 so no pre/post reshapes are emitted).
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinBatchMatmul, /*op_version=*/1, /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 3, 3}));
  void* saved_builtin_data = context->node()->builtin_data;
  context->node()->builtin_data = nullptr;
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_OK(parser->IsSupported(context.get(), context->node(),
                                context->registration()));
  ::ml_drift::GraphFloat32 graph;
  absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value;
  ObjectReader reader(&graph, context.get(), context->node(), &tensor_to_value,
                      /*quant_conversion_map=*/nullptr,
                      /*tensor_to_buffer_id_map=*/nullptr,
                      /*shared_tensor_map=*/nullptr);
  parser->Parse(context->node(), context->registration(), &graph, &reader);
  context->node()->builtin_data = saved_builtin_data;
  ASSERT_EQ(graph.nodes().size(), 1);
  const auto& attr = std::any_cast<const ::ml_drift::BatchedMatMulAttributes&>(
      graph.nodes()[0]->operation.attributes);
  EXPECT_FALSE(attr.transpose_left);
  EXPECT_FALSE(attr.transpose_right);
}

TEST(BitcastOperationParserTest, TestIsSupported) {
  // Invalid num inputs
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinBitcast,
      /*op_version=*/1,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 2, 4}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // Test for equal bits
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinBitcast,
      /*op_version=*/1,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 2, 4}));
  context->tensor(1)->type = kTfLiteInt32;
  context->tensor(1)->dims->size = 3;
  context->tensor(1)->dims->data[0] = 1;
  context->tensor(1)->dims->data[1] = 2;
  context->tensor(1)->dims->data[2] = 4;
  context->tensor(2)->type = kTfLiteFloat32;
  context->tensor(2)->dims->size = 3;
  context->tensor(2)->dims->data[0] = 1;
  context->tensor(2)->dims->data[1] = 2;
  context->tensor(2)->dims->data[2] = 5;  // Incorrect shape
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  context->tensor(2)->dims->data[2] = 4;  // correct shape
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // Input elem size > output elem size
  // Incorrect dim size
  context->tensor(2)->type = kTfLiteInt16;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Incorrect final type
  context->tensor(1)->dims->size = 2;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Correct
  context->tensor(2)->dims->data[2] = 2;
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // Input elem size < output elem size
  // Incorrect dim size (both have dims=(1, 2))
  context->tensor(1)->type = kTfLiteInt8;
  context->tensor(2)->dims->size = 2;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Correct dim size, incorrect val
  context->tensor(2)->dims->size = 1;
  context->tensor(2)->dims->data[0] = 2;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Correct
  context->tensor(2)->dims->data[0] = 1;
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(BroadcastInDimOperationParserTest, TestIsSupported) {
  // 1 runtime, 1 const tensor required as inputs
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinStablehloBroadcastInDim,
      /*op_version=*/1,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({4, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // Valid inputs
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinStablehloBroadcastInDim,
      /*op_version=*/1,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));

  context->ChangeTensorShape(2, {4});
  context->SetTensorType(2, kTfLiteInt32, kTfLiteMmapRo);
  context->tensor(2)->data.i32[0] = 0;
  context->tensor(2)->data.i32[1] = 1;
  context->tensor(2)->data.i32[2] = 2;
  context->tensor(2)->data.i32[3] = 3;
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // invalid non-unique indices
  context->tensor(2)->data.i32[2] = 0;
  context->tensor(2)->data.i32[3] = 1;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  context->tensor(2)->data.i32[2] = 2;
  context->tensor(2)->data.i32[3] = 3;

  // Invalid non-const indices
  context->SetTensorType(2, kTfLiteInt32, kTfLiteArenaRw);
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // Invalid indices type. Expect i32
  context->SetTensorType(2, kTfLiteInt16, kTfLiteMmapRo);
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // Invalid indices dims. Expect 1D
  context->ChangeTensorShape(2, {4, 1});
  context->SetTensorType(2, kTfLiteInt32, kTfLiteMmapRo);
  context->tensor(2)->data.i32[0] = 0;
  context->tensor(2)->data.i32[1] = 1;
  context->tensor(2)->data.i32[2] = 2;
  context->tensor(2)->data.i32[3] = 3;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // Expect rank(input) == indices.size()
  context->ChangeTensorShape(2, {3});
  context->SetTensorType(2, kTfLiteInt32, kTfLiteMmapRo);
  context->tensor(2)->data.i32[0] = 0;
  context->tensor(2)->data.i32[1] = 1;
  context->tensor(2)->data.i32[2] = 2;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // Back to valid
  context->ChangeTensorShape(2, {4});
  context->SetTensorType(2, kTfLiteInt32, kTfLiteMmapRo);
  context->tensor(2)->data.i32[0] = 0;
  context->tensor(2)->data.i32[1] = 1;
  context->tensor(2)->data.i32[2] = 2;
  context->tensor(2)->data.i32[3] = 3;
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // invalid input tensor
  context->node()->inputs->data[0] = kTfLiteOptionalTensor;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  context->node()->inputs->data[0] = 0;
}

TEST(CastOperationParserTest, TestIsSupported) {
  // Invalid num_inputs
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinCast,
      /*op_version=*/1,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid inputs
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinCast,
      /*op_version=*/1,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));

  context->SetTensorType(1, kTfLiteFloat32, kTfLiteArenaRw);
  context->SetTensorType(2, kTfLiteInt32, kTfLiteArenaRw);
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  context->SetTensorType(1, kTfLiteInt32, kTfLiteArenaRw);
  context->SetTensorType(2, kTfLiteFloat32, kTfLiteArenaRw);
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  context->SetTensorType(1, kTfLiteInt8, kTfLiteArenaRw);
  context->SetTensorType(2, kTfLiteFloat32, kTfLiteArenaRw);
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  context->SetTensorType(1, kTfLiteBool, kTfLiteArenaRw);
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(ClampOperationsParserTest, TestIsSupported) {
  // Always valid
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinReluN1To1,
      /*op_version=*/1,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinRelu0To1,
      /*op_version=*/1,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  parser = NewOperationParser(context->node(), context->registration());
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(ConcatenationOperationParserTest, TestIsSupported) {
  // Invalid op_version
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinConcatenation,
      /*op_version=*/7,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid (version 2)
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinConcatenation,
      /*op_version=*/2,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid (version 6)
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinConcatenation,
      /*op_version=*/6,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // invalid RetrieveBuiltinData
  void* builtin_data = context->node()->builtin_data;
  context->node()->builtin_data = nullptr;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  context->node()->builtin_data = builtin_data;
}

TEST(ConcatenationOperationParserTest, RejectsUnquantizedIntegerConstInput) {
  for (TfLiteType type : {kTfLiteUInt8, kTfLiteInt8, kTfLiteUInt32}) {
    auto context = std::make_unique<StubTfLiteContext>(
        kTfLiteBuiltinConcatenation,
        /*op_version=*/2,
        /*num_inputs=*/2,
        /*shape=*/std::vector<int>({1, 1, 2, 2}));
    context->ChangeTensorShape(3, {1, 1, 2, 4});
    context->SetTensorType(1, type, kTfLiteArenaRw);
    context->SetTensorType(2, type, kTfLiteMmapRo);
    context->SetTensorType(3, type, kTfLiteArenaRw);
    auto parser = NewOperationParser(context->node(), context->registration());
    EXPECT_FALSE(parser
                     ->IsSupported(context.get(), context->node(),
                                   context->registration())
                     .ok())
        << "Expected rejection for unquantized constant type "
        << TfLiteTypeGetName(type);
  }
}

TEST(ConcatenationOperationParserTest, RejectsMalformedQuantizedConstInput) {
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinConcatenation,
      /*op_version=*/2,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 2, 2}));
  context->ChangeTensorShape(3, {1, 1, 2, 4});
  context->QuantizeTensor(1, kTfLiteUInt8);
  context->SetTensorType(2, kTfLiteUInt8, kTfLiteMmapRo);
  context->tensors[2].quantization.type = kTfLiteAffineQuantization;
  context->tensors[2].quantization.params = nullptr;
  context->QuantizeTensor(3, kTfLiteUInt8);
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(ConcatenationOperationParserTest,
     RejectsEmptyPerChannelQuantizedConstInput) {
  auto context =
      std::make_unique<StubTfLiteContext>(kTfLiteBuiltinConcatenation,
                                          /*op_version=*/2,
                                          /*num_inputs=*/2,
                                          /*shape=*/std::vector<int>({2, 4}));
  context->ChangeTensorShape(2, {0, 4});
  context->ChangeTensorShape(3, {2, 4});
  context->QuantizeTensor(1, kTfLiteUInt8);
  context->SetTensorType(2, kTfLiteUInt8, kTfLiteMmapRo);
  context->QuantizeTensor(2, kTfLiteUInt8);
  auto* quant_params = static_cast<TfLiteAffineQuantization*>(
      context->tensors[2].quantization.params);
  TfLiteFloatArrayFree(quant_params->scale);
  TfLiteIntArrayFree(quant_params->zero_point);
  quant_params->scale = TfLiteFloatArrayCreate(4);
  quant_params->zero_point = TfLiteIntArrayCreate(4);
  for (int i = 0; i < 4; ++i) {
    quant_params->scale->data[i] = 1.0f;
    quant_params->zero_point->data[i] = 0;
  }
  quant_params->quantized_dimension = 1;
  context->QuantizeTensor(3, kTfLiteUInt8);
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(ConcatenationOperationParserTest, AcceptsQuantizedAndInt32ConstInputs) {
  {  // Quantized uint8 runtime + quantized uint8 constant -> quantized uint8.
    auto context = std::make_unique<StubTfLiteContext>(
        kTfLiteBuiltinConcatenation,
        /*op_version=*/2,
        /*num_inputs=*/2,
        /*shape=*/std::vector<int>({1, 1, 2, 2}));
    context->ChangeTensorShape(3, {1, 1, 2, 4});
    context->QuantizeTensor(1, kTfLiteUInt8);
    context->SetTensorType(2, kTfLiteUInt8, kTfLiteMmapRo);
    context->QuantizeTensor(2, kTfLiteUInt8);
    context->QuantizeTensor(3, kTfLiteUInt8);
    auto parser = NewOperationParser(context->node(), context->registration());
    EXPECT_OK(parser->IsSupported(context.get(), context->node(),
                                  context->registration()));
  }
  {  // Int32 runtime + int32 constant -> int32.
    auto context = std::make_unique<StubTfLiteContext>(
        kTfLiteBuiltinConcatenation,
        /*op_version=*/2,
        /*num_inputs=*/2,
        /*shape=*/std::vector<int>({1, 1, 2, 2}));
    context->ChangeTensorShape(3, {1, 1, 2, 4});
    context->SetTensorType(1, kTfLiteInt32, kTfLiteArenaRw);
    context->SetTensorType(2, kTfLiteInt32, kTfLiteMmapRo);
    context->SetTensorType(3, kTfLiteInt32, kTfLiteArenaRw);
    auto parser = NewOperationParser(context->node(), context->registration());
    EXPECT_OK(parser->IsSupported(context.get(), context->node(),
                                  context->registration()));
  }
}

class Conv2DOperationParserTest : public testing::Test {
 public:
  void SetUp() override {
    // Setup the context.
    context_ = std::make_unique<StubTfLiteContext>(
        kTfLiteBuiltinConv2d,
        /*op_version=*/5,
        /*num_inputs=*/2,
        /*shape=*/std::vector<int>({1, 1, 1, 1}));
    TfLiteConvParams* const tf_options =
        static_cast<TfLiteConvParams*>(context_->node()->builtin_data);
    tf_options->stride_width = 1;
    tf_options->stride_height = 1;
    tf_options->dilation_width_factor = 1;
    tf_options->dilation_height_factor = 1;
    tf_options->activation = kTfLiteActRelu;

    parser_ = NewOperationParser(context_->node(), context_->registration());

    // If the op isn't supported, this test is moot.
    ASSERT_TRUE(parser_
                    ->IsSupported(context_.get(), context_->node(),
                                  context_->registration())
                    .ok());
  }

 protected:
  std::unique_ptr<StubTfLiteContext> context_;
  ::ml_drift::GraphFloat32 graph_;
  std::unique_ptr<TFLiteOperationParser> parser_;
  absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value_;
};

TEST_F(Conv2DOperationParserTest, TestIsSupported) {
  // Invalid op_version
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinConv2d,
      /*op_version=*/6,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid strides and dilation
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinConv2d,
      /*op_version=*/5,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  TfLiteConvParams* tf_options =
      static_cast<TfLiteConvParams*>(context->node()->builtin_data);
  tf_options->stride_width = 0;
  tf_options->stride_height = 0;
  tf_options->dilation_width_factor = 0;
  tf_options->dilation_height_factor = 0;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid dilation
  tf_options->stride_width = 1;
  tf_options->stride_height = 1;
  tf_options->dilation_width_factor = 0;
  tf_options->dilation_height_factor = 0;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid activation
  tf_options->stride_width = 1;
  tf_options->stride_height = 1;
  tf_options->dilation_width_factor = 1;
  tf_options->dilation_height_factor = 1;
  tf_options->activation = kTfLiteActSignBit;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid
  tf_options->stride_width = 1;
  tf_options->stride_height = 1;
  tf_options->dilation_width_factor = 1;
  tf_options->dilation_height_factor = 1;
  tf_options->activation = kTfLiteActRelu;
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST_F(Conv2DOperationParserTest, ParseWithSharedTensorsWorks) {
  constexpr int kLocalId = 2;
  constexpr int kGlobalId = 0;
  TensorIndexToBufferIdMap tensor_to_buffer_id_map({{kLocalId, kGlobalId}});
  SharedConstTensorsMap shared_tensor_map;
  ObjectReader reader(
      &graph_, context_.get(), context_->node(), &tensor_to_value_,
      /*quant_conversion_map=*/nullptr, &tensor_to_buffer_id_map,
      /*tensor_to_external_buffer_id_map=*/nullptr, &shared_tensor_map);
  parser_->Parse(context_->node(), context_->registration(), &graph_, &reader);
  ASSERT_EQ(graph_.inputs().size(), 2);
  const ::ml_drift::ValueId kWeightsValueId = graph_.inputs()[1]->id;

  ASSERT_THAT(shared_tensor_map.size(), 1);
  ASSERT_TRUE(shared_tensor_map.contains(kWeightsValueId));
  const SharedTfliteTensor kExpected{.tflite_tensor_id = kLocalId,
                                     .global_id = kGlobalId,
                                     .dequant_forced = false};
  EXPECT_EQ(shared_tensor_map.at(kWeightsValueId), kExpected);
}

// A grouped convolution whose per-group channel counts are not multiples of 4
// is replaced with SPLIT -> one CONVOLUTION_2D per group -> CONCAT.
TEST_F(Conv2DOperationParserTest, ParseSplitsGroupedConvIntoPerGroupConvs) {
  // 2 groups, each mapping 5 input channels to 3 output channels with a 1x2
  // kernel.
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinConv2d,
      /*op_version=*/5,
      /*num_inputs=*/3,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  context->ChangeTensorShape(1, {1, 1, 2, 10});  // input (BHWC)
  context->ChangeTensorShape(2, {6, 1, 2, 5});   // filter (OHWI)
  context->ChangeTensorShape(3, {6});            // bias
  context->ChangeTensorShape(4, {1, 1, 1, 6});   // output (BHWC)
  context->SetTensorType(2, kTfLiteFloat32, kTfLiteMmapRo);
  context->SetTensorType(3, kTfLiteFloat32, kTfLiteMmapRo);
  constexpr size_t kWeightsPerGroup = 3 * 1 * 2 * 5;
  const absl::Span<float> filter(context->tensor(2)->data.f,
                                 2 * kWeightsPerGroup);
  std::iota(filter.begin(), filter.end(), 0.0f);
  const absl::Span<float> bias(context->tensor(3)->data.f, 6);
  std::iota(bias.begin(), bias.end(), 100.0f);
  TfLiteConvParams* const tf_options =
      static_cast<TfLiteConvParams*>(context->node()->builtin_data);
  tf_options->stride_width = 1;
  tf_options->stride_height = 1;
  tf_options->dilation_width_factor = 1;
  tf_options->dilation_height_factor = 1;
  tf_options->padding = kTfLitePaddingValid;
  tf_options->activation = kTfLiteActNone;
  auto parser = NewOperationParser(context->node(), context->registration());
  ASSERT_OK(parser->IsSupported(context.get(), context->node(),
                                context->registration()));

  ::ml_drift::GraphFloat32 graph;
  absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value;
  ObjectReader reader(&graph, context.get(), context->node(), &tensor_to_value);
  parser->Parse(context->node(), context->registration(), &graph, &reader);

  const std::vector<::ml_drift::Node*> nodes = graph.nodes();
  ASSERT_EQ(nodes.size(), 4);
  ASSERT_EQ(nodes[0]->operation.type,
            ToString(::ml_drift::OperationType::kSplit));
  ASSERT_EQ(nodes[1]->operation.type,
            ToString(::ml_drift::OperationType::kConvolution2D));
  ASSERT_EQ(nodes[2]->operation.type,
            ToString(::ml_drift::OperationType::kConvolution2D));
  ASSERT_EQ(nodes[3]->operation.type,
            ToString(::ml_drift::OperationType::kConcat));
  const auto& conv0 = std::any_cast<const ::ml_drift::Convolution2DAttributes&>(
      nodes[1]->operation.attributes);
  const auto& conv1 = std::any_cast<const ::ml_drift::Convolution2DAttributes&>(
      nodes[2]->operation.attributes);
  EXPECT_EQ(conv0.groups, 1);
  EXPECT_EQ(conv1.groups, 1);
  // The filter and the per-group weights are both OHWI, so each group takes
  // one contiguous block of the filter's output channels.
  const auto& weights0 = ::ml_drift::GetFloatWeights(conv0);
  const auto& weights1 = ::ml_drift::GetFloatWeights(conv1);
  ASSERT_EQ(weights0.shape, ::ml_drift::OHWI(3, 1, 2, 5));
  ASSERT_EQ(weights1.shape, ::ml_drift::OHWI(3, 1, 2, 5));
  ASSERT_GE(weights0.data.size(), kWeightsPerGroup);
  ASSERT_GE(weights1.data.size(), kWeightsPerGroup);
  EXPECT_THAT(absl::MakeConstSpan(weights0.data).first(kWeightsPerGroup),
              ElementsAreArray(filter.first(kWeightsPerGroup)));
  EXPECT_THAT(absl::MakeConstSpan(weights1.data).first(kWeightsPerGroup),
              ElementsAreArray(filter.last(kWeightsPerGroup)));
  EXPECT_THAT(conv0.bias.data, ElementsAre(100.0f, 101.0f, 102.0f));
  EXPECT_THAT(conv1.bias.data, ElementsAre(103.0f, 104.0f, 105.0f));
}

TEST(DepthwiseConvolutionOperationParserTest, TestIsSupported) {
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinDepthwiseConv2d,
      /*op_version=*/7,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinDepthwiseConv2d,
      /*op_version=*/6,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  TfLiteDepthwiseConvParams* tf_options =
      static_cast<TfLiteDepthwiseConvParams*>(context->node()->builtin_data);
  // Invalid strides and dilation
  tf_options->stride_width = 0;
  tf_options->stride_height = 0;
  tf_options->dilation_width_factor = 0;
  tf_options->dilation_height_factor = 0;
  tf_options->depth_multiplier = 1;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid dilation
  tf_options->stride_width = 1;
  tf_options->stride_height = 1;
  tf_options->dilation_width_factor = 0;
  tf_options->dilation_height_factor = 0;
  tf_options->depth_multiplier = 1;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid activation
  tf_options->stride_width = 1;
  tf_options->stride_height = 1;
  tf_options->dilation_width_factor = 1;
  tf_options->dilation_height_factor = 1;
  tf_options->depth_multiplier = 1;
  tf_options->activation = kTfLiteActSignBit;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid depth_multiplier
  tf_options->stride_width = 1;
  tf_options->stride_height = 1;
  tf_options->dilation_width_factor = 1;
  tf_options->dilation_height_factor = 1;
  tf_options->depth_multiplier = 0;
  tf_options->activation = kTfLiteActRelu;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid
  tf_options->stride_width = 1;
  tf_options->stride_height = 1;
  tf_options->dilation_width_factor = 1;
  tf_options->dilation_height_factor = 1;
  tf_options->depth_multiplier = 1;
  tf_options->activation = kTfLiteActRelu;
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // invalid input tensor
  context->node()->inputs->data[0] = kTfLiteOptionalTensor;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  context->node()->inputs->data[0] = 0;

  // invalid RetrieveBuiltinData
  void* builtin_data = context->node()->builtin_data;
  context->node()->builtin_data = nullptr;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  context->node()->builtin_data = builtin_data;

  // invalid number of inputs
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinDepthwiseConv2d,
      /*op_version=*/6,
      /*num_inputs=*/3,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(DepthToSpaceOperationParserTest, TestIsSupported) {
  // Invalid num_inputs
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinDepthToSpace,
      /*op_version=*/1,
      /*num_inputs=*/0,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinDepthToSpace,
      /*op_version=*/1,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  TfLiteDepthToSpaceParams* d2s_params =
      static_cast<TfLiteDepthToSpaceParams*>(context->node()->builtin_data);
  // Invalid block_size
  d2s_params->block_size = 1;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid
  d2s_params->block_size = 2;
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // invalid RetrieveBuiltinData
  void* builtin_data = context->node()->builtin_data;
  context->node()->builtin_data = nullptr;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  context->node()->builtin_data = builtin_data;
}

TEST(DequantizeOperationParserTest, TestIsSupported) {
  // Invalid op_version
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinDequantize,
      /*op_version=*/4,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration(),
                                   /*allow_quant_ops=*/true);
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid num_inputs
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinDequantize,
      /*op_version=*/1,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid input type
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinDequantize,
      /*op_version=*/1,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  context->tensor(1)->type = kTfLiteInt16;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid without Density support
  context->tensor(1)->type = kTfLiteInt8;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(DequantizeOperationParserTest, ParseConstSub4dShapesMatchOutputs) {
  const std::pair<std::vector<int>, ::ml_drift::BHWC> kCases[] = {
      {{4, 3}, ::ml_drift::BHWC(4, 1, 1, 3)},
      {{2, 3, 4}, ::ml_drift::BHWC(2, 1, 3, 4)},
  };
  for (const auto& [dims, expected_shape] : kCases) {
    auto context = std::make_unique<StubTfLiteContext>(
        kTfLiteBuiltinDequantize, /*op_version=*/1, /*num_inputs=*/1, dims);
    context->QuantizeTensor(1, kTfLiteInt8);
    context->SetTensorType(1, kTfLiteInt8, kTfLiteMmapRo);
    const int n = expected_shape.DimensionsProduct();
    context->tensor(1)->bytes = n * sizeof(int8_t);
    context->tensor(1)->params = {.scale = 0.5f, .zero_point = 2};
    for (int i = 0; i < n; ++i) {
      context->tensor(1)->data.int8[i] = static_cast<int8_t>(i);
    }

    auto parser = NewOperationParser(context->node(), context->registration(),
                                     /*allow_quant_ops=*/true);
    ASSERT_OK(parser->IsSupported(context.get(), context->node(),
                                  context->registration()));

    ::ml_drift::GraphFloat32 graph;
    absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value;
    ObjectReader reader(&graph, context.get(), context->node(),
                        &tensor_to_value);
    parser->Parse(context->node(), context->registration(), &graph, &reader);

    ASSERT_EQ(graph.nodes().size(), 1);
    const auto* attr = std::any_cast<::ml_drift::ConstTensorAttributes>(
        &graph.nodes()[0]->operation.attributes);
    ASSERT_NE(attr, nullptr);
    const auto* tensor = std::get_if<::ml_drift::TensorFloat32>(&attr->tensor);
    ASSERT_NE(tensor, nullptr);
    ASSERT_EQ(graph.outputs().size(), 1);
    EXPECT_EQ(tensor->shape, expected_shape);
    EXPECT_EQ(graph.outputs()[0]->tensor.shape, tensor->shape);
    EXPECT_FLOAT_EQ(tensor->data[0], -1.0f);
    EXPECT_FLOAT_EQ(tensor->data[n - 1], 0.5f * (n - 3));
  }
}

TEST(LogicalElementwiseOperationParserTest, TestIsSupported) {
  // Invalid num_inputs
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinEqual,
      /*op_version=*/3,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid consumer
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinEqual,
      /*op_version=*/2,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid amount of operands
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // invalid RetrieveBuiltinData
  void* builtin_data = context->node()->builtin_data;
  context->node()->builtin_data = nullptr;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  context->node()->builtin_data = builtin_data;
}

TEST(ArithmeticUnaryElementwiseOperationParserTest, TestIsSupported) {
  // Invalid num_inputs
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinAbs,
      /*op_version=*/3,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinAbs,
      /*op_version=*/2,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // invalid input tensor
  context->node()->inputs->data[0] = kTfLiteOptionalTensor;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  context->node()->inputs->data[0] = 0;
}

TEST(ArithmeticBinaryElementwiseOperationParserTest, TestIsSupported) {
  // Invalid num_inputs
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinDiv,
      /*op_version=*/3,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinDiv,
      /*op_version=*/2,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // Identical runtime inputs: DIV(x, x) -> kCopy + kDiv.
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinDiv,
      /*op_version=*/2,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 4, 1, 32}));
  context->node()->inputs->data[1] = context->node()->inputs->data[0];
  EXPECT_OK(parser->IsSupported(context.get(), context->node(),
                                context->registration()));

  ::ml_drift::GraphFloat32 graph;
  absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value;
  ObjectReader reader(&graph, context.get(), context->node(), &tensor_to_value,
                      /*quant_conversion_map=*/nullptr,
                      /*tensor_to_buffer_id_map=*/nullptr,
                      /*shared_tensor_map=*/nullptr);
  parser->Parse(context->node(), context->registration(), &graph, &reader);
  ASSERT_EQ(graph.nodes().size(), 2);
  EXPECT_EQ(graph.nodes()[0]->operation.type,
            ToString(::ml_drift::OperationType::kCopy));
  EXPECT_EQ(graph.nodes()[1]->operation.type,
            ToString(::ml_drift::OperationType::kDiv));
  EXPECT_EQ(graph.FindInputs(graph.nodes()[1]->id).size(), 2);
  EXPECT_EQ(graph.FindOutputs(graph.nodes()[1]->id).size(), 1);
}

TEST(ArithmeticBinaryElementwiseOperationParserTest,
     TestIsSupportedWithTwoConstInputs) {
  // SUB([4,1] const, [1,4] const) -> [4,4], i.e. the root of the constant
  // attention mask subgraph of a transformer encoder.
  auto context =
      std::make_unique<StubTfLiteContext>(kTfLiteBuiltinSub,
                                          /*op_version=*/2,
                                          /*num_inputs=*/2,
                                          /*shape=*/std::vector<int>({1, 1}));
  context->ChangeTensorShape(1, {4, 1});
  context->ChangeTensorShape(2, {1, 4});
  context->ChangeTensorShape(3, {4, 4});
  context->SetTensorType(1, kTfLiteFloat32, kTfLiteMmapRo);
  context->SetTensorType(2, kTfLiteFloat32, kTfLiteMmapRo);
  auto parser = NewOperationParser(context->node(), context->registration());
  auto status = parser->IsSupported(context.get(), context->node(),
                                    context->registration());
  EXPECT_TRUE(status.ok()) << status;

  // Constant inputs of different ranks are rejected: the BHWC mapping of
  // constants is left-aligned, whereas TFLite broadcasting is right-aligned.
  context->ChangeTensorShape(2, {4});
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // Unsupported constant tensor types are rejected.
  context->ChangeTensorShape(2, {1, 4});
  context->SetTensorType(2, kTfLiteInt64, kTfLiteMmapRo);
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(ArithmeticBinaryElementwiseOperationParserTest,
     ConstantInput1DOutputUsesBhwcNotLinear) {
  auto context =
      std::make_unique<StubTfLiteContext>(kTfLiteBuiltinAdd,
                                          /*op_version=*/2,
                                          /*num_inputs=*/2,
                                          /*shape=*/std::vector<int>({1}));
  context->ChangeTensorShape(1, {1});
  context->ChangeTensorShape(2, {4});
  context->ChangeTensorShape(3, {4});
  context->SetTensorType(2, kTfLiteFloat32, kTfLiteMmapRo);
  for (int i = 0; i < 4; ++i) {
    context->tensors[2].data.f[i] = static_cast<float>(i);
  }
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_OK(parser->IsSupported(context.get(), context->node(),
                                context->registration()));

  ::ml_drift::GraphFloat32 graph;
  absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value;
  ObjectReader reader(&graph, context.get(), context->node(), &tensor_to_value,
                      /*quant_conversion_map=*/nullptr,
                      /*tensor_to_buffer_id_map=*/nullptr,
                      /*shared_tensor_map=*/nullptr);
  parser->Parse(context->node(), context->registration(), &graph, &reader);
  ASSERT_EQ(graph.nodes().size(), 1);
  EXPECT_EQ(graph.nodes()[0]->operation.type,
            ToString(::ml_drift::OperationType::kAdd));
  const auto& attr = std::any_cast<const ::ml_drift::ElementwiseAttributes&>(
      graph.nodes()[0]->operation.attributes);
  const bool is_linear = std::holds_alternative<
      ::ml_drift::Tensor<::ml_drift::Linear, ::ml_drift::DataType::kFloat32>>(
      attr.param);
  EXPECT_FALSE(is_linear);
  const auto* t = std::get_if<
      ::ml_drift::Tensor<::ml_drift::BHWC, ::ml_drift::DataType::kFloat32>>(
      &attr.param);
  ASSERT_TRUE(t);
  EXPECT_EQ(t->shape, ::ml_drift::BHWC(4, 1, 1, 1));
  EXPECT_THAT(t->data, ElementsAre(0.0f, 1.0f, 2.0f, 3.0f));
}

TEST(ArithmeticBinaryElementwiseOperationParserTest,
     ConstantInput2DSameRankMatchesOutputLayout) {
  auto context =
      std::make_unique<StubTfLiteContext>(kTfLiteBuiltinAdd,
                                          /*op_version=*/2,
                                          /*num_inputs=*/2,
                                          /*shape=*/std::vector<int>({4, 8}));
  context->SetTensorType(2, kTfLiteFloat32, kTfLiteMmapRo);
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_OK(parser->IsSupported(context.get(), context->node(),
                                context->registration()));

  ::ml_drift::GraphFloat32 graph;
  absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value;
  ObjectReader reader(&graph, context.get(), context->node(), &tensor_to_value,
                      /*quant_conversion_map=*/nullptr,
                      /*tensor_to_buffer_id_map=*/nullptr,
                      /*shared_tensor_map=*/nullptr);
  parser->Parse(context->node(), context->registration(), &graph, &reader);
  ASSERT_EQ(graph.nodes().size(), 1);
  EXPECT_EQ(graph.nodes()[0]->operation.type,
            ToString(::ml_drift::OperationType::kAdd));
  const auto& attr = std::any_cast<const ::ml_drift::ElementwiseAttributes&>(
      graph.nodes()[0]->operation.attributes);
  const auto* t = std::get_if<
      ::ml_drift::Tensor<::ml_drift::BHWC, ::ml_drift::DataType::kFloat32>>(
      &attr.param);
  ASSERT_TRUE(t);
  EXPECT_EQ(t->shape, ::ml_drift::BHWC(4, 1, 1, 8));
}

TEST(ArithmeticBinaryElementwiseOperationParserTest,
     ConstantInputHigherRankBroadcastsRuntimeInput) {
  // Runtime [4, 8] + Const [1, 4, 8] -> [1, 4, 8] must reshape runtime input
  // from BHWC(4,1,1,8) to BHWC(1,1,4,8) before add.
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinAdd,
      /*op_version=*/2,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 4, 8}));
  context->ChangeTensorShape(1, {4, 8});
  context->ChangeTensorShape(2, {1, 4, 8});
  context->ChangeTensorShape(3, {1, 4, 8});
  context->SetTensorType(2, kTfLiteFloat32, kTfLiteMmapRo);
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_OK(parser->IsSupported(context.get(), context->node(),
                                context->registration()));

  ::ml_drift::GraphFloat32 graph;
  absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value;
  ObjectReader reader(&graph, context.get(), context->node(), &tensor_to_value,
                      /*quant_conversion_map=*/nullptr,
                      /*tensor_to_buffer_id_map=*/nullptr,
                      /*shared_tensor_map=*/nullptr);
  parser->Parse(context->node(), context->registration(), &graph, &reader);
  ASSERT_EQ(graph.nodes().size(), 2);
  EXPECT_EQ(graph.nodes()[0]->operation.type,
            ToString(::ml_drift::OperationType::kReshape));
  EXPECT_EQ(graph.nodes()[1]->operation.type,
            ToString(::ml_drift::OperationType::kAdd));
  const auto reshape_outputs = graph.FindOutputs(graph.nodes()[0]->id);
  const auto add_inputs = graph.FindInputs(graph.nodes()[1]->id);
  ASSERT_EQ(reshape_outputs.size(), 1);
  ASSERT_EQ(add_inputs.size(), 1);
  EXPECT_EQ(add_inputs[0]->id, reshape_outputs[0]->id);
  EXPECT_EQ(reshape_outputs[0]->tensor.shape, ::ml_drift::BHWC(1, 1, 4, 8));
  const auto& attr = std::any_cast<const ::ml_drift::ElementwiseAttributes&>(
      graph.nodes()[1]->operation.attributes);
  EXPECT_FALSE(attr.runtime_tensor_is_second);
  const auto* t = std::get_if<
      ::ml_drift::Tensor<::ml_drift::BHWC, ::ml_drift::DataType::kFloat32>>(
      &attr.param);
  ASSERT_TRUE(t);
  EXPECT_EQ(t->shape, ::ml_drift::BHWC(1, 1, 4, 8));
}

TEST(ArithmeticBinaryElementwiseOperationParserTest,
     ConstantInputHigherRankFirstBroadcastsRuntimeInput) {
  // Const [1, 4, 8] - Runtime [4, 8] -> [1, 4, 8] must reshape runtime input
  // and set runtime_tensor_is_second == true.
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinSub,
      /*op_version=*/2,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 4, 8}));
  context->ChangeTensorShape(1, {1, 4, 8});
  context->ChangeTensorShape(2, {4, 8});
  context->ChangeTensorShape(3, {1, 4, 8});
  context->SetTensorType(1, kTfLiteFloat32, kTfLiteMmapRo);
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_OK(parser->IsSupported(context.get(), context->node(),
                                context->registration()));

  ::ml_drift::GraphFloat32 graph;
  absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value;
  ObjectReader reader(&graph, context.get(), context->node(), &tensor_to_value,
                      /*quant_conversion_map=*/nullptr,
                      /*tensor_to_buffer_id_map=*/nullptr,
                      /*shared_tensor_map=*/nullptr);
  parser->Parse(context->node(), context->registration(), &graph, &reader);
  ASSERT_EQ(graph.nodes().size(), 2);
  EXPECT_EQ(graph.nodes()[0]->operation.type,
            ToString(::ml_drift::OperationType::kReshape));
  EXPECT_EQ(graph.nodes()[1]->operation.type,
            ToString(::ml_drift::OperationType::kSub));
  const auto reshape_outputs = graph.FindOutputs(graph.nodes()[0]->id);
  const auto sub_inputs = graph.FindInputs(graph.nodes()[1]->id);
  ASSERT_EQ(reshape_outputs.size(), 1);
  ASSERT_EQ(sub_inputs.size(), 1);
  EXPECT_EQ(sub_inputs[0]->id, reshape_outputs[0]->id);
  EXPECT_EQ(reshape_outputs[0]->tensor.shape, ::ml_drift::BHWC(1, 1, 4, 8));
  const auto& attr = std::any_cast<const ::ml_drift::ElementwiseAttributes&>(
      graph.nodes()[1]->operation.attributes);
  EXPECT_TRUE(attr.runtime_tensor_is_second);
  const auto* t = std::get_if<
      ::ml_drift::Tensor<::ml_drift::BHWC, ::ml_drift::DataType::kFloat32>>(
      &attr.param);
  ASSERT_TRUE(t);
  EXPECT_EQ(t->shape, ::ml_drift::BHWC(1, 1, 4, 8));
}

class FullyConnectedOperationParserTest : public testing::Test {
  void SetUp() override {
    context_ = std::make_unique<StubTfLiteContext>(
        kTfLiteBuiltinFullyConnected,
        /*op_version=*/9,
        /*num_inputs=*/2,
        /*shape=*/std::vector<int>({1, 1, 1, 1}));
    parser_ = NewOperationParser(context_->node(), context_->registration());

    ASSERT_TRUE(parser_
                    ->IsSupported(context_.get(), context_->node(),
                                  context_->registration())
                    .ok());
  }

 protected:
  void QuantizeTensor(int main_node_input_id) {
    context_->MakeTensorQuantized(main_node_input_id);
  }

  std::unique_ptr<StubTfLiteContext> context_;
  ::ml_drift::GraphFloat32 graph_;
  std::unique_ptr<TFLiteOperationParser> parser_;
  absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value_;
};

TEST_F(FullyConnectedOperationParserTest, TestIsSupported) {
  // Invalid num_inputs
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinFullyConnected,
      /*op_version=*/9,
      /*num_inputs=*/3,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid weights_format
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinFullyConnected,
      /*op_version=*/9,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  TfLiteFullyConnectedParams* tf_options =
      static_cast<TfLiteFullyConnectedParams*>(context->node()->builtin_data);
  tf_options->weights_format =
      kTfLiteFullyConnectedWeightsFormatShuffled4x16Int8;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid keep_num_dims
  tf_options->weights_format = kTfLiteFullyConnectedWeightsFormatDefault;
  tf_options->keep_num_dims = true;
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid keep_num_dims
  context->tensor(1)->dims->size = 3;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST_F(FullyConnectedOperationParserTest, ParseWithSharedTensorsWorks) {
  constexpr int kLocalId = 2;
  constexpr int kGlobalId = 0;
  TensorIndexToBufferIdMap tensor_to_buffer_id_map({{kLocalId, kGlobalId}});
  SharedConstTensorsMap shared_tensor_map;
  ObjectReader reader(
      &graph_, context_.get(), context_->node(), &tensor_to_value_,
      /*quant_conversion_map=*/nullptr, &tensor_to_buffer_id_map,
      /*tensor_to_external_buffer_id_map=*/nullptr, &shared_tensor_map);
  parser_->Parse(context_->node(), context_->registration(), &graph_, &reader);

  ASSERT_EQ(graph_.inputs().size(), 2);
  const ::ml_drift::ValueId kWeightsValueId = graph_.inputs()[1]->id;

  ASSERT_EQ(shared_tensor_map.size(), 1);
  ASSERT_TRUE(shared_tensor_map.contains(kWeightsValueId));

  const SharedTfliteTensor kExpected{.tflite_tensor_id = kLocalId,
                                     .global_id = kGlobalId,
                                     .dequant_forced = false};
  EXPECT_EQ(shared_tensor_map.at(kWeightsValueId), kExpected);
}

TEST_F(FullyConnectedOperationParserTest,
       ParseWithSharedQuantizedTensorsWorks) {
  this->QuantizeTensor(/*main_node_input_id=*/1);
  constexpr int kLocalId = 2;
  constexpr int kGlobalId = 0;
  TensorIndexToBufferIdMap tensor_to_buffer_id_map({{kLocalId, kGlobalId}});
  SharedConstTensorsMap shared_tensor_map;
  ObjectReader reader(
      &graph_, context_.get(), context_->node(), &tensor_to_value_,
      /*quant_conversion_map=*/nullptr, &tensor_to_buffer_id_map,
      /*tensor_to_external_buffer_id_map=*/nullptr, &shared_tensor_map);
  parser_->Parse(context_->node(), context_->registration(), &graph_, &reader);

  ASSERT_EQ(graph_.inputs().size(), 2);
  const ::ml_drift::ValueId kWeightsValueId = graph_.inputs()[1]->id;

  ASSERT_EQ(shared_tensor_map.size(), 1);
  ASSERT_TRUE(shared_tensor_map.contains(kWeightsValueId));

  const SharedTfliteTensor kExpected{.tflite_tensor_id = kLocalId,
                                     .global_id = kGlobalId,
                                     .dequant_forced = false};
  EXPECT_EQ(shared_tensor_map.at(kWeightsValueId), kExpected);

  EXPECT_EQ(graph_.nodes()[0]->operation.attributes.type(),
            typeid(::ml_drift::FullyConnectedInt8Attributes));
}

TEST_F(FullyConnectedOperationParserTest,
       ParseWithSharedBlockwiseQuantizedTensorsWorks) {
  context_->ChangeTensorShape(1, std::vector<int>({1, 1, 1, 64}));
  context_->ChangeTensorShape(2, std::vector<int>({8, 1, 1, 64}));
  context_->ChangeTensorShape(3, std::vector<int>({1, 1, 1, 8}));

  const int kWeightsTensorId = 2;
  TfLiteTensor* weights_tensor = context_->tensor(kWeightsTensorId);
  weights_tensor->type = kTfLiteInt8;
  weights_tensor->quantization.type = kTfLiteBlockwiseQuantization;
  auto quant_params = std::make_unique<TfLiteBlockwiseQuantization>();
  quant_params->scale = -1;
  quant_params->zero_point = -1;
  quant_params->blocksize = 32;
  quant_params->quantized_dimension = 0;
  weights_tensor->quantization.params = quant_params.release();

  constexpr int kLocalId = 2;
  constexpr int kGlobalId = 0;
  TensorIndexToBufferIdMap tensor_to_buffer_id_map({{kLocalId, kGlobalId}});
  SharedConstTensorsMap shared_tensor_map;
  ObjectReader reader(
      &graph_, context_.get(), context_->node(), &tensor_to_value_,
      /*quant_conversion_map=*/nullptr, &tensor_to_buffer_id_map,
      /*tensor_to_external_buffer_id_map=*/nullptr, &shared_tensor_map);
  parser_->Parse(context_->node(), context_->registration(), &graph_, &reader);

  ASSERT_EQ(graph_.nodes().size(), 1);
  EXPECT_EQ(graph_.nodes()[0]->operation.attributes.type(),
            typeid(::ml_drift::FullyConnectedInt8Attributes));

  const auto& attr =
      std::any_cast<const ::ml_drift::FullyConnectedInt8Attributes&>(
          graph_.nodes()[0]->operation.attributes);

  EXPECT_EQ(attr.scale.shape.o, 8);
  EXPECT_EQ(attr.scale.shape.h, 1);
  EXPECT_EQ(attr.scale.shape.w, 1);
  EXPECT_EQ(attr.scale.shape.i, 2);  // 64 / 32
}

TEST_F(FullyConnectedOperationParserTest, ParseSrc3dDst2d) {
  context_->ChangeTensorShape(1, std::vector<int>({1, 16, 4}));
  context_->ChangeTensorShape(2, std::vector<int>({8, 1, 1, 4}));
  context_->ChangeTensorShape(3, std::vector<int>({16, 8}));

  ObjectReader reader(&graph_, context_.get(), context_->node(),
                      &tensor_to_value_,
                      /*quant_conversion_map=*/nullptr,
                      /*tensor_to_buffer_id_map=*/nullptr,
                      /*shared_tensor_map=*/nullptr);
  parser_->Parse(context_->node(), context_->registration(), &graph_, &reader);

  ASSERT_EQ(graph_.nodes().size(), 2);  // added reshape node for output
  ASSERT_EQ(
      ::ml_drift::OperationTypeFromString(graph_.nodes()[0]->operation.type),
      ::ml_drift::OperationType::kFullyConnected);
  ASSERT_EQ(
      ::ml_drift::OperationTypeFromString(graph_.nodes()[1]->operation.type),
      ::ml_drift::OperationType::kReshape);
  auto fc_input = graph_.FindInputs(graph_.nodes()[0]->id)[0];
  ASSERT_EQ(fc_input->tensor.shape, ::ml_drift::BHWC(1, 1, 16, 4));
  auto fc_output = graph_.FindOutputs(graph_.nodes()[0]->id)[0];
  ASSERT_EQ(fc_output->tensor.shape, ::ml_drift::BHWC(1, 1, 16, 8));
  ASSERT_EQ(graph_.inputs()[0]->tensor.shape, ::ml_drift::BHWC(1, 1, 16, 4));
  ASSERT_EQ(graph_.outputs()[0]->tensor.shape, ::ml_drift::BHWC(16, 1, 1, 8));
}

// Expects `type` then a RESHAPE from BHWC(1, 1, 16, 8) to BHWC(16, 1, 1, 8).
void ExpectFullyConnectedOutputReshape(const ::ml_drift::GraphFloat32& graph,
                                       ::ml_drift::OperationType type) {
  ASSERT_GE(graph.nodes().size(), 2);
  EXPECT_EQ(
      ::ml_drift::OperationTypeFromString(graph.nodes()[0]->operation.type),
      type);
  EXPECT_EQ(
      ::ml_drift::OperationTypeFromString(graph.nodes()[1]->operation.type),
      ::ml_drift::OperationType::kReshape);
  EXPECT_EQ(graph.FindOutputs(graph.nodes()[0]->id)[0]->tensor.shape,
            ::ml_drift::BHWC(1, 1, 16, 8));
  EXPECT_EQ(graph.FindInputs(graph.nodes()[1]->id)[0],
            graph.FindOutputs(graph.nodes()[0]->id)[0]);
  EXPECT_EQ(std::any_cast<const ::ml_drift::ReshapeAttributes&>(
                graph.nodes()[1]->operation.attributes)
                .new_shape,
            ::ml_drift::BHWC(16, 1, 1, 8));
  ASSERT_EQ(graph.outputs().size(), 1);
  EXPECT_EQ(graph.outputs()[0]->tensor.shape, ::ml_drift::BHWC(16, 1, 1, 8));
}

TEST_F(FullyConnectedOperationParserTest, ParseInt8WeightsSrc3dDst2d) {
  context_->ChangeTensorShape(1, std::vector<int>({1, 16, 4}));
  context_->ChangeTensorShape(2, std::vector<int>({8, 4}));
  context_->ChangeTensorShape(3, std::vector<int>({16, 8}));
  context_->QuantizeTensor(2, kTfLiteInt8);
  context_->SetTensorType(2, kTfLiteInt8, kTfLiteMmapRo);
  ASSERT_TRUE(parser_
                  ->IsSupported(context_.get(), context_->node(),
                                context_->registration())
                  .ok());

  ObjectReader reader(&graph_, context_.get(), context_->node(),
                      &tensor_to_value_,
                      /*quant_conversion_map=*/nullptr,
                      /*tensor_to_buffer_id_map=*/nullptr,
                      /*shared_tensor_map=*/nullptr);
  parser_->Parse(context_->node(), context_->registration(), &graph_, &reader);

  ASSERT_EQ(graph_.nodes().size(), 2);
  ASSERT_NO_FATAL_FAILURE(ExpectFullyConnectedOutputReshape(
      graph_, ::ml_drift::OperationType::kFullyConnectedInt8));
}

TEST_F(FullyConnectedOperationParserTest, ParseInt4BlockwiseWeightsSrc3dDst2d) {
  context_->ChangeTensorShape(1, std::vector<int>({1, 16, 64}));
  context_->ChangeTensorShape(2, std::vector<int>({8, 64}));
  context_->ChangeTensorShape(3, std::vector<int>({16, 8}));
  // The blockwise scales, one per block of 32 inputs (8 x 2), in the stub's
  // otherwise unused tensor 0.
  context_->ChangeTensorShape(0, std::vector<int>({8, 2}));
  TfLiteTensor* weights_tensor = context_->tensor(2);
  weights_tensor->type = kTfLiteInt4;
  weights_tensor->allocation_type = kTfLiteMmapRo;
  weights_tensor->quantization.type = kTfLiteBlockwiseQuantization;
  auto quant_params = std::make_unique<TfLiteBlockwiseQuantization>();
  quant_params->scale = 0;
  quant_params->zero_point = -1;
  quant_params->blocksize = 32;
  quant_params->quantized_dimension = 0;
  weights_tensor->quantization.params = quant_params.release();

  ASSERT_TRUE(parser_
                  ->IsSupported(context_.get(), context_->node(),
                                context_->registration())
                  .ok());

  ObjectReader reader(&graph_, context_.get(), context_->node(),
                      &tensor_to_value_,
                      /*quant_conversion_map=*/nullptr,
                      /*tensor_to_buffer_id_map=*/nullptr,
                      /*shared_tensor_map=*/nullptr);
  parser_->Parse(context_->node(), context_->registration(), &graph_, &reader);

  ASSERT_EQ(graph_.nodes().size(), 2);
  ASSERT_NO_FATAL_FAILURE(ExpectFullyConnectedOutputReshape(
      graph_, ::ml_drift::OperationType::kFullyConnectedInt4));
}

// Parses a [1, 16, 4] x [8, 4] -> [16, 8] FULLY_CONNECTED (the caller sets
// the weights) with a fused RELU and expects the RELU after the output
// RESHAPE, reading its output and writing the graph output.
void ExpectFusedReluAfterOutputReshape(StubTfLiteContext* context,
                                       TFLiteOperationParser* parser,
                                       ::ml_drift::OperationType type) {
  context->ChangeTensorShape(1, std::vector<int>({1, 16, 4}));
  context->ChangeTensorShape(3, std::vector<int>({16, 8}));
  static_cast<TfLiteFullyConnectedParams*>(context->node()->builtin_data)
      ->activation = kTfLiteActRelu;
  ASSERT_TRUE(
      parser->IsSupported(context, context->node(), context->registration())
          .ok());
  ::ml_drift::GraphFloat32 graph;
  absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value;
  ObjectReader reader(&graph, context, context->node(), &tensor_to_value,
                      /*quant_conversion_map=*/nullptr,
                      /*tensor_to_buffer_id_map=*/nullptr,
                      /*shared_tensor_map=*/nullptr);
  parser->Parse(context->node(), context->registration(), &graph, &reader);

  ASSERT_EQ(graph.nodes().size(), 3);
  ASSERT_NO_FATAL_FAILURE(ExpectFullyConnectedOutputReshape(graph, type));
  EXPECT_EQ(
      ::ml_drift::OperationTypeFromString(graph.nodes()[2]->operation.type),
      ::ml_drift::OperationType::kRelu);
  EXPECT_EQ(graph.FindInputs(graph.nodes()[2]->id)[0],
            graph.FindOutputs(graph.nodes()[1]->id)[0]);
  EXPECT_EQ(graph.FindOutputs(graph.nodes()[2]->id)[0], graph.outputs()[0]);
}

TEST_F(FullyConnectedOperationParserTest,
       ParseRuntimeWeightsSrc3dDst2dWithFusedRelu) {
  context_->ChangeTensorShape(2, std::vector<int>({8, 4}));
  ExpectFusedReluAfterOutputReshape(context_.get(), parser_.get(),
                                    ::ml_drift::OperationType::kFullyConnected);
}

TEST_F(FullyConnectedOperationParserTest,
       ParseInt8WeightsSrc3dDst2dWithFusedRelu) {
  context_->ChangeTensorShape(2, std::vector<int>({8, 4}));
  context_->QuantizeTensor(2, kTfLiteInt8);
  context_->SetTensorType(2, kTfLiteInt8, kTfLiteMmapRo);
  ExpectFusedReluAfterOutputReshape(
      context_.get(), parser_.get(),
      ::ml_drift::OperationType::kFullyConnectedInt8);
}

TEST_F(FullyConnectedOperationParserTest,
       ParseFloatWeightsSrc3dDst2dWithFusedRelu) {
  context_->ChangeTensorShape(2, std::vector<int>({8, 4}));
  context_->SetTensorType(2, kTfLiteFloat32, kTfLiteMmapRo);
  ExpectFusedReluAfterOutputReshape(context_.get(), parser_.get(),
                                    ::ml_drift::OperationType::kConvolution2D);
}

TEST(GatherOperationParserTest, TestNumInputs) {
  // Invalid num_inputs
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinGather,
      /*op_version=*/1,
      /*num_inputs=*/1, /*shape=*/std::vector<int>({1, 1, 1, 1}));
  std::unique_ptr<TFLiteOperationParser> parser =
      NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid num inputs
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinGather,
      /*op_version=*/1,
      /*num_inputs=*/3, /*shape=*/std::vector<int>({1, 1, 1, 1}));
  context->tensor(2)->dims->size = 1;
  context->tensor(2)->type = kTfLiteInt32;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(GatherOperationParserTest, TestValueTensor) {
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinGather,
      /*op_version=*/1,
      /*num_inputs=*/2, /*shape=*/std::vector<int>({1, 1, 1, 1}));
  std::unique_ptr<TFLiteOperationParser> parser =
      NewOperationParser(context->node(), context->registration());
  // INVALID with constant value tensor
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinGather,
      /*op_version=*/1,
      /*num_inputs=*/2, /*shape=*/std::vector<int>({1, 1, 1, 1}));
  context->tensor(2)->dims->size = 1;
  context->tensor(2)->type = kTfLiteFloat32;
  context->tensor(1)->allocation_type = kTfLiteMmapRo;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // VALID
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinGather,
      /*op_version=*/1,
      /*num_inputs=*/2, /*shape=*/std::vector<int>({1, 1, 1, 1}));
  context->tensor(2)->dims->size = 1;
  context->tensor(2)->type = kTfLiteInt32;
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(GatherOperationParserTest, TestIndicesTensor) {
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinGather,
      /*op_version=*/1,
      /*num_inputs=*/2, /*shape=*/std::vector<int>({1, 1, 1, 1}));
  std::unique_ptr<TFLiteOperationParser> parser =
      NewOperationParser(context->node(), context->registration());
  // Need 1D indices
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinGather,
      /*op_version=*/1,
      /*num_inputs=*/2, /*shape=*/std::vector<int>({1, 1, 1, 1}));
  context->tensor(2)->dims->size = 2;
  context->tensor(2)->type = kTfLiteInt32;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Need int32 indices
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinGather,
      /*op_version=*/1,
      /*num_inputs=*/2, /*shape=*/std::vector<int>({1, 1, 1, 1}));
  context->tensor(2)->dims->size = 1;
  context->tensor(2)->type = kTfLiteFloat32;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // VALID with constant indices
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinGather,
      /*op_version=*/1,
      /*num_inputs=*/2, /*shape=*/std::vector<int>({1, 1, 1, 1}));
  context->tensor(2)->dims->size = 1;
  context->tensor(2)->type = kTfLiteInt32;
  context->tensor(2)->allocation_type = kTfLiteMmapRo;
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(GatherOperationParserTest, ValidConstantValueTensor) {
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinGather,
      /*op_version=*/1,
      /*num_inputs=*/2, /*shape=*/std::vector<int>({1, 1, 1, 1}));
  std::unique_ptr<TFLiteOperationParser> parser =
      NewOperationParser(context->node(), context->registration());
  context->tensor(1)->allocation_type = kTfLiteMmapRo;  // constant value tensor
  context->tensor(2)->dims->size = 1;
  context->tensor(2)->type = kTfLiteInt32;
  context->tensor(2)->allocation_type = kTfLiteArenaRw;  // runtime indices
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(HardSwishOperationParserTest, TestIsSupported) {
  // Invalid num_inputs
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinHardSwish,
      /*op_version=*/1,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinHardSwish,
      /*op_version=*/1,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(LSTMOperationParserTest, TestIsSupported) {
  // Invalid op_version
  auto context =
      std::make_unique<StubTfLiteContext>(kTfLiteBuiltinLstm,
                                          /*op_version=*/5,
                                          /*num_inputs=*/24,
                                          /*shape=*/std::vector<int>({1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid num_inputs for kTfLiteLSTMFullKernel
  context =
      std::make_unique<StubTfLiteContext>(kTfLiteBuiltinLstm,
                                          /*op_version=*/1,
                                          /*num_inputs=*/1,
                                          /*shape=*/std::vector<int>({1, 1}));
  TfLiteLSTMParams* tf_options =
      static_cast<TfLiteLSTMParams*>(context->node()->builtin_data);
  tf_options->kernel_type = kTfLiteLSTMFullKernel;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid activation for kTfLiteLSTMFullKernel
  context =
      std::make_unique<StubTfLiteContext>(kTfLiteBuiltinLstm,
                                          /*op_version=*/1,
                                          /*num_inputs=*/24,
                                          /*shape=*/std::vector<int>({1, 1}));
  tf_options = static_cast<TfLiteLSTMParams*>(context->node()->builtin_data);
  tf_options->kernel_type = kTfLiteLSTMFullKernel;
  tf_options->activation = kTfLiteActRelu;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid
  tf_options->activation = kTfLiteActSigmoid;
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(MulOperationParserTest, TestIsSupported) {
  // Invalid op_version
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinMul,
      /*op_version=*/9,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid (version 8)
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinMul,
      /*op_version=*/8,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid activation
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinMul,
      /*op_version=*/4,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  TfLiteMulParams* tf_options =
      static_cast<TfLiteMulParams*>(context->node()->builtin_data);
  tf_options->activation = kTfLiteActSignBit;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid activation
  tf_options->activation = kTfLiteActSignBit;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid activation
  tf_options->activation = kTfLiteActSigmoid;
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid dims (first_has_smaller_dim && second_has_smaller_dim) broadcasting
  // scenario.
  context->tensor(1)->dims->data[0] = 256;
  context->tensor(2)->dims->data[1] = 256;
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(MulOperationParserTest, TestIsSupportedFailed) {
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinMul,
      /*op_version=*/4,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  std::unique_ptr<TFLiteOperationParser> parser =
      NewOperationParser(context->node(), context->registration());
  context->ChangeTensorShape(1, {2});
  context->ChangeTensorShape(2, {1, 3});
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(PackOperationParserTest, TestIsSupported) {
  // Always pass
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinPack,
      /*op_version=*/1,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(PadOperationParserTest, TestIsSupported) {
  // Invalid op_version
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinPad,
      /*op_version=*/3,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({4, 2, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid num_inputs
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinPad,
      /*op_version=*/2,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({4, 2, 1, 1}));
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinPad,
      /*op_version=*/2,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({4, 2, 1, 1}));
  context->tensor(2)->allocation_type = kTfLiteMmapRo;  // Treat input2 as const
  // Invalid padding dimension 4d
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid padding dimension 4x2
  context->tensor(2)->dims->size = 2;
  context->tensor(2)->dims->data[0] = 4;
  context->tensor(2)->dims->data[1] = 2;
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  //   padding dimension 4x1
  context->tensor(2)->dims->size = 2;
  context->tensor(2)->dims->data[0] = 4;
  context->tensor(2)->dims->data[1] = 1;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // Valid with constant input[0]
  context->tensor(2)->dims->data[1] = 2;
  context->SetTensorType(1, kTfLiteFloat32, kTfLiteMmapRo);
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // Valid with FP16 constant input[0] and FP32 output[0] (from DEQUANTIZE
  // remapping).
  const size_t saved_fp32_bytes = context->tensor(1)->bytes;
  context->SetTensorType(1, kTfLiteFloat16, kTfLiteMmapRo);
  context->tensor(1)->bytes = 4 * 2 * sizeof(uint16_t);
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  context->tensor(1)->bytes = saved_fp32_bytes;

  // Mismatched non-FP16 constant input[0] type and FP32 output[0] is rejected.
  context->SetTensorType(1, kTfLiteInt32, kTfLiteMmapRo);
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // Unsupported constant input[0] type is rejected.
  context->SetTensorType(1, kTfLiteInt64, kTfLiteMmapRo);
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // Constant input[0] with non-constant paddings (input[1]) is rejected.
  context->SetTensorType(1, kTfLiteFloat32, kTfLiteMmapRo);
  context->tensor(2)->allocation_type = kTfLiteArenaRw;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  context->tensor(2)->allocation_type = kTfLiteMmapRo;

  // Malformed quantized constant input[0] (missing quantization.params) is
  // rejected.
  context->SetTensorType(1, kTfLiteInt8, kTfLiteMmapRo);
  context->SetTensorType(3, kTfLiteInt8, kTfLiteArenaRw);
  context->tensor(1)->quantization.type = kTfLiteAffineQuantization;
  context->tensor(1)->quantization.params = nullptr;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(PadOperationParserTest, ParseWithConstInput) {
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinPad,
      /*op_version=*/2,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 2, 2, 1}));
  context->SetTensorType(1, kTfLiteFloat32, kTfLiteMmapRo);
  context->ChangeTensorShape(2, {4, 2});
  context->SetTensorType(2, kTfLiteInt32, kTfLiteMmapRo);
  context->ChangeTensorShape(3, {1, 4, 4, 1});

  auto parser = NewOperationParser(context->node(), context->registration());
  ASSERT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  ::ml_drift::GraphFloat32 graph;
  absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value;
  ObjectReader reader(&graph, context.get(), context->node(), &tensor_to_value,
                      /*quant_conversion_map=*/nullptr,
                      /*tensor_to_buffer_id_map=*/nullptr,
                      /*shared_tensor_map=*/nullptr);
  parser->Parse(context->node(), context->registration(), &graph, &reader);

  ASSERT_EQ(graph.nodes().size(), 2);
  EXPECT_EQ(
      ::ml_drift::OperationTypeFromString(graph.nodes()[0]->operation.type),
      ::ml_drift::OperationType::kConstant);
  EXPECT_EQ(
      ::ml_drift::OperationTypeFromString(graph.nodes()[1]->operation.type),
      ::ml_drift::OperationType::kPad);
  EXPECT_EQ(graph.inputs().size(), 0);
  EXPECT_EQ(graph.outputs().size(), 1);
}

TEST(PadOperationParserTest, ParseWithFp16ConstInputAsFloat32) {
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinPad,
      /*op_version=*/2,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 2, 2, 1}));
  context->SetTensorType(1, kTfLiteFloat16, kTfLiteMmapRo);
  context->tensor(1)->bytes = 1 * 2 * 2 * 1 * sizeof(uint16_t);
  context->ChangeTensorShape(2, {4, 2});
  context->SetTensorType(2, kTfLiteInt32, kTfLiteMmapRo);
  context->ChangeTensorShape(3, {1, 4, 4, 1});

  auto parser = NewOperationParser(context->node(), context->registration());
  ASSERT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  ::ml_drift::GraphFloat32 graph;
  absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value;
  ObjectReader reader(&graph, context.get(), context->node(), &tensor_to_value,
                      /*quant_conversion_map=*/nullptr,
                      /*tensor_to_buffer_id_map=*/nullptr,
                      /*shared_tensor_map=*/nullptr);
  parser->Parse(context->node(), context->registration(), &graph, &reader);

  ASSERT_EQ(graph.nodes().size(), 2);
  EXPECT_EQ(
      ::ml_drift::OperationTypeFromString(graph.nodes()[0]->operation.type),
      ::ml_drift::OperationType::kConstant);
  EXPECT_EQ(
      ::ml_drift::OperationTypeFromString(graph.nodes()[1]->operation.type),
      ::ml_drift::OperationType::kPad);
  const auto const_outputs = graph.FindOutputs(graph.nodes()[0]->id);
  ASSERT_EQ(const_outputs.size(), 1);
  EXPECT_EQ(const_outputs[0]->tensor.type, ::ml_drift::DataType::kFloat32);
}

TEST(Padv2OperationParserTest, TestIsSupported) {
  // Valid num_inputs
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinPad,
      /*op_version=*/3,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({4, 2, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinPad,
      /*op_version=*/2,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({4, 2, 1, 1}));
  context->tensor(2)->allocation_type =
      kTfLiteMmapRo;  // Treat padding vals as const

  // Valid padding dimension 4x2
  context->tensor(2)->dims->size = 2;
  context->tensor(2)->dims->data[0] = 4;
  context->tensor(2)->dims->data[1] = 2;
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  context->tensor(3)->allocation_type =
      kTfLiteMmapRo;  // Treat const_value as const

  // Valid const values
  context->tensor(3)->dims->size = 0;
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(MirrorPadOperationParserTest, TestIsSupported) {
  // Invalid mirror pad mode
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinMirrorPad,
      /*op_version=*/3,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  TfLiteMirrorPaddingParams* tf_options =
      static_cast<TfLiteMirrorPaddingParams*>(context->node()->builtin_data);
  tf_options->mode = kTfLiteMirrorPaddingSymmetric;
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid op_version
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinMirrorPad,
      /*op_version=*/3,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  tf_options =
      static_cast<TfLiteMirrorPaddingParams*>(context->node()->builtin_data);
  tf_options->mode = kTfLiteMirrorPaddingReflect;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid num_inputs
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinMirrorPad,
      /*op_version=*/2,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  tf_options =
      static_cast<TfLiteMirrorPaddingParams*>(context->node()->builtin_data);
  tf_options->mode = kTfLiteMirrorPaddingReflect;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinMirrorPad,
      /*op_version=*/2,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  tf_options =
      static_cast<TfLiteMirrorPaddingParams*>(context->node()->builtin_data);
  tf_options->mode = kTfLiteMirrorPaddingReflect;
  context->tensor(2)->allocation_type = kTfLiteMmapRo;  // Treat input2 as const
  // Invalid padding dimension 4d
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid padding dimension 4x2
  context->ChangeTensorShape(2, {4, 2});
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  //   padding dimension 4x1
  context->tensor(2)->dims->data[0] = 4;
  context->tensor(2)->dims->data[1] = 1;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(AveragePooling2DOperationParserTest, TestIsSupported) {
  // Invalid op_version
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinAveragePool2d,
      /*op_version=*/3,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // Valid
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinAveragePool2d,
      /*op_version=*/2,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  TfLitePoolParams* tf_options =
      static_cast<TfLitePoolParams*>(context->node()->builtin_data);

  // Invalid filter and stride
  tf_options->filter_height = 0;
  tf_options->filter_width = 0;
  tf_options->stride_width = 0;
  tf_options->stride_height = 0;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid filter
  tf_options->filter_height = 0;
  tf_options->filter_width = 0;
  tf_options->stride_width = 1;
  tf_options->stride_height = 1;

  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid activation
  tf_options->filter_height = 1;
  tf_options->filter_width = 1;
  tf_options->stride_width = 1;
  tf_options->stride_height = 1;
  tf_options->activation = kTfLiteActSignBit;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid
  tf_options->filter_height = 1;
  tf_options->filter_width = 1;
  tf_options->stride_width = 1;
  tf_options->stride_height = 1;
  tf_options->activation = kTfLiteActTanh;
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(MaxPooling2DOperationParserTest, TestIsSupported) {
  // Invalid op_version
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinMaxPool2d,
      /*op_version=*/3,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // Valid
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinMaxPool2d,
      /*op_version=*/2,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  TfLitePoolParams* tf_options =
      static_cast<TfLitePoolParams*>(context->node()->builtin_data);

  // Invalid filter and stride
  tf_options->filter_height = 0;
  tf_options->filter_width = 0;
  tf_options->stride_width = 0;
  tf_options->stride_height = 0;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid filter
  tf_options->filter_height = 0;
  tf_options->filter_width = 0;
  tf_options->stride_width = 1;
  tf_options->stride_height = 1;

  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid activation
  tf_options->filter_height = 1;
  tf_options->filter_width = 1;
  tf_options->stride_width = 1;
  tf_options->stride_height = 1;
  tf_options->activation = kTfLiteActSignBit;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid
  tf_options->filter_height = 1;
  tf_options->filter_width = 1;
  tf_options->stride_width = 1;
  tf_options->stride_height = 1;
  tf_options->activation = kTfLiteActTanh;
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(CustomMaxPooling2DOperationParserTest, TestIsSupported) {
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinCustom,
      /*op_version=*/2,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  context->registration()->custom_name = "MaxPoolingWithArgmax2D";
  TfLitePoolParams tf_options;
  context->node()->custom_initial_data = &tf_options;
  TfLiteIntArrayFree(context->node()->outputs);
  // To make the op node has two outputs
  context->node()->outputs = TfLiteIntArrayCreate(2);
  context->node()->outputs->data[0] = 2;
  context->node()->outputs->data[1] = 3;
  auto parser = NewOperationParser(context->node(), context->registration());

  // Invalid filter and stride
  tf_options.filter_height = 0;
  tf_options.filter_width = 0;
  tf_options.stride_width = 0;
  tf_options.stride_height = 0;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid filter
  tf_options.filter_height = 0;
  tf_options.filter_width = 0;
  tf_options.stride_width = 1;
  tf_options.stride_height = 1;

  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid activation
  tf_options.filter_height = 1;
  tf_options.filter_width = 1;
  tf_options.stride_width = 1;
  tf_options.stride_height = 1;
  tf_options.activation = kTfLiteActSignBit;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid
  tf_options.filter_height = 1;
  tf_options.filter_width = 1;
  tf_options.stride_width = 1;
  tf_options.stride_height = 1;
  tf_options.activation = kTfLiteActTanh;
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(ReduceMaxOperationParserTest, TestIsSupported) {
  // Non constant axes tensor
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinReduceMax,
      /*op_version=*/1,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // Valid
  context->SetTensorType(2, kTfLiteInt32, kTfLiteMmapRo);
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid axes tensor type
  context->SetTensorType(2, kTfLiteFloat32, kTfLiteMmapRo);
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // Both input and axes constant (e.g. softmax over constant latent buffer).
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinReduceMax,
      /*op_version=*/1,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 4, 1, 32}));
  context->ChangeTensorShape(2, {1});
  context->tensor(2)->data.i32[0] = 2;
  context->SetTensorType(1, kTfLiteFloat32, kTfLiteMmapRo);
  context->SetTensorType(2, kTfLiteInt32, kTfLiteMmapRo);
  static_cast<TfLiteReducerParams*>(context->node()->builtin_data)->keep_dims =
      true;
  ASSERT_OK(parser->IsSupported(context.get(), context->node(),
                                context->registration()));

  ::ml_drift::GraphFloat32 graph;
  absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value;
  ObjectReader reader(&graph, context.get(), context->node(), &tensor_to_value,
                      /*quant_conversion_map=*/nullptr,
                      /*tensor_to_buffer_id_map=*/nullptr,
                      /*shared_tensor_map=*/nullptr);
  parser->Parse(context->node(), context->registration(), &graph, &reader);
  ASSERT_EQ(graph.nodes().size(), 2);
  EXPECT_EQ(graph.nodes()[0]->operation.type,
            ToString(::ml_drift::OperationType::kReduceMaximum));
  EXPECT_EQ(graph.nodes()[1]->operation.type,
            ToString(::ml_drift::OperationType::kConstant));
  const std::vector<::ml_drift::Value*> reduce_inputs =
      graph.FindInputs(graph.nodes()[0]->id);
  ASSERT_EQ(reduce_inputs.size(), 1);
  EXPECT_EQ(reduce_inputs[0]->tensor.shape, ::ml_drift::BHWC(1, 4, 1, 32));
}

std::unique_ptr<StubTfLiteContext> CreateConstReduceContext(
    TfLiteBuiltinOperator op = kTfLiteBuiltinReduceMax, bool keep_dims = true) {
  auto context = std::make_unique<StubTfLiteContext>(
      op,
      /*op_version=*/1,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 4, 1, 32}));
  context->ChangeTensorShape(2, {1});
  context->tensor(2)->data.i32[0] = 2;
  context->SetTensorType(1, kTfLiteFloat32, kTfLiteMmapRo);
  context->SetTensorType(2, kTfLiteInt32, kTfLiteMmapRo);
  static_cast<TfLiteReducerParams*>(context->node()->builtin_data)->keep_dims =
      keep_dims;
  return context;
}

TEST(ReduceMaxOperationParserTest, ConstInputRejectsMismatchedTypes) {
  std::unique_ptr<StubTfLiteContext> context = CreateConstReduceContext();
  std::unique_ptr<TFLiteOperationParser> parser =
      NewOperationParser(context->node(), context->registration());

  // Invalid axes type when both inputs are constant.
  context->SetTensorType(2, kTfLiteFloat32, kTfLiteMmapRo);
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // Mismatched constant input/output types are rejected (except FP16 -> FP32).
  context = CreateConstReduceContext();
  context->SetTensorType(1, kTfLiteInt32, kTfLiteMmapRo);
  context->SetTensorType(3, kTfLiteFloat32, kTfLiteArenaRw);
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(ReduceMaxOperationParserTest, ConstInputQuantizedValidation) {
  // Quantized int8 constant requires per-tensor affine-quantized output and
  // allow_quant_ops = true.
  std::unique_ptr<StubTfLiteContext> context = CreateConstReduceContext();
  context->SetTensorType(1, kTfLiteInt8, kTfLiteMmapRo);
  context->QuantizeTensor(1, kTfLiteInt8);
  context->SetTensorType(3, kTfLiteInt8, kTfLiteArenaRw);
  std::unique_ptr<TFLiteOperationParser> parser =
      NewOperationParser(context->node(), context->registration());
  std::unique_ptr<TFLiteOperationParser> quant_parser =
      NewOperationParser(context->node(), context->registration(),
                         /*allow_quant_ops=*/true);
  EXPECT_FALSE(
      quant_parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  context->QuantizeTensor(3, kTfLiteInt8);
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  EXPECT_OK(quant_parser->IsSupported(context.get(), context->node(),
                                      context->registration()));

  // Empty affine quantization params are rejected.
  auto* in_quant_params = static_cast<TfLiteAffineQuantization*>(
      context->tensor(1)->quantization.params);
  in_quant_params->scale->size = 0;
  EXPECT_FALSE(
      quant_parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // Int4 constants are rejected.
  context = CreateConstReduceContext();
  context->SetTensorType(1, kTfLiteInt4, kTfLiteMmapRo);
  context->QuantizeTensor(1, kTfLiteInt4);
  context->SetTensorType(3, kTfLiteInt4, kTfLiteArenaRw);
  context->QuantizeTensor(3, kTfLiteInt4);
  EXPECT_FALSE(
      quant_parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(ReduceMaxOperationParserTest, ConstInputRejectsMalformedDataAndShape) {
  // Misaligned / truncated constant bytes.
  {
    std::unique_ptr<StubTfLiteContext> context = CreateConstReduceContext();
    std::unique_ptr<TFLiteOperationParser> parser =
        NewOperationParser(context->node(), context->registration());
    context->tensor(1)->bytes -= 1;
    EXPECT_FALSE(parser
                     ->IsSupported(context.get(), context->node(),
                                   context->registration())
                     .ok());
  }
  // Null constant data pointer.
  {
    std::unique_ptr<StubTfLiteContext> context = CreateConstReduceContext();
    std::unique_ptr<TFLiteOperationParser> parser =
        NewOperationParser(context->node(), context->registration());
    float* saved_ptr = context->tensor(1)->data.f;
    context->tensor(1)->data.f = nullptr;
    EXPECT_FALSE(parser
                     ->IsSupported(context.get(), context->node(),
                                   context->registration())
                     .ok());
    context->tensor(1)->data.f = saved_ptr;
  }
  // Zero dimension.
  {
    std::unique_ptr<StubTfLiteContext> context = CreateConstReduceContext();
    std::unique_ptr<TFLiteOperationParser> parser =
        NewOperationParser(context->node(), context->registration());
    context->tensor(1)->dims->data[2] = 0;
    EXPECT_FALSE(parser
                     ->IsSupported(context.get(), context->node(),
                                   context->registration())
                     .ok());
  }
  // Dimensions whose product exceeds INT_MAX (and wraps mod 2^32).
  {
    std::unique_ptr<StubTfLiteContext> context = CreateConstReduceContext();
    std::unique_ptr<TFLiteOperationParser> parser =
        NewOperationParser(context->node(), context->registration());
    context->tensor(1)->dims->data[0] = 65537;
    context->tensor(1)->dims->data[1] = 65536;
    context->tensor(1)->dims->data[3] = 1;
    context->tensor(1)->bytes = 65536 * sizeof(float);
    EXPECT_FALSE(parser
                     ->IsSupported(context.get(), context->node(),
                                   context->registration())
                     .ok());
  }
}

TEST(ReduceMaxOperationParserTest, ConstInputRejectsInvalidAxes) {
  // Null axes data pointer.
  {
    std::unique_ptr<StubTfLiteContext> context = CreateConstReduceContext();
    std::unique_ptr<TFLiteOperationParser> parser =
        NewOperationParser(context->node(), context->registration());
    int32_t* saved_axes_ptr = context->tensor(2)->data.i32;
    context->tensor(2)->data.i32 = nullptr;
    EXPECT_FALSE(parser
                     ->IsSupported(context.get(), context->node(),
                                   context->registration())
                     .ok());
    context->tensor(2)->data.i32 = saved_axes_ptr;
  }
  // Negative axes dimension.
  {
    std::unique_ptr<StubTfLiteContext> context = CreateConstReduceContext();
    std::unique_ptr<TFLiteOperationParser> parser =
        NewOperationParser(context->node(), context->registration());
    context->tensor(2)->dims->data[0] = -1;
    EXPECT_FALSE(parser
                     ->IsSupported(context.get(), context->node(),
                                   context->registration())
                     .ok());
  }
  // Truncated axes bytes.
  {
    std::unique_ptr<StubTfLiteContext> context = CreateConstReduceContext();
    std::unique_ptr<TFLiteOperationParser> parser =
        NewOperationParser(context->node(), context->registration());
    context->tensor(2)->bytes = sizeof(int32_t) - 1;
    EXPECT_FALSE(parser
                     ->IsSupported(context.get(), context->node(),
                                   context->registration())
                     .ok());
  }
}

TEST(ReduceMaxOperationParserTest, ConstFp16InputValidationAndFp32Promotion) {
  // FP16 constant with FP16 output requires exact FP16 byte size.
  {
    std::unique_ptr<StubTfLiteContext> context = CreateConstReduceContext();
    std::unique_ptr<TFLiteOperationParser> parser =
        NewOperationParser(context->node(), context->registration());
    context->SetTensorType(1, kTfLiteFloat16, kTfLiteMmapRo);
    context->SetTensorType(3, kTfLiteFloat16, kTfLiteArenaRw);
    EXPECT_FALSE(parser
                     ->IsSupported(context.get(), context->node(),
                                   context->registration())
                     .ok());
    context->tensor(1)->bytes = 1 * 4 * 1 * 32 * sizeof(uint16_t);
    EXPECT_OK(parser->IsSupported(context.get(), context->node(),
                                  context->registration()));
  }
  // FP16 constant feeding FP32 output under FP32 precision emits kFloat32
  // constant and intermediate reshape tensor when keep_dims is false.
  {
    std::unique_ptr<StubTfLiteContext> context =
        CreateConstReduceContext(kTfLiteBuiltinReduceMax, /*keep_dims=*/false);
    context->SetTensorType(1, kTfLiteFloat16, kTfLiteMmapRo);
    context->tensor(1)->bytes = 1 * 4 * 1 * 32 * sizeof(uint16_t);
    context->SetTensorType(3, kTfLiteFloat32, kTfLiteArenaRw);
    context->ChangeTensorShape(3, {1, 4, 32});
    std::unique_ptr<TFLiteOperationParser> fp32_parser =
        NewOperationParser(context->node(), context->registration());
    ASSERT_OK(fp32_parser->IsSupported(context.get(), context->node(),
                                       context->registration()));
    ::ml_drift::GraphFloat32 fp32_graph;
    absl::flat_hash_map<int, ::ml_drift::Value*> fp32_tensor_to_value;
    ObjectReader fp32_reader(&fp32_graph, context.get(), context->node(),
                             &fp32_tensor_to_value,
                             /*quant_conversion_map=*/nullptr,
                             /*tensor_to_buffer_id_map=*/nullptr,
                             /*shared_tensor_map=*/nullptr);
    fp32_parser->Parse(context->node(), context->registration(), &fp32_graph,
                       &fp32_reader);
    ASSERT_EQ(fp32_graph.nodes().size(), 3);
    const std::vector<::ml_drift::Value*> fp32_reduce_inputs =
        fp32_graph.FindInputs(fp32_graph.nodes()[0]->id);
    ASSERT_EQ(fp32_reduce_inputs.size(), 1);
    EXPECT_EQ(fp32_reduce_inputs[0]->tensor.type,
              ::ml_drift::DataType::kFloat32);
    const std::vector<::ml_drift::Value*> fp32_reduce_outputs =
        fp32_graph.FindOutputs(fp32_graph.nodes()[0]->id);
    ASSERT_EQ(fp32_reduce_outputs.size(), 1);
    EXPECT_EQ(fp32_reduce_outputs[0]->tensor.type,
              ::ml_drift::DataType::kFloat32);
  }
}

TEST(MeanOperationParserTest, RejectsInt32ConstInput) {
  std::unique_ptr<StubTfLiteContext> mean_context =
      CreateConstReduceContext(kTfLiteBuiltinMean, /*keep_dims=*/true);
  mean_context->SetTensorType(1, kTfLiteInt32, kTfLiteMmapRo);
  mean_context->SetTensorType(3, kTfLiteInt32, kTfLiteArenaRw);
  std::unique_ptr<TFLiteOperationParser> mean_parser =
      NewOperationParser(mean_context->node(), mean_context->registration());
  EXPECT_FALSE(mean_parser
                   ->IsSupported(mean_context.get(), mean_context->node(),
                                 mean_context->registration())
                   .ok());
}

TEST(ReduceMinOperationParserTest, TestIsSupported) {
  // Non constant axes tensor
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinReduceMin,
      /*op_version=*/1,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // Valid
  context->SetTensorType(2, kTfLiteInt32, kTfLiteMmapRo);
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid axes tensor type
  context->SetTensorType(2, kTfLiteFloat32, kTfLiteMmapRo);
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(ReduceProductOperationParserTest, TestIsSupported) {
  // Non constant axes tensor
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinReduceProd,
      /*op_version=*/1,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // Valid
  context->SetTensorType(2, kTfLiteInt32, kTfLiteMmapRo);
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid axes tensor type
  context->SetTensorType(2, kTfLiteFloat32, kTfLiteMmapRo);
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(QuantizeOperationParserTest, TestIsSupported) {
  // Invalid op_version
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinQuantize,
      /*op_version=*/5,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration(),
                                   /*allow_quant_ops=*/true);
  context->QuantizeTensor(2, kTfLiteInt8);
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid num_inputs
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinQuantize,
      /*op_version=*/2,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  context->QuantizeTensor(2, kTfLiteInt8);
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinQuantize,
      /*op_version=*/2,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  context->QuantizeTensor(2, kTfLiteInt8);
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(ReLUOperationParserTest, TestIsSupported) {
  // Invalid op_version
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinRelu,
      /*op_version=*/3,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinRelu,
      /*op_version=*/2,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(ReLU6OperationParserTest, TestIsSupported) {
  // Invalid op_version
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinRelu6,
      /*op_version=*/3,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinRelu6,
      /*op_version=*/2,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(LeakyReLUOperationParserTest, TestIsSupported) {
  // Invalid op_version
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinLeakyRelu,
      /*op_version=*/3,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinLeakyRelu,
      /*op_version=*/2,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(RemainderOperationParserTest, TestIsSupported) {
  // Invalid num_inputs
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinStablehloRemainder,
      /*op_version=*/1,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinStablehloRemainder,
      /*op_version=*/1,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(ResamplerOperationParserTest, TestIsSupported) {
  // Invalid num_inputs
  std::vector<::ml_drift::BHWC> input_shapes = {::ml_drift::BHWC(1, 1, 1, 1)};
  auto context =
      std::make_unique<StubTfLiteContext>(kTfLiteBuiltinCustom,
                                          /*op_version=*/1,
                                          /*num_inputs=*/1, input_shapes);
  context->registration()->custom_name = "Resampler";
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid
  input_shapes.push_back(::ml_drift::BHWC(1, 1, 1, 2));
  context = std::make_unique<StubTfLiteContext>(kTfLiteBuiltinCustom,
                                                /*op_version=*/1,
                                                /*num_inputs=*/2, input_shapes);
  context->registration()->custom_name = "Resampler";
  const int warp_shape_id = context->node()->inputs->data[1];
  context->tensors[warp_shape_id].dims->data[3] = 2;
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(ReshapeOperationParserTest, TestIsSupported) {
  // Invalid op_version
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinReshape,
      /*op_version=*/2,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid num_inputs
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinReshape,
      /*op_version=*/1,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinReshape,
      /*op_version=*/1,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(Resize2DBilinearOperationParserTest, TestIsSupported) {
  // Invalid op_version
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinResizeBilinear,
      /*op_version=*/4,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid num_inputs
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinResizeBilinear,
      /*op_version=*/3,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // Invalid: if half_pixel_centers is True, align_corners must be False
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinResizeBilinear,
      /*op_version=*/3,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  TfLiteResizeBilinearParams* tf_options =
      static_cast<TfLiteResizeBilinearParams*>(context->node()->builtin_data);
  tf_options->half_pixel_centers = true;
  tf_options->align_corners = true;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid
  tf_options->half_pixel_centers = true;
  tf_options->align_corners = false;
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid
  tf_options->half_pixel_centers = false;
  tf_options->align_corners = true;
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid
  tf_options->half_pixel_centers = false;
  tf_options->align_corners = false;
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(Resize2DNearestNeighborOperationParserTest, TestIsSupported) {
  // Invalid op_version
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinResizeNearestNeighbor,
      /*op_version=*/4,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid num_inputs
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinResizeNearestNeighbor,
      /*op_version=*/3,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // Valid
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinResizeNearestNeighbor,
      /*op_version=*/3,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  TfLiteResizeNearestNeighborParams* tf_options =
      static_cast<TfLiteResizeNearestNeighborParams*>(
          context->node()->builtin_data);
  tf_options->half_pixel_centers = true;
  tf_options->align_corners = true;
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid
  tf_options->half_pixel_centers = true;
  tf_options->align_corners = false;
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid
  tf_options->half_pixel_centers = false;
  tf_options->align_corners = true;
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid
  tf_options->half_pixel_centers = false;
  tf_options->align_corners = false;
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(ReverseOperationParserTest, TestIsSupported) {
  // Invalid num_inputs
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinReverseV2,
      /*op_version=*/1,
      /*num_inputs=*/3,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid axis tensor
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinReverseV2,
      /*op_version=*/1,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  context->tensor(2)->allocation_type = kTfLiteArenaRw;
  context->tensor(2)->type = kTfLiteInt32;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // Invalid axis tensor type
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinReverseV2,
      /*op_version=*/1,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  context->tensor(2)->allocation_type = kTfLiteMmapRo;  // Treat axis as const
  context->tensor(2)->type = kTfLiteFloat32;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinReverseV2,
      /*op_version=*/1,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  context->tensor(2)->allocation_type = kTfLiteMmapRo;  // Treat axis as const
  context->tensor(2)->type = kTfLiteInt32;
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(PositionalEmbeddingParserTest, TestIsSupported) {
  // Invalid num inputs
  std::vector<::ml_drift::BHWC> input_shapes = {::ml_drift::BHWC(1, 1, 8, 256)};
  auto context =
      std::make_unique<StubTfLiteContext>(kTfLiteBuiltinCustom,
                                          /*op_version=*/1,
                                          /*num_inputs=*/1, input_shapes);
  context->registration()->custom_name =
      "custom_call.absolute_positional_embedding";

  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid num inputs, need w dim to match
  input_shapes.push_back(::ml_drift::BHWC(1, 1, 1, 256));
  context = std::make_unique<StubTfLiteContext>(kTfLiteBuiltinCustom,
                                                /*op_version=*/1,
                                                /*num_inputs=*/2, input_shapes);
  context->registration()->custom_name =
      "custom_call.absolute_positional_embedding";

  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid
  input_shapes[1].w = 8;
  context = std::make_unique<StubTfLiteContext>(kTfLiteBuiltinCustom,
                                                /*op_version=*/1,
                                                /*num_inputs=*/2, input_shapes);
  context->registration()->custom_name =
      "custom_call.absolute_positional_embedding";
  parser = NewOperationParser(context->node(), context->registration());
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(RoPEParserTest, TestIsSupported) {
  // Invalid num inputs
  std::vector<::ml_drift::BHWC> input_shapes = {::ml_drift::BHWC(1, 1, 8, 256)};
  auto context =
      std::make_unique<StubTfLiteContext>(kTfLiteBuiltinCustom,
                                          /*op_version=*/1,
                                          /*num_inputs=*/1, input_shapes);
  context->registration()->custom_name =
      "custom_call.rotary_positional_embedding";

  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid num inputs, need w dim to match
  input_shapes.push_back(::ml_drift::BHWC(1, 1, 1, 256));
  context = std::make_unique<StubTfLiteContext>(kTfLiteBuiltinCustom,
                                                /*op_version=*/1,
                                                /*num_inputs=*/2, input_shapes);
  context->registration()->custom_name =
      "custom_call.rotary_positional_embedding";

  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid (2D pos [B, T] -> BHWC(B, 1, 1, T))
  context->ChangeTensorShape(2, {1, 8});
  parser = NewOperationParser(context->node(), context->registration());
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid: 1D pos [T] -> BHWC(T, 1, 1, 1) has mismatched batch
  context->ChangeTensorShape(2, {8});
  parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid (4D pos has seq_len in w)
  input_shapes[1] = ::ml_drift::BHWC(1, 1, 8, 256);
  context = std::make_unique<StubTfLiteContext>(kTfLiteBuiltinCustom,
                                                /*op_version=*/1,
                                                /*num_inputs=*/2, input_shapes);
  context->registration()->custom_name =
      "custom_call.rotary_positional_embedding";
  parser = NewOperationParser(context->node(), context->registration());
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid (pos batch=1 broadcasts across src batch > 1, e.g. SAM2 mask decoder)
  input_shapes[0] = ::ml_drift::BHWC(2, 16, 16, 256);
  input_shapes[1] = ::ml_drift::BHWC(1, 1, 16, 1);
  context = std::make_unique<StubTfLiteContext>(kTfLiteBuiltinCustom,
                                                /*op_version=*/1,
                                                /*num_inputs=*/2, input_shapes);
  context->registration()->custom_name =
      "custom_call.rotary_positional_embedding";
  parser = NewOperationParser(context->node(), context->registration());
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid (mismatched batch when pos batch != 1)
  input_shapes[1] = ::ml_drift::BHWC(3, 1, 16, 1);
  context = std::make_unique<StubTfLiteContext>(kTfLiteBuiltinCustom,
                                                /*op_version=*/1,
                                                /*num_inputs=*/2, input_shapes);
  context->registration()->custom_name =
      "custom_call.rotary_positional_embedding";
  parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Restore input_shapes for 3-input tests
  input_shapes[0] = ::ml_drift::BHWC(1, 1, 8, 256);
  input_shapes[1] = ::ml_drift::BHWC(1, 1, 8, 256);
  // If 3 inputs, then pos tensor is index 2. Also require 2 outputs
  input_shapes.push_back(::ml_drift::BHWC(1, 1, 8, 256));
  context = std::make_unique<StubTfLiteContext>(kTfLiteBuiltinCustom,
                                                /*op_version=*/1,
                                                /*num_inputs=*/3, input_shapes);
  context->registration()->custom_name =
      "custom_call.rotary_positional_embedding";
  parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid (3 inputs, 2 outputs)
  context = std::make_unique<StubTfLiteContext>(kTfLiteBuiltinCustom,
                                                /*op_version=*/1,
                                                /*num_inputs=*/3, input_shapes);
  TfLiteIntArrayFree(context->node()->outputs);
  context->node()->outputs = TfLiteIntArrayCreate(2);
  context->node()->outputs->data[0] = 0;  // dummy data
  context->node()->outputs->data[1] = 0;  // dummy data
  context->registration()->custom_name =
      "custom_call.rotary_positional_embedding";
  parser = NewOperationParser(context->node(), context->registration());
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(RoPEParserTest, TestIsSupportedComposite) {
  std::vector<::ml_drift::BHWC> input_shapes = {::ml_drift::BHWC(1, 1, 8, 256),
                                                ::ml_drift::BHWC(1, 1, 8, 1)};
  auto context =
      std::make_unique<StubTfLiteContext>(kTfLiteBuiltinStablehloComposite,
                                          /*op_version=*/1,
                                          /*num_inputs=*/2, input_shapes);
  TfLiteStablehloCompositeParams* composite_params =
      static_cast<TfLiteStablehloCompositeParams*>(
          context->node()->builtin_data);
  composite_params->name = "custom_call.rotary_positional_embedding";

  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_OK(parser->IsSupported(context.get(), context->node(),
                                context->registration()));
}

TEST(RoPEParserTest, TestParseAttributesCustom) {
  std::vector<::ml_drift::BHWC> input_shapes = {::ml_drift::BHWC(1, 1, 8, 256),
                                                ::ml_drift::BHWC(1, 1, 8, 1)};
  auto context =
      std::make_unique<StubTfLiteContext>(kTfLiteBuiltinCustom,
                                          /*op_version=*/1,
                                          /*num_inputs=*/2, input_shapes);
  context->registration()->custom_name =
      "custom_call.rotary_positional_embedding";

  flexbuffers::Builder fbb;
  fbb.Map([&]() {
    fbb.Float("min_timescale", 2.0f);
    fbb.Float("max_timescale", 50000.0f);
    fbb.Float("proportion", 0.5f);
    fbb.Int("kernel_type",
            static_cast<int>(::ml_drift::RoPEKernelType::kInterleaved2D));
  });
  fbb.Finish();
  context->node()->custom_initial_data = fbb.GetBuffer().data();
  context->node()->custom_initial_data_size = fbb.GetSize();

  auto parser = NewOperationParser(context->node(), context->registration());
  ASSERT_OK(parser->IsSupported(context.get(), context->node(),
                                context->registration()));

  ::ml_drift::GraphFloat32 graph;
  absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value;
  ObjectReader reader(&graph, context.get(), context->node(), &tensor_to_value,
                      /*quant_conversion_map=*/nullptr,
                      /*tensor_to_buffer_id_map=*/nullptr,
                      /*shared_tensor_map=*/nullptr);
  parser->Parse(context->node(), context->registration(), &graph, &reader);

  auto rope_node = graph.nodes()[0];
  EXPECT_EQ(rope_node->operation.type, "rope");
  const auto& attr = std::any_cast<::ml_drift::RoPEAttributes>(
      rope_node->operation.attributes);
  EXPECT_NEAR(attr.min_timescale, 2.0f, 1e-6f);
  EXPECT_NEAR(attr.max_timescale, 50000.0f, 1e-6f);
  EXPECT_NEAR(attr.proportion, 0.5f, 1e-6f);
  EXPECT_EQ(attr.kernel_type, ::ml_drift::RoPEKernelType::kInterleaved2D);
}

TEST(RoPEParserTest, TestParseAttributesComposite) {
  std::vector<::ml_drift::BHWC> input_shapes = {::ml_drift::BHWC(1, 1, 8, 256),
                                                ::ml_drift::BHWC(1, 1, 8, 1)};
  auto context =
      std::make_unique<StubTfLiteContext>(kTfLiteBuiltinStablehloComposite,
                                          /*op_version=*/1,
                                          /*num_inputs=*/2, input_shapes);
  TfLiteStablehloCompositeParams* composite_params =
      static_cast<TfLiteStablehloCompositeParams*>(
          context->node()->builtin_data);
  composite_params->name = "custom_call.rotary_positional_embedding";

  flexbuffers::Builder fbb;
  fbb.Map([&]() {
    fbb.Float("min_timescale", 2.0f);
    fbb.Float("max_timescale", 50000.0f);
    fbb.Float("proportion", 0.5f);
    fbb.Int("kernel_type",
            static_cast<int>(::ml_drift::RoPEKernelType::kInterleaved2D));
  });
  fbb.Finish();
  composite_params->attributes = fbb.GetBuffer().data();
  composite_params->attributes_size = fbb.GetSize();

  auto parser = NewOperationParser(context->node(), context->registration());
  ASSERT_OK(parser->IsSupported(context.get(), context->node(),
                                context->registration()));

  ::ml_drift::GraphFloat32 graph;
  absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value;
  ObjectReader reader(&graph, context.get(), context->node(), &tensor_to_value,
                      /*quant_conversion_map=*/nullptr,
                      /*tensor_to_buffer_id_map=*/nullptr,
                      /*shared_tensor_map=*/nullptr);
  parser->Parse(context->node(), context->registration(), &graph, &reader);

  auto rope_node = graph.nodes()[0];
  EXPECT_EQ(rope_node->operation.type, "rope");
  const auto& attr = std::any_cast<::ml_drift::RoPEAttributes>(
      rope_node->operation.attributes);
  EXPECT_NEAR(attr.min_timescale, 2.0f, 1e-6f);
  EXPECT_NEAR(attr.max_timescale, 50000.0f, 1e-6f);
  EXPECT_NEAR(attr.proportion, 0.5f, 1e-6f);
  EXPECT_EQ(attr.kernel_type, ::ml_drift::RoPEKernelType::kInterleaved2D);
}

TEST(ScaledDotProductAttentionParserTest, TestIsSupportedNoMask) {
  std::vector<::ml_drift::BHWC> input_shapes = {
      ::ml_drift::BHWC(1, 1, 8, 256), ::ml_drift::BHWC(1, 1024, 1, 256),
      ::ml_drift::BHWC(1, 1024, 1, 256)};
  auto context =
      std::make_unique<StubTfLiteContext>(kTfLiteBuiltinStablehloComposite,
                                          /*op_version=*/1,
                                          /*num_inputs=*/3, input_shapes);
  TfLiteStablehloCompositeParams* composite_params =
      static_cast<TfLiteStablehloCompositeParams*>(
          context->node()->builtin_data);
  composite_params->name = "odml.scaled_dot_product_attention";

  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(ScaledDotProductAttentionParserTest, TestIsSupportedWithMask) {
  std::vector<::ml_drift::BHWC> input_shapes = {
      ::ml_drift::BHWC(1, 1, 8, 256), ::ml_drift::BHWC(1, 1024, 1, 256),
      ::ml_drift::BHWC(1, 1024, 1, 256), ::ml_drift::BHWC(1, 1, 1, 1024)};
  auto context =
      std::make_unique<StubTfLiteContext>(kTfLiteBuiltinStablehloComposite,
                                          /*op_version=*/1,
                                          /*num_inputs=*/4, input_shapes);
  TfLiteStablehloCompositeParams* composite_params =
      static_cast<TfLiteStablehloCompositeParams*>(
          context->node()->builtin_data);
  composite_params->name = "odml.scaled_dot_product_attention";
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(ScaledDotProductAttentionParserTest, TestIsSupportedWithConstantMask) {
  std::vector<::ml_drift::BHWC> input_shapes = {
      ::ml_drift::BHWC(1, 1, 8, 256), ::ml_drift::BHWC(1, 1024, 1, 256),
      ::ml_drift::BHWC(1, 1024, 1, 256), ::ml_drift::BHWC(1, 1, 1, 1024)};
  auto context =
      std::make_unique<StubTfLiteContext>(kTfLiteBuiltinStablehloComposite,
                                          /*op_version=*/1,
                                          /*num_inputs=*/4, input_shapes);
  TfLiteStablehloCompositeParams* composite_params =
      static_cast<TfLiteStablehloCompositeParams*>(
          context->node()->builtin_data);
  composite_params->name = "odml.scaled_dot_product_attention";
  context->tensor(4)->allocation_type =
      kTfLiteMmapRo;  // Treat Mask vals as const
  auto parser = NewOperationParser(context->node(), context->registration());
  ASSERT_OK(parser->IsSupported(context.get(), context->node(),
                                context->registration()));

  ::ml_drift::GraphFloat32 graph;
  absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value;
  ObjectReader reader(&graph, context.get(), context->node(), &tensor_to_value,
                      /*quant_conversion_map=*/nullptr,
                      /*tensor_to_buffer_id_map=*/nullptr,
                      /*shared_tensor_map=*/nullptr);
  parser->Parse(context->node(), context->registration(), &graph, &reader);

  auto sdpa_node = graph.nodes()[0];
  EXPECT_EQ(sdpa_node->operation.type, "scaled_dot_product_attention");
  EXPECT_EQ(graph.FindInputs(sdpa_node->id).size(), 4);
}

TEST(ScaledDotProductAttentionParserTest, TestIsSupportedIncorrectMask) {
  std::vector<::ml_drift::BHWC> input_shapes = {
      ::ml_drift::BHWC(1, 1, 8, 256), ::ml_drift::BHWC(1, 1024, 1, 256),
      ::ml_drift::BHWC(1, 1024, 1, 256), ::ml_drift::BHWC(1, 1, 1, 1023)};
  auto context =
      std::make_unique<StubTfLiteContext>(kTfLiteBuiltinStablehloComposite,
                                          /*op_version=*/1,
                                          /*num_inputs=*/4, input_shapes);
  TfLiteStablehloCompositeParams* composite_params =
      static_cast<TfLiteStablehloCompositeParams*>(
          context->node()->builtin_data);
  composite_params->name = "odml.scaled_dot_product_attention";
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(SoftmaxOperationParserTest, TestIsSupported) {
  // Invalid op_version
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinSoftmax,
      /*op_version=*/5,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid num_inputs
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinSoftmax,
      /*op_version=*/2,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid beta
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinSoftmax,
      /*op_version=*/4,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  TfLiteSoftmaxParams* tf_options =
      static_cast<TfLiteSoftmaxParams*>(context->node()->builtin_data);
  tf_options->beta = 2;
  // Valid
  tf_options->beta = 1;
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(SplitOperationParserTest, TestIsSupported) {
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinSplit,
      /*op_version=*/1,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  context->SetTensorType(1, kTfLiteInt32, kTfLiteMmapRo);
  auto parser = NewOperationParser(context->node(), context->registration());
  TfLiteSplitParams* tf_options =
      static_cast<TfLiteSplitParams*>(context->node()->builtin_data);
  tf_options->num_splits = 1;
  ASSERT_OK(parser->IsSupported(context.get(), context->node(),
                                context->registration()));

  ::ml_drift::GraphFloat32 graph;
  absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value;
  ObjectReader reader(&graph, context.get(), context->node(), &tensor_to_value,
                      /*quant_conversion_map=*/nullptr,
                      /*tensor_to_buffer_id_map=*/nullptr,
                      /*shared_tensor_map=*/nullptr);
  parser->Parse(context->node(), context->registration(), &graph, &reader);
  ASSERT_EQ(graph.nodes().size(), 1);
  EXPECT_EQ(graph.nodes()[0]->operation.type,
            ToString(::ml_drift::OperationType::kReshape));
  ASSERT_EQ(graph.FindInputs(graph.nodes()[0]->id).size(), 1);
  EXPECT_EQ(graph.FindInputs(graph.nodes()[0]->id)[0]->tensor.ref,
            context->node()->inputs->data[1]);

  // Reject when the value tensor (input 1) is constant instead of axis
  // (input 0).
  context->SetTensorType(1, kTfLiteFloat32, kTfLiteArenaRw);
  context->SetTensorType(2, kTfLiteFloat32, kTfLiteMmapRo);
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(SplitVOperationParserTest, TestIsSupported) {
  // Always valid
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinSplitV,
      /*op_version=*/1,
      /*num_inputs=*/3,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  context->SetTensorType(1, kTfLiteInt32, kTfLiteMmapRo);
  context->SetTensorType(2, kTfLiteInt32, kTfLiteMmapRo);
  auto parser = NewOperationParser(context->node(), context->registration());
  TfLiteSplitVParams* tf_options =
      static_cast<TfLiteSplitVParams*>(context->node()->builtin_data);
  tf_options->num_splits = 1;
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(TileOperationParserTest, TestIsSupported) {
  // Invalid num_inputs
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinTile,
      /*op_version=*/1,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinTile,
      /*op_version=*/1,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(TransposeConvBuiltinOperationParserTest, TestIsSupported) {
  // Invalid op_version
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinTransposeConv,
      /*op_version=*/4,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid num_inputs
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinTransposeConv,
      /*op_version=*/3,
      /*input_offset=*/1,
      /*num_inputs=*/3,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // Invalid stride
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinTransposeConv,
      /*op_version=*/3,
      /*input_offset=*/1,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  TfLiteTransposeConvParams* tf_options =
      static_cast<TfLiteTransposeConvParams*>(context->node()->builtin_data);
  tf_options->stride_width = 0;
  tf_options->stride_height = 1;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid
  tf_options->stride_width = 1;
  tf_options->stride_height = 1;
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(TransposeConvBuiltinOperationParserTest,
     RejectsConstantInputWithRuntimeBias) {
  // Constant output_shape, constant weights, constant input, and runtime bias
  // (with unallocated data.f == nullptr).
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinTransposeConv,
      /*op_version=*/3,
      /*num_inputs=*/4,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  TfLiteTransposeConvParams* tf_options =
      static_cast<TfLiteTransposeConvParams*>(context->node()->builtin_data);
  tf_options->stride_width = 1;
  tf_options->stride_height = 1;
  // input[0] = output_shape (const int32), input[1] = weights (const),
  // input[2] = input (const), input[3] = bias (runtime, unallocated).
  context->ChangeTensorShape(1, {4});
  context->SetTensorType(1, kTfLiteInt32, kTfLiteMmapRo);
  context->SetTensorType(2, kTfLiteFloat32, kTfLiteMmapRo);
  context->SetTensorType(3, kTfLiteFloat32, kTfLiteMmapRo);
  context->ChangeTensorShape(4, {1});
  delete[] context->tensor(4)->data.f;
  context->tensor(4)->data.f = nullptr;

  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_THAT(parser->IsSupported(context.get(), context->node(),
                                  context->registration()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("input must be a runtime tensor")));
}

TEST(TransposeConvBuiltinOperationParserTest, RejectsRuntimeBias) {
  // Runtime input + constant weights + runtime bias has 2 runtime inputs total,
  // which previously bypassed checks and crashed in Parse().
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinTransposeConv,
      /*op_version=*/3,
      /*num_inputs=*/4,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  TfLiteTransposeConvParams* tf_options =
      static_cast<TfLiteTransposeConvParams*>(context->node()->builtin_data);
  tf_options->stride_width = 1;
  tf_options->stride_height = 1;
  context->ChangeTensorShape(1, {4});
  context->SetTensorType(1, kTfLiteInt32, kTfLiteMmapRo);
  context->SetTensorType(2, kTfLiteFloat32, kTfLiteMmapRo);
  context->ChangeTensorShape(4, {1});
  delete[] context->tensor(4)->data.f;
  context->tensor(4)->data.f = nullptr;

  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_THAT(parser->IsSupported(context.get(), context->node(),
                                  context->registration()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("bias must be a constant tensor")));
}

TEST(TransposeConvBuiltinOperationParserTest, RejectsInvalidConstantBias) {
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinTransposeConv,
      /*op_version=*/3,
      /*num_inputs=*/4,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  TfLiteTransposeConvParams* tf_options =
      static_cast<TfLiteTransposeConvParams*>(context->node()->builtin_data);
  tf_options->stride_width = 1;
  tf_options->stride_height = 1;
  context->ChangeTensorShape(1, {4});
  context->SetTensorType(1, kTfLiteInt32, kTfLiteMmapRo);
  context->SetTensorType(2, kTfLiteFloat32, kTfLiteMmapRo);
  // Non-linear 2D shape for constant bias.
  context->ChangeTensorShape(4, {2, 2});
  context->SetTensorType(4, kTfLiteFloat32, kTfLiteMmapRo);

  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(TransposeConvBuiltinOperationParserTest,
     SupportsAndParsesWithConstantBias) {
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinTransposeConv,
      /*op_version=*/3,
      /*num_inputs=*/4,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  TfLiteTransposeConvParams* tf_options =
      static_cast<TfLiteTransposeConvParams*>(context->node()->builtin_data);
  tf_options->stride_width = 1;
  tf_options->stride_height = 1;
  tf_options->padding = kTfLitePaddingSame;
  context->ChangeTensorShape(1, {4});
  context->SetTensorType(1, kTfLiteInt32, kTfLiteMmapRo);
  context->SetTensorType(2, kTfLiteFloat32, kTfLiteMmapRo);
  context->ChangeTensorShape(4, {1});
  context->SetTensorType(4, kTfLiteFloat32, kTfLiteMmapRo);
  context->tensor(4)->data.f[0] = 2.5f;

  auto parser = NewOperationParser(context->node(), context->registration());
  ASSERT_OK(parser->IsSupported(context.get(), context->node(),
                                context->registration()));

  ::ml_drift::GraphFloat32 graph;
  absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value;
  ObjectReader reader(&graph, context.get(), context->node(), &tensor_to_value);
  parser->Parse(context->node(), context->registration(), &graph, &reader);
  ASSERT_EQ(graph.nodes().size(), 1);
  const auto& attr = std::any_cast<::ml_drift::ConvolutionTransposedAttributes>(
      graph.nodes()[0]->operation.attributes);
  EXPECT_EQ(attr.bias.shape, ::ml_drift::Linear(1));
  ASSERT_EQ(attr.bias.data.size(), 1);
  EXPECT_FLOAT_EQ(attr.bias.data[0], 2.5f);
}

TEST(TransposeConvBuiltinOperationParserTest,
     SupportsAndParsesRuntimeWeightsWithConstantBias) {
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinTransposeConv,
      /*op_version=*/3,
      /*num_inputs=*/4,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  TfLiteTransposeConvParams* tf_options =
      static_cast<TfLiteTransposeConvParams*>(context->node()->builtin_data);
  tf_options->stride_width = 1;
  tf_options->stride_height = 1;
  tf_options->padding = kTfLitePaddingSame;
  context->ChangeTensorShape(1, {4});
  context->SetTensorType(1, kTfLiteInt32, kTfLiteMmapRo);
  // weights (tensor 2) and input (tensor 3) remain kTfLiteArenaRw.
  context->ChangeTensorShape(4, {1});
  context->SetTensorType(4, kTfLiteFloat32, kTfLiteMmapRo);
  context->tensor(4)->data.f[0] = 3.0f;

  auto parser = NewOperationParser(context->node(), context->registration());
  ASSERT_OK(parser->IsSupported(context.get(), context->node(),
                                context->registration()));

  ::ml_drift::GraphFloat32 graph;
  absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value;
  ObjectReader reader(&graph, context.get(), context->node(), &tensor_to_value);
  parser->Parse(context->node(), context->registration(), &graph, &reader);
  ASSERT_EQ(graph.nodes().size(), 1);
  EXPECT_EQ(graph.FindInputs(graph.nodes()[0]->id).size(), 2);
  const auto& attr = std::any_cast<::ml_drift::ConvolutionTransposedAttributes>(
      graph.nodes()[0]->operation.attributes);
  EXPECT_EQ(attr.bias.shape, ::ml_drift::Linear(1));
  ASSERT_EQ(attr.bias.data.size(), 1);
  EXPECT_FLOAT_EQ(attr.bias.data[0], 3.0f);
}

TEST(TransposeConvCustomOperationParserTest, TestIsSupported) {
  // Invalid num_inputs
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinCustom,
      /*op_version=*/1,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  context->registration()->custom_name = "Convolution2DTransposeBias";
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // No custom_initial_data
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinCustom,
      /*op_version=*/1,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  context->registration()->custom_name = "Convolution2DTransposeBias";
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // Invalid stride
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinCustom,
      /*op_version=*/1,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  context->registration()->custom_name = "Convolution2DTransposeBias";
  context->SetTensorType(2, kTfLiteFloat32, kTfLiteMmapRo);
  TfLiteTransposeConvParams tf_options;
  context->node()->custom_initial_data = &tf_options;
  tf_options.stride_width = 0;
  tf_options.stride_height = 1;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid
  tf_options.stride_width = 1;
  tf_options.stride_height = 1;
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(TransposeConvCustomOperationParserTest,
     RejectsConstantInputRuntimeWeightsAndRuntimeBias) {
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinCustom,
      /*op_version=*/1,
      /*num_inputs=*/3,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  context->registration()->custom_name = "Convolution2DTransposeBias";
  TfLiteTransposeConvParams tf_options;
  tf_options.stride_width = 1;
  tf_options.stride_height = 1;
  tf_options.padding = kTfLitePaddingSame;
  context->node()->custom_initial_data = &tf_options;
  context->ChangeTensorShape(3, {1});

  auto parser = NewOperationParser(context->node(), context->registration());

  // Runtime weights rejected.
  EXPECT_THAT(parser->IsSupported(context.get(), context->node(),
                                  context->registration()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("weights must be a constant tensor")));

  // Constant weights + runtime bias rejected.
  context->SetTensorType(2, kTfLiteFloat32, kTfLiteMmapRo);
  delete[] context->tensor(3)->data.f;
  context->tensor(3)->data.f = nullptr;
  EXPECT_THAT(parser->IsSupported(context.get(), context->node(),
                                  context->registration()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("bias must be a constant tensor")));

  // Constant input rejected even when weights and bias are constant.
  context->ChangeTensorShape(3, {1});
  context->SetTensorType(3, kTfLiteFloat32, kTfLiteMmapRo);
  context->SetTensorType(1, kTfLiteFloat32, kTfLiteMmapRo);
  EXPECT_THAT(parser->IsSupported(context.get(), context->node(),
                                  context->registration()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("input must be a runtime tensor")));

  // Runtime input + constant weights + constant bias succeeds.
  context->SetTensorType(1, kTfLiteFloat32, kTfLiteArenaRw);
  EXPECT_OK(parser->IsSupported(context.get(), context->node(),
                                context->registration()));
}

TEST(SpaceToDepthOperationParserTest, TestIsSupported) {
  // Invalid num_inputs
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinSpaceToDepth,
      /*op_version=*/2,
      /*num_inputs=*/0,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  TfLiteSpaceToDepthParams* params =
      static_cast<TfLiteSpaceToDepthParams*>(context->node()->builtin_data);
  params->block_size = 2;
  context->node(1)->builtin_data = params;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinSpaceToDepth,
      /*op_version=*/2,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  params =
      static_cast<TfLiteSpaceToDepthParams*>(context->node()->builtin_data);
  params->block_size = 2;
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // Invalid block_size
  params->block_size = 1;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  params->block_size = 2;

  // Invalid RetrieveData
  void* builtin_data = context->node()->builtin_data;
  context->node()->builtin_data = nullptr;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  context->node()->builtin_data = builtin_data;
}

TEST(TransposeOperationParserTest, TestIsSupported) {
  // Invalid op_version
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinTranspose,
      /*op_version=*/10,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 4}));
  auto parser = NewOperationParser(context->node(), context->registration());
  context->SetTensorType(2, kTfLiteInt32, kTfLiteMmapRo);
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // Valid (version 9)
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinTranspose,
      /*op_version=*/9,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 4}));
  context->SetTensorType(2, kTfLiteInt32, kTfLiteMmapRo);
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // Invalid num_inputs
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinTranspose,
      /*op_version=*/5,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 1, 4}));
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // Invalid runtime inputs
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinTranspose,
      /*op_version=*/5,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 4}));
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // IValid
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinTranspose,
      /*op_version=*/5,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 4}));
  context->SetTensorType(2, kTfLiteInt32, kTfLiteMmapRo);
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(Unpooling2DOperationParserTest, TestIsSupported) {
  // Invalid num_inputs
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinCustom,
      /*op_version=*/1,
      /*num_inputs=*/1,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  context->registration()->custom_name = "MaxUnpooling2D";
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // No custom_initial_data
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinCustom,
      /*op_version=*/1,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  context->registration()->custom_name = "MaxUnpooling2D";
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // Invalid filter and stride
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinCustom,
      /*op_version=*/1,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  context->registration()->custom_name = "MaxUnpooling2D";
  TfLitePoolParams tf_options;
  context->node()->custom_initial_data = &tf_options;

  tf_options.filter_height = 0;
  tf_options.filter_width = 0;
  tf_options.stride_width = 0;
  tf_options.stride_height = 0;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid filter
  tf_options.filter_height = 0;
  tf_options.filter_width = 1;
  tf_options.stride_width = 1;
  tf_options.stride_height = 1;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid stride
  tf_options.filter_height = 1;
  tf_options.filter_width = 1;
  tf_options.stride_width = 0;
  tf_options.stride_height = 1;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid
  tf_options.filter_height = 1;
  tf_options.filter_width = 1;
  tf_options.stride_width = 1;
  tf_options.stride_height = 1;
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(MeanOperationParserTest, TestIsSupported) {
  // Invalid num_inputs
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinMean,
      /*op_version=*/1,
      /*num_inputs=*/3,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Invalid axis tensor
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinMean,
      /*op_version=*/1,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  context->SetTensorType(2, kTfLiteInt32, kTfLiteArenaRw);
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // Invalid axis tensor type
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinMean,
      /*op_version=*/1,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  context->SetTensorType(2, kTfLiteFloat32, kTfLiteMmapRo);
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // Valid
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinMean,
      /*op_version=*/1,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  context->SetTensorType(2, kTfLiteInt32, kTfLiteMmapRo);
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(CumsumOperationParserTest, TestIsSupported) {
  // Invalid num_inputs
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinCumsum,
      /*op_version=*/1,
      /*num_inputs=*/3,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  context->SetTensorType(2, kTfLiteFloat32, kTfLiteMmapRo);
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinCumsum,
      /*op_version=*/1,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  // bad axes
  context->SetTensorType(2, kTfLiteFloat32, kTfLiteMmapRo);
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // bad input
  context->SetTensorType(1, kTfLiteInt32, kTfLiteMmapRo);
  context->SetTensorType(2, kTfLiteInt32, kTfLiteMmapRo);
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  context->SetTensorType(1, kTfLiteFloat32, kTfLiteMmapRo);
  context->SetTensorType(2, kTfLiteInt32, kTfLiteMmapRo);
  context->tensor(2)->allocation_type = kTfLiteMmapRo;
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(OneHotOperationParserTest, TestIsSupported) {
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinOneHot,
      /*op_version=*/1,
      /*num_inputs=*/4,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  context->tensor(1)->type = kTfLiteInt32;
  auto* params =
      static_cast<TfLiteOneHotParams*>(context->node()->builtin_data);
  params->axis = -1;
  auto parser = NewOperationParser(context->node(), context->registration());

  // Valid one_hot is supported.
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // Non-singleton dimensions at 0, 1, 2 are supported by ML Drift GPU delegate.
  context->tensor(1)->dims->data[0] = 2;
  context->tensor(1)->dims->data[1] = 2;
  context->tensor(1)->dims->data[2] = 2;
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // Unsupported op version (> 1) is rejected.
  context->registration()->version = 2;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(SelectV2OperationParserTest, TestIsSupported) {
  // Invalid num_inputs
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinSelectV2,
      /*op_version=*/1,
      /*num_inputs=*/3,
      /*shape=*/std::vector<int>({1, 2, 1, 4}));
  auto parser = NewOperationParser(context->node(), context->registration());
  auto status = parser->IsSupported(context.get(), context->node(),
                                    context->registration());

  // Input is (1, 2, 3, 4)
  context->ChangeTensorShape(4, {1, 2, 3, 4});
  context->SetTensorType(1, kTfLiteInt32, kTfLiteMmapRo);
  context->SetTensorType(2, kTfLiteInt32, kTfLiteMmapRo);
  context->SetTensorType(3, kTfLiteInt32, kTfLiteMmapRo);
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  context->SetTensorType(1, kTfLiteFloat32, kTfLiteMmapRo);
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  context->SetTensorType(2, kTfLiteFloat32, kTfLiteMmapRo);
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  context->SetTensorType(3, kTfLiteFloat32, kTfLiteMmapRo);
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  context->ChangeTensorShape(2, {1});
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  for (int i = 0; i < context->tensor(4)->dims->size; ++i) {
    context->tensor(3)->dims->data[i] = context->tensor(4)->dims->data[i];
  }
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(SliceOperationParserTest, TestIsSupported) {
  // Invalid num_inputs
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinSlice,
      /*op_version=*/1,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // Invalid op_version
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinSlice,
      /*op_version=*/9,
      /*num_inputs=*/3,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  context->ChangeTensorShape(2, {4});
  context->SetTensorType(2, kTfLiteInt32, kTfLiteMmapRo);
  context->tensor(2)->data.i32[0] = 1;
  context->tensor(2)->data.i32[1] = 1;
  context->tensor(2)->data.i32[2] = 1;
  context->tensor(2)->data.i32[3] = 1;
  context->ChangeTensorShape(3, {4});
  context->SetTensorType(3, kTfLiteInt32, kTfLiteMmapRo);
  context->tensor(3)->data.i32[0] = 1;
  context->tensor(3)->data.i32[1] = 1;
  context->tensor(3)->data.i32[2] = 1;
  context->tensor(3)->data.i32[3] = 1;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // Valid (version 8)
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinSlice,
      /*op_version=*/8,
      /*num_inputs=*/3,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  context->ChangeTensorShape(2, {4});
  context->SetTensorType(2, kTfLiteInt32, kTfLiteMmapRo);
  context->tensor(2)->data.i32[0] = 1;
  context->tensor(2)->data.i32[1] = 1;
  context->tensor(2)->data.i32[2] = 1;
  context->tensor(2)->data.i32[3] = 1;
  context->ChangeTensorShape(3, {4});
  context->SetTensorType(3, kTfLiteInt32, kTfLiteMmapRo);
  context->tensor(3)->data.i32[0] = 1;
  context->tensor(3)->data.i32[1] = 1;
  context->tensor(3)->data.i32[2] = 1;
  context->tensor(3)->data.i32[3] = 1;
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(StridedSliceOperationParserTest, TestIsSupported) {
  // Invalid num_inputs
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinStridedSlice,
      /*op_version=*/1,
      /*num_inputs=*/4,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinSlice,
      /*op_version=*/1,
      /*num_inputs=*/4,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));

  TfLiteStridedSliceParams* params =
      static_cast<TfLiteStridedSliceParams*>(context->node()->builtin_data);
  context->ChangeTensorShape(2, {4});
  context->SetTensorType(2, kTfLiteInt32, kTfLiteMmapRo);
  context->tensor(2)->data.i32[0] = 0;
  context->tensor(2)->data.i32[1] = 0;
  context->tensor(2)->data.i32[2] = 0;
  context->tensor(2)->data.i32[3] = 0;
  context->ChangeTensorShape(3, {4});
  context->SetTensorType(3, kTfLiteInt32, kTfLiteMmapRo);
  context->tensor(3)->data.i32[0] = 1;
  context->tensor(3)->data.i32[1] = 1;
  context->tensor(3)->data.i32[2] = 1;
  context->tensor(3)->data.i32[3] = 1;
  context->ChangeTensorShape(4, {4});
  context->SetTensorType(4, kTfLiteInt32, kTfLiteMmapRo);
  context->tensor(4)->data.i32[0] = 1;
  context->tensor(4)->data.i32[1] = 1;
  context->tensor(4)->data.i32[2] = 1;
  context->tensor(4)->data.i32[3] = 1;
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  /* not supported mask type */
  params->ellipsis_mask = 1;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  params->ellipsis_mask = 0;

  /* bad ends */
  context->tensor(3)->data.i32[0] = 0;
  context->tensor(3)->data.i32[1] = 0;
  context->tensor(3)->data.i32[2] = 0;
  context->tensor(3)->data.i32[3] = 0;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(DynamicUpdateSliceOperationParserTest, TestIsSupportedFails) {
  // Invalid num_inputs.
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinDynamicUpdateSlice, /*op_version=*/1, /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinDynamicUpdateSlice, /*op_version=*/1, /*num_inputs=*/3,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  context->SetTensorType(1, kTfLiteInt32, kTfLiteMmapRo);
  context->SetTensorType(2, kTfLiteInt32, kTfLiteMmapRo);
  context->ChangeTensorShape(3, {0});
  context->SetTensorType(3, kTfLiteInt32, kTfLiteArenaRw);
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());

  // invalid input tensor
  context->node()->inputs->data[0] = kTfLiteOptionalTensor;
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  context->node()->inputs->data[0] = 0;

  // start_indices is not runtime input
  context->SetTensorType(3, kTfLiteInt32, kTfLiteMmapRo);
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  // different dims of operand and update_slice
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinDynamicUpdateSlice, /*op_version=*/1, /*num_inputs=*/3,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  context->ChangeTensorShape(1, {1});
  context->ChangeTensorShape(2, {1, 1, 1, 2});
  context->ChangeTensorShape(3, {1});
  context->SetTensorType(1, kTfLiteFloat32, kTfLiteMmapRo);
  context->SetTensorType(2, kTfLiteFloat32, kTfLiteMmapRo);
  context->SetTensorType(3, kTfLiteInt32, kTfLiteMmapRo);
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(DynamicSliceOperationParserTest, TestIsSupportedSucceeds) {
  // Valid num_inputs.
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinDynamicUpdateSlice, /*op_version=*/1, /*num_inputs=*/3,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  context->ChangeTensorShape(3, {1});
  context->SetTensorType(3, kTfLiteInt32, kTfLiteArenaRw);
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_TRUE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

TEST(EmbeddingLookupOperationParserTest, TestIsSupportedFailed) {
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinEmbeddingLookup,
      /*op_version=*/1,
      /*num_inputs=*/4,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  auto parser = NewOperationParser(context->node(), context->registration());
  // Invalid num_inputs
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinEmbeddingLookup,
      /*op_version=*/1,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  context->ChangeTensorShape(1, {1, 2});
  // Invalid ids_spec shape
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
  context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinEmbeddingLookup,
      /*op_version=*/1,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  context->ChangeTensorShape(1, {1});
  context->ChangeTensorShape(2, {1});
  // Invalid value_spec shape
  EXPECT_FALSE(
      parser
          ->IsSupported(context.get(), context->node(), context->registration())
          .ok());
}

// One EMBEDDING_LOOKUP node with float32 weights of the given allocation type.
std::unique_ptr<StubTfLiteContext> CreateFloat32EmbeddingLookupContext(
    TfLiteAllocationType weights_allocation_type) {
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinEmbeddingLookup,
      /*op_version=*/1,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));
  context->ChangeTensorShape(1, {1});
  context->SetTensorType(1, kTfLiteInt32, kTfLiteArenaRw);
  context->ChangeTensorShape(2, {3, 4});
  context->SetTensorType(2, kTfLiteFloat32, weights_allocation_type);
  context->ChangeTensorShape(3, {1, 4});
  return context;
}

TEST(EmbeddingLookupOperationParserTest,
     TestIsSupportedConstantFloat32Weights) {
  auto context = CreateFloat32EmbeddingLookupContext(kTfLiteMmapRo);
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_OK(parser->IsSupported(context.get(), context->node(),
                                context->registration()));
}

TEST(EmbeddingLookupOperationParserTest,
     TestIsSupportedFailsNonConstantFloat32Weights) {
  // Runtime float32 weights, e.g. the output of a DEQUANTIZE.
  auto context = CreateFloat32EmbeddingLookupContext(kTfLiteArenaRw);
  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_THAT(
      parser->IsSupported(context.get(), context->node(),
                          context->registration()),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("constant")));
}

TEST(EmbeddingLookupOperationParserTest,
     TestIsSupportedFailsNonSharedBlockwiseQuantizedWeights) {
  for (TfLiteType weights_type : {kTfLiteInt8, kTfLiteInt4, kTfLiteInt2}) {
    auto context = std::make_unique<StubTfLiteContext>(
        kTfLiteBuiltinEmbeddingLookup,
        /*op_version=*/1,
        /*num_inputs=*/2,
        /*shape=*/std::vector<int>({1, 1, 1, 1}));
    // Tensor 0: blockwise quantization scale tensor.
    context->ChangeTensorShape(0, {3, 2});
    context->SetTensorType(0, kTfLiteFloat32, kTfLiteMmapRo);
    // Tensor 1: indices input.
    context->ChangeTensorShape(1, {1});
    context->SetTensorType(1, kTfLiteInt32, kTfLiteArenaRw);
    // Tensor 2: blockwise-quantized weights without shared buffer ID.
    context->ChangeTensorShape(2, {3, 64});
    context->SetTensorType(2, weights_type, kTfLiteMmapRo);
    TfLiteTensor* weights_tensor = context->tensor(2);
    weights_tensor->quantization.type = kTfLiteBlockwiseQuantization;
    auto quant_params = std::make_unique<TfLiteBlockwiseQuantization>();
    quant_params->scale = 0;
    quant_params->zero_point = -1;
    quant_params->blocksize = 32;
    quant_params->quantized_dimension = 0;
    weights_tensor->quantization.params = quant_params.release();
    // Tensor 3: output.
    context->ChangeTensorShape(3, {1, 64});

    auto parser = NewOperationParser(context->node(), context->registration());
    EXPECT_THAT(
        parser->IsSupported(context.get(), context->node(),
                            context->registration()),
        StatusIs(absl::StatusCode::kInvalidArgument,
                 HasSubstr("Use external weights for blockwise quantization")));
  }
}

TEST(EmbeddingLookupOperationParserTest,
     TestIsSupportedSucceedsNonSharedAffineQuantizedWeights) {
  for (TfLiteType weights_type : {kTfLiteInt8, kTfLiteInt4, kTfLiteInt2}) {
    auto context = std::make_unique<StubTfLiteContext>(
        kTfLiteBuiltinEmbeddingLookup,
        /*op_version=*/1,
        /*num_inputs=*/2,
        /*shape=*/std::vector<int>({1, 1, 1, 1}));
    context->ChangeTensorShape(1, {1});
    context->SetTensorType(1, kTfLiteInt32, kTfLiteArenaRw);
    context->ChangeTensorShape(2, {3, 4});
    context->QuantizeTensor(2, weights_type);
    context->SetTensorType(2, weights_type, kTfLiteMmapRo);
    context->ChangeTensorShape(3, {1, 4});

    auto parser = NewOperationParser(context->node(), context->registration());
    EXPECT_OK(parser->IsSupported(context.get(), context->node(),
                                  context->registration()));
  }
}

class InterpreterEmbeddingLookupInt4Blockwise : public DelegatedInterpreter {
 public:
  explicit InterpreterEmbeddingLookupInt4Blockwise(
      size_t buffer_identifier = kTfLiteNoBufferIdentifier,
      size_t external_buffer_id = kTfLiteNoBufferIdentifier)
      : DelegatedInterpreter(1),
        weights_data_(100 * 64 / 2, 0),
        scale_data_(100 * 2, 1.0f) {
    EXPECT_EQ(interpreter_.AddTensors(4), kTfLiteOk);
    EXPECT_EQ(interpreter_.SetInputs({0}), kTfLiteOk);
    EXPECT_EQ(interpreter_.SetOutputs({3}), kTfLiteOk);

    TfLiteRegistration reg_op{};
    reg_op.builtin_code = kTfLiteBuiltinEmbeddingLookup;
    reg_op.version = 1;
    EXPECT_EQ(interpreter_.AddNodeWithParameters(
                  /*inputs=*/{0, 1}, /*outputs=*/{3}, /*init_data=*/nullptr,
                  /*init_data_size=*/0, /*builtin_data=*/nullptr,
                  /*registration=*/&reg_op),
              kTfLiteOk);

    const std::vector<int> indices_dims = {10};
    const std::vector<int> weights_dims = {100, 64};
    const std::vector<int> scale_dims = {100, 2};
    const std::vector<int> output_dims = {10, 64};

    TfLiteQuantization no_quantization{};
    no_quantization.type = kTfLiteNoQuantization;

    EXPECT_EQ(interpreter_.SetTensorParametersReadWrite(
                  0, TfLiteType::kTfLiteInt32, "indices", indices_dims,
                  no_quantization, false),
              kTfLiteOk);

    EXPECT_EQ(
        interpreter_.primary_subgraph().SetTensorParametersReadOnly(
            2, TfLiteType::kTfLiteFloat32, "scale", scale_dims, no_quantization,
            reinterpret_cast<const char*>(scale_data_.data()),
            scale_data_.size() * sizeof(float)),
        kTfLiteOk);

    TfLiteQuantization blockwise_quantization{};
    blockwise_quantization.type = kTfLiteBlockwiseQuantization;
    auto* blockwise_params = static_cast<TfLiteBlockwiseQuantization*>(
        malloc(sizeof(TfLiteBlockwiseQuantization)));
    blockwise_params->scale = 2;
    blockwise_params->zero_point = -1;
    blockwise_params->blocksize = 32;
    blockwise_params->quantized_dimension = 0;
    blockwise_quantization.params = blockwise_params;

    EXPECT_EQ(interpreter_.primary_subgraph().SetTensorParametersReadOnly(
                  1, TfLiteType::kTfLiteInt4, "weights", weights_dims,
                  blockwise_quantization, weights_data_.data(),
                  weights_data_.size(), /*allocation=*/nullptr,
                  /*sparsity=*/nullptr, buffer_identifier, external_buffer_id),
              kTfLiteOk);

    EXPECT_EQ(interpreter_.SetTensorParametersReadWrite(
                  3, TfLiteType::kTfLiteFloat32, "output", output_dims,
                  no_quantization, false),
              kTfLiteOk);

    exec_plan()->data[0] = 0;
  }

 private:
  std::vector<char> weights_data_;
  std::vector<float> scale_data_;
};

TEST(EmbeddingLookupOperationParserTest,
     TestIsSupportedAndGetOpsToReplaceBlockwiseQuantizedSubgraphSharing) {
  // 1. Non-shared blockwise-int4 EMBEDDING_LOOKUP: IsSupported rejects the op
  // and GetOpsToReplace excludes it so TFLite falls back to CPU instead of
  // aborting in Parse().
  {
    auto interpreter_holder =
        std::make_unique<InterpreterEmbeddingLookupInt4Blockwise>();
    static InterpreterEmbeddingLookupInt4Blockwise* non_shared_interpreter =
        nullptr;
    non_shared_interpreter = interpreter_holder.get();
    TfLiteContext* context = non_shared_interpreter->context();
    context->GetExecutionPlan = [](struct TfLiteContext*,
                                   TfLiteIntArray** execution_plan) {
      *execution_plan = non_shared_interpreter->exec_plan();
      return kTfLiteOk;
    };
    context->GetNodeAndRegistration = [](struct TfLiteContext*, int node_index,
                                         TfLiteNode** node,
                                         TfLiteRegistration** registration) {
      *node = non_shared_interpreter->node(node_index);
      *registration = non_shared_interpreter->registration(node_index);
      return kTfLiteOk;
    };

    auto parser = NewOperationParser(non_shared_interpreter->node(0),
                                     non_shared_interpreter->registration(0));
    EXPECT_THAT(
        parser->IsSupported(context, non_shared_interpreter->node(0),
                            non_shared_interpreter->registration(0)),
        StatusIs(absl::StatusCode::kInvalidArgument,
                 HasSubstr("Use external weights for blockwise quantization")));

    TfLiteIntArray* ops_to_replace = GetOpsToReplace(context);
    ASSERT_NE(ops_to_replace, nullptr);
    EXPECT_EQ(ops_to_replace->size, 0);
    TfLiteIntArrayFree(ops_to_replace);

    non_shared_interpreter = nullptr;
  }

  // 2. Shared buffer_identifier: IsSupported accepts the op.
  {
    InterpreterEmbeddingLookupInt4Blockwise shared_interpreter(
        /*buffer_identifier=*/100,
        /*external_buffer_id=*/kTfLiteNoBufferIdentifier);
    auto parser = NewOperationParser(shared_interpreter.node(0),
                                     shared_interpreter.registration(0));
    EXPECT_OK(parser->IsSupported(shared_interpreter.context(),
                                  shared_interpreter.node(0),
                                  shared_interpreter.registration(0)));
  }

  // 3. External buffer ID: IsSupported accepts the op.
  {
    InterpreterEmbeddingLookupInt4Blockwise external_interpreter(
        /*buffer_identifier=*/kTfLiteNoBufferIdentifier,
        /*external_buffer_id=*/200);
    auto parser = NewOperationParser(external_interpreter.node(0),
                                     external_interpreter.registration(0));
    EXPECT_OK(parser->IsSupported(external_interpreter.context(),
                                  external_interpreter.node(0),
                                  external_interpreter.registration(0)));
  }
}

class InterpreterEmbeddingLookupBlockwiseV2 : public DelegatedInterpreter {
 public:
  struct Spec {
    TfLiteType weights_type = kTfLiteInt2;
    std::vector<int> weights_dims = {100, 64};
    std::vector<int> scale_dims = {100, 2};
    std::vector<int> block_shape = {1, 32};
    std::vector<int> output_dims = {10, 64};
    size_t buffer_identifier = kTfLiteNoBufferIdentifier;
    size_t external_buffer_id = kTfLiteNoBufferIdentifier;
    bool include_zero_point = true;
    bool is_constant = true;
  };

  explicit InterpreterEmbeddingLookupBlockwiseV2(const Spec& spec)
      : DelegatedInterpreter(1) {
    int weight_elements = 1;
    for (int d : spec.weights_dims) weight_elements *= d;
    int scale_elements = 1;
    for (int d : spec.scale_dims) scale_elements *= d;
    const int weight_bytes =
        spec.weights_type == kTfLiteInt2
            ? (weight_elements + 3) / 4
            : (spec.weights_type == kTfLiteInt4 ? (weight_elements + 1) / 2
                                                : weight_elements);
    weights_data_.assign(weight_bytes, 0);
    scale_data_.assign(scale_elements, 0.5f);
    zp_data_.assign(scale_elements, -0.5f);

    const int num_tensors = spec.include_zero_point ? 5 : 4;
    const int output_idx = num_tensors - 1;
    EXPECT_EQ(interpreter_.AddTensors(num_tensors), kTfLiteOk);
    EXPECT_EQ(interpreter_.SetInputs({0}), kTfLiteOk);
    EXPECT_EQ(interpreter_.SetOutputs({output_idx}), kTfLiteOk);

    TfLiteRegistration reg_op{};
    reg_op.builtin_code = kTfLiteBuiltinEmbeddingLookup;
    reg_op.version = 6;
    EXPECT_EQ(interpreter_.AddNodeWithParameters(
                  /*inputs=*/{0, 1}, /*outputs=*/{output_idx},
                  /*init_data=*/nullptr, /*init_data_size=*/0,
                  /*builtin_data=*/nullptr, /*registration=*/&reg_op),
              kTfLiteOk);

    TfLiteQuantization no_quantization{};
    no_quantization.type = kTfLiteNoQuantization;

    EXPECT_EQ(interpreter_.SetTensorParametersReadWrite(
                  0, TfLiteType::kTfLiteInt32, "indices", {10}, no_quantization,
                  false),
              kTfLiteOk);

    EXPECT_EQ(
        interpreter_.primary_subgraph().SetTensorParametersReadOnly(
            2, TfLiteType::kTfLiteFloat32, "scale", spec.scale_dims,
            no_quantization, reinterpret_cast<const char*>(scale_data_.data()),
            scale_data_.size() * sizeof(float)),
        kTfLiteOk);

    if (spec.include_zero_point) {
      EXPECT_EQ(
          interpreter_.primary_subgraph().SetTensorParametersReadOnly(
              3, TfLiteType::kTfLiteFloat32, "zero_point", spec.scale_dims,
              no_quantization, reinterpret_cast<const char*>(zp_data_.data()),
              zp_data_.size() * sizeof(float)),
          kTfLiteOk);
    }

    TfLiteQuantization blockwise_quantization{};
    blockwise_quantization.type = kTfLiteBlockwiseQuantizationV2;
    auto* blockwise_params = static_cast<TfLiteBlockwiseQuantizationV2*>(
        std::calloc(1, sizeof(TfLiteBlockwiseQuantizationV2)));
    blockwise_params->scale = 2;
    blockwise_params->zero_point =
        spec.include_zero_point ? 3 : kTfLiteOptionalTensor;
    blockwise_params->block_shape =
        TfLiteIntArrayCreate(spec.block_shape.size());
    for (size_t i = 0; i < spec.block_shape.size(); ++i) {
      blockwise_params->block_shape->data[i] = spec.block_shape[i];
    }
    blockwise_quantization.params = blockwise_params;

    if (spec.is_constant) {
      EXPECT_EQ(interpreter_.primary_subgraph().SetTensorParametersReadOnly(
                    1, spec.weights_type, "weights", spec.weights_dims,
                    blockwise_quantization, weights_data_.data(),
                    weights_data_.size(), /*allocation=*/nullptr,
                    /*sparsity=*/nullptr, spec.buffer_identifier,
                    spec.external_buffer_id),
                kTfLiteOk);
    } else {
      EXPECT_EQ(interpreter_.SetTensorParametersReadWrite(
                    1, spec.weights_type, "weights", spec.weights_dims,
                    blockwise_quantization, false),
                kTfLiteOk);
    }

    EXPECT_EQ(interpreter_.SetTensorParametersReadWrite(
                  output_idx, TfLiteType::kTfLiteFloat32, "output",
                  spec.output_dims, no_quantization, false),
              kTfLiteOk);

    exec_plan()->data[0] = 0;
  }

 private:
  std::vector<char> weights_data_;
  std::vector<float> scale_data_;
  std::vector<float> zp_data_;
};

TEST(EmbeddingLookupOperationParserTest,
     TestIsSupportedBlockwiseV2QuantizedWeights) {
  // 1. Shared, external, and non-shared constant 2D blockwise V2 weights are
  // accepted across int2/int4/int8 and optional zero points.
  for (const InterpreterEmbeddingLookupBlockwiseV2::Spec& spec : {
           InterpreterEmbeddingLookupBlockwiseV2::Spec{
               .weights_type = kTfLiteInt2, .buffer_identifier = 100},
           InterpreterEmbeddingLookupBlockwiseV2::Spec{
               .weights_type = kTfLiteInt2, .external_buffer_id = 200},
           InterpreterEmbeddingLookupBlockwiseV2::Spec{
               .weights_type = kTfLiteInt2, .include_zero_point = false},
           InterpreterEmbeddingLookupBlockwiseV2::Spec{
               .weights_type = kTfLiteInt4},
           InterpreterEmbeddingLookupBlockwiseV2::Spec{
               .weights_type = kTfLiteInt8},
       }) {
    InterpreterEmbeddingLookupBlockwiseV2 interpreter(spec);
    auto parser =
        NewOperationParser(interpreter.node(0), interpreter.registration(0));
    EXPECT_OK(parser->IsSupported(interpreter.context(), interpreter.node(0),
                                  interpreter.registration(0)));
  }

  // 2. Non-constant runtime blockwise V2 weights are rejected.
  {
    InterpreterEmbeddingLookupBlockwiseV2 interpreter({.is_constant = false});
    auto parser =
        NewOperationParser(interpreter.node(0), interpreter.registration(0));
    EXPECT_THAT(parser->IsSupported(interpreter.context(), interpreter.node(0),
                                    interpreter.registration(0)),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // 3. 4D [O, 1, 1, I] blockwise V2 weights pass generic 4D checks but must be
  // rejected by the 2D blockwise V2 check.
  {
    InterpreterEmbeddingLookupBlockwiseV2 interpreter({
        .weights_dims = {1, 1, 1, 64},
        .scale_dims = {1, 1, 1, 2},
        .block_shape = {1, 1, 1, 32},
        .output_dims = {10, 1, 1, 64},
        .buffer_identifier = 100,
    });
    auto parser =
        NewOperationParser(interpreter.node(0), interpreter.registration(0));
    EXPECT_THAT(parser->IsSupported(interpreter.context(), interpreter.node(0),
                                    interpreter.registration(0)),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("Expected 2D weights")));
  }

  // 4. Uneven blocks are rejected.
  {
    InterpreterEmbeddingLookupBlockwiseV2 interpreter({
        .weights_dims = {100, 65},
        .scale_dims = {100, 3},
        .block_shape = {1, 32},
        .output_dims = {10, 65},
        .buffer_identifier = 100,
    });
    auto parser =
        NewOperationParser(interpreter.node(0), interpreter.registration(0));
    EXPECT_THAT(parser->IsSupported(interpreter.context(), interpreter.node(0),
                                    interpreter.registration(0)),
                StatusIs(absl::StatusCode::kUnimplemented));
  }

  // 5. Grouped blocks whose channel block size is not a multiple of 4 are
  // rejected (prevents GPU division by zero / OOB scale reads).
  for (const auto& [dim, block] : std::vector<std::pair<int, int>>{{4, 2},
                                                                   {6, 3}}) {
    InterpreterEmbeddingLookupBlockwiseV2 interpreter({
        .weights_dims = {100, dim},
        .scale_dims = {100, dim / block},
        .block_shape = {1, block},
        .output_dims = {10, dim},
        .buffer_identifier = 100,
    });
    auto parser =
        NewOperationParser(interpreter.node(0), interpreter.registration(0));
    EXPECT_THAT(parser->IsSupported(interpreter.context(), interpreter.node(0),
                                    interpreter.registration(0)),
                StatusIs(absl::StatusCode::kUnimplemented,
                         HasSubstr("multiple of 4")));
  }
}

TEST(ModelBuilderTest, BuildModel_EmbeddingLookupBlockwiseV2Quantized) {
  for (bool share_weights : {true, false}) {
    for (int block_cols : {32, 64}) {
      auto interpreter_holder =
          std::make_unique<InterpreterEmbeddingLookupBlockwiseV2>(
              InterpreterEmbeddingLookupBlockwiseV2::Spec{
                  .weights_dims = {100, 64},
                  .scale_dims = {100, 64 / block_cols},
                  .block_shape = {1, block_cols},
                  .output_dims = {10, 64},
                  .buffer_identifier =
                      share_weights ? 100 : kTfLiteNoBufferIdentifier,
              });
      static InterpreterEmbeddingLookupBlockwiseV2* interpreter = nullptr;
      interpreter = interpreter_holder.get();
      TfLiteContext* context = interpreter->context();

      ::ml_drift::GraphFloat32 graph;
      TfLiteDelegateParams params;
      params.nodes_to_replace = TfLiteIntArrayCreate(1);
      params.nodes_to_replace->data[0] = 0;
      params.input_tensors = TfLiteIntArrayCreate(1);
      params.input_tensors->data[0] = 0;
      params.output_tensors = TfLiteIntArrayCreate(1);
      params.output_tensors->data[0] = 4;

      context->GetExecutionPlan = [](struct TfLiteContext*,
                                     TfLiteIntArray** execution_plan) {
        *execution_plan = interpreter->exec_plan();
        return kTfLiteOk;
      };
      context->GetNodeAndRegistration = [](struct TfLiteContext*,
                                           int node_index, TfLiteNode** node,
                                           TfLiteRegistration** registration) {
        *node = interpreter->node(node_index);
        *registration = interpreter->registration(node_index);
        return kTfLiteOk;
      };

      SharedConstTensorsMap shared_tensors;
      TensorIndexToBufferIdMap tensor_to_buffer_id_map;
      if (share_weights) {
        tensor_to_buffer_id_map[1] = 100;
      }

      EXPECT_OK(BuildFinalModel(
          context, &params, /*options=*/{}, &graph,
          /*quant_conversion_map=*/nullptr,
          share_weights ? &shared_tensors : nullptr,
          share_weights ? &tensor_to_buffer_id_map : nullptr,
          /*tensor_to_external_buffer_id_map=*/nullptr));

      ASSERT_EQ(graph.nodes().size(), 1);
      EXPECT_EQ(
          ::ml_drift::OperationTypeFromString(graph.nodes()[0]->operation.type),
          ::ml_drift::OperationType::kEmbeddingLookup);

      const auto attr = std::any_cast<::ml_drift::EmbeddingLookupAttributes>(
          graph.nodes()[0]->operation.attributes);
      EXPECT_EQ(attr.weights_type,
                ::ml_drift::EmbeddingLookupAttributes::WeightsType::kInt2);
      EXPECT_EQ(attr.original_weights_shape, ::ml_drift::OHWI(100, 1, 1, 64));
      const ::ml_drift::OHWI expected_scale_shape(100, 1, 1, 64 / block_cols);
      if (share_weights) {
        EXPECT_EQ(attr.scale_zp_shape, expected_scale_shape);
        ASSERT_EQ(shared_tensors.size(), 1);
        const auto shared_tensor_info = shared_tensors.begin()->second;
        EXPECT_EQ(shared_tensor_info.tflite_tensor_id, 1);
        EXPECT_EQ(shared_tensor_info.global_id, 100);
      } else {
        EXPECT_EQ(attr.weights_scale.shape, expected_scale_shape);
        EXPECT_EQ(attr.weights_scale.data.size(),
                  expected_scale_shape.DimensionsProduct());
        EXPECT_EQ(attr.weights_zero_point.shape, expected_scale_shape);
        EXPECT_EQ(attr.weights_zero_point.data.size(),
                  expected_scale_shape.DimensionsProduct());
      }

      TfLiteIntArrayFree(params.nodes_to_replace);
      TfLiteIntArrayFree(params.input_tensors);
      TfLiteIntArrayFree(params.output_tensors);
      interpreter = nullptr;
    }
  }
}

enum class NormType { kGroupNorm, kLayerNorm };

struct CompositeLayerOrGroupNormParserInput {
  NormType norm_type;
  bool add_sub_type;
};

class CompositeLayerOrGroupNormParserTest
    : public ::testing::TestWithParam<CompositeLayerOrGroupNormParserInput> {
 protected:
  static constexpr int kSubTypeGroupNorm = 0;
  static constexpr int kSubTypeLayerNorm = 1;

  NormType norm_type() { return GetParam().norm_type; }
  bool add_sub_type() { return GetParam().add_sub_type; }

  // Adds reduction axes to the flexbuffer builder:
  //   GroupNorm w/  sub_type: {1, 2, ..., channel_axis}
  //   GroupNorm w/o sub_type: {channel_axis}
  //   LayerNorm w/  sub_type: {channel_axis}
  //   LayerNorm w/o sub_type: <no reduction axes>
  void AddReductionAxes(flexbuffers::Builder& fbb, int channel_axis) {
    if (add_sub_type()) {
      fbb.Int("sub_type", norm_type() == NormType::kGroupNorm
                              ? kSubTypeGroupNorm
                              : kSubTypeLayerNorm);
    }
    if (norm_type() == NormType::kGroupNorm) {
      std::vector<int> reduction_axes;
      if (add_sub_type()) {
        for (int n = 1; n <= channel_axis; ++n) {
          reduction_axes.push_back(n);
        }
      } else {
        reduction_axes = {channel_axis};
      }
      fbb.Map("_TENSOR_V1_reduction_axes", [&]() {
        fbb.Vector("TENSOR_DATA", [&]() {
          for (int axis : reduction_axes) {
            fbb.Add(axis);
          }
        });
      });
    }

    if (norm_type() == NormType::kLayerNorm && add_sub_type()) {
      fbb.Map("_TENSOR_V1_reduction_axes", [&]() {
        fbb.Vector("TENSOR_DATA", [&]() { fbb.Add(channel_axis); });
      });
    }
  }
};

TEST_P(CompositeLayerOrGroupNormParserTest, TestIsSupported4DSucceeds) {
  std::vector<::ml_drift::BHWC> input_shapes = {::ml_drift::BHWC(1, 2, 3, 4)};
  auto context =
      std::make_unique<StubTfLiteContext>(kTfLiteBuiltinStablehloComposite,
                                          /*op_version=*/1,
                                          /*num_inputs=*/1, input_shapes);
  TfLiteStablehloCompositeParams* composite_params =
      static_cast<TfLiteStablehloCompositeParams*>(
          context->node()->builtin_data);
  composite_params->name = "odml.group_norm";
  flexbuffers::Builder fbb;
  fbb.Map([&]() {
    fbb.Int("num_groups", 32);
    fbb.Float("epsilon", 1e-5);
    fbb.Int("channel_axis", 3);  // last axis
    AddReductionAxes(fbb, 3);
  });
  fbb.Finish();
  composite_params->attributes = fbb.GetBuffer().data();
  composite_params->attributes_size = fbb.GetSize();

  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_OK(parser->IsSupported(context.get(), context->node(),
                                context->registration()));
}

TEST_P(CompositeLayerOrGroupNormParserTest, TestIsSupported3DSucceeds) {
  std::vector<int> input_shape = {1, 2, 3};
  auto context =
      std::make_unique<StubTfLiteContext>(kTfLiteBuiltinStablehloComposite,
                                          /*op_version=*/1,
                                          /*num_inputs=*/1, input_shape);
  TfLiteStablehloCompositeParams* composite_params =
      static_cast<TfLiteStablehloCompositeParams*>(
          context->node()->builtin_data);
  composite_params->name = "odml.group_norm";
  flexbuffers::Builder fbb;
  fbb.Map([&]() {
    fbb.Int("num_groups", 32);
    fbb.Float("epsilon", 1e-5);
    fbb.Int("channel_axis", 2);  // last axis
    AddReductionAxes(fbb, 2);
  });
  fbb.Finish();
  composite_params->attributes = fbb.GetBuffer().data();
  composite_params->attributes_size = fbb.GetSize();

  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_OK(parser->IsSupported(context.get(), context->node(),
                                context->registration()));
}

TEST_P(CompositeLayerOrGroupNormParserTest, TestIsSupported5DFails) {
  std::vector<int> input_shape = {1, 1, 1, 1, 1};
  auto context =
      std::make_unique<StubTfLiteContext>(kTfLiteBuiltinStablehloComposite,
                                          /*op_version=*/1,
                                          /*num_inputs=*/1, input_shape);
  TfLiteStablehloCompositeParams* composite_params =
      static_cast<TfLiteStablehloCompositeParams*>(
          context->node()->builtin_data);
  composite_params->name = "odml.group_norm";
  flexbuffers::Builder fbb;
  fbb.Map([&]() {
    fbb.Int("num_groups", 32);
    fbb.Float("epsilon", 1e-5);
    fbb.Int("channel_axis", 3);  // last axis
    AddReductionAxes(fbb, 3);
  });
  fbb.Finish();
  composite_params->attributes = fbb.GetBuffer().data();
  composite_params->attributes_size = fbb.GetSize();

  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_THAT(parser->IsSupported(context.get(), context->node(),
                                  context->registration()),
              StatusIs(_, HasSubstr("Norm has bad input tensor dims")));
}

TEST_P(CompositeLayerOrGroupNormParserTest,
       TestIsSupported4DWithBadChannelAxis) {
  std::vector<::ml_drift::BHWC> input_shapes = {::ml_drift::BHWC(1, 2, 3, 4)};
  auto context =
      std::make_unique<StubTfLiteContext>(kTfLiteBuiltinStablehloComposite,
                                          /*op_version=*/1,
                                          /*num_inputs=*/1, input_shapes);
  TfLiteStablehloCompositeParams* composite_params =
      static_cast<TfLiteStablehloCompositeParams*>(
          context->node()->builtin_data);
  composite_params->name = "odml.group_norm";
  flexbuffers::Builder fbb;
  fbb.Map([&]() {
    fbb.Int("num_groups", 32);
    fbb.Float("epsilon", 1e-5);
    fbb.Int("channel_axis", 1);  // bad channel axis (not last axis 3)
    AddReductionAxes(fbb, 3);
  });
  fbb.Finish();
  composite_params->attributes = fbb.GetBuffer().data();
  composite_params->attributes_size = fbb.GetSize();

  auto parser = NewOperationParser(context->node(), context->registration());
  absl::Status status = parser->IsSupported(context.get(), context->node(),
                                            context->registration());
  if (norm_type() == NormType::kGroupNorm) {
    EXPECT_THAT(
        status,
        StatusIs(_, HasSubstr("Only channel-last tensor is supported")));
  } else {
    // LayerNorm does not use channel_axis.
    EXPECT_OK(status);
  }
}

TEST_P(CompositeLayerOrGroupNormParserTest,
       TestIsSupported4DWithBadReductionAxes) {
  std::vector<::ml_drift::BHWC> input_shapes = {::ml_drift::BHWC(1, 2, 3, 4)};
  auto context =
      std::make_unique<StubTfLiteContext>(kTfLiteBuiltinStablehloComposite,
                                          /*op_version=*/1,
                                          /*num_inputs=*/1, input_shapes);
  TfLiteStablehloCompositeParams* composite_params =
      static_cast<TfLiteStablehloCompositeParams*>(
          context->node()->builtin_data);
  composite_params->name = "odml.group_norm";
  flexbuffers::Builder fbb;
  fbb.Map([&]() {
    fbb.Int("num_groups", 32);
    fbb.Float("epsilon", 1e-5);
    fbb.Int("channel_axis", 3);
    AddReductionAxes(fbb, 2);  // Bad reduction axes, should be 3.
  });
  fbb.Finish();
  composite_params->attributes = fbb.GetBuffer().data();
  composite_params->attributes_size = fbb.GetSize();

  auto parser = NewOperationParser(context->node(), context->registration());
  absl::Status status = parser->IsSupported(context.get(), context->node(),
                                            context->registration());
  if (norm_type() == NormType::kGroupNorm || add_sub_type()) {
    EXPECT_THAT(status, StatusIs(_, HasSubstr("unexpected reduction axes")));
  } else {
    // LayerNorm does not use channel_axis.
    EXPECT_OK(status);
  }
}

TEST_P(CompositeLayerOrGroupNormParserTest, TestIsSupportedMissingAttributes) {
  std::vector<::ml_drift::BHWC> input_shapes = {::ml_drift::BHWC(1, 1, 1, 1)};
  auto context =
      std::make_unique<StubTfLiteContext>(kTfLiteBuiltinStablehloComposite,
                                          /*op_version=*/1,
                                          /*num_inputs=*/1, input_shapes);
  TfLiteStablehloCompositeParams* composite_params =
      static_cast<TfLiteStablehloCompositeParams*>(
          context->node()->builtin_data);
  composite_params->name = "odml.group_norm";
  flexbuffers::Builder fbb;
  fbb.Map([&]() {
    // Missing num_groups and epsilon
    fbb.Int("channel_axis", 3);  // last axis
    AddReductionAxes(fbb, 3);
  });
  fbb.Finish();
  composite_params->attributes = fbb.GetBuffer().data();
  composite_params->attributes_size = fbb.GetSize();

  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_THAT(parser->IsSupported(context.get(), context->node(),
                                  context->registration()),
              StatusIs(_, HasSubstr("Norm is missing")));
}

TEST_P(CompositeLayerOrGroupNormParserTest, TestParse) {
  std::vector<::ml_drift::BHWC> input_shapes = {::ml_drift::BHWC(1, 1, 1, 32)};
  auto context =
      std::make_unique<StubTfLiteContext>(kTfLiteBuiltinStablehloComposite,
                                          /*op_version=*/1,
                                          /*num_inputs=*/1, input_shapes);
  TfLiteStablehloCompositeParams* composite_params =
      static_cast<TfLiteStablehloCompositeParams*>(
          context->node()->builtin_data);
  composite_params->name = "odml.group_norm";
  flexbuffers::Builder fbb;
  fbb.Map([&]() {
    fbb.Int("num_groups", 32);
    fbb.Float("epsilon", 1e-5f);
    fbb.Int("channel_axis", 3);  // last axis
    AddReductionAxes(fbb, 3);
  });
  fbb.Finish();
  composite_params->attributes = fbb.GetBuffer().data();
  composite_params->attributes_size = fbb.GetSize();

  auto parser = NewOperationParser(context->node(), context->registration());
  ASSERT_OK(parser->IsSupported(context.get(), context->node(),
                                context->registration()));

  ::ml_drift::GraphFloat32 graph;
  absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value;
  ObjectReader reader(&graph, context.get(), context->node(), &tensor_to_value,
                      /*quant_conversion_map=*/nullptr,
                      /*tensor_to_buffer_id_map=*/nullptr,
                      /*shared_tensor_map=*/nullptr);
  parser->Parse(context->node(), context->registration(), &graph, &reader);

  auto group_norm_node = graph.nodes()[0];
  if (norm_type() == NormType::kGroupNorm) {
    EXPECT_EQ(group_norm_node->operation.type, "group_norm");
    EXPECT_EQ(graph.FindInputs(group_norm_node->id).size(), 1);
    const auto& attr = std::any_cast<::ml_drift::GroupNormAttributes>(
        group_norm_node->operation.attributes);
    EXPECT_EQ(attr.groups, 32);
    EXPECT_NEAR(attr.epsilon, 1e-5, 1e-6);
  } else {
    EXPECT_EQ(group_norm_node->operation.type, "layer_norm");
    EXPECT_EQ(graph.FindInputs(group_norm_node->id).size(), 1);
    const auto& attr = std::any_cast<::ml_drift::LayerNormAttributes>(
        group_norm_node->operation.attributes);
    EXPECT_NEAR(attr.epsilon, 1e-5, 1e-6);
  }
}

INSTANTIATE_TEST_SUITE_P(
    CompositeLayerOrGroupNormParserTest, CompositeLayerOrGroupNormParserTest,
    ::testing::Values(
        CompositeLayerOrGroupNormParserInput{.norm_type = NormType::kGroupNorm,
                                             .add_sub_type = false},
        CompositeLayerOrGroupNormParserInput{.norm_type = NormType::kLayerNorm,
                                             .add_sub_type = false},
        CompositeLayerOrGroupNormParserInput{.norm_type = NormType::kGroupNorm,
                                             .add_sub_type = true},
        CompositeLayerOrGroupNormParserInput{.norm_type = NormType::kLayerNorm,
                                             .add_sub_type = true}));

TEST(ModelBuilderTest, CheckIfSupportedNode_ArgMax) {
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinArgMax,
      /*op_version=*/1,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));

  // Axis must be constant
  context->SetTensorType(2, kTfLiteInt32, kTfLiteMmapRo);

  EXPECT_TRUE(CheckIfSupportedNode(context.get(), context->node(),
                                   context->registration())
                  .ok());
}

TEST(ModelBuilderTest, CheckIfSupportedNode_FullyConnected) {
  auto context = std::make_unique<StubTfLiteContext>(
      kTfLiteBuiltinFullyConnected,
      /*op_version=*/9,
      /*num_inputs=*/2,
      /*shape=*/std::vector<int>({1, 1, 1, 1}));

  EXPECT_TRUE(CheckIfSupportedNode(context.get(), context->node(),
                                   context->registration())
                  .ok());
}

TEST(CompositeGroupNormParserTest,
     SupportsGroupNormWithoutSubTypeFullReductionAxes) {
  std::vector<::ml_drift::BHWC> input_shapes = {::ml_drift::BHWC(1, 2, 3, 8)};
  auto context =
      std::make_unique<StubTfLiteContext>(kTfLiteBuiltinStablehloComposite,
                                          /*op_version=*/1,
                                          /*num_inputs=*/1, input_shapes);
  TfLiteStablehloCompositeParams* composite_params =
      static_cast<TfLiteStablehloCompositeParams*>(
          context->node()->builtin_data);
  composite_params->name = "odml.group_norm";
  flexbuffers::Builder fbb;
  fbb.Map([&]() {
    fbb.Int("num_groups", 8);
    fbb.Float("epsilon", 1e-6f);
    fbb.Int("channel_axis", 3);
    fbb.Map("_TENSOR_V1_reduction_axes", [&]() {
      fbb.Vector("TENSOR_DATA", [&]() {
        fbb.Add(1);
        fbb.Add(2);
        fbb.Add(3);
      });
    });
  });
  fbb.Finish();
  composite_params->attributes = fbb.GetBuffer().data();
  composite_params->attributes_size = fbb.GetSize();

  auto parser = NewOperationParser(context->node(), context->registration());
  EXPECT_OK(parser->IsSupported(context.get(), context->node(),
                                context->registration()));
}

TEST(ModelBuilderTest, FullyConnectedBlockwiseV2SharedAndHostDequantized) {
  auto make_const_tensor = [](TfLiteType type, const std::vector<int>& dims,
                              const void* data, size_t bytes) {
    TfLiteTensor t = {};
    t.type = type;
    t.dims = TfLiteIntArrayCreate(dims.size());
    for (size_t i = 0; i < dims.size(); ++i) t.dims->data[i] = dims[i];
    t.data.raw_const = static_cast<const char*>(data);
    t.bytes = bytes;
    t.allocation_type = kTfLiteMmapRo;
    t.buffer_handle = kTfLiteNullBufferHandle;
    return t;
  };
  auto make_rw_tensor = [](TfLiteType type, const std::vector<int>& dims) {
    TfLiteTensor t = {};
    t.type = type;
    t.dims = TfLiteIntArrayCreate(dims.size());
    for (size_t i = 0; i < dims.size(); ++i) t.dims->data[i] = dims[i];
    t.allocation_type = kTfLiteArenaRw;
    t.buffer_handle = kTfLiteNullBufferHandle;
    return t;
  };

  // Case 1: Shared quantized 2-D INT2 blockwise v2 weights [O=2, I=4].
  {
    int8_t packed_int2[2] = {0x4E, 0x4E};
    float scales[2] = {1.0f, 2.0f};
    float zp[1] = {-0.5f};
    TfLiteIntArray* bshape = TfLiteIntArrayCreate(2);
    bshape->data[0] = 1;
    bshape->data[1] = 4;
    TfLiteBlockwiseQuantizationV2 quant = {
        .scale = 3, .zero_point = 4, .block_shape = bshape};

    TfLiteTensor tensors[5] = {
        make_rw_tensor(kTfLiteFloat32, {1, 4}),
        make_const_tensor(kTfLiteInt2, {2, 4}, packed_int2,
                          sizeof(packed_int2)),
        make_rw_tensor(kTfLiteFloat32, {1, 2}),
        make_const_tensor(kTfLiteFloat32, {2, 1}, scales, sizeof(scales)),
        make_const_tensor(kTfLiteFloat32, {1, 1}, zp, sizeof(zp)),
    };
    tensors[1].quantization = {kTfLiteBlockwiseQuantizationV2, &quant};

    TfLiteFullyConnectedParams fc_params = {};
    fc_params.activation = kTfLiteActNone;
    fc_params.weights_format = kTfLiteFullyConnectedWeightsFormatDefault;
    TfLiteNode node = {};
    node.inputs = TfLiteIntArrayCreate(2);
    node.inputs->data[0] = 0;
    node.inputs->data[1] = 1;
    node.outputs = TfLiteIntArrayCreate(1);
    node.outputs->data[0] = 2;
    node.builtin_data = &fc_params;
    TfLiteRegistration reg = {};
    reg.builtin_code = kTfLiteBuiltinFullyConnected;
    reg.version = 17;

    TfLiteContext context = {};
    context.tensors = tensors;
    context.tensors_size = 5;

    auto parser = NewOperationParser(&node, &reg);
    ASSERT_OK(parser->IsSupported(&context, &node, &reg));

    ::ml_drift::GraphFloat32 graph;
    absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value;
    TensorIndexToBufferIdMap buffer_ids = {{1, 500}};
    SharedConstTensorsMap shared_tensors;
    ObjectReader reader(&graph, &context, &node, &tensor_to_value,
                        /*quant_conversion_map=*/nullptr, &buffer_ids,
                        /*tensor_to_external_buffer_id_map=*/nullptr,
                        &shared_tensors);
    parser->Parse(&node, &reg, &graph, &reader);

    ASSERT_EQ(graph.nodes().size(), 1);
    EXPECT_EQ(
        ::ml_drift::OperationTypeFromString(graph.nodes()[0]->operation.type),
        ::ml_drift::OperationType::kFullyConnectedInt2);
    const auto attr = std::any_cast<::ml_drift::FullyConnectedInt2Attributes>(
        graph.nodes()[0]->operation.attributes);
    using Int2Tensor =
        ::ml_drift::Tensor<::ml_drift::OHWI, ::ml_drift::DataType::kInt2>;
    ASSERT_TRUE(std::holds_alternative<Int2Tensor>(attr.weights));
    EXPECT_EQ(std::get<Int2Tensor>(attr.weights).shape,
              ::ml_drift::OHWI(2, 1, 1, 4));
    EXPECT_EQ(attr.scale.shape, ::ml_drift::OHWI(2, 1, 1, 1));
    EXPECT_EQ(attr.zero_point.shape, ::ml_drift::OHWI(2, 1, 1, 1));
    ASSERT_EQ(shared_tensors.size(), 1);
    EXPECT_EQ(shared_tensors.begin()->second.tflite_tensor_id, 1);
    EXPECT_EQ(shared_tensors.begin()->second.global_id, 500);

    // Non-constant blockwise v2 weights must be rejected.
    tensors[1].allocation_type = kTfLiteArenaRw;
    EXPECT_THAT(parser->IsSupported(&context, &node, &reg),
                StatusIs(absl::StatusCode::kUnimplemented));

    for (auto& t : tensors) TfLiteIntArrayFree(t.dims);
    TfLiteIntArrayFree(bshape);
    TfLiteIntArrayFree(node.inputs);
    TfLiteIntArrayFree(node.outputs);
  }

  // Case 2: Host-dequantized fallback for uneven blocks [O=2, I=5], block=4.
  {
    int8_t weights_i8[10] = {1, 2, 3, 4, 5, -1, -2, -3, -4, -5};
    float scales[4] = {1.0f, 2.0f, 1.0f, 2.0f};
    TfLiteIntArray* bshape = TfLiteIntArrayCreate(2);
    bshape->data[0] = 1;
    bshape->data[1] = 4;
    TfLiteBlockwiseQuantizationV2 quant = {
        .scale = 3, .zero_point = kTfLiteOptionalTensor, .block_shape = bshape};

    TfLiteTensor tensors[4] = {
        make_rw_tensor(kTfLiteFloat32, {1, 5}),
        make_const_tensor(kTfLiteInt8, {2, 5}, weights_i8, sizeof(weights_i8)),
        make_rw_tensor(kTfLiteFloat32, {1, 2}),
        make_const_tensor(kTfLiteFloat32, {2, 2}, scales, sizeof(scales)),
    };
    tensors[1].quantization = {kTfLiteBlockwiseQuantizationV2, &quant};

    TfLiteFullyConnectedParams fc_params = {};
    fc_params.activation = kTfLiteActNone;
    fc_params.weights_format = kTfLiteFullyConnectedWeightsFormatDefault;
    TfLiteNode node = {};
    node.inputs = TfLiteIntArrayCreate(2);
    node.inputs->data[0] = 0;
    node.inputs->data[1] = 1;
    node.outputs = TfLiteIntArrayCreate(1);
    node.outputs->data[0] = 2;
    node.builtin_data = &fc_params;
    TfLiteRegistration reg = {};
    reg.builtin_code = kTfLiteBuiltinFullyConnected;
    reg.version = 17;

    TfLiteContext context = {};
    context.tensors = tensors;
    context.tensors_size = 4;

    auto parser = NewOperationParser(&node, &reg);
    ASSERT_OK(parser->IsSupported(&context, &node, &reg));

    ::ml_drift::GraphFloat32 graph;
    absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value;
    TensorIndexToBufferIdMap buffer_ids = {{1, 501}};
    SharedConstTensorsMap shared_tensors;
    ObjectReader reader(&graph, &context, &node, &tensor_to_value,
                        /*quant_conversion_map=*/nullptr, &buffer_ids,
                        /*tensor_to_external_buffer_id_map=*/nullptr,
                        &shared_tensors);
    parser->Parse(&node, &reg, &graph, &reader);

    EXPECT_TRUE(shared_tensors.empty());
    ASSERT_EQ(graph.nodes().size(), 1);
    EXPECT_EQ(
        ::ml_drift::OperationTypeFromString(graph.nodes()[0]->operation.type),
        ::ml_drift::OperationType::kFullyConnected);
    const auto attr = std::any_cast<::ml_drift::FullyConnectedAttributes>(
        graph.nodes()[0]->operation.attributes);
    EXPECT_EQ(attr.weights.shape, ::ml_drift::OHWI(2, 1, 1, 5));
    ASSERT_GE(attr.weights.data.size(), 10);
    EXPECT_FLOAT_EQ(attr.weights.data[0], 1.0f);
    EXPECT_FLOAT_EQ(attr.weights.data[4], 10.0f);
    EXPECT_FLOAT_EQ(attr.weights.data[9], -10.0f);

    for (auto& t : tensors) TfLiteIntArrayFree(t.dims);
    TfLiteIntArrayFree(bshape);
    TfLiteIntArrayFree(node.inputs);
    TfLiteIntArrayFree(node.outputs);
  }
}

TEST(ModelBuilderTest, DequantizeAndQuantizeFp16CastsAndValidation) {
  auto make_affine_quant = [](float scale_val, int zp_val) {
    TfLiteQuantization q = {};
    q.type = kTfLiteAffineQuantization;
    auto* params = static_cast<TfLiteAffineQuantization*>(
        malloc(sizeof(TfLiteAffineQuantization)));
    params->scale = TfLiteFloatArrayCreate(1);
    params->scale->data[0] = scale_val;
    params->zero_point = TfLiteIntArrayCreate(1);
    params->zero_point->data[0] = zp_val;
    params->quantized_dimension = 0;
    q.params = params;
    return q;
  };

  // DEQUANTIZE v6 runtime INT8 -> FLOAT16 inserts QuantizeAndDequantize + Cast.
  {
    tflite::Interpreter interpreter;
    ASSERT_EQ(interpreter.AddTensors(2), kTfLiteOk);
    ASSERT_EQ(interpreter.SetInputs({0}), kTfLiteOk);
    ASSERT_EQ(interpreter.SetOutputs({1}), kTfLiteOk);
    ASSERT_EQ(interpreter.SetTensorParametersReadWrite(
                  0, kTfLiteInt8, "in", {1, 4}, make_affine_quant(0.5f, 0)),
              kTfLiteOk);
    ASSERT_EQ(interpreter.SetTensorParametersReadWrite(
                  1, kTfLiteFloat16, "out", {1, 4}, TfLiteQuantization{}),
              kTfLiteOk);
    TfLiteContext* context = interpreter.primary_subgraph().context();

    TfLiteNode node = {};
    node.inputs = TfLiteIntArrayCreate(1);
    node.inputs->data[0] = 0;
    node.outputs = TfLiteIntArrayCreate(1);
    node.outputs->data[0] = 1;
    TfLiteRegistration reg = {};
    reg.builtin_code = kTfLiteBuiltinDequantize;
    reg.version = 6;

    auto parser = NewOperationParser(&node, &reg, /*allow_quant_ops=*/true);
    ASSERT_OK(parser->IsSupported(context, &node, &reg));

    ::ml_drift::GraphFloat32 graph;
    absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value;
    absl::flat_hash_map<int, int> quant_conversion_map;
    ObjectReader reader(&graph, context, &node, &tensor_to_value,
                        &quant_conversion_map);
    parser->Parse(&node, &reg, &graph, &reader);

    ASSERT_EQ(graph.nodes().size(), 2);
    EXPECT_EQ(
        ::ml_drift::OperationTypeFromString(graph.nodes()[0]->operation.type),
        ::ml_drift::OperationType::kQuantizeAndDequantize);
    EXPECT_EQ(
        ::ml_drift::OperationTypeFromString(graph.nodes()[1]->operation.type),
        ::ml_drift::OperationType::kCast);
    auto cast_outputs = graph.FindOutputs(graph.nodes()[1]->id);
    ASSERT_EQ(cast_outputs.size(), 1);
    EXPECT_EQ(cast_outputs[0]->tensor.type, ::ml_drift::DataType::kFloat16);

    // Runtime DEQUANTIZE with missing zero_point is rejected.
    auto* qparams = static_cast<TfLiteAffineQuantization*>(
        context->tensors[0].quantization.params);
    TfLiteIntArray* saved_zp = qparams->zero_point;
    qparams->zero_point = nullptr;
    EXPECT_THAT(parser->IsSupported(context, &node, &reg),
                StatusIs(absl::StatusCode::kInvalidArgument));
    qparams->zero_point = saved_zp;

    // Constant non-affine DEQUANTIZE v6 input is rejected.
    int8_t const_data[4] = {1, 2, 3, 4};
    TfLiteBlockwiseQuantizationV2 bw_q = {};
    const TfLiteQuantization saved_quant = context->tensors[0].quantization;
    context->tensors[0].allocation_type = kTfLiteMmapRo;
    context->tensors[0].data.int8 = const_data;
    context->tensors[0].bytes = sizeof(const_data);
    context->tensors[0].quantization = {kTfLiteBlockwiseQuantizationV2, &bw_q};
    EXPECT_THAT(parser->IsSupported(context, &node, &reg),
                StatusIs(absl::StatusCode::kUnimplemented));
    context->tensors[0].quantization = saved_quant;
    context->tensors[0].data.raw = nullptr;

    TfLiteIntArrayFree(node.inputs);
    TfLiteIntArrayFree(node.outputs);
  }

  // QUANTIZE v4 runtime FLOAT16 -> INT8 inserts Cast + QuantizeAndDequantize.
  {
    tflite::Interpreter interpreter;
    ASSERT_EQ(interpreter.AddTensors(2), kTfLiteOk);
    ASSERT_EQ(interpreter.SetInputs({0}), kTfLiteOk);
    ASSERT_EQ(interpreter.SetOutputs({1}), kTfLiteOk);
    ASSERT_EQ(interpreter.SetTensorParametersReadWrite(
                  0, kTfLiteFloat16, "in", {1, 4}, TfLiteQuantization{}),
              kTfLiteOk);
    ASSERT_EQ(interpreter.SetTensorParametersReadWrite(
                  1, kTfLiteInt8, "out", {1, 4}, make_affine_quant(0.25f, 0)),
              kTfLiteOk);
    TfLiteContext* context = interpreter.primary_subgraph().context();

    TfLiteNode node = {};
    node.inputs = TfLiteIntArrayCreate(1);
    node.inputs->data[0] = 0;
    node.outputs = TfLiteIntArrayCreate(1);
    node.outputs->data[0] = 1;
    TfLiteRegistration reg = {};
    reg.builtin_code = kTfLiteBuiltinQuantize;
    reg.version = 4;

    auto parser = NewOperationParser(&node, &reg, /*allow_quant_ops=*/true);
    ASSERT_OK(parser->IsSupported(context, &node, &reg));

    ::ml_drift::GraphFloat32 graph;
    absl::flat_hash_map<int, ::ml_drift::Value*> tensor_to_value;
    absl::flat_hash_map<int, int> quant_conversion_map;
    ObjectReader reader(&graph, context, &node, &tensor_to_value,
                        &quant_conversion_map);
    parser->Parse(&node, &reg, &graph, &reader);

    ASSERT_EQ(graph.nodes().size(), 2);
    EXPECT_EQ(
        ::ml_drift::OperationTypeFromString(graph.nodes()[0]->operation.type),
        ::ml_drift::OperationType::kCast);
    EXPECT_EQ(
        ::ml_drift::OperationTypeFromString(graph.nodes()[1]->operation.type),
        ::ml_drift::OperationType::kQuantizeAndDequantize);
    auto cast_outputs = graph.FindOutputs(graph.nodes()[0]->id);
    ASSERT_EQ(cast_outputs.size(), 1);
    EXPECT_EQ(cast_outputs[0]->tensor.type, ::ml_drift::DataType::kFloat32);

    // Non-affine output is rejected.
    const TfLiteQuantization saved_quant = context->tensors[1].quantization;
    TfLiteBlockwiseQuantizationV2 bw_q = {};
    context->tensors[1].quantization = {kTfLiteBlockwiseQuantizationV2, &bw_q};
    EXPECT_THAT(parser->IsSupported(context, &node, &reg),
                StatusIs(absl::StatusCode::kUnimplemented));

    // Missing zero_point is rejected.
    context->tensors[1].quantization = saved_quant;
    auto* qparams = static_cast<TfLiteAffineQuantization*>(
        context->tensors[1].quantization.params);
    TfLiteIntArray* saved_zp = qparams->zero_point;
    qparams->zero_point = nullptr;
    EXPECT_THAT(parser->IsSupported(context, &node, &reg),
                StatusIs(absl::StatusCode::kInvalidArgument));
    qparams->zero_point = saved_zp;

    TfLiteIntArrayFree(node.inputs);
    TfLiteIntArrayFree(node.outputs);
  }
}

TEST(ModelBuilderTest, BuildModelFp16QuantizedActivationPromotionAndGuards) {
  auto make_affine_quant = [](float scale_val, int zp_val) {
    TfLiteQuantization q = {};
    q.type = kTfLiteAffineQuantization;
    auto* params = static_cast<TfLiteAffineQuantization*>(
        std::calloc(1, sizeof(TfLiteAffineQuantization)));
    params->scale = TfLiteFloatArrayCreate(1);
    params->scale->data[0] = scale_val;
    params->zero_point = TfLiteIntArrayCreate(1);
    params->zero_point->data[0] = zp_val;
    q.params = params;
    return q;
  };

  struct BuiltGraphResult {
    ::ml_drift::GraphFloat32 graph;
    absl::flat_hash_map<int, int> quant_conversion_map;
    SharedConstTensorsMap shared_tensors;
  };

  // Builds QUANTIZE(t0 -> t1) -> FULLY_CONNECTED(t1, t2 -> t3) ->
  // DEQUANTIZE(t3 -> t4) through BuildModel into `out`.
  auto run_fc_build = [&](TfLiteType boundary_type, float act_scale,
                          float weight_scale, bool provide_shared_tensors,
                          const TensorIndexToBufferIdMap* buffer_map,
                          const TensorIndexToExternalBufferIdMap* external_map,
                          BuiltGraphResult& out) -> absl::Status {
    tflite::Interpreter interpreter;
    if (interpreter.AddTensors(5) != kTfLiteOk ||
        interpreter.SetInputs({0}) != kTfLiteOk ||
        interpreter.SetOutputs({4}) != kTfLiteOk ||
        interpreter.SetTensorParametersReadWrite(0, boundary_type, "in", {1, 4},
                                                 TfLiteQuantization{}) !=
            kTfLiteOk ||
        interpreter.SetTensorParametersReadWrite(
            1, kTfLiteInt8, "q_in", {1, 4}, make_affine_quant(act_scale, 0)) !=
            kTfLiteOk ||
        interpreter.SetTensorParametersReadWrite(
            2, kTfLiteInt8, "w", {4, 4}, make_affine_quant(weight_scale, 0)) !=
            kTfLiteOk ||
        interpreter.SetTensorParametersReadWrite(
            3, kTfLiteInt8, "q_out", {1, 4}, make_affine_quant(act_scale, 0)) !=
            kTfLiteOk ||
        interpreter.SetTensorParametersReadWrite(
            4, boundary_type, "out", {1, 4}, TfLiteQuantization{}) !=
            kTfLiteOk) {
      return absl::InternalError("Failed to set up the TFLite interpreter.");
    }

    TfLiteNode nodes[3] = {};
    TfLiteRegistration regs[3] = {};
    TfLiteFullyConnectedParams fc_params = {};
    fc_params.activation = kTfLiteActNone;

    nodes[0].inputs = TfLiteIntArrayCreate(1);
    nodes[0].inputs->data[0] = 0;
    nodes[0].outputs = TfLiteIntArrayCreate(1);
    nodes[0].outputs->data[0] = 1;
    regs[0].builtin_code = kTfLiteBuiltinQuantize;
    regs[0].version = 4;

    nodes[1].inputs = TfLiteIntArrayCreate(2);
    nodes[1].inputs->data[0] = 1;
    nodes[1].inputs->data[1] = 2;
    nodes[1].outputs = TfLiteIntArrayCreate(1);
    nodes[1].outputs->data[0] = 3;
    nodes[1].builtin_data = &fc_params;
    regs[1].builtin_code = kTfLiteBuiltinFullyConnected;
    regs[1].version = 9;

    nodes[2].inputs = TfLiteIntArrayCreate(1);
    nodes[2].inputs->data[0] = 3;
    nodes[2].outputs = TfLiteIntArrayCreate(1);
    nodes[2].outputs->data[0] = 4;
    regs[2].builtin_code = kTfLiteBuiltinDequantize;
    regs[2].version = 6;

    struct NodeTable {
      TfLiteNode* nodes;
      TfLiteRegistration* regs;
    } table = {nodes, regs};

    TfLiteContext* context = interpreter.primary_subgraph().context();
    TfLiteContext ctx_copy = *context;
    // Redirect GetNodeAndRegistration via a thread-local pointer so ctx_copy's
    // impl_ stays valid for Subgraph::AddTensors inside ReadNonConstantTensor.
    static thread_local NodeTable* current_table = nullptr;
    current_table = &table;
    ctx_copy.GetNodeAndRegistration = [](TfLiteContext*, int node_index,
                                         TfLiteNode** node,
                                         TfLiteRegistration** reg) {
      *node = &current_table->nodes[node_index];
      *reg = &current_table->regs[node_index];
      return kTfLiteOk;
    };

    TfLiteDelegateParams params = {};
    params.nodes_to_replace = TfLiteIntArrayCreate(3);
    params.nodes_to_replace->data[0] = 0;
    params.nodes_to_replace->data[1] = 1;
    params.nodes_to_replace->data[2] = 2;
    params.input_tensors = TfLiteIntArrayCreate(1);
    params.input_tensors->data[0] = 0;
    params.output_tensors = TfLiteIntArrayCreate(1);
    params.output_tensors->data[0] = 4;

    const absl::Status status =
        BuildModel(&ctx_copy, &params, /*options=*/{}, &out.graph,
                   &out.quant_conversion_map,
                   provide_shared_tensors ? &out.shared_tensors : nullptr,
                   buffer_map, external_map);
    current_table = nullptr;

    TfLiteIntArrayFree(params.nodes_to_replace);
    TfLiteIntArrayFree(params.input_tensors);
    TfLiteIntArrayFree(params.output_tensors);
    for (int i = 0; i < 3; ++i) {
      TfLiteIntArrayFree(nodes[i].inputs);
      TfLiteIntArrayFree(nodes[i].outputs);
    }
    return status;
  };

  // 1. Shared buffer map only (with shared_tensors != nullptr): non-const INT8
  // weight is treated as shared, so activations promote to FP16 with no kCast.
  {
    BuiltGraphResult res;
    TensorIndexToBufferIdMap buffer_map = {{2, 100}};
    ASSERT_OK(run_fc_build(kTfLiteFloat16, /*act_scale=*/0.05f,
                           /*weight_scale=*/0.00001f,
                           /*provide_shared_tensors=*/true, &buffer_map,
                           /*external_map=*/nullptr, res));
    for (const ::ml_drift::Node* node : res.graph.nodes()) {
      EXPECT_NE(::ml_drift::OperationTypeFromString(node->operation.type),
                ::ml_drift::OperationType::kCast);
    }
    int fp16_quant_values = 0;
    for (const ::ml_drift::Value* val : res.graph.values()) {
      if (val->quant_params.has_value()) {
        EXPECT_EQ(val->tensor.type, ::ml_drift::DataType::kFloat16);
        ++fp16_quant_values;
      }
    }
    EXPECT_EQ(fp16_quant_values, 2);
  }

  // 2. External buffer map only (with shared_tensors != nullptr): activations
  // promote to FP16 with no kCast.
  {
    BuiltGraphResult res;
    TensorIndexToExternalBufferIdMap external_map = {{2, 200}};
    ASSERT_OK(run_fc_build(kTfLiteFloat16, /*act_scale=*/0.05f,
                           /*weight_scale=*/0.00001f,
                           /*provide_shared_tensors=*/true,
                           /*buffer_map=*/nullptr, &external_map, res));
    for (const ::ml_drift::Node* node : res.graph.nodes()) {
      EXPECT_NE(::ml_drift::OperationTypeFromString(node->operation.type),
                ::ml_drift::OperationType::kCast);
    }
    int fp16_quant_values = 0;
    for (const ::ml_drift::Value* val : res.graph.values()) {
      if (val->quant_params.has_value()) {
        EXPECT_EQ(val->tensor.type, ::ml_drift::DataType::kFloat16);
        ++fp16_quant_values;
      }
    }
    EXPECT_EQ(fp16_quant_values, 2);
  }

  // 3. shared_tensors == nullptr disables sharing (matching
  // ObjectReader::SharingEnabled()), so the tiny-scale non-const weight falls
  // back to runtime and taints activations to DataType::kFloat32.
  {
    BuiltGraphResult res;
    TensorIndexToBufferIdMap buffer_map = {{2, 100}};
    ASSERT_OK(run_fc_build(kTfLiteFloat16, /*act_scale=*/0.05f,
                           /*weight_scale=*/0.00001f,
                           /*provide_shared_tensors=*/false, &buffer_map,
                           /*external_map=*/nullptr, res));
    int fp32_quant_values = 0;
    for (const ::ml_drift::Value* val : res.graph.values()) {
      if (val->quant_params.has_value()) {
        EXPECT_EQ(val->tensor.type, ::ml_drift::DataType::kFloat32);
        ++fp32_quant_values;
      }
    }
    EXPECT_EQ(fp32_quant_values, 3);
  }

  // 4. FP32 boundary falls back to DataType::kFloat32.
  {
    BuiltGraphResult res;
    TensorIndexToBufferIdMap buffer_map = {{2, 100}};
    ASSERT_OK(run_fc_build(kTfLiteFloat32, /*act_scale=*/0.05f,
                           /*weight_scale=*/0.00001f,
                           /*provide_shared_tensors=*/true, &buffer_map,
                           /*external_map=*/nullptr, res));
    int fp32_quant_values = 0;
    for (const ::ml_drift::Value* val : res.graph.values()) {
      if (val->quant_params.has_value()) {
        EXPECT_EQ(val->tensor.type, ::ml_drift::DataType::kFloat32);
        ++fp32_quant_values;
      }
    }
    EXPECT_EQ(fp32_quant_values, 2);
  }
}

}  // namespace
}  // namespace litert::ml_drift
