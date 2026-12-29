// Copyright 2026 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "litert/vendors/nvidia/dispatch/decode_slot_bindings.h"

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "litert/c/litert_common.h"

namespace litert::nvidia {
namespace {

using ::testing::HasSubstr;

// Addresses are only compared, never read.
void* Address(uintptr_t value) { return reinterpret_cast<void*>(value); }

DecodeSlotIo Cuda(uintptr_t address, size_t bytes) {
  return DecodeSlotIo{Address(address), bytes, /*direct_cuda=*/true};
}

// A decode step of slot `slot`: a token input, a cache input, the logits and
// the cache written in place, at addresses no other slot has.
struct Step {
  std::vector<DecodeSlotIo> inputs;
  std::vector<DecodeSlotIo> outputs;
  // The cache is TensorRT's own in-place update of input 1.
  std::vector<int> aliased = {-1, 1};
  std::vector<int> in_place = {-1, -1};
};

Step StepOfSlot(int slot) {
  const uintptr_t base = 0x100000 * (slot + 1);
  Step step;
  step.inputs = {Cuda(base, 256), Cuda(base + 0x1000, 4096)};
  step.outputs = {Cuda(base + 0x8000, 1024), Cuda(base + 0x1000, 4096)};
  return step;
}

// The same step with the cache a CUDA plugin writes in place of input 1
// (the compiler's mark, no alias of the engine's).
Step PluginStepOfSlot(int slot) {
  Step step = StepOfSlot(slot);
  step.aliased = {-1, -1};
  step.in_place = {-1, 1};
  return step;
}

DecodeSlotStatus Check(const Step& step) {
  return CheckDecodeSlotIo(step.inputs, step.outputs, step.aliased,
                           step.in_place);
}

DecodeSlotBinding BindingOfSlot(int slot) {
  const Step step = StepOfSlot(slot);
  return MakeDecodeSlotBinding(step.inputs, step.outputs);
}

TEST(CheckDecodeSlotIoTest, TakesDeviceBuffersWithACacheTheEngineUpdates) {
  const DecodeSlotStatus status = Check(StepOfSlot(0));
  EXPECT_TRUE(status.ok()) << status.message;
}

TEST(CheckDecodeSlotIoTest, TakesACacheAPluginWritesInPlace) {
  const DecodeSlotStatus status = Check(PluginStepOfSlot(0));
  EXPECT_TRUE(status.ok()) << status.message;
}

TEST(CheckDecodeSlotIoTest, TakesAStepWithoutCaches) {
  const DecodeSlotStatus status =
      CheckDecodeSlotIo({Cuda(0x1000, 64)}, {Cuda(0x2000, 64)},
                        /*aliased_input_of_output=*/{},
                        /*in_place_input_of_output=*/{});
  EXPECT_TRUE(status.ok()) << status.message;
}

TEST(CheckDecodeSlotIoTest, TakesFp32OutputsInBuffersOfTheirOwn) {
  Step step = StepOfSlot(0);
  step.outputs[0].float32 = true;
  const DecodeSlotStatus status = Check(step);
  EXPECT_TRUE(status.ok()) << status.message;
}

TEST(CheckDecodeSlotIoTest, RefusesAHostInput) {
  Step step = StepOfSlot(0);
  step.inputs[0].direct_cuda = false;
  const DecodeSlotStatus status = Check(step);
  EXPECT_EQ(status.status, kLiteRtStatusErrorUnsupported);
  EXPECT_THAT(status.message, HasSubstr("input 0 is not a CUDA tensor buffer"));
}

TEST(CheckDecodeSlotIoTest, RefusesAnInputWithoutADeviceAddress) {
  Step step = StepOfSlot(0);
  step.inputs[1].device = nullptr;
  const DecodeSlotStatus status = Check(step);
  EXPECT_EQ(status.status, kLiteRtStatusErrorUnsupported);
  EXPECT_THAT(status.message, HasSubstr("input 1"));
}

TEST(CheckDecodeSlotIoTest, RefusesAnEmptyInput) {
  Step step = StepOfSlot(0);
  step.inputs[0].bytes = 0;
  EXPECT_EQ(Check(step).status, kLiteRtStatusErrorUnsupported);
}

TEST(CheckDecodeSlotIoTest, RefusesAHostOutput) {
  Step step = StepOfSlot(0);
  step.outputs[0].direct_cuda = false;
  const DecodeSlotStatus status = Check(step);
  EXPECT_EQ(status.status, kLiteRtStatusErrorUnsupported);
  EXPECT_THAT(status.message,
              HasSubstr("output 0 is not a CUDA tensor buffer"));
}

TEST(CheckDecodeSlotIoTest, RefusesAnEnginesCacheInABufferOfItsOwn) {
  Step step = StepOfSlot(0);
  step.outputs[1].device = Address(0x900000);
  const DecodeSlotStatus status = Check(step);
  EXPECT_EQ(status.status, kLiteRtStatusErrorUnsupported);
  EXPECT_THAT(status.message, HasSubstr("cache updated in place of input 1"));
}

TEST(CheckDecodeSlotIoTest, RefusesAnAliasOfAnInputThatDoesNotExist) {
  Step step = StepOfSlot(0);
  step.aliased = {-1, 7};
  EXPECT_EQ(Check(step).status, kLiteRtStatusErrorUnsupported);
}

TEST(CheckDecodeSlotIoTest, RefusesAnEnginesCacheInPartOfItsInputsBuffer) {
  Step step = StepOfSlot(0);
  step.outputs[1].bytes = 2048;
  const DecodeSlotStatus status = Check(step);
  EXPECT_EQ(status.status, kLiteRtStatusErrorUnsupported);
  EXPECT_THAT(status.message, HasSubstr("cache updated in place of input 1"));
}

TEST(CheckDecodeSlotIoTest, RefusesAnEnginesCacheLargerThanItsInput) {
  Step step = StepOfSlot(0);
  step.outputs[1].bytes = 8192;
  const DecodeSlotStatus status = Check(step);
  EXPECT_EQ(status.status, kLiteRtStatusErrorUnsupported);
  EXPECT_THAT(status.message, HasSubstr("cache updated in place of input 1"));
}

TEST(CheckDecodeSlotIoTest, RefusesAnEnginesCacheAThirdInputLiesIn) {
  Step step = StepOfSlot(0);
  step.inputs.push_back(Cuda(0x100000 + 0x1800, 16));
  const DecodeSlotStatus status = Check(step);
  EXPECT_EQ(status.status, kLiteRtStatusErrorUnsupported);
  EXPECT_THAT(status.message, HasSubstr("cache updated in place of input 1"));
}

TEST(CheckDecodeSlotIoTest, RefusesAnEnginesCacheInAnotherInputsBuffer) {
  // The alias is of input 1; the output is bound to input 0's buffer.
  Step step = StepOfSlot(0);
  step.outputs[1] = Cuda(0x100000, 256);
  const DecodeSlotStatus status = Check(step);
  EXPECT_EQ(status.status, kLiteRtStatusErrorUnsupported);
  EXPECT_THAT(status.message, HasSubstr("cache updated in place of input 1"));
}

TEST(CheckDecodeSlotIoTest, TakesAnInputTouchingAnEnginesCache) {
  // Right behind the cache, not in it.
  Step step = StepOfSlot(0);
  step.inputs.push_back(Cuda(0x100000 + 0x2000, 16));
  const DecodeSlotStatus status = Check(step);
  EXPECT_TRUE(status.ok()) << status.message;
}

TEST(CheckDecodeSlotIoTest, TakesAPluginsCacheInABufferOfItsOwn) {
  // Not in place: the plugin writes the buffer the output has, and an
  // invocation binds it as it is.
  Step step = PluginStepOfSlot(0);
  step.outputs[1].device = Address(0x900000);
  const DecodeSlotStatus status = Check(step);
  EXPECT_TRUE(status.ok()) << status.message;
}

TEST(CheckDecodeSlotIoTest, RefusesAnFp32StateRewrittenInPlace) {
  // A recurrent state: the plugin's in-place update of its input, FP32.
  Step step = PluginStepOfSlot(0);
  step.outputs[1].float32 = true;
  const DecodeSlotStatus status = Check(step);
  EXPECT_EQ(status.status, kLiteRtStatusErrorUnsupported);
  EXPECT_THAT(
      status.message,
      HasSubstr("output 1 is an FP32 state rewritten in place of input 1"));
}

TEST(CheckDecodeSlotIoTest, RefusesAnOutputInAnInputsBufferWithoutAMark) {
  // Neither the engine nor the compiler says the output is written in place:
  // an invocation would stage it.
  Step step = StepOfSlot(0);
  step.aliased = {-1, -1};
  const DecodeSlotStatus status = Check(step);
  EXPECT_EQ(status.status, kLiteRtStatusErrorUnsupported);
  EXPECT_THAT(status.message,
              HasSubstr("output 1 shares memory with an input"));
}

TEST(CheckDecodeSlotIoTest, RefusesAMarkedOutputInPartOfItsInputsBuffer) {
  Step step = PluginStepOfSlot(0);
  step.outputs[1].bytes = 2048;
  const DecodeSlotStatus status = Check(step);
  EXPECT_EQ(status.status, kLiteRtStatusErrorUnsupported);
  EXPECT_THAT(status.message,
              HasSubstr("output 1 shares memory with an input"));
}

TEST(CheckDecodeSlotIoTest, RefusesAMarkedOutputInAnotherInputsBuffer) {
  // Marked as the update of input 1, bound to input 0's buffer.
  Step step = PluginStepOfSlot(0);
  step.outputs[1] = Cuda(0x100000, 256);
  const DecodeSlotStatus status = Check(step);
  EXPECT_EQ(status.status, kLiteRtStatusErrorUnsupported);
  EXPECT_THAT(status.message,
              HasSubstr("output 1 shares memory with an input"));
}

TEST(CheckDecodeSlotIoTest, RefusesAnInPlaceCacheAThirdInputLiesIn) {
  Step step = PluginStepOfSlot(0);
  step.inputs.push_back(Cuda(0x100000 + 0x1800, 16));
  const DecodeSlotStatus status = Check(step);
  EXPECT_EQ(status.status, kLiteRtStatusErrorUnsupported);
  EXPECT_THAT(status.message,
              HasSubstr("output 1 shares memory with an input"));
}

TEST(CheckDecodeSlotIoTest, RefusesAnOutputInsideAnotherInput) {
  // The logits lie in the middle of the token input's range.
  Step step = StepOfSlot(0);
  step.inputs[0] = Cuda(0x100000, 0x800);
  step.outputs[0] = Cuda(0x100400, 1024);
  const DecodeSlotStatus status = Check(step);
  EXPECT_EQ(status.status, kLiteRtStatusErrorUnsupported);
  EXPECT_THAT(status.message,
              HasSubstr("output 0 shares memory with an input"));
}

TEST(CheckDecodeSlotIoTest, RefusesTwoOutputsInOneBuffer) {
  Step step = StepOfSlot(0);
  step.inputs = {Cuda(0x100000, 256)};
  step.outputs = {Cuda(0x200000, 1024), Cuda(0x200200, 1024)};
  step.aliased = {-1, -1};
  const DecodeSlotStatus status = Check(step);
  EXPECT_EQ(status.status, kLiteRtStatusErrorUnsupported);
  EXPECT_THAT(status.message,
              HasSubstr("output 1 shares memory with output 0"));
}

TEST(CheckDecodeSlotIoTest, RefusesTwoOutputsOnOneInPlaceCache) {
  // Two outputs marked as updates of the one cache input.
  Step step = PluginStepOfSlot(0);
  step.outputs.push_back(step.outputs[1]);
  step.in_place = {-1, 1, 1};
  const DecodeSlotStatus status = Check(step);
  EXPECT_EQ(status.status, kLiteRtStatusErrorUnsupported);
  EXPECT_THAT(status.message,
              HasSubstr("output 2 shares memory with output 1"));
}

TEST(CheckDecodeSlotIoTest, TakesBuffersThatTouchWithoutOverlapping) {
  const DecodeSlotStatus status = CheckDecodeSlotIo(
      {Cuda(0x1000, 0x1000)}, {Cuda(0x2000, 0x1000)}, {-1}, {-1});
  EXPECT_TRUE(status.ok()) << status.message;
}

TEST(CheckDecodeSlotIoTest, AMissingMarkIsNoMark) {
  // Shorter alias and mark lists than outputs: the outputs past them have
  // neither.
  Step step = StepOfSlot(0);
  step.aliased = {};
  step.in_place = {};
  step.outputs[1] = Cuda(0x900000, 4096);
  const DecodeSlotStatus status = Check(step);
  EXPECT_TRUE(status.ok()) << status.message;
}

TEST(MakeDecodeSlotBindingTest, KeepsAddressesAndSizesInOrder) {
  const Step step = StepOfSlot(2);
  const DecodeSlotBinding binding =
      MakeDecodeSlotBinding(step.inputs, step.outputs);
  ASSERT_EQ(binding.inputs.size(), 2);
  ASSERT_EQ(binding.outputs.size(), 2);
  EXPECT_EQ(binding.inputs[0], step.inputs[0].device);
  EXPECT_EQ(binding.inputs[1], step.inputs[1].device);
  EXPECT_EQ(binding.outputs[0], step.outputs[0].device);
  EXPECT_EQ(binding.outputs[1], step.outputs[1].device);
  EXPECT_EQ(binding.input_bytes, (std::vector<size_t>{256, 4096}));
  EXPECT_EQ(binding.output_bytes, (std::vector<size_t>{1024, 4096}));
}

TEST(DecodeSlotBindingsTest, NothingIsBoundAtFirst) {
  DecodeSlotBindings bindings;
  EXPECT_EQ(bindings.bound_count(), 0);
  for (int32_t slot = 0; slot < kMaxDecodeSlots; ++slot) {
    EXPECT_FALSE(bindings.bound(slot));
    EXPECT_EQ(bindings.binding(slot), nullptr);
  }
}

TEST(DecodeSlotBindingsTest, SlotNumbersAreZeroToSeven) {
  EXPECT_FALSE(DecodeSlotBindings::ValidSlot(-1));
  EXPECT_TRUE(DecodeSlotBindings::ValidSlot(0));
  EXPECT_TRUE(DecodeSlotBindings::ValidSlot(7));
  EXPECT_FALSE(DecodeSlotBindings::ValidSlot(8));

  DecodeSlotBindings bindings;
  EXPECT_EQ(bindings.Arm(-1).status, kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(bindings.Arm(8).status, kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(bindings.Bind(8, BindingOfSlot(0)).status,
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(bindings.Outcome(8).status, kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(bindings.Refuse(-1, {kLiteRtStatusErrorUnsupported, "no"}).status,
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_FALSE(bindings.bound(8));
  EXPECT_FALSE(bindings.bound(-1));
  EXPECT_EQ(bindings.binding(8), nullptr);
}

TEST(DecodeSlotBindingsTest, OutcomeOfASlotThatWasNotArmed) {
  DecodeSlotBindings bindings;
  const DecodeSlotStatus outcome = bindings.Outcome(3);
  EXPECT_EQ(outcome.status, kLiteRtStatusErrorFailedPrecondition);
  EXPECT_THAT(outcome.message, HasSubstr("slot 3 was not armed"));
}

TEST(DecodeSlotBindingsTest, OutcomeOfAnArmedSlotNoInvocationCameFor) {
  DecodeSlotBindings bindings;
  ASSERT_TRUE(bindings.Arm(3).ok());
  const DecodeSlotStatus outcome = bindings.Outcome(3);
  EXPECT_EQ(outcome.status, kLiteRtStatusErrorFailedPrecondition);
  EXPECT_THAT(outcome.message, HasSubstr("invoked no decode step for slot 3"));
  EXPECT_FALSE(bindings.bound(3));
}

TEST(DecodeSlotBindingsTest, ArmThenBindBindsTheSlot) {
  DecodeSlotBindings bindings;
  ASSERT_TRUE(bindings.Arm(2).ok());
  ASSERT_TRUE(bindings.Bind(2, BindingOfSlot(2)).ok());
  EXPECT_TRUE(bindings.Outcome(2).ok());
  EXPECT_TRUE(bindings.bound(2));
  EXPECT_EQ(bindings.bound_count(), 1);
  ASSERT_NE(bindings.binding(2), nullptr);
  EXPECT_EQ(bindings.binding(2)->inputs, BindingOfSlot(2).inputs);
  EXPECT_EQ(bindings.binding(2)->outputs, BindingOfSlot(2).outputs);
  // The other slots are as they were.
  EXPECT_FALSE(bindings.bound(1));
  EXPECT_FALSE(bindings.bound(3));
}

TEST(DecodeSlotBindingsTest, ARefusedAttemptLeavesANewSlotUnbound) {
  DecodeSlotBindings bindings;
  ASSERT_TRUE(bindings.Arm(1).ok());
  const DecodeSlotStatus refused =
      bindings.Refuse(1, {kLiteRtStatusErrorUnsupported, "a host buffer"});
  EXPECT_EQ(refused.status, kLiteRtStatusErrorUnsupported);
  const DecodeSlotStatus outcome = bindings.Outcome(1);
  EXPECT_EQ(outcome.status, kLiteRtStatusErrorUnsupported);
  EXPECT_EQ(outcome.message, "a host buffer");
  EXPECT_FALSE(bindings.bound(1));
  EXPECT_EQ(bindings.binding(1), nullptr);
}

TEST(DecodeSlotBindingsTest, ARefusalIsNeverOk) {
  DecodeSlotBindings bindings;
  ASSERT_TRUE(bindings.Arm(1).ok());
  EXPECT_FALSE(bindings.Refuse(1, DecodeSlotStatus{}).ok());
  EXPECT_FALSE(bindings.Outcome(1).ok());
}

TEST(DecodeSlotBindingsTest, ARefusedAttemptKeepsWhatTheSlotWasBoundTo) {
  DecodeSlotBindings bindings;
  ASSERT_TRUE(bindings.Arm(1).ok());
  ASSERT_TRUE(bindings.Bind(1, BindingOfSlot(1)).ok());
  ASSERT_TRUE(bindings.Arm(1).ok());
  bindings.Refuse(1, {kLiteRtStatusErrorUnsupported, "a host buffer"});
  EXPECT_EQ(bindings.Outcome(1).status, kLiteRtStatusErrorUnsupported);
  EXPECT_TRUE(bindings.bound(1));
  ASSERT_NE(bindings.binding(1), nullptr);
  EXPECT_EQ(bindings.binding(1)->inputs, BindingOfSlot(1).inputs);
  const int32_t ids[] = {1};
  EXPECT_TRUE(bindings.CheckStep(ids, 1).ok());
}

TEST(DecodeSlotBindingsTest, ArmingAgainForgetsTheEarlierOutcome) {
  DecodeSlotBindings bindings;
  ASSERT_TRUE(bindings.Arm(1).ok());
  ASSERT_TRUE(bindings.Bind(1, BindingOfSlot(1)).ok());
  ASSERT_TRUE(bindings.Outcome(1).ok());
  // Armed again, and no invocation came: the slot stays bound, the attempt
  // did not bind it.
  ASSERT_TRUE(bindings.Arm(1).ok());
  EXPECT_EQ(bindings.Outcome(1).status, kLiteRtStatusErrorFailedPrecondition);
  EXPECT_TRUE(bindings.bound(1));

  ASSERT_TRUE(bindings.Arm(1).ok());
  bindings.Refuse(1, {kLiteRtStatusErrorUnsupported, "no"});
  ASSERT_TRUE(bindings.Arm(1).ok());
  EXPECT_EQ(bindings.Outcome(1).status, kLiteRtStatusErrorFailedPrecondition);
}

TEST(DecodeSlotBindingsTest, BindingAgainReplacesTheBuffers) {
  DecodeSlotBindings bindings;
  ASSERT_TRUE(bindings.Arm(0).ok());
  ASSERT_TRUE(bindings.Bind(0, BindingOfSlot(0)).ok());
  // After a restore the slot's cache is another buffer.
  DecodeSlotBinding replaced = BindingOfSlot(0);
  replaced.inputs[1] = replaced.outputs[1] = Address(0x7000000);
  ASSERT_TRUE(bindings.Arm(0).ok());
  ASSERT_TRUE(bindings.Bind(0, replaced).ok());
  EXPECT_TRUE(bindings.Outcome(0).ok());
  ASSERT_NE(bindings.binding(0), nullptr);
  EXPECT_EQ(bindings.binding(0)->inputs[1], Address(0x7000000));
  EXPECT_EQ(bindings.binding(0)->outputs[1], Address(0x7000000));
  EXPECT_EQ(bindings.bound_count(), 1);
}

TEST(DecodeSlotBindingsTest, BindingTheSameBuffersAgainIsNoConflict) {
  DecodeSlotBindings bindings;
  ASSERT_TRUE(bindings.Bind(0, BindingOfSlot(0)).ok());
  ASSERT_TRUE(bindings.Bind(1, BindingOfSlot(1)).ok());
  EXPECT_TRUE(bindings.Bind(0, BindingOfSlot(0)).ok());
  EXPECT_TRUE(bindings.Bind(1, BindingOfSlot(1)).ok());
  EXPECT_EQ(bindings.bound_count(), 2);
}

TEST(DecodeSlotBindingsTest, RefusesABindingWithoutSizes) {
  DecodeSlotBindings bindings;
  DecodeSlotBinding binding = BindingOfSlot(0);
  binding.output_bytes.pop_back();
  ASSERT_TRUE(bindings.Arm(0).ok());
  EXPECT_EQ(bindings.Bind(0, binding).status,
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(bindings.Outcome(0).status, kLiteRtStatusErrorInvalidArgument);
  EXPECT_FALSE(bindings.bound(0));
}

TEST(DecodeSlotBindingsTest, RefusesASlotWritingAnotherSlotsOutput) {
  DecodeSlotBindings bindings;
  ASSERT_TRUE(bindings.Bind(0, BindingOfSlot(0)).ok());
  // Slot 1's logits are slot 0's.
  DecodeSlotBinding shared = BindingOfSlot(1);
  shared.outputs[0] = BindingOfSlot(0).outputs[0];
  ASSERT_TRUE(bindings.Arm(1).ok());
  const DecodeSlotStatus status = bindings.Bind(1, shared);
  EXPECT_EQ(status.status, kLiteRtStatusErrorUnsupported);
  EXPECT_THAT(status.message, HasSubstr("slot 1 shares memory"));
  EXPECT_THAT(status.message, HasSubstr("with slot 0"));
  EXPECT_EQ(bindings.Outcome(1).status, kLiteRtStatusErrorUnsupported);
  EXPECT_FALSE(bindings.bound(1));
  EXPECT_TRUE(bindings.bound(0));
}

TEST(DecodeSlotBindingsTest, RefusesASlotWritingAnotherSlotsInput) {
  DecodeSlotBindings bindings;
  ASSERT_TRUE(bindings.Bind(0, BindingOfSlot(0)).ok());
  // Slot 1's logits overlap slot 0's token input.
  DecodeSlotBinding shared = BindingOfSlot(1);
  shared.outputs[0] =
      Address(reinterpret_cast<uintptr_t>(BindingOfSlot(0).inputs[0]) + 16);
  EXPECT_EQ(bindings.Bind(1, shared).status, kLiteRtStatusErrorUnsupported);
  EXPECT_FALSE(bindings.bound(1));
}

TEST(DecodeSlotBindingsTest, RefusesASlotReadingWhatAnotherSlotWrites) {
  DecodeSlotBindings bindings;
  ASSERT_TRUE(bindings.Bind(0, BindingOfSlot(0)).ok());
  // Slot 1's token input is slot 0's logits.
  DecodeSlotBinding shared = BindingOfSlot(1);
  shared.inputs[0] = BindingOfSlot(0).outputs[0];
  EXPECT_EQ(bindings.Bind(1, shared).status, kLiteRtStatusErrorUnsupported);
  EXPECT_FALSE(bindings.bound(1));
}

TEST(DecodeSlotBindingsTest, RefusesTwoSlotsOnOneCache) {
  DecodeSlotBindings bindings;
  ASSERT_TRUE(bindings.Bind(0, BindingOfSlot(0)).ok());
  DecodeSlotBinding shared = BindingOfSlot(1);
  shared.inputs[1] = shared.outputs[1] = BindingOfSlot(0).inputs[1];
  EXPECT_EQ(bindings.Bind(1, shared).status, kLiteRtStatusErrorUnsupported);
}

TEST(DecodeSlotBindingsTest, SlotsMayShareAnInputThatNoSlotWrites) {
  DecodeSlotBindings bindings;
  ASSERT_TRUE(bindings.Bind(0, BindingOfSlot(0)).ok());
  DecodeSlotBinding shared = BindingOfSlot(1);
  shared.inputs[0] = BindingOfSlot(0).inputs[0];
  EXPECT_TRUE(bindings.Bind(1, shared).ok());
  EXPECT_EQ(bindings.bound_count(), 2);
}

TEST(DecodeSlotBindingsTest, ARefusedRebindKeepsTheOldBuffersForSteps) {
  DecodeSlotBindings bindings;
  ASSERT_TRUE(bindings.Bind(0, BindingOfSlot(0)).ok());
  ASSERT_TRUE(bindings.Bind(1, BindingOfSlot(1)).ok());
  DecodeSlotBinding shared = BindingOfSlot(1);
  shared.outputs[0] = BindingOfSlot(0).outputs[0];
  ASSERT_FALSE(bindings.Bind(1, shared).ok());
  ASSERT_NE(bindings.binding(1), nullptr);
  EXPECT_EQ(bindings.binding(1)->outputs[0], BindingOfSlot(1).outputs[0]);
}

TEST(DecodeSlotBindingsTest, CheckBindChangesNothing) {
  DecodeSlotBindings bindings;
  ASSERT_TRUE(bindings.Arm(0).ok());
  EXPECT_TRUE(bindings.CheckBind(0, BindingOfSlot(0)).ok());
  // Still armed and not bound: the check is no attempt.
  EXPECT_FALSE(bindings.bound(0));
  EXPECT_EQ(bindings.Outcome(0).status, kLiteRtStatusErrorFailedPrecondition);

  ASSERT_TRUE(bindings.Bind(0, BindingOfSlot(0)).ok());
  DecodeSlotBinding shared = BindingOfSlot(1);
  shared.outputs[0] = BindingOfSlot(0).outputs[0];
  ASSERT_TRUE(bindings.Arm(1).ok());
  const DecodeSlotStatus status = bindings.CheckBind(1, shared);
  EXPECT_EQ(status.status, kLiteRtStatusErrorUnsupported);
  EXPECT_THAT(status.message, HasSubstr("with slot 0"));
  // A refused check leaves the attempt armed: nothing was refused yet.
  EXPECT_EQ(bindings.Outcome(1).status, kLiteRtStatusErrorFailedPrecondition);
  EXPECT_THAT(bindings.Outcome(1).message, HasSubstr("invoked no decode step"));
  EXPECT_EQ(bindings.CheckBind(8, BindingOfSlot(0)).status,
            kLiteRtStatusErrorInvalidArgument);
}

TEST(DecodeSlotBindingsTest, CheckBindDoesNotCountTheSlotsOwnBuffers) {
  DecodeSlotBindings bindings;
  ASSERT_TRUE(bindings.Bind(0, BindingOfSlot(0)).ok());
  EXPECT_TRUE(bindings.CheckBind(0, BindingOfSlot(0)).ok());
}

TEST(DecodeSlotBindingsTest, EverySlotCanBeBound) {
  DecodeSlotBindings bindings;
  for (int32_t slot = 0; slot < kMaxDecodeSlots; ++slot) {
    ASSERT_TRUE(bindings.Arm(slot).ok());
    ASSERT_TRUE(bindings.Bind(slot, BindingOfSlot(slot)).ok()) << slot;
  }
  EXPECT_EQ(bindings.bound_count(), kMaxDecodeSlots);
  const int32_t all[] = {0, 1, 2, 3, 4, 5, 6, 7};
  EXPECT_TRUE(bindings.CheckStep(all, kMaxDecodeSlots).ok());
}

class CheckStepTest : public ::testing::Test {
 protected:
  void SetUp() override {
    for (int32_t slot : {0, 2, 3, 5}) {
      ASSERT_TRUE(bindings_.Bind(slot, BindingOfSlot(slot)).ok());
    }
  }

  DecodeSlotBindings bindings_;
};

TEST_F(CheckStepTest, TakesOneSlot) {
  const int32_t ids[] = {3};
  EXPECT_TRUE(bindings_.CheckStep(ids, 1).ok());
}

TEST_F(CheckStepTest, TakesAscendingBoundSlots) {
  const int32_t ids[] = {0, 2, 3, 5};
  EXPECT_TRUE(bindings_.CheckStep(ids, 4).ok());
  const int32_t some[] = {2, 5};
  EXPECT_TRUE(bindings_.CheckStep(some, 2).ok());
}

TEST_F(CheckStepTest, RefusesNoSlots) {
  const int32_t ids[] = {0};
  EXPECT_EQ(bindings_.CheckStep(ids, 0).status,
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(bindings_.CheckStep(ids, -1).status,
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(bindings_.CheckStep(nullptr, 1).status,
            kLiteRtStatusErrorInvalidArgument);
}

TEST_F(CheckStepTest, RefusesMoreSlotsThanThereAre) {
  const int32_t ids[] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
  EXPECT_EQ(bindings_.CheckStep(ids, 9).status,
            kLiteRtStatusErrorInvalidArgument);
}

TEST_F(CheckStepTest, RefusesASlotNumberOutOfRange) {
  const int32_t high[] = {0, 8};
  EXPECT_EQ(bindings_.CheckStep(high, 2).status,
            kLiteRtStatusErrorInvalidArgument);
  const int32_t low[] = {-1, 0};
  EXPECT_EQ(bindings_.CheckStep(low, 2).status,
            kLiteRtStatusErrorInvalidArgument);
}

TEST_F(CheckStepTest, RefusesASlotNamedTwice) {
  const int32_t ids[] = {2, 2};
  const DecodeSlotStatus status = bindings_.CheckStep(ids, 2);
  EXPECT_EQ(status.status, kLiteRtStatusErrorInvalidArgument);
  EXPECT_THAT(status.message, HasSubstr("not ascending"));
}

TEST_F(CheckStepTest, RefusesDescendingSlots) {
  const int32_t ids[] = {3, 2};
  EXPECT_EQ(bindings_.CheckStep(ids, 2).status,
            kLiteRtStatusErrorInvalidArgument);
}

TEST_F(CheckStepTest, RefusesASlotThatIsNotBound) {
  const int32_t ids[] = {0, 1, 2};
  const DecodeSlotStatus status = bindings_.CheckStep(ids, 3);
  EXPECT_EQ(status.status, kLiteRtStatusErrorFailedPrecondition);
  EXPECT_THAT(status.message, HasSubstr("slot 1 is not bound"));
}

TEST_F(CheckStepTest, AMalformedListIsReportedBeforeAnUnboundSlot) {
  // Slot 1 is not bound and the list is not ascending: the list is what the
  // caller got wrong.
  const int32_t ids[] = {1, 0};
  EXPECT_EQ(bindings_.CheckStep(ids, 2).status,
            kLiteRtStatusErrorInvalidArgument);
}

TEST_F(CheckStepTest, ASlotArmedAndNotBoundIsNotBound) {
  ASSERT_TRUE(bindings_.Arm(1).ok());
  const int32_t ids[] = {1};
  EXPECT_EQ(bindings_.CheckStep(ids, 1).status,
            kLiteRtStatusErrorFailedPrecondition);
}

}  // namespace
}  // namespace litert::nvidia
