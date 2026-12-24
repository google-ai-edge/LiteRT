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

// The plan of an invocation's zero-copy uploads, with a launch that records
// what it is given: no GPU.

#include "litert/vendors/nvidia/dispatch/zero_copy_upload.h"

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

namespace litert::nvidia {
namespace {

// The uploads of every launch, and what the launch answers.
struct Recorder {
  std::vector<std::vector<ZeroCopyUpload>> calls;
  ZeroCopyLaunchResult result = ZeroCopyLaunchResult::kLaunched;
};

struct RecordingLaunch {
  Recorder* recorder;
  ZeroCopyLaunchResult operator()(const ZeroCopyUpload* uploads,
                                  size_t count) const {
    recorder->calls.emplace_back(uploads, uploads + count);
    return recorder->result;
  }
};

using Batch = ZeroCopyUploadBatch<RecordingLaunch>;

// Addresses that are only compared: device memory, host memory, and the
// device's addresses of that host memory, each in a range of its own.
void* Device(size_t offset) {
  return reinterpret_cast<void*>(uintptr_t{0x10000000} + offset);
}
const void* Host(size_t offset) {
  return reinterpret_cast<const void*>(uintptr_t{0x40000000} + offset);
}
const void* Mapped(size_t offset) {
  return reinterpret_cast<const void*>(uintptr_t{0x70000000} + offset);
}

// An upload of `bytes` whose three ranges start at `offset` of theirs.
ZeroCopyUpload Upload(size_t offset, size_t bytes) {
  return ZeroCopyUpload{Device(offset), Mapped(offset), Host(offset), bytes};
}

void ExpectSame(const ZeroCopyUpload& actual, const ZeroCopyUpload& expected) {
  EXPECT_EQ(actual.dst, expected.dst);
  EXPECT_EQ(actual.src_device, expected.src_device);
  EXPECT_EQ(actual.src_host, expected.src_host);
  EXPECT_EQ(actual.bytes, expected.bytes);
}

// H1.
TEST(ZeroCopyUploadTest, IsOnUnlessTheEnvironmentSaysZero) {
  EXPECT_TRUE(ParseZeroCopyUploadEnv(nullptr));
  EXPECT_TRUE(ParseZeroCopyUploadEnv(""));
  EXPECT_TRUE(ParseZeroCopyUploadEnv("1"));
  EXPECT_TRUE(ParseZeroCopyUploadEnv("true"));
  EXPECT_TRUE(ParseZeroCopyUploadEnv("00"));
  EXPECT_FALSE(ParseZeroCopyUploadEnv("0"));
}

// H2.
TEST(ZeroCopyUploadTest, CapsCoverADecodeStepOfTheLargestContext) {
  EXPECT_EQ(kZeroCopyMaxEntryBytes, size_t{262144});
  EXPECT_EQ(kZeroCopyMaxInvocationBytes, size_t{327680});
  EXPECT_EQ(kZeroCopyMaxLaunchEntries, size_t{16});
  EXPECT_FALSE(ZeroCopyMappedHostEligible(0));
  EXPECT_TRUE(ZeroCopyMappedHostEligible(1));
  EXPECT_TRUE(ZeroCopyMappedHostEligible(262144));
  EXPECT_FALSE(ZeroCopyMappedHostEligible(262145));
}

// H14.
TEST(ZeroCopyUploadTest, ResultsWrittenInPlaceAreSmall) {
  EXPECT_EQ(kZeroCopyMaxResultBytes, size_t{16384});
  EXPECT_LE(kZeroCopyMaxResultBytes, kZeroCopyMaxEntryBytes);
  EXPECT_FALSE(ZeroCopyResultEligible(0));
  EXPECT_TRUE(ZeroCopyResultEligible(1));
  EXPECT_TRUE(ZeroCopyResultEligible(4));
  EXPECT_TRUE(ZeroCopyResultEligible(16384));
  EXPECT_FALSE(ZeroCopyResultEligible(16385));
  EXPECT_FALSE(ZeroCopyResultEligible(SIZE_MAX));
}

// H3: a decode step's five inputs (two embeddings, the attention mask, the
// position and the cache parameter) at masks of 2k to 256k tokens.
TEST(ZeroCopyUploadTest, ADecodeStepIsOneLaunchInTheOrderOfItsUploads) {
  for (const size_t mask :
       {size_t{2048}, size_t{65536}, size_t{131072}, size_t{262144}}) {
    SCOPED_TRACE(mask);
    const std::vector<ZeroCopyUpload> step = {
        Upload(0x000000, 8192), Upload(0x100000, 8192), Upload(0x200000, mask),
        Upload(0x300000, 4),    Upload(0x400000, 28),
    };
    const size_t total = 8192 + 8192 + mask + 4 + 28;
    Recorder recorder;
    Batch batch(/*enabled=*/true, RecordingLaunch{&recorder});
    for (const ZeroCopyUpload& upload : step) {
      EXPECT_TRUE(batch.Accepts(upload.bytes));
      EXPECT_TRUE(batch.Add(upload));
    }
    EXPECT_TRUE(recorder.calls.empty());
    EXPECT_EQ(batch.pending(), size_t{5});
    EXPECT_EQ(batch.launches(), size_t{0});

    EXPECT_TRUE(batch.Flush());
    ASSERT_EQ(recorder.calls.size(), size_t{1});
    ASSERT_EQ(recorder.calls[0].size(), step.size());
    for (size_t i = 0; i < step.size(); ++i) {
      SCOPED_TRACE(i);
      ExpectSame(recorder.calls[0][i], step[i]);
    }
    EXPECT_EQ(batch.pending(), size_t{0});
    EXPECT_EQ(batch.launches(), size_t{1});
    EXPECT_EQ(batch.launched_entries(), size_t{5});
    EXPECT_EQ(batch.launched_bytes(), total);
    EXPECT_EQ(batch.copies(), size_t{0});
    EXPECT_FALSE(batch.failed());

    // Nothing is left to launch.
    EXPECT_TRUE(batch.Flush());
    EXPECT_EQ(recorder.calls.size(), size_t{1});
  }
}

// H4.
TEST(ZeroCopyUploadTest, RejectsWhatALaunchCannotTake) {
  {
    Recorder recorder;
    Batch disabled(/*enabled=*/false, RecordingLaunch{&recorder});
    EXPECT_FALSE(disabled.enabled());
    EXPECT_FALSE(disabled.Accepts(4));
    EXPECT_FALSE(disabled.Add(Upload(0, 4)));
    EXPECT_EQ(disabled.pending(), size_t{0});
    EXPECT_TRUE(disabled.Flush());
    EXPECT_TRUE(disabled.FlushOverlapping(Device(0), 4));
    EXPECT_TRUE(recorder.calls.empty());
    EXPECT_FALSE(disabled.failed());
    EXPECT_EQ(disabled.launches(), size_t{0});
    EXPECT_EQ(disabled.copies(), size_t{0});
  }
  Recorder recorder;
  Batch batch(/*enabled=*/true, RecordingLaunch{&recorder});
  EXPECT_TRUE(batch.enabled());

  ZeroCopyUpload null_dst = Upload(0, 4);
  null_dst.dst = nullptr;
  EXPECT_FALSE(batch.Add(null_dst));
  ZeroCopyUpload null_src_device = Upload(0, 4);
  null_src_device.src_device = nullptr;
  EXPECT_FALSE(batch.Add(null_src_device));
  ZeroCopyUpload null_src_host = Upload(0, 4);
  null_src_host.src_host = nullptr;
  EXPECT_FALSE(batch.Add(null_src_host));

  EXPECT_FALSE(batch.Accepts(0));
  EXPECT_FALSE(batch.Add(Upload(0, 0)));
  EXPECT_TRUE(batch.Accepts(262144));
  EXPECT_FALSE(batch.Accepts(262145));
  EXPECT_FALSE(batch.Add(Upload(0, 262145)));

  // A source the device reads at the bytes it writes: its own destination,
  // whole or in part.
  ZeroCopyUpload in_place = Upload(0, 64);
  in_place.src_device = in_place.dst;
  EXPECT_FALSE(batch.Add(in_place));
  ZeroCopyUpload shifted = Upload(0, 64);
  shifted.src_device = Device(63);
  EXPECT_FALSE(batch.Add(shifted));
  // One that ends where the destination starts is no overlap.
  ZeroCopyUpload adjacent = Upload(0x1000, 64);
  adjacent.src_device = Device(0x1000 - 64);
  EXPECT_TRUE(batch.Add(adjacent));
  EXPECT_EQ(batch.pending(), size_t{1});
  EXPECT_TRUE(batch.Flush());
  ASSERT_EQ(recorder.calls.size(), size_t{1});

  // None of the rejections took anything, launched anything or failed.
  EXPECT_EQ(batch.launched_entries(), size_t{1});
  EXPECT_EQ(batch.launched_bytes(), size_t{64});
  EXPECT_EQ(batch.copies(), size_t{0});
  EXPECT_FALSE(batch.failed());
  EXPECT_TRUE(batch.Accepts(262144));
}

// H5.
TEST(ZeroCopyUploadTest, AnInvocationTakesNoMoreThanItsBudget) {
  Recorder recorder;
  Batch batch(/*enabled=*/true, RecordingLaunch{&recorder});
  EXPECT_TRUE(batch.Add(Upload(0x000000, 204800)));
  EXPECT_TRUE(batch.Add(Upload(0x100000, 102400)));
  EXPECT_FALSE(batch.Accepts(102400));
  EXPECT_FALSE(batch.Add(Upload(0x200000, 102400)));
  EXPECT_EQ(batch.pending(), size_t{2});
  EXPECT_TRUE(batch.Accepts(20480));
  EXPECT_FALSE(batch.Accepts(20481));

  // What was launched stays taken.
  EXPECT_TRUE(batch.Flush());
  ASSERT_EQ(recorder.calls.size(), size_t{1});
  EXPECT_EQ(recorder.calls[0].size(), size_t{2});
  EXPECT_EQ(batch.launched_bytes(), size_t{307200});
  EXPECT_TRUE(batch.Accepts(20480));
  EXPECT_FALSE(batch.Accepts(20481));
  EXPECT_FALSE(batch.Add(Upload(0x200000, 20481)));
  EXPECT_TRUE(batch.Add(Upload(0x200000, 20480)));
  EXPECT_FALSE(batch.Accepts(1));
  EXPECT_FALSE(batch.Add(Upload(0x300000, 1)));
  EXPECT_TRUE(batch.Flush());
  EXPECT_EQ(batch.launched_bytes(), size_t{327680});
  EXPECT_EQ(batch.launched_entries(), size_t{3});
  EXPECT_EQ(batch.launches(), size_t{2});
  EXPECT_FALSE(batch.failed());
}

// H6.
TEST(ZeroCopyUploadTest, MoreUploadsThanALaunchHoldsGoInSeveral) {
  Recorder recorder;
  Batch batch(/*enabled=*/true, RecordingLaunch{&recorder});
  for (size_t i = 0; i < 40; ++i) {
    SCOPED_TRACE(i);
    EXPECT_TRUE(batch.Add(Upload(i * 64, 1)));
    // A full launch goes when the next upload comes, not before: with the
    // 17th and the 33rd.
    EXPECT_EQ(recorder.calls.size(), i / 16);
    EXPECT_EQ(batch.pending(), i % 16 + 1);
  }
  EXPECT_EQ(recorder.calls.size(), size_t{2});
  EXPECT_EQ(batch.pending(), size_t{8});
  EXPECT_TRUE(batch.Flush());
  ASSERT_EQ(recorder.calls.size(), size_t{3});
  EXPECT_EQ(recorder.calls[0].size(), size_t{16});
  EXPECT_EQ(recorder.calls[1].size(), size_t{16});
  EXPECT_EQ(recorder.calls[2].size(), size_t{8});
  size_t next = 0;
  for (const auto& call : recorder.calls) {
    for (const ZeroCopyUpload& upload : call) {
      SCOPED_TRACE(next);
      ExpectSame(upload, Upload(next * 64, 1));
      ++next;
    }
  }
  EXPECT_EQ(next, size_t{40});
  EXPECT_EQ(batch.launches(), size_t{3});
  EXPECT_EQ(batch.launched_entries(), size_t{40});
  EXPECT_EQ(batch.launched_bytes(), size_t{40});
  EXPECT_EQ(batch.copies(), size_t{0});
}

// H7: A = [0, 100), B = [50, 150), C = [150, 200), D = [0, 10) of one device
// range, from sources of their own.
TEST(ZeroCopyUploadTest, UploadsToTheSameBytesGoInTheirOrder) {
  const auto upload = [](size_t dst_offset, size_t bytes, size_t src_offset) {
    return ZeroCopyUpload{Device(dst_offset), Mapped(src_offset),
                          Host(src_offset), bytes};
  };
  const ZeroCopyUpload a = upload(0, 100, 0x1000);
  const ZeroCopyUpload b = upload(50, 100, 0x2000);
  const ZeroCopyUpload c = upload(150, 50, 0x3000);
  const ZeroCopyUpload d = upload(0, 10, 0x4000);
  Recorder recorder;
  Batch batch(/*enabled=*/true, RecordingLaunch{&recorder});
  EXPECT_TRUE(batch.Add(a));
  EXPECT_TRUE(recorder.calls.empty());
  // B writes bytes A writes: A goes first, in a launch of its own.
  EXPECT_TRUE(batch.Add(b));
  ASSERT_EQ(recorder.calls.size(), size_t{1});
  ASSERT_EQ(recorder.calls[0].size(), size_t{1});
  ExpectSame(recorder.calls[0][0], a);
  // C starts where B ends, and D lies in what only A wrote: one launch.
  EXPECT_TRUE(batch.Add(c));
  EXPECT_TRUE(batch.Add(d));
  EXPECT_EQ(recorder.calls.size(), size_t{1});
  EXPECT_EQ(batch.pending(), size_t{3});
  EXPECT_TRUE(batch.Flush());
  ASSERT_EQ(recorder.calls.size(), size_t{2});
  ASSERT_EQ(recorder.calls[1].size(), size_t{3});
  ExpectSame(recorder.calls[1][0], b);
  ExpectSame(recorder.calls[1][1], c);
  ExpectSame(recorder.calls[1][2], d);
  EXPECT_EQ(batch.launches(), size_t{2});
  EXPECT_EQ(batch.launched_entries(), size_t{4});
  EXPECT_EQ(batch.launched_bytes(), size_t{260});
}

// H8.
TEST(ZeroCopyUploadTest, FlushOverlappingLaunchesOnlyForAPendingDestination) {
  Recorder recorder;
  Batch batch(/*enabled=*/true, RecordingLaunch{&recorder});
  // Nothing pending.
  EXPECT_TRUE(batch.FlushOverlapping(Device(0), 100));
  EXPECT_TRUE(recorder.calls.empty());

  EXPECT_TRUE(batch.Add(Upload(0x1000, 100)));
  EXPECT_TRUE(batch.Add(Upload(0x2000, 100)));
  // Before, after, between, empty, and the sources: no destination is met.
  EXPECT_TRUE(batch.FlushOverlapping(Device(0x1000 - 50), 50));
  EXPECT_TRUE(batch.FlushOverlapping(Device(0x1000 + 100), 50));
  EXPECT_TRUE(batch.FlushOverlapping(Device(0x2000 + 100), 0x1000));
  EXPECT_TRUE(batch.FlushOverlapping(Device(0x1000 + 10), 0));
  EXPECT_TRUE(batch.FlushOverlapping(nullptr, 100));
  EXPECT_TRUE(batch.FlushOverlapping(Mapped(0x1000), 100));
  EXPECT_TRUE(batch.FlushOverlapping(Host(0x1000), 100));
  EXPECT_TRUE(recorder.calls.empty());
  EXPECT_EQ(batch.pending(), size_t{2});

  // The last byte of the second destination: everything pending goes.
  EXPECT_TRUE(batch.FlushOverlapping(Device(0x2000 + 99), 1));
  ASSERT_EQ(recorder.calls.size(), size_t{1});
  EXPECT_EQ(recorder.calls[0].size(), size_t{2});
  EXPECT_EQ(batch.pending(), size_t{0});
  EXPECT_EQ(batch.launches(), size_t{1});

  // And once only.
  EXPECT_TRUE(batch.FlushOverlapping(Device(0x2000 + 99), 1));
  EXPECT_EQ(recorder.calls.size(), size_t{1});

  // A range around a whole destination.
  EXPECT_TRUE(batch.Add(Upload(0x3000, 16)));
  EXPECT_TRUE(batch.FlushOverlapping(Device(0x3000 - 16), 64));
  EXPECT_EQ(recorder.calls.size(), size_t{2});
}

// H9.
TEST(ZeroCopyUploadTest, AnUploadThatMeetsAPendingSourceOrDestinationWaits) {
  {
    // It reads device bytes a pending upload writes.
    Recorder recorder;
    Batch batch(/*enabled=*/true, RecordingLaunch{&recorder});
    const ZeroCopyUpload writer = Upload(0x1000, 64);
    ZeroCopyUpload reader = Upload(0x8000, 32);
    reader.src_device = Device(0x1000 + 48);
    EXPECT_TRUE(batch.Add(writer));
    EXPECT_TRUE(batch.Add(reader));
    ASSERT_EQ(recorder.calls.size(), size_t{1});
    ASSERT_EQ(recorder.calls[0].size(), size_t{1});
    ExpectSame(recorder.calls[0][0], writer);
    EXPECT_EQ(batch.pending(), size_t{1});
    EXPECT_TRUE(batch.Flush());
    ASSERT_EQ(recorder.calls.size(), size_t{2});
    ExpectSame(recorder.calls[1][0], reader);
  }
  {
    // It writes device bytes a pending upload reads.
    Recorder recorder;
    Batch batch(/*enabled=*/true, RecordingLaunch{&recorder});
    ZeroCopyUpload reader = Upload(0x8000, 32);
    reader.src_device = Device(0x1000);
    const ZeroCopyUpload writer = Upload(0x1000 + 31, 64);
    EXPECT_TRUE(batch.Add(reader));
    EXPECT_TRUE(batch.Add(writer));
    ASSERT_EQ(recorder.calls.size(), size_t{1});
    ASSERT_EQ(recorder.calls[0].size(), size_t{1});
    ExpectSame(recorder.calls[0][0], reader);
    EXPECT_EQ(batch.pending(), size_t{1});
  }
  {
    // Two uploads of one source to two destinations share a launch, as does
    // one whose source starts where a pending destination ends.
    Recorder recorder;
    Batch batch(/*enabled=*/true, RecordingLaunch{&recorder});
    ZeroCopyUpload first = Upload(0x1000, 64);
    ZeroCopyUpload second = Upload(0x2000, 64);
    second.src_device = first.src_device;
    second.src_host = first.src_host;
    ZeroCopyUpload third = Upload(0x3000, 64);
    third.src_device = Device(0x2000 + 64);
    EXPECT_TRUE(batch.Add(first));
    EXPECT_TRUE(batch.Add(second));
    EXPECT_TRUE(batch.Add(third));
    EXPECT_TRUE(recorder.calls.empty());
    EXPECT_EQ(batch.pending(), size_t{3});
    EXPECT_TRUE(batch.Flush());
    ASSERT_EQ(recorder.calls.size(), size_t{1});
    EXPECT_EQ(recorder.calls[0].size(), size_t{3});
  }
}

// H10.
TEST(ZeroCopyUploadTest, ALaunchThatCopiedCountsCopiesAndOneThatFailedStops) {
  {
    Recorder recorder;
    recorder.result = ZeroCopyLaunchResult::kCopied;
    Batch batch(/*enabled=*/true, RecordingLaunch{&recorder});
    EXPECT_TRUE(batch.Add(Upload(0x1000, 8)));
    EXPECT_TRUE(batch.Add(Upload(0x2000, 8)));
    EXPECT_TRUE(batch.Add(Upload(0x3000, 8)));
    EXPECT_TRUE(batch.Flush());
    ASSERT_EQ(recorder.calls.size(), size_t{1});
    EXPECT_EQ(batch.launches(), size_t{0});
    EXPECT_EQ(batch.launched_entries(), size_t{0});
    EXPECT_EQ(batch.launched_bytes(), size_t{0});
    EXPECT_EQ(batch.copies(), size_t{3});
    EXPECT_EQ(batch.pending(), size_t{0});
    EXPECT_FALSE(batch.failed());
    // The batch goes on.
    EXPECT_TRUE(batch.Add(Upload(0x4000, 8)));
    EXPECT_TRUE(batch.Flush());
    EXPECT_EQ(recorder.calls.size(), size_t{2});
    EXPECT_EQ(batch.copies(), size_t{4});
  }
  {
    Recorder recorder;
    recorder.result = ZeroCopyLaunchResult::kFailed;
    Batch batch(/*enabled=*/true, RecordingLaunch{&recorder});
    EXPECT_TRUE(batch.Add(Upload(0x1000, 8)));
    EXPECT_FALSE(batch.Flush());
    ASSERT_EQ(recorder.calls.size(), size_t{1});
    EXPECT_TRUE(batch.failed());
    EXPECT_EQ(batch.pending(), size_t{0});
    EXPECT_EQ(batch.launches(), size_t{0});
    EXPECT_EQ(batch.launched_entries(), size_t{0});
    EXPECT_EQ(batch.copies(), size_t{0});
    // It stays failed, even if a launch would work now.
    recorder.result = ZeroCopyLaunchResult::kLaunched;
    EXPECT_FALSE(batch.Accepts(8));
    EXPECT_FALSE(batch.Add(Upload(0x2000, 8)));
    EXPECT_FALSE(batch.FlushOverlapping(Device(0x1000), 8));
    EXPECT_FALSE(batch.FlushOverlapping(Device(0x9000), 8));
    EXPECT_FALSE(batch.Flush());
    EXPECT_TRUE(batch.failed());
    EXPECT_EQ(batch.pending(), size_t{0});
    EXPECT_EQ(recorder.calls.size(), size_t{1});
  }
  {
    // The launch an Add makes for the pending uploads fails: the upload is
    // not taken.
    Recorder recorder;
    recorder.result = ZeroCopyLaunchResult::kFailed;
    Batch batch(/*enabled=*/true, RecordingLaunch{&recorder});
    EXPECT_TRUE(batch.Add(Upload(0x1000, 64)));
    EXPECT_FALSE(batch.Add(Upload(0x1000 + 32, 64)));
    EXPECT_EQ(recorder.calls.size(), size_t{1});
    EXPECT_TRUE(batch.failed());
    EXPECT_EQ(batch.pending(), size_t{0});
  }
  {
    // So does the launch FlushOverlapping makes.
    Recorder recorder;
    recorder.result = ZeroCopyLaunchResult::kFailed;
    Batch batch(/*enabled=*/true, RecordingLaunch{&recorder});
    EXPECT_TRUE(batch.Add(Upload(0x1000, 64)));
    EXPECT_FALSE(batch.FlushOverlapping(Device(0x1000), 1));
    EXPECT_EQ(recorder.calls.size(), size_t{1});
    EXPECT_TRUE(batch.failed());
  }
}

// H11.
TEST(ZeroCopyUploadTest, CountsTheCopiesOfTheCaller) {
  Recorder recorder;
  Batch batch(/*enabled=*/true, RecordingLaunch{&recorder});
  EXPECT_EQ(batch.copies(), size_t{0});
  batch.CountCopy();
  batch.CountCopy();
  EXPECT_EQ(batch.copies(), size_t{2});
  EXPECT_TRUE(batch.Add(Upload(0x1000, 8)));
  EXPECT_TRUE(batch.Flush());
  batch.CountCopy();
  EXPECT_EQ(batch.copies(), size_t{3});
  EXPECT_EQ(batch.launches(), size_t{1});
  EXPECT_EQ(batch.launched_entries(), size_t{1});
  EXPECT_EQ(batch.launched_bytes(), size_t{8});
  // A copy takes nothing of the budget.
  EXPECT_TRUE(batch.Accepts(262144));

  Batch disabled(/*enabled=*/false, RecordingLaunch{&recorder});
  disabled.CountCopy();
  EXPECT_EQ(disabled.copies(), size_t{1});
  EXPECT_EQ(recorder.calls.size(), size_t{1});
}

// H13.
TEST(ZeroCopyUploadTest, WhatWasTakenAndNotLaunchedIsUndelivered) {
  {
    Recorder recorder;
    Batch batch(/*enabled=*/true, RecordingLaunch{&recorder});
    EXPECT_EQ(batch.undelivered(), size_t{0});
    EXPECT_EQ(batch.launch_calls(), size_t{0});
    // What is rejected was never taken.
    EXPECT_FALSE(batch.Add(Upload(0x1000, 0)));
    EXPECT_EQ(batch.undelivered(), size_t{0});
    const ZeroCopyUpload first = Upload(0x1000, 8);
    const ZeroCopyUpload second = Upload(0x2000, 16);
    EXPECT_TRUE(batch.Add(first));
    EXPECT_TRUE(batch.Add(second));
    ASSERT_EQ(batch.undelivered(), size_t{2});
    ExpectSame(batch.undelivered(0), first);
    ExpectSame(batch.undelivered(1), second);
    EXPECT_EQ(batch.launch_calls(), size_t{0});
    // Launched: on the stream.
    EXPECT_TRUE(batch.Flush());
    EXPECT_EQ(batch.undelivered(), size_t{0});
    EXPECT_EQ(batch.launch_calls(), size_t{1});
    // Nothing pending: no call.
    EXPECT_TRUE(batch.Flush());
    EXPECT_EQ(batch.launch_calls(), size_t{1});
    // An upload that waits for the pending ones to go is the one left.
    const ZeroCopyUpload third = Upload(0x3000, 8);
    const ZeroCopyUpload fourth = Upload(0x3000 + 4, 8);
    EXPECT_TRUE(batch.Add(third));
    EXPECT_TRUE(batch.Add(fourth));
    ASSERT_EQ(batch.undelivered(), size_t{1});
    ExpectSame(batch.undelivered(0), fourth);
    EXPECT_EQ(batch.launch_calls(), size_t{2});
    // Copied instead: on the stream as well, and a call like any other.
    recorder.result = ZeroCopyLaunchResult::kCopied;
    EXPECT_TRUE(batch.Flush());
    EXPECT_EQ(batch.undelivered(), size_t{0});
    EXPECT_EQ(batch.launch_calls(), size_t{3});
    EXPECT_EQ(batch.launches(), size_t{2});
    // A copy of the caller's is not the batch's to deliver, nor a call.
    batch.CountCopy();
    EXPECT_EQ(batch.undelivered(), size_t{0});
    EXPECT_EQ(batch.launch_calls(), size_t{3});
  }
  {
    // A launch that failed delivered nothing, and stays undelivered.
    Recorder recorder;
    recorder.result = ZeroCopyLaunchResult::kFailed;
    Batch batch(/*enabled=*/true, RecordingLaunch{&recorder});
    const ZeroCopyUpload first = Upload(0x1000, 8);
    const ZeroCopyUpload second = Upload(0x2000, 16);
    const ZeroCopyUpload third = Upload(0x3000, 24);
    EXPECT_TRUE(batch.Add(first));
    EXPECT_TRUE(batch.Add(second));
    EXPECT_TRUE(batch.Add(third));
    EXPECT_FALSE(batch.Flush());
    EXPECT_EQ(batch.pending(), size_t{0});
    ASSERT_EQ(batch.undelivered(), size_t{3});
    ExpectSame(batch.undelivered(0), first);
    ExpectSame(batch.undelivered(1), second);
    ExpectSame(batch.undelivered(2), third);
    // The call that failed is a call: it may have copied some of them.
    EXPECT_EQ(batch.launch_calls(), size_t{1});
    EXPECT_EQ(batch.launches(), size_t{0});
    // Nothing is taken after it, so nothing is added to them, and the launch
    // is not called again.
    EXPECT_FALSE(batch.Add(Upload(0x4000, 8)));
    EXPECT_FALSE(batch.Flush());
    EXPECT_FALSE(batch.FlushOverlapping(Device(0x1000), 8));
    ASSERT_EQ(batch.undelivered(), size_t{3});
    ExpectSame(batch.undelivered(2), third);
    EXPECT_EQ(batch.launch_calls(), size_t{1});
    EXPECT_EQ(recorder.calls.size(), size_t{1});
  }
  {
    // The launch an Add makes for the pending uploads fails: they are
    // undelivered, and the upload that asked was not taken.
    Recorder recorder;
    recorder.result = ZeroCopyLaunchResult::kFailed;
    Batch batch(/*enabled=*/true, RecordingLaunch{&recorder});
    const ZeroCopyUpload pending = Upload(0x1000, 64);
    EXPECT_TRUE(batch.Add(pending));
    EXPECT_FALSE(batch.Add(Upload(0x1000 + 32, 64)));
    ASSERT_EQ(batch.undelivered(), size_t{1});
    ExpectSame(batch.undelivered(0), pending);
  }
  {
    // Earlier launches that worked delivered theirs.
    Recorder recorder;
    Batch batch(/*enabled=*/true, RecordingLaunch{&recorder});
    EXPECT_TRUE(batch.Add(Upload(0x1000, 8)));
    EXPECT_TRUE(batch.Flush());
    recorder.result = ZeroCopyLaunchResult::kFailed;
    const ZeroCopyUpload lost = Upload(0x2000, 8);
    EXPECT_TRUE(batch.Add(lost));
    EXPECT_FALSE(batch.FlushOverlapping(Device(0x2000), 8));
    ASSERT_EQ(batch.undelivered(), size_t{1});
    ExpectSame(batch.undelivered(0), lost);
    EXPECT_EQ(batch.launched_entries(), size_t{1});
  }
  {
    // A batch that is off takes nothing.
    Recorder recorder;
    Batch disabled(/*enabled=*/false, RecordingLaunch{&recorder});
    EXPECT_FALSE(disabled.Add(Upload(0x1000, 8)));
    EXPECT_TRUE(disabled.Flush());
    EXPECT_EQ(disabled.undelivered(), size_t{0});
    EXPECT_EQ(disabled.launch_calls(), size_t{0});
  }
}

// H12.
TEST(ZeroCopyUploadTest, TheStagingCursorSlicesAndLearnsItsSize) {
  const size_t no_slice = ZeroCopyStagingCursor::kNoSlice;
  EXPECT_EQ(no_slice, SIZE_MAX);
  ZeroCopyStagingCursor cursor;
  // No allocation before the first Begin.
  EXPECT_EQ(cursor.wanted(), size_t{0});

  cursor.Begin(64);
  EXPECT_EQ(cursor.wanted(), size_t{0});
  EXPECT_EQ(cursor.Take(4), size_t{0});
  EXPECT_EQ(cursor.Take(28), size_t{16});
  // 16 bytes are left, and what did not fit is wanted all the same.
  EXPECT_EQ(cursor.Take(20), no_slice);
  EXPECT_EQ(cursor.wanted(), size_t{4096});
  EXPECT_EQ(cursor.Take(16), size_t{48});
  EXPECT_EQ(cursor.Take(1), no_slice);
  EXPECT_EQ(cursor.wanted(), size_t{4096});

  cursor.Begin(0);
  EXPECT_EQ(cursor.wanted(), size_t{0});
  EXPECT_EQ(cursor.Take(1), no_slice);
  EXPECT_EQ(cursor.wanted(), size_t{4096});

  // A page is whole: 4,096 bytes are one, a byte more two.
  cursor.Begin(8192);
  EXPECT_EQ(cursor.Take(4096), size_t{0});
  EXPECT_EQ(cursor.wanted(), size_t{4096});
  EXPECT_EQ(cursor.Take(1), size_t{4096});
  EXPECT_EQ(cursor.wanted(), size_t{8192});
  // An empty slice is none, and wants nothing.
  EXPECT_EQ(cursor.Take(0), no_slice);
  EXPECT_EQ(cursor.wanted(), size_t{8192});

  // What an invocation's uploads cannot exceed, the allocation does not.
  cursor.Begin(327680);
  EXPECT_EQ(cursor.Take(262144), size_t{0});
  EXPECT_EQ(cursor.Take(65536), size_t{262144});
  EXPECT_EQ(cursor.wanted(), size_t{327680});
  EXPECT_EQ(cursor.Take(16), no_slice);
  EXPECT_EQ(cursor.wanted(), size_t{327680});
  cursor.Begin(0);
  EXPECT_EQ(cursor.Take(262144), no_slice);
  EXPECT_EQ(cursor.Take(262144), no_slice);
  EXPECT_EQ(cursor.wanted(), size_t{327680});
  cursor.Begin(0);
  EXPECT_EQ(cursor.Take(327681), no_slice);
  EXPECT_EQ(cursor.wanted(), size_t{327680});
  cursor.Begin(SIZE_MAX);
  EXPECT_EQ(cursor.Take(SIZE_MAX), no_slice);
  EXPECT_EQ(cursor.wanted(), size_t{327680});
}

}  // namespace
}  // namespace litert::nvidia
