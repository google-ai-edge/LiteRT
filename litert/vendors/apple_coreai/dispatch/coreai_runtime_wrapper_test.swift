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

import Foundation
import XCTest

@testable import CoreAiRuntimeWrapper

private enum FakeCoreAiError: Error, Equatable {
  case nilError
  case reloadFailed
}

private final class FakeModel: @unchecked Sendable {
  let generation: Int
  private let onDeinit: () -> Void

  init(generation: Int, onDeinit: @escaping () -> Void = {}) {
    self.generation = generation
    self.onDeinit = onDeinit
  }

  deinit {
    onDeinit()
  }
}

private struct FakeModelState: @unchecked Sendable {
  var model: FakeModel?
  var reloadGeneration: UInt64 = 0
}

final class CoreAiRuntimeWrapperTest: XCTestCase {
  func testLoadFunctionSucceedsWithoutEviction() throws {
    let box = LockedHandleBox(FakeModelState(model: FakeModel(generation: 0)))
    var evictCount = 0
    var retrySuccessCount = 0

    let result: String = try loadFunctionWithEvictAndRetry(
      box: box,
      getModel: { $0.model },
      getGeneration: { $0.reloadGeneration },
      loadFunction: { model in "fn_gen_\(model.generation)" },
      notFoundError: BridgeError("Function not found"),
      evictAndReload: { state, _ in
        evictCount += 1
        let reloaded = FakeModel(generation: 1)
        state.model = reloaded
        state.reloadGeneration &+= 1
        return reloaded
      },
      onRetrySuccess: { retrySuccessCount += 1 }
    )

    XCTAssertEqual(result, "fn_gen_0")
    XCTAssertEqual(evictCount, 0)
    XCTAssertEqual(retrySuccessCount, 0)
  }

  func testLoadFunctionReleasesOldModelBeforeEvictionAndRetries() throws {
    var events: [String] = []
    let box = LockedHandleBox(
      FakeModelState(
        model: FakeModel(generation: 0, onDeinit: { events.append("deinit_gen_0") })
      )
    )
    var retrySuccessCount = 0

    let result: String = try loadFunctionWithEvictAndRetry(
      box: box,
      getModel: { $0.model },
      getGeneration: { $0.reloadGeneration },
      loadFunction: { model in
        if model.generation == 0 {
          throw FakeCoreAiError.nilError
        }
        return "fn_gen_\(model.generation)"
      },
      notFoundError: BridgeError("Function not found"),
      evictAndReload: { state, _ in
        state.model = nil
        events.append("evict")
        let reloaded = FakeModel(generation: 1)
        state.model = reloaded
        state.reloadGeneration &+= 1
        return reloaded
      },
      onRetrySuccess: { retrySuccessCount += 1 }
    )

    XCTAssertEqual(result, "fn_gen_1")
    XCTAssertEqual(retrySuccessCount, 1)
    // CoreAI refuses to evict a cache entry held open by a live `AIModel`, so
    // the old model must be deallocated before eviction runs.
    XCTAssertEqual(events, ["deinit_gen_0", "evict"])
  }

  func testLoadFunctionNotFoundDoesNotEvictOrReload() {
    let box = LockedHandleBox(FakeModelState(model: FakeModel(generation: 0)))
    var evictCount = 0

    XCTAssertThrowsError(
      try loadFunctionWithEvictAndRetry(
        box: box,
        getModel: { $0.model },
        getGeneration: { $0.reloadGeneration },
        loadFunction: { _ -> String? in nil },
        notFoundError: BridgeError("Function not found: missing"),
        evictAndReload: { state, _ in
          evictCount += 1
          let reloaded = FakeModel(generation: 1)
          state.model = reloaded
          state.reloadGeneration &+= 1
          return reloaded
        }
      )
    ) { error in
      XCTAssertTrue(error is BridgeError)
    }
    XCTAssertEqual(evictCount, 0)
  }

  func testLoadFunctionEvictsAtMostOncePerModelHandle() {
    let box = LockedHandleBox(FakeModelState(model: FakeModel(generation: 0)))
    var evictCount = 0

    for _ in 0..<2 {
      XCTAssertThrowsError(
        try loadFunctionWithEvictAndRetry(
          box: box,
          getModel: { $0.model },
          getGeneration: { $0.reloadGeneration },
          loadFunction: { _ -> String? in throw FakeCoreAiError.nilError },
          notFoundError: BridgeError("Function not found"),
          evictAndReload: { state, _ in
            evictCount += 1
            state.model = nil
            let reloaded = FakeModel(generation: evictCount)
            state.model = reloaded
            state.reloadGeneration &+= 1
            return reloaded
          }
        )
      ) { error in
        XCTAssertEqual(error as? FakeCoreAiError, .nilError)
      }
    }

    XCTAssertEqual(evictCount, 1)
  }

  func testConcurrentFailuresEvictAndReloadOnlyOnce() {
    let box = LockedHandleBox(FakeModelState(model: FakeModel(generation: 0)))
    let counters = LockedHandleBox((evictCount: 0, successCount: 0))
    let startBarrier = DispatchGroup()
    let threadCount = 4

    for _ in 0..<threadCount {
      startBarrier.enter()
    }

    let queue = DispatchQueue(label: "test.concurrent.retry", attributes: .concurrent)
    let done = DispatchGroup()
    for _ in 0..<threadCount {
      done.enter()
      queue.async {
        defer { done.leave() }
        let result = try? loadFunctionWithEvictAndRetry(
          box: box,
          getModel: { $0.model },
          getGeneration: { $0.reloadGeneration },
          loadFunction: { model -> String? in
            if model.generation == 0 {
              // Synchronize all threads on the initial failure so they race into
              // the evict-and-reload lock together.
              startBarrier.leave()
              startBarrier.wait()
              throw FakeCoreAiError.nilError
            }
            return "fn_gen_\(model.generation)"
          },
          notFoundError: BridgeError("Function not found"),
          evictAndReload: { state, _ in
            counters.withLock { $0.evictCount += 1 }
            state.model = nil
            let reloaded = FakeModel(generation: 1)
            state.model = reloaded
            state.reloadGeneration &+= 1
            return reloaded
          }
        )
        if result == "fn_gen_1" {
          counters.withLock { $0.successCount += 1 }
        }
      }
    }

    done.wait()
    let (evictCount, successCount) = counters.withLock { ($0.evictCount, $0.successCount) }
    XCTAssertEqual(evictCount, 1)
    XCTAssertEqual(successCount, threadCount)
  }

  func testLockedHandleBoxOnDeinitReleasesModelBeforeEviction() {
    let events = LockedHandleBox([String]())
    autoreleasepool {
      _ = LockedHandleBox(
        FakeModelState(
          model: FakeModel(
            generation: 0,
            onDeinit: { events.withLock { $0.append("deinit_model") } }
          )
        ),
        onDeinit: { finalState in
          finalState.model = nil
          events.withLock { $0.append("evict_cache") }
        }
      )
    }
    XCTAssertEqual(events.withLock { $0 }, ["deinit_model", "evict_cache"])
  }

  func testEvictionWaitsForConcurrentReaderToReleaseModel() {
    let events = LockedHandleBox([String]())
    let box = LockedHandleBox(
      FakeModelState(
        model: FakeModel(
          generation: 0,
          onDeinit: { events.withLock { $0.append("deinit_gen_0") } }
        )
      )
    )
    let readerEntered = DispatchSemaphore(value: 0)
    let allowReaderFinish = DispatchSemaphore(value: 0)
    let done = DispatchGroup()
    let queue = DispatchQueue(label: "test.reader.barrier", attributes: .concurrent)

    // Thread 1: slow sibling reader holding `model` inside `loadFunction`.
    done.enter()
    queue.async {
      defer { done.leave() }
      let result = try? loadFunctionWithEvictAndRetry(
        box: box,
        getModel: { $0.model },
        getGeneration: { $0.reloadGeneration },
        loadFunction: { model -> String? in
          readerEntered.signal()
          allowReaderFinish.wait()
          return "reader_gen_\(model.generation)"
        },
        notFoundError: BridgeError("Function not found"),
        evictAndReload: { state, _ in
          state.reloadGeneration &+= 1
          state.model = nil
          let reloaded = FakeModel(generation: 1)
          state.model = reloaded
          return reloaded
        }
      )
      XCTAssertEqual(result, "reader_gen_0")
    }

    // Wait until Thread 1 is actively inside `loadFunction`, then start Thread 2
    // which fails immediately and tries to evict.
    readerEntered.wait()
    done.enter()
    queue.async {
      defer { done.leave() }
      let result = try? loadFunctionWithEvictAndRetry(
        box: box,
        getModel: { $0.model },
        getGeneration: { $0.reloadGeneration },
        loadFunction: { model -> String? in
          if model.generation == 0 {
            throw FakeCoreAiError.nilError
          }
          return "retrier_gen_\(model.generation)"
        },
        notFoundError: BridgeError("Function not found"),
        evictAndReload: { state, _ in
          state.reloadGeneration &+= 1
          state.model = nil
          events.withLock { $0.append("evict") }
          let reloaded = FakeModel(generation: 1)
          state.model = reloaded
          return reloaded
        }
      )
      XCTAssertEqual(result, "retrier_gen_1")
    }

    // Give Thread 2 time to hit the reload barrier, then let Thread 1 finish.
    Thread.sleep(forTimeInterval: 0.05)
    allowReaderFinish.signal()
    done.wait()

    // Eviction must wait until Thread 1 exits its `autoreleasepool` and drops
    // the last reference to gen 0.
    XCTAssertEqual(events.withLock { $0 }, ["deinit_gen_0", "evict"])
  }

  func testFailedReloadSurfacesReloadErrorOnSubsequentCalls() {
    let box = LockedHandleBox(FakeModelState(model: FakeModel(generation: 0)))
    var evictCount = 0

    for _ in 0..<2 {
      XCTAssertThrowsError(
        try loadFunctionWithEvictAndRetry(
          box: box,
          getModel: { $0.model },
          getGeneration: { $0.reloadGeneration },
          loadFunction: { _ -> String? in throw FakeCoreAiError.nilError },
          notFoundError: BridgeError("Function not found"),
          evictAndReload: { state, _ in
            evictCount += 1
            state.reloadGeneration &+= 1
            state.model = nil
            throw FakeCoreAiError.reloadFailed
          }
        )
      ) { error in
        // Both the failing call and subsequent calls must surface the real
        // reload error rather than `BridgeError("CoreAI model is not loaded")`.
        XCTAssertEqual(error as? FakeCoreAiError, .reloadFailed)
      }
    }

    XCTAssertEqual(evictCount, 1)
  }
}

final class MPSGraphTempFoldersTest: XCTestCase {
  private let region = "decode_cache_16384_9WUiYrt7kEJA7X9al6rqHQ_1_ANE_region_0_0.bc.mlir"
  private let options =
    "compiler_options_decode_cache_16384_9WUiYrt7kEJA7X9al6rqHQ_1_ANE_region_0_0.plist"

  func testIsRegionDumpMatchesRegionAndOptionsFiles() {
    XCTAssertTrue(MPSGraphTempFolders.isRegionDump(region, of: "decode_cache_16384"))
    XCTAssertTrue(MPSGraphTempFolders.isRegionDump(options, of: "decode_cache_16384"))
  }

  func testIsRegionDumpRejectsOtherFunctionsAndFiles() {
    XCTAssertFalse(MPSGraphTempFolders.isRegionDump(region, of: "verify_cache_8192"))
    XCTAssertFalse(
      MPSGraphTempFolders.isRegionDump(
        "decode_cache_16384_9WUiYrt7kEJA7X9al6rqHQ_1.bc.mlir", of: "decode_cache_16384"))
    XCTAssertFalse(
      MPSGraphTempFolders.isRegionDump(
        "decode_cache_16384_9WUiYrt7kEJA7X9al6rqHQ_1_ANE_region_0_0.txt",
        of: "decode_cache_16384"))
    XCTAssertFalse(MPSGraphTempFolders.isRegionDump("notes.txt", of: "decode_cache_16384"))
  }

  func testIsRegionDumpIsAPrefixMatch() {
    // Safe only because function loads are serialized.
    XCTAssertTrue(MPSGraphTempFolders.isRegionDump(region, of: "decode"))
    XCTAssertTrue(MPSGraphTempFolders.isRegionDump(options, of: "decode"))
  }

  func testFoldersToDeleteSelectsOnlyFoldersHoldingTheFunctionsDump() {
    let files: [String: [String]] = [
      "mpsgraph-1-a": [region, options],
      "mpsgraph-1-b": [region],
      "mpsgraph-1-mixed": [region, "notes.txt"],
      "mpsgraph-1-other-function": [
        "verify_cache_8192_EPZxUCA4Rvn0DCzF0tsvkA_5_ANE_region_0_0.bc.mlir"
      ],
      "mpsgraph-1-empty": [],
    ]
    let doomed = MPSGraphTempFolders.foldersToDelete(
      created: Set(files.keys).union(["mpsgraph-1-unreadable"]),
      functionName: "decode_cache_16384"
    ) { files[$0] }
    XCTAssertEqual(doomed, ["mpsgraph-1-a", "mpsgraph-1-b"])
  }

  func testFoldersToDeleteWithNothingCreated() {
    XCTAssertEqual(
      MPSGraphTempFolders.foldersToDelete(created: [], functionName: "decode") { _ in [] }, [])
  }
}
