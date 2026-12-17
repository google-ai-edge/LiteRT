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

import CLiteRT
import XCTest

@testable import LiteRT

final class AppleCoreAiOptionsTests: XCTestCase {
  func testAppleCoreAiOptionsDefaults() throws {
    let coreAiOptions = try AppleCoreAiOptions()
    XCTAssertEqual(try coreAiOptions.computeUnit(), .auto)
    XCTAssertEqual(try coreAiOptions.modelCacheDirectory(), "")
    XCTAssertFalse(try coreAiOptions.keepModelCache())
    XCTAssertTrue(try coreAiOptions.useRuntimeOwnedBuffers())
    XCTAssertTrue(try coreAiOptions.useBorrowedIo())
  }

  func testAppleCoreAiOptionsSettersAndGetters() throws {
    let coreAiOptions = try AppleCoreAiOptions()

    try coreAiOptions.setComputeUnit(.neuralEngine)
    XCTAssertEqual(try coreAiOptions.computeUnit(), .neuralEngine)

    try coreAiOptions.setComputeUnit(.gpu)
    XCTAssertEqual(try coreAiOptions.computeUnit(), .gpu)

    try coreAiOptions.setComputeUnit(.cpu)
    XCTAssertEqual(try coreAiOptions.computeUnit(), .cpu)

    try coreAiOptions.setComputeUnit(.auto)
    XCTAssertEqual(try coreAiOptions.computeUnit(), .auto)

    try coreAiOptions.setModelCacheDirectory("/tmp/coreai_cache")
    XCTAssertEqual(try coreAiOptions.modelCacheDirectory(), "/tmp/coreai_cache")

    try coreAiOptions.setModelCacheDirectory("")
    XCTAssertEqual(try coreAiOptions.modelCacheDirectory(), "")

    try coreAiOptions.setKeepModelCache(true)
    XCTAssertTrue(try coreAiOptions.keepModelCache())

    try coreAiOptions.setUseRuntimeOwnedBuffers(false)
    XCTAssertFalse(try coreAiOptions.useRuntimeOwnedBuffers())

    try coreAiOptions.setUseBorrowedIo(false)
    XCTAssertFalse(try coreAiOptions.useBorrowedIo())
  }

  func testAppleCoreAiOptionsConvenienceInitAndOpaqueSerialization() throws {
    let coreAiOptions = try AppleCoreAiOptions(
      computeUnit: .neuralEngine,
      modelCacheDirectory: "/tmp/ane_cache",
      keepModelCache: true,
      useRuntimeOwnedBuffers: true,
      useBorrowedIo: true
    )
    XCTAssertEqual(try coreAiOptions.computeUnit(), .neuralEngine)
    XCTAssertEqual(try coreAiOptions.modelCacheDirectory(), "/tmp/ane_cache")
    XCTAssertTrue(try coreAiOptions.keepModelCache())
    XCTAssertTrue(try coreAiOptions.useRuntimeOwnedBuffers())
    XCTAssertTrue(try coreAiOptions.useBorrowedIo())

    let options = try Options()
    try options.setHardwareAccelerators([.npu])
    try options.addConcreteOptions(coreAiOptions)

    let opaqueOptions = try options.opaqueOptions()
    XCTAssertNotNil(opaqueOptions)
    XCTAssertEqual(opaqueOptions?.identifier, "apple_coreai")
  }

  func testAppleCoreAiTensorBufferTypeRoundTrip() {
    let cType = LiteRtTensorBufferType(
      rawValue: kLiteRtTensorBufferTypeUserCustomBuffer.rawValue + 2
    )
    let swiftType = TensorBufferType(cType: cType)
    XCTAssertEqual(swiftType, .appleCoreAiTensorBuffer)
    XCTAssertEqual(swiftType.rawValue, 102)
    XCTAssertEqual(swiftType.cType.rawValue, cType.rawValue)

    let customType = TensorBufferType(cType: kLiteRtTensorBufferTypeUserCustomBuffer)
    XCTAssertEqual(customType, .userCustomBuffer)
    XCTAssertEqual(customType.rawValue, 100)
  }

  func testAppleCoreAiDispatchLibrarySearchRequiresNpuAutoRegistration() throws {
    // Puts a stand-in for the dispatch library where `Environment` searches for it: a path
    // relative to the current directory.
    let fileManager = FileManager.default
    let rootURL = fileManager.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    let dispatchDirURL = rootURL.appendingPathComponent("litert/vendors/apple_coreai/dispatch")
    try fileManager.createDirectory(at: dispatchDirURL, withIntermediateDirectories: true)
    defer { try? fileManager.removeItem(at: rootURL) }
    let dispatchLibraryPath =
      dispatchDirURL.appendingPathComponent("libLiteRtDispatch_AppleCoreAI.dylib").path
    XCTAssertTrue(fileManager.createFile(atPath: dispatchLibraryPath, contents: nil))
    let previousDirectoryPath = fileManager.currentDirectoryPath
    XCTAssertTrue(fileManager.changeCurrentDirectoryPath(rootURL.path))
    defer { _ = fileManager.changeCurrentDirectoryPath(previousDirectoryPath) }

    // The NPU accelerator is registered by default, so the library is searched for.
    XCTAssertNotNil(try stringOption(kLiteRtEnvOptionTagDispatchLibraryDir, of: Environment()))

    // A CPU-only environment never loads the library, so the search is skipped.
    let cpuOnlyEnvironment = try Environment(options: [
      .autoRegisterAccelerators(Int64(Accelerator.cpu.rawValue))
    ])
    XCTAssertNil(try stringOption(kLiteRtEnvOptionTagDispatchLibraryDir, of: cpuOnlyEnvironment))
  }
}
