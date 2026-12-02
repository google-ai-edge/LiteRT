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
import Foundation

/// Compute unit that the Apple CoreAI runtime should prefer when specializing a model.
public enum AppleCoreAiComputeUnit: UInt32, Sendable {
  /// Let the CoreAI runtime decide (`SpecializationOptions.default`).
  case auto = 0

  /// Prefer the CPU (`ComputeUnitKind.cpu()`).
  case cpu = 1

  /// Prefer the GPU (`ComputeUnitKind.gpu()`).
  case gpu = 2

  /// Prefer the Apple Neural Engine (`ComputeUnitKind.neural_engine()`).
  case neuralEngine = 3

  internal init(cComputeUnit: LiteRtAppleCoreAiComputeUnit) {
    switch cComputeUnit {
    case kLiteRtAppleCoreAiComputeUnitAuto:
      self = .auto
    case kLiteRtAppleCoreAiComputeUnitCpu:
      self = .cpu
    case kLiteRtAppleCoreAiComputeUnitGpu:
      self = .gpu
    case kLiteRtAppleCoreAiComputeUnitNeuralEngine:
      self = .neuralEngine
    default:
      self = .auto
    }
  }

  internal var cComputeUnit: LiteRtAppleCoreAiComputeUnit {
    switch self {
    case .auto:
      kLiteRtAppleCoreAiComputeUnitAuto
    case .cpu:
      kLiteRtAppleCoreAiComputeUnitCpu
    case .gpu:
      kLiteRtAppleCoreAiComputeUnitGpu
    case .neuralEngine:
      kLiteRtAppleCoreAiComputeUnitNeuralEngine
    }
  }
}

/// Configuration options for the Apple CoreAI NPU dispatch runtime in LiteRT.
public final class AppleCoreAiOptions: ConcreteOptions {
  internal let cAppleCoreAiOptions: OpaquePointer

  /// Creates a new `AppleCoreAiOptions` instance with default values.
  public init() throws {
    var options: OpaquePointer?
    let status = LrtCreateAppleCoreAiOptions(&options)
    try checkStatus(status)
    guard let options else {
      throw LiteRtError.runtimeFailure
    }
    self.cAppleCoreAiOptions = options
  }

  /// Creates a new `AppleCoreAiOptions` instance with the specified configuration.
  public convenience init(
    computeUnit: AppleCoreAiComputeUnit? = nil,
    modelCacheDirectory: String? = nil,
    keepModelCache: Bool? = nil,
    useRuntimeOwnedBuffers: Bool? = nil,
    useBorrowedIo: Bool? = nil
  ) throws {
    try self.init()
    if let computeUnit {
      try setComputeUnit(computeUnit)
    }
    if let modelCacheDirectory {
      try setModelCacheDirectory(modelCacheDirectory)
    }
    if let keepModelCache {
      try setKeepModelCache(keepModelCache)
    }
    if let useRuntimeOwnedBuffers {
      try setUseRuntimeOwnedBuffers(useRuntimeOwnedBuffers)
    }
    if let useBorrowedIo {
      try setUseBorrowedIo(useBorrowedIo)
    }
  }

  deinit {
    LrtDestroyAppleCoreAiOptions(cAppleCoreAiOptions)
  }

  /// Sets the preferred compute unit for model specialization and execution.
  public func setComputeUnit(_ computeUnit: AppleCoreAiComputeUnit) throws {
    let status = LrtAppleCoreAiOptionsSetComputeUnit(
      cAppleCoreAiOptions,
      computeUnit.cComputeUnit
    )
    try checkStatus(status)
  }

  /// Gets the preferred compute unit (defaults to `.auto` when unset).
  public func computeUnit() throws -> AppleCoreAiComputeUnit {
    var unit = kLiteRtAppleCoreAiComputeUnitAuto
    let status = LrtAppleCoreAiOptionsGetComputeUnit(cAppleCoreAiOptions, &unit)
    try checkStatus(status)
    return AppleCoreAiComputeUnit(cComputeUnit: unit)
  }

  /// Sets the directory under which the runtime extracts embedded `.aimodel` bundles.
  /// Passing an empty string restores the system temporary directory default.
  public func setModelCacheDirectory(_ directory: String) throws {
    let status = directory.withCString { cPath in
      LrtAppleCoreAiOptionsSetModelCacheDirectory(cAppleCoreAiOptions, cPath)
    }
    try checkStatus(status)
  }

  /// Gets the model cache directory (empty string when unset).
  public func modelCacheDirectory() throws -> String {
    var cPath: UnsafePointer<CChar>?
    let status = LrtAppleCoreAiOptionsGetModelCacheDirectory(cAppleCoreAiOptions, &cPath)
    try checkStatus(status)
    guard let cPath else { return "" }
    return String(cString: cPath)
  }

  /// Sets whether the runtime retains the extracted `.aimodel` bundle and its `AIModelCache` entry
  /// after the compiled model is destroyed.
  public func setKeepModelCache(_ keep: Bool) throws {
    let status = LrtAppleCoreAiOptionsSetKeepModelCache(cAppleCoreAiOptions, keep)
    try checkStatus(status)
  }

  /// Gets whether the model cache is retained after model destruction (defaults to `false`).
  public func keepModelCache() throws -> Bool {
    var keep = false
    let status = LrtAppleCoreAiOptionsGetKeepModelCache(cAppleCoreAiOptions, &keep)
    try checkStatus(status)
    return keep
  }

  /// Sets whether the runtime advertises `IOSurface`-backed custom tensor buffers
  /// (`.appleCoreAiTensorBuffer`) ahead of host memory.
  public func setUseRuntimeOwnedBuffers(_ useRuntimeOwnedBuffers: Bool) throws {
    let status = LrtAppleCoreAiOptionsSetUseRuntimeOwnedBuffers(
      cAppleCoreAiOptions,
      useRuntimeOwnedBuffers
    )
    try checkStatus(status)
  }

  /// Gets whether runtime-owned `IOSurface` buffers are advertised (defaults to `true`).
  public func useRuntimeOwnedBuffers() throws -> Bool {
    var useRuntimeOwned = true
    let status = LrtAppleCoreAiOptionsGetUseRuntimeOwnedBuffers(
      cAppleCoreAiOptions,
      &useRuntimeOwned
    )
    try checkStatus(status)
    return useRuntimeOwned
  }

  /// Sets whether the runtime binds input and output buffers directly (zero-copy views).
  public func setUseBorrowedIo(_ useBorrowedIo: Bool) throws {
    let status = LrtAppleCoreAiOptionsSetUseBorrowedIo(cAppleCoreAiOptions, useBorrowedIo)
    try checkStatus(status)
  }

  /// Gets whether input and output buffers are bound directly (defaults to `true`).
  public func useBorrowedIo() throws -> Bool {
    var useBorrowed = true
    let status = LrtAppleCoreAiOptionsGetUseBorrowedIo(cAppleCoreAiOptions, &useBorrowed)
    try checkStatus(status)
    return useBorrowed
  }

  /// Serializes these Apple CoreAI options into an `OpaqueOptions` instance.
  public func createOpaqueOptions() throws -> OpaqueOptions {
    var identifier: UnsafePointer<CChar>?
    var payload: UnsafeMutableRawPointer?
    var payloadDeleter: (@convention(c) (UnsafeMutableRawPointer?) -> Void)?
    let status = LrtGetOpaqueAppleCoreAiOptionsData(
      cAppleCoreAiOptions,
      &identifier,
      &payload,
      &payloadDeleter
    )
    try checkStatus(status)
    guard let identifier, let payload, let payloadDeleter else {
      throw LiteRtError.runtimeFailure
    }
    return try OpaqueOptions(
      identifier: String(cString: identifier),
      payload: payload,
      destructor: payloadDeleter
    )
  }
}
