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

import CoreAI
import Darwin
import Foundation
import IOSurface

internal struct BridgeError: Error, CustomStringConvertible {
  let description: String
  init(_ description: String) { self.description = description }
}

private let unavailableCoreAIMessage =
  "Apple CoreAI runtime requires macOS 27.0 or iOS 27.0 or newer"

private func clearError(_ errorMsg: UnsafeMutablePointer<UnsafePointer<CChar>?>?) {
  errorMsg?.pointee = nil
}

private func setError(
  _ errorMsg: UnsafeMutablePointer<UnsafePointer<CChar>?>?,
  _ message: String
) {
  guard let errorMsg else { return }
  if let duplicated = strdup(message) {
    errorMsg.pointee = UnsafePointer(duplicated)
  }
}

// Generic reference box for opaque C handles. Unlike non-generic Swift classes
// on Darwin, unspecialized generic classes do not emit concrete Objective-C
// class stubs into `__DATA,__objc_classlist`, avoiding eager class-realization
// crashes during `objc_copyClassList()` when `CoreAI.framework` is absent.
// Invariant: non-generic classes in this file must not store `CoreAI` types
// (`BridgeTaskExecutor` and `OwnedStorage` are only safe because they do not).
private final class HandleBox<T> {
  let value: T
  private let onDeinit: (@Sendable () -> Void)?

  init(_ value: T, onDeinit: (@Sendable () -> Void)? = nil) {
    self.value = value
    self.onDeinit = onDeinit
  }

  deinit {
    onDeinit?()
  }
}

extension HandleBox: Sendable where T: Sendable {}

private func retainHandle<T>(
  _ value: T,
  onDeinit: (@Sendable () -> Void)? = nil
) -> OpaquePointer {
  OpaquePointer(Unmanaged.passRetained(HandleBox(value, onDeinit: onDeinit)).toOpaque())
}

private func borrowHandle<T>(_ handle: OpaquePointer, as _: T.Type = T.self) throws -> T {
  guard
    let box = Unmanaged<AnyObject>.fromOpaque(UnsafeRawPointer(handle)).takeUnretainedValue()
      as? HandleBox<T>
  else {
    throw BridgeError("Invalid CoreAI handle type")
  }
  return box.value
}

private func releaseHandle(_ handle: OpaquePointer?) {
  guard let handle else { return }
  autoreleasepool {
    Unmanaged<AnyObject>.fromOpaque(UnsafeRawPointer(handle)).release()
  }
}

// Generic synchronized reference box for opaque C handles whose boxed value
// may be updated in place (e.g., reloading a CoreAI model after cache
// eviction). Like `HandleBox<T>`, being an unspecialized generic class keeps
// concrete stubs out of `__DATA,__objc_classlist` for weak-linked `CoreAI`.
internal final class LockedHandleBox<T>: @unchecked Sendable {
  private let condition = NSCondition()
  private var state: T
  private var activeReaders = 0
  private var reloading = false
  private var lastReloadError: Error?
  private let onDeinit: (@Sendable (inout T) -> Void)?

  init(_ state: T, onDeinit: (@Sendable (inout T) -> Void)? = nil) {
    self.state = state
    self.onDeinit = onDeinit
  }

  func withLock<R>(_ body: (inout T) throws -> R) rethrows -> R {
    condition.lock()
    defer { condition.unlock() }
    return try body(&state)
  }

  // Acquires a reader slot once no reload is in progress. Only increments
  // `activeReaders` if `body` succeeds so callers only call `endRead()` after
  // a successful `beginRead`.
  func beginRead<R>(_ body: (inout T, Error?) throws -> R) rethrows -> R {
    condition.lock()
    defer { condition.unlock() }
    while reloading {
      condition.wait()
    }
    let result = try body(&state, lastReloadError)
    activeReaders += 1
    return result
  }

  func endRead() {
    condition.lock()
    activeReaders -= 1
    if activeReaders == 0 {
      condition.broadcast()
    }
    condition.unlock()
  }

  // Exclusive barrier for cache eviction and reload: blocks new readers and
  // waits for all in-flight readers to exit their `autoreleasepool` (dropping
  // any live `AIModel` references) before executing `body`.
  func withReloadBarrier<R>(_ body: (inout T, inout Error?) throws -> R) rethrows -> R {
    condition.lock()
    while reloading {
      condition.wait()
    }
    reloading = true
    while activeReaders > 0 {
      condition.wait()
    }
    defer {
      reloading = false
      condition.broadcast()
      condition.unlock()
    }
    return try body(&state, &lastReloadError)
  }

  deinit {
    onDeinit?(&state)
  }
}

internal func loadFunctionWithEvictAndRetry<State, Model, Function>(
  box: LockedHandleBox<State>,
  getModel: (State) -> Model?,
  getGeneration: (State) -> UInt64,
  loadFunction: (Model) throws -> Function?,
  notFoundError: @autoclosure () -> Error,
  evictAndReload: (inout State, Error) throws -> Model,
  onRetrySuccess: (() -> Void)? = nil
) throws -> Function {
  var initialGeneration: UInt64 = 0
  do {
    var didBeginRead = false
    defer {
      if didBeginRead {
        box.endRead()
      }
    }
    return try autoreleasepool {
      let model: Model = try box.beginRead { state, lastReloadError in
        initialGeneration = getGeneration(state)
        if let model = getModel(state) {
          return model
        }
        if let lastReloadError {
          throw lastReloadError
        }
        throw BridgeError("CoreAI model is not loaded")
      }
      didBeginRead = true
      guard let function = try loadFunction(model) else {
        throw notFoundError()
      }
      return function
    }
  } catch let firstError {
    if firstError is BridgeError { throw firstError }
    // Both the inner `autoreleasepool` and `box.endRead()` have completed, so
    // this thread no longer holds a live `AIModel` reference. Wait for any
    // sibling readers to drain and block new readers until reload completes.
    let reloadedModel: Model = try box.withReloadBarrier { state, lastReloadError in
      if getGeneration(state) != initialGeneration {
        if let currentModel = getModel(state) {
          return currentModel
        }
        if let lastReloadError {
          throw lastReloadError
        }
        throw firstError
      }
      if getGeneration(state) > 0 {
        throw lastReloadError ?? firstError
      }
      do {
        let reloaded = try evictAndReload(&state, firstError)
        lastReloadError = nil
        return reloaded
      } catch let reloadError {
        lastReloadError = reloadError
        throw reloadError
      }
    }
    guard let function = try loadFunction(reloadedModel) else {
      throw notFoundError()
    }
    onRetrySuccess?()
    return function
  }
}

private func retainLockedHandle<T>(
  _ state: T,
  onDeinit: (@Sendable (inout T) -> Void)? = nil
) -> OpaquePointer {
  OpaquePointer(Unmanaged.passRetained(LockedHandleBox(state, onDeinit: onDeinit)).toOpaque())
}

private func borrowLockedHandle<T>(
  _ handle: OpaquePointer,
  as _: T.Type = T.self
) throws -> LockedHandleBox<T> {
  guard
    let box = Unmanaged<AnyObject>.fromOpaque(UnsafeRawPointer(handle)).takeUnretainedValue()
      as? LockedHandleBox<T>
  else {
    throw BridgeError("Invalid CoreAI handle type")
  }
  return box
}

// Box used to transfer a result across a detached async task boundary.
private final class AsyncResultBox<T>: @unchecked Sendable {
  var result: Result<T, Error>?
}

// Removes the temporary folder MPSGraph leaves behind when it loads a CoreAI
// function.
//
// When a CoreAI function runs partly on the GPU, `AIModel.loadFunction` has
// MPSGraph write the function's Neural Engine region, constants included (about
// 1 GB for Gemma 4 E2B), to
// `<user temp>/com.apple.MetalPerformanceShadersGraph/mpsgraph-<pid>-<date>-<n>/`
// as input for the Neural Engine compiler, on every load, cold or warm.
// MPSGraph deletes the folder only in `-[MPSGraphExecutable dealloc]`, so a
// process that ends without releasing the model (killed, crashed, or quitting
// without tearing it down) leaves it behind, about 1 GB per load. Nothing reads
// the folder after the load, so the bridge deletes it right after
// `loadFunction` returns.
//
// Only folders that are provably this load's are deleted: named for this
// process, absent before the call, and holding nothing but the dump for the
// function being loaded. Cleanup is best effort and never fails a load.
//
// Trade-off: `AIModel.loadFunction` calls are serialized process-wide, so a
// function load of one model waits for a function load of another model
// running at the same time. Serializing is what makes the before/after
// comparison safe: with concurrent loads, a folder created by another load
// could appear in this load's window, and the file-name check alone cannot
// always tell them apart (a function named `decode` would also match
// `decode_cache_16384_…` files).
enum MPSGraphTempFolders {
  private static let lock = NSLock()

  // MPSGraph resolves the per-user temporary directory itself and ignores
  // `TMPDIR`; inside an App Sandbox this is the container's `tmp/`.
  private static let root: URL? = {
    var buffer = [CChar](repeating: 0, count: Int(PATH_MAX))
    // `confstr` returns the length the path needs, terminator included, and
    // truncates the copy when that exceeds the buffer.
    let length = confstr(_CS_DARWIN_USER_TEMP_DIR, &buffer, buffer.count)
    guard length > 0, length <= buffer.count else { return nil }
    let path = buffer.withUnsafeBufferPointer { String(cString: $0.baseAddress!) }
    return URL(fileURLWithPath: path, isDirectory: true)
      .appendingPathComponent("com.apple.MetalPerformanceShadersGraph", isDirectory: true)
  }()

  // Runs `body` (a `loadFunction` call for `functionName`) and deletes the
  // folder it left in the MPSGraph temporary directory.
  static func cleaningUp<T>(
    afterLoadingFunction functionName: String, _ body: () throws -> T
  ) rethrows -> T {
    lock.lock()
    defer { lock.unlock() }
    guard let root else { return try body() }
    let before = ownFolderNames(in: root)
    // Clean up after a failed load too: MPSGraph may have written the folder
    // before the failure.
    defer { removeFolders(createdSince: before, in: root, functionName: functionName) }
    return try body()
  }

  private static func removeFolders(
    createdSince before: Set<String>, in root: URL, functionName: String
  ) {
    let created = ownFolderNames(in: root).subtracting(before)
    let doomed = foldersToDelete(created: created, functionName: functionName) { folder in
      try? FileManager.default.contentsOfDirectory(atPath: root.appendingPathComponent(folder).path)
    }
    for name in doomed {
      remove(name, in: root, functionName: functionName)
    }
  }

  // The folders among `created` to delete: those holding at least one file and
  // only the Neural Engine region dump of `functionName`. `files` lists a
  // folder's file names, or nil when it cannot be read. Pure, for testing.
  static func foldersToDelete(
    created: Set<String>, functionName: String, files: (String) -> [String]?
  ) -> [String] {
    created.sorted().filter { folder in
      guard let names = files(folder), !names.isEmpty else { return false }
      return names.allSatisfy { isRegionDump($0, of: functionName) }
    }
  }

  // `<function>_…_ANE_region_….bc.mlir` or
  // `compiler_options_<function>_…_ANE_region_….plist`. A prefix match: a
  // function named `decode` also matches `decode_cache_16384_…` files, which is
  // safe only because function loads are serialized (see above).
  static func isRegionDump(_ file: String, of functionName: String) -> Bool {
    guard file.contains("_ANE_region_") else { return false }
    return (file.hasPrefix("\(functionName)_") && file.hasSuffix(".bc.mlir"))
      || (file.hasPrefix("compiler_options_\(functionName)_") && file.hasSuffix(".plist"))
  }

  // `mpsgraph-<pid>-…` folders of this process.
  private static func ownFolderNames(in root: URL) -> Set<String> {
    let prefix = "mpsgraph-\(getpid())-"
    let names = (try? FileManager.default.contentsOfDirectory(atPath: root.path)) ?? []
    return Set(names.filter { $0.hasPrefix(prefix) })
  }

  private static func remove(_ name: String, in root: URL, functionName: String) {
    let folder = root.appendingPathComponent(name)
    let bytes =
      (try? FileManager.default.contentsOfDirectory(atPath: folder.path))?
      .compactMap {
        try? FileManager.default.attributesOfItem(
          atPath: folder.appendingPathComponent($0).path)[.size] as? Int
      }
      .reduce(0, +) ?? 0
    do {
      try FileManager.default.removeItem(at: folder)
      NSLog(
        "%@",
        "[LiteRT AppleCoreAI] Deleted MPSGraph temporary folder \(name) (\(bytes) bytes) "
          + "after loading '\(functionName)'"
      )
    } catch {
      NSLog(
        "%@",
        "[LiteRT AppleCoreAI] WARNING: could not delete MPSGraph temporary folder \(name) "
          + "after loading '\(functionName)': \(error)"
      )
    }
  }
}

// Runs the jobs of the bridge's async CoreAI calls on a dedicated concurrent
// dispatch queue instead of the Swift cooperative thread pool. The C entry
// points block their calling thread until the work finishes; keeping the work
// off the cooperative pool means that blocked callers, however many, never
// hold the threads the awaited work needs.
@available(macOS 27.0, iOS 27.0, *)
private final class BridgeTaskExecutor: TaskExecutor {
  static let shared = BridgeTaskExecutor()

  private let queue = DispatchQueue(
    label: "com.google.litert.apple_coreai.bridge",
    attributes: .concurrent,
    autoreleaseFrequency: .workItem
  )

  func enqueue(_ job: consuming ExecutorJob) {
    let qos = DispatchQoS(
      qosClass: DispatchQoS.QoSClass(
        rawValue: qos_class_t(UInt32(job.priority.rawValue))) ?? .default,
      relativePriority: 0
    )
    let unownedJob = UnownedJob(job)
    let executor = asUnownedTaskExecutor()
    queue.async(qos: qos) { unownedJob.runSynchronously(on: executor) }
  }
}

// Runs `operation` on `BridgeTaskExecutor` and blocks the calling thread until
// it finishes. The task is detached, so actor isolation is never inherited,
// and runs at the quality of service of the calling thread.
@available(macOS 27.0, iOS 27.0, *)
private func runBlocking<T>(
  _ operation: @escaping @Sendable () async throws -> T
) throws -> T {
  let box = AsyncResultBox<T>()
  let semaphore = DispatchSemaphore(value: 0)
  let priority = TaskPriority(rawValue: UInt8(truncatingIfNeeded: qos_class_self().rawValue))
  Task.detached(executorPreference: BridgeTaskExecutor.shared, priority: priority) {
    do {
      box.result = .success(try await operation())
    } catch {
      box.result = .failure(error)
    }
    semaphore.signal()
  }
  semaphore.wait()
  return try box.result!.get()
}

// Value wrappers stored inside generic `HandleBox<T>` allocations so C++ can
// retain and release them as opaque handles without registering concrete
// CoreAI-dependent classes in `__DATA,__objc_classlist`.
@available(macOS 27.0, iOS 27.0, *)
private struct InferenceFunctionWrapper: @unchecked Sendable {
  let function: InferenceFunction
  init(_ function: InferenceFunction) throws {
    guard function.descriptor.stateNames.isEmpty else {
      throw BridgeError("Stateful CoreAI functions are unsupported in v1")
    }
    self.function = function
  }
}

// Dimensionless IOSurfaces provide 64-byte aligned CPU storage while allowing
// CoreAI to bind the IOSurface directly for zero-copy execution.
@available(macOS 27.0, iOS 27.0, *)
private final class OwnedStorage: @unchecked Sendable {
  let surface: IOSurface?
  let data: UnsafeMutableRawPointer
  let capacity: Int
  private let mutex = NSLock()
  private var cpuLocks = 0
  private var running = false

  init(capacity: Int) throws {
    self.capacity = capacity
    let allocation = max(capacity, 1)
    if let surface = IOSurface(properties: [.allocSize: allocation]),
      surface.allocationSize >= allocation,
      UInt(bitPattern: surface.baseAddress) % 64 == 0
    {
      self.surface = surface
      self.data = surface.baseAddress
    } else {
      var pointer: UnsafeMutableRawPointer?
      guard posix_memalign(&pointer, 64, allocation) == 0, let pointer else {
        throw BridgeError("Unable to allocate owned tensor storage")
      }
      self.surface = nil
      self.data = pointer
    }
    try lockCPU()
    memset(data, 0, capacity)
    try unlockCPU()
  }

  deinit {
    if cpuLocks > 0 { _ = surface?.unlock(options: [], seed: nil) }
    if surface == nil { free(data) }
  }

  func lockCPU(mode: Int32 = 0) throws {
    guard mode >= 0 && mode <= 2 else { throw BridgeError("Invalid CPU lock mode") }
    mutex.lock()
    defer { mutex.unlock() }
    guard !running, cpuLocks < Int.max else {
      throw BridgeError("Owned storage is in use by inference or lock count overflowed")
    }
    if cpuLocks == 0, let surface {
      guard surface.lock(options: [], seed: nil) == 0 else {
        throw BridgeError("IOSurface CPU lock failed")
      }
    }
    cpuLocks += 1
  }

  func unlockCPU() throws {
    mutex.lock()
    defer { mutex.unlock() }
    guard cpuLocks > 0 else { throw BridgeError("Owned storage is not CPU locked") }
    if cpuLocks == 1, let surface {
      guard surface.unlock(options: [], seed: nil) == 0 else {
        throw BridgeError("IOSurface CPU unlock failed")
      }
    }
    cpuLocks -= 1
  }

  func beginRun() throws {
    mutex.lock()
    defer { mutex.unlock() }
    guard cpuLocks == 0, !running else {
      throw BridgeError("Owned storage is CPU locked or already in use by inference")
    }
    running = true
  }

  func endRun() {
    mutex.lock()
    running = false
    mutex.unlock()
  }

  func clear(_ buffer: BufferWrapper) throws {
    try withCopyAccess {
      if buffer.byteOffset == 0, buffer.capacity == capacity {
        memset(data, 0, capacity)
      } else if let ptr = buffer.data {
        memset(ptr, 0, buffer.capacity)
      }
    }
  }

  func withCopyAccess<T>(_ body: () throws -> T) throws -> T {
    if let surface {
      guard surface.lock(options: [], seed: nil) == 0 else {
        throw BridgeError("IOSurface copy lock failed")
      }
      defer { _ = surface.unlock(options: [], seed: nil) }
      return try body()
    }
    return try body()
  }
}

@available(macOS 27.0, iOS 27.0, *)
private struct BufferWrapper: @unchecked Sendable {
  let shape: [Int]
  let scalarType: NDArray.ScalarType
  let data: UnsafeMutableRawPointer?
  let byteCount: Int
  let storage: OwnedStorage?
  let byteOffset: Int
  let capacity: Int

  init(
    shape: [Int],
    scalarType: NDArray.ScalarType,
    data: UnsafeMutableRawPointer?,
    byteCount: Int,
    storage: OwnedStorage? = nil,
    byteOffset: Int = 0,
    capacity: Int? = nil
  ) {
    self.shape = shape
    self.scalarType = scalarType
    self.data = data
    self.byteCount = byteCount
    self.storage = storage
    self.byteOffset = byteOffset
    self.capacity = capacity ?? byteCount
  }

  func overlaps(_ other: BufferWrapper) -> Bool {
    guard byteCount > 0, other.byteCount > 0,
      let data, let otherData = other.data
    else { return false }
    let start = UInt(bitPattern: data)
    let otherStart = UInt(bitPattern: otherData)
    return start < otherStart + UInt(other.byteCount)
      && otherStart < start + UInt(byteCount)
  }
}

@available(macOS 27.0, iOS 27.0, *)
private func dtypeInfo(_ dtype: String) throws -> (NDArray.ScalarType, Int) {
  switch dtype {
  case "float32": return (.float32, 4)
  case "float16": return (.float16, 2)
  case "int64": return (.int64, 8)
  case "int32": return (.int32, 4)
  case "int16": return (.int16, 2)
  case "int8": return (.int8, 1)
  case "uint64": return (.uint64, 8)
  case "uint32": return (.uint32, 4)
  case "uint16": return (.uint16, 2)
  case "uint8": return (.uint8, 1)
  case "bool": return (.bool, 1)
  default: throw BridgeError("Unsupported dtype: \(dtype)")
  }
}

@available(macOS 27.0, iOS 27.0, *)
private func bufferLayout(
  _ shape: UnsafePointer<Int32>?,
  _ rank: Int32,
  _ dtype: String
) throws -> (shape: [Int], type: NDArray.ScalarType, bytes: Int, elementBytes: Int) {
  guard rank >= 0, rank <= 8, rank == 0 || shape != nil else {
    throw BridgeError("Invalid tensor rank or shape pointer")
  }
  let dimensions = (0..<Int(rank)).map { Int(shape![$0]) }
  guard dimensions.allSatisfy({ $0 >= 0 }) else {
    throw BridgeError("Dynamic or negative tensor dimensions are unsupported")
  }
  let (type, elementBytes) = try dtypeInfo(dtype)
  var bytes = dimensions.contains(0) ? 0 : elementBytes
  if bytes != 0 {
    for dimension in dimensions {
      let (product, overflow) = bytes.multipliedReportingOverflow(by: dimension)
      guard !overflow else { throw BridgeError("Tensor byte size overflow") }
      bytes = product
    }
  }
  return (dimensions, type, bytes, elementBytes)
}

// `@inline(never)` keeps `CoreAI` type-metadata access inside this
// `@available`-guarded callee rather than hoisting it into the `@_cdecl` frame.
@available(macOS 27.0, iOS 27.0, *)
@inline(never)
private func coreAiOwnedBufferCreateImpl(
  shape: UnsafePointer<Int32>?,
  rank: Int32,
  dtype: UnsafePointer<CChar>?,
  capacity: UInt,
  errorMsg: UnsafeMutablePointer<UnsafePointer<CChar>?>?
) -> OpaquePointer? {
  do {
    guard let dtype else { throw BridgeError("Null dtype string") }
    let layout = try bufferLayout(shape, rank, String(cString: dtype))
    guard let count = Int(exactly: capacity), count >= layout.bytes else {
      throw BridgeError("Owned buffer capacity is too small or overflows Int")
    }
    let storage = try OwnedStorage(capacity: count)
    let buffer = BufferWrapper(
      shape: layout.shape,
      scalarType: layout.type,
      data: storage.data,
      byteCount: layout.bytes,
      storage: storage,
      capacity: count
    )
    return retainHandle(buffer)
  } catch {
    setError(errorMsg, "CoreAI owned allocation error: \(error)")
    return nil
  }
}

@_cdecl("CoreAiOwnedBufferCreate")
public func CoreAiOwnedBufferCreate(
  shape: UnsafePointer<Int32>?,
  rank: Int32,
  dtype: UnsafePointer<CChar>?,
  capacity: UInt,
  errorMsg: UnsafeMutablePointer<UnsafePointer<CChar>?>?
) -> OpaquePointer? {
  clearError(errorMsg)
  guard #available(macOS 27.0, iOS 27.0, *) else {
    setError(errorMsg, unavailableCoreAIMessage)
    return nil
  }
  return autoreleasepool {
    coreAiOwnedBufferCreateImpl(
      shape: shape,
      rank: rank,
      dtype: dtype,
      capacity: capacity,
      errorMsg: errorMsg
    )
  }
}

// `@inline(never)` keeps `CoreAI` metadata access inside the `@available` frame.
@available(macOS 27.0, iOS 27.0, *)
@inline(never)
private func coreAiOwnedBufferViewImpl(
  handle: OpaquePointer?,
  shape: UnsafePointer<Int32>?,
  rank: Int32,
  dtype: UnsafePointer<CChar>?,
  byteOffset: UInt,
  capacity: UInt,
  errorMsg: UnsafeMutablePointer<UnsafePointer<CChar>?>?
) -> OpaquePointer? {
  do {
    guard let handle, let dtype else { throw BridgeError("Null buffer handle or dtype") }
    let parent = try borrowHandle(handle, as: BufferWrapper.self)
    let layout = try bufferLayout(shape, rank, String(cString: dtype))
    guard let storage = parent.storage,
      let offset = Int(exactly: byteOffset),
      let count = Int(exactly: capacity),
      offset <= parent.capacity,
      count <= parent.capacity - offset,
      layout.bytes <= count,
      (parent.byteOffset + offset) % layout.elementBytes == 0
    else {
      throw BridgeError("Invalid owned view offset, alignment or capacity")
    }
    let start = parent.byteOffset + offset
    let buffer = BufferWrapper(
      shape: layout.shape,
      scalarType: layout.type,
      data: storage.data.advanced(by: start),
      byteCount: layout.bytes,
      storage: storage,
      byteOffset: start,
      capacity: count
    )
    return retainHandle(buffer)
  } catch {
    setError(errorMsg, "CoreAI owned view error: \(error)")
    return nil
  }
}

@_cdecl("CoreAiOwnedBufferView")
public func CoreAiOwnedBufferView(
  handle: OpaquePointer?,
  shape: UnsafePointer<Int32>?,
  rank: Int32,
  dtype: UnsafePointer<CChar>?,
  byteOffset: UInt,
  capacity: UInt,
  errorMsg: UnsafeMutablePointer<UnsafePointer<CChar>?>?
) -> OpaquePointer? {
  clearError(errorMsg)
  guard #available(macOS 27.0, iOS 27.0, *) else {
    setError(errorMsg, unavailableCoreAIMessage)
    return nil
  }
  return coreAiOwnedBufferViewImpl(
    handle: handle,
    shape: shape,
    rank: rank,
    dtype: dtype,
    byteOffset: byteOffset,
    capacity: capacity,
    errorMsg: errorMsg
  )
}

@available(macOS 27.0, iOS 27.0, *)
private func ownedAction(
  _ handle: OpaquePointer?,
  _ errorMsg: UnsafeMutablePointer<UnsafePointer<CChar>?>?,
  _ body: (BufferWrapper, OwnedStorage) throws -> Void
) -> Int32 {
  do {
    guard let handle else { throw BridgeError("Null owned buffer handle") }
    let buffer = try borrowHandle(handle, as: BufferWrapper.self)
    guard let storage = buffer.storage else { throw BridgeError("Buffer does not own storage") }
    try body(buffer, storage)
    return 0
  } catch {
    setError(errorMsg, "CoreAI owned storage error: \(error)")
    return -1
  }
}

@available(macOS 27.0, iOS 27.0, *)
@inline(never)
private func coreAiOwnedBufferLockImpl(
  handle: OpaquePointer?,
  mode: Int32,
  pointer: UnsafeMutablePointer<UnsafeMutableRawPointer?>?,
  errorMsg: UnsafeMutablePointer<UnsafePointer<CChar>?>?
) -> Int32 {
  ownedAction(handle, errorMsg) { buffer, storage in
    guard let pointer else { throw BridgeError("Null output pointer") }
    try storage.lockCPU(mode: mode)
    pointer.pointee = buffer.data
  }
}

@_cdecl("CoreAiOwnedBufferLock")
public func CoreAiOwnedBufferLock(
  handle: OpaquePointer?,
  mode: Int32,
  pointer: UnsafeMutablePointer<UnsafeMutableRawPointer?>?,
  errorMsg: UnsafeMutablePointer<UnsafePointer<CChar>?>?
) -> Int32 {
  pointer?.pointee = nil
  clearError(errorMsg)
  guard #available(macOS 27.0, iOS 27.0, *) else {
    setError(errorMsg, unavailableCoreAIMessage)
    return -1
  }
  return coreAiOwnedBufferLockImpl(
    handle: handle,
    mode: mode,
    pointer: pointer,
    errorMsg: errorMsg
  )
}

@available(macOS 27.0, iOS 27.0, *)
@inline(never)
private func coreAiOwnedBufferUnlockImpl(
  handle: OpaquePointer?,
  errorMsg: UnsafeMutablePointer<UnsafePointer<CChar>?>?
) -> Int32 {
  ownedAction(handle, errorMsg) { _, storage in try storage.unlockCPU() }
}

@_cdecl("CoreAiOwnedBufferUnlock")
public func CoreAiOwnedBufferUnlock(
  handle: OpaquePointer?,
  errorMsg: UnsafeMutablePointer<UnsafePointer<CChar>?>?
) -> Int32 {
  clearError(errorMsg)
  guard #available(macOS 27.0, iOS 27.0, *) else {
    setError(errorMsg, unavailableCoreAIMessage)
    return -1
  }
  return coreAiOwnedBufferUnlockImpl(handle: handle, errorMsg: errorMsg)
}

@available(macOS 27.0, iOS 27.0, *)
@inline(never)
private func coreAiOwnedBufferClearImpl(
  handle: OpaquePointer?,
  errorMsg: UnsafeMutablePointer<UnsafePointer<CChar>?>?
) -> Int32 {
  ownedAction(handle, errorMsg) { buffer, storage in
    try storage.beginRun()
    defer { storage.endRun() }
    try storage.clear(buffer)
  }
}

@_cdecl("CoreAiOwnedBufferClear")
public func CoreAiOwnedBufferClear(
  handle: OpaquePointer?,
  errorMsg: UnsafeMutablePointer<UnsafePointer<CChar>?>?
) -> Int32 {
  clearError(errorMsg)
  guard #available(macOS 27.0, iOS 27.0, *) else {
    setError(errorMsg, unavailableCoreAIMessage)
    return -1
  }
  return coreAiOwnedBufferClearImpl(handle: handle, errorMsg: errorMsg)
}

@available(macOS 27.0, iOS 27.0, *)
@inline(never)
private func coreAiOwnedBufferStorageKindImpl(handle: OpaquePointer?) -> Int32 {
  guard let handle,
    let buffer = try? borrowHandle(handle, as: BufferWrapper.self),
    let storage = buffer.storage
  else {
    return -1
  }
  return storage.surface == nil ? 0 : 1
}

@_cdecl("CoreAiOwnedBufferStorageKind")
public func CoreAiOwnedBufferStorageKind(handle: OpaquePointer?) -> Int32 {
  guard #available(macOS 27.0, iOS 27.0, *) else { return -1 }
  return coreAiOwnedBufferStorageKindImpl(handle: handle)
}

@available(macOS 27.0, iOS 27.0, *)
private func copyBytes(
  shape: [Int],
  strides: [Int],
  elementBytes: Int,
  source: UnsafeRawPointer,
  destination: UnsafeMutableRawPointer,
  toArray: Bool
) {
  if shape.contains(0) { return }
  var count = 1
  var dense = true
  for axis in shape.indices.reversed() {
    if shape[axis] > 1 && strides[axis] != count { dense = false }
    count *= shape[axis]
  }
  if dense {
    memcpy(destination, source, count * elementBytes)
    return
  }
  for linear in 0..<count {
    var remaining = linear
    var offset = 0
    for axis in shape.indices.reversed() {
      offset += (remaining % shape[axis]) * strides[axis]
      remaining /= shape[axis]
    }
    memcpy(
      destination.advanced(by: (toArray ? offset : linear) * elementBytes),
      source.advanced(by: (toArray ? linear : offset) * elementBytes),
      elementBytes
    )
  }
}

@available(macOS 27.0, iOS 27.0, *)
private func copiedInputFromMemory(_ buffer: BufferWrapper) -> NDArray {
  var array = NDArray(shape: buffer.shape, scalarType: buffer.scalarType)
  if buffer.byteCount == 0 { return array }
  let strides = array.strides
  let elementBytes = buffer.byteCount / buffer.shape.reduce(1, *)
  let view = array.mutableRawView()
  var storage = view.mutableBytes
  storage.withUnsafeMutableBytes { bytes in
    copyBytes(
      shape: buffer.shape,
      strides: strides,
      elementBytes: elementBytes,
      source: buffer.data!,
      destination: bytes.baseAddress!,
      toArray: true
    )
  }
  return array
}

@available(macOS 27.0, iOS 27.0, *)
private func copyOutputToMemory(_ array: NDArray, to buffer: BufferWrapper) throws {
  guard array.shape == buffer.shape,
    array.scalarType == buffer.scalarType,
    array.interleaveLayout == nil
  else {
    throw BridgeError("Output shape, dtype or interleave layout does not match buffer")
  }
  if buffer.byteCount == 0 { return }
  let elementBytes = buffer.byteCount / buffer.shape.reduce(1, *)
  array.rawView().bytes.withUnsafeBytes { bytes in
    copyBytes(
      shape: buffer.shape,
      strides: array.strides,
      elementBytes: elementBytes,
      source: bytes.baseAddress!,
      destination: buffer.data!,
      toArray: false
    )
  }
}

@available(macOS 27.0, iOS 27.0, *)
private func copiedInput(_ buffer: BufferWrapper) throws -> NDArray {
  if let storage = buffer.storage {
    return try storage.withCopyAccess { copiedInputFromMemory(buffer) }
  }
  return copiedInputFromMemory(buffer)
}

@available(macOS 27.0, iOS 27.0, *)
private func copyOutput(_ array: NDArray, to buffer: BufferWrapper) throws {
  if let storage = buffer.storage {
    try storage.withCopyAccess { try copyOutputToMemory(array, to: buffer) }
  } else {
    try copyOutputToMemory(array, to: buffer)
  }
}

@available(macOS 27.0, iOS 27.0, *)
private struct ModelState: @unchecked Sendable {
  var model: AIModel?
  var bookmark: Data
  let url: URL
  let options: SpecializationOptions
  var reloadGeneration: UInt64 = 0
}

@available(macOS 27.0, iOS 27.0, *)
@discardableResult
private func evictModelCache(
  bookmark: Data,
  url: URL,
  options: SpecializationOptions,
  logErrors: Bool = false,
  verifyEvicted: Bool = false
) -> Bool {
  do {
    try AIModelCache.deleteEntry(referencedBy: bookmark)
  } catch {
    if logErrors {
      NSLog("%@", "[LiteRT AppleCoreAI] AIModelCache.deleteEntry(referencedBy:) error: \(error)")
    }
  }
  do {
    try AIModelCache.default.deleteEntry(for: url, options: options)
  } catch {
    if logErrors {
      NSLog("%@", "[LiteRT AppleCoreAI] AIModelCache.default.deleteEntry(for:options:) error: \(error)")
    }
  }
  do {
    try AIModelCache.default.deleteEntries(for: url)
  } catch {
    if logErrors {
      NSLog("%@", "[LiteRT AppleCoreAI] AIModelCache.default.deleteEntries(for:) error: \(error)")
    }
  }
  if !verifyEvicted {
    return true
  }
  let stillPresent = autoreleasepool {
    (try? AIModel(resolvingBookmark: bookmark)) != nil
  }
  if stillPresent {
    NSLog(
      "%@",
      "[LiteRT AppleCoreAI] WARNING: AIModelCache.default entry for '\(url.lastPathComponent)' "
        + "is still present after deleteEntry"
    )
    return false
  }
  return true
}

// `@inline(never)` keeps `CoreAI` metadata access inside the `@available` frame.
@available(macOS 27.0, iOS 27.0, *)
@inline(never)
private func coreAiModelLoadImpl(
  path: UnsafePointer<CChar>?,
  computeUnit: Int32,
  keepModelCache: Int32,
  errorMsg: UnsafeMutablePointer<UnsafePointer<CChar>?>?
) -> OpaquePointer? {
  do {
    guard let path else { throw BridgeError("Null model path") }
    let url = URL(fileURLWithPath: String(cString: path))
    // Matches `LiteRtAppleCoreAiComputeUnit` in `litert_apple_coreai_options.h`:
    //   0 = Auto, 1 = Cpu, 2 = Gpu, 3 = NeuralEngine.
    let options: SpecializationOptions
    switch computeUnit {
    case 0:
      options = .default
    case 1:
      options = .cpuOnly
    case 2:
      options = SpecializationOptions(preferredComputeUnitKind: .gpu)
    case 3:
      options = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
    default:
      throw BridgeError("Invalid Apple CoreAI compute unit: \(computeUnit)")
    }
    // Apple's loader for both `.aimodel` and compiled `.aimodelc` bundles; it
    // specializes if needed and caches in `AIModelCache.default` under the
    // default policy, which purges on storage pressure and on source change.
    let (model, bookmark) = try runBlocking {
      let loaded = try await AIModel(contentsOf: url, options: options)
      return (loaded, loaded.bookmarkData)
    }
    let state = ModelState(model: model, bookmark: bookmark, url: url, options: options)
    let onDeinit: (@Sendable (inout ModelState) -> Void)?
    if keepModelCache == 0 {
      onDeinit = { finalState in
        // Release `AIModel` inside an `autoreleasepool` before deleting so
        // CoreAI does not keep the cache entry pinned open during eviction.
        autoreleasepool {
          finalState.model = nil
        }
        evictModelCache(
          bookmark: finalState.bookmark,
          url: finalState.url,
          options: finalState.options,
          verifyEvicted: true
        )
      }
    } else {
      onDeinit = nil
    }
    return retainLockedHandle(state, onDeinit: onDeinit)
  } catch {
    setError(errorMsg, "CoreAI load error: \(error)")
    return nil
  }
}

@_cdecl("CoreAiModelLoad")
public func CoreAiModelLoad(
  path: UnsafePointer<CChar>?,
  computeUnit: Int32,
  keepModelCache: Int32,
  errorMsg: UnsafeMutablePointer<UnsafePointer<CChar>?>?
) -> OpaquePointer? {
  clearError(errorMsg)
  guard #available(macOS 27.0, iOS 27.0, *) else {
    setError(errorMsg, unavailableCoreAIMessage)
    return nil
  }
  return autoreleasepool {
    coreAiModelLoadImpl(
      path: path,
      computeUnit: computeUnit,
      keepModelCache: keepModelCache,
      errorMsg: errorMsg
    )
  }
}

@_cdecl("CoreAiModelDestroy")
public func CoreAiModelDestroy(modelHandle: OpaquePointer?) {
  releaseHandle(modelHandle)
}

@available(macOS 27.0, iOS 27.0, *)
@inline(never)
private func coreAiModelLoadFunctionImpl(
  modelHandle: OpaquePointer?,
  functionName: UnsafePointer<CChar>?,
  errorMsg: UnsafeMutablePointer<UnsafePointer<CChar>?>?
) -> OpaquePointer? {
  do {
    guard let modelHandle, let functionName else {
      throw BridgeError("Null model handle or function name")
    }
    let box = try borrowLockedHandle(modelHandle, as: ModelState.self)
    let nameString = String(cString: functionName)
    // `AIModelCache.default` (`~/Library/Caches/coreai-cache/`) and `aned`'s
    // precompiled ANE cache (`/Library/Caches/com.apple.aned/`) can get out
    // of sync when macOS evicts `aned`'s cache under disk pressure while
    // `AIModelCache.default` still retains the specialized `.aimodelx` entry.
    // In that state `loadFunction` fails with `nilError` instead of
    // recompiling. Evict the `AIModelCache.default` entry and reload
    // `AIModel` once so CoreAI re-invokes `ANECompilerService` to repopulate
    // `aned`'s cache, then retry `loadFunction`.
    let function = try loadFunctionWithEvictAndRetry(
      box: box,
      getModel: { $0.model },
      getGeneration: { $0.reloadGeneration },
      loadFunction: { model in
        try MPSGraphTempFolders.cleaningUp(afterLoadingFunction: nameString) {
          try model.loadFunction(named: nameString)
        }
      },
      notFoundError: BridgeError("Function not found: \(nameString)"),
      evictAndReload: { state, firstError in
        NSLog(
          "%@",
          "[LiteRT AppleCoreAI] loadFunction('\(nameString)') failed (\(firstError)); "
            + "evicting AIModelCache.default entry for '\(state.url.lastPathComponent)' "
            + "and reloading model to repopulate ANE cache"
        )
        let url = state.url
        let options = state.options
        let oldBookmark = state.bookmark
        // Advance `reloadGeneration` even if reloading throws so subsequent
        // calls surface the recorded reload error instead of retrying a nil
        // model.
        state.reloadGeneration &+= 1
        autoreleasepool {
          state.model = nil
        }
        let evicted = evictModelCache(
          bookmark: oldBookmark,
          url: url,
          options: options,
          logErrors: true,
          verifyEvicted: true
        )
        if !evicted {
          NSLog(
            "%@",
            "[LiteRT AppleCoreAI] WARNING: single-entry eviction left '\(url.lastPathComponent)' "
              + "in AIModelCache.default; skipping global deleteAll() to preserve unrelated cached models"
          )
        }
        let (reloaded, newBookmark) = try runBlocking {
          let loaded = try await AIModel(contentsOf: url, options: options)
          return (loaded, loaded.bookmarkData)
        }
        state.model = reloaded
        state.bookmark = newBookmark
        return reloaded
      },
      onRetrySuccess: {
        NSLog(
          "%@",
          "[LiteRT AppleCoreAI] loadFunction('\(nameString)') succeeded after cache eviction and reload"
        )
      }
    )
    let wrapper = try InferenceFunctionWrapper(function)
    return retainHandle(wrapper)
  } catch {
    setError(errorMsg, "CoreAI load function error: \(error)")
    return nil
  }
}

@_cdecl("CoreAiModelLoadFunction")
public func CoreAiModelLoadFunction(
  modelHandle: OpaquePointer?,
  functionName: UnsafePointer<CChar>?,
  errorMsg: UnsafeMutablePointer<UnsafePointer<CChar>?>?
) -> OpaquePointer? {
  clearError(errorMsg)
  guard #available(macOS 27.0, iOS 27.0, *) else {
    setError(errorMsg, unavailableCoreAIMessage)
    return nil
  }
  return autoreleasepool {
    coreAiModelLoadFunctionImpl(
      modelHandle: modelHandle,
      functionName: functionName,
      errorMsg: errorMsg
    )
  }
}

@_cdecl("CoreAiFunctionDestroy")
public func CoreAiFunctionDestroy(functionHandle: OpaquePointer?) {
  releaseHandle(functionHandle)
}

// `@inline(never)` keeps `CoreAI` metadata access inside the `@available` frame.
@available(macOS 27.0, iOS 27.0, *)
@inline(never)
private func coreAiBufferCreateImpl(
  shape: UnsafePointer<Int32>?,
  rank: Int32,
  dtype: UnsafePointer<CChar>?,
  dataPtr: UnsafeMutableRawPointer?,
  capacity: UInt,
  errorMsg: UnsafeMutablePointer<UnsafePointer<CChar>?>?
) -> OpaquePointer? {
  do {
    guard let dtype else { throw BridgeError("Null dtype string") }
    let layout = try bufferLayout(shape, rank, String(cString: dtype))
    guard UInt(layout.bytes) <= capacity, layout.bytes == 0 || dataPtr != nil else {
      throw BridgeError("Tensor exceeds buffer capacity or has null storage")
    }
    if layout.bytes > 0 {
      let address = UInt(bitPattern: dataPtr!)
      guard address % UInt(layout.elementBytes) == 0,
        !address.addingReportingOverflow(UInt(layout.bytes)).overflow
      else {
        throw BridgeError("Misaligned buffer or address overflow")
      }
    }
    let wrapper = BufferWrapper(
      shape: layout.shape,
      scalarType: layout.type,
      data: dataPtr,
      byteCount: layout.bytes
    )
    return retainHandle(wrapper)
  } catch {
    setError(errorMsg, "CoreAI buffer error: \(error)")
    return nil
  }
}

@_cdecl("CoreAiBufferCreate")
public func CoreAiBufferCreate(
  shape: UnsafePointer<Int32>?,
  rank: Int32,
  dtype: UnsafePointer<CChar>?,
  dataPtr: UnsafeMutableRawPointer?,
  capacity: UInt,
  errorMsg: UnsafeMutablePointer<UnsafePointer<CChar>?>?
) -> OpaquePointer? {
  clearError(errorMsg)
  guard #available(macOS 27.0, iOS 27.0, *) else {
    setError(errorMsg, unavailableCoreAIMessage)
    return nil
  }
  return coreAiBufferCreateImpl(
    shape: shape,
    rank: rank,
    dtype: dtype,
    dataPtr: dataPtr,
    capacity: capacity,
    errorMsg: errorMsg
  )
}

@_cdecl("CoreAiBufferDestroy")
public func CoreAiBufferDestroy(bufferHandle: OpaquePointer?) {
  releaseHandle(bufferHandle)
}

@available(macOS 27.0, iOS 27.0, *)
@inline(never)
private func coreAiFunctionRunBuffersImpl(
  functionHandle: OpaquePointer?,
  inputNames: UnsafePointer<UnsafePointer<CChar>?>?,
  inputs: UnsafePointer<OpaquePointer?>?,
  numInputs: Int32,
  outputNames: UnsafePointer<UnsafePointer<CChar>?>?,
  outputs: UnsafePointer<OpaquePointer?>?,
  numOutputs: Int32,
  useBorrowedIO: Int32,
  errorMsg: UnsafeMutablePointer<UnsafePointer<CChar>?>?
) -> Int32 {
  guard let functionHandle,
    numInputs >= 0,
    numOutputs >= 0,
    numInputs == 0 || (inputNames != nil && inputs != nil),
    numOutputs == 0 || (outputNames != nil && outputs != nil)
  else {
    setError(errorMsg, "Invalid function handle or input/output arrays")
    return -1
  }
  let wrapper: InferenceFunctionWrapper
  do {
    wrapper = try borrowHandle(functionHandle, as: InferenceFunctionWrapper.self)
  } catch {
    setError(errorMsg, "Invalid function handle: \(error)")
    return -1
  }
  var inputKeys = [String]()
  var inputBuffers = [BufferWrapper]()
  inputKeys.reserveCapacity(Int(numInputs))
  inputBuffers.reserveCapacity(Int(numInputs))
  for i in 0..<Int(numInputs) {
    guard let namePtr = inputNames![i], let handle = inputs![i],
      let buffer = try? borrowHandle(handle, as: BufferWrapper.self)
    else {
      setError(errorMsg, "Null or invalid input name or buffer handle at index \(i)")
      return -1
    }
    inputKeys.append(String(cString: namePtr))
    inputBuffers.append(buffer)
  }
  var outputKeys = [String]()
  var outputBuffers = [BufferWrapper]()
  outputKeys.reserveCapacity(Int(numOutputs))
  outputBuffers.reserveCapacity(Int(numOutputs))
  for i in 0..<Int(numOutputs) {
    guard let namePtr = outputNames![i], let handle = outputs![i],
      let buffer = try? borrowHandle(handle, as: BufferWrapper.self)
    else {
      setError(errorMsg, "Null or invalid output name or buffer handle at index \(i)")
      return -1
    }
    outputKeys.append(String(cString: namePtr))
    outputBuffers.append(buffer)
  }

  var reserved = [OwnedStorage]()
  var seen = Set<ObjectIdentifier>()
  defer { for storage in reserved { storage.endRun() } }
  do {
    for buffer in inputBuffers + outputBuffers {
      if let storage = buffer.storage, seen.insert(ObjectIdentifier(storage)).inserted {
        try storage.beginRun()
        reserved.append(storage)
      }
    }
  } catch {
    setError(errorMsg, "CoreAI storage reservation error: \(error)")
    return -1
  }

  let overlaps = outputBuffers.enumerated().contains { index, output in
    inputBuffers.contains { output.overlaps($0) }
      || outputBuffers.prefix(index).contains { output.overlaps($0) }
  }
  let borrow = useBorrowedIO != 0 && !overlaps

  do {
    try runBlocking { [inputKeys, inputBuffers, outputKeys, outputBuffers] in
      let function = wrapper.function
      if borrow {
        var inputViews = InferenceFunction.Inputs()
        for (name, buffer) in zip(inputKeys, inputBuffers) {
          if let surface = buffer.storage?.surface {
            inputViews.insert(
              _overrideLifetime(
                NDArray.RawView(
                  ioSurface: surface,
                  byteOffset: buffer.byteOffset,
                  scalarType: buffer.scalarType,
                  shape: buffer.shape
                ),
                borrowing: inputBuffers
              ),
              for: name
            )
            continue
          }
          // `inputBuffers` (and `outputBuffers` below) do not own
          // caller-provided host memory; borrowing them only anchors the
          // non-escapable view scopes, while the C++ caller keeps the backing
          // memory alive for the entire blocking `runBlocking` call.
          let bytes =
            buffer.byteCount == 0
            ? RawSpan()
            : RawSpan(_unsafeStart: buffer.data!, byteCount: buffer.byteCount)
          inputViews.insert(
            _overrideLifetime(
              NDArray.RawView(
                bytes: bytes,
                scalarType: buffer.scalarType,
                shape: buffer.shape
              ),
              borrowing: inputBuffers
            ),
            for: name
          )
        }
        var outputViews = InferenceFunction.MutableViews()
        for (name, buffer) in zip(outputKeys, outputBuffers) {
          if let surface = buffer.storage?.surface {
            outputViews.insert(
              _overrideLifetime(
                NDArray.MutableRawView(
                  ioSurface: surface,
                  byteOffset: buffer.byteOffset,
                  scalarType: buffer.scalarType,
                  shape: buffer.shape
                ),
                borrowing: outputBuffers
              ),
              for: name
            )
            continue
          }
          let bytes =
            buffer.byteCount == 0
            ? MutableRawSpan()
            : MutableRawSpan(_unsafeStart: buffer.data!, byteCount: buffer.byteCount)
          outputViews.insert(
            _overrideLifetime(
              NDArray.MutableRawView(
                mutableBytes: bytes,
                scalarType: buffer.scalarType,
                shape: buffer.shape
              ),
              borrowing: outputBuffers
            ),
            for: name
          )
        }
        _ = try await function.run(inputs: inputViews, outputViews: consume outputViews)
      } else {
        var inputDict = [String: NDArray]()
        for (name, buffer) in zip(inputKeys, inputBuffers) {
          inputDict[name] = try copiedInput(buffer)
        }
        var results = try await function.run(inputs: inputDict)
        for (name, buffer) in zip(outputKeys, outputBuffers) {
          guard let result = results.remove(name)?.ndArray else {
            throw BridgeError("Expected output not produced: \(name)")
          }
          try copyOutput(result, to: buffer)
        }
      }
    }
    return 0
  } catch {
    setError(errorMsg, "CoreAI execution error: \(error)")
    return -1
  }
}

@_cdecl("CoreAiFunctionRunBuffers")
public func CoreAiFunctionRunBuffers(
  functionHandle: OpaquePointer?,
  inputNames: UnsafePointer<UnsafePointer<CChar>?>?,
  inputs: UnsafePointer<OpaquePointer?>?,
  numInputs: Int32,
  outputNames: UnsafePointer<UnsafePointer<CChar>?>?,
  outputs: UnsafePointer<OpaquePointer?>?,
  numOutputs: Int32,
  useBorrowedIO: Int32,
  errorMsg: UnsafeMutablePointer<UnsafePointer<CChar>?>?
) -> Int32 {
  clearError(errorMsg)
  guard #available(macOS 27.0, iOS 27.0, *) else {
    setError(errorMsg, unavailableCoreAIMessage)
    return -1
  }
  return coreAiFunctionRunBuffersImpl(
    functionHandle: functionHandle,
    inputNames: inputNames,
    inputs: inputs,
    numInputs: numInputs,
    outputNames: outputNames,
    outputs: outputs,
    numOutputs: numOutputs,
    useBorrowedIO: useBorrowedIO,
    errorMsg: errorMsg
  )
}

@available(macOS 27.0, iOS 27.0, *)
@inline(never)
private func coreAiFunctionGetNumInputsImpl(functionHandle: OpaquePointer?) -> Int32 {
  guard let functionHandle,
    let wrapper = try? borrowHandle(functionHandle, as: InferenceFunctionWrapper.self)
  else {
    return 0
  }
  return Int32(wrapper.function.descriptor.inputNames.count)
}

@_cdecl("CoreAiFunctionGetNumInputs")
public func CoreAiFunctionGetNumInputs(functionHandle: OpaquePointer?) -> Int32 {
  guard #available(macOS 27.0, iOS 27.0, *) else { return 0 }
  return coreAiFunctionGetNumInputsImpl(functionHandle: functionHandle)
}

@available(macOS 27.0, iOS 27.0, *)
@inline(never)
private func coreAiFunctionGetInputNameImpl(
  functionHandle: OpaquePointer?,
  index: Int32,
  nameBuf: UnsafeMutablePointer<CChar>?,
  maxLen: Int32
) -> Int32 {
  guard let functionHandle, let nameBuf, maxLen > 0,
    let wrapper = try? borrowHandle(functionHandle, as: InferenceFunctionWrapper.self)
  else {
    return -1
  }
  let names = wrapper.function.descriptor.inputNames
  guard index >= 0 && index < names.count else { return -1 }
  let name = names[Int(index)]
  guard name.utf8.count < Int(maxLen) else { return -1 }
  name.withCString { srcPtr in
    strncpy(nameBuf, srcPtr, Int(maxLen) - 1)
    nameBuf[Int(maxLen) - 1] = 0
  }
  return 0
}

@_cdecl("CoreAiFunctionGetInputName")
public func CoreAiFunctionGetInputName(
  functionHandle: OpaquePointer?,
  index: Int32,
  nameBuf: UnsafeMutablePointer<CChar>?,
  maxLen: Int32
) -> Int32 {
  guard #available(macOS 27.0, iOS 27.0, *) else { return -1 }
  return coreAiFunctionGetInputNameImpl(
    functionHandle: functionHandle,
    index: index,
    nameBuf: nameBuf,
    maxLen: maxLen
  )
}

@available(macOS 27.0, iOS 27.0, *)
@inline(never)
private func coreAiFunctionGetNumOutputsImpl(functionHandle: OpaquePointer?) -> Int32 {
  guard let functionHandle,
    let wrapper = try? borrowHandle(functionHandle, as: InferenceFunctionWrapper.self)
  else {
    return 0
  }
  return Int32(wrapper.function.descriptor.outputNames.count)
}

@_cdecl("CoreAiFunctionGetNumOutputs")
public func CoreAiFunctionGetNumOutputs(functionHandle: OpaquePointer?) -> Int32 {
  guard #available(macOS 27.0, iOS 27.0, *) else { return 0 }
  return coreAiFunctionGetNumOutputsImpl(functionHandle: functionHandle)
}

@available(macOS 27.0, iOS 27.0, *)
@inline(never)
private func coreAiFunctionGetOutputNameImpl(
  functionHandle: OpaquePointer?,
  index: Int32,
  nameBuf: UnsafeMutablePointer<CChar>?,
  maxLen: Int32
) -> Int32 {
  guard let functionHandle, let nameBuf, maxLen > 0,
    let wrapper = try? borrowHandle(functionHandle, as: InferenceFunctionWrapper.self)
  else {
    return -1
  }
  let names = wrapper.function.descriptor.outputNames
  guard index >= 0 && index < names.count else { return -1 }
  let name = names[Int(index)]
  guard name.utf8.count < Int(maxLen) else { return -1 }
  name.withCString { srcPtr in
    strncpy(nameBuf, srcPtr, Int(maxLen) - 1)
    nameBuf[Int(maxLen) - 1] = 0
  }
  return 0
}

@_cdecl("CoreAiFunctionGetOutputName")
public func CoreAiFunctionGetOutputName(
  functionHandle: OpaquePointer?,
  index: Int32,
  nameBuf: UnsafeMutablePointer<CChar>?,
  maxLen: Int32
) -> Int32 {
  guard #available(macOS 27.0, iOS 27.0, *) else { return -1 }
  return coreAiFunctionGetOutputNameImpl(
    functionHandle: functionHandle,
    index: index,
    nameBuf: nameBuf,
    maxLen: maxLen
  )
}
