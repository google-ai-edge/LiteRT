/*
 * Copyright 2025 Google LLC.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.google.ai.edge.litert

import java.nio.ByteBuffer

/** TensorBuffer represents the raw memory where tensor data is stored. */
class TensorBuffer internal constructor(handle: Long) : JniHandle(handle) {
  // TODO(niuchl): Add support for different types of tensor buffers.
  // TODO(niuchl): Add tests for different element types.

  @Throws(LiteRtException::class)
  fun writeInt(data: IntArray) {
    assertNotDestroyed()

    nativeWriteInt(handle, data)
  }

  @Throws(LiteRtException::class)
  fun writeInt16(data: ShortArray) {
    assertNotDestroyed()

    nativeWriteInt16(handle, data)
  }

  @Throws(LiteRtException::class)
  fun writeFloat(data: FloatArray) {
    assertNotDestroyed()

    nativeWriteFloat(handle, data)
  }

  @Throws(LiteRtException::class)
  fun writeInt8(data: ByteArray) {
    assertNotDestroyed()

    nativeWriteInt8(handle, data)
  }

  @Throws(LiteRtException::class)
  fun writeBoolean(data: BooleanArray) {
    assertNotDestroyed()

    nativeWriteBoolean(handle, data)
  }

  @Throws(LiteRtException::class)
  fun writeLong(data: LongArray) {
    assertNotDestroyed()

    nativeWriteLong(handle, data)
  }

  /**
   * Writes the remaining bytes of a direct [ByteBuffer] to the tensor buffer.
   *
   * The bytes are copied as they are, so [data] must hold the elements in the native byte order
   * (see [java.nio.ByteOrder.nativeOrder]). Unlike the array based write functions, no JVM array is
   * needed. The position and the limit of [data] are not changed.
   *
   * @throws IllegalArgumentException if [data] is not a direct buffer.
   * @throws LiteRtException if [data] has more remaining bytes than the tensor buffer holds.
   */
  @Throws(LiteRtException::class)
  fun write(data: ByteBuffer) {
    assertNotDestroyed()
    require(data.isDirect) { "The ByteBuffer must be a direct buffer." }

    nativeWriteByteBuffer(handle, data, data.position(), data.remaining())
  }

  /**
   * Reads the tensor buffer into the remaining bytes of a direct [ByteBuffer].
   *
   * The bytes are copied as they are, so [data] holds the elements in the native byte order (see
   * [java.nio.ByteOrder.nativeOrder]). The position and the limit of [data] are not changed.
   *
   * @throws IllegalArgumentException if [data] is not a direct buffer or is read-only.
   * @throws LiteRtException if [data] has more remaining bytes than the tensor buffer holds.
   */
  @Throws(LiteRtException::class)
  fun read(data: ByteBuffer) {
    assertNotDestroyed()
    require(data.isDirect) { "The ByteBuffer must be a direct buffer." }
    require(!data.isReadOnly) { "The ByteBuffer must not be read-only." }

    nativeReadByteBuffer(handle, data, data.position(), data.remaining())
  }

  @Throws(LiteRtException::class)
  fun readInt(): IntArray {
    assertNotDestroyed()

    return nativeReadInt(handle)
  }

  @Throws(LiteRtException::class)
  fun readInt16(): ShortArray {
    assertNotDestroyed()

    return nativeReadInt16(handle)
  }

  @Throws(LiteRtException::class)
  fun readFloat(): FloatArray {
    assertNotDestroyed()

    return nativeReadFloat(handle)
  }

  @Throws(LiteRtException::class)
  fun readInt8(): ByteArray {
    assertNotDestroyed()

    return nativeReadInt8(handle)
  }

  @Throws(LiteRtException::class)
  fun readBoolean(): BooleanArray {
    assertNotDestroyed()

    return nativeReadBoolean(handle)
  }

  @Throws(LiteRtException::class)
  fun readLong(): LongArray {
    assertNotDestroyed()

    return nativeReadLong(handle)
  }

  protected override fun destroy() {
    nativeDestroy(handle)
  }

  companion object {
    init {
      System.loadLibrary("litert_jni")
    }

    @JvmStatic private external fun nativeWriteInt(handle: Long, data: IntArray)

    @JvmStatic private external fun nativeWriteInt16(handle: Long, data: ShortArray)

    @JvmStatic private external fun nativeWriteFloat(handle: Long, data: FloatArray)

    @JvmStatic private external fun nativeWriteInt8(handle: Long, data: ByteArray)

    @JvmStatic private external fun nativeWriteBoolean(handle: Long, data: BooleanArray)

    @JvmStatic private external fun nativeWriteLong(handle: Long, data: LongArray)

    @JvmStatic
    private external fun nativeWriteByteBuffer(
      handle: Long,
      data: ByteBuffer,
      position: Int,
      numBytes: Int,
    )

    @JvmStatic
    private external fun nativeReadByteBuffer(
      handle: Long,
      data: ByteBuffer,
      position: Int,
      numBytes: Int,
    )

    @JvmStatic private external fun nativeReadInt(handle: Long): IntArray

    @JvmStatic private external fun nativeReadInt16(handle: Long): ShortArray

    @JvmStatic private external fun nativeReadFloat(handle: Long): FloatArray

    @JvmStatic private external fun nativeReadInt8(handle: Long): ByteArray

    @JvmStatic private external fun nativeReadBoolean(handle: Long): BooleanArray

    @JvmStatic private external fun nativeReadLong(handle: Long): LongArray

    @JvmStatic private external fun nativeDestroy(handle: Long)
  }
}

/** The type of the tensor buffer. */
enum class TensorBufferType(private val type: Int) {
  // LINT.IfChange(tensor_buffer_types)
  Unknown(0),
  HostMemory(1),
  Ahwb(2),
  Ion(3),
  DmaBuf(4),
  FastRpc(5),
  GlBuffer(6),
  GlTexture(7),

  // 10-19 are reserved for OpenCL memory objects.
  OpenClBuffer(10),
  OpenClBufferFp16(11),
  OpenClTexture(12),
  OpenClTextureFp16(13),
  OpenClBufferPacked(14),
  OpenClImageBuffer(15),
  OpenClImageBufferFp16(16),

  // 20-29 are reserved for WebGpu memory objects.
  WebGpuBuffer(20),
  WebGpuBufferFp16(21),
  WebGpuTexture(22),
  WebGpuTextureFp16(23),
  WebGpuImageBuffer(24),
  WebGpuImageBufferFp16(25),
  WebGpuBufferPacked(26),

  // 30-39 are reserved for Metal memory objects.
  // MetalBuffer(30),
  // MetalBufferFp16(31),
  // MetalTexture(32),
  // MetalTextureFp16(33),
  // MetalBufferPacked(34),

  // 40-49 are reserved for Vulkan memory objects.
  // WARNING: Vulkan support is experimental.
  VulkanBuffer(40),
  VulkanBufferFp16(41),
  VulkanTexture(42),
  VulkanTextureFp16(43),
  VulkanImageBuffer(44),
  VulkanImageBufferFp16(45),
  VulkanBufferPacked(46);

  // LINT.ThenChange(../../../../../../../../../c/litert_tensor_buffer_types.h:tensor_buffer_types)

  companion object {
    fun of(type: Int): TensorBufferType {
      return values().firstOrNull { it.type == type } ?: Unknown
    }
  }
}

/** Requirements for allocating a TensorBuffer. */
@UsedByNative("litert_compiled_model_jni.cc")
data class TensorBufferRequirements
constructor(
  val supportedTypes: List<TensorBufferType>,
  val bufferSize: Int,
  val strides: List<Int>,
) {
  /**
   * Alternate constructor for creating a TensorBufferRequirements, which takes int array for
   * supportedTypes, and strides.
   */
  @UsedByNative("litert_compiled_model_jni.cc")
  constructor(
    supportedTypes: IntArray,
    bufferSize: Int,
    strides: IntArray,
  ) : this(supportedTypes.map { TensorBufferType.of(it) }, bufferSize, strides.toList())
}
