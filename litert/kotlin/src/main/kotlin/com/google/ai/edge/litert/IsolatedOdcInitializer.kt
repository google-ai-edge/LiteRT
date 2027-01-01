/*
 * Copyright 2026 Google LLC.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.google.ai.edge.litert

import android.content.Context
import java.lang.reflect.Method
import java.util.concurrent.ConcurrentHashMap

/**
 * Best-effort reflective bridge that triggers lazy Android 17+ isolated ODC registration when an
 * [Environment] is created, without introducing a hard dependency from LiteRT core on the Google
 * Tensor vendor library.
 */
internal object IsolatedOdcInitializer {
  private const val DEFAULT_PROVIDER_CLASS =
    "com.google.ai.edge.litert.vendors.googletensor.compiler.isolated.IsolatedOdcProvider"
  private const val METHOD_NAME = "ensureInitialized"

  private object MissingSentinel

  // Caches lookup results per class name (either a resolved Method or MissingSentinel) so repeat
  // Environment.create() calls do not re-run Class.forName().
  private val methodCache = ConcurrentHashMap<String, Any>()

  @JvmStatic
  @JvmName("resolveContext")
  internal fun resolveContext(
    context: Context?,
    npuAcceleratorProvider: NpuAcceleratorProvider?,
  ): Context? = context ?: (npuAcceleratorProvider as? BuiltinNpuAcceleratorProvider)?.providerContext

  @JvmStatic
  fun tryInitialize(context: Context?, npuAcceleratorProvider: NpuAcceleratorProvider? = null) {
    val unused =
      tryInitializeClass(DEFAULT_PROVIDER_CLASS, resolveContext(context, npuAcceleratorProvider))
  }

  @JvmStatic
  @JvmName("tryInitializeClass")
  internal fun tryInitializeClass(className: String, context: Context?): Boolean {
    val cached =
      methodCache.computeIfAbsent(className) { name ->
        try {
          val cls = Class.forName(name)
          cls.getMethod(METHOD_NAME, Context::class.java)
        } catch (_: Throwable) {
          MissingSentinel
        }
      }
    val method = cached as? Method ?: return false
    return try {
      (method.invoke(null, context) as? Boolean) == true
    } catch (_: Throwable) {
      false
    }
  }
}
