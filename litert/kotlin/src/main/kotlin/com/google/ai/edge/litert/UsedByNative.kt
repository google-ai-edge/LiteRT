/*
 * Copyright 2026 Google LLC.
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

/**
 * Marks Kotlin types, constructors, fields, and functions looked up by name or signature from
 * native JNI code so ProGuard/R8 does not shrink or rename them. Pass the referencing JNI source
 * file name in [value].
 *
 * Annotating a class keeps the class name, but non-default constructors, fields, and enum entries
 * looked up from JNI must also be annotated individually.
 */
@Retention(AnnotationRetention.BINARY)
@Target(
  AnnotationTarget.CLASS,
  AnnotationTarget.CONSTRUCTOR,
  AnnotationTarget.FIELD,
  AnnotationTarget.FUNCTION,
)
internal annotation class UsedByNative(val value: String)
