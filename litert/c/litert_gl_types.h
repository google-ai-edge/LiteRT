// Copyright 2025 Google LLC.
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

#ifndef ODML_LITERT_LITERT_C_LITERT_GL_TYPES_H_
#define ODML_LITERT_LITERT_C_LITERT_GL_TYPES_H_

#include <stdint.h>
#if LITERT_HAS_OPENGL_SUPPORT && defined(__ANDROID__)
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl31.h>
#include <GLES3/gl32.h>
#endif  // LITERT_HAS_OPENGL_SUPPORT && defined(__ANDROID__)

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

#if LITERT_HAS_OPENGL_SUPPORT && defined(__ANDROID__)
typedef GLenum LiteRtGLenum;
typedef GLuint LiteRtGLuint;
typedef GLint LiteRtGLint;
typedef EGLContext LiteRtEglContext;
typedef EGLDisplay LiteRtEglDisplay;
typedef EGLSyncKHR LiteRtEglSyncKhr;
#define LITE_RT_EGL_NO_CONTEXT EGL_NO_CONTEXT
#define LITE_RT_EGL_NO_DISPLAY EGL_NO_DISPLAY
#elif LITERT_HAS_OPENGL_SUPPORT
// Desktop Linux (LITERT_ENABLE_LINUX_OPENGL_SUPPORT). Android gets the EGL/GLES
// headers from the NDK sysroot; elsewhere they are a separate dependency that
// users of this header should not need. These are the types that the Khronos
// headers define, so they are interchangeable with GLenum, EGLContext, etc. in
// code that includes those headers.
typedef unsigned int LiteRtGLenum;
typedef unsigned int LiteRtGLuint;
typedef int LiteRtGLint;
typedef void* LiteRtEglContext;
typedef void* LiteRtEglDisplay;
typedef void* LiteRtEglSyncKhr;
#define LITE_RT_EGL_NO_CONTEXT ((LiteRtEglContext)0)
#define LITE_RT_EGL_NO_DISPLAY ((LiteRtEglDisplay)0)
#else
// Allows for compilation of GL types when OpenGl support is not available.
typedef uint32_t LiteRtGLenum;
typedef uint32_t LiteRtGLuint;
typedef int32_t LiteRtGLint;
typedef struct LiteRtEglContextStruct* LiteRtEglContext;
typedef struct LiteRtEglDisplayStruct* LiteRtEglDisplay;
typedef struct LiteRtEglSyncKhrStruct* LiteRtEglSyncKhr;
#define LITE_RT_EGL_NO_CONTEXT static_cast<LiteRtEglContext>(0)
#define LITE_RT_EGL_NO_DISPLAY static_cast<LiteRtEglDisplay>(0)
#endif  // LITERT_HAS_OPENGL_SUPPORT

#ifdef __cplusplus
}
#endif  // __cplusplus

#endif  // ODML_LITERT_LITERT_C_LITERT_GL_TYPES_H_
