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

#include "litert/runtime/gl_buffer.h"

#include <cstring>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_event.h"
#include "litert/c/litert_event_type.h"
#include "litert/c/litert_gl_types.h"
#include "litert/c/litert_platform_support.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/core/environment.h"
#include "litert/runtime/ahwb_buffer.h"
#include "litert/runtime/gpu_environment.h"
#include "litert/test/matchers.h"

#if LITERT_HAS_OPENGL_SUPPORT
#include "ml_drift/gl/egl_environment.h"  // from @ml_drift
#include "ml_drift/gl/portable_egl.h"  // from @ml_drift
#include "ml_drift/gl/portable_gl31.h"  // from @ml_drift
#endif  // LITERT_HAS_OPENGL_SUPPORT

namespace litert {
namespace internal {
namespace {

using ::testing::FloatNear;
using ::testing::Pointwise;

constexpr const float kTensorData[] = {10, 20, 30, 40};

Expected<LiteRtEnvironment> CreateGpuEnabledEnvironment() {
  LiteRtEnvironment env;
  LITERT_RETURN_IF_ERROR(
      LiteRtCreateEnvironment(/*num_options=*/0, /*options=*/nullptr, &env));

  LITERT_ASSIGN_OR_RETURN(
      auto gpu_env,
      litert::internal::GpuEnvironment::Create(env->GetOptions()));
  LITERT_RETURN_IF_ERROR(env->SetGpuEnvironment(std::move(gpu_env)));
  return env;
}

TEST(Buffer, GlBufferAlloc) {
  if (!LiteRtHasOpenGlSupport()) {
    GTEST_SKIP() << "OpenGL buffers are not supported on this platform";
  }

  LITERT_ASSERT_OK_AND_ASSIGN(auto env, CreateGpuEnabledEnvironment());
  LITERT_ASSERT_OK_AND_ASSIGN(auto gpu_env, env->GetGpuEnvironment());
  auto buffer = GlBuffer::Alloc(gpu_env, 4 * sizeof(float));
  ASSERT_TRUE(buffer);

  // Test lock and unlock.
  LITERT_ASSERT_OK_AND_ASSIGN(
      float* data, buffer->Lock<float>(kLiteRtTensorBufferLockModeReadWrite));
  EXPECT_NE(data, nullptr);
  LITERT_ASSERT_OK(buffer->Unlock<float>());
}

TEST(Buffer, GlBufferAllocFromAhwb) {
  if (!LiteRtHasOpenGlSupport() || !LiteRtHasAhwbSupport()) {
    GTEST_SKIP() << "OpenGL buffers are not supported on this platform";
  }
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, CreateGpuEnabledEnvironment());
  LITERT_ASSERT_OK_AND_ASSIGN(auto gpu_env, env->GetGpuEnvironment());

  LITERT_ASSERT_OK_AND_ASSIGN(AhwbBuffer ahwb_buffer,
                              AhwbBuffer::Alloc(4 * sizeof(float)));
  // Write to AHWB on CPU.
  LITERT_ASSERT_OK_AND_ASSIGN(
      void* ahwb_host_data,
      litert::internal::AhwbBuffer::Lock(ahwb_buffer.ahwb, /*event=*/nullptr,
                                         kLiteRtTensorBufferLockModeWrite));
  std::memcpy(ahwb_host_data, kTensorData, sizeof(kTensorData));
  LITERT_ASSERT_OK(litert::internal::AhwbBuffer::Unlock(ahwb_buffer.ahwb));

  // Create GL buffer from AHWB.
  LITERT_ASSERT_OK_AND_ASSIGN(
      GlBuffer gl_buffer, GlBuffer::AllocFromAhwbBuffer(gpu_env, ahwb_buffer));

  // Read from GL buffer backed by AHWB.
  LITERT_ASSERT_OK_AND_ASSIGN(
      float* gl_host_data,
      gl_buffer.Lock<float>(kLiteRtTensorBufferLockModeRead));
  ASSERT_NE(gl_host_data, nullptr);
  EXPECT_EQ(std::memcmp(gl_host_data, kTensorData, sizeof(kTensorData)), 0);
  LITERT_EXPECT_OK(gl_buffer.Unlock<float>());
}

TEST(Buffer, GlBufferNullDeallocator) {
  if (!LiteRtHasOpenGlSupport()) {
    GTEST_SKIP() << "OpenGL buffers are not supported on this platform";
  }

  LITERT_ASSERT_OK_AND_ASSIGN(auto env, CreateGpuEnabledEnvironment());
  LITERT_ASSERT_OK_AND_ASSIGN(auto gpu_env, env->GetGpuEnvironment());

  LiteRtGLuint id = 0;
  LiteRtGLenum target = 0;
  size_t size_bytes = 4 * sizeof(float);
  size_t offset = 0;
#if LITERT_HAS_OPENGL_SUPPORT
  target = GL_SHADER_STORAGE_BUFFER;
  glGenBuffers(1, &id);
  ASSERT_NE(id, 0);
  glBindBuffer(target, id);
  glBufferData(target, size_bytes, nullptr, GL_STATIC_DRAW);
  glBindBuffer(target, 0);
#endif

  {
    GlBuffer gl_buffer(gpu_env, target, id, size_bytes, offset,
                       /*deallocator=*/nullptr);
    LITERT_ASSERT_OK_AND_ASSIGN(
        float* data, gl_buffer.Lock<float>(kLiteRtTensorBufferLockModeWrite));
    EXPECT_NE(data, nullptr);
    for (int i = 0; i < 4; ++i) {
      data[i] = i;
    }
    LITERT_ASSERT_OK(gl_buffer.Unlock<float>());
  }
  // buffer id should not be deallocated here and can be reused.
  GlBuffer gl_buffer(gpu_env, target, id, size_bytes, offset,
                     /*deallocator=*/nullptr);
  LITERT_ASSERT_OK_AND_ASSIGN(
      float* data, gl_buffer.Lock<float>(kLiteRtTensorBufferLockModeRead));
  EXPECT_NE(data, nullptr);
  for (int i = 0; i < 4; ++i) {
    EXPECT_EQ(data[i], i);
  }
  LITERT_ASSERT_OK(gl_buffer.Unlock<float>());

#if LITERT_HAS_OPENGL_SUPPORT
  glDeleteBuffers(1, &id);
#endif
}

TEST(Buffer, NegativeFenceAhwbRead) {
  if (!LiteRtHasAhwbSupport()) {
    GTEST_SKIP() << "AHWB support is not enabled on this platform";
  }
  LITERT_ASSERT_OK_AND_ASSIGN(AhwbBuffer ahwb_buffer,
                              AhwbBuffer::Alloc(4 * sizeof(float)));

  LiteRtEventT event = {.type = LiteRtEventTypeSyncFenceFd};
  LITERT_ASSERT_OK_AND_ASSIGN(int fence_fd, event.GetSyncFenceFd());
  ASSERT_EQ(fence_fd, -1);
  // Since fence is -1, there should be no wait on fence.
  LITERT_ASSERT_OK_AND_ASSIGN(
      void* ahwb_host_data,
      AhwbBuffer::Lock(ahwb_buffer.ahwb, &event,
                       kLiteRtTensorBufferLockModeRead));
  ASSERT_TRUE(ahwb_host_data != nullptr);
  LITERT_ASSERT_OK(AhwbBuffer::Unlock(ahwb_buffer.ahwb));
}

// Utility function to fill the GPU buffer.
void FillGlBuffer(LiteRtGLuint id, size_t size) {
#if LITERT_HAS_OPENGL_SUPPORT
  std::string shader_source = R"( #version 310 es
    precision highp float;
    layout(local_size_x = 1, local_size_y = 1) in;
    layout(std430, binding = 0) buffer Output {float elements[];} output_data;
    void main() {
      uint v = gl_GlobalInvocationID.x * 2u;
      output_data.elements[v] = float(v) / 10.0;
      output_data.elements[v + 1u] = float(v + 1u) / 10.0;
    })";
  GLuint shader = glCreateShader(GL_COMPUTE_SHADER);
  const GLchar* sources[] = {shader_source.c_str()};
  glShaderSource(shader, 1, sources, nullptr);
  ABSL_CHECK(glGetError() == GL_NO_ERROR);
  glCompileShader(shader);
  ABSL_CHECK(glGetError() == GL_NO_ERROR);

  GLuint to_buffer_program = glCreateProgram();
  glAttachShader(to_buffer_program, shader);
  ABSL_CHECK(glGetError() == GL_NO_ERROR);
  glDeleteShader(shader);
  ABSL_CHECK(glGetError() == GL_NO_ERROR);
  glLinkProgram(to_buffer_program);
  ABSL_CHECK(glGetError() == GL_NO_ERROR);

  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, id);
  ABSL_CHECK(glGetError() == GL_NO_ERROR);
  glUseProgram(to_buffer_program);
  ABSL_CHECK(glGetError() == GL_NO_ERROR);
  glDispatchCompute(size / 2, 1, 1);
  ABSL_CHECK(glGetError() == GL_NO_ERROR);
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
  ABSL_CHECK(glGetError() == GL_NO_ERROR);
  glDeleteProgram(to_buffer_program);
  ABSL_CHECK(glGetError() == GL_NO_ERROR);
#endif  // LITERT_HAS_OPENGL_SUPPORT
}

TEST(Buffer, GpuWriteAhwbRead) {
  if (!LiteRtHasOpenGlSupport() || !LiteRtHasAhwbSupport()) {
    GTEST_SKIP() << "AHWB support is not enabled on this platform";
  }
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, CreateGpuEnabledEnvironment());
  LITERT_ASSERT_OK_AND_ASSIGN(auto gpu_env, env->GetGpuEnvironment());

  LITERT_ASSERT_OK_AND_ASSIGN(AhwbBuffer ahwb_buffer,
                              AhwbBuffer::Alloc(4 * sizeof(float)));
  // Write to AHWB on CPU.
  LITERT_ASSERT_OK_AND_ASSIGN(
      void* ahwb_host_data,
      litert::internal::AhwbBuffer::Lock(ahwb_buffer.ahwb, /*event=*/nullptr,
                                         kLiteRtTensorBufferLockModeWrite));
  std::memcpy(ahwb_host_data, kTensorData, sizeof(kTensorData));
  LITERT_ASSERT_OK(litert::internal::AhwbBuffer::Unlock(ahwb_buffer.ahwb));

  // Create GL buffer from AHWB.
  LITERT_ASSERT_OK_AND_ASSIGN(
      GlBuffer gl_buffer, GlBuffer::AllocFromAhwbBuffer(gpu_env, ahwb_buffer));

  // Schedule GPU write to GL buffer.
  FillGlBuffer(gl_buffer.id(), 4);

  // Create EGL sync and fence before AHWB read.
  LiteRtEventT* egl_sync_event;
  LITERT_ASSERT_OK(LiteRtCreateManagedEvent(
      env, LiteRtEventTypeEglNativeSyncFence, &egl_sync_event));
  int egl_sync_fd;
  LITERT_ASSERT_OK(LiteRtDupFdEvent(egl_sync_event, &egl_sync_fd));

  // Wrap native fence in LiteRT event.
  LiteRtEvent gpu_write_event = nullptr;
  LITERT_ASSERT_OK(LiteRtCreateEventFromSyncFenceFd(
      env, egl_sync_fd, /*owns_fd=*/true, &gpu_write_event));
  absl::Cleanup event_destroyer([&] { LiteRtDestroyEvent(gpu_write_event); });

  // Read from AHWB on CPU, waiting for GPU write to complete.
  LITERT_ASSERT_OK_AND_ASSIGN(
      void* ahwb_host_data_after_write_data,
      AhwbBuffer::Lock(ahwb_buffer.ahwb, gpu_write_event,
                       kLiteRtTensorBufferLockModeRead));
  ASSERT_NE(ahwb_host_data_after_write_data, nullptr);
  auto ahwb_host_data_after_write = absl::MakeSpan(
      reinterpret_cast<float*>(ahwb_host_data_after_write_data), 4);
  // Check that the data is the same as the GPU write.
  std::vector<float> expected_data = {0.0f, 0.1f, 0.2f, 0.3f};
  EXPECT_THAT(ahwb_host_data_after_write,
              Pointwise(FloatNear(1e-5), expected_data));
  LITERT_ASSERT_OK(AhwbBuffer::Unlock(ahwb_buffer.ahwb));
}

TEST(Buffer, GlBufferCopyFromBasicSubbufferAndEglContextChecks) {
  if (!LiteRtHasOpenGlSupport()) {
    GTEST_SKIP() << "OpenGL buffers are not supported on this platform";
  }
#if LITERT_HAS_OPENGL_SUPPORT
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, CreateGpuEnabledEnvironment());
  absl::Cleanup env_destroyer([&] { LiteRtDestroyEnvironment(env); });
  LITERT_ASSERT_OK_AND_ASSIGN(auto gpu_env, env->GetGpuEnvironment());

  // Basic copy between two managed GL buffers.
  LITERT_ASSERT_OK_AND_ASSIGN(GlBuffer src,
                              GlBuffer::Alloc(gpu_env, sizeof(kTensorData)));
  LITERT_ASSERT_OK_AND_ASSIGN(GlBuffer dst,
                              GlBuffer::Alloc(gpu_env, sizeof(kTensorData)));
  LITERT_ASSERT_OK_AND_ASSIGN(
      float* src_ptr, src.Lock<float>(kLiteRtTensorBufferLockModeWrite));
  std::memcpy(src_ptr, kTensorData, sizeof(kTensorData));
  LITERT_ASSERT_OK(src.Unlock<float>());

  LITERT_ASSERT_OK(dst.CopyFrom(src, sizeof(kTensorData)));

  LITERT_ASSERT_OK_AND_ASSIGN(float* dst_ptr,
                              dst.Lock<float>(kLiteRtTensorBufferLockModeRead));
  EXPECT_EQ(std::memcmp(dst_ptr, kTensorData, sizeof(kTensorData)), 0);
  LITERT_ASSERT_OK(dst.Unlock<float>());

  // Disjoint and overlapping subbuffer ranges sharing one GL buffer object.
  constexpr size_t kSubSize = sizeof(kTensorData);
  LiteRtGLuint shared_id = 0;
  glGenBuffers(1, &shared_id);
  ASSERT_NE(shared_id, 0u);
  absl::Cleanup delete_shared([&] { glDeleteBuffers(1, &shared_id); });
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, shared_id);
  glBufferData(GL_SHADER_STORAGE_BUFFER, 2 * kSubSize, nullptr, GL_STATIC_DRAW);
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

  GlBuffer first_half(gpu_env, GL_SHADER_STORAGE_BUFFER, shared_id, kSubSize,
                      /*offset=*/0, /*deallocator=*/nullptr);
  GlBuffer second_half(gpu_env, GL_SHADER_STORAGE_BUFFER, shared_id, kSubSize,
                       /*offset=*/kSubSize, /*deallocator=*/nullptr);
  GlBuffer overlapping(gpu_env, GL_SHADER_STORAGE_BUFFER, shared_id, kSubSize,
                       /*offset=*/2 * sizeof(float), /*deallocator=*/nullptr);

  LITERT_ASSERT_OK_AND_ASSIGN(
      float* first_ptr,
      first_half.Lock<float>(kLiteRtTensorBufferLockModeWrite));
  std::memcpy(first_ptr, kTensorData, kSubSize);
  LITERT_ASSERT_OK(first_half.Unlock<float>());

  LITERT_ASSERT_OK(second_half.CopyFrom(first_half, kSubSize));
  LITERT_ASSERT_OK_AND_ASSIGN(
      float* second_ptr,
      second_half.Lock<float>(kLiteRtTensorBufferLockModeRead));
  EXPECT_EQ(std::memcmp(second_ptr, kTensorData, kSubSize), 0);
  LITERT_ASSERT_OK(second_half.Unlock<float>());

  Expected<void> overlap_res = overlapping.CopyFrom(first_half, kSubSize);
  ASSERT_FALSE(overlap_res.HasValue());
  EXPECT_EQ(overlap_res.Error().Status(), kLiteRtStatusErrorUnsupported);

  // Missing current EGL context fails with RuntimeFailure.
  const EGLDisplay saved_display = eglGetCurrentDisplay();
  const EGLSurface saved_draw = eglGetCurrentSurface(EGL_DRAW);
  const EGLSurface saved_read = eglGetCurrentSurface(EGL_READ);
  const EGLContext saved_context = eglGetCurrentContext();
  if (saved_display != EGL_NO_DISPLAY && saved_context != EGL_NO_CONTEXT) {
    ASSERT_EQ(eglMakeCurrent(saved_display, EGL_NO_SURFACE, EGL_NO_SURFACE,
                             EGL_NO_CONTEXT),
              EGL_TRUE);
    absl::Cleanup restore_egl([&] {
      eglMakeCurrent(saved_display, saved_draw, saved_read, saved_context);
    });
    Expected<void> no_ctx_res = dst.CopyFrom(src, sizeof(kTensorData));
    ASSERT_FALSE(no_ctx_res.HasValue());
    EXPECT_EQ(no_ctx_res.Error().Status(), kLiteRtStatusErrorRuntimeFailure);
  }
#endif  // LITERT_HAS_OPENGL_SUPPORT
}

}  // namespace
}  // namespace internal
}  // namespace litert
