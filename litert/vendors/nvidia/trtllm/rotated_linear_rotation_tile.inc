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

// The statements of one column tile of the vectorized Kronecker rotation of
// odml.rotated_linear, run by all kBlockThreads threads of a CTA. Included
// inside a function body, never on its own: by RotationTileFastBody
// (rotated_linear_rotation.cuh), which documents them, and by the standalone
// rotation kernel (rotated_linear_prologue.cu), which compiles them as its
// own body.
//
// In scope where this is included:
//   constants  kSwizzle, kTwoStage, kOutBf16, kBlockThreads, kBlockWarps
//   operands   x, rot_d4, rot_m4, output, tile_ranges, input_size, d,
//              x_stride4, tile_stride4, rd_stride4, rm_stride4
//   shared     smem4, warp_min, warp_max
//   place      tid, row, tile, tiles

const int lane = tid & 31;
const int warp = tid >> 5;
const int d4 = d >> 2;
const int m = input_size / d;
const int m4 = m >> 2;
const int total4 = input_size >> 2;
const int c4_begin = (tile * d4) / tiles;
const int c4_end = ((tile + 1) * d4) / tiles;
const int tile_d4 = c4_end - c4_begin;
const int tile_w = tile_d4 << 2;
const int col_begin = c4_begin << 2;
const size_t row_offset4 = row * static_cast<size_t>(total4);
const size_t row_offset = row * static_cast<size_t>(input_size);

float4* buf_x4 = smem4;
float4* buf_y4 = buf_x4 + static_cast<size_t>(m) * x_stride4;
float4* buf_rd4 =
    buf_y4 + (kTwoStage ? static_cast<size_t>(m) * tile_stride4 : 0);
float4* buf_rm4 =
    buf_rd4 + (rd_stride4 > 0 ? static_cast<size_t>(tile_w) * rd_stride4 : 0);
float* buf_y = reinterpret_cast<float*>(buf_y4);
const int tile_stride = tile_stride4 << 2;

// Step 1: Load BF16 row plus this tile's rot_d rows and rot_m (when they fit
// in shared memory) in one burst of global loads before the single barrier.
const uint2* x_row = x + row_offset4;
const int step_r4 = kBlockThreads / d4;
const int step_c4 = kBlockThreads - step_r4 * d4;
{
  int r = tid / d4;
  int c4 = tid - r * d4;
  for (int idx4 = tid; idx4 < total4; idx4 += kBlockThreads) {
    buf_x4[SmemIdx4<kSwizzle>(r, c4, x_stride4)] =
        UnpackBf16x4(__ldg(x_row + idx4));
    r += step_r4;
    c4 += step_c4;
    if (c4 >= d4) {
      c4 -= d4;
      ++r;
    }
  }
}
if (rd_stride4 > 0) {
  const int rd_total4 = tile_w * d4;
  const float4* rd_src = rot_d4 + static_cast<size_t>(col_begin) * d4;
  int r = tid / d4;
  int c4 = tid - r * d4;
  for (int idx4 = tid; idx4 < rd_total4; idx4 += kBlockThreads) {
    buf_rd4[r * rd_stride4 + c4] = __ldg(rd_src + idx4);
    r += step_r4;
    c4 += step_c4;
    if (c4 >= d4) {
      c4 -= d4;
      ++r;
    }
  }
}
if constexpr (kTwoStage) {
  if (rm_stride4 > 0) {
    const int rm_total4 = m * m4;
    const int rm_step_r = kBlockThreads / m4;
    const int rm_step_c = kBlockThreads - rm_step_r * m4;
    int r = tid / m4;
    int c4 = tid - r * m4;
    for (int idx4 = tid; idx4 < rm_total4; idx4 += kBlockThreads) {
      buf_rm4[r * rm_stride4 + c4] = __ldg(rot_m4 + idx4);
      r += rm_step_r;
      c4 += rm_step_c;
      if (c4 >= m4) {
        c4 -= m4;
        ++r;
      }
    }
  }
}
__syncthreads();

float t_min = 0.0f;
float t_max = 0.0f;

// Step 2: Stage d for columns [c4_begin, c4_end).
if (m * tile_d4 >= kBlockThreads) {
  const int total_tiles = m * tile_d4;
  for (int idx = tid; idx < total_tiles; idx += kBlockThreads) {
    const int lc4 = idx / m;
    const int b = idx - lc4 * m;
    const int b_base = b * x_stride4;
    const int b_xor = b & 7;
    const int c4 = c4_begin + lc4;
    const int o0 = c4 << 2;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (rd_stride4 > 0) {
      const float4* s_base =
          buf_rd4 + static_cast<size_t>(lc4 << 2) * rd_stride4;
      for (int i4 = 0; i4 < d4; ++i4) {
        const int col = kSwizzle ? (i4 ^ b_xor) : i4;
        const float4 xv = buf_x4[b_base + col];
        const float4* r_cur = s_base + i4;
        const float4 w0 = r_cur[0];
        const float4 w1 = r_cur[rd_stride4];
        const float4 w2 = r_cur[2 * rd_stride4];
        const float4 w3 = r_cur[3 * rd_stride4];
        Dot4Accum(a0, xv, w0);
        Dot4Accum(a1, xv, w1);
        Dot4Accum(a2, xv, w2);
        Dot4Accum(a3, xv, w3);
      }
    } else {
      const float4* r_base = rot_d4 + static_cast<size_t>(o0) * d4;
      for (int i4 = 0; i4 < d4; ++i4) {
        const int col = kSwizzle ? (i4 ^ b_xor) : i4;
        const float4 xv = buf_x4[b_base + col];
        const float4* r_cur = r_base + i4;
        float4 w0 = __ldg(r_cur);
        float4 w1 = __ldg(r_cur + d4);
        r_cur += 2 * d4;
        Dot4Accum(a0, xv, w0);
        w0 = __ldg(r_cur);
        Dot4Accum(a1, xv, w1);
        w1 = __ldg(r_cur + d4);
        Dot4Accum(a2, xv, w0);
        Dot4Accum(a3, xv, w1);
      }
    }
    const float4 out_v = make_float4(a0, a1, a2, a3);
    if constexpr (kTwoStage) {
      buf_y4[b * tile_stride4 + lc4] = out_v;
    } else {
      const size_t out_idx4 = row_offset4 + static_cast<size_t>(b) * d4 + c4;
      StoreRotatedFloat4(output, out_idx4, out_v, kOutBf16);
      if constexpr (!kOutBf16) {
        t_min = fminf(t_min, fminf(fminf(a0, a1), fminf(a2, a3)));
        t_max = fmaxf(t_max, fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)));
      }
    }
  }
} else {
  const int total_elems = m * tile_w;
  for (int idx = tid; idx < total_elems; idx += kBlockThreads) {
    const int b = idx / tile_w;
    const int lc = idx - b * tile_w;
    const int o = col_begin + lc;
    const int b_base = b * x_stride4;
    const int b_xor = b & 7;

    float acc = 0.0f;
    if (rd_stride4 > 0) {
      const float4* s_row = buf_rd4 + static_cast<size_t>(lc) * rd_stride4;
      for (int i4 = 0; i4 < d4; ++i4) {
        const int col = kSwizzle ? (i4 ^ b_xor) : i4;
        Dot4Accum(acc, buf_x4[b_base + col], s_row[i4]);
      }
    } else {
      const float4* r_row = rot_d4 + static_cast<size_t>(o) * d4;
      for (int i4 = 0; i4 < d4; ++i4) {
        const int col = kSwizzle ? (i4 ^ b_xor) : i4;
        Dot4Accum(acc, buf_x4[b_base + col], __ldg(r_row + i4));
      }
    }
    if constexpr (kTwoStage) {
      buf_y[b * tile_stride + lc] = acc;
    } else {
      const size_t out_idx = row_offset + static_cast<size_t>(b) * d + o;
      StoreRotatedScalar(output, out_idx, acc, kOutBf16);
      if constexpr (!kOutBf16) {
        t_min = fminf(t_min, acc);
        t_max = fmaxf(t_max, acc);
      }
    }
  }
}

// Step 3: Stage m for columns [c4_begin, c4_end) (when kTwoStage).
if constexpr (kTwoStage) {
  __syncthreads();
  if (tile_d4 * m4 >= kBlockThreads) {
    const int total_tiles = tile_d4 * m4;
    for (int idx = tid; idx < total_tiles; idx += kBlockThreads) {
      const int p_tile4 = idx / tile_d4;
      const int lc4 = idx - p_tile4 * tile_d4;
      const int c4 = c4_begin + lc4;
      const int p0 = p_tile4 << 2;

      float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 acc2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 acc3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (rm_stride4 > 0) {
        const float4* s_base = buf_rm4 + static_cast<size_t>(p0) * rm_stride4;
        for (int k4 = 0; k4 < m4; ++k4) {
          const int k0 = k4 << 2;
          const float4 x0 = buf_y4[(k0 + 0) * tile_stride4 + lc4];
          const float4 x1 = buf_y4[(k0 + 1) * tile_stride4 + lc4];
          const float4 x2 = buf_y4[(k0 + 2) * tile_stride4 + lc4];
          const float4 x3 = buf_y4[(k0 + 3) * tile_stride4 + lc4];
          const float4* rm_cur = s_base + k4;
          Scale4Accum(acc0, rm_cur[0], x0, x1, x2, x3);
          Scale4Accum(acc1, rm_cur[rm_stride4], x0, x1, x2, x3);
          Scale4Accum(acc2, rm_cur[2 * rm_stride4], x0, x1, x2, x3);
          Scale4Accum(acc3, rm_cur[3 * rm_stride4], x0, x1, x2, x3);
        }
      } else {
        const float4* rm_base = rot_m4 + static_cast<size_t>(p0) * m4;
        for (int k4 = 0; k4 < m4; ++k4) {
          const int k0 = k4 << 2;
          const float4 x0 = buf_y4[(k0 + 0) * tile_stride4 + lc4];
          const float4 x1 = buf_y4[(k0 + 1) * tile_stride4 + lc4];
          const float4 x2 = buf_y4[(k0 + 2) * tile_stride4 + lc4];
          const float4 x3 = buf_y4[(k0 + 3) * tile_stride4 + lc4];
          const float4* rm_cur = rm_base + k4;
          float4 w0 = __ldg(rm_cur);
          float4 w1 = __ldg(rm_cur + m4);
          rm_cur += 2 * m4;
          Scale4Accum(acc0, w0, x0, x1, x2, x3);
          w0 = __ldg(rm_cur);
          Scale4Accum(acc1, w1, x0, x1, x2, x3);
          w1 = __ldg(rm_cur + m4);
          Scale4Accum(acc2, w0, x0, x1, x2, x3);
          Scale4Accum(acc3, w1, x0, x1, x2, x3);
        }
      }
      StoreRotatedFloat4(output,
                         row_offset4 + static_cast<size_t>(p0 + 0) * d4 + c4,
                         acc0, kOutBf16);
      StoreRotatedFloat4(output,
                         row_offset4 + static_cast<size_t>(p0 + 1) * d4 + c4,
                         acc1, kOutBf16);
      StoreRotatedFloat4(output,
                         row_offset4 + static_cast<size_t>(p0 + 2) * d4 + c4,
                         acc2, kOutBf16);
      StoreRotatedFloat4(output,
                         row_offset4 + static_cast<size_t>(p0 + 3) * d4 + c4,
                         acc3, kOutBf16);
      if constexpr (!kOutBf16) {
        const float4 mn01 =
            make_float4(fminf(acc0.x, acc1.x), fminf(acc0.y, acc1.y),
                        fminf(acc0.z, acc1.z), fminf(acc0.w, acc1.w));
        const float4 mn23 =
            make_float4(fminf(acc2.x, acc3.x), fminf(acc2.y, acc3.y),
                        fminf(acc2.z, acc3.z), fminf(acc2.w, acc3.w));
        t_min = fminf(
            t_min, fminf(fminf(fminf(mn01.x, mn01.y), fminf(mn01.z, mn01.w)),
                         fminf(fminf(mn23.x, mn23.y), fminf(mn23.z, mn23.w))));
        const float4 mx01 =
            make_float4(fmaxf(acc0.x, acc1.x), fmaxf(acc0.y, acc1.y),
                        fmaxf(acc0.z, acc1.z), fmaxf(acc0.w, acc1.w));
        const float4 mx23 =
            make_float4(fmaxf(acc2.x, acc3.x), fmaxf(acc2.y, acc3.y),
                        fmaxf(acc2.z, acc3.z), fmaxf(acc2.w, acc3.w));
        t_max = fmaxf(
            t_max, fmaxf(fmaxf(fmaxf(mx01.x, mx01.y), fmaxf(mx01.z, mx01.w)),
                         fmaxf(fmaxf(mx23.x, mx23.y), fmaxf(mx23.z, mx23.w))));
      }
    }
  } else if (tile_d4 * m >= kBlockThreads) {
    const int total_tiles = tile_d4 * m;
    for (int idx = tid; idx < total_tiles; idx += kBlockThreads) {
      const int p = idx / tile_d4;
      const int lc4 = idx - p * tile_d4;
      const int c4 = c4_begin + lc4;

      float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (rm_stride4 > 0) {
        const float4* s_base = buf_rm4 + static_cast<size_t>(p) * rm_stride4;
        for (int k4 = 0; k4 < m4; ++k4) {
          const int k0 = k4 << 2;
          const float4 x0 = buf_y4[(k0 + 0) * tile_stride4 + lc4];
          const float4 x1 = buf_y4[(k0 + 1) * tile_stride4 + lc4];
          const float4 x2 = buf_y4[(k0 + 2) * tile_stride4 + lc4];
          const float4 x3 = buf_y4[(k0 + 3) * tile_stride4 + lc4];
          Scale4Accum(acc0, s_base[k4], x0, x1, x2, x3);
        }
      } else {
        const float4* rm_base = rot_m4 + static_cast<size_t>(p) * m4;
        for (int k4 = 0; k4 < m4; ++k4) {
          const int k0 = k4 << 2;
          const float4 x0 = buf_y4[(k0 + 0) * tile_stride4 + lc4];
          const float4 x1 = buf_y4[(k0 + 1) * tile_stride4 + lc4];
          const float4 x2 = buf_y4[(k0 + 2) * tile_stride4 + lc4];
          const float4 x3 = buf_y4[(k0 + 3) * tile_stride4 + lc4];
          Scale4Accum(acc0, __ldg(rm_base + k4), x0, x1, x2, x3);
        }
      }
      StoreRotatedFloat4(output, row_offset4 + static_cast<size_t>(p) * d4 + c4,
                         acc0, kOutBf16);
      if constexpr (!kOutBf16) {
        t_min =
            fminf(t_min, fminf(fminf(acc0.x, acc0.y), fminf(acc0.z, acc0.w)));
        t_max =
            fmaxf(t_max, fmaxf(fmaxf(acc0.x, acc0.y), fmaxf(acc0.z, acc0.w)));
      }
    }
  } else {
    const int total_elems = m * tile_w;
    for (int idx = tid; idx < total_elems; idx += kBlockThreads) {
      const int p = idx / tile_w;
      const int lc = idx - p * tile_w;
      const int j = col_begin + lc;

      float acc = 0.0f;
      if (rm_stride4 > 0) {
        const float4* s_base = buf_rm4 + static_cast<size_t>(p) * rm_stride4;
        for (int k4 = 0; k4 < m4; ++k4) {
          const int k0 = k4 << 2;
          const float4 w = s_base[k4];
          acc = fmaf(w.x, buf_y[(k0 + 0) * tile_stride + lc], acc);
          acc = fmaf(w.y, buf_y[(k0 + 1) * tile_stride + lc], acc);
          acc = fmaf(w.z, buf_y[(k0 + 2) * tile_stride + lc], acc);
          acc = fmaf(w.w, buf_y[(k0 + 3) * tile_stride + lc], acc);
        }
      } else {
        const float4* rm_base = rot_m4 + static_cast<size_t>(p) * m4;
        for (int k4 = 0; k4 < m4; ++k4) {
          const int k0 = k4 << 2;
          const float4 w = __ldg(rm_base + k4);
          acc = fmaf(w.x, buf_y[(k0 + 0) * tile_stride + lc], acc);
          acc = fmaf(w.y, buf_y[(k0 + 1) * tile_stride + lc], acc);
          acc = fmaf(w.z, buf_y[(k0 + 2) * tile_stride + lc], acc);
          acc = fmaf(w.w, buf_y[(k0 + 3) * tile_stride + lc], acc);
        }
      }
      const size_t out_idx = row_offset + static_cast<size_t>(p) * d + j;
      StoreRotatedScalar(output, out_idx, acc, kOutBf16);
      if constexpr (!kOutBf16) {
        t_min = fminf(t_min, acc);
        t_max = fmaxf(t_max, acc);
      }
    }
  }
}

// Step 4: Reduce per-tile (min, max) for FP32 mode when requested, padded to
// a multiple of 16 pairs per row (tile 0 zeros the padding slots).
if constexpr (!kOutBf16) {
  if (tile_ranges != nullptr) {
#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
      t_min = fminf(t_min, __shfl_down_sync(kFullWarpMask, t_min, offset));
      t_max = fmaxf(t_max, __shfl_down_sync(kFullWarpMask, t_max, offset));
    }
    if (lane == 0) {
      warp_min[warp] = t_min;
      warp_max[warp] = t_max;
    }
    __syncthreads();
    const int padded_tiles =
        (tiles + kLiteRtNvidiaRotatedLinearTileRangePad - 1) &
        ~(kLiteRtNvidiaRotatedLinearTileRangePad - 1);
    if (tid == 0) {
      float rmin = 0.0f;
      float rmax = 0.0f;
#pragma unroll
      for (int w = 0; w < kBlockWarps; ++w) {
        rmin = fminf(rmin, warp_min[w]);
        rmax = fmaxf(rmax, warp_max[w]);
      }
      const size_t range_idx = (row * static_cast<size_t>(padded_tiles) +
                                static_cast<size_t>(tile)) *
                               2;
      tile_ranges[range_idx + 0] = rmin;
      tile_ranges[range_idx + 1] = rmax;
    }
    if (tile == 0) {
      const int pad_count = padded_tiles - tiles;
      if (tid < pad_count) {
        const size_t pad_idx = (row * static_cast<size_t>(padded_tiles) +
                                static_cast<size_t>(tiles + tid)) *
                               2;
        tile_ranges[pad_idx + 0] = 0.0f;
        tile_ranges[pad_idx + 1] = 0.0f;
      }
    }
  }
}
