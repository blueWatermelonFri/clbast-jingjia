
R"(
#define ROUTINE_TRSV_FAST
#if defined(ROUTINE_TRSV_FAST)

// Variable for testing
#define WGSMAX 512

// local memory: 32KB, 8192 floats.
#define WPL 512 // work per loop

// =================================================================================================

#define VEC_SIZE 1

#if 0
#define debug_printf printf
#else
#define debug_printf
#endif

__kernel void XtrsvgemvRow(const int m, const int n, const int a_rotated,
                           const __global real *restrict agm,
                           const int a_offset, const int a_ld,
                           const __global real *restrict xgm,
                           const int x_offset, const int x_inc,
                           __global real *ygm, const int y_offset,
                           const int y_inc, const int do_conjugate) {

#if VEC_SIZE == 1
  typedef real realV;
#elif VEC_SIZE == 4
  typedef real4 realV;
#endif

  __local realV local_x[WPL / VEC_SIZE];

  const int WGSX = get_local_size(0);
  const int WGSY = get_local_size(1);

  const int lid_x = get_local_id(0);
  const int lid_y = get_local_id(1);
  const int lid = lid_x + lid_y * WGSX;
  const int group_id = get_group_id(1);
  const int num_groups = get_num_groups(1);

  const int cur_m = group_id * WGSY + lid_y;

#pragma promote_to_registers
  realV acc;
#if VEC_SIZE == 1
  SetToZero(acc);
#elif VEC_SIZE == 4
  SetToZeroV(acc);
#endif
#pragma promote_to_registers
  real acc_remain;
  SetToZero(acc_remain);
  realV *agm_v = (realV *)agm;
  realV *xgm_v = (realV *)xgm;
  realV *ygm_v = (realV *)ygm;

  int block_n = 0, cur_n = 0;
  int i = 0;

  // 4006 float
  const int num_blocks = (n + WPL - 1) / WPL;
  const int last_block_len = n - (num_blocks - 1) * WPL;

  for (block_n = 0; block_n < num_blocks; block_n += 1) {
    // load glocal vector x to local_x.
    // number of scalars.
    const int REAL_WPL = (block_n == num_blocks - 1) ? (last_block_len) : WPL;
    // 最后一个不足vec_size的,没有load进来.
    for (i = lid; i < REAL_WPL / VEC_SIZE; i += WGSX * WGSY) {
      local_x[i] = xgm_v[(block_n * WPL / VEC_SIZE + i) * x_inc + x_offset];
    }
    // Synchronizes all threads in a workgroup
    barrier(CLK_LOCAL_MEM_FENCE);

    if (cur_m < m) {
      const int begin_n = block_n * WPL / VEC_SIZE;
      const int tile_loops = REAL_WPL / VEC_SIZE;
      for (cur_n = lid_x; cur_n < tile_loops; cur_n += WGSX) {
// Reading A matrix, row is cur_m; col is (block_n + cur_n);
#if VEC_SIZE == 1
        MultiplyAdd(acc,
                    agm_v[cur_m * a_ld / VEC_SIZE + (begin_n + cur_n) +
                          (a_offset / VEC_SIZE)],
                    local_x[cur_n]);
#elif VEC_SIZE == 4
        MultiplyAddV(acc,
                     agm_v[cur_m * a_ld / VEC_SIZE + (begin_n + cur_n) +
                           (a_offset / VEC_SIZE)],
                     local_x[cur_n]);
#endif
      }

#if VEC_SIZE == 4
      // deal with remain.
      if (block_n == num_blocks - 1) {
        cur_n = begin_n * VEC_SIZE + REAL_WPL / VEC_SIZE * VEC_SIZE + lid_x;
        for (; cur_n < n; cur_n += WGSX) {
          MultiplyAdd(acc_remain, agm[cur_m * a_ld + (cur_n) + a_offset],
                      xgm[cur_n]);
        }
      }
#endif
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  __local real lm[WGSMAX];

  // [WGSY][WGSX] reduction to [WGSY].
#if VEC_SIZE == 1
  lm[WGSX * lid_y + lid_x] = acc;
#elif VEC_SIZE == 4
  Add(acc_remain, acc_remain, acc.x);
  Add(acc_remain, acc_remain, acc.y);
  Add(acc_remain, acc_remain, acc.z);
  Add(acc_remain, acc_remain, acc.w);
  lm[WGSX * lid_y + lid_x] = acc_remain;
#endif
  barrier(CLK_LOCAL_MEM_FENCE);

  // warp level reduction.

  // for (int s = WGSX / 2; s > 0; s = s >> 1) {
  //   if (lid_x < s) {
  //     Add(lm[WGSX * lid_y + lid_x], lm[WGSX * lid_y + lid_x], lm[WGSX * lid_y
  //     + lid_x + s]);
  //   }
  //   barrier(CLK_LOCAL_MEM_FENCE);
  // }
  const int opt_index = WGSX * lid_y + lid_x;
  for (int s = WGSX / 2; s > 0; s = s >> 1) {
    if (lid_x < s) {
      Add(lm[WGSX * lid_y + lid_x], lm[WGSX * lid_y + lid_x],
          lm[WGSX * lid_y + lid_x + s]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  // ygm is not colaleced access.
  if (cur_m < m) {
    if (lid_x == 0) {
      ygm[(cur_m)*y_inc + y_offset] = lm[WGSX * lid_y];
      // AXPBY(ygm[(cur_m) * y_inc + y_offset], alpha, lm[WGSX * lid_y], beta,
      // ygm[(cur_m) * y_inc + y_offset]);
    }
  }
}

#ifndef TRSV_BLOCK_SIZE_FAST
// The block size for forward or backward substition
#define TRSV_BLOCK_SIZE_FAST 64
#endif

__kernel __attribute__((reqd_work_group_size(TRSV_BLOCK_SIZE_FAST, 1, 1))) void
trsv_forward_fast(int n, const __global real *A, const int a_offset, int a_ld,
                  __global real *b, const int b_offset, int b_inc,
                  __global real *x, const int x_offset, int x_inc,
                  const int is_transposed, const int is_unit_diagonal,
                  const int do_conjugate) {
  __local real alm[TRSV_BLOCK_SIZE_FAST][TRSV_BLOCK_SIZE_FAST];
  __local real xlm[TRSV_BLOCK_SIZE_FAST];
  const int tid = get_local_id(0);

  // Pre-loads the data into local memory
  if (tid < n) {
    Subtract(xlm[tid], b[tid * b_inc + b_offset], x[tid * x_inc + x_offset]);
    if (is_transposed == 0) {
      for (int i = 0; i < n; ++i) {
        alm[i][tid] = A[i + tid * a_ld + a_offset];
        debug_printf("---------------A[%d,%d] = %f----------------\n", i, tid,
                     A[i + tid * a_ld + a_offset]);
      }
    } else {
      for (int i = 0; i < n; ++i) {
        alm[i][tid] = A[tid + i * a_ld + a_offset];
      }
    }
    if (do_conjugate) {
      for (int i = 0; i < n; ++i) {
        COMPLEX_CONJUGATE(alm[i][tid]);
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Computes the result (single-threaded for now)
  if (tid == 0) {
    for (int i = 0; i < n; ++i) {
      debug_printf("A[%d,%d] = %f ", i, i, alm[i][i]);
      for (int j = 0; j < i; ++j) {
        debug_printf("A[%d,%d] = %f  ", i, j, alm[i][j]);
        MultiplySubtract(xlm[i], alm[i][j], xlm[j]);
      }
      debug_printf("xlm[%d] = %f.\n", i, xlm[i]);
      if (is_unit_diagonal == 0) {
        DivideFull(xlm[i], xlm[i], alm[i][i]);
      }
    }
  }

  // // opt
  // if (tid == 0) {
  //    if (is_unit_diagonal == 0) { DivideFull(xlm[0], xlm[0], alm[0][0]); }
  //    MultiplySubtract(xlm[1], alm[1][0], xlm[0]);
  //    if (is_unit_diagonal == 0) { DivideFull(xlm[1], xlm[1], alm[1][1]); }
  // }
  // if (tid < 4) {
  //     MultiplySubtract(xlm[2], alm[2][tid], xlm[tid]);
  //     if (tid == 0) {
  //       if (is_unit_diagonal == 0) { DivideFull(xlm[3], xlm[3], alm[3][3]); }
  //     }
  // }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Stores the results
  if (tid < n) {
    x[tid * x_inc + x_offset] = xlm[tid];
  }
}

__kernel __attribute__((reqd_work_group_size(TRSV_BLOCK_SIZE_FAST, 1, 1))) void
trsv_backward_fast(int n, const __global real *A, const int a_offset, int a_ld,
                   __global real *b, const int b_offset, int b_inc,
                   __global real *x, const int x_offset, int x_inc,
                   const int is_transposed, const int is_unit_diagonal,
                   const int do_conjugate) {
  __local real alm[TRSV_BLOCK_SIZE_FAST][TRSV_BLOCK_SIZE_FAST];
  __local real xlm[TRSV_BLOCK_SIZE_FAST];
  const int tid = get_local_id(0);

  // Pre-loads the data into local memory
  if (tid < n) {
    Subtract(xlm[tid], b[tid * b_inc + b_offset], x[tid * x_inc + x_offset]);
    if (is_transposed == 0) {
      for (int i = 0; i < n; ++i) {
        alm[i][tid] = A[i + tid * a_ld + a_offset];
      }
    } else {
      for (int i = 0; i < n; ++i) {
        alm[i][tid] = A[tid + i * a_ld + a_offset];
      }
    }
    if (do_conjugate) {
      for (int i = 0; i < n; ++i) {
        COMPLEX_CONJUGATE(alm[i][tid]);
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Computes the result (single-threaded for now)
  if (tid == 0) {
    for (int i = n - 1; i >= 0; --i) {
      for (int j = i + 1; j < n; ++j) {
        MultiplySubtract(xlm[i], alm[i][j], xlm[j]);
      }
      if (is_unit_diagonal == 0) {
        DivideFull(xlm[i], xlm[i], alm[i][i]);
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Stores the results
  if (tid < n) {
    x[tid * x_inc + x_offset] = xlm[tid];
  }
}

// debug_printf("tmp_result_lm[%d] = %f, xlm[tid] = %f, A[len * a_ld + tid] =
// %f. "
//              "A[len * a_ld + len] = %f\n",
//              tid, tmp_result_lm[tid], xlm[tid], A[len * a_ld + tid],
//              A[len * a_ld + len]);
// debug_printf("tmp_result_lm[%d] = %f\n", tid, tmp_result_lm[tid]);

#define opt_tmp(len, r_len, tid, a_ld, tmp_result_lm, xlm, A,                  \
                is_unit_diagonal)                                              \
  if (tid < len) {                                                             \
    tmp_result_lm[tid] = xlm[tid] * A[len * a_ld + tid + a_offset];            \
    for (int s = r_len >> 1; s > 0; s = s >> 1) {                              \
      if (tid < s) {                                                           \
        Add(tmp_result_lm[tid], tmp_result_lm[tid], tmp_result_lm[tid + s]);   \
      }                                                                        \
      barrier(CLK_LOCAL_MEM_FENCE);                                            \
    }                                                                          \
    if (tid == 0) {                                                            \
      xlm[len] = xlm[len] - tmp_result_lm[0];                                  \
      if (is_unit_diagonal == 0) {                                             \
        DivideFull(xlm[len], xlm[len], A[len * a_ld + len + a_offset]);        \
      }                                                                        \
    }                                                                          \
  }                                                                            \
  barrier(CLK_LOCAL_MEM_FENCE);

// #define opt_tmp(len, r_len, tid, a_ld, tmp_result_lm, xlm, A,                  \
//                 is_unit_diagonal)                                              \
//   if (tid < len) {                                                             \
//     tmp_result_lm[tid] = xlm[tid] * A[len * a_ld + tid + a_offset];            \
//     if (tid == 0) {                                                            \
//       for (int i = 0; i < len; ++i) {                                          \
//         xlm[len] = xlm[len] - tmp_result_lm[i];                                \
//       }                                                                        \
//       if (is_unit_diagonal == 0) {                                             \
//         DivideFull(xlm[len], xlm[len], A[len * a_ld + len + a_offset]);        \
//       }                                                                        \
//     }                                                                          \
//   }

__kernel __attribute__((reqd_work_group_size(TRSV_BLOCK_SIZE_FAST, 1, 1))) void
trsv_forward_fast_opt(int n, const __global real *A, const int a_offset,
                      int a_ld, __global real *b, const int b_offset, int b_inc,
                      __global real *x, const int x_offset, int x_inc,
                      const int is_transposed, const int is_unit_diagonal,
                      const int do_conjugate) {
  // __local real alm[TRSV_BLOCK_SIZE_FAST][TRSV_BLOCK_SIZE_FAST];
  // __local real alm[TRSV_BLOCK_SIZE_FAST];
  __local real xlm[TRSV_BLOCK_SIZE_FAST];
  __local real tmp_result_lm[TRSV_BLOCK_SIZE_FAST];
  const int tid = get_local_id(0);
  debug_printf("-------tid = %d.--------------\n", tid);

  const int b_index = tid * b_inc + b_offset;
  const int x_index = tid * x_inc + x_offset;
  SetToZero(tmp_result_lm[tid]);
  // Pre-loads the data into local memory
  if (tid < n) {
    Subtract(xlm[tid], b[b_index], x[x_index]);
    debug_printf("xlm[tid] = %f, b[b_index] = %f, x[x_index] = %f, "
                 "tmp_result_lm[tid] = %f\n",
                 xlm[tid], b[b_index], x[x_index], tmp_result_lm[tid]);
    // for (int i = 0; i < n; ++i) {
    //   debug_printf("A[%d,%d] = %f\n", tid, i, A[i + tid * a_ld + a_offset]);
    // }
  }

  barrier(CLK_LOCAL_MEM_FENCE);

  // Computes the result (single-threaded for now)
  // if (n > 61) {
  if (tid == 0) {
    if (is_unit_diagonal == 0) {
      DivideFull(xlm[0], xlm[0], A[a_offset]);
    }
  }
  // if (tid < len) {
  opt_tmp(1, 1, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(2, 2, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(3, 4, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(4, 4, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(5, 8, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(6, 8, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(7, 8, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(8, 8, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(9, 16, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(10, 16, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(11, 16, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(12, 16, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(13, 16, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(14, 16, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(15, 16, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(16, 16, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(17, 32, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(18, 32, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(19, 32, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(20, 32, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(21, 32, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(22, 32, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(23, 32, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(24, 32, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(25, 32, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(26, 32, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(27, 32, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(28, 32, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(29, 32, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(30, 32, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(31, 32, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(32, 32, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(33, 64, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(34, 64, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(35, 64, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(36, 64, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(37, 64, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(38, 64, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(39, 64, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(40, 64, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(41, 64, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(42, 64, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(43, 64, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(44, 64, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(45, 64, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(46, 64, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(47, 64, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(48, 64, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(49, 64, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(50, 64, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(51, 64, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(52, 64, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(53, 64, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(54, 64, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(55, 64, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(56, 64, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(57, 64, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(58, 64, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(59, 64, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(60, 64, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(61, 64, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(62, 64, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  opt_tmp(63, 64, tid, a_ld, tmp_result_lm, xlm, A, is_unit_diagonal);
  // }

  // Stores the results
  if (tid < n) {
    x[x_index] = xlm[tid];
  }
}

#undef WGSMAX
#undef WPL
#undef VEC_SIZE

#undef TRSV_BLOCK_SIZE_FAST

#endif
// =================================================================================================

// End of the C++11 raw string literal
)"
