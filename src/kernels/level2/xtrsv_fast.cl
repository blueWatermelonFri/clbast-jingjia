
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

__kernel
void XtrsvgemvCol(const int m, const int n, const int a_rotated,
                           const __global real *restrict agm,
                           const int a_offset, const int a_ld,
                           const __global real *restrict xgm,
                           const int x_offset, const int x_inc,
                           __global real *ygm, const int y_offset,
                           const int y_inc, const int do_conjugate){
#if VEC_SIZE == 1
  typedef real realV;
#elif VEC_SIZE == 4
  typedef real4 realV;
#endif

  const realV *agm_v = (realV*)agm;
  realV *ygm_v = (realV*)ygm;

  const int WGSX = get_local_size(0);
  const int WGSY = get_local_size(1);

  const int gidX = get_global_id(0);
  const int lidX = get_local_id(0);

  const int lidY = get_local_id(1);

  const int lid = lidX * WGSY + lidY;
  const int work_m_upper = (gidX + 1) * VEC_SIZE;

  // Local memory for the vector X
  __local real xlm[WPL];

  // Initializes the accumulation registers
  #pragma promote_to_registers
  real acc2[VEC_SIZE];
  #pragma unroll
  for(int i = 0; i < VEC_SIZE; i++){
    SetToZero(acc2[i]);
  }

  // Loops over WPL sized portions of the work
  for (int kblock = 0; kblock < n; kblock += WPL){
    const int real_WPL = (kblock + WPL > n) ? (n - kblock) : WPL;

    // Loads the vector X into local memory
    for (int i = lid; i < real_WPL; i += WGSX * WGSY) {
      xlm[i] = xgm[(kblock + i) * x_inc + x_offset];
    }

    // Synchronizes all threads in a workgroup
    barrier(CLK_LOCAL_MEM_FENCE);

    // Loops over WGSY sized portions of the work
    if(work_m_upper <= m){
      for (int kwp = lidY; kwp < real_WPL; kwp += WGSY) {
        // The multiply-add function (not rotated)
        const int k = kblock + kwp;
        realV avec = agm_v[(a_ld / VEC_SIZE) * k + gidX + (a_offset / VEC_SIZE)];

        #if VEC_SIZE == 1
          MultiplyAdd(acc2[0], xlm[kwp], avec);
        #elif VEC_SIZE == 4
          MultiplyAdd(acc2[0], xlm[kwp], avec.x);
          MultiplyAdd(acc2[1], xlm[kwp], avec.y);
          MultiplyAdd(acc2[2], xlm[kwp], avec.z);
          MultiplyAdd(acc2[3], xlm[kwp], avec.w);
        #endif
      }
    }
  }

  __local realV lm[WGSMAX];

  #if VEC_SIZE == 1
    lm[WGSX * lidY + lidX] = acc2[0];
  #elif VEC_SIZE == 4
    lm[WGSX * lidY + lidX].x = acc2[0];
    lm[WGSX * lidY + lidX].y = acc2[1];
    lm[WGSX * lidY + lidX].z = acc2[2];
    lm[WGSX * lidY + lidX].w = acc2[3];
  #endif
  barrier(CLK_LOCAL_MEM_FENCE);

  // Performs reduction in local memory
  if(work_m_upper <= m){
    for (int s = WGSY / 2; s > 0; s >>= 1) {
      if (lidY < s) {
        #if VEC_SIZE == 1
          Add(lm[WGSX * lidY + lidX], lm[WGSX * lidY + lidX], lm[WGSX * (lidY + s) + lidX]);
        #elif VEC_SIZE == 4
          AddV(lm[WGSX * lidY + lidX], lm[WGSX * lidY + lidX], lm[WGSX * (lidY + s) + lidX]);
        #endif
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    if(lidY == 0){
      int idx = gidX * y_inc + y_offset;
      ygm_v[idx] = lm[lidX];
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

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
    }
  }
}


#undef WGSMAX
#undef WPL
#undef VEC_SIZE

// trsv sub
#ifndef TRSV_BLOCK_SIZE_FAST
// The block size for forward or backward substition
#define TRSV_BLOCK_SIZE_FAST 64
#endif

inline void sub_forward_fast_opt(const int n, const int len, const int r_len,
                                 const int tid, const int a_ld,
                                 real *const tmp_result_lm, real *const xlm,
                                 const real *const A, const int a_offset,
                                 const int is_transposed,
                                 const int is_unit_diagonal,
                                 const int do_conjugate) {
  if (len < n && tid < len) {
    real a;
    SetToZero(a);
    if (tid < n) {
      if (is_transposed == 0) {
        a = A[len + tid * a_ld + a_offset];
      } else {
        a = A[tid + len * a_ld + a_offset];
      }
      if (do_conjugate) {
        COMPLEX_CONJUGATE(a);
      }
    }
    Multiply(tmp_result_lm[tid], xlm[tid], a);
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = r_len >> 1; s > 0; s = s >> 1) {
      if (tid < s) {
        Add(tmp_result_lm[tid], tmp_result_lm[tid], tmp_result_lm[tid + s]);
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0) {
      Subtract(xlm[len], xlm[len], tmp_result_lm[0]);
      if (is_unit_diagonal == 0) {
        DivideFull(xlm[len], xlm[len], A[len * a_ld + len + a_offset]);
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

__kernel __attribute__((reqd_work_group_size(TRSV_BLOCK_SIZE_FAST, 1, 1))) void
trsv_forward_fast_opt(const int n, const __global real *A, const int a_offset,
                      const int a_ld, const __global real *b,
                      const int b_offset, const int b_inc, __global real *x,
                      const int x_offset, const int x_inc,
                      const int is_transposed, const int is_unit_diagonal,
                      const int do_conjugate, const int i) {
  __local real xlm[TRSV_BLOCK_SIZE_FAST];
  __local real tmp_result_lm[TRSV_BLOCK_SIZE_FAST];
  const int tid = get_local_id(0);
  const int b_index = tid * b_inc + b_offset;
  const int x_index = tid * x_inc + x_offset;

  // Pre-loads the data into local memory
  SetToZero(tmp_result_lm[tid]);
  SetToZero(xlm[tid]);
  if (i == 0) {
    if (tid < n) {
      xlm[tid] = b[b_index];
    }
  } else {
    if (tid < n) {
      Subtract(xlm[tid], b[b_index], x[x_index]);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Computes the result (single-threaded for now)
  if (tid == 0) {
    if (is_unit_diagonal == 0) {
      DivideFull(xlm[0], xlm[0], A[a_offset]);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  sub_forward_fast_opt(n, 1, 1, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 2, 2, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 3, 4, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 4, 4, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 5, 8, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 6, 8, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 7, 8, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 8, 8, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 9, 16, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 10, 16, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 11, 16, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 12, 16, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 13, 16, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 14, 16, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 15, 16, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 16, 16, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 17, 32, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 18, 32, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 19, 32, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 20, 32, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 21, 32, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 22, 32, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 23, 32, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 24, 32, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 25, 32, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 26, 32, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 27, 32, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 28, 32, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 29, 32, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 30, 32, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 31, 32, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 32, 32, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 33, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 34, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 35, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 36, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 37, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 38, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 39, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 40, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 41, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 42, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 43, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 44, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 45, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 46, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 47, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 48, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 49, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 50, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 51, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 52, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 53, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 54, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 55, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 56, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 57, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 58, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 59, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 60, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 61, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 62, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);
  sub_forward_fast_opt(n, 63, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                       is_transposed, is_unit_diagonal, do_conjugate);

  // Stores the results
  if (tid < n) {
    x[x_index] = xlm[tid];
  }
}

inline void sub_backward_fast_opt(const int n, const int len, const int r_len,
                                  const int tid, const int a_ld,
                                  real *const tmp_result_lm, real *const xlm,
                                  const real *const A, const int a_offset,
                                  const int is_transposed,
                                  const int is_unit_diagonal,
                                  const int do_conjugate) {
  if (n > len && tid > len) {
    real a;
    SetToZero(a);
    if (tid < n) {
      if (is_transposed == 0) {
        a = A[len + tid * a_ld + a_offset];
      } else {
        a = A[tid + len * a_ld + a_offset];
      }
      if (do_conjugate) {
        COMPLEX_CONJUGATE(a);
      }
    }
    Multiply(tmp_result_lm[tid], xlm[tid], a);
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = r_len >> 1; s > 0; s = s >> 1) {
      if (tid > 63 - s) {
        Add(tmp_result_lm[tid], tmp_result_lm[tid], tmp_result_lm[tid - s]);
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 63) {
      // for (int i = len + 1; i < n; i++) {
      //   Subtract(xlm[len], xlm[len], tmp_result_lm[i]);
      // }
      Subtract(xlm[len], xlm[len], tmp_result_lm[63]);
      if (is_unit_diagonal == 0) {
        DivideFull(xlm[len], xlm[len], A[len * a_ld + len + a_offset]);
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

__kernel __attribute__((reqd_work_group_size(TRSV_BLOCK_SIZE_FAST, 1, 1))) void
trsv_backward_fast_opt(const int n, const __global real *A, const int a_offset,
                       const int a_ld, const __global real *b,
                       const int b_offset, const int b_inc, __global real *x,
                       const int x_offset, const int x_inc,
                       const int is_transposed, const int is_unit_diagonal,
                       const int do_conjugate, const int i) {
  __local real xlm[TRSV_BLOCK_SIZE_FAST];
  __local real tmp_result_lm[TRSV_BLOCK_SIZE_FAST];
  const int tid = get_local_id(0);
  const int b_index = tid * b_inc + b_offset;
  const int x_index = tid * x_inc + x_offset;

  // Pre-loads the data into local memory
  SetToZero(tmp_result_lm[tid]);
  SetToZero(xlm[tid]);
  if (i == 0) {
    if (tid < n) {
      xlm[tid] = b[b_index];
    }
  } else {
    if (tid < n) {
      Subtract(xlm[tid], b[b_index], x[x_index]);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Computes the result (single-threaded for now)
  if (tid == 63 && 63 < n ) {
    if (is_unit_diagonal == 0) {
      DivideFull(xlm[63], xlm[63], A[63 + 63 * a_ld + a_offset]);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  sub_backward_fast_opt(n, 62, 1, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 61, 2, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 60, 4, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 59, 4, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 58, 8, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 57, 8, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 56, 8, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 55, 8, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 54, 16, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 53, 16, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 52, 16, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 51, 16, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 50, 16, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 49, 16, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 48, 16, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 47, 16, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 46, 32, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 45, 32, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 44, 32, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 43, 32, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 42, 32, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 41, 32, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 40, 32, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 39, 32, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 38, 32, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 37, 32, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 36, 32, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 35, 32, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 34, 32, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 33, 32, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 32, 32, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 31, 32, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 30, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 29, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 28, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 27, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 26, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 25, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 24, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 23, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 22, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 21, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 20, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 19, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 18, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 17, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 16, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 15, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 14, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 13, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 12, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 11, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 10, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 9, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 8, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 7, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 6, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 5, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 4, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 3, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 2, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 1, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);
  sub_backward_fast_opt(n, 0, 64, tid, a_ld, tmp_result_lm, xlm, A, a_offset,
                        is_transposed, is_unit_diagonal, do_conjugate);

  // Stores the results
  if (tid < n) {
    x[x_index] = xlm[tid];
  }
}

#undef TRSV_BLOCK_SIZE_FAST

#endif
// =================================================================================================

// End of the C++11 raw string literal
)"
