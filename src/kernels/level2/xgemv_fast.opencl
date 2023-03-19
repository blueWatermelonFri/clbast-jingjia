// Remove this line to enable syntax highlighting
R"(

// Variable for testing
#define WGSMAXFAST 1024

// local memory: 32KB, 8192 floats.
#define WPL_FAST 256 // work per loop

// =================================================================================================

#define VEC_SIZE_FAST 4

#if VEC_SIZE_FAST == 1
  typedef real realVF;
#elif VEC_SIZE_FAST == 2
  typedef real2 realVF;
#elif VEC_SIZE_FAST == 4
  typedef real4 realVF;
#elif VEC_SIZE_FAST == 8
  typedef real8 realVF;
#elif VEC_SIZE_FAST == 16
  typedef real16 realVF;
#endif

// =================================================================================================

// General version of kernel that support arbitary input m & n
__kernel
void XgemvColFast(const int m, const int n,
               const real alpha,
               const real beta,
               const int a_rotated,
               const __global real* restrict agm, const int a_offset, const int a_ld,
               const __global real* restrict xgm, const int x_offset, const int x_inc,
               __global real* ygm, const int y_offset, const int y_inc,
               const int do_conjugate, const int parameter,
               const int kl, const int ku){
 
  const realVF *agm_v = (realVF*)agm;
  realVF *ygm_v = (realVF*)ygm;

  const int WGSX = get_local_size(0);
  const int WGSY = get_local_size(1);

  const int gidX = get_global_id(0);
  const int lidX = get_local_id(0);

  const int lidY = get_local_id(1);

  const int lid = lidX * WGSY + lidY;
  const int work_m_upper = (gidX + 1) * VEC_SIZE_FAST;

  // Local memory for the vector X
  __local real xlm[WPL_FAST];

  // Initializes the accumulation registers
  #pragma promote_to_registers
  real acc2[VEC_SIZE_FAST];
  #pragma unroll
  for(int i = 0; i < VEC_SIZE_FAST; i++){
    SetToZero(acc2[i]);
  }

  // Loops over WPL sized portions of the work
  for (int kblock = 0; kblock < n; kblock += WPL_FAST){
    const int real_WPL = (kblock + WPL_FAST > n) ? (n - kblock) : WPL_FAST;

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
        realVF avec = agm_v[(a_ld / VEC_SIZE_FAST) * k + gidX + (a_offset / VEC_SIZE_FAST)];

        #if VEC_SIZE_FAST == 1
          MultiplyAdd(acc2[0], xlm[kwp], avec);
        #elif VEC_SIZE_FAST == 4
          MultiplyAdd(acc2[0], xlm[kwp], avec.x);
          MultiplyAdd(acc2[1], xlm[kwp], avec.y);
          MultiplyAdd(acc2[2], xlm[kwp], avec.z);
          MultiplyAdd(acc2[3], xlm[kwp], avec.w);
        #endif
      }
    }
  }

  __local realVF lm[WGSMAXFAST];

  #if VEC_SIZE_FAST == 1
    lm[WGSX * lidY + lidX] = acc2[0];
  #elif VEC_SIZE_FAST == 4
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
      #if VEC_SIZE == 1
        AXPBY(ygm_v[idx], alpha, lm[lidX], beta, ygm_v[idx]);
      #elif VEC_SIZE == 4
        AXPBYV(ygm_v[idx], alpha, lm[lidX], beta, ygm_v[idx]);
      #endif
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}


__kernel void XgemvRowFast(const int m, const int n,
                const real arg_alpha,
                const real arg_beta,
                const int a_rotated,
                const __global real* restrict agm, const int a_offset, const int a_ld,
                const __global real* restrict xgm, const int x_offset, const int x_inc,
                __global real* ygm, const int y_offset, const int y_inc,
                const int do_conjugate, const int parameter,
                const int kl, const int ku){

  __local realVF local_x[WPL_FAST / VEC_SIZE_FAST];

  const int WGSX = get_local_size(0);
  const int WGSY = get_local_size(1);

  const int lid_x = get_local_id(0);
  const int lid_y = get_local_id(1);
  const int lid = lid_x + lid_y * WGSX;
  const int group_id = get_group_id(1);
  const int num_groups = get_num_groups(1);

  const int cur_m = group_id * WGSY + lid_y;

  #pragma promote_to_registers
  realVF acc;
  SetToZeroV(acc);
  #pragma promote_to_registers
  real acc_remain;
  SetToZero(acc_remain);
  realVF* agm_v = (realVF*)agm;
  realVF* xgm_v = (realVF*)xgm;
  realVF* ygm_v = (realVF*)ygm;

  int block_n = 0, cur_n = 0;
  int i = 0;

  // 4006 float
  const int num_blocks = (n + WPL_FAST - 1) / WPL_FAST;
  const int last_block_len = n - (num_blocks - 1) * WPL_FAST;

  for (block_n = 0; block_n < num_blocks; block_n += 1) {
    // load glocal vector x to local_x.
    // number of scalars.
    const int REAL_WPL = (block_n == num_blocks - 1) ? (last_block_len) : WPL_FAST;
      // 最后一个不足vec_size的,没有load进来.
      for (i = lid; i < REAL_WPL/VEC_SIZE_FAST; i += WGSX * WGSY) {
        local_x[i] = xgm_v[(block_n * WPL_FAST / VEC_SIZE_FAST + i) * x_inc + x_offset];
      }
    // Synchronizes all threads in a workgroup
    barrier(CLK_LOCAL_MEM_FENCE);
  
    if (cur_m < m) {
      const int begin_n = block_n * WPL_FAST / VEC_SIZE_FAST;
      const int tile_loops = REAL_WPL/VEC_SIZE_FAST;
      for (cur_n = lid_x; cur_n < tile_loops; cur_n += WGSX) {
        // Reading A matrix, row is cur_m; col is (block_n + cur_n);
        #if VEC_SIZE == 1
          MultiplyAdd(acc, agm_v[cur_m * n / VEC_SIZE_FAST + (begin_n + cur_n) + (a_offset / VEC_SIZE_FAST)], local_x[cur_n]);
        #elif VEC_SIZE == 4
          MultiplyAddV(acc, agm_v[cur_m * n / VEC_SIZE_FAST + (begin_n + cur_n) + (a_offset / VEC_SIZE_FAST)], local_x[cur_n]);
        #endif
      }

#if VEC_SIZE_FAST == 4
      // deal with remain.
      if (block_n == num_blocks - 1) {
        cur_n = begin_n * VEC_SIZE_FAST + REAL_WPL / VEC_SIZE_FAST * VEC_SIZE_FAST + lid_x;
        for (; cur_n < n; cur_n += WGSX) {
          MultiplyAdd(acc_remain, agm[cur_m * a_ld + (cur_n) + a_offset], xgm[cur_n]);
        }
      }
#endif
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  __local real lm[WGSMAXFAST];
  
  // [WGSY][WGSX] reduction to [WGSY].
#if VEC_SIZE_FAST == 1
  lm[WGSX * lid_y + lid_x] = acc;
#elif VEC_SIZE_FAST == 4
  Add(acc_remain, acc_remain, acc.x);
  Add(acc_remain, acc_remain, acc.y);
  Add(acc_remain, acc_remain, acc.z);
  Add(acc_remain, acc_remain, acc.w);
  lm[WGSX * lid_y + lid_x] = acc_remain;
#endif
  barrier(CLK_LOCAL_MEM_FENCE);

  // warp level reduction.
  for (int s = WGSX / 2; s > 0; s = s >> 1) {
    if (lid_x < s) {
      Add(lm[WGSX * lid_y + lid_x], lm[WGSX * lid_y + lid_x], lm[WGSX * lid_y + lid_x + s]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  // ygm is not colaleced access.
  if (cur_m < m) {
    if (lid_x == 0) {
      AXPBY(ygm[(cur_m) * y_inc + y_offset], arg_alpha, lm[WGSX * lid_y], arg_beta, ygm[(cur_m) * y_inc + y_offset]);
    }
  }
}

// Remove this line to enable syntax highlighting
)"