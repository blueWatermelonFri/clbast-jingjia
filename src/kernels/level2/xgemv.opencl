// Remove this line to enable syntax highlighting
R"(

// Variable for testing
#define WGSMAX 1024

// local memory: 32KB, 8192 floats.
#define WPL 256 // work per loop

#define USE_LOCAL_MEM_X

// =================================================================================================

#define VEC_SIZE 1

#if VEC_SIZE == 1
  typedef real realV;
#elif VEC_SIZE == 2
  typedef real2 realV;
#elif VEC_SIZE == 4
  typedef real4 realV;
#elif VEC_SIZE == 8
  typedef real8 realV;
#elif VEC_SIZE == 16
  typedef real16 realV;
#endif

// =================================================================================================

// General version of kernel that support arbitary input m & n
__kernel
void XgemvCol(const int m, const int n,
               const real alpha,
               const real beta,
               const int a_rotated,
               const __global real* restrict agm, const int a_offset, const int a_ld,
               const __global real* restrict xgm, const int x_offset, const int x_inc,
               __global real* ygm, const int y_offset, const int y_inc,
               const int do_conjugate, const int parameter,
               const int kl, const int ku){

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
  #ifdef USE_LOCAL_MEM_X
    __local real xlm[WPL];
  #endif

  // Initializes the accumulation registers
  #pragma promote_to_registers
  real acc2[VEC_SIZE];
  #pragma unroll
  for(int i = 0; i < VEC_SIZE; i++){
    acc2[i] = ZERO;
  }

  // Loops over WPL sized portions of the work
  for (int kblock = 0; kblock < n; kblock += WPL){
    const int real_WPL = (kblock + WPL > n) ? (n - kblock) : WPL;

    // Loads the vector X into local memory
    #ifdef USE_LOCAL_MEM_X
      for (int i = lid; i < real_WPL; i += WGSX * WGSY) {
        xlm[i] = xgm[kblock + i];
      }
    #endif

    // Synchronizes all threads in a workgroup
    barrier(CLK_LOCAL_MEM_FENCE);

    // Loops over WGSY sized portions of the work
    if(work_m_upper <= m){
      for (int kwp = lidY; kwp < real_WPL; kwp += WGSY) {
        // The multiply-add function (not rotated)
        const int k = kblock + kwp;
        realV avec = agm_v[(a_ld / VEC_SIZE) * k + gidX];

        #ifdef USE_LOCAL_MEM_X
          #if VEC_SIZE == 1
            MultiplyAdd(acc2[0], xlm[kwp], avec);
          #elif VEC_SIZE == 4
            MultiplyAdd(acc2[0], xlm[kwp], avec.x);
            MultiplyAdd(acc2[1], xlm[kwp], avec.y);
            MultiplyAdd(acc2[2], xlm[kwp], avec.z);
            MultiplyAdd(acc2[3], xlm[kwp], avec.w);
          #endif
        #else
          #if VEC_SIZE == 1
            MultiplyAdd(acc2[0], xgm[k], avec);
          #elif VEC_SIZE == 4
            MultiplyAdd(acc2[0], xgm[k], avec.x);
            MultiplyAdd(acc2[1], xgm[k], avec.y);
            MultiplyAdd(acc2[2], xgm[k], avec.z);
            MultiplyAdd(acc2[3], xgm[k], avec.w);
          #endif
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
        Add(lm[WGSX * lidY + lidX], lm[WGSX * lidY + lidX], lm[WGSX * (lidY + s) + lidX]);
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    if(lidY == 0){
      int idx = gidX * y_inc + y_offset;
      realV yval = ygm_v[idx];
      ygm_v[idx] = alpha * lm[lidX] + beta * yval;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}


__kernel void XgemvRow(const int m, const int n,
                const real arg_alpha,
                const real arg_beta,
                const int a_rotated,
                const __global real* restrict agm, const int a_offset, const int a_ld,
                const __global real* restrict xgm, const int x_offset, const int x_inc,
                __global real* ygm, const int y_offset, const int y_inc,
                const int do_conjugate, const int parameter,
                const int kl, const int ku){
  // row major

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
  acc = 0;
  #pragma promote_to_registers
  real acc_remain = 0.0;
  realV* agm_v = (realV*)agm;
  realV* xgm_v = (realV*)xgm;
  realV* ygm_v = (realV*)ygm;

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
      for (i = lid; i < REAL_WPL/VEC_SIZE; i += WGSX * WGSY) {
        local_x[i] = xgm_v[(block_n * WPL / VEC_SIZE + i)];
      }
    // Synchronizes all threads in a workgroup
    barrier(CLK_LOCAL_MEM_FENCE);
  
    if (cur_m < m) {
      const int begin_n = block_n * WPL / VEC_SIZE;
      const int tile_loops = REAL_WPL/VEC_SIZE;
      for (cur_n = lid_x; cur_n < tile_loops; cur_n += WGSX) {
        // Reading A matrix, row is cur_m; col is (block_n + cur_n);
        acc += agm_v[cur_m * n / VEC_SIZE + (begin_n + cur_n)] * local_x[cur_n];
      }

#if VEC_SIZE == 4
      // deal with remain.
      if (block_n == num_blocks - 1) {
        cur_n = begin_n * VEC_SIZE + REAL_WPL / VEC_SIZE * VEC_SIZE + lid_x;
        for (; cur_n < n; cur_n += WGSX) {
          acc_remain += agm[cur_m * n + (cur_n)] * xgm[cur_n];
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
  lm[WGSX * lid_y + lid_x] = acc.x + acc.y + acc.z + acc.w + acc_remain;
#endif
  barrier(CLK_LOCAL_MEM_FENCE);

  // warp level reduction.
  for (int s = WGSX / 2; s > 0; s = s >> 1) {
    if (lid_x < s) {
      lm[WGSX * lid_y + lid_x] = lm[WGSX * lid_y + lid_x] + lm[WGSX * lid_y + lid_x + s];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  // ygm is not colaleced access.
  if (cur_m < m) {
    if (lid_x == 0) {
      ygm[cur_m] = arg_alpha * lm[WGSX * lid_y] + arg_beta * ygm[cur_m]; 
    }
  }
}

// Remove this line to enable syntax highlighting
)"