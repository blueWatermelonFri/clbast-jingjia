// Remove this line to enable syntax highlighting
R"(

// Variable for testing
#define WGSMAX 1024

// local memory: 32KB, 8192 floats.
#define WPL 256 // work per loop

// =================================================================================================

#define VEC_SIZE 1

// =================================================================================================

// General version of kernel that support arbitary input m & n
__kernel
void XgemvCol(const int m, const int n,
               const real_arg arg_alpha,
               const real_arg arg_beta,
               const int a_rotated,
               const __global real* restrict agm, const int a_offset, const int a_ld,
               const __global real* restrict xgm, const int x_offset, const int x_inc,
               __global real* ygm, const int y_offset, const int y_inc,
               const int do_conjugate, const int parameter,
               const int kl, const int ku){

  const real alpha = GetRealArg(arg_alpha);
  const real beta = GetRealArg(arg_beta);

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

  const int iLim = kl + ku + 1;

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
        int x = gidX;
        int y = kblock + kwp;

        realV avec;
        SetToZero(avec);

        // Banded matrices
        #if defined(ROUTINE_GBMV)
          int i = ku + x - y;
          if(i >= 0 && i < iLim)
            avec = agm_v[a_ld * y + i + a_offset];

        // For symmetric/hermitian matrices
        #elif defined(ROUTINE_HEMV) || defined(ROUTINE_SYMV)
          if ((parameter == 0 && y <= x) || (parameter == 1 && x <= y)) {
            avec = agm_v[a_ld * y + x + a_offset];
            #if defined(ROUTINE_HEMV)
              if (x == y) { avec.y = ZERO; }
            #endif
          }
          else {
            avec = agm_v[a_ld * x + y + a_offset];
            #if defined(ROUTINE_HEMV)
              COMPLEX_CONJUGATE(avec);
            #endif
          }
        
          // For symmetric/hermitian packed matrices
          #elif defined(ROUTINE_HPMV) || defined(ROUTINE_SPMV)
          if (parameter == 1) {//upper;
            if (x <= y) {//upper[lower]
              avec = agm_v[((y+1)*y)/2 + x + a_offset];
              #if defined(ROUTINE_HPMV)
                if (x == y) { avec.y = ZERO; }
              #endif
            }
            else {//upper[upper]
              avec = agm_v[((x+1)*x)/2 + y + a_offset];
              #if defined(ROUTINE_HPMV)
                COMPLEX_CONJUGATE(avec);
              #endif
            }
          }
          else {//lower;
            if (x >= y) {//lower[upper];
              avec = agm_v[((2*a_ld-(y+1))*y)/2 + x + a_offset];
              #if defined(ROUTINE_HPMV)
                if (x == y) { avec.y = ZERO; }
              #endif
            }
            else {//lower[lower];
              avec = agm_v[((2*a_ld-(x+1))*x)/2 + y + a_offset];
              #if defined(ROUTINE_HPMV)
                COMPLEX_CONJUGATE(avec);
              #endif
            }
          }

        // For symmetric/hermitian banded matrices
        #elif defined(ROUTINE_HBMV) || defined(ROUTINE_SBMV)
          if (parameter == 1) {
            if (x <= y) {
              const int m = kl - y;
              if (x >= y-kl && x <= y) { avec = agm_v[a_ld*y + m + x + a_offset]; }
              else { SetToZero(avec); }
              #if defined(ROUTINE_HBMV)
                if (x == y) { avec.y = ZERO; }
              #endif
            }
            else {
              const int m = kl - x;
              if (y >= x-kl && y <= x) { avec = agm_v[a_ld*x + m + y + a_offset]; }
              else { SetToZero(avec); }
              #if defined(ROUTINE_HBMV)
                COMPLEX_CONJUGATE(avec);
              #endif
            }
          }
          else {
            if (x >= y) {
              const int m = -y;
              if (x >= y && x < y+kl+1) { avec = agm_v[a_ld*y + m + x + a_offset]; }
              else { SetToZero(avec); }
              #if defined(ROUTINE_HBMV)
                if (x == y) { avec.y = ZERO; }
              #endif
            }
            else {
              const int m = -x;
              if (y >= x && y < x+kl+1) { avec = agm_v[a_ld*x + m + y + a_offset]; }
              else { SetToZero(avec); }
              #if defined(ROUTINE_HBMV)
                COMPLEX_CONJUGATE(avec);
              #endif
            }
          }

        // Triangular matrices
        #elif defined(ROUTINE_TRMV)
          if (((parameter == 0 || parameter == 2) && y <= x) ||
              ((parameter == 1 || parameter == 3) && x <= y)) {
            avec = agm_v[a_ld * y + x + a_offset];
            if (parameter >= 2 && y == x) {
              SetToOne(avec);
            }
          }
          
        #elif defined(ROUTINE_TPMV)
          if (parameter == 1 || parameter == 3) {
            if (x <= y) {
              avec = agm_v[((y+1)*y)/2 + x + a_offset];
              if (parameter >= 2 && y == x) {
                SetToOne(avec);
              }
            }
            else {
              SetToZero(avec);
            }
          }
          else {
            if (x >= y) {
              avec = agm_v[((2*a_ld-(y+1))*y)/2 + x + a_offset];
              if (parameter >= 2 && y == x) {
                SetToOne(avec);
              }
            }
            else {
              SetToZero(avec);
            }
          }

        // For triangular banded matrices
        #elif defined(ROUTINE_TBMV)
          if (parameter == 1 || parameter == 3) {
            if (x <= y) {
              const int m = kl - y;
              if (x >= y-kl && x <= y) { avec = agm_v[a_ld*y + m + x + a_offset]; }
              else { SetToZero(avec); }
              if (parameter >= 2 && y == x) {
                SetToOne(avec);
              }
            }
            else {
              SetToZero(avec);
            }
          }
          else {
            if (x >= y) {
              const int m = -y;
              if (x >= y && x < y+kl+1) { avec = agm_v[a_ld*y + m + x + a_offset]; }
              else { SetToZero(avec); }
              if (parameter >= 2 && y == x) {
                SetToOne(avec);
              }
            }
            else {
              SetToZero(avec);
            }
          }

        // General matrices
        #else
          avec = agm_v[a_ld * y + x + a_offset];
        #endif

        if (do_conjugate == 1) { COMPLEX_CONJUGATE(avec); }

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
      realV yval = ygm_v[idx];
      #if VEC_SIZE == 1
        AXPBY(ygm_v[idx], alpha, lm[lidX], beta, yval);
      #elif VEC_SIZE == 4
        AXPBYV(ygm_v[idx], alpha, lm[lidX], beta, yval);
      #endif
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}


__kernel void XgemvRow(const int m, const int n,
                const real_arg arg_alpha,
                const real_arg arg_beta,
                const int a_rotated,
                const __global real* restrict agm, const int a_offset, const int a_ld,
                const __global real* restrict xgm, const int x_offset, const int x_inc,
                __global real* ygm, const int y_offset, const int y_inc,
                const int do_conjugate, const int parameter,
                const int kl, const int ku){

  const real alpha = GetRealArg(arg_alpha);
  const real beta = GetRealArg(arg_beta);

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

  const int iLim = kl + ku + 1;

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
      for (i = lid; i < REAL_WPL/VEC_SIZE; i += WGSX * WGSY) {
        local_x[i] = xgm_v[(block_n * WPL / VEC_SIZE + i) * x_inc + x_offset];
      }
    // Synchronizes all threads in a workgroup
    barrier(CLK_LOCAL_MEM_FENCE);
  
    if (cur_m < m) {
      const int begin_n = block_n * WPL / VEC_SIZE;
      const int tile_loops = REAL_WPL/VEC_SIZE;
      for (cur_n = lid_x; cur_n < tile_loops; cur_n += WGSX) {
        // Reading A matrix, row is cur_m; col is (block_n + cur_n);
        int x = begin_n + cur_n;
        int y = cur_m;

        realV avec;
        SetToZero(avec);

        // Banded matrices
        #if defined(ROUTINE_GBMV)
          int i = ku + x - y;
          if(i >= 0 && i < iLim)
            avec = agm_v[a_ld * y + i + a_offset];

        // For symmetric/hermitian matrices
        #elif defined(ROUTINE_HEMV) || defined(ROUTINE_SYMV)
          if ((parameter == 0 && y <= x) || (parameter == 1 && x <= y)) {
            avec = agm_v[a_ld * y + x + a_offset];
            #if defined(ROUTINE_HEMV)
              if (x == y) { avec.y = ZERO; }
            #endif
          }
          else {
            avec = agm_v[a_ld * x + y + a_offset];
            #if defined(ROUTINE_HEMV)
              COMPLEX_CONJUGATE(avec);
            #endif
          }
        
        // For symmetric/hermitian packed matrices
        #elif defined(ROUTINE_HPMV) || defined(ROUTINE_SPMV)
          if (parameter == 1) {
            if (x <= y) {
              avec = agm_v[((y+1)*y)/2 + x + a_offset];
              #if defined(ROUTINE_HPMV)
                if (x == y) { avec.y = ZERO; }
              #endif
            }
            else {
              avec = agm_v[((x+1)*x)/2 + y + a_offset];
              #if defined(ROUTINE_HPMV)
                COMPLEX_CONJUGATE(avec);
              #endif
            }
          }
          else {
            if (x >= y) {
              avec = agm_v[((2*a_ld-(y+1))*y)/2 + x + a_offset];
              #if defined(ROUTINE_HPMV)
                if (x == y) { avec.y = ZERO; }
              #endif
            }
            else {
              avec = agm_v[((2*a_ld-(x+1))*x)/2 + y + a_offset];
              #if defined(ROUTINE_HPMV)
                COMPLEX_CONJUGATE(avec);
              #endif
            }
          }

        // For symmetric/hermitian banded matrices
        #elif defined(ROUTINE_HBMV) || defined(ROUTINE_SBMV)
          if (parameter == 1) {
            if (x <= y) {
              const int m = kl - y;
              if (x >= y-kl && x <= y) { avec = agm_v[a_ld*y + m + x + a_offset]; }
              else { SetToZero(avec); }
              #if defined(ROUTINE_HBMV)
                if (x == y) { avec.y = ZERO; }
              #endif
            }
            else {
              const int m = kl - x;
              if (y >= x-kl && y <= x) { avec = agm_v[a_ld*x + m + y + a_offset]; }
              else { SetToZero(avec); }
              #if defined(ROUTINE_HBMV)
                COMPLEX_CONJUGATE(avec);
              #endif
            }
          }
        else {
          if (x >= y) {
            const int m = -y;
            if (x >= y && x < y+kl+1) { avec = agm_v[a_ld*y + m + x + a_offset]; }
            else { SetToZero(avec); }
            #if defined(ROUTINE_HBMV)
              if (x == y) { avec.y = ZERO; }
            #endif
          }
          else {
            const int m = -x;
            if (y >= x && y < x+kl+1) { avec = agm_v[a_ld*x + m + y + a_offset]; }
            else { SetToZero(avec); }
            #if defined(ROUTINE_HBMV)
              COMPLEX_CONJUGATE(avec);
            #endif
          }
        }

        // Triangular matrices
        #elif defined(ROUTINE_TRMV)
          if (((parameter == 0 || parameter == 2) && y <= x) ||
              ((parameter == 1 || parameter == 3) && x <= y)) {
            avec = agm_v[a_ld * y + x + a_offset];
            if (parameter >= 2 && y == x) {
              SetToOne(avec);
            }
          }
              
        #elif defined(ROUTINE_TPMV)
          if (parameter == 1 || parameter == 3) {
            if (x <= y) {
              avec = agm_v[((y+1)*y)/2 + x + a_offset];
              if (parameter >= 2 && y == x) {
                SetToOne(avec);
              }
            }
            else {
              SetToZero(avec);
            }
          }
          else {
            if (x >= y) {
              avec = agm_v[((2*a_ld-(y+1))*y)/2 + x + a_offset];
              if (parameter >= 2 && y == x) {
                SetToOne(avec);
              }
            }
            else {
              SetToZero(avec);
            }
          }

        // For triangular banded matrices
        #elif defined(ROUTINE_TBMV)
          if (parameter == 1 || parameter == 3) {
            if (x <= y) {
              const int m = kl - y;
              if (x >= y-kl && x <= y) { avec = agm_v[a_ld*y + m + x + a_offset]; }
              else { SetToZero(avec); }
              if (parameter >= 2 && y == x) {
                SetToOne(avec);
              }
            }
            else {
              SetToZero(avec);
            }
          }
          else {
            if (x >= y) {
              const int m = -y;
              if (x >= y && x < y+kl+1) { avec = agm_v[a_ld*y + m + x + a_offset]; }
              else { SetToZero(avec); }
              if (parameter >= 2 && y == x) {
                SetToOne(avec);
              }
            }
            else {
              SetToZero(avec);
            }
          }          
     
        // General matrices
        #else
          avec = agm_v[a_ld * y + x + a_offset];
        #endif

        if (do_conjugate == 1) { COMPLEX_CONJUGATE(avec); }
        
        #if VEC_SIZE == 1
          MultiplyAdd(acc, avec, local_x[cur_n]);
        #elif VEC_SIZE == 4
          MultiplyAddV(acc, avec, local_x[cur_n]);
        #endif
      }

#if VEC_SIZE == 4
      // deal with remain.
      if (block_n == num_blocks - 1) {
        cur_n = begin_n * VEC_SIZE + REAL_WPL / VEC_SIZE * VEC_SIZE + lid_x;
        for (; cur_n < n; cur_n += WGSX) {
          MultiplyAdd(acc_remain, agm[cur_m * a_ld + (cur_n) + a_offset], xgm[cur_n]);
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
  for (int s = WGSX / 2; s > 0; s = s >> 1) {
    if (lid_x < s) {
      Add(lm[WGSX * lid_y + lid_x], lm[WGSX * lid_y + lid_x], lm[WGSX * lid_y + lid_x + s]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  // ygm is not colaleced access.
  if (cur_m < m) {
    if (lid_x == 0) {
      int idx = (cur_m) * y_inc + y_offset;
      real yval = ygm[idx];
      AXPBY(ygm[idx], alpha, lm[WGSX * lid_y], beta, yval);
    }
  }
}

// =================================================================================================

#undef WGSMAX
#undef WPL
#undef VEC_SIZE

// Remove this line to enable syntax highlighting
)"