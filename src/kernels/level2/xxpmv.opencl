R"(
#define X_WGS_P 64
#define Y_WGS_P 4
#define SHIFT_P 32
#define QUARTER_WGSX_P 16
#define HALF_WGSX_P 32

__kernel void XspmvL(const int n, const __global real* restrict agm,
                     const int a_offset, const int a_ld,
                     const __global real* restrict xgm, const int x_offset,
                     const int x_inc, __global real* restrict dgm,
                     const int parameter) {


  // 64x4 thread block
  const int wgs_x = get_local_size(0);
  const int wgs_y = get_local_size(1);

  const int lid_x = get_local_id(0);
  const int lid_y = get_local_id(1);
  const int lid = lid_x + lid_y * X_WGS_P;

  const int group_id = get_group_id(0);
  const int group_num = get_num_groups(0);
  const int group_ind = group_id * X_WGS_P;
  const int ind = group_ind + lid_x;

  // 32x8 thread block
  const int lid_x2 = lid % HALF_WGSX_P;  // 32
  const int lid_y2 = lid / HALF_WGSX_P;  // 8

  __private real total;
  SetToZero(total);

  #if defined(ROUTINE_SPMV)
  __local real sA[QUARTER_WGSX_P][X_WGS_P*5]; //float: 4K; half: 2k; complex: 8K;
  #elif defined(ROUTINE_HPMV)
  __local real sA[QUARTER_WGSX_P][X_WGS_P*3]; //float: 4K; half: 2k; complex: 8K;
  #else
  __local real sA[QUARTER_WGSX_P][X_WGS_P];
  #endif

  #define Asp16(i_, j_) (sA[(i_)][(j_)])
  #define Asp32(i_, j_) (sA[0][(i_) + SHIFT_P * (j_)])

  __local real sx_blk[X_WGS_P];
  __local real sx_jj[X_WGS_P];

  __private real rA[4];
  __private real psums_t[4];

  // Partial is the number of valid rows
  int partial = (group_id == group_num - 1 ? (n % X_WGS_P) : 0);
  //---------------- Load xgm: ------------------------------------------//
  {
    xgm += ind * x_inc + x_offset;
    if (lid_y == 0) {
      if (partial == 0 || lid_x < partial) {
        sx_blk[lid_x] = xgm[0];
      } else {
        SetToZero(sx_blk[lid_x]);
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  __private real psum;
  //---------------- Load A diag: -------------------------------------//
  {
    agm += a_offset + group_ind + lid_x2;
    // Load 32x32 diag block into sA
    // 32x8 thread load 32*32(row-major; lower) float;
    if (partial) {
      #pragma unroll
      for (int j = 0; j < HALF_WGSX_P; j += 8) {
        if (lid_y2 + j < partial && lid_y2 + j >= lid_x2) {
          Asp32(lid_x2, lid_y2 + j) =
              agm[(group_ind + lid_y2 + j) * (group_ind + lid_y2 + j + 1) / 2];
        } else {
          SetToZero(Asp32(lid_x2, lid_y2 + j));
        }
      }
    } else {
      #pragma unroll
      for (int j = 0; j < HALF_WGSX_P; j += 8) {
        if (lid_y2 + j >= lid_x2) {
          Asp32(lid_x2, lid_y2 + j) =
              agm[(group_ind + lid_y2 + j) * (group_ind + lid_y2 + j + 1) / 2];
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // Copying lower to upper triangle;
    #pragma unroll
    for (int j = lid_y2 * 4; j < lid_y2 * 4 + 4; j += 1) {
      #if defined(ROUTINE_HPMV)
      if (j == lid_x2) {
        Asp32(j, lid_x2).y = ZERO;
      }
      #endif
      if (j > lid_x2) {
        Asp32(j, lid_x2) = Asp32(lid_x2, j);
        #if defined(ROUTINE_HPMV)
        if (parameter == 1) {
          COMPLEX_CONJUGATE(Asp32(lid_x2, j));
        } else {
          COMPLEX_CONJUGATE(Asp32(j, lid_x2));
        }
        #endif
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // Calc diag 32x32;
    SetToZero(psum);
    #pragma unroll
    for (int j = 0; j < 4; j += 1) {
      MultiplyAdd(psum, Asp32(lid_x2, lid_y2 * 4 + j), sx_blk[lid_y2 * 4 + j]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // Store partial row sums
    Asp32(lid_y2, lid_x2) = psum;
    barrier(CLK_LOCAL_MEM_FENCE);
    // Sum up partial row sums
    if (lid_y2 == 0) {
      Add(total, Asp32(0, lid_x2), Asp32(1, lid_x2));
      Add(total, total, Asp32(2, lid_x2));
      Add(total, total, Asp32(3, lid_x2));
      Add(total, total, Asp32(4, lid_x2));
      Add(total, total, Asp32(5, lid_x2));
      Add(total, total, Asp32(6, lid_x2));
      Add(total, total, Asp32(7, lid_x2));
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  //---------------- Load A diag2: ------------------------------------//
  {
    agm += HALF_WGSX_P;
    if (partial) {
    #pragma unroll
      for (int j = 0; j < HALF_WGSX_P; j += 8) {
        if (lid_y2 + j + HALF_WGSX_P < partial && lid_y2 + j >= lid_x2) {
          Asp32(lid_x2, lid_y2 + j) =
              agm[(group_ind + lid_y2 + j + HALF_WGSX_P) *
                  (group_ind + lid_y2 + j + HALF_WGSX_P + 1) / 2];
        } else {
          SetToZero(Asp32(lid_x2, lid_y2 + j));
        }
      }
    } else {
      #pragma unroll
      for (int j = 0; j < HALF_WGSX_P; j += 8) {
        if (lid_y2 + j >= lid_x2) {
          Asp32(lid_x2, lid_y2 + j) =
              agm[(group_ind + lid_y2 + j + HALF_WGSX_P) *
                  (group_ind + lid_y2 + j + HALF_WGSX_P + 1) / 2];
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // Symmetrize 32x32 diag block
    #pragma unroll
    for (int j = lid_y2 * 4; j < lid_y2 * 4 + 4; j += 1) {
      #if defined(ROUTINE_HPMV)
      if (j == lid_x2) {
        Asp32(j, lid_x2).y = ZERO;
      }
      #endif
      if (j > lid_x2) {
        Asp32(j, lid_x2) = Asp32(lid_x2, j);
        #if defined(ROUTINE_HPMV)
        if (parameter == 1) {
          COMPLEX_CONJUGATE(Asp32(lid_x2, j));
        } else {
          COMPLEX_CONJUGATE(Asp32(j, lid_x2));
        }
        #endif
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    SetToZero(psum);
    #pragma unroll
    for (int j = 0; j < 4; j += 1) {
      MultiplyAdd(psum, Asp32(lid_x2, lid_y2 * 4 + j),
                  sx_blk[HALF_WGSX_P + lid_y2 * 4 + j]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // Store partial row sums
    Asp32(lid_y2, lid_x2) = psum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid_y2 == 1) {
      Add(total, Asp32(0, lid_x2), Asp32(1, lid_x2));
      Add(total, total, Asp32(2, lid_x2));
      Add(total, total, Asp32(3, lid_x2));
      Add(total, total, Asp32(4, lid_x2));
      Add(total, total, Asp32(5, lid_x2));
      Add(total, total, Asp32(6, lid_x2));
      Add(total, total, Asp32(7, lid_x2));
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  __private real psum_t;
  //---------------- Load A off-diag: ---------------------------------//
  {
    // Move to off-diag 32x32 block
    agm -= HALF_WGSX_P;
    // Load 32x32 block of A into sA
    if (partial) {
      #pragma unroll
      for (int j = 0; j < HALF_WGSX_P; j += 8) {
        if (lid_y2 + j + HALF_WGSX_P < partial) {
          Asp32(lid_x2, lid_y2 + j) =
              agm[(group_ind + lid_y2 + j + HALF_WGSX_P) *
                  (group_ind + lid_y2 + j + HALF_WGSX_P + 1) / 2];
        } else {
          SetToZero(Asp32(lid_x2, lid_y2 + j));
        }
      }
    } else {
      #pragma unroll
      for (int j = 0; j < HALF_WGSX_P; j += 8) {
        Asp32(lid_x2, lid_y2 + j) =
            agm[(group_ind + lid_y2 + j + HALF_WGSX_P) *
                (group_ind + lid_y2 + j + HALF_WGSX_P + 1) / 2];
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Multiply 32x32 block
    __private real conj_as;  // SetToZero(conj_as);
    SetToZero(psum);
    #pragma unroll
    for (int j = 0; j < 4; j += 1) {
      conj_as = Asp32(lid_y2 + j * 8, lid_x2);
      #if defined(ROUTINE_HPMV)
      if (parameter == 0) {
        COMPLEX_CONJUGATE(conj_as);
      }
      #endif
      MultiplyAdd(psum, conj_as, sx_blk[j * 8 + lid_y2]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // Multiply transposed 32x32 block
    SetToZero(psum_t);
    #pragma unroll
    for (int j = 0; j < 4; j += 1) {
      conj_as = Asp32(lid_x2, lid_y2 * 4 + j);
      #if defined(ROUTINE_HPMV)
      if (parameter == 1) {
        COMPLEX_CONJUGATE(conj_as);
      }
      #endif
      MultiplyAdd(psum_t, conj_as, sx_blk[HALF_WGSX_P + lid_y2 * 4 + j]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // Store partial row sums
    Asp32(lid_y2, lid_x2) = psum;
    barrier(CLK_LOCAL_MEM_FENCE);
    // Sum up partial row sums
    if (lid_y2 == 1) {
      Add(total, total, Asp32(0, lid_x2));
      Add(total, total, Asp32(1, lid_x2));
      Add(total, total, Asp32(2, lid_x2));
      Add(total, total, Asp32(3, lid_x2));
      Add(total, total, Asp32(4, lid_x2));
      Add(total, total, Asp32(5, lid_x2));
      Add(total, total, Asp32(6, lid_x2));
      Add(total, total, Asp32(7, lid_x2));
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // Store partial row sums for transposed 32x32 block
    Asp32(lid_y2, lid_x2) = psum_t;
    barrier(CLK_LOCAL_MEM_FENCE);
    // Sum up partial row sums
    if (lid_y2 == 0) {
      Add(total, total, Asp32(0, lid_x2));
      Add(total, total, Asp32(1, lid_x2));
      Add(total, total, Asp32(2, lid_x2));
      Add(total, total, Asp32(3, lid_x2));
      Add(total, total, Asp32(4, lid_x2));
      Add(total, total, Asp32(5, lid_x2));
      Add(total, total, Asp32(6, lid_x2));
      Add(total, total, Asp32(7, lid_x2));
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  //---------------- Cycle over blocks: ---------------------------------//
  {
    agm -= lid_x2;
    agm += lid_x;

    // 16x16 thread block
    const int lid_x4 = lid % QUARTER_WGSX_P;
    const int lid_y4 = lid / QUARTER_WGSX_P;

    // Cycle over blocks jj left of diagonal: 64 x 4 thread;
    xgm -= group_ind * x_inc;
    for (int jj = group_id + 1; jj < group_num; jj += 1) {
      // block jj: load xgm;
      partial = (jj == group_num - 1 ? (n % X_WGS_P) : 0);
      if (lid_y == 0) {
        if (partial == 0 || lid_x < partial) {
          sx_jj[lid_x] = xgm[jj * X_WGS_P * x_inc];
        } else {
          SetToZero(sx_jj[lid_x]);
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      // block jj: load agm 64*64;
      for (int k = 0; k < 4; k += 1) {
        int yline_base = k * QUARTER_WGSX_P + 4 * lid_y;
        if (partial) {
          #pragma unroll
          for (int j = 0; j < 4; j += 1) {
            if (yline_base + j < partial) {
              rA[j] = agm[(jj * X_WGS_P + yline_base + j + 1) *
                          (jj * X_WGS_P + yline_base + j) / 2];
            } else {
              SetToZero(rA[j]);
            }
          }
        } else {
          #pragma unroll
          for (int j = 0; j < 4; j += 1) {
            rA[j] = agm[(jj * X_WGS_P + yline_base + j + 1) *
                        (jj * X_WGS_P + yline_base + j) / 2];
          }
        }
        // Multiply 64x16 block and multiply transposed 16x64 block
        #pragma unroll
        for (int j = 0; j < 4; j += 1) {
          #if defined(ROUTINE_HPMV)
          if (parameter == 1) {
            Multiply(Asp16(lid_y * 4 + j, lid_x), rA[j], sx_blk[lid_x]);
            COMPLEX_CONJUGATE(rA[j]);
            MultiplyAdd(total, rA[j], sx_jj[QUARTER_WGSX * k + lid_y * 4 + j]);
          } else {
            MultiplyAdd(total, rA[j], sx_jj[QUARTER_WGSX * k + lid_y * 4 + j]);
            COMPLEX_CONJUGATE(rA[j]);
            Multiply(Asp16(lid_y * 4 + j, lid_x), rA[j], sx_blk[lid_x]);
          }
          #else
          MultiplyAdd(total, rA[j], sx_jj[QUARTER_WGSX_P * k + lid_y * 4 + j]);
          Multiply(Asp16(lid_y * 4 + j, lid_x), rA[j], sx_blk[lid_x]);
          #endif
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        SetToZero(psum_t);
        #pragma unroll
        for (int j = 0; j < 4; j += 1) {
          Add(psum_t, psum_t, Asp16(lid_x4, lid_y4 * 4 + j));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        psums_t[k] = psum_t;
      }
      #pragma unroll
      for (int k = 0; k < 4; k += 1) {
        Asp16(lid_x4, lid_y4 + QUARTER_WGSX_P * k) = psums_t[k];
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      if (lid_y4 < 4 &&
          (partial == 0 || lid_x4 + lid_y4 * QUARTER_WGSX_P < partial)) {
        int y4_nb4 = lid_y4 * QUARTER_WGSX_P;
        Add(psum_t, Asp16(lid_x4, 0 + y4_nb4), Asp16(lid_x4, 1 + y4_nb4));
        Add(psum_t, psum_t, Asp16(lid_x4, 2 + y4_nb4));
        Add(psum_t, psum_t, Asp16(lid_x4, 3 + y4_nb4));
        Add(psum_t, psum_t, Asp16(lid_x4, 4 + y4_nb4));
        Add(psum_t, psum_t, Asp16(lid_x4, 5 + y4_nb4));
        Add(psum_t, psum_t, Asp16(lid_x4, 6 + y4_nb4));
        Add(psum_t, psum_t, Asp16(lid_x4, 7 + y4_nb4));
        Add(psum_t, psum_t, Asp16(lid_x4, 8 + y4_nb4));
        Add(psum_t, psum_t, Asp16(lid_x4, 9 + y4_nb4));
        Add(psum_t, psum_t, Asp16(lid_x4, 10 + y4_nb4));
        Add(psum_t, psum_t, Asp16(lid_x4, 11 + y4_nb4));
        Add(psum_t, psum_t, Asp16(lid_x4, 12 + y4_nb4));
        Add(psum_t, psum_t, Asp16(lid_x4, 13 + y4_nb4));
        Add(psum_t, psum_t, Asp16(lid_x4, 14 + y4_nb4));
        Add(psum_t, psum_t, Asp16(lid_x4, 15 + y4_nb4));
        dgm[group_id * a_ld + jj * X_WGS_P + y4_nb4 + lid_x4] = psum_t;

      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }
  // Store row sums
  Asp16(lid_y, lid_x) = total;
  barrier(CLK_LOCAL_MEM_FENCE);
  partial = (group_id == group_num - 1 ? (n % X_WGS_P) : 0);
  dgm += group_id * a_ld;
  if (lid_y == 0 && (partial == 0 || lid_x < partial)) {
    Add(total, Asp16(0, lid_x), Asp16(1, lid_x));
    Add(total, total, Asp16(2, lid_x));
    Add(total, total, Asp16(3, lid_x));
    dgm[group_id * X_WGS_P + lid_x] = total;
  }

}

__kernel void XspmvSumL(const int n, const real_arg arg_alpha, const int a_ld,
                        const real_arg arg_beta, __global real* ygm,
                        const int y_offset, const int y_inc,
                        __global real* dgm) {
  const real alpha = GetRealArg(arg_alpha);
  const real beta = GetRealArg(arg_beta);

  int lid_x = get_local_id(0);
  int group_id = get_group_id(0);
  int group_ind = group_id * X_WGS_P;
  int ind = group_ind + lid_x;
  int group_num = get_num_groups(0);

  if (ind < n) {
    dgm += ind;
    real Ax;
    SetToZero(Ax);
    for (int j = 0; j <= group_id; j += 1) {
      Add(Ax, Ax, dgm[0]);
      dgm += a_ld;
    }
    real yval = ygm[ind * y_inc + y_offset];
    AXPBY(ygm[ind * y_inc + y_offset], alpha, Ax, beta, yval);
  }
}


__kernel void XspmvU(const int n, const __global real* restrict agm,
                     const int a_offset, const int a_ld,
                     const __global real* restrict xgm, const int x_offset,
                     const int x_inc, __global real* restrict dgm,
                     const int parameter) {


  // 64x4 thread block
  const int wgs_x = get_local_size(0);
  const int wgs_y = get_local_size(1);

  const int lid_x = get_local_id(0);
  const int lid_y = get_local_id(1);
  const int lid = lid_x + lid_y * X_WGS_P;

  const int group_id = get_group_id(0);
  const int group_num = get_num_groups(0);
  const int group_ind = group_id * X_WGS_P;
  const int ind = lid;

  // 32x8 thread block
  const int lid_x2 = lid % HALF_WGSX_P;  // 32
  const int lid_y2 = lid / HALF_WGSX_P;  // 8

  __private real total;
  SetToZero(total);

  #if defined(ROUTINE_SPMV)
  __local real sA[QUARTER_WGSX_P][X_WGS_P*5]; //float: 4K; half: 2k; complex: 8K;
  #elif defined(ROUTINE_HPMV)
  __local real sA[QUARTER_WGSX_P][X_WGS_P*3]; //float: 4K; half: 2k; complex: 8K;
  #else
  __local real sA[QUARTER_WGSX_P][X_WGS_P];
  #endif

  #define Asp16(i_, j_) (sA[(i_)][(j_)])
  #define Asp32(i_, j_) (sA[0][(i_) + SHIFT_P * (j_)])

  __local real sx_blk[X_WGS_P];
  __local real sx_jj [X_WGS_P];

  __private real rA[4];
  __private real psums_t[4];

  // Partial is the number of valid rows
  int partial = (group_id == group_num - 1 ? (n % X_WGS_P) : 0);
  //---------------- Load xgm: ------------------------------------------//
  {
    xgm += (group_ind + lid_x) * x_inc + x_offset;
    if (lid_y == 0) {
      if (partial == 0 || lid_x < partial) {
        sx_blk[lid_x] = xgm[0];
      } else {
        SetToZero(sx_blk[lid_x]);
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  __private real psum;
  //---------------- Load A diag: -------------------------------------//
  {
    agm += a_offset;
    if (partial) {
      #pragma unroll
      for (int j = 0; j < HALF_WGSX_P; j += 8) {
        if (lid_y2 + j < partial && lid_x2 >= lid_y2 + j && lid_x2 < a_ld) {
          Asp32(lid_x2, lid_y2 + j) = agm[
            (group_ind + lid_y2 + j) * a_ld 
            - (group_ind + lid_y2 + j) * (group_ind + lid_y2 + j - 1) / 2
            + lid_x2 - lid_y2 - j
          ];
        } else {
          SetToZero(Asp32(lid_x2, lid_y2 + j));
        }
      }
    } else {
      #pragma unroll
      for (int j = 0; j < HALF_WGSX_P; j += 8) {
        if (lid_x2 >= lid_y2 + j && lid_x2 < a_ld) {
          Asp32(lid_x2, lid_y2 + j) = agm[
            (group_ind + lid_y2 + j) * a_ld 
            - (group_ind + lid_y2 + j) * (group_ind + lid_y2 + j - 1) / 2
            + lid_x2 - lid_y2 - j];
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // copying lower to upper triangle
    #pragma unroll
    for (int j = lid_y2 * 4; j < lid_y2 * 4 + 4; j += 1) {
      #if defined(ROUTINE_HPMV)
      if (j == lid_x2) {
        Asp32(j, lid_x2).y = ZERO;
      }
      #endif
      if (j < lid_x2) {
        Asp32(j, lid_x2) = Asp32(lid_x2, j);
        #if defined(ROUTINE_HPMV)
        if (parameter == 1) {
          COMPLEX_CONJUGATE(Asp32(lid_x2, j));
        } else {
          COMPLEX_CONJUGATE(Asp32(j, lid_x2));
        }
        #endif
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    SetToZero(psum);
    #pragma unroll
    for (int j = 0; j < 4; j += 1) {
      MultiplyAdd(psum, Asp32(lid_x2, lid_y2 * 4 + j), sx_blk[lid_y2 * 4 + j]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // Store partial row sums
    Asp32(lid_y2, lid_x2) = psum;
    barrier(CLK_LOCAL_MEM_FENCE);
    // Sum up partial row sums
    if (lid_y2 == 0) {
      Add(total, Asp32(0, lid_x2), Asp32(1, lid_x2));
      Add(total, total, Asp32(2, lid_x2));
      Add(total, total, Asp32(3, lid_x2));
      Add(total, total, Asp32(4, lid_x2));
      Add(total, total, Asp32(5, lid_x2));
      Add(total, total, Asp32(6, lid_x2));
      Add(total, total, Asp32(7, lid_x2));
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  //---------------- Load A diag2: ------------------------------------//
  {
    // Load 32x32 diag block
    if (partial) {
      #pragma unroll
      for (int j = 0; j < HALF_WGSX_P; j += 8) {
        if (lid_y2 + j + HALF_WGSX_P < partial && lid_x2 >= lid_y2 + j && lid_x2 < a_ld) {
          Asp32(lid_x2, lid_y2 + j) = agm[
            (group_ind + lid_y2 + j + HALF_WGSX_P) * a_ld - 
            (group_ind + lid_y2 + j + HALF_WGSX_P) * (
              group_ind + lid_y2 + j + HALF_WGSX_P - 1) / 2
            + lid_x2 - lid_y2 - j];
        } else {
          SetToZero(Asp32(lid_x2, lid_y2 + j));
        }
      }
    } else {
      #pragma unroll
      for (int j = 0; j < HALF_WGSX_P; j += 8) {
        if (lid_x2 >= lid_y2 + j && lid_x2 < a_ld) {
          Asp32(lid_x2, lid_y2 + j) = agm[
            (group_ind + lid_y2 + j + HALF_WGSX_P) * a_ld - 
            (group_ind + lid_y2 + j + HALF_WGSX_P) * (
              group_ind + lid_y2 + j + HALF_WGSX_P - 1) / 2
            + lid_x2 - lid_y2 - j];
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Symmetrize 32x32 diag block
    #pragma unroll
    for (int j = lid_y2 * 4; j < lid_y2 * 4 + 4; j += 1) {
      #if defined(ROUTINE_HPMV)
      if (j == lid_x2) {
        Asp32(j, lid_x2).y = ZERO;
      }
      #endif
      if (j < lid_x2) {
        Asp32(j, lid_x2) = Asp32(lid_x2, j);
        #if defined(ROUTINE_HPMV)
        if (parameter == 1) {
          COMPLEX_CONJUGATE(Asp32(lid_x2, j));
        } else {
          COMPLEX_CONJUGATE(Asp32(j, lid_x2));
        }
        #endif
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    SetToZero(psum);
    #pragma unroll
    for (int j = 0; j < 4; j += 1) {
      MultiplyAdd(psum, Asp32(lid_x2, lid_y2 * 4 + j),
                  sx_blk[HALF_WGSX_P + lid_y2 * 4 + j]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // Store partial row sums
    Asp32(lid_y2, lid_x2) = psum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid_y2 == 1) {
      Add(total, Asp32(0, lid_x2), Asp32(1, lid_x2));
      Add(total, total, Asp32(2, lid_x2));
      Add(total, total, Asp32(3, lid_x2));
      Add(total, total, Asp32(4, lid_x2));
      Add(total, total, Asp32(5, lid_x2));
      Add(total, total, Asp32(6, lid_x2));
      Add(total, total, Asp32(7, lid_x2));
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  __private real psum_t;
  //---------------- Load A off-diag: ---------------------------------//
  {
    // Load 32x32 block of A into sA
    if (partial) {
      #pragma unroll
      for (int j = 0; j < HALF_WGSX_P; j += 8) {
        if (lid_y2 + j < partial && lid_x2 < a_ld) {
          Asp32(lid_x2, lid_y2 + j) = agm[
             (group_ind + lid_y2 + j) * a_ld 
             - (group_ind + lid_y2 + j) * (group_ind + lid_y2 + j - 1) / 2
             + lid_x2 - lid_y2 - j + HALF_WGSX_P];
        } else {
          SetToZero(Asp32(lid_x2, lid_y2 + j));
        }
      }
    } else {
      #pragma unroll
      for (int j = 0; j < HALF_WGSX_P; j += 8) {
        if (lid_x2 < a_ld) {
          Asp32(lid_x2, lid_y2 + j) = agm[
            (group_ind + lid_y2 + j) * a_ld 
            - (group_ind + lid_y2 + j) * (group_ind + lid_y2 + j - 1) / 2
            + lid_x2 - lid_y2 - j + HALF_WGSX_P];
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Multiply 32x32 block
    __private real conj_as;
    SetToZero(conj_as);
    SetToZero(psum);
    #pragma unroll
    for (int j = 0; j < 4; j += 1) {
      conj_as = Asp32(lid_x2, lid_y2 + j * 8);
      #if defined(ROUTINE_HPMV)
      if (parameter == 1) {
        COMPLEX_CONJUGATE(conj_as);
      }
      #endif
      MultiplyAdd(psum, conj_as, sx_blk[j * 8 + lid_y2]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Multiply transposed 32x32 block
    SetToZero(psum_t);
    #pragma unroll
    for (int j = 0; j < 4; j += 1) {
      conj_as = Asp32(lid_y2 * 4 + j, lid_x2);
      #if defined(ROUTINE_HPMV)
      if (parameter == 0) {
        COMPLEX_CONJUGATE(conj_as);
      }
      #endif
      MultiplyAdd(psum_t, conj_as, sx_blk[HALF_WGSX_P + lid_y2 * 4 + j]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // Store partial row sums
    Asp32(lid_y2, lid_x2) = psum;
    barrier(CLK_LOCAL_MEM_FENCE);
    // Sum up partial row sums
    if (lid_y2 == 1) {
      Add(total, total, Asp32(0, lid_x2));
      Add(total, total, Asp32(1, lid_x2));
      Add(total, total, Asp32(2, lid_x2));
      Add(total, total, Asp32(3, lid_x2));
      Add(total, total, Asp32(4, lid_x2));
      Add(total, total, Asp32(5, lid_x2));
      Add(total, total, Asp32(6, lid_x2));
      Add(total, total, Asp32(7, lid_x2));
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // Store partial row sums for transposed 32x32 block
    Asp32(lid_y2, lid_x2) = psum_t;
    barrier(CLK_LOCAL_MEM_FENCE);
    // Sum up partial row sums
    if (lid_y2 == 0) {
      Add(total, total, Asp32(0, lid_x2));
      Add(total, total, Asp32(1, lid_x2));
      Add(total, total, Asp32(2, lid_x2));
      Add(total, total, Asp32(3, lid_x2));
      Add(total, total, Asp32(4, lid_x2));
      Add(total, total, Asp32(5, lid_x2));
      Add(total, total, Asp32(6, lid_x2));
      Add(total, total, Asp32(7, lid_x2));
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  //---------------- Cycle over blocks: ---------------------------------//
  {
    // 16x16 thread block
    const int lid_x4 = lid % QUARTER_WGSX_P;
    const int lid_y4 = lid / QUARTER_WGSX_P;

    xgm -= group_ind * x_inc;
    // Cycle over blocks jj left of diagonal
    for (int jj = 0; jj < group_id; jj += 1) {
      // block jj: load xgm;
      if (lid_y == 0) {
        sx_jj[lid_x] = xgm[jj * X_WGS_P * x_inc];
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      // block jj: load agm 64*64; 
      for (int k = 0; k < 4; k += 1) { //load 16*64;
        int yline = jj * X_WGS_P + k * QUARTER_WGSX_P + 4 * lid_y;
        #pragma unroll
        for (int j = 0; j < 4; j += 1) {
          rA[j] = agm[(yline+j) * a_ld 
            - (yline+j) * (yline+j - 1) / 2 
            + lid_x - (k * QUARTER_WGSX_P + 4 * lid_y + j) 
            + X_WGS_P * (group_id - jj)];
        }

        // Multiply 64x16 block and multiply transposed 16x64 block
        #pragma unroll
        for (int j = 0; j < 4; j += 1) {
          #if defined(ROUTINE_HPMV)
          if (parameter == 1) {
            Multiply(Asp16(lid_y * 4 + j, lid_x), rA[j], sx_blk[lid_x]);
            COMPLEX_CONJUGATE(rA[j]);
            MultiplyAdd(total, rA[j], sx_jj[QUARTER_WGSX_P * k + lid_y * 4 + j]);
          } else {
            MultiplyAdd(total, rA[j], sx_jj[QUARTER_WGSX_P * k + lid_y * 4 + j]);
            COMPLEX_CONJUGATE(rA[j]);
            Multiply(Asp16(lid_y * 4 + j, lid_x), rA[j], sx_blk[lid_x]);
          }
          #else
          MultiplyAdd(total, rA[j], sx_jj[QUARTER_WGSX_P * k + lid_y * 4 + j]);
          Multiply(Asp16(lid_y * 4 + j, lid_x), rA[j], sx_blk[lid_x]);
          #endif
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        // Do partial row sums for transposed 16x64 result
        SetToZero(psum_t);
        #pragma unroll
        for (int j = 0; j < 4; j += 1) {
          Add(psum_t, psum_t, Asp16(lid_x4, lid_y4 * 4 + j));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        // Store partial row sums of transposed result
        psums_t[k] = psum_t;
      }
      // Store partial row sums of transposed result
      #pragma unroll
      for (int k = 0; k < 4; k += 1) {
        Asp16(lid_x4, lid_y4 + QUARTER_WGSX_P * k) = psums_t[k];
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      // Sum up partial row sums of transposed result
      if (lid_y4 < 4) {
        int y4_nb4 = lid_y4 * QUARTER_WGSX_P;
        Add(psum_t, Asp16(lid_x4, 0 + y4_nb4), Asp16(lid_x4, 1 + y4_nb4));
        Add(psum_t, psum_t, Asp16(lid_x4, 2 + y4_nb4));
        Add(psum_t, psum_t, Asp16(lid_x4, 3 + y4_nb4));
        Add(psum_t, psum_t, Asp16(lid_x4, 4 + y4_nb4));
        Add(psum_t, psum_t, Asp16(lid_x4, 5 + y4_nb4));
        Add(psum_t, psum_t, Asp16(lid_x4, 6 + y4_nb4));
        Add(psum_t, psum_t, Asp16(lid_x4, 7 + y4_nb4));
        Add(psum_t, psum_t, Asp16(lid_x4, 8 + y4_nb4));
        Add(psum_t, psum_t, Asp16(lid_x4, 9 + y4_nb4));
        Add(psum_t, psum_t, Asp16(lid_x4, 10 + y4_nb4));
        Add(psum_t, psum_t, Asp16(lid_x4, 11 + y4_nb4));
        Add(psum_t, psum_t, Asp16(lid_x4, 12 + y4_nb4));
        Add(psum_t, psum_t, Asp16(lid_x4, 13 + y4_nb4));
        Add(psum_t, psum_t, Asp16(lid_x4, 14 + y4_nb4));
        Add(psum_t, psum_t, Asp16(lid_x4, 15 + y4_nb4));
        dgm[group_id * a_ld + jj * X_WGS_P + y4_nb4 + lid_x4] = psum_t;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }
  // Store row sums
  Asp16(lid_y, lid_x) = total;
  barrier(CLK_LOCAL_MEM_FENCE);

  if (lid_y == 0 && (partial == 0 || lid_x < partial)) {
    Add(total, Asp16(0, lid_x), Asp16(1, lid_x));
    Add(total, total, Asp16(2, lid_x));
    Add(total, total, Asp16(3, lid_x));
    dgm[group_id * a_ld + group_id * X_WGS_P + lid_x] = total;
  }
}

__kernel void XspmvSumU(const int n, const real_arg arg_alpha, const int a_ld,
                        const real_arg arg_beta, __global real* ygm,
                        const int y_offset, const int y_inc,
                        __global real* dgm) {
  const real alpha = GetRealArg(arg_alpha);
  const real beta = GetRealArg(arg_beta);

  int lid_x = get_local_id(0);
  int group_id = get_group_id(0);
  int group_ind = group_id * X_WGS_P;
  int ind = group_ind + lid_x;
  int group_num = get_num_groups(0);

  if (ind < n) {
    dgm += ind + group_id * a_ld;
    real Ax;
    SetToZero(Ax);
    for (int j = group_id; j < group_num; j += 1) {
      Add(Ax, Ax, dgm[0]);
      dgm += a_ld;
    }
    real yval = ygm[ind * y_inc + y_offset];
    AXPBY(ygm[ind * y_inc + y_offset], alpha, Ax, beta, yval);
  }                        
}
)" 