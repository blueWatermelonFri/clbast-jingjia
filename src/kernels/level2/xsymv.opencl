R"(

#define NB_X 64
#define NB_Y  4
#define bank_shift 32
#define quarter_NB_X 16
#define half_NB_X 32

// Lower case, compute block multiply, dgm = A*x, for size n;
// Use 64x4 thread block, for diagonal tiles, cover a 64x64 tile using three 32x32 tiles
__kernel
void XsymvL(const int n,
            const __global float* restrict agm, const int a_offset, const int a_ld,
            const __global float* restrict xgm, const int x_offset, const int x_inc,
            __global float* restrict dgm) {
    // treats sA as 16x64 block
    #define sA16(i_, j_) (sA[(i_)][(j_)])

    // treats sA as 32x32 block
    #define sA32(i_, j_) (sA[0][(i_) + bank_shift*(j_)])

    // 64x4 thread block
    const int wgs_x = get_local_size(0);
    const int wgs_y = get_local_size(1);

    const int lid_x = get_local_id(0);
    const int lid_y = get_local_id(1);
    const int lid   = lid_x + lid_y * wgs_x;

    const int group_id   = get_group_id(0);
    const int group_num  = get_num_groups(0);
    const int group_ind  = group_id * wgs_x;
    const int ind        = group_ind + lid_x;

    // 32x8 thread block
    const int lid_x2 = lid_x % half_NB_X; // 32
    const int lid_y2 = lid_x / half_NB_X; // 256 / 32 = 8

    // If this group has fewer than NB_X rows, partial is the number of valid rows,
    // so 0, 1, ... , partial - 1 are valid rows
    const int partial = (group_id == group_num - 1 ? (n % NB_X) : 0);

    __private real psum, psum_t;
    __private real total;
    SetToZero(total);

    __local real sA[quarter_NB_X][NB_X];
    __local real sx_blk[NB_X];
    __local real sx_jj [NB_X];

    //__private real rA[4];
    __private float4 rA;
    __private real psums_t[4];

    // Load 64x1 block
    xgm += ind  * x_inc + x_offset;
    if (lid_y == 0) {
        if (partial == 0 || lid_x < partial) {
            sx_blk[lid_x] = xgm[0];
        }
        else {
            SetToZero(sx_blk[lid_x]);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Move to block row
    dgm += group_id * a_ld;

    agm += group_ind;
    agm += group_ind * a_ld;
    agm += lid_x2 * a_ld + lid_y2 * 4;

    // Load 32x32 diag block into sA
    if (partial) {
        if (lid_x2 >= partial) {
            agm = agm - lid_x2 * a_ld + (partial - 1) * a_ld;
        }
        #pragma unroll
        for (int j = 0; j < 4; j += 1) {
            if (lid_y2 * 4 + j < partial){
                sA32(lid_y2 * 4 + j, lid_x2) = agm[j];
            }
            else {
                SetToZero(sA32(lid_y2 * 4 + j, lid_x2));
            }
        }
        if (lid_x2 >= partial) {
            agm = agm + lid_x2 * a_ld - (partial - 1) * a_ld;
        }
    }
    else {
        #pragma unroll
        for (int j = 0; j < 4; j += 1) {
            sA32(lid_y2 * 4 + j, lid_x2) = agm[j];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Symmetrize 32x32 diag block, copying lower to upper triangle
    #pragma unroll
    for (int j = lid_y2 * 4; j < lid_y2 * 4 + 4; j += 1) {
        if (j > lid_x2) {
            sA32(j, lid_x2) = sA32(lid_x2, j);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    SetToZero(psum);
    #pragma unroll
    for (int j = 0; j < 4; j += 1) {
        psum += sA32(lid_y2 * 4 + j, lid_x2) * sx_blk[lid_y2 * 4 + j];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Store partial row sums
    sA32(lid_y2, lid_x2) = psum;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Sum up partial row sums
    if (lid_y2 == 0) {
        total = sA32(0, lid_x2) + sA32(1, lid_x2)
              + sA32(2, lid_x2) + sA32(3, lid_x2)
              + sA32(4, lid_x2) + sA32(5, lid_x2)
              + sA32(6, lid_x2) + sA32(7, lid_x2);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Move to next 32x32 diag block
    agm += half_NB_X + half_NB_X * a_ld;

    // Load 32x32 diag block
    if (partial) {
        if (lid_x2 + half_NB_X >= partial) {
            agm = agm - (lid_x2 + half_NB_X) * a_ld + (partial - 1) * a_ld;
        }
        #pragma unroll
        for (int j = 0; j < 4; j += 1) {
            if (lid_y2 * 4 + j + half_NB_X < partial) {
                sA32(lid_y2 * 4 + j, lid_x2) = agm[j];
            }
            else {
                SetToZero(sA32(lid_y2 * 4 + j + half_NB_X, lid_x2));
            }
        }
        if (lid_x2 + half_NB_X >= partial) {
            agm = agm + (lid_x2 + half_NB_X) * a_ld - (partial - 1) * a_ld;
        }
    }
    else {
        #pragma unroll
        for (int j = 0; j < 4; j += 1) {
            sA32(lid_y2 * 4 + j, lid_x2) = agm[j];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Symmetrize 32x32 diag block
    #pragma unroll
    for (int j = lid_y2 * 4; j < lid_y2 * 4 + 4; j += 1) {
        if (j > lid_x2) {
            sA32(j, lid_x2) = sA32(lid_x2, j);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    SetToZero(psum);
    #pragma unroll
    for (int j = 0; j < 4; j += 1) {
        psum += sA32(lid_y2 * 4 + j, lid_x2) * sx_blk[half_NB_X + lid_y2 * 4 + j];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Store partial row sums
    sA32(lid_y2, lid_x2) = psum;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid_y2 == 1) {
        total = sA32(0, lid_x2) + sA32(1, lid_x2)
              + sA32(2, lid_x2) + sA32(3, lid_x2)
              + sA32(4, lid_x2) + sA32(5, lid_x2)
              + sA32(6, lid_x2) + sA32(7, lid_x2);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Move to off-diag 32x32 block
    agm -= half_NB_X;

    // Load 32x32 block of A into sA
    if (partial) {
        if (lid_x2 + half_NB_X >= partial) {
            agm = agm - (lid_x2 + half_NB_X) * a_ld + (partial - 1) * a_ld;
        }
        #pragma unroll
        for (int j = 0; j < 4; j += 1) {
            if (lid_y2 * 4 + j < partial) {
                sA32(lid_y2 * 4 + j, lid_x2) = agm[j];
            }
            else {
                SetToZero(sA32(lid_y2 * 4 + j, lid_x2));
            }
        }
        if (lid_x2 + half_NB_X >= partial) {
            agm = agm + (lid_x2 + half_NB_X) * a_ld - (partial - 1) * a_ld;
        }
    }
    else {
        #pragma unroll
        for (int j = 0; j < 4; j += 1) {
            sA32(lid_y2 * 4 + j, lid_x2) = agm[j];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Multiply 32x32 block
    SetToZero(psum);
    #pragma unroll
    for (int j = 0; j < 4; j += 1) {
        psum += sA32(lid_y2 * 4 + j, lid_x2) * sx_blk[lid_x2];
    }

    // Multiply transposed 32x32 block
    SetToZero(psum_t);
    #pragma unroll
    for (int j = 0; j < 4; j += 1) {
        psum_t += sA32(lid_x2, lid_y2 * 4 + j) * sx_blk[half_NB_X + lid_y2 * 4 + j];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Store partial row sums
    sA32(lid_y2, lid_x2) = psum;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Sum up partial row sums
    if (lid_y2 == 1) {
        total = total
              + sA32(0, lid_x2) + sA32(1, lid_x2)
              + sA32(2, lid_x2) + sA32(3, lid_x2)
              + sA32(4, lid_x2) + sA32(5, lid_x2)
              + sA32(6, lid_x2) + sA32(7, lid_x2);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Store partial row sums for transposed 32x32 block
    sA32(lid_y2, lid_x2) = psum_t;

    // Sum up partial row sums
    if (lid_y2 == 0) {
        total = total
              + sA32(0, lid_x2) + sA32(1, lid_x2)
              + sA32(2, lid_x2) + sA32(3, lid_x2)
              + sA32(4, lid_x2) + sA32(5, lid_x2)
              + sA32(6, lid_x2) + sA32(7, lid_x2);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Move to leftmost 64x64 block in block row and switch
    // thread offset from (lid_x2, lid_y2) to (lid_x, lid_y)
    agm -= group_ind;
    agm -= lid_x2 * a_ld + lid_y2 * 4;
    agm += lid_x * a_ld + 4 * lid_y;

    if (partial && lid_x >= partial) {
        agm = agm - lid_x * a_ld + (partial - 1) * a_ld;
    }

    xgm -= group_ind * x_inc + x_offset;

    // 16x16 thread block
    const int lid_x4 = lid % quarter_NB_X;
    const int lid_y4 = lid / quarter_NB_X;

    // Cycle over blocks jj left of diagonal
    for (int jj = 0; jj < group_id; jj += 1) {
        // Load 64x1 block
        if (lid_y == 0 && lid_x < 16) {
            sx_jj[lid_x] = xgm[jj * NB_X * x_inc + x_offset];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int k = 0; k < 4; k += 1) {
            // Load 64x16 block of A into rA, 4 elem per thread
            #pragma unroll
            //for (int j = 0; j < 4; j += 1) {
            //    rA[j] = agm[j];
            //}
            rA = vload4(0, &agm[0]);

            // Multiply 64x16 block and multiply transposed 16x64 block
            #pragma unroll
            //for (int j = 0; j < 4; j += 1) {
            //    total += rA[j] * sx_jj[quarter_NB_X * k + lid_y * 4 + j];
            //    sA16(lid_y * 4 + j, lid_x) = rA[j] * sx_blk[lid_x];
            //}
            total += rA.x * sx_jj[quarter_NB_X * k + lid_y * 4 + 0];
            total += rA.y * sx_jj[quarter_NB_X * k + lid_y * 4 + 1];
            total += rA.z * sx_jj[quarter_NB_X * k + lid_y * 4 + 2];
            total += rA.w * sx_jj[quarter_NB_X * k + lid_y * 4 + 3];
            sA16(lid_y * 4 + 0, lid_x) = rA.x * sx_blk[lid_x];
            sA16(lid_y * 4 + 1, lid_x) = rA.y * sx_blk[lid_x];
            sA16(lid_y * 4 + 2, lid_x) = rA.z * sx_blk[lid_x];
            sA16(lid_y * 4 + 3, lid_x) = rA.w * sx_blk[lid_x];
            barrier(CLK_LOCAL_MEM_FENCE);

            // Do partial row sums for transposed 16x64 result
            SetToZero(psum_t);
            #pragma unroll
            for (int j = 0; j < 4; j += 1) {
                psum_t += sA16(lid_x4, lid_y4 * 4 + j);
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            // Store partial row sums of transposed result
            psums_t[k] = psum_t;

            // Move right to next 64x16 block
            agm += quarter_NB_X;
        }

        // Store partial row sums of transposed result
        #pragma unroll
        for (int k = 0; k < 4; k += 1) {
            sA16(lid_x4, lid_y4 + quarter_NB_X * k) = psums_t[k];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Sum up partial row sums of transposed result
        if (lid_y4 < 4) {
            int y4_nb4 = lid_y4 * quarter_NB_X;
            psum_t = sA16(lid_y4,  0 + y4_nb4) + sA16(lid_y4,  1 + y4_nb4)
                   + sA16(lid_y4,  2 + y4_nb4) + sA16(lid_y4,  3 + y4_nb4)
                   + sA16(lid_y4,  4 + y4_nb4) + sA16(lid_y4,  5 + y4_nb4)
                   + sA16(lid_y4,  6 + y4_nb4) + sA16(lid_y4,  7 + y4_nb4)
                   + sA16(lid_y4,  8 + y4_nb4) + sA16(lid_y4,  9 + y4_nb4)
                   + sA16(lid_y4, 10 + y4_nb4) + sA16(lid_y4, 11 + y4_nb4)
                   + sA16(lid_y4, 12 + y4_nb4) + sA16(lid_y4, 13 + y4_nb4)
                   + sA16(lid_y4, 14 + y4_nb4) + sA16(lid_y4, 15 + y4_nb4);
            dgm[jj * NB_X + y4_nb4 + lid_y4] = psum_t;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Store row sums
    sA16(lid_y, lid_x) = total;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid_y == 0 && (partial == 0 || lid_x < partial)) {
        total = sA16(0, lid_x)
              + sA16(1, lid_x)
              + sA16(2, lid_x)
              + sA16(3, lid_x);
        dgm[group_id * NB_X + lid_x] = total;
    }
}

__kernel
void XsymvSumL(const int n,
               const real_arg arg_alpha,
               const int a_offset, const int a_ld,
               const real_arg arg_beta,
               __global float * ygm, const int y_offset, const int y_inc,
               __global float * dgm) {
    const real alpha = GetRealArg(arg_alpha);
    const real beta  = GetRealArg(arg_beta);

    int lid_x = get_local_id(0);
    int group_id = get_group_id(0);
    int group_ind = group_id * NB_X;
    int ind = group_ind + lid_x;
    int group_num = get_num_groups(0);

    if (ind < n) {
        dgm += ind + group_id * a_ld;
        real Ax;
        SetToZero(Ax);
        for (int j = group_id; j < group_num; j += 1) {
            Ax += dgm[0];
            dgm += a_ld;
        }
        ygm[ind * y_inc + y_offset] = beta * ygm[ind * y_inc + y_offset] + alpha * Ax;
    }
}

)" 