R"(

#define X_WGS 64
#define Y_WGS 4
#define SHIFT 32
#define QUARTER_WGSX 16
#define HALF_WGSX 32

// ================================================================================
// Layout:row-major triangle:lower or Layout:col-major triangle:upper
// Use 64x4 thread block to compute diagonal (64x64) and off-diagonal tiles (64x64).
// Firstly, we compute diagonal tiles and non-diagonal tiles, and store the partial
// result into dgm (a temporary buffer).
// Secondly, we sum up the partial result for final result. 
// ================================================================================
__kernel
void XsymvL(const int n,
            const __global real* restrict agm, const int a_offset, const int a_ld,
            const __global real* restrict xgm, const int x_offset, const int x_inc,
            __global real* restrict dgm, const int parameter) {
    #define As16(i_, j_) (sA[(i_)][(j_)])
    #define As32(i_, j_) (sA[0][(i_) + SHIFT*(j_)])

    // 64x4 thread block
    const int wgs_x = get_local_size(0);
    const int wgs_y = get_local_size(1);

    const int lid_x = get_local_id(0);
    const int lid_y = get_local_id(1);
    const int lid   = lid_x + lid_y * X_WGS;

    const int group_id   = get_group_id(0);
    const int group_num  = get_num_groups(0);
    const int group_ind  = group_id * X_WGS;
    const int ind        = group_ind + lid_x;

    // 32x8 thread block
    const int lid_x2 = lid % HALF_WGSX; // 32
    const int lid_y2 = lid / HALF_WGSX; // 8

    //Partial is the number of valid rows
    int partial = (group_id == group_num - 1 ? (n % X_WGS) : 0);

    __private real total;
    SetToZero(total);

    __local real sA[QUARTER_WGSX][X_WGS];
    __local real sx_blk[X_WGS];
    __local real sx_jj [X_WGS];

    __private real rA[4];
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
    agm += lid_y2 * a_ld + lid_x2;
    agm += a_offset;

    // Load 32x32 diag block into sA
    if (partial) {
        if (lid_x2 >= partial) {
            agm = agm - lid_x2 + (partial - 1);
        }
        #pragma unroll
        for (int j = 0; j < HALF_WGSX; j += 8) {
            if (lid_y2 + j < partial){
                As32(lid_x2, lid_y2 + j) = agm[j * a_ld];
            }
            else {
                SetToZero(As32(lid_x2, lid_y2 + j));
            }
        }
        if (lid_x2 >= partial) {
            agm = agm + lid_x2 - (partial - 1);
        }
    }
    else {
        #pragma unroll
        for (int j = 0; j < HALF_WGSX; j += 8) {
            As32(lid_x2, lid_y2 + j) = agm[j * a_ld];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Symmetrize 32x32 diag block, copying lower to upper triangle
    #pragma unroll
    for (int j = lid_y2 * 4; j < lid_y2 * 4 + 4; j += 1) {
        #if defined(ROUTINE_HEMV)
            if (j == lid_x2) {
                As32(j, lid_x2).y = ZERO;
            }
        #endif
        if (j > lid_x2) {
            As32(j, lid_x2) = As32(lid_x2, j);
            #if defined(ROUTINE_HEMV)
                if (parameter == 1) {
                    COMPLEX_CONJUGATE(As32(lid_x2, j));
                }
                else {
                    COMPLEX_CONJUGATE(As32(j, lid_x2));
                }
            #endif
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    __private real psum;
    SetToZero(psum);
    #pragma unroll
    for (int j = 0; j < 4; j += 1) {
        MultiplyAdd(psum, As32(lid_x2, lid_y2 * 4 + j), sx_blk[lid_y2 * 4 + j]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Store partial row sums
    As32(lid_y2, lid_x2) = psum;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Sum up partial row sums
    if (lid_y2 == 0) {
        Add(total, As32(0, lid_x2), As32(1, lid_x2));
        Add(total, total, As32(2, lid_x2));
        Add(total, total, As32(3, lid_x2));
        Add(total, total, As32(4, lid_x2));
        Add(total, total, As32(5, lid_x2));
        Add(total, total, As32(6, lid_x2));
        Add(total, total, As32(7, lid_x2));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Move to next 32x32 diag block
    agm += HALF_WGSX + HALF_WGSX * a_ld;

    // Load 32x32 diag block
    if (partial) {
        if (lid_x2 + HALF_WGSX >= partial) {
            agm = agm - (lid_x2 + HALF_WGSX) + (partial - 1);
        }
        #pragma unroll
        for (int j = 0; j < HALF_WGSX; j += 8) {
            if (lid_y2 + j + HALF_WGSX < partial) {
                As32(lid_x2, lid_y2 + j) = agm[j * a_ld];
            }
            else {
                SetToZero(As32(lid_x2, lid_y2 + j));
            }
        }
        if (lid_x2 + HALF_WGSX >= partial) {
            agm = agm + (lid_x2 + HALF_WGSX) - (partial - 1);
        }
    }
    else {
        #pragma unroll
        for (int j = 0; j < HALF_WGSX; j += 8) {
            As32(lid_x2, lid_y2 + j) = agm[j * a_ld];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Symmetrize 32x32 diag block
    #pragma unroll
    for (int j = lid_y2 * 4; j < lid_y2 * 4 + 4; j += 1) {
        #if defined(ROUTINE_HEMV)
            if (j == lid_x2) {
                As32(j, lid_x2).y = ZERO;
            }
        #endif
        if (j > lid_x2) {
            As32(j, lid_x2) = As32(lid_x2, j);
            #if defined(ROUTINE_HEMV)
                if (parameter == 1) {
                    COMPLEX_CONJUGATE(As32(lid_x2, j));
                }
                else {
                    COMPLEX_CONJUGATE(As32(j, lid_x2));
                }
            #endif
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    SetToZero(psum);
    #pragma unroll
    for (int j = 0; j < 4; j += 1) {
        MultiplyAdd(psum, As32(lid_x2, lid_y2 * 4 + j), sx_blk[HALF_WGSX + lid_y2 * 4 + j]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Store partial row sums
    As32(lid_y2, lid_x2) = psum;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid_y2 == 1) {
        Add(total, As32(0, lid_x2), As32(1, lid_x2));
        Add(total, total, As32(2, lid_x2));
        Add(total, total, As32(3, lid_x2));
        Add(total, total, As32(4, lid_x2));
        Add(total, total, As32(5, lid_x2));
        Add(total, total, As32(6, lid_x2));
        Add(total, total, As32(7, lid_x2));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Move to off-diag 32x32 block
    agm -= HALF_WGSX;

    // Load 32x32 block of A into sA
    if (partial) {
        if (lid_x2 >= partial) {
            agm = agm - lid_x2 + (partial - 1);
        }
        #pragma unroll
        for (int j = 0; j < HALF_WGSX; j += 8) {
            if (lid_y2 + j + HALF_WGSX < partial) {
                As32(lid_x2, lid_y2 + j) = agm[j * a_ld];
            }
            else {
                SetToZero(As32(lid_x2, lid_y2 + j));
            }
        }
        if (lid_x2 >= partial) {
            agm = agm + lid_x2 - (partial - 1);
        }
    }
    else {
        #pragma unroll
        for (int j = 0; j < HALF_WGSX; j += 8) {
            As32(lid_x2, lid_y2 + j) = agm[j * a_ld];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Multiply 32x32 block
    __private real conj_as;
    SetToZero(conj_as);

    SetToZero(psum);
    #pragma unroll
    for (int j = 0; j < 4; j += 1) {
        conj_as = As32(lid_y2 + j * 8, lid_x2);
        #if defined(ROUTINE_HEMV)
            if (parameter == 0) {
                COMPLEX_CONJUGATE(conj_as);
            }
        #endif
        MultiplyAdd(psum, conj_as, sx_blk[j * 8 + lid_y2]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Multiply transposed 32x32 block
    __private real psum_t;
    SetToZero(psum_t);
    #pragma unroll
    for (int j = 0; j < 4; j += 1) {
        conj_as = As32(lid_x2, lid_y2 * 4 + j);
        #if defined(ROUTINE_HEMV)
            if (parameter == 1) {
                COMPLEX_CONJUGATE(conj_as);
            }
        #endif
        MultiplyAdd(psum_t, conj_as, sx_blk[HALF_WGSX + lid_y2 * 4 + j]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Store partial row sums
    As32(lid_y2, lid_x2) = psum;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Sum up partial row sums
    if (lid_y2 == 1) {
        Add(total, total, As32(0, lid_x2));
        Add(total, total, As32(1, lid_x2));
        Add(total, total, As32(2, lid_x2));
        Add(total, total, As32(3, lid_x2));
        Add(total, total, As32(4, lid_x2));
        Add(total, total, As32(5, lid_x2));
        Add(total, total, As32(6, lid_x2));
        Add(total, total, As32(7, lid_x2));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Store partial row sums for transposed 32x32 block
    As32(lid_y2, lid_x2) = psum_t;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Sum up partial row sums
    if (lid_y2 == 0) {
        Add(total, total, As32(0, lid_x2));
        Add(total, total, As32(1, lid_x2));
        Add(total, total, As32(2, lid_x2));
        Add(total, total, As32(3, lid_x2));
        Add(total, total, As32(4, lid_x2));
        Add(total, total, As32(5, lid_x2));
        Add(total, total, As32(6, lid_x2));
        Add(total, total, As32(7, lid_x2));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Move to leftmost 64x64 block in block row and switch
    // thread offset from (lid_x2, lid_y2) to (lid_x, lid_y)
    agm += HALF_WGSX * a_ld;
    agm -= lid_y2 * a_ld + lid_x2;
    agm += 4 * lid_y * a_ld + lid_x;

    xgm -= group_ind * x_inc + x_offset;

    // 16x16 thread block
    const int lid_x4 = lid % QUARTER_WGSX;
    const int lid_y4 = lid / QUARTER_WGSX;

    // Cycle over blocks jj left of diagonal
    for (int jj = group_id + 1; jj < group_num; jj += 1) {
        partial = (jj == group_num - 1 ? (n % X_WGS) : 0);

        if (lid_y == 0) {
            if (partial == 0 || lid_x < partial) {
                sx_jj[lid_x] = xgm[jj * X_WGS * x_inc + x_offset];
            }
            else {
                SetToZero(sx_jj[lid_x]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int k = 0; k < 4; k += 1) {
            if (partial) {
                #pragma unroll
                for (int j = 0; j < 4; j += 1) {
                    if (4 * lid_y + j + k * QUARTER_WGSX < partial) {
                        rA[j] = agm[j * a_ld];
                    }
                    else {
                        SetToZero(rA[j]);
                    }
                }
            }
            else {
                #pragma unroll
                for (int j = 0; j < 4; j += 1) {
                    rA[j] = agm[j * a_ld];
                }
            }

            // Multiply 64x16 block and multiply transposed 16x64 block
            #pragma unroll
            for (int j = 0; j < 4; j += 1) {
                #if defined(ROUTINE_HEMV)
                    if (parameter == 1) {
                        Multiply(As16(lid_y * 4 + j, lid_x), rA[j], sx_blk[lid_x]);
                        COMPLEX_CONJUGATE(rA[j]);
                        MultiplyAdd(total, rA[j], sx_jj[QUARTER_WGSX * k + lid_y * 4 + j]);
                    }
                    else {
                        MultiplyAdd(total, rA[j], sx_jj[QUARTER_WGSX * k + lid_y * 4 + j]);
                        COMPLEX_CONJUGATE(rA[j]);
                        Multiply(As16(lid_y * 4 + j, lid_x), rA[j], sx_blk[lid_x]);
                    }
                #else
                    MultiplyAdd(total, rA[j], sx_jj[QUARTER_WGSX * k + lid_y * 4 + j]);
                    Multiply(As16(lid_y * 4 + j, lid_x), rA[j], sx_blk[lid_x]);
                #endif
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            // Do partial row sums for transposed 16x64 result
            SetToZero(psum_t);
            #pragma unroll
            for (int j = 0; j < 4; j += 1) {
                Add(psum_t, psum_t, As16(lid_x4, lid_y4 * 4 + j));
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            // Store partial row sums of transposed result
            psums_t[k] = psum_t;

            // Move right to next 64x16 block
            agm += QUARTER_WGSX * a_ld;
        }

        // Store partial row sums of transposed result
        #pragma unroll
        for (int k = 0; k < 4; k += 1) {
            As16(lid_x4, lid_y4 + QUARTER_WGSX * k) = psums_t[k];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Sum up partial row sums of transposed result
        if (lid_y4 < 4 && (partial == 0 || lid_x4 + lid_y4 * QUARTER_WGSX < partial)) {
            int y4_nb4 = lid_y4 * QUARTER_WGSX;
            Add(psum_t, As16(lid_x4,  0 + y4_nb4), As16(lid_x4,  1 + y4_nb4));
            Add(psum_t, psum_t, As16(lid_x4,  2 + y4_nb4));
            Add(psum_t, psum_t, As16(lid_x4,  3 + y4_nb4));
            Add(psum_t, psum_t, As16(lid_x4,  4 + y4_nb4));
            Add(psum_t, psum_t, As16(lid_x4,  5 + y4_nb4));
            Add(psum_t, psum_t, As16(lid_x4,  6 + y4_nb4));
            Add(psum_t, psum_t, As16(lid_x4,  7 + y4_nb4));
            Add(psum_t, psum_t, As16(lid_x4,  8 + y4_nb4));
            Add(psum_t, psum_t, As16(lid_x4,  9 + y4_nb4));
            Add(psum_t, psum_t, As16(lid_x4,  10 + y4_nb4));
            Add(psum_t, psum_t, As16(lid_x4,  11 + y4_nb4));
            Add(psum_t, psum_t, As16(lid_x4,  12 + y4_nb4));
            Add(psum_t, psum_t, As16(lid_x4,  13 + y4_nb4));
            Add(psum_t, psum_t, As16(lid_x4,  14 + y4_nb4));
            Add(psum_t, psum_t, As16(lid_x4,  15 + y4_nb4));
            dgm[jj * X_WGS + y4_nb4 + lid_x4] = psum_t;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Store row sums
    As16(lid_y, lid_x) = total;
    barrier(CLK_LOCAL_MEM_FENCE);

    partial = (group_id == group_num - 1 ? (n % X_WGS) : 0);

    if (lid_y == 0 && (partial == 0 || lid_x < partial)) {
        Add(total, As16(0, lid_x), As16(1, lid_x));
        Add(total, total, As16(2, lid_x));
        Add(total, total, As16(3, lid_x));
        dgm[group_id * X_WGS + lid_x] = total;
    }
}

__kernel
void XsymvSumL(const int n,
               const real_arg arg_alpha,
               const int a_offset, const int a_ld,
               const real_arg arg_beta,
               __global real * ygm, const int y_offset, const int y_inc,
               __global real * dgm) {
    const real alpha = GetRealArg(arg_alpha);
    const real beta  = GetRealArg(arg_beta);

    int lid_x = get_local_id(0);
    int group_id = get_group_id(0);
    int group_ind = group_id * X_WGS;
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


// ================================================================================
// Layout:row-major triangle:upper or Layout:col-major triangle:lower
// Use 64x4 thread block to compute diagonal (64x64) and off-diagonal tiles (64x64).
// Firstly, we compute diagonal tiles and non-diagonal tiles, and store the partial
// result into dgm (a temporary buffer).
// Secondly, we sum up the partial result for final result. 
// ================================================================================
__kernel
void XsymvU(const int n,
            const __global real* restrict agm, const int a_offset, const int a_ld,
            const __global real* restrict xgm, const int x_offset, const int x_inc,
            __global real* restrict dgm, const int parameter) {
    
    // treats sA as 16x64 block
    #define As16(i_, j_) (sA[(i_)][(j_)])

    // treats sA as 32x32 block
    #define As32(i_, j_) (sA[0][(i_) + SHIFT*(j_)])

    // 64x4 thread block
    const int wgs_x = get_local_size(0);
    const int wgs_y = get_local_size(1);

    const int lid_x = get_local_id(0);
    const int lid_y = get_local_id(1);
    const int lid   = lid_x + lid_y * X_WGS;

    const int group_id   = get_group_id(0);
    const int group_num  = get_num_groups(0);
    const int group_ind  = group_id * X_WGS;
    const int ind        = X_WGS * lid_y + lid_x;

    // 32x8 thread block
    const int lid_x2 = ind % HALF_WGSX; // 32
    const int lid_y2 = ind / HALF_WGSX; // 8

    // Partial is the number of valid rows,
    // so 0, 1, ... , partial - 1 are valid rows
    const int partial = (group_id == group_num - 1 ? (n % X_WGS) : 0);

    __private real psum, psum_t;
    __private real total;
    SetToZero(total);

    __local real sA[QUARTER_WGSX][X_WGS];
    __local real sx_blk[X_WGS];
    __local real sx_jj [X_WGS];

    __private real rA[4];
    __private real psums_t[4];

    // Load 64x1 block
    xgm += (group_ind + lid_x)  * x_inc + x_offset;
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
    agm += lid_y2 * a_ld + lid_x2;
    agm += group_ind * a_ld;
    agm += a_offset;

    // Load 32x32 diag block into sA
    if (partial) {
        if (lid_x2 >= partial) {
            agm = agm - lid_x2 + (partial - 1);
        }
        #pragma unroll
        for (int j = 0; j < HALF_WGSX; j += 8) {
            if (lid_y2 + j < partial) {
                As32(lid_x2, lid_y2 + j) = agm[j * a_ld];
            }
            else {
                SetToZero(As32(lid_x2, lid_y2 + j));
            }
        }
        if (lid_x2 >= partial) {
            agm = agm + lid_x2 - (partial - 1);
        }
    }
    else {
        #pragma unroll
        for (int j = 0; j < HALF_WGSX; j += 8) {
            As32(lid_x2, lid_y2 + j) = agm[j * a_ld];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Symmetrize 32x32 diag block, copying lower to upper triangle
    #pragma unroll
    for (int j = lid_y2 * 4; j < lid_y2 * 4 + 4; j += 1) {
        #if defined(ROUTINE_HEMV)
            if (j == lid_x2) {
                As32(j, lid_x2).y = ZERO;
            }
        #endif
        if (j < lid_x2) {
            As32(j, lid_x2) = As32(lid_x2, j);
            #if defined(ROUTINE_HEMV)
                if (parameter == 1) {
                    COMPLEX_CONJUGATE(As32(lid_x2, j));
                }
                else {
                    COMPLEX_CONJUGATE(As32(j, lid_x2));
                }
            #endif
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    SetToZero(psum);
    #pragma unroll
    for (int j = 0; j < 4; j += 1) {
        MultiplyAdd(psum, As32(lid_x2, lid_y2 * 4 + j), sx_blk[lid_y2 * 4 + j]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Store partial row sums
    As32(lid_y2, lid_x2) = psum;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Sum up partial row sums
    if (lid_y2 == 0) {
        Add(total, As32(0, lid_x2), As32(1, lid_x2));
        Add(total, total, As32(2, lid_x2));
        Add(total, total, As32(3, lid_x2));
        Add(total, total, As32(4, lid_x2));
        Add(total, total, As32(5, lid_x2));
        Add(total, total, As32(6, lid_x2));
        Add(total, total, As32(7, lid_x2));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Move to next 32x32 diag block
    agm += HALF_WGSX + HALF_WGSX * a_ld;

    // Load 32x32 diag block
    if (partial) {
        if (lid_x2 + HALF_WGSX >= partial) {
            agm = agm - (lid_x2 + HALF_WGSX) + (partial - 1);
        }
        #pragma unroll
        for (int j = 0; j < HALF_WGSX; j += 8) {
            if (lid_y2 + j + HALF_WGSX < partial) {
                As32(lid_x2, lid_y2 + j) = agm[j * a_ld];
            }
            else {
                SetToZero(As32(lid_x2, lid_y2 + j));
            }
        }
        if (lid_x2 + HALF_WGSX >= partial) {
            agm = agm + (lid_x2 + HALF_WGSX) - (partial - 1);
        }
    }
    else {
        #pragma unroll
        for (int j = 0; j < HALF_WGSX; j += 8) {
            As32(lid_x2, lid_y2 + j) = agm[j * a_ld];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Symmetrize 32x32 diag block
    #pragma unroll
    for (int j = lid_y2 * 4; j < lid_y2 * 4 + 4; j += 1) {
        #if defined(ROUTINE_HEMV)
            if (j == lid_x2) As32(j, lid_x2).y = ZERO;
        #endif
        if (j < lid_x2) {
            As32(j, lid_x2) = As32(lid_x2, j);
            #if defined(ROUTINE_HEMV)
                if (parameter == 1) {
                    COMPLEX_CONJUGATE(As32(lid_x2, j));
                }
                else {
                    COMPLEX_CONJUGATE(As32(j, lid_x2));
                }
            #endif
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    SetToZero(psum);
    #pragma unroll
    for (int j = 0; j < 4; j += 1) {
        MultiplyAdd(psum, As32(lid_x2, lid_y2 * 4 + j), sx_blk[HALF_WGSX + lid_y2 * 4 + j]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Store partial row sums
    As32(lid_y2, lid_x2) = psum;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid_y2 == 1) {
        Add(total, As32(0, lid_x2), As32(1, lid_x2));
        Add(total, total, As32(2, lid_x2));
        Add(total, total, As32(3, lid_x2));
        Add(total, total, As32(4, lid_x2));
        Add(total, total, As32(5, lid_x2));
        Add(total, total, As32(6, lid_x2));
        Add(total, total, As32(7, lid_x2));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Move to off-diag 32x32 block
    agm -= HALF_WGSX * a_ld;

    // Load 32x32 block of A into sA
    if (partial) {
        if (lid_x2 + HALF_WGSX >= partial) {
            agm = agm - (lid_x2 + HALF_WGSX) + (partial - 1);
        }
        #pragma unroll
        for (int j = 0; j < HALF_WGSX; j += 8) {
            if (lid_y2 + j < partial) {
                As32(lid_x2, lid_y2 + j) = agm[j * a_ld];
            }
            else {
                SetToZero(As32(lid_x2, lid_y2 + j));
            }
        }
        if (lid_x2 + HALF_WGSX >= partial) {
            agm = agm + (lid_x2 + HALF_WGSX) - (partial - 1);
        }
    }
    else {
        #pragma unroll
        for (int j = 0; j < HALF_WGSX; j += 8) {
            As32(lid_x2, lid_y2 + j) = agm[j * a_ld];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Multiply 32x32 block
    __private real conj_as;
    SetToZero(conj_as);

    SetToZero(psum);
    #pragma unroll
    for (int j = 0; j < 4; j += 1) {
        conj_as = As32(lid_x2, lid_y2 + j * 8);
        #if defined(ROUTINE_HEMV)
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
        conj_as = As32(lid_y2 * 4 + j, lid_x2);
        #if defined(ROUTINE_HEMV)
            if (parameter == 0) {
                COMPLEX_CONJUGATE(conj_as);
            }
        #endif
        MultiplyAdd(psum_t, conj_as, sx_blk[HALF_WGSX + lid_y2 * 4 + j]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Store partial row sums
    As32(lid_y2, lid_x2) = psum;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Sum up partial row sums
    if (lid_y2 == 1) {
        Add(total, total, As32(0, lid_x2));
        Add(total, total, As32(1, lid_x2));
        Add(total, total, As32(2, lid_x2));
        Add(total, total, As32(3, lid_x2));
        Add(total, total, As32(4, lid_x2));
        Add(total, total, As32(5, lid_x2));
        Add(total, total, As32(6, lid_x2));
        Add(total, total, As32(7, lid_x2));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Store partial row sums for transposed 32x32 block
    As32(lid_y2, lid_x2) = psum_t;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Sum up partial row sums
    if (lid_y2 == 0) {
        Add(total, total, As32(0, lid_x2));
        Add(total, total, As32(1, lid_x2));
        Add(total, total, As32(2, lid_x2));
        Add(total, total, As32(3, lid_x2));
        Add(total, total, As32(4, lid_x2));
        Add(total, total, As32(5, lid_x2));
        Add(total, total, As32(6, lid_x2));
        Add(total, total, As32(7, lid_x2));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Move to leftmost 64x64 block in block row and switch
    // thread offset from (lid_x2, lid_y2) to (lid_x, lid_y)
    agm -= HALF_WGSX;
    agm -= group_ind * a_ld;
    agm -= lid_y2 * a_ld + lid_x2;
    agm += 4 * lid_y * a_ld + lid_x;

    if (partial && lid_x >= partial) {
        agm = agm - lid_x + (partial - 1);
    }

    xgm -= group_ind * x_inc + x_offset;

    // 16x16 thread block
    const int lid_x4 = lid % QUARTER_WGSX;
    const int lid_y4 = lid / QUARTER_WGSX;

    // Cycle over blocks jj left of diagonal
    for (int jj = 0; jj < group_id; jj += 1) {
        // Load 64x1 block
        if (lid_y == 0) {
            sx_jj[lid_x] = xgm[jj * X_WGS * x_inc + x_offset];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int k = 0; k < 4; k += 1) {
            // Load 64x16 block of A into rA, 4 elem per thread
            #pragma unroll
            for (int j = 0; j < 4; j += 1) {
                rA[j] = agm[j * a_ld];
            }

            // Multiply 64x16 block and multiply transposed 16x64 block
            #pragma unroll
            for (int j = 0; j < 4; j += 1) {
                #if defined(ROUTINE_HEMV)
                    if (parameter == 1) {
                        Multiply(As16(lid_y * 4 + j, lid_x), rA[j], sx_blk[lid_x]);
                        COMPLEX_CONJUGATE(rA[j]);
                        MultiplyAdd(total, rA[j], sx_jj[QUARTER_WGSX * k + lid_y * 4 + j]);
                    }
                    else {
                        MultiplyAdd(total, rA[j], sx_jj[QUARTER_WGSX * k + lid_y * 4 + j]);
                        COMPLEX_CONJUGATE(rA[j]);
                        Multiply(As16(lid_y * 4 + j, lid_x), rA[j], sx_blk[lid_x]);
                    }
                #else
                    MultiplyAdd(total, rA[j], sx_jj[QUARTER_WGSX * k + lid_y * 4 + j]);
                    Multiply(As16(lid_y * 4 + j, lid_x), rA[j], sx_blk[lid_x]);
                #endif
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            // Do partial row sums for transposed 16x64 result
            SetToZero(psum_t);
            #pragma unroll
            for (int j = 0; j < 4; j += 1) {
                Add(psum_t, psum_t, As16(lid_x4, lid_y4 * 4 + j));
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            // Store partial row sums of transposed result
            psums_t[k] = psum_t;

            // Move right to next 64x16 block
            agm += QUARTER_WGSX * a_ld;
        }

        // Store partial row sums of transposed result
        #pragma unroll
        for (int k = 0; k < 4; k += 1) {
            As16(lid_x4, lid_y4 + QUARTER_WGSX * k) = psums_t[k];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Sum up partial row sums of transposed result
        if (lid_y4 < 4) {
            int y4_nb4 = lid_y4 * QUARTER_WGSX;
            Add(psum_t, As16(lid_x4,  0 + y4_nb4), As16(lid_x4,  1 + y4_nb4));
            Add(psum_t, psum_t, As16(lid_x4,  2 + y4_nb4));
            Add(psum_t, psum_t, As16(lid_x4,  3 + y4_nb4));
            Add(psum_t, psum_t, As16(lid_x4,  4 + y4_nb4));
            Add(psum_t, psum_t, As16(lid_x4,  5 + y4_nb4));
            Add(psum_t, psum_t, As16(lid_x4,  6 + y4_nb4));
            Add(psum_t, psum_t, As16(lid_x4,  7 + y4_nb4));
            Add(psum_t, psum_t, As16(lid_x4,  8 + y4_nb4));
            Add(psum_t, psum_t, As16(lid_x4,  9 + y4_nb4));
            Add(psum_t, psum_t, As16(lid_x4,  10 + y4_nb4));
            Add(psum_t, psum_t, As16(lid_x4,  11 + y4_nb4));
            Add(psum_t, psum_t, As16(lid_x4,  12 + y4_nb4));
            Add(psum_t, psum_t, As16(lid_x4,  13 + y4_nb4));
            Add(psum_t, psum_t, As16(lid_x4,  14 + y4_nb4));
            Add(psum_t, psum_t, As16(lid_x4,  15 + y4_nb4));
            dgm[jj * X_WGS + y4_nb4 + lid_x4] = psum_t;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Store row sums
    As16(lid_y, lid_x) = total;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid_y == 0 && (partial == 0 || lid_x < partial)) {
        Add(total, As16(0, lid_x), As16(1, lid_x));
        Add(total, total, As16(2, lid_x));
        Add(total, total, As16(3, lid_x));
        dgm[group_id * X_WGS + lid_x] = total;
    }
}

__kernel
void XsymvSumU(const int n,
               const real_arg arg_alpha,
               const int a_offset, const int a_ld,
               const real_arg arg_beta,
               __global real * ygm, const int y_offset, const int y_inc,
               __global real * dgm) {
    const real alpha = GetRealArg(arg_alpha);
    const real beta  = GetRealArg(arg_beta);

    int lid_x = get_local_id(0);
    int group_id = get_group_id(0);
    int group_ind = group_id * X_WGS;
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