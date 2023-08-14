R"(

// optimize her-kernel for better Performance.

// variable for testing

// local memory: 32KB, 8192 floats.

#define LOCALMEMMAX 512

// #define VEC_SIZE {size of vector}
#if PRECISION == 16
#define VEC_SIZE 4
#elif PRECISION == 32
#define VEC_SIZE 4
#elif PRECISION == 64
#define VEC_SIZE 2
#elif PRECISION == 3232 || PRECISION == 6464
#define VEC_SIZE 1
#endif

#if VEC_SIZE == 1
typedef real realV;
#elif VEC_SIZE == 2
typedef real2 realV;
#elif VEC_SIZE == 4
typedef real4 realV;
#elif VEC_SIZE == 8
typedef real8 realV;
#endif

INLINE_FUNC real ReadV(const realV v, const int index) {
#if VEC_SIZE == 1
  return v;
#elif VEC_SIZE == 4
  switch (index) {
    case 0:
      return v.x;
    case 1:
      return v.y;
    case 2:
      return v.z;
    case 3:
      return v.w;
    default:
      real tmp;
      SetToZero(tmp);
      return tmp;
  }
#elif VEC_SIZE == 8
  switch (index) {
    case 0:
      return v.s0;
    case 1:
      return v.s1;
    case 2:
      return v.s2;
    case 3:
      return v.s3;
    case 4:
      return v.s4;
    case 5:
      return v.s5;
    case 6:
      return v.s6;
    case 7:
      return v.s7;
    default:
      real tmp;
      SetToZero(tmp);
      return tmp;
  }
#endif
}

INLINE_FUNC real WriteV(const realV* v, const int index, const real* value) {
#if VEC_SIZE == 1
  *v = *value;
#elif VEC_SIZE == 4
  switch (index) {
    case 0:
      (*v).x = *value;
      return;
    case 1:
      (*v).y = *value;
      return;
    case 2:
      (*v).z = *value;
      return;
    case 3:
      (*v).w = *value;
      return;
    default:
      return;
  }
#elif VEC_SIZE == 8
  switch (index) {
    case 0:
      (*v).s0 = *value;
      return;
    case 1:
      (*v).s1 = *value;
      return;
    case 2:
      (*v).s2 = *value;
      return;
    case 3:
      (*v).s3 = *value;
      return;
    case 4:
      (*v).s4 = *value;
      return;
    case 5:
      (*v).s5 = *value;
      return;
    case 6:
      (*v).s6 = *value;
      return;
    case 7:
      (*v).s7 = *value;
      return;
    default:
      return;
  }
#endif
}

__kernel void Xher(const int n, const real_arg arg_alpha,
                   const __global real* restrict xgm, const int x_offset,
                   const int x_inc, __global real* restrict agm,
                   const int a_offset, const int a_ld, const int is_upper,
                   const int is_rowmajor) {
#pragma promote_to_registers
  const real alpha = GetRealArg(arg_alpha);

  // read location info
  const int WGSX = get_local_size(0);
  const int WGSY = get_local_size(1);
  const int globalIDX = get_global_id(0);
  const int globalIDY = get_global_id(1);
  const int localIDX = get_local_id(0);
  const int localIDY = get_local_id(1);
  const int groupIDX = globalIDX / WGSX;
  const int groupIDY = globalIDY / WGSY;

  __local real xs[LOCALMEMMAX];
  __local real ys[LOCALMEMMAX];

  // load row xs(H) to local memory
  const int preOffsetX = groupIDX * WGSX * VEC_SIZE;
  #pragma unroll
  for (int thread_id = localIDY * WGSX + localIDX; thread_id < WGSX * VEC_SIZE;
       thread_id += WGSX * WGSY) {
    const int tmpIDX = preOffsetX + thread_id;
    if (tmpIDX < n) {
      real tmp = xgm[x_offset + x_inc * (tmpIDX)];
      if (is_rowmajor) {
#if defined(ROUTINE_GERC) || defined(ROUTINE_HER) || defined(ROUTINE_HPR) || \
    defined(ROUTINE_HER2) || defined(ROUTINE_HPR2)
        COMPLEX_CONJUGATE(tmp);
#endif
      }
      xs[thread_id] = tmp;
    } else {
      break;
      // SetToZero(xs[thread_id]);
    }
  }

// load col ys to local memory

  const int preOffsetY = groupIDY * WGSY * VEC_SIZE;
  #pragma unroll
  for (int thread_id = localIDY * WGSX + localIDX; thread_id < WGSY * VEC_SIZE;
       thread_id += WGSX * WGSY) {
    const int tmpIDY = preOffsetY + thread_id;
    if (tmpIDY < n) {
      real tmp = xgm[x_offset + x_inc * (tmpIDY)];
      if (!is_rowmajor) {
#if defined(ROUTINE_GERC) || defined(ROUTINE_HER) || defined(ROUTINE_HPR) || \
    defined(ROUTINE_HER2) || defined(ROUTINE_HPR2)
        COMPLEX_CONJUGATE(tmp);
#endif
      }
      ys[thread_id] = tmp;
    } else {
      break;
      // SetToZero(ys[thread_id]);
    }
  }

  // Synchronizes all threads in a workgroup
  barrier(CLK_LOCAL_MEM_FENCE);

  __local realV* xsV = (realV*)xs;
  __local realV* ysV = (realV*)ys;

  realV xVR = xsV[localIDX],
        yVR;  // read current x-vector and y-vector to register, and calu α*y
  Multiply(yVR, alpha, ysV[localIDY]);

  // compute α*x*x(H)+a and store to result.
  realV aVR;  // store tmp A-line.
  const int globalOffsetCol = globalIDY * VEC_SIZE;
  int aIndexs[VEC_SIZE];
  #pragma unroll
  for (int row = 0; row < VEC_SIZE; row++) {
    // load current row aVR to register.
    int idy = globalOffsetCol + row;
    const int globalOffsetRow = globalIDX * VEC_SIZE;
    for (int col = 0; col < VEC_SIZE; col++) {
      int idx = globalOffsetRow + col;
      if (idx >= n || idy >= n || (is_upper && (idx > idy)) ||
          (!is_upper && (idy > idx))) {
        // Do nothing
        aIndexs[col]=-1;
        continue;
      }

#if defined(ROUTINE_SPR) || defined(ROUTINE_HPR)
      int a_index;
      if (is_upper) {
        a_index = (idx <= idy) ? ((idy + 1) * idy) / 2 + idx
                               : ((idx + 1) * idx) / 2 + idy;
      } else {
        a_index = (idx >= idy) ? ((2 * a_ld - (idy + 1)) * idy) / 2 + idx
                               : ((2 * a_ld - (idx + 1)) * idx) / 2 + idy;
      }
      a_index += a_offset;
#else
      const int a_index = idy * a_ld + idx + a_offset;
#endif
      aIndexs[col]=a_index;
      WriteV(&aVR, col, &agm[a_index]);
    }

    // compute α*x*x(T)+a
    real yVR_value = ReadV(yVR, row);
    MultiplyAdd(aVR, yVR_value, xVR);

    #pragma unroll
    for (int col = 0; col < VEC_SIZE; col++) 
    {
      if(aIndexs[col]>=0)
      {
        real result = ReadV(aVR, col);

        // For hermetian matrices
        #if defined(ROUTINE_HER) || defined(ROUTINE_HPR)
          if (globalOffsetRow + col == idy) {
            result.y = ZERO;
          }
        #endif

      // Stores the final result
      agm[aIndexs[col]] = result;
      }
      
    }
  }
}

#undef VEC_SIZE
#undef LOCALMEMMAX

)"