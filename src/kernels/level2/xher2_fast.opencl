
// =================================================================================================
// This file is part of the CLBlast project. The project is licensed under
// Apache Version 2.0. This project loosely follows the Google C++ styleguide
// and uses a tab-size of two spaces and a max- width of 100 characters per
// line.
//
// Author(s):
//   Cedric Nugteren <www.cedricnugteren.nl>
//
// This file contains the Xher2 kernels for rank-2 matrix update.
//
// =================================================================================================

// Enables loading of this file using the C++ pre-processor's #include (C++11
// standard raw string literal). Comment-out this line for syntax-highlighting
// when developing.
R"(

// =================================================================================================

// Symmetric version of the rank-2 matrix update kernel (HER2, HPR2, SYR2, SPR2)
// __kernel __attribute__((reqd_work_group_size(WGS1, WGS2, 1)))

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

#if VEC_SIZE == 2
#define WriteVector(V, index, value) \
  {                                  \
    switch (index) {                 \
      case 0:                        \
        V.x = value;                 \
        break;                       \
      case 1:                        \
        V.y = value;                 \
        break;                       \
    }                                \
  }
#elif VEC_SIZE == 4
#define WriteVector(V, index, value) \
  {                                  \
    switch (index) {                 \
      case 0:                        \
        V.x = value;                 \
        break;                       \
      case 1:                        \
        V.y = value;                 \
        break;                       \
      case 2:                        \
        V.z = value;                 \
        break;                       \
      case 3:                        \
        V.w = value;                 \
        break;                       \
      default:                       \
        break;                       \
    }                                \
  }

#elif VEC_SIZE == 8
#define WriteVector(V, index, value) \
  {                                  \
    switch (index) {                 \
      case 0:                        \
        V.s0 = value;                \
        break;                       \
      case 1:                        \
        V.s1 = value;                \
        break;                       \
      case 2:                        \
        V.s2 = value;                \
        break;                       \
      case 3:                        \
        V.s3 = value;                \
        break;                       \
      case 4:                        \
        V.s4 = value;                \
        break;                       \
      case 5:                        \
        V.s5 = value;                \
        break;                       \
      case 6:                        \
        V.s6 = value;                \
        break;                       \
      case 7:                        \
        V.s7 = value;                \
        break;                       \
      default:                       \
        break;                       \
    }                                \
  }

#else
#define WriteVector(V, index, value) \
  { V = value; }
#endif

INLINE_FUNC real ReadVector(const realV v, const int index) {
#if VEC_SIZE == 1
  return v;
#elif VEC_SIZE == 2
  switch (index) {
    case 0:
      return v.x;
    case 1:
      return v.y;
    default:
      real tmp;
      SetToZero(tmp);
      return tmp;
  }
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

INLINE_FUNC realV LoadVectorV(const int id, const int max,
                              const __global real* gm, const int offset,
                              const int inc, const int do_conjugate) {
  realV result;
#if VEC_SIZE == 1
  return LoadVector(id, max, gm, offset, inc, do_conjugate);
#endif

  if (inc != 1 || ((id + 1) * VEC_SIZE) > max) {
#pragma unroll
    for (int i = 0; i < VEC_SIZE; i++) {
      WriteVector(
          result, i,
          LoadVector(id * VEC_SIZE + i, max, gm, offset, inc, do_conjugate));
    }
    return result;
  } else {
#if VEC_SIZE == 2
    result = vload2(0, gm + offset + id * VEC_SIZE);
#elif VEC_SIZE == 4
    result = vload4(0, gm + offset + id * VEC_SIZE);
#elif VEC_SIZE == 8
    result = vload8(0, gm + offset + id * VEC_SIZE);
#endif

    if (do_conjugate) {
#if defined(ROUTINE_GERC) || defined(ROUTINE_HER) || defined(ROUTINE_HPR) || \
    defined(ROUTINE_HER2) || defined(ROUTINE_HPR2)
#if VEC_SIZE == 2
      COMPLEX_CONJUGATE(result.x);
      COMPLEX_CONJUGATE(result.y);
#elif VEC_SIZE == 4
      COMPLEX_CONJUGATE(result.x);
      COMPLEX_CONJUGATE(result.y);
      COMPLEX_CONJUGATE(result.z);
      COMPLEX_CONJUGATE(result.w);
#elif VEC_SIZE == 8
      COMPLEX_CONJUGATE(result.s0);
      COMPLEX_CONJUGATE(result.s1);
      COMPLEX_CONJUGATE(result.s2);
      COMPLEX_CONJUGATE(result.s3);
      COMPLEX_CONJUGATE(result.s4);
      COMPLEX_CONJUGATE(result.s5);
      COMPLEX_CONJUGATE(result.s6);
      COMPLEX_CONJUGATE(result.s7);
#endif
#endif
    }
    return result;
  }
}

INLINE_FUNC int GetIndex(const int id1, const int id2, const int a_ld,
                         const int a_offset, const int is_upper) {
#if defined(ROUTINE_SPR2) || defined(ROUTINE_HPR2)
  int a_index;
  if (is_upper) {
    a_index = (id1 <= id2) ? ((id2 + 1) * id2) / 2 + id1
                           : ((id1 + 1) * id1) / 2 + id2;
  } else {
    a_index = (id1 >= id2) ? ((2 * a_ld - (id2 + 1)) * id2) / 2 + id1
                           : ((2 * a_ld - (id1 + 1)) * id1) / 2 + id2;
  }
  a_index += a_offset;
#else
  const int a_index = id2 * a_ld + id1 + a_offset;
#endif

  return a_index;
}

// Performs the rank-2 matrix update
INLINE_FUNC void MatrixUpdate2R(const int id1, const int id2, const int max1,
                                const int max2, __global real* agm,
                                const int a_offset, const int a_ld,
                                const real alpha1, const real xvalue,
                                const realV yhvalueV, const real alpha2,
                                const real yvalue, const realV xhvalueV,
                                const int is_upper) {
  const int realID1 = id1 * VEC_SIZE;
  const int realID2 = id2;

  if (realID1 >= max1 || realID2 >= max2) {
    return;
  }

  int flag = 0;
  if ((realID1 + VEC_SIZE) > max1) {
    // flag = 0;
  } else {
// test
#pragma unroll
    for (int i = 0; i < VEC_SIZE; i++) {
      if ((!is_upper && (realID2 > (realID1 + i))) ||
          (is_upper && ((realID1 + i) > realID2))) {
        // Do nothing
        break;
      } else {
        flag++;
      }
    }
  }

  if (flag < VEC_SIZE) {
#pragma unroll
    for (int i = 0; i < VEC_SIZE; i++) {
      if (!is_upper && (realID2 > (realID1 + i))) {
        // Do nothing
        // continue;
      } else if (is_upper && ((realID1 + i) > realID2)) {
        break;
      } else {
        MatrixUpdate2(realID1 + i, realID2, max1, max2, agm, a_offset, a_ld,
                      alpha1, xvalue, ReadVector(yhvalueV, i), alpha2, yvalue,
                      ReadVector(xhvalueV, i), is_upper);
      }
    }
    return;
  }

  // compute
  realV avalueV;
  flag = 1;
  const int start_index = GetIndex(realID1, realID2, a_ld, a_offset, is_upper);
#if VEC_SIZE == 1
  MatrixUpdate2(realID1, realID2, max1, max2, agm, a_offset, a_ld, alpha1,
                xvalue, yhvalueV, alpha2, yvalue, xhvalueV, is_upper);
  return;
#elif VEC_SIZE == 2
  if (GetIndex(realID1 + 1, realID2, a_ld, a_offset, is_upper) - start_index ==
      1) {
    avalueV = vload2(0, agm + start_index);
  } else {
    flag = 0;
    avalueV.x = agm[start_index];
#if defined(ROUTINE_SPR2) || defined(ROUTINE_HPR2)
    avalueV.y = agm[GetIndex(realID1 + 1, realID2, a_ld, a_offset, is_upper)];
#else
    avalueV.y = agm[start_index + a_ld];
#endif
  }
#elif VEC_SIZE == 4
  if (GetIndex(realID1 + 3, realID2, a_ld, a_offset, is_upper) - start_index ==
      3) {
    avalueV = vload4(0, agm + start_index);
  } else {
    flag = 0;
    avalueV.x = agm[start_index];
#if defined(ROUTINE_SPR2) || defined(ROUTINE_HPR2)
    avalueV.y = agm[GetIndex(realID1 + 1, realID2, a_ld, a_offset, is_upper)];
    avalueV.z = agm[GetIndex(realID1 + 2, realID2, a_ld, a_offset, is_upper)];
    avalueV.w = agm[GetIndex(realID1 + 3, realID2, a_ld, a_offset, is_upper)];
#else
    avalueV.y = agm[start_index + a_ld];
    avalueV.z = agm[start_index + a_ld * 2];
    avalueV.w = agm[start_index + a_ld * 3];
#endif
  }
#elif VEC_SIZE == 8
  if (GetIndex(realID1 + 7, realID2, a_ld, a_offset, is_upper) - start_index ==
      7) {
    avalueV = vload8(0, agm + start_index);
  } else {
    flag = 0;
    avalueV.s0 = agm[start_index];
#if defined(ROUTINE_SPR2) || defined(ROUTINE_HPR2)
    avalueV.s1 = agm[GetIndex(realID1 + 1, realID2, a_ld, a_offset, is_upper)];
    avalueV.s2 = agm[GetIndex(realID1 + 2, realID2, a_ld, a_offset, is_upper)];
    avalueV.s3 = agm[GetIndex(realID1 + 3, realID2, a_ld, a_offset, is_upper)];
    avalueV.s4 = agm[GetIndex(realID1 + 4, realID2, a_ld, a_offset, is_upper)];
    avalueV.s5 = agm[GetIndex(realID1 + 5, realID2, a_ld, a_offset, is_upper)];
    avalueV.s6 = agm[GetIndex(realID1 + 6, realID2, a_ld, a_offset, is_upper)];
    avalueV.s7 = agm[GetIndex(realID1 + 7, realID2, a_ld, a_offset, is_upper)];
#else
    avalueV.s1 = agm[start_index + a_ld];
    avalueV.s2 = agm[start_index + a_ld * 2];
    avalueV.s3 = agm[start_index + a_ld * 3];
    avalueV.s4 = agm[start_index + a_ld * 4];
    avalueV.s5 = agm[start_index + a_ld * 5];
    avalueV.s6 = agm[start_index + a_ld * 6];
    avalueV.s7 = agm[start_index + a_ld * 7];
#endif
  }

#endif

#if PRECISION == 3232 || PRECISION == 6464
  real t1;
  t1.x = MulReal(alpha1, xvalue);
  t1.y = MulImag(alpha1, xvalue);
  real t2;
  t2.x = MulReal(alpha2, yvalue);
  t2.y = MulImag(alpha2, yvalue);
#else
  real t1 = alpha1 * xvalue;
  real t2 = alpha2 * yvalue;
#endif

  MultiplyAdd(avalueV, t1, yhvalueV);
  MultiplyAdd(avalueV, t2, xhvalueV);

  if (flag) {
#if VEC_SIZE == 2
    vstore2(avalueV, 0, agm + start_index);
#elif VEC_SIZE == 4
    vstore4(avalueV, 0, agm + start_index);
#elif VEC_SIZE == 8
    vstore8(avalueV, 0, agm + start_index);
#endif
  } else {
#if VEC_SIZE == 2
    agm[start_index] = avalueV.x;
#if defined(ROUTINE_SPR2) || defined(ROUTINE_HPR2)
    agm[GetIndex(realID1 + 1, realID2, a_ld, a_offset, is_upper)] = avalueV.y;
#else
    agm[start_index + a_ld] = avalueV.y;
#endif

#elif VEC_SIZE == 4
    agm[start_index] = avalueV.x;
#if defined(ROUTINE_SPR2) || defined(ROUTINE_HPR2)
    agm[GetIndex(realID1 + 1, realID2, a_ld, a_offset, is_upper)] = avalueV.y;
    agm[GetIndex(realID1 + 2, realID2, a_ld, a_offset, is_upper)] = avalueV.z;
    agm[GetIndex(realID1 + 3, realID2, a_ld, a_offset, is_upper)] = avalueV.w;
#else
    agm[start_index + a_ld] = avalueV.y;
    agm[start_index + a_ld * 2] = avalueV.z;
    agm[start_index + a_ld * 3] = avalueV.w;
#endif
#elif VEC_SIZE == 8
    agm[start_index] = avalueV.s0;
#if defined(ROUTINE_SPR2) || defined(ROUTINE_HPR2)
    agm[GetIndex(realID1 + 1, realID2, a_ld, a_offset, is_upper)] = avalueV.s1;
    agm[GetIndex(realID1 + 2, realID2, a_ld, a_offset, is_upper)] = avalueV.s2;
    agm[GetIndex(realID1 + 3, realID2, a_ld, a_offset, is_upper)] = avalueV.s3;
    agm[GetIndex(realID1 + 4, realID2, a_ld, a_offset, is_upper)] = avalueV.s4;
    agm[GetIndex(realID1 + 5, realID2, a_ld, a_offset, is_upper)] = avalueV.s5;
    agm[GetIndex(realID1 + 6, realID2, a_ld, a_offset, is_upper)] = avalueV.s6;
    agm[GetIndex(realID1 + 7, realID2, a_ld, a_offset, is_upper)] = avalueV.s7;
#else
    agm[start_index + a_ld] = avalueV.s1;
    agm[start_index + a_ld * 2] = avalueV.s2;
    agm[start_index + a_ld * 3] = avalueV.s3;
    agm[start_index + a_ld * 4] = avalueV.s4;
    agm[start_index + a_ld * 5] = avalueV.s5;
    agm[start_index + a_ld * 6] = avalueV.s6;
    agm[start_index + a_ld * 7] = avalueV.s7;

#endif
#endif
  }
}

__kernel void Xher2_fast(const int n, const real_arg arg_alpha,
                    const __global real* restrict xgm, const int x_offset,
                    const int x_inc, const __global real* restrict ygm,
                    const int y_offset, const int y_inc,
                    __global real* restrict agm, const int a_offset,
                    const int a_ld, const int is_upper, const int is_rowmajor,
                    const int WPTX, const int WPTY) {
  const real alpha = GetRealArg(arg_alpha);
  // if(IsZero(alpha))
  // {
  //   return;       // fix bug while alpha=0.00+0.00i
  // }

  real alpha1 = alpha;
  real alpha2 = alpha;
#if defined(ROUTINE_HER2) || defined(ROUTINE_HPR2)
  if (is_rowmajor) {
    COMPLEX_CONJUGATE(alpha1);
  } else {
    COMPLEX_CONJUGATE(alpha2);
  }
#endif

#if VEC_SIZE > 1
#pragma promote_to_registers
  realV uxV, uyV;
  __local realV cacheL[2][32][8];  // x||y ; cache move-line <=16KB，WPTY
                                   // max:64, get_local_size(1) max:8
  __local realV cacheU[2][256];    // x(H)||y(H); get_local_size(0)-max:256

// read x || y
#pragma unroll
  for (int thread_id = get_local_id(1) * get_local_size(0) + get_local_id(0);
       thread_id < WPTY * get_local_size(1);
       thread_id += get_local_size(0) * get_local_size(1)) {
    int id = (thread_id / get_local_size(1)) * get_global_size(1) +
             (thread_id % get_local_size(1)) +
             ((get_global_id(1) / get_local_size(1)) * get_local_size(1));
    if (id * VEC_SIZE < n) {
      cacheL[0][thread_id / get_local_size(1)][thread_id % get_local_size(1)] =
          LoadVectorV(id, n, xgm, x_offset, x_inc, !is_rowmajor);
      cacheL[1][thread_id / get_local_size(1)][thread_id % get_local_size(1)] =
          LoadVectorV(id, n, ygm, y_offset, y_inc, !is_rowmajor);
    } else {
      break;
    }
  }

// read x(H) || y(H)
#pragma unroll
  for (int thread_id = get_local_id(1) * get_local_size(0) + get_local_id(0);
       thread_id < get_local_size(0);
       thread_id += get_local_size(0) * get_local_size(1)) {
    int id =
        thread_id + (get_global_id(0) / get_local_size(0)) * get_local_size(0);
    if (id * VEC_SIZE < n) {
      uxV = LoadVectorV(id, n, xgm, x_offset, x_inc, is_rowmajor);
      cacheU[0][thread_id] = uxV;
      uyV = LoadVectorV(id, n, ygm, y_offset, y_inc, is_rowmajor);
      cacheU[1][thread_id] = uyV;
    } else {
      break;
    }
  }

  barrier(CLK_LOCAL_MEM_FENCE);
#endif

  const int idu = get_global_id(0);
  if (idu * VEC_SIZE >= n) {
    return;
  }

#pragma unroll
  for (int _w = 0; _w < WPTY; _w += 1) {
    const int idl = _w * get_global_size(1) + get_global_id(1);
    if (idl * VEC_SIZE >= n) {
      break;
    }

#if VEC_SIZE == 1
    if (is_upper && (idu > idl)) {
    } else if (!is_upper && (idl > idu)) {
      break;
    } else {
      MatrixUpdate2(
          idu, idl, n, n, agm, a_offset, a_ld, alpha1,
          LoadVectorV(idl, n, xgm, x_offset, x_inc, !is_rowmajor),
          LoadVector(idu, n, ygm, y_offset, y_inc, is_rowmajor), alpha2,
          LoadVectorV(idl, n, ygm, y_offset, y_inc, !is_rowmajor),
          LoadVector(idu, n, xgm, x_offset, x_inc, is_rowmajor), is_upper);
    }
#else
#pragma promote_to_registers
    realV lxV = cacheL[0][_w][get_local_id(1)];
#pragma promote_to_registers
    realV lyV = cacheL[1][_w][get_local_id(1)];

    if (_w == 0 && get_local_id(1) > 0) {
      uxV = cacheU[0][get_local_id(0)];
      uyV = cacheU[1][get_local_id(0)];
    }

#pragma unroll
    for (int i = 0; i < VEC_SIZE; i++) {
      // Loads A, performs the operation, and stores the result into A
      MatrixUpdate2R(idu, idl * VEC_SIZE + i, n, n, agm, a_offset, a_ld, alpha1,
                     ReadVector(lxV, i), uyV, alpha2, ReadVector(lyV, i), uxV,
                     is_upper);
    }
#endif
  }
}

// =================================================================================================

// End of the C++11 raw string literal
// )"

// =================================================================================================
