R"(

#define SetRealVToZero8(a)                                                     \
  SetToZero(a.s0);                                                             \
  SetToZero(a.s1);                                                             \
  SetToZero(a.s2);                                                             \
  SetToZero(a.s3);                                                             \
  SetToZero(a.s4);                                                             \
  SetToZero(a.s5);                                                             \
  SetToZero(a.s6);                                                             \
  SetToZero(a.s7)

#define VECTOR_AbsoluteValue8(x)                                               \
  AbsoluteValue(x.s0);                                                         \
  AbsoluteValue(x.s1);                                                         \
  AbsoluteValue(x.s2);                                                         \
  AbsoluteValue(x.s3);                                                         \
  AbsoluteValue(x.s4);                                                         \
  AbsoluteValue(x.s5);                                                         \
  AbsoluteValue(x.s6);                                                         \
  AbsoluteValue(x.s7)

#define VECTORADD8(c, a, b)                                                    \
  Add(c.s0, a.s0, b.s0);                                                       \
  Add(c.s1, a.s1, b.s1);                                                       \
  Add(c.s2, a.s2, b.s2);                                                       \
  Add(c.s3, a.s3, b.s3);                                                       \
  Add(c.s4, a.s4, b.s4);                                                       \
  Add(c.s5, a.s5, b.s5);                                                       \
  Add(c.s6, a.s6, b.s6);                                                       \
  Add(c.s7, a.s7, b.s7)

#define COMPLEX_CONJUGATE8(x)                                                  \
  COMPLEX_CONJUGATE(x.s0);                                                     \
  COMPLEX_CONJUGATE(x.s1);                                                     \
  COMPLEX_CONJUGATE(x.s2);                                                     \
  COMPLEX_CONJUGATE(x.s3);                                                     \
  COMPLEX_CONJUGATE(x.s4);                                                     \
  COMPLEX_CONJUGATE(x.s5);                                                     \
  COMPLEX_CONJUGATE(x.s6);                                                     \
  COMPLEX_CONJUGATE(x.s7)

#define MultiplyAdd8(c, a, b)                                                  \
  MultiplyAdd(c.s0, a.s0, b.s0);                                               \
  MultiplyAdd(c.s1, a.s1, b.s1);                                               \
  MultiplyAdd(c.s2, a.s2, b.s2);                                               \
  MultiplyAdd(c.s3, a.s3, b.s3);                                               \
  MultiplyAdd(c.s4, a.s4, b.s4);                                               \
  MultiplyAdd(c.s5, a.s5, b.s5);                                               \
  MultiplyAdd(c.s6, a.s6, b.s6);                                               \
  MultiplyAdd(c.s7, a.s7, b.s7)

#define WGS3 512 // The local work-group size of the Xnrm2_VEC8 kernel
// The main reduction kernel, performing the multiplication and the majority of
// the sum operation
__kernel __attribute__((reqd_work_group_size(WGS3, 1, 1))) void
Xnrm2_VEC8(const int n, const __global real *restrict xgm, const int x_offset,
           const int x_inc, __global real *output) {
  __local real lm[WGS3];
  const int lid = get_local_id(0);
  const int wgid = get_group_id(0);
  const int num_groups = get_num_groups(0);

  // Performs real8 multiplication and the first steps of the reduction
  real8 acc;
  SetRealVToZero8(acc);
  const int steps = WGS3 * num_groups * 8;
  const int n_loops = n / 8 * 8;
  int id = (wgid * WGS3 + lid) * 8;
  while (id < n_loops) {
    real8 x1 = *((real8 *)(&xgm[id + x_offset]));
    // real8 x2 = x1;
    // COMPLEX_CONJUGATE8(x2);
    // MultiplyAdd8(acc, x1, x2);
    MultiplyAdd8(acc, x1, x1); // 可以用simd吗？
    id += steps;
  }
  lm[lid] =
      acc.s0 + acc.s1 + acc.s2 + acc.s3 + acc.s4 + acc.s5 + acc.s6 + acc.s7;
  barrier(CLK_LOCAL_MEM_FENCE);

  // Performs LAST real multiplication
  id = n_loops + wgid * WGS3 + lid;
  if (id < n) {
    real x1 = xgm[id + x_offset];
    // real x2 = x1;
    // COMPLEX_CONJUGATE(x2);
    // MultiplyAdd(lm[lid], x1, x2);
    MultiplyAdd(lm[lid], x1, x1);
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Performs reduction in local memory
  if (lid < 256)
    Add(lm[lid], lm[lid], lm[lid + 256]);
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lid < 128)
    Add(lm[lid], lm[lid], lm[lid + 128]);
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lid < 64)
    Add(lm[lid], lm[lid], lm[lid + 64]);
  // barrier(CLK_LOCAL_MEM_FENCE);
  // Performs reduction in local memory with one warp; // TODO:
  // 为什么这里不加barrier
  if (lid < 32)
    Add(lm[lid], lm[lid], lm[lid + 32]);
  if (lid < 16)
    Add(lm[lid], lm[lid], lm[lid + 16]);
  if (lid < 8)
    Add(lm[lid], lm[lid], lm[lid + 8]);
  if (lid < 4)
    Add(lm[lid], lm[lid], lm[lid + 4]);
  if (lid < 2)
    Add(lm[lid], lm[lid], lm[lid + 2]);

  // Stores the per-workgroup result
  if (lid == 0) {
    Add(lm[0], lm[0], lm[1]);
    output[wgid] = lm[0];
  }
}

// =================================================================================================

// The epilogue reduction kernel, performing the final bit of the sum operation.
// This kernel has to be launched with a single workgroup only. WGS4 must == 32;
#define WGS4 32 // The local work-group size of the Xnrm2Epilogue_WARP kernel
__kernel __attribute__((reqd_work_group_size(WGS4, 1, 1))) void
Xnrm2Epilogue_WARP(const __global real *restrict input, __global real *nrm2,
                   const int nrm2_offset) {
  __local real lm[WGS4];
  const int lid = get_local_id(0);

  // Performs the first step of the reduction while loading the data
  Add(lm[lid], input[lid], input[lid + WGS4]);
  // barrier(CLK_LOCAL_MEM_FENCE);

  // Performs reduction in local memory with one warp;
  if (lid < 16) // TODO 为什么不加barrier?
    Add(lm[lid], lm[lid], lm[lid + 16]);
  if (lid < 8)
    Add(lm[lid], lm[lid], lm[lid + 8]);
  if (lid < 4)
    Add(lm[lid], lm[lid], lm[lid + 4]);
  if (lid < 2)
    Add(lm[lid], lm[lid], lm[lid + 2]);

  // Stores the final result
  if (lid == 0) {
    Add(lm[lid], lm[lid], lm[lid + 1]);
#if (PRECISION == 3232 || PRECISION == 6464)
    nrm2[nrm2_offset].x = sqrt(lm[0].x); // the result is a non-complex number
#else
    nrm2[nrm2_offset] = sqrt(lm[0]);
#endif
  }
}

// =================================================================================================

#if PRECISION == 16
#define SetRealVToZero16(a)                                                    \
  SetToZero(a.s0);                                                             \
  SetToZero(a.s1);                                                             \
  SetToZero(a.s2);                                                             \
  SetToZero(a.s3);                                                             \
  SetToZero(a.s4);                                                             \
  SetToZero(a.s5);                                                             \
  SetToZero(a.s6);                                                             \
  SetToZero(a.s7);                                                             \
  SetToZero(a.s8);                                                             \
  SetToZero(a.s9);                                                             \
  SetToZero(a.sA);                                                             \
  SetToZero(a.sB);                                                             \
  SetToZero(a.sC);                                                             \
  SetToZero(a.sD);                                                             \
  SetToZero(a.sE);                                                             \
  SetToZero(a.sF)

#define VECTORADD16(c, a, b)                                                   \
  Add(c.s0, a.s0, b.s0);                                                       \
  Add(c.s1, a.s1, b.s1);                                                       \
  Add(c.s2, a.s2, b.s2);                                                       \
  Add(c.s3, a.s3, b.s3);                                                       \
  Add(c.s4, a.s4, b.s4);                                                       \
  Add(c.s5, a.s5, b.s5);                                                       \
  Add(c.s6, a.s6, b.s6);                                                       \
  Add(c.s7, a.s7, b.s7);                                                       \
  Add(c.s8, a.s8, b.s8);                                                       \
  Add(c.s9, a.s9, b.s9);                                                       \
  Add(c.sA, a.sA, b.sA);                                                       \
  Add(c.sB, a.sB, b.sB);                                                       \
  Add(c.sC, a.sC, b.sC);                                                       \
  Add(c.sD, a.sD, b.sD);                                                       \
  Add(c.sE, a.sE, b.sE);                                                       \
  Add(c.sF, a.sF, b.sF)

#define VECTOR_AbsoluteValue16(x)                                              \
  AbsoluteValue(x.s0);                                                         \
  AbsoluteValue(x.s1);                                                         \
  AbsoluteValue(x.s2);                                                         \
  AbsoluteValue(x.s3);                                                         \
  AbsoluteValue(x.s4);                                                         \
  AbsoluteValue(x.s5);                                                         \
  AbsoluteValue(x.s6);                                                         \
  AbsoluteValue(x.s7);                                                         \
  AbsoluteValue(x.s8);                                                         \
  AbsoluteValue(x.s9);                                                         \
  AbsoluteValue(x.sA);                                                         \
  AbsoluteValue(x.sB);                                                         \
  AbsoluteValue(x.sC);                                                         \
  AbsoluteValue(x.sD);                                                         \
  AbsoluteValue(x.sE);                                                         \
  AbsoluteValue(x.sF)

#define RealVToReal16(a)                                                       \
  Add(a.s0, a.s0, a.s1);                                                       \
  Add(a.s0, a.s0, a.s2);                                                       \
  Add(a.s0, a.s0, a.s3);                                                       \
  Add(a.s0, a.s0, a.s4);                                                       \
  Add(a.s0, a.s0, a.s5);                                                       \
  Add(a.s0, a.s0, a.s6);                                                       \
  Add(a.s0, a.s0, a.s7);                                                       \
  Add(a.s0, a.s0, a.s8);                                                       \
  Add(a.s0, a.s0, a.s9);                                                       \
  Add(a.s0, a.s0, a.sA);                                                       \
  Add(a.s0, a.s0, a.sB);                                                       \
  Add(a.s0, a.s0, a.sC);                                                       \
  Add(a.s0, a.s0, a.sD);                                                       \
  Add(a.s0, a.s0, a.sE);                                                       \
  Add(a.s0, a.s0, a.sF)

#define COMPLEX_CONJUGATE16(x)                                                 \
  COMPLEX_CONJUGATE(x.s0);                                                     \
  COMPLEX_CONJUGATE(x.s1);                                                     \
  COMPLEX_CONJUGATE(x.s2);                                                     \
  COMPLEX_CONJUGATE(x.s3);                                                     \
  COMPLEX_CONJUGATE(x.s4);                                                     \
  COMPLEX_CONJUGATE(x.s5);                                                     \
  COMPLEX_CONJUGATE(x.s6);                                                     \
  COMPLEX_CONJUGATE(x.s7);                                                     \
  COMPLEX_CONJUGATE(x.s8);                                                     \
  COMPLEX_CONJUGATE(x.s9);                                                     \
  COMPLEX_CONJUGATE(x.sA);                                                     \
  COMPLEX_CONJUGATE(x.sB);                                                     \
  COMPLEX_CONJUGATE(x.sC);                                                     \
  COMPLEX_CONJUGATE(x.sD);                                                     \
  COMPLEX_CONJUGATE(x.sE);                                                     \
  COMPLEX_CONJUGATE(x.sF)

#define MultiplyAdd16(c, a, b)                                                 \
  MultiplyAdd(c.s0, a.s0, b.s0);                                               \
  MultiplyAdd(c.s1, a.s1, b.s1);                                               \
  MultiplyAdd(c.s2, a.s2, b.s2);                                               \
  MultiplyAdd(c.s3, a.s3, b.s3);                                               \
  MultiplyAdd(c.s4, a.s4, b.s4);                                               \
  MultiplyAdd(c.s5, a.s5, b.s5);                                               \
  MultiplyAdd(c.s6, a.s6, b.s6);                                               \
  MultiplyAdd(c.s7, a.s7, b.s7);                                               \
  MultiplyAdd(c.s8, a.s8, b.s8);                                               \
  MultiplyAdd(c.s9, a.s9, b.s9);                                               \
  MultiplyAdd(c.sA, a.sA, b.sA);                                               \
  MultiplyAdd(c.sB, a.sB, b.sB);                                               \
  MultiplyAdd(c.sC, a.sC, b.sC);                                               \
  MultiplyAdd(c.sD, a.sD, b.sD);                                               \
  MultiplyAdd(c.sE, a.sE, b.sE);                                               \
  MultiplyAdd(c.sF, a.sF, b.sF)

#define WGS6 256 // The local work-group size of the Xnrm2_VEC16 kernel
// kernel used for FP16 multiplication & first reduction (FP16 ==> float).
__kernel __attribute__((reqd_work_group_size(WGS6, 1, 1))) void
Xnrm2_VEC16(const int n, const __global real *restrict xgm, const int x_offset,
            const int x_inc, __global real *output) {
  __local float lm[WGS6];
  const int lid = get_local_id(0);
  const int wgid = get_group_id(0);
  const int num_groups = get_num_groups(0);

  // Performs float16 multiplication and the first steps of the reduction
  float16 acc;
  SetRealVToZero16(acc);
  const int steps = WGS6 * num_groups * 16;
  const int n_loops = n / 16 * 16;
  int id = (wgid * WGS6 + lid) * 16;
  while (id < n_loops) {
    float16 x1 = vload_half16((id + x_offset) / 16, xgm);
    // float16 x2 = x1;
    // COMPLEX_CONJUGATE16(x2);
    // MultiplyAdd16(acc, x1, x2);
    MultiplyAdd16(acc, x1, x1);
    id += steps;
  }
  RealVToReal16(acc);
  lm[lid] = acc.s0;
  barrier(CLK_LOCAL_MEM_FENCE);

  // Performs LAST real multiplication
  id = n_loops + wgid * WGS6 + lid;
  if (id < n) {
    float x1 = vload_half(id + x_offset, xgm);
    // float x2 = x1;
    // COMPLEX_CONJUGATE(x2);
    // MultiplyAdd(lm[lid], x1, x2);
    MultiplyAdd(lm[lid], x1, x1);
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Performs reduction in local memory
  if (lid < 128)
    Add(lm[lid], lm[lid], lm[lid + 128]);
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lid < 64)
    Add(lm[lid], lm[lid], lm[lid + 64]);
  barrier(CLK_LOCAL_MEM_FENCE);
  // Performs reduction in local memory with one warp;
  if (lid < 32)
    Add(lm[lid], lm[lid], lm[lid + 32]);
  if (lid < 16)
    Add(lm[lid], lm[lid], lm[lid + 16]);
  if (lid < 8)
    Add(lm[lid], lm[lid], lm[lid + 8]);
  if (lid < 4)
    Add(lm[lid], lm[lid], lm[lid + 4]);
  if (lid < 2)
    Add(lm[lid], lm[lid], lm[lid + 2]);

  // Stores the per-workgroup result
  if (lid == 0) {
    Add(lm[0], lm[0], lm[1]);
    vstore_half(lm[0], wgid, output);
  }
}
#endif
// =================================================================================================

#if PRECISION == 3232
#define SetRealVToZero4(a)                                                     \
  SetToZero(a.x);                                                              \
  SetToZero(a.y);                                                              \
  SetToZero(a.z);                                                              \
  SetToZero(a.w)
#define MultiplyAddVectorVector4(c, a, b)                                      \
  MultiplyAdd(c.x, a.x, b.x);                                                  \
  MultiplyAdd(c.y, a.y, b.y);                                                  \
  MultiplyAdd(c.z, a.z, b.z);                                                  \
  MultiplyAdd(c.w, a.w, b.w)
#define RealVToReal4(a)                                                        \
  Add(a.x, a.x, a.y);                                                          \
  Add(a.x, a.x, a.z);                                                          \
  Add(a.x, a.x, a.w)
#define COMPLEX_CONJUGATE_VEC4(c)                                              \
  COMPLEX_CONJUGATE(c.x);                                                      \
  COMPLEX_CONJUGATE(c.y);                                                      \
  COMPLEX_CONJUGATE(c.z);                                                      \
  COMPLEX_CONJUGATE(c.w)
#define VECTORADD4(c, a, b)                                                    \
  Add(c.x, a.x, b.x);                                                          \
  Add(c.y, a.y, b.y);                                                          \
  Add(c.z, a.z, b.z);                                                          \
  Add(c.w, a.w, b.w)
#define VECTOR_AbsoluteValue4(x)                                               \
  AbsoluteValue(x.x);                                                          \
  AbsoluteValue(x.y);                                                          \
  AbsoluteValue(x.z);                                                          \
  AbsoluteValue(x.w)

#define WGS7 512 // The local work-group size of the Xnrm2_VEC4 kernel
// kernel used for complex multiplication & first reduction。
__kernel __attribute__((reqd_work_group_size(WGS7, 1, 1))) void
Xnrm2_VEC4(const int n, const __global real *restrict xgm, const int x_offset,
           const int x_inc, __global real *output) {
  __local real lm[WGS7];
  const int lid = get_local_id(0);
  const int wgid = get_group_id(0);
  const int num_groups = get_num_groups(0);

  // Performs complex4 multiplication and the first steps of the reduction
  real4 acc;
  SetRealVToZero4(acc);
  const int steps = WGS7 * num_groups * 4;
  const int n_loops = n / 4 * 4;
  int id = (wgid * WGS7 + lid) * 4;
  while (id < n_loops) {
    real4 x1 = *((real4 *)(&xgm[id + x_offset]));
    real4 x2 = x1;
    COMPLEX_CONJUGATE_VEC4(x2);
    MultiplyAddVectorVector4(acc, x1, x2);
    id += steps;
  }
  RealVToReal4(acc);
  lm[lid] = acc.x;
  barrier(CLK_LOCAL_MEM_FENCE);

  // Performs LAST real multiplication
  id = n_loops + wgid * WGS7 + lid;
  if (id < n) {
    real x1 = xgm[id + x_offset];
    real x2 = x1;
    COMPLEX_CONJUGATE(x2);
    MultiplyAdd(lm[lid], x1, x2);
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Performs reduction in local memory
  if (lid < 256)
    Add(lm[lid], lm[lid], lm[lid + 256]);
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lid < 128)
    Add(lm[lid], lm[lid], lm[lid + 128]);
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lid < 64)
    Add(lm[lid], lm[lid], lm[lid + 64]);
  barrier(CLK_LOCAL_MEM_FENCE);
  // Performs reduction in local memory with one warp;
  if (lid < 32)
    Add(lm[lid], lm[lid], lm[lid + 32]);
  if (lid < 16)
    Add(lm[lid], lm[lid], lm[lid + 16]);
  if (lid < 8)
    Add(lm[lid], lm[lid], lm[lid + 8]);
  if (lid < 4)
    Add(lm[lid], lm[lid], lm[lid + 4]);
  if (lid < 2)
    Add(lm[lid], lm[lid], lm[lid + 2]);

  // Stores the per-workgroup result
  if (lid == 0) {
    Add(lm[0], lm[0], lm[1]);
    output[wgid] = lm[0];
  }
}
#endif

// End of the C++11 raw string literal
)"

// =================================================================================================