
// =================================================================================================
// This file is part of the CLBlast project. The project is licensed under Apache Version 2.0. This
// project loosely follows the Google C++ styleguide and uses a tab-size of two spaces and a max-
// width of 100 characters per line.
//
// Author(s):
//   Cedric Nugteren <www.cedricnugteren.nl>
//
// This file contains the Xdot kernel. It implements a dot-product computation using reduction
// kernels. Reduction is split in two parts. In the first (main) kernel the X and Y vectors are
// multiplied, followed by a per-thread and a per-workgroup reduction. The second (epilogue) kernel
// is executed with a single workgroup only, computing the final result.
//
// =================================================================================================

// Enables loading of this file using the C++ pre-processor's #include (C++11 standard raw string
// literal). Comment-out this line for syntax-highlighting when developing.
R"(

// Parameters set by the tuner or by the database. Here they are given a basic default value in case
// this kernel file is used outside of the CLBlast library.
#ifndef WGS1
  #define WGS1 64     // The local work-group size of the main kernel
#endif
#ifndef WGS2
  #define WGS2 64     // The local work-group size of the epilogue kernel
#endif

// =================================================================================================

// The main reduction kernel, performing the multiplication and the majority of the sum operation
__kernel __attribute__((reqd_work_group_size(WGS1, 1, 1)))
void Xdot(const int n,
          const __global real* restrict xgm, const int x_offset, const int x_inc,
          const __global real* restrict ygm, const int y_offset, const int y_inc,
          __global real* output, const int do_conjugate) {
  __local real lm[WGS1];
  const int lid = get_local_id(0);
  const int wgid = get_group_id(0);
  const int num_groups = get_num_groups(0);

  // Performs multiplication and the first steps of the reduction
  real acc;
  SetToZero(acc);
  int id = wgid*WGS1 + lid;
  while (id < n) {
    real x = xgm[id*x_inc + x_offset];
    real y = ygm[id*y_inc + y_offset];
    if (do_conjugate) { COMPLEX_CONJUGATE(x); }
    MultiplyAdd(acc, x, y);
    id += WGS1*num_groups;
  }
  lm[lid] = acc;
  barrier(CLK_LOCAL_MEM_FENCE);

  // Performs reduction in local memory
  for (int s=WGS1/2; s>0; s=s>>1) {
    if (lid < s) {
      Add(lm[lid], lm[lid], lm[lid + s]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  // Stores the per-workgroup result
  if (lid == 0) {
    output[wgid] = lm[0];
  }
}

// =================================================================================================

// The epilogue reduction kernel, performing the final bit of the sum operation. This kernel has to
// be launched with a single workgroup only.
__kernel __attribute__((reqd_work_group_size(WGS2, 1, 1)))
void XdotEpilogue(const __global real* restrict input,
                  __global real* dot, const int dot_offset) {
  __local real lm[WGS2];
  const int lid = get_local_id(0);

  // Performs the first step of the reduction while loading the data
  Add(lm[lid], input[lid], input[lid + WGS2]);
  barrier(CLK_LOCAL_MEM_FENCE);

  // Performs reduction in local memory
  for (int s=WGS2/2; s>0; s=s>>1) {
    if (lid < s) {
      Add(lm[lid], lm[lid], lm[lid + s]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  // Stores the final result
  if (lid == 0) {
    dot[dot_offset] = lm[0];
  }
}

// =================================================================================================


// =================================================================================================
// add JJ-XDOT-OPTIMIZE-VECTORIZE
// =================================================================================================
#ifndef WGS1_JJ
  #define WGS1_JJ 64     // The local work-group size of the main kernel
#endif
#ifndef WGS2_JJ
  #define WGS2_JJ 64     // The local work-group size of the epilogue kernel
#endif
#ifndef VEC_SIZE
  #define VEC_SIZE 1     // Vector Size
#endif
#ifndef UNROLL_OPT
  #define UNROLL_OPT 0   // UNROLL operation value: 0=off, 1=on.
#endif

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

inline void SetRealVToZero(realV a) {
#if VEC_SIZE == 1
  SetToZero(a);
#elif VEC_SIZE == 2
  a = (realV)(0.0, 0.0);
#elif VEC_SIZE == 4
  a = (realV)(0.0, 0.0, 0.0, 0.0);
#elif VEC_SIZE == 8
  a = (realV)(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
#elif VEC_SIZE == 16
  a = (realV)(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
#endif
}

inline real RealVToReal(realV a) {
#if VEC_SIZE == 1
  return a;
#else
#if VEC_SIZE == 2
  a.s0 = a.s0 + a.s1;
#elif VEC_SIZE == 4
  a.s0 = a.s0 + a.s1 + a.s2 + a.s3;
#elif VEC_SIZE == 8
  a.s0 = a.s0 + a.s1 + a.s2 + a.s3 + a.s4 + a.s5 + a.s6 + a.s7;
#elif VEC_SIZE == 16
  a.s0 = a.s0 + a.s1 + a.s2 + a.s3 + a.s4 + a.s5
   + a.s6 + a.s7 + a.s8 + a.s9 + a.sA + a.sB + a.sC + a.sD + a.sE;
#endif
  return a.s0;
#endif
}

inline realV MultiplyAddVectorVector(realV cvec, const realV aval, const realV bvec) {
#if VEC_SIZE == 1
  MultiplyAdd(cvec, aval, bvec);
#elif VEC_SIZE == 2
  MultiplyAdd(cvec.x, aval.x, bvec.x);
  MultiplyAdd(cvec.y, aval.y, bvec.y);
#elif VEC_SIZE == 4
  MultiplyAdd(cvec.x, aval.x, bvec.x);
  MultiplyAdd(cvec.y, aval.y, bvec.y);
  MultiplyAdd(cvec.z, aval.z, bvec.z);
  MultiplyAdd(cvec.w, aval.w, bvec.w);
#elif VEC_SIZE == 8
  MultiplyAdd(cvec.s0, aval.s0, bvec.s0);
  MultiplyAdd(cvec.s1, aval.s1, bvec.s1);
  MultiplyAdd(cvec.s2, aval.s2, bvec.s2);
  MultiplyAdd(cvec.s3, aval.s3, bvec.s3);
  MultiplyAdd(cvec.s4, aval.s4, bvec.s4);
  MultiplyAdd(cvec.s5, aval.s5, bvec.s5);
  MultiplyAdd(cvec.s6, aval.s6, bvec.s6);
  MultiplyAdd(cvec.s7, aval.s7, bvec.s7);
#elif VEC_SIZE == 16
  MultiplyAdd(cvec.s0, aval.s0, bvec.s0);
  MultiplyAdd(cvec.s1, aval.s1, bvec.s1);
  MultiplyAdd(cvec.s2, aval.s2, bvec.s2);
  MultiplyAdd(cvec.s3, aval.s3, bvec.s3);
  MultiplyAdd(cvec.s4, aval.s4, bvec.s4);
  MultiplyAdd(cvec.s5, aval.s5, bvec.s5);
  MultiplyAdd(cvec.s6, aval.s6, bvec.s6);
  MultiplyAdd(cvec.s7, aval.s7, bvec.s7);
  MultiplyAdd(cvec.s8, aval.s8, bvec.s8);
  MultiplyAdd(cvec.s9, aval.s9, bvec.s9);
  MultiplyAdd(cvec.sA, aval.sA, bvec.sA);
  MultiplyAdd(cvec.sB, aval.sB, bvec.sB);
  MultiplyAdd(cvec.sC, aval.sC, bvec.sC);
  MultiplyAdd(cvec.sD, aval.sD, bvec.sD);
  MultiplyAdd(cvec.sE, aval.sE, bvec.sE);
  MultiplyAdd(cvec.sF, aval.sF, bvec.sF);
#endif
  return cvec;
}

inline void warpReduce(volatile __local float* cache, int tid, const int threads){
  if (threads >= 128) cache[tid] += cache[tid + 64];
  if (threads >= 64) cache[tid] += cache[tid + 32];
  if (threads >= 32) cache[tid] += cache[tid + 16];
  if (threads >= 16) cache[tid] += cache[tid + 8];
  if (threads >= 8) cache[tid] += cache[tid + 4];
  if (threads >= 4) cache[tid] += cache[tid + 2];
  if (threads >= 2) cache[tid] += cache[tid + 1];
}

// =================================================================================================

__kernel __attribute__((reqd_work_group_size(WGS1_JJ, 1, 1)))
void Xdot_JJ(const int n,
          const __global real* restrict xgm, const int x_offset, const int x_inc,
          const __global real* restrict ygm, const int y_offset, const int y_inc,
          __global real* output, const int do_conjugate) {
  __local real lm[WGS1_JJ];
  const int lid = get_local_id(0);
  const int wgid = get_group_id(0);
  const int num_groups = get_num_groups(0);

  realV acc;
  SetRealVToZero(acc); 
  const int steps = WGS1_JJ * num_groups * VEC_SIZE;
  const int n_loops = n / VEC_SIZE * VEC_SIZE;  
  int id = (wgid*WGS1_JJ + lid)*VEC_SIZE;
  while(id < n_loops) {
    realV x = *((realV*)(&xgm[id + x_offset]));
    realV y = *((realV*)(&ygm[id + y_offset]));
    acc = MultiplyAddVectorVector(acc, x, y);
    id += steps;
  }
  lm[lid]=RealVToReal(acc);
#if VEC_SIZE != 1
  real acc_scalar;
  SetToZero(acc_scalar);
  id = n_loops + wgid*WGS1_JJ + lid;
  if(id < n) {
    real x = xgm[id + x_offset];
    real y = ygm[id + y_offset];
    MultiplyAdd(acc_scalar, x, y);
    Add(lm[lid], lm[lid], acc_scalar);
  }
#endif
  barrier(CLK_LOCAL_MEM_FENCE);

#if UNROLL_OPT == 0
  // Performs reduction in local memory
  for (int s=WGS1_JJ/2; s>0; s=s>>1) {
    if (lid < s) {
      Add(lm[lid], lm[lid], lm[lid + s]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
#else
 if(WGS1_JJ >= 1024) {
    if(lid < 512) {
      Add(lm[lid], lm[lid], lm[lid+512]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if(WGS1_JJ >= 512) {
    if(lid < 256) {
      Add(lm[lid], lm[lid], lm[lid+256]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }  
  if(WGS1_JJ >= 256) {
    if(lid < 128) {
      Add(lm[lid], lm[lid], lm[lid+128]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if(WGS1_JJ >= 128) {
    if(lid < 64) {
      Add(lm[lid], lm[lid], lm[lid+64]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if(lid < 64) {
    warpReduce(lm, lid, WGS1_JJ);
  }
#endif
  // Stores the per-workgroup result
  if (lid == 0) {
    output[wgid] = lm[0];
  }
}

// =================================================================================================

__kernel __attribute__((reqd_work_group_size(WGS2_JJ, 1, 1)))
void XdotEpilogue_JJ(const __global real* restrict input,
                  __global real* dot, const int dot_offset) {
  __local real lm[WGS2_JJ];
  const int lid = get_local_id(0);

  // Performs the first step of the reduction while loading the data
  Add(lm[lid], input[lid], input[lid + WGS2_JJ]);
  barrier(CLK_LOCAL_MEM_FENCE);
#if UNROLL_OPT == 0
  // Performs reduction in local memory
  for (int s=WGS2_JJ/2; s>0; s=s>>1) {
    if (lid < s) {
      Add(lm[lid], lm[lid], lm[lid + s]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
#else 
  if(WGS2_JJ >= 1024) {
    if(lid < 512) {
      Add(lm[lid], lm[lid], lm[lid+512]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if(WGS2_JJ >= 512) {
    if(lid < 256) {
      Add(lm[lid], lm[lid], lm[lid+256]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }  
  if(WGS2_JJ >= 256) {
    if(lid < 128) {
      Add(lm[lid], lm[lid], lm[lid+128]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if(WGS2_JJ >= 128) {
    if(lid < 64) {
      Add(lm[lid], lm[lid], lm[lid+64]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if(lid < 64) {
    warpReduce(lm, lid, WGS2_JJ);
  }
#endif
  // Stores the final result
  if (lid == 0) {
    dot[dot_offset] = lm[0];
  }
}

// End of the C++11 raw string literal
)"

// =================================================================================================
