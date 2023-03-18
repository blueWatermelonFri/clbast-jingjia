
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
#ifndef VEC_SIZE
  #define VEC_SIZE 1     // Vector Size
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

#if VEC_SIZE == 1
  #define SetRealVToZero(a) a=ZERO
#elif VEC_SIZE == 2
  #define SetRealVToZero(a) a.s0=ZERO;a.s1=ZERO
#elif VEC_SIZE == 4
  #define SetRealVToZero(a) a.s0=ZERO;a.s1=ZERO;a.s2=ZERO;a.s3=ZERO
#elif VEC_SIZE == 8
  #define SetRealVToZero(a) a.s0=ZERO;a.s1=ZERO;a.s2=ZERO;a.s3=ZERO;a.s4=ZERO;a.s5=ZERO;a.s6=ZERO;\
  a.s7=ZERO
#elif VEC_SIZE == 16
  #define SetRealVToZero(a) a.s0=ZERO;a.s1=ZERO;a.s2=ZERO;a.s3=ZERO;a.s4=ZERO;a.s5=ZERO;a.s6=ZERO;\
  a.s7=ZERO;a.s8=ZERO;a.s9=ZERO;a.sA=ZERO;a.sB=ZERO;a.sC=ZERO;a.sD=ZERO;a.sE=ZERO;a.sF=ZERO
#endif

#if VEC_SIZE == 1
  #define RealVToReal(a) 
#elif VEC_SIZE == 2
  #define RealVToReal(a) a.s0=a.s0+a.s1
#elif VEC_SIZE == 4
  #define RealVToReal(a) a.s0=a.s0+a.s1+a.s2+a.s3
#elif VEC_SIZE == 8
  #define RealVToReal(a) a.s0=a.s0+a.s1+a.s2+a.s3+a.s4+a.s5+a.s6+a.s7
#elif VEC_SIZE == 16
  #define RealVToReal(a) a.s0=a.s0+a.s1+a.s2+a.s3+a.s4+a.s5+a.s6+a.s7+a.s8+a.s9+a.sA+a.sB+a.sC+a.sD+\
  a.sE+a.sF
#endif


#if VEC_SIZE == 1
  #define MultiplyAddVectorVector(c,a,b) c=a*b
#elif VEC_SIZE == 2
  #define MultiplyAddVectorVector(c,a,b) c.x=a.x*b.x;c.y=a.y*b.y
#elif VEC_SIZE == 4
  #define MultiplyAddVectorVector(c,a,b) c.x=a.x*b.x;c.y=a.y*b.y;c.z=a.z*b.z;c.w=a.w*b.w
#elif VEC_SIZE == 8
  #define MultiplyAddVectorVector(c,a,b) c.x=a.x*b.x;c.y=a.y*b.y;c.z=a.z*b.z;c.w=a.w*b.w;c.s4=a.s4*b.s4;\
  c.s5=a.s5*b.s5;c.s6=a.s6*b.s6;c.s7=a.s7*b.s7
#elif VEC_SIZE == 16
  #define MultiplyAddVectorVector(c,a,b) c.x=a.x*b.x;c.y=a.y*b.y;c.z=a.z*b.z;c.w=a.w*b.w;c.s4=a.s4*b.s4;\
  c.s5=a.s5*b.s5;c.s6=a.s6*b.s6;c.s7=a.s7*b.s7;c.s8=a.s8*b.s8;c.s9=a.s9*b.s9;c.sA=a.sA*b.sA;c.sB=a.sB*b.sB;\
  c.sC=a.sC*b.sC;c.sD=a.sD*b.sD;c.sE=a.sE*b.sE;c.sF=a.sF*b.sF
#endif

// =================================================================================================

#if RELAX_WORKGROUP_SIZE == 1
  __kernel
#else
  __kernel __attribute__((reqd_work_group_size(WGS1_JJ, 1, 1)))
#endif
void Xdot_JJ(const int n,
          const __global real* restrict xgm, const int x_offset, const int x_inc,
          const __global real* restrict ygm, const int y_offset, const int y_inc,
          __global real* output, const int do_conjugate) {
  __local real lm[WGS1_JJ];
  const int lid = get_local_id(0);
  const int wgid = get_group_id(0);
  const int num_groups = get_num_groups(0);

#ifdef SMALLER_N  
  // Performs multiplication and the first steps of the reduction
  real acc;
  SetToZero(acc);
  int id = wgid*WGS1_JJ + lid;
  const int steps =  WGS1_JJ*num_groups;
  while (id < n) {
    real x = xgm[id*x_inc + x_offset];
    real y = ygm[id*y_inc + y_offset];
    if (do_conjugate) { COMPLEX_CONJUGATE(x); }
    MultiplyAdd(acc, x, y);
    id += steps;
  }
  lm[lid] = acc;
  barrier(CLK_LOCAL_MEM_FENCE);

  // Performs reduction in local memory
  if(lid < 64) { Add(lm[lid], lm[lid], lm[lid+64]); }
  barrier(CLK_LOCAL_MEM_FENCE);
  if(lid < 32) lm[lid] += lm[lid + 32];
  if(lid < 16) lm[lid] += lm[lid + 16];
  if(lid < 8)  lm[lid] += lm[lid + 8];
  if(lid < 4)  lm[lid] += lm[lid + 4];
  if(lid < 2)  lm[lid] += lm[lid + 2];
  if(lid == 0) lm[lid] += lm[lid + 1];
#else 
  realV acc;
  SetRealVToZero(acc); 
  const int steps1 = WGS1_JJ * num_groups * VEC_SIZE;
  const int n_loops = n / VEC_SIZE * VEC_SIZE;  
  int id = (wgid*WGS1_JJ + lid)*VEC_SIZE;
  while(id < n_loops) {
    realV x = *((realV*)(&xgm[id + x_offset]));
    realV y = *((realV*)(&ygm[id + y_offset]));
    MultiplyAddVectorVector(acc, x, y);
    id += steps1;
  }
  RealVToReal(acc);
  lm[lid]= (VEC_SIZE == 1? acc:acc.s0);
  barrier(CLK_LOCAL_MEM_FENCE);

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

  if(lid < 256) { Add(lm[lid], lm[lid], lm[lid+256]); }
  barrier(CLK_LOCAL_MEM_FENCE);  
  if(lid < 128) { Add(lm[lid], lm[lid], lm[lid+128]); }
  barrier(CLK_LOCAL_MEM_FENCE);
  if(lid < 64) { Add(lm[lid], lm[lid], lm[lid+64]); }
  barrier(CLK_LOCAL_MEM_FENCE);
  if(lid < 32) lm[lid] += lm[lid + 32];
  if(lid < 16) lm[lid] += lm[lid + 16];
  if(lid < 8)  lm[lid] += lm[lid + 8];
  if(lid < 4)  lm[lid] += lm[lid + 4];
  if(lid < 2)  lm[lid] += lm[lid + 2];
  if(lid == 0) lm[lid] += lm[lid + 1];
#endif
  // Stores the per-workgroup result
  if (lid == 0) {
    output[wgid] = lm[0];
  }
}

// =================================================================================================

#if RELAX_WORKGROUP_SIZE == 1
  __kernel
#else
  __kernel __attribute__((reqd_work_group_size(WGS2_JJ, 1, 1)))
#endif
void XdotEpilogue_JJ(const __global real* restrict input,
                  __global real* dot, const int dot_offset) {
  __local real lm[WGS2_JJ];
  const int lid = get_local_id(0);
  // Performs the first step of the reduction while loading the data
  Add(lm[lid], input[lid], input[lid + WGS2_JJ]);
  barrier(CLK_LOCAL_MEM_FENCE);
  if(lid < 16) lm[lid] += lm[lid + 16];
  if(lid < 8)  lm[lid] += lm[lid + 8];
  if(lid < 4)  lm[lid] += lm[lid + 4];
  if(lid < 2)  lm[lid] += lm[lid + 2];
  if(lid == 0) lm[lid] += lm[lid + 1];

  // Stores the final result
  if (lid == 0) {
    dot[dot_offset] = lm[0];
  }
}

// End of the C++11 raw string literal
)"

// =================================================================================================
