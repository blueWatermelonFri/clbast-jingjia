R"(

// Parameters set by USER-DEFINE. Here they are given a basic default value in case
// this kernel file is used outside of the CLBlast library.
#ifndef WGS3
  #define WGS3 512    // The local work-group size of the Xdot_VEC8 kernel
#endif
#ifndef WGS4
  #define WGS4 32     // The local work-group size of the XdotEpilogue_WARP kernel
#endif
#ifndef WGS5
  #define WGS5 128    // The local work-group size of the Xdot_Scalar kernel
#endif

// =================================================================================================


#define SetRealVToZero8(a) SetToZero(a.s0);SetToZero(a.s1);SetToZero(a.s2);SetToZero(a.s3);\
  SetToZero(a.s4);SetToZero(a.s5);SetToZero(a.s6);SetToZero(a.s7)

#define MultiplyAddVectorVector8(c,a,b) MultiplyAdd(c.s0,a.s0,b.s0);MultiplyAdd(c.s1,a.s1,b.s1);\
  MultiplyAdd(c.s2,a.s2,b.s2);MultiplyAdd(c.s3,a.s3,b.s3);MultiplyAdd(c.s4,a.s4,b.s4);MultiplyAdd(c.s5,a.s5,b.s5);\
  MultiplyAdd(c.s6,a.s6,b.s6);MultiplyAdd(c.s7,a.s7,b.s7)

// The main reduction kernel, performing the multiplication and the majority of the sum operation
__kernel __attribute__((reqd_work_group_size(WGS3, 1, 1)))
void Xdot_VEC8(const int n,
          const __global real* restrict xgm, const int x_offset, const int x_inc,
          const __global real* restrict ygm, const int y_offset, const int y_inc,
          __global real* output, const int do_conjugate) {
  __local real lm[WGS3];
  const int lid = get_local_id(0);
  const int wgid = get_group_id(0);
  const int num_groups = get_num_groups(0);

  // Performs real8 multiplication and the first steps of the reduction
  real8 acc;
  SetRealVToZero8(acc);
  const int steps = WGS3 * num_groups * 8;
  const int n_loops = n / 8 * 8;  
  int id = (wgid*WGS3 + lid)*8;
  while(id < n_loops) {
    real8 x = *((real8*)(&xgm[id + x_offset]));
    real8 y = *((real8*)(&ygm[id + y_offset]));
    MultiplyAddVectorVector8(acc, x, y);
    id += steps;
  }
  lm[lid]=acc.s0+acc.s1+acc.s2+acc.s3+acc.s4+acc.s5+acc.s6+acc.s7;
  barrier(CLK_LOCAL_MEM_FENCE);

  // Performs LAST real multiplication
  id = n_loops + wgid*WGS3 + lid;
  if(id < n) {
    real x = xgm[id + x_offset];
    real y = ygm[id + y_offset];
    acc.s0 = x*y;
    Add(lm[lid], lm[lid], acc.s0);
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Performs reduction in local memory
  if(lid < 256) Add(lm[lid], lm[lid], lm[lid + 256]);
  barrier(CLK_LOCAL_MEM_FENCE);
  if(lid < 128) Add(lm[lid], lm[lid], lm[lid + 128]);
  barrier(CLK_LOCAL_MEM_FENCE);
  if(lid < 64) Add(lm[lid], lm[lid], lm[lid + 64]);
  barrier(CLK_LOCAL_MEM_FENCE);
  // Performs reduction in local memory with one warp;
  if(lid < 32) Add(lm[lid], lm[lid], lm[lid + 32]);
  if(lid < 16) Add(lm[lid], lm[lid], lm[lid + 16]);
  if(lid < 8)  Add(lm[lid], lm[lid], lm[lid + 8]);
  if(lid < 4)  Add(lm[lid], lm[lid], lm[lid + 4]);
  if(lid < 2)  Add(lm[lid], lm[lid], lm[lid + 2]);
  if(lid == 0) Add(lm[lid], lm[lid], lm[lid + 1]);  

  // Stores the per-workgroup result
  if (lid == 0) {
    output[wgid] = lm[0];
  }
}

// =================================================================================================

// The epilogue reduction kernel, performing the final bit of the sum operation. This kernel has to
// be launched with a single workgroup only.
__kernel __attribute__((reqd_work_group_size(WGS4, 1, 1)))
void XdotEpilogue_WARP(const __global real* restrict input,
                  __global real* dot, const int dot_offset) {
  __local real lm[WGS4];
  const int lid = get_local_id(0);
  // Performs the first step of the reduction while loading the data
  Add(lm[lid], input[lid], input[lid + WGS4]);
  barrier(CLK_LOCAL_MEM_FENCE);

  // Performs reduction in local memory with one warp;
  if(lid < 16) Add(lm[lid], lm[lid], lm[lid + 16]);
  if(lid < 8)  Add(lm[lid], lm[lid], lm[lid + 8]);
  if(lid < 4)  Add(lm[lid], lm[lid], lm[lid + 4]);
  if(lid < 2)  Add(lm[lid], lm[lid], lm[lid + 2]);
  if(lid == 0) Add(lm[lid], lm[lid], lm[lid + 1]);  

  // Stores the final result
  if (lid == 0) {
    dot[dot_offset] = lm[0];
  }
}

// =================================================================================================

// The main reduction kernel, performing the multiplication and the majority of the sum operation
__kernel __attribute__((reqd_work_group_size(WGS5, 1, 1)))
void Xdot_Scalar(const int n,
          const __global real* restrict xgm, const int x_offset, const int x_inc,
          const __global real* restrict ygm, const int y_offset, const int y_inc,
          __global real* output, const int do_conjugate) {
  __local real lm[WGS5];
  const int lid = get_local_id(0);
  const int wgid = get_group_id(0);
  const int num_groups = get_num_groups(0);

 // Performs multiplication and the first steps of the reduction
  real acc;
  SetToZero(acc);
  int id = wgid*WGS5 + lid;
  const int steps =  WGS5*num_groups;
  while (id < n) {
    real x = xgm[id*x_inc + x_offset];
    real y = ygm[id*y_inc + y_offset];
    MultiplyAdd(acc, x, y);
    id += steps;
  }
  lm[lid] = acc;
  barrier(CLK_LOCAL_MEM_FENCE);
  
  // Performs reduction in local memory
  if(lid < 64) Add(lm[lid], lm[lid], lm[lid + 64]);
  barrier(CLK_LOCAL_MEM_FENCE);
  // Performs reduction in local memory with one warp;
  if(lid < 32) Add(lm[lid], lm[lid], lm[lid + 32]);
  if(lid < 16) Add(lm[lid], lm[lid], lm[lid + 16]);
  if(lid < 8)  Add(lm[lid], lm[lid], lm[lid + 8]);
  if(lid < 4)  Add(lm[lid], lm[lid], lm[lid + 4]);
  if(lid < 2)  Add(lm[lid], lm[lid], lm[lid + 2]);
  if(lid == 0) Add(lm[lid], lm[lid], lm[lid + 1]);

  
  // Stores the per-workgroup result
  if (lid == 0) {
    output[wgid] = lm[0];
  }
}

// =================================================================================================

#if PRECISION == 16
  #define SetRealVToZero16(a) SetToZero(a.s0);SetToZero(a.s1);SetToZero(a.s2);SetToZero(a.s3);\
    SetToZero(a.s4);SetToZero(a.s5);SetToZero(a.s6);SetToZero(a.s7);SetToZero(a.s8);SetToZero(a.s9);\
    SetToZero(a.sA);SetToZero(a.sB);SetToZero(a.sC);SetToZero(a.sD);SetToZero(a.sE);SetToZero(a.sF)
  #define MultiplyAddVectorVector16(c,a,b) MultiplyAdd(c.s0,a.s0,b.s0);MultiplyAdd(c.s1,a.s1,b.s1);\
    MultiplyAdd(c.s2,a.s2,b.s2);MultiplyAdd(c.s3,a.s3,b.s3);MultiplyAdd(c.s4,a.s4,b.s4);MultiplyAdd(c.s5,a.s5,b.s5);\
    MultiplyAdd(c.s6,a.s6,b.s6);MultiplyAdd(c.s7,a.s7,b.s7);MultiplyAdd(c.s8,a.s8,b.s8);\
    MultiplyAdd(c.s9,a.s9,b.s9);MultiplyAdd(c.sA,a.sA,b.sA);MultiplyAdd(c.sB,a.sB,b.sB);\
    MultiplyAdd(c.sC,a.sC,b.sC);MultiplyAdd(c.sD,a.sD,b.sD);MultiplyAdd(c.sE,a.sE,b.sE);MultiplyAdd(c.sF,a.sF,b.sF)
  #define RealVToReal16(a) Add(a.s0,a.s0,a.s1);Add(a.s0,a.s0,a.s2);Add(a.s0,a.s0,a.s3);\
    Add(a.s0,a.s0,a.s4);Add(a.s0,a.s0,a.s5);Add(a.s0,a.s0,a.s6);Add(a.s0,a.s0,a.s7);Add(a.s0,a.s0,a.s8);\
    Add(a.s0,a.s0,a.s9);Add(a.s0,a.s0,a.sA);Add(a.s0,a.s0,a.sB);Add(a.s0,a.s0,a.sC);Add(a.s0,a.s0,a.sD);\
    Add(a.s0,a.s0,a.sE);Add(a.s0,a.s0,a.sF)

  #ifndef WGS6
    #define WGS6 256    // The local work-group size of the Xdot_HALF_VEC16 kernel
  #endif

  // kernel used for FP16 multiplication & first reduction (FP16 ==> float).
  __kernel __attribute__((reqd_work_group_size(WGS6, 1, 1)))
  void Xdot_HALF_VEC16(const int n,
            const __global real* restrict xgm, const int x_offset, const int x_inc,
            const __global real* restrict ygm, const int y_offset, const int y_inc,
            __global real* output, const int do_conjugate) {
    __local float lm[WGS6];
    const int lid = get_local_id(0);
    const int wgid = get_group_id(0);
    const int num_groups = get_num_groups(0);

    // Performs float16 multiplication and the first steps of the reduction
    float16 acc;
    SetRealVToZero16(acc);
    const int steps = WGS6 * num_groups * 16;
    const int n_loops = n / 16 * 16;  
    int id = (wgid*WGS6 + lid)*16;
    while(id < n_loops) {
      float16 x = vload_half16((id + x_offset)/16, xgm);
      float16 y = vload_half16((id + y_offset)/16, ygm);
      MultiplyAddVectorVector16(acc, x, y);
      id += steps;
    }
    RealVToReal16(acc);
    lm[lid] = acc.s0;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Performs LAST real multiplication
    id = n_loops + wgid*WGS6 + lid;
    if(id < n) {
      float x = vload_half(id + x_offset, xgm);
      float y = vload_half(id + y_offset, ygm);
      Multiply(acc.s0,x,y);
      Add(lm[lid], lm[lid], acc.s0);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Performs reduction in local memory
    if(lid < 128) Add(lm[lid], lm[lid], lm[lid + 128]);
    barrier(CLK_LOCAL_MEM_FENCE);
    if(lid < 64) Add(lm[lid], lm[lid], lm[lid + 64]);
    barrier(CLK_LOCAL_MEM_FENCE);
    // Performs reduction in local memory with one warp;
    if(lid < 32) Add(lm[lid], lm[lid], lm[lid + 32]);
    if(lid < 16) Add(lm[lid], lm[lid], lm[lid + 16]);
    if(lid < 8)  Add(lm[lid], lm[lid], lm[lid + 8]);
    if(lid < 4)  Add(lm[lid], lm[lid], lm[lid + 4]);
    if(lid < 2)  Add(lm[lid], lm[lid], lm[lid + 2]);
    if(lid == 0) Add(lm[lid], lm[lid], lm[lid + 1]);
    
    // Stores the per-workgroup result
    if (lid == 0) {
      vstore_half(lm[0], wgid, output);
    }
  }
#endif
// =================================================================================================

#if PRECISION == 3232
  #ifndef WGS7
    #define WGS7 512    // The local work-group size of the Xdot_VEC4 kernel
  #endif
  #define SetRealVToZero4(a) SetToZero(a.x);SetToZero(a.y);SetToZero(a.z);SetToZero(a.w)
  #define MultiplyAddVectorVector4(c,a,b) MultiplyAdd(c.x,a.x,b.x);MultiplyAdd(c.y,a.y,b.y);\
    MultiplyAdd(c.z,a.z,b.z);MultiplyAdd(c.w,a.w,b.w)
  #define RealVToReal4(a) Add(a.x,a.x,a.y);Add(a.x,a.x,a.z);Add(a.x,a.x,a.w)
  #define COMPLEX_CONJUGATE_VEC4(c) COMPLEX_CONJUGATE(c.x);COMPLEX_CONJUGATE(c.y);\
    COMPLEX_CONJUGATE(c.z);COMPLEX_CONJUGATE(c.w)

  // kernel used for complex multiplication & first reduction。
  __kernel __attribute__((reqd_work_group_size(WGS7, 1, 1)))
  void Xdot_VEC4(const int n,
            const __global real* restrict xgm, const int x_offset, const int x_inc,
            const __global real* restrict ygm, const int y_offset, const int y_inc,
            __global real* output, const int do_conjugate) {
    __local real lm[WGS7];
    const int lid = get_local_id(0);
    const int wgid = get_group_id(0);
    const int num_groups = get_num_groups(0);

    // Performs complex4 multiplication and the first steps of the reduction
    real4 acc;
    SetRealVToZero4(acc);
    const int steps = WGS7 * num_groups * 4;
    const int n_loops = n / 4 * 4;  
    int id = (wgid*WGS7 + lid)*4;
    while(id < n_loops) {
      real4 x = *((real4*)(&xgm[id + x_offset]));
      real4 y = *((real4*)(&ygm[id + y_offset]));
      if(do_conjugate) { COMPLEX_CONJUGATE_VEC4(x);}
      MultiplyAddVectorVector4(acc, x, y);
      id += steps;
    }
    RealVToReal4(acc);
    lm[lid] = acc.x;//must be .x not .s0;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Performs LAST real multiplication
    id = n_loops + wgid*WGS7 + lid;
    if(id < n) {
      real x = xgm[id + x_offset];
      real y = ygm[id + y_offset];
      if(do_conjugate) {COMPLEX_CONJUGATE(x);}
      Multiply(acc.x, x, y);
      Add(lm[lid], lm[lid], acc.x);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Performs reduction in local memory
    if(lid < 256) Add(lm[lid], lm[lid], lm[lid + 256]);
    barrier(CLK_LOCAL_MEM_FENCE);
    if(lid < 128) Add(lm[lid], lm[lid], lm[lid + 128]);
    barrier(CLK_LOCAL_MEM_FENCE);
    if(lid < 64) Add(lm[lid], lm[lid], lm[lid + 64]);
    barrier(CLK_LOCAL_MEM_FENCE);
    // Performs reduction in local memory with one warp;
    if(lid < 32) Add(lm[lid], lm[lid], lm[lid + 32]);
    if(lid < 16) Add(lm[lid], lm[lid], lm[lid + 16]);
    if(lid < 8)  Add(lm[lid], lm[lid], lm[lid + 8]);
    if(lid < 4)  Add(lm[lid], lm[lid], lm[lid + 4]);
    if(lid < 2)  Add(lm[lid], lm[lid], lm[lid + 2]);
    if(lid == 0) Add(lm[lid], lm[lid], lm[lid + 1]);  

    // Stores the per-workgroup result
    if (lid == 0) {
      output[wgid] = lm[0];
    }
  }
#endif
// End of the C++11 raw string literal
)"

// =================================================================================================
