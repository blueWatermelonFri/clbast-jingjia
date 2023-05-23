R"(
#if PRECISION == 32
  
  #define WGS3 512    // The local work-group size of the Xdot_VEC8 kernel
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
      real8 x = *((__global real8*)(&xgm[id + x_offset]));
      real8 y = *((__global real8*)(&ygm[id + y_offset]));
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
    // Performs reduction in local memory with one warp;
    if(lid < 64) Add(lm[lid], lm[lid], lm[lid + 64]);
    if(lid < 32) Add(lm[lid], lm[lid], lm[lid + 32]);
    if(lid < 16) Add(lm[lid], lm[lid], lm[lid + 16]);
    if(lid < 8)  Add(lm[lid], lm[lid], lm[lid + 8]);
    if(lid < 4)  Add(lm[lid], lm[lid], lm[lid + 4]);
    if(lid < 2)  Add(lm[lid], lm[lid], lm[lid + 2]);

    // Stores the per-workgroup result
    if (lid == 0) {
      Add(lm[0], lm[0], lm[1]);
      output[wgid] = lm[0];
    }
  }
#endif

// =================================================================================================

// The epilogue reduction kernel, performing the final bit of the sum operation. This kernel has to
// be launched with a single workgroup only. WGS4 must == 32;
#define WGS4 32     // The local work-group size of the XdotEpilogue_WARP kernel
__kernel __attribute__((reqd_work_group_size(WGS4, 1, 1)))
void XdotEpilogue_WARP(const __global real* restrict input,
                  __global real* dot, const int dot_offset) {
  __local real lm[WGS4];
  const int lid = get_local_id(0);

  // Performs the first step of the reduction while loading the data
  Add(lm[lid], input[lid], input[lid + WGS4]);

  // Performs reduction in local memory with one warp;
  if(lid < 16) Add(lm[lid], lm[lid], lm[lid + 16]);
  if(lid < 8)  Add(lm[lid], lm[lid], lm[lid + 8]);
  if(lid < 4)  Add(lm[lid], lm[lid], lm[lid + 4]);
  if(lid < 2)  Add(lm[lid], lm[lid], lm[lid + 2]);

  // Stores the final result
  if (lid == 0) {
    Add(lm[0], lm[0], lm[1]);
    dot[dot_offset] = lm[0];
  }
}

// =================================================================================================

#define WGS5 128    // The local work-group size of the Xdot_Scalar kernel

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
  
  // Performs reduction in local memory with one warp;
  if(lid < 64) Add(lm[lid], lm[lid], lm[lid + 64]);
  if(lid < 32) Add(lm[lid], lm[lid], lm[lid + 32]);
  if(lid < 16) Add(lm[lid], lm[lid], lm[lid + 16]);
  if(lid < 8)  Add(lm[lid], lm[lid], lm[lid + 8]);
  if(lid < 4)  Add(lm[lid], lm[lid], lm[lid + 4]);
  if(lid < 2)  Add(lm[lid], lm[lid], lm[lid + 2]);
  
  // Stores the per-workgroup result
  if (lid == 0) {
    Add(lm[0], lm[0], lm[1]);
    output[wgid] = lm[0];
  }
}

// =================================================================================================

#if PRECISION == 16
  
  #define WGS6 256    // The local work-group size of the Xdot_HALF_VEC16 kernel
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
    // Performs reduction in local memory with one warp;
    if(lid < 64) Add(lm[lid], lm[lid], lm[lid + 64]);
    if(lid < 32) Add(lm[lid], lm[lid], lm[lid + 32]);
    if(lid < 16) Add(lm[lid], lm[lid], lm[lid + 16]);
    if(lid < 8)  Add(lm[lid], lm[lid], lm[lid + 8]);
    if(lid < 4)  Add(lm[lid], lm[lid], lm[lid + 4]);
    if(lid < 2)  Add(lm[lid], lm[lid], lm[lid + 2]);
    
    // Stores the per-workgroup result
    if (lid == 0) {
      Add(lm[0], lm[0], lm[1]);
      vstore_half(lm[0], wgid, output);
    }
  }
#endif
// =================================================================================================

#if PRECISION == 3232

  #define WGS7 512    // The local work-group size of the Xdot_VEC4 kernel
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
      real4 x = *((__global real4*)(&xgm[id + x_offset]));
      real4 y = *((__global real4*)(&ygm[id + y_offset]));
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
    // Performs reduction in local memory with one warp;
    if(lid < 64) Add(lm[lid], lm[lid], lm[lid + 64]);
    if(lid < 32) Add(lm[lid], lm[lid], lm[lid + 32]);
    if(lid < 16) Add(lm[lid], lm[lid], lm[lid + 16]);
    if(lid < 8)  Add(lm[lid], lm[lid], lm[lid + 8]);
    if(lid < 4)  Add(lm[lid], lm[lid], lm[lid + 4]);
    if(lid < 2)  Add(lm[lid], lm[lid], lm[lid + 2]);  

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
