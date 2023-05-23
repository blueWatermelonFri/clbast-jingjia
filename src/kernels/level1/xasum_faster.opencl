R"(
#if PRECISION == 32

  #define WGS3 512    // The local work-group size of the Xasum_VEC8 kernel
  // The main reduction kernel, performing the multiplication and the majority of the sum operation
  __kernel __attribute__((reqd_work_group_size(WGS3, 1, 1)))
  void Xasum_VEC8(const int n,
            const __global real* restrict xgm, const int x_offset, const int x_inc,
            __global real* output) {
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
      #if defined(ROUTINE_SUM)
      #else
          VECTOR_AbsoluteValue8(x);
      #endif
      VECTORADD8(acc, acc, x);
      id += steps;
    }
    lm[lid]=acc.s0+acc.s1+acc.s2+acc.s3+acc.s4+acc.s5+acc.s6+acc.s7;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Performs LAST real multiplication
    id = n_loops + wgid*WGS3 + lid;
    if(id < n) {
      real x = xgm[id + x_offset];
      #if defined(ROUTINE_SUM)
      #else
          AbsoluteValue(x);
      #endif
      Add(lm[lid], lm[lid], x);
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
#define WGS4 32     // The local work-group size of the XasumEpilogue_WARP kernel
__kernel __attribute__((reqd_work_group_size(WGS4, 1, 1)))
void XasumEpilogue_WARP(const __global real* restrict input,
                  __global real* asum, const int asum_offset) {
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
    Add(lm[lid], lm[lid], lm[lid + 1]);  
    #if (PRECISION == 3232 || PRECISION == 6464) && defined(ROUTINE_ASUM)
      asum[asum_offset].x = lm[0].x + lm[0].y; // the result is a non-complex number
    #else
      asum[asum_offset] = lm[0];
    #endif
  }
}

// =================================================================================================

#if PRECISION == 16

  #define WGS6 256    // The local work-group size of the Xasum_VEC16 kernel
  // kernel used for FP16 multiplication & first reduction (FP16 ==> float).
  __kernel __attribute__((reqd_work_group_size(WGS6, 1, 1)))
  void Xasum_VEC16(const int n,
            const __global real* restrict xgm, const int x_offset, const int x_inc,
            __global real* output) {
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
      float16 x = vload_half16((id+x_offset)/16, xgm);
      #if defined(ROUTINE_SUM)
      #else
        VECTOR_AbsoluteValue16(x);
      #endif
      VECTORADD16(acc, acc, x);
      id += steps;
    }
    RealVToReal16(acc);
    lm[lid] = acc.s0;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Performs LAST real multiplication
    id = n_loops + wgid*WGS6 + lid;
    if(id < n) {
      float x = vload_half(id + x_offset, xgm);
      #if defined(ROUTINE_SUM)
      #else
        AbsoluteValue(x);
      #endif
      Add(lm[lid], lm[lid], x);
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

  #define WGS7 512    // The local work-group size of the Xasum_VEC4 kernel
  // kernel used for complex multiplication & first reduction。
  __kernel __attribute__((reqd_work_group_size(WGS7, 1, 1)))
  void Xasum_VEC4(const int n,
            const __global real* restrict xgm, const int x_offset, const int x_inc,
            __global real* output) {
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
      #if defined(ROUTINE_SUM)
      #else
        VECTOR_AbsoluteValue4(x);
      #endif
      VECTORADD4(acc, acc, x);
      id += steps;
    }
    RealVToReal4(acc);
    lm[lid] = acc.x;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Performs LAST real multiplication
    id = n_loops + wgid*WGS7 + lid;
    if(id < n) {
      real x = xgm[id + x_offset];
      #if defined(ROUTINE_SUM)
      #else
        AbsoluteValue(x);
      #endif
      Add(lm[lid], lm[lid], x);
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