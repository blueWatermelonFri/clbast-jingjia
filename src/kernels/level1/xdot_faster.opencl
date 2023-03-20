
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

#define MultiplyAddVectorVector(c,a,b) c.x=a.x*b.x;c.y=a.y*b.y;c.z=a.z*b.z;c.w=a.w*b.w;c.s4=a.s4*b.s4;\
c.s5=a.s5*b.s5;c.s6=a.s6*b.s6;c.s7=a.s7*b.s7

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
  const int steps = WGS3 * num_groups * 8;
  const int n_loops = n / 8 * 8;  
  int id = (wgid*WGS3 + lid)*8;
  while(id < n_loops) {
    real8 x = *((real8*)(&xgm[id + x_offset]));
    real8 y = *((real8*)(&ygm[id + y_offset]));
    MultiplyAddVectorVector(acc, x, y);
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
  if(lid < 256) { Add(lm[lid], lm[lid], lm[lid+256]); }
  barrier(CLK_LOCAL_MEM_FENCE);  
  if(lid < 128) { Add(lm[lid], lm[lid], lm[lid+128]); }
  barrier(CLK_LOCAL_MEM_FENCE);
  if(lid < 64) { Add(lm[lid], lm[lid], lm[lid+64]); }
  barrier(CLK_LOCAL_MEM_FENCE);
  // Performs reduction in local memory with one warp;
  if(lid < 32) lm[lid] += lm[lid + 32];
  if(lid < 16) lm[lid] += lm[lid + 16];
  if(lid < 8)  lm[lid] += lm[lid + 8];
  if(lid < 4)  lm[lid] += lm[lid + 4];
  if(lid < 2)  lm[lid] += lm[lid + 2];
  if(lid == 0) lm[lid] += lm[lid + 1];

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
  if(lid < 64) { Add(lm[lid], lm[lid], lm[lid+64]); }
  barrier(CLK_LOCAL_MEM_FENCE);
  if(lid < 32) lm[lid] += lm[lid + 32];
  if(lid < 16) lm[lid] += lm[lid + 16];
  if(lid < 8)  lm[lid] += lm[lid + 8];
  if(lid < 4)  lm[lid] += lm[lid + 4];
  if(lid < 2)  lm[lid] += lm[lid + 2];
  if(lid == 0) lm[lid] += lm[lid + 1];
  
  // Stores the per-workgroup result
  if (lid == 0) {
    output[wgid] = lm[0];
  }
}

// End of the C++11 raw string literal
)"

// =================================================================================================
