R"(

#if PRECISION == 3232 || PRECISION == 6464
  #if defined(ROUTINE_MAX)
    #define MaxPos(max,imax,v,idx) max<v.x?max=v.x,imax=idx:true
  #elif defined(ROUTINE_MIN)
    #define MaxPos(max,imax,v,idx) v.x=-v.x;max<v.x?max=v.x,imax=idx:true
  #elif defined(ROUTINE_AMAX)
    #define MaxPos(max,imax,v,idx) v.x=fabs(v.x);max<v.x?max=v.x,imax=idx:true
  #elif defined(ROUTINE_AMIN)
    #define MaxPos(max,imax,v,idx) v.x=-fabs(v.x);max<v.x?max=v.x,imax=idx:true
  #endif
#else
  #if defined(ROUTINE_MAX)
    #define MaxPos(max,imax,v,idx) max<v?max=v,imax=idx:true
  #elif defined(ROUTINE_MIN)
    #define MaxPos(max,imax,v,idx) v=-v;max<v?max=v,imax=idx:true
  #elif defined(ROUTINE_AMAX)
    #define MaxPos(max,imax,v,idx) v=fabs(v);max<v?max=v,imax=idx:true
  #elif defined(ROUTINE_AMIN)
    #define MaxPos(max,imax,v,idx) v=-fabs(v);max<v?max=v,imax=idx:true
  #endif
#endif

//singlereal v1,v2; unsigned int idx1, idx2;
#define CmpIdx(v1,v2,idx1,idx2) v1<v2?v1=v2,idx1=idx2:true


#if PRECISION == 3232 || PRECISION == 32
  #define RealVMax(max,imax,vec,idx) MaxPos(max,imax,vec.s0,idx);MaxPos(max,imax,vec.s1,idx+1);\
    MaxPos(max,imax,vec.s2,idx+2);MaxPos(max,imax,vec.s3,idx+3);MaxPos(max,imax,vec.s4,idx+4);\
    MaxPos(max,imax,vec.s5,idx+5);MaxPos(max,imax,vec.s6,idx+6);MaxPos(max,imax,vec.s7,idx+7)

  #if PRECISION == 3232
    #define WGS3 256    // amax-float2 use WGS=256; 
  #else
    #define WGS3 512    // amax-float use WGS=512;
  #endif

__kernel __attribute__((reqd_work_group_size(WGS3, 1, 1)))
void Xamax_VEC8(const int n,
          const __global real* restrict xgm, const int x_offset, const int x_inc,
          __global singlereal* maxgm, __global unsigned int* imaxgm) {
  __local singlereal lm[WGS3];
  __local unsigned int ilm[WGS3]; 
  const int lid = get_local_id(0);
  const int wgid = get_group_id(0);
  const int num_groups = get_num_groups(0);

  // Performs loading and the first steps of the reduction
  #if defined(ROUTINE_MAX) || defined(ROUTINE_MIN) || defined(ROUTINE_AMIN)
    singlereal max = SMALLEST;
  #else
    singlereal max = ZERO;
  #endif
  unsigned int imax = 0;
  const int steps = WGS3 * num_groups * 8;
  const int n_loops = n / 8 * 8;  
  int id = (wgid*WGS3 + lid)*8;
  while(id < n_loops) {
    real8 x = *((__global real8*)(&xgm[id + x_offset]));
    singlereal max1 = max;
    unsigned int imax1 = 0;
    RealVMax(max1, imax1, x, 0);
    imax1 += id + x_offset;
    CmpIdx(max, max1, imax, imax1);
    id += steps;
  }
  lm[lid] = max;
  ilm[lid] = imax;
  barrier(CLK_LOCAL_MEM_FENCE);

  // Performs LAST real multiplication
  id = n_loops + wgid*WGS3 + lid;
  if(id < n) {
    #if PRECISION == 3232
      singlereal x = xgm[id + x_offset].x;
    #else
      singlereal x = xgm[id + x_offset];
    #endif
    CmpIdx(lm[lid], x, ilm[lid], (id+x_offset));
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Performs reduction in local memory
  if(WGS3 >= 512) {
    if(lid < 256) CmpIdx(lm[lid], lm[lid+256], ilm[lid], ilm[lid+256]);
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if(lid < 128) CmpIdx(lm[lid], lm[lid+128], ilm[lid], ilm[lid+128]);
  barrier(CLK_LOCAL_MEM_FENCE);

  // Performs reduction in local memory with one warp;
  if(lid < 64) CmpIdx(lm[lid], lm[lid+64], ilm[lid], ilm[lid+64]);
  if(lid < 32) CmpIdx(lm[lid], lm[lid+32], ilm[lid], ilm[lid+32]);
  if(lid < 16) CmpIdx(lm[lid], lm[lid+16], ilm[lid], ilm[lid+16]);
  if(lid < 8)  CmpIdx(lm[lid], lm[lid+8], ilm[lid], ilm[lid+8]);
  if(lid < 4)  CmpIdx(lm[lid], lm[lid+4], ilm[lid], ilm[lid+4]);
  if(lid < 2)  CmpIdx(lm[lid], lm[lid+2], ilm[lid], ilm[lid+2]);

  // Stores the per-workgroup result
  if (lid == 0) {
    CmpIdx(lm[0], lm[1], ilm[0], ilm[1]);
    maxgm[wgid] = lm[0];
    imaxgm[wgid] = ilm[0];
  }
}
#endif

// =================================================================================================

// The epilogue reduction kernel, performing the final bit of the sum operation. This kernel has to
// be launched with a single workgroup only.
// WGS4 must == 32;
#define WGS4 32     // The local work-group size of the XasumEpilogue_WARP kernel
__kernel __attribute__((reqd_work_group_size(WGS4, 1, 1)))
void XamaxEpilogue_WARP(
    const __global singlereal* restrict maxgm,
    const __global unsigned int* restrict imaxgm,
    __global unsigned int* imax, const int imax_offset, const int x_inc) {
  __local singlereal lm[WGS4];
  __local unsigned int ilm[WGS4];
  const int lid = get_local_id(0);

  // Performs the first step of the reduction while loading the data
  singlereal a1 = maxgm[lid];
  singlereal a2 = maxgm[lid + WGS4];
  unsigned int idx1 = imaxgm[lid];
  unsigned int idx2 = imaxgm[lid + WGS4];
  if (a1 >= a2) {
    if((a1 == a2) && (idx1 > idx2)) {
      lm[lid] = a2;
      ilm[lid] = idx2;
    } else {
      lm[lid] = a1;
      ilm[lid] = idx1;
    }
  } else {
    lm[lid] = a2;
    ilm[lid] = idx2;
  }
  // #define CmpIdx(v1,v2,idx1,idx2) v1<v2?v1=v2,idx1=idx2:true
  // Performs reduction in local memory with one warp;
  if(lid < 16) { //CmpIdx(lm[lid], lm[lid+16], ilm[lid], ilm[lid+16]);
    a1 = lm[lid];
    idx1 = ilm[lid];
    a2 = lm[lid+16];
    idx2 = ilm[lid+16];
    if (a2 > a1) {
      lm[lid] = a2;
      ilm[lid] = idx2;
    } else if(a2 == a1) {
      if (idx2 < idx1) {
        lm[lid] = a2;
        ilm[lid] = idx2;
      }
    }
  }
  if(lid < 8)  { //CmpIdx(lm[lid], lm[lid+8], ilm[lid], ilm[lid+8]);
    a1 = lm[lid];
    idx1 = ilm[lid];
    a2 = lm[lid+8];
    idx2 = ilm[lid+8];
    if (a2 > a1) {
      lm[lid] = a2;
      ilm[lid] = idx2;
    } else if(a2 == a1) {
      if (idx2 < idx1) {
        lm[lid] = a2;
        ilm[lid] = idx2;
      }
    }
  }
  if(lid < 4)  { //CmpIdx(lm[lid], lm[lid+4], ilm[lid], ilm[lid+4]);
    a1 = lm[lid];
    idx1 = ilm[lid];
    a2 = lm[lid+4];
    idx2 = ilm[lid+4];
    if (a2 > a1) {
      lm[lid] = a2;
      ilm[lid] = idx2;
    } else if(a2 == a1) {
      if (idx2 < idx1) {
        lm[lid] = a2;
        ilm[lid] = idx2;
      }
    }
  }
  if(lid < 2)  { //CmpIdx(lm[lid], lm[lid+2], ilm[lid], ilm[lid+2]);
    a1 = lm[lid];
    idx1 = ilm[lid];
    a2 = lm[lid+2];
    idx2 = ilm[lid+2];
    if (a2 > a1) {
      lm[lid] = a2;
      ilm[lid] = idx2;
    } else if(a2 == a1) {
      if (idx2 < idx1) {
        lm[lid] = a2;
        ilm[lid] = idx2;
      }
    }
  }

  // Stores the final result
  if (lid == 0) {
    CmpIdx(lm[0], lm[1], ilm[0], ilm[1]);
    a1 = lm[0];
    idx1 = ilm[0];
    a2 = lm[1];
    idx2 = ilm[1];
    if (a2 > a1) {
      // lm[0] = a2;
      ilm[0] = idx2;
    } else if(a2 == a1) {
      if (idx2 < idx1) {
        // lm[0] = a2;
        ilm[0] = idx2;
      }
    }
    imax[imax_offset] = ilm[0] / x_inc;
  }
}


// =================================================================================================

#if PRECISION == 16
  #define RealVMax(max,imax,vec,idx) MaxPos(max,imax,vec.s0,idx);MaxPos(max,imax,vec.s1,idx+1);\
    MaxPos(max,imax,vec.s2,idx+2);MaxPos(max,imax,vec.s3,idx+3);MaxPos(max,imax,vec.s4,idx+4);\
    MaxPos(max,imax,vec.s5,idx+5);MaxPos(max,imax,vec.s6,idx+6);MaxPos(max,imax,vec.s7,idx+7);\
    MaxPos(max,imax,vec.s8,idx+8);MaxPos(max,imax,vec.s9,idx+9);MaxPos(max,imax,vec.sA,idx+10);\
    MaxPos(max,imax,vec.sB,idx+11);MaxPos(max,imax,vec.sC,idx+12);MaxPos(max,imax,vec.sD,idx+13);\
    MaxPos(max,imax,vec.sE,idx+14);MaxPos(max,imax,vec.sF,idx+15)

  #define WGS6 256    // The local work-group size of the Xasum_VEC16 kernel.
  __kernel __attribute__((reqd_work_group_size(WGS6, 1, 1)))
  void Xamax_VEC16(const int n,
          const __global real* restrict xgm, const int x_offset, const int x_inc,
          __global singlereal* maxgm, __global unsigned int* imaxgm) {
    __local singlereal lm[WGS6];
    __local unsigned int ilm[WGS6];
    const int lid = get_local_id(0);
    const int wgid = get_group_id(0);
    const int num_groups = get_num_groups(0);

    // Performs loading and the first steps of the reduction
    #if defined(ROUTINE_MAX) || defined(ROUTINE_MIN) || defined(ROUTINE_AMIN)
      singlereal max = SMALLEST;
    #else
      singlereal max = ZERO;
    #endif
    unsigned int imax = 0;
    const int steps = WGS6 * num_groups * 16;
    const int n_loops = n / 16 * 16;  
    int id = (wgid*WGS6 + lid)*16;
    while (id < n_loops) {
      real16 x = *((__global real16*)(&xgm[id + x_offset]));
      singlereal max1 = max;
      unsigned int imax1 = 0;
      RealVMax(max1, imax1, x, 0);
      imax1 += id + x_offset;
      CmpIdx(max, max1, imax, imax1);
      id += steps;
    }  
    lm[lid] = max;
    ilm[lid] = imax;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Performs LAST real multiplication
    id = n_loops + wgid*WGS6 + lid;
    if(id < n) {
      singlereal x = xgm[id + x_offset];
      CmpIdx(lm[lid], x, ilm[lid], (id+x_offset));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Performs reduction in local memory
    if(lid < 128) CmpIdx(lm[lid], lm[lid+128], ilm[lid], ilm[lid+128]);
    barrier(CLK_LOCAL_MEM_FENCE);
    
    // Performs reduction in local memory with one warp;
    if(lid < 64) CmpIdx(lm[lid], lm[lid+64], ilm[lid], ilm[lid+64]);
    if(lid < 32) CmpIdx(lm[lid], lm[lid+32], ilm[lid], ilm[lid+32]);
    if(lid < 16) CmpIdx(lm[lid], lm[lid+16], ilm[lid], ilm[lid+16]);
    if(lid < 8)  CmpIdx(lm[lid], lm[lid+8], ilm[lid], ilm[lid+8]);
    if(lid < 4)  CmpIdx(lm[lid], lm[lid+4], ilm[lid], ilm[lid+4]);
    if(lid < 2)  CmpIdx(lm[lid], lm[lid+2], ilm[lid], ilm[lid+2]);
    
    // Stores the per-workgroup result
    if (lid == 0) {
      CmpIdx(lm[0], lm[1], ilm[0], ilm[1]);
      maxgm[wgid] = lm[0];
      imaxgm[wgid] = ilm[0];
    }
  }
#endif

// End of the C++11 raw string literal
)"