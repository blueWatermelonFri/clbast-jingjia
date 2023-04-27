
// =================================================================================================
// This file is part of the CLBlast project. The project is licensed under Apache Version 2.0. This
// project loosely follows the Google C++ styleguide and uses a tab-size of two spaces and a max-
// width of 100 characters per line.
//
// Author(s):
//   Cedric Nugteren <www.cedricnugteren.nl>
//
// This file contains the common functions and parameters specific for level 1 BLAS kernels.
//
// =================================================================================================

// Enables loading of this file using the C++ pre-processor's #include (C++11 standard raw string
// literal). Comment-out this line for syntax-highlighting when developing.
R"(

// =================================================================================================

// Parameters set by the tuner or by the database. Here they are given a basic default value in case
// this kernel file is used outside of the CLBlast library.
#ifndef WGS
  #define WGS 64     // The local work-group size
#endif
#ifndef WPT
  #define WPT 1      // The amount of work-per-thread
#endif
#ifndef VW
  #define VW 1       // Vector width of vectors X and Y
#endif

// =================================================================================================

// Data-widths
#if VW == 1
  typedef real realV;
#elif VW == 2
  typedef real2 realV;
#elif VW == 4
  typedef real4 realV;
#elif VW == 8
  typedef real8 realV;
#elif VW == 16
  typedef real16 realV;
#endif

// =================================================================================================

// Faster version of BLAS-1 xot-operator.
#if PRECISION == 16
  //vec_size == 16 data process for precision 16 kernel function.
  // set a to 0;
  #define SetRealVToZero16(a) SetToZero(a.s0);SetToZero(a.s1);SetToZero(a.s2);SetToZero(a.s3);\
    SetToZero(a.s4);SetToZero(a.s5);SetToZero(a.s6);SetToZero(a.s7);SetToZero(a.s8);SetToZero(a.s9);\
    SetToZero(a.sA);SetToZero(a.sB);SetToZero(a.sC);SetToZero(a.sD);SetToZero(a.sE);SetToZero(a.sF)
  
  // c.x = a.x + b.x;
  #define VECTORADD16(c,a,b) Add(c.s0,a.s0,b.s0);Add(c.s1,a.s1,b.s1);Add(c.s2,a.s2,b.s2);\
    Add(c.s3,a.s3,b.s3);Add(c.s4,a.s4,b.s4);Add(c.s5,a.s5,b.s5);Add(c.s6,a.s6,b.s6);\
    Add(c.s7,a.s7,b.s7);Add(c.s8,a.s8,b.s8);Add(c.s9,a.s9,b.s9);Add(c.sA,a.sA,b.sA);\
    Add(c.sB,a.sB,b.sB);Add(c.sC,a.sC,b.sC);Add(c.sD,a.sD,b.sD);Add(c.sE,a.sE,b.sE);\
    Add(c.sF,a.sF,b.sF)

  // x = |x|;
  #define VECTOR_AbsoluteValue16(x) AbsoluteValue(x.s0);AbsoluteValue(x.s1);\
    AbsoluteValue(x.s2);AbsoluteValue(x.s3);AbsoluteValue(x.s4);AbsoluteValue(x.s5);\
    AbsoluteValue(x.s6);AbsoluteValue(x.s7);AbsoluteValue(x.s8);AbsoluteValue(x.s9);\
    AbsoluteValue(x.sA);AbsoluteValue(x.sB);AbsoluteValue(x.sC);AbsoluteValue(x.sD);\
    AbsoluteValue(x.sE);AbsoluteValue(x.sF)
  
  // a.s0 = a.s0 + a.s1 + ... + a.sF;
  #define RealVToReal16(a) Add(a.s0,a.s0,a.s1);Add(a.s0,a.s0,a.s2);Add(a.s0,a.s0,a.s3);\
    Add(a.s0,a.s0,a.s4);Add(a.s0,a.s0,a.s5);Add(a.s0,a.s0,a.s6);Add(a.s0,a.s0,a.s7);Add(a.s0,a.s0,a.s8);\
    Add(a.s0,a.s0,a.s9);Add(a.s0,a.s0,a.sA);Add(a.s0,a.s0,a.sB);Add(a.s0,a.s0,a.sC);Add(a.s0,a.s0,a.sD);\
    Add(a.s0,a.s0,a.sE);Add(a.s0,a.s0,a.sF)

  // c.x += a.x * b.x;
  #define MultiplyAddVectorVector16(c,a,b) MultiplyAdd(c.s0,a.s0,b.s0);MultiplyAdd(c.s1,a.s1,b.s1);\
    MultiplyAdd(c.s2,a.s2,b.s2);MultiplyAdd(c.s3,a.s3,b.s3);MultiplyAdd(c.s4,a.s4,b.s4);MultiplyAdd(c.s5,a.s5,b.s5);\
    MultiplyAdd(c.s6,a.s6,b.s6);MultiplyAdd(c.s7,a.s7,b.s7);MultiplyAdd(c.s8,a.s8,b.s8);\
    MultiplyAdd(c.s9,a.s9,b.s9);MultiplyAdd(c.sA,a.sA,b.sA);MultiplyAdd(c.sB,a.sB,b.sB);\
    MultiplyAdd(c.sC,a.sC,b.sC);MultiplyAdd(c.sD,a.sD,b.sD);MultiplyAdd(c.sE,a.sE,b.sE);MultiplyAdd(c.sF,a.sF,b.sF)

#endif

#if PRECISION == 3232
  //vec_size == 4 data process for precision 3232 kernel function.
  // set a to 0;
  #define SetRealVToZero4(a) SetToZero(a.x);SetToZero(a.y);SetToZero(a.z);SetToZero(a.w)
  
  // c.x += a.x * b.x;
  #define MultiplyAddVectorVector4(c,a,b) MultiplyAdd(c.x,a.x,b.x);MultiplyAdd(c.y,a.y,b.y);\
    MultiplyAdd(c.z,a.z,b.z);MultiplyAdd(c.w,a.w,b.w)

  // a.s0 = a.s0 + a.s1 + ... + a.sF;
  #define RealVToReal4(a) Add(a.x,a.x,a.y);Add(a.x,a.x,a.z);Add(a.x,a.x,a.w)
  
  // conjugate(a+bi);
  #define COMPLEX_CONJUGATE_VEC4(c) COMPLEX_CONJUGATE(c.x);COMPLEX_CONJUGATE(c.y);\
    COMPLEX_CONJUGATE(c.z);COMPLEX_CONJUGATE(c.w)

  // c.x = a.x + b.x;
  #define VECTORADD4(c,a,b) Add(c.x,a.x,b.x);Add(c.y,a.y,b.y);Add(c.z,a.z,b.z);Add(c.w,a.w,b.w)
  
  // x = |x|;
  #define VECTOR_AbsoluteValue4(x) AbsoluteValue(x.x);AbsoluteValue(x.y);\
    AbsoluteValue(x.z);AbsoluteValue(x.w)

#endif

#if PRECISION == 32
  //vec_size == 8 data process for precision 32 kernel function.
  // set a to 0;
  #define SetRealVToZero8(a) SetToZero(a.s0);SetToZero(a.s1);SetToZero(a.s2);\
    SetToZero(a.s3);SetToZero(a.s4);SetToZero(a.s5);SetToZero(a.s6);SetToZero(a.s7)
  
  // x = |x|;
  #define VECTOR_AbsoluteValue8(x) AbsoluteValue(x.s0);AbsoluteValue(x.s1);\
    AbsoluteValue(x.s2);AbsoluteValue(x.s3);AbsoluteValue(x.s4);AbsoluteValue(x.s5);\
    AbsoluteValue(x.s6);AbsoluteValue(x.s7)

  // c.x = a.x + b.x;  
  #define VECTORADD8(c,a,b) Add(c.s0,a.s0,b.s0);Add(c.s1,a.s1,b.s1);Add(c.s2,a.s2,b.s2);\
    Add(c.s3,a.s3,b.s3);Add(c.s4,a.s4,b.s4);Add(c.s5,a.s5,b.s5);Add(c.s6,a.s6,b.s6);\
    Add(c.s7,a.s7,b.s7)

  // c.x += a.x * b.x;
  #define MultiplyAddVectorVector8(c,a,b) MultiplyAdd(c.s0,a.s0,b.s0);MultiplyAdd(c.s1,a.s1,b.s1);\
    MultiplyAdd(c.s2,a.s2,b.s2);MultiplyAdd(c.s3,a.s3,b.s3);MultiplyAdd(c.s4,a.s4,b.s4);MultiplyAdd(c.s5,a.s5,b.s5);\
    MultiplyAdd(c.s6,a.s6,b.s6);MultiplyAdd(c.s7,a.s7,b.s7)
  
  // x = |x|;
  #define VECTOR_AbsoluteValue8(x)                                               \
    AbsoluteValue(x.s0);                                                         \
    AbsoluteValue(x.s1);                                                         \
    AbsoluteValue(x.s2);                                                         \
    AbsoluteValue(x.s3);                                                         \
    AbsoluteValue(x.s4);                                                         \
    AbsoluteValue(x.s5);                                                         \
    AbsoluteValue(x.s6);                                                         \
    AbsoluteValue(x.s7)

#endif

// =================================================================================================

// The vectorized multiply function
INLINE_FUNC realV MultiplyVector(realV cvec, const real aval, const realV bvec) {
  #if VW == 1
    Multiply(cvec, aval, bvec);
  #elif VW == 2
    Multiply(cvec.x, aval, bvec.x);
    Multiply(cvec.y, aval, bvec.y);
  #elif VW == 4
    Multiply(cvec.x, aval, bvec.x);
    Multiply(cvec.y, aval, bvec.y);
    Multiply(cvec.z, aval, bvec.z);
    Multiply(cvec.w, aval, bvec.w);
  #elif VW == 8
    Multiply(cvec.s0, aval, bvec.s0);
    Multiply(cvec.s1, aval, bvec.s1);
    Multiply(cvec.s2, aval, bvec.s2);
    Multiply(cvec.s3, aval, bvec.s3);
    Multiply(cvec.s4, aval, bvec.s4);
    Multiply(cvec.s5, aval, bvec.s5);
    Multiply(cvec.s6, aval, bvec.s6);
    Multiply(cvec.s7, aval, bvec.s7);
  #elif VW == 16
    Multiply(cvec.s0, aval, bvec.s0);
    Multiply(cvec.s1, aval, bvec.s1);
    Multiply(cvec.s2, aval, bvec.s2);
    Multiply(cvec.s3, aval, bvec.s3);
    Multiply(cvec.s4, aval, bvec.s4);
    Multiply(cvec.s5, aval, bvec.s5);
    Multiply(cvec.s6, aval, bvec.s6);
    Multiply(cvec.s7, aval, bvec.s7);
    Multiply(cvec.s8, aval, bvec.s8);
    Multiply(cvec.s9, aval, bvec.s9);
    Multiply(cvec.sA, aval, bvec.sA);
    Multiply(cvec.sB, aval, bvec.sB);
    Multiply(cvec.sC, aval, bvec.sC);
    Multiply(cvec.sD, aval, bvec.sD);
    Multiply(cvec.sE, aval, bvec.sE);
    Multiply(cvec.sF, aval, bvec.sF);
  #endif
  return cvec;
}

// The vectorized multiply-add function
INLINE_FUNC realV MultiplyAddVector(realV cvec, const real aval, const realV bvec) {
  #if VW == 1
    MultiplyAdd(cvec, aval, bvec);
  #elif VW == 2
    MultiplyAdd(cvec.x, aval, bvec.x);
    MultiplyAdd(cvec.y, aval, bvec.y);
  #elif VW == 4
    MultiplyAdd(cvec.x, aval, bvec.x);
    MultiplyAdd(cvec.y, aval, bvec.y);
    MultiplyAdd(cvec.z, aval, bvec.z);
    MultiplyAdd(cvec.w, aval, bvec.w);
  #elif VW == 8
    MultiplyAdd(cvec.s0, aval, bvec.s0);
    MultiplyAdd(cvec.s1, aval, bvec.s1);
    MultiplyAdd(cvec.s2, aval, bvec.s2);
    MultiplyAdd(cvec.s3, aval, bvec.s3);
    MultiplyAdd(cvec.s4, aval, bvec.s4);
    MultiplyAdd(cvec.s5, aval, bvec.s5);
    MultiplyAdd(cvec.s6, aval, bvec.s6);
    MultiplyAdd(cvec.s7, aval, bvec.s7);
  #elif VW == 16
    MultiplyAdd(cvec.s0, aval, bvec.s0);
    MultiplyAdd(cvec.s1, aval, bvec.s1);
    MultiplyAdd(cvec.s2, aval, bvec.s2);
    MultiplyAdd(cvec.s3, aval, bvec.s3);
    MultiplyAdd(cvec.s4, aval, bvec.s4);
    MultiplyAdd(cvec.s5, aval, bvec.s5);
    MultiplyAdd(cvec.s6, aval, bvec.s6);
    MultiplyAdd(cvec.s7, aval, bvec.s7);
    MultiplyAdd(cvec.s8, aval, bvec.s8);
    MultiplyAdd(cvec.s9, aval, bvec.s9);
    MultiplyAdd(cvec.sA, aval, bvec.sA);
    MultiplyAdd(cvec.sB, aval, bvec.sB);
    MultiplyAdd(cvec.sC, aval, bvec.sC);
    MultiplyAdd(cvec.sD, aval, bvec.sD);
    MultiplyAdd(cvec.sE, aval, bvec.sE);
    MultiplyAdd(cvec.sF, aval, bvec.sF);
  #endif
  return cvec;
}

// =================================================================================================

// End of the C++11 raw string literal
)"

// =================================================================================================
