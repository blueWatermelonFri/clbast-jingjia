R"(
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define J_H_WGDM 128   // Tile-size in dimension M
#define J_H_WGDN 128   // Tile-size in dimension M
#define J_H_WGDK 16    // Tile-size in dimension K
#define J_H_MDIMCD 16  // Threads per workgroup in M-dimension
#define J_H_NDIMCD 16  // Threads per workgroup in N-dimension
#define J_H_VW 8       // Vector width

#define J_VW 4      // Vector width
#if J_VW == 1
typedef real realMDD;
#elif J_VW == 2
typedef real2 realMDD;
#elif J_VW == 4
typedef real4 realMDD;
#elif J_VW == 8
typedef real8 realMDD;
#elif J_VW == 16
typedef real16 realMDD;
#endif

#define J_H_MWID \
    (J_H_WGDM / J_H_MDIMCD)  // Tile-size per work-item (M-dimension), now 8
#define J_H_NWID \
    (J_H_WGDN / J_H_NDIMCD)  // Tile-size per work-item (N-dimension), now 8

inline void a_global_to_local_scalarN(const __global half* agm,
                                      __local half* alm, const int a_offset,
                                      const int a_ld, const int kwg,
                                      const int a_transpose, const int mgrid,
                                      const int lid, const int kSizeM,
                                      const int kSizeK) {
    // Suppose J_H_WGDM = 128, J_H_WGDK = 16 and J_H_MDIMCD * J_H_NDIMCD = 256
    // So 8 times half read is needed.
    int idm = mgrid * J_H_WGDM + lid % 128;
    int idk = kwg + lid / 128;
    int agm_base = idm + idk * a_ld + a_offset;
    int alm_base = lid;
    if (idm < kSizeM) {
        for (int _i = 0; _i < 8; _i++) {
            if (idk + 2 * _i < kSizeK) {
                alm[alm_base] = agm[agm_base];
            } else {
                alm[alm_base] = 0;
            }
            alm_base += 256;
            agm_base += 2 * a_ld;  // 256 / 128, idk += 2
        }
    } else {
        for (int _i = 0; _i < 8; _i++) {
            alm[alm_base] = 0;
            alm_base += 256;
        }
    }
}

inline void a_global_to_local_scalarT(const __global half* agm,
                                      __local half* alm, const int a_offset,
                                      const int a_ld, const int kwg,
                                      const int a_transpose, const int mgrid,
                                      const int lid, const int kSizeM,
                                      const int kSizeK) {
    // Suppose J_H_WGDM = 128, J_H_WGDK = 16 and J_H_MDIMCD * J_H_NDIMCD = 256
    // So 8 times half read is needed.
    int idm = mgrid * J_H_WGDM + lid / 16;
    int idk = kwg + lid % 16;
    int agm_base = idk + idm * a_ld + a_offset;
    int alm_base = lid / 16 + (lid % 16) * J_H_WGDM;
    if (idk < kSizeK) {
        for (int _i = 0; _i < 8; _i++) {
            if (idm + 16 * _i < kSizeM) {
                alm[alm_base] = agm[agm_base];
            } else {
                alm[alm_base] = 0;
            }
            alm_base += 16;
            agm_base += 16 * a_ld;  // 256 / 16, idm += 16
        }
    } else {
        for (int _i = 0; _i < 8; _i++) {
            alm[alm_base] = 0;
            alm_base += 16;
        }
    }
}

inline void a_global_to_local_vectorizeN(const __global half8* agm,
                                         __local half* alm, const int a_offset,
                                         const int a_ld, const int kwg,
                                         const int a_transpose, const int mgrid,
                                         const int lid, const int kSizeM,
                                         const int kSizeK) {
    // Suppose a_ld % J_H_VW == 0 && a_offset % J_H_VW == 0
    // Suppose J_H_WGDK = 16 and J_H_MDIMCD * J_H_NDIMCD = 256
    // So that there are 256 half8 in alm.
    // Suppose that idk < kSizeK
    int idm = mgrid * J_H_WGDM + lid % 16 * J_H_VW;
    int idk = kwg + lid / 16;
    int agm_base = (idm + idk * a_ld + a_offset) / J_H_VW;
    if (idm < kSizeM) {
        ((__local float4*)(alm))[lid] = ((__global float4*)(agm))[agm_base];
    } else {
        ((__local float4*)(alm))[lid] = (float4)(0, 0, 0, 0);
    }
}

inline void a_global_to_local_vectorizeT(const __global half8* agm,
                                         __local half* alm, const int a_offset,
                                         const int a_ld, const int kwg,
                                         const int a_transpose, const int mgrid,
                                         const int lid, const int kSizeM,
                                         const int kSizeK) {
    // Suppose a_ld % J_H_VW == 0 && a_offset % J_H_VW == 0
    // Suppose J_H_WGDK = 16 and J_H_MDIMCD * J_H_NDIMCD = 256
    // So that there are 256 half8 in alm.
    // Suppose that idk < kSizeK
    
    int idm = mgrid * J_H_WGDM + lid / 2;
    int idk = kwg + lid % 2 * J_H_VW;
    int agm_base = (idk + idm * a_ld + a_offset) / J_H_VW;
    int alm_base = (lid / 2) + (lid % 2 * J_H_VW) * J_H_WGDM;
    __private half8 tmp;
    if (idm < kSizeM) {
        ((__local float4*)(&tmp))[0] = ((__global float4*)(agm))[agm_base];
    } else {
        ((__local float4*)(&tmp))[0] = (float4)(0, 0, 0, 0);
    }
    alm[alm_base] = tmp.s0;
    alm_base += J_H_WGDM;
    alm[alm_base] = tmp.s1;
    alm_base += J_H_WGDM;
    alm[alm_base] = tmp.s2;
    alm_base += J_H_WGDM;
    alm[alm_base] = tmp.s3;
    alm_base += J_H_WGDM;
    alm[alm_base] = tmp.s4;
    alm_base += J_H_WGDM;
    alm[alm_base] = tmp.s5;
    alm_base += J_H_WGDM;
    alm[alm_base] = tmp.s6;
    alm_base += J_H_WGDM;
    alm[alm_base] = tmp.s7;
}

inline void b_global_to_local_scalarT(const __global half* bgm,
                                      __local half* blm, const int b_offset,
                                      const int b_ld, const int kwg,
                                      const int b_transpose, const int ngrid,
                                      const int lid, const int kSizeN,
                                      const int kSizeK) {
    // Suppose J_H_WGDN = 128, J_H_WGDK = 16 and J_H_MDIMCD * J_H_NDIMCD = 256
    // So 8 times half read is needed.
    int idn = ngrid * J_H_WGDN + lid % 128;
    int idk = kwg + lid / 128;
    int bgm_base = idn + idk * b_ld + b_offset;
    int blm_base = lid;
    if (idn < kSizeN) {
        for (int _i = 0; _i < 8; _i++) {
            if (idk + 2 * _i < kSizeK) {
                blm[blm_base] = bgm[bgm_base];
            } else {
                blm[blm_base] = 0;
            }
            blm_base += 256;
            bgm_base += 2 * b_ld;  // 256 / 128, idk += 2
        }
    } else {
        for (int _i = 0; _i < 8; _i++) {
            blm[blm_base] = 0;
            blm_base += 256;
        }
    }
}

inline void b_global_to_local_scalarN(const __global half* bgm,
                                      __local half* blm, const int b_offset,
                                      const int b_ld, const int kwg,
                                      const int b_transpose, const int ngrid,
                                      const int lid, const int kSizeN,
                                      const int kSizeK) {
    // Suppose J_H_WGDN = 128, J_H_WGDK = 16 and J_H_MDIMCD * J_H_NDIMCD = 256
    // So 8 times half read is needed.
    int idn = ngrid * J_H_WGDN + lid / 16;
    int idk = kwg + lid % 16;
    int bgm_base = idk + idn * b_ld + b_offset;
    int blm_base = lid / 16 + (lid % 16) * J_H_WGDN;
    if (idk < kSizeK) {
        for (int _i = 0; _i < 8; _i++) {
            if (idn + 16 * _i < kSizeN) {
                blm[blm_base] = bgm[bgm_base];
            } else {
                blm[blm_base] = 0;
            }
            blm_base += 16;
            bgm_base += 16 * b_ld;  // 256 / 16, idn += 16
        }
    } else {
        for (int _i = 0; _i < 8; _i++) {
            blm[blm_base] = 0;
            blm_base += 16;
        }
    }
}


inline void b_global_to_local_vectorizeT(const __global half8* bgm,
                                         __local half* blm, const int b_offset,
                                         const int b_ld, const int kwg,
                                         const int b_transpose, const int ngrid,
                                         const int lid, const int kSizeN,
                                         const int kSizeK) {
    // Suppose b_ld % J_H_VW == 0 && b_offset % J_H_VW == 0
    // Suppose J_H_WGDK = 16 and J_H_MDIMCD * J_H_NDIMCD = 256
    // So that there are 256 half8 in blm.
    // Suppose that idk < kSizeK
    int idn = ngrid * J_H_WGDN + lid % 16 * J_H_VW;
    int idk = kwg + lid / 16;
    int bgm_base = (idn + idk * b_ld + b_offset) / J_H_VW;
    if (idn < kSizeN) {
        ((__local float4*)(blm))[lid] = ((__global float4*)(bgm))[bgm_base];
    } else {
        ((__local float4*)(blm))[lid] = (float4)(0, 0, 0, 0);
    }
}

inline void b_global_to_local_vectorizeN(const __global half8* bgm,
                                         __local half* blm, const int b_offset,
                                         const int b_ld, const int kwg,
                                         const int b_transpose, const int ngrid,
                                         const int lid, const int kSizeN,
                                         const int kSizeK) {
    // Suppose b_ld % J_H_VW == 0 && b_offset % J_H_VW == 0
    // Suppose J_H_WGDK = 16 and J_H_MDIMCD * J_H_NDIMCD = 256
    // So that there are 256 half8 in blm.
    // Suppose that idk < kSizeK
    int idn = ngrid * J_H_WGDN + lid / 2;
    int idk = kwg + lid % 2 * J_H_VW;
    int bgm_base = (idk + idn * b_ld + b_offset) / J_H_VW;
    int blm_base = (lid / 2) + (lid % 2 * J_H_VW) * J_H_WGDN;
    __private half8 tmp;
    if (idn < kSizeN) {
        ((__local float4*)(&tmp))[0] = ((__global float4*)(bgm))[bgm_base];
    } else {
        ((__local float4*)(&tmp))[0] = (float4)(0, 0, 0, 0);
    }
    blm[blm_base] = tmp.s0;
    blm_base += J_H_WGDN;
    blm[blm_base] = tmp.s1;
    blm_base += J_H_WGDN;
    blm[blm_base] = tmp.s2;
    blm_base += J_H_WGDN;
    blm[blm_base] = tmp.s3;
    blm_base += J_H_WGDN;
    blm[blm_base] = tmp.s4;
    blm_base += J_H_WGDN;
    blm[blm_base] = tmp.s5;
    blm_base += J_H_WGDN;
    blm[blm_base] = tmp.s6;
    blm_base += J_H_WGDN;
    blm[blm_base] = tmp.s7;
}

)"