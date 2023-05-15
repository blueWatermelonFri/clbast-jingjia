R"(

#define J_WGDM 128   // Tile-size in dimension M
#define J_WGDN 128   // Tile-size in dimension M
#define J_WGDK 16    // Tile-size in dimension K
#define J_MDIMCD 16  // Threads per workgroup in M-dimension
#define J_NDIMCD 16  // Threads per workgroup in N-dimension
#define J_VW 4       // Vector width

#define J_MWID (J_WGDM / J_MDIMCD)  // Tile-size per work-item (M-dimension), now 8
#define J_NWID (J_WGDN / J_NDIMCD)  // Tile-size per work-item (N-dimension), now 8

inline void a_global_to_local_scalarN(const __global float* restrict agm,
                                     __local float4* alm, const int a_offset,
                                     const int a_ld, const int kwg,
                                     const int a_transpose, const int mgrid,
                                     const int lid, const int kSizeM,
                                     const int kSizeK) {
    // Suppose J_WGDK = 16 and J_MDIMCD * J_NDIMCD = 256
    // So that there are 2 * 256 float4 in alm.
    int idm = mgrid * J_WGDM + lid % 32 * J_VW;
    int idk = kwg + lid / 32;
    int agm_base = idm + idk * a_ld + a_offset;
    __private float4 tmp;
    if (idk < kSizeK && idm < kSizeM) {
        if (idm + 4 < kSizeM) { 
            tmp.x = agm[agm_base];
            tmp.y = agm[1 + agm_base];
            tmp.z = agm[2 + agm_base];
            tmp.w = agm[3 + agm_base];
        } else {
            tmp.x = agm[agm_base];
            tmp.y = (idm + 1 < kSizeM) ? agm[1 + agm_base] : 0;
            tmp.z = (idm + 2 < kSizeM) ? agm[2 + agm_base] : 0;
            tmp.w = (idm + 3 < kSizeM) ? agm[3 + agm_base] : 0;
        }
        alm[lid] = tmp;
    } else {
        alm[lid] = (float4)(0, 0, 0, 0);
    }
    idk += J_WGDK / 2;
    agm_base = idm + idk * a_ld + a_offset;
    if (idk < kSizeK && idm < kSizeM) {
        if (idm + 4 < kSizeM) { 
            tmp.x = agm[agm_base];
            tmp.y = agm[1 + agm_base];
            tmp.z = agm[2 + agm_base];
            tmp.w = agm[3 + agm_base];
        } else {
            tmp.x = agm[agm_base];
            tmp.y = (idm + 1 < kSizeM) ? agm[1 + agm_base] : 0;
            tmp.z = (idm + 2 < kSizeM) ? agm[2 + agm_base] : 0;
            tmp.w = (idm + 3 < kSizeM) ? agm[3 + agm_base] : 0;
        }
        alm[lid + 256] = tmp;
    } else {
        alm[lid + 256] = (float4)(0, 0, 0, 0);
    }
}

inline void a_global_to_local_scalarT(const __global float* restrict agm,
                                     __local float4* alm, const int a_offset,
                                     const int a_ld, const int kwg,
                                     const int a_transpose, const int mgrid,
                                     const int lid, const int kSizeM,
                                     const int kSizeK) {
    // Suppose J_WGDK = 16 and J_MDIMCD * J_NDIMCD = 256
    // So that there are 2 * 256 float4 in alm.
    int idm = mgrid * J_WGDM + lid / 4;
    int idk = kwg + lid % 4 * J_VW;
    int agm_base = idk + idm * a_ld + a_offset;
    int alm_base = (lid / 4) + (lid % 4 * 4) * J_WGDM;
    __private float4 tmp;
    if (idk < kSizeK && idm < kSizeM) {
        if (idk + 4 < kSizeK) { 
            tmp.x = agm[agm_base];
            agm_base ++;
            tmp.y = agm[agm_base];
            agm_base ++;
            tmp.z = agm[agm_base];
            agm_base ++;
            tmp.w = agm[agm_base];
            agm_base -= 3;
        } else {
            tmp.x = agm[agm_base];
            agm_base ++;
            idk ++;
            tmp.y = (idk < kSizeK) ? agm[agm_base] : 0;
            agm_base ++;
            idk ++;
            tmp.z = (idk < kSizeK) ? agm[agm_base] : 0;
            agm_base ++;
            idk ++;
            tmp.w = (idk < kSizeK) ? agm[agm_base] : 0;
            idk -= 3;
            agm_base -= 3;
        }
    } else {
        tmp = (float4)(0, 0, 0, 0);
    }
    ((float*)alm)[alm_base] = tmp.x;
    alm_base += J_WGDM;
    ((float*)alm)[alm_base] = tmp.y;
    alm_base += J_WGDM;
    ((float*)alm)[alm_base] = tmp.z;
    alm_base += J_WGDM;
    ((float*)alm)[alm_base] = tmp.w;

    idm += J_WGDM / 2;
    agm_base += 64 * a_ld; // J_WGDM / 2 = 64
    if (idk < kSizeK && idm < kSizeM) {
        if (idk + 4 < kSizeK) { 
            tmp.x = agm[agm_base];
            agm_base ++;
            tmp.y = agm[agm_base];
            agm_base ++;
            tmp.z = agm[agm_base];
            agm_base ++;
            tmp.w = agm[agm_base];
        } else {
            tmp.x = agm[agm_base];
            agm_base ++;
            idk ++;
            tmp.y = (idk < kSizeK) ? agm[agm_base] : 0;
            agm_base ++;
            idk ++;
            tmp.z = (idk < kSizeK) ? agm[agm_base] : 0;
            agm_base ++;
            idk ++;
            tmp.w = (idk < kSizeK) ? agm[agm_base] : 0;
        }
    } else {
        tmp = (float4)(0, 0, 0, 0);
    }
    alm_base += J_WGDM / 2;
    ((float*)alm)[alm_base] = tmp.w;
    alm_base -= J_WGDM;
    ((float*)alm)[alm_base] = tmp.z;
    alm_base -= J_WGDM;
    ((float*)alm)[alm_base] = tmp.y;
    alm_base -= J_WGDM;
    ((float*)alm)[alm_base] = tmp.x;
}

inline void a_global_to_local_vectorizeN(const __global float4* restrict agm,
                                        __local float4* alm, const int a_offset,
                                        const int a_ld, const int kwg,
                                        const int a_transpose, const int mgrid,
                                        const int lid, const int kSizeM,
                                        const int kSizeK) {
    // Suppose a_ld % J_VW == 0 && a_offset % J_VW == 0
    // Suppose J_WGDK = 16 and J_MDIMCD * J_NDIMCD = 256
    // So that there are 2 * 256 float4 in alm.
    // Suppose that idk < kSizeK
    int idm = mgrid * J_WGDM + lid % 32 * J_VW;
    int idk = kwg + lid / 32;
    int agm_base = (idm + idk * a_ld + a_offset) / J_VW;
    if (idm < kSizeM) {
        alm[lid] = agm[agm_base];
        alm[lid + 256] = agm[agm_base + 2 * a_ld];  // J_WGDK / 2 / J_VW = 2
    } else {
        alm[lid] = (float4)(0, 0, 0, 0);
        alm[lid + 256] = (float4)(0, 0, 0, 0);
    }
}

inline void a_global_to_local_vectorizeT(const __global float4* restrict agm,
                                        __local float4* alm, const int a_offset,
                                        const int a_ld, const int kwg,
                                        const int a_transpose, const int mgrid,
                                        const int lid, const int kSizeM,
                                        const int kSizeK) {
    // Suppose a_ld % J_VW == 0 && a_offset % J_VW == 0
    // Suppose J_WGDK = 16 and J_MDIMCD * J_NDIMCD = 256
    // So that there are 2 * 256 float4 in alm.
    // Suppose that idk < kSizeK
    int idm = mgrid * J_WGDM + lid / 4;
    int idk = kwg + lid % 4 * J_VW;
    int agm_base = (idk + idm * a_ld + a_offset) / J_VW;
    int alm_base = (lid / 4) + (lid % 4 * 4) * J_WGDM;
    __private float4 tmp;
    if (idm < kSizeM) {
        tmp = agm[agm_base];
    } else {
        tmp = (float4)(0, 0, 0, 0);
    }
    ((float*)alm)[alm_base] = tmp.x;
    alm_base += J_WGDM;
    ((float*)alm)[alm_base] = tmp.y;
    alm_base += J_WGDM;
    ((float*)alm)[alm_base] = tmp.z;
    alm_base += J_WGDM;
    ((float*)alm)[alm_base] = tmp.w;

    if (idm + J_WGDM / 2 < kSizeM) {
        tmp = agm[agm_base + 16 * a_ld]; // J_WGDM / 2 / J_VW = 16
    } else {
        tmp = (float4)(0, 0, 0, 0);
    }
    alm_base += J_WGDM / 2;
    ((float*)alm)[alm_base] = tmp.w;
    alm_base -= J_WGDM;
    ((float*)alm)[alm_base] = tmp.z;
    alm_base -= J_WGDM;
    ((float*)alm)[alm_base] = tmp.y;
    alm_base -= J_WGDM;
    ((float*)alm)[alm_base] = tmp.x;
}

inline void b_global_to_local_scalarT(const __global float* restrict bgm,
                                     __local float4* blm, const int b_offset,
                                     const int b_ld, const int kwg,
                                     const int b_transpose, const int ngrid,
                                     const int lid, const int kSizeN,
                                     const int kSizeK) {
    // Suppose J_WGDK = 16 and J_MDIMCD * J_NDIMCD = 256
    // So that there are 2 * 256 float4 in blm.
    int idn = ngrid * J_WGDN + lid % 32 * J_VW;
    int idk = kwg + lid / 32;
    int bgm_base = idn + idk * b_ld + b_offset;
    __private float4 tmp;
    if (idk < kSizeK && idn < kSizeN) {
        if (idn + 4 < kSizeN) { 
            tmp.x = bgm[bgm_base];
            tmp.y = bgm[1 + bgm_base];
            tmp.z = bgm[2 + bgm_base];
            tmp.w = bgm[3 + bgm_base];
        } else {
            tmp.x = bgm[bgm_base];
            tmp.y = (idn + 1 < kSizeN) ? bgm[1 + bgm_base] : 0;
            tmp.z = (idn + 2 < kSizeN) ? bgm[2 + bgm_base] : 0;
            tmp.w = (idn + 3 < kSizeN) ? bgm[3 + bgm_base] : 0;
        }
        blm[lid] = tmp;
    } else {
        blm[lid] = (float4)(0, 0, 0, 0);
    }
    idk += J_WGDK / 2;
    bgm_base = idn + idk * b_ld + b_offset;
    if (idk < kSizeK && idn < kSizeN) {
        if (idn + 4 < kSizeN) { 
            tmp.x = bgm[bgm_base];
            tmp.y = bgm[1 + bgm_base];
            tmp.z = bgm[2 + bgm_base];
            tmp.w = bgm[3 + bgm_base];
        } else {
            tmp.x = bgm[bgm_base];
            tmp.y = (idn + 1 < kSizeN) ? bgm[1 + bgm_base] : 0;
            tmp.z = (idn + 2 < kSizeN) ? bgm[2 + bgm_base] : 0;
            tmp.w = (idn + 3 < kSizeN) ? bgm[3 + bgm_base] : 0;
        }
        blm[lid + 256] = tmp;
    } else {
        blm[lid + 256] = (float4)(0, 0, 0, 0);
    }
}

inline void b_global_to_local_scalarN(const __global float* restrict bgm,
                                     __local float4* blm, const int b_offset,
                                     const int b_ld, const int kwg,
                                     const int b_transpose, const int ngrid,
                                     const int lid, const int kSizeN,
                                     const int kSizeK) {
    // Suppose J_WGDK = 16 and J_MDIMCD * J_NDIMCD = 256
    // So that there are 2 * 256 float4 in blm.
    int idn = ngrid * J_WGDN + lid / 4;
    int idk = kwg + lid % 4 * J_VW;
    int bgm_base = idk + idn * b_ld + b_offset;
    int blm_base = (lid / 4) + (lid % 4 * 4) * J_WGDN;
    __private float4 tmp;
    if (idk < kSizeK && idn < kSizeN) {
        if (idk + 4 < kSizeK) { 
            tmp.x = bgm[bgm_base];
            bgm_base ++;
            tmp.y = bgm[bgm_base];
            bgm_base ++;
            tmp.z = bgm[bgm_base];
            bgm_base ++;
            tmp.w = bgm[bgm_base];
            bgm_base -= 3;
        } else {
            tmp.x = bgm[bgm_base];
            bgm_base ++;
            idk ++;
            tmp.y = (idk < kSizeK) ? bgm[bgm_base] : 0;
            bgm_base ++;
            idk ++;
            tmp.z = (idk < kSizeK) ? bgm[bgm_base] : 0;
            bgm_base ++;
            idk ++;
            tmp.w = (idk < kSizeK) ? bgm[bgm_base] : 0;
            idk -= 3;
            bgm_base -= 3;
        }
    } else {
        tmp = (float4)(0, 0, 0, 0);
    }
    ((float*)blm)[blm_base] = tmp.x;
    blm_base += J_WGDN;
    ((float*)blm)[blm_base] = tmp.y;
    blm_base += J_WGDN;
    ((float*)blm)[blm_base] = tmp.z;
    blm_base += J_WGDN;
    ((float*)blm)[blm_base] = tmp.w;

    idn += J_WGDN / 2;
    bgm_base += 64 * b_ld; // J_WGDN / 2 = 64
    if (idk < kSizeK && idn < kSizeN) {
        if (idk + 4 < kSizeK) { 
            tmp.x = bgm[bgm_base];
            bgm_base ++;
            tmp.y = bgm[bgm_base];
            bgm_base ++;
            tmp.z = bgm[bgm_base];
            bgm_base ++;
            tmp.w = bgm[bgm_base];
        } else {
            tmp.x = bgm[bgm_base];
            bgm_base ++;
            idk ++;
            tmp.y = (idk < kSizeK) ? bgm[bgm_base] : 0;
            bgm_base ++;
            idk ++;
            tmp.z = (idk < kSizeK) ? bgm[bgm_base] : 0;
            bgm_base ++;
            idk ++;
            tmp.w = (idk < kSizeK) ? bgm[bgm_base] : 0;
        }
    } else {
        tmp = (float4)(0, 0, 0, 0);
    }
    blm_base += J_WGDN / 2;
    ((float*)blm)[blm_base] = tmp.w;
    blm_base -= J_WGDN;
    ((float*)blm)[blm_base] = tmp.z;
    blm_base -= J_WGDN;
    ((float*)blm)[blm_base] = tmp.y;
    blm_base -= J_WGDN;
    ((float*)blm)[blm_base] = tmp.x;
}

inline void b_global_to_local_vectorizeT(const __global float4* restrict bgm,
                                        __local float4* blm, const int b_offset,
                                        const int b_ld, const int kwg,
                                        const int b_transpose, const int ngrid,
                                        const int lid, const int kSizeN,
                                        const int kSizeK) {
    // Suppose b_ld % J_VW == 0 && b_offset % J_VW == 0
    // Suppose J_WGDK = 16 and J_MDIMCD * J_NDIMCD = 256
    // So that there are 2 * 256 float4 in blm.
    // Suppose that idk < kSizeK
    int idn = ngrid * J_WGDN + lid % 32 * J_VW;
    int idk = kwg + lid / 32;
    int bgm_base = (idn + idk * b_ld + b_offset) / J_VW;
    if (idn < kSizeN) {
        blm[lid] = bgm[bgm_base];
        bgm_base += 2 * b_ld;
        blm[lid + 256] = bgm[bgm_base]; // J_WGDK / 2 / J_VW = 2
    } else {
        blm[lid] = (float4)(0, 0, 0, 0);
        blm[lid + 256] = (float4)(0, 0, 0, 0);
    }
}

inline void b_global_to_local_vectorizeN(const __global float4* restrict bgm,
                                        __local float4* blm, const int b_offset,
                                        const int b_ld, const int kwg,
                                        const int b_transpose, const int ngrid,
                                        const int lid, const int kSizeN,
                                        const int kSizeK) {
    // Suppose b_ld % J_VW == 0 && b_offset % J_VW == 0
    // Suppose J_WGDK = 16 and J_MDIMCD * J_NDIMCD = 256
    // So that there are 2 * 256 float4 in blm.
    // Suppose that idk < kSizeK
    int idn = ngrid * J_WGDN + lid / 4;
    int idk = kwg + lid % 4 * J_VW;
    int bgm_base = (idk + idn * b_ld + b_offset) / J_VW;
    int blm_base = (lid / 4) + (lid % 4 * 4) * J_WGDN;
    __private float4 tmp;
    if (idn < kSizeN) {
        tmp = bgm[bgm_base];
    } else {
        tmp = (float4)(0, 0, 0, 0);
    }
    ((float*)blm)[blm_base] = tmp.x;
    blm_base += J_WGDN;
    ((float*)blm)[blm_base] = tmp.y;
    blm_base += J_WGDN;
    ((float*)blm)[blm_base] = tmp.z;
    blm_base += J_WGDN;
    ((float*)blm)[blm_base] = tmp.w;

    if (idn + J_WGDN / 2 < kSizeN) {
        tmp = bgm[bgm_base + 16 * b_ld]; // J_WGDN / 2 / J_VW = 16
    } else {
        tmp = (float4)(0, 0, 0, 0);
    }
    blm_base += J_WGDN / 2;
    ((float*)blm)[blm_base] = tmp.w;
    blm_base -= J_WGDN;
    ((float*)blm)[blm_base] = tmp.z;
    blm_base -= J_WGDN;
    ((float*)blm)[blm_base] = tmp.y;
    blm_base -= J_WGDN;
    ((float*)blm)[blm_base] = tmp.x;
}

)"