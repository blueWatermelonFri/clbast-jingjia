R"(

#define J_H_VV_WGDM 128   // Tile-size in dimension M
#define J_H_VV_WGDN 128   // Tile-size in dimension M
#define J_H_VV_WGDK 32    // Tile-size in dimension K
#define J_H_VV_MDIMCD 16  // Threads per workgroup in M-dimension
#define J_H_VV_NDIMCD 16  // Threads per workgroup in N-dimension
#define J_H_VV_VW 8       // Vector width
#define J_VV_VW 4

#define J_H_VV_MWID \
    (J_H_VV_WGDM / J_H_VV_MDIMCD)  // Tile-size per work-item (M-dimension), now 8
#define J_H_VV_NWID \
    (J_H_VV_WGDN / J_H_VV_NDIMCD)  // Tile-size per work-item (N-dimension), now 8

inline void a_global_to_local_vectorizeN_vv(const __global half8* agm,
                                         __local half* alm, const int a_offset,
                                         const int a_ld, const int kwg,
                                         const int a_transpose, const int mgrid,
                                         const int lid, const int kSizeM,
                                         const int kSizeK) {
    // Suppose a_ld % J_H_VV_VW == 0 && a_offset % J_H_VV_VW == 0
    // Suppose J_H_VV_WGDK = 32 and J_H_VV_MDIMCD * J_H_VV_NDIMCD = 256
    // So that there are 256 half8 in alm.
    // Suppose that idk < kSizeK
    int idm = mgrid * J_H_VV_WGDM + lid % 16 * J_H_VV_VW;
    int idk = kwg + lid / 16;
    int agm_base = (idm + idk * a_ld + a_offset) / J_H_VV_VW;
    if (idm < kSizeM) {
        ((__local float4*)(alm))[lid] = ((__global float4*)(agm))[agm_base];
        lid += 256;
        agm_base += 2 * a_ld;
        ((__local float4*)(alm))[lid] = ((__global float4*)(agm))[agm_base];
    } else {
        ((__local float4*)(alm))[lid] = (float4)(0, 0, 0, 0);
        lid += 256;
        ((__local float4*)(alm))[lid] = (float4)(0, 0, 0, 0);
    }
}

inline void a_global_to_local_vectorizeT_vv(const __global half8* agm,
                                         __local half* alm, const int a_offset,
                                         const int a_ld, const int kwg,
                                         const int a_transpose, const int mgrid,
                                         const int lid, const int kSizeM,
                                         const int kSizeK) {
    // Suppose a_ld % J_H_VV_VW == 0 && a_offset % J_H_VV_VW == 0
    // Suppose J_H_VV_WGDK = 32 and J_H_VV_MDIMCD * J_H_VV_NDIMCD = 256
    // So that there are 256 half8 in alm.
    // Suppose that idk < kSizeK
    int idm = mgrid * J_H_VV_WGDM + (lid / 4) * 2;
    int idk = kwg + lid % 4 * J_H_VV_VW;
    int agm_base = (idk + idm * a_ld + a_offset) / J_H_VV_VW;
    int alm_base = ((lid / 4) * 2 + (lid % 4 * J_H_VV_VW) * J_H_VV_WGDM) / 2;
    __private uint4 tmp[2];
    if (idm < kSizeM) {
        ((__private uint4*)(tmp))[0] = ((__global uint4*)(agm))[agm_base];
    } else {
        ((__private uint4*)(tmp))[0] = (uint4)(0, 0, 0, 0);
    }
    if (idm + 1 < kSizeM) {
        agm_base += a_ld / J_H_VV_VW;
        ((__private uint4*)(tmp))[1] = ((__global uint4*)(agm))[agm_base];
    } else {
        ((__private uint4*)(tmp))[1] = (uint4)(0, 0, 0, 0);
    }
    ((__local uint*)(alm))[alm_base] = (tmp[0].x & (0x0000ffff)) | ((tmp[1].x & (0x0000ffff)) << 16);
    alm_base += J_H_VV_WGDM / 2;
    ((__local uint*)(alm))[alm_base] = ((tmp[0].x & (0xffff0000)) >> 16) | (tmp[1].x & (0xffff0000));
    alm_base += J_H_VV_WGDM / 2;
    ((__local uint*)(alm))[alm_base] = (tmp[0].y & (0x0000ffff)) | ((tmp[1].y & (0x0000ffff)) << 16);
    alm_base += J_H_VV_WGDM / 2;
    ((__local uint*)(alm))[alm_base] = ((tmp[0].y & (0xffff0000)) >> 16) | (tmp[1].y & (0xffff0000));
    alm_base += J_H_VV_WGDM / 2;
    ((__local uint*)(alm))[alm_base] = (tmp[0].z & (0x0000ffff)) | ((tmp[1].z & (0x0000ffff)) << 16);
    alm_base += J_H_VV_WGDM / 2;
    ((__local uint*)(alm))[alm_base] = ((tmp[0].z & (0xffff0000)) >> 16) | (tmp[1].z & (0xffff0000));
    alm_base += J_H_VV_WGDM / 2;
    ((__local uint*)(alm))[alm_base] = (tmp[0].w & (0x0000ffff)) | ((tmp[1].w & (0x0000ffff)) << 16);
    alm_base += J_H_VV_WGDM / 2;
    ((__local uint*)(alm))[alm_base] = ((tmp[0].w & (0xffff0000)) >> 16) | (tmp[1].w & (0xffff0000));
}


inline void b_global_to_local_vectorizeN_vv(const __global half8* bgm,
                                         __local half* blm, const int b_offset,
                                         const int b_ld, const int kwg,
                                         const int b_transpose, const int ngrid,
                                         const int lid, const int kSizeN,
                                         const int kSizeK) {
    // Suppose b_ld % J_H_VV_VW == 0 && b_offset % J_H_VV_VW == 0
    // Suppose J_H_VV_WGDK = 32 and J_H_VV_MDIMCD * J_H_VV_NDIMCD = 256
    // So that there are 256 half8 in blm.
    // Suppose that idk < kSizeK
    int idn = ngrid * J_H_VV_WGDN + (lid / 4) * 2;
    int idk = kwg + lid % 4 * J_H_VV_VW;
    int bgm_base = (idk + idn * b_ld + b_offset) / J_H_VV_VW;
    int blm_base = ((lid / 4) * 2 + (lid % 4 * J_H_VV_VW) * J_H_VV_WGDN) / 2;
    __private uint4 tmp[2];
    if (idn < kSizeN) {
        ((__private uint4*)(tmp))[0] = ((__global uint4*)(bgm))[bgm_base];
    } else {
        ((__private uint4*)(tmp))[0] = (uint4)(0, 0, 0, 0);
    }
    if (idn + 1 < kSizeN) {
        bgm_base += b_ld / J_H_VV_VW;
        ((__private uint4*)(tmp))[1] = ((__global uint4*)(bgm))[bgm_base];
    } else {
        ((__private uint4*)(tmp))[1] = (uint4)(0, 0, 0, 0);
    }
    ((__local uint*)(blm))[blm_base] = (tmp[0].x & (0x0000ffff)) | ((tmp[1].x & (0x0000ffff)) << 16);
    blm_base += J_H_VV_WGDN / 2;
    ((__local uint*)(blm))[blm_base] = ((tmp[0].x & (0xffff0000)) >> 16) | (tmp[1].x & (0xffff0000));
    blm_base += J_H_VV_WGDN / 2;
    ((__local uint*)(blm))[blm_base] = (tmp[0].y & (0x0000ffff)) | ((tmp[1].y & (0x0000ffff)) << 16);
    blm_base += J_H_VV_WGDN / 2;
    ((__local uint*)(blm))[blm_base] = ((tmp[0].y & (0xffff0000)) >> 16) | (tmp[1].y & (0xffff0000));
    blm_base += J_H_VV_WGDN / 2;
    ((__local uint*)(blm))[blm_base] = (tmp[0].z & (0x0000ffff)) | ((tmp[1].z & (0x0000ffff)) << 16);
    blm_base += J_H_VV_WGDN / 2;
    ((__local uint*)(blm))[blm_base] = ((tmp[0].z & (0xffff0000)) >> 16) | (tmp[1].z & (0xffff0000));
    blm_base += J_H_VV_WGDN / 2;
    ((__local uint*)(blm))[blm_base] = (tmp[0].w & (0x0000ffff)) | ((tmp[1].w & (0x0000ffff)) << 16);
    blm_base += J_H_VV_WGDN / 2;
    ((__local uint*)(blm))[blm_base] = ((tmp[0].w & (0xffff0000)) >> 16) | (tmp[1].w & (0xffff0000));
}

inline void b_global_to_local_vectorizeT_vv(const __global half8* bgm,
                                         __local half* blm, const int b_offset,
                                         const int b_ld, const int kwg,
                                         const int b_transpose, const int ngrid,
                                         const int lid, const int kSizeN,
                                         const int kSizeK) {
    // Suppose b_ld % J_H_VV_VW == 0 && b_offset % J_H_VV_VW == 0
    // Suppose J_H_VV_WGDK = 32 and J_H_VV_MDIMCD * J_H_VV_NDIMCD = 256
    // So that there are 256 half8 in blm.
    // Suppose that idk < kSizeK
    int idn = ngrid * J_H_VV_WGDN + lid % 16 * J_H_VV_VW;
    int idk = kwg + lid / 16;
    int bgm_base = (idn + idk * b_ld + b_offset) / J_H_VV_VW;
    if (idn < kSizeN) {
        ((__local float4*)(blm))[lid] = ((__global float4*)(bgm))[bgm_base];
        lid += 256;
        bgm_base += 2 * b_ld;
        ((__local float4*)(blm))[lid] = ((__global float4*)(bgm))[bgm_base];
    } else {
        ((__local float4*)(blm))[lid] = (float4)(0, 0, 0, 0);
        lid += 256;
        ((__local float4*)(blm))[lid] = (float4)(0, 0, 0, 0);
    }
}


)"