R"(

#define J_WGDM 128   // Tile-size in dimension M
#define J_WGDN 128   // Tile-size in dimension M
#define J_WGDK 16    // Tile-size in dimension K
#define J_MDIMCD 16  // Threads per workgroup in M-dimension
#define J_NDIMCD 16  // Threads per workgroup in N-dimension
#define J_VW 4       // Vector width

#define J_MWID (J_WGDM / J_MDIMCD)  // Tile-size per work-item (M-dimension), now 8
#define J_NWID (J_WGDN / J_NDIMCD)  // Tile-size per work-item (N-dimension), now 8

inline void a_global_to_local_scalar(const __global float* restrict agm,
                                     __local float4* alm, const int a_offset,
                                     const int a_ld, const int kwg,
                                     const int a_transpose, const int mgrid,
                                     const int lid, const int kSizeM,
                                     const int kSizeK) {
    // Suppose J_WGDK = 16 and J_MDIMCD * J_NDIMCD = 256
    // So that there are 2 * 256 float4 in alm.
    int idm = mgrid * J_WGDN + lid % 32 * J_VW;
    int idk = kwg + lid / 32;
    int agm_base = a_transpose ? (idk + idm * a_ld + a_offset)
                               : (idm + idk * a_ld + a_offset);
    int agm_stride = a_transpose ? a_ld : 1;
    __private float4 tmp;
    if (idk < kSizeK) {
        tmp.x = (idm < kSizeM) ? agm[agm_base] : 0;
        tmp.y = (idm + 1 < kSizeM) ? agm[agm_stride + agm_base] : 0;
        tmp.z = (idm + 2 < kSizeM) ? agm[2 * agm_stride + agm_base] : 0;
        tmp.w = (idm + 3 < kSizeM) ? agm[3 * agm_stride + agm_base] : 0;
        alm[lid] = tmp;
    } else {
        alm[lid] = (float4)(0, 0, 0, 0);
    }
    idk += J_WGDK / 2;
    agm_base = a_transpose ? (idk + idm * a_ld + a_offset)
                           : (idm + idk * a_ld + a_offset);
    if (idk < kSizeK) {
        tmp.x = (idm < kSizeM) ? agm[agm_base] : 0;
        tmp.y = (idm + 1 < kSizeM) ? agm[agm_stride + agm_base] : 0;
        tmp.z = (idm + 2 < kSizeM) ? agm[2 * agm_stride + agm_base] : 0;
        tmp.w = (idm + 3 < kSizeM) ? agm[3 * agm_stride + agm_base] : 0;
        alm[lid + 256] = tmp;
    } else {
        alm[lid + 256] = (float4)(0, 0, 0, 0);
    }
}

inline void a_global_to_local_vectorize(const __global float4* restrict agm,
                                        __local float4* alm, const int a_offset,
                                        const int a_ld, const int kwg,
                                        const int a_transpose, const int mgrid,
                                        const int lid, const int kSizeM,
                                        const int kSizeK) {
    // Suppose a_ld % J_VW == 0 && a_offset % J_VW == 0
    // Suppose J_WGDK = 16 and J_MDIMCD * J_NDIMCD = 256
    // So that there are 2 * 256 float4 in alm.
    // Suppose that idk < kSizeK
    if (a_transpose == 0) {
        int idm = mgrid * J_WGDM + lid % 32 * J_VW;
        int idk = kwg + lid / 32;
        int agm_base = (idm + idk * a_ld + a_offset) / J_VW;
        if (idm < kSizeM) {
            alm[lid] = agm[agm_base];
            agm_base += 2 * a_ld;  // J_WGDK / 2 / J_VW = 2
            alm[lid + 256] = agm[agm_base];
        } else {
            alm[lid] = (float4)(0, 0, 0, 0);
            alm[lid + 256] = (float4)(0, 0, 0, 0);
        }
    } else {
        a_global_to_local_scalar((const __global float*)agm, alm, a_offset,
                                 a_ld, kwg, a_transpose, mgrid, lid, kSizeM,
                                 kSizeK);
    }
}

inline void b_global_to_local_scalar(const __global float* restrict bgm,
                                     __local float4* blm, const int b_offset,
                                     const int b_ld, const int kwg,
                                     const int b_transpose, const int ngrid,
                                     const int lid, const int kSizeN,
                                     const int kSizeK) {
    // Suppose J_WGDK = 16 and J_MDIMCD * J_NDIMCD = 256
    // So that there are 2 * 256 float4 in blm.
    int idn = ngrid * J_WGDN + lid % 32 * J_VW;
    int idk = kwg + lid / 32;
    int bgm_base = b_transpose ? (idn + idk * b_ld + b_offset)
                               : (idk + idn * b_ld + b_offset);
    int bgm_stride = b_transpose ? 1 : b_ld;
    __private float4 tmp;
    if (idk < kSizeK) {
        tmp.x = (idn < kSizeN) ? bgm[bgm_base] : 0;
        tmp.y = (idn + 1 < kSizeN) ? bgm[bgm_stride + bgm_base] : 0;
        tmp.z = (idn + 2 < kSizeN) ? bgm[2 * bgm_stride + bgm_base] : 0;
        tmp.w = (idn + 3 < kSizeN) ? bgm[3 * bgm_stride + bgm_base] : 0;
        blm[lid] = tmp;
    } else {
        blm[lid] = (float4)(0, 0, 0, 0);
    }
    idk += J_WGDK / 2;
    bgm_base = b_transpose ? (idn + idk * b_ld + b_offset)
                           : (idk + idn * b_ld + b_offset);
    if (idk < kSizeK) {
        tmp.x = (idn < kSizeN) ? bgm[bgm_base] : 0;
        tmp.y = (idn + 1 < kSizeN) ? bgm[bgm_stride + bgm_base] : 0;
        tmp.z = (idn + 2 < kSizeN) ? bgm[2 * bgm_stride + bgm_base] : 0;
        tmp.w = (idn + 3 < kSizeN) ? bgm[3 * bgm_stride + bgm_base] : 0;
        blm[lid + 256] = tmp;
    } else {
        blm[lid + 256] = (float4)(0, 0, 0, 0);
    }
}

inline void b_global_to_local_vectorize(const __global float4* restrict bgm,
                                        __local float4* blm, const int b_offset,
                                        const int b_ld, const int kwg,
                                        const int b_transpose, const int ngrid,
                                        const int lid, const int kSizeN,
                                        const int kSizeK) {
    // Suppose b_ld % J_VW == 0 && b_offset % J_VW == 0
    // Suppose J_WGDK = 16 and J_MDIMCD * J_NDIMCD = 256
    // So that there are 2 * 256 float4 in blm.
    // Suppose that idk < kSizeK
    if (b_transpose == 1) {
        int idn = ngrid * J_WGDN + lid % 32 * J_VW;
        int idk = kwg + lid / 32;
        int bgm_base = (idn + idk * b_ld + b_offset) / J_VW;
        if (idn < kSizeN) {
            blm[lid] = bgm[bgm_base];
            bgm_base += 2 * b_ld;  // J_WGDK / 2 / J_VW = 2
            blm[lid + 256] = bgm[bgm_base];
        } else {
            blm[lid] = (float4)(0, 0, 0, 0);
            blm[lid + 256] = (float4)(0, 0, 0, 0);
        }
    } else {
        b_global_to_local_scalar((const __global float*)bgm, blm, b_offset,
                                 b_ld, kwg, b_transpose, ngrid, lid, kSizeN,
                                 kSizeK);
    }
}

__kernel void sgemm_directXXN(const int kSizeM, const int kSizeN, const int kSizeK,
                           const float arg_alpha, const float arg_beta,
                           const __global float4* restrict agm,
                           const int a_offset, const int a_ld,
                           const __global float4* restrict bgm,
                           const int b_offset, const int b_ld,
                           __global float4* cgm, const int c_offset,
                           const int c_ld, const int a_transpose,
                           const int b_transpose, const int c_transpose,
                           const int a_conjugate, const int b_conjugate) {
    // a_conjugate == b_conjugate == c_transpose = 0
    __private const int mgrid = get_global_id(0) / J_MDIMCD;  // Groupid
    __private const int ngrid = get_global_id(1) / J_NDIMCD;
    __private const int mlid = get_local_id(0);
    __private const int nlid = get_local_id(1);
    __private const int gid = get_global_linear_id() / J_MDIMCD / J_NDIMCD;
    __private const int lid = get_local_linear_id();
    __private const int lsize = J_MDIMCD * J_NDIMCD;
    __private const float alpha = arg_alpha;
    __private const float beta = arg_beta;

    /**
      Register (float4):
          apd: J_MWID / 4 = 8 / 4 = 2
          bpd: J_MWID / 4 = 8 / 4 = 2
          cpd: J_NWID * J_MWID / 4 = 8 * 8 / 4 = 16
          20 registers in total.
     */
    __private float4 apd[J_MWID / J_VW];
    __private float4 bpd[J_NWID / J_VW];
    __private float4 cpd[J_NWID * J_MWID / J_VW];

    /**
      Local memory (float4):
      alm: J_WGDM * J_WGDK = 128 * 16 * 4B(float) = 8KB
      blm: J_WGDN * J_WGDK = 128 * 16 * 4B(float) = 8KB
      16KB local memory is used in total.
    */
    __local float4 alm[J_WGDM * J_WGDK / J_VW];
    __local float4 blm[J_WGDN * J_WGDK / J_VW];

    // Initialize private memory
    for (int _i = 0; _i < J_MWID * J_NWID / J_VW; _i++) {
        cpd[_i].x = 0;
        cpd[_i].y = 0;
        cpd[_i].z = 0;
        cpd[_i].w = 0;
    }

    // Loop over K
    bool a_direct = a_ld % J_VW == 0 && a_offset % J_VW == 0;
    bool b_direct = b_ld % J_VW == 0 && b_offset % J_VW == 0;
    int kwg = 0;
    for (; kwg < kSizeK; kwg += J_WGDK) {
        // Load A and B to local memory
        if (kSizeK - kwg >= J_WGDK && a_direct) {
            a_global_to_local_vectorize(agm, alm, a_offset, a_ld, kwg,
                                        a_transpose, mgrid, lid, kSizeM,
                                        kSizeK);
        } else {
            a_global_to_local_scalar(agm, alm, a_offset, a_ld, kwg, a_transpose,
                                     mgrid, lid, kSizeM, kSizeK);
        }
        if (kSizeK - kwg >= J_WGDK && b_direct) {
            b_global_to_local_vectorize(bgm, blm, b_offset, b_ld, kwg,
                                        b_transpose, ngrid, lid, kSizeN,
                                        kSizeK);
        } else {
            b_global_to_local_scalar(bgm, blm, b_offset, b_ld, kwg, b_transpose,
                                     ngrid, lid, kSizeN, kSizeK);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        __private int moffset = mlid;
        __private int noffset = nlid;
        for (int _kli = 0; _kli < J_WGDK; _kli++) {
            /** Load A and B from local memory to register */
            apd[0] = alm[moffset];
            apd[1] = alm[moffset + 16];
            bpd[0] = blm[noffset];
            bpd[1] = blm[noffset + 16];

            /** Calculate */
            cpd[0] += apd[0] * bpd[0].x;
            cpd[1] += apd[1] * bpd[0].x;
            cpd[2] += apd[0] * bpd[0].y;
            cpd[3] += apd[1] * bpd[0].y;
            cpd[4] += apd[0] * bpd[0].z;
            cpd[5] += apd[1] * bpd[0].z;
            cpd[6] += apd[0] * bpd[0].w;
            cpd[7] += apd[1] * bpd[0].w;
            cpd[8] += apd[0] * bpd[1].x;
            cpd[9] += apd[1] * bpd[1].x;
            cpd[10] += apd[0] * bpd[1].y;
            cpd[11] += apd[1] * bpd[1].y;
            cpd[12] += apd[0] * bpd[1].z;
            cpd[13] += apd[1] * bpd[1].z;
            cpd[14] += apd[0] * bpd[1].w;
            cpd[15] += apd[1] * bpd[1].w;

            moffset += 32;
            noffset += 32;
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Store C to global memory.
    // Scalar version is supported.
    // If add this part into an inline function, the performance will be worse.

    for (int _ni = 0; _ni < J_NWID; _ni++) {
        int idm = mlid * J_VW + mgrid * J_WGDM;
        int idn = ((_ni % J_VW) + (_ni / J_VW) * J_NDIMCD * J_VW + nlid * J_VW) +
                    ngrid * J_WGDN;
        float* cgm_ptr = (float*)cgm;
        int cid = idm + idn * c_ld + c_offset;
        int cpdid = _ni * (J_MWID / J_VW);
        if (idn < kSizeN) {
            // Only this way can
            if (idm < kSizeM) {
                cgm_ptr[cid] =
                    alpha * cpd[cpdid].x + beta * cgm_ptr[cid];
            }
            if (idm + 1 < kSizeM) {
                cgm_ptr[cid + 1] =
                    alpha * cpd[cpdid].y + beta * cgm_ptr[cid + 1];
            }
            if (idm + 2 < kSizeM) {
                cgm_ptr[cid + 2] =
                    alpha * cpd[cpdid].z + beta * cgm_ptr[cid + 2];
            }
            if (idm + 3 < kSizeM) {
                cgm_ptr[cid + 3] =
                    alpha * cpd[cpdid].w + beta * cgm_ptr[cid + 3];
            }

            idm += J_MDIMCD * J_VW;
            cid += J_MDIMCD * J_VW;
            cpdid++;
            if (idm < kSizeM) {
                cgm_ptr[cid] =
                    alpha * cpd[cpdid].x + beta * cgm_ptr[cid];
            }
            if (idm + 1 < kSizeM) {
                cgm_ptr[cid + 1] =
                    alpha * cpd[cpdid].y + beta * cgm_ptr[cid + 1];
            }
            if (idm + 2 < kSizeM) {
                cgm_ptr[cid + 2] =
                    alpha * cpd[cpdid].z + beta * cgm_ptr[cid + 2];
            }
            if (idm + 3 < kSizeM) {
                cgm_ptr[cid + 3] =
                    alpha * cpd[cpdid].w + beta * cgm_ptr[cid + 3];
            }
        }
    }
}

__kernel void sgemm_directXXT(const int kSizeM, const int kSizeN, const int kSizeK,
                           const float arg_alpha, const float arg_beta,
                           const __global float4* restrict agm,
                           const int a_offset, const int a_ld,
                           const __global float4* restrict bgm,
                           const int b_offset, const int b_ld,
                           __global float4* cgm, const int c_offset,
                           const int c_ld, const int a_transpose,
                           const int b_transpose, const int c_transpose,
                           const int a_conjugate, const int b_conjugate) {
    // a_conjugate == b_conjugate = 0,  c_transpose = 1
    __private const int mgrid = get_global_id(0) / J_MDIMCD;  // Groupid
    __private const int ngrid = get_global_id(1) / J_NDIMCD;
    __private const int mlid = get_local_id(0);
    __private const int nlid = get_local_id(1);
    __private const int gid = get_global_linear_id() / J_MDIMCD / J_NDIMCD;
    __private const int lid = get_local_linear_id();
    __private const int lsize = J_MDIMCD * J_NDIMCD;
    __private const float alpha = arg_alpha;
    __private const float beta = arg_beta;

    /**
      Register (float4):
          apd: J_MWID / 4 = 8 / 4 = 2
          bpd: J_MWID / 4 = 8 / 4 = 2
          cpd: J_NWID * J_MWID / 4 = 8 * 8 / 4 = 16
          20 registers in total.
     */
    __private float4 apd[J_MWID / J_VW];
    __private float4 bpd[J_NWID / J_VW];
    __private float4 cpd[J_NWID * J_MWID / J_VW];

    /**
      Local memory (float4):
      alm: J_WGDM * J_WGDK = 128 * 16 * 4B(float) = 8KB
      blm: J_WGDN * J_WGDK = 128 * 16 * 4B(float) = 8KB
      16KB local memory is used in total.
    */
    __local float4 alm[J_WGDM * J_WGDK / J_VW];
    __local float4 blm[J_WGDN * J_WGDK / J_VW];

    // Initialize private memory
    for (int _i = 0; _i < J_MWID * J_NWID / J_VW; _i++) {
        cpd[_i].x = 0;
        cpd[_i].y = 0;
        cpd[_i].z = 0;
        cpd[_i].w = 0;
    }

    // Loop over K
    bool a_direct = a_ld % J_VW == 0 && a_offset % J_VW == 0;
    bool b_direct = b_ld % J_VW == 0 && b_offset % J_VW == 0;
    int kwg = 0;
    for (; kwg < kSizeK; kwg += J_WGDK) {
        // Load A and B to local memory
        if (kSizeK - kwg >= J_WGDK && a_direct) {
            a_global_to_local_vectorize(agm, alm, a_offset, a_ld, kwg,
                                        a_transpose, mgrid, lid, kSizeM,
                                        kSizeK);
        } else {
            a_global_to_local_scalar(agm, alm, a_offset, a_ld, kwg, a_transpose,
                                     mgrid, lid, kSizeM, kSizeK);
        }
        if (kSizeK - kwg >= J_WGDK && b_direct) {
            b_global_to_local_vectorize(bgm, blm, b_offset, b_ld, kwg,
                                        b_transpose, ngrid, lid, kSizeN,
                                        kSizeK);
        } else {
            b_global_to_local_scalar(bgm, blm, b_offset, b_ld, kwg, b_transpose,
                                     ngrid, lid, kSizeN, kSizeK);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        __private int moffset = mlid;
        __private int noffset = nlid;
        for (int _kli = 0; _kli < J_WGDK; _kli++) {
            /** Load A and B from local memory to register */
            apd[0] = alm[moffset];
            apd[1] = alm[moffset + 16];
            bpd[0] = blm[noffset];
            bpd[1] = blm[noffset + 16];

            /** Calculate */
            cpd[0] += apd[0] * bpd[0].x;
            cpd[1] += apd[1] * bpd[0].x;
            cpd[2] += apd[0] * bpd[0].y;
            cpd[3] += apd[1] * bpd[0].y;
            cpd[4] += apd[0] * bpd[0].z;
            cpd[5] += apd[1] * bpd[0].z;
            cpd[6] += apd[0] * bpd[0].w;
            cpd[7] += apd[1] * bpd[0].w;
            cpd[8] += apd[0] * bpd[1].x;
            cpd[9] += apd[1] * bpd[1].x;
            cpd[10] += apd[0] * bpd[1].y;
            cpd[11] += apd[1] * bpd[1].y;
            cpd[12] += apd[0] * bpd[1].z;
            cpd[13] += apd[1] * bpd[1].z;
            cpd[14] += apd[0] * bpd[1].w;
            cpd[15] += apd[1] * bpd[1].w;

            moffset += 32;
            noffset += 32;
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Store C to global memory.
    // Scalar version is supported.
    // If add this part into an inline function, the performance will be worse.

    for (int _ni = 0; _ni < J_NWID; _ni++) {
        int idm = mlid * J_VW + mgrid * J_WGDM;
        int idn = ((_ni % J_VW) + (_ni / J_VW) * J_NDIMCD * J_VW + nlid * J_VW) +
                    ngrid * J_WGDN;
        float* cgm_ptr = (float*)cgm;
        int cid = idn + idm * c_ld + c_offset;
        int cpdid = _ni * (J_MWID / J_VW);
        if (idn < kSizeN) {
            // Only this way can
            if (idm < kSizeM) {
                cgm_ptr[cid] =
                    alpha * cpd[cpdid].x + beta * cgm_ptr[cid];
            }
            cid += c_ld;
            if (idm + 1 < kSizeM) {
                cgm_ptr[cid] =
                    alpha * cpd[cpdid].y + beta * cgm_ptr[cid];
            }
            cid += c_ld;
            if (idm + 2 < kSizeM) {
                cgm_ptr[cid ] =
                    alpha * cpd[cpdid].z + beta * cgm_ptr[cid];
            }
            cid += c_ld;
            if (idm + 3 < kSizeM) {
                cgm_ptr[cid] =
                    alpha * cpd[cpdid].w + beta * cgm_ptr[cid];
            }

            idm += J_MDIMCD * J_VW;
            cid += J_MDIMCD * J_VW * c_ld;
            cpdid++;
            if (idm + 3 < kSizeM) {
                cgm_ptr[cid] =
                    alpha * cpd[cpdid].w + beta * cgm_ptr[cid];
            }
            cid -= c_ld;
            if (idm + 2 < kSizeM) {
                cgm_ptr[cid] =
                    alpha * cpd[cpdid].z + beta * cgm_ptr[cid];
            }
            cid -= c_ld;
            if (idm + 1 < kSizeM) {
                cgm_ptr[cid] =
                    alpha * cpd[cpdid].y + beta * cgm_ptr[cid];
            }
            cid -= c_ld;
            if (idm < kSizeM) {
                cgm_ptr[cid] =
                    alpha * cpd[cpdid].x + beta * cgm_ptr[cid];
            }
        }
    }
}

)"