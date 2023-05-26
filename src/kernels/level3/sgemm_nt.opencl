R"(

__kernel void sgemm_directNTN(const int kSizeM, const int kSizeN, const int kSizeK,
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
            a_global_to_local_vectorizeN(agm, alm, a_offset, a_ld, kwg,
                                         a_transpose, mgrid, lid, kSizeM,
                                         kSizeK);
        } else {
            a_global_to_local_scalarN(agm, alm, a_offset, a_ld, kwg, a_transpose,
                                      mgrid, lid, kSizeM, kSizeK);
        }
        if (kSizeK - kwg >= J_WGDK && b_direct) {
            b_global_to_local_vectorizeT(bgm, blm, b_offset, b_ld, kwg,
                                         b_transpose, ngrid, lid, kSizeN,
                                         kSizeK);
        } else {
            b_global_to_local_scalarT(bgm, blm, b_offset, b_ld, kwg, b_transpose,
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

)"