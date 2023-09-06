R"(
//如果是128的整数倍，则使用对齐的方式，该文件的kernel都是对齐的实现
__kernel void hgemmnn_vv(const int kSizeM, const int kSizeN, const int kSizeK,
                      const half arg_alpha, const half arg_beta,
                      const __global half8* agm, const int a_offset,
                      const int a_ld, const __global half8* bgm,
                      const int b_offset, const int b_ld, __global half* cgm,
                      const int c_offset, const int c_ld, const int a_transpose,
                      const int b_transpose, const int c_transpose,
                      const int a_conjugate, const int b_conjugate) {
    // a_conjugate == b_conjugate == c_transpose = 0
    __private const int mgrid = get_global_id(0) / J_H_VV_MDIMCD;  // Groupid
    __private const int ngrid = get_global_id(1) / J_H_VV_NDIMCD;
    __private const int mlid = get_local_id(0);
    __private const int nlid = get_local_id(1);
    __private const int lid = mlid + nlid * 16;
    __private const int lsize = J_H_VV_MDIMCD * J_H_VV_NDIMCD;
    __private const float alpha = vload_half(0, &arg_alpha);
    __private const float beta = vload_half(0, &arg_beta);

    /**
      Register (float4):
          apd: J_H_VV_MWID / 4 = 8 / 4 = 2
          bpd: J_H_VV_MWID / 4 = 8 / 4 = 2
          cpd: J_H_VV_NWID * J_H_VV_MWID / 4 = 8 * 8 / 4 = 16
          20 registers in total.
     */
    __private float4 apd[2];
    __private float4 bpd[2];
    __private float4 cpd0[4];
    __private float4 cpd1[4];
    __private float4 cpd2[4];
    __private float4 cpd3[4];

    /**
      Local memory (float4):
      alm: J_H_VV_WGDM * J_H_VV_WGDK = 128 * 16 * 4B(float) = 8KB
      blm: J_H_VV_WGDN * J_H_VV_WGDK = 128 * 16 * 4B(float) = 8KB
      16KB local memory is used in total.
    */
    __local half alm[J_H_VV_WGDM * J_H_VV_WGDK];
    __local half blm[J_H_VV_WGDN * J_H_VV_WGDK];

    // Initialize private memory
    for (int _i = 0; _i < 8; _i++) {
        cpd0[_i].x = 0;
        cpd0[_i].y = 0;
        cpd0[_i].z = 0;
        cpd0[_i].w = 0;
        cpd1[_i].x = 0;
        cpd1[_i].y = 0;
        cpd1[_i].z = 0;
        cpd1[_i].w = 0;
    }

    // Loop over K
    int kwg = 0;
    for (; kwg < kSizeK; kwg += J_H_VV_WGDK) {
        // Load A and B to local memory
        barrier(CLK_LOCAL_MEM_FENCE);
        a_global_to_local_vectorizeN_vv(agm, alm, a_offset, a_ld, kwg,
                                        a_transpose, mgrid, lid, kSizeM,
                                        kSizeK);
        b_global_to_local_vectorizeN_vv(bgm, blm, b_offset, b_ld, kwg,
                                        b_transpose, ngrid, lid, kSizeN,
                                        kSizeK);
        barrier(CLK_LOCAL_MEM_FENCE);

        int moffset = mlid;
        int noffset = nlid;

        for (int _kli = 0; _kli < J_H_VV_WGDK; _kli++) {
            /** Load A and B from local memory to register */
            apd[0] = vload_half4(moffset, alm);
            apd[1] = vload_half4(moffset + 16, alm);
            bpd[0] = vload_half4(noffset, blm);
            bpd[1] = vload_half4(noffset + 16, blm);

            /** Calculate */
            cpd0[0] += apd[0] * bpd[0].x;
            cpd1[0] += apd[1] * bpd[0].x;
            cpd0[1] += apd[0] * bpd[0].y;
            cpd1[1] += apd[1] * bpd[0].y;
            cpd0[2] += apd[0] * bpd[0].z;
            cpd1[2] += apd[1] * bpd[0].z;
            cpd0[3] += apd[0] * bpd[0].w;
            cpd1[3] += apd[1] * bpd[0].w;
            cpd2[0] += apd[0] * bpd[1].x;
            cpd3[0] += apd[1] * bpd[1].x;
            cpd2[1] += apd[0] * bpd[1].y;
            cpd3[1] += apd[1] * bpd[1].y;
            cpd2[2] += apd[0] * bpd[1].z;
            cpd3[2] += apd[1] * bpd[1].z;
            cpd2[3] += apd[0] * bpd[1].w;
            cpd3[3] += apd[1] * bpd[1].w;

            moffset += 32;
            noffset += 32;
        }
    }
    
    // Store C to global memory.
    // Scalar version is supported.
    // If add this part into an inline function, the performance will be worse.
    for (int _ni = 0; _ni < 4; _ni++) {
        int idm = mlid * J_VV_VW + mgrid * J_H_VV_WGDM;
        int idn =
            ((_ni % J_VV_VW) + (_ni / J_VV_VW) * J_H_VV_NDIMCD * J_VV_VW + nlid * J_VV_VW) +
            ngrid * J_H_VV_WGDN;
        int cid = idm + idn * c_ld + c_offset;
        int cpdid = _ni;
        if (idn < kSizeN) {
            // Only this way we can
            if (idm < kSizeM) {
                __private float c = vload_half(cid, cgm);
                vstore_half(alpha * cpd0[cpdid].x + beta * c, cid, cgm);
            }
            if (idm + 1 < kSizeM) {
                __private float c = vload_half(cid + 1, cgm);
                vstore_half(alpha * cpd0[cpdid].y + beta * c, cid + 1, cgm);
            }
            if (idm + 2 < kSizeM) {
                __private float c = vload_half(cid + 2, cgm);
                vstore_half(alpha * cpd0[cpdid].z + beta * c, cid + 2, cgm);
            }
            if (idm + 3 < kSizeM) {
                __private float c = vload_half(cid + 3, cgm);
                vstore_half(alpha * cpd0[cpdid].w + beta * c, cid + 3, cgm);
            }

            idm += J_H_VV_MDIMCD * J_VV_VW;
            cid += J_H_VV_MDIMCD * J_VV_VW;
            if (idm < kSizeM) {
                __private float c = vload_half(cid, cgm);
                vstore_half(alpha * cpd1[cpdid].x + beta * c, cid, cgm);
            }
            if (idm + 1 < kSizeM) {
                __private float c = vload_half(cid + 1, cgm);
                vstore_half(alpha * cpd1[cpdid].y + beta * c, cid + 1, cgm);
            }
            if (idm + 2 < kSizeM) {
                __private float c = vload_half(cid + 2, cgm);
                vstore_half(alpha * cpd1[cpdid].z + beta * c, cid + 2, cgm);
            }
            if (idm + 3 < kSizeM) {
                __private float c = vload_half(cid + 3, cgm);
                vstore_half(alpha * cpd1[cpdid].w + beta * c, cid + 3, cgm);
            }
        }
    }


    for (int _ni = 4; _ni < 8; _ni++) {
        int idm = mlid * J_VV_VW + mgrid * J_H_VV_WGDM;
        int idn =
            ((_ni % J_VV_VW) + (_ni / J_VV_VW) * J_H_VV_NDIMCD * J_VV_VW + nlid * J_VV_VW) +
            ngrid * J_H_VV_WGDN;
        int cid = idm + idn * c_ld + c_offset;
        int cpdid = _ni - 4;
        if (idn < kSizeN) {
            // Only this way we can
            if (idm < kSizeM) {
                __private float c = vload_half(cid, cgm);
                vstore_half(alpha * cpd2[cpdid].x + beta * c, cid, cgm);
            }
            if (idm + 1 < kSizeM) {
                __private float c = vload_half(cid + 1, cgm);
                vstore_half(alpha * cpd2[cpdid].y + beta * c, cid + 1, cgm);
            }
            if (idm + 2 < kSizeM) {
                __private float c = vload_half(cid + 2, cgm);
                vstore_half(alpha * cpd2[cpdid].z + beta * c, cid + 2, cgm);
            }
            if (idm + 3 < kSizeM) {
                __private float c = vload_half(cid + 3, cgm);
                vstore_half(alpha * cpd2[cpdid].w + beta * c, cid + 3, cgm);
            }

            idm += J_H_VV_MDIMCD * J_VV_VW;
            cid += J_H_VV_MDIMCD * J_VV_VW;
            if (idm < kSizeM) {
                __private float c = vload_half(cid, cgm);
                vstore_half(alpha * cpd3[cpdid].x + beta * c, cid, cgm);
            }
            if (idm + 1 < kSizeM) {
                __private float c = vload_half(cid + 1, cgm);
                vstore_half(alpha * cpd3[cpdid].y + beta * c, cid + 1, cgm);
            }
            if (idm + 2 < kSizeM) {
                __private float c = vload_half(cid + 2, cgm);
                vstore_half(alpha * cpd3[cpdid].z + beta * c, cid + 2, cgm);
            }
            if (idm + 3 < kSizeM) {
                __private float c = vload_half(cid + 3, cgm);
                vstore_half(alpha * cpd3[cpdid].w + beta * c, cid + 3, cgm);
            }
        }
    }
}


__kernel void hgemmnt_lower_vv(const int kSizeM, const int kSizeN, const int kSizeK,
                      const half arg_alpha, const half arg_beta,
                      const __global half8* agm, const int a_offset,
                      const int a_ld, const __global half8* bgm,
                      const int b_offset, const int b_ld, __global half* cgm,
                      const int c_offset, const int c_ld, const int a_transpose,
                      const int b_transpose, const int c_transpose,
                      const int a_conjugate, const int b_conjugate, __global const int *idex_y, __global const int *idex_x, const int bid_base) {
    // a_conjugate == b_conjugate == c_transpose = 0
    // __private const int mgrid = get_global_id(0) / J_H_VV_MDIMCD; 
    // __private const int ngrid = get_global_id(1) / J_H_VV_NDIMCD;
    const int total_block_id = bid_base + get_group_id(0);
    __private const int mgrid = idex_y[total_block_id];
    __private const int ngrid = idex_x[total_block_id];
    __private const int mlid = get_local_id(0);
    __private const int nlid = get_local_id(1);
    __private const int lid = mlid + nlid * 16;
    __private const int lsize = J_H_VV_MDIMCD * J_H_VV_NDIMCD;
    __private const float alpha = vload_half(0, &arg_alpha);
    __private const float beta = vload_half(0, &arg_beta);

    /**
      Register (float4):
          apd: J_H_VV_MWID / 4 = 8 / 4 = 2
          bpd: J_H_VV_MWID / 4 = 8 / 4 = 2
          cpd: J_H_VV_NWID * J_H_VV_MWID / 4 = 8 * 8 / 4 = 16
          20 registers in total.
     */
    __private float4 apd[2];
    __private float4 bpd[2];
    __private float4 cpd0[4];
    __private float4 cpd1[4];
    __private float4 cpd2[4];
    __private float4 cpd3[4];

    /**
      Local memory (float4):
      alm: J_H_VV_WGDM * J_H_VV_WGDK = 128 * 16 * 4B(float) = 8KB
      blm: J_H_VV_WGDN * J_H_VV_WGDK = 128 * 16 * 4B(float) = 8KB
      16KB local memory is used in total.
    */
    __local half alm[J_H_VV_WGDM * J_H_VV_WGDK];
    __local half blm[J_H_VV_WGDN * J_H_VV_WGDK];

    // Initialize private memory
    for (int _i = 0; _i < 8; _i++) {
        cpd0[_i].x = 0;
        cpd0[_i].y = 0;
        cpd0[_i].z = 0;
        cpd0[_i].w = 0;
        cpd1[_i].x = 0;
        cpd1[_i].y = 0;
        cpd1[_i].z = 0;
        cpd1[_i].w = 0;
    }

    // Loop over K
    int kwg = 0;
    for (; kwg < kSizeK; kwg += J_H_VV_WGDK) {
        // Load A and B to local memory
        barrier(CLK_LOCAL_MEM_FENCE);
        a_global_to_local_vectorizeN_vv(agm, alm, a_offset, a_ld, kwg,
                                        a_transpose, mgrid, lid, kSizeM,
                                        kSizeK);
        b_global_to_local_vectorizeT_vv(bgm, blm, b_offset, b_ld, kwg,
                                        b_transpose, ngrid, lid, kSizeN,
                                        kSizeK);
        barrier(CLK_LOCAL_MEM_FENCE);

        int moffset = mlid;
        int noffset = nlid;

        for (int _kli = 0; _kli < J_H_VV_WGDK; _kli++) {
            /** Load A and B from local memory to register */
            apd[0] = vload_half4(moffset, alm);
            apd[1] = vload_half4(moffset + 16, alm);
            bpd[0] = vload_half4(noffset, blm);
            bpd[1] = vload_half4(noffset + 16, blm);

            /** Calculate */
            cpd0[0] += apd[0] * bpd[0].x;
            cpd1[0] += apd[1] * bpd[0].x;
            cpd0[1] += apd[0] * bpd[0].y;
            cpd1[1] += apd[1] * bpd[0].y;
            cpd0[2] += apd[0] * bpd[0].z;
            cpd1[2] += apd[1] * bpd[0].z;
            cpd0[3] += apd[0] * bpd[0].w;
            cpd1[3] += apd[1] * bpd[0].w;
            cpd2[0] += apd[0] * bpd[1].x;
            cpd3[0] += apd[1] * bpd[1].x;
            cpd2[1] += apd[0] * bpd[1].y;
            cpd3[1] += apd[1] * bpd[1].y;
            cpd2[2] += apd[0] * bpd[1].z;
            cpd3[2] += apd[1] * bpd[1].z;
            cpd2[3] += apd[0] * bpd[1].w;
            cpd3[3] += apd[1] * bpd[1].w;

            moffset += 32;
            noffset += 32;
        }
    }
    
    // Store C to global memory.
    // Scalar version is supported.
    // If add this part into an inline function, the performance will be worse.
    for (int _ni = 0; _ni < 4; _ni++) {
        int idm = mlid * J_VV_VW + mgrid * J_H_VV_WGDM;
        int idn =
            ((_ni % J_VV_VW) + (_ni / J_VV_VW) * J_H_VV_NDIMCD * J_VV_VW + nlid * J_VV_VW) +
            ngrid * J_H_VV_WGDN;
        int cid = idm + idn * c_ld + c_offset;
        int cpdid = _ni;
        int4 m_up = (int4)(idm) + (int4)(0,1,2,3);
        int4 m_low = (int4)(idm) + (int4)(J_H_VV_MDIMCD * J_VV_VW) +  (int4)(0,1,2,3);
        int4 m_up_ = (m_up < (int4)(kSizeM)) & (m_up >= (int4)(idn));
        int4 m_low_ = (m_low < (int4)(kSizeM)) & (m_low >= (int4)(idn));
        if (idn < kSizeN) {
            // Only this way we can
            if (m_up_.x) {
                __private float c = vload_half(cid, cgm);
                vstore_half(alpha * cpd0[cpdid].x + beta * c, cid, cgm);
            }
            if (m_up_.y) {
                __private float c = vload_half(cid + 1, cgm);
                vstore_half(alpha * cpd0[cpdid].y + beta * c, cid + 1, cgm);
            }
            if (m_up_.z) {
                __private float c = vload_half(cid + 2, cgm);
                vstore_half(alpha * cpd0[cpdid].z + beta * c, cid + 2, cgm);
            }
            if (m_up_.w) {
                __private float c = vload_half(cid + 3, cgm);
                vstore_half(alpha * cpd0[cpdid].w + beta * c, cid + 3, cgm);
            }

            idm += J_H_VV_MDIMCD * J_VV_VW;
            cid += J_H_VV_MDIMCD * J_VV_VW;
            if (m_low_.x) {
                __private float c = vload_half(cid, cgm);
                vstore_half(alpha * cpd1[cpdid].x + beta * c, cid, cgm);
            }
            if (m_low_.y) {
                __private float c = vload_half(cid + 1, cgm);
                vstore_half(alpha * cpd1[cpdid].y + beta * c, cid + 1, cgm);
            }
            if (m_low_.z) {
                __private float c = vload_half(cid + 2, cgm);
                vstore_half(alpha * cpd1[cpdid].z + beta * c, cid + 2, cgm);
            }
            if (m_low_.w) {
                __private float c = vload_half(cid + 3, cgm);
                vstore_half(alpha * cpd1[cpdid].w + beta * c, cid + 3, cgm);
            }
        }
    }


    for (int _ni = 4; _ni < 8; _ni++) {
        int idm = mlid * J_VV_VW + mgrid * J_H_VV_WGDM;
        int idn =
            ((_ni % J_VV_VW) + (_ni / J_VV_VW) * J_H_VV_NDIMCD * J_VV_VW + nlid * J_VV_VW) +
            ngrid * J_H_VV_WGDN;
        int cid = idm + idn * c_ld + c_offset;
        int cpdid = _ni - 4;
        int4 m_up = (int4)(idm) + (int4)(0,1,2,3);
        int4 m_low = (int4)(idm) + (int4)(J_H_VV_MDIMCD * J_VV_VW) +  (int4)(0,1,2,3);
        int4 m_up_ = (m_up < (int4)(kSizeM)) & (m_up >= (int4)(idn));
        int4 m_low_ = (m_low < (int4)(kSizeM)) & (m_low >= (int4)(idn));
        if (idn < kSizeN) {
            // Only this way we can
            if (m_up_.x) {
                __private float c = vload_half(cid, cgm);
                vstore_half(alpha * cpd2[cpdid].x + beta * c, cid, cgm);
            }
            if (m_up_.y) {
                __private float c = vload_half(cid + 1, cgm);
                vstore_half(alpha * cpd2[cpdid].y + beta * c, cid + 1, cgm);
            }
            if (m_up_.z) {
                __private float c = vload_half(cid + 2, cgm);
                vstore_half(alpha * cpd2[cpdid].z + beta * c, cid + 2, cgm);
            }
            if (m_up_.w) {
                __private float c = vload_half(cid + 3, cgm);
                vstore_half(alpha * cpd2[cpdid].w + beta * c, cid + 3, cgm);
            }

            idm += J_H_VV_MDIMCD * J_VV_VW;
            cid += J_H_VV_MDIMCD * J_VV_VW;
            if (m_low_.x) {
                __private float c = vload_half(cid, cgm);
                vstore_half(alpha * cpd3[cpdid].x + beta * c, cid, cgm);
            }
            if (m_low_.y) {
                __private float c = vload_half(cid + 1, cgm);
                vstore_half(alpha * cpd3[cpdid].y + beta * c, cid + 1, cgm);
            }
            if (m_low_.z) {
                __private float c = vload_half(cid + 2, cgm);
                vstore_half(alpha * cpd3[cpdid].z + beta * c, cid + 2, cgm);
            }
            if (m_low_.w) {
                __private float c = vload_half(cid + 3, cgm);
                vstore_half(alpha * cpd3[cpdid].w + beta * c, cid + 3, cgm);
            }
        }
    }
}

__kernel void hgemmnt_upper_vv(const int kSizeM, const int kSizeN, const int kSizeK,
                      const half arg_alpha, const half arg_beta,
                      const __global half8* agm, const int a_offset,
                      const int a_ld, const __global half8* bgm,
                      const int b_offset, const int b_ld, __global half* cgm,
                      const int c_offset, const int c_ld, const int a_transpose,
                      const int b_transpose, const int c_transpose,
                      const int a_conjugate, const int b_conjugate,__global const int *idex_y, __global const int *idex_x, const int bid_base) {
    // a_conjugate == b_conjugate == c_transpose = 0
    // __private const int mgrid = get_global_id(0) / J_H_VV_MDIMCD;  // Groupid
    // __private const int ngrid = get_global_id(1) / J_H_VV_NDIMCD;
    const int total_block_id = bid_base + get_group_id(0);
    __private const int mgrid = idex_y[total_block_id];
    __private const int ngrid = idex_x[total_block_id];

    __private const int mlid = get_local_id(0);
    __private const int nlid = get_local_id(1);
    __private const int lid = mlid + nlid * 16;
    __private const int lsize = J_H_VV_MDIMCD * J_H_VV_NDIMCD;
    __private const float alpha = vload_half(0, &arg_alpha);
    __private const float beta = vload_half(0, &arg_beta);

    /**
      Register (float4):
          apd: J_H_VV_MWID / 4 = 8 / 4 = 2
          bpd: J_H_VV_MWID / 4 = 8 / 4 = 2
          cpd: J_H_VV_NWID * J_H_VV_MWID / 4 = 8 * 8 / 4 = 16
          20 registers in total.
     */
    __private float4 apd[2];
    __private float4 bpd[2];
    __private float4 cpd0[4];
    __private float4 cpd1[4];
    __private float4 cpd2[4];
    __private float4 cpd3[4];

    /**
      Local memory (float4):
      alm: J_H_VV_WGDM * J_H_VV_WGDK = 128 * 16 * 4B(float) = 8KB
      blm: J_H_VV_WGDN * J_H_VV_WGDK = 128 * 16 * 4B(float) = 8KB
      16KB local memory is used in total.
    */
    __local half alm[J_H_VV_WGDM * J_H_VV_WGDK];
    __local half blm[J_H_VV_WGDN * J_H_VV_WGDK];

    // Initialize private memory
    for (int _i = 0; _i < 8; _i++) {
        cpd0[_i].x = 0;
        cpd0[_i].y = 0;
        cpd0[_i].z = 0;
        cpd0[_i].w = 0;
        cpd1[_i].x = 0;
        cpd1[_i].y = 0;
        cpd1[_i].z = 0;
        cpd1[_i].w = 0;
    }

    // Loop over K
    int kwg = 0;
    for (; kwg < kSizeK; kwg += J_H_VV_WGDK) {
        // Load A and B to local memory
        barrier(CLK_LOCAL_MEM_FENCE);
        a_global_to_local_vectorizeN_vv(agm, alm, a_offset, a_ld, kwg,
                                        a_transpose, mgrid, lid, kSizeM,
                                        kSizeK);
        b_global_to_local_vectorizeT_vv(bgm, blm, b_offset, b_ld, kwg,
                                        b_transpose, ngrid, lid, kSizeN,
                                        kSizeK);
        barrier(CLK_LOCAL_MEM_FENCE);

        int moffset = mlid;
        int noffset = nlid;

        for (int _kli = 0; _kli < J_H_VV_WGDK; _kli++) {
            /** Load A and B from local memory to register */
            apd[0] = vload_half4(moffset, alm);
            apd[1] = vload_half4(moffset + 16, alm);
            bpd[0] = vload_half4(noffset, blm);
            bpd[1] = vload_half4(noffset + 16, blm);

            /** Calculate */
            cpd0[0] += apd[0] * bpd[0].x;
            cpd1[0] += apd[1] * bpd[0].x;
            cpd0[1] += apd[0] * bpd[0].y;
            cpd1[1] += apd[1] * bpd[0].y;
            cpd0[2] += apd[0] * bpd[0].z;
            cpd1[2] += apd[1] * bpd[0].z;
            cpd0[3] += apd[0] * bpd[0].w;
            cpd1[3] += apd[1] * bpd[0].w;
            cpd2[0] += apd[0] * bpd[1].x;
            cpd3[0] += apd[1] * bpd[1].x;
            cpd2[1] += apd[0] * bpd[1].y;
            cpd3[1] += apd[1] * bpd[1].y;
            cpd2[2] += apd[0] * bpd[1].z;
            cpd3[2] += apd[1] * bpd[1].z;
            cpd2[3] += apd[0] * bpd[1].w;
            cpd3[3] += apd[1] * bpd[1].w;

            moffset += 32;
            noffset += 32;
        }
    }
    
    // Store C to global memory.
    // Scalar version is supported.
    // If add this part into an inline function, the performance will be worse.
    for (int _ni = 0; _ni < 4; _ni++) {
        int idm = mlid * J_VV_VW + mgrid * J_H_VV_WGDM;
        int idn =
            ((_ni % J_VV_VW) + (_ni / J_VV_VW) * J_H_VV_NDIMCD * J_VV_VW + nlid * J_VV_VW) +
            ngrid * J_H_VV_WGDN;
        int cid = idm + idn * c_ld + c_offset;
        int cpdid = _ni;
        int4 m_up = (int4)(idm) + (int4)(0,1,2,3);
        int4 m_low = (int4)(idm) + (int4)(J_H_VV_MDIMCD * J_VV_VW) +  (int4)(0,1,2,3);
        int4 m_up_ = (m_up < (int4)(kSizeM)) & (m_up <= (int4)(idn));
        int4 m_low_ = (m_low < (int4)(kSizeM)) & (m_low <= (int4)(idn));
        if (idn < kSizeN) {
            // Only this way we can
            if (m_up_.x) {
                __private float c = vload_half(cid, cgm);
                vstore_half(alpha * cpd0[cpdid].x + beta * c, cid, cgm);
            }
            if (m_up_.y) {
                __private float c = vload_half(cid + 1, cgm);
                vstore_half(alpha * cpd0[cpdid].y + beta * c, cid + 1, cgm);
            }
            if (m_up_.z) {
                __private float c = vload_half(cid + 2, cgm);
                vstore_half(alpha * cpd0[cpdid].z + beta * c, cid + 2, cgm);
            }
            if (m_up_.w) {
                __private float c = vload_half(cid + 3, cgm);
                vstore_half(alpha * cpd0[cpdid].w + beta * c, cid + 3, cgm);
            }

            idm += J_H_VV_MDIMCD * J_VV_VW;
            cid += J_H_VV_MDIMCD * J_VV_VW;
            if (m_low_.x) {
                __private float c = vload_half(cid, cgm);
                vstore_half(alpha * cpd1[cpdid].x + beta * c, cid, cgm);
            }
            if (m_low_.y) {
                __private float c = vload_half(cid + 1, cgm);
                vstore_half(alpha * cpd1[cpdid].y + beta * c, cid + 1, cgm);
            }
            if (m_low_.z) {
                __private float c = vload_half(cid + 2, cgm);
                vstore_half(alpha * cpd1[cpdid].z + beta * c, cid + 2, cgm);
            }
            if (m_low_.w) {
                __private float c = vload_half(cid + 3, cgm);
                vstore_half(alpha * cpd1[cpdid].w + beta * c, cid + 3, cgm);
            }
        }
    }


    for (int _ni = 4; _ni < 8; _ni++) {
        int idm = mlid * J_VV_VW + mgrid * J_H_VV_WGDM;
        int idn =
            ((_ni % J_VV_VW) + (_ni / J_VV_VW) * J_H_VV_NDIMCD * J_VV_VW + nlid * J_VV_VW) +
            ngrid * J_H_VV_WGDN;
        int cid = idm + idn * c_ld + c_offset;
        int cpdid = _ni - 4;
        int4 m_up = (int4)(idm) + (int4)(0,1,2,3);
        int4 m_low = (int4)(idm) + (int4)(J_H_VV_MDIMCD * J_VV_VW) +  (int4)(0,1,2,3);
        int4 m_up_ = (m_up < (int4)(kSizeM)) & (m_up <= (int4)(idn));
        int4 m_low_ = (m_low < (int4)(kSizeM)) & (m_low <= (int4)(idn));
        if (idn < kSizeN) {
            // Only this way we can
            if (m_up_.x) {
                __private float c = vload_half(cid, cgm);
                vstore_half(alpha * cpd2[cpdid].x + beta * c, cid, cgm);
            }
            if (m_up_.y) {
                __private float c = vload_half(cid + 1, cgm);
                vstore_half(alpha * cpd2[cpdid].y + beta * c, cid + 1, cgm);
            }
            if (m_up_.z) {
                __private float c = vload_half(cid + 2, cgm);
                vstore_half(alpha * cpd2[cpdid].z + beta * c, cid + 2, cgm);
            }
            if (m_up_.w) {
                __private float c = vload_half(cid + 3, cgm);
                vstore_half(alpha * cpd2[cpdid].w + beta * c, cid + 3, cgm);
            }

            idm += J_H_VV_MDIMCD * J_VV_VW;
            cid += J_H_VV_MDIMCD * J_VV_VW;
            if (m_low_.x) {
                __private float c = vload_half(cid, cgm);
                vstore_half(alpha * cpd3[cpdid].x + beta * c, cid, cgm);
            }
            if (m_low_.y) {
                __private float c = vload_half(cid + 1, cgm);
                vstore_half(alpha * cpd3[cpdid].y + beta * c, cid + 1, cgm);
            }
            if (m_low_.z) {
                __private float c = vload_half(cid + 2, cgm);
                vstore_half(alpha * cpd3[cpdid].z + beta * c, cid + 2, cgm);
            }
            if (m_low_.w) {
                __private float c = vload_half(cid + 3, cgm);
                vstore_half(alpha * cpd3[cpdid].w + beta * c, cid + 3, cgm);
            }
        }
    }
}




__kernel void hgemmtn_lower_vv(const int kSizeM, const int kSizeN, const int kSizeK,
                      const half arg_alpha, const half arg_beta,
                      const __global half8* agm, const int a_offset,
                      const int a_ld, const __global half8* bgm,
                      const int b_offset, const int b_ld, __global half* cgm,
                      const int c_offset, const int c_ld, const int a_transpose,
                      const int b_transpose, const int c_transpose,
                      const int a_conjugate, const int b_conjugate, __global const int *idex_y, __global const int *idex_x, const int bid_base) {
    // a_conjugate == b_conjugate == c_transpose = 0
    // __private const int mgrid = get_global_id(0) / J_H_VV_MDIMCD;  // Groupid
    // __private const int ngrid = get_global_id(1) / J_H_VV_NDIMCD;

    const int total_block_id = bid_base + get_group_id(0);
    __private const int mgrid = idex_y[total_block_id];
    __private const int ngrid = idex_x[total_block_id];
    //printf("y x: %d %d\n",mgrid, ngrid);
    
    __private const int mlid = get_local_id(0);
    __private const int nlid = get_local_id(1);
    __private const int lid = mlid + nlid * 16;
    __private const int lsize = J_H_VV_MDIMCD * J_H_VV_NDIMCD;
    __private const float alpha = vload_half(0, &arg_alpha);
    __private const float beta = vload_half(0, &arg_beta);

    /**
      Register (float4):
          apd: J_H_VV_MWID / 4 = 8 / 4 = 2
          bpd: J_H_VV_MWID / 4 = 8 / 4 = 2
          cpd: J_H_VV_NWID * J_H_VV_MWID / 4 = 8 * 8 / 4 = 16
          20 registers in total.
     */
    __private float4 apd[2];
    __private float4 bpd[2];
    __private float4 cpd0[4];
    __private float4 cpd1[4];
    __private float4 cpd2[4];
    __private float4 cpd3[4];

    /**
      Local memory (float4):
      alm: J_H_VV_WGDM * J_H_VV_WGDK = 128 * 16 * 4B(float) = 8KB
      blm: J_H_VV_WGDN * J_H_VV_WGDK = 128 * 16 * 4B(float) = 8KB
      16KB local memory is used in total.
    */
    __local half alm[J_H_VV_WGDM * J_H_VV_WGDK];
    __local half blm[J_H_VV_WGDN * J_H_VV_WGDK];

    // Initialize private memory
    for (int _i = 0; _i < 8; _i++) {
        cpd0[_i].x = 0;
        cpd0[_i].y = 0;
        cpd0[_i].z = 0;
        cpd0[_i].w = 0;
        cpd1[_i].x = 0;
        cpd1[_i].y = 0;
        cpd1[_i].z = 0;
        cpd1[_i].w = 0;
    }

    // Loop over K
    int kwg = 0;
    for (; kwg < kSizeK; kwg += J_H_VV_WGDK) {
        // Load A and B to local memory
        barrier(CLK_LOCAL_MEM_FENCE);
        a_global_to_local_vectorizeT_vv(agm, alm, a_offset, a_ld, kwg,
                                        a_transpose, mgrid, lid, kSizeM,
                                        kSizeK);
        b_global_to_local_vectorizeN_vv(bgm, blm, b_offset, b_ld, kwg,
                                        b_transpose, ngrid, lid, kSizeN,
                                        kSizeK);
        barrier(CLK_LOCAL_MEM_FENCE);

        int moffset = mlid;
        int noffset = nlid;

        for (int _kli = 0; _kli < J_H_VV_WGDK; _kli++) {
            /** Load A and B from local memory to register */
            apd[0] = vload_half4(moffset, alm);
            apd[1] = vload_half4(moffset + 16, alm);
            bpd[0] = vload_half4(noffset, blm);
            bpd[1] = vload_half4(noffset + 16, blm);

            /** Calculate */
            cpd0[0] += apd[0] * bpd[0].x;
            cpd1[0] += apd[1] * bpd[0].x;
            cpd0[1] += apd[0] * bpd[0].y;
            cpd1[1] += apd[1] * bpd[0].y;
            cpd0[2] += apd[0] * bpd[0].z;
            cpd1[2] += apd[1] * bpd[0].z;
            cpd0[3] += apd[0] * bpd[0].w;
            cpd1[3] += apd[1] * bpd[0].w;
            cpd2[0] += apd[0] * bpd[1].x;
            cpd3[0] += apd[1] * bpd[1].x;
            cpd2[1] += apd[0] * bpd[1].y;
            cpd3[1] += apd[1] * bpd[1].y;
            cpd2[2] += apd[0] * bpd[1].z;
            cpd3[2] += apd[1] * bpd[1].z;
            cpd2[3] += apd[0] * bpd[1].w;
            cpd3[3] += apd[1] * bpd[1].w;

            moffset += 32;
            noffset += 32;
        }
    }
    
    // Store C to global memory.
    // Scalar version is supported.
    // If add this part into an inline function, the performance will be worse.
    for (int _ni = 0; _ni < 4; _ni++) {
        int idm = mlid * J_VV_VW + mgrid * J_H_VV_WGDM;
        int idn =
            ((_ni % J_VV_VW) + (_ni / J_VV_VW) * J_H_VV_NDIMCD * J_VV_VW + nlid * J_VV_VW) +
            ngrid * J_H_VV_WGDN;
        int cid = idm + idn * c_ld + c_offset;
        int cpdid = _ni;
        int4 m_up = (int4)(idm) + (int4)(0,1,2,3);
        int4 m_low = (int4)(idm) + (int4)(J_H_VV_MDIMCD * J_VV_VW) +  (int4)(0,1,2,3);
        int4 m_up_ = (m_up < (int4)(kSizeM)) & (m_up >= (int4)(idn));
        int4 m_low_ = (m_low < (int4)(kSizeM)) & (m_low >= (int4)(idn));
        if (idn < kSizeN) {
            // Only this way we can
            if (m_up_.x) {
                __private float c = vload_half(cid, cgm);
                vstore_half(alpha * cpd0[cpdid].x + beta * c, cid, cgm);
            }
            if (m_up_.y) {
                __private float c = vload_half(cid + 1, cgm);
                vstore_half(alpha * cpd0[cpdid].y + beta * c, cid + 1, cgm);
            }
            if (m_up_.z) {
                __private float c = vload_half(cid + 2, cgm);
                vstore_half(alpha * cpd0[cpdid].z + beta * c, cid + 2, cgm);
            }
            if (m_up_.w) {
                __private float c = vload_half(cid + 3, cgm);
                vstore_half(alpha * cpd0[cpdid].w + beta * c, cid + 3, cgm);
            }

            idm += J_H_VV_MDIMCD * J_VV_VW;
            cid += J_H_VV_MDIMCD * J_VV_VW;
            if (m_low_.x) {
                __private float c = vload_half(cid, cgm);
                vstore_half(alpha * cpd1[cpdid].x + beta * c, cid, cgm);
            }
            if (m_low_.y) {
                __private float c = vload_half(cid + 1, cgm);
                vstore_half(alpha * cpd1[cpdid].y + beta * c, cid + 1, cgm);
            }
            if (m_low_.z) {
                __private float c = vload_half(cid + 2, cgm);
                vstore_half(alpha * cpd1[cpdid].z + beta * c, cid + 2, cgm);
            }
            if (m_low_.w) {
                __private float c = vload_half(cid + 3, cgm);
                vstore_half(alpha * cpd1[cpdid].w + beta * c, cid + 3, cgm);
            }
        }
    }


    for (int _ni = 4; _ni < 8; _ni++) {
        int idm = mlid * J_VV_VW + mgrid * J_H_VV_WGDM;
        int idn =
            ((_ni % J_VV_VW) + (_ni / J_VV_VW) * J_H_VV_NDIMCD * J_VV_VW + nlid * J_VV_VW) +
            ngrid * J_H_VV_WGDN;
        int cid = idm + idn * c_ld + c_offset;
        int cpdid = _ni - 4;
        int4 m_up = (int4)(idm) + (int4)(0,1,2,3);
        int4 m_low = (int4)(idm) + (int4)(J_H_VV_MDIMCD * J_VV_VW) +  (int4)(0,1,2,3);
        int4 m_up_ = (m_up < (int4)(kSizeM)) & (m_up >= (int4)(idn));
        int4 m_low_ = (m_low < (int4)(kSizeM)) & (m_low >= (int4)(idn));
        if (idn < kSizeN) {
            // Only this way we can
            if (m_up_.x) {
                __private float c = vload_half(cid, cgm);
                vstore_half(alpha * cpd2[cpdid].x + beta * c, cid, cgm);
            }
            if (m_up_.y) {
                __private float c = vload_half(cid + 1, cgm);
                vstore_half(alpha * cpd2[cpdid].y + beta * c, cid + 1, cgm);
            }
            if (m_up_.z) {
                __private float c = vload_half(cid + 2, cgm);
                vstore_half(alpha * cpd2[cpdid].z + beta * c, cid + 2, cgm);
            }
            if (m_up_.w) {
                __private float c = vload_half(cid + 3, cgm);
                vstore_half(alpha * cpd2[cpdid].w + beta * c, cid + 3, cgm);
            }

            idm += J_H_VV_MDIMCD * J_VV_VW;
            cid += J_H_VV_MDIMCD * J_VV_VW;
            if (m_low_.x) {
                __private float c = vload_half(cid, cgm);
                vstore_half(alpha * cpd3[cpdid].x + beta * c, cid, cgm);
            }
            if (m_low_.y) {
                __private float c = vload_half(cid + 1, cgm);
                vstore_half(alpha * cpd3[cpdid].y + beta * c, cid + 1, cgm);
            }
            if (m_low_.z) {
                __private float c = vload_half(cid + 2, cgm);
                vstore_half(alpha * cpd3[cpdid].z + beta * c, cid + 2, cgm);
            }
            if (m_low_.w) {
                __private float c = vload_half(cid + 3, cgm);
                vstore_half(alpha * cpd3[cpdid].w + beta * c, cid + 3, cgm);
            }
        }
    }
}


__kernel void hgemmtn_upper_vv(const int kSizeM, const int kSizeN, const int kSizeK,
                      const half arg_alpha, const half arg_beta,
                      const __global half8* agm, const int a_offset,
                      const int a_ld, const __global half8* bgm,
                      const int b_offset, const int b_ld, __global half* cgm,
                      const int c_offset, const int c_ld, const int a_transpose,
                      const int b_transpose, const int c_transpose,
                      const int a_conjugate, const int b_conjugate, __global const int *idex_y, __global const int *idex_x, const int bid_base) {
    // a_conjugate == b_conjugate == c_transpose = 0
    // __private const int mgrid = get_global_id(0) / J_H_VV_MDIMCD;  // Groupid
    // __private const int ngrid = get_global_id(1) / J_H_VV_NDIMCD;
    
    const int total_block_id = bid_base + get_group_id(0);
    __private const int mgrid = idex_y[total_block_id];
    __private const int ngrid = idex_x[total_block_id];

    __private const int mlid = get_local_id(0);
    __private const int nlid = get_local_id(1);
    __private const int lid = mlid + nlid * 16;
    __private const int lsize = J_H_VV_MDIMCD * J_H_VV_NDIMCD;
    __private const float alpha = vload_half(0, &arg_alpha);
    __private const float beta = vload_half(0, &arg_beta);

    /**
      Register (float4):
          apd: J_H_VV_MWID / 4 = 8 / 4 = 2
          bpd: J_H_VV_MWID / 4 = 8 / 4 = 2
          cpd: J_H_VV_NWID * J_H_VV_MWID / 4 = 8 * 8 / 4 = 16
          20 registers in total.
     */
    __private float4 apd[2];
    __private float4 bpd[2];
    __private float4 cpd0[4];
    __private float4 cpd1[4];
    __private float4 cpd2[4];
    __private float4 cpd3[4];

    /**
      Local memory (float4):
      alm: J_H_VV_WGDM * J_H_VV_WGDK = 128 * 16 * 4B(float) = 8KB
      blm: J_H_VV_WGDN * J_H_VV_WGDK = 128 * 16 * 4B(float) = 8KB
      16KB local memory is used in total.
    */
    __local half alm[J_H_VV_WGDM * J_H_VV_WGDK];
    __local half blm[J_H_VV_WGDN * J_H_VV_WGDK];

    // Initialize private memory
    for (int _i = 0; _i < 8; _i++) {
        cpd0[_i].x = 0;
        cpd0[_i].y = 0;
        cpd0[_i].z = 0;
        cpd0[_i].w = 0;
        cpd1[_i].x = 0;
        cpd1[_i].y = 0;
        cpd1[_i].z = 0;
        cpd1[_i].w = 0;
    }

    // Loop over K
    int kwg = 0;
    for (; kwg < kSizeK; kwg += J_H_VV_WGDK) {
        // Load A and B to local memory
        barrier(CLK_LOCAL_MEM_FENCE);
        a_global_to_local_vectorizeT_vv(agm, alm, a_offset, a_ld, kwg,
                                        a_transpose, mgrid, lid, kSizeM,
                                        kSizeK);
        b_global_to_local_vectorizeN_vv(bgm, blm, b_offset, b_ld, kwg,
                                        b_transpose, ngrid, lid, kSizeN,
                                        kSizeK);
        barrier(CLK_LOCAL_MEM_FENCE);

        int moffset = mlid;
        int noffset = nlid;

        for (int _kli = 0; _kli < J_H_VV_WGDK; _kli++) {
            /** Load A and B from local memory to register */
            apd[0] = vload_half4(moffset, alm);
            apd[1] = vload_half4(moffset + 16, alm);
            bpd[0] = vload_half4(noffset, blm);
            bpd[1] = vload_half4(noffset + 16, blm);

            /** Calculate */
            cpd0[0] += apd[0] * bpd[0].x;
            cpd1[0] += apd[1] * bpd[0].x;
            cpd0[1] += apd[0] * bpd[0].y;
            cpd1[1] += apd[1] * bpd[0].y;
            cpd0[2] += apd[0] * bpd[0].z;
            cpd1[2] += apd[1] * bpd[0].z;
            cpd0[3] += apd[0] * bpd[0].w;
            cpd1[3] += apd[1] * bpd[0].w;
            cpd2[0] += apd[0] * bpd[1].x;
            cpd3[0] += apd[1] * bpd[1].x;
            cpd2[1] += apd[0] * bpd[1].y;
            cpd3[1] += apd[1] * bpd[1].y;
            cpd2[2] += apd[0] * bpd[1].z;
            cpd3[2] += apd[1] * bpd[1].z;
            cpd2[3] += apd[0] * bpd[1].w;
            cpd3[3] += apd[1] * bpd[1].w;

            moffset += 32;
            noffset += 32;
        }
    }
    
    // Store C to global memory.
    // Scalar version is supported.
    // If add this part into an inline function, the performance will be worse.
    for (int _ni = 0; _ni < 4; _ni++) {
        int idm = mlid * J_VV_VW + mgrid * J_H_VV_WGDM;
        int idn =
            ((_ni % J_VV_VW) + (_ni / J_VV_VW) * J_H_VV_NDIMCD * J_VV_VW + nlid * J_VV_VW) +
            ngrid * J_H_VV_WGDN;
        int cid = idm + idn * c_ld + c_offset;
        int cpdid = _ni;
        int4 m_up = (int4)(idm) + (int4)(0,1,2,3);
        int4 m_low = (int4)(idm) + (int4)(J_H_VV_MDIMCD * J_VV_VW) +  (int4)(0,1,2,3);
        int4 m_up_ = (m_up < (int4)(kSizeM)) & (m_up <= (int4)(idn));
        int4 m_low_ = (m_low < (int4)(kSizeM)) & (m_low <= (int4)(idn));
        if (idn < kSizeN) {
            // Only this way we can
            if (m_up_.x) {
                __private float c = vload_half(cid, cgm);
                vstore_half(alpha * cpd0[cpdid].x + beta * c, cid, cgm);
            }
            if (m_up_.y) {
                __private float c = vload_half(cid + 1, cgm);
                vstore_half(alpha * cpd0[cpdid].y + beta * c, cid + 1, cgm);
            }
            if (m_up_.z) {
                __private float c = vload_half(cid + 2, cgm);
                vstore_half(alpha * cpd0[cpdid].z + beta * c, cid + 2, cgm);
            }
            if (m_up_.w) {
                __private float c = vload_half(cid + 3, cgm);
                vstore_half(alpha * cpd0[cpdid].w + beta * c, cid + 3, cgm);
            }

            idm += J_H_VV_MDIMCD * J_VV_VW;
            cid += J_H_VV_MDIMCD * J_VV_VW;
            if (m_low_.x) {
                __private float c = vload_half(cid, cgm);
                vstore_half(alpha * cpd1[cpdid].x + beta * c, cid, cgm);
            }
            if (m_low_.y) {
                __private float c = vload_half(cid + 1, cgm);
                vstore_half(alpha * cpd1[cpdid].y + beta * c, cid + 1, cgm);
            }
            if (m_low_.z) {
                __private float c = vload_half(cid + 2, cgm);
                vstore_half(alpha * cpd1[cpdid].z + beta * c, cid + 2, cgm);
            }
            if (m_low_.w) {
                __private float c = vload_half(cid + 3, cgm);
                vstore_half(alpha * cpd1[cpdid].w + beta * c, cid + 3, cgm);
            }
        }
    }


    for (int _ni = 4; _ni < 8; _ni++) {
        int idm = mlid * J_VV_VW + mgrid * J_H_VV_WGDM;
        int idn =
            ((_ni % J_VV_VW) + (_ni / J_VV_VW) * J_H_VV_NDIMCD * J_VV_VW + nlid * J_VV_VW) +
            ngrid * J_H_VV_WGDN;
        int cid = idm + idn * c_ld + c_offset;
        int cpdid = _ni - 4;
        int4 m_up = (int4)(idm) + (int4)(0,1,2,3);
        int4 m_low = (int4)(idm) + (int4)(J_H_VV_MDIMCD * J_VV_VW) +  (int4)(0,1,2,3);
        int4 m_up_ = (m_up < (int4)(kSizeM)) & (m_up <= (int4)(idn));
        int4 m_low_ = (m_low < (int4)(kSizeM)) & (m_low <= (int4)(idn));
        if (idn < kSizeN) {
            // Only this way we can
            if (m_up_.x) {
                __private float c = vload_half(cid, cgm);
                vstore_half(alpha * cpd2[cpdid].x + beta * c, cid, cgm);
            }
            if (m_up_.y) {
                __private float c = vload_half(cid + 1, cgm);
                vstore_half(alpha * cpd2[cpdid].y + beta * c, cid + 1, cgm);
            }
            if (m_up_.z) {
                __private float c = vload_half(cid + 2, cgm);
                vstore_half(alpha * cpd2[cpdid].z + beta * c, cid + 2, cgm);
            }
            if (m_up_.w) {
                __private float c = vload_half(cid + 3, cgm);
                vstore_half(alpha * cpd2[cpdid].w + beta * c, cid + 3, cgm);
            }

            idm += J_H_VV_MDIMCD * J_VV_VW;
            cid += J_H_VV_MDIMCD * J_VV_VW;
            if (m_low_.x) {
                __private float c = vload_half(cid, cgm);
                vstore_half(alpha * cpd3[cpdid].x + beta * c, cid, cgm);
            }
            if (m_low_.y) {
                __private float c = vload_half(cid + 1, cgm);
                vstore_half(alpha * cpd3[cpdid].y + beta * c, cid + 1, cgm);
            }
            if (m_low_.z) {
                __private float c = vload_half(cid + 2, cgm);
                vstore_half(alpha * cpd3[cpdid].z + beta * c, cid + 2, cgm);
            }
            if (m_low_.w) {
                __private float c = vload_half(cid + 3, cgm);
                vstore_half(alpha * cpd3[cpdid].w + beta * c, cid + 3, cgm);
            }
        }
    }
}



__kernel void hgemmtt_vv(const int kSizeM, const int kSizeN, const int kSizeK,
                      const half arg_alpha, const half arg_beta,
                      const __global half8* agm, const int a_offset,
                      const int a_ld, const __global half8* bgm,
                      const int b_offset, const int b_ld, __global half* cgm,
                      const int c_offset, const int c_ld, const int a_transpose,
                      const int b_transpose, const int c_transpose,
                      const int a_conjugate, const int b_conjugate) {
    // a_conjugate == b_conjugate == c_transpose = 0
    __private const int mgrid = get_global_id(0) / J_H_VV_MDIMCD;  // Groupid
    __private const int ngrid = get_global_id(1) / J_H_VV_NDIMCD;
    __private const int mlid = get_local_id(0);
    __private const int nlid = get_local_id(1);
    __private const int lid = mlid + nlid * 16;
    __private const int lsize = J_H_VV_MDIMCD * J_H_VV_NDIMCD;
    __private const float alpha = vload_half(0, &arg_alpha);
    __private const float beta = vload_half(0, &arg_beta);

    /**
      Register (float4):
          apd: J_H_VV_MWID / 4 = 8 / 4 = 2
          bpd: J_H_VV_MWID / 4 = 8 / 4 = 2
          cpd: J_H_VV_NWID * J_H_VV_MWID / 4 = 8 * 8 / 4 = 16
          20 registers in total.
     */
    __private float4 apd[2];
    __private float4 bpd[2];
    __private float4 cpd0[4];
    __private float4 cpd1[4];
    __private float4 cpd2[4];
    __private float4 cpd3[4];

    /**
      Local memory (float4):
      alm: J_H_VV_WGDM * J_H_VV_WGDK = 128 * 16 * 4B(float) = 8KB
      blm: J_H_VV_WGDN * J_H_VV_WGDK = 128 * 16 * 4B(float) = 8KB
      16KB local memory is used in total.
    */
    __local half alm[J_H_VV_WGDM * J_H_VV_WGDK];
    __local half blm[J_H_VV_WGDN * J_H_VV_WGDK];

    // Initialize private memory
    for (int _i = 0; _i < 8; _i++) {
        cpd0[_i].x = 0;
        cpd0[_i].y = 0;
        cpd0[_i].z = 0;
        cpd0[_i].w = 0;
        cpd1[_i].x = 0;
        cpd1[_i].y = 0;
        cpd1[_i].z = 0;
        cpd1[_i].w = 0;
    }

    // Loop over K
    int kwg = 0;
    for (; kwg < kSizeK; kwg += J_H_VV_WGDK) {
        // Load A and B to local memory
        barrier(CLK_LOCAL_MEM_FENCE);
        a_global_to_local_vectorizeT_vv(agm, alm, a_offset, a_ld, kwg,
                                        a_transpose, mgrid, lid, kSizeM,
                                        kSizeK);
        b_global_to_local_vectorizeT_vv(bgm, blm, b_offset, b_ld, kwg,
                                        b_transpose, ngrid, lid, kSizeN,
                                        kSizeK);
        barrier(CLK_LOCAL_MEM_FENCE);

        int moffset = mlid;
        int noffset = nlid;

        for (int _kli = 0; _kli < J_H_VV_WGDK; _kli++) {
            /** Load A and B from local memory to register */
            apd[0] = vload_half4(moffset, alm);
            apd[1] = vload_half4(moffset + 16, alm);
            bpd[0] = vload_half4(noffset, blm);
            bpd[1] = vload_half4(noffset + 16, blm);

            /** Calculate */
            cpd0[0] += apd[0] * bpd[0].x;
            cpd1[0] += apd[1] * bpd[0].x;
            cpd0[1] += apd[0] * bpd[0].y;
            cpd1[1] += apd[1] * bpd[0].y;
            cpd0[2] += apd[0] * bpd[0].z;
            cpd1[2] += apd[1] * bpd[0].z;
            cpd0[3] += apd[0] * bpd[0].w;
            cpd1[3] += apd[1] * bpd[0].w;
            cpd2[0] += apd[0] * bpd[1].x;
            cpd3[0] += apd[1] * bpd[1].x;
            cpd2[1] += apd[0] * bpd[1].y;
            cpd3[1] += apd[1] * bpd[1].y;
            cpd2[2] += apd[0] * bpd[1].z;
            cpd3[2] += apd[1] * bpd[1].z;
            cpd2[3] += apd[0] * bpd[1].w;
            cpd3[3] += apd[1] * bpd[1].w;

            moffset += 32;
            noffset += 32;
        }
    }
    
    // Store C to global memory.
    // Scalar version is supported.
    // If add this part into an inline function, the performance will be worse.
    for (int _ni = 0; _ni < 4; _ni++) {
        int idm = mlid * J_VV_VW + mgrid * J_H_VV_WGDM;
        int idn =
            ((_ni % J_VV_VW) + (_ni / J_VV_VW) * J_H_VV_NDIMCD * J_VV_VW + nlid * J_VV_VW) +
            ngrid * J_H_VV_WGDN;
        int cid = idm + idn * c_ld + c_offset;
        int cpdid = _ni;
        if (idn < kSizeN) {
            // Only this way we can
            if (idm < kSizeM) {
                __private float c = vload_half(cid, cgm);
                vstore_half(alpha * cpd0[cpdid].x + beta * c, cid, cgm);
            }
            if (idm + 1 < kSizeM) {
                __private float c = vload_half(cid + 1, cgm);
                vstore_half(alpha * cpd0[cpdid].y + beta * c, cid + 1, cgm);
            }
            if (idm + 2 < kSizeM) {
                __private float c = vload_half(cid + 2, cgm);
                vstore_half(alpha * cpd0[cpdid].z + beta * c, cid + 2, cgm);
            }
            if (idm + 3 < kSizeM) {
                __private float c = vload_half(cid + 3, cgm);
                vstore_half(alpha * cpd0[cpdid].w + beta * c, cid + 3, cgm);
            }

            idm += J_H_VV_MDIMCD * J_VV_VW;
            cid += J_H_VV_MDIMCD * J_VV_VW;
            if (idm < kSizeM) {
                __private float c = vload_half(cid, cgm);
                vstore_half(alpha * cpd1[cpdid].x + beta * c, cid, cgm);
            }
            if (idm + 1 < kSizeM) {
                __private float c = vload_half(cid + 1, cgm);
                vstore_half(alpha * cpd1[cpdid].y + beta * c, cid + 1, cgm);
            }
            if (idm + 2 < kSizeM) {
                __private float c = vload_half(cid + 2, cgm);
                vstore_half(alpha * cpd1[cpdid].z + beta * c, cid + 2, cgm);
            }
            if (idm + 3 < kSizeM) {
                __private float c = vload_half(cid + 3, cgm);
                vstore_half(alpha * cpd1[cpdid].w + beta * c, cid + 3, cgm);
            }
        }
    }


    for (int _ni = 4; _ni < 8; _ni++) {
        int idm = mlid * J_VV_VW + mgrid * J_H_VV_WGDM;
        int idn =
            ((_ni % J_VV_VW) + (_ni / J_VV_VW) * J_H_VV_NDIMCD * J_VV_VW + nlid * J_VV_VW) +
            ngrid * J_H_VV_WGDN;
        int cid = idm + idn * c_ld + c_offset;
        int cpdid = _ni - 4;
        if (idn < kSizeN) {
            // Only this way we can
            if (idm < kSizeM) {
                __private float c = vload_half(cid, cgm);
                vstore_half(alpha * cpd2[cpdid].x + beta * c, cid, cgm);
            }
            if (idm + 1 < kSizeM) {
                __private float c = vload_half(cid + 1, cgm);
                vstore_half(alpha * cpd2[cpdid].y + beta * c, cid + 1, cgm);
            }
            if (idm + 2 < kSizeM) {
                __private float c = vload_half(cid + 2, cgm);
                vstore_half(alpha * cpd2[cpdid].z + beta * c, cid + 2, cgm);
            }
            if (idm + 3 < kSizeM) {
                __private float c = vload_half(cid + 3, cgm);
                vstore_half(alpha * cpd2[cpdid].w + beta * c, cid + 3, cgm);
            }

            idm += J_H_VV_MDIMCD * J_VV_VW;
            cid += J_H_VV_MDIMCD * J_VV_VW;
            if (idm < kSizeM) {
                __private float c = vload_half(cid, cgm);
                vstore_half(alpha * cpd3[cpdid].x + beta * c, cid, cgm);
            }
            if (idm + 1 < kSizeM) {
                __private float c = vload_half(cid + 1, cgm);
                vstore_half(alpha * cpd3[cpdid].y + beta * c, cid + 1, cgm);
            }
            if (idm + 2 < kSizeM) {
                __private float c = vload_half(cid + 2, cgm);
                vstore_half(alpha * cpd3[cpdid].z + beta * c, cid + 2, cgm);
            }
            if (idm + 3 < kSizeM) {
                __private float c = vload_half(cid + 3, cgm);
                vstore_half(alpha * cpd3[cpdid].w + beta * c, cid + 3, cgm);
            }
        }
    }
}

)"