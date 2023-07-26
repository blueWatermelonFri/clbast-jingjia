R"(

__kernel void htrmm_left_nn_vv(const int kSizeM, const int kSizeN, const int kSizeK,
                      const half arg_alpha, const half arg_beta,
                      const __global half8* agm, const int a_offset,
                      const int a_ld, const __global half8* bgm,
                      const int b_offset, const int b_ld, __global half* cgm,
                      const int c_offset, const int c_ld, const int a_transpose,
                      const int b_transpose, const int block_mn) {
    // a_conjugate == b_conjugate == c_transpose = 0
    // __private const int mgrid = get_global_id(0) / J_H_VV_MDIMCD;  // Groupid
    // __private const int ngrid = get_global_id(1) / J_H_VV_NDIMCD;
    __private const int mlid = get_local_id(0);
    __private const int nlid = get_local_id(1);
    __private const int lid = mlid + nlid * 16;
    // __private const int lsize = J_H_VV_MDIMCD * J_H_VV_NDIMCD;
    __private const float alpha = vload_half(0, &arg_alpha);
    // __private const float beta = vload_half(0, &arg_beta);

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

  // 第一重for循环 -- trmm
  //   const int block_mn =
  //       (kSizeM + J_H_VV_MDIMCD - 1) / J_H_VV_MDIMCD; // start from the last block
  // __private const int mgrid = get_global_id(0) / J_H_VV_MDIMCD;  // Groupid
  __private const int ngrid = get_global_id(1) / J_H_VV_NDIMCD;
#ifdef _LOWER
  for (int mgrid = block_mn - 1; mgrid > -1; --mgrid)
#else
  for (int mgrid = 0; mgrid < block_mn; mgrid++)
#endif
  {
    // Initialize private memory
    for (int _i = 0; _i < 4; _i++) {
        // cpd0[_i].x = 0;
        // cpd0[_i].y = 0;
        // cpd0[_i].z = 0;
        // cpd0[_i].w = 0;
        // cpd1[_i].x = 0;
        // cpd1[_i].y = 0;
        // cpd1[_i].z = 0;
        // cpd1[_i].w = 0;
        // cpd2[_i].x = 0;
        // cpd2[_i].y = 0;
        // cpd2[_i].z = 0;
        // cpd2[_i].w = 0;
        // cpd3[_i].x = 0;
        // cpd3[_i].y = 0;
        // cpd3[_i].z = 0;
        // cpd3[_i].w = 0;
        cpd0[_i] = (0.0f, 0.0f, 0.0f, 0.0f);
        cpd1[_i] = (0.0f, 0.0f, 0.0f, 0.0f);
        cpd2[_i] = (0.0f, 0.0f, 0.0f, 0.0f);
        cpd3[_i] = (0.0f, 0.0f, 0.0f, 0.0f);
    }

    // Loop over K
#ifdef _LOWER
    int kwg = 0;
    // const int kwg_end =
    //    (mgrid + 1) * J_H_VV_WGDM > kSizeK ? kSizeK : (mgrid + 1) * J_H_VV_WGDM;
    const int kwg_end = min((mgrid + 1) * J_H_VV_WGDM, kSizeK);
#else
    int kwg = (mgrid) * J_H_VV_WGDM;
    const int kwg_end = kSizeK;
#endif
    for (; kwg < kwg_end; kwg += J_H_VV_WGDK) {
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
                // __private float c = vload_half(cid, cgm);
                // vstore_half(alpha * cpd0[cpdid].x + beta * c, cid, cgm);
                vstore_half(alpha * cpd0[cpdid].x, cid, cgm);
            }
            if (idm + 1 < kSizeM) {
                // __private float c = vload_half(cid + 1, cgm);
                // vstore_half(alpha * cpd0[cpdid].y + beta * c, cid + 1, cgm);
                vstore_half(alpha * cpd0[cpdid].y, cid + 1, cgm);
            }
            if (idm + 2 < kSizeM) {
                // __private float c = vload_half(cid + 2, cgm);
                // vstore_half(alpha * cpd0[cpdid].z + beta * c, cid + 2, cgm);
                vstore_half(alpha * cpd0[cpdid].z, cid + 2, cgm);
            }
            if (idm + 3 < kSizeM) {
                // __private float c = vload_half(cid + 3, cgm);
                // vstore_half(alpha * cpd0[cpdid].w + beta * c, cid + 3, cgm);
                vstore_half(alpha * cpd0[cpdid].w, cid + 3, cgm);
            }

            idm += J_H_VV_MDIMCD * J_VV_VW;
            cid += J_H_VV_MDIMCD * J_VV_VW;
            if (idm < kSizeM) {
                // __private float c = vload_half(cid, cgm);
                // vstore_half(alpha * cpd1[cpdid].x + beta * c, cid, cgm);
                vstore_half(alpha * cpd1[cpdid].x, cid, cgm);
            }
            if (idm + 1 < kSizeM) {
                // __private float c = vload_half(cid + 1, cgm);
                // vstore_half(alpha * cpd1[cpdid].y + beta * c, cid + 1, cgm);
                vstore_half(alpha * cpd1[cpdid].y, cid + 1, cgm);
            }
            if (idm + 2 < kSizeM) {
                // __private float c = vload_half(cid + 2, cgm);
                // vstore_half(alpha * cpd1[cpdid].z + beta * c, cid + 2, cgm);
                vstore_half(alpha * cpd1[cpdid].z, cid + 2, cgm);
            }
            if (idm + 3 < kSizeM) {
                // __private float c = vload_half(cid + 3, cgm);
                // vstore_half(alpha * cpd1[cpdid].w + beta * c, cid + 3, cgm);
                vstore_half(alpha * cpd1[cpdid].w, cid + 3, cgm);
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
                // __private float c = vload_half(cid, cgm);
                // vstore_half(alpha * cpd2[cpdid].x + beta * c, cid, cgm);
                vstore_half(alpha * cpd2[cpdid].x, cid, cgm);
            }
            if (idm + 1 < kSizeM) {
                // __private float c = vload_half(cid + 1, cgm);
                // vstore_half(alpha * cpd2[cpdid].y + beta * c, cid + 1, cgm);
                vstore_half(alpha * cpd2[cpdid].y, cid + 1, cgm);
            }
            if (idm + 2 < kSizeM) {
                // __private float c = vload_half(cid + 2, cgm);
                // vstore_half(alpha * cpd2[cpdid].z + beta * c, cid + 2, cgm);
                vstore_half(alpha * cpd2[cpdid].z, cid + 2, cgm);
            }
            if (idm + 3 < kSizeM) {
                // __private float c = vload_half(cid + 3, cgm);
                // vstore_half(alpha * cpd2[cpdid].w + beta * c, cid + 3, cgm);
                vstore_half(alpha * cpd2[cpdid].w, cid + 3, cgm);
            }

            idm += J_H_VV_MDIMCD * J_VV_VW;
            cid += J_H_VV_MDIMCD * J_VV_VW;
            if (idm < kSizeM) {
                // __private float c = vload_half(cid, cgm);
                // vstore_half(alpha * cpd3[cpdid].x + beta * c, cid, cgm);
                vstore_half(alpha * cpd3[cpdid].x, cid, cgm);
            }
            if (idm + 1 < kSizeM) {
                // __private float c = vload_half(cid + 1, cgm);
                // vstore_half(alpha * cpd3[cpdid].y + beta * c, cid + 1, cgm);
                vstore_half(alpha * cpd3[cpdid].y, cid + 1, cgm);
            }
            if (idm + 2 < kSizeM) {
                // __private float c = vload_half(cid + 2, cgm);
                // vstore_half(alpha * cpd3[cpdid].z + beta * c, cid + 2, cgm);
                vstore_half(alpha * cpd3[cpdid].z, cid + 2, cgm);
            }
            if (idm + 3 < kSizeM) {
                // __private float c = vload_half(cid + 3, cgm);
                // vstore_half(alpha * cpd3[cpdid].w + beta * c, cid + 3, cgm);
                vstore_half(alpha * cpd3[cpdid].w, cid + 3, cgm);
            }
        }
    }
  }
}




__kernel void hgemm_left_tn_vv(const int kSizeM, const int kSizeN, const int kSizeK,
                      const half arg_alpha, const half arg_beta,
                      const __global half8* agm, const int a_offset,
                      const int a_ld, const __global half8* bgm,
                      const int b_offset, const int b_ld, __global half* cgm,
                      const int c_offset, const int c_ld, const int a_transpose,
                      const int b_transpose, const int block_mn) {
    // a_conjugate == b_conjugate == c_transpose = 0
    // __private const int mgrid = get_global_id(0) / J_H_VV_MDIMCD;  // Groupid
    // __private const int ngrid = get_global_id(1) / J_H_VV_NDIMCD;
    __private const int mlid = get_local_id(0);
    __private const int nlid = get_local_id(1);
    __private const int lid = mlid + nlid * 16;
    // __private const int lsize = J_H_VV_MDIMCD * J_H_VV_NDIMCD;
    __private const float alpha = vload_half(0, &arg_alpha);
    // __private const float beta = vload_half(0, &arg_beta);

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

  // 第一重for循环 -- trmm
//   const int block_mn =
//       (kSizeM + J_H_VV_MDIMCD - 1) / J_H_VV_MDIMCD; // start from the last block
  // __private const int mgrid = get_global_id(0) / J_H_VV_MDIMCD;  // Groupid
  __private const int ngrid = get_global_id(1) / J_H_VV_NDIMCD;
#ifdef _LOWER
  for (int mgrid = 0; mgrid < block_mn; mgrid++)
#else
  for (int mgrid = block_mn - 1; mgrid > -1; --mgrid)
#endif
  {
    // Initialize private memory
    for (int _i = 0; _i < 4; _i++) {
        // cpd0[_i].x = 0;
        // cpd0[_i].y = 0;
        // cpd0[_i].z = 0;
        // cpd0[_i].w = 0;
        // cpd1[_i].x = 0;
        // cpd1[_i].y = 0;
        // cpd1[_i].z = 0;
        // cpd1[_i].w = 0;
        // cpd2[_i].x = 0;
        // cpd2[_i].y = 0;
        // cpd2[_i].z = 0;
        // cpd2[_i].w = 0;
        // cpd3[_i].x = 0;
        // cpd3[_i].y = 0;
        // cpd3[_i].z = 0;
        // cpd3[_i].w = 0;
        cpd0[_i] = (0.0f, 0.0f, 0.0f, 0.0f);
        cpd1[_i] = (0.0f, 0.0f, 0.0f, 0.0f);
        cpd2[_i] = (0.0f, 0.0f, 0.0f, 0.0f);
        cpd3[_i] = (0.0f, 0.0f, 0.0f, 0.0f);
    }

    // Loop over K
#ifdef _LOWER
    int kwg = (mgrid) * J_H_VV_WGDM;
    const int kwg_end = kSizeK;
#else
    int kwg = 0;
    const int kwg_end =
        (mgrid + 1) * J_H_VV_WGDM > kSizeK ? kSizeK : (mgrid + 1) * J_H_VV_WGDM;
    // const int kwg_end =
    //     min((mgrid + 1) * J_H_VV_WGDM, kSizeK);
#endif
    for (; kwg < kwg_end; kwg += J_H_VV_WGDK) {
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
        if (idn < kSizeN) {
            // Only this way we can
            if (idm < kSizeM) {
                // __private float c = vload_half(cid, cgm);
                // vstore_half(alpha * cpd0[cpdid].x + beta * c, cid, cgm);
                vstore_half(alpha * cpd0[cpdid].x, cid, cgm);
            }
            if (idm + 1 < kSizeM) {
                // __private float c = vload_half(cid + 1, cgm);
                // vstore_half(alpha * cpd0[cpdid].y + beta * c, cid + 1, cgm);
                vstore_half(alpha * cpd0[cpdid].y, cid + 1, cgm);
            }
            if (idm + 2 < kSizeM) {
                // __private float c = vload_half(cid + 2, cgm);
                // vstore_half(alpha * cpd0[cpdid].z + beta * c, cid + 2, cgm);
                vstore_half(alpha * cpd0[cpdid].z, cid + 2, cgm);
            }
            if (idm + 3 < kSizeM) {
                // __private float c = vload_half(cid + 3, cgm);
                // vstore_half(alpha * cpd0[cpdid].w + beta * c, cid + 3, cgm);
                vstore_half(alpha * cpd0[cpdid].w, cid + 3, cgm);
            }

            idm += J_H_VV_MDIMCD * J_VV_VW;
            cid += J_H_VV_MDIMCD * J_VV_VW;
            if (idm < kSizeM) {
                // __private float c = vload_half(cid, cgm);
                // vstore_half(alpha * cpd1[cpdid].x + beta * c, cid, cgm);
                vstore_half(alpha * cpd1[cpdid].x, cid, cgm);
            }
            if (idm + 1 < kSizeM) {
                // __private float c = vload_half(cid + 1, cgm);
                // vstore_half(alpha * cpd1[cpdid].y + beta * c, cid + 1, cgm);
                vstore_half(alpha * cpd1[cpdid].y, cid + 1, cgm);
            }
            if (idm + 2 < kSizeM) {
                // __private float c = vload_half(cid + 2, cgm);
                // vstore_half(alpha * cpd1[cpdid].z + beta * c, cid + 2, cgm);
                vstore_half(alpha * cpd1[cpdid].z, cid + 2, cgm);
            }
            if (idm + 3 < kSizeM) {
                // __private float c = vload_half(cid + 3, cgm);
                // vstore_half(alpha * cpd1[cpdid].w + beta * c, cid + 3, cgm);
                vstore_half(alpha * cpd1[cpdid].w, cid + 3, cgm);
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
                // __private float c = vload_half(cid, cgm);
                // vstore_half(alpha * cpd2[cpdid].x + beta * c, cid, cgm);
                vstore_half(alpha * cpd2[cpdid].x, cid, cgm);
            }
            if (idm + 1 < kSizeM) {
                // __private float c = vload_half(cid + 1, cgm);
                // vstore_half(alpha * cpd2[cpdid].y + beta * c, cid + 1, cgm);
                vstore_half(alpha * cpd2[cpdid].y, cid + 1, cgm);
            }
            if (idm + 2 < kSizeM) {
                // __private float c = vload_half(cid + 2, cgm);
                // vstore_half(alpha * cpd2[cpdid].z + beta * c, cid + 2, cgm);
                vstore_half(alpha * cpd2[cpdid].z, cid + 2, cgm);
            }
            if (idm + 3 < kSizeM) {
                // __private float c = vload_half(cid + 3, cgm);
                // vstore_half(alpha * cpd2[cpdid].w + beta * c, cid + 3, cgm);
                vstore_half(alpha * cpd2[cpdid].w, cid + 3, cgm);
            }

            idm += J_H_VV_MDIMCD * J_VV_VW;
            cid += J_H_VV_MDIMCD * J_VV_VW;
            if (idm < kSizeM) {
                // __private float c = vload_half(cid, cgm);
                // vstore_half(alpha * cpd3[cpdid].x + beta * c, cid, cgm);
                vstore_half(alpha * cpd3[cpdid].x, cid, cgm);
            }
            if (idm + 1 < kSizeM) {
                // __private float c = vload_half(cid + 1, cgm);
                // vstore_half(alpha * cpd3[cpdid].y + beta * c, cid + 1, cgm);
                vstore_half(alpha * cpd3[cpdid].y, cid + 1, cgm);
            }
            if (idm + 2 < kSizeM) {
                // __private float c = vload_half(cid + 2, cgm);
                // vstore_half(alpha * cpd3[cpdid].z + beta * c, cid + 2, cgm);
                vstore_half(alpha * cpd3[cpdid].z, cid + 2, cgm);
            }
            if (idm + 3 < kSizeM) {
                // __private float c = vload_half(cid + 3, cgm);
                // vstore_half(alpha * cpd3[cpdid].w + beta * c, cid + 3, cgm);
                vstore_half(alpha * cpd3[cpdid].w, cid + 3, cgm);
            }
        }
    }
  }
}

__kernel void htrmm_right_nn_vv(const int kSizeM, const int kSizeN, const int kSizeK,
                      const half arg_alpha, const half arg_beta,
                      const __global half8* agm, const int a_offset,
                      const int a_ld, const __global half8* bgm,
                      const int b_offset, const int b_ld, __global half* cgm,
                      const int c_offset, const int c_ld, const int a_transpose,
                      const int b_transpose, const int block_mn) {
    // a_conjugate == b_conjugate == c_transpose = 0
    // __private const int mgrid = get_global_id(0) / J_H_VV_MDIMCD;  // Groupid
    // __private const int ngrid = get_global_id(1) / J_H_VV_NDIMCD;
    __private const int mlid = get_local_id(0);
    __private const int nlid = get_local_id(1);
    __private const int lid = mlid + nlid * 16;
    // __private const int lsize = J_H_VV_MDIMCD * J_H_VV_NDIMCD;
    __private const float alpha = vload_half(0, &arg_alpha);
    // __private const float beta = vload_half(0, &arg_beta);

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

  // 第一重for循环 -- trmm
//   const int block_mn =
//       (kSizeN + J_H_VV_NDIMCD - 1) / J_H_VV_NDIMCD; // start from the last block
  __private const int mgrid = get_global_id(0) / J_H_VV_MDIMCD;  // Groupid
  // __private const int ngrid = get_global_id(1) / J_H_VV_NDIMCD;
#ifdef _LOWER
  for (int ngrid = 0; ngrid < block_mn; ngrid++)
#else
  for (int ngrid = block_mn - 1; ngrid > -1; --ngrid)
#endif
  {
    // Initialize private memory
    for (int _i = 0; _i < 4; _i++) {
        // cpd0[_i].x = 0;
        // cpd0[_i].y = 0;
        // cpd0[_i].z = 0;
        // cpd0[_i].w = 0;
        // cpd1[_i].x = 0;
        // cpd1[_i].y = 0;
        // cpd1[_i].z = 0;
        // cpd1[_i].w = 0;
        // cpd2[_i].x = 0;
        // cpd2[_i].y = 0;
        // cpd2[_i].z = 0;
        // cpd2[_i].w = 0;
        // cpd3[_i].x = 0;
        // cpd3[_i].y = 0;
        // cpd3[_i].z = 0;
        // cpd3[_i].w = 0;
        cpd0[_i] = (0.0f, 0.0f, 0.0f, 0.0f);
        cpd1[_i] = (0.0f, 0.0f, 0.0f, 0.0f);
        cpd2[_i] = (0.0f, 0.0f, 0.0f, 0.0f);
        cpd3[_i] = (0.0f, 0.0f, 0.0f, 0.0f);
    }

    // Loop over K
#ifdef _LOWER
    int kwg = (ngrid) * J_H_VV_WGDN;
    const int kwg_end = kSizeK;
#else
    int kwg = 0;
    const int kwg_end =
        (ngrid + 1) * J_H_VV_WGDN > kSizeK ? kSizeK : (ngrid + 1) * J_H_VV_WGDN;
    // const int kwg_end =
    //     min((ngrid + 1) * J_H_VV_WGDN, kSizeK);
#endif
    for (; kwg < kwg_end; kwg += J_H_VV_WGDK) {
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
                // __private float c = vload_half(cid, cgm);
                // vstore_half(alpha * cpd0[cpdid].x + beta * c, cid, cgm);
                vstore_half(alpha * cpd0[cpdid].x, cid, cgm);
            }
            if (idm + 1 < kSizeM) {
                // __private float c = vload_half(cid + 1, cgm);
                // vstore_half(alpha * cpd0[cpdid].y + beta * c, cid + 1, cgm);
                vstore_half(alpha * cpd0[cpdid].y, cid + 1, cgm);
            }
            if (idm + 2 < kSizeM) {
                // __private float c = vload_half(cid + 2, cgm);
                // vstore_half(alpha * cpd0[cpdid].z + beta * c, cid + 2, cgm);
                vstore_half(alpha * cpd0[cpdid].z, cid + 2, cgm);
            }
            if (idm + 3 < kSizeM) {
                // __private float c = vload_half(cid + 3, cgm);
                // vstore_half(alpha * cpd0[cpdid].w + beta * c, cid + 3, cgm);
                vstore_half(alpha * cpd0[cpdid].w, cid + 3, cgm);
            }

            idm += J_H_VV_MDIMCD * J_VV_VW;
            cid += J_H_VV_MDIMCD * J_VV_VW;
            if (idm < kSizeM) {
                // __private float c = vload_half(cid, cgm);
                // vstore_half(alpha * cpd1[cpdid].x + beta * c, cid, cgm);
                vstore_half(alpha * cpd1[cpdid].x, cid, cgm);
            }
            if (idm + 1 < kSizeM) {
                // __private float c = vload_half(cid + 1, cgm);
                // vstore_half(alpha * cpd1[cpdid].y + beta * c, cid + 1, cgm);
                vstore_half(alpha * cpd1[cpdid].y, cid + 1, cgm);
            }
            if (idm + 2 < kSizeM) {
                // __private float c = vload_half(cid + 2, cgm);
                // vstore_half(alpha * cpd1[cpdid].z + beta * c, cid + 2, cgm);
                vstore_half(alpha * cpd1[cpdid].z, cid + 2, cgm);
            }
            if (idm + 3 < kSizeM) {
                // __private float c = vload_half(cid + 3, cgm);
                // vstore_half(alpha * cpd1[cpdid].w + beta * c, cid + 3, cgm);
                vstore_half(alpha * cpd1[cpdid].w, cid + 3, cgm);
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
                // __private float c = vload_half(cid, cgm);
                // vstore_half(alpha * cpd2[cpdid].x + beta * c, cid, cgm);
                vstore_half(alpha * cpd2[cpdid].x, cid, cgm);
            }
            if (idm + 1 < kSizeM) {
                // __private float c = vload_half(cid + 1, cgm);
                // vstore_half(alpha * cpd2[cpdid].y + beta * c, cid + 1, cgm);
                vstore_half(alpha * cpd2[cpdid].y, cid + 1, cgm);
            }
            if (idm + 2 < kSizeM) {
                // __private float c = vload_half(cid + 2, cgm);
                // vstore_half(alpha * cpd2[cpdid].z + beta * c, cid + 2, cgm);
                vstore_half(alpha * cpd2[cpdid].z, cid + 2, cgm);
            }
            if (idm + 3 < kSizeM) {
                // __private float c = vload_half(cid + 3, cgm);
                // vstore_half(alpha * cpd2[cpdid].w + beta * c, cid + 3, cgm);
                vstore_half(alpha * cpd2[cpdid].w, cid + 3, cgm);
            }

            idm += J_H_VV_MDIMCD * J_VV_VW;
            cid += J_H_VV_MDIMCD * J_VV_VW;
            if (idm < kSizeM) {
                // __private float c = vload_half(cid, cgm);
                // vstore_half(alpha * cpd3[cpdid].x + beta * c, cid, cgm);
                vstore_half(alpha * cpd3[cpdid].x, cid, cgm);
            }
            if (idm + 1 < kSizeM) {
                // __private float c = vload_half(cid + 1, cgm);
                // vstore_half(alpha * cpd3[cpdid].y + beta * c, cid + 1, cgm);
                vstore_half(alpha * cpd3[cpdid].y, cid + 1, cgm);
            }
            if (idm + 2 < kSizeM) {
                // __private float c = vload_half(cid + 2, cgm);
                // vstore_half(alpha * cpd3[cpdid].z + beta * c, cid + 2, cgm);
                vstore_half(alpha * cpd3[cpdid].z, cid + 2, cgm);
            }
            if (idm + 3 < kSizeM) {
                // __private float c = vload_half(cid + 3, cgm);
                // vstore_half(alpha * cpd3[cpdid].w + beta * c, cid + 3, cgm);
                vstore_half(alpha * cpd3[cpdid].w, cid + 3, cgm);
            }
        }
    }
  }
}


__kernel void htrmm_right_nt_vv(const int kSizeM, const int kSizeN, const int kSizeK,
                      const half arg_alpha, const half arg_beta,
                      const __global half8* agm, const int a_offset,
                      const int a_ld, const __global half8* bgm,
                      const int b_offset, const int b_ld, __global half* cgm,
                      const int c_offset, const int c_ld, const int a_transpose,
                      const int b_transpose, const int block_mn) {
    // a_conjugate == b_conjugate == c_transpose = 0
    // __private const int mgrid = get_global_id(0) / J_H_VV_MDIMCD;  // Groupid
    // __private const int ngrid = get_global_id(1) / J_H_VV_NDIMCD;
    __private const int mlid = get_local_id(0);
    __private const int nlid = get_local_id(1);
    __private const int lid = mlid + nlid * 16;
    // __private const int lsize = J_H_VV_MDIMCD * J_H_VV_NDIMCD;
    __private const float alpha = vload_half(0, &arg_alpha);
    // __private const float beta = vload_half(0, &arg_beta);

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
  // 第一重for循环 -- trmm
//   const int block_mn =
//       (kSizeN + J_H_VV_NDIMCD - 1) / J_H_VV_NDIMCD; // start from the last block
  __private const int mgrid = get_global_id(0) / J_H_VV_MDIMCD;  // Groupid
  // __private const int ngrid = get_global_id(1) / J_H_VV_NDIMCD;
#ifdef _LOWER
  for (int ngrid = block_mn - 1; ngrid > -1; --ngrid)
#else
  for (int ngrid = 0; ngrid < block_mn; ngrid++)
#endif
  {
    // Initialize private memory
    for (int _i = 0; _i < 4; _i++) {
        // cpd0[_i].x = 0;
        // cpd0[_i].y = 0;
        // cpd0[_i].z = 0;
        // cpd0[_i].w = 0;
        // cpd1[_i].x = 0;
        // cpd1[_i].y = 0;
        // cpd1[_i].z = 0;
        // cpd1[_i].w = 0;
        // cpd2[_i].x = 0;
        // cpd2[_i].y = 0;
        // cpd2[_i].z = 0;
        // cpd2[_i].w = 0;
        // cpd3[_i].x = 0;
        // cpd3[_i].y = 0;
        // cpd3[_i].z = 0;
        // cpd3[_i].w = 0;
        cpd0[_i] = (0.0f, 0.0f, 0.0f, 0.0f);
        cpd1[_i] = (0.0f, 0.0f, 0.0f, 0.0f);
        cpd2[_i] = (0.0f, 0.0f, 0.0f, 0.0f);
        cpd3[_i] = (0.0f, 0.0f, 0.0f, 0.0f);
    }

    // Loop over K
#ifdef _LOWER
    int kwg = 0;
    const int kwg_end =
        (ngrid + 1) * J_H_VV_WGDN > kSizeK ? kSizeK : (ngrid + 1) * J_H_VV_WGDN;
    // const int kwg_end =
    //     min((ngrid + 1) * J_H_VV_WGDN, kSizeK);
#else
    int kwg = (ngrid) * J_H_VV_WGDN;
    const int kwg_end = kSizeK;
#endif
    for (; kwg < kwg_end; kwg += J_H_VV_WGDK) {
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
        if (idn < kSizeN) {
            // Only this way we can
            if (idm < kSizeM) {
                // __private float c = vload_half(cid, cgm);
                // vstore_half(alpha * cpd0[cpdid].x + beta * c, cid, cgm);
                vstore_half(alpha * cpd0[cpdid].x, cid, cgm);
            }
            if (idm + 1 < kSizeM) {
                // __private float c = vload_half(cid + 1, cgm);
                // vstore_half(alpha * cpd0[cpdid].y + beta * c, cid + 1, cgm);
                vstore_half(alpha * cpd0[cpdid].y, cid + 1, cgm);
            }
            if (idm + 2 < kSizeM) {
                // __private float c = vload_half(cid + 2, cgm);
                // vstore_half(alpha * cpd0[cpdid].z + beta * c, cid + 2, cgm);
                vstore_half(alpha * cpd0[cpdid].z, cid + 2, cgm);
            }
            if (idm + 3 < kSizeM) {
                // __private float c = vload_half(cid + 3, cgm);
                // vstore_half(alpha * cpd0[cpdid].w + beta * c, cid + 3, cgm);
                vstore_half(alpha * cpd0[cpdid].w, cid + 3, cgm);
            }

            idm += J_H_VV_MDIMCD * J_VV_VW;
            cid += J_H_VV_MDIMCD * J_VV_VW;
            if (idm < kSizeM) {
                // __private float c = vload_half(cid, cgm);
                // vstore_half(alpha * cpd1[cpdid].x + beta * c, cid, cgm);
                vstore_half(alpha * cpd1[cpdid].x, cid, cgm);
            }
            if (idm + 1 < kSizeM) {
                // __private float c = vload_half(cid + 1, cgm);
                // vstore_half(alpha * cpd1[cpdid].y + beta * c, cid + 1, cgm);
                vstore_half(alpha * cpd1[cpdid].y, cid + 1, cgm);
            }
            if (idm + 2 < kSizeM) {
                // __private float c = vload_half(cid + 2, cgm);
                // vstore_half(alpha * cpd1[cpdid].z + beta * c, cid + 2, cgm);
                vstore_half(alpha * cpd1[cpdid].z, cid + 2, cgm);
            }
            if (idm + 3 < kSizeM) {
                // __private float c = vload_half(cid + 3, cgm);
                // vstore_half(alpha * cpd1[cpdid].w + beta * c, cid + 3, cgm);
                vstore_half(alpha * cpd1[cpdid].w, cid + 3, cgm);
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
                // __private float c = vload_half(cid, cgm);
                // vstore_half(alpha * cpd2[cpdid].x + beta * c, cid, cgm);
                vstore_half(alpha * cpd2[cpdid].x, cid, cgm);
            }
            if (idm + 1 < kSizeM) {
                // __private float c = vload_half(cid + 1, cgm);
                // vstore_half(alpha * cpd2[cpdid].y + beta * c, cid + 1, cgm);
                vstore_half(alpha * cpd2[cpdid].y, cid + 1, cgm);
            }
            if (idm + 2 < kSizeM) {
                // __private float c = vload_half(cid + 2, cgm);
                // vstore_half(alpha * cpd2[cpdid].z + beta * c, cid + 2, cgm);
                vstore_half(alpha * cpd2[cpdid].z, cid + 2, cgm);
            }
            if (idm + 3 < kSizeM) {
                // __private float c = vload_half(cid + 3, cgm);
                // vstore_half(alpha * cpd2[cpdid].w + beta * c, cid + 3, cgm);
                vstore_half(alpha * cpd2[cpdid].w, cid + 3, cgm);
            }

            idm += J_H_VV_MDIMCD * J_VV_VW;
            cid += J_H_VV_MDIMCD * J_VV_VW;
            if (idm < kSizeM) {
                // __private float c = vload_half(cid, cgm);
                // vstore_half(alpha * cpd3[cpdid].x + beta * c, cid, cgm);
                vstore_half(alpha * cpd3[cpdid].x, cid, cgm);
            }
            if (idm + 1 < kSizeM) {
                // __private float c = vload_half(cid + 1, cgm);
                // vstore_half(alpha * cpd3[cpdid].y + beta * c, cid + 1, cgm);
                vstore_half(alpha * cpd3[cpdid].y, cid + 1, cgm);
            }
            if (idm + 2 < kSizeM) {
                // __private float c = vload_half(cid + 2, cgm);
                // vstore_half(alpha * cpd3[cpdid].z + beta * c, cid + 2, cgm);
                vstore_half(alpha * cpd3[cpdid].z, cid + 2, cgm);
            }
            if (idm + 3 < kSizeM) {
                // __private float c = vload_half(cid + 3, cgm);
                // vstore_half(alpha * cpd3[cpdid].w + beta * c, cid + 3, cgm);
                vstore_half(alpha * cpd3[cpdid].w, cid + 3, cgm);
            }
        }
    }
  }
}

)"