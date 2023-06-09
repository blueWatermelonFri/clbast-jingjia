R"(

inline void strmm_directRightNTN(const int mgrid, const int ngrid, const int kSizeM,
                    const int kSizeN, const int kSizeK, const float arg_alpha,
                    const float arg_beta, const __global realMDD *restrict agm,
                    const int a_offset, const int a_ld,
                    const __global realMDD *restrict bgm, const int b_offset,
                    const int b_ld, __global realMDD *cgm, const int c_offset,
                    const int c_ld, __local realMDD *alm, __local realMDD *blm,
                    const int is_unit_diagonal_, const int block_dim_x) {
  __private const int mlid = get_local_id(0);
  __private const int nlid = get_local_id(1);
  __private const int lid = get_local_linear_id();

  __private const real alpha = arg_alpha;
  __private const real beta = arg_beta;

  __private realMDD apd[J_MWID / J_VW];
  __private realMDD bpd[J_NWID / J_VW];
  __private realMDD cpd[J_NWID * J_MWID / J_VW];

  for (int _i = 0; _i < J_MWID * J_NWID / J_VW; _i++) {
    cpd[_i] = (realMDD)(0, 0, 0, 0);
  }

  bool a_direct = a_ld % J_VW == 0 && a_offset % J_VW == 0;
  bool b_direct = b_ld % J_VW == 0 && b_offset % J_VW == 0;
  int kwg = 0;
  int kwg_end = kSizeK;
#ifdef _LOWER
  kwg_end = (ngrid + 1) * J_WGDN;
#else
  kwg = (ngrid)*J_WGDN;
#endif
  for (; kwg < kwg_end; kwg += J_WGDK) {
    barrier(CLK_LOCAL_MEM_FENCE);
    if (kSizeK - kwg >= J_WGDK && a_direct) {
      a_global_to_local_vectorizeN(agm, alm, a_offset, a_ld, kwg, 0, mgrid, lid,
                                   kSizeM, kSizeK);
    } else {
      a_global_to_local_scalarN(agm, alm, a_offset, a_ld, kwg, 0, mgrid, lid,
                                kSizeM, kSizeK);
    }
    if (kSizeK - kwg >= J_WGDK && b_direct) {
      triangle_b_global_to_local_vectorizeT(
          bgm, blm, b_offset, b_ld, kwg, ngrid, lid, kSizeN, kSizeK, is_unit_diagonal_);
    } else {
      triangle_b_global_to_local_scalarT(bgm, blm, b_offset, b_ld, kwg, ngrid,
                                         lid, kSizeN, kSizeK, is_unit_diagonal_);
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    __private int moffset = mlid;
    __private int noffset = nlid;
    for (int _kli = 0; _kli < J_WGDK; _kli++) {
      apd[0] = alm[moffset];
      apd[1] = alm[moffset + 16];
      bpd[0] = blm[noffset];
      bpd[1] = blm[noffset + 16];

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

  for (int _ni = 0; _ni < J_NWID; _ni++) {
    int idm = mlid * J_VW + mgrid * J_WGDM;
    int idn = ((_ni % J_VW) + (_ni / J_VW) * J_NDIMCD * J_VW + nlid * J_VW) +
              ngrid * J_WGDN;
    real *cgm_ptr = (real *)agm;
    int cid = idm + idn * a_ld + a_offset;
    int cpdid = _ni * (J_MWID / J_VW);
    if (idn < kSizeN) {
      // Only this way can
      if (idm < kSizeM) {
        cgm_ptr[cid] = alpha * cpd[cpdid].x + beta * cgm_ptr[cid];
      }
      if (idm + 1 < kSizeM) {
        cgm_ptr[cid + 1] = alpha * cpd[cpdid].y + beta * cgm_ptr[cid + 1];
      }
      if (idm + 2 < kSizeM) {
        cgm_ptr[cid + 2] = alpha * cpd[cpdid].z + beta * cgm_ptr[cid + 2];
      }
      if (idm + 3 < kSizeM) {
        cgm_ptr[cid + 3] = alpha * cpd[cpdid].w + beta * cgm_ptr[cid + 3];
      }

      idm += J_MDIMCD * J_VW;
      cid += J_MDIMCD * J_VW;
      cpdid++;
      if (idm < kSizeM) {
        cgm_ptr[cid] = alpha * cpd[cpdid].x + beta * cgm_ptr[cid];
      }
      if (idm + 1 < kSizeM) {
        cgm_ptr[cid + 1] = alpha * cpd[cpdid].y + beta * cgm_ptr[cid + 1];
      }
      if (idm + 2 < kSizeM) {
        cgm_ptr[cid + 2] = alpha * cpd[cpdid].z + beta * cgm_ptr[cid + 2];
      }
      if (idm + 3 < kSizeM) {
        cgm_ptr[cid + 3] = alpha * cpd[cpdid].w + beta * cgm_ptr[cid + 3];
      }
    }
  }
}

__kernel void XtrmmRightNTN(const int kSizeM, const int kSizeN, const int kSizeK,
                           const real arg_alpha, const real arg_beta,
                           __global realMDD *restrict agm, const int a_offset,
                           const int a_ld, const __global realMDD *restrict bgm,
                           const int b_offset, const int b_ld,
                           __global realMDD *cgm, const int c_offset,
                           const int c_ld, const int is_unit_diagonal_,
                           __global int *_valid_block_index_gm,
                           const int _block_size, const int _real_block_nums) {
  const int real_block_idx = get_group_id(0);
  const int real_block_idy = get_group_id(1);
  const int real_global_block_index =
      real_block_idy * get_num_groups(0) + real_block_idx;
  const int block_dim_x = (kSizeK + J_WGDM - 1) / J_WGDM;
  const int block_dim_y = (kSizeM + J_WGDM - 1) / J_WGDM;
  const int local_id_x = get_local_id(0);
  const int local_id_y = get_local_id(1);
  __private const int lid = get_local_linear_id();

  __local realMDD alm[J_WGDM * J_WGDK / J_VW];
  __local realMDD blm[J_WGDN * J_WGDK / J_VW];

  alm[lid] = 0.0f;
  blm[lid] = 0.0f;
  alm[lid + 256] = 0.0f;
  blm[lid + 256] = 0.0f;

  __local int block_index_local[1];
  block_index_local[0] = 0;
  barrier(CLK_LOCAL_MEM_FENCE);

  int *global_block_index_ptr = _valid_block_index_gm;
  for (int i = 0; i < _block_size; i += _real_block_nums) {
    int block_idx, block_idy;
    if (real_global_block_index + i >= _block_size) {
      return;
    }
    if (local_id_x == 0 && local_id_y == 0) {
      block_index_local[0] =
          global_block_index_ptr[real_global_block_index + i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    block_idx = block_index_local[0] % block_dim_x;
    block_idy = block_index_local[0] / block_dim_x;

    strmm_directRightNTN(block_idy, block_idx, kSizeM, kSizeN, kSizeK, arg_alpha,
                        arg_beta, agm, a_offset, a_ld, bgm, b_offset, b_ld, cgm,
                        c_offset, c_ld, alm, blm, is_unit_diagonal_,
                        block_dim_x);
  }
}
)"