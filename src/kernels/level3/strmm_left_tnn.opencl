R"(
__kernel void XtrmmLeftTNN(const int kSizeM, const int kSizeN, const int kSizeK,
                           const real arg_alpha, const real arg_beta,
                           __global realMDD *restrict agm, const int a_offset,
                           const int a_ld, const __global realMDD *restrict bgm,
                           const int b_offset, const int b_ld,
                           __global realMDD *cgm, const int c_offset,
                           const int c_ld, const int is_unit_diagonal_,
                           __global int *_valid_block_index_gm,
                           const int _block_size, const int _real_block_nums) {

  const int real_global_block_index = get_group_id(0);
  const int block_dim_x = (kSizeK + J_WGDN - 1) / J_WGDN;
  __private const int lid = get_local_linear_id();
  __private const int mlid = get_local_id(0);
  __private const int nlid = get_local_id(1);

  __private const float alpha = arg_alpha;

  __local realMDD alm[J_WGDM * J_WGDK / J_VW];
  __local realMDD blm[J_WGDN * J_WGDK / J_VW];
  /**
   * Register (realMDD):
   *     apd: J_MWID / 4 = 8 / 4 = 2
   *     bpd: J_MWID / 4 = 8 / 4 = 2
   *     cpd: J_NWID * J_MWID / 4 = 8 * 8 / 4 = 16
   *     20 registers in total.
   */
  __private realMDD apd[J_MWID / J_VW];
  __private realMDD bpd[J_NWID / J_VW];
  __private realMDD cpd[J_NWID * J_MWID / J_VW];

  for (int i = 0; i < _block_size; i += _real_block_nums) {
    if (real_global_block_index + i >= _block_size) {
      return;
    }

    const int block_index_local =
        _valid_block_index_gm[real_global_block_index + i];

    const int ngrid = block_index_local / block_dim_x;
    const int mgrid = block_index_local % block_dim_x;

    // Initialize private memory
    for (int _i = 0; _i < J_MWID * J_NWID / J_VW; _i++) {
      cpd[_i] = (0.0f, 0.0f, 0.0f, 0.0f);
    }

    bool a_direct = a_ld % J_VW == 0 && a_offset % J_VW == 0;
    bool b_direct = b_ld % J_VW == 0 && b_offset % J_VW == 0;
#ifdef _LOWER
    int kwg = (mgrid)*J_WGDM;
    const int kwg_end = kSizeK;
#else
    int kwg = 0;
    const int kwg_end =
        (mgrid + 1) * J_WGDM > kSizeK ? kSizeK : (mgrid + 1) * J_WGDM;
#endif
    for (; kwg < kwg_end; kwg += J_WGDK) {
      // Load A and B to local memory
      if (kSizeK - kwg >= J_WGDK && a_direct) {
        triangle_a_global_to_local_vectorizeT(agm, alm, a_offset, a_ld, kwg,
                                              mgrid, lid, kSizeM, kSizeK,
                                              is_unit_diagonal_);
      } else {
        const int lid_div_4 = lid >> 2;
        const int lid_mod_4 = lid & 3;
        int idm = mgrid * J_WGDM + lid_div_4;
        int idk = kwg + lid_mod_4 * J_VW;
        int agm_base = idk + idm * a_ld + a_offset;
        int alm_base = lid_div_4 + (lid_mod_4 << 2) * J_WGDM;
        float *agm_ptr = (float *)agm;
        __private realMDD tmp = (0.0f, 0.0f, 0.0f, 0.0f);

        if (idk < kSizeK && idm < kSizeM) {
#ifdef _LOWER
          if (idk >= idm) {
            tmp.x = agm_ptr[agm_base];
#ifdef _UNIT
            if (idk == idm) {
              tmp.x = 1.0f;
            }
#endif
          }
          // agm_base++;
          idk++;
          if (idk >= idm && idk < kSizeK) {
            tmp.y = agm_ptr[agm_base + 1];
#ifdef _UNIT
            if (idk == idm) {
              tmp.y = 1.0f;
            }
#endif
          }
          // agm_base++;
          idk++;
          if (idk >= idm && idk < kSizeK) {
            tmp.z = agm_ptr[agm_base + 2];
#ifdef _UNIT
            if (idk == idm) {
              tmp.z = 1.0f;
            }
#endif
          }
          // agm_base++;
          idk++;
          if (idk >= idm && idk < kSizeK) {
            tmp.w = agm_ptr[agm_base + 3];
#ifdef _UNIT
            if (idk == idm) {
              tmp.w = 1.0f;
            }
#endif
          }
#else
          if (idk <= idm) {
            tmp.x = agm_ptr[agm_base];
#ifdef _UNIT
            if (idk == idm) {
              tmp.x = 1.0f;
            }
#endif
          }
          // agm_base++;
          idk++;
          if (idk <= idm && idk < kSizeK) {
            tmp.y = agm_ptr[agm_base + 1];
#ifdef _UNIT
            if (idk == idm) {
              tmp.y = 1.0f;
            }
#endif
          }
          // agm_base++;
          idk++;
          if (idk <= idm && idk < kSizeK) {
            tmp.z = agm_ptr[agm_base + 2];
#ifdef _UNIT
            if (idk == idm) {
              tmp.z = 1.0f;
            }
#endif
          }
          // agm_base++;
          idk++;
          if (idk <= idm && idk < kSizeK) {
            tmp.w = agm_ptr[agm_base + 3];
#ifdef _UNIT
            if (idk == idm) {
              tmp.w = 1.0f;
            }
#endif
          }
#endif
          // agm_base -= 3;
          idk -= 3;
        }

        ((float *)alm)[alm_base] = tmp.x;
        alm_base += J_WGDM;
        ((float *)alm)[alm_base] = tmp.y;
        alm_base += J_WGDM;
        ((float *)alm)[alm_base] = tmp.z;
        alm_base += J_WGDM;
        ((float *)alm)[alm_base] = tmp.w;

        idm += J_WGDM / 2;
        agm_base += 64 * a_ld; // J_WGDM / 2 = 64
        tmp = (0.0f, 0.0f, 0.0f, 0.0f);
        if (idk < kSizeK && idm < kSizeM) {
#ifdef _LOWER
          if (idk >= idm) {
            tmp.x = agm_ptr[agm_base];
#ifdef _UNIT
            if (idk == idm) {
              tmp.x = 1.0f;
            }
#endif
          }
          // agm_base++;
          idk++;
          if (idk >= idm && idk < kSizeK) {
            tmp.y = agm_ptr[agm_base + 1];
#ifdef _UNIT
            if (idk == idm) {
              tmp.y = 1.0f;
            }
#endif
          }
          // agm_base++;
          idk++;
          if (idk >= idm && idk < kSizeK) {
            tmp.z = agm_ptr[agm_base + 2];
#ifdef _UNIT
            if (idk == idm) {
              tmp.z = 1.0f;
            }
#endif
          }
          // agm_base++;
          idk++;
          if (idk >= idm && idk < kSizeK) {
            tmp.w = agm_ptr[agm_base + 3];
#ifdef _UNIT
            if (idk == idm) {
              tmp.w = 1.0f;
            }
#endif
          }
#else
          if (idk <= idm) {
            tmp.x = agm_ptr[agm_base];
#ifdef _UNIT
            if (idk == idm) {
              tmp.x = 1.0f;
            }
#endif
          }
          // agm_base++;
          idk++;
          if (idk <= idm && idk < kSizeK) {
            tmp.y = agm_ptr[agm_base + 1];
#ifdef _UNIT
            if (idk == idm) {
              tmp.y = 1.0f;
            }
#endif
          }
          // agm_base++;
          idk++;
          if (idk <= idm && idk < kSizeK) {
            tmp.z = agm_ptr[agm_base + 2];
#ifdef _UNIT
            if (idk == idm) {
              tmp.z = 1.0f;
            }
#endif
          }
          // agm_base++;
          idk++;
          if (idk <= idm && idk < kSizeK) {
            tmp.w = agm_ptr[agm_base + 3];
#ifdef _UNIT
            if (idk == idm) {
              tmp.w = 1.0f;
            }
#endif
          }
#endif
        }
        alm_base += J_WGDM / 2;
        ((float *)alm)[alm_base] = tmp.w;
        alm_base -= J_WGDM;
        ((float *)alm)[alm_base] = tmp.z;
        alm_base -= J_WGDM;
        ((float *)alm)[alm_base] = tmp.y;
        alm_base -= J_WGDM;
        ((float *)alm)[alm_base] = tmp.x;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      if (kSizeK - kwg >= J_WGDK && b_direct) {
        v2_b_global_to_local_vectorizeN(bgm, blm, b_offset, b_ld, kwg, ngrid,
                                        lid, kSizeN, kSizeK);
      } else {
        v2_b_global_to_local_scalarN(bgm, blm, b_offset, b_ld, kwg, ngrid, lid,
                                     kSizeN, kSizeK);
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
      float *cgm_ptr = (float *)cgm;
      int cid = idm + idn * c_ld + c_offset;
      int cpdid = _ni * (J_MWID / J_VW);
      if (idn < kSizeN) {
        // Only this way can
        if (idm < kSizeM) {
          // cgm_ptr[cid] = alpha * cpd[cpdid].x + beta * cgm_ptr[cid];
          cgm_ptr[cid] = alpha * cpd[cpdid].x;
        }
        if (idm + 1 < kSizeM) {
          // cgm_ptr[cid + 1] = alpha * cpd[cpdid].y + beta * cgm_ptr[cid + 1];
          cgm_ptr[cid + 1] = alpha * cpd[cpdid].y;
        }
        if (idm + 2 < kSizeM) {
          // cgm_ptr[cid + 2] = alpha * cpd[cpdid].z + beta * cgm_ptr[cid + 2];
          cgm_ptr[cid + 2] = alpha * cpd[cpdid].z;
        }
        if (idm + 3 < kSizeM) {
          // cgm_ptr[cid + 3] = alpha * cpd[cpdid].w + beta * cgm_ptr[cid + 3];
          cgm_ptr[cid + 3] = alpha * cpd[cpdid].w;
        }

        idm += J_MDIMCD * J_VW;
        cid += J_MDIMCD * J_VW;
        cpdid++;
        if (idm < kSizeM) {
          // cgm_ptr[cid] = alpha * cpd[cpdid].x + beta * cgm_ptr[cid];
          cgm_ptr[cid] = alpha * cpd[cpdid].x;
        }
        if (idm + 1 < kSizeM) {
          // cgm_ptr[cid + 1] = alpha * cpd[cpdid].y + beta * cgm_ptr[cid + 1];
          cgm_ptr[cid + 1] = alpha * cpd[cpdid].y;
        }
        if (idm + 2 < kSizeM) {
          // cgm_ptr[cid + 2] = alpha * cpd[cpdid].z + beta * cgm_ptr[cid + 2];
          cgm_ptr[cid + 2] = alpha * cpd[cpdid].z;
        }
        if (idm + 3 < kSizeM) {
          // cgm_ptr[cid + 3] = alpha * cpd[cpdid].w + beta * cgm_ptr[cid + 3];
          cgm_ptr[cid + 3] = alpha * cpd[cpdid].w;
        }
      }
    }
  }
}

)"