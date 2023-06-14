R"(
#pragma OPENCL EXTENSION cl_khr_global_int32_base_atomics:enable
#pragma OPENCL EXTENSION cl_khr_global_int32_base_atomics:enable
#define J_WGDM 128   // Tile-size in dimension M
#define J_WGDN 128   // Tile-size in dimension M
#define J_WGDK 16    // Tile-size in dimension K
#define J_MDIMCD 16  // Threads per workgroup in M-dimension
#define J_NDIMCD 16  // Threads per workgroup in N-dimension
#define J_VW 4       // Vector width

#define J_MWID (J_WGDM / J_MDIMCD)  // Tile-size per work-item (M-dimension), now 8
#define J_NWID (J_WGDN / J_NDIMCD)  // Tile-size per work-item (N-dimension), now 8

#if J_VW == 1
    typedef real realMD;
#elif J_VW == 2
    typedef real2 realMD;
#elif J_VW == 4
    typedef real4 realMD;
#elif J_VW == 8
    typedef real8 realMD;
#elif J_VW == 16
    typedef real16 realMD;
#endif
inline void a_global_to_local_scalarN(const __global real* restrict agm,
                                     __local realMD* alm, const int a_offset,
                                     const int a_ld, const int kwg,
                                     const int mgrid,
                                     const int lid, const int kSizeM,
                                     const int kSizeK) {
    // Suppose J_WGDK = 16 and J_MDIMCD * J_NDIMCD = 256
    // So that there are 2 * 256 realMD in alm.
    int idm = mgrid * J_WGDM + lid % 32 * J_VW;
    int idk = kwg + lid / 32;
    int agm_base = idm + idk * a_ld + a_offset;
    __private realMD tmp;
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
        alm[lid] = (realMD)(0, 0, 0, 0);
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
        alm[lid + 256] = (realMD)(0, 0, 0, 0);
    }
}

inline void a_global_to_local_vectorizeN(const __global realMD* restrict agm,
                                        __local realMD* alm, const int a_offset,
                                        const int a_ld, const int kwg,
                                        const int mgrid,
                                        const int lid, const int kSizeM,
                                        const int kSizeK) {
    int idm = mgrid * J_WGDM + lid % 32 * J_VW;
    int idk = kwg + lid / 32;
    int agm_base = (idm + idk * a_ld + a_offset) / J_VW;
    if (idm < kSizeM) 
    {
        alm[lid] = agm[agm_base];
        alm[lid + 256] = agm[agm_base + 2 * a_ld];  // J_WGDK / 2 / J_VW = 2
    } 
    else {
        alm[lid] = (realMD)(0, 0, 0, 0);
        alm[lid + 256] = (realMD)(0, 0, 0, 0);
    }
}
inline void b_global_to_local_vectorizeT(const __global realMD* restrict bgm,
                                        __local realMD* blm, const int b_offset,
                                        const int b_ld, const int kwg,
                                        const int ngrid,
                                        const int lid, const int kSizeN,
                                        const int kSizeK) {
                int idn = ngrid * J_WGDN + lid % 32 * J_VW;
                int idk = kwg + lid / 32;
                int bgm_base = (idn + idk * b_ld + b_offset) / J_VW;
                if (idn < kSizeN) {
                    blm[lid] = bgm[bgm_base];
                    blm[lid + 256] = bgm[bgm_base + 2 * b_ld]; // J_WGDK / 2 / J_VW = 2
                } else {
                    blm[lid] = (realMD)(0, 0, 0, 0);
                    blm[lid + 256] = (realMD)(0, 0, 0, 0);
                }         
}

inline void b_global_to_local_vectorizeT_register(const __global realMD* restrict bgm,
                                        __local realMD* blm, const int b_offset,
                                        const int b_ld, const int kwg,
                                        const int ngrid,
                                        const int lid, const int kSizeN,
                                        const int kSizeK, const int _isUnit) {
                        int idn = ngrid * J_WGDN + lid % 32 * J_VW;
                        int idk = kwg + lid / 32;
                        int bgm_base = (idn + idk * b_ld + b_offset) / J_VW;
                        int4 *bgm_ptr = (int4 *)bgm;
                        __private int4 bpd[2];
                        if (idn < kSizeN) {
                            bpd[0] = bgm_ptr[bgm_base];
                            bpd[1] = bgm_ptr[bgm_base + 2 * b_ld]; // J_WGDK / 2 / J_VW = 2
                        } else {
                            bpd[0] = (int4)(0, 0, 0, 0);
                            bpd[1] = (int4)(0, 0, 0, 0);
                        }   
                        int4 sub_group_inside_idk = (int4)(idk);
                        int4 mask = (int4)1;
                        int4 mask_eq = (int4)1;
                        int4 temp ;temp.x = idn;temp.y = idn + 1;temp.z = idn + 2;temp.w = idn + 3;
#ifdef _UNIT
    #ifdef _LOWER          
                        mask =  sub_group_inside_idk < temp ;          
    #else
                        
                        mask =  sub_group_inside_idk > temp ;
    #endif
                        mask_eq = (sub_group_inside_idk == temp);

                        bpd[0] &= (mask);
                        bpd[0] |= (mask_eq & 0x3f800000);//0x3f800000 float情况下的二进制1;
                       
                        mask = (int4)1;
                        mask_eq = (int4)1;
                        sub_group_inside_idk = (int4)(idk + J_MWID);
    #ifdef _LOWER  
                        mask = sub_group_inside_idk < temp;
                        
    #else 
                        mask = sub_group_inside_idk > temp;
                        
    #endif
                        mask_eq = sub_group_inside_idk == temp;
                        
                        bpd[1] &= (mask);
                        bpd[1] |= (mask_eq & 0x3f800000);
                        
#else

   #ifdef _LOWER          
                        mask =  sub_group_inside_idk <= temp ;          
    #else
                        
                        mask =  sub_group_inside_idk >= temp ;
    #endif
                        bpd[0] &= (mask);
                       
                        mask = (int4)1;
                        mask_eq = (int4)1;
                        sub_group_inside_idk = (int4)(idk + J_MWID);
    #ifdef _LOWER  
                        mask = sub_group_inside_idk <= temp;
                        
    #else 
                        mask = sub_group_inside_idk >= temp;
                        
    #endif                  
                        bpd[1] &= (mask);
#endif              
                        barrier(CLK_LOCAL_MEM_FENCE);

                        int4 *blm_ptr = &blm[lid];
                        *blm_ptr =  bpd[0];
                        int4 *blm_ptr_256 = &blm[lid + 256];
                        *blm_ptr_256 =  bpd[1];
}

inline void b_global_to_local_scalarT(const __global real* restrict bgm,
                                     __local realMD* blm, const int b_offset,
                                     const int b_ld, const int kwg,
                                     const int ngrid,
                                     const int lid, const int kSizeN,
                                     const int kSizeK, const int _isUnit) {
    // Suppose J_WGDK = 16 and J_MDIMCD * J_NDIMCD = 256
    // So that there are 2 * 256 float4 in blm.
    int idn = ngrid * J_WGDN + lid % 32 * J_VW;
    int idk = kwg + lid / 32;
    int bgm_base = idn + idk * b_ld + b_offset;
    __private realMD tmp;
    if (idk < kSizeK && idn < kSizeN) {
        if (idn + 4 < kSizeN) { 
#ifdef _LOWER
            tmp.x = idk > idn ? 0 : (_isUnit == 1 ? (idk == idn ? 1.0f : bgm[bgm_base]) : bgm[bgm_base]);
            tmp.y = idk > (idn + 1) ? 0 : (_isUnit == 1 ? (idk == (idn + 1) ? 1.0f : bgm[bgm_base + 1]) : bgm[bgm_base + 1]);
            tmp.z = idk > (idn + 2) ? 0 : (_isUnit == 1 ? (idk == (idn + 2) ? 1.0f : bgm[bgm_base + 2]) : bgm[bgm_base + 2]);
            tmp.w = idk > (idn + 3) ? 0 : (_isUnit == 1 ? (idk == (idn + 3) ? 1.0f : bgm[bgm_base + 3]) : bgm[bgm_base + 3]);
#else
            tmp.x = idk < idn ? 0 : (_isUnit == 1 ? (idk == idn ? 1.0f : bgm[bgm_base]) : bgm[bgm_base]);
            tmp.y = idk < (idn + 1) ? 0 : (_isUnit == 1 ? (idk == (idn + 1) ? 1.0f : bgm[bgm_base + 1]) : bgm[bgm_base + 1]);
            tmp.z = idk < (idn + 2) ? 0 : (_isUnit == 1 ? (idk == (idn + 2) ? 1.0f : bgm[bgm_base + 2]) : bgm[bgm_base + 2]);
            tmp.w = idk < (idn + 3) ? 0 : (_isUnit == 1 ? (idk == (idn + 3) ? 1.0f : bgm[bgm_base + 3]) : bgm[bgm_base + 3]);
#endif
        } else {
#ifdef _LOWER
            tmp.x = idk > idn ? 0 : (_isUnit == 1 ? (idk == idn ? 1.0f : bgm[bgm_base]) : bgm[bgm_base]);
            tmp.y = (idn + 1 < kSizeN) ? (idk > (idn + 1) ? 0 : (_isUnit == 1 ? (idk == (idn + 1) ? 1.0f : bgm[bgm_base + 1]) : bgm[bgm_base + 1])) : 0;
            tmp.z = (idn + 2 < kSizeN) ? (idk > (idn + 2) ? 0 : (_isUnit == 1 ? (idk == (idn + 2) ? 1.0f : bgm[bgm_base + 2]) : bgm[bgm_base + 2])) : 0;
            tmp.w = (idn + 3 < kSizeN) ? (idk > (idn + 3) ? 0 : (_isUnit == 1 ? (idk == (idn + 3) ? 1.0f : bgm[bgm_base + 3]) : bgm[bgm_base + 3])) : 0;
#else
            tmp.x = idk < idn ? 0 : (_isUnit == 1 ? (idk == idn ? 1.0f : bgm[bgm_base]) : bgm[bgm_base]);
            tmp.y = (idn + 1 < kSizeN) ? (idk < (idn + 1) ? 0 : (_isUnit == 1 ? (idk == (idn + 1) ? 1.0f : bgm[bgm_base + 1]) : bgm[bgm_base + 1])) : 0;
            tmp.z = (idn + 2 < kSizeN) ? (idk < (idn + 2) ? 0 : (_isUnit == 1 ? (idk == (idn + 2) ? 1.0f : bgm[bgm_base + 2]) : bgm[bgm_base + 2])) : 0;
            tmp.w = (idn + 3 < kSizeN) ? (idk < (idn + 3) ? 0 : (_isUnit == 1 ? (idk == (idn + 3) ? 1.0f : bgm[bgm_base + 3]) : bgm[bgm_base + 3])) : 0;
#endif
        }
        blm[lid] = tmp;
    } else {
        blm[lid] = (realMD)(0, 0, 0, 0);
    }
   
    idk += J_WGDK / 2;
    bgm_base = idn + idk * b_ld + b_offset;
    if (idk < kSizeK && idn < kSizeN) {
        if (idn + 4 < kSizeN) { 
#ifdef _LOWER
            tmp.x = idk > idn ? 0 : (_isUnit == 1 ? (idk == idn ? 1.0f : bgm[bgm_base]) : bgm[bgm_base]);
            tmp.y = idk > (idn + 1) ? 0 : (_isUnit == 1 ? (idk == (idn + 1) ? 1.0f : bgm[bgm_base + 1]) : bgm[bgm_base + 1]);
            tmp.z = idk > (idn + 2) ? 0 : (_isUnit == 1 ? (idk == (idn + 2) ? 1.0f : bgm[bgm_base + 2]) : bgm[bgm_base + 2]);
            tmp.w = idk > (idn + 3) ? 0 : (_isUnit == 1 ? (idk == (idn + 3) ? 1.0f : bgm[bgm_base + 3]) : bgm[bgm_base + 3]);
#else
            tmp.x = idk < idn ? 0 : (_isUnit == 1 ? (idk == idn ? 1.0f : bgm[bgm_base]) : bgm[bgm_base]);
            tmp.y = idk < (idn + 1) ? 0 : (_isUnit == 1 ? (idk == (idn + 1) ? 1.0f : bgm[bgm_base + 1]) : bgm[bgm_base + 1]);
            tmp.z = idk < (idn + 2) ? 0 : (_isUnit == 1 ? (idk == (idn + 2) ? 1.0f : bgm[bgm_base + 2]) : bgm[bgm_base + 2]);
            tmp.w = idk < (idn + 3) ? 0 : (_isUnit == 1 ? (idk == (idn + 3) ? 1.0f : bgm[bgm_base + 3]) : bgm[bgm_base + 3]);
#endif
        } else {
#ifdef _LOWER
            tmp.x = idk > idn ? 0 : (_isUnit == 1 ? (idk == idn ? 1.0f : bgm[bgm_base]) : bgm[bgm_base]);
            tmp.y = (idn + 1 < kSizeN) ? (idk > (idn + 1) ? 0 : (_isUnit == 1 ? (idk == (idn + 1) ? 1.0f : bgm[bgm_base + 1]) : bgm[bgm_base + 1])) : 0;
            tmp.z = (idn + 2 < kSizeN) ? (idk > (idn + 2) ? 0 : (_isUnit == 1 ? (idk == (idn + 2) ? 1.0f : bgm[bgm_base + 2]) : bgm[bgm_base + 2])) : 0;
            tmp.w = (idn + 3 < kSizeN) ? (idk > (idn + 3) ? 0 : (_isUnit == 1 ? (idk == (idn + 3) ? 1.0f : bgm[bgm_base + 3]) : bgm[bgm_base + 3])) : 0;
#else
            tmp.x = idk < idn ? 0 : (_isUnit == 1 ? (idk == idn ? 1.0f : bgm[bgm_base]) : bgm[bgm_base]);
            tmp.y = (idn + 1 < kSizeN) ? (idk < (idn + 1) ? 0 : (_isUnit == 1 ? (idk == (idn + 1) ? 1.0f : bgm[bgm_base + 1]) : bgm[bgm_base + 1])) : 0;
            tmp.z = (idn + 2 < kSizeN) ? (idk < (idn + 2) ? 0 : (_isUnit == 1 ? (idk == (idn + 2) ? 1.0f : bgm[bgm_base + 2]) : bgm[bgm_base + 2])) : 0;
            tmp.w = (idn + 3 < kSizeN) ? (idk < (idn + 3) ? 0 : (_isUnit == 1 ? (idk == (idn + 3) ? 1.0f : bgm[bgm_base + 3]) : bgm[bgm_base + 3])) : 0;
#endif
        }
        blm[lid + 256] = tmp;
    } else {
        blm[lid + 256] = (realMD)(0, 0, 0, 0);
    }
   
}
inline void strmm(const int mgrid, const int ngrid,const int kSizeM, const int kSizeN, const int kSizeK,
                                                            const real arg_alpha, const real arg_beta,
                                                            __global realMD* agm,
                                                            const int a_offset, const int a_ld,
                                                            const __global realMD* restrict bgm,
                                                            const int b_offset, const int b_ld,
                                                            __local realMD *alm,__local realMD *blm,
                                                            const int _isLeft, const int _isUnit)
{
       __private const int mlid = get_local_id(0);
       __private const int nlid = get_local_id(1);
       __private const int lid = get_local_linear_id();

       __private const real alpha = arg_alpha;
       __private const real beta = arg_beta;


        __private realMD apd[J_MWID / J_VW];
        __private realMD bpd[J_NWID / J_VW];
        __private realMD cpd[J_NWID * J_MWID / J_VW];

        for (int _i = 0; _i < J_MWID * J_NWID / J_VW; _i++) {
            cpd[_i] = (realMD)(0,0,0,0);
        }

        bool a_direct = a_ld % J_VW == 0 && a_offset % J_VW == 0;
        bool b_direct = b_ld % J_VW == 0 && b_offset % J_VW == 0;
#ifdef _LOWER
        for (int kwg = (ngrid + 1) * J_WGDM - J_WGDK; kwg >= 0; kwg -= J_WGDK)
#else
        for (int kwg = (ngrid) * J_WGDM; kwg < kSizeK; kwg += J_WGDK)
#endif
        {
            barrier(CLK_LOCAL_MEM_FENCE);
            if (kSizeK - kwg >= J_WGDK && a_direct)
            {
                a_global_to_local_vectorizeN(agm, alm, a_offset, a_ld, kwg,
                                                         mgrid, lid, kSizeM,
                                                         kSizeK);                      
            }else {
                a_global_to_local_scalarN(agm, alm, a_offset, a_ld, kwg,
                                      mgrid, lid, kSizeM, kSizeK);
            }
            if (kSizeK - kwg >= J_WGDK && b_direct) {
                
                b_global_to_local_vectorizeT_register(bgm, blm, b_offset, b_ld, kwg,
                                                         ngrid, lid, kSizeN,
                                                         kSizeK, _isUnit);                     
            }else {
                b_global_to_local_scalarT(bgm, blm, b_offset, b_ld, kwg,
                                      ngrid, lid, kSizeN, kSizeK, _isUnit);
             }

            barrier(CLK_LOCAL_MEM_FENCE);

            __private int moffset = mlid;
            __private int noffset = nlid;
            for (int _kli = 0; _kli < J_WGDK; _kli++)
            {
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
            real* cgm_ptr = (real*)agm;
            int cid = idm + idn * a_ld + a_offset;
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

__kernel void strmm_NT(const int kSizeM, const int kSizeN, const int kSizeK,
                       const real arg_alpha, const real arg_beta,
                       __global realMD* restrict agm,
                       const int a_offset, const int a_ld,
                       const __global realMD* restrict bgm,
                       const int b_offset, const int b_ld,
                       const int _isLeft,const int _isUnit,
                       __global int *_valid_block_index_gm, const int _block_size, const int _real_block_nums)
{
                const int real_block_idx = get_group_id(0);
                const int real_block_idy = get_group_id(1);
                const int real_global_block_index = real_block_idy * get_num_groups(0) + real_block_idx;
                const int block_dim_x = (kSizeK + J_WGDM - 1) / J_WGDM;
                const int block_dim_y = (kSizeM + J_WGDM - 1) / J_WGDM;
                const int local_id_x = get_local_id(0);
                const int local_id_y = get_local_id(1);
                __private const int lid = get_local_linear_id();

                __local realMD alm[J_WGDM * J_WGDK / J_VW];
                __local realMD blm[J_WGDN * J_WGDK / J_VW];

                alm[lid] = 0.0f;
                blm[lid] = 0.0f;
                alm[lid + 256] = 0.0f;
                blm[lid + 256] = 0.0f;

                __local int block_index_local[1];
                block_index_local[0] = 0;
                barrier(CLK_LOCAL_MEM_FENCE);

                int *global_block_index_ptr = _valid_block_index_gm;
                for(int i = 0;i < _block_size;i += _real_block_nums)
                {
                        int block_idx, block_idy;
                        if(real_global_block_index + i >= _block_size){
                                return;
                        }
                        if(local_id_x == 0 && local_id_y == 0)
                        {
                            block_index_local[0] = global_block_index_ptr[real_global_block_index + i];
                        }
                        barrier(CLK_LOCAL_MEM_FENCE);  

                        block_idx = block_index_local[0] % block_dim_x;
                        block_idy = block_index_local[0] / block_dim_x;  
                        
                        strmm(block_idy,block_idx, kSizeM, kSizeN, kSizeK,arg_alpha,arg_beta,agm,a_offset, a_ld,
                                                                                    bgm,b_offset,b_ld,
                                                                                    alm,blm,_isLeft, _isUnit);  
                                   
                }
                
}
)"