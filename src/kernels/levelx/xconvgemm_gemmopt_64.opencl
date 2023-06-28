R"(
inline void b_global_to_local_vectorizeN_64(const __global float4* restrict bgm,
                                         __local float4* blm,
                                         const int b_offset, const int b_ld,
                                         const int kwg, const int ngrid,
                                         const int lid, const int kSizeN,
                                         const int kSizeK) {
  // Suppose b_ld % J_VW == 0 && b_offset % J_VW == 0
  // Suppose J_WGDK = 16 and J_MDIMCD * J_NDIMCD = 256
  // So that there are 2 * 256 float4 in blm.
  // Suppose that idk < kSizeK
  const int idn = ngrid * J_WGDN + lid / 4;
  const int idk = kwg + lid % 4 * J_VW;
  const int bgm_base = (idk + idn * b_ld + b_offset) / J_VW;
  int blm_base = (lid / 4) + (lid % 4 * 4) * J_WGDN;
  float4 tmp;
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
}

inline void b_global_to_local_scalarN_64(const __global float* restrict bgm,
                                      __local float4* blm, const int b_offset,
                                      const int b_ld, const int kwg,
                                      const int ngrid, const int lid,
                                      const int kSizeN, const int kSizeK) {
  // Suppose J_WGDK = 16 and J_MDIMCD * J_NDIMCD = 256
  // So that there are 2 * 256 float4 in blm.
  const int idn = ngrid * J_WGDN + lid / 4;
  int idk = kwg + lid % 4 * J_VW;
  int bgm_base = idk + idn * b_ld + b_offset;
  int blm_base = (lid / 4) + (lid % 4 * 4) * J_WGDN;
  float4 tmp;
  if (idk < kSizeK && idn < kSizeN) {
    if (idk + 4 < kSizeK) {
      tmp.x = bgm[bgm_base];
      bgm_base++;
      tmp.y = bgm[bgm_base];
      bgm_base++;
      tmp.z = bgm[bgm_base];
      bgm_base++;
      tmp.w = bgm[bgm_base];
      bgm_base -= 3;
    } else {
      tmp.x = bgm[bgm_base];
      bgm_base++;
      idk++;
      tmp.y = (idk < kSizeK) ? bgm[bgm_base] : 0;
      bgm_base++;
      idk++;
      tmp.z = (idk < kSizeK) ? bgm[bgm_base] : 0;
      bgm_base++;
      idk++;
      tmp.w = (idk < kSizeK) ? bgm[bgm_base] : 0;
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
}

__kernel __attribute__((reqd_work_group_size(J_MDIMCD, J_NDIMCD, 1))) void
XconvgemmNormal_gemmopt_64(
    const int num_patches, const int num_kernels, const int patch_size,
    const __global float* restrict kernelgm, const int kernel_offset,
    __global float* resultgm, const int result_offset, const int result_stride,
    const __global float* restrict imagegm, const int image_offset,
    const int input_h, const int input_w, const int channels,
    const int kernel_h, const int kernel_w, const int pad_h, const int pad_w,
    const int stride_h, const int stride_w, const int dilation_h,
    const int dilation_w, const int output_h, const int output_w) {
  const int batch = get_group_id(2);
  const int image_offset_batch =
      image_offset + channels * input_h * input_w * batch;
  const int result_offset_batch = result_offset + result_stride * batch;

  const int mgrid = get_group_id(0);
  const int ngrid = get_group_id(1);
  const int mlid = get_local_id(0);
  const int nlid = get_local_id(1);
  const int lid = nlid * J_MDIMCD + mlid;

  // Local memory:
  // 8K + 8K = 16K.
  __local float4 alm[J_WGDM * J_WGDK / J_VW];
  __local float4 blm[J_WGDN * J_WGDK / J_VW];

  // Register (float4):
  //   apd: J_MWID / 4 = 8 / 4 = 2
  //   bpd: J_MWID / 4 = 8 / 4 = 2
  //   cpd: J_NWID * J_MWID / 4 = 8 * 8 / 4 = 16
  //   20 registers in total.
  float4 apd[J_MWID / J_VW];
  float4 bpd;//[J_NWID / J_VW];
  float4 cpd[J_NWID * J_MWID / J_VW];

  // Initialize private memory
  for (int _i = 0; _i < J_MWID * J_NWID / J_VW; _i++) {
    cpd[_i].x = 0;
    cpd[_i].y = 0;
    cpd[_i].z = 0;
    cpd[_i].w = 0;
  }

  bool b_direct = patch_size % J_VW == 0 && kernel_offset % J_VW == 0;
  for (int kwg = 0; kwg < patch_size; kwg += J_WGDK) {
    //===load a:
    GlobalToLocalCheckedImage_normal(
        imagegm, alm, image_offset_batch, output_w, kwg, mgrid, lid, input_h,
        input_w, channels, kernel_h, kernel_w, pad_h, pad_w, stride_h, stride_w,
        dilation_h, dilation_w, num_patches, patch_size);

    //===load b:
    if (kwg + J_WGDK <= patch_size && b_direct) {
      b_global_to_local_vectorizeN_64(kernelgm, blm, kernel_offset, patch_size,
                                   kwg, ngrid, lid, num_kernels, patch_size);
    } else {
      b_global_to_local_scalarN_64(kernelgm, blm, kernel_offset, patch_size, kwg,
                                ngrid, lid, num_kernels, patch_size);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    //===calc c:
    int moffset = mlid;
    int noffset = nlid;
    for (int _kli = 0; _kli < J_WGDK; ++_kli) {
      apd[0] = alm[moffset];
      apd[1] = alm[moffset + 16];
      bpd = blm[noffset];

      cpd[0] += apd[0] * bpd.x;
      cpd[1] += apd[1] * bpd.x;
      cpd[2] += apd[0] * bpd.y;
      cpd[3] += apd[1] * bpd.y;
      cpd[4] += apd[0] * bpd.z;
      cpd[5] += apd[1] * bpd.z;
      cpd[6] += apd[0] * bpd.w;
      cpd[7] += apd[1] * bpd.w;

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
    float* cgm_ptr = (float*)resultgm;
    int cid = idm + idn * num_patches + result_offset_batch;
    int cpdid = _ni * (J_MWID / J_VW);
    if (idn < num_kernels) {
      // Only this way can
      if (idm < num_patches) {
        cgm_ptr[cid] = cpd[cpdid].x;
      }
      if (idm + 1 < num_patches) {
        cgm_ptr[cid + 1] = cpd[cpdid].y;
      }
      if (idm + 2 < num_patches) {
        cgm_ptr[cid + 2] = cpd[cpdid].z;
      }
      if (idm + 3 < num_patches) {
        cgm_ptr[cid + 3] = cpd[cpdid].w;
      }

      idm += J_MDIMCD * J_VW;
      cid += J_MDIMCD * J_VW;
      cpdid++;
      if (idm < num_patches) {
        cgm_ptr[cid] = cpd[cpdid].x;
      }
      if (idm + 1 < num_patches) {
        cgm_ptr[cid + 1] = cpd[cpdid].y;
      }
      if (idm + 2 < num_patches) {
        cgm_ptr[cid + 2] = cpd[cpdid].z;
      }
      if (idm + 3 < num_patches) {
        cgm_ptr[cid + 3] = cpd[cpdid].w;
      }
    }
  }
}

// ConvGEMM kernel
__kernel __attribute__((reqd_work_group_size(J_MDIMCD, J_NDIMCD, 1))) void
XconvgemmFlip_gemmopt_64(
    const int num_patches, const int num_kernels, const int patch_size,
    const __global float* restrict kernelgm, const int kernel_offset,
    __global float* resultgm, const int result_offset, const int result_stride,
    const __global float* restrict imagegm, const int image_offset,
    const int input_h, const int input_w, const int channels,
    const int kernel_h, const int kernel_w, const int pad_h, const int pad_w,
    const int stride_h, const int stride_w, const int dilation_h,
    const int dilation_w, const int output_h, const int output_w) {
  const int batch = get_group_id(2);
  const int image_offset_batch =
      image_offset + channels * input_h * input_w * batch;
  const int result_offset_batch = result_offset + result_stride * batch;

  const int mgrid = get_group_id(0);
  const int ngrid = get_group_id(1);
  const int mlid = get_local_id(0);
  const int nlid = get_local_id(1);
  const int lid = nlid * J_MDIMCD + mlid;

  // Local memory:
  // 8K + 8K = 16K.
  __local float4 alm[J_WGDM * J_WGDK / J_VW];
  __local float4 blm[J_WGDN * J_WGDK / J_VW];

  // Register (float4):
  //   apd: J_MWID / 4 = 8 / 4 = 2
  //   bpd: J_MWID / 4 = 8 / 4 = 2
  //   cpd: J_NWID * J_MWID / 4 = 8 * 8 / 4 = 16
  //   20 registers in total.
  float4 apd[J_MWID / J_VW];
  float4 bpd;//[J_NWID / J_VW];
  float4 cpd[J_NWID * J_MWID / J_VW];

  // Initialize private memory
  for (int _i = 0; _i < J_MWID * J_NWID / J_VW; _i++) {
    cpd[_i].x = 0;
    cpd[_i].y = 0;
    cpd[_i].z = 0;
    cpd[_i].w = 0;
  }

  bool b_direct = patch_size % J_VW == 0 && kernel_offset % J_VW == 0;
  for (int kwg = 0; kwg < patch_size; kwg += J_WGDK) {
    //===load a:
    GlobalToLocalCheckedImage_flip(
        imagegm, alm, image_offset_batch, output_w, kwg, mgrid, lid, input_h,
        input_w, channels, kernel_h, kernel_w, pad_h, pad_w, stride_h, stride_w,
        dilation_h, dilation_w, num_patches, patch_size);

    //===load b:
    if (kwg + J_WGDK <= patch_size && b_direct) {
      b_global_to_local_vectorizeN_64(kernelgm, blm, kernel_offset, patch_size,
                                   kwg, ngrid, lid, num_kernels, patch_size);
    } else {
      b_global_to_local_scalarN_64(kernelgm, blm, kernel_offset, patch_size, kwg,
                                ngrid, lid, num_kernels, patch_size);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    //===calc c:
    int moffset = mlid;
    int noffset = nlid;
    for (int _kli = 0; _kli < J_WGDK; ++_kli) {
      apd[0] = alm[moffset];
      apd[1] = alm[moffset + 16];
      bpd = blm[noffset];

      cpd[0] += apd[0] * bpd.x;
      cpd[1] += apd[1] * bpd.x;
      cpd[2] += apd[0] * bpd.y;
      cpd[3] += apd[1] * bpd.y;
      cpd[4] += apd[0] * bpd.z;
      cpd[5] += apd[1] * bpd.z;
      cpd[6] += apd[0] * bpd.w;
      cpd[7] += apd[1] * bpd.w;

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
    float* cgm_ptr = (float*)resultgm;
    int cid = idm + idn * num_patches + result_offset_batch;
    int cpdid = _ni * (J_MWID / J_VW);
    if (idn < num_kernels) {
      // Only this way can
      if (idm < num_patches) {
        cgm_ptr[cid] = cpd[cpdid].x;
      }
      if (idm + 1 < num_patches) {
        cgm_ptr[cid + 1] = cpd[cpdid].y;
      }
      if (idm + 2 < num_patches) {
        cgm_ptr[cid + 2] = cpd[cpdid].z;
      }
      if (idm + 3 < num_patches) {
        cgm_ptr[cid + 3] = cpd[cpdid].w;
      }

      idm += J_MDIMCD * J_VW;
      cid += J_MDIMCD * J_VW;
      cpdid++;
      if (idm < num_patches) {
        cgm_ptr[cid] = cpd[cpdid].x;
      }
      if (idm + 1 < num_patches) {
        cgm_ptr[cid + 1] = cpd[cpdid].y;
      }
      if (idm + 2 < num_patches) {
        cgm_ptr[cid + 2] = cpd[cpdid].z;
      }
      if (idm + 3 < num_patches) {
        cgm_ptr[cid + 3] = cpd[cpdid].w;
      }
    }
  }
}

)"