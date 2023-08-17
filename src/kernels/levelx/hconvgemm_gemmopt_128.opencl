R"(
__kernel __attribute__((reqd_work_group_size(J_H_MDIMCD, J_H_NDIMCD, 1))) void
HconvgemmNormal_gemmopt(
    const int num_patches, const int num_kernels, const int patch_size,
    const __global half* restrict kernelgm, const int kernel_offset,
    __global half* resultgm, const int result_offset, const int result_stride,
    const __global half* restrict imagegm, const int image_offset,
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
  const int lid = nlid * J_H_MDIMCD + mlid;

  // Local memory:
  // 8K + 8K = 16K.
  __local half alm[J_H_WGDM * J_H_WGDK * 2];
  __local half blm[J_H_WGDN * J_H_WGDK * 2];

  // Register (float4):
  //   apd: 8 half ==> 8 float = 2 v4;
  //   bpd: 8 half ==> 8 float = 2 v4;
  //   cpd: 8 * 8 float ==> 16 v4;
  //   20 registers in total.
  __private float4 apd[2];
  __private float4 bpd[2];
  __private float4 cpd0[4];
  __private float4 cpd1[4];
  __private float4 cpd2[4];
  __private float4 cpd3[4];

  // Initialize private memory
  for (int _i = 0; _i < 4; _i++) {
    cpd0[_i] = (float4)(0.0, 0.0, 0.0, 0.0);
    cpd1[_i] = (float4)(0.0, 0.0, 0.0, 0.0);
    cpd2[_i] = (float4)(0.0, 0.0, 0.0, 0.0);
    cpd3[_i] = (float4)(0.0, 0.0, 0.0, 0.0);
  }

  bool b_direct = patch_size % J_H_VW == 0 && kernel_offset % J_H_VW == 0;
  for (int kwg = 0; kwg < patch_size; kwg += J_H_WGDK) {
    //===load a:
    GlobalToLocalCheckedImage_normal(
        imagegm, alm, image_offset_batch, output_w, kwg, mgrid, lid, input_h,
        input_w, channels, kernel_h, kernel_w, pad_h, pad_w, stride_h, stride_w,
        dilation_h, dilation_w, num_patches, patch_size);

    // //===load b:
    if (kwg + J_H_WGDK <= patch_size && b_direct) {
      b_global_to_local_vectorizeN(kernelgm, blm, kernel_offset, patch_size,
                                   kwg, ngrid, lid, num_kernels, patch_size);
    } else {
      b_global_to_local_scalarN(kernelgm, blm, kernel_offset, patch_size, kwg,
                                ngrid, lid, num_kernels, patch_size);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    //===calc c:
    int moffset = mlid;
    int noffset = nlid;
    for (int _kli = 0; _kli < J_H_WGDK; ++_kli) {
      apd[0] = vload_half4(moffset, alm);
      apd[1] = vload_half4(moffset + 16, alm);
      bpd[0] = vload_half4(noffset, blm);
      bpd[1] = vload_half4(noffset + 16, blm);

      cpd0[0] += apd[0] * bpd[0].x;
      cpd0[1] += apd[1] * bpd[0].x;
      cpd0[2] += apd[0] * bpd[0].y;
      cpd0[3] += apd[1] * bpd[0].y;
      cpd1[0] += apd[0] * bpd[0].z;
      cpd1[1] += apd[1] * bpd[0].z;
      cpd1[2] += apd[0] * bpd[0].w;
      cpd1[3] += apd[1] * bpd[0].w;
      cpd2[0] += apd[0] * bpd[1].x;
      cpd2[1] += apd[1] * bpd[1].x;
      cpd2[2] += apd[0] * bpd[1].y;
      cpd2[3] += apd[1] * bpd[1].y;
      cpd3[0] += apd[0] * bpd[1].z;
      cpd3[1] += apd[1] * bpd[1].z;
      cpd3[2] += apd[0] * bpd[1].w;
      cpd3[3] += apd[1] * bpd[1].w;

      moffset += 32;
      noffset += 32;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  // Store C to global memory.
  // Scalar version is supported.
  // If add this part into an inline function, the performance will be worse.
  for (int _ni = 0; _ni < 2; _ni++) {
    int idm = mlid * 4 + mgrid * J_H_WGDM;
    int idn = (_ni + nlid * 4) + ngrid * J_H_WGDN;
    int cid = idm + idn * num_patches + result_offset_batch;
    if (idn < num_kernels) {
      if (idm < num_patches) {
        vstore_half(cpd0[_ni * 2].x, cid, resultgm);
      }
      if (idm + 1 < num_patches) {
        vstore_half(cpd0[_ni * 2].y, cid + 1, resultgm);
      }
      if (idm + 2 < num_patches) {
        vstore_half(cpd0[_ni * 2].z, cid + 2, resultgm);
      }
      if (idm + 3 < num_patches) {
        vstore_half(cpd0[_ni * 2].w, cid + 3, resultgm);
      }
      idm += J_H_MDIMCD * 4;
      cid += J_H_MDIMCD * 4;
      if (idm < num_patches) {
        vstore_half(cpd0[_ni * 2 + 1].x, cid, resultgm);
      }
      if (idm + 1 < num_patches) {
        vstore_half(cpd0[_ni * 2 + 1].y, cid + 1, resultgm);
      }
      if (idm + 2 < num_patches) {
        vstore_half(cpd0[_ni * 2 + 1].z, cid + 2, resultgm);
      }
      if (idm + 3 < num_patches) {
        vstore_half(cpd0[_ni * 2 + 1].w, cid + 3, resultgm);
      }
    }
  }
  for (int _ni = 2; _ni < 4; _ni++) {
    int idm = mlid * 4 + mgrid * J_H_WGDM;
    int idn = (_ni + nlid * 4) + ngrid * J_H_WGDN;
    int cid = idm + idn * num_patches + result_offset_batch;
    if (idn < num_kernels) {
      if (idm < num_patches) {
        vstore_half(cpd1[(_ni - 2) * 2].x, cid, resultgm);
      }
      if (idm + 1 < num_patches) {
        vstore_half(cpd1[(_ni - 2) * 2].y, cid + 1, resultgm);
      }
      if (idm + 2 < num_patches) {
        vstore_half(cpd1[(_ni - 2) * 2].z, cid + 2, resultgm);
      }
      if (idm + 3 < num_patches) {
        vstore_half(cpd1[(_ni - 2) * 2].w, cid + 3, resultgm);
      }
      idm += J_H_MDIMCD * 4;
      cid += J_H_MDIMCD * 4;
      if (idm < num_patches) {
        vstore_half(cpd1[(_ni - 2) * 2 + 1].x, cid, resultgm);
      }
      if (idm + 1 < num_patches) {
        vstore_half(cpd1[(_ni - 2) * 2 + 1].y, cid + 1, resultgm);
      }
      if (idm + 2 < num_patches) {
        vstore_half(cpd1[(_ni - 2) * 2 + 1].z, cid + 2, resultgm);
      }
      if (idm + 3 < num_patches) {
        vstore_half(cpd1[(_ni - 2) * 2 + 1].w, cid + 3, resultgm);
      }
    }
  }
  for (int _ni = 4; _ni < 6; _ni++) {
    int idm = mlid * 4 + mgrid * J_H_WGDM;
    int idn = (_ni - 4 + J_H_NDIMCD * 4 + nlid * 4) + ngrid * J_H_WGDN;
    int cid = idm + idn * num_patches + result_offset_batch;
    if (idn < num_kernels) {
      if (idm < num_patches) {
        vstore_half(cpd2[(_ni - 4) * 2].x, cid, resultgm);
      }
      if (idm + 1 < num_patches) {
        vstore_half(cpd2[(_ni - 4) * 2].y, cid + 1, resultgm);
      }
      if (idm + 2 < num_patches) {
        vstore_half(cpd2[(_ni - 4) * 2].z, cid + 2, resultgm);
      }
      if (idm + 3 < num_patches) {
        vstore_half(cpd2[(_ni - 4) * 2].w, cid + 3, resultgm);
      }

      idm += J_H_MDIMCD * 4;
      cid += J_H_MDIMCD * 4;
      if (idm < num_patches) {
        vstore_half(cpd2[(_ni - 4) * 2 + 1].x, cid, resultgm);
      }
      if (idm + 1 < num_patches) {
        vstore_half(cpd2[(_ni - 4) * 2 + 1].y, cid + 1, resultgm);
      }
      if (idm + 2 < num_patches) {
        vstore_half(cpd2[(_ni - 4) * 2 + 1].z, cid + 2, resultgm);
      }
      if (idm + 3 < num_patches) {
        vstore_half(cpd2[(_ni - 4) * 2 + 1].w, cid + 3, resultgm);
      }
    }
  }
  for (int _ni = 6; _ni < 8; _ni++) {
    int idm = mlid * 4 + mgrid * J_H_WGDM;
    int idn = (_ni - 4 + J_H_NDIMCD * 4 + nlid * 4) + ngrid * J_H_WGDN;
    int cid = idm + idn * num_patches + result_offset_batch;
    if (idn < num_kernels) {
      if (idm < num_patches) {
        vstore_half(cpd3[(_ni - 6) * 2].x, cid, resultgm);
      }
      if (idm + 1 < num_patches) {
        vstore_half(cpd3[(_ni - 6) * 2].y, cid + 1, resultgm);
      }
      if (idm + 2 < num_patches) {
        vstore_half(cpd3[(_ni - 6) * 2].z, cid + 2, resultgm);
      }
      if (idm + 3 < num_patches) {
        vstore_half(cpd3[(_ni - 6) * 2].w, cid + 3, resultgm);
      }

      idm += J_H_MDIMCD * 4;
      cid += J_H_MDIMCD * 4;
      if (idm < num_patches) {
        vstore_half(cpd3[(_ni - 6) * 2 + 1].x, cid, resultgm);
      }
      if (idm + 1 < num_patches) {
        vstore_half(cpd3[(_ni - 6) * 2 + 1].y, cid + 1, resultgm);
      }
      if (idm + 2 < num_patches) {
        vstore_half(cpd3[(_ni - 6) * 2 + 1].z, cid + 2, resultgm);
      }
      if (idm + 3 < num_patches) {
        vstore_half(cpd3[(_ni - 6) * 2 + 1].w, cid + 3, resultgm);
      }
    }
  }
}

__kernel __attribute__((reqd_work_group_size(J_H_MDIMCD, J_H_NDIMCD, 1))) void
HconvgemmFlip_gemmopt(
    const int num_patches, const int num_kernels, const int patch_size,
    const __global half* restrict kernelgm, const int kernel_offset,
    __global half* resultgm, const int result_offset, const int result_stride,
    const __global half* restrict imagegm, const int image_offset,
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
  const int lid = nlid * J_H_MDIMCD + mlid;

  // Local memory:
  // 8K + 8K = 16K.
  __local half alm[J_H_WGDM * J_H_WGDK * 2];
  __local half blm[J_H_WGDN * J_H_WGDK * 2];

  // Register (float4):
  //   apd: 8 half ==> 8 float = 2 v4;
  //   bpd: 8 half ==> 8 float = 2 v4;
  //   cpd: 8 * 8 float ==> 16 v4;
  //   20 registers in total.
  __private float4 apd[2];
  __private float4 bpd[2];
  __private float4 cpd0[4];
  __private float4 cpd1[4];
  __private float4 cpd2[4];
  __private float4 cpd3[4];

  // Initialize private memory
  for (int _i = 0; _i < 4; _i++) {
    cpd0[_i] = (float4)(0.0, 0.0, 0.0, 0.0);
    cpd1[_i] = (float4)(0.0, 0.0, 0.0, 0.0);
    cpd2[_i] = (float4)(0.0, 0.0, 0.0, 0.0);
    cpd3[_i] = (float4)(0.0, 0.0, 0.0, 0.0);
  }

  bool b_direct = patch_size % J_H_VW == 0 && kernel_offset % J_H_VW == 0;
  for (int kwg = 0; kwg < patch_size; kwg += J_H_WGDK) {
    //===load a:
    GlobalToLocalCheckedImage_flip(
        imagegm, alm, image_offset_batch, output_w, kwg, mgrid, lid, input_h,
        input_w, channels, kernel_h, kernel_w, pad_h, pad_w, stride_h, stride_w,
        dilation_h, dilation_w, num_patches, patch_size);

    //===load b:
    if (kwg + J_H_WGDK <= patch_size && b_direct) {
      b_global_to_local_vectorizeN(kernelgm, blm, kernel_offset, patch_size,
                                   kwg, ngrid, lid, num_kernels, patch_size);
    } else {
      b_global_to_local_scalarN(kernelgm, blm, kernel_offset, patch_size, kwg,
                                ngrid, lid, num_kernels, patch_size);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    //===calc c:
    int moffset = mlid;
    int noffset = nlid;
    for (int _kli = 0; _kli < J_H_WGDK; ++_kli) {
      apd[0] = vload_half4(moffset, alm);
      apd[1] = vload_half4(moffset + 16, alm);
      bpd[0] = vload_half4(noffset, blm);
      bpd[1] = vload_half4(noffset + 16, blm);

      cpd0[0] += apd[0] * bpd[0].x;
      cpd0[1] += apd[1] * bpd[0].x;
      cpd0[2] += apd[0] * bpd[0].y;
      cpd0[3] += apd[1] * bpd[0].y;
      cpd1[0] += apd[0] * bpd[0].z;
      cpd1[1] += apd[1] * bpd[0].z;
      cpd1[2] += apd[0] * bpd[0].w;
      cpd1[3] += apd[1] * bpd[0].w;
      cpd2[0] += apd[0] * bpd[1].x;
      cpd2[1] += apd[1] * bpd[1].x;
      cpd2[2] += apd[0] * bpd[1].y;
      cpd2[3] += apd[1] * bpd[1].y;
      cpd3[0] += apd[0] * bpd[1].z;
      cpd3[1] += apd[1] * bpd[1].z;
      cpd3[2] += apd[0] * bpd[1].w;
      cpd3[3] += apd[1] * bpd[1].w;

      moffset += 32;
      noffset += 32;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  // Store C to global memory.
  // Scalar version is supported.
  // If add this part into an inline function, the performance will be worse.
  for (int _ni = 0; _ni < 2; _ni++) {
    int idm = mlid * 4 + mgrid * J_H_WGDM;
    int idn = (_ni + nlid * 4) + ngrid * J_H_WGDN;
    int cid = idm + idn * num_patches + result_offset_batch;
    if (idn < num_kernels) {
      if (idm < num_patches) {
        vstore_half(cpd0[_ni * 2].x, cid, resultgm);
      }
      if (idm + 1 < num_patches) {
        vstore_half(cpd0[_ni * 2].y, cid + 1, resultgm);
      }
      if (idm + 2 < num_patches) {
        vstore_half(cpd0[_ni * 2].z, cid + 2, resultgm);
      }
      if (idm + 3 < num_patches) {
        vstore_half(cpd0[_ni * 2].w, cid + 3, resultgm);
      }
      idm += J_H_MDIMCD * 4;
      cid += J_H_MDIMCD * 4;
      if (idm < num_patches) {
        vstore_half(cpd0[_ni * 2 + 1].x, cid, resultgm);
      }
      if (idm + 1 < num_patches) {
        vstore_half(cpd0[_ni * 2 + 1].y, cid + 1, resultgm);
      }
      if (idm + 2 < num_patches) {
        vstore_half(cpd0[_ni * 2 + 1].z, cid + 2, resultgm);
      }
      if (idm + 3 < num_patches) {
        vstore_half(cpd0[_ni * 2 + 1].w, cid + 3, resultgm);
      }
    }
  }
  for (int _ni = 2; _ni < 4; _ni++) {
    int idm = mlid * 4 + mgrid * J_H_WGDM;
    int idn = (_ni + nlid * 4) + ngrid * J_H_WGDN;
    int cid = idm + idn * num_patches + result_offset_batch;
    if (idn < num_kernels) {
      if (idm < num_patches) {
        vstore_half(cpd1[(_ni - 2) * 2].x, cid, resultgm);
      }
      if (idm + 1 < num_patches) {
        vstore_half(cpd1[(_ni - 2) * 2].y, cid + 1, resultgm);
      }
      if (idm + 2 < num_patches) {
        vstore_half(cpd1[(_ni - 2) * 2].z, cid + 2, resultgm);
      }
      if (idm + 3 < num_patches) {
        vstore_half(cpd1[(_ni - 2) * 2].w, cid + 3, resultgm);
      }
      idm += J_H_MDIMCD * 4;
      cid += J_H_MDIMCD * 4;
      if (idm < num_patches) {
        vstore_half(cpd1[(_ni - 2) * 2 + 1].x, cid, resultgm);
      }
      if (idm + 1 < num_patches) {
        vstore_half(cpd1[(_ni - 2) * 2 + 1].y, cid + 1, resultgm);
      }
      if (idm + 2 < num_patches) {
        vstore_half(cpd1[(_ni - 2) * 2 + 1].z, cid + 2, resultgm);
      }
      if (idm + 3 < num_patches) {
        vstore_half(cpd1[(_ni - 2) * 2 + 1].w, cid + 3, resultgm);
      }
    }
  }
  for (int _ni = 4; _ni < 6; _ni++) {
    int idm = mlid * 4 + mgrid * J_H_WGDM;
    int idn = (_ni - 4 + J_H_NDIMCD * 4 + nlid * 4) + ngrid * J_H_WGDN;
    int cid = idm + idn * num_patches + result_offset_batch;
    if (idn < num_kernels) {
      if (idm < num_patches) {
        vstore_half(cpd2[(_ni - 4) * 2].x, cid, resultgm);
      }
      if (idm + 1 < num_patches) {
        vstore_half(cpd2[(_ni - 4) * 2].y, cid + 1, resultgm);
      }
      if (idm + 2 < num_patches) {
        vstore_half(cpd2[(_ni - 4) * 2].z, cid + 2, resultgm);
      }
      if (idm + 3 < num_patches) {
        vstore_half(cpd2[(_ni - 4) * 2].w, cid + 3, resultgm);
      }

      idm += J_H_MDIMCD * 4;
      cid += J_H_MDIMCD * 4;
      if (idm < num_patches) {
        vstore_half(cpd2[(_ni - 4) * 2 + 1].x, cid, resultgm);
      }
      if (idm + 1 < num_patches) {
        vstore_half(cpd2[(_ni - 4) * 2 + 1].y, cid + 1, resultgm);
      }
      if (idm + 2 < num_patches) {
        vstore_half(cpd2[(_ni - 4) * 2 + 1].z, cid + 2, resultgm);
      }
      if (idm + 3 < num_patches) {
        vstore_half(cpd2[(_ni - 4) * 2 + 1].w, cid + 3, resultgm);
      }
    }
  }
  for (int _ni = 6; _ni < 8; _ni++) {
    int idm = mlid * 4 + mgrid * J_H_WGDM;
    int idn = (_ni - 4 + J_H_NDIMCD * 4 + nlid * 4) + ngrid * J_H_WGDN;
    int cid = idm + idn * num_patches + result_offset_batch;
    if (idn < num_kernels) {
      if (idm < num_patches) {
        vstore_half(cpd3[(_ni - 6) * 2].x, cid, resultgm);
      }
      if (idm + 1 < num_patches) {
        vstore_half(cpd3[(_ni - 6) * 2].y, cid + 1, resultgm);
      }
      if (idm + 2 < num_patches) {
        vstore_half(cpd3[(_ni - 6) * 2].z, cid + 2, resultgm);
      }
      if (idm + 3 < num_patches) {
        vstore_half(cpd3[(_ni - 6) * 2].w, cid + 3, resultgm);
      }

      idm += J_H_MDIMCD * 4;
      cid += J_H_MDIMCD * 4;
      if (idm < num_patches) {
        vstore_half(cpd3[(_ni - 6) * 2 + 1].x, cid, resultgm);
      }
      if (idm + 1 < num_patches) {
        vstore_half(cpd3[(_ni - 6) * 2 + 1].y, cid + 1, resultgm);
      }
      if (idm + 2 < num_patches) {
        vstore_half(cpd3[(_ni - 6) * 2 + 1].z, cid + 2, resultgm);
      }
      if (idm + 3 < num_patches) {
        vstore_half(cpd3[(_ni - 6) * 2 + 1].w, cid + 3, resultgm);
      }
    }
  }
}

)"