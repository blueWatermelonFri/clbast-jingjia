R"(
#define J_WGDW 16                   // Tile-size in dimension o_w
#define J_WGDH 16                   // Tile-size in dimension o_h
#define J_WGDP 16                   // Tile-size in dimension patch_size
#define J_WGD_N 64                   // Tile-size in dimension kn
#define J_WDIMCD 16                 // Threads per workgroup in o_w-dimension
#define J_HDIMCD 16                 // Threads per workgroup in o_h-dimension

#define J_WGD_M (J_WGDW * J_WGDH)    // 256
#define J_M_WID (J_WGD_M / J_WDIMCD)  // 16
#define J_N_WID (J_WGD_N / J_HDIMCD)  // 4

__kernel __attribute__((reqd_work_group_size(J_WDIMCD, J_HDIMCD, 1))) void
XconvgemmNormal_faster(
    const int num_patches, const int num_kernels, const int patch_size,
    const __global float* restrict kernelgm, const int kernel_offset,
    __global float* resultgm, const int result_offset, const int result_stride,
    const __global float* restrict imagegm, const int image_offset,
    const int input_h, const int input_w, const int channels,
    const int kernel_h, const int kernel_w, const int pad_h, const int pad_w,
    const int stride_h, const int stride_w, const int dilation_h,
    const int dilation_w, const int output_h, const int output_w) {
  const int batch = get_group_id(2);
  const int img_off_batch = image_offset + channels * input_h * input_w * batch;
  const int result_offset_batch = result_offset + result_stride * batch;

  const int wgrid = get_group_id(0);
  const int hgrid = get_group_id(1);
  const int wlid = get_local_id(0);
  const int hlid = get_local_id(1);
  const int lid = hlid * J_WDIMCD + wlid;

  // local memory: alm + blm;
  // 5120 float = 20KB = 16 KB + 4KB;
  __local float lm[J_WGD_M * J_WGDP + J_WGDP * J_WGD_N];
  const int blm_ptr = J_WGD_M * J_WGDP;

  const int id_ow = wgrid * J_WGDW + wlid;
  const int id_oh = hgrid * J_WGDH + hlid;

  // reset output mem;
  const int res_base = id_ow + output_w * id_oh + result_offset_batch;
  int res_base_ki = res_base;
  if (id_ow < output_w && id_oh < output_h) {
    for (int i = 0; i < num_kernels; ++i) {
      resultgm[res_base_ki] = 0;
      res_base_ki += num_patches;
    }
  }

  // Patch_size partition;
  for (int kwg = 0; kwg < patch_size; kwg += J_WGDP) {
    //-------------------------------------------------------------------------
    // load A(Img): global --> local;
    // DataSz: 256 x 16 (16 KB);
    // Thread: 16 x 16; --> (16 x 1)/thread;
    const int idk = kwg + hlid;
    const int c_id = idk / (kernel_h * kernel_w);
    const int kernel_2d_size = idk % (kernel_h * kernel_w);
    const int kh_id = kernel_2d_size / kernel_w;
    const int kw_id = kernel_2d_size % kernel_w;

    const int idw = -pad_w + kw_id * dilation_w + stride_w * id_ow;
    int idh = -pad_h + kh_id * dilation_h + stride_h * hgrid * J_WGDH;
    int alm_base = hlid * J_WGD_M + wlid;
    int img_base = idw + input_w * (idh + input_h * c_id) + img_off_batch;
    for (int _mi = 0; _mi < J_M_WID; ++_mi) {
      if (idw >= 0 && idw < input_w && idh >= 0 && idh < input_h &&
          c_id < channels) {
        lm[alm_base] = imagegm[img_base];
      } else {
        lm[alm_base] = 0;
      }
      idh += stride_h;
      img_base += stride_h * input_w;
      alm_base += J_WDIMCD;
    }

    // Kn partition;
    for (int nwg = 0; nwg < num_kernels; nwg += J_WGD_N) {
      // -----------------------------------------------------------------------
      // load b(Kernel): global --> local;
      // DataSz: 64 x 16 (4 KB);
      // Thread: 16 x 16; --> (4 x 1)/thread;
      // Transpose;
      int idn = nwg + wlid;
      int blm_base = blm_ptr + hlid * J_WGD_N + wlid;
      int kernel_base = idn * patch_size + idk + kernel_offset;
      for (int _ni = 0; _ni < J_N_WID; ++_ni) {
        if (idn < num_kernels && idk < patch_size) {
          lm[blm_base] = kernelgm[kernel_base];
        } else {
          lm[blm_base] = 0;
        }
        idn += J_HDIMCD;
        kernel_base += J_HDIMCD * patch_size;
        blm_base += J_HDIMCD;
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      // -----------------------------------------------------------------------
      // calc cpd: 1 pixel * J_WGD_N kernel;
      if (id_ow < output_w && id_oh < output_h) {
        res_base_ki = res_base + num_patches * nwg;
        // int res_base_nwg =id_ow + output_w * id_oh + num_patches * nwg +
        // result_offset_batch;
        for (int _ni = 0; _ni < J_WGD_N; ++_ni) {
          if (_ni + nwg >= num_kernels) break;
          alm_base = lid;
          blm_base = blm_ptr + _ni;
          float cpd = 0;
          for (int _ki = 0; _ki < J_WGDP; ++_ki) {
            if (kwg + _ki >= patch_size) break;
            cpd += lm[alm_base] * lm[blm_base];
            alm_base += J_WGD_M;
            blm_base += J_WGD_N;
          }
          resultgm[res_base_ki] += cpd;
          res_base_ki += num_patches;
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }  // for Kn;
  }    // for patch_size;
}

// =================================================================================================

__kernel __attribute__((reqd_work_group_size(J_WDIMCD, J_HDIMCD, 1))) void
XconvgemmFlip_faster(
    const int num_patches, const int num_kernels, const int patch_size,
    const __global float* restrict kernelgm, const int kernel_offset,
    __global float* resultgm, const int result_offset, const int result_stride,
    const __global float* restrict imagegm, const int image_offset,
    const int input_h, const int input_w, const int channels,
    const int kernel_h, const int kernel_w, const int pad_h, const int pad_w,
    const int stride_h, const int stride_w, const int dilation_h,
    const int dilation_w, const int output_h, const int output_w) {
  const int batch = get_group_id(2);
  const int img_off_batch = image_offset + channels * input_h * input_w * batch;
  const int result_offset_batch = result_offset + result_stride * batch;

  const int wgrid = get_group_id(0);
  const int hgrid = get_group_id(1);
  const int wlid = get_local_id(0);
  const int hlid = get_local_id(1);
  const int lid = hlid * J_WDIMCD + wlid;

  // local memory: 5120 float = 20KB = 16 KB + 4KB;
  __local float lm[J_WGD_M * J_WGDP + J_WGDP * J_WGD_N];
  const int blm_ptr = J_WGD_M * J_WGDP;

  const int id_ow = wgrid * J_WGDW + wlid;
  const int id_oh = hgrid * J_WGDH + hlid;

  const int res_base = id_ow + output_w * id_oh + result_offset_batch;
  int res_base_ki = res_base;
  if (id_ow < output_w && id_oh < output_h) {
    for (int i = 0; i < num_kernels; ++i) {
      resultgm[res_base_ki] = 0;
      res_base_ki += num_patches;
    }
  }

  for (int kwg = 0; kwg < patch_size; kwg += J_WGDP) {
    const int idk = kwg + hlid;
    const int c_id = idk / (kernel_h * kernel_w);
    const int kernel_2d_size = idk % (kernel_h * kernel_w);
    const int kh_id = kernel_h - 1 - kernel_2d_size / kernel_w;  // Flip;
    const int kw_id = kernel_w - 1 - kernel_2d_size % kernel_w;  // Flip;

    const int idw = -pad_w + kw_id * dilation_w + stride_w * id_ow;
    int idh = -pad_h + kh_id * dilation_h + stride_h * hgrid * J_WGDH;
    int alm_base = hlid * J_WGD_M + wlid;
    int img_base = idw + input_w * (idh + input_h * c_id) + img_off_batch;
    for (int _mi = 0; _mi < J_M_WID; ++_mi) {
      if (idw >= 0 && idw < input_w && idh >= 0 && idh < input_h &&
          c_id < channels) {
        lm[alm_base] = imagegm[img_base];
      } else {
        lm[alm_base] = 0;
      }
      idh += stride_h;
      img_base += stride_h * input_w;
      alm_base += J_WDIMCD;
    }

    for (int nwg = 0; nwg < num_kernels; nwg += J_WGD_N) {
      int idn = nwg + wlid;
      int blm_base = blm_ptr + hlid * J_WGD_N + wlid;
      int kernel_base = idn * patch_size + idk + kernel_offset;
      for (int _ni = 0; _ni < J_N_WID; ++_ni) {
        if (idn < num_kernels && idk < patch_size) {
          lm[blm_base] = kernelgm[kernel_base];
        } else {
          lm[blm_base] = 0;
        }
        idn += J_HDIMCD;
        kernel_base += J_HDIMCD * patch_size;
        blm_base += J_HDIMCD;
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      if (id_ow < output_w && id_oh < output_h) {
        res_base_ki = res_base + num_patches * nwg;
        for (int _ni = 0; _ni < J_WGD_N; ++_ni) {
          if (_ni + nwg >= num_kernels) break;
          alm_base = lid;
          blm_base = blm_ptr + _ni;
          float cpd = 0;
          for (int _ki = 0; _ki < J_WGDP; ++_ki) {
            if (kwg + _ki >= patch_size) break;
            cpd += lm[alm_base] * lm[blm_base];
            alm_base += J_WGD_M;
            blm_base += J_WGD_N;
          }
          resultgm[res_base_ki] += cpd;
          res_base_ki += num_patches;
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }
}
)"