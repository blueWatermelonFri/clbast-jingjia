R"(
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define J_H_WGDM 128   // Tile-size in dimension M
#define J_H_WGDN 128   // Tile-size in dimension M
#define J_H_WGDK 16    // Tile-size in dimension K
#define J_H_MDIMCD 16  // Threads per workgroup in M-dimension
#define J_H_NDIMCD 16  // Threads per workgroup in N-dimension
#define J_H_VW 8       // Vector width

#define J_H_MWID \
  (J_H_WGDM / J_H_MDIMCD)  // Tile-size per work-item (M-dimension), now 8
#define J_H_NWID \
  (J_H_WGDN / J_H_NDIMCD)  // Tile-size per work-item (N-dimension), now 8

inline void b_global_to_local_vectorizeN(const __global half8* bgm,
                                         __local half* blm, const int b_offset,
                                         const int b_ld, const int kwg,
                                         const int ngrid, const int lid,
                                         const int kSizeN, const int kSizeK) {
  // Suppose b_ld % J_H_VW == 0 && b_offset % J_H_VW == 0
  // Suppose J_H_WGDK = 16 and J_H_MDIMCD * J_H_NDIMCD = 256
  // So that there are 256 half8 in blm.
  // Suppose that idk < kSizeK
  int idn = ngrid * J_H_WGDN + lid / 2;
  int idk = kwg + lid % 2 * J_H_VW;
  int bgm_base = (idk + idn * b_ld + b_offset) / J_H_VW;
  int blm_base = (lid / 2) + (lid % 2 * J_H_VW) * J_H_WGDN;
  __private half8 tmp;
  if (idn < kSizeN) {
    ((__local float4*)(&tmp))[0] = ((__global float4*)(bgm))[bgm_base];
  } else {
    ((__local float4*)(&tmp))[0] = (float4)(0, 0, 0, 0);
  }
  blm[blm_base] = tmp.s0;
  blm_base += J_H_WGDN;
  blm[blm_base] = tmp.s1;
  blm_base += J_H_WGDN;
  blm[blm_base] = tmp.s2;
  blm_base += J_H_WGDN;
  blm[blm_base] = tmp.s3;
  blm_base += J_H_WGDN;
  blm[blm_base] = tmp.s4;
  blm_base += J_H_WGDN;
  blm[blm_base] = tmp.s5;
  blm_base += J_H_WGDN;
  blm[blm_base] = tmp.s6;
  blm_base += J_H_WGDN;
  blm[blm_base] = tmp.s7;
}

inline void b_global_to_local_scalarN(const __global half* bgm,
                                      __local half* blm, const int b_offset,
                                      const int b_ld, const int kwg,
                                      const int ngrid, const int lid,
                                      const int kSizeN, const int kSizeK) {
  // Suppose J_H_WGDN = 128, J_H_WGDK = 16 and J_H_MDIMCD * J_H_NDIMCD = 256
  // So 8 times half read is needed.
  int idn = ngrid * J_H_WGDN + lid / 16;
  int idk = kwg + lid % 16;
  int bgm_base = idk + idn * b_ld + b_offset;
  int blm_base = lid / 16 + (lid % 16) * J_H_WGDN;
  if (idk < kSizeK) {
    for (int _i = 0; _i < 8; _i++) {
      if (idn + 16 * _i < kSizeN) {
        blm[blm_base] = bgm[bgm_base];
      } else {
        blm[blm_base] = 0;
      }
      blm_base += 16;
      bgm_base += 16 * b_ld;  // 256 / 16, idn += 16
    }
  } else {
    for (int _i = 0; _i < 8; _i++) {
      blm[blm_base] = 0;
      blm_base += 16;
    }
  }
}

inline void GlobalToLocalCheckedImage_normal(
    const __global half* restrict agm, __local half* alm,
    const int image_offset_batch, const int output_w, const int kwg,
    const int mgrid, const int lid, const int input_h, const int input_w,
    const int channels, const int kernel_h, const int kernel_w, const int pad_h,
    const int pad_w, const int stride_h, const int stride_w,
    const int dilation_h, const int dilation_w, const int kSizeM,
    const int kSizeK) {
  const int alid0 = lid % 128;
  const int alid1 = lid / 128;
  const int kernel_size = kernel_w * kernel_h;

  int idk_base = kwg + alid1 * 8;
  int ch_id_base = idk_base / kernel_size;
  const int kernel_2d_id = idk_base % kernel_size;
  int kw_id_base = kernel_2d_id % kernel_w;
  int kh_id_base = kernel_2d_id / kernel_w;

  // Im2col indices:
  const int idm = mgrid * J_H_WGDM + alid0;
  const int ow_id = idm % output_w;
  const int oh_id = idm / output_w;
  int w_index_base = -pad_w + stride_w * ow_id + kw_id_base * dilation_w;
  int h_index_base = -pad_h + stride_h * oh_id + kh_id_base * dilation_h;

  // 8 vaule / thread:
  int alm_base = alid1 * 8 * J_H_WGDM + alid0;
  int agm_base = image_offset_batch + input_w * input_h * ch_id_base;
  if (idm < kSizeM) {
    int _ki = 0;
    for (; _ki < 8 && idk_base + _ki < kSizeK; ++_ki) {
      half res = 0.0;
      if (w_index_base >= 0 && w_index_base < input_w && h_index_base >= 0 &&
          h_index_base < input_h) {
        res = agm[w_index_base + input_w * h_index_base + agm_base];
      }
      alm[alm_base] = res;
      alm_base += J_H_WGDM;

      kw_id_base += 1;
      if (kw_id_base >= kernel_w) {
        kw_id_base = 0;
        kh_id_base += 1;
        if (kh_id_base >= kernel_h) {
          kh_id_base = 0;
          ch_id_base += 1;
          // if (ch_id_base == channels) break;

          w_index_base += (1 - kernel_w) * dilation_w;
          h_index_base += (1 - kernel_h) * dilation_h;
          agm_base += input_w * input_h;
        } else {
          w_index_base += (1 - kernel_w) * dilation_w;
          h_index_base += dilation_h;
        }
      } else {
        w_index_base += dilation_w;
      }
    }
    for (; _ki < 8; ++_ki) {
      alm[alm_base] = 0.0;
      alm_base += J_H_WGDM;
    }
  } else {
    for (int _ki = 0; _ki < 8; ++_ki) {
      alm[alm_base] = 0.0;
      alm_base += J_H_WGDM;
    }
  }
}

inline void GlobalToLocalCheckedImage_flip(
    const __global half* restrict agm, __local half* alm,
    const int image_offset_batch, const int output_w, const int kwg,
    const int mgrid, const int lid, const int input_h, const int input_w,
    const int channels, const int kernel_h, const int kernel_w, const int pad_h,
    const int pad_w, const int stride_h, const int stride_w,
    const int dilation_h, const int dilation_w, const int kSizeM,
    const int kSizeK) {
  const int alid0 = lid % 128;
  const int alid1 = lid / 128;
  const int kernel_size = kernel_w * kernel_h;

  int idk_base = kwg + alid1 * 8;
  int ch_id_base = idk_base / kernel_size;
  const int kernel_2d_id = idk_base % kernel_size;
  int kw_id_base = kernel_w - 1 - kernel_2d_id % kernel_w;
  int kh_id_base = kernel_h - 1 - kernel_2d_id / kernel_w;

  // Im2col indices:
  const int idm = mgrid * J_H_WGDM + alid0;
  const int ow_id = idm % output_w;
  const int oh_id = idm / output_w;
  int w_index_base = -pad_w + stride_w * ow_id + kw_id_base * dilation_w;
  int h_index_base = -pad_h + stride_h * oh_id + kh_id_base * dilation_h;

  // 8 vaule / thread:
  int alm_base = alid1 * 8 * J_H_WGDM + alid0;
  int agm_base = image_offset_batch + input_w * input_h * ch_id_base;
  if (idm < kSizeM) {
    int _ki = 0;
    for (; _ki < 8 && idk_base + _ki < kSizeK; ++_ki) {
      half res = 0.0;
      if (w_index_base >= 0 && w_index_base < input_w && h_index_base >= 0 &&
          h_index_base < input_h) {
        res = agm[w_index_base + input_w * h_index_base + agm_base];
      }
      alm[alm_base] = res;
      alm_base += J_H_WGDM;

      kw_id_base -= 1;
      if (kw_id_base < 0) {
        kw_id_base = kernel_w - 1;
        kh_id_base -= 1;
        if (kh_id_base < 0) {
          kh_id_base = kernel_h - 1;
          ch_id_base += 1;
          // if (ch_id_base == channels) break;

          w_index_base += (kernel_w - 1) * dilation_w;
          h_index_base += (kernel_h - 1) * dilation_h;
          agm_base += input_w * input_h;
        } else {
          w_index_base += (kernel_w - 1) * dilation_w;
          h_index_base -= dilation_h;
        }
      } else {
        w_index_base -= dilation_w;
      }
    }
    for (; _ki < 8; ++_ki) {
      alm[alm_base] = 0.0;
      alm_base += J_H_WGDM;
    }
  } else {
    for (int _ki = 0; _ki < 8; ++_ki) {
      alm[alm_base] = 0.0;
      alm_base += J_H_WGDM;
    }
  }
}
)"
