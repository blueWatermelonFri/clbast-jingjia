R"(
#define J_WGDM 128   // Tile-size in dimension M
#define J_WGDN 128   // Tile-size in dimension M
#define J_WGDK 16    // Tile-size in dimension K
#define J_MDIMCD 16  // Threads per workgroup in M-dimension
#define J_NDIMCD 16  // Threads per workgroup in N-dimension
#define J_VW 4       // Vector width

#define J_MWID (J_WGDM / J_MDIMCD)
#define J_NWID (J_WGDN / J_NDIMCD)

inline void b_global_to_local_vectorizeN(const __global float4* restrict bgm,
                                         __local float4* blm,
                                         const int b_offset, const int b_ld,
                                         const int kwg, const int ngrid,
                                         const int lid, const int kSizeN,
                                         const int kSizeK) {
  int idn = ngrid * J_WGDN + lid / 4;
  int idk = kwg + lid % 4 * J_VW;
  int bgm_base = (idk + idn * b_ld + b_offset) / J_VW;
  int blm_base = (lid / 4) + (lid % 4 * 4) * J_WGDN;
  __private float4 tmp;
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

  if (idn + J_WGDN / 2 < kSizeN) {
    tmp = bgm[bgm_base + 16 * b_ld];  // J_WGDN / 2 / J_VW = 16
  } else {
    tmp = (float4)(0, 0, 0, 0);
  }
  blm_base += J_WGDN / 2;
  ((float*)blm)[blm_base] = tmp.w;
  blm_base -= J_WGDN;
  ((float*)blm)[blm_base] = tmp.z;
  blm_base -= J_WGDN;
  ((float*)blm)[blm_base] = tmp.y;
  blm_base -= J_WGDN;
  ((float*)blm)[blm_base] = tmp.x;
}

inline void b_global_to_local_scalarN(const __global float* restrict bgm,
                                      __local float4* blm, const int b_offset,
                                      const int b_ld, const int kwg,
                                      const int ngrid, const int lid,
                                      const int kSizeN, const int kSizeK) {
  // Suppose J_WGDK = 16 and J_MDIMCD * J_NDIMCD = 256
  // So that there are 2 * 256 float4 in blm.
  int idn = ngrid * J_WGDN + lid / 4;
  int idk = kwg + lid % 4 * J_VW;
  int bgm_base = idk + idn * b_ld + b_offset;
  int blm_base = (lid / 4) + (lid % 4 * 4) * J_WGDN;
  __private float4 tmp;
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
      idk -= 3;
      bgm_base -= 3;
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

  idn += J_WGDN / 2;
  bgm_base += 64 * b_ld;  // J_WGDN / 2 = 64
  if (idk < kSizeK && idn < kSizeN) {
    if (idk + 4 < kSizeK) {
      tmp.x = bgm[bgm_base];
      bgm_base++;
      tmp.y = bgm[bgm_base];
      bgm_base++;
      tmp.z = bgm[bgm_base];
      bgm_base++;
      tmp.w = bgm[bgm_base];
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
  blm_base += J_WGDN / 2;
  ((float*)blm)[blm_base] = tmp.w;
  blm_base -= J_WGDN;
  ((float*)blm)[blm_base] = tmp.z;
  blm_base -= J_WGDN;
  ((float*)blm)[blm_base] = tmp.y;
  blm_base -= J_WGDN;
  ((float*)blm)[blm_base] = tmp.x;
}

inline void GlobalToLocalCheckedImage_normal(
    const __global float* restrict agm, __local float* alm,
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
  const int idm = mgrid * J_WGDM + alid0;
  const int ow_id = idm % output_w;
  const int oh_id = idm / output_w;
  int w_index_base = -pad_w + stride_w * ow_id + kw_id_base * dilation_w;
  int h_index_base = -pad_h + stride_h * oh_id + kh_id_base * dilation_h;

  // 8 vaule / thread:
  int alm_base = alid1 * 8 * J_WGDM + alid0;
  int agm_base = image_offset_batch + input_w * input_h * ch_id_base;
  if (idm < kSizeM) {
    int _ki = 0;
    for (; _ki < 8 && idk_base + _ki < kSizeK; ++_ki) {
      float res = 0.0;
      if (w_index_base >= 0 && w_index_base < input_w && h_index_base >= 0 &&
          h_index_base < input_h) {
        res = agm[w_index_base + input_w * h_index_base + agm_base];
      }
      ((float*)alm)[alm_base] = res;
      alm_base += J_WGDM;

      kw_id_base += 1;
      if (kw_id_base >= kernel_w) {
        kw_id_base = 0;
        kh_id_base += 1;
        if (kh_id_base >= kernel_h) {
          kh_id_base = 0;
          ch_id_base += 1;
          //if (ch_id_base == channels) break;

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
      ((float*)alm)[alm_base] = 0.0;
      alm_base += J_WGDM;
    }
  } else {
    for (int _ki = 0; _ki < 8; ++_ki) {
      ((float*)alm)[alm_base] = 0.0;
      alm_base += J_WGDM;
    }
  }
}

inline void GlobalToLocalCheckedImage_flip(
    const __global float* restrict agm, __local float* alm,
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
  const int idm = mgrid * J_WGDM + alid0;
  const int ow_id = idm % output_w;
  const int oh_id = idm / output_w;
  int w_index_base = -pad_w + stride_w * ow_id + kw_id_base * dilation_w;
  int h_index_base = -pad_h + stride_h * oh_id + kh_id_base * dilation_h;

  // 8 vaule / thread:
  int alm_base = alid1 * 8 * J_WGDM + alid0;
  int agm_base = image_offset_batch + input_w * input_h * ch_id_base;
  if (idm < kSizeM) {
    int _ki = 0;
    for (; _ki < 8 && idk_base + _ki < kSizeK; ++_ki) {
      float res = 0.0;
      if (w_index_base >= 0 && w_index_base < input_w && h_index_base >= 0 &&
          h_index_base < input_h) {
        res = agm[w_index_base + input_w * h_index_base + agm_base];
      }
      ((float*)alm)[alm_base] = res;
      alm_base += J_WGDM;

      kw_id_base -= 1;
      if (kw_id_base < 0) {
        kw_id_base = kernel_w - 1;
        kh_id_base -= 1;
        if (kh_id_base < 0) {
          kh_id_base = kernel_h - 1;
          ch_id_base += 1;
          //if (ch_id_base == channels) break;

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
      ((float*)alm)[alm_base] = 0.0;
      alm_base += J_WGDM;
    }
  } else {
    for (int _ki = 0; _ki < 8; ++_ki) {
      ((float*)alm)[alm_base] = 0.0;
      alm_base += J_WGDM;
    }
  }
}
)"
