R"(

#pragma OPENCL EXTENSION cl_khr_global_int32_base_atomics : enable
#pragma OPENCL EXTENSION cl_khr_global_int32_base_atomics : enable

#define J_WGDM 128  // Tile-size in dimension M
#define J_WGDN 128  // Tile-size in dimension M
#define J_WGDK 16   // Tile-size in dimension K
#define J_MDIMCD 16 // Threads per workgroup in M-dimension
#define J_NDIMCD 16 // Threads per workgroup in N-dimension
#define J_VW 4      // Vector width

#define J_MWID                                                                 \
  (J_WGDM / J_MDIMCD) // Tile-size per work-item (M-dimension), now 8
#define J_NWID                                                                 \
  (J_WGDN / J_NDIMCD) // Tile-size per work-item (N-dimension), now 8

#if J_VW == 1
typedef real realMDD;
#elif J_VW == 2
typedef real2 realMDD;
#elif J_VW == 4
typedef real4 realMDD;
#elif J_VW == 8
typedef real8 realMDD;
#elif J_VW == 16
typedef real16 realMDD;
#endif

inline void a_global_to_local_scalarN(const __global float *restrict agm,
                                      __local float4 *alm, const int a_offset,
                                      const int a_ld, const int kwg,
                                      const int a_transpose, const int mgrid,
                                      const int lid, const int kSizeM,
                                      const int kSizeK) {
  // Suppose J_WGDK = 16 and J_MDIMCD * J_NDIMCD = 256
  // So that there are 2 * 256 float4 in alm.
  int idm = mgrid * J_WGDM + lid % 32 * J_VW;
  int idk = kwg + lid / 32;
  int agm_base = idm + idk * a_ld + a_offset;
  __private float4 tmp;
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
    alm[lid] = (float4)(0, 0, 0, 0);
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
    alm[lid + 256] = (float4)(0, 0, 0, 0);
  }
}

inline void a_global_to_local_scalarT(const __global float *restrict agm,
                                      __local float4 *alm, const int a_offset,
                                      const int a_ld, const int kwg,
                                      const int a_transpose, const int mgrid,
                                      const int lid, const int kSizeM,
                                      const int kSizeK) {
  // Suppose J_WGDK = 16 and J_MDIMCD * J_NDIMCD = 256
  // So that there are 2 * 256 float4 in alm.
  int idm = mgrid * J_WGDM + lid / 4;
  int idk = kwg + lid % 4 * J_VW;
  int agm_base = idk + idm * a_ld + a_offset;
  int alm_base = (lid / 4) + (lid % 4 * 4) * J_WGDM;
  __private float4 tmp;
  if (idk < kSizeK && idm < kSizeM) {
    if (idk + 4 < kSizeK) {
      tmp.x = agm[agm_base];
      agm_base++;
      tmp.y = agm[agm_base];
      agm_base++;
      tmp.z = agm[agm_base];
      agm_base++;
      tmp.w = agm[agm_base];
      agm_base -= 3;
    } else {
      tmp.x = agm[agm_base];
      agm_base++;
      idk++;
      tmp.y = (idk < kSizeK) ? agm[agm_base] : 0;
      agm_base++;
      idk++;
      tmp.z = (idk < kSizeK) ? agm[agm_base] : 0;
      agm_base++;
      idk++;
      tmp.w = (idk < kSizeK) ? agm[agm_base] : 0;
      idk -= 3;
      agm_base -= 3;
    }
  } else {
    tmp = (float4)(0, 0, 0, 0);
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
  if (idk < kSizeK && idm < kSizeM) {
    if (idk + 4 < kSizeK) {
      tmp.x = agm[agm_base];
      agm_base++;
      tmp.y = agm[agm_base];
      agm_base++;
      tmp.z = agm[agm_base];
      agm_base++;
      tmp.w = agm[agm_base];
    } else {
      tmp.x = agm[agm_base];
      agm_base++;
      idk++;
      tmp.y = (idk < kSizeK) ? agm[agm_base] : 0;
      agm_base++;
      idk++;
      tmp.z = (idk < kSizeK) ? agm[agm_base] : 0;
      agm_base++;
      idk++;
      tmp.w = (idk < kSizeK) ? agm[agm_base] : 0;
    }
  } else {
    tmp = (float4)(0, 0, 0, 0);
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

inline void a_global_to_local_vectorizeN(const __global float4 *restrict agm,
                                         __local float4 *alm,
                                         const int a_offset, const int a_ld,
                                         const int kwg, const int a_transpose,
                                         const int mgrid, const int lid,
                                         const int kSizeM, const int kSizeK) {
  // Suppose a_ld % J_VW == 0 && a_offset % J_VW == 0
  // Suppose J_WGDK = 16 and J_MDIMCD * J_NDIMCD = 256
  // So that there are 2 * 256 float4 in alm.
  // Suppose that idk < kSizeK
  int idm = mgrid * J_WGDM + lid % 32 * J_VW;
  int idk = kwg + lid / 32;
  int agm_base = (idm + idk * a_ld + a_offset) / J_VW;
  if (idm < kSizeM) {
    alm[lid] = agm[agm_base];
    alm[lid + 256] = agm[agm_base + 2 * a_ld]; // J_WGDK / 2 / J_VW = 2
  } else {
    alm[lid] = (float4)(0, 0, 0, 0);
    alm[lid + 256] = (float4)(0, 0, 0, 0);
  }
}

inline void a_global_to_local_vectorizeT(const __global float4 *restrict agm,
                                         __local float4 *alm,
                                         const int a_offset, const int a_ld,
                                         const int kwg, const int a_transpose,
                                         const int mgrid, const int lid,
                                         const int kSizeM, const int kSizeK) {
  // Suppose a_ld % J_VW == 0 && a_offset % J_VW == 0
  // Suppose J_WGDK = 16 and J_MDIMCD * J_NDIMCD = 256
  // So that there are 2 * 256 float4 in alm.
  // Suppose that idk < kSizeK
  int idm = mgrid * J_WGDM + lid / 4;
  int idk = kwg + lid % 4 * J_VW;
  int agm_base = (idk + idm * a_ld + a_offset) / J_VW;
  int alm_base = (lid / 4) + (lid % 4 * 4) * J_WGDM;
  __private float4 tmp;
  if (idm < kSizeM) {
    tmp = agm[agm_base];
  } else {
    tmp = (float4)(0, 0, 0, 0);
  }
  ((float *)alm)[alm_base] = tmp.x;
  alm_base += J_WGDM;
  ((float *)alm)[alm_base] = tmp.y;
  alm_base += J_WGDM;
  ((float *)alm)[alm_base] = tmp.z;
  alm_base += J_WGDM;
  ((float *)alm)[alm_base] = tmp.w;

  if (idm + J_WGDM / 2 < kSizeM) {
    tmp = agm[agm_base + 16 * a_ld]; // J_WGDM / 2 / J_VW = 16
  } else {
    tmp = (float4)(0, 0, 0, 0);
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

inline void b_global_to_local_scalarT(const __global float *restrict bgm,
                                      __local float4 *blm, const int b_offset,
                                      const int b_ld, const int kwg,
                                      const int b_transpose, const int ngrid,
                                      const int lid, const int kSizeN,
                                      const int kSizeK) {
  // Suppose J_WGDK = 16 and J_MDIMCD * J_NDIMCD = 256
  // So that there are 2 * 256 float4 in blm.
  int idn = ngrid * J_WGDN + lid % 32 * J_VW;
  int idk = kwg + lid / 32;
  int bgm_base = idn + idk * b_ld + b_offset;
  __private float4 tmp;
  if (idk < kSizeK && idn < kSizeN) {
    if (idn + 4 < kSizeN) {
      tmp.x = bgm[bgm_base];
      tmp.y = bgm[1 + bgm_base];
      tmp.z = bgm[2 + bgm_base];
      tmp.w = bgm[3 + bgm_base];
    } else {
      tmp.x = bgm[bgm_base];
      tmp.y = (idn + 1 < kSizeN) ? bgm[1 + bgm_base] : 0;
      tmp.z = (idn + 2 < kSizeN) ? bgm[2 + bgm_base] : 0;
      tmp.w = (idn + 3 < kSizeN) ? bgm[3 + bgm_base] : 0;
    }
    blm[lid] = tmp;
  } else {
    blm[lid] = (float4)(0, 0, 0, 0);
  }
  idk += J_WGDK / 2;
  bgm_base = idn + idk * b_ld + b_offset;
  if (idk < kSizeK && idn < kSizeN) {
    if (idn + 4 < kSizeN) {
      tmp.x = bgm[bgm_base];
      tmp.y = bgm[1 + bgm_base];
      tmp.z = bgm[2 + bgm_base];
      tmp.w = bgm[3 + bgm_base];
    } else {
      tmp.x = bgm[bgm_base];
      tmp.y = (idn + 1 < kSizeN) ? bgm[1 + bgm_base] : 0;
      tmp.z = (idn + 2 < kSizeN) ? bgm[2 + bgm_base] : 0;
      tmp.w = (idn + 3 < kSizeN) ? bgm[3 + bgm_base] : 0;
    }
    blm[lid + 256] = tmp;
  } else {
    blm[lid + 256] = (float4)(0, 0, 0, 0);
  }
}

inline void b_global_to_local_scalarN(const __global float *restrict bgm,
                                      __local float4 *blm, const int b_offset,
                                      const int b_ld, const int kwg,
                                      const int b_transpose, const int ngrid,
                                      const int lid, const int kSizeN,
                                      const int kSizeK) {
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
  ((float *)blm)[blm_base] = tmp.x;
  blm_base += J_WGDN;
  ((float *)blm)[blm_base] = tmp.y;
  blm_base += J_WGDN;
  ((float *)blm)[blm_base] = tmp.z;
  blm_base += J_WGDN;
  ((float *)blm)[blm_base] = tmp.w;

  idn += J_WGDN / 2;
  bgm_base += 64 * b_ld; // J_WGDN / 2 = 64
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
  ((float *)blm)[blm_base] = tmp.w;
  blm_base -= J_WGDN;
  ((float *)blm)[blm_base] = tmp.z;
  blm_base -= J_WGDN;
  ((float *)blm)[blm_base] = tmp.y;
  blm_base -= J_WGDN;
  ((float *)blm)[blm_base] = tmp.x;
}

inline void b_global_to_local_vectorizeT(const __global float4 *restrict bgm,
                                         __local float4 *blm,
                                         const int b_offset, const int b_ld,
                                         const int kwg, const int b_transpose,
                                         const int ngrid, const int lid,
                                         const int kSizeN, const int kSizeK) {
  // Suppose b_ld % J_VW == 0 && b_offset % J_VW == 0
  // Suppose J_WGDK = 16 and J_MDIMCD * J_NDIMCD = 256
  // So that there are 2 * 256 float4 in blm.
  // Suppose that idk < kSizeK
  int idn = ngrid * J_WGDN + lid % 32 * J_VW;
  int idk = kwg + lid / 32;
  int bgm_base = (idn + idk * b_ld + b_offset) / J_VW;
  if (idn < kSizeN) {
    blm[lid] = bgm[bgm_base];
    bgm_base += 2 * b_ld;
    blm[lid + 256] = bgm[bgm_base]; // J_WGDK / 2 / J_VW = 2
  } else {
    blm[lid] = (float4)(0, 0, 0, 0);
    blm[lid + 256] = (float4)(0, 0, 0, 0);
  }
}

inline void b_global_to_local_vectorizeN(const __global float4 *restrict bgm,
                                         __local float4 *blm,
                                         const int b_offset, const int b_ld,
                                         const int kwg, const int b_transpose,
                                         const int ngrid, const int lid,
                                         const int kSizeN, const int kSizeK) {
  // Suppose b_ld % J_VW == 0 && b_offset % J_VW == 0
  // Suppose J_WGDK = 16 and J_MDIMCD * J_NDIMCD = 256
  // So that there are 2 * 256 float4 in blm.
  // Suppose that idk < kSizeK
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
  ((float *)blm)[blm_base] = tmp.x;
  blm_base += J_WGDN;
  ((float *)blm)[blm_base] = tmp.y;
  blm_base += J_WGDN;
  ((float *)blm)[blm_base] = tmp.z;
  blm_base += J_WGDN;
  ((float *)blm)[blm_base] = tmp.w;

  if (idn + J_WGDN / 2 < kSizeN) {
    tmp = bgm[bgm_base + 16 * b_ld]; // J_WGDN / 2 / J_VW = 16
  } else {
    tmp = (float4)(0, 0, 0, 0);
  }
  blm_base += J_WGDN / 2;
  ((float *)blm)[blm_base] = tmp.w;
  blm_base -= J_WGDN;
  ((float *)blm)[blm_base] = tmp.z;
  blm_base -= J_WGDN;
  ((float *)blm)[blm_base] = tmp.y;
  blm_base -= J_WGDN;
  ((float *)blm)[blm_base] = tmp.x;
}

inline void triangle_a_global_to_local_scalarN(
    const __global float *restrict agm, __local realMDD *alm,
    const int a_offset, const int a_ld, const int kwg, const int mgrid,
    const int lid, const int kSizeM, const int kSizeK,
    const int is_unit_diagonal_) {
  // Suppose J_WGDK = 16 and J_MDIMCD * J_NDIMCD = 256
  // So that there are 2 * 256 realMDD in alm.
  int idm = mgrid * J_WGDM + lid % 32 * J_VW;
  int idk = kwg + lid / 32;
  int agm_base = idm + idk * a_ld + a_offset;
  __private realMDD tmp;
  if (idk < kSizeK && idm < kSizeM) {
    if (idm + 4 < kSizeM) {
#ifdef _LOWER
      tmp.x = idk > idm ? 0
                        : (is_unit_diagonal_ == 1
                               ? (idk == idm ? 1.0f : agm[agm_base])
                               : agm[agm_base]);
      tmp.y = idk > idm + 1 ? 0
                            : (is_unit_diagonal_ == 1
                                   ? (idk == idm + 1 ? 1.0f : agm[agm_base + 1])
                                   : agm[agm_base + 1]);
      tmp.z = idk > idm + 2 ? 0
                            : (is_unit_diagonal_ == 1
                                   ? (idk == idm + 2 ? 1.0f : agm[agm_base + 2])
                                   : agm[agm_base + 2]);
      tmp.w = idk > idm + 3 ? 0
                            : (is_unit_diagonal_ == 1
                                   ? (idk == idm + 3 ? 1.0f : agm[agm_base + 3])
                                   : agm[agm_base + 3]);
#else
      tmp.x = idk < idm ? 0
                        : (is_unit_diagonal_ == 1
                               ? (idk == idm ? 1.0f : agm[agm_base])
                               : agm[agm_base]);
      tmp.y = idk < idm + 1 ? 0
                            : (is_unit_diagonal_ == 1
                                   ? (idk == idm + 1 ? 1.0f : agm[agm_base + 1])
                                   : agm[agm_base + 1]);
      tmp.z = idk < idm + 2 ? 0
                            : (is_unit_diagonal_ == 1
                                   ? (idk == idm + 2 ? 1.0f : agm[agm_base + 2])
                                   : agm[agm_base + 2]);
      tmp.w = idk < idm + 3 ? 0
                            : (is_unit_diagonal_ == 1
                                   ? (idk == idm + 3 ? 1.0f : agm[agm_base + 3])
                                   : agm[agm_base + 3]);
#endif
    } else {
#ifdef _LOWER
      tmp.x = idk > idm ? 0
                        : (is_unit_diagonal_ == 1
                               ? (idk == idm ? 1.0f : agm[agm_base])
                               : agm[agm_base]);
      tmp.y = (idm + 1 < kSizeM)
                  ? (idk > idm + 1
                         ? 0
                         : (is_unit_diagonal_ == 1
                                ? (idk == idm + 1 ? 1.0f : agm[agm_base + 1])
                                : agm[agm_base + 1]))
                  : 0;
      tmp.z = (idm + 2 < kSizeM)
                  ? (idk > idm + 2
                         ? 0
                         : (is_unit_diagonal_ == 1
                                ? (idk == idm + 2 ? 1.0f : agm[agm_base + 2])
                                : agm[agm_base + 2]))
                  : 0;
      tmp.w = (idm + 3 < kSizeM)
                  ? (idk > idm + 3
                         ? 0
                         : (is_unit_diagonal_ == 1
                                ? (idk == idm + 3 ? 1.0f : agm[agm_base + 3])
                                : agm[agm_base + 3]))
                  : 0;
#else
      tmp.x = idk < idm ? 0
                        : (is_unit_diagonal_ == 1
                               ? (idk == idm ? 1.0f : agm[agm_base])
                               : agm[agm_base]);
      tmp.y = (idm + 1 < kSizeM)
                  ? (idk < idm + 1
                         ? 0
                         : (is_unit_diagonal_ == 1
                                ? (idk == idm + 1 ? 1.0f : agm[agm_base + 1])
                                : agm[agm_base + 1]))
                  : 0;
      tmp.z = (idm + 2 < kSizeM)
                  ? (idk < idm + 2
                         ? 0
                         : (is_unit_diagonal_ == 1
                                ? (idk == idm + 2 ? 1.0f : agm[agm_base + 2])
                                : agm[agm_base + 2]))
                  : 0;
      tmp.w = (idm + 3 < kSizeM)
                  ? (idk < idm + 3
                         ? 0
                         : (is_unit_diagonal_ == 1
                                ? (idk == idm + 3 ? 1.0f : agm[agm_base + 3])
                                : agm[agm_base + 3]))
                  : 0;
#endif
    }
    alm[lid] = tmp;
  } else {
    alm[lid] = (realMDD)(0, 0, 0, 0);
  }
  idk += J_WGDK / 2;
  agm_base = idm + idk * a_ld + a_offset;
  if (idk < kSizeK && idm < kSizeM) {
    if (idm + 4 < kSizeM) {
#ifdef _LOWER
      tmp.x = idk > idm ? 0
                        : (is_unit_diagonal_ == 1
                               ? (idk == idm ? 1.0f : agm[agm_base])
                               : agm[agm_base]);
      tmp.y = idk > idm + 1 ? 0
                            : (is_unit_diagonal_ == 1
                                   ? (idk == idm + 1 ? 1.0f : agm[agm_base + 1])
                                   : agm[agm_base + 1]);
      tmp.z = idk > idm + 2 ? 0
                            : (is_unit_diagonal_ == 1
                                   ? (idk == idm + 2 ? 1.0f : agm[agm_base + 2])
                                   : agm[agm_base + 2]);
      tmp.w = idk > idm + 3 ? 0
                            : (is_unit_diagonal_ == 1
                                   ? (idk == idm + 3 ? 1.0f : agm[agm_base + 3])
                                   : agm[agm_base + 3]);
#else
      tmp.x = idk < idm ? 0
                        : (is_unit_diagonal_ == 1
                               ? (idk == idm ? 1.0f : agm[agm_base])
                               : agm[agm_base]);
      tmp.y = idk < idm + 1 ? 0
                            : (is_unit_diagonal_ == 1
                                   ? (idk == idm + 1 ? 1.0f : agm[agm_base + 1])
                                   : agm[agm_base + 1]);
      tmp.z = idk < idm + 2 ? 0
                            : (is_unit_diagonal_ == 1
                                   ? (idk == idm + 2 ? 1.0f : agm[agm_base + 2])
                                   : agm[agm_base + 2]);
      tmp.w = idk < idm + 3 ? 0
                            : (is_unit_diagonal_ == 1
                                   ? (idk == idm + 3 ? 1.0f : agm[agm_base + 3])
                                   : agm[agm_base + 3]);
#endif
    } else {
#ifdef _LOWER
      tmp.x = idk > idm ? 0
                        : (is_unit_diagonal_ == 1
                               ? (idk == idm ? 1.0f : agm[agm_base])
                               : agm[agm_base]);
      tmp.y = (idm + 1 < kSizeM)
                  ? (idk > idm + 1
                         ? 0
                         : (is_unit_diagonal_ == 1
                                ? (idk == idm + 1 ? 1.0f : agm[agm_base + 1])
                                : agm[agm_base + 1]))
                  : 0;
      tmp.z = (idm + 2 < kSizeM)
                  ? (idk > idm + 2
                         ? 0
                         : (is_unit_diagonal_ == 1
                                ? (idk == idm + 2 ? 1.0f : agm[agm_base + 2])
                                : agm[agm_base + 2]))
                  : 0;
      tmp.w = (idm + 3 < kSizeM)
                  ? (idk > idm + 3
                         ? 0
                         : (is_unit_diagonal_ == 1
                                ? (idk == idm + 3 ? 1.0f : agm[agm_base + 3])
                                : agm[agm_base + 3]))
                  : 0;
#else
      tmp.x = idk < idm ? 0
                        : (is_unit_diagonal_ == 1
                               ? (idk == idm ? 1.0f : agm[agm_base])
                               : agm[agm_base]);
      tmp.y = (idm + 1 < kSizeM)
                  ? (idk < idm + 1
                         ? 0
                         : (is_unit_diagonal_ == 1
                                ? (idk == idm + 1 ? 1.0f : agm[agm_base + 1])
                                : agm[agm_base + 1]))
                  : 0;
      tmp.z = (idm + 2 < kSizeM)
                  ? (idk < idm + 2
                         ? 0
                         : (is_unit_diagonal_ == 1
                                ? (idk == idm + 2 ? 1.0f : agm[agm_base + 2])
                                : agm[agm_base + 2]))
                  : 0;
      tmp.w = (idm + 3 < kSizeM)
                  ? (idk < idm + 3
                         ? 0
                         : (is_unit_diagonal_ == 1
                                ? (idk == idm + 3 ? 1.0f : agm[agm_base + 3])
                                : agm[agm_base + 3]))
                  : 0;
#endif
    }
    alm[lid + 256] = tmp;
  } else {
    alm[lid + 256] = (realMDD)(0, 0, 0, 0);
  }
}

inline void triangle_a_global_to_local_scalarT(
    const __global float *restrict agm, __local realMDD *alm,
    const int a_offset, const int a_ld, const int kwg, const int mgrid,
    const int lid, const int kSizeM, const int kSizeK,
    const int is_unit_diagonal_) {
  // Suppose J_WGDK = 16 and J_MDIMCD * J_NDIMCD = 256
  // So that there are 2 * 256 realMDD in alm.
  int idm = mgrid * J_WGDM + lid / 4;
  int idk = kwg + lid % 4 * J_VW;
  int agm_base = idk + idm * a_ld + a_offset;
  int alm_base = (lid / 4) + (lid % 4 * 4) * J_WGDM;
  __private realMDD tmp = (0.0f, 0.0f, 0.0f, 0.0f);
  if (idk < kSizeK && idm < kSizeM) {
    if (idk + 4 < kSizeK) {
#ifdef _LOWER
      //
      tmp.x = idk < idm ? 0
                        : (is_unit_diagonal_ == 1
                               ? (idk == idm ? 1.0f : agm[agm_base])
                               : agm[agm_base]);
      // agm_base++;
      // idk++;
      tmp.y = (idk + 1) < idm
                  ? 0
                  : (is_unit_diagonal_ == 1
                         ? ((idk + 1) == idm ? 1.0f : agm[agm_base + 1])
                         : agm[agm_base + 1]);
      // agm_base++;
      // idk++;
      tmp.z = (idk + 2) < idm
                  ? 0
                  : (is_unit_diagonal_ == 1
                         ? ((idk + 2) == idm ? 1.0f : agm[agm_base + 2])
                         : agm[agm_base + 2]);
      // agm_base++;
      // idk++;
      tmp.w = (idk + 3) < idm
                  ? 0
                  : (is_unit_diagonal_ == 1
                         ? ((idk + 3) == idm ? 1.0f : agm[agm_base + 3])
                         : agm[agm_base + 3]);
#else
      tmp.x = idk > idm ? 0
                        : (is_unit_diagonal_ == 1
                               ? (idk == idm ? 1.0f : agm[agm_base])
                               : agm[agm_base]);
      // agm_base++;
      // idk++;
      tmp.y = (idk + 1) > idm
                  ? 0
                  : (is_unit_diagonal_ == 1
                         ? ((idk + 1) == idm ? 1.0f : agm[agm_base + 1])
                         : agm[agm_base + 1]);
      // agm_base++;
      // idk++;
      tmp.z = (idk + 2) > idm
                  ? 0
                  : (is_unit_diagonal_ == 1
                         ? ((idk + 2) == idm ? 1.0f : agm[agm_base + 2])
                         : agm[agm_base + 2]);
      // agm_base++;
      // idk++;
      tmp.w = (idk + 3) > idm
                  ? 0
                  : (is_unit_diagonal_ == 1
                         ? ((idk + 3) == idm ? 1.0f : agm[agm_base + 3])
                         : agm[agm_base + 3]);

#endif
      // idk -= 3;
      // agm_base -= 3;
    } else {
#ifdef _LOWER
      tmp.x = (idk < idm ? 0
                         : (is_unit_diagonal_ == 1
                                ? (idk == idm ? 1.0f : agm[agm_base])
                                : agm[agm_base]));
      // agm_base++;
      // idk++;
      tmp.y = ((idk + 1) < kSizeK)
                  ? ((idk + 1) < idm
                         ? 0
                         : (is_unit_diagonal_ == 1
                                ? ((idk + 1) == idm ? 1.0f : agm[agm_base + 1])
                                : agm[agm_base + 1]))
                  : 0;
      // agm_base++;
      // idk++;
      tmp.z = ((idk + 2) < kSizeK)
                  ? ((idk + 2) < idm
                         ? 0
                         : (is_unit_diagonal_ == 1
                                ? ((idk + 2) == idm ? 1.0f : agm[agm_base + 2])
                                : agm[agm_base + 2]))
                  : 0;
      // agm_base++;
      // idk++;
      tmp.w = ((idk + 3) < kSizeK)
                  ? ((idk + 3) < idm
                         ? 0
                         : (is_unit_diagonal_ == 1
                                ? ((idk + 3) == idm ? 1.0f : agm[agm_base + 3])
                                : agm[agm_base + 3]))
                  : 0;
#else
      tmp.x = (idk > idm ? 0
                         : (is_unit_diagonal_ == 1
                                ? (idk == idm ? 1.0f : agm[agm_base])
                                : agm[agm_base]));
      // agm_base++;
      // idk++;
      tmp.y = ((idk + 1) < kSizeK)
                  ? ((idk + 1) > idm
                         ? 0
                         : (is_unit_diagonal_ == 1
                                ? ((idk + 1) == idm ? 1.0f : agm[agm_base + 1])
                                : agm[agm_base + 1]))
                  : 0;
      // agm_base++;
      // idk++;
      tmp.z = ((idk + 2) < kSizeK)
                  ? ((idk + 2) > idm
                         ? 0
                         : (is_unit_diagonal_ == 1
                                ? ((idk + 2) == idm ? 1.0f : agm[agm_base + 2])
                                : agm[agm_base + 2]))
                  : 0;
      // agm_base++;
      // idk++;
      tmp.w = ((idk + 3) < kSizeK)
                  ? ((idk + 3) > idm
                         ? 0
                         : (is_unit_diagonal_ == 1
                                ? ((idk + 3) == idm ? 1.0f : agm[agm_base + 3])
                                : agm[agm_base + 3]))
                  : 0;
#endif
      // idk -= 3;
      // agm_base -= 3;
    }
  }
  // else {
  //   tmp = (realMDD)(0, 0, 0, 0);
  // }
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
    if (idk + 4 < kSizeK) {
#ifdef _LOWER
      //
      tmp.x = idk < idm ? 0
                        : (is_unit_diagonal_ == 1
                               ? (idk == idm ? 1.0f : agm[agm_base])
                               : agm[agm_base]);
      // agm_base++;
      // idk++;
      tmp.y = (idk + 1) < idm
                  ? 0
                  : (is_unit_diagonal_ == 1
                         ? ((idk + 1) == idm ? 1.0f : agm[agm_base + 1])
                         : agm[agm_base + 1]);
      // agm_base++;
      // idk++;
      tmp.z = (idk + 2) < idm
                  ? 0
                  : (is_unit_diagonal_ == 1
                         ? ((idk + 2) == idm ? 1.0f : agm[agm_base + 2])
                         : agm[agm_base + 2]);
      // agm_base++;
      // idk++;
      tmp.w = (idk + 3) < idm
                  ? 0
                  : (is_unit_diagonal_ == 1
                         ? ((idk + 3) == idm ? 1.0f : agm[agm_base + 3])
                         : agm[agm_base + 3]);
#else
      tmp.x = idk > idm ? 0
                        : (is_unit_diagonal_ == 1
                               ? (idk == idm ? 1.0f : agm[agm_base])
                               : agm[agm_base]);
      // agm_base++;
      // idk++;
      tmp.y = (idk + 1) > idm
                  ? 0
                  : (is_unit_diagonal_ == 1
                         ? ((idk + 1) == idm ? 1.0f : agm[agm_base + 1])
                         : agm[agm_base + 1]);
      // agm_base++;
      // idk++;
      tmp.z = (idk + 2) > idm
                  ? 0
                  : (is_unit_diagonal_ == 1
                         ? ((idk + 2) == idm ? 1.0f : agm[agm_base + 2])
                         : agm[agm_base + 2]);
      // agm_base++;
      // idk++;
      tmp.w = (idk + 3) > idm
                  ? 0
                  : (is_unit_diagonal_ == 1
                         ? ((idk + 3) == idm ? 1.0f : agm[agm_base + 3])
                         : agm[agm_base + 3]);

#endif
      // idk -= 3;
      // agm_base -= 3;
    } else {
#ifdef _LOWER
      tmp.x = (idk < idm ? 0
                         : (is_unit_diagonal_ == 1
                                ? (idk == idm ? 1.0f : agm[agm_base])
                                : agm[agm_base]));
      // agm_base++;
      // idk++;
      tmp.y = ((idk + 1) < kSizeK)
                  ? ((idk + 1) < idm
                         ? 0
                         : (is_unit_diagonal_ == 1
                                ? ((idk + 1) == idm ? 1.0f : agm[agm_base + 1])
                                : agm[agm_base + 1]))
                  : 0;
      // agm_base++;
      // idk++;
      tmp.z = ((idk + 2) < kSizeK)
                  ? ((idk + 2) < idm
                         ? 0
                         : (is_unit_diagonal_ == 1
                                ? ((idk + 2) == idm ? 1.0f : agm[agm_base + 2])
                                : agm[agm_base + 2]))
                  : 0;
      // agm_base++;
      // idk++;
      tmp.w = ((idk + 3) < kSizeK)
                  ? ((idk + 3) < idm
                         ? 0
                         : (is_unit_diagonal_ == 1
                                ? ((idk + 3) == idm ? 1.0f : agm[agm_base + 3])
                                : agm[agm_base + 3]))
                  : 0;
#else
      tmp.x = (idk > idm ? 0
                         : (is_unit_diagonal_ == 1
                                ? (idk == idm ? 1.0f : agm[agm_base])
                                : agm[agm_base]));
      // agm_base++;
      // idk++;
      tmp.y = ((idk + 1) < kSizeK)
                  ? ((idk + 1) > idm
                         ? 0
                         : (is_unit_diagonal_ == 1
                                ? ((idk + 1) == idm ? 1.0f : agm[agm_base + 1])
                                : agm[agm_base + 1]))
                  : 0;
      // agm_base++;
      // idk++;
      tmp.z = ((idk + 2) < kSizeK)
                  ? ((idk + 2) > idm
                         ? 0
                         : (is_unit_diagonal_ == 1
                                ? ((idk + 2) == idm ? 1.0f : agm[agm_base + 2])
                                : agm[agm_base + 2]))
                  : 0;
      // agm_base++;
      // idk++;
      tmp.w = ((idk + 3) < kSizeK)
                  ? ((idk + 3) > idm
                         ? 0
                         : (is_unit_diagonal_ == 1
                                ? ((idk + 3) == idm ? 1.0f : agm[agm_base + 3])
                                : agm[agm_base + 3]))
                  : 0;
#endif
      // idk -= 3;
      // agm_base -= 3;
    }
  }
  // else {
  //   tmp = (realMDD)(0, 0, 0, 0);
  // }
  alm_base += J_WGDM / 2;
  ((float *)alm)[alm_base] = tmp.w;
  alm_base -= J_WGDM;
  ((float *)alm)[alm_base] = tmp.z;
  alm_base -= J_WGDM;
  ((float *)alm)[alm_base] = tmp.y;
  alm_base -= J_WGDM;
  ((float *)alm)[alm_base] = tmp.x;
}

inline void triangle_a_global_to_local_vectorizeN(
    const __global realMDD *restrict agm, __local realMDD *alm,
    const int a_offset, const int a_ld, const int kwg, const int mgrid,
    const int lid, const int kSizeM, const int kSizeK,
    const int is_unit_diagonal_) {
  // Suppose a_ld % J_VW == 0 && a_offset % J_VW == 0
  // Suppose J_WGDK = 16 and J_MDIMCD * J_NDIMCD = 256
  // So that there are 2 * 256 realMDD in alm.
  // Suppose that idk < kSizeK
  int idm = mgrid * J_WGDM + lid % 32 * J_VW;
  int idk = kwg + lid / 32;
  int agm_base = (idm + idk * a_ld + a_offset) / J_VW;
  int4 *agm_ptr = (int4 *)agm;
  __private int4 apd[2];
  // 这里做错过，类型问题
  if (idm < kSizeM) {
    apd[0] = agm_ptr[agm_base];
    apd[1] = agm_ptr[agm_base + 2 * a_ld]; // J_WGDK / 2 / J_VW = 2
  } else {
    apd[0] = (int4)(0, 0, 0, 0);
    apd[1] = (int4)(0, 0, 0, 0);
  }

  int4 sub_group_inside_idk = (int4)(idk);
  int4 mask = (int4)1;
  int4 temp;
  temp.x = idm;
  temp.y = idm + 1;
  temp.z = idm + 2;
  temp.w = idm + 3;

#ifdef _UNIT
  int4 mask_eq = (int4)1;
  mask_eq = (sub_group_inside_idk == temp);
#endif

#ifdef _LOWER
#ifdef _UNIT // 这里做错过，等号问题
  mask = (sub_group_inside_idk < temp);
#else
  mask = (sub_group_inside_idk <= temp);
#endif
#else
#ifdef _UNIT // 这里做错过，等号问题
  mask = (sub_group_inside_idk > temp);
#else
  mask = (sub_group_inside_idk >= temp);
#endif
#endif
  apd[0] &= (mask);
#ifdef _UNIT                        // 这里做错过，等号问题
  apd[0] |= (mask_eq & 0x3f800000); // 0x3f800000 float情况下的二进制1;
#endif

  mask = (int4)1;
  sub_group_inside_idk = (int4)(idk + J_MWID);

#ifdef _UNIT
  mask_eq = (int4)1;
  mask_eq = (sub_group_inside_idk == temp);
#endif

#ifdef _LOWER
#ifdef _UNIT
  mask = (sub_group_inside_idk < temp);
#else
  mask = (sub_group_inside_idk <= temp);
#endif
#else
#ifdef _UNIT
  mask = (sub_group_inside_idk > temp);
#else
  mask = (sub_group_inside_idk >= temp);
#endif
#endif
  apd[1] &= (mask);
#ifdef _UNIT
  apd[1] |= (mask_eq & 0x3f800000); // 0x3f800000 float情况下的二进制1;
#endif
  barrier(CLK_LOCAL_MEM_FENCE);

  int4 *alm_ptr = (int4 *)&alm[lid];
  *alm_ptr = apd[0];
  int4 *alm_ptr_256 = (int4 *)&alm[lid + 256];
  *alm_ptr_256 = apd[1];
}

inline void triangle_a_global_to_local_vectorizeT(
    const __global realMDD *restrict agm, __local realMDD *alm,
    const int a_offset, const int a_ld, const int kwg, const int mgrid,
    const int lid, const int kSizeM, const int kSizeK,
    const int is_unit_diagonal_) {
  // Suppose a_ld % J_VW == 0 && a_offset % J_VW == 0
  // Suppose J_WGDK = 16 and J_MDIMCD * J_NDIMCD = 256
  // So that there are 2 * 256 realMDD in alm.
  // Suppose that idk < kSizeK
  int idm = mgrid * J_WGDM + lid / 4;
  int idk = kwg + lid % 4 * J_VW;
  int agm_base = (idk + idm * a_ld + a_offset) / J_VW;
  int4 *agm_ptr = (int4 *)agm;
  int alm_base = (lid / 4) + (lid % 4 * 4) * J_WGDM;
  __private int4 tmp;
  if (idm < kSizeM) {
    tmp = agm_ptr[agm_base];

    int4 sub_group_inside_idm = (int4)(idm);
    int4 mask = (int4)1;
    int4 temp;
    temp.x = idk;
    temp.y = idk + 1;
    temp.z = idk + 2;
    temp.w = idk + 3;

#ifdef _UNIT
    int4 mask_eq = (int4)1;
    mask_eq = (sub_group_inside_idm == temp);
#endif

#ifdef _LOWER
#ifdef _UNIT // 这里做错过，等号问题
    mask = (sub_group_inside_idm < temp);
#else
    mask = (sub_group_inside_idm <= temp);
#endif
#else
#ifdef _UNIT // 这里做错过，等号问题
    mask = (sub_group_inside_idm > temp);
#else
    mask = (sub_group_inside_idm >= temp);
#endif
#endif
    tmp &= (mask);
#ifdef _UNIT                       // 这里做错过，等号问题
    tmp |= (mask_eq & 0x3f800000); // 0x3f800000 float情况下的二进制1;
#endif
  } else {
    tmp = (int4)(0, 0, 0, 0);
  }
  ((int *)alm)[alm_base] = tmp.x;
  alm_base += J_WGDM;
  ((int *)alm)[alm_base] = tmp.y;
  alm_base += J_WGDM;
  ((int *)alm)[alm_base] = tmp.z;
  alm_base += J_WGDM;
  ((int *)alm)[alm_base] = tmp.w;

  barrier(CLK_LOCAL_MEM_FENCE);

  idm += (J_WGDM / 2);
  if (idm < kSizeM) {
    tmp = agm_ptr[agm_base + 16 * a_ld]; // J_WGDM / 2 / J_VW = 16

    int4 sub_group_inside_idm = (int4)(idm);
    int4 mask = (int4)1;
    int4 temp;
    temp.x = idk;
    temp.y = idk + 1;
    temp.z = idk + 2;
    temp.w = idk + 3;

#ifdef _UNIT
    int4 mask_eq = (int4)1;
    mask_eq = (sub_group_inside_idm == temp);
#endif

#ifdef _LOWER
#ifdef _UNIT // 这里做错过，等号问题
    mask = (sub_group_inside_idm < temp);
#else
    mask = (sub_group_inside_idm <= temp);
#endif
#else
#ifdef _UNIT // 这里做错过，等号问题
    mask = (sub_group_inside_idm > temp);
#else
    mask = (sub_group_inside_idm >= temp);
#endif
#endif
    tmp &= (mask);
#ifdef _UNIT                       // 这里做错过，等号问题
    tmp |= (mask_eq & 0x3f800000); // 0x3f800000 float情况下的二进制1;
#endif
  } else {
    tmp = (int4)(0, 0, 0, 0);
  }

  alm_base += J_WGDM / 2;
  ((int *)alm)[alm_base] = tmp.w;
  alm_base -= J_WGDM;
  ((int *)alm)[alm_base] = tmp.z;
  alm_base -= J_WGDM;
  ((int *)alm)[alm_base] = tmp.y;
  alm_base -= J_WGDM;
  ((int *)alm)[alm_base] = tmp.x;

  barrier(CLK_LOCAL_MEM_FENCE);
}

inline void triangle_b_global_to_local_scalarT(
    const __global float *restrict bgm, __local realMDD *blm,
    const int b_offset, const int b_ld, const int kwg, const int ngrid,
    const int lid, const int kSizeN, const int kSizeK, const int _isUnit) {
  // Suppose J_WGDK = 16 and J_MDIMCD * J_NDIMCD = 256
  // So that there are 2 * 256 float4 in blm.
  int idn = ngrid * J_WGDN + lid % 32 * J_VW;
  int idk = kwg + lid / 32;
  int bgm_base = idn + idk * b_ld + b_offset;
  __private realMDD tmp;
  if (idk < kSizeK && idn < kSizeN) {
    if (idn + 4 < kSizeN) {
#ifdef _LOWER
      tmp.x = idk > idn ? 0
                        : (_isUnit == 1 ? (idk == idn ? 1.0f : bgm[bgm_base])
                                        : bgm[bgm_base]);
      tmp.y =
          idk > (idn + 1)
              ? 0
              : (_isUnit == 1 ? (idk == (idn + 1) ? 1.0f : bgm[bgm_base + 1])
                              : bgm[bgm_base + 1]);
      tmp.z =
          idk > (idn + 2)
              ? 0
              : (_isUnit == 1 ? (idk == (idn + 2) ? 1.0f : bgm[bgm_base + 2])
                              : bgm[bgm_base + 2]);
      tmp.w =
          idk > (idn + 3)
              ? 0
              : (_isUnit == 1 ? (idk == (idn + 3) ? 1.0f : bgm[bgm_base + 3])
                              : bgm[bgm_base + 3]);
#else
      tmp.x = idk < idn ? 0
                        : (_isUnit == 1 ? (idk == idn ? 1.0f : bgm[bgm_base])
                                        : bgm[bgm_base]);
      tmp.y =
          idk < (idn + 1)
              ? 0
              : (_isUnit == 1 ? (idk == (idn + 1) ? 1.0f : bgm[bgm_base + 1])
                              : bgm[bgm_base + 1]);
      tmp.z =
          idk < (idn + 2)
              ? 0
              : (_isUnit == 1 ? (idk == (idn + 2) ? 1.0f : bgm[bgm_base + 2])
                              : bgm[bgm_base + 2]);
      tmp.w =
          idk < (idn + 3)
              ? 0
              : (_isUnit == 1 ? (idk == (idn + 3) ? 1.0f : bgm[bgm_base + 3])
                              : bgm[bgm_base + 3]);
#endif
    } else {
#ifdef _LOWER
      tmp.x = idk > idn ? 0
                        : (_isUnit == 1 ? (idk == idn ? 1.0f : bgm[bgm_base])
                                        : bgm[bgm_base]);
      tmp.y = (idn + 1 < kSizeN)
                  ? (idk > (idn + 1)
                         ? 0
                         : (_isUnit == 1
                                ? (idk == (idn + 1) ? 1.0f : bgm[bgm_base + 1])
                                : bgm[bgm_base + 1]))
                  : 0;
      tmp.z = (idn + 2 < kSizeN)
                  ? (idk > (idn + 2)
                         ? 0
                         : (_isUnit == 1
                                ? (idk == (idn + 2) ? 1.0f : bgm[bgm_base + 2])
                                : bgm[bgm_base + 2]))
                  : 0;
      tmp.w = (idn + 3 < kSizeN)
                  ? (idk > (idn + 3)
                         ? 0
                         : (_isUnit == 1
                                ? (idk == (idn + 3) ? 1.0f : bgm[bgm_base + 3])
                                : bgm[bgm_base + 3]))
                  : 0;
#else
      tmp.x = idk < idn ? 0
                        : (_isUnit == 1 ? (idk == idn ? 1.0f : bgm[bgm_base])
                                        : bgm[bgm_base]);
      tmp.y = (idn + 1 < kSizeN)
                  ? (idk < (idn + 1)
                         ? 0
                         : (_isUnit == 1
                                ? (idk == (idn + 1) ? 1.0f : bgm[bgm_base + 1])
                                : bgm[bgm_base + 1]))
                  : 0;
      tmp.z = (idn + 2 < kSizeN)
                  ? (idk < (idn + 2)
                         ? 0
                         : (_isUnit == 1
                                ? (idk == (idn + 2) ? 1.0f : bgm[bgm_base + 2])
                                : bgm[bgm_base + 2]))
                  : 0;
      tmp.w = (idn + 3 < kSizeN)
                  ? (idk < (idn + 3)
                         ? 0
                         : (_isUnit == 1
                                ? (idk == (idn + 3) ? 1.0f : bgm[bgm_base + 3])
                                : bgm[bgm_base + 3]))
                  : 0;
#endif
    }
    blm[lid] = tmp;
  } else {
    blm[lid] = (realMDD)(0, 0, 0, 0);
  }

  idk += J_WGDK / 2;
  bgm_base = idn + idk * b_ld + b_offset;
  if (idk < kSizeK && idn < kSizeN) {
    if (idn + 4 < kSizeN) {
#ifdef _LOWER
      tmp.x = idk > idn ? 0
                        : (_isUnit == 1 ? (idk == idn ? 1.0f : bgm[bgm_base])
                                        : bgm[bgm_base]);
      tmp.y =
          idk > (idn + 1)
              ? 0
              : (_isUnit == 1 ? (idk == (idn + 1) ? 1.0f : bgm[bgm_base + 1])
                              : bgm[bgm_base + 1]);
      tmp.z =
          idk > (idn + 2)
              ? 0
              : (_isUnit == 1 ? (idk == (idn + 2) ? 1.0f : bgm[bgm_base + 2])
                              : bgm[bgm_base + 2]);
      tmp.w =
          idk > (idn + 3)
              ? 0
              : (_isUnit == 1 ? (idk == (idn + 3) ? 1.0f : bgm[bgm_base + 3])
                              : bgm[bgm_base + 3]);
#else
      tmp.x = idk < idn ? 0
                        : (_isUnit == 1 ? (idk == idn ? 1.0f : bgm[bgm_base])
                                        : bgm[bgm_base]);
      tmp.y =
          idk < (idn + 1)
              ? 0
              : (_isUnit == 1 ? (idk == (idn + 1) ? 1.0f : bgm[bgm_base + 1])
                              : bgm[bgm_base + 1]);
      tmp.z =
          idk < (idn + 2)
              ? 0
              : (_isUnit == 1 ? (idk == (idn + 2) ? 1.0f : bgm[bgm_base + 2])
                              : bgm[bgm_base + 2]);
      tmp.w =
          idk < (idn + 3)
              ? 0
              : (_isUnit == 1 ? (idk == (idn + 3) ? 1.0f : bgm[bgm_base + 3])
                              : bgm[bgm_base + 3]);
#endif
    } else {
#ifdef _LOWER
      tmp.x = idk > idn ? 0
                        : (_isUnit == 1 ? (idk == idn ? 1.0f : bgm[bgm_base])
                                        : bgm[bgm_base]);
      tmp.y = (idn + 1 < kSizeN)
                  ? (idk > (idn + 1)
                         ? 0
                         : (_isUnit == 1
                                ? (idk == (idn + 1) ? 1.0f : bgm[bgm_base + 1])
                                : bgm[bgm_base + 1]))
                  : 0;
      tmp.z = (idn + 2 < kSizeN)
                  ? (idk > (idn + 2)
                         ? 0
                         : (_isUnit == 1
                                ? (idk == (idn + 2) ? 1.0f : bgm[bgm_base + 2])
                                : bgm[bgm_base + 2]))
                  : 0;
      tmp.w = (idn + 3 < kSizeN)
                  ? (idk > (idn + 3)
                         ? 0
                         : (_isUnit == 1
                                ? (idk == (idn + 3) ? 1.0f : bgm[bgm_base + 3])
                                : bgm[bgm_base + 3]))
                  : 0;
#else
      tmp.x = idk < idn ? 0
                        : (_isUnit == 1 ? (idk == idn ? 1.0f : bgm[bgm_base])
                                        : bgm[bgm_base]);
      tmp.y = (idn + 1 < kSizeN)
                  ? (idk < (idn + 1)
                         ? 0
                         : (_isUnit == 1
                                ? (idk == (idn + 1) ? 1.0f : bgm[bgm_base + 1])
                                : bgm[bgm_base + 1]))
                  : 0;
      tmp.z = (idn + 2 < kSizeN)
                  ? (idk < (idn + 2)
                         ? 0
                         : (_isUnit == 1
                                ? (idk == (idn + 2) ? 1.0f : bgm[bgm_base + 2])
                                : bgm[bgm_base + 2]))
                  : 0;
      tmp.w = (idn + 3 < kSizeN)
                  ? (idk < (idn + 3)
                         ? 0
                         : (_isUnit == 1
                                ? (idk == (idn + 3) ? 1.0f : bgm[bgm_base + 3])
                                : bgm[bgm_base + 3]))
                  : 0;
#endif
    }
    blm[lid + 256] = tmp;
  } else {
    blm[lid + 256] = (realMDD)(0, 0, 0, 0);
  }
}

inline void triangle_b_global_to_local_scalarN(
    const __global float *restrict bgm, __local realMDD *blm,
    const int b_offset, const int b_ld, const int kwg, const int ngrid,
    const int lid, const int kSizeN, const int kSizeK,
    const int is_unit_diagonal_) {
  // Suppose J_WGDK = 16 and J_MDIMCD * J_NDIMCD = 256
  // So that there are 2 * 256 realMDD in blm.
  int idn = ngrid * J_WGDN + lid / 4;
  int idk = kwg + lid % 4 * J_VW;
  int bgm_base = idk + idn * b_ld + b_offset;
  int blm_base = (lid / 4) + (lid % 4 * 4) * J_WGDN;
  __private realMDD tmp;
  if (idk < kSizeK && idn < kSizeN) {
    if (idk + 4 < kSizeK) {
#ifdef _LOWER
      tmp.x = idk < idn ? 0
                        : (is_unit_diagonal_ == 1
                               ? (idk == idn ? 1.0f : bgm[bgm_base])
                               : bgm[bgm_base]);
      bgm_base++;
      tmp.y = idk + 1 < idn ? 0
                            : (is_unit_diagonal_ == 1
                                   ? (idk + 1 == idn ? 1.0f : bgm[bgm_base])
                                   : bgm[bgm_base]);
      bgm_base++;
      tmp.z = idk + 2 < idn ? 0
                            : (is_unit_diagonal_ == 1
                                   ? (idk + 2 == idn ? 1.0f : bgm[bgm_base])
                                   : bgm[bgm_base]);
      bgm_base++;
      tmp.w = idk + 3 < idn ? 0
                            : (is_unit_diagonal_ == 1
                                   ? (idk + 3 == idn ? 1.0f : bgm[bgm_base])
                                   : bgm[bgm_base]);
#else
      tmp.x = idk > idn ? 0
                        : (is_unit_diagonal_ == 1
                               ? (idk == idn ? 1.0f : bgm[bgm_base])
                               : bgm[bgm_base]);
      bgm_base++;
      tmp.y = idk + 1 > idn ? 0
                            : (is_unit_diagonal_ == 1
                                   ? (idk + 1 == idn ? 1.0f : bgm[bgm_base])
                                   : bgm[bgm_base]);
      bgm_base++;
      tmp.z = idk + 2 > idn ? 0
                            : (is_unit_diagonal_ == 1
                                   ? (idk + 2 == idn ? 1.0f : bgm[bgm_base])
                                   : bgm[bgm_base]);
      bgm_base++;
      tmp.w = idk + 3 > idn ? 0
                            : (is_unit_diagonal_ == 1
                                   ? (idk + 3 == idn ? 1.0f : bgm[bgm_base])
                                   : bgm[bgm_base]);
#endif
      bgm_base -= 3;
    } else {
#ifdef _LOWER
      tmp.x = idk < idn ? 0
                        : (is_unit_diagonal_ == 1
                               ? (idk == idn ? 1.0f : bgm[bgm_base])
                               : bgm[bgm_base]);
      bgm_base++;
      idk++;
      tmp.y = (idk < kSizeK)
                  ? (idk < idn ? 0
                               : (is_unit_diagonal_ == 1
                                      ? (idk == idn ? 1.0f : bgm[bgm_base])
                                      : bgm[bgm_base]))
                  : 0;
      bgm_base++;
      idk++;
      tmp.z = (idk < kSizeK)
                  ? (idk < idn ? 0
                               : (is_unit_diagonal_ == 1
                                      ? (idk == idn ? 1.0f : bgm[bgm_base])
                                      : bgm[bgm_base]))
                  : 0;
      bgm_base++;
      idk++;
      tmp.w = (idk < kSizeK)
                  ? (idk < idn ? 0
                               : (is_unit_diagonal_ == 1
                                      ? (idk == idn ? 1.0f : bgm[bgm_base])
                                      : bgm[bgm_base]))
                  : 0;
#else
      tmp.x = idk > idn ? 0
                        : (is_unit_diagonal_ == 1
                               ? (idk == idn ? 1.0f : bgm[bgm_base])
                               : bgm[bgm_base]);
      bgm_base++;
      idk++;
      tmp.y = (idk < kSizeK)
                  ? (idk > idn ? 0
                               : (is_unit_diagonal_ == 1
                                      ? (idk == idn ? 1.0f : bgm[bgm_base])
                                      : bgm[bgm_base]))
                  : 0;
      bgm_base++;
      idk++;
      tmp.z = (idk < kSizeK)
                  ? (idk > idn ? 0
                               : (is_unit_diagonal_ == 1
                                      ? (idk == idn ? 1.0f : bgm[bgm_base])
                                      : bgm[bgm_base]))
                  : 0;
      bgm_base++;
      idk++;
      tmp.w = (idk < kSizeK)
                  ? (idk > idn ? 0
                               : (is_unit_diagonal_ == 1
                                      ? (idk == idn ? 1.0f : bgm[bgm_base])
                                      : bgm[bgm_base]))
                  : 0;
#endif
      idk -= 3;
      bgm_base -= 3;
    }
  } else {
    tmp = (realMDD)(0, 0, 0, 0);
  }
  ((float *)blm)[blm_base] = tmp.x;
  blm_base += J_WGDN;
  ((float *)blm)[blm_base] = tmp.y;
  blm_base += J_WGDN;
  ((float *)blm)[blm_base] = tmp.z;
  blm_base += J_WGDN;
  ((float *)blm)[blm_base] = tmp.w;

  idn += J_WGDN / 2;
  bgm_base += 64 * b_ld; // J_WGDN / 2 = 64
  if (idk < kSizeK && idn < kSizeN) {
    if (idk + 4 < kSizeK) {
#ifdef _LOWER
      tmp.x = idk < idn ? 0
                        : (is_unit_diagonal_ == 1
                               ? (idk == idn ? 1.0f : bgm[bgm_base])
                               : bgm[bgm_base]);
      bgm_base++;
      tmp.y = idk + 1 < idn ? 0
                            : (is_unit_diagonal_ == 1
                                   ? (idk + 1 == idn ? 1.0f : bgm[bgm_base])
                                   : bgm[bgm_base]);
      bgm_base++;
      tmp.z = idk + 2 < idn ? 0
                            : (is_unit_diagonal_ == 1
                                   ? (idk + 2 == idn ? 1.0f : bgm[bgm_base])
                                   : bgm[bgm_base]);
      bgm_base++;
      tmp.w = idk + 3 < idn ? 0
                            : (is_unit_diagonal_ == 1
                                   ? (idk + 3 == idn ? 1.0f : bgm[bgm_base])
                                   : bgm[bgm_base]);
#else
      tmp.x = idk > idn ? 0
                        : (is_unit_diagonal_ == 1
                               ? (idk == idn ? 1.0f : bgm[bgm_base])
                               : bgm[bgm_base]);
      bgm_base++;
      tmp.y = idk + 1 > idn ? 0
                            : (is_unit_diagonal_ == 1
                                   ? (idk + 1 == idn ? 1.0f : bgm[bgm_base])
                                   : bgm[bgm_base]);
      bgm_base++;
      tmp.z = idk + 2 > idn ? 0
                            : (is_unit_diagonal_ == 1
                                   ? (idk + 2 == idn ? 1.0f : bgm[bgm_base])
                                   : bgm[bgm_base]);
      bgm_base++;
      tmp.w = idk + 3 > idn ? 0
                            : (is_unit_diagonal_ == 1
                                   ? (idk + 3 == idn ? 1.0f : bgm[bgm_base])
                                   : bgm[bgm_base]);
#endif
    } else {
#ifdef _LOWER
      tmp.x = idk < idn ? 0
                        : (is_unit_diagonal_ == 1
                               ? (idk == idn ? 1.0f : bgm[bgm_base])
                               : bgm[bgm_base]);
      bgm_base++;
      idk++;
      tmp.y = (idk < kSizeK)
                  ? (idk < idn ? 0
                               : (is_unit_diagonal_ == 1
                                      ? (idk == idn ? 1.0f : bgm[bgm_base])
                                      : bgm[bgm_base]))
                  : 0;
      bgm_base++;
      idk++;
      tmp.z = (idk < kSizeK)
                  ? (idk < idn ? 0
                               : (is_unit_diagonal_ == 1
                                      ? (idk == idn ? 1.0f : bgm[bgm_base])
                                      : bgm[bgm_base]))
                  : 0;
      bgm_base++;
      idk++;
      tmp.w = (idk < kSizeK)
                  ? (idk < idn ? 0
                               : (is_unit_diagonal_ == 1
                                      ? (idk == idn ? 1.0f : bgm[bgm_base])
                                      : bgm[bgm_base]))
                  : 0;
#else
      tmp.x = idk > idn ? 0
                        : (is_unit_diagonal_ == 1
                               ? (idk == idn ? 1.0f : bgm[bgm_base])
                               : bgm[bgm_base]);
      bgm_base++;
      idk++;
      tmp.y = (idk < kSizeK)
                  ? (idk > idn ? 0
                               : (is_unit_diagonal_ == 1
                                      ? (idk == idn ? 1.0f : bgm[bgm_base])
                                      : bgm[bgm_base]))
                  : 0;
      bgm_base++;
      idk++;
      tmp.z = (idk < kSizeK)
                  ? (idk > idn ? 0
                               : (is_unit_diagonal_ == 1
                                      ? (idk == idn ? 1.0f : bgm[bgm_base])
                                      : bgm[bgm_base]))
                  : 0;
      bgm_base++;
      idk++;
      tmp.w = (idk < kSizeK)
                  ? (idk > idn ? 0
                               : (is_unit_diagonal_ == 1
                                      ? (idk == idn ? 1.0f : bgm[bgm_base])
                                      : bgm[bgm_base]))
                  : 0;
#endif
    }
  } else {
    tmp = (realMDD)(0, 0, 0, 0);
  }
  blm_base += J_WGDN / 2;
  ((float *)blm)[blm_base] = tmp.w;
  blm_base -= J_WGDN;
  ((float *)blm)[blm_base] = tmp.z;
  blm_base -= J_WGDN;
  ((float *)blm)[blm_base] = tmp.y;
  blm_base -= J_WGDN;
  ((float *)blm)[blm_base] = tmp.x;
}

inline void triangle_b_global_to_local_vectorizeT(
    const __global realMDD *restrict bgm, __local realMDD *blm,
    const int b_offset, const int b_ld, const int kwg, const int ngrid,
    const int lid, const int kSizeN, const int kSizeK, const int _isUnit) {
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
  int4 temp;
  temp.x = idn;
  temp.y = idn + 1;
  temp.z = idn + 2;
  temp.w = idn + 3;
#ifdef _UNIT
#ifdef _LOWER
  mask = sub_group_inside_idk < temp;
#else

  mask = sub_group_inside_idk > temp;
#endif
  mask_eq = (sub_group_inside_idk == temp);

  bpd[0] &= (mask);
  bpd[0] |= (mask_eq & 0x3f800000); // 0x3f800000 float情况下的二进制1;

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
  mask = sub_group_inside_idk <= temp;
#else

  mask = sub_group_inside_idk >= temp;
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
  *blm_ptr = bpd[0];
  int4 *blm_ptr_256 = &blm[lid + 256];
  *blm_ptr_256 = bpd[1];
}

inline void triangle_b_global_to_local_vectorizeN(
    const __global realMDD *restrict bgm, __local realMDD *blm,
    const int b_offset, const int b_ld, const int kwg, const int ngrid,
    const int lid, const int kSizeN, const int kSizeK,
    const int is_unit_diagonal_) {
  // Suppose b_ld % J_VW == 0 && b_offset % J_VW == 0
  // Suppose J_WGDK = 16 and J_MDIMCD * J_NDIMCD = 256
  // So that there are 2 * 256 realMDD in blm.
  // Suppose that idk < kSizeK
  int idn = ngrid * J_WGDN + lid / 4;
  int idk = kwg + lid % 4 * J_VW;
  int bgm_base = (idk + idn * b_ld + b_offset) / J_VW;
  int blm_base = (lid / 4) + (lid % 4 * 4) * J_WGDN;
  int4 *bgm_ptr = (int4 *)bgm;
  __private int4 tmp;
  if (idn < kSizeN) {
    tmp = bgm_ptr[bgm_base];

    int4 sub_group_inside_idn = (int4)(idn);
    int4 mask = (int4)1;
    int4 temp;
    temp.x = idk;
    temp.y = idk + 1;
    temp.z = idk + 2;
    temp.w = idk + 3;
#ifdef _UNIT
    int4 mask_eq = (int4)1;
    mask_eq = (sub_group_inside_idn == temp);
#endif

#ifdef _LOWER
#ifdef _UNIT // 这里做错过，等号问题
    mask = (sub_group_inside_idn < temp);
#else
    mask = (sub_group_inside_idn <= temp);
#endif
#else
#ifdef _UNIT // 这里做错过，等号问题
    mask = (sub_group_inside_idn > temp);
#else
    mask = (sub_group_inside_idn >= temp);
#endif
#endif
    tmp &= (mask);
#ifdef _UNIT                       // 这里做错过，等号问题
    tmp |= (mask_eq & 0x3f800000); // 0x3f800000 float情况下的二进制1;
#endif
  } else {
    tmp = (int4)(0, 0, 0, 0);
  }
  ((int *)blm)[blm_base] = tmp.x;
  blm_base += J_WGDN;
  ((int *)blm)[blm_base] = tmp.y;
  blm_base += J_WGDN;
  ((int *)blm)[blm_base] = tmp.z;
  blm_base += J_WGDN;
  ((int *)blm)[blm_base] = tmp.w;

  barrier(CLK_LOCAL_MEM_FENCE);

  idn += J_WGDN / 2;
  if (idn < kSizeN) {
    tmp = bgm_ptr[bgm_base + 16 * b_ld]; // J_WGDN / 2 / J_VW = 16

    int4 sub_group_inside_idn = (int4)(idn);
    int4 mask = (int4)1;
    int4 temp;
    temp.x = idk;
    temp.y = idk + 1;
    temp.z = idk + 2;
    temp.w = idk + 3;
#ifdef _UNIT
    int4 mask_eq = (int4)1;
    mask_eq = (sub_group_inside_idn == temp);
#endif

#ifdef _LOWER
#ifdef _UNIT // 这里做错过，等号问题
    mask = (sub_group_inside_idn < temp);
#else
    mask = (sub_group_inside_idn <= temp);
#endif
#else
#ifdef _UNIT // 这里做错过，等号问题
    mask = (sub_group_inside_idn > temp);
#else
    mask = (sub_group_inside_idn >= temp);
#endif
#endif
    tmp &= (mask);
#ifdef _UNIT                       // 这里做错过，等号问题
    tmp |= (mask_eq & 0x3f800000); // 0x3f800000 float情况下的二进制1;
#endif
  } else {
    tmp = (int4)(0, 0, 0, 0);
  }
  blm_base += J_WGDN / 2;
  ((int *)blm)[blm_base] = tmp.w;
  blm_base -= J_WGDN;
  ((int *)blm)[blm_base] = tmp.z;
  blm_base -= J_WGDN;
  ((int *)blm)[blm_base] = tmp.y;
  blm_base -= J_WGDN;
  ((int *)blm)[blm_base] = tmp.x;

  barrier(CLK_LOCAL_MEM_FENCE);
}

inline void v2_a_global_to_local_vectorizeT(const __global float4 *restrict agm,
                                            __local float4 *alm,
                                            const int a_offset, const int a_ld,
                                            const int kwg, const int mgrid,
                                            const int lid, const int kSizeM,
                                            const int kSizeK) {
  // Suppose a_ld % J_VW == 0 && a_offset % J_VW == 0
  // Suppose J_WGDK = 16 and J_MDIMCD * J_NDIMCD = 256
  // So that there are 2 * 256 float4 in alm.
  // Suppose that idk < kSizeK
  int idm = mgrid * J_WGDM + lid / 4;
  int idk = kwg + lid % 4 * J_VW;
  int agm_base = (idk + idm * a_ld + a_offset) / J_VW;
  int alm_base = (lid / 4) + (lid % 4 * 4) * J_WGDM;
  __private float4 tmp = (0.0f, 0.0f, 0.0f, 0.0f);
  if (idm < kSizeM) {
    tmp = agm[agm_base];
  }

  ((float *)alm)[alm_base] = tmp.x;
  alm_base += J_WGDM;
  ((float *)alm)[alm_base] = tmp.y;
  alm_base += J_WGDM;
  ((float *)alm)[alm_base] = tmp.z;
  alm_base += J_WGDM;
  ((float *)alm)[alm_base] = tmp.w;

  tmp = (0.0f, 0.0f, 0.0f, 0.0f);
  if (idm + J_WGDM / 2 < kSizeM) {
    tmp = agm[agm_base + 16 * a_ld]; // J_WGDM / 2 / J_VW = 16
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

inline void v2_a_global_to_local_scalarT(const __global float *restrict agm,
                                         __local float4 *alm,
                                         const int a_offset, const int a_ld,
                                         const int kwg, const int mgrid,
                                         const int lid, const int kSizeM,
                                         const int kSizeK) {
  // Suppose J_WGDK = 16 and J_MDIMCD * J_NDIMCD = 256
  // So that there are 2 * 256 float4 in alm.
  int idm = mgrid * J_WGDM + lid / 4;
  int idk = kwg + lid % 4 * J_VW;
  int agm_base = idk + idm * a_ld + a_offset;
  int alm_base = (lid / 4) + (lid % 4 * 4) * J_WGDM;
  __private float4 tmp = (0.0f, 0.0f, 0.0f, 0.0f);
  if (idk < kSizeK && idm < kSizeM) {
    if (idk + 4 < kSizeK) {
      tmp.x = agm[agm_base];
      // agm_base ++;
      tmp.y = agm[agm_base + 1];
      // agm_base ++;
      tmp.z = agm[agm_base + 2];
      // agm_base ++;
      tmp.w = agm[agm_base + 3];
      // agm_base -= 3;
    } else {
      tmp.x = agm[agm_base];
      // agm_base ++;
      // idk ++;
      tmp.y = ((idk + 1) < kSizeK) ? agm[agm_base + 1] : 0;
      // agm_base ++;
      // idk ++;
      tmp.z = ((idk + 2) < kSizeK) ? agm[agm_base + 2] : 0;
      // agm_base ++;
      // idk ++;
      tmp.w = ((idk + 3) < kSizeK) ? agm[agm_base + 3] : 0;
      // idk -= 3;
      // agm_base -= 3;
    }
  }
  ((float *)alm)[alm_base] = tmp.x;
  alm_base += J_WGDM;
  ((float *)alm)[alm_base] = tmp.y;
  alm_base += J_WGDM;
  ((float *)alm)[alm_base] = tmp.z;
  alm_base += J_WGDM;
  ((float *)alm)[alm_base] = tmp.w;

  tmp = (0.0f, 0.0f, 0.0f, 0.0f);
  idm += J_WGDM / 2;
  agm_base += 64 * a_ld; // J_WGDM / 2 = 64
  if (idk < kSizeK && idm < kSizeM) {
    if (idk + 4 < kSizeK) {
      tmp.x = agm[agm_base];
      // agm_base ++;
      tmp.y = agm[agm_base + 1];
      // agm_base ++;
      tmp.z = agm[agm_base + 2];
      agm_base++;
      tmp.w = agm[agm_base];
    } else {
      tmp.x = agm[agm_base];
      // agm_base ++;
      // idk ++;
      tmp.y = ((idk + 1) < kSizeK) ? agm[agm_base + 1] : 0;
      // agm_base ++;
      // idk ++;
      tmp.z = ((idk + 2) < kSizeK) ? agm[agm_base + 2] : 0;
      // agm_base ++;
      // idk ++;
      tmp.w = ((idk + 3) < kSizeK) ? agm[agm_base + 3] : 0;
      // idk -= 3;
      // agm_base -= 3;
    }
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

inline void v2_b_global_to_local_vectorizeN(const __global float4 *restrict bgm,
                                            __local float4 *blm,
                                            const int b_offset, const int b_ld,
                                            const int kwg, const int ngrid,
                                            const int lid, const int kSizeN,
                                            const int kSizeK) {
  // Suppose b_ld % J_VW == 0 && b_offset % J_VW == 0
  // Suppose J_WGDK = 16 and J_MDIMCD * J_NDIMCD = 256
  // So that there are 2 * 256 float4 in blm.
  // Suppose that idk < kSizeK
  int idn = ngrid * J_WGDN + lid / 4;
  int idk = kwg + lid % 4 * J_VW;
  int bgm_base = (idk + idn * b_ld + b_offset) / J_VW;
  int blm_base = (lid / 4) + (lid % 4 * 4) * J_WGDN;
  __private float4 tmp = (0.0f, 0.0f, 0.0f, 0.0f);
  if (idn < kSizeN) {
    tmp = bgm[bgm_base];
  }
  ((float *)blm)[blm_base] = tmp.x;
  blm_base += J_WGDN;
  ((float *)blm)[blm_base] = tmp.y;
  blm_base += J_WGDN;
  ((float *)blm)[blm_base] = tmp.z;
  blm_base += J_WGDN;
  ((float *)blm)[blm_base] = tmp.w;

  tmp = (0.0f, 0.0f, 0.0f, 0.0f);
  if (idn + J_WGDN / 2 < kSizeN) {
    tmp = bgm[bgm_base + 16 * b_ld]; // J_WGDN / 2 / J_VW = 16
  }
  blm_base += J_WGDN / 2;
  ((float *)blm)[blm_base] = tmp.w;
  blm_base -= J_WGDN;
  ((float *)blm)[blm_base] = tmp.z;
  blm_base -= J_WGDN;
  ((float *)blm)[blm_base] = tmp.y;
  blm_base -= J_WGDN;
  ((float *)blm)[blm_base] = tmp.x;
}

inline void v2_b_global_to_local_scalarN(const __global float *restrict bgm,
                                         __local float4 *blm,
                                         const int b_offset, const int b_ld,
                                         const int kwg, const int ngrid,
                                         const int lid, const int kSizeN,
                                         const int kSizeK) {
  // Suppose J_WGDK = 16 and J_MDIMCD * J_NDIMCD = 256
  // So that there are 2 * 256 float4 in blm.
  int idn = ngrid * J_WGDN + lid / 4;
  int idk = kwg + lid % 4 * J_VW;
  int bgm_base = idk + idn * b_ld + b_offset;
  int blm_base = (lid / 4) + (lid % 4 * 4) * J_WGDN;
  __private float4 tmp = (0.0f, 0.0f, 0.0f, 0.0f);
  if (idk < kSizeK && idn < kSizeN) {
    tmp.x = bgm[bgm_base];
    // bgm_base ++;
    // idk ++;
    tmp.y = (idk + 1 < kSizeK) ? bgm[bgm_base + 1] : 0;
    // bgm_base ++;
    // idk ++;
    tmp.z = (idk + 2 < kSizeK) ? bgm[bgm_base + 2] : 0;
    // bgm_base ++;
    // idk ++;
    tmp.w = (idk + 3 < kSizeK) ? bgm[bgm_base + 3] : 0;
    // idk -= 3;
    // bgm_base -= 3;
  }
  ((float *)blm)[blm_base] = tmp.x;
  blm_base += J_WGDN;
  ((float *)blm)[blm_base] = tmp.y;
  blm_base += J_WGDN;
  ((float *)blm)[blm_base] = tmp.z;
  blm_base += J_WGDN;
  ((float *)blm)[blm_base] = tmp.w;

  tmp = (0.0f, 0.0f, 0.0f, 0.0f);
  idn += J_WGDN / 2;
  bgm_base += 64 * b_ld; // J_WGDN / 2 = 64
  if (idk < kSizeK && idn < kSizeN) {
    tmp.x = bgm[bgm_base];
    // bgm_base ++;
    // idk ++;
    tmp.y = (idk + 1 < kSizeK) ? bgm[bgm_base + 1] : 0;
    // bgm_base ++;
    // idk ++;
    tmp.z = (idk + 2 < kSizeK) ? bgm[bgm_base + 2] : 0;
    // bgm_base ++;
    // idk ++;
    tmp.w = (idk + 3 < kSizeK) ? bgm[bgm_base + 3] : 0;
    // idk -= 3;
    // bgm_base -= 3;
  }
  blm_base += J_WGDN / 2;
  ((float *)blm)[blm_base] = tmp.w;
  blm_base -= J_WGDN;
  ((float *)blm)[blm_base] = tmp.z;
  blm_base -= J_WGDN;
  ((float *)blm)[blm_base] = tmp.y;
  blm_base -= J_WGDN;
  ((float *)blm)[blm_base] = tmp.x;
}

inline void v2_triangle_a_global_to_local_scalarT(
    const __global float *restrict agm, __local float *alm, const int a_offset,
    const int a_ld, const int kwg, const int mgrid, const int lid,
    const int kSizeM, const int kSizeK, const int is_unit_diagonal_) {
  // Suppose J_WGDK = 16 and J_MDIMCD * J_NDIMCD = 256
  // So that there are 2 * 256 realMDD in alm.
  const int lid_div_4 = lid >> 2;
  const int lid_mod_4 = lid & 3;
  int idm = mgrid * J_WGDM + lid_div_4;
  int idk = kwg + lid_mod_4 * J_VW;
  int agm_base = idk + idm * a_ld + a_offset;
  int alm_base = lid_div_4 + (lid_mod_4 << 2) * J_WGDM;
  __private realMDD tmp = (0.0f, 0.0f, 0.0f, 0.0f);

  if (idk < kSizeK && idm < kSizeM) {
#ifdef _LOWER
    if (idk >= idm) {
      tmp.x = agm[agm_base];
#ifdef _UNIT
      if (idk == idm) {
        tmp.x = 1.0f;
      }
#endif
    }
    // agm_base++;
    idk++;
    if (idk >= idm && idk < kSizeK) {
      tmp.y = agm[agm_base + 1];
#ifdef _UNIT
      if (idk == idm) {
        tmp.y = 1.0f;
      }
#endif
    }
    // agm_base++;
    idk++;
    if (idk >= idm && idk < kSizeK) {
      tmp.z = agm[agm_base + 2];
#ifdef _UNIT
      if (idk == idm) {
        tmp.z = 1.0f;
      }
#endif
    }
    // agm_base++;
    idk++;
    if (idk >= idm && idk < kSizeK) {
      tmp.w = agm[agm_base + 3];
#ifdef _UNIT
      if (idk == idm) {
        tmp.w = 1.0f;
      }
#endif
    }
#else
    if (idk <= idm) {
      tmp.x = agm[agm_base];
#ifdef _UNIT
      if (idk == idm) {
        tmp.x = 1.0f;
      }
#endif
    }
    // agm_base++;
    idk++;
    if (idk <= idm && idk < kSizeK) {
      tmp.y = agm[agm_base + 1];
#ifdef _UNIT
      if (idk == idm) {
        tmp.y = 1.0f;
      }
#endif
    }
    // agm_base++;
    idk++;
    if (idk <= idm && idk < kSizeK) {
      tmp.z = agm[agm_base + 2];
#ifdef _UNIT
      if (idk == idm) {
        tmp.z = 1.0f;
      }
#endif
    }
    // agm_base++;
    idk++;
    if (idk <= idm && idk < kSizeK) {
      tmp.w = agm[agm_base + 3];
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

  alm[alm_base] = tmp.x;
  alm_base += J_WGDM;
  alm[alm_base] = tmp.y;
  alm_base += J_WGDM;
  alm[alm_base] = tmp.z;
  alm_base += J_WGDM;
  alm[alm_base] = tmp.w;

  idm += J_WGDM / 2;
  agm_base += 64 * a_ld; // J_WGDM / 2 = 64
  tmp = (0.0f, 0.0f, 0.0f, 0.0f);
  if (idk < kSizeK && idm < kSizeM) {
#ifdef _LOWER
    if (idk >= idm) {
      tmp.x = agm[agm_base];
#ifdef _UNIT
      if (idk == idm) {
        tmp.x = 1.0f;
      }
#endif
    }
    // agm_base++;
    idk++;
    if (idk >= idm && idk < kSizeK) {
      tmp.y = agm[agm_base + 1];
#ifdef _UNIT
      if (idk == idm) {
        tmp.y = 1.0f;
      }
#endif
    }
    // agm_base++;
    idk++;
    if (idk >= idm && idk < kSizeK) {
      tmp.z = agm[agm_base + 2];
#ifdef _UNIT
      if (idk == idm) {
        tmp.z = 1.0f;
      }
#endif
    }
    // agm_base++;
    idk++;
    if (idk >= idm && idk < kSizeK) {
      tmp.w = agm[agm_base + 3];
#ifdef _UNIT
      if (idk == idm) {
        tmp.w = 1.0f;
      }
#endif
    }
#else
    if (idk <= idm) {
      tmp.x = agm[agm_base];
#ifdef _UNIT
      if (idk == idm) {
        tmp.x = 1.0f;
      }
#endif
    }
    // agm_base++;
    idk++;
    if (idk <= idm && idk < kSizeK) {
      tmp.y = agm[agm_base + 1];
#ifdef _UNIT
      if (idk == idm) {
        tmp.y = 1.0f;
      }
#endif
    }
    // agm_base++;
    idk++;
    if (idk <= idm && idk < kSizeK) {
      tmp.z = agm[agm_base + 2];
#ifdef _UNIT
      if (idk == idm) {
        tmp.z = 1.0f;
      }
#endif
    }
    // agm_base++;
    idk++;
    if (idk <= idm && idk < kSizeK) {
      tmp.w = agm[agm_base + 3];
#ifdef _UNIT
      if (idk == idm) {
        tmp.w = 1.0f;
      }
#endif
    }
#endif
  }
  alm_base += J_WGDM / 2;
  alm[alm_base] = tmp.w;
  alm_base -= J_WGDM;
  alm[alm_base] = tmp.z;
  alm_base -= J_WGDM;
  alm[alm_base] = tmp.y;
  alm_base -= J_WGDM;
  alm[alm_base] = tmp.x;
}

)"