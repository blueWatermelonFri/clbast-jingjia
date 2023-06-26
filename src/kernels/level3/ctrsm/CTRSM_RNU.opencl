#pragma once 


#define CTRSM_RNU_LThreadX 16
#define CTRSM_RNU_LThreadY 16

#define CTRSM_RNU_LBSizeDX 64
#define CTRSM_RNU_LBSizeDY 64

#define KER_DIAG_PHASE_ALIGNED_PACKED_BLOCKED "CTRSM_RNU_Diag_ALIGNED"
#define KER_NDIAG_PHASE_ALIGNED_PACKED_BLOCKED "CTRSM_RNU_Offdiag_ALIGNED"

#define KER_DIAG_PHASE_NORMAL "CTRSM_RNU_Diag_NOT_ALIGNED"
#define KER_NDIAG_PHASE_NORMAL "CTRSM_RNU_Offdiag_NOT_ALIGNED"


static const char *CTRSM_RNU_Source = R"(
#define CGEMM_NT_LThreadX 16
#define CGEMM_NT_LThreadY 16

#define CGEMM_NT_LBSizeDX 64
#define CGEMM_NT_LBSizeDY 64
#define CGEMM_NT_LBSizeDK 16

#if !defined(HOST_ENV)

#define LKBatch (16)
#define V4Offset(m) ((m) / 2)
#define UNPACK(v) (v).x, (v).y, (v).z, (v).w

__kernel void CTRSM_RNU_Offdiag_ALIGNED(const int m, const int n, const int k,
										///////////////////////////////
										__global float4* mat_a, const int lda,	//
										__global float4* mat_x, const int ldx,	//
										__global float4* mat_c, const int ldc,	//
										////////////////////////////////////
										const float alpha_re, const float alpha_im,
										///////////////////////////////////
										const int im_sign_a, const int im_sign_b, const int rhs_load_phase, const int udiag, const int gk)
{
	const float4 ConjAdjust = (float4)(1, im_sign_a, 1, im_sign_b);
	const float4 SignAdjust = (float4)(-1, 1, -1, 1);
	const float4 UDiagVec = (float4)(1, 0, 1, 0);
#define ConjAdjustA ConjAdjust.xyxy
#define ConjAdjustB ConjAdjust.zwzw

	// packed thread id
	const uint4 ThreadID = ((uint4)(get_global_id(0), get_global_id(1), get_local_id(0), get_local_id(1)));
#define TIDGx ThreadID.x
#define TIDGy ThreadID.y
#define TIDLx ThreadID.z
#define TIDLy ThreadID.w

	// packed group id
	const uint4 GroupID = ((uint4)(get_group_id(0), get_group_id(1), 0, 0));
// #define GPIDGx GroupID.x
// #define GPIDGy GroupID.y
#define GPIDGx GroupID.y
#define GPIDGy GroupID.x

	const uint LocalLinearID = TIDLx + TIDLy * 16;

	const uint WarpID = LocalLinearID % 64;
	const uint4 WarpRemap = (uint4)(WarpID % 8, WarpID / 8, LocalLinearID / 64, 0);
#define WIDCxRow WarpRemap.x
#define WIDCyCol WarpRemap.y
#define WIDCGroup WarpRemap.z

	// packed loop index.
	int4 lid = (int4)(0, 0, 0, 0);
#define IdxGm lid.y
#define IdxGn lid.z
#define IdxGk lid.w
#define IdxRk lid.x

	__local float4 loc_ma[4][16][8];
	__local float4 loc_mx[4][16][8];

	float4 reg_rhs[4][2];

	IdxGm = GPIDGx * CGEMM_NT_LBSizeDX;
	IdxGk = gk;
	//////////////////////////////// Offdiag Load RHS ///////////////////////////////////////////////////////
	{
		// independent in row direction, distribute by WIDCGroup
		const int4 rhs_row = (int4)IdxGm + WIDCGroup * 16 + WIDCxRow * 2;
		const int4 rhs_col = (int4)(0, 16, 32, 48) + (int4)(IdxGk + WIDCyCol * 2);
		const int4 rhs_offset = rhs_row + rhs_col * ldc;
		reg_rhs[0][0] = mat_c[V4Offset(rhs_offset.x)];
		reg_rhs[1][0] = mat_c[V4Offset(rhs_offset.y)];
		reg_rhs[2][0] = mat_c[V4Offset(rhs_offset.z)];
		reg_rhs[3][0] = mat_c[V4Offset(rhs_offset.w)];
		reg_rhs[0][1] = mat_c[V4Offset(rhs_offset.x + ldc)];
		reg_rhs[1][1] = mat_c[V4Offset(rhs_offset.y + ldc)];
		reg_rhs[2][1] = mat_c[V4Offset(rhs_offset.z + ldc)];
		reg_rhs[3][1] = mat_c[V4Offset(rhs_offset.w + ldc)];
	}
	///////////////////////////////////// alpha phase /////////////////////////////////////////
	const float4 pac_alpha = (float4)(alpha_re, alpha_im, -alpha_im, alpha_re);
	reg_rhs[0][0] = pac_alpha.xyxy * reg_rhs[0][0].xxzz + pac_alpha.zwzw * reg_rhs[0][0].yyww;
	reg_rhs[1][0] = pac_alpha.xyxy * reg_rhs[1][0].xxzz + pac_alpha.zwzw * reg_rhs[1][0].yyww;
	reg_rhs[2][0] = pac_alpha.xyxy * reg_rhs[2][0].xxzz + pac_alpha.zwzw * reg_rhs[2][0].yyww;
	reg_rhs[3][0] = pac_alpha.xyxy * reg_rhs[3][0].xxzz + pac_alpha.zwzw * reg_rhs[3][0].yyww;
	reg_rhs[0][1] = pac_alpha.xyxy * reg_rhs[0][1].xxzz + pac_alpha.zwzw * reg_rhs[0][1].yyww;
	reg_rhs[1][1] = pac_alpha.xyxy * reg_rhs[1][1].xxzz + pac_alpha.zwzw * reg_rhs[1][1].yyww;
	reg_rhs[2][1] = pac_alpha.xyxy * reg_rhs[2][1].xxzz + pac_alpha.zwzw * reg_rhs[2][1].yyww;
	reg_rhs[3][1] = pac_alpha.xyxy * reg_rhs[3][1].xxzz + pac_alpha.zwzw * reg_rhs[3][1].yyww;
	barrier(CLK_LOCAL_MEM_FENCE);
	////////////////////////////////////// Offdiag Computation /////////////////////////////////////////////////////////
	for (IdxGn = 0; IdxGn < IdxGk; IdxGn += CGEMM_NT_LBSizeDY) {
		for (IdxRk = 0; IdxRk < CGEMM_NT_LBSizeDX; IdxRk += LKBatch) {
			{  // load x
				const int x_row = IdxGm + WIDCGroup * 16 + WIDCxRow * 2;
				const int x_col = IdxGn + IdxRk + WIDCyCol;
				const int x_offset = x_row + x_col * ldc;
				float4 rx0 = mat_c[V4Offset(x_offset + 0 * ldc)];
				float4 rx1 = mat_c[V4Offset(x_offset + 8 * ldc)];
				loc_mx[WIDCGroup][WIDCyCol + 0][WIDCxRow] = rx0;
				loc_mx[WIDCGroup][WIDCyCol + 8][WIDCxRow] = rx1;
			}
			{  // load a
				const int a_row = IdxGn + IdxRk + WIDCxRow * 2;
				const int a_col = IdxGk + WIDCGroup * 16 + WIDCyCol;
				const int a_offset = a_row + a_col * lda;
				float4 ra0 = mat_a[V4Offset(a_offset + 0 * lda)];
				float4 ra1 = mat_a[V4Offset(a_offset + 8 * lda)];
				ra0 = ra0 * ConjAdjust;
				ra1 = ra1 * ConjAdjust;
				float2* dst_la0 = (float2*)(&loc_ma[WIDCGroup][WIDCxRow * 2][V4Offset(0)]);
				dst_la0[WIDCyCol + 0] = ra0.xy;
				dst_la0[WIDCyCol + 16] = ra0.zw;
				float2* dst_la1 = (float2*)(&loc_ma[WIDCGroup][WIDCxRow * 2][V4Offset(8)]);
				dst_la1[WIDCyCol + 0] = ra1.xy;
				dst_la1[WIDCyCol + 16] = ra1.zw;
			}
			barrier(CLK_LOCAL_MEM_FENCE);
			// offdiag computation.
			for (int rk = 0; rk < 16; rk++) {
				const float4 reg_xl = loc_mx[WIDCGroup][rk][WIDCxRow];
				const float4 reg_nxl = reg_xl * SignAdjust.yxyx;	 // ()
				float4 reg_a[4];
				reg_a[0] = loc_ma[0][rk][WIDCyCol];
				reg_a[1] = loc_ma[1][rk][WIDCyCol];
				reg_a[2] = loc_ma[2][rk][WIDCyCol];
				reg_a[3] = loc_ma[3][rk][WIDCyCol];
				reg_rhs[0][0] -= reg_xl.xyzw * reg_a[0].xxxx + reg_nxl.yxwz * reg_a[0].yyyy;
				reg_rhs[0][1] -= reg_xl.xyzw * reg_a[0].zzzz + reg_nxl.yxwz * reg_a[0].wwww;
				reg_rhs[1][0] -= reg_xl.xyzw * reg_a[1].xxxx + reg_nxl.yxwz * reg_a[1].yyyy;
				reg_rhs[1][1] -= reg_xl.xyzw * reg_a[1].zzzz + reg_nxl.yxwz * reg_a[1].wwww;
				reg_rhs[2][0] -= reg_xl.xyzw * reg_a[2].xxxx + reg_nxl.yxwz * reg_a[2].yyyy;
				reg_rhs[2][1] -= reg_xl.xyzw * reg_a[2].zzzz + reg_nxl.yxwz * reg_a[2].wwww;
				reg_rhs[3][0] -= reg_xl.xyzw * reg_a[3].xxxx + reg_nxl.yxwz * reg_a[3].yyyy;
				reg_rhs[3][1] -= reg_xl.xyzw * reg_a[3].zzzz + reg_nxl.yxwz * reg_a[3].wwww;
			}
			barrier(CLK_LOCAL_MEM_FENCE);
		}
	}
	////////////////////////////////// Offdiag Write RHS ///////////////////////////////////////////////////////
	{
		const int4 rhs_row = (int4)IdxGm + WIDCGroup * 16 + WIDCxRow * 2;
		const int4 rhs_col = (int4)(0, 16, 32, 48) + (int4)(IdxGk + WIDCyCol * 2);
		const int4 rhs_offset = rhs_row + rhs_col * ldc;
		mat_c[V4Offset(rhs_offset.x)] = reg_rhs[0][0];
		mat_c[V4Offset(rhs_offset.y)] = reg_rhs[1][0];
		mat_c[V4Offset(rhs_offset.z)] = reg_rhs[2][0];
		mat_c[V4Offset(rhs_offset.w)] = reg_rhs[3][0];
		mat_c[V4Offset(rhs_offset.x + ldc)] = reg_rhs[0][1];
		mat_c[V4Offset(rhs_offset.y + ldc)] = reg_rhs[1][1];
		mat_c[V4Offset(rhs_offset.z + ldc)] = reg_rhs[2][1];
		mat_c[V4Offset(rhs_offset.w + ldc)] = reg_rhs[3][1];
	}
	///////////////////////////////////////////////////////////////////////////////////////////////
#undef TIDGx
#undef TIDGy
#undef TIDLx
#undef TIDLy
#undef WIDCxRow
#undef WIDCyCol
#undef WIDCGroup
#undef GPIDGx
#undef GPIDGy
#undef IdxGm
#undef IdxGn
#undef IdxGk
#undef IdxRk
}

__kernel void CTRSM_RNU_Diag_ALIGNED(const int m, const int n, const int k,
									 ///////////////////////////////
									 __global float4* mat_a, const int lda,	 //
									 __global float4* mat_x, const int ldx,	 //
									 __global float4* mat_c, const int ldc,	 //
									 ////////////////////////////////////
									 const float alpha_re, const float alpha_im,
									 ///////////////////////////////////
									 const int im_sign_a, const int im_sign_b, const int rhs_load_phase, const int udiag, const int gk)
{
	const float4 ConjAdjust = (float4)(1, im_sign_a, 1, im_sign_b);
	const float4 SignAdjust = (float4)(-1, 1, -1, 1);
	const float4 UDiagVec = (float4)(1, 0, 1, 0);
#define ConjAdjustA ConjAdjust.xyxy
#define ConjAdjustB ConjAdjust.zwzw

	// packed thread id
	const uint4 ThreadID = ((uint4)(get_global_id(0), get_global_id(1), get_local_id(0), get_local_id(1)));
#define TIDGx ThreadID.x
#define TIDGy ThreadID.y
#define TIDLx ThreadID.z
#define TIDLy ThreadID.w

	// packed group id
	const uint4 GroupID = ((uint4)(get_group_id(0), get_group_id(1), 0, 0));
// #define GPIDGx GroupID.x
// #define GPIDGy GroupID.y
#define GPIDGx GroupID.y
#define GPIDGy GroupID.x

	const uint LocalLinearID = TIDLx + TIDLy * 16;

	const uint WarpID = LocalLinearID % 64;
	const uint4 WarpRemap = (uint4)(WarpID % 8, WarpID / 8, LocalLinearID / 64, 0);
#define WIDCxRow WarpRemap.x
#define WIDCyCol WarpRemap.y
#define WIDCGroup WarpRemap.z

	// packed loop index.
	int4 lid = (int4)(0, 0, 0, 0);
#define IdxGm lid.y
#define IdxGn lid.z
#define IdxGk lid.w
#define IdxRk lid.x

	__local float4 loc_ma[4][16][8];
	__local float4 loc_mx[4][16][8];

	IdxGm = GPIDGx * CGEMM_NT_LBSizeDX;
	IdxGk = gk;
	IdxGn = gk;

	float4 reg_rhs[4][2];
	reg_rhs[0][0] = (float4)(0, 0, 0, 0);
	reg_rhs[0][1] = (float4)(0, 0, 0, 0);
	reg_rhs[1][0] = (float4)(0, 0, 0, 0);
	reg_rhs[1][1] = (float4)(0, 0, 0, 0);
	reg_rhs[2][0] = (float4)(0, 0, 0, 0);
	reg_rhs[2][1] = (float4)(0, 0, 0, 0);
	reg_rhs[3][0] = (float4)(0, 0, 0, 0);
	reg_rhs[3][1] = (float4)(0, 0, 0, 0);

	const int nblock_count = (k + CGEMM_NT_LBSizeDY - 1) / CGEMM_NT_LBSizeDY;
	////////////////////////////////// DiAG RHS READ /////////////////////////////////////////////////////
	{
		// independent in row direction, distribute by WIDCGroup
		const int4 rhs_row = (int4)IdxGm + WIDCGroup * 16 + WIDCxRow * 2;
		const int4 rhs_col = (int4)(0, 16, 32, 48) + (int4)(IdxGk + WIDCyCol * 2);
		const int4 rhs_offset = rhs_row + rhs_col * ldc;
		reg_rhs[0][0] = mat_c[V4Offset(rhs_offset.x)];
		reg_rhs[1][0] = mat_c[V4Offset(rhs_offset.y)];
		reg_rhs[2][0] = mat_c[V4Offset(rhs_offset.z)];
		reg_rhs[3][0] = mat_c[V4Offset(rhs_offset.w)];
		reg_rhs[0][1] = mat_c[V4Offset(rhs_offset.x + ldc)];
		reg_rhs[1][1] = mat_c[V4Offset(rhs_offset.y + ldc)];
		reg_rhs[2][1] = mat_c[V4Offset(rhs_offset.z + ldc)];
		reg_rhs[3][1] = mat_c[V4Offset(rhs_offset.w + ldc)];
	}

#define LoadDiagMatA(kpart)                                                                           \
	{                                                                                                 \
		IdxRk = kpart * LKBatch;                                                                      \
		const int a_row = IdxGk + IdxRk + WIDCxRow * 2;                                               \
		const int a_col = IdxGn + WIDCGroup * 16 + WIDCyCol;                                          \
		const int a_offset = a_row + a_col * lda;                                                     \
		float4 ra0 = mat_a[V4Offset(a_offset + 0 * lda)];                                             \
		float4 ra1 = mat_a[V4Offset(a_offset + 8 * lda)];                                             \
		ra0 = ra0 * ConjAdjust;                                                                       \
		ra1 = ra1 * ConjAdjust;                                                                       \
		const int4 xarow = (int4)(0, 1, 0, 1) + a_row;                                                \
		const int4 xacol = (int4)(0, 0, 8, 8) + a_col;                                                \
		const int4 is_upper = (xarow <= xacol);                                                       \
		ra0 = select((float4)(0, 0, 0, 0), ra0, is_upper.xxyy);                                       \
		ra1 = select((float4)(0, 0, 0, 0), ra1, is_upper.zzww);                                       \
		const int4 is_diag = (xarow == xacol);                                                        \
		const int4 is_outside = (xarow >= (n)) || (xacol >= (n));                                     \
		const int4 is_udiag = is_diag && ((int4)(udiag) || is_outside);                               \
		ra0 = select(ra0, UDiagVec, is_udiag.xxyy);                                                   \
		ra1 = select(ra1, UDiagVec, is_udiag.zzww);                                                   \
		const float4 re_part = (float4)(ra0.x, ra0.z, ra1.x, ra1.z);                                  \
		const float4 im_part = (float4)(ra0.y, ra0.w, ra1.y, ra1.w);                                  \
		float4 recip_square_modulus = (re_part * re_part + im_part * im_part);                        \
		recip_square_modulus = 1.0 / recip_square_modulus;                                            \
		recip_square_modulus = select((float4)(1, 1, 1, 1), recip_square_modulus.xyzw, is_diag.xyzw); \
		const float4 recip_sign0 = select(SignAdjust.yyyy, SignAdjust.yxyx, is_diag.xxyy);            \
		const float4 recip_sign1 = select(SignAdjust.yyyy, SignAdjust.yxyx, is_diag.zzww);            \
		ra0 = recip_square_modulus.xxyy * recip_sign0 * ra0;                                          \
		ra1 = recip_square_modulus.zzww * recip_sign1 * ra1;                                          \
		float2* dst_la0 = (float2*)(&loc_ma[WIDCGroup][WIDCxRow * 2][V4Offset(0)]);                   \
		dst_la0[WIDCyCol + 0] = ra0.xy;                                                               \
		dst_la0[WIDCyCol + 16] = ra0.zw;                                                              \
		float2* dst_la1 = (float2*)(&loc_ma[WIDCGroup][WIDCxRow * 2][V4Offset(8)]);                   \
		dst_la1[WIDCyCol + 0] = ra1.xy;                                                               \
		dst_la1[WIDCyCol + 16] = ra1.zw;                                                              \
		barrier(CLK_LOCAL_MEM_FENCE);                                                                 \
	}

#define SolveForDiag(kpart)                                                                                         \
	{                                                                                                               \
		for (int wbr = 0; wbr < 8; wbr++) {                                                                         \
			const float4 reg_da0 = loc_ma[kpart][wbr * 2 + 0][WIDCyCol];                                            \
			const float4 reg_da1 = loc_ma[kpart][wbr * 2 + 1][WIDCyCol];                                            \
			const float4 reg_na0 = reg_da0.yyww * SignAdjust;                                                       \
			const float4 reg_na1 = reg_da1.yyww * SignAdjust;                                                       \
			if (WIDCyCol == wbr) {                                                                                  \
				reg_rhs[kpart][0] = reg_da0.xxxx * reg_rhs[kpart][0].xyzw + reg_na0.xyxy * reg_rhs[kpart][0].yxwz;  \
				reg_rhs[kpart][1] -= reg_da0.zzzz * reg_rhs[kpart][0].xyzw + reg_na0.zwzw * reg_rhs[kpart][0].yxwz; \
				reg_rhs[kpart][1] = reg_da1.zzzz * reg_rhs[kpart][1].xyzw + reg_na1.zwzw * reg_rhs[kpart][1].yxwz;  \
				loc_mx[WIDCGroup][wbr * 2 + 0][WIDCxRow] = reg_rhs[kpart][0];                                       \
				loc_mx[WIDCGroup][wbr * 2 + 1][WIDCxRow] = reg_rhs[kpart][1];                                       \
			}                                                                                                       \
			barrier(CLK_LOCAL_MEM_FENCE);                                                                           \
			if (WIDCyCol > wbr) {                                                                                   \
				const float4 x0 = loc_mx[WIDCGroup][wbr * 2 + 0][WIDCxRow];                                         \
				const float4 x1 = loc_mx[WIDCGroup][wbr * 2 + 1][WIDCxRow];                                         \
				reg_rhs[kpart][0] -= reg_da0.xxxx * x0.xyzw + reg_na0.xyxy * x0.yxwz;                               \
				reg_rhs[kpart][0] -= reg_da1.xxxx * x1.xyzw + reg_na1.xyxy * x1.yxwz;                               \
				reg_rhs[kpart][1] -= reg_da0.zzzz * x0.xyzw + reg_na0.zwzw * x0.yxwz;                               \
				reg_rhs[kpart][1] -= reg_da1.zzzz * x1.xyzw + reg_na1.zwzw * x1.yxwz;                               \
			}                                                                                                       \
			barrier(CLK_LOCAL_MEM_FENCE);                                                                           \
		}                                                                                                           \
		barrier(CLK_LOCAL_MEM_FENCE);                                                                               \
	}

#define UpdateOffDiag0()                                                                 \
	{                                                                                    \
		for (int rk = 0; rk < 16; rk++) {                                                \
			const float4 reg_xl = loc_mx[WIDCGroup][rk][WIDCxRow];                       \
			const float4 reg_nxl = reg_xl * SignAdjust.yxyx;                             \
			float4 reg_a[3];                                                             \
			reg_a[0] = loc_ma[1][rk][WIDCyCol];                                          \
			reg_a[1] = loc_ma[2][rk][WIDCyCol];                                          \
			reg_a[2] = loc_ma[3][rk][WIDCyCol];                                          \
			reg_rhs[1][0] -= reg_xl.xyzw * reg_a[0].xxxx + reg_nxl.yxwz * reg_a[0].yyyy; \
			reg_rhs[1][1] -= reg_xl.xyzw * reg_a[0].zzzz + reg_nxl.yxwz * reg_a[0].wwww; \
			reg_rhs[2][0] -= reg_xl.xyzw * reg_a[1].xxxx + reg_nxl.yxwz * reg_a[1].yyyy; \
			reg_rhs[2][1] -= reg_xl.xyzw * reg_a[1].zzzz + reg_nxl.yxwz * reg_a[1].wwww; \
			reg_rhs[3][0] -= reg_xl.xyzw * reg_a[2].xxxx + reg_nxl.yxwz * reg_a[2].yyyy; \
			reg_rhs[3][1] -= reg_xl.xyzw * reg_a[2].zzzz + reg_nxl.yxwz * reg_a[2].wwww; \
		}                                                                                \
	}

#define UpdateOffDiag1()                                                                 \
	{                                                                                    \
		for (int rk = 0; rk < 16; rk++) {                                                \
			const float4 reg_xl = loc_mx[WIDCGroup][rk][WIDCxRow];                       \
			const float4 reg_nxl = reg_xl * SignAdjust.yxyx;                             \
			float4 reg_a[2];                                                             \
			reg_a[0] = loc_ma[2][rk][WIDCyCol];                                          \
			reg_a[1] = loc_ma[3][rk][WIDCyCol];                                          \
			reg_rhs[2][0] -= reg_xl.xyzw * reg_a[0].xxxx + reg_nxl.yxwz * reg_a[0].yyyy; \
			reg_rhs[2][1] -= reg_xl.xyzw * reg_a[0].zzzz + reg_nxl.yxwz * reg_a[0].wwww; \
			reg_rhs[3][0] -= reg_xl.xyzw * reg_a[1].xxxx + reg_nxl.yxwz * reg_a[1].yyyy; \
			reg_rhs[3][1] -= reg_xl.xyzw * reg_a[1].zzzz + reg_nxl.yxwz * reg_a[1].wwww; \
		}                                                                                \
	}

#define UpdateOffDiag2()                                                                 \
	{                                                                                    \
		for (int rk = 0; rk < 16; rk++) {                                                \
			const float4 reg_xl = loc_mx[WIDCGroup][rk][WIDCxRow];                       \
			const float4 reg_nxl = reg_xl * SignAdjust.yxyx;                             \
			float4 reg_a[1];                                                             \
			reg_a[0] = loc_ma[3][rk][WIDCyCol];                                          \
			reg_rhs[3][0] -= reg_xl.xyzw * reg_a[0].xxxx + reg_nxl.yxwz * reg_a[0].yyyy; \
			reg_rhs[3][1] -= reg_xl.xyzw * reg_a[0].zzzz + reg_nxl.yxwz * reg_a[0].wwww; \
		}                                                                                \
	}
	/////////////////////////////////////////////////////////////////////////////////////////////////////////

	{
		LoadDiagMatA(0);
		SolveForDiag(0);
		UpdateOffDiag0();
		//
		LoadDiagMatA(1);
		SolveForDiag(1);
		UpdateOffDiag1();
		//
		LoadDiagMatA(2);
		SolveForDiag(2);
		UpdateOffDiag2();
		//
		LoadDiagMatA(3);
		SolveForDiag(3);
	}
#undef LoadDiagMatA
#undef SolveForDiag
#undef UpdateOffDiag0
#undef UpdateOffDiag1
#undef UpdateOffDiag2
	////////////////////////////////// DIAG RHS WRITE ///////////////////////////////////////////////////////
	{
		const int4 rhs_row = (int4)IdxGm + WIDCGroup * 16 + WIDCxRow * 2;
		const int4 rhs_col = (int4)(0, 16, 32, 48) + (int4)(IdxGk + WIDCyCol * 2);
		const int4 rhs_offset = rhs_row + rhs_col * ldc;
		mat_c[V4Offset(rhs_offset.x)] = reg_rhs[0][0];
		mat_c[V4Offset(rhs_offset.y)] = reg_rhs[1][0];
		mat_c[V4Offset(rhs_offset.z)] = reg_rhs[2][0];
		mat_c[V4Offset(rhs_offset.w)] = reg_rhs[3][0];
		mat_c[V4Offset(rhs_offset.x + ldc)] = reg_rhs[0][1];
		mat_c[V4Offset(rhs_offset.y + ldc)] = reg_rhs[1][1];
		mat_c[V4Offset(rhs_offset.z + ldc)] = reg_rhs[2][1];
		mat_c[V4Offset(rhs_offset.w + ldc)] = reg_rhs[3][1];
	}
	///////////////////////////////////////////////////////////////////////////////////////////////
#undef TIDGx
#undef TIDGy
#undef TIDLx
#undef TIDLy
#undef WIDCxRow
#undef WIDCyCol
#undef WIDCGroup
#undef GPIDGx
#undef GPIDGy
#undef IdxGm
#undef IdxGn
#undef IdxGk
#undef IdxRk
}

__kernel void CTRSM_RNU_Offdiag_NOT_ALIGNED(const int m, const int n, const int k,
											///////////////////////////////
											__global float4* mat_a, const int lda,	//
											__global float4* mat_x, const int ldx,	//
											__global float4* mat_c, const int ldc,	//
											////////////////////////////////////
											const float alpha_re, const float alpha_im,
											///////////////////////////////////
											const int im_sign_a, const int im_sign_b, const int rhs_load_phase, const int udiag, const int gk)
{
	const float4 ConjAdjust = (float4)(1, im_sign_a, 1, im_sign_b);
	const float4 SignAdjust = (float4)(-1, 1, -1, 1);
	const float4 UDiagVec = (float4)(1, 0, 1, 0);
#define ConjAdjustA ConjAdjust.xyxy
#define ConjAdjustB ConjAdjust.zwzw

	// packed thread id
	const uint4 ThreadID = ((uint4)(get_global_id(0), get_global_id(1), get_local_id(0), get_local_id(1)));
#define TIDGx ThreadID.x
#define TIDGy ThreadID.y
#define TIDLx ThreadID.z
#define TIDLy ThreadID.w

	// packed group id
	const uint4 GroupID = ((uint4)(get_group_id(0), get_group_id(1), 0, 0));
// #define GPIDGx GroupID.x
// #define GPIDGy GroupID.y
#define GPIDGx GroupID.y
#define GPIDGy GroupID.x

	const uint LocalLinearID = TIDLx + TIDLy * 16;

	const uint WarpID = LocalLinearID % 64;
	const uint4 WarpRemap = (uint4)(WarpID % 8, WarpID / 8, LocalLinearID / 64, 0);
#define WIDCxRow WarpRemap.x
#define WIDCyCol WarpRemap.y
#define WIDCGroup WarpRemap.z

	// packed loop index.
	int4 lid = (int4)(0, 0, 0, 0);
#define IdxGm lid.y
#define IdxGn lid.z
#define IdxGk lid.w
#define IdxRk lid.x

	__local float4 loc_ma[4][16][8];
	__local float4 loc_mx[4][16][8];

	float4 reg_rhs[4][2];

	IdxGm = GPIDGx * CGEMM_NT_LBSizeDX;
	IdxGk = gk;

	//////////////////////////// OffDiag Read RHS (Unaligned) ///////////////////////////////////////
	{
#define LoadMatRhs(xmpart)                                             \
	{                                                                  \
		const int rhs_row = IdxGm + WIDCGroup * 16 + WIDCxRow * 2;     \
		const int rhs_col = IdxGk + WIDCyCol * 2;                      \
		const int4 xbrow = rhs_row + (int4)(0, 1, 0, 1);               \
		const int4 xbcol = rhs_col + (xmpart)*16 + (int4)(0, 0, 1, 1); \
		const int4 xbload_flag = (xbrow < (m)) && (xbcol < (n));       \
		const int4 xboffset = xbrow + xbcol * ldc;                     \
		float2* src_b = (float2*)(mat_c);                              \
		if (xbload_flag.x) reg_rhs[xmpart][0].xy = src_b[xboffset.x];  \
		if (xbload_flag.y) reg_rhs[xmpart][0].zw = src_b[xboffset.y];  \
		if (xbload_flag.z) reg_rhs[xmpart][1].xy = src_b[xboffset.z];  \
		if (xbload_flag.w) reg_rhs[xmpart][1].zw = src_b[xboffset.w];  \
	}
		LoadMatRhs(0);
		LoadMatRhs(1);
		LoadMatRhs(2);
		LoadMatRhs(3);
#undef LoadMatRhs
	}
	///////////////////////////////////// alpha phase /////////////////////////////////////////
	const float4 pac_alpha = (float4)(alpha_re, alpha_im, -alpha_im, alpha_re);
	reg_rhs[0][0] = pac_alpha.xyxy * reg_rhs[0][0].xxzz + pac_alpha.zwzw * reg_rhs[0][0].yyww;
	reg_rhs[1][0] = pac_alpha.xyxy * reg_rhs[1][0].xxzz + pac_alpha.zwzw * reg_rhs[1][0].yyww;
	reg_rhs[2][0] = pac_alpha.xyxy * reg_rhs[2][0].xxzz + pac_alpha.zwzw * reg_rhs[2][0].yyww;
	reg_rhs[3][0] = pac_alpha.xyxy * reg_rhs[3][0].xxzz + pac_alpha.zwzw * reg_rhs[3][0].yyww;
	reg_rhs[0][1] = pac_alpha.xyxy * reg_rhs[0][1].xxzz + pac_alpha.zwzw * reg_rhs[0][1].yyww;
	reg_rhs[1][1] = pac_alpha.xyxy * reg_rhs[1][1].xxzz + pac_alpha.zwzw * reg_rhs[1][1].yyww;
	reg_rhs[2][1] = pac_alpha.xyxy * reg_rhs[2][1].xxzz + pac_alpha.zwzw * reg_rhs[2][1].yyww;
	reg_rhs[3][1] = pac_alpha.xyxy * reg_rhs[3][1].xxzz + pac_alpha.zwzw * reg_rhs[3][1].yyww;
	barrier(CLK_LOCAL_MEM_FENCE);
	////////////////////////////////////// Offdiag Computation (Unalgned) /////////////////////////////////////////////////////////
	for (IdxGn = 0; IdxGn < IdxGk; IdxGn += CGEMM_NT_LBSizeDY) {
		for (IdxRk = 0; IdxRk < CGEMM_NT_LBSizeDX; IdxRk += LKBatch) {
			{  // load x unaligned
				const int x_row = IdxGm + WIDCGroup * 16 + WIDCxRow;
				const int x_col = IdxGn + IdxRk + WIDCyCol;
				const int4 xxrow = (int4)(0, 8, 0, 8) + x_row;
				const int4 xxcol = (int4)(0, 0, 8, 8) + x_col;
				const int4 xxoffset = xxrow + xxcol * ldc;
				const int4 xxload_flag = (xxrow < (m) && xxcol < (n));
				float4 rx0 = (float4)(0, 0, 0, 0);
				float4 rx1 = (float4)(0, 0, 0, 0);
				float2* src_x = (float2*)(mat_c);
				if (xxload_flag.x) rx0.xy = src_x[xxoffset.x];
				if (xxload_flag.y) rx0.zw = src_x[xxoffset.y];
				if (xxload_flag.z) rx1.xy = src_x[xxoffset.z];
				if (xxload_flag.w) rx1.zw = src_x[xxoffset.w];
				float2* dst_lx0 = (float2*)(&loc_mx[WIDCGroup][WIDCyCol + 0][V4Offset(0)]);
				dst_lx0[WIDCxRow + 0] = rx0.xy;
				dst_lx0[WIDCxRow + 8] = rx0.zw;
				float2* dst_lx1 = (float2*)(&loc_mx[WIDCGroup][WIDCyCol + 8][V4Offset(0)]);
				dst_lx1[WIDCxRow + 0] = rx1.xy;
				dst_lx1[WIDCxRow + 8] = rx1.zw;
			}
			{  // load a unaligned
				const int a_row = (IdxGn + IdxRk) + WIDCxRow;
				const int a_col = (IdxGk + WIDCGroup * 16) + WIDCyCol;
				const int4 xarow = (int4)(0, 8, 0, 8) + a_row;
				const int4 xacol = (int4)(0, 0, 8, 8) + a_col;
				const int4 xaoffset = xarow + xacol * lda;
				const int4 xaload_flag = (xarow < (n)) && (xacol < (n));
				float2* src_a = (float2*)(mat_a);
				float4 ra0 = (float4)(0, 0, 0, 0);
				float4 ra1 = (float4)(0, 0, 0, 0);
				if (xaload_flag.x) ra0.xy = src_a[xaoffset.x];
				if (xaload_flag.y) ra0.zw = src_a[xaoffset.y];
				if (xaload_flag.z) ra1.xy = src_a[xaoffset.z];
				if (xaload_flag.w) ra1.zw = src_a[xaoffset.w];
				float2* dst_la0 = (float2*)(&loc_ma[WIDCGroup][WIDCxRow + 0][V4Offset(0)]);
				dst_la0[WIDCyCol + 0] = ra0.xy;
				dst_la0[WIDCyCol + 8] = ra1.xy;
				float2* dst_la1 = (float2*)(&loc_ma[WIDCGroup][WIDCxRow + 8][V4Offset(0)]);
				dst_la1[WIDCyCol + 0] = ra0.zw;
				dst_la1[WIDCyCol + 8] = ra1.zw;
			}
			barrier(CLK_LOCAL_MEM_FENCE);
			// offdiag computation.
			for (int rk = 0; rk < 16; rk++) {
				const float4 reg_xl = loc_mx[WIDCGroup][rk][WIDCxRow];
				const float4 reg_nxl = reg_xl * SignAdjust.yxyx;	 // ()
				float4 reg_a[4];
				reg_a[0] = loc_ma[0][rk][WIDCyCol];
				reg_a[1] = loc_ma[1][rk][WIDCyCol];
				reg_a[2] = loc_ma[2][rk][WIDCyCol];
				reg_a[3] = loc_ma[3][rk][WIDCyCol];
				reg_rhs[0][0] -= reg_xl.xyzw * reg_a[0].xxxx + reg_nxl.yxwz * reg_a[0].yyyy;
				reg_rhs[0][1] -= reg_xl.xyzw * reg_a[0].zzzz + reg_nxl.yxwz * reg_a[0].wwww;
				reg_rhs[1][0] -= reg_xl.xyzw * reg_a[1].xxxx + reg_nxl.yxwz * reg_a[1].yyyy;
				reg_rhs[1][1] -= reg_xl.xyzw * reg_a[1].zzzz + reg_nxl.yxwz * reg_a[1].wwww;
				reg_rhs[2][0] -= reg_xl.xyzw * reg_a[2].xxxx + reg_nxl.yxwz * reg_a[2].yyyy;
				reg_rhs[2][1] -= reg_xl.xyzw * reg_a[2].zzzz + reg_nxl.yxwz * reg_a[2].wwww;
				reg_rhs[3][0] -= reg_xl.xyzw * reg_a[3].xxxx + reg_nxl.yxwz * reg_a[3].yyyy;
				reg_rhs[3][1] -= reg_xl.xyzw * reg_a[3].zzzz + reg_nxl.yxwz * reg_a[3].wwww;
			}
			barrier(CLK_LOCAL_MEM_FENCE);
		}
	}
	////////////////////////////////// Offdiag Write RHS (Unaligned) ///////////////////////////////////////////////////////
	{
#define StoreMatRhs(xmpart)                                            \
	{                                                                  \
		const int rhs_row = IdxGm + WIDCGroup * 16 + WIDCxRow * 2;     \
		const int rhs_col = IdxGk + WIDCyCol * 2;                      \
		const int4 xbrow = rhs_row + (int4)(0, 1, 0, 1);               \
		const int4 xbcol = rhs_col + (xmpart)*16 + (int4)(0, 0, 1, 1); \
		const int4 xbload_flag = (xbrow < (m)) && (xbcol < (n));       \
		const int4 xboffset = xbrow + xbcol * ldc;                     \
		float2* src_b = (float2*)(mat_c);                              \
		if (xbload_flag.x) src_b[xboffset.x] = reg_rhs[xmpart][0].xy;  \
		if (xbload_flag.y) src_b[xboffset.y] = reg_rhs[xmpart][0].zw;  \
		if (xbload_flag.z) src_b[xboffset.z] = reg_rhs[xmpart][1].xy;  \
		if (xbload_flag.w) src_b[xboffset.w] = reg_rhs[xmpart][1].zw;  \
	}
		StoreMatRhs(0);
		StoreMatRhs(1);
		StoreMatRhs(2);
		StoreMatRhs(3);
#undef StoreMatRhs
	}
	///////////////////////////////////////////////////////////////////////////////////////////////
#undef TIDGx
#undef TIDGy
#undef TIDLx
#undef TIDLy
#undef WIDCxRow
#undef WIDCyCol
#undef WIDCGroup
#undef GPIDGx
#undef GPIDGy
#undef IdxGm
#undef IdxGn
#undef IdxGk
#undef IdxRk
}

__kernel void CTRSM_RNU_Diag_NOT_ALIGNED(const int m, const int n, const int k,
										 ///////////////////////////////
										 __global float4* mat_a, const int lda,	 //
										 __global float4* mat_x, const int ldx,	 //
										 __global float4* mat_c, const int ldc,	 //
										 ////////////////////////////////////
										 const float alpha_re, const float alpha_im,
										 ///////////////////////////////////
										 const int im_sign_a, const int im_sign_b, const int rhs_load_phase, const int udiag, const int gk)
{
	const float4 ConjAdjust = (float4)(1, im_sign_a, 1, im_sign_b);
	const float4 SignAdjust = (float4)(-1, 1, -1, 1);
	const float4 UDiagVec = (float4)(1, 0, 1, 0);
#define ConjAdjustA ConjAdjust.xyxy
#define ConjAdjustB ConjAdjust.zwzw

	// packed thread id
	const uint4 ThreadID = ((uint4)(get_global_id(0), get_global_id(1), get_local_id(0), get_local_id(1)));
#define TIDGx ThreadID.x
#define TIDGy ThreadID.y
#define TIDLx ThreadID.z
#define TIDLy ThreadID.w

	// packed group id
	const uint4 GroupID = ((uint4)(get_group_id(0), get_group_id(1), 0, 0));
// #define GPIDGx GroupID.x
// #define GPIDGy GroupID.y
#define GPIDGx GroupID.y
#define GPIDGy GroupID.x

	const uint LocalLinearID = TIDLx + TIDLy * 16;

	const uint WarpID = LocalLinearID % 64;
	const uint4 WarpRemap = (uint4)(WarpID % 8, WarpID / 8, LocalLinearID / 64, 0);
#define WIDCxRow WarpRemap.x
#define WIDCyCol WarpRemap.y
#define WIDCGroup WarpRemap.z

	// packed loop index.
	int4 lid = (int4)(0, 0, 0, 0);
#define IdxGm lid.y
#define IdxGn lid.z
#define IdxGk lid.w
#define IdxRk lid.x

	__local float4 loc_ma[4][16][8];
	__local float4 loc_mx[4][16][8];

	IdxGm = GPIDGx * CGEMM_NT_LBSizeDX;
	IdxGk = gk;
	IdxGn = gk;

	float4 reg_rhs[4][2];
	reg_rhs[0][0] = (float4)(0, 0, 0, 0);
	reg_rhs[0][1] = (float4)(0, 0, 0, 0);
	reg_rhs[1][0] = (float4)(0, 0, 0, 0);
	reg_rhs[1][1] = (float4)(0, 0, 0, 0);
	reg_rhs[2][0] = (float4)(0, 0, 0, 0);
	reg_rhs[2][1] = (float4)(0, 0, 0, 0);
	reg_rhs[3][0] = (float4)(0, 0, 0, 0);
	reg_rhs[3][1] = (float4)(0, 0, 0, 0);

	//////////////////////////// Diag Read RHS (Unaligned) ///////////////////////////////////////
	{
#define LoadMatRhs(xmpart)                                             \
	{                                                                  \
		const int rhs_row = IdxGm + WIDCGroup * 16 + WIDCxRow * 2;     \
		const int rhs_col = IdxGk + WIDCyCol * 2;                      \
		const int4 xbrow = rhs_row + (int4)(0, 1, 0, 1);               \
		const int4 xbcol = rhs_col + (xmpart)*16 + (int4)(0, 0, 1, 1); \
		const int4 xbload_flag = (xbrow < (m)) && (xbcol < (n));       \
		const int4 xboffset = xbrow + xbcol * ldc;                     \
		float2* src_b = (float2*)(mat_c);                              \
		if (xbload_flag.x) reg_rhs[xmpart][0].xy = src_b[xboffset.x];  \
		if (xbload_flag.y) reg_rhs[xmpart][0].zw = src_b[xboffset.y];  \
		if (xbload_flag.z) reg_rhs[xmpart][1].xy = src_b[xboffset.z];  \
		if (xbload_flag.w) reg_rhs[xmpart][1].zw = src_b[xboffset.w];  \
	}
		LoadMatRhs(0);
		LoadMatRhs(1);
		LoadMatRhs(2);
		LoadMatRhs(3);
#undef LoadMatRhs
	}

	////////////////////////////////////// Diag Block (Unaligned) ///////////////////////////////////////////

#define LoadDiagMatA(kpart)                                                                               \
	{                                                                                                     \
		IdxRk = kpart * LKBatch;                                                                          \
		float4 ra0 = (float4)(0, 0, 0, 0);                                                                \
		float4 ra1 = (float4)(0, 0, 0, 0);                                                                \
		const int a_row = IdxGk + IdxRk + WIDCxRow;                                                       \
		const int a_col = IdxGn + WIDCGroup * 16 + WIDCyCol;                                              \
		const int4 xarow = (int4)(0, 8, 0, 8) + a_row;                                                    \
		const int4 xacol = (int4)(0, 0, 8, 8) + a_col;                                                    \
		const int4 xaload_flag = (xarow < (n)) && (xacol < (n));                                          \
		const int4 xaoffset = xarow + xacol * lda;                                                        \
		float2* src_a = (float2*)(mat_a);                                                                 \
		if (xaload_flag.x) ra0.xy = src_a[xaoffset.x];                                                    \
		if (xaload_flag.y) ra0.zw = src_a[xaoffset.y];                                                    \
		if (xaload_flag.z) ra1.xy = src_a[xaoffset.z];                                                    \
		if (xaload_flag.w) ra1.zw = src_a[xaoffset.w];                                                    \
		{                                                                                                 \
			const int4 is_upper = (xarow <= xacol);                                                       \
			ra0 = ra0 * ConjAdjust;                                                                       \
			ra1 = ra1 * ConjAdjust;                                                                       \
			ra0 = select((float4)(0, 0, 0, 0), ra0, is_upper.xxyy);                                       \
			ra1 = select((float4)(0, 0, 0, 0), ra1, is_upper.zzww);                                       \
			const int4 is_diag = (xarow == xacol);                                                        \
			const int4 is_outside = (xarow >= (n)) || (xacol >= (n));                                     \
			const int4 is_udiag = is_diag && ((int4)(udiag) || is_outside);                               \
			ra0 = select(ra0, UDiagVec, is_udiag.xxyy);                                                   \
			ra1 = select(ra1, UDiagVec, is_udiag.zzww);                                                   \
			const float4 re_part = (float4)(ra0.x, ra0.z, ra1.x, ra1.z);                                  \
			const float4 im_part = (float4)(ra0.y, ra0.w, ra1.y, ra1.w);                                  \
			float4 recip_square_modulus = (re_part * re_part + im_part * im_part);                        \
			recip_square_modulus = 1.0 / recip_square_modulus;                                            \
			recip_square_modulus = select((float4)(1, 1, 1, 1), recip_square_modulus.xyzw, is_diag.xyzw); \
			const float4 recip_sign0 = select(SignAdjust.yyyy, SignAdjust.yxyx, is_diag.xxyy);            \
			const float4 recip_sign1 = select(SignAdjust.yyyy, SignAdjust.yxyx, is_diag.zzww);            \
			ra0 = recip_square_modulus.xxyy * recip_sign0 * ra0;                                          \
			ra1 = recip_square_modulus.zzww * recip_sign1 * ra1;                                          \
		}                                                                                                 \
		float2* dst_la0 = (float2*)(&loc_ma[WIDCGroup][WIDCxRow + 0][V4Offset(0)]);                       \
		dst_la0[WIDCyCol + 0] = ra0.xy;                                                                   \
		dst_la0[WIDCyCol + 8] = ra1.xy;                                                                   \
		float2* dst_la1 = (float2*)(&loc_ma[WIDCGroup][WIDCxRow + 8][V4Offset(0)]);                       \
		dst_la1[WIDCyCol + 0] = ra0.zw;                                                                   \
		dst_la1[WIDCyCol + 8] = ra1.zw;                                                                   \
		barrier(CLK_LOCAL_MEM_FENCE);                                                                     \
	}

#define SolveForDiag(kpart)                                                                                         \
	{                                                                                                               \
		for (int wbr = 0; wbr < 8; wbr++) {                                                                         \
			const float4 reg_da0 = loc_ma[kpart][wbr * 2 + 0][WIDCyCol];                                            \
			const float4 reg_da1 = loc_ma[kpart][wbr * 2 + 1][WIDCyCol];                                            \
			const float4 reg_na0 = reg_da0.yyww * SignAdjust;                                                       \
			const float4 reg_na1 = reg_da1.yyww * SignAdjust;                                                       \
			if (WIDCyCol == wbr) {                                                                                  \
				reg_rhs[kpart][0] = reg_da0.xxxx * reg_rhs[kpart][0].xyzw + reg_na0.xyxy * reg_rhs[kpart][0].yxwz;  \
				reg_rhs[kpart][1] -= reg_da0.zzzz * reg_rhs[kpart][0].xyzw + reg_na0.zwzw * reg_rhs[kpart][0].yxwz; \
				reg_rhs[kpart][1] = reg_da1.zzzz * reg_rhs[kpart][1].xyzw + reg_na1.zwzw * reg_rhs[kpart][1].yxwz;  \
				loc_mx[WIDCGroup][wbr * 2 + 0][WIDCxRow] = reg_rhs[kpart][0];                                       \
				loc_mx[WIDCGroup][wbr * 2 + 1][WIDCxRow] = reg_rhs[kpart][1];                                       \
			}                                                                                                       \
			barrier(CLK_LOCAL_MEM_FENCE);                                                                           \
			if (WIDCyCol > wbr) {                                                                                   \
				const float4 x0 = loc_mx[WIDCGroup][wbr * 2 + 0][WIDCxRow];                                         \
				const float4 x1 = loc_mx[WIDCGroup][wbr * 2 + 1][WIDCxRow];                                         \
				reg_rhs[kpart][0] -= reg_da0.xxxx * x0.xyzw + reg_na0.xyxy * x0.yxwz;                               \
				reg_rhs[kpart][0] -= reg_da1.xxxx * x1.xyzw + reg_na1.xyxy * x1.yxwz;                               \
				reg_rhs[kpart][1] -= reg_da0.zzzz * x0.xyzw + reg_na0.zwzw * x0.yxwz;                               \
				reg_rhs[kpart][1] -= reg_da1.zzzz * x1.xyzw + reg_na1.zwzw * x1.yxwz;                               \
			}                                                                                                       \
			barrier(CLK_LOCAL_MEM_FENCE);                                                                           \
		}                                                                                                           \
		barrier(CLK_LOCAL_MEM_FENCE);                                                                               \
	}

#define UpdateOffDiag0()                                                                 \
	{                                                                                    \
		for (int rk = 0; rk < 16; rk++) {                                                \
			const float4 reg_xl = loc_mx[WIDCGroup][rk][WIDCxRow];                       \
			const float4 reg_nxl = reg_xl * SignAdjust.yxyx;                             \
			float4 reg_a[3];                                                             \
			reg_a[0] = loc_ma[1][rk][WIDCyCol];                                          \
			reg_a[1] = loc_ma[2][rk][WIDCyCol];                                          \
			reg_a[2] = loc_ma[3][rk][WIDCyCol];                                          \
			reg_rhs[1][0] -= reg_xl.xyzw * reg_a[0].xxxx + reg_nxl.yxwz * reg_a[0].yyyy; \
			reg_rhs[1][1] -= reg_xl.xyzw * reg_a[0].zzzz + reg_nxl.yxwz * reg_a[0].wwww; \
			reg_rhs[2][0] -= reg_xl.xyzw * reg_a[1].xxxx + reg_nxl.yxwz * reg_a[1].yyyy; \
			reg_rhs[2][1] -= reg_xl.xyzw * reg_a[1].zzzz + reg_nxl.yxwz * reg_a[1].wwww; \
			reg_rhs[3][0] -= reg_xl.xyzw * reg_a[2].xxxx + reg_nxl.yxwz * reg_a[2].yyyy; \
			reg_rhs[3][1] -= reg_xl.xyzw * reg_a[2].zzzz + reg_nxl.yxwz * reg_a[2].wwww; \
		}                                                                                \
	}

#define UpdateOffDiag1()                                                                 \
	{                                                                                    \
		for (int rk = 0; rk < 16; rk++) {                                                \
			const float4 reg_xl = loc_mx[WIDCGroup][rk][WIDCxRow];                       \
			const float4 reg_nxl = reg_xl * SignAdjust.yxyx;                             \
			float4 reg_a[2];                                                             \
			reg_a[0] = loc_ma[2][rk][WIDCyCol];                                          \
			reg_a[1] = loc_ma[3][rk][WIDCyCol];                                          \
			reg_rhs[2][0] -= reg_xl.xyzw * reg_a[0].xxxx + reg_nxl.yxwz * reg_a[0].yyyy; \
			reg_rhs[2][1] -= reg_xl.xyzw * reg_a[0].zzzz + reg_nxl.yxwz * reg_a[0].wwww; \
			reg_rhs[3][0] -= reg_xl.xyzw * reg_a[1].xxxx + reg_nxl.yxwz * reg_a[1].yyyy; \
			reg_rhs[3][1] -= reg_xl.xyzw * reg_a[1].zzzz + reg_nxl.yxwz * reg_a[1].wwww; \
		}                                                                                \
	}

#define UpdateOffDiag2()                                                                 \
	{                                                                                    \
		for (int rk = 0; rk < 16; rk++) {                                                \
			const float4 reg_xl = loc_mx[WIDCGroup][rk][WIDCxRow];                       \
			const float4 reg_nxl = reg_xl * SignAdjust.yxyx;                             \
			float4 reg_a[1];                                                             \
			reg_a[0] = loc_ma[3][rk][WIDCyCol];                                          \
			reg_rhs[3][0] -= reg_xl.xyzw * reg_a[0].xxxx + reg_nxl.yxwz * reg_a[0].yyyy; \
			reg_rhs[3][1] -= reg_xl.xyzw * reg_a[0].zzzz + reg_nxl.yxwz * reg_a[0].wwww; \
		}                                                                                \
	}
	/////////////////////////////////////////////////////////////////////////////////////////////////////////

	{
		LoadDiagMatA(0);
		SolveForDiag(0);
		UpdateOffDiag0();
		//
		LoadDiagMatA(1);
		SolveForDiag(1);
		UpdateOffDiag1();
		//
		LoadDiagMatA(2);
		SolveForDiag(2);
		UpdateOffDiag2();
		//
		LoadDiagMatA(3);
		SolveForDiag(3);
	}
#undef LoadDiagMatA
#undef SolveForDiag
#undef UpdateOffDiag0
#undef UpdateOffDiag1
#undef UpdateOffDiag2
	/////////////////////////////// Diag Write RHS (Unaligned) ///////////////////////////////////////////////////////////////////
	{
#define StoreMatRhs(xmpart)                                            \
	{                                                                  \
		const int rhs_row = IdxGm + WIDCGroup * 16 + WIDCxRow * 2;     \
		const int rhs_col = IdxGk + WIDCyCol * 2;                      \
		const int4 xbrow = rhs_row + (int4)(0, 1, 0, 1);               \
		const int4 xbcol = rhs_col + (xmpart)*16 + (int4)(0, 0, 1, 1); \
		const int4 xbload_flag = (xbrow < (m)) && (xbcol < (n));       \
		const int4 xboffset = xbrow + xbcol * ldc;                     \
		float2* src_b = (float2*)(mat_c);                              \
		if (xbload_flag.x) src_b[xboffset.x] = reg_rhs[xmpart][0].xy;  \
		if (xbload_flag.y) src_b[xboffset.y] = reg_rhs[xmpart][0].zw;  \
		if (xbload_flag.z) src_b[xboffset.z] = reg_rhs[xmpart][1].xy;  \
		if (xbload_flag.w) src_b[xboffset.w] = reg_rhs[xmpart][1].zw;  \
	}
		StoreMatRhs(0);
		StoreMatRhs(1);
		StoreMatRhs(2);
		StoreMatRhs(3);
#undef StoreMatRhs
	}

#undef TIDGx
#undef TIDGy
#undef TIDLx
#undef TIDLy
#undef WIDCxRow
#undef WIDCyCol
#undef WIDCGroup
#undef GPIDGx
#undef GPIDGy
#undef IdxGm
#undef IdxGn
#undef IdxGk
}

#undef CGEMM_NT_LThreadX
#undef CGEMM_NT_LThreadY
#undef CGEMM_NT_LBSizeDX
#undef CGEMM_NT_LBSizeDY
#undef CGEMM_NT_LBSizeDK
#undef LKBatch
#undef V4Offset
#undef UNPACK

#endif

)";


