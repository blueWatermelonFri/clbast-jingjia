#pragma once 


#define CTRSM_UTX_LThreadX 16
#define CTRSM_UTX_LThreadY 16

#define CTRSM_UTX_LBSizeDX 64
#define CTRSM_UTX_LBSizeDY 64

#define KER_DIAG_PHASE_ALIGNED_PACKED_BLOCKED "TrCTRSM_DiagPhase_UT"
#define KER_NDIAG_PHASE_ALIGNED_PACKED_BLOCKED "TrCTRSM_NonDiagPhase_UT"

#define KER_DIAG_PHASE_NORMAL "TrCTRSM_DiagPhase_UT_Unaligned"
#define KER_NDIAG_PHASE_NORMAL "TrCTRSM_NonDiagPhase_UT_Unaligned"


static const char *CTRSM_UTX_Source = R"(
#define CGEMM_NT_LThreadX 16
#define CGEMM_NT_LThreadY 16

#define CGEMM_NT_LBSizeDX 64
#define CGEMM_NT_LBSizeDY 64
#define CGEMM_NT_LBSizeDK 16

#if !defined(HOST_ENV)

#define LThreadX (CGEMM_NT_LThreadX)
#define LThreadY (CGEMM_NT_LThreadY)
#define LKBatch (16)
#define LMNPart (2)
#define LVecExt (sizeof(float4) / sizeof(float2))

#define LPartWidthA LThreadX
#define LPartWidthB LThreadY

#define MPackMatSize ((int4)(m, k, k, n))

#define Gx(tid) (tid##.x)
#define Gy(tid) (tid##.y)
#define Lx(tid) (tid##.z)
#define Ly(tid) (tid##.w)
#define FirstLocalThread(tid) (Lx(tid) + Ly(tid) == 0)

#define LPartAOffset(x) ((x) * (LPartWidthA * LVecExt))
#define LPartBOffset(x) ((x) * (LPartWidthB * LVecExt))

#define GDK (LKBatch)
#define GDM (LPartWidthA * LVecExt * LMNPart)
#define GDN (LPartWidthB * LVecExt * LMNPart)

#define AiAiBiBi(c) (c##.yyww)
#define ArArBrBr(c) (c##.xxzz)
#define ArAiArAi(c) (c##.xyxy)
#define BrBiBrBi(c) (c##.zwzw)
#define AiArAiAr(c) (c##.yxyx)
#define BiBrBiBr(c) (c##.wzwz)
#define ArAiBrBi(c) (c)

#define V4Offset(m) ((m) / 2)

#define UNPACK(v) (v).x, (v).y, (v).z, (v).w

__kernel void TrCTRSM_NonDiagPhase_UT(const int m, const int n, const int k,
									  /////////////////////////////////
									  __global float4* out_rhs_buf,	 //
									  const int gm,					 // offset in m
									  ///////////////////////////////
									  __global float4* mat_a, const int lda,  //
									  __global float4* mat_b, const int ldb,  //
									  __global float4* mat_c, const int ldc,  //
									  ////////////////////////////////////
									  const float alpha_re, const float alpha_im,
									  ///////////////////////////////////
									  const int im_sign_a, const int im_sign_b, const int rhs_load_phase)
{
	const float4 ConjAdjust = (float4)(1, im_sign_a, 1, im_sign_b);
#define ConjAdjustA ConjAdjust.xyxy
#define ConjAdjustB ConjAdjust.zwzw

	const uint4 ThreadID = ((uint4)(get_global_id(0), get_global_id(1), get_local_id(0), get_local_id(1)));
#define TIDGx ThreadID.x
#define TIDGy ThreadID.y
#define TIDLx ThreadID.z
#define TIDLy ThreadID.w

	// packed group id
	const uint4 GroupID = ((uint4)(get_group_id(0), get_group_id(1), 0, 0));
#define GPIDGx GroupID.x
#define GPIDGy GroupID.y

	const uint LocalLinearID = TIDLx + TIDLy * 16;
	const uint4 ThreadRemap = (uint4)(LocalLinearID % 8, LocalLinearID / 8, LocalLinearID % 8, LocalLinearID / 8);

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

	// load rB

	IdxGm = gm;
	IdxGn = GPIDGy * CGEMM_NT_LBSizeDY;
	float4 reg_rhs[4][2];
	reg_rhs[0][0] = (float4)(0, 0, 0, 0);
	reg_rhs[1][0] = (float4)(0, 0, 0, 0);
	reg_rhs[2][0] = (float4)(0, 0, 0, 0);
	reg_rhs[3][0] = (float4)(0, 0, 0, 0);
	reg_rhs[0][1] = (float4)(0, 0, 0, 0);
	reg_rhs[1][1] = (float4)(0, 0, 0, 0);
	reg_rhs[2][1] = (float4)(0, 0, 0, 0);
	reg_rhs[3][1] = (float4)(0, 0, 0, 0);

#define LoadMatRHS(xmpart)                                        \
	{                                                             \
		const int row_mb = IdxGm + xmpart * 16 + WIDCxRow * 2;    \
		const int col_mb = IdxGn + WIDCGroup * 16 + WIDCyCol * 2; \
		const int offset_mb = V4Offset(row_mb + col_mb * ldb);    \
		const float4 b0 = mat_b[offset_mb + V4Offset(0)];         \
		const float4 b1 = mat_b[offset_mb + V4Offset(ldb)];       \
		reg_rhs[xmpart][0] = b0;                                  \
		reg_rhs[xmpart][1] = b1;                                  \
	}

	/////////////////////////////////////////////////////////////////////////////
	if (rhs_load_phase) {
		LoadMatRHS(0);
		LoadMatRHS(1);
		LoadMatRHS(2);
		LoadMatRHS(3);
	}
#undef LoadMatRHS
	// alpha phase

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

	__local float4 loc_ma[4][2 * 8][8];	 //
	__local float4 loc_mb[4][2 * 8][8];	 // [4W] [2Unit] [8 * 8 thread]
	// RHS accumulation phase, m=k
	const int ndg_block_count = ((gm + CGEMM_NT_LBSizeDX - 1) / CGEMM_NT_LBSizeDX);	 // number of non-diag block at row (gm).

	for (int ndg = 0; ndg < ndg_block_count; ndg++) {
		for (int LkBatch = 0; LkBatch < 64; LkBatch += 16) {
			IdxGk = ndg * CGEMM_NT_LBSizeDX + LkBatch;	// iterate in (gm, 0-K)

														/*
														const int row_ma = IdxGm + (WIDCGroup * 16) + (WIDCxRow * 2);
														const int col_ma = IdxGk + (WIDCyCol);
														const int offset_ma = V4Offset(row_ma + col_ma * lda);
														const float4 ra0 = mat_a[offset_ma + V4Offset(0)];
														const float4 ra1 = mat_a[offset_ma + V4Offset(8 * lda)];
														loc_ma[WIDCGroup][0 + WIDCyCol][WIDCxRow] = ra0;
														loc_ma[WIDCGroup][8 + WIDCyCol][WIDCxRow] = ra1;*/

			{
				const int row_ma = IdxGm + (WIDCGroup * 16) + (WIDCxRow);
				const int col_ma = IdxGk + (WIDCyCol * 2);
				const int offset_ma = V4Offset(row_ma * lda + col_ma);
				float4 ra0 = mat_a[offset_ma + V4Offset(0)];
				float4 ra1 = mat_a[offset_ma + V4Offset(8 * lda)];
				ra0 = ra0 * ConjAdjust.xyxy;
				ra1 = ra1 * ConjAdjust.xyxy;
				float2* dst_la0 = (float2*)(&loc_ma[WIDCGroup][WIDCyCol * 2][V4Offset(0)]);
				dst_la0[WIDCxRow + 0] = ra0.xy;
				dst_la0[WIDCxRow + 16] = ra0.zw;
				float2* dst_la1 = (float2*)(&loc_ma[WIDCGroup][WIDCyCol * 2][V4Offset(8)]);
				dst_la1[WIDCxRow + 0] = ra1.xy;
				dst_la1[WIDCxRow + 16] = ra1.zw;
			}

			const int row_mb = IdxGk + (WIDCxRow * 2);
			const int col_mb = IdxGn + (WIDCGroup * 16) + (WIDCyCol);
			const int offset_mb = V4Offset(row_mb + col_mb * ldb);
			const float4 rb0 = mat_b[offset_mb + V4Offset(0)];
			const float4 rb1 = mat_b[offset_mb + V4Offset(8 * ldb)];
			// transpose to local b
			const float2* dst_lb0 = (float2*)(&loc_mb[WIDCGroup][0][V4Offset(0)]) + WIDCyCol;
			dst_lb0[WIDCxRow * 2 * 16 + 0] = rb0.xy;
			dst_lb0[WIDCxRow * 2 * 16 + 16] = rb0.zw;
			const float2* dst_lb1 = (float2*)(&loc_mb[WIDCGroup][0][V4Offset(8)]) + WIDCyCol;
			dst_lb1[WIDCxRow * 2 * 16 + 0] = rb1.xy;
			dst_lb1[WIDCxRow * 2 * 16 + 16] = rb1.zw;
			barrier(CLK_LOCAL_MEM_FENCE);
			// 4 X 16cx * 16cx outer product with accumulation in M direction, 75% saving in local access for B.
			for (int rk = 0; rk < 16; rk++) {
				const float4 reg_b = loc_mb[WIDCGroup][rk][WIDCyCol];
				const float4 reg_nb = (float4)(-reg_b.y, reg_b.x, -reg_b.w, reg_b.z);

				float4 reg_a[4];
				reg_a[0] = loc_ma[0][rk][WIDCxRow];
				reg_a[1] = loc_ma[1][rk][WIDCxRow];
				reg_a[2] = loc_ma[2][rk][WIDCxRow];
				reg_a[3] = loc_ma[3][rk][WIDCxRow];

				// part 0
				reg_rhs[0][0] -= reg_a[0].xxzz * reg_b.xyxy + reg_a[0].yyww * reg_nb.xyxy;
				reg_rhs[0][1] -= reg_a[0].xxzz * reg_b.zwzw + reg_a[0].yyww * reg_nb.zwzw;
				// part 1
				reg_rhs[1][0] -= reg_a[1].xxzz * reg_b.xyxy + reg_a[1].yyww * reg_nb.xyxy;
				reg_rhs[1][1] -= reg_a[1].xxzz * reg_b.zwzw + reg_a[1].yyww * reg_nb.zwzw;
				// part 2
				reg_rhs[2][0] -= reg_a[2].xxzz * reg_b.xyxy + reg_a[2].yyww * reg_nb.xyxy;
				reg_rhs[2][1] -= reg_a[2].xxzz * reg_b.zwzw + reg_a[2].yyww * reg_nb.zwzw;
				// part 3
				reg_rhs[3][0] -= reg_a[3].xxzz * reg_b.xyxy + reg_a[3].yyww * reg_nb.xyxy;
				reg_rhs[3][1] -= reg_a[3].xxzz * reg_b.zwzw + reg_a[3].yyww * reg_nb.zwzw;
			}
			barrier(CLK_LOCAL_MEM_FENCE);
		}
	}
	barrier(CLK_LOCAL_MEM_FENCE);
	// write back to rhs buffer,  LD is fixed to 64 (CGEMM_NT_LBSizeDX)
#define WriteTransposedToBuffer(mpart)                                                \
	{                                                                                 \
		const int row_out = 0 + mpart * 16 + WIDCxRow * 2;                            \
		const int col_out = IdxGn + WIDCGroup * 16 + WIDCyCol * 2;                    \
		const int ldout = CGEMM_NT_LBSizeDX;                                          \
		const int offset_out = V4Offset(row_out + col_out * ldout);                   \
		const float4 b0 = reg_rhs[mpart][0];                                          \
		const float4 b1 = reg_rhs[mpart][1];                                          \
		const float4 tr_b0 = (float4)(b0.x, b0.y, b1.x, b1.y);                        \
		const float4 tr_b1 = (float4)(b0.z, b0.w, b1.z, b1.w); /* write transposed */ \
		out_rhs_buf[offset_out + V4Offset(0)] = tr_b0;                                \
		out_rhs_buf[offset_out + V4Offset(ldout)] = tr_b1;                            \
	}
	WriteTransposedToBuffer(0);
	WriteTransposedToBuffer(1);
	WriteTransposedToBuffer(2);
	WriteTransposedToBuffer(3);
#undef WriteTransposedToBuffer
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

__kernel void TrCTRSM_DiagPhase_UT(const int m, const int n, const int k,
								   /////////////////////////////////
								   __global float4* in_rhs_buf,	 //
								   const int gm,				 // offset in m
								   ///////////////////////////////
								   __global float4* mat_a, const int lda,  //
								   __global float4* mat_b, const int ldb,  //
								   __global float4* mat_c, const int ldc,  //
								   ////////////////////////////////////
								   const int im_sign_a, const int im_sign_b, const int udiag)
{
	const float4 ConjAdjust = (float4)(1, im_sign_a, 1, im_sign_b);
	const uint4 ThreadID = ((uint4)(get_global_id(0), get_global_id(1), get_local_id(0), get_local_id(1)));
#define TIDGx ThreadID.x
#define TIDGy ThreadID.y
#define TIDLx ThreadID.z
#define TIDLy ThreadID.w

	const uint LocalLinearID = TIDLx + TIDLy * 16;
	const uint4 ThreadRemap = (uint4)(LocalLinearID % 8, LocalLinearID / 8, LocalLinearID % 8, LocalLinearID / 8);

	const uint WarpID = LocalLinearID % 64;
	const uint4 WarpRemap = (uint4)(WarpID % 8, WarpID / 8, LocalLinearID / 64, 0);
#define WIDCxRow WarpRemap.x
#define WIDCyCol WarpRemap.y
#define WIDCGroup WarpRemap.z
	const float4 FacSignAdjust = (float4)(1, 1, -1, -1);
	const float4 OuterProductSignAdjust = (float4)(-1, 1, -1, 1);
	const float4 ConjugateSignAdjust = (float4)(1, -1, 1, -1);
	float4 reg_rhs[4][2];  // 4 batch of 2x2cx submatrix, transposed,
	float4 reg_sa[2];	   // [ A0 A1 ]
	reg_rhs[0][0] = (float4)(1, 0, 2, 0) * (WIDCxRow + 1);
	reg_rhs[0][1] = (float4)(3, 0, 4, 0) * (WIDCxRow + 1);
	reg_sa[0] = (float4)(1, 0, 0, 0);
	reg_sa[1] = (float4)(0, 0, 1, 0);

#define ScalarVectorProduct(sfac, packed_cx) ((sfac).xxxx * (packed_cx).xyzw + (sfac).wywy * (packed_cx).yxwz)
#define NEGScalarVectorProduct(sfac, packed_cx) ((sfac).zzzz * (packed_cx).xyzw + (sfac).ywyw * (packed_cx).yxwz)
#define PrepareSVFacComp0(vcx) ((vcx).xyxy * FacSignAdjust)
#define PrepareSVFacComp1(vcx) ((vcx).zwzw * FacSignAdjust)
	__local float4 solved_x[4][8][2][8];  // 16cx * 16cx blocking, 2cx * 2cx per thread, 4 warp
	__local float4 loc_ma[4][8 * 2][8];	  // 4 part of 16cx x 16cx matrix, divided into 2 contiguous warp unit. (warp unit = 16cx[wx] * 8cx[wy])

	// packed group id
	const uint4 GroupID = ((uint4)(get_group_id(0), get_group_id(1), 0, 0));
#define GPIDGx GroupID.x
#define GPIDGy GroupID.y

	// packed loop index.
	int4 lid = (int4)(0, 0, 0, 0);
#define IdxGm lid.y
#define IdxGn lid.z
#define IdxGk lid.w
#define IdxRk lid.x
	IdxGm = gm;
	IdxGn = GPIDGy * CGEMM_NT_LBSizeDY;

#define LoadRHSFromBuf(mpart)                                       \
	{                                                               \
		const int row_in = 0 + mpart * 16 + WIDCxRow * 2;           \
		const int col_in = IdxGn + WIDCGroup * 16 + WIDCyCol * 2;   \
		const int ldin = CGEMM_NT_LBSizeDX;                         \
		const int offset_in = V4Offset(row_in + col_in * ldin);     \
		reg_rhs[mpart][0] = in_rhs_buf[offset_in + V4Offset(0)];    \
		reg_rhs[mpart][1] = in_rhs_buf[offset_in + V4Offset(ldin)]; \
	}

	const float4 UDiagVec = (float4)(1, 0, 1, 0);

#define LoadDiagMatLowerN(mbegin, kpart)                                                              \
	{                                                                                                 \
		const int row_ma = gm + WIDCGroup * 16 + WIDCxRow * 1;                                        \
		const int col_ma = gm + 16 * kpart + WIDCyCol * 2;                                            \
		const int offset_ma = V4Offset(row_ma * lda + col_ma);                                        \
		float4 ra0 = mat_a[offset_ma + V4Offset(0)];                                                  \
		float4 ra1 = mat_a[offset_ma + V4Offset(8 * lda)];                                            \
		ra0 = ra0 * ConjAdjust.xyxy;                                                                  \
		ra1 = ra1 * ConjAdjust.xyxy;                                                                  \
		const int4 ma_row_index = (int4)(0, 0, 8, 8) + row_ma;                                        \
		const int4 ma_col_index = (int4)(0, 1, 0, 1) + col_ma;                                        \
		const int4 is_lower = (ma_row_index >= ma_col_index);                                         \
		ra0 = select((float4)(0, 0, 0, 0), ra0, is_lower.xxyy);                                       \
		ra1 = select((float4)(0, 0, 0, 0), ra1, is_lower.zzww);                                       \
		const int4 is_diag = (ma_row_index == ma_col_index);                                          \
		const int4 is_udiag = is_diag && udiag;                                                       \
		ra0 = select(ra0, UDiagVec, is_udiag.xxyy);                                                   \
		ra1 = select(ra1, UDiagVec, is_udiag.zzww);                                                   \
		const float4 re_part = (float4)(ra0.x, ra0.z, ra1.x, ra1.z);                                  \
		const float4 im_part = (float4)(ra0.y, ra0.w, ra1.y, ra1.w);                                  \
		float4 recip_square_modulus = (float4)(1, 1, 1, 1) / (re_part * re_part + im_part * im_part); \
		recip_square_modulus = select((float4)(1, 1, 1, 1), recip_square_modulus, is_diag);           \
		const float4 recip_sign0 = select((float4)(1, 1, 1, 1), ConjugateSignAdjust, is_diag.xxyy);   \
		const float4 recip_sign1 = select((float4)(1, 1, 1, 1), ConjugateSignAdjust, is_diag.zzww);   \
		ra0 = recip_square_modulus.xxyy * recip_sign0 * ra0;                                          \
		ra1 = recip_square_modulus.zzww * recip_sign1 * ra1;                                          \
		const int4 is_outside = (ma_row_index >= (m)) || (ma_col_index >= (k));                       \
		const int4 should_set_unit = is_outside && is_diag;                                           \
		ra0 = select(ra0, UDiagVec, should_set_unit.xxyy);                                            \
		ra1 = select(ra1, UDiagVec, should_set_unit.zzww);                                            \
		float2* dst_la0 = (float2*)(&loc_ma[WIDCGroup][WIDCyCol * 2][V4Offset(0)]);                   \
		dst_la0[WIDCxRow + 0] = ra0.xy;                                                               \
		dst_la0[WIDCxRow + 16] = ra0.zw;                                                              \
		float2* dst_la1 = (float2*)(&loc_ma[WIDCGroup][WIDCyCol * 2][V4Offset(8)]);                   \
		dst_la1[WIDCxRow + 0] = ra1.xy;                                                               \
		dst_la1[WIDCxRow + 16] = ra1.zw;                                                              \
		barrier(CLK_LOCAL_MEM_FENCE);                                                                 \
	}

#define SolveForDiagLeftLower(rpart)                                                                               \
	{                                                                                                              \
		for (int wbr = 0; wbr < 8; wbr++) {                                                                        \
			reg_sa[0] = loc_ma[rpart][wbr * 2 + 0][WIDCxRow];                                                      \
			reg_sa[1] = loc_ma[rpart][wbr * 2 + 1][WIDCxRow];                                                      \
			const float4 nsa0 = reg_sa[0].yyww * OuterProductSignAdjust;                                           \
			const float4 nsa1 = reg_sa[1].yyww * OuterProductSignAdjust;                                           \
			if (WIDCxRow == wbr) {                                                                                 \
				reg_rhs[rpart][0] = reg_sa[0].xxxx * reg_rhs[rpart][0].xyzw + nsa0.xyxy * reg_rhs[rpart][0].yxwz;  \
				reg_rhs[rpart][1] -= reg_sa[0].zzzz * reg_rhs[rpart][0].xyzw + nsa0.zwzw * reg_rhs[rpart][0].yxwz; \
				reg_rhs[rpart][1] = reg_sa[1].zzzz * reg_rhs[rpart][1].xyzw + nsa1.zwzw * reg_rhs[rpart][1].yxwz;  \
				solved_x[WIDCGroup][wbr][0][WIDCyCol] = reg_rhs[rpart][0];                                         \
				solved_x[WIDCGroup][wbr][1][WIDCyCol] = reg_rhs[rpart][1];                                         \
			}                                                                                                      \
			barrier(CLK_LOCAL_MEM_FENCE);                                                                          \
			if (WIDCxRow > wbr) {                                                                                  \
				const float4 x0 = solved_x[WIDCGroup][wbr][0][WIDCyCol];                                           \
				const float4 x1 = solved_x[WIDCGroup][wbr][1][WIDCyCol];                                           \
				reg_rhs[rpart][0] -= reg_sa[0].xxxx * x0.xyzw + nsa0.xyxy * x0.yxwz;                               \
				reg_rhs[rpart][1] -= reg_sa[0].zzzz * x0.xyzw + nsa0.zwzw * x0.yxwz;                               \
				reg_rhs[rpart][0] -= reg_sa[1].xxxx * x1.xyzw + nsa1.xyxy * x1.yxwz;                               \
				reg_rhs[rpart][1] -= reg_sa[1].zzzz * x1.xyzw + nsa1.zwzw * x1.yxwz;                               \
			}                                                                                                      \
			barrier(CLK_LOCAL_MEM_FENCE);                                                                          \
		}                                                                                                          \
	}

#define LLoN_AccumulateOffDiagPhase(offdiag_part)                                       \
	{                                                                                   \
		for (int ngk = 0; ngk < 8; ngk++) {                                             \
			reg_sa[0] = loc_ma[offdiag_part][ngk * 2 + 0][WIDCxRow];                    \
			reg_sa[1] = loc_ma[offdiag_part][ngk * 2 + 1][WIDCxRow];                    \
			const float4 x0 = solved_x[WIDCGroup][ngk][0][WIDCyCol];                    \
			const float4 x1 = solved_x[WIDCGroup][ngk][1][WIDCyCol];                    \
			const float4 nsa0 = reg_sa[0].yyww * OuterProductSignAdjust;                \
			const float4 nsa1 = reg_sa[1].yyww * OuterProductSignAdjust;                \
			reg_rhs[offdiag_part][0] -= reg_sa[0].xxxx * x0.xyzw + nsa0.xyxy * x0.yxwz; \
			reg_rhs[offdiag_part][1] -= reg_sa[0].zzzz * x0.xyzw + nsa0.zwzw * x0.yxwz; \
			reg_rhs[offdiag_part][0] -= reg_sa[1].xxxx * x1.xyzw + nsa1.xyxy * x1.yxwz; \
			reg_rhs[offdiag_part][1] -= reg_sa[1].zzzz * x1.xyzw + nsa1.zwzw * x1.yxwz; \
		}                                                                               \
	}

#define WriteToMatC(mpart)                                                      \
	{                                                                           \
		const int row_mc = IdxGm + mpart * 16 + WIDCxRow * 2;                   \
		const int col_mc = IdxGn + WIDCGroup * 16 + WIDCyCol * 2;               \
		const int offset_mc = V4Offset(row_mc + col_mc * ldb);                  \
		const float4 b0 = (float4)(reg_rhs[mpart][0].xy, reg_rhs[mpart][1].xy); \
		const float4 b1 = (float4)(reg_rhs[mpart][0].zw, reg_rhs[mpart][1].zw); \
		mat_c[offset_mc + V4Offset(0)] = b0;                                    \
		mat_c[offset_mc + V4Offset(ldc)] = b1;                                  \
	}
	/////////////////////////////////////////////////////////////////////////////////////////

	// load Reg C from in_rhs_buffer
	LoadRHSFromBuf(0);
	LoadRHSFromBuf(1);
	LoadRHSFromBuf(2);
	LoadRHSFromBuf(3);

	barrier(CLK_LOCAL_MEM_FENCE);
	barrier(CLK_LOCAL_MEM_FENCE);
	// computation phase
	LoadDiagMatLowerN(gm, 0);
	SolveForDiagLeftLower(0);
	LLoN_AccumulateOffDiagPhase(1);
	LLoN_AccumulateOffDiagPhase(2);
	LLoN_AccumulateOffDiagPhase(3);
	barrier(CLK_LOCAL_MEM_FENCE);

	LoadDiagMatLowerN(gm, 1);
	SolveForDiagLeftLower(1);
	LLoN_AccumulateOffDiagPhase(2);
	LLoN_AccumulateOffDiagPhase(3);
	barrier(CLK_LOCAL_MEM_FENCE);

	LoadDiagMatLowerN(gm, 2);
	SolveForDiagLeftLower(2);
	LLoN_AccumulateOffDiagPhase(3);
	barrier(CLK_LOCAL_MEM_FENCE);

	LoadDiagMatLowerN(gm, 3);
	SolveForDiagLeftLower(3);

	// Store Reg C to mat_c
	barrier(CLK_LOCAL_MEM_FENCE);

	WriteToMatC(0);
	WriteToMatC(1);
	WriteToMatC(2);
	WriteToMatC(3);
	barrier(CLK_LOCAL_MEM_FENCE);

#undef LoadDiagMatLowerN
#undef SolveForDiagLeftLower
#undef LLoN_AccumulateOffDiagPhase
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

__kernel void TrCTRSM_NonDiagPhase_UT_Unaligned(const int m, const int n, const int k,
												/////////////////////////////////
												__global float4* out_rhs_buf,  //
												const int gm,				   // offset in m
												///////////////////////////////
												__global float4* mat_a, const int lda,	//
												__global float4* mat_b, const int ldb,	//
												__global float4* mat_c, const int ldc,	//
												////////////////////////////////////
												const float alpha_re, const float alpha_im,
												///////////////////////////////////
												const int im_sign_a, const int im_sign_b, const int rhs_load_phase)
{
	const float4 ConjAdjust = (float4)(1, im_sign_a, 1, im_sign_b);
#define ConjAdjustA ConjAdjust.xyxy
#define ConjAdjustB ConjAdjust.zwzw

	const uint4 ThreadID = ((uint4)(get_global_id(0), get_global_id(1), get_local_id(0), get_local_id(1)));
#define TIDGx ThreadID.x
#define TIDGy ThreadID.y
#define TIDLx ThreadID.z
#define TIDLy ThreadID.w

	// packed group id
	const uint4 GroupID = ((uint4)(get_group_id(0), get_group_id(1), 0, 0));
#define GPIDGx GroupID.x
#define GPIDGy GroupID.y

	const uint LocalLinearID = TIDLx + TIDLy * 16;
	const uint4 ThreadRemap = (uint4)(LocalLinearID % 8, LocalLinearID / 8, LocalLinearID % 8, LocalLinearID / 8);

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

	// load rB

	IdxGm = gm;
	IdxGn = GPIDGy * CGEMM_NT_LBSizeDY;
	float4 reg_rhs[4][2];
	reg_rhs[0][0] = (float4)(0, 0, 0, 0);
	reg_rhs[1][0] = (float4)(0, 0, 0, 0);
	reg_rhs[2][0] = (float4)(0, 0, 0, 0);
	reg_rhs[3][0] = (float4)(0, 0, 0, 0);
	reg_rhs[0][1] = (float4)(0, 0, 0, 0);
	reg_rhs[1][1] = (float4)(0, 0, 0, 0);
	reg_rhs[2][1] = (float4)(0, 0, 0, 0);
	reg_rhs[3][1] = (float4)(0, 0, 0, 0);

#define LLoNUnaligned_LoadMatRHS(xmpart)                                   \
	{                                                                      \
		const int row_mb = IdxGm + xmpart * 16 + WIDCxRow * 2;             \
		const int col_mb = IdxGn + WIDCGroup * 16 + WIDCyCol * 2;          \
		const int4 xbrow = (int4)(row_mb, row_mb + 1, row_mb, row_mb + 1); \
		const int4 xbcol = (int4)(col_mb, col_mb, col_mb + 1, col_mb + 1); \
		const int4 xbload_flag = (xbrow < (m)) && (xbcol < (n));           \
		const int4 xboffset = xbrow + xbcol * ldb;                         \
		float2* src_b = (float2*)(mat_b);                                  \
		if (xbload_flag.x) reg_rhs[xmpart][0].xy = src_b[xboffset.x];      \
		if (xbload_flag.y) reg_rhs[xmpart][0].zw = src_b[xboffset.y];      \
		if (xbload_flag.z) reg_rhs[xmpart][1].xy = src_b[xboffset.z];      \
		if (xbload_flag.w) reg_rhs[xmpart][1].zw = src_b[xboffset.w];      \
	}

// write back to rhs buffer,  LD is fixed to 64 (CGEMM_NT_LBSizeDX)
#define WriteTransposedToBuffer(mpart)                                                \
	{                                                                                 \
		const int row_out = 0 + mpart * 16 + WIDCxRow * 2;                            \
		const int col_out = IdxGn + WIDCGroup * 16 + WIDCyCol * 2;                    \
		const int ldout = CGEMM_NT_LBSizeDX;                                          \
		const int offset_out = V4Offset(row_out + col_out * ldout);                   \
		const float4 b0 = reg_rhs[mpart][0];                                          \
		const float4 b1 = reg_rhs[mpart][1];                                          \
		const float4 tr_b0 = (float4)(b0.x, b0.y, b1.x, b1.y);                        \
		const float4 tr_b1 = (float4)(b0.z, b0.w, b1.z, b1.w); /* write transposed */ \
		out_rhs_buf[offset_out + V4Offset(0)] = tr_b0;                                \
		out_rhs_buf[offset_out + V4Offset(ldout)] = tr_b1;                            \
	}
	/////////////////////////////////////////////////////////////////////////////
	if (rhs_load_phase) {
		LLoNUnaligned_LoadMatRHS(0);
		LLoNUnaligned_LoadMatRHS(1);
		LLoNUnaligned_LoadMatRHS(2);
		LLoNUnaligned_LoadMatRHS(3);
	}
	// alpha phase
#undef LLoNUnaligned_LoadDiagMat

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

	__local float4 loc_ma[4][2 * 8][8];	 //
	__local float4 loc_mb[4][2 * 8][8];	 // [4W] [2Unit] [8 * 8 thread]
	// RHS accumulation phase, m=k
	const int ndg_block_count = ((gm + CGEMM_NT_LBSizeDX - 1) / CGEMM_NT_LBSizeDX);	 // number of non-diag block at row (gm).

	for (int ndg = 0; ndg < ndg_block_count; ndg++) {
		for (int LkBatch = 0; LkBatch < 64; LkBatch += 16) {
			IdxGk = ndg * CGEMM_NT_LBSizeDX + LkBatch;	// iterate in (gm, 0-K)
			{
				const int row_ma = IdxGm + (WIDCGroup * 16) + (WIDCxRow);
				const int col_ma = IdxGk + (WIDCyCol * 2);
				float4 ra0 = (float4)(0, 0, 0, 0);
				float4 ra1 = (float4)(0, 0, 0, 0);

				const int4 xarow = (int4)(0, 0, 8, 8) + row_ma;
				const int4 xacol = (int4)(0, 1, 0, 1) + col_ma;
				const int4 xaload_flag = (xarow < (m)) && (xacol < (k));
				const int4 xaoffset = xarow * lda + xacol;

				float2* src_a = (float2*)(mat_a);
				if (xaload_flag.x) ra0.xy = src_a[xaoffset.x];
				if (xaload_flag.y) ra0.zw = src_a[xaoffset.y];
				if (xaload_flag.z) ra1.xy = src_a[xaoffset.z];
				if (xaload_flag.w) ra1.zw = src_a[xaoffset.w];

				ra0 = ra0 * ConjAdjust.xyxy;
				ra1 = ra1 * ConjAdjust.xyxy;

				float2* dst_la0 = (float2*)(&loc_ma[WIDCGroup][WIDCyCol * 2][V4Offset(0)]);
				dst_la0[WIDCxRow + 0] = ra0.xy;
				dst_la0[WIDCxRow + 16] = ra0.zw;
				float2* dst_la1 = (float2*)(&loc_ma[WIDCGroup][WIDCyCol * 2][V4Offset(8)]);
				dst_la1[WIDCxRow + 0] = ra1.xy;
				dst_la1[WIDCxRow + 16] = ra1.zw;
			}
			{
				const int row_mb = IdxGk + (WIDCxRow);
				const int col_mb = IdxGn + (WIDCGroup * 16) + (WIDCyCol);
				const int4 xbrow = (int4)(row_mb, row_mb + 8, row_mb, row_mb + 8);
				const int4 xbcol = (int4)(col_mb, col_mb, col_mb + 8, col_mb + 8);
				const int4 xboffset = xbrow + xbcol * ldb;
				const int4 xbload_flag = (xbrow < (m)) && (xbcol < (n));
				float2* src_b = (float2*)(mat_b);
				float4 rb0 = (float4)(0, 0, 0, 0);
				float4 rb1 = (float4)(0, 0, 0, 0);
				if (xbload_flag.x) rb0.xy = src_b[xboffset.x];
				if (xbload_flag.y) rb0.zw = src_b[xboffset.y];
				if (xbload_flag.z) rb1.xy = src_b[xboffset.z];
				if (xbload_flag.w) rb1.zw = src_b[xboffset.w];
				// transpose to local b
				const float2* dst_lb0 = (float2*)(&loc_mb[WIDCGroup][0 + WIDCxRow][V4Offset(0)]);
				dst_lb0[0 + WIDCyCol] = rb0.xy;
				dst_lb0[8 + WIDCyCol] = rb1.xy;
				const float2* dst_lb1 = (float2*)(&loc_mb[WIDCGroup][8 + WIDCxRow][V4Offset(0)]);
				dst_lb1[0 + WIDCyCol] = rb0.zw;
				dst_lb1[8 + WIDCyCol] = rb1.zw;
			}
			barrier(CLK_LOCAL_MEM_FENCE);
			// 4 X 16cx * 16cx outer product with accumulation in M direction, 75% saving in local access for B.
			for (int rk = 0; rk < 16; rk++) {
				const float4 reg_b = loc_mb[WIDCGroup][rk][WIDCyCol];
				const float4 reg_nb = (float4)(-reg_b.y, reg_b.x, -reg_b.w, reg_b.z);

				float4 reg_a[4];
				reg_a[0] = loc_ma[0][rk][WIDCxRow];
				reg_a[1] = loc_ma[1][rk][WIDCxRow];
				reg_a[2] = loc_ma[2][rk][WIDCxRow];
				reg_a[3] = loc_ma[3][rk][WIDCxRow];

				// part 0
				reg_rhs[0][0] -= reg_a[0].xxzz * reg_b.xyxy + reg_a[0].yyww * reg_nb.xyxy;
				reg_rhs[0][1] -= reg_a[0].xxzz * reg_b.zwzw + reg_a[0].yyww * reg_nb.zwzw;
				// part 1
				reg_rhs[1][0] -= reg_a[1].xxzz * reg_b.xyxy + reg_a[1].yyww * reg_nb.xyxy;
				reg_rhs[1][1] -= reg_a[1].xxzz * reg_b.zwzw + reg_a[1].yyww * reg_nb.zwzw;
				// part 2
				reg_rhs[2][0] -= reg_a[2].xxzz * reg_b.xyxy + reg_a[2].yyww * reg_nb.xyxy;
				reg_rhs[2][1] -= reg_a[2].xxzz * reg_b.zwzw + reg_a[2].yyww * reg_nb.zwzw;
				// part 3
				reg_rhs[3][0] -= reg_a[3].xxzz * reg_b.xyxy + reg_a[3].yyww * reg_nb.xyxy;
				reg_rhs[3][1] -= reg_a[3].xxzz * reg_b.zwzw + reg_a[3].yyww * reg_nb.zwzw;
			}
			barrier(CLK_LOCAL_MEM_FENCE);
		}
	}
	barrier(CLK_LOCAL_MEM_FENCE);

	WriteTransposedToBuffer(0);
	WriteTransposedToBuffer(1);
	WriteTransposedToBuffer(2);
	WriteTransposedToBuffer(3);
#undef WriteTransposedToBuffer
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

__kernel void TrCTRSM_DiagPhase_UT_Unaligned(const int m, const int n, const int k,
											 /////////////////////////////////
											 __global float4* in_rhs_buf,  //
											 const int gm,				   // offset in m
											 ///////////////////////////////
											 __global float4* mat_a, const int lda,	 //
											 __global float4* mat_b, const int ldb,	 //
											 __global float4* mat_c, const int ldc,	 //
											 ////////////////////////////////////
											 const int im_sign_a, const int im_sign_b, const int udiag)
{
	const float4 ConjAdjust = (float4)(1, im_sign_a, 1, im_sign_b);
	const uint4 ThreadID = ((uint4)(get_global_id(0), get_global_id(1), get_local_id(0), get_local_id(1)));
#define TIDGx ThreadID.x
#define TIDGy ThreadID.y
#define TIDLx ThreadID.z
#define TIDLy ThreadID.w

	const uint LocalLinearID = TIDLx + TIDLy * 16;
	const uint4 ThreadRemap = (uint4)(LocalLinearID % 8, LocalLinearID / 8, LocalLinearID % 8, LocalLinearID / 8);

	const uint WarpID = LocalLinearID % 64;
	const uint4 WarpRemap = (uint4)(WarpID % 8, WarpID / 8, LocalLinearID / 64, 0);
#define WIDCxRow WarpRemap.x
#define WIDCyCol WarpRemap.y
#define WIDCGroup WarpRemap.z
	const float4 FacSignAdjust = (float4)(1, 1, -1, -1);
	const float4 OuterProductSignAdjust = (float4)(-1, 1, -1, 1);
	const float4 ConjugateSignAdjust = (float4)(1, -1, 1, -1);
	float4 reg_rhs[4][2];  // 4 batch of 2x2cx submatrix, transposed,
	float4 reg_sa[2];	   // [ A0 A1 ]
	reg_rhs[0][0] = (float4)(1, 0, 2, 0) * (WIDCxRow + 1);
	reg_rhs[0][1] = (float4)(3, 0, 4, 0) * (WIDCxRow + 1);
	reg_sa[0] = (float4)(1, 0, 0, 0);
	reg_sa[1] = (float4)(0, 0, 1, 0);

#define ScalarVectorProduct(sfac, packed_cx) ((sfac).xxxx * (packed_cx).xyzw + (sfac).wywy * (packed_cx).yxwz)
#define NEGScalarVectorProduct(sfac, packed_cx) ((sfac).zzzz * (packed_cx).xyzw + (sfac).ywyw * (packed_cx).yxwz)
#define PrepareSVFacComp0(vcx) ((vcx).xyxy * FacSignAdjust)
#define PrepareSVFacComp1(vcx) ((vcx).zwzw * FacSignAdjust)
	__local float4 solved_x[4][8][2][8];  // 16cx * 16cx blocking, 2cx * 2cx per thread, 4 warp
	__local float4 loc_ma[4][8 * 2][8];	  // 4 part of 16cx x 16cx matrix, divided into 2 contiguous warp unit. (warp unit = 16cx[wx] * 8cx[wy])

	// packed group id
	const uint4 GroupID = ((uint4)(get_group_id(0), get_group_id(1), 0, 0));
#define GPIDGx GroupID.x
#define GPIDGy GroupID.y

	// packed loop index.
	int4 lid = (int4)(0, 0, 0, 0);
#define IdxGm lid.y
#define IdxGn lid.z
#define IdxGk lid.w
#define IdxRk lid.x
	IdxGm = gm;
	IdxGn = GPIDGy * CGEMM_NT_LBSizeDY;

#define LoadRHSFromBuf(mpart)                                       \
	{                                                               \
		const int row_in = 0 + mpart * 16 + WIDCxRow * 2;           \
		const int col_in = IdxGn + WIDCGroup * 16 + WIDCyCol * 2;   \
		const int ldin = CGEMM_NT_LBSizeDX;                         \
		const int offset_in = V4Offset(row_in + col_in * ldin);     \
		reg_rhs[mpart][0] = in_rhs_buf[offset_in + V4Offset(0)];    \
		reg_rhs[mpart][1] = in_rhs_buf[offset_in + V4Offset(ldin)]; \
	}

	const float4 UDiagVec = (float4)(1, 0, 1, 0);

#define LLoNSolveForDiag(rpart)                                                                                    \
	{                                                                                                              \
		for (int wbr = 0; wbr < 8; wbr++) {                                                                        \
			reg_sa[0] = loc_ma[rpart][wbr * 2 + 0][WIDCxRow];                                                      \
			reg_sa[1] = loc_ma[rpart][wbr * 2 + 1][WIDCxRow];                                                      \
			const float4 nsa0 = reg_sa[0].yyww * OuterProductSignAdjust;                                           \
			const float4 nsa1 = reg_sa[1].yyww * OuterProductSignAdjust;                                           \
			if (WIDCxRow == wbr) {                                                                                 \
				reg_rhs[rpart][0] = reg_sa[0].xxxx * reg_rhs[rpart][0].xyzw + nsa0.xyxy * reg_rhs[rpart][0].yxwz;  \
				reg_rhs[rpart][1] -= reg_sa[0].zzzz * reg_rhs[rpart][0].xyzw + nsa0.zwzw * reg_rhs[rpart][0].yxwz; \
				reg_rhs[rpart][1] = reg_sa[1].zzzz * reg_rhs[rpart][1].xyzw + nsa1.zwzw * reg_rhs[rpart][1].yxwz;  \
				solved_x[WIDCGroup][wbr][0][WIDCyCol] = reg_rhs[rpart][0];                                         \
				solved_x[WIDCGroup][wbr][1][WIDCyCol] = reg_rhs[rpart][1];                                         \
			}                                                                                                      \
			barrier(CLK_LOCAL_MEM_FENCE);                                                                          \
			if (WIDCxRow > wbr) {                                                                                  \
				const float4 x0 = solved_x[WIDCGroup][wbr][0][WIDCyCol];                                           \
				const float4 x1 = solved_x[WIDCGroup][wbr][1][WIDCyCol];                                           \
				reg_rhs[rpart][0] -= reg_sa[0].xxxx * x0.xyzw + nsa0.xyxy * x0.yxwz;                               \
				reg_rhs[rpart][1] -= reg_sa[0].zzzz * x0.xyzw + nsa0.zwzw * x0.yxwz;                               \
				reg_rhs[rpart][0] -= reg_sa[1].xxxx * x1.xyzw + nsa1.xyxy * x1.yxwz;                               \
				reg_rhs[rpart][1] -= reg_sa[1].zzzz * x1.xyzw + nsa1.zwzw * x1.yxwz;                               \
			}                                                                                                      \
			barrier(CLK_LOCAL_MEM_FENCE);                                                                          \
		}                                                                                                          \
	}

#define LLoN_AccumulateOffDiagPhase(offdiag_part)                                       \
	{                                                                                   \
		for (int ngk = 0; ngk < 8; ngk++) {                                             \
			reg_sa[0] = loc_ma[offdiag_part][ngk * 2 + 0][WIDCxRow];                    \
			reg_sa[1] = loc_ma[offdiag_part][ngk * 2 + 1][WIDCxRow];                    \
			const float4 x0 = solved_x[WIDCGroup][ngk][0][WIDCyCol];                    \
			const float4 x1 = solved_x[WIDCGroup][ngk][1][WIDCyCol];                    \
			const float4 nsa0 = reg_sa[0].yyww * OuterProductSignAdjust;                \
			const float4 nsa1 = reg_sa[1].yyww * OuterProductSignAdjust;                \
			reg_rhs[offdiag_part][0] -= reg_sa[0].xxxx * x0.xyzw + nsa0.xyxy * x0.yxwz; \
			reg_rhs[offdiag_part][1] -= reg_sa[0].zzzz * x0.xyzw + nsa0.zwzw * x0.yxwz; \
			reg_rhs[offdiag_part][0] -= reg_sa[1].xxxx * x1.xyzw + nsa1.xyxy * x1.yxwz; \
			reg_rhs[offdiag_part][1] -= reg_sa[1].zzzz * x1.xyzw + nsa1.zwzw * x1.yxwz; \
		}                                                                               \
	}

#define LLoNUnaligned_WriteToMatC(mpart)                                   \
	{                                                                      \
		const int row_mc = IdxGm + mpart * 16 + WIDCxRow * 2;              \
		const int col_mc = IdxGn + WIDCGroup * 16 + WIDCyCol * 2;          \
		const int4 xcrow = (int4)(row_mc, row_mc + 1, row_mc, row_mc + 1); \
		const int4 xccol = (int4)(col_mc, col_mc, col_mc + 1, col_mc + 1); \
		const int4 xcwrite_flag = (xcrow < (m)) && (xccol < (n));          \
		const int4 xcoffset = xcrow + xccol * ldc;                         \
		float2* dst_c = (float2*)(mat_c);                                  \
		if (xcwrite_flag.x) dst_c[xcoffset.x] = reg_rhs[mpart][0].xy;      \
		if (xcwrite_flag.y) dst_c[xcoffset.y] = reg_rhs[mpart][1].xy;      \
		if (xcwrite_flag.z) dst_c[xcoffset.z] = reg_rhs[mpart][0].zw;      \
		if (xcwrite_flag.w) dst_c[xcoffset.w] = reg_rhs[mpart][1].zw;      \
	}
	/////////////////////////////////////////////////////////////////////////////////////////

	// load Reg C from in_rhs_buffer
	LoadRHSFromBuf(0);
	LoadRHSFromBuf(1);
	LoadRHSFromBuf(2);
	LoadRHSFromBuf(3);
	barrier(CLK_LOCAL_MEM_FENCE);
	// computation phase

#define LLoNUnaligned_LoadDiagMat(gm, kpart)                                                          \
	{                                                                                                 \
		const int row_ma = gm + WIDCGroup * 16 + WIDCxRow * 1;                                        \
		const int col_ma = gm + 16 * kpart + WIDCyCol * 2;                                            \
		const int offset_ma = V4Offset(row_ma * lda + col_ma);                                        \
		float4 ra0 = (0, 0, 0, 0); /*= mat_a[offset_ma + V4Offset(0)];*/                              \
		float4 ra1 = (0, 0, 0, 0); /*= mat_a[offset_ma + V4Offset(8 * lda)];*/                        \
		const int4 ma_row_index = (int4)(0, 0, 8, 8) + row_ma;                                        \
		const int4 ma_col_index = (int4)(0, 1, 0, 1) + col_ma;                                        \
		{                                                                                             \
			const int4 xaload_flag = (ma_row_index < (m)) && (ma_col_index < (k));                    \
			const int4 xaoffset = ma_row_index * lda + ma_col_index;                                  \
			float2* src_a = (float2*)(mat_a);                                                         \
			if (xaload_flag.x) ra0.xy = src_a[xaoffset.x];                                            \
			if (xaload_flag.y) ra0.zw = src_a[xaoffset.y];                                            \
			if (xaload_flag.z) ra1.xy = src_a[xaoffset.z];                                            \
			if (xaload_flag.w) ra1.zw = src_a[xaoffset.w];                                            \
			ra0 = ra0 * ConjAdjust.xyxy;                                                              \
			ra1 = ra1 * ConjAdjust.xyxy;                                                              \
		}                                                                                             \
		const int4 is_lower = (ma_row_index >= ma_col_index);                                         \
		ra0 = select((float4)(0, 0, 0, 0), ra0, is_lower.xxyy);                                       \
		ra1 = select((float4)(0, 0, 0, 0), ra1, is_lower.zzww);                                       \
		const int4 is_diag = (ma_row_index == ma_col_index);                                          \
		const int4 is_udiag = is_diag && udiag;                                                       \
		ra0 = select(ra0, UDiagVec, is_udiag.xxyy);                                                   \
		ra1 = select(ra1, UDiagVec, is_udiag.zzww);                                                   \
		const float4 re_part = (float4)(ra0.x, ra0.z, ra1.x, ra1.z);                                  \
		const float4 im_part = (float4)(ra0.y, ra0.w, ra1.y, ra1.w);                                  \
		float4 recip_square_modulus = (float4)(1, 1, 1, 1) / (re_part * re_part + im_part * im_part); \
		recip_square_modulus = select((float4)(1, 1, 1, 1), recip_square_modulus, is_diag);           \
		const float4 recip_sign0 = select((float4)(1, 1, 1, 1), ConjugateSignAdjust, is_diag.xxyy);   \
		const float4 recip_sign1 = select((float4)(1, 1, 1, 1), ConjugateSignAdjust, is_diag.zzww);   \
		ra0 = recip_square_modulus.xxyy * recip_sign0 * ra0;                                          \
		ra1 = recip_square_modulus.zzww * recip_sign1 * ra1;                                          \
		const int4 is_outside = (ma_row_index >= (m)) || (ma_col_index >= (k));                       \
		const int4 should_set_unit = is_outside && is_diag;                                           \
		ra0 = select(ra0, UDiagVec, should_set_unit.xxyy);                                            \
		ra1 = select(ra1, UDiagVec, should_set_unit.zzww);                                            \
		float2* dst_la0 = (float2*)(&loc_ma[WIDCGroup][WIDCyCol * 2][V4Offset(0)]);                   \
		dst_la0[WIDCxRow + 0] = ra0.xy;                                                               \
		dst_la0[WIDCxRow + 16] = ra0.zw;                                                              \
		float2* dst_la1 = (float2*)(&loc_ma[WIDCGroup][WIDCyCol * 2][V4Offset(8)]);                   \
		dst_la1[WIDCxRow + 0] = ra1.xy;                                                               \
		dst_la1[WIDCxRow + 16] = ra1.zw;                                                              \
		barrier(CLK_LOCAL_MEM_FENCE);                                                                 \
	}

	LLoNUnaligned_LoadDiagMat(gm, 0);
	LLoNSolveForDiag(0);
	LLoN_AccumulateOffDiagPhase(1);
	LLoN_AccumulateOffDiagPhase(2);
	LLoN_AccumulateOffDiagPhase(3);
	barrier(CLK_LOCAL_MEM_FENCE);

	LLoNUnaligned_LoadDiagMat(gm, 1);
	LLoNSolveForDiag(1);
	LLoN_AccumulateOffDiagPhase(2);
	LLoN_AccumulateOffDiagPhase(3);
	barrier(CLK_LOCAL_MEM_FENCE);

	LLoNUnaligned_LoadDiagMat(gm, 2);
	LLoNSolveForDiag(2);
	LLoN_AccumulateOffDiagPhase(3);
	barrier(CLK_LOCAL_MEM_FENCE);

	LLoNUnaligned_LoadDiagMat(gm, 3);
	LLoNSolveForDiag(3);
#undef LLoNUnaligned_LoadDiagMat
#undef LLoNSolveForDiag
#undef LLoN_AccumulateOffDiagPhase

	// Store Reg C to mat_c
	barrier(CLK_LOCAL_MEM_FENCE);
	LLoNUnaligned_WriteToMatC(0);
	LLoNUnaligned_WriteToMatC(1);
	LLoNUnaligned_WriteToMatC(2);
	LLoNUnaligned_WriteToMatC(3);
	barrier(CLK_LOCAL_MEM_FENCE);
#undef LLoNUnaligned_WriteToMatC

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

#endif

)";