#pragma once

#define CGEMM_NT_LThreadX 16
#define CGEMM_NT_LThreadY 16

#define CGEMM_NT_LBSizeDX 64
#define CGEMM_NT_LBSizeDY 64
#define CGEMM_NT_LBSizeDK 16

// #define KER_ALIGNED_PACKED_BLOCKED "KernelCGEMM_PackedAlignedOpt"
// 对齐版本宏定义
#define KER_ALIGNED_PACKED_BLOCKED_UPPER "KernelCGEMM_PackedAlignedOpt_upper"
#define KER_ALIGNED_PACKED_BLOCKED_LOWER "KernelCGEMM_PackedAlignedOpt_lower"

// #define KER_ALIGNED_PACKED "KernelCGEMM_PackedAlignedNOTOpt"

// #define KER_NORMAL "KernelCGEMM_NOTPackedAlignedNOTOpt"
// 以下是非对齐版本kernel name 的宏定义
#define KER_NORMAL_Lower "KernelCGEMM_NOTPackedAlignedNOTOpt_Lower"
#define KER_NORMAL_Upper "KernelCGEMM_NOTPackedAlignedNOTOpt_Upper"
static const char *CGEMMNTSource = R"(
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

#define AiAiBiBi(c) ((c).yyww)
#define ArArBrBr(c) ((c).xxzz)
#define ArAiArAi(c) ((c).xyxy)
#define BrBiBrBi(c) ((c).zwzw)
#define AiArAiAr(c) ((c).yxyx)
#define BiBrBiBr(c) ((c).wzwz)
#define ArAiBrBi(c) (c)

#define V4Offset(m) ((m) / 2)


// allow some float4 elements to be missing
__kernel void KernelCGEMM_NOTPackedAlignedNOTOpt_Lower(
	///////////////////////////////////
	const int m, const int n, const int k,
	////////////////////////////////////////
	__global const float2 *mat_a0, __global const float2 *mat_b0, __global float2 *mat_c0,
	////////////////////////////////////////
	const int lda, const int ldb, const int ldc,
	///////////////////////////////////////////////
	const float alpha_re, const float alpha_im,
	////////////////////////////////////////////
	const float beta_re, const float beta_im,
	////////////////////////////////
	const int skip,
	const int cmem_phase, const int alpha_phase, const int beta_phase, const int compute_phase,
	////////////////////////////////////
	const int a_offset, const int b_offset, const int c_offset,
	const int im_sign_a, const int im_sign_b, __global const int *idex_y, __global const int *idex_x, const int bid_base)
{
	__global const float2 *mat_a = mat_a0 + a_offset;
	__global const float2 *mat_b = mat_b0 + b_offset;
	__global float2 *mat_c = mat_c0 + c_offset;
	const float4 ConjAdjust = (float4)(1, im_sign_a, 1, im_sign_b);
#define ConjAdjustA ConjAdjust.xyxy 
#define ConjAdjustB ConjAdjust.zwzw


	if (skip) return;
	// packed thread id
	const uint4 ThreadID = ((uint4)(get_global_id(0), get_global_id(1), get_local_id(0), get_local_id(1)));
#define TIDGx ThreadID.x
#define TIDGy ThreadID.y
#define TIDLx ThreadID.z
#define TIDLy ThreadID.w


#if 1

	// packed group id
	const uint4 GroupID = ((uint4)(get_group_id(0), get_group_id(1), 0, 0));
#define GPIDGx GroupID.x
#define GPIDGy GroupID.y

	__local float4 loc_ma[LMNPart][LKBatch][LPartWidthA];
	__local float4 loc_mb[LMNPart][LKBatch][LPartWidthB];

	const float4 SignAdjust = (float4)(-1, 1, -1, 1);

	// packed alpha and beta
	const float4 reg_factor = (float4)(alpha_re, alpha_im, beta_re, beta_im);
	const float4 reg_nfactor = (float4)(-alpha_im, alpha_re, -beta_im, beta_re);

	// packed loop index.
	int4 lid = (int4)(0, 0, 0, 0);
#define IdxGm lid.y
#define IdxGn lid.z
#define IdxGk lid.w
#define IdxRk lid.x

	//IdxGm = GPIDGx * CGEMM_NT_LBSizeDX;
	//IdxGn = GPIDGy * CGEMM_NT_LBSizeDY;
	const int total_block_id = bid_base + GPIDGx;
	IdxGm = idex_y[total_block_id] * CGEMM_NT_LBSizeDX;
	IdxGn = idex_x[total_block_id] * CGEMM_NT_LBSizeDY;
	__private float4 reg_c[LMNPart][LMNPart][LVecExt * LVecExt * sizeof(float2) / sizeof(float4)];

	// load C to register
	// global offset index by float4, 2 complex per ThreadX, 2 complex per
	// ThreadY

	// fetch submatrix C [4 parts]

	reg_c[0][0][0] = (float4)(0, 0, 0, 0);
	reg_c[0][1][0] = (float4)(0, 0, 0, 0);
	reg_c[1][0][0] = (float4)(0, 0, 0, 0);
	reg_c[1][1][0] = (float4)(0, 0, 0, 0);
	// * right partition
	reg_c[0][0][1] = (float4)(0, 0, 0, 0);
	reg_c[0][1][1] = (float4)(0, 0, 0, 0);
	reg_c[1][0][1] = (float4)(0, 0, 0, 0);
	reg_c[1][1][1] = (float4)(0, 0, 0, 0);

	// barrier(CLK_LOCAL_MEM_FENCE);

	if (compute_phase) {
		// Loop By K part
		// Skip if Alpha = 0
		for (IdxGk = 0; IdxGk < k; IdxGk += LKBatch) {
			// global to local
			{
				__private float4 reg_ma[LMNPart];
				__private float4 reg_mb[LMNPart];
				// load_N submatrix A (TIDX to contiguous dimension) (M)
				int glbma_offset = (IdxGm + IdxGk * lda);
				int locma_offset = (TIDLx * 2 + TIDLy * lda);
				// load_T submatrix B (TIDX to contiguous dimension) (N)
				int glbmb_offset = (IdxGk * ldb + IdxGn);
				int locmb_offset = (TIDLx * 2 + TIDLy * ldb);
				// clear data
				reg_ma[0] = (float4)(0, 0, 0, 0);
				reg_ma[1] = (float4)(0, 0, 0, 0);
				reg_mb[0] = (float4)(0, 0, 0, 0);
				reg_mb[1] = (float4)(0, 0, 0, 0);

				// conditional predicate
				const int4 load_row = (int4)((IdxGm + TIDLx * 2 + 0),	// row ma0
											 (IdxGm + TIDLx * 2 + 32),	// row ma1
											 (IdxGk + TIDLy),			// row mb0
											 (IdxGk + TIDLy)			// row mb1
				);

				const int4 load_col = (int4)((IdxGk + TIDLy),		   // col ma0
											 (IdxGk + TIDLy),		   // col ma1
											 (IdxGn + TIDLx * 2 + 0),  // col mb0
											 (IdxGn + TIDLx * 2 + 32)  // col mb1
				);
				const int4 load_data = (load_row < (int4)(m, m, k, k)) & (load_col < (int4)(k, k, n, n));
				// conditional loading
				const int4 offset_vab = (int4)(0, 1, 0, 1);
				const int4 index_a = load_row.xxyy + offset_vab;
				const int4 index_b = load_col.zzww + offset_vab;
				const int4 load_a_elem = index_a < (int4)(m);
				const int4 load_b_elem = index_b < (int4)(n);

		
				const int submat_a_offset = glbma_offset + locma_offset;
				if (load_data.x) {
					if (load_a_elem.x) reg_ma[0].xy = mat_a[submat_a_offset + 0 + 32 * 0].xy;
					if (load_a_elem.y) reg_ma[0].zw = mat_a[submat_a_offset + 1 + 32 * 0].xy;
				}
				if (load_data.y) {
					if (load_a_elem.z) reg_ma[1].xy = mat_a[submat_a_offset + 0 + 32 * 1].xy;
					if (load_a_elem.w) reg_ma[1].zw = mat_a[submat_a_offset + 1 + 32 * 1].xy;
				}

				const int submat_b_offset = glbmb_offset + locmb_offset;
				if (load_data.z) {
					if (load_b_elem.x) reg_mb[0].xy = mat_b[submat_b_offset + 0 + 32 * 0].xy;
					if (load_b_elem.y) reg_mb[0].zw = mat_b[submat_b_offset + 1 + 32 * 0].xy;
				}
				if (load_data.w) {
					if (load_b_elem.z) reg_mb[1].xy = mat_b[submat_b_offset + 0 + 32 * 1].xy;
					if (load_b_elem.w) reg_mb[1].zw = mat_b[submat_b_offset + 1 + 32 * 1].xy;
				}
				barrier(CLK_LOCAL_MEM_FENCE);

				// commit to local
				loc_ma[0][TIDLy][TIDLx] = reg_ma[0] * ConjAdjustA;
				loc_ma[1][TIDLy][TIDLx] = reg_ma[1] * ConjAdjustA;
				loc_mb[0][TIDLy][TIDLx] = reg_mb[0] * ConjAdjustB;
				loc_mb[1][TIDLy][TIDLx] = reg_mb[1] * ConjAdjustB;
			}
			barrier(CLK_LOCAL_MEM_FENCE);
			// return;

			// outer product summation
#if 1
			for (IdxRk = 0; IdxRk < LKBatch; IdxRk++) {
				__private float4 reg_sa[LMNPart];
				__private float4 reg_na[LMNPart];
				__private float4 reg_sb[LMNPart];

				// local to register
				reg_sa[0] = loc_ma[0][IdxRk][TIDLx];
				reg_sa[1] = loc_ma[1][IdxRk][TIDLx];
				reg_sb[0] = loc_mb[0][IdxRk][TIDLy];
				reg_sb[1] = loc_mb[1][IdxRk][TIDLy];

				// prepare signed adjusted Im part for vectorized complex
				// multiplication.
				reg_na[0] = AiAiBiBi(reg_sa[0]) * SignAdjust;
				reg_na[1] = AiAiBiBi(reg_sa[1]) * SignAdjust;

				// vectorized outer product of packed complex number
				// C00 := A0 @ B0
				reg_c[0][0][0] += ArArBrBr(reg_sa[0]) * ArAiArAi(reg_sb[0]);
				reg_c[0][0][0] += ArAiBrBi(reg_na[0]) * AiArAiAr(reg_sb[0]);
				reg_c[0][0][1] += ArArBrBr(reg_sa[0]) * BrBiBrBi(reg_sb[0]);
				reg_c[0][0][1] += ArAiBrBi(reg_na[0]) * BiBrBiBr(reg_sb[0]);
				// C01 := A0 @ B1
				reg_c[0][1][0] += ArArBrBr(reg_sa[0]) * ArAiArAi(reg_sb[1]);
				reg_c[0][1][0] += ArAiBrBi(reg_na[0]) * AiArAiAr(reg_sb[1]);
				reg_c[0][1][1] += ArArBrBr(reg_sa[0]) * BrBiBrBi(reg_sb[1]);
				reg_c[0][1][1] += ArAiBrBi(reg_na[0]) * BiBrBiBr(reg_sb[1]);
				// C10 := A1 @ B0
				reg_c[1][0][0] += ArArBrBr(reg_sa[1]) * ArAiArAi(reg_sb[0]);
				reg_c[1][0][0] += ArAiBrBi(reg_na[1]) * AiArAiAr(reg_sb[0]);
				reg_c[1][0][1] += ArArBrBr(reg_sa[1]) * BrBiBrBi(reg_sb[0]);
				reg_c[1][0][1] += ArAiBrBi(reg_na[1]) * BiBrBiBr(reg_sb[0]);
				// C11 := A1 @ B1
				reg_c[1][1][0] += ArArBrBr(reg_sa[1]) * ArAiArAi(reg_sb[1]);
				reg_c[1][1][0] += ArAiBrBi(reg_na[1]) * AiArAiAr(reg_sb[1]);
				reg_c[1][1][1] += ArArBrBr(reg_sa[1]) * BrBiBrBi(reg_sb[1]);
				reg_c[1][1][1] += ArAiBrBi(reg_na[1]) * BiBrBiBr(reg_sb[1]);

			}  // end loop Rk
#endif
		}	   // end Loop GK
	}

	{
		// column offset by ldc

		// alpha phase
		if (alpha_phase) {
			reg_c[0][0][0] = reg_factor.xyxy * reg_c[0][0][0].xxzz + reg_nfactor.xyxy * reg_c[0][0][0].yyww;
			reg_c[0][1][0] = reg_factor.xyxy * reg_c[0][1][0].xxzz + reg_nfactor.xyxy * reg_c[0][1][0].yyww;
			reg_c[1][0][0] = reg_factor.xyxy * reg_c[1][0][0].xxzz + reg_nfactor.xyxy * reg_c[1][0][0].yyww;
			reg_c[1][1][0] = reg_factor.xyxy * reg_c[1][1][0].xxzz + reg_nfactor.xyxy * reg_c[1][1][0].yyww;
			reg_c[0][0][1] = reg_factor.xyxy * reg_c[0][0][1].xxzz + reg_nfactor.xyxy * reg_c[0][0][1].yyww;
			reg_c[0][1][1] = reg_factor.xyxy * reg_c[0][1][1].xxzz + reg_nfactor.xyxy * reg_c[0][1][1].yyww;
			reg_c[1][0][1] = reg_factor.xyxy * reg_c[1][0][1].xxzz + reg_nfactor.xyxy * reg_c[1][0][1].yyww;
			reg_c[1][1][1] = reg_factor.xyxy * reg_c[1][1][1].xxzz + reg_nfactor.xyxy * reg_c[1][1][1].yyww;
		}

		const int4 glbmc_offset = (int4)((0),					  // part 00
										 (0 + 16 * 2 * ldc),	  // part 01
										 (16 * 2 + 0),			  // part 10
										 (16 * 2 + 16 * 2 * ldc)  // part 11
		);
		const int4 submc_offset_l = glbmc_offset + (int4)(IdxGm + IdxGn * ldc) + (int4)(TIDLx * 2 + TIDLy * 2 * ldc);
		const int4 submc_offset_r = submc_offset_l + (int4)(ldc);
		// conditonal loading
		const int4 row_mc = (int4)(IdxGm) + (int4)(TIDLx * 2) +
							(int4)(0,		// c00
								   0,		// c01
								   16 * 2,	// c10
								   16 * 2	// c11
							);
		const int4 col_mc = (int4)(IdxGn) + (int4)(TIDLy * 2) +
							(int4)(0,		// c00
								   16 * 2,	// c01
								   0,		// c10
								   16 * 2	// c11
							);

		const int4 load_data_l = (row_mc < (int4)(m)) && ((col_mc + (int4)(0)) < (int4)(n));
		const int4 load_data_r = (row_mc < (int4)(m)) && ((col_mc + (int4)(1)) < (int4)(n));

		// * left partition
		// add [global submatrix offset] and [local submatrix offset]
		__private float4 reg_mc[8];
		reg_mc[0] = (float4)(0, 0, 0, 0);
		reg_mc[1] = (float4)(0, 0, 0, 0);
		reg_mc[2] = (float4)(0, 0, 0, 0);
		reg_mc[3] = (float4)(0, 0, 0, 0);
		reg_mc[4] = (float4)(0, 0, 0, 0);
		reg_mc[5] = (float4)(0, 0, 0, 0);
		reg_mc[6] = (float4)(0, 0, 0, 0);
		reg_mc[7] = (float4)(0, 0, 0, 0);

		const int4 offset_c = (int4)(0, 1, 0, 1);
		const int4 load_c_elem = (row_mc + offset_c) < m;
		
		const int4 row_id = (row_mc + offset_c);
		const int4 col_id = (col_mc + (int4)(0,0,1,1));

		const int4 ref = load_c_elem;


		if (cmem_phase) {
			// * left partition
			if (load_data_l.x) {
				// reg_mc[0] = mat_c[submc_offset_l.x];				 // c00
				if (load_c_elem.x) reg_mc[0].xy = mat_c[submc_offset_l.x + offset_c.x].xy;
				if (load_c_elem.y) reg_mc[0].zw = mat_c[submc_offset_l.x + offset_c.y].xy;
			}
			if (load_data_l.y) {
				// reg_mc[1] = mat_c[submc_offset_l.y];				 // c01
				if (load_c_elem.x) reg_mc[1].xy = mat_c[submc_offset_l.y + offset_c.x].xy;
				if (load_c_elem.y) reg_mc[1].zw = mat_c[submc_offset_l.y + offset_c.y].xy;
			}
			if (load_data_l.z) {
				// reg_mc[2] = mat_c[submc_offset_l.z];				 // c10
				if (load_c_elem.z) reg_mc[2].xy = mat_c[submc_offset_l.z + offset_c.z].xy;
				if (load_c_elem.w) reg_mc[2].zw = mat_c[submc_offset_l.z + offset_c.w].xy;
			}
			if (load_data_l.w) {
				// reg_mc[3] = mat_c[submc_offset_l.w];	 // c11
				if (load_c_elem.z) reg_mc[3].xy = mat_c[submc_offset_l.w + offset_c.z].xy;
				if (load_c_elem.w) reg_mc[3].zw = mat_c[submc_offset_l.w + offset_c.w].xy;
			}
			// * right partition
			if (load_data_r.x) {
				// reg_mc[0] = mat_c[submc_offset_l.x];				 // c00
				if (load_c_elem.x) reg_mc[4].xy = mat_c[submc_offset_r.x + offset_c.x].xy;
				if (load_c_elem.y) reg_mc[4].zw = mat_c[submc_offset_r.x + offset_c.y].xy;
			}
			if (load_data_r.y) {
				// reg_mc[1] = mat_c[submc_offset_l.y];				 // c01
				if (load_c_elem.x) reg_mc[5].xy = mat_c[submc_offset_r.y + offset_c.x].xy;
				if (load_c_elem.y) reg_mc[5].zw = mat_c[submc_offset_r.y + offset_c.y].xy;
			}
			if (load_data_r.z) {
				// reg_mc[2] = mat_c[submc_offset_l.z];				 // c10
				if (load_c_elem.z) reg_mc[6].xy = mat_c[submc_offset_r.z + offset_c.z].xy;
				if (load_c_elem.w) reg_mc[6].zw = mat_c[submc_offset_r.z + offset_c.w].xy;
			}
			if (load_data_r.w) {
				// reg_mc[3] = mat_c[submc_offset_l.w];	 // c11
				if (load_c_elem.z) reg_mc[7].xy = mat_c[submc_offset_r.w + offset_c.z].xy;
				if (load_c_elem.w) reg_mc[7].zw = mat_c[submc_offset_r.w + offset_c.w].xy;
			}
			barrier(CLK_LOCAL_MEM_FENCE);
		}

		// beta phase
		if (beta_phase) {
			reg_mc[0] = reg_factor.zwzw * reg_mc[0].xxzz + reg_nfactor.zwzw * reg_mc[0].yyww;
			reg_mc[1] = reg_factor.zwzw * reg_mc[1].xxzz + reg_nfactor.zwzw * reg_mc[1].yyww;
			reg_mc[2] = reg_factor.zwzw * reg_mc[2].xxzz + reg_nfactor.zwzw * reg_mc[2].yyww;
			reg_mc[3] = reg_factor.zwzw * reg_mc[3].xxzz + reg_nfactor.zwzw * reg_mc[3].yyww;
			reg_mc[4] = reg_factor.zwzw * reg_mc[4].xxzz + reg_nfactor.zwzw * reg_mc[4].yyww;
			reg_mc[5] = reg_factor.zwzw * reg_mc[5].xxzz + reg_nfactor.zwzw * reg_mc[5].yyww;
			reg_mc[6] = reg_factor.zwzw * reg_mc[6].xxzz + reg_nfactor.zwzw * reg_mc[6].yyww;
			reg_mc[7] = reg_factor.zwzw * reg_mc[7].xxzz + reg_nfactor.zwzw * reg_mc[7].yyww;
		}
		// combine
		reg_c[0][0][0] += reg_mc[0];
		reg_c[0][1][0] += reg_mc[1];
		reg_c[1][0][0] += reg_mc[2];
		reg_c[1][1][0] += reg_mc[3];
		reg_c[0][0][1] += reg_mc[4];
		reg_c[0][1][1] += reg_mc[5];
		reg_c[1][0][1] += reg_mc[6];
		reg_c[1][1][1] += reg_mc[7];

		//L   对角线元素的虚部置0
		int2 judge = (int2)(row_id.x, row_id.y) == (int2)(col_id.x);//00
		reg_c[0][0][0] = select(reg_c[0][0][0], (float4)(reg_c[0][0][0].x, 0.0, reg_c[0][0][0].z, 0.0), judge.xxyy);

		judge = (int2)(row_id.x, row_id.y) == (int2)(col_id.y);//01
		reg_c[0][1][0] = select(reg_c[0][1][0], (float4)(reg_c[0][1][0].x, 0.0, reg_c[0][1][0].z, 0.0), judge.xxyy);

		judge = (int2)(row_id.z, row_id.w) == (int2)(col_id.x);//10
		reg_c[1][0][0] = select(reg_c[1][0][0], (float4)(reg_c[1][0][0].x, 0.0, reg_c[1][0][0].z, 0.0), judge.xxyy);

		judge = (int2)(row_id.z, row_id.w) == (int2)(col_id.y);//11
		reg_c[1][1][0] = select(reg_c[1][1][0], (float4)(reg_c[1][1][0].x, 0.0, reg_c[1][1][0].z, 0.0), judge.xxyy);

		//R
		judge = (int2)(row_id.x, row_id.y) == (int2)(col_id.z);//00
		reg_c[0][0][1] = select(reg_c[0][0][1], (float4)(reg_c[0][0][1].x, 0.0, reg_c[0][0][1].z, 0.0), judge.xxyy);

		judge = (int2)(row_id.x, row_id.y) == (int2)(col_id.w);//01
		reg_c[0][1][1] = select(reg_c[0][1][1], (float4)(reg_c[0][1][1].x, 0.0, reg_c[0][1][1].z, 0.0), judge.xxyy);

		judge = (int2)(row_id.z, row_id.w) == (int2)(col_id.z);//10
		reg_c[1][0][1] = select(reg_c[1][0][1], (float4)(reg_c[1][0][1].x, 0.0, reg_c[1][0][1].z, 0.0), judge.xxyy);

		judge = (int2)(row_id.z, row_id.w) == (int2)(col_id.w);//11
		reg_c[1][1][1] = select( reg_c[1][1][1], (float4)(reg_c[1][1][1].x, 0.0, reg_c[1][1][1].z, 0.0), judge.xxyy);

		//如果在目标矩阵范围内,则将下三角的数据存储到global中
		if (load_data_l.x) {
			// reg_mc[0] = mat_c[submc_offset_l.x];				 // c00
			if (load_c_elem.x && row_id.x>=col_id.x) mat_c[submc_offset_l.x + offset_c.x] = reg_c[0][0][0].xy;
			if (load_c_elem.y && row_id.y>=col_id.x) mat_c[submc_offset_l.x + offset_c.y] = reg_c[0][0][0].zw;

			/*
						if (TIDLx == wx && TIDLy == wy) {
							//printf("load %f,%f,%f,%f\n", reg_c[0][0][0].x, reg_c[0][0][0].y, reg_c[0][0][0].z, reg_c[0][0][0].w);
							int4 ref = submc_offset_l + offset_c;
							printf("offset %d,%d,%d,%d\n", ref.x, ref.y, ref.z, ref.w);
						}
			*/
			//printf("P00[%u,%u] write %d  -> %d,%d\n", TIDGx, TIDGy, submc_offset_l.x, load_c_elem.x, load_c_elem.y);
		}
		if (load_data_l.y) {
			// reg_mc[1] = mat_c[submc_offset_l.y];				 // c01
			if (load_c_elem.x && row_id.x >= col_id.y) mat_c[submc_offset_l.y + offset_c.x] = reg_c[0][1][0].xy;
			if (load_c_elem.y && row_id.y >= col_id.y) mat_c[submc_offset_l.y + offset_c.y] = reg_c[0][1][0].zw;

			//printf("P01[%u,%u] write %d  -> %d,%d\n", TIDGx, TIDGy, submc_offset_l.y, load_c_elem.x, load_c_elem.y);
		}
		if (load_data_l.z) {
			// reg_mc[2] = mat_c[submc_offset_l.z];				 // c10
			if (load_c_elem.z && row_id.z >= col_id.x) mat_c[submc_offset_l.z + offset_c.z] = reg_c[1][0][0].xy;
			if (load_c_elem.w && row_id.w >= col_id.x) mat_c[submc_offset_l.z + offset_c.w] = reg_c[1][0][0].zw;

			//printf("P10[%u,%u] write %d  -> %d,%d\n", TIDGx, TIDGy, submc_offset_l.z, load_c_elem.x, load_c_elem.y);
		}
		if (load_data_l.w) {
			// reg_mc[3] = mat_c[submc_offset_l.w];	 // c11
			if (load_c_elem.z && row_id.z >= col_id.y) mat_c[submc_offset_l.w + offset_c.z] = reg_c[1][1][0].xy;
			if (load_c_elem.w && row_id.w >= col_id.y) mat_c[submc_offset_l.w + offset_c.w] = reg_c[1][1][0].zw;

			//printf("P11[%u,%u] write %d  -> %d,%d\n", TIDGx, TIDGy, submc_offset_l.w, load_c_elem.x, load_c_elem.y);
		}


		if (load_data_r.x) {
			// reg_mc[0] = mat_c[submc_offset_l.x];				 // c00
			if (load_c_elem.x && row_id.x>=col_id.z) mat_c[submc_offset_r.x + offset_c.x] = reg_c[0][0][1].xy;
			if (load_c_elem.y && row_id.y>=col_id.z) mat_c[submc_offset_r.x + offset_c.y] = reg_c[0][0][1].zw;
		}
		if (load_data_r.y) {

			if (load_c_elem.x && row_id.x>=col_id.w) mat_c[submc_offset_r.y + offset_c.x] = reg_c[0][1][1].xy;
			if (load_c_elem.y && row_id.y>=col_id.w) mat_c[submc_offset_r.y + offset_c.y] = reg_c[0][1][1].zw;

			//printf("P01R[%u,%u] write %d -> %d,%d\n", TIDGx, TIDGy, submc_offset_r.y, load_c_elem.x, load_c_elem.y);
		}
		if (load_data_r.z) {
			// reg_mc[2] = mat_c[submc_offset_l.z];				 // c10
			if (load_c_elem.z && row_id.z>=col_id.z) mat_c[submc_offset_r.z + offset_c.z] = reg_c[1][0][1].xy;
			if (load_c_elem.w && row_id.w>=col_id.z) mat_c[submc_offset_r.z + offset_c.w] = reg_c[1][0][1].zw;
			//printf("P10R[%u,%u] write %d -> %d,%d\n", TIDGx, TIDGy, submc_offset_r.z, load_c_elem.x, load_c_elem.y);
		}
		if (load_data_r.w) {
			// reg_mc[3] = mat_c[submc_offset_l.w];	 // c11
			if (load_c_elem.z && row_id.z>=col_id.w) mat_c[submc_offset_r.w + offset_c.z] = reg_c[1][1][1].xy;
			if (load_c_elem.w && row_id.w>=col_id.w) mat_c[submc_offset_r.w + offset_c.w] = reg_c[1][1][1].zw;
			//printf("P11R[%u,%u] write %d -> %d,%d\n", TIDGx, TIDGy, submc_offset_r.w, load_c_elem.x, load_c_elem.y);
		}
		barrier(CLK_LOCAL_MEM_FENCE);
	}
	barrier(CLK_LOCAL_MEM_FENCE);
#endif
}


//同上一个kernel一样，只将上三角数据存储到global内存中，并且将对角线上元素的虚部置0
__kernel void KernelCGEMM_NOTPackedAlignedNOTOpt_Upper(
	///////////////////////////////////
	const int m, const int n, const int k,
	////////////////////////////////////////
	__global const float2 *mat_a0, __global const float2 *mat_b0, __global float2 *mat_c0,
	////////////////////////////////////////
	const int lda, const int ldb, const int ldc,
	///////////////////////////////////////////////
	const float alpha_re, const float alpha_im,
	////////////////////////////////////////////
	const float beta_re, const float beta_im,
	////////////////////////////////
	const int skip,
	const int cmem_phase, const int alpha_phase, const int beta_phase, const int compute_phase,
	////////////////////////////////////
	const int a_offset, const int b_offset, const int c_offset,
	const int im_sign_a, const int im_sign_b, __global const int *idex_y, __global const int *idex_x, const int bid_base)
{
	__global const float2 *mat_a = mat_a0 + a_offset;
	__global const float2 *mat_b = mat_b0 + b_offset;
	__global float2 *mat_c = mat_c0 + c_offset;
	const float4 ConjAdjust = (float4)(1, im_sign_a, 1, im_sign_b);
#define ConjAdjustA ConjAdjust.xyxy 
#define ConjAdjustB ConjAdjust.zwzw


	if (skip) return;
	// packed thread id
	const uint4 ThreadID = ((uint4)(get_global_id(0), get_global_id(1), get_local_id(0), get_local_id(1)));
#define TIDGx ThreadID.x
#define TIDGy ThreadID.y
#define TIDLx ThreadID.z
#define TIDLy ThreadID.w

#if 1

	// packed group id
	const uint4 GroupID = ((uint4)(get_group_id(0), get_group_id(1), 0, 0));
#define GPIDGx GroupID.x
#define GPIDGy GroupID.y

	__local float4 loc_ma[LMNPart][LKBatch][LPartWidthA];
	__local float4 loc_mb[LMNPart][LKBatch][LPartWidthB];

	const float4 SignAdjust = (float4)(-1, 1, -1, 1);

	// packed alpha and beta
	const float4 reg_factor = (float4)(alpha_re, alpha_im, beta_re, beta_im);
	const float4 reg_nfactor = (float4)(-alpha_im, alpha_re, -beta_im, beta_re);

	// packed loop index.
	int4 lid = (int4)(0, 0, 0, 0);
#define IdxGm lid.y
#define IdxGn lid.z
#define IdxGk lid.w
#define IdxRk lid.x

	// IdxGm = GPIDGx * CGEMM_NT_LBSizeDX;
	// IdxGn = GPIDGy * CGEMM_NT_LBSizeDY;
	const int total_block_id = bid_base + GPIDGx;
	IdxGm = idex_y[total_block_id] * CGEMM_NT_LBSizeDX;
	IdxGn = idex_x[total_block_id] * CGEMM_NT_LBSizeDY;
	__private float4 reg_c[LMNPart][LMNPart][LVecExt * LVecExt * sizeof(float2) / sizeof(float4)];

	// load C to register
	// global offset index by float4, 2 complex per ThreadX, 2 complex per
	// ThreadY

	// fetch submatrix C [4 parts]

	reg_c[0][0][0] = (float4)(0, 0, 0, 0);
	reg_c[0][1][0] = (float4)(0, 0, 0, 0);
	reg_c[1][0][0] = (float4)(0, 0, 0, 0);
	reg_c[1][1][0] = (float4)(0, 0, 0, 0);
	// * right partition
	reg_c[0][0][1] = (float4)(0, 0, 0, 0);
	reg_c[0][1][1] = (float4)(0, 0, 0, 0);
	reg_c[1][0][1] = (float4)(0, 0, 0, 0);
	reg_c[1][1][1] = (float4)(0, 0, 0, 0);

	// barrier(CLK_LOCAL_MEM_FENCE);

	if (compute_phase) {
		// Loop By K part
		// Skip if Alpha = 0
		for (IdxGk = 0; IdxGk < k; IdxGk += LKBatch) {
			// global to local
			{
				__private float4 reg_ma[LMNPart];
				__private float4 reg_mb[LMNPart];
				// load_N submatrix A (TIDX to contiguous dimension) (M)
				int glbma_offset = (IdxGm + IdxGk * lda);
				int locma_offset = (TIDLx * 2 + TIDLy * lda);
				// load_T submatrix B (TIDX to contiguous dimension) (N)
				int glbmb_offset = (IdxGk * ldb + IdxGn);
				int locmb_offset = (TIDLx * 2 + TIDLy * ldb);
				// clear data
				reg_ma[0] = (float4)(0, 0, 0, 0);
				reg_ma[1] = (float4)(0, 0, 0, 0);
				reg_mb[0] = (float4)(0, 0, 0, 0);
				reg_mb[1] = (float4)(0, 0, 0, 0);

				// conditional predicate
				const int4 load_row = (int4)((IdxGm + TIDLx * 2 + 0),	// row ma0
											 (IdxGm + TIDLx * 2 + 32),	// row ma1
											 (IdxGk + TIDLy),			// row mb0
											 (IdxGk + TIDLy)			// row mb1
				);

				const int4 load_col = (int4)((IdxGk + TIDLy),		   // col ma0
											 (IdxGk + TIDLy),		   // col ma1
											 (IdxGn + TIDLx * 2 + 0),  // col mb0
											 (IdxGn + TIDLx * 2 + 32)  // col mb1
				);
				const int4 load_data = (load_row < (int4)(m, m, k, k)) & (load_col < (int4)(k, k, n, n));
				// conditional loading
				const int4 offset_vab = (int4)(0, 1, 0, 1);
				const int4 index_a = load_row.xxyy + offset_vab;
				const int4 index_b = load_col.zzww + offset_vab;
				const int4 load_a_elem = index_a < (int4)(m);
				const int4 load_b_elem = index_b < (int4)(n);

		
				const int submat_a_offset = glbma_offset + locma_offset;
				if (load_data.x) {
					if (load_a_elem.x) reg_ma[0].xy = mat_a[submat_a_offset + 0 + 32 * 0].xy;
					if (load_a_elem.y) reg_ma[0].zw = mat_a[submat_a_offset + 1 + 32 * 0].xy;
				}
				if (load_data.y) {
					if (load_a_elem.z) reg_ma[1].xy = mat_a[submat_a_offset + 0 + 32 * 1].xy;
					if (load_a_elem.w) reg_ma[1].zw = mat_a[submat_a_offset + 1 + 32 * 1].xy;
				}

				const int submat_b_offset = glbmb_offset + locmb_offset;
				if (load_data.z) {
					if (load_b_elem.x) reg_mb[0].xy = mat_b[submat_b_offset + 0 + 32 * 0].xy;
					if (load_b_elem.y) reg_mb[0].zw = mat_b[submat_b_offset + 1 + 32 * 0].xy;
				}
				if (load_data.w) {
					if (load_b_elem.z) reg_mb[1].xy = mat_b[submat_b_offset + 0 + 32 * 1].xy;
					if (load_b_elem.w) reg_mb[1].zw = mat_b[submat_b_offset + 1 + 32 * 1].xy;
				}
				barrier(CLK_LOCAL_MEM_FENCE);

				// commit to local
				loc_ma[0][TIDLy][TIDLx] = reg_ma[0] * ConjAdjustA;
				loc_ma[1][TIDLy][TIDLx] = reg_ma[1] * ConjAdjustA;
				loc_mb[0][TIDLy][TIDLx] = reg_mb[0] * ConjAdjustB;
				loc_mb[1][TIDLy][TIDLx] = reg_mb[1] * ConjAdjustB;
			}
			barrier(CLK_LOCAL_MEM_FENCE);
			// return;

			// outer product summation
#if 1
			for (IdxRk = 0; IdxRk < LKBatch; IdxRk++) {
				__private float4 reg_sa[LMNPart];
				__private float4 reg_na[LMNPart];
				__private float4 reg_sb[LMNPart];

				// local to register
				reg_sa[0] = loc_ma[0][IdxRk][TIDLx];
				reg_sa[1] = loc_ma[1][IdxRk][TIDLx];
				reg_sb[0] = loc_mb[0][IdxRk][TIDLy];
				reg_sb[1] = loc_mb[1][IdxRk][TIDLy];

				// prepare signed adjusted Im part for vectorized complex
				// multiplication.
				reg_na[0] = AiAiBiBi(reg_sa[0]) * SignAdjust;
				reg_na[1] = AiAiBiBi(reg_sa[1]) * SignAdjust;

				// vectorized outer product of packed complex number
				// C00 := A0 @ B0
				reg_c[0][0][0] += ArArBrBr(reg_sa[0]) * ArAiArAi(reg_sb[0]);
				reg_c[0][0][0] += ArAiBrBi(reg_na[0]) * AiArAiAr(reg_sb[0]);
				reg_c[0][0][1] += ArArBrBr(reg_sa[0]) * BrBiBrBi(reg_sb[0]);
				reg_c[0][0][1] += ArAiBrBi(reg_na[0]) * BiBrBiBr(reg_sb[0]);
				// C01 := A0 @ B1
				reg_c[0][1][0] += ArArBrBr(reg_sa[0]) * ArAiArAi(reg_sb[1]);
				reg_c[0][1][0] += ArAiBrBi(reg_na[0]) * AiArAiAr(reg_sb[1]);
				reg_c[0][1][1] += ArArBrBr(reg_sa[0]) * BrBiBrBi(reg_sb[1]);
				reg_c[0][1][1] += ArAiBrBi(reg_na[0]) * BiBrBiBr(reg_sb[1]);
				// C10 := A1 @ B0
				reg_c[1][0][0] += ArArBrBr(reg_sa[1]) * ArAiArAi(reg_sb[0]);
				reg_c[1][0][0] += ArAiBrBi(reg_na[1]) * AiArAiAr(reg_sb[0]);
				reg_c[1][0][1] += ArArBrBr(reg_sa[1]) * BrBiBrBi(reg_sb[0]);
				reg_c[1][0][1] += ArAiBrBi(reg_na[1]) * BiBrBiBr(reg_sb[0]);
				// C11 := A1 @ B1
				reg_c[1][1][0] += ArArBrBr(reg_sa[1]) * ArAiArAi(reg_sb[1]);
				reg_c[1][1][0] += ArAiBrBi(reg_na[1]) * AiArAiAr(reg_sb[1]);
				reg_c[1][1][1] += ArArBrBr(reg_sa[1]) * BrBiBrBi(reg_sb[1]);
				reg_c[1][1][1] += ArAiBrBi(reg_na[1]) * BiBrBiBr(reg_sb[1]);

			}  // end loop Rk
#endif
		}	   // end Loop GK
	}

	{
		// column offset by ldc

		// alpha phase
		if (alpha_phase) {
			reg_c[0][0][0] = reg_factor.xyxy * reg_c[0][0][0].xxzz + reg_nfactor.xyxy * reg_c[0][0][0].yyww;
			reg_c[0][1][0] = reg_factor.xyxy * reg_c[0][1][0].xxzz + reg_nfactor.xyxy * reg_c[0][1][0].yyww;
			reg_c[1][0][0] = reg_factor.xyxy * reg_c[1][0][0].xxzz + reg_nfactor.xyxy * reg_c[1][0][0].yyww;
			reg_c[1][1][0] = reg_factor.xyxy * reg_c[1][1][0].xxzz + reg_nfactor.xyxy * reg_c[1][1][0].yyww;
			reg_c[0][0][1] = reg_factor.xyxy * reg_c[0][0][1].xxzz + reg_nfactor.xyxy * reg_c[0][0][1].yyww;
			reg_c[0][1][1] = reg_factor.xyxy * reg_c[0][1][1].xxzz + reg_nfactor.xyxy * reg_c[0][1][1].yyww;
			reg_c[1][0][1] = reg_factor.xyxy * reg_c[1][0][1].xxzz + reg_nfactor.xyxy * reg_c[1][0][1].yyww;
			reg_c[1][1][1] = reg_factor.xyxy * reg_c[1][1][1].xxzz + reg_nfactor.xyxy * reg_c[1][1][1].yyww;
		}

		const int4 glbmc_offset = (int4)((0),					  // part 00
										 (0 + 16 * 2 * ldc),	  // part 01
										 (16 * 2 + 0),			  // part 10
										 (16 * 2 + 16 * 2 * ldc)  // part 11
		);
		const int4 submc_offset_l = glbmc_offset + (int4)(IdxGm + IdxGn * ldc) + (int4)(TIDLx * 2 + TIDLy * 2 * ldc);
		const int4 submc_offset_r = submc_offset_l + (int4)(ldc);
		// conditonal loading
		const int4 row_mc = (int4)(IdxGm) + (int4)(TIDLx * 2) +
							(int4)(0,		// c00
								   0,		// c01
								   16 * 2,	// c10
								   16 * 2	// c11
							);
		const int4 col_mc = (int4)(IdxGn) + (int4)(TIDLy * 2) +
							(int4)(0,		// c00
								   16 * 2,	// c01
								   0,		// c10
								   16 * 2	// c11
							);

		const int4 load_data_l = (row_mc < (int4)(m)) && ((col_mc + (int4)(0)) < (int4)(n));
		const int4 load_data_r = (row_mc < (int4)(m)) && ((col_mc + (int4)(1)) < (int4)(n));

		// * left partition
		// add [global submatrix offset] and [local submatrix offset]
		__private float4 reg_mc[8];
		reg_mc[0] = (float4)(0, 0, 0, 0);
		reg_mc[1] = (float4)(0, 0, 0, 0);
		reg_mc[2] = (float4)(0, 0, 0, 0);
		reg_mc[3] = (float4)(0, 0, 0, 0);
		reg_mc[4] = (float4)(0, 0, 0, 0);
		reg_mc[5] = (float4)(0, 0, 0, 0);
		reg_mc[6] = (float4)(0, 0, 0, 0);
		reg_mc[7] = (float4)(0, 0, 0, 0);

		const int4 offset_c = (int4)(0, 1, 0, 1);
		const int4 load_c_elem = (row_mc + offset_c) < m;
		
		const int4 row_id = (row_mc + offset_c);
		const int4 col_id = (col_mc + (int4)(0,0,1,1));

		const int4 ref = load_c_elem;

		if (cmem_phase) {
			// * left partition
			if (load_data_l.x) {
				// reg_mc[0] = mat_c[submc_offset_l.x];				 // c00
				if (load_c_elem.x) reg_mc[0].xy = mat_c[submc_offset_l.x + offset_c.x].xy;
				if (load_c_elem.y) reg_mc[0].zw = mat_c[submc_offset_l.x + offset_c.y].xy;
			}
			if (load_data_l.y) {
				// reg_mc[1] = mat_c[submc_offset_l.y];				 // c01
				if (load_c_elem.x) reg_mc[1].xy = mat_c[submc_offset_l.y + offset_c.x].xy;
				if (load_c_elem.y) reg_mc[1].zw = mat_c[submc_offset_l.y + offset_c.y].xy;

/*
				float4 ref = reg_c[0][1][0];
				printf("%2u,%2u = c[%d] = (%f,%f), c[%d] = (%f,%f)\n", TIDLx, TIDLy, submc_offset_l.y + offset_c.x, ref.x, ref.y,
					   submc_offset_l.y + offset_c.y, ref.z, ref.w);
*/

			}
			if (load_data_l.z) {
				// reg_mc[2] = mat_c[submc_offset_l.z];				 // c10
				if (load_c_elem.z) reg_mc[2].xy = mat_c[submc_offset_l.z + offset_c.z].xy;
				if (load_c_elem.w) reg_mc[2].zw = mat_c[submc_offset_l.z + offset_c.w].xy;
			}
			if (load_data_l.w) {
				// reg_mc[3] = mat_c[submc_offset_l.w];	 // c11
				if (load_c_elem.z) reg_mc[3].xy = mat_c[submc_offset_l.w + offset_c.z].xy;
				if (load_c_elem.w) reg_mc[3].zw = mat_c[submc_offset_l.w + offset_c.w].xy;
			}
			// * right partition
			// if (load_data_r.x) reg_mc[4] = mat_c[submc_offset_r.x];
			// if (load_data_r.y) reg_mc[5] = mat_c[submc_offset_r.y];
			// if (load_data_r.z) reg_mc[6] = mat_c[submc_offset_r.z];
			// if (load_data_r.w) reg_mc[7] = mat_c[submc_offset_r.w];
			if (load_data_r.x) {
				// reg_mc[0] = mat_c[submc_offset_l.x];				 // c00
				if (load_c_elem.x) reg_mc[4].xy = mat_c[submc_offset_r.x + offset_c.x].xy;
				if (load_c_elem.y) reg_mc[4].zw = mat_c[submc_offset_r.x + offset_c.y].xy;
			}
			if (load_data_r.y) {
				// reg_mc[1] = mat_c[submc_offset_l.y];				 // c01
				if (load_c_elem.x) reg_mc[5].xy = mat_c[submc_offset_r.y + offset_c.x].xy;
				if (load_c_elem.y) reg_mc[5].zw = mat_c[submc_offset_r.y + offset_c.y].xy;
			}
			if (load_data_r.z) {
				// reg_mc[2] = mat_c[submc_offset_l.z];				 // c10
				if (load_c_elem.z) reg_mc[6].xy = mat_c[submc_offset_r.z + offset_c.z].xy;
				if (load_c_elem.w) reg_mc[6].zw = mat_c[submc_offset_r.z + offset_c.w].xy;
			}
			if (load_data_r.w) {
				// reg_mc[3] = mat_c[submc_offset_l.w];	 // c11
				if (load_c_elem.z) reg_mc[7].xy = mat_c[submc_offset_r.w + offset_c.z].xy;
				if (load_c_elem.w) reg_mc[7].zw = mat_c[submc_offset_r.w + offset_c.w].xy;
			}
			barrier(CLK_LOCAL_MEM_FENCE);
		}

		// beta phase
		if (beta_phase) {
			reg_mc[0] = reg_factor.zwzw * reg_mc[0].xxzz + reg_nfactor.zwzw * reg_mc[0].yyww;
			reg_mc[1] = reg_factor.zwzw * reg_mc[1].xxzz + reg_nfactor.zwzw * reg_mc[1].yyww;
			reg_mc[2] = reg_factor.zwzw * reg_mc[2].xxzz + reg_nfactor.zwzw * reg_mc[2].yyww;
			reg_mc[3] = reg_factor.zwzw * reg_mc[3].xxzz + reg_nfactor.zwzw * reg_mc[3].yyww;
			reg_mc[4] = reg_factor.zwzw * reg_mc[4].xxzz + reg_nfactor.zwzw * reg_mc[4].yyww;
			reg_mc[5] = reg_factor.zwzw * reg_mc[5].xxzz + reg_nfactor.zwzw * reg_mc[5].yyww;
			reg_mc[6] = reg_factor.zwzw * reg_mc[6].xxzz + reg_nfactor.zwzw * reg_mc[6].yyww;
			reg_mc[7] = reg_factor.zwzw * reg_mc[7].xxzz + reg_nfactor.zwzw * reg_mc[7].yyww;
		}
		// combine
		reg_c[0][0][0] += reg_mc[0];
		reg_c[0][1][0] += reg_mc[1];
		reg_c[1][0][0] += reg_mc[2];
		reg_c[1][1][0] += reg_mc[3];
		reg_c[0][0][1] += reg_mc[4];
		reg_c[0][1][1] += reg_mc[5];
		reg_c[1][0][1] += reg_mc[6];
		reg_c[1][1][1] += reg_mc[7];

		//L  对角元素的虚部置0
		int2 judge = (int2)(row_id.x, row_id.y) == (int2)(col_id.x);//00
		reg_c[0][0][0] = select(reg_c[0][0][0], (float4)(reg_c[0][0][0].x, 0.0, reg_c[0][0][0].z, 0.0), judge.xxyy);
		// if((judge.x==-1&&row_id.x==368)||(judge.y==-1&&row_id.y==368)){
		// 	printf("%f %f %f %f\n",reg_c[0][0][0].x,reg_c[0][0][0].y,reg_c[0][0][0].z,reg_c[0][0][0].w);
		// }

		judge = (int2)(row_id.x, row_id.y) == (int2)(col_id.y);//01
		reg_c[0][1][0] = select(reg_c[0][1][0], (float4)(reg_c[0][1][0].x, 0.0, reg_c[0][1][0].z, 0.0), judge.xxyy);


		judge = (int2)(row_id.z, row_id.w) == (int2)(col_id.x);//10
		reg_c[1][0][0] = select(reg_c[1][0][0], (float4)(reg_c[1][0][0].x, 0.0, reg_c[1][0][0].z, 0.0), judge.xxyy);



		judge = (int2)(row_id.z, row_id.w) == (int2)(col_id.y);//11
		reg_c[1][1][0] = select(reg_c[1][1][0], (float4)(reg_c[1][1][0].x, 0.0, reg_c[1][1][0].z, 0.0), judge.xxyy);

		//R
		judge = (int2)(row_id.x, row_id.y) == (int2)(col_id.z);//00
		reg_c[0][0][1] = select(reg_c[0][0][1], (float4)(reg_c[0][0][1].x, 0.0, reg_c[0][0][1].z, 0.0), judge.xxyy);

		judge = (int2)(row_id.x, row_id.y) == (int2)(col_id.w);//01
		reg_c[0][1][1] = select(reg_c[0][1][1], (float4)(reg_c[0][1][1].x, 0.0, reg_c[0][1][1].z, 0.0), judge.xxyy);

		judge = (int2)(row_id.z, row_id.w) == (int2)(col_id.z);//10
		reg_c[1][0][1] = select(reg_c[1][0][1], (float4)(reg_c[1][0][1].x, 0.0, reg_c[1][0][1].z, 0.0), judge.xxyy);

		judge = (int2)(row_id.z, row_id.w) == (int2)(col_id.w);//11
		reg_c[1][1][1] = select( reg_c[1][1][1], (float4)(reg_c[1][1][1].x, 0.0, reg_c[1][1][1].z, 0.0), judge.xxyy);

		//将数据存储到global内存中,该kernel只将上三角的数据存储到global
		if (load_data_l.x) {
			// reg_mc[0] = mat_c[submc_offset_l.x];				 // c00
			if (load_c_elem.x && row_id.x<=col_id.x) mat_c[submc_offset_l.x + offset_c.x] = reg_c[0][0][0].xy;
			if (load_c_elem.y && row_id.y<=col_id.x) mat_c[submc_offset_l.x + offset_c.y] = reg_c[0][0][0].zw;

			/*
						if (TIDLx == wx && TIDLy == wy) {
							//printf("load %f,%f,%f,%f\n", reg_c[0][0][0].x, reg_c[0][0][0].y, reg_c[0][0][0].z, reg_c[0][0][0].w);
							int4 ref = submc_offset_l + offset_c;
							printf("offset %d,%d,%d,%d\n", ref.x, ref.y, ref.z, ref.w);
						}
			*/
			//printf("P00[%u,%u] write %d  -> %d,%d\n", TIDGx, TIDGy, submc_offset_l.x, load_c_elem.x, load_c_elem.y);
		}
		if (load_data_l.y) {
			// reg_mc[1] = mat_c[submc_offset_l.y];				 // c01
			if (load_c_elem.x && row_id.x <= col_id.y) mat_c[submc_offset_l.y + offset_c.x] = reg_c[0][1][0].xy;
			if (load_c_elem.y && row_id.y <= col_id.y) mat_c[submc_offset_l.y + offset_c.y] = reg_c[0][1][0].zw;

			//printf("P01[%u,%u] write %d  -> %d,%d\n", TIDGx, TIDGy, submc_offset_l.y, load_c_elem.x, load_c_elem.y);
		}
		if (load_data_l.z) {
			// reg_mc[2] = mat_c[submc_offset_l.z];				 // c10
			if (load_c_elem.z && row_id.z <= col_id.x) mat_c[submc_offset_l.z + offset_c.z] = reg_c[1][0][0].xy;
			if (load_c_elem.w && row_id.w <= col_id.x) mat_c[submc_offset_l.z + offset_c.w] = reg_c[1][0][0].zw;

			//printf("P10[%u,%u] write %d  -> %d,%d\n", TIDGx, TIDGy, submc_offset_l.z, load_c_elem.x, load_c_elem.y);
		}
		if (load_data_l.w) {
			// reg_mc[3] = mat_c[submc_offset_l.w];	 // c11
			if (load_c_elem.z && row_id.z <= col_id.y) mat_c[submc_offset_l.w + offset_c.z] = reg_c[1][1][0].xy;
			if (load_c_elem.w && row_id.w <= col_id.y) mat_c[submc_offset_l.w + offset_c.w] = reg_c[1][1][0].zw;

			//printf("P11[%u,%u] write %d  -> %d,%d\n", TIDGx, TIDGy, submc_offset_l.w, load_c_elem.x, load_c_elem.y);
		}
		// * right partition
		// if (load_data_r.x) mat_c[submc_offset_r.x] = reg_c[0][0][1];
		// if (load_data_r.y) mat_c[submc_offset_r.y] = reg_c[0][1][1];
		// if (load_data_r.z) mat_c[submc_offset_r.z] = reg_c[1][0][1];
		// if (load_data_r.w) mat_c[submc_offset_r.w] = reg_c[1][1][1];
		if (load_data_r.x) {
			// reg_mc[0] = mat_c[submc_offset_l.x];				 // c00
			if (load_c_elem.x && row_id.x<=col_id.z) mat_c[submc_offset_r.x + offset_c.x] = reg_c[0][0][1].xy;
			if (load_c_elem.y && row_id.y<=col_id.z) mat_c[submc_offset_r.x + offset_c.y] = reg_c[0][0][1].zw;
		}
		if (load_data_r.y) {

			if (load_c_elem.x && row_id.x<=col_id.w) mat_c[submc_offset_r.y + offset_c.x] = reg_c[0][1][1].xy;
			if (load_c_elem.y && row_id.y<=col_id.w) mat_c[submc_offset_r.y + offset_c.y] = reg_c[0][1][1].zw;

			//printf("P01R[%u,%u] write %d -> %d,%d\n", TIDGx, TIDGy, submc_offset_r.y, load_c_elem.x, load_c_elem.y);
		}
		if (load_data_r.z) {
			// reg_mc[2] = mat_c[submc_offset_l.z];				 // c10
			if (load_c_elem.z && row_id.z<=col_id.z) mat_c[submc_offset_r.z + offset_c.z] = reg_c[1][0][1].xy;
			if (load_c_elem.w && row_id.w<=col_id.z) mat_c[submc_offset_r.z + offset_c.w] = reg_c[1][0][1].zw;
			//printf("P10R[%u,%u] write %d -> %d,%d\n", TIDGx, TIDGy, submc_offset_r.z, load_c_elem.x, load_c_elem.y);
		}
		if (load_data_r.w) {
			// reg_mc[3] = mat_c[submc_offset_l.w];	 // c11
			if (load_c_elem.z && row_id.z<=col_id.w) mat_c[submc_offset_r.w + offset_c.z] = reg_c[1][1][1].xy;
			if (load_c_elem.w && row_id.w<=col_id.w) mat_c[submc_offset_r.w + offset_c.w] = reg_c[1][1][1].zw;
			//printf("P11R[%u,%u] write %d -> %d,%d\n", TIDGx, TIDGy, submc_offset_r.w, load_c_elem.x, load_c_elem.y);
		}
		barrier(CLK_LOCAL_MEM_FENCE);
	}
	barrier(CLK_LOCAL_MEM_FENCE);
#endif
}


#endif

)";
