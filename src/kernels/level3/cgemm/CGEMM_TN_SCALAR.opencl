#pragma once
#define CGEMM_TN_LThreadX 16
#define CGEMM_TN_LThreadY 16

#define CGEMM_TN_LBSizeDX 64
#define CGEMM_TN_LBSizeDY 64
#define CGEMM_TN_LBSizeDK 16
#define KER_ALIGNED_PACKED_BLOCKED "KernelCGEMM_TN_PackedAlignedOpt"
#define KER_NORMAL "KernelCGEMM_TN_NOTPackedAlignedNOTOpt"
static const char *CGEMMTNSource = R"(
#define realM float4
#define realN float4
#define real float
#define WARP_X 16
#define WARP_Y 16
#define M_DIM 8
#define N_DIM 8
#define K_DIM_SIZE 16
#define N_DIM_SIZE 16
#define C_BLOCK_SIZE 64
#define VEC_DIM_M 4
#define VEC_DIM_K 2

#define CGEMM_NT_LThreadX 16
#define CGEMM_NT_LThreadY 16

#define CGEMM_NT_LBSizeDX 64
#define CGEMM_NT_LBSizeDY 64
#define CGEMM_NT_LBSizeDK 16

#define CGEMM_OP (__FILE__)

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
//向量化整数倍版本，目前整数倍情况下调用该kernel
__kernel void KernelCGEMM_TN_PackedAlignedOpt(
	///////////////////////////////////
	const int m, const int n, const int k,
	////////////////////////////////////////
	__global const float4 *mat_a0, __global const float4 *mat_b0, __global const float4 *mat_c0,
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
	const int im_sign_a, const int im_sign_b,const int a_offset, const int b_offset, const int c_offset)
{
	const float4 *mat_a = mat_a0 + a_offset/2;
	const float4 *mat_b = mat_b0 + b_offset/2;
	const float4 *mat_c = mat_c0 + c_offset/2;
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

	const uint LocalLinearID = TIDLx + TIDLy * 16;

	// printf("linear id = %u\n", LocalLinearID);

	const uint4 ThreadRemap = (uint4)(LocalLinearID % 8, LocalLinearID / 8, LocalLinearID % 8, LocalLinearID / 8);
#define TIDMBLx ThreadRemap.x
#define TIDMBLy ThreadRemap.y
#define TIDMALx ThreadRemap.z
#define TIDMALy ThreadRemap.w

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

	IdxGm = GPIDGx * CGEMM_NT_LBSizeDX;
	IdxGn = GPIDGy * CGEMM_NT_LBSizeDY;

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
		for (IdxGk = 0; IdxGk < k; IdxGk += LKBatch) {
			// global to local
			{
				__private float4 reg_ma[LMNPart];
				__private float4 reg_mb[LMNPart];
				// load_T submatrix A (TIDX to contiguous dimension) (M)
				int glbma_offset = V4Offset(IdxGm * lda + IdxGk);
				int locma_offset = V4Offset(TIDMALy * lda + TIDMALx * 2);  // one float4 for each thread

				// load_N submatrix B (TIDX to contiguous dimension) (N)
				int glbmb_offset = V4Offset(IdxGk + IdxGn * ldb);
				int locmb_offset = V4Offset(TIDMBLx * 2 + TIDMBLy * ldb);

				reg_ma[0] = mat_a[glbma_offset + locma_offset + V4Offset(0 * lda)];
				reg_ma[1] = mat_a[glbma_offset + locma_offset + V4Offset(32 * lda)];

				// reg_mb[0] = mat_b[glbmb_offset + locmb_offset + V4Offset(0)];
				// reg_mb[1] = mat_b[glbmb_offset + locmb_offset + V4Offset(32)];
				reg_mb[0] = mat_b[glbmb_offset + locmb_offset + V4Offset(0 * ldb)];
				reg_mb[1] = mat_b[glbmb_offset + locmb_offset + V4Offset(32 * ldb)];


				reg_ma[0] = reg_ma[0] * ConjAdjustA;
				reg_ma[1] = reg_ma[1] * ConjAdjustA;
				reg_mb[0] = reg_mb[0] * ConjAdjustB;
				reg_mb[1] = reg_mb[1] * ConjAdjustB;

				// commit to local
				// loc_ma[0][TIDLy][TIDLx] = reg_ma[0];
				// loc_ma[1][TIDLy][TIDLx] = reg_ma[1];
				// transpose to local A
				float2 *dst_la0 = (float2 *)(&loc_ma[0][0][0]);
				dst_la0[TIDMALy + TIDMALx * 2 * 32 + 00] = reg_ma[0].xy;
				dst_la0[TIDMALy + TIDMALx * 2 * 32 + 32] = reg_ma[0].zw;

				float2 *dst_la1 = (float2 *)(&loc_ma[1][0][0]);
				dst_la1[TIDMALy + TIDMALx * 2 * 32 + 00] = reg_ma[1].xy;
				dst_la1[TIDMALy + TIDMALx * 2 * 32 + 32] = reg_ma[1].zw;

				// transpose to local B
				// loc_mb[0][TIDLy][TIDLx] = reg_mb[0];
				// loc_mb[1][TIDLy][TIDLx] = reg_mb[1];
				float2 *dst_lb0 = (float2 *)(&loc_mb[0][0][0]);
				dst_lb0[TIDMBLx * 2 * 32 + 0 + TIDMBLy] = reg_mb[0].xy;
				dst_lb0[TIDMBLx * 2 * 32 + 32 + TIDMBLy] = reg_mb[0].zw;

				float2 *dst_lb1 = (float2 *)(&loc_mb[1][0][0]);
				dst_lb1[TIDMBLx * 2 * 32 + 0 + TIDMBLy] = reg_mb[1].xy;
				dst_lb1[TIDMBLx * 2 * 32 + 32 + TIDMBLy] = reg_mb[1].zw;

				//				loc_mb[0][TIDLy][TIDLx] = reg_mb[0];
				//				loc_mb[1][TIDLy][TIDLx] = reg_mb[1];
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

		}  // end Loop GK
	}
	// WRITE BACK
	{
		// column offset by ldc
		const int4 glbmc_offset = (int4)(V4Offset(0),					  // part 00
										 V4Offset(0 + 16 * 2 * ldc),	  // part 01
										 V4Offset(16 * 2 + 0),			  // part 10
										 V4Offset(16 * 2 + 16 * 2 * ldc)  // part 11
		);

		const int4 submc_offset_l = glbmc_offset + V4Offset(IdxGm + IdxGn * ldc) + V4Offset(TIDLx * 2 + TIDLy * 2 * ldc);
		const int4 submc_offset_r = submc_offset_l + V4Offset(ldc);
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
		__private float4 reg_mc[8];
		reg_mc[0] = (float4)(0, 0, 0, 0);
		reg_mc[1] = (float4)(0, 0, 0, 0);
		reg_mc[2] = (float4)(0, 0, 0, 0);
		reg_mc[3] = (float4)(0, 0, 0, 0);
		reg_mc[4] = (float4)(0, 0, 0, 0);
		reg_mc[5] = (float4)(0, 0, 0, 0);
		reg_mc[6] = (float4)(0, 0, 0, 0);
		reg_mc[7] = (float4)(0, 0, 0, 0);
		if (cmem_phase) {
			// * left partition
			// add [global submatrix offset] and [local submatrix offset]
			reg_mc[0] = mat_c[submc_offset_l.x];
			reg_mc[1] = mat_c[submc_offset_l.y];
			reg_mc[2] = mat_c[submc_offset_l.z];
			reg_mc[3] = mat_c[submc_offset_l.w];
			// * right partition
			reg_mc[4] = mat_c[submc_offset_r.x];
			reg_mc[5] = mat_c[submc_offset_r.y];
			reg_mc[6] = mat_c[submc_offset_r.z];
			reg_mc[7] = mat_c[submc_offset_r.w];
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

		// global write back
		// add [global submatrix offset] and [local submatrix offset]
		mat_c[submc_offset_l.x] = reg_c[0][0][0];
		mat_c[submc_offset_l.y] = reg_c[0][1][0];
		mat_c[submc_offset_l.z] = reg_c[1][0][0];
		mat_c[submc_offset_l.w] = reg_c[1][1][0];
		// * right partition
		mat_c[submc_offset_r.x] = reg_c[0][0][1];
		mat_c[submc_offset_r.y] = reg_c[0][1][1];
		mat_c[submc_offset_r.z] = reg_c[1][0][1];
		mat_c[submc_offset_r.w] = reg_c[1][1][1];
	}
	barrier(CLK_LOCAL_MEM_FENCE);
#endif
}
//标量非整数版本，目前没有调用因为在复数情况下标量版本相对于向量化版本没有优势部分情况会慢。
__kernel void KernelCGEMM_TN_PackedAlignedOpt_scalar(
    const int kSizeM, const int kSizeN, const int kSizeK,
	__global const float4 *agm, __global const float4 *bgm, __global const float4 *cgm,
	const int a_ld, const int b_ld, const int c_ld,
	const float alpha_re, const float alpha_im,
	const float beta_re, const float beta_im,
	const int skip,
	const int cmem_phase, const int alpha_phase, const int beta_phase, const int compute_phase,
	const int im_sign_a, const int im_sign_b,const int a_offset, const int b_offset, const int c_offset){

       const int4 group_th_index = (int4)(get_group_id(0), get_group_id(1), get_local_id(0), get_local_id(1));
#define block_index_x group_th_index.y
#define block_index_y group_th_index.x
#define thread_index_x group_th_index.w
#define thread_index_y group_th_index.z
		const int lid = get_local_linear_id();
		const int thread_x = lid / WARP_X;
        const int thread_y = lid % WARP_Y;
		
        const float4 SignAdjust = (float4)(-1, 1, -1, 1);

        __private realM cpd[M_DIM];
        for(int i = 0;i < M_DIM; ++i){
            cpd[i] = (realM)(0.0f,0.0f,0.0f,0.0f);
        }
        
        __local float4 alm[C_BLOCK_SIZE * N_DIM_SIZE / 2];
		__local float4 blm[C_BLOCK_SIZE * N_DIM_SIZE / 2];
		barrier(CLK_LOCAL_MEM_FENCE);
        float2* g_agm_ptr = (float2*)agm;
        float2* g_bgm_ptr = (float2*)bgm;
		for(int ki = 0;ki < kSizeK; ki += K_DIM_SIZE)
		{
            __private float4 apd0[2];
            apd0[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
            apd0[1] = (float4)(0.0f,0.0f,0.0f,0.0f);
			const float4 ConjAdjust = (float4)(1, im_sign_a, 1, im_sign_b);
#define ConjAdjustA ConjAdjust.xyxy 
#define ConjAdjustB ConjAdjust.zwzw

            const int a_tmp_index = (ki + thread_y) + (block_index_y * C_BLOCK_SIZE + thread_x) * a_ld + a_offset;
            int4 delta   = (int4)(0,16,32,48);
            int4 tmp4 = delta * a_ld + (int4)a_tmp_index;
			apd0[0].xy = g_agm_ptr[tmp4.x];
			apd0[0].zw = g_agm_ptr[tmp4.y];
			apd0[1].xy = g_agm_ptr[tmp4.z];
			apd0[1].zw = g_agm_ptr[tmp4.w];
			apd0[0] *= ConjAdjustA;
			apd0[1] *= ConjAdjustA;

			alm[(thread_y) * 32 + thread_x] = apd0[0];
			alm[(thread_y) * 32 + thread_x + 16] = apd0[1];

            const int b_tmp_index = (ki + thread_y) + (block_index_x * C_BLOCK_SIZE + thread_x) * b_ld + b_offset;
			tmp4 = delta * b_ld + (int4)b_tmp_index;
			apd0[0].xy = g_bgm_ptr[tmp4.x];
			apd0[0].zw = g_bgm_ptr[tmp4.y];
			apd0[1].xy = g_bgm_ptr[tmp4.z];
			apd0[1].zw = g_bgm_ptr[tmp4.w];

			apd0[0] *= ConjAdjustB;
			apd0[1] *= ConjAdjustB;

			blm[(thread_y) * 32 + thread_x] = apd0[0];
			blm[(thread_y) * 32 + thread_x + 16] = apd0[1];
            barrier(CLK_LOCAL_MEM_FENCE);

            for(int kk = 0;kk < K_DIM_SIZE; kk++){
				__private float4 apd0 = alm[kk * 32 + thread_y];
				__private float4 apd1 = alm[kk * 32 + thread_y + 16];
				__private float4 bpd0 = blm[kk * 32 + thread_x];
				__private float4 bpd1 = blm[kk * 32 + thread_x + 16];

                __private float4 reg_na0 = AiAiBiBi(apd0) * SignAdjust;
				__private float4 reg_na1 = AiAiBiBi(apd1) * SignAdjust;

				// C00 := A0 @ B0
				cpd[0] += ArArBrBr(apd0)    * ArAiArAi(bpd0);
				cpd[0] += ArAiBrBi(reg_na0) * AiArAiAr(bpd0);
				cpd[1] += ArArBrBr(apd0)    * BrBiBrBi(bpd0);
				cpd[1] += ArAiBrBi(reg_na0) * BiBrBiBr(bpd0);
				// C01 := A1 @ B0
				cpd[2] += ArArBrBr(apd1)    * ArAiArAi(bpd0);
				cpd[2] += ArAiBrBi(reg_na1) * AiArAiAr(bpd0);
				cpd[3] += ArArBrBr(apd1)    * BrBiBrBi(bpd0);
				cpd[3] += ArAiBrBi(reg_na1) * BiBrBiBr(bpd0);
				// C10 := A0 @ B1
				cpd[4] += ArArBrBr(apd0)    * ArAiArAi(bpd1);
				cpd[4] += ArAiBrBi(reg_na0) * AiArAiAr(bpd1);
				cpd[5] += ArArBrBr(apd0)    * BrBiBrBi(bpd1);
				cpd[5] += ArAiBrBi(reg_na0) * BiBrBiBr(bpd1);
				// C11 := A1 @ B1
				cpd[6] += ArArBrBr(apd1)    * ArAiArAi(bpd1);
				cpd[6] += ArAiBrBi(reg_na1) * AiArAiAr(bpd1);
				cpd[7] += ArArBrBr(apd1)    * BrBiBrBi(bpd1);
				cpd[7] += ArAiBrBi(reg_na1) * BiBrBiBr(bpd1);
			}
			barrier(CLK_LOCAL_MEM_FENCE);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        int g_index = (block_index_x * C_BLOCK_SIZE + thread_x) * c_ld  + thread_y + block_index_y * C_BLOCK_SIZE + c_offset;
        const int4 step_index   = (int4)(0,(16) * c_ld,(32) * c_ld,(48) * c_ld);
        float2* g_cgm_ptr = (float2*)cgm;
        int4 tmp_index = (int4)(g_index, g_index + 16, g_index + 32, g_index + 48);
		const float4 reg_factor = (float4)(alpha_re, alpha_im, beta_re, beta_im);
		const float4 reg_nfactor = (float4)(-alpha_im, alpha_re, -beta_im, beta_re);

		

		cpd[0] = reg_factor.xyxy * cpd[0].xxzz + reg_nfactor.xyxy * cpd[0].yyww;
		cpd[1] = reg_factor.xyxy * cpd[1].xxzz + reg_nfactor.xyxy * cpd[1].yyww;
		cpd[2] = reg_factor.xyxy * cpd[2].xxzz + reg_nfactor.xyxy * cpd[2].yyww;
		cpd[3] = reg_factor.xyxy * cpd[3].xxzz + reg_nfactor.xyxy * cpd[3].yyww;
		cpd[4] = reg_factor.xyxy * cpd[4].xxzz + reg_nfactor.xyxy * cpd[4].yyww;
		cpd[5] = reg_factor.xyxy * cpd[5].xxzz + reg_nfactor.xyxy * cpd[5].yyww;
		cpd[6] = reg_factor.xyxy * cpd[6].xxzz + reg_nfactor.xyxy * cpd[6].yyww;
		cpd[7] = reg_factor.xyxy * cpd[7].xxzz + reg_nfactor.xyxy * cpd[7].yyww;
		
		__private float4 reg_mc[8];
		reg_mc[0].xy   = g_cgm_ptr[tmp_index.x + step_index.x] ;
        reg_mc[1].xy   = g_cgm_ptr[tmp_index.x + step_index.y] ;
        reg_mc[4].xy   = g_cgm_ptr[tmp_index.x + step_index.z] ;
        reg_mc[5].xy   = g_cgm_ptr[tmp_index.x + step_index.w] ;
		reg_mc[0].zw   = g_cgm_ptr[tmp_index.y + step_index.x] ;
        reg_mc[1].zw   = g_cgm_ptr[tmp_index.y + step_index.y] ;
        reg_mc[4].zw   = g_cgm_ptr[tmp_index.y + step_index.z] ;
        reg_mc[5].zw   = g_cgm_ptr[tmp_index.y + step_index.w] ;

		reg_mc[2].xy   = g_cgm_ptr[tmp_index.z + step_index.x] ;
        reg_mc[3].xy   = g_cgm_ptr[tmp_index.z + step_index.y] ;
        reg_mc[6].xy   = g_cgm_ptr[tmp_index.z + step_index.z] ;
        reg_mc[7].xy   = g_cgm_ptr[tmp_index.z + step_index.w] ;
		reg_mc[2].zw   = g_cgm_ptr[tmp_index.w + step_index.x] ;
        reg_mc[3].zw   = g_cgm_ptr[tmp_index.w + step_index.y] ;
        reg_mc[6].zw   = g_cgm_ptr[tmp_index.w + step_index.z] ;
        reg_mc[7].zw   = g_cgm_ptr[tmp_index.w + step_index.w] ;

		reg_mc[0] = reg_factor.zwzw * reg_mc[0].xxzz + reg_nfactor.zwzw * reg_mc[0].yyww;
		reg_mc[1] = reg_factor.zwzw * reg_mc[1].xxzz + reg_nfactor.zwzw * reg_mc[1].yyww;
		reg_mc[2] = reg_factor.zwzw * reg_mc[2].xxzz + reg_nfactor.zwzw * reg_mc[2].yyww;
		reg_mc[3] = reg_factor.zwzw * reg_mc[3].xxzz + reg_nfactor.zwzw * reg_mc[3].yyww;
		reg_mc[4] = reg_factor.zwzw * reg_mc[4].xxzz + reg_nfactor.zwzw * reg_mc[4].yyww;
		reg_mc[5] = reg_factor.zwzw * reg_mc[5].xxzz + reg_nfactor.zwzw * reg_mc[5].yyww;
		reg_mc[6] = reg_factor.zwzw * reg_mc[6].xxzz + reg_nfactor.zwzw * reg_mc[6].yyww;
		reg_mc[7] = reg_factor.zwzw * reg_mc[7].xxzz + reg_nfactor.zwzw * reg_mc[7].yyww;
		

		// combine
		cpd[0] += reg_mc[0];
		cpd[1] += reg_mc[1];
		cpd[2] += reg_mc[2];
		cpd[3] += reg_mc[3];
		cpd[4] += reg_mc[4];
		cpd[5] += reg_mc[5];
		cpd[6] += reg_mc[6];
		cpd[7] += reg_mc[7];


		g_cgm_ptr[tmp_index.x + step_index.x] = cpd[0].xy;
        g_cgm_ptr[tmp_index.x + step_index.y] = cpd[1].xy;
        g_cgm_ptr[tmp_index.x + step_index.z] = cpd[4].xy;
        g_cgm_ptr[tmp_index.x + step_index.w] = cpd[5].xy;
		g_cgm_ptr[tmp_index.y + step_index.x] = cpd[0].zw;
        g_cgm_ptr[tmp_index.y + step_index.y] = cpd[1].zw;
        g_cgm_ptr[tmp_index.y + step_index.z] = cpd[4].zw;
        g_cgm_ptr[tmp_index.y + step_index.w] = cpd[5].zw;

		g_cgm_ptr[tmp_index.z + step_index.x] = cpd[2].xy;
        g_cgm_ptr[tmp_index.z + step_index.y] = cpd[3].xy;
        g_cgm_ptr[tmp_index.z + step_index.z] = cpd[6].xy;
        g_cgm_ptr[tmp_index.z + step_index.w] = cpd[7].xy;
		g_cgm_ptr[tmp_index.w + step_index.x] = cpd[2].zw;
        g_cgm_ptr[tmp_index.w + step_index.y] = cpd[3].zw;
        g_cgm_ptr[tmp_index.w + step_index.z] = cpd[6].zw;
        g_cgm_ptr[tmp_index.w + step_index.w] = cpd[7].zw;
}
/*标量版本非整数倍kernel，针对非整数倍情况下向量化版本存在50%local memorybank带宽浪费的问题优化增加的新的标量版本实现的非整数倍kernel
整数倍时依然调用上述原始的向量化版本kernel*/
__kernel void KernelCGEMM_TN_NOTPackedAlignedNOTOpt(
    const int kSizeM, const int kSizeN, const int kSizeK,
	__global const float4 *agm, __global const float4 *bgm, __global const float4 *cgm,
	const int a_ld, const int b_ld, const int c_ld,
	const float alpha_re, const float alpha_im,
	const float beta_re, const float beta_im,
	const int skip,
	const int cmem_phase, const int alpha_phase, const int beta_phase, const int compute_phase,
	const int im_sign_a, const int im_sign_b, const int a_offset, const int b_offset, const int c_offset){
       const int4 group_th_index = (int4)(get_group_id(0), get_group_id(1), get_local_id(0), get_local_id(1));
#define block_index_x group_th_index.y
#define block_index_y group_th_index.x
#define thread_index_x group_th_index.w
#define thread_index_y group_th_index.z
		const int lid = get_local_linear_id();
		const int thread_x = lid / WARP_X;
        const int thread_y = lid % WARP_Y;
		
        const float4 SignAdjust = (float4)(-1, 1, -1, 1);

        __private realM cpd[M_DIM];
        for(int i = 0;i < M_DIM; ++i){
            cpd[i] = (realM)(0.0f,0.0f,0.0f,0.0f);
        }
        
        __local float4 alm[C_BLOCK_SIZE * N_DIM_SIZE / 2];
		__local float4 blm[C_BLOCK_SIZE * N_DIM_SIZE / 2];
		barrier(CLK_LOCAL_MEM_FENCE);
        float2* g_agm_ptr = (float2*)agm;
        float2* g_bgm_ptr = (float2*)bgm;
		for(int ki = 0;ki < kSizeK; ki += K_DIM_SIZE)
		{
            __private float4 apd0[2];
            apd0[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
            apd0[1] = (float4)(0.0f,0.0f,0.0f,0.0f);
			const float4 ConjAdjust = (float4)(1, im_sign_a, 1, im_sign_b);
#define ConjAdjustA ConjAdjust.xyxy 
#define ConjAdjustB ConjAdjust.zwzw

            const int a_tmp_index = (ki + thread_y) + (block_index_y * C_BLOCK_SIZE + thread_x) * a_ld + a_offset;
			if((ki + thread_y) < kSizeK){
				const int4 x_index = (int4)block_index_y * C_BLOCK_SIZE + thread_x;
				int4 delta   = (int4)(0,16,32,48);
            	int4 tmp4 = delta * a_ld + (int4)a_tmp_index;
				delta += x_index;
                delta = delta < kSizeM;
				if(delta.x) apd0[0].xy = g_agm_ptr[tmp4.x];
				if(delta.y) apd0[0].zw = g_agm_ptr[tmp4.y];
				if(delta.z) apd0[1].xy = g_agm_ptr[tmp4.z];
				if(delta.w) apd0[1].zw = g_agm_ptr[tmp4.w];

				apd0[0] *= ConjAdjustA;
				apd0[1] *= ConjAdjustA;
			}
			alm[(thread_y) * 32 + thread_x] = apd0[0];
			alm[(thread_y) * 32 + thread_x + 16] = apd0[1];

			apd0[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
            apd0[1] = (float4)(0.0f,0.0f,0.0f,0.0f);
            const int b_tmp_index = (ki + thread_y) + (block_index_x * C_BLOCK_SIZE + thread_x) * b_ld + b_offset;
			if((ki + thread_y) < kSizeK){
				const int4 x_index = (int4)block_index_x * C_BLOCK_SIZE + thread_x;
				int4 delta   = (int4)(0,16,32,48);
				int4 tmp4 = delta * b_ld + (int4)b_tmp_index;
				delta += x_index;
                delta = delta < kSizeN;
				if(delta.x) apd0[0].xy = g_bgm_ptr[tmp4.x];
				if(delta.y) apd0[0].zw = g_bgm_ptr[tmp4.y];
				if(delta.z) apd0[1].xy = g_bgm_ptr[tmp4.z];
				if(delta.w) apd0[1].zw = g_bgm_ptr[tmp4.w];	

				apd0[0] *= ConjAdjustB;
				apd0[1] *= ConjAdjustB;
			}
			blm[(thread_y) * 32 + thread_x] = apd0[0];
			blm[(thread_y) * 32 + thread_x + 16] = apd0[1];
            barrier(CLK_LOCAL_MEM_FENCE);
            for(int kk = 0;kk < K_DIM_SIZE; kk++){
				__private float4 apd0 = alm[kk * 32 + thread_y];
				__private float4 apd1 = alm[kk * 32 + thread_y + 16];
				__private float4 bpd0 = blm[kk * 32 + thread_x];
				__private float4 bpd1 = blm[kk * 32 + thread_x + 16];

                __private float4 reg_na0 = AiAiBiBi(apd0) * SignAdjust;
				__private float4 reg_na1 = AiAiBiBi(apd1) * SignAdjust;

				// C00 := A0 @ B0
				cpd[0] += ArArBrBr(apd0)    * ArAiArAi(bpd0);
				cpd[0] += ArAiBrBi(reg_na0) * AiArAiAr(bpd0);
				cpd[1] += ArArBrBr(apd0)    * BrBiBrBi(bpd0);
				cpd[1] += ArAiBrBi(reg_na0) * BiBrBiBr(bpd0);
				// C01 := A1 @ B0
				cpd[2] += ArArBrBr(apd1)    * ArAiArAi(bpd0);
				cpd[2] += ArAiBrBi(reg_na1) * AiArAiAr(bpd0);
				cpd[3] += ArArBrBr(apd1)    * BrBiBrBi(bpd0);
				cpd[3] += ArAiBrBi(reg_na1) * BiBrBiBr(bpd0);
				// C10 := A0 @ B1
				cpd[4] += ArArBrBr(apd0)    * ArAiArAi(bpd1);
				cpd[4] += ArAiBrBi(reg_na0) * AiArAiAr(bpd1);
				cpd[5] += ArArBrBr(apd0)    * BrBiBrBi(bpd1);
				cpd[5] += ArAiBrBi(reg_na0) * BiBrBiBr(bpd1);
				// C11 := A1 @ B1
				cpd[6] += ArArBrBr(apd1)    * ArAiArAi(bpd1);
				cpd[6] += ArAiBrBi(reg_na1) * AiArAiAr(bpd1);
				cpd[7] += ArArBrBr(apd1)    * BrBiBrBi(bpd1);
				cpd[7] += ArAiBrBi(reg_na1) * BiBrBiBr(bpd1);
			}
			barrier(CLK_LOCAL_MEM_FENCE);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        int g_index = (block_index_x * C_BLOCK_SIZE + thread_x) * c_ld  + thread_y + block_index_y * C_BLOCK_SIZE + c_offset;
        
        float2* g_cgm_ptr = (float2*)cgm;
        int4 tmp_index = (int4)(g_index, g_index + 16, g_index + 32, g_index + 48);
		const float4 reg_factor = (float4)(alpha_re, alpha_im, beta_re, beta_im);
		const float4 reg_nfactor = (float4)(-alpha_im, alpha_re, -beta_im, beta_re);

		cpd[0] = reg_factor.xyxy * cpd[0].xxzz + reg_nfactor.xyxy * cpd[0].yyww;
		cpd[1] = reg_factor.xyxy * cpd[1].xxzz + reg_nfactor.xyxy * cpd[1].yyww;
		cpd[2] = reg_factor.xyxy * cpd[2].xxzz + reg_nfactor.xyxy * cpd[2].yyww;
		cpd[3] = reg_factor.xyxy * cpd[3].xxzz + reg_nfactor.xyxy * cpd[3].yyww;
		cpd[4] = reg_factor.xyxy * cpd[4].xxzz + reg_nfactor.xyxy * cpd[4].yyww;
		cpd[5] = reg_factor.xyxy * cpd[5].xxzz + reg_nfactor.xyxy * cpd[5].yyww;
		cpd[6] = reg_factor.xyxy * cpd[6].xxzz + reg_nfactor.xyxy * cpd[6].yyww;
		cpd[7] = reg_factor.xyxy * cpd[7].xxzz + reg_nfactor.xyxy * cpd[7].yyww;
		
		__private float4 reg_mc[8];
		reg_mc[0] = (float4)(0, 0, 0, 0);
		reg_mc[1] = (float4)(0, 0, 0, 0);
		reg_mc[2] = (float4)(0, 0, 0, 0);
		reg_mc[3] = (float4)(0, 0, 0, 0);
		reg_mc[4] = (float4)(0, 0, 0, 0);
		reg_mc[5] = (float4)(0, 0, 0, 0);
		reg_mc[6] = (float4)(0, 0, 0, 0);
		reg_mc[7] = (float4)(0, 0, 0, 0);
		const int4 y_index = (int4)(thread_y + block_index_y * C_BLOCK_SIZE);
		const int4 x_index = (int4)(thread_x + block_index_x * C_BLOCK_SIZE);
		int4 delta   = (int4)(0,16,32,48);
		int4 y_delta = y_index + delta;
		y_delta = y_delta < kSizeM;
		const int4 step_index   = (int4)(0,(16) * c_ld,(32) * c_ld,(48) * c_ld);
        int4 x_delta = x_index + delta;
        x_delta = x_delta < kSizeN;
		
		if(y_delta.x)
		{
			if(x_delta.x) reg_mc[0].xy   = g_cgm_ptr[tmp_index.x + step_index.x] ;
			if(x_delta.y) reg_mc[1].xy   = g_cgm_ptr[tmp_index.x + step_index.y] ;
			if(x_delta.z) reg_mc[4].xy   = g_cgm_ptr[tmp_index.x + step_index.z] ;
			if(x_delta.w) reg_mc[5].xy   = g_cgm_ptr[tmp_index.x + step_index.w] ;
		}
		if(y_delta.y)
		{
			if(x_delta.x) reg_mc[0].zw   = g_cgm_ptr[tmp_index.y + step_index.x] ;
			if(x_delta.y) reg_mc[1].zw   = g_cgm_ptr[tmp_index.y + step_index.y] ;
			if(x_delta.z) reg_mc[4].zw   = g_cgm_ptr[tmp_index.y + step_index.z] ;
			if(x_delta.w) reg_mc[5].zw   = g_cgm_ptr[tmp_index.y + step_index.w] ;
		}
		if(y_delta.z)
		{
			if(x_delta.x) reg_mc[2].xy   = g_cgm_ptr[tmp_index.z + step_index.x] ;
			if(x_delta.y) reg_mc[3].xy   = g_cgm_ptr[tmp_index.z + step_index.y] ;
			if(x_delta.z) reg_mc[6].xy   = g_cgm_ptr[tmp_index.z + step_index.z] ;
			if(x_delta.w) reg_mc[7].xy   = g_cgm_ptr[tmp_index.z + step_index.w] ;
		}
		if(y_delta.w)
		{
			if(x_delta.x) reg_mc[2].zw   = g_cgm_ptr[tmp_index.w + step_index.x] ;
			if(x_delta.y) reg_mc[3].zw   = g_cgm_ptr[tmp_index.w + step_index.y] ;
			if(x_delta.z) reg_mc[6].zw   = g_cgm_ptr[tmp_index.w + step_index.z] ;
			if(x_delta.w) reg_mc[7].zw   = g_cgm_ptr[tmp_index.w + step_index.w] ;
		}
		
		
		reg_mc[0] = reg_factor.zwzw * reg_mc[0].xxzz + reg_nfactor.zwzw * reg_mc[0].yyww;
		reg_mc[1] = reg_factor.zwzw * reg_mc[1].xxzz + reg_nfactor.zwzw * reg_mc[1].yyww;
		reg_mc[2] = reg_factor.zwzw * reg_mc[2].xxzz + reg_nfactor.zwzw * reg_mc[2].yyww;
		reg_mc[3] = reg_factor.zwzw * reg_mc[3].xxzz + reg_nfactor.zwzw * reg_mc[3].yyww;
		reg_mc[4] = reg_factor.zwzw * reg_mc[4].xxzz + reg_nfactor.zwzw * reg_mc[4].yyww;
		reg_mc[5] = reg_factor.zwzw * reg_mc[5].xxzz + reg_nfactor.zwzw * reg_mc[5].yyww;
		reg_mc[6] = reg_factor.zwzw * reg_mc[6].xxzz + reg_nfactor.zwzw * reg_mc[6].yyww;
		reg_mc[7] = reg_factor.zwzw * reg_mc[7].xxzz + reg_nfactor.zwzw * reg_mc[7].yyww;
		

		// combine
		cpd[0] += reg_mc[0];
		cpd[1] += reg_mc[1];
		cpd[2] += reg_mc[2];
		cpd[3] += reg_mc[3];
		cpd[4] += reg_mc[4];
		cpd[5] += reg_mc[5];
		cpd[6] += reg_mc[6];
		cpd[7] += reg_mc[7];

		if(y_delta.x)
		{
			if(x_delta.x) g_cgm_ptr[tmp_index.x + step_index.x] = cpd[0].xy;
			if(x_delta.y) g_cgm_ptr[tmp_index.x + step_index.y] = cpd[1].xy;
			if(x_delta.z) g_cgm_ptr[tmp_index.x + step_index.z] = cpd[4].xy;
			if(x_delta.w) g_cgm_ptr[tmp_index.x + step_index.w] = cpd[5].xy;
		}
		if(y_delta.y)
		{
			if(x_delta.x) g_cgm_ptr[tmp_index.y + step_index.x] = cpd[0].zw;
			if(x_delta.y) g_cgm_ptr[tmp_index.y + step_index.y] = cpd[1].zw;
			if(x_delta.z) g_cgm_ptr[tmp_index.y + step_index.z] = cpd[4].zw;
			if(x_delta.w) g_cgm_ptr[tmp_index.y + step_index.w] = cpd[5].zw;
		}
		if(y_delta.z)
		{
			if(x_delta.x) g_cgm_ptr[tmp_index.z + step_index.x] = cpd[2].xy;
			if(x_delta.y) g_cgm_ptr[tmp_index.z + step_index.y] = cpd[3].xy;
			if(x_delta.z) g_cgm_ptr[tmp_index.z + step_index.z] = cpd[6].xy;
			if(x_delta.w) g_cgm_ptr[tmp_index.z + step_index.w] = cpd[7].xy;
		}
		if(y_delta.w)
		{
			if(x_delta.x) g_cgm_ptr[tmp_index.w + step_index.x] = cpd[2].zw;
			if(x_delta.y) g_cgm_ptr[tmp_index.w + step_index.y] = cpd[3].zw;
			if(x_delta.z) g_cgm_ptr[tmp_index.w + step_index.z] = cpd[6].zw;
			if(x_delta.w) g_cgm_ptr[tmp_index.w + step_index.w] = cpd[7].zw;
		}	
}

#endif
)";
