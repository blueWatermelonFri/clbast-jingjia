#pragma once
#define CGEMM_NT_LThreadX 16
#define CGEMM_NT_LThreadY 16

#define CGEMM_NT_LBSizeDX 64
#define CGEMM_NT_LBSizeDY 64
#define CGEMM_NT_LBSizeDK 16
#define KER_ALIGNED_PACKED_BLOCKED "KernelCGEMM_TN_PackedAlignedOpt"
#define KER_ALIGNED_PACKED_BLOCKED_UPPER "KernelCGEMM_TN_PackedAlignedOpt_upper"
#define KER_ALIGNED_PACKED_BLOCKED_LOWER "KernelCGEMM_TN_PackedAlignedOpt_lower"

#define KER_NORMAL "KernelCGEMM_TN_NOTPackedAlignedNOTOpt"
#define KER_NORMAL_Upper "KernelCGEMM_TN_NOTPackedAlignedNOTOpt_upper"
#define KER_NORMAL_Lower "KernelCGEMM_TN_NOTPackedAlignedNOTOpt_lower"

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

//---------------------------------lower---------------------------
__kernel void KernelCGEMM_TN_PackedAlignedOpt_lower(
	const int kSizeM, const int kSizeN, const int kSizeK,
	__global const float2 *g_agm_ptr, __global const float2 *g_bgm_ptr, __global float2 *g_cgm_ptr,
	const int a_ld, const int b_ld, const int c_ld,
	const float alpha_re, const float alpha_im,
	const float beta_re, const float beta_im,
	const int skip,
	const int cmem_phase, const int alpha_phase, const int beta_phase, const int compute_phase,
	const int im_sign_a, const int im_sign_b, __global const int *idex_y, __global const int *idex_x, int bid_base)
{

	const int4 group_th_index = (int4)(get_group_id(0), get_group_id(1), get_local_id(0), get_local_id(1));
	const int total_block_id = bid_base + (int)get_group_id(0);

#define block_index_xlo idex_x[total_block_id]
#define block_index_ylo idex_y[total_block_id]
	// #define thread_index_x group_th_index.w
	// #define thread_index_y group_th_index.z
	__private const int mlid = get_local_id(0);
	__private const int nlid = get_local_id(1);
	const int local_size_x = get_local_size(0);
	const int local_size_y = get_local_size(1);
	const int lid = nlid * local_size_x + mlid;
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
	// float2* g_agm_ptr = (float2*)agm;
	// float2* g_bgm_ptr = (float2*)bgm;
		for(int ki = 0;ki < kSizeK; ki += K_DIM_SIZE)
		{
            __private float4 apd0[2];
            apd0[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
            apd0[1] = (float4)(0.0f,0.0f,0.0f,0.0f);

            const int a_tmp_index = (ki + thread_y) + (block_index_ylo * C_BLOCK_SIZE + thread_x) * a_ld;
            int4 delta   = (int4)(0,16,32,48);
            int4 tmp4 = delta * a_ld + (int4)a_tmp_index;
			apd0[0].xy = g_agm_ptr[tmp4.x];
			apd0[0].zw = g_agm_ptr[tmp4.y];
			apd0[1].xy = g_agm_ptr[tmp4.z];
			apd0[1].zw = g_agm_ptr[tmp4.w];
			alm[(thread_y) * 32 + thread_x] = apd0[0];
			alm[(thread_y) * 32 + thread_x + 16] = apd0[1];

            const int b_tmp_index = (ki + thread_y) + (block_index_xlo * C_BLOCK_SIZE + thread_x) * b_ld ;
			tmp4 = delta * b_ld + (int4)b_tmp_index;
			apd0[0].xy = g_bgm_ptr[tmp4.x];
			apd0[0].zw = g_bgm_ptr[tmp4.y];
			apd0[1].xy = g_bgm_ptr[tmp4.z];
			apd0[1].zw = g_bgm_ptr[tmp4.w];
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
        int g_index = (block_index_xlo * C_BLOCK_SIZE + thread_x) * c_ld  + thread_y + block_index_ylo * C_BLOCK_SIZE;
        const int4 step_index   = (int4)(0,(16) * c_ld,(32) * c_ld,(48) * c_ld);
	// float2* g_cgm_ptr = (float2*)cgm;
        int4 tmp_index = (int4)(g_index, g_index + 16, g_index + 32, g_index + 48);
		const float4 reg_factor = (float4)(alpha_re, alpha_im, beta_re, beta_im);
		const float4 reg_nfactor = (float4)(-alpha_im, alpha_re, -beta_im, beta_re);

		//judge lower triangle or  upper triangle
		int4 row_mc = (int4)(block_index_ylo * C_BLOCK_SIZE + thread_y) + (int4)(0, 32, 0, 32);
		int4 col_mc = (int4)(block_index_xlo * C_BLOCK_SIZE + thread_x) + (int4)(0, 0, 32, 32);
		const int4 offset_c = (int4)(0, 0, 16, 16);
		const int4 row_id = (row_mc + offset_c);
		const int4 col_id = (col_mc + (int4)(0, 16, 0, 16));
		const int4 judge0 = (int4)(row_id.x) >= col_id;
		const int4 judge1 = (int4)(row_id.z) >= col_id;
		const int4 judge2 = (int4)(row_id.y) >= col_id;
		const int4 judge3 = (int4)(row_id.w) >= col_id;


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

		if(judge0.x ) g_cgm_ptr[tmp_index.x + step_index.x] = cpd[0].xy;
        if(judge0.y ) g_cgm_ptr[tmp_index.x + step_index.y] = cpd[1].xy;
        if(judge0.z ) g_cgm_ptr[tmp_index.x + step_index.z] = cpd[4].xy;
        if(judge0.w ) g_cgm_ptr[tmp_index.x + step_index.w] = cpd[5].xy;
		
		if(judge1.x ) g_cgm_ptr[tmp_index.y + step_index.x] = cpd[0].zw;
        if(judge1.y ) g_cgm_ptr[tmp_index.y + step_index.y] = cpd[1].zw;
        if(judge1.z ) g_cgm_ptr[tmp_index.y + step_index.z] = cpd[4].zw;
        if(judge1.w ) g_cgm_ptr[tmp_index.y + step_index.w] = cpd[5].zw;

		if(judge2.x ) g_cgm_ptr[tmp_index.z + step_index.x] = cpd[2].xy;
        if(judge2.y ) g_cgm_ptr[tmp_index.z + step_index.y] = cpd[3].xy;
        if(judge2.z ) g_cgm_ptr[tmp_index.z + step_index.z] = cpd[6].xy;
        if(judge2.w ) g_cgm_ptr[tmp_index.z + step_index.w] = cpd[7].xy;
		
		if(judge3.x ) g_cgm_ptr[tmp_index.w + step_index.x] = cpd[2].zw;
        if(judge3.y ) g_cgm_ptr[tmp_index.w + step_index.y] = cpd[3].zw;
        if(judge3.z ) g_cgm_ptr[tmp_index.w + step_index.z] = cpd[6].zw;
        if(judge3.w ) g_cgm_ptr[tmp_index.w + step_index.w] = cpd[7].zw;
}


//-----------------------------------------upper----------------------------------------------
__kernel void KernelCGEMM_TN_PackedAlignedOpt_upper(
	const int kSizeM, const int kSizeN, const int kSizeK,
	__global const float2 *g_agm_ptr, __global const float2 *g_bgm_ptr, __global float2 *g_cgm_ptr,
	const int a_ld, const int b_ld, const int c_ld,
	const float alpha_re, const float alpha_im,
	const float beta_re, const float beta_im,
	const int skip,
	const int cmem_phase, const int alpha_phase, const int beta_phase, const int compute_phase,
	const int im_sign_a, const int im_sign_b, __global const int *idex_y, __global const int *idex_x, const int bid_base)
{

	const int4 group_th_index = (int4)(get_group_id(0), get_group_id(1), get_local_id(0), get_local_id(1));
	const int total_block_id = bid_base + (int)get_group_id(0);

#define block_index_xuo idex_x[total_block_id]
#define block_index_yuo idex_y[total_block_id]
	// #define thread_index_x group_th_index.w
	// #define thread_index_y group_th_index.z
	__private const int mlid = get_local_id(0);
	__private const int nlid = get_local_id(1);
	const int local_size_x = get_local_size(0);
	const int local_size_y = get_local_size(1);
	const int lid = nlid * local_size_x + mlid;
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
	// float2* g_agm_ptr = (float2*)agm;
	// float2* g_bgm_ptr = (float2*)bgm;
		for(int ki = 0;ki < kSizeK; ki += K_DIM_SIZE)
		{
            __private float4 apd0[2];
            apd0[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
            apd0[1] = (float4)(0.0f,0.0f,0.0f,0.0f);

            const int a_tmp_index = (ki + thread_y) + (block_index_yuo * C_BLOCK_SIZE + thread_x) * a_ld;
            int4 delta   = (int4)(0,16,32,48);
            int4 tmp4 = delta * a_ld + (int4)a_tmp_index;
			apd0[0].xy = g_agm_ptr[tmp4.x];
			apd0[0].zw = g_agm_ptr[tmp4.y];
			apd0[1].xy = g_agm_ptr[tmp4.z];
			apd0[1].zw = g_agm_ptr[tmp4.w];
			alm[(thread_y) * 32 + thread_x] = apd0[0];
			alm[(thread_y) * 32 + thread_x + 16] = apd0[1];

            const int b_tmp_index = (ki + thread_y) + (block_index_xuo * C_BLOCK_SIZE + thread_x) * b_ld ;
			tmp4 = delta * b_ld + (int4)b_tmp_index;
			apd0[0].xy = g_bgm_ptr[tmp4.x];
			apd0[0].zw = g_bgm_ptr[tmp4.y];
			apd0[1].xy = g_bgm_ptr[tmp4.z];
			apd0[1].zw = g_bgm_ptr[tmp4.w];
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
        int g_index = (block_index_xuo * C_BLOCK_SIZE + thread_x) * c_ld  + thread_y + block_index_yuo * C_BLOCK_SIZE;
        const int4 step_index   = (int4)(0,(16) * c_ld,(32) * c_ld,(48) * c_ld);
	// float2* g_cgm_ptr = (float2*)cgm;
        int4 tmp_index = (int4)(g_index, g_index + 16, g_index + 32, g_index + 48);
		const float4 reg_factor = (float4)(alpha_re, alpha_im, beta_re, beta_im);
		const float4 reg_nfactor = (float4)(-alpha_im, alpha_re, -beta_im, beta_re);

		//judge lower triangle or  upper triangle
		int4 row_mc = (int4)(block_index_yuo * C_BLOCK_SIZE + thread_y) + (int4)(0, 32, 0, 32);
		int4 col_mc = (int4)(block_index_xuo * C_BLOCK_SIZE + thread_x) + (int4)(0, 0, 32, 32);
		const int4 offset_c = (int4)(0, 0, 16, 16);
		const int4 row_id = (row_mc + offset_c);
		const int4 col_id = (col_mc + (int4)(0, 16, 0, 16));
		const int4 judge0 = (int4)(row_id.x) <= col_id;
		const int4 judge1 = (int4)(row_id.z) <= col_id;
		const int4 judge2 = (int4)(row_id.y) <= col_id;
		const int4 judge3 = (int4)(row_id.w) <= col_id;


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

		if(judge0.x ) g_cgm_ptr[tmp_index.x + step_index.x] = cpd[0].xy;
        if(judge0.y ) g_cgm_ptr[tmp_index.x + step_index.y] = cpd[1].xy;
        if(judge0.z ) g_cgm_ptr[tmp_index.x + step_index.z] = cpd[4].xy;
        if(judge0.w ) g_cgm_ptr[tmp_index.x + step_index.w] = cpd[5].xy;
		
		if(judge1.x ) g_cgm_ptr[tmp_index.y + step_index.x] = cpd[0].zw;
        if(judge1.y ) g_cgm_ptr[tmp_index.y + step_index.y] = cpd[1].zw;
        if(judge1.z ) g_cgm_ptr[tmp_index.y + step_index.z] = cpd[4].zw;
        if(judge1.w ) g_cgm_ptr[tmp_index.y + step_index.w] = cpd[5].zw;

		if(judge2.x ) g_cgm_ptr[tmp_index.z + step_index.x] = cpd[2].xy;
        if(judge2.y ) g_cgm_ptr[tmp_index.z + step_index.y] = cpd[3].xy;
        if(judge2.z ) g_cgm_ptr[tmp_index.z + step_index.z] = cpd[6].xy;
        if(judge2.w ) g_cgm_ptr[tmp_index.z + step_index.w] = cpd[7].xy;
		
		if(judge3.x ) g_cgm_ptr[tmp_index.w + step_index.x] = cpd[2].zw;
        if(judge3.y ) g_cgm_ptr[tmp_index.w + step_index.y] = cpd[3].zw;
        if(judge3.z ) g_cgm_ptr[tmp_index.w + step_index.z] = cpd[6].zw;
        if(judge3.w ) g_cgm_ptr[tmp_index.w + step_index.w] = cpd[7].zw;
}
//---------------------------end------------------------






//-------------------------------KernelCGEMM_TN_NOTPackedAlignedNOTOpt_lower--------------------
//目前, herk算子只使用非对齐版本的kernel,原因是对齐版本的kernel速度慢(实测)
//-----=-------------------------lower new-----------------------------
__kernel void KernelCGEMM_TN_NOTPackedAlignedNOTOpt_lower(
	const int kSizeM, const int kSizeN, const int kSizeK,
	__global const float2 *g_agm_ptr, __global const float2 *g_bgm_ptr, __global float2 *g_cgm_ptr,
	const int a_ld, const int b_ld, const int c_ld,
	const float alpha_re, const float alpha_im,
	const float beta_re, const float beta_im,
	const int skip,
	const int cmem_phase, const int alpha_phase, const int beta_phase, const int compute_phase,
	const int a_offset, const int b_offset, const int c_offset,
	const int im_sign_a, const int im_sign_b, __global const int *idex_y, __global const int *idex_x, const int bid_base)
{
	const float4 ConjAdjust = (float4)(1, im_sign_a, 1, im_sign_b);
#define ConjAdjustA ConjAdjust.xyxy
#define ConjAdjustB ConjAdjust.zwzw
	const int4 group_th_index = (int4)(get_group_id(0), get_group_id(1), get_local_id(0), get_local_id(1));
	const int total_block_id = bid_base + (int)get_group_id(0);
#define block_index_xl idex_x[total_block_id]
#define block_index_yl idex_y[total_block_id]
	// #define block_index_xl group_th_index.y
	// #define block_index_yl group_th_index.x
	// #define thread_index_x group_th_index.w
	// #define thread_index_y group_th_index.z
	__private const int mlid = get_local_id(0);
	__private const int nlid = get_local_id(1);
	const int local_size_x = get_local_size(0);
	const int local_size_y = get_local_size(1);
	const int lid = nlid * local_size_x + mlid;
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
	// float2* g_agm_ptr = (float2*)agm;
	// float2* g_bgm_ptr = (float2*)bgm;
		for(int ki = 0;ki < kSizeK; ki += K_DIM_SIZE)
		{
            __private float4 apd0[2];
            apd0[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
            apd0[1] = (float4)(0.0f,0.0f,0.0f,0.0f);

            const int a_tmp_index = (ki + thread_y) + (block_index_yl * C_BLOCK_SIZE + thread_x) * a_ld + a_offset;
			if((ki + thread_y) < kSizeK){
				const int4 x_index = (int4)block_index_yl * C_BLOCK_SIZE + thread_x;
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
            const int b_tmp_index = (ki + thread_y) + (block_index_xl * C_BLOCK_SIZE + thread_x) * b_ld + b_offset;
			if((ki + thread_y) < kSizeK){
				const int4 x_index = (int4)block_index_xl * C_BLOCK_SIZE + thread_x;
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
        int g_index = (block_index_xl * C_BLOCK_SIZE + thread_x) * c_ld  + thread_y + block_index_yl * C_BLOCK_SIZE + c_offset;
        
	// float2* g_cgm_ptr = (float2*)cgm;
        int4 tmp_index = (int4)(g_index, g_index + 16, g_index + 32, g_index + 48);
		const float4 reg_factor = (float4)(alpha_re, alpha_im, beta_re, beta_im);
		const float4 reg_nfactor = (float4)(-alpha_im, alpha_re, -beta_im, beta_re);


		//judge lower triangle or  upper triangle
		const int4 row_mc = (int4)(block_index_yl * C_BLOCK_SIZE + thread_y) + (int4)(0, 32, 0, 32);
		const int4 col_mc = (int4)(block_index_xl * C_BLOCK_SIZE + thread_x) + (int4)(0, 0, 32, 32);
		const int4 offset_c = (int4)(0, 0, 16, 16);
		const int4 row_id = row_mc + offset_c;
		const int4 col_id = col_mc + (int4)(0, 16, 0, 16);
		int4 judge0 = (int4)(row_id.x) >= col_id;
		int4 judge1 = (int4)(row_id.z) >= col_id;
		int4 judge2 = (int4)(row_id.y) >= col_id;
		int4 judge3 = (int4)(row_id.w) >= col_id;


		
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
		const int4 y_index = (int4)(thread_y + block_index_yl * C_BLOCK_SIZE);
		const int4 x_index = (int4)(thread_x + block_index_xl * C_BLOCK_SIZE);
		int4 delta   = (int4)(0,16,32,48);
		int4 y_delta = y_index + delta;
		y_delta = y_delta < kSizeM;
		const int4 step_index   = (int4)(0,(16) * c_ld,(32) * c_ld,(48) * c_ld);
        int4 x_delta = x_index + delta;
        x_delta = x_delta < kSizeN;
		
		judge0 = judge0 & x_delta;
		judge1 = judge1 & x_delta;
		judge2 = judge2 & x_delta;
		judge3 = judge3 & x_delta;

		if(y_delta.x)
		{
			if(judge0.x) reg_mc[0].xy   = g_cgm_ptr[tmp_index.x + step_index.x] ;
			if(judge0.y) reg_mc[1].xy   = g_cgm_ptr[tmp_index.x + step_index.y] ;
			if(judge0.z) reg_mc[4].xy   = g_cgm_ptr[tmp_index.x + step_index.z] ;
			if(judge0.w) reg_mc[5].xy   = g_cgm_ptr[tmp_index.x + step_index.w] ;
		}
		if(y_delta.y)
		{
			if(judge1.x) reg_mc[0].zw   = g_cgm_ptr[tmp_index.y + step_index.x] ;
			if(judge1.y) reg_mc[1].zw   = g_cgm_ptr[tmp_index.y + step_index.y] ;
			if(judge1.z) reg_mc[4].zw   = g_cgm_ptr[tmp_index.y + step_index.z] ;
			if(judge1.w) reg_mc[5].zw   = g_cgm_ptr[tmp_index.y + step_index.w] ;
		}
		if(y_delta.z)
		{
			if(judge2.x) reg_mc[2].xy   = g_cgm_ptr[tmp_index.z + step_index.x] ;
			if(judge2.y) reg_mc[3].xy   = g_cgm_ptr[tmp_index.z + step_index.y] ;
			if(judge2.z) reg_mc[6].xy   = g_cgm_ptr[tmp_index.z + step_index.z] ;
			if(judge2.w) reg_mc[7].xy   = g_cgm_ptr[tmp_index.z + step_index.w] ;
		}
		if(y_delta.w)
		{
			if(judge3.x) reg_mc[2].zw   = g_cgm_ptr[tmp_index.w + step_index.x] ;
			if(judge3.y) reg_mc[3].zw   = g_cgm_ptr[tmp_index.w + step_index.y] ;
			if(judge3.z) reg_mc[6].zw   = g_cgm_ptr[tmp_index.w + step_index.z] ;
			if(judge3.w) reg_mc[7].zw   = g_cgm_ptr[tmp_index.w + step_index.w] ;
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
		
		
		//对角元素的虚部置0
		int2 judge = (int2)(row_id.x, row_id.z) == (int2)(col_id.x);
		cpd[0] = select(cpd[0], (float4)(cpd[0].x, 0.0, cpd[0].z, 0.0), judge.xxyy);
		
		judge = (int2)(row_id.x, row_id.z) == (int2)(col_id.y);
		cpd[1] = select(cpd[1], (float4)(cpd[1].x, 0.0, cpd[1].z, 0.0), judge.xxyy);

		judge = (int2)(row_id.x, row_id.z) == (int2)(col_id.z);
		cpd[4] = select(cpd[4], (float4)(cpd[4].x, 0.0, cpd[4].z, 0.0), judge.xxyy);

		judge = (int2)(row_id.x, row_id.z) == (int2)(col_id.w);
		cpd[5] = select(cpd[5], (float4)(cpd[5].x, 0.0, cpd[5].z, 0.0), judge.xxyy);



		judge = (int2)(row_id.y, row_id.w) == (int2)(col_id.x);
		cpd[2] = select(cpd[2], (float4)(cpd[2].x, 0.0, cpd[2].z, 0.0), judge.xxyy);

		judge = (int2)(row_id.y, row_id.w) == (int2)(col_id.y);
		cpd[3] = select(cpd[3], (float4)(cpd[3].x, 0.0, cpd[3].z, 0.0), judge.xxyy);

		judge = (int2)(row_id.y, row_id.w) == (int2)(col_id.z);
		cpd[6] = select(cpd[6], (float4)(cpd[6].x, 0.0, cpd[6].z, 0.0), judge.xxyy);

		judge = (int2)(row_id.y, row_id.w) == (int2)(col_id.w);
		cpd[7] = select(cpd[7], (float4)(cpd[7].x, 0.0, cpd[7].z, 0.0), judge.xxyy);


		//将下三角元素的存储到global内存中
		if(y_delta.x)
		{
			if(judge0.x) g_cgm_ptr[tmp_index.x + step_index.x] = cpd[0].xy;
			if(judge0.y) g_cgm_ptr[tmp_index.x + step_index.y] = cpd[1].xy;
			if(judge0.z) g_cgm_ptr[tmp_index.x + step_index.z] = cpd[4].xy;
			if(judge0.w) g_cgm_ptr[tmp_index.x + step_index.w] = cpd[5].xy;
		}
		if(y_delta.y)
		{
			if(judge1.x) g_cgm_ptr[tmp_index.y + step_index.x] = cpd[0].zw;
			if(judge1.y) g_cgm_ptr[tmp_index.y + step_index.y] = cpd[1].zw;
			if(judge1.z) g_cgm_ptr[tmp_index.y + step_index.z] = cpd[4].zw;
			if(judge1.w) g_cgm_ptr[tmp_index.y + step_index.w] = cpd[5].zw;
		}
		if(y_delta.z)
		{
			if(judge2.x) g_cgm_ptr[tmp_index.z + step_index.x] = cpd[2].xy;
			if(judge2.y) g_cgm_ptr[tmp_index.z + step_index.y] = cpd[3].xy;
			if(judge2.z) g_cgm_ptr[tmp_index.z + step_index.z] = cpd[6].xy;
			if(judge2.w) g_cgm_ptr[tmp_index.z + step_index.w] = cpd[7].xy;
		}
		if(y_delta.w)
		{
			if(judge3.x) g_cgm_ptr[tmp_index.w + step_index.x] = cpd[2].zw;
			if(judge3.y) g_cgm_ptr[tmp_index.w + step_index.y] = cpd[3].zw;
			if(judge3.z) g_cgm_ptr[tmp_index.w + step_index.z] = cpd[6].zw;
			if(judge3.w) g_cgm_ptr[tmp_index.w + step_index.w] = cpd[7].zw;
		}
		
		
}


//----------------------------------upper-----------------------------------
//同上一个kernel一样
__kernel void KernelCGEMM_TN_NOTPackedAlignedNOTOpt_upper(
	const int kSizeM, const int kSizeN, const int kSizeK,
	__global const float2 *g_agm_ptr, __global const float2 *g_bgm_ptr, __global float2 *g_cgm_ptr,
	const int a_ld, const int b_ld, const int c_ld,
	const float alpha_re, const float alpha_im,
	const float beta_re, const float beta_im,
	const int skip,
	const int cmem_phase, const int alpha_phase, const int beta_phase, const int compute_phase,
	const int a_offset, const int b_offset, const int c_offset,
	const int im_sign_a, const int im_sign_b, __global const int *idex_y, __global const int *idex_x, const int bid_base)
{
	const float4 ConjAdjust = (float4)(1, im_sign_a, 1, im_sign_b);
#define ConjAdjustA ConjAdjust.xyxy
#define ConjAdjustB ConjAdjust.zwzw
	const int4 group_th_index = (int4)(get_group_id(0), get_group_id(1), get_local_id(0), get_local_id(1));

	const int total_block_id = bid_base + (int)get_group_id(0);
#define block_index_xu idex_x[total_block_id]
#define block_index_yu idex_y[total_block_id]
	// #define block_index_xu group_th_index.y
	// #define block_index_yu group_th_index.x
	__private const int mlid = get_local_id(0);
	__private const int nlid = get_local_id(1);
	const int local_size_x = get_local_size(0);
	const int local_size_y = get_local_size(1);
	const int lid = nlid * local_size_x + mlid;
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
	// float2* g_agm_ptr = (float2*)agm;
	// float2* g_bgm_ptr = (float2*)bgm;
		for(int ki = 0;ki < kSizeK; ki += K_DIM_SIZE)
		{
            __private float4 apd0[2];
            apd0[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
            apd0[1] = (float4)(0.0f,0.0f,0.0f,0.0f);

            const int a_tmp_index = (ki + thread_y) + (block_index_yu * C_BLOCK_SIZE + thread_x) * a_ld + a_offset;
			if((ki + thread_y) < kSizeK){
				const int4 x_index = (int4)block_index_yu * C_BLOCK_SIZE + thread_x;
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

            const int b_tmp_index = (ki + thread_y) + (block_index_xu * C_BLOCK_SIZE + thread_x) * b_ld + b_offset;
			if((ki + thread_y) < kSizeK){
				const int4 x_index = (int4)block_index_yu * C_BLOCK_SIZE + thread_x;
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
        int g_index = (block_index_xu * C_BLOCK_SIZE + thread_x) * c_ld  + thread_y + block_index_yu * C_BLOCK_SIZE + c_offset;
        
	// float2* g_cgm_ptr = (float2*)cgm;
        int4 tmp_index = (int4)(g_index, g_index + 16, g_index + 32, g_index + 48);
		const float4 reg_factor = (float4)(alpha_re, alpha_im, beta_re, beta_im);
		const float4 reg_nfactor = (float4)(-alpha_im, alpha_re, -beta_im, beta_re);

		//judge lower triangle or  upper triangle
		const int4 row_mc = (int4)(block_index_yu * C_BLOCK_SIZE + thread_y) + (int4)(0, 32, 0, 32);
		const int4 col_mc = (int4)(block_index_xu * C_BLOCK_SIZE + thread_x) + (int4)(0, 0, 32, 32);
		const int4 offset_c = (int4)(0, 0, 16, 16);
		const int4 row_id = (row_mc + offset_c);
		const int4 col_id = (col_mc + (int4)(0, 16, 0, 16));
		int4 judge0 = (int4)(row_id.x) <= col_id;
		int4 judge1 = (int4)(row_id.z) <= col_id;
		int4 judge2 = (int4)(row_id.y) <= col_id;
		int4 judge3 = (int4)(row_id.w) <= col_id;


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
		const int4 y_index = (int4)(thread_y + block_index_yu * C_BLOCK_SIZE);
		const int4 x_index = (int4)(thread_x + block_index_xu * C_BLOCK_SIZE);
		int4 delta   = (int4)(0,16,32,48);
		int4 y_delta = y_index + delta;
		y_delta = y_delta < kSizeM;
		const int4 step_index   = (int4)(0,(16) * c_ld,(32) * c_ld,(48) * c_ld);
        int4 x_delta = x_index + delta;
        x_delta = x_delta < kSizeN;
		
		judge0 = judge0 & x_delta;
		judge1 = judge1 & x_delta;
		judge2 = judge2 & x_delta;
		judge3 = judge3 & x_delta;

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


		//对角线元素的虚部置0
		int2 judge = (int2)(row_id.x, row_id.z) == (int2)(col_id.x);
		cpd[0] = select(cpd[0], (float4)(cpd[0].x, 0.0, cpd[0].z, 0.0), judge.xxyy);
		
		judge = (int2)(row_id.x, row_id.z) == (int2)(col_id.y);
		cpd[1] = select(cpd[1], (float4)(cpd[1].x, 0.0, cpd[1].z, 0.0), judge.xxyy);

		judge = (int2)(row_id.x, row_id.z) == (int2)(col_id.z);
		cpd[4] = select(cpd[4], (float4)(cpd[4].x, 0.0, cpd[4].z, 0.0), judge.xxyy);

		judge = (int2)(row_id.x, row_id.z) == (int2)(col_id.w);
		cpd[5] = select(cpd[5], (float4)(cpd[5].x, 0.0, cpd[5].z, 0.0), judge.xxyy);



		judge = (int2)(row_id.y, row_id.w) == (int2)(col_id.x);
		cpd[2] = select(cpd[2], (float4)(cpd[2].x, 0.0, cpd[2].z, 0.0), judge.xxyy);

		judge = (int2)(row_id.y, row_id.w) == (int2)(col_id.y);
		cpd[3] = select(cpd[3], (float4)(cpd[3].x, 0.0, cpd[3].z, 0.0), judge.xxyy);

		judge = (int2)(row_id.y, row_id.w) == (int2)(col_id.z);
		cpd[6] = select(cpd[6], (float4)(cpd[6].x, 0.0, cpd[6].z, 0.0), judge.xxyy);

		judge = (int2)(row_id.y, row_id.w) == (int2)(col_id.w);
		cpd[7] = select(cpd[7], (float4)(cpd[7].x, 0.0, cpd[7].z, 0.0), judge.xxyy);


		if(y_delta.x)
		{
			if(judge0.x) g_cgm_ptr[tmp_index.x + step_index.x] = cpd[0].xy;
			if(judge0.y) g_cgm_ptr[tmp_index.x + step_index.y] = cpd[1].xy;
			if(judge0.z) g_cgm_ptr[tmp_index.x + step_index.z] = cpd[4].xy;
			if(judge0.w) g_cgm_ptr[tmp_index.x + step_index.w] = cpd[5].xy;
		}
		if(y_delta.y)
		{
			if(judge1.x) g_cgm_ptr[tmp_index.y + step_index.x] = cpd[0].zw;
			if(judge1.y) g_cgm_ptr[tmp_index.y + step_index.y] = cpd[1].zw;
			if(judge1.z) g_cgm_ptr[tmp_index.y + step_index.z] = cpd[4].zw;
			if(judge1.w) g_cgm_ptr[tmp_index.y + step_index.w] = cpd[5].zw;
		}
		if(y_delta.z)
		{
			if(judge2.x) g_cgm_ptr[tmp_index.z + step_index.x] = cpd[2].xy;
			if(judge2.y) g_cgm_ptr[tmp_index.z + step_index.y] = cpd[3].xy;
			if(judge2.z) g_cgm_ptr[tmp_index.z + step_index.z] = cpd[6].xy;
			if(judge2.w) g_cgm_ptr[tmp_index.z + step_index.w] = cpd[7].xy;
		}
		if(y_delta.w)
		{
			if(judge3.x) g_cgm_ptr[tmp_index.w + step_index.x] = cpd[2].zw;
			if(judge3.y) g_cgm_ptr[tmp_index.w + step_index.y] = cpd[3].zw;
			if(judge3.z) g_cgm_ptr[tmp_index.w + step_index.z] = cpd[6].zw;
			if(judge3.w) g_cgm_ptr[tmp_index.w + step_index.w] = cpd[7].zw;
		}
		
		
}

)";