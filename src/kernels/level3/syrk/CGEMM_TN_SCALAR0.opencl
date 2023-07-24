#pragma once
#define CGEMM_NT_LThreadX 16
#define CGEMM_NT_LThreadY 16

#define CGEMM_NT_LBSizeDX 64
#define CGEMM_NT_LBSizeDY 64
#define CGEMM_NT_LBSizeDK 16
#define KER_ALIGNED_PACKED_BLOCKED "KernelCGEMM_TN_PackedAlignedOpt"
#define KER_ALIGNED_PACKED_BLOCKED_UPPER "KernelCGEMM_TN_PackedAlignedOpt_upper"
#define KER_ALIGNED_PACKED_BLOCKED_LOWER "KernelCGEMM_TN_PackedAlignedOpt_lower"

#define KER_ALIGNED_PACKED "KernelCGEMM_TN_PackedAlignedNOTOpt"

#define KER_NORMAL "KernelCGEMM_TN_NOTPackedAlignedNOTOpt"
#define KER_NORMAL_upper "KernelCGEMM_TN_NOTPackedAlignedNOTOpt"
#define KER_NORMAL_lower "KernelCGEMM_TN_NOTPackedAlignedNOTOpt"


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
__kernel void KernelCGEMM_TN_PackedAlignedOpt(
    const int kSizeM, const int kSizeN, const int kSizeK,
	__global const float4 *agm, __global const float4 *bgm, __global const float4 *cgm,
	const int a_ld, const int b_ld, const int c_ld,
	const float alpha_re, const float alpha_im,
	const float beta_re, const float beta_im,
	const int skip,
	const int cmem_phase, const int alpha_phase, const int beta_phase, const int compute_phase,
	const int im_sign_a, const int im_sign_b){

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

            const int a_tmp_index = (ki + thread_y) + (block_index_y * C_BLOCK_SIZE + thread_x) * a_ld;
            int4 delta   = (int4)(0,0,16,16);
            int4 tmp4 = delta * a_ld + (int4)a_tmp_index;
            apd0[0].xy = g_agm_ptr[tmp4.x];
            apd0[0].zw = g_agm_ptr[tmp4.z];

            delta   = (int4)(32, 32, 48, 48);
            tmp4 = delta * a_ld + (int4)a_tmp_index;
            apd0[1].xy = g_agm_ptr[tmp4.x];
            apd0[1].zw = g_agm_ptr[tmp4.z];
            alm[(thread_y) * 32 + thread_x] = apd0[0];
            alm[(thread_y) * 32 + thread_x + 16] = apd0[1];
            barrier(CLK_LOCAL_MEM_FENCE);

            const int b_tmp_index = (ki + thread_y) + (block_index_x * C_BLOCK_SIZE + thread_x) * b_ld ;
            delta   = (int4)(0,0,16,16);
            tmp4 = delta * b_ld + (int4)b_tmp_index;
            apd0[0].xy = g_bgm_ptr[tmp4.x];
            apd0[0].zw = g_bgm_ptr[tmp4.z];

            delta   = (int4)(32, 32, 48, 48);
            tmp4 = delta * b_ld + (int4)b_tmp_index;
            apd0[1].xy = g_bgm_ptr[tmp4.x];
            apd0[1].zw = g_bgm_ptr[tmp4.z];
           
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


		
        int g_index = (block_index_x * C_BLOCK_SIZE + thread_x) * c_ld  + thread_y + block_index_y * C_BLOCK_SIZE;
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

		// local to global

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




//----------------------------------lower----------------------------------
__kernel void KernelCGEMM_TN_PackedAlignedOpt_lower(
    const int kSizeM, const int kSizeN, const int kSizeK,
	__global const float4 *agm, __global const float4 *bgm, __global const float4 *cgm,
	const int a_ld, const int b_ld, const int c_ld,
	const float alpha_re, const float alpha_im,
	const float beta_re, const float beta_im,
	const int skip,
	const int cmem_phase, const int alpha_phase, const int beta_phase, const int compute_phase,
	const int im_sign_a, const int im_sign_b){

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

            const int a_tmp_index = (ki + thread_y) + (block_index_y * C_BLOCK_SIZE + thread_x) * a_ld;
            int4 delta   = (int4)(0,0,16,16);
            int4 tmp4 = delta * a_ld + (int4)a_tmp_index;
            apd0[0].xy = g_agm_ptr[tmp4.x];
            apd0[0].zw = g_agm_ptr[tmp4.z];

            delta   = (int4)(32, 32, 48, 48);
            tmp4 = delta * a_ld + (int4)a_tmp_index;
            apd0[1].xy = g_agm_ptr[tmp4.x];
            apd0[1].zw = g_agm_ptr[tmp4.z];
            alm[(thread_y) * 32 + thread_x] = apd0[0];
            alm[(thread_y) * 32 + thread_x + 16] = apd0[1];
            barrier(CLK_LOCAL_MEM_FENCE);

            const int b_tmp_index = (ki + thread_y) + (block_index_x * C_BLOCK_SIZE + thread_x) * b_ld ;
            delta   = (int4)(0,0,16,16);
            tmp4 = delta * b_ld + (int4)b_tmp_index;
            apd0[0].xy = g_bgm_ptr[tmp4.x];
            apd0[0].zw = g_bgm_ptr[tmp4.z];

            delta   = (int4)(32, 32, 48, 48);
            tmp4 = delta * b_ld + (int4)b_tmp_index;
            apd0[1].xy = g_bgm_ptr[tmp4.x];
            apd0[1].zw = g_bgm_ptr[tmp4.z];
           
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


		
        int g_index = (block_index_x * C_BLOCK_SIZE + thread_x) * c_ld  + thread_y + block_index_y * C_BLOCK_SIZE;
        const int4 step_index   = (int4)(0,(16) * c_ld,(32) * c_ld,(48) * c_ld);
        float2* g_cgm_ptr = (float2*)cgm;
        int4 tmp_index = (int4)(g_index, g_index + 16, g_index + 32, g_index + 48);
		const float4 reg_factor = (float4)(alpha_re, alpha_im, beta_re, beta_im);
		const float4 reg_nfactor = (float4)(-alpha_im, alpha_re, -beta_im, beta_re);

		//judge lower triangle or  upper triangle
		int4 row_mc = (int4)(block_index_y * C_BLOCK_SIZE + thread_y) + (int4)(0, 32, 0, 32);
		int4 col_mc = (int4)(block_index_x * C_BLOCK_SIZE + thread_x) + (int4)(0, 0, 32, 32);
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

		// local to global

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
//----------------------------------upper------------------------------------------
__kernel void KernelCGEMM_TN_PackedAlignedOpt_upper(
    const int kSizeM, const int kSizeN, const int kSizeK,
	__global const float4 *agm, __global const float4 *bgm, __global const float4 *cgm,
	const int a_ld, const int b_ld, const int c_ld,
	const float alpha_re, const float alpha_im,
	const float beta_re, const float beta_im,
	const int skip,
	const int cmem_phase, const int alpha_phase, const int beta_phase, const int compute_phase,
	const int im_sign_a, const int im_sign_b){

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

            const int a_tmp_index = (ki + thread_y) + (block_index_y * C_BLOCK_SIZE + thread_x) * a_ld;
            int4 delta   = (int4)(0,0,16,16);
            int4 tmp4 = delta * a_ld + (int4)a_tmp_index;
            apd0[0].xy = g_agm_ptr[tmp4.x];
            apd0[0].zw = g_agm_ptr[tmp4.z];

            delta   = (int4)(32, 32, 48, 48);
            tmp4 = delta * a_ld + (int4)a_tmp_index;
            apd0[1].xy = g_agm_ptr[tmp4.x];
            apd0[1].zw = g_agm_ptr[tmp4.z];
            alm[(thread_y) * 32 + thread_x] = apd0[0];
            alm[(thread_y) * 32 + thread_x + 16] = apd0[1];
            barrier(CLK_LOCAL_MEM_FENCE);

            const int b_tmp_index = (ki + thread_y) + (block_index_x * C_BLOCK_SIZE + thread_x) * b_ld ;
            delta   = (int4)(0,0,16,16);
            tmp4 = delta * b_ld + (int4)b_tmp_index;
            apd0[0].xy = g_bgm_ptr[tmp4.x];
            apd0[0].zw = g_bgm_ptr[tmp4.z];

            delta   = (int4)(32, 32, 48, 48);
            tmp4 = delta * b_ld + (int4)b_tmp_index;
            apd0[1].xy = g_bgm_ptr[tmp4.x];
            apd0[1].zw = g_bgm_ptr[tmp4.z];
           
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


		
        int g_index = (block_index_x * C_BLOCK_SIZE + thread_x) * c_ld  + thread_y + block_index_y * C_BLOCK_SIZE;
        const int4 step_index   = (int4)(0,(16) * c_ld,(32) * c_ld,(48) * c_ld);
        float2* g_cgm_ptr = (float2*)cgm;
        int4 tmp_index = (int4)(g_index, g_index + 16, g_index + 32, g_index + 48);
		const float4 reg_factor = (float4)(alpha_re, alpha_im, beta_re, beta_im);
		const float4 reg_nfactor = (float4)(-alpha_im, alpha_re, -beta_im, beta_re);

		//judge lower triangle or  upper triangle
		int4 row_mc = (int4)(block_index_y * C_BLOCK_SIZE + thread_y) + (int4)(0, 32, 0, 32);
		int4 col_mc = (int4)(block_index_x * C_BLOCK_SIZE + thread_x) + (int4)(0, 0, 32, 32);
		const int4 offset_c = (int4)(0, 0, 16, 16);
		const int4 row_id = (row_mc + offset_c);
		const int4 col_id = (col_mc + (int4)(0, 16, 0, 16));
		const int4 judge0 = (int4)(row_id.x) <= col_id;
		const int4 judge1 = (int4)(row_id.z) <= col_id;
		const int4 judge2 = (int4)(row_id.y) <= col_id;
		const int4 judge3 = (int4)(row_id.z) <= col_id;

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

		// local to global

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



//----------------------------------------------------------------------------



__kernel void KernelCGEMM_TN_PackedAlignedNOTOpt(
	///////////////////////////////////
	const int m, const int n, const int k,
	////////////////////////////////////////
	__global const float4 *mat_a, __global const float4 *mat_b, __global const float4 *mat_c,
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
	const int im_sign_a, const int im_sign_b)
{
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
		// Skip if Alpha = 0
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

				// clear data
				reg_ma[0] = (float4)(0, 0, 0, 0);
				reg_ma[1] = (float4)(0, 0, 0, 0);
				reg_mb[0] = (float4)(0, 0, 0, 0);
				reg_mb[1] = (float4)(0, 0, 0, 0);

				// conditional predicate
				const int4 load_row = (int4)((IdxGm + TIDMALy + 0),	  // row ma0
											 (IdxGm + TIDMALy + 32),  // row ma1
											 (IdxGk + TIDMBLx * 2),	  // row mb0
											 (IdxGk + TIDMBLx * 2)	  // row mb1
				);

				const int4 load_col = (int4)((IdxGk + TIDMALx * 2),	 // col ma0
											 (IdxGk + TIDMALx * 2),	 // col ma1
											 (IdxGn + TIDMBLy),		 // col mb0
											 (IdxGn + TIDMBLy + 32)	 // col mb1
				);
				const int4 load_data = (load_row < (int4)(m, m, k, k)) & (load_col < (int4)(k, k, n, n));

				// conditional loading
				if (load_data.x) reg_ma[0] = mat_a[glbma_offset + locma_offset + V4Offset(0 * lda)];
				if (load_data.y) reg_ma[1] = mat_a[glbma_offset + locma_offset + V4Offset(32 * lda)];
				if (load_data.z) reg_mb[0] = mat_b[glbmb_offset + locmb_offset + V4Offset(0 * ldb)];
				if (load_data.w) reg_mb[1] = mat_b[glbmb_offset + locmb_offset + V4Offset(32 * ldb)];
				barrier(CLK_LOCAL_MEM_FENCE);

				reg_ma[0] = reg_ma[0] * ConjAdjustA;
				reg_ma[1] = reg_ma[1] * ConjAdjustA;
				reg_mb[0] = reg_mb[0] * ConjAdjustB;
				reg_mb[1] = reg_mb[1] * ConjAdjustB;

				// transpose to local A
				float2 *dst_la0 = (float2 *)(&loc_ma[0][0][0]);
				dst_la0[TIDMALy + TIDMALx * 2 * 32 + 00] = reg_ma[0].xy;
				dst_la0[TIDMALy + TIDMALx * 2 * 32 + 32] = reg_ma[0].zw;

				float2 *dst_la1 = (float2 *)(&loc_ma[1][0][0]);
				dst_la1[TIDMALy + TIDMALx * 2 * 32 + 00] = reg_ma[1].xy;
				dst_la1[TIDMALy + TIDMALx * 2 * 32 + 32] = reg_ma[1].zw;
				// transpose to local B
				float2 *dst_lb0 = (float2 *)(&loc_mb[0][0][0]);
				dst_lb0[TIDMBLx * 2 * 32 + 0 + TIDMBLy] = reg_mb[0].xy;
				dst_lb0[TIDMBLx * 2 * 32 + 32 + TIDMBLy] = reg_mb[0].zw;

				float2 *dst_lb1 = (float2 *)(&loc_mb[1][0][0]);
				dst_lb1[TIDMBLx * 2 * 32 + 0 + TIDMBLy] = reg_mb[1].xy;
				dst_lb1[TIDMBLx * 2 * 32 + 32 + TIDMBLy] = reg_mb[1].zw;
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

		const int4 glbmc_offset = (int4)(V4Offset(0),					  // part 00
										 V4Offset(0 + 16 * 2 * ldc),	  // part 01
										 V4Offset(16 * 2 + 0),			  // part 10
										 V4Offset(16 * 2 + 16 * 2 * ldc)  // part 11
		);

		const int4 submc_offset_l = glbmc_offset + V4Offset(IdxGm + IdxGn * ldc) + V4Offset(TIDLx * 2 + TIDLy * 2 * ldc);
		const int4 submc_offset_r = submc_offset_l + V4Offset(ldc);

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

		if (cmem_phase) {
			if (load_data_l.x) reg_mc[0] = mat_c[submc_offset_l.x];
			if (load_data_l.y) reg_mc[1] = mat_c[submc_offset_l.y];
			if (load_data_l.z) reg_mc[2] = mat_c[submc_offset_l.z];
			if (load_data_l.w) reg_mc[3] = mat_c[submc_offset_l.w];
			// * right partition
			if (load_data_r.x) reg_mc[4] = mat_c[submc_offset_r.x];
			if (load_data_r.y) reg_mc[5] = mat_c[submc_offset_r.y];
			if (load_data_r.z) reg_mc[6] = mat_c[submc_offset_r.z];
			if (load_data_r.w) reg_mc[7] = mat_c[submc_offset_r.w];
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

		/*
				const int4 ref = load_data_r;
				if (ref.x || ref.y || ref.z || ref.w) {
					const int4 prt = submc_offset_r;
					printf("tid[%2u,%2u] = %4d, %4d, %4d, %4d\n", TIDLx, TIDLy, (int)prt.x, (int)prt.y, (int)prt.z, (int)prt.w);
				}
		*/
		// global write back
		// add [global submatrix offset] and [local submatrix offset]
		if (load_data_l.x) mat_c[submc_offset_l.x] = reg_c[0][0][0];
		if (load_data_l.y) mat_c[submc_offset_l.y] = reg_c[0][1][0];
		if (load_data_l.z) mat_c[submc_offset_l.z] = reg_c[1][0][0];
		if (load_data_l.w) mat_c[submc_offset_l.w] = reg_c[1][1][0];
		// * right partition
		if (load_data_r.x) mat_c[submc_offset_r.x] = reg_c[0][0][1];
		if (load_data_r.y) mat_c[submc_offset_r.y] = reg_c[0][1][1];
		if (load_data_r.z) mat_c[submc_offset_r.z] = reg_c[1][0][1];
		if (load_data_r.w) mat_c[submc_offset_r.w] = reg_c[1][1][1];
		barrier(CLK_LOCAL_MEM_FENCE);
	}
	barrier(CLK_LOCAL_MEM_FENCE);
#endif
}

// allow some float4 elements to be missing
__kernel void KernelCGEMM_TN_NOTPackedAlignedNOTOpt(
	///////////////////////////////////
	const int m, const int n, const int k,
	////////////////////////////////////////
	__global const float2 *mat_a, __global const float2 *mat_b, __global float2 *mat_c,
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
	const int im_sign_a, const int im_sign_b)
{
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
		// Skip if Alpha = 0
		for (IdxGk = 0; IdxGk < k; IdxGk += LKBatch) {
			// global to local
			{
				__private float4 reg_ma[LMNPart];
				__private float4 reg_mb[LMNPart];
				// load_T submatrix A (TIDX to contiguous dimension) (M)
				int glbma_offset = (IdxGm * lda + IdxGk);
				int locma_offset = (TIDMALy * lda + TIDMALx * 2);  // one float4 for each thread
				// load_N submatrix B (TIDX to contiguous dimension) (N)
				int glbmb_offset = (IdxGk + IdxGn * ldb);
				int locmb_offset = (TIDMBLx * 2 + TIDMBLy * ldb);

				// clear data
				reg_ma[0] = (float4)(0, 0, 0, 0);
				reg_ma[1] = (float4)(0, 0, 0, 0);
				reg_mb[0] = (float4)(0, 0, 0, 0);
				reg_mb[1] = (float4)(0, 0, 0, 0);

				// vector segment conditional loading predicate
				const int4 load_row = (int4)((IdxGm + TIDMALy + 0),	  // row ma0
											 (IdxGm + TIDMALy + 32),  // row ma1
											 (IdxGk + TIDMBLx * 2),	  // row mb0
											 (IdxGk + TIDMBLx * 2)	  // row mb1
				);

				const int4 load_col = (int4)((IdxGk + TIDMALx * 2),	 // col ma0
											 (IdxGk + TIDMALx * 2),	 // col ma1
											 (IdxGn + TIDMBLy),		 // col mb0
											 (IdxGn + TIDMBLy + 32)	 // col mb1
				);
				const int4 load_vdata = (load_row < (int4)(m, m, k, k)) & (load_col < (int4)(k, k, n, n));
				// scalar conditional loading prediate
				const int4 offset_vab = (int4)(0, 1, 0, 1);
				const int4 index_a = load_col.xxyy + offset_vab;
				const int4 index_b = load_row.zzww + offset_vab;
				const int4 load_a_elem = index_a < (int4)(k);
				const int4 load_b_elem = index_b < (int4)(k);

				const int submat_a_offset = glbma_offset + locma_offset;
				if (load_vdata.x) {
					if (load_a_elem.x) reg_ma[0].xy = mat_a[submat_a_offset + 0 + 32 * 0 * lda].xy;
					if (load_a_elem.y) reg_ma[0].zw = mat_a[submat_a_offset + 1 + 32 * 0 * lda].xy;
				}
				if (load_vdata.y) {
					if (load_a_elem.z) reg_ma[1].xy = mat_a[submat_a_offset + 0 + 32 * 1 * lda].xy;
					if (load_a_elem.w) reg_ma[1].zw = mat_a[submat_a_offset + 1 + 32 * 1 * lda].xy;
				}

				const int submat_b_offset = glbmb_offset + locmb_offset;
				if (load_vdata.z) {
					if (load_b_elem.x) reg_mb[0].xy = mat_b[submat_b_offset + 0 + ldb * 0].xy;
					if (load_b_elem.y) reg_mb[0].zw = mat_b[submat_b_offset + 1 + ldb * 0].xy;
				}
				if (load_vdata.w) {
					if (load_b_elem.z) reg_mb[1].xy = mat_b[submat_b_offset + 0 + ldb * 32].xy;
					if (load_b_elem.w) reg_mb[1].zw = mat_b[submat_b_offset + 1 + ldb * 32].xy;
				}
				barrier(CLK_LOCAL_MEM_FENCE);

				reg_ma[0] = reg_ma[0] * ConjAdjustA;
				reg_ma[1] = reg_ma[1] * ConjAdjustA;
				reg_mb[0] = reg_mb[0] * ConjAdjustB;
				reg_mb[1] = reg_mb[1] * ConjAdjustB;

				// transpose to local A
				float2 *dst_la0 = (float2 *)(&loc_ma[0][0][0]);
				dst_la0[TIDMALy + TIDMALx * 2 * 32 + 00] = reg_ma[0].xy;
				dst_la0[TIDMALy + TIDMALx * 2 * 32 + 32] = reg_ma[0].zw;

				float2 *dst_la1 = (float2 *)(&loc_ma[1][0][0]);
				dst_la1[TIDMALy + TIDMALx * 2 * 32 + 00] = reg_ma[1].xy;
				dst_la1[TIDMALy + TIDMALx * 2 * 32 + 32] = reg_ma[1].zw;
				// transpose to local B
				float2 *dst_lb0 = (float2 *)(&loc_mb[0][0][0]);
				dst_lb0[TIDMBLx * 2 * 32 + 0 + TIDMBLy] = reg_mb[0].xy;
				dst_lb0[TIDMBLx * 2 * 32 + 32 + TIDMBLy] = reg_mb[0].zw;

				float2 *dst_lb1 = (float2 *)(&loc_mb[1][0][0]);
				dst_lb1[TIDMBLx * 2 * 32 + 0 + TIDMBLy] = reg_mb[1].xy;
				dst_lb1[TIDMBLx * 2 * 32 + 32 + TIDMBLy] = reg_mb[1].zw;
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
		const int4 submc_offset_l = glbmc_offset + (IdxGm + IdxGn * ldc) + (TIDLx * 2 + TIDLy * 2 * ldc);
		const int4 submc_offset_r = submc_offset_l + (ldc);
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
		const int4 ref = load_c_elem;

		/*
				int wx = 1;
				int wy = 0;
				if ((ref.x || ref.y || ref.z || ref.w) && TIDLx == wx && TIDLy == wy) {
					int4 prt = load_data_l;
					printf("tid[%2u,%2u::%3dr %3dc] = %4d, %4d, %4d, %4d\n", TIDLx, TIDLy, IdxGm, IdxGk, (int)prt.x, (int)prt.y, (int)prt.z,
						   (int)prt.w);

					prt = load_data_r;
					printf("tid[%2u,%2u::%3dr %3dc] = %4d, %4d, %4d, %4d\n", TIDLx, TIDLy, IdxGm, IdxGk, (int)prt.x, (int)prt.y, (int)prt.z,
						   (int)prt.w);

					prt = load_c_elem;
					printf("tid[%2u,%2u::%3dr %3dc] = %4d, %4d, %4d, %4d\n", TIDLx, TIDLy, IdxGm, IdxGk, (int)prt.x, (int)prt.y, (int)prt.z,
						   (int)prt.w);
				}
		*/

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
								printf("%2u,%2u = c[%d] = (%f,%f), c[%d] = (%f,%f)\n", TIDLx, TIDLy, submc_offset_l.y + offset_c.x, ref.x,
				   ref.y, submc_offset_l.y + offset_c.y, ref.z, ref.w);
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

		/*
				const int4 ref = load_data_r;
				if (ref.x || ref.y || ref.z || ref.w) {
					const int4 prt = submc_offset_r;
					printf("tid[%2u,%2u] = %4d, %4d, %4d, %4d\n", TIDLx, TIDLy, (int)prt.x, (int)prt.y, (int)prt.z, (int)prt.w);
				}
		*/
		// global write back
		// add [global submatrix offset] and [local submatrix offset]
		// if (load_data_l.x) mat_c[submc_offset_l.x] = reg_c[0][0][0];
		// if (load_data_l.y) mat_c[submc_offset_l.y] = reg_c[0][1][0];
		// if (load_data_l.z) mat_c[submc_offset_l.z] = reg_c[1][0][0];
		// if (load_data_l.w) mat_c[submc_offset_l.w] = reg_c[1][1][0];

		if (load_data_l.x) {
			// reg_mc[0] = mat_c[submc_offset_l.x];				 // c00
			if (load_c_elem.x) mat_c[submc_offset_l.x + offset_c.x] = reg_c[0][0][0].xy;
			if (load_c_elem.y) mat_c[submc_offset_l.x + offset_c.y] = reg_c[0][0][0].zw;

			/*
						if (TIDLx == wx && TIDLy == wy) {
							//printf("load %f,%f,%f,%f\n", reg_c[0][0][0].x, reg_c[0][0][0].y, reg_c[0][0][0].z, reg_c[0][0][0].w);
							int4 ref = submc_offset_l + offset_c;
							printf("offset %d,%d,%d,%d\n", ref.x, ref.y, ref.z, ref.w);
						}
			*/
			// printf("P00[%u,%u] write %d  -> %d,%d\n", TIDGx, TIDGy, submc_offset_l.x, load_c_elem.x, load_c_elem.y);
		}
		if (load_data_l.y) {
			// reg_mc[1] = mat_c[submc_offset_l.y];				 // c01
			if (load_c_elem.x) mat_c[submc_offset_l.y + offset_c.x] = reg_c[0][1][0].xy;
			if (load_c_elem.y) mat_c[submc_offset_l.y + offset_c.y] = reg_c[0][1][0].zw;

			// printf("P01[%u,%u] write %d  -> %d,%d\n", TIDGx, TIDGy, submc_offset_l.y, load_c_elem.x, load_c_elem.y);
		}
		if (load_data_l.z) {
			// reg_mc[2] = mat_c[submc_offset_l.z];				 // c10
			if (load_c_elem.z) mat_c[submc_offset_l.z + offset_c.z] = reg_c[1][0][0].xy;
			if (load_c_elem.w) mat_c[submc_offset_l.z + offset_c.w] = reg_c[1][0][0].zw;

			// printf("P10[%u,%u] write %d  -> %d,%d\n", TIDGx, TIDGy, submc_offset_l.z, load_c_elem.x, load_c_elem.y);
		}
		if (load_data_l.w) {
			// reg_mc[3] = mat_c[submc_offset_l.w];	 // c11
			if (load_c_elem.z) mat_c[submc_offset_l.w + offset_c.z] = reg_c[1][1][0].xy;
			if (load_c_elem.w) mat_c[submc_offset_l.w + offset_c.w] = reg_c[1][1][0].zw;

			// printf("P11[%u,%u] write %d  -> %d,%d\n", TIDGx, TIDGy, submc_offset_l.w, load_c_elem.x, load_c_elem.y);
		}
		// * right partition
		// if (load_data_r.x) mat_c[submc_offset_r.x] = reg_c[0][0][1];
		// if (load_data_r.y) mat_c[submc_offset_r.y] = reg_c[0][1][1];
		// if (load_data_r.z) mat_c[submc_offset_r.z] = reg_c[1][0][1];
		// if (load_data_r.w) mat_c[submc_offset_r.w] = reg_c[1][1][1];
		if (load_data_r.x) {
			// reg_mc[0] = mat_c[submc_offset_l.x];				 // c00
			if (load_c_elem.x) mat_c[submc_offset_r.x + offset_c.x] = reg_c[0][0][1].xy;
			if (load_c_elem.y) mat_c[submc_offset_r.x + offset_c.y] = reg_c[0][0][1].zw;

			// printf("P00R[%u,%u] write %d -> %d,%d\n", TIDGx, TIDGy, submc_offset_r.x, load_c_elem.x, load_c_elem.y);
		}
		if (load_data_r.y) {
			// reg_mc[1] = mat_c[submc_offset_l.y];				 // c01
			if (load_c_elem.x) mat_c[submc_offset_r.y + offset_c.x] = reg_c[0][1][1].xy;
			if (load_c_elem.y) mat_c[submc_offset_r.y + offset_c.y] = reg_c[0][1][1].zw;

			// printf("P01R[%u,%u] write %d -> %d,%d\n", TIDGx, TIDGy, submc_offset_r.y, load_c_elem.x, load_c_elem.y);
		}
		if (load_data_r.z) {
			// reg_mc[2] = mat_c[submc_offset_l.z];				 // c10
			if (load_c_elem.z) mat_c[submc_offset_r.z + offset_c.z] = reg_c[1][0][1].xy;
			if (load_c_elem.w) mat_c[submc_offset_r.z + offset_c.w] = reg_c[1][0][1].zw;
			// printf("P10R[%u,%u] write %d -> %d,%d\n", TIDGx, TIDGy, submc_offset_r.z, load_c_elem.x, load_c_elem.y);
		}
		if (load_data_r.w) {
			// reg_mc[3] = mat_c[submc_offset_l.w];	 // c11
			if (load_c_elem.z) mat_c[submc_offset_r.w + offset_c.z] = reg_c[1][1][1].xy;
			if (load_c_elem.w) mat_c[submc_offset_r.w + offset_c.w] = reg_c[1][1][1].zw;
			// printf("P11R[%u,%u] write %d -> %d,%d\n", TIDGx, TIDGy, submc_offset_r.w, load_c_elem.x, load_c_elem.y);
		}
		barrier(CLK_LOCAL_MEM_FENCE);
	}
	barrier(CLK_LOCAL_MEM_FENCE);
#endif
}

)";