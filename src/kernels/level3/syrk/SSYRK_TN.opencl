R"(
//#define PRECISION 32
#define realMD float4
#define real float
#define K_DIM_SIZE 16
#define N_DIM_SIZE 16
#define BLOCK_SIZE 128
#define INTERN_BLOCK_SIZE 64
#define VEC_DIM_M 4
#define VEC_DIM_K 2
#define INTERNAL_BLOCK_SIZE 16
#define BLOCK_SIZE_X 4
#define BLOCK_SIZE_Y 32

__kernel void sgemm_tn_scalar_lower(const int kSizeM, const int kSizeN, const int kSizeK,
                           const float arg_alpha, const float arg_beta,
                           const __global float* restrict agm,
                           const int a_offset, const int a_ld,
                           const __global float* restrict bgm,
                           const int b_offset, const int b_ld,
                           __global float* cgm, const int c_offset,
                           const int c_ld, const int a_transpose,
                           const int b_transpose, const int c_transpose,
                           const int a_conjugate, const int b_conjugate,
                           __global const int *idex_y, __global const int *idex_x, const int bid_base){
		const int4 group_th_index = (int4)(get_group_id(0), get_group_id(1), get_local_id(0), get_local_id(1));
        const int total_block_id = bid_base + group_th_index.x;
#define block_index_x idex_x[total_block_id]
#define block_index_y idex_y[total_block_id]
#define thread_index_x group_th_index.w
#define thread_index_y group_th_index.z
		const int lid = get_local_linear_id();
		const int thread_x = lid / 16;
        const int thread_y = lid % 16;
		
        __private float4 cpd0[2];
        __private float4 cpd1[2];
        __private float4 cpd2[2];
        __private float4 cpd3[2];
        __private float4 cpd4[2];
        __private float4 cpd5[2];
        __private float4 cpd6[2];
        __private float4 cpd7[2];
        cpd0[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd0[1] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd1[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd1[1] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd2[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd2[1] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd3[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd3[1] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd4[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd4[1] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd5[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd5[1] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd6[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd6[1] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd7[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd7[1] = (float4)(0.0f,0.0f,0.0f,0.0f);
        
        __local float4 alm[BLOCK_SIZE * N_DIM_SIZE / VEC_DIM_M];
		__local float4 blm[BLOCK_SIZE * N_DIM_SIZE / VEC_DIM_M];
		barrier(CLK_LOCAL_MEM_FENCE);
        float* g_agm_ptr = (float*)agm;
        float* g_bgm_ptr = (float*)bgm;
		for(int ki = 0;ki < kSizeK; ki += K_DIM_SIZE)
		{
            __private float4 apd0[2];
            apd0[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
            apd0[1] = (float4)(0.0f,0.0f,0.0f,0.0f);

            const int a_tmp_index = (ki + thread_y) + (block_index_y * BLOCK_SIZE + thread_x) * a_ld + a_offset;
            if((ki + thread_y) < kSizeK){
                const int4 y_index = (int4)block_index_y * BLOCK_SIZE + thread_x;
                int4 delta   = (int4)(0,16,32,48);
                int4 tmp4 = delta * a_ld + (int4)a_tmp_index;
                delta += y_index;
                delta = delta < kSizeM;
                if(delta.x) apd0[0].x = g_agm_ptr[tmp4.x];
                if(delta.y) apd0[0].y = g_agm_ptr[tmp4.y];
                if(delta.z) apd0[0].z = g_agm_ptr[tmp4.z];
                if(delta.w) apd0[0].w = g_agm_ptr[tmp4.w];
                delta   = (int4)(64,80,96,112);
                tmp4 = delta * a_ld + (int4)a_tmp_index;
                delta += y_index;
                delta = delta < kSizeM;
                if(delta.x) apd0[1].x = g_agm_ptr[tmp4.x];
                if(delta.y) apd0[1].y = g_agm_ptr[tmp4.y];
                if(delta.z) apd0[1].z = g_agm_ptr[tmp4.z];
                if(delta.w) apd0[1].w = g_agm_ptr[tmp4.w];
            }
            alm[(thread_y) * 32 + thread_x] = apd0[0];
            alm[(thread_y) * 32 + thread_x + 16] = apd0[1];


            const int b_tmp_index = (ki + thread_y) + (block_index_x * BLOCK_SIZE + thread_x) * b_ld + b_offset;
            if((ki + thread_y) < kSizeK){
                const int4 y_index = (int4)block_index_x * BLOCK_SIZE + thread_x;
                int4 delta   = (int4)(0,16,32,48);
                int4 tmp4 = delta * b_ld + (int4)b_tmp_index;
                delta += y_index;
                delta = delta < kSizeN;
                if(delta.x) apd0[0].x = g_bgm_ptr[tmp4.x];
                if(delta.y) apd0[0].y = g_bgm_ptr[tmp4.y];
                if(delta.z) apd0[0].z = g_bgm_ptr[tmp4.z];
                if(delta.w) apd0[0].w = g_bgm_ptr[tmp4.w];
                delta   = (int4)(64,80,96,112);
                tmp4 = delta * b_ld + (int4)b_tmp_index;
                delta += y_index;
                delta = delta < kSizeN;
                if(delta.x) apd0[1].x = g_bgm_ptr[tmp4.x];
                if(delta.y) apd0[1].y = g_bgm_ptr[tmp4.y];
                if(delta.z) apd0[1].z = g_bgm_ptr[tmp4.z];
                if(delta.w) apd0[1].w = g_bgm_ptr[tmp4.w];
            }
            blm[(thread_y) * 32 + thread_x] = apd0[0];
            blm[(thread_y) * 32 + thread_x + 16] = apd0[1];
            barrier(CLK_LOCAL_MEM_FENCE);
            
            for(int kk = 0;kk < K_DIM_SIZE; kk++){
				__private float4 apd0 = alm[kk * 32 + thread_y];
				__private float4 apd1 = alm[kk * 32 + thread_y + 16];
				__private float4 bpd0 = blm[kk * 32 + thread_x];
				__private float4 bpd1 = blm[kk * 32 + thread_x + 16];
              
				cpd0[0] += apd0 * bpd0.x;
				cpd0[1] += apd1 * bpd0.x;
				cpd1[0] += apd0 * bpd0.y;
				cpd1[1] += apd1 * bpd0.y;
				cpd2[0] += apd0 * bpd0.z;
				cpd2[1] += apd1 * bpd0.z;
				cpd3[0] += apd0 * bpd0.w;
				cpd3[1] += apd1 * bpd0.w;

				cpd4[0] += apd0 * bpd1.x;
				cpd4[1] += apd1 * bpd1.x;
				cpd5[0] += apd0 * bpd1.y;
				cpd5[1] += apd1 * bpd1.y;
				cpd6[0] += apd0 * bpd1.z;
				cpd6[1] += apd1 * bpd1.z;
				cpd7[0] += apd0 * bpd1.w;
				cpd7[1] += apd1 * bpd1.w;
                
			}
			barrier(CLK_LOCAL_MEM_FENCE);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        
        int g_index = (block_index_x * BLOCK_SIZE + thread_x) * c_ld  + thread_y + block_index_y * BLOCK_SIZE + c_offset;
        const int4 step_index   = (int4)(0,(16) * c_ld,(32) * c_ld,(48) * c_ld);
        const int4 step_index16 = (int4)((64) * c_ld,(80) * c_ld,(96) * c_ld,(112) * c_ld);
        float* g_cgm_ptr = (float*)cgm;
        for(int i = 0;i < 2;i++){
            const int4 y_index = (int4)(thread_y + block_index_y * BLOCK_SIZE);
            int4 y_delta = (int4)(i * 64 + 0, i * 64 + 16, i * 64 + 32, i * 64 + 48);
            y_delta += y_index;
            int4 M_index = y_delta;
            y_delta = y_delta < kSizeM;
            int4 tmp_index = (int4)(g_index + i * 64 + 0, g_index + i * 64 + 16, g_index + i * 64 + 32, g_index + i * 64 + 48);
            if(y_delta.x)
            {
                int4 x_delta   = (int4)(0,16,32,48);
                const int4 x_index = block_index_x * BLOCK_SIZE + thread_x;
                x_delta += x_index;
                int4 N_index = x_delta;
                x_delta = (x_delta < kSizeN) & ((int4)(M_index.x) >= N_index);
                if(x_delta.x) g_cgm_ptr[tmp_index.x]                  = arg_alpha * cpd0[i].x + arg_beta * g_cgm_ptr[tmp_index.x] ;
                if(x_delta.y) g_cgm_ptr[tmp_index.x + step_index.y]   = arg_alpha * cpd1[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index.y] ;
                if(x_delta.z) g_cgm_ptr[tmp_index.x + step_index.z]   = arg_alpha * cpd2[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index.z] ;
                if(x_delta.w) g_cgm_ptr[tmp_index.x + step_index.w]   = arg_alpha * cpd3[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index.w] ;

                x_delta   = (int4)(64,80,96,112);
                x_delta += x_index;
                N_index = x_delta;
                x_delta = (x_delta < kSizeN)&((int4)(M_index.x) >= N_index);
                if(x_delta.x) g_cgm_ptr[tmp_index.x + step_index16.x] = arg_alpha * cpd4[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index16.x] ;
                if(x_delta.y) g_cgm_ptr[tmp_index.x + step_index16.y] = arg_alpha * cpd5[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index16.y] ;
                if(x_delta.z) g_cgm_ptr[tmp_index.x + step_index16.z] = arg_alpha * cpd6[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index16.z] ;
                if(x_delta.w) g_cgm_ptr[tmp_index.x + step_index16.w] = arg_alpha * cpd7[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index16.w];
            }
            if(y_delta.y)
            {
                int4 x_delta   = (int4)(0,16,32,48);
                const int4 x_index = block_index_x * BLOCK_SIZE + thread_x;
                x_delta += x_index;
                int4 N_index = x_delta;
                x_delta = (x_delta < kSizeN)& ((int4)(M_index.y) >= N_index);
                if(x_delta.x) g_cgm_ptr[tmp_index.y]                  = arg_alpha * cpd0[i].y + arg_beta * g_cgm_ptr[tmp_index.y] ;
                if(x_delta.y) g_cgm_ptr[tmp_index.y + step_index.y]   = arg_alpha * cpd1[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index.y] ;
                if(x_delta.z) g_cgm_ptr[tmp_index.y + step_index.z]   = arg_alpha * cpd2[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index.z] ;
                if(x_delta.w) g_cgm_ptr[tmp_index.y + step_index.w]   = arg_alpha * cpd3[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index.w] ;

                x_delta   = (int4)(64,80,96,112);
                x_delta += x_index;
                N_index = x_delta;
                x_delta = (x_delta < kSizeN)&((int4)(M_index.y) >= N_index);
                if(x_delta.x) g_cgm_ptr[tmp_index.y + step_index16.x] = arg_alpha * cpd4[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index16.x] ;
                if(x_delta.y) g_cgm_ptr[tmp_index.y + step_index16.y] = arg_alpha * cpd5[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index16.y] ;
                if(x_delta.z) g_cgm_ptr[tmp_index.y + step_index16.z] = arg_alpha * cpd6[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index16.z] ;
                if(x_delta.w) g_cgm_ptr[tmp_index.y + step_index16.w] = arg_alpha * cpd7[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index16.w];
            }
            if(y_delta.z)
            { 
                int4 x_delta   = (int4)(0,16,32,48);
                const int4 x_index = block_index_x * BLOCK_SIZE + thread_x;
                x_delta += x_index;
                int4 N_index = x_delta;
                x_delta = (x_delta < kSizeN)&((int4)(M_index.z) >= N_index);
                if(x_delta.x) g_cgm_ptr[tmp_index.z]                  = arg_alpha * cpd0[i].z + arg_beta * g_cgm_ptr[tmp_index.z] ;
                if(x_delta.y) g_cgm_ptr[tmp_index.z + step_index.y]   = arg_alpha * cpd1[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index.y] ;
                if(x_delta.z) g_cgm_ptr[tmp_index.z + step_index.z]   = arg_alpha * cpd2[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index.z] ;
                if(x_delta.w) g_cgm_ptr[tmp_index.z + step_index.w]   = arg_alpha * cpd3[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index.w] ;
                x_delta   = (int4)(64,80,96,112);
                x_delta += x_index;
                N_index = x_delta;
                x_delta = (x_delta < kSizeN)&((int4)(M_index.z) >= N_index);
                if(x_delta.x) g_cgm_ptr[tmp_index.z + step_index16.x] = arg_alpha * cpd4[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index16.x] ;
                if(x_delta.y) g_cgm_ptr[tmp_index.z + step_index16.y] = arg_alpha * cpd5[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index16.y] ;
                if(x_delta.z) g_cgm_ptr[tmp_index.z + step_index16.z] = arg_alpha * cpd6[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index16.z] ;
                if(x_delta.w) g_cgm_ptr[tmp_index.z + step_index16.w] = arg_alpha * cpd7[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index16.w];
            }
            if(y_delta.w)
            {
                int4 x_delta   = (int4)(0,16,32,48);
                const int4 x_index = block_index_x * BLOCK_SIZE + thread_x;
                x_delta += x_index;
                int4 N_index = x_delta;
                x_delta = (x_delta < kSizeN)&((int4)(M_index.w) >= N_index);
                if(x_delta.x) g_cgm_ptr[tmp_index.w]                  = arg_alpha * cpd0[i].w + arg_beta * g_cgm_ptr[tmp_index.w] ; 
                if(x_delta.y) g_cgm_ptr[tmp_index.w + step_index.y]   = arg_alpha * cpd1[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index.y] ;  
                if(x_delta.z) g_cgm_ptr[tmp_index.w + step_index.z]   = arg_alpha * cpd2[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index.z] ;  
                if(x_delta.w) g_cgm_ptr[tmp_index.w + step_index.w]   = arg_alpha * cpd3[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index.w] ; 
                x_delta   = (int4)(64,80,96,112);
                x_delta += x_index;
                N_index = x_delta;
                x_delta = (x_delta < kSizeN)&((int4)(M_index.w) >= N_index);
                if(x_delta.x) g_cgm_ptr[tmp_index.w + step_index16.x] = arg_alpha * cpd4[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index16.x]; 
                if(x_delta.y) g_cgm_ptr[tmp_index.w + step_index16.y] = arg_alpha * cpd5[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index16.y];  
                if(x_delta.z) g_cgm_ptr[tmp_index.w + step_index16.z] = arg_alpha * cpd6[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index16.z];  
                if(x_delta.w) g_cgm_ptr[tmp_index.w + step_index16.w] = arg_alpha * cpd7[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index16.w]; 
            }    
        }
       
        
}
__kernel void sgemm_tn_lower(const int kSizeM, const int kSizeN, const int kSizeK,
                           const float arg_alpha, const float arg_beta,
                           const __global float* restrict agm,
                           const int a_offset, const int a_ld,
                           const __global float* restrict bgm,
                           const int b_offset, const int b_ld,
                           __global float* cgm, const int c_offset,
                           const int c_ld, const int a_transpose,
                           const int b_transpose, const int c_transpose,
                           const int a_conjugate, const int b_conjugate,
                           __global const int *idex_y, __global const int *idex_x, const int bid_base){
		const int4 group_th_index = (int4)(get_group_id(0), get_group_id(1), get_local_id(0), get_local_id(1));
        const int total_block_id = bid_base + group_th_index.x;
#define block_index_x idex_x[total_block_id]
#define block_index_y idex_y[total_block_id]
#define thread_index_x group_th_index.w
#define thread_index_y group_th_index.z
		const int lid = get_local_linear_id();
		const int thread_x = lid / 16;
        const int thread_y = lid % 16;
		
        __private float4 cpd0[2];
        __private float4 cpd1[2];
        __private float4 cpd2[2];
        __private float4 cpd3[2];
        __private float4 cpd4[2];
        __private float4 cpd5[2];
        __private float4 cpd6[2];
        __private float4 cpd7[2];
        cpd0[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd0[1] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd1[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd1[1] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd2[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd2[1] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd3[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd3[1] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd4[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd4[1] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd5[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd5[1] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd6[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd6[1] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd7[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd7[1] = (float4)(0.0f,0.0f,0.0f,0.0f);
        
        __local float4 alm[BLOCK_SIZE * N_DIM_SIZE / VEC_DIM_M];
		__local float4 blm[BLOCK_SIZE * N_DIM_SIZE / VEC_DIM_M];
		barrier(CLK_LOCAL_MEM_FENCE);
        float* g_agm_ptr = (float*)agm;
        float* g_bgm_ptr = (float*)bgm;
		for(int ki = 0;ki < kSizeK; ki += K_DIM_SIZE)
		{
            __private float4 apd0[2];
            apd0[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
            apd0[1] = (float4)(0.0f,0.0f,0.0f,0.0f);

            const int a_tmp_index = (ki + thread_y) + (block_index_y * BLOCK_SIZE + thread_x) * a_ld + a_offset;
            int4 delta   = (int4)(0,16,32,48);
            int4 tmp4 = delta * a_ld + (int4)a_tmp_index;
            apd0[0].x = g_agm_ptr[tmp4.x];
            apd0[0].y = g_agm_ptr[tmp4.y];
            apd0[0].z = g_agm_ptr[tmp4.z];
            apd0[0].w = g_agm_ptr[tmp4.w];

            delta   = (int4)(64,80,96,112);
            tmp4 = delta * a_ld + (int4)a_tmp_index;
            apd0[1].x = g_agm_ptr[tmp4.x];
            apd0[1].y = g_agm_ptr[tmp4.y];
            apd0[1].z = g_agm_ptr[tmp4.z];
            apd0[1].w = g_agm_ptr[tmp4.w];
            alm[(thread_y) * 32 + thread_x] = apd0[0];
            alm[(thread_y) * 32 + thread_x + 16] = apd0[1];
            barrier(CLK_LOCAL_MEM_FENCE);

            const int b_tmp_index = (ki + thread_y) + (block_index_x * BLOCK_SIZE + thread_x) * b_ld + b_offset;
            delta   = (int4)(0,16,32,48);
            tmp4 = delta * b_ld + (int4)b_tmp_index;
            apd0[0].x = g_bgm_ptr[tmp4.x];
            apd0[0].y = g_bgm_ptr[tmp4.y];
            apd0[0].z = g_bgm_ptr[tmp4.z];
            apd0[0].w = g_bgm_ptr[tmp4.w];

            delta   = (int4)(64,80,96,112);
            tmp4 = delta * b_ld + (int4)b_tmp_index;
            apd0[1].x = g_bgm_ptr[tmp4.x];
            apd0[1].y = g_bgm_ptr[tmp4.y];
            apd0[1].z = g_bgm_ptr[tmp4.z];
            apd0[1].w = g_bgm_ptr[tmp4.w];
            blm[(thread_y) * 32 + thread_x] = apd0[0];
            blm[(thread_y) * 32 + thread_x + 16] = apd0[1];
            barrier(CLK_LOCAL_MEM_FENCE);
            for(int kk = 0;kk < K_DIM_SIZE; kk++){
				__private float4 apd0 = alm[kk * 32 + thread_y];
				__private float4 apd1 = alm[kk * 32 + thread_y + 16];
				__private float4 bpd0 = blm[kk * 32 + thread_x];
				__private float4 bpd1 = blm[kk * 32 + thread_x + 16];
              
				cpd0[0] += apd0 * bpd0.x;
				cpd0[1] += apd1 * bpd0.x;
				cpd1[0] += apd0 * bpd0.y;
				cpd1[1] += apd1 * bpd0.y;
				cpd2[0] += apd0 * bpd0.z;
				cpd2[1] += apd1 * bpd0.z;
				cpd3[0] += apd0 * bpd0.w;
				cpd3[1] += apd1 * bpd0.w;

				cpd4[0] += apd0 * bpd1.x;
				cpd4[1] += apd1 * bpd1.x;
				cpd5[0] += apd0 * bpd1.y;
				cpd5[1] += apd1 * bpd1.y;
				cpd6[0] += apd0 * bpd1.z;
				cpd6[1] += apd1 * bpd1.z;
				cpd7[0] += apd0 * bpd1.w;
				cpd7[1] += apd1 * bpd1.w;
			}
			barrier(CLK_LOCAL_MEM_FENCE);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        
        int g_index = (block_index_x * BLOCK_SIZE + thread_x) * c_ld  + thread_y + block_index_y * BLOCK_SIZE + c_offset;
        const int4 step_index   = (int4)(0,(16) * c_ld,(32) * c_ld,(48) * c_ld);
        const int4 step_index16 = (int4)((64) * c_ld,(80) * c_ld,(96) * c_ld,(112) * c_ld);
        float* g_cgm_ptr = (float*)cgm;
        for(int i = 0;i < 2;i++){
            const int4 y_index = (int4)(thread_y + block_index_y * BLOCK_SIZE);
            int4 y_delta = (int4)(i * 64 + 0, i * 64 + 16, i * 64 + 32, i * 64 + 48);
            y_delta += y_index;
            int4 M_index = y_delta;
            int4 tmp_index = (int4)(g_index + i * 64 + 0, g_index + i * 64 + 16, g_index + i * 64 + 32, g_index + i * 64 + 48);
            
            int4 x_delta   = (int4)(0,16,32,48);
            const int4 x_index = block_index_x * BLOCK_SIZE + thread_x;
            x_delta += x_index;
            int4 N_index = x_delta;
            N_index = (int4)(M_index.x) >= x_delta;            
            if(N_index.x) g_cgm_ptr[tmp_index.x]                  = arg_alpha * cpd0[i].x + arg_beta * g_cgm_ptr[tmp_index.x] ;
            if(N_index.y) g_cgm_ptr[tmp_index.x + step_index.y]   = arg_alpha * cpd1[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index.y] ;
            if(N_index.z) g_cgm_ptr[tmp_index.x + step_index.z]   = arg_alpha * cpd2[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index.z] ;
            if(N_index.w) g_cgm_ptr[tmp_index.x + step_index.w]   = arg_alpha * cpd3[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index.w] ;


            int4 x_delta16 = (int4)(64,80,96,112);
            x_delta16 += x_index;
            int4 N_index16 = (int4)(M_index.x) >= x_delta16;
            if(N_index16.x) g_cgm_ptr[tmp_index.x + step_index16.x] = arg_alpha * cpd4[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index16.x] ;
            if(N_index16.y) g_cgm_ptr[tmp_index.x + step_index16.y] = arg_alpha * cpd5[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index16.y] ;
            if(N_index16.z) g_cgm_ptr[tmp_index.x + step_index16.z] = arg_alpha * cpd6[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index16.z] ;
            if(N_index16.w) g_cgm_ptr[tmp_index.x + step_index16.w] = arg_alpha * cpd7[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index16.w];


            N_index = (int4)(M_index.y) >= x_delta;
            N_index16 = (int4)(M_index.y) >= x_delta16;
            if(N_index.x) g_cgm_ptr[tmp_index.y]                  = arg_alpha * cpd0[i].y + arg_beta * g_cgm_ptr[tmp_index.y] ;
            if(N_index.y) g_cgm_ptr[tmp_index.y + step_index.y]   = arg_alpha * cpd1[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index.y] ;
            if(N_index.z) g_cgm_ptr[tmp_index.y + step_index.z]   = arg_alpha * cpd2[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index.z] ;
            if(N_index.w) g_cgm_ptr[tmp_index.y + step_index.w]   = arg_alpha * cpd3[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index.w] ;

               
            if(N_index16.x) g_cgm_ptr[tmp_index.y + step_index16.x] = arg_alpha * cpd4[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index16.x] ;
            if(N_index16.y) g_cgm_ptr[tmp_index.y + step_index16.y] = arg_alpha * cpd5[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index16.y] ;
            if(N_index16.z) g_cgm_ptr[tmp_index.y + step_index16.z] = arg_alpha * cpd6[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index16.z] ;
            if(N_index16.w) g_cgm_ptr[tmp_index.y + step_index16.w] = arg_alpha * cpd7[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index16.w];


            N_index = (int4)(M_index.z) >= x_delta;
            N_index16 = (int4)(M_index.z) >= x_delta16;
            if(N_index.x) g_cgm_ptr[tmp_index.z]                  = arg_alpha * cpd0[i].z + arg_beta * g_cgm_ptr[tmp_index.z] ;
            if(N_index.y) g_cgm_ptr[tmp_index.z + step_index.y]   = arg_alpha * cpd1[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index.y] ;
            if(N_index.z) g_cgm_ptr[tmp_index.z + step_index.z]   = arg_alpha * cpd2[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index.z] ;
            if(N_index.w) g_cgm_ptr[tmp_index.z + step_index.w]   = arg_alpha * cpd3[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index.w] ;
              
            if(N_index16.x) g_cgm_ptr[tmp_index.z + step_index16.x] = arg_alpha * cpd4[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index16.x] ;
            if(N_index16.y) g_cgm_ptr[tmp_index.z + step_index16.y] = arg_alpha * cpd5[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index16.y] ;
            if(N_index16.z) g_cgm_ptr[tmp_index.z + step_index16.z] = arg_alpha * cpd6[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index16.z] ;
            if(N_index16.w) g_cgm_ptr[tmp_index.z + step_index16.w] = arg_alpha * cpd7[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index16.w];


            N_index = (int4)(M_index.w) >= x_delta;
            N_index16 = (int4)(M_index.w) >= x_delta16;
            if(N_index.x) g_cgm_ptr[tmp_index.w]                  = arg_alpha * cpd0[i].w + arg_beta * g_cgm_ptr[tmp_index.w] ; 
            if(N_index.y) g_cgm_ptr[tmp_index.w + step_index.y]   = arg_alpha * cpd1[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index.y] ;  
            if(N_index.z) g_cgm_ptr[tmp_index.w + step_index.z]   = arg_alpha * cpd2[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index.z] ;  
            if(N_index.w) g_cgm_ptr[tmp_index.w + step_index.w]   = arg_alpha * cpd3[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index.w] ; 
               
            if(N_index16.x) g_cgm_ptr[tmp_index.w + step_index16.x] = arg_alpha * cpd4[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index16.x]; 
            if(N_index16.y) g_cgm_ptr[tmp_index.w + step_index16.y] = arg_alpha * cpd5[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index16.y];  
            if(N_index16.z) g_cgm_ptr[tmp_index.w + step_index16.z] = arg_alpha * cpd6[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index16.z];  
            if(N_index16.w) g_cgm_ptr[tmp_index.w + step_index16.w] = arg_alpha * cpd7[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index16.w]; 
                
        }
       
        
}


__kernel void sgemm_tn_scalar_upper(const int kSizeM, const int kSizeN, const int kSizeK,
                           const float arg_alpha, const float arg_beta,
                           const __global float* restrict agm,
                           const int a_offset, const int a_ld,
                           const __global float* restrict bgm,
                           const int b_offset, const int b_ld,
                           __global float* cgm, const int c_offset,
                           const int c_ld, const int a_transpose,
                           const int b_transpose, const int c_transpose,
                           const int a_conjugate, const int b_conjugate,
                           __global const int *idex_y, __global const int *idex_x, const int bid_base){
		const int4 group_th_index = (int4)(get_group_id(0), get_group_id(1), get_local_id(0), get_local_id(1));
        const int total_block_id = bid_base + group_th_index.x;
#define block_index_x idex_x[total_block_id]
#define block_index_y idex_y[total_block_id]
#define thread_index_x group_th_index.w
#define thread_index_y group_th_index.z
		const int lid = get_local_linear_id();
		const int thread_x = lid / 16;
        const int thread_y = lid % 16;
		
        __private float4 cpd0[2];
        __private float4 cpd1[2];
        __private float4 cpd2[2];
        __private float4 cpd3[2];
        __private float4 cpd4[2];
        __private float4 cpd5[2];
        __private float4 cpd6[2];
        __private float4 cpd7[2];
        cpd0[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd0[1] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd1[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd1[1] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd2[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd2[1] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd3[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd3[1] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd4[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd4[1] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd5[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd5[1] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd6[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd6[1] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd7[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd7[1] = (float4)(0.0f,0.0f,0.0f,0.0f);
        
        __local float4 alm[BLOCK_SIZE * N_DIM_SIZE / VEC_DIM_M];
		__local float4 blm[BLOCK_SIZE * N_DIM_SIZE / VEC_DIM_M];
		barrier(CLK_LOCAL_MEM_FENCE);
        float* g_agm_ptr = (float*)agm;
        float* g_bgm_ptr = (float*)bgm;
		for(int ki = 0;ki < kSizeK; ki += K_DIM_SIZE)
		{
            __private float4 apd0[2];
            apd0[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
            apd0[1] = (float4)(0.0f,0.0f,0.0f,0.0f);

            const int a_tmp_index = (ki + thread_y) + (block_index_y * BLOCK_SIZE + thread_x) * a_ld + a_offset;
            if((ki + thread_y) < kSizeK){
                const int4 y_index = (int4)block_index_y * BLOCK_SIZE + thread_x;
                int4 delta   = (int4)(0,16,32,48);
                int4 tmp4 = delta * a_ld + (int4)a_tmp_index;
                delta += y_index;
                delta = delta < kSizeM;
                if(delta.x) apd0[0].x = g_agm_ptr[tmp4.x];
                if(delta.y) apd0[0].y = g_agm_ptr[tmp4.y];
                if(delta.z) apd0[0].z = g_agm_ptr[tmp4.z];
                if(delta.w) apd0[0].w = g_agm_ptr[tmp4.w];
                delta   = (int4)(64,80,96,112);
                tmp4 = delta * a_ld + (int4)a_tmp_index;
                delta += y_index;
                delta = delta < kSizeM;
                if(delta.x) apd0[1].x = g_agm_ptr[tmp4.x];
                if(delta.y) apd0[1].y = g_agm_ptr[tmp4.y];
                if(delta.z) apd0[1].z = g_agm_ptr[tmp4.z];
                if(delta.w) apd0[1].w = g_agm_ptr[tmp4.w];
            }
            alm[(thread_y) * 32 + thread_x] = apd0[0];
            alm[(thread_y) * 32 + thread_x + 16] = apd0[1];


            const int b_tmp_index = (ki + thread_y) + (block_index_x * BLOCK_SIZE + thread_x) * b_ld + b_offset;
            if((ki + thread_y) < kSizeK){
                const int4 y_index = (int4)block_index_x * BLOCK_SIZE + thread_x;
                int4 delta   = (int4)(0,16,32,48);
                int4 tmp4 = delta * b_ld + (int4)b_tmp_index;
                delta += y_index;
                delta = delta < kSizeN;
                if(delta.x) apd0[0].x = g_bgm_ptr[tmp4.x];
                if(delta.y) apd0[0].y = g_bgm_ptr[tmp4.y];
                if(delta.z) apd0[0].z = g_bgm_ptr[tmp4.z];
                if(delta.w) apd0[0].w = g_bgm_ptr[tmp4.w];
                delta   = (int4)(64,80,96,112);
                tmp4 = delta * b_ld + (int4)b_tmp_index;
                delta += y_index;
                delta = delta < kSizeN;
                if(delta.x) apd0[1].x = g_bgm_ptr[tmp4.x];
                if(delta.y) apd0[1].y = g_bgm_ptr[tmp4.y];
                if(delta.z) apd0[1].z = g_bgm_ptr[tmp4.z];
                if(delta.w) apd0[1].w = g_bgm_ptr[tmp4.w];
            }
            blm[(thread_y) * 32 + thread_x] = apd0[0];
            blm[(thread_y) * 32 + thread_x + 16] = apd0[1];
            barrier(CLK_LOCAL_MEM_FENCE);
            
            for(int kk = 0;kk < K_DIM_SIZE; kk++){
				__private float4 apd0 = alm[kk * 32 + thread_y];
				__private float4 apd1 = alm[kk * 32 + thread_y + 16];
				__private float4 bpd0 = blm[kk * 32 + thread_x];
				__private float4 bpd1 = blm[kk * 32 + thread_x + 16];
              
				cpd0[0] += apd0 * bpd0.x;
				cpd0[1] += apd1 * bpd0.x;
				cpd1[0] += apd0 * bpd0.y;
				cpd1[1] += apd1 * bpd0.y;
				cpd2[0] += apd0 * bpd0.z;
				cpd2[1] += apd1 * bpd0.z;
				cpd3[0] += apd0 * bpd0.w;
				cpd3[1] += apd1 * bpd0.w;

				cpd4[0] += apd0 * bpd1.x;
				cpd4[1] += apd1 * bpd1.x;
				cpd5[0] += apd0 * bpd1.y;
				cpd5[1] += apd1 * bpd1.y;
				cpd6[0] += apd0 * bpd1.z;
				cpd6[1] += apd1 * bpd1.z;
				cpd7[0] += apd0 * bpd1.w;
				cpd7[1] += apd1 * bpd1.w;
                
			}
			barrier(CLK_LOCAL_MEM_FENCE);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        
        int g_index = (block_index_x * BLOCK_SIZE + thread_x) * c_ld  + thread_y + block_index_y * BLOCK_SIZE + c_offset;
        const int4 step_index   = (int4)(0,(16) * c_ld,(32) * c_ld,(48) * c_ld);
        const int4 step_index16 = (int4)((64) * c_ld,(80) * c_ld,(96) * c_ld,(112) * c_ld);
        float* g_cgm_ptr = (float*)cgm;
        for(int i = 0;i < 2;i++){
            const int4 y_index = (int4)(thread_y + block_index_y * BLOCK_SIZE);
            int4 y_delta = (int4)(i * 64 + 0, i * 64 + 16, i * 64 + 32, i * 64 + 48);
            y_delta += y_index;
            int4 M_index = y_delta;
            y_delta = y_delta < kSizeM;
            int4 tmp_index = (int4)(g_index + i * 64 + 0, g_index + i * 64 + 16, g_index + i * 64 + 32, g_index + i * 64 + 48);
            if(y_delta.x)
            {
                int4 x_delta   = (int4)(0,16,32,48);
                const int4 x_index = block_index_x * BLOCK_SIZE + thread_x;
                x_delta += x_index;
                int4 N_index = x_delta;
                x_delta = (x_delta < kSizeN)&((int4)(M_index.x) <= N_index);
                if(x_delta.x) g_cgm_ptr[tmp_index.x]                  = arg_alpha * cpd0[i].x + arg_beta * g_cgm_ptr[tmp_index.x] ;
                if(x_delta.y) g_cgm_ptr[tmp_index.x + step_index.y]   = arg_alpha * cpd1[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index.y] ;
                if(x_delta.z) g_cgm_ptr[tmp_index.x + step_index.z]   = arg_alpha * cpd2[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index.z] ;
                if(x_delta.w) g_cgm_ptr[tmp_index.x + step_index.w]   = arg_alpha * cpd3[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index.w] ;

                x_delta   = (int4)(64,80,96,112);
                x_delta += x_index;
                N_index = x_delta;
                x_delta = (x_delta < kSizeN)&((int4)(M_index.x) <= N_index);
                if(x_delta.x) g_cgm_ptr[tmp_index.x + step_index16.x] = arg_alpha * cpd4[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index16.x] ;
                if(x_delta.y) g_cgm_ptr[tmp_index.x + step_index16.y] = arg_alpha * cpd5[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index16.y] ;
                if(x_delta.z) g_cgm_ptr[tmp_index.x + step_index16.z] = arg_alpha * cpd6[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index16.z] ;
                if(x_delta.w) g_cgm_ptr[tmp_index.x + step_index16.w] = arg_alpha * cpd7[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index16.w];
            }
            if(y_delta.y)
            {
                int4 x_delta   = (int4)(0,16,32,48);
                const int4 x_index = block_index_x * BLOCK_SIZE + thread_x;
                x_delta += x_index;
                int4 N_index = x_delta;
                x_delta = (x_delta < kSizeN)& ((int4)(M_index.y) <= N_index);
                if(x_delta.x) g_cgm_ptr[tmp_index.y]                  = arg_alpha * cpd0[i].y + arg_beta * g_cgm_ptr[tmp_index.y] ;
                if(x_delta.y) g_cgm_ptr[tmp_index.y + step_index.y]   = arg_alpha * cpd1[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index.y] ;
                if(x_delta.z) g_cgm_ptr[tmp_index.y + step_index.z]   = arg_alpha * cpd2[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index.z] ;
                if(x_delta.w) g_cgm_ptr[tmp_index.y + step_index.w]   = arg_alpha * cpd3[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index.w] ;

                x_delta   = (int4)(64,80,96,112);
                x_delta += x_index;
                N_index = x_delta;
                x_delta = (x_delta < kSizeN)&((int4)(M_index.y) <= N_index);
                if(x_delta.x) g_cgm_ptr[tmp_index.y + step_index16.x] = arg_alpha * cpd4[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index16.x] ;
                if(x_delta.y) g_cgm_ptr[tmp_index.y + step_index16.y] = arg_alpha * cpd5[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index16.y] ;
                if(x_delta.z) g_cgm_ptr[tmp_index.y + step_index16.z] = arg_alpha * cpd6[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index16.z] ;
                if(x_delta.w) g_cgm_ptr[tmp_index.y + step_index16.w] = arg_alpha * cpd7[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index16.w];
            }
            if(y_delta.z)
            { 
                int4 x_delta   = (int4)(0,16,32,48);
                const int4 x_index = block_index_x * BLOCK_SIZE + thread_x;
                x_delta += x_index;
                int4 N_index = x_delta;
                x_delta = (x_delta < kSizeN)&((int4)(M_index.z) <= N_index);
                if(x_delta.x) g_cgm_ptr[tmp_index.z]                  = arg_alpha * cpd0[i].z + arg_beta * g_cgm_ptr[tmp_index.z] ;
                if(x_delta.y) g_cgm_ptr[tmp_index.z + step_index.y]   = arg_alpha * cpd1[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index.y] ;
                if(x_delta.z) g_cgm_ptr[tmp_index.z + step_index.z]   = arg_alpha * cpd2[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index.z] ;
                if(x_delta.w) g_cgm_ptr[tmp_index.z + step_index.w]   = arg_alpha * cpd3[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index.w] ;
                x_delta   = (int4)(64,80,96,112);
                x_delta += x_index;
                N_index = x_delta;
                x_delta = (x_delta < kSizeN)&((int4)(M_index.z) <= N_index);
                if(x_delta.x) g_cgm_ptr[tmp_index.z + step_index16.x] = arg_alpha * cpd4[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index16.x] ;
                if(x_delta.y) g_cgm_ptr[tmp_index.z + step_index16.y] = arg_alpha * cpd5[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index16.y] ;
                if(x_delta.z) g_cgm_ptr[tmp_index.z + step_index16.z] = arg_alpha * cpd6[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index16.z] ;
                if(x_delta.w) g_cgm_ptr[tmp_index.z + step_index16.w] = arg_alpha * cpd7[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index16.w];
            }
            if(y_delta.w)
            {
                int4 x_delta   = (int4)(0,16,32,48);
                const int4 x_index = block_index_x * BLOCK_SIZE + thread_x;
                x_delta += x_index;
                int4 N_index = x_delta;
                x_delta = (x_delta < kSizeN)&((int4)(M_index.w) <= N_index);
                if(x_delta.x) g_cgm_ptr[tmp_index.w]                  = arg_alpha * cpd0[i].w + arg_beta * g_cgm_ptr[tmp_index.w] ; 
                if(x_delta.y) g_cgm_ptr[tmp_index.w + step_index.y]   = arg_alpha * cpd1[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index.y] ;  
                if(x_delta.z) g_cgm_ptr[tmp_index.w + step_index.z]   = arg_alpha * cpd2[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index.z] ;  
                if(x_delta.w) g_cgm_ptr[tmp_index.w + step_index.w]   = arg_alpha * cpd3[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index.w] ; 
                x_delta   = (int4)(64,80,96,112);
                x_delta += x_index;
                N_index = x_delta;
                x_delta = (x_delta < kSizeN)&((int4)(M_index.w) <= N_index);
                if(x_delta.x) g_cgm_ptr[tmp_index.w + step_index16.x] = arg_alpha * cpd4[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index16.x]; 
                if(x_delta.y) g_cgm_ptr[tmp_index.w + step_index16.y] = arg_alpha * cpd5[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index16.y];  
                if(x_delta.z) g_cgm_ptr[tmp_index.w + step_index16.z] = arg_alpha * cpd6[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index16.z];  
                if(x_delta.w) g_cgm_ptr[tmp_index.w + step_index16.w] = arg_alpha * cpd7[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index16.w]; 
            }    
        }
       
        
}
__kernel void sgemm_tn_upper(const int kSizeM, const int kSizeN, const int kSizeK,
                           const float arg_alpha, const float arg_beta,
                           const __global float* restrict agm,
                           const int a_offset, const int a_ld,
                           const __global float* restrict bgm,
                           const int b_offset, const int b_ld,
                           __global float* cgm, const int c_offset,
                           const int c_ld, const int a_transpose,
                           const int b_transpose, const int c_transpose,
                           const int a_conjugate, const int b_conjugate,
                           __global const int *idex_y, __global const int *idex_x, const int bid_base){
		const int4 group_th_index = (int4)(get_group_id(0), get_group_id(1), get_local_id(0), get_local_id(1));
        const int total_block_id = bid_base + group_th_index.x;
#define block_index_x idex_x[total_block_id]
#define block_index_y idex_y[total_block_id]
#define thread_index_x group_th_index.w
#define thread_index_y group_th_index.z
		const int lid = get_local_linear_id();
		const int thread_x = lid / 16;
        const int thread_y = lid % 16;
		
        __private float4 cpd0[2];
        __private float4 cpd1[2];
        __private float4 cpd2[2];
        __private float4 cpd3[2];
        __private float4 cpd4[2];
        __private float4 cpd5[2];
        __private float4 cpd6[2];
        __private float4 cpd7[2];
        cpd0[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd0[1] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd1[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd1[1] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd2[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd2[1] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd3[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd3[1] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd4[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd4[1] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd5[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd5[1] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd6[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd6[1] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd7[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
        cpd7[1] = (float4)(0.0f,0.0f,0.0f,0.0f);
        
        __local float4 alm[BLOCK_SIZE * N_DIM_SIZE / VEC_DIM_M];
		__local float4 blm[BLOCK_SIZE * N_DIM_SIZE / VEC_DIM_M];
		barrier(CLK_LOCAL_MEM_FENCE);
        float* g_agm_ptr = (float*)agm;
        float* g_bgm_ptr = (float*)bgm;
		for(int ki = 0;ki < kSizeK; ki += K_DIM_SIZE)
		{
            __private float4 apd0[2];
            apd0[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
            apd0[1] = (float4)(0.0f,0.0f,0.0f,0.0f);

            const int a_tmp_index = (ki + thread_y) + (block_index_y * BLOCK_SIZE + thread_x) * a_ld + a_offset;
            int4 delta   = (int4)(0,16,32,48);
            int4 tmp4 = delta * a_ld + (int4)a_tmp_index;
            apd0[0].x = g_agm_ptr[tmp4.x];
            apd0[0].y = g_agm_ptr[tmp4.y];
            apd0[0].z = g_agm_ptr[tmp4.z];
            apd0[0].w = g_agm_ptr[tmp4.w];

            delta   = (int4)(64,80,96,112);
            tmp4 = delta * a_ld + (int4)a_tmp_index;
            apd0[1].x = g_agm_ptr[tmp4.x];
            apd0[1].y = g_agm_ptr[tmp4.y];
            apd0[1].z = g_agm_ptr[tmp4.z];
            apd0[1].w = g_agm_ptr[tmp4.w];
            alm[(thread_y) * 32 + thread_x] = apd0[0];
            alm[(thread_y) * 32 + thread_x + 16] = apd0[1];
            barrier(CLK_LOCAL_MEM_FENCE);

            const int b_tmp_index = (ki + thread_y) + (block_index_x * BLOCK_SIZE + thread_x) * b_ld + b_offset;
            delta   = (int4)(0,16,32,48);
            tmp4 = delta * b_ld + (int4)b_tmp_index;
            apd0[0].x = g_bgm_ptr[tmp4.x];
            apd0[0].y = g_bgm_ptr[tmp4.y];
            apd0[0].z = g_bgm_ptr[tmp4.z];
            apd0[0].w = g_bgm_ptr[tmp4.w];

            delta   = (int4)(64,80,96,112);
            tmp4 = delta * b_ld + (int4)b_tmp_index;
            apd0[1].x = g_bgm_ptr[tmp4.x];
            apd0[1].y = g_bgm_ptr[tmp4.y];
            apd0[1].z = g_bgm_ptr[tmp4.z];
            apd0[1].w = g_bgm_ptr[tmp4.w];
            blm[(thread_y) * 32 + thread_x] = apd0[0];
            blm[(thread_y) * 32 + thread_x + 16] = apd0[1];
            barrier(CLK_LOCAL_MEM_FENCE);
            for(int kk = 0;kk < K_DIM_SIZE; kk++){
				__private float4 apd0 = alm[kk * 32 + thread_y];
				__private float4 apd1 = alm[kk * 32 + thread_y + 16];
				__private float4 bpd0 = blm[kk * 32 + thread_x];
				__private float4 bpd1 = blm[kk * 32 + thread_x + 16];
              
				cpd0[0] += apd0 * bpd0.x;
				cpd0[1] += apd1 * bpd0.x;
				cpd1[0] += apd0 * bpd0.y;
				cpd1[1] += apd1 * bpd0.y;
				cpd2[0] += apd0 * bpd0.z;
				cpd2[1] += apd1 * bpd0.z;
				cpd3[0] += apd0 * bpd0.w;
				cpd3[1] += apd1 * bpd0.w;

				cpd4[0] += apd0 * bpd1.x;
				cpd4[1] += apd1 * bpd1.x;
				cpd5[0] += apd0 * bpd1.y;
				cpd5[1] += apd1 * bpd1.y;
				cpd6[0] += apd0 * bpd1.z;
				cpd6[1] += apd1 * bpd1.z;
				cpd7[0] += apd0 * bpd1.w;
				cpd7[1] += apd1 * bpd1.w;
			}
			barrier(CLK_LOCAL_MEM_FENCE);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        
        int g_index = (block_index_x * BLOCK_SIZE + thread_x) * c_ld  + thread_y + block_index_y * BLOCK_SIZE + c_offset;
        const int4 step_index   = (int4)(0,(16) * c_ld,(32) * c_ld,(48) * c_ld);
        const int4 step_index16 = (int4)((64) * c_ld,(80) * c_ld,(96) * c_ld,(112) * c_ld);
        float* g_cgm_ptr = (float*)cgm;
        for(int i = 0;i < 2;i++){
            const int4 y_index = (int4)(thread_y + block_index_y * BLOCK_SIZE);
            int4 y_delta = (int4)(i * 64 + 0, i * 64 + 16, i * 64 + 32, i * 64 + 48);
            y_delta += y_index;
            int4 M_index = y_delta;
            int4 tmp_index = (int4)(g_index + i * 64 + 0, g_index + i * 64 + 16, g_index + i * 64 + 32, g_index + i * 64 + 48);
            
            int4 x_delta   = (int4)(0,16,32,48);
            const int4 x_index = block_index_x * BLOCK_SIZE + thread_x;
            x_delta += x_index;
            int4 N_index = x_delta;
            N_index = (int4)(M_index.x) <= x_delta;            
            if(N_index.x) g_cgm_ptr[tmp_index.x]                  = arg_alpha * cpd0[i].x + arg_beta * g_cgm_ptr[tmp_index.x] ;
            if(N_index.y) g_cgm_ptr[tmp_index.x + step_index.y]   = arg_alpha * cpd1[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index.y] ;
            if(N_index.z) g_cgm_ptr[tmp_index.x + step_index.z]   = arg_alpha * cpd2[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index.z] ;
            if(N_index.w) g_cgm_ptr[tmp_index.x + step_index.w]   = arg_alpha * cpd3[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index.w] ;


            int4 x_delta16 = (int4)(64,80,96,112);
            x_delta16 += x_index;
            int4 N_index16 = (int4)(M_index.x) <= x_delta16;
            if(N_index16.x) g_cgm_ptr[tmp_index.x + step_index16.x] = arg_alpha * cpd4[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index16.x] ;
            if(N_index16.y) g_cgm_ptr[tmp_index.x + step_index16.y] = arg_alpha * cpd5[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index16.y] ;
            if(N_index16.z) g_cgm_ptr[tmp_index.x + step_index16.z] = arg_alpha * cpd6[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index16.z] ;
            if(N_index16.w) g_cgm_ptr[tmp_index.x + step_index16.w] = arg_alpha * cpd7[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index16.w];


            N_index = (int4)(M_index.y) <= x_delta;
            N_index16 = (int4)(M_index.y) <= x_delta16;
            if(N_index.x) g_cgm_ptr[tmp_index.y]                  = arg_alpha * cpd0[i].y + arg_beta * g_cgm_ptr[tmp_index.y] ;
            if(N_index.y) g_cgm_ptr[tmp_index.y + step_index.y]   = arg_alpha * cpd1[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index.y] ;
            if(N_index.z) g_cgm_ptr[tmp_index.y + step_index.z]   = arg_alpha * cpd2[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index.z] ;
            if(N_index.w) g_cgm_ptr[tmp_index.y + step_index.w]   = arg_alpha * cpd3[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index.w] ;

               
            if(N_index16.x) g_cgm_ptr[tmp_index.y + step_index16.x] = arg_alpha * cpd4[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index16.x] ;
            if(N_index16.y) g_cgm_ptr[tmp_index.y + step_index16.y] = arg_alpha * cpd5[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index16.y] ;
            if(N_index16.z) g_cgm_ptr[tmp_index.y + step_index16.z] = arg_alpha * cpd6[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index16.z] ;
            if(N_index16.w) g_cgm_ptr[tmp_index.y + step_index16.w] = arg_alpha * cpd7[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index16.w];


            N_index = (int4)(M_index.z) <= x_delta;
            N_index16 = (int4)(M_index.z) <= x_delta16;
            if(N_index.x) g_cgm_ptr[tmp_index.z]                  = arg_alpha * cpd0[i].z + arg_beta * g_cgm_ptr[tmp_index.z] ;
            if(N_index.y) g_cgm_ptr[tmp_index.z + step_index.y]   = arg_alpha * cpd1[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index.y] ;
            if(N_index.z) g_cgm_ptr[tmp_index.z + step_index.z]   = arg_alpha * cpd2[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index.z] ;
            if(N_index.w) g_cgm_ptr[tmp_index.z + step_index.w]   = arg_alpha * cpd3[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index.w] ;
              
            if(N_index16.x) g_cgm_ptr[tmp_index.z + step_index16.x] = arg_alpha * cpd4[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index16.x] ;
            if(N_index16.y) g_cgm_ptr[tmp_index.z + step_index16.y] = arg_alpha * cpd5[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index16.y] ;
            if(N_index16.z) g_cgm_ptr[tmp_index.z + step_index16.z] = arg_alpha * cpd6[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index16.z] ;
            if(N_index16.w) g_cgm_ptr[tmp_index.z + step_index16.w] = arg_alpha * cpd7[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index16.w];


            N_index = (int4)(M_index.w) <= x_delta;
            N_index16 = (int4)(M_index.w) <= x_delta16;
            if(N_index.x) g_cgm_ptr[tmp_index.w]                  = arg_alpha * cpd0[i].w + arg_beta * g_cgm_ptr[tmp_index.w] ; 
            if(N_index.y) g_cgm_ptr[tmp_index.w + step_index.y]   = arg_alpha * cpd1[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index.y] ;  
            if(N_index.z) g_cgm_ptr[tmp_index.w + step_index.z]   = arg_alpha * cpd2[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index.z] ;  
            if(N_index.w) g_cgm_ptr[tmp_index.w + step_index.w]   = arg_alpha * cpd3[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index.w] ; 
               
            if(N_index16.x) g_cgm_ptr[tmp_index.w + step_index16.x] = arg_alpha * cpd4[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index16.x]; 
            if(N_index16.y) g_cgm_ptr[tmp_index.w + step_index16.y] = arg_alpha * cpd5[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index16.y];  
            if(N_index16.z) g_cgm_ptr[tmp_index.w + step_index16.z] = arg_alpha * cpd6[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index16.z];  
            if(N_index16.w) g_cgm_ptr[tmp_index.w + step_index16.w] = arg_alpha * cpd7[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index16.w]; 
                
        }
       
        
}


)"