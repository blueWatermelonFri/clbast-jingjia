R"(
#define K_DIM_SIZE 16
#define N_DIM_SIZE 16
#define BLOCK_SIZE 128
#define INTERN_BLOCK_SIZE 64
#define VEC_DIM_M 4
#define VEC_DIM_K 2
#define INTERNAL_BLOCK_SIZE 16
#define BLOCK_SIZE_X 4
#define BLOCK_SIZE_Y 32
#define WARP_X 16
#define WARP_Y 16
//symmA在左边，下三角，对角非整数倍kernel
__kernel void ssymm_left_lower_diagonal_no_aligned(const int kSizeM, const int kSizeN, const int kSizeK,
                           const float arg_alpha, const float arg_beta,
                           const __global float* restrict agm,
                           const int a_offset, const int a_ld,
                           const __global float* restrict bgm,
                           const int b_offset, const int b_ld,
                           __global float* cgm, const int c_offset,
                           const int c_ld){

	const int4 group_th_index = (int4)(get_group_id(0), get_group_id(1), get_local_id(0), get_local_id(1));
#define block_index_x group_th_index.y
#define block_index_y group_th_index.x
#define thread_index_x group_th_index.w
#define thread_index_y group_th_index.z
		const int lid = get_local_linear_id();
		const int thread_x = lid / WARP_X;
        const int thread_y = lid % WARP_Y;
		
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

        for(int ki = block_index_y * BLOCK_SIZE;ki < (block_index_y + 1) * BLOCK_SIZE; ki += K_DIM_SIZE)
		{
            __private float4 apd0[2];
            apd0[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
            apd0[1] = (float4)(0.0f,0.0f,0.0f,0.0f);
            if(ki + thread_x < kSizeK){     
                int4 idk = (ki + thread_x);
                int4 idm = block_index_y * BLOCK_SIZE + thread_y;
                int4 delta  = (int4)(0,16,32,48);
                int4 mask_border = delta + idm;
                mask_border = mask_border < kSizeM;
                
                int4 mask = (idk <= (idm + delta)) & ((idm + delta) < kSizeM);
                int4 a_tmp_index = idk * a_ld + idm;
                int4 tmp4 = delta + a_tmp_index;
                
                const int4 idk_tmp = idm;
                const int4 idm_tmp = idk;
                const int4 a_tmp_index_tmp = idk_tmp * a_ld + idm_tmp;
                int4 tmp4_tmp = delta * a_ld + a_tmp_index_tmp;


                if(mask.x) apd0[0].x = g_agm_ptr[tmp4.x];else apd0[0].x = g_agm_ptr[tmp4_tmp.x];
                if(mask.y) apd0[0].y = g_agm_ptr[tmp4.y];else apd0[0].y = g_agm_ptr[tmp4_tmp.y];
                if(mask.z) apd0[0].z = g_agm_ptr[tmp4.z];else apd0[0].z = g_agm_ptr[tmp4_tmp.z];
                if(mask.w) apd0[0].w = g_agm_ptr[tmp4.w];else apd0[0].w = g_agm_ptr[tmp4_tmp.w];

                delta  = (int4)(64,80,96,112);

                tmp4 = delta + a_tmp_index;
                tmp4_tmp = delta * a_ld + a_tmp_index_tmp;
                int4 mask16 = (idk <= (idm + delta)) & ((idm + delta) < kSizeM);

                if(mask16.x) apd0[1].x = g_agm_ptr[tmp4.x];else apd0[1].x = g_agm_ptr[tmp4_tmp.x];
                if(mask16.y) apd0[1].y = g_agm_ptr[tmp4.y];else apd0[1].y = g_agm_ptr[tmp4_tmp.y];
                if(mask16.z) apd0[1].z = g_agm_ptr[tmp4.z];else apd0[1].z = g_agm_ptr[tmp4_tmp.z];
                if(mask16.w) apd0[1].w = g_agm_ptr[tmp4.w];else apd0[1].w = g_agm_ptr[tmp4_tmp.w];
            }

            alm[(thread_x) * 32 + thread_y] = apd0[0];
            alm[(thread_x) * 32 + thread_y + 16] = apd0[1];


            const int b_tmp_index = (ki + thread_y) + (block_index_x * BLOCK_SIZE + thread_x) * b_ld ;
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

        int g_index = (block_index_x * BLOCK_SIZE + thread_x) * c_ld  + thread_y + block_index_y * BLOCK_SIZE;
        const int4 step_index   = (int4)(0,(16) * c_ld,(32) * c_ld,(48) * c_ld);
        const int4 step_index16 = (int4)((64) * c_ld,(80) * c_ld,(96) * c_ld,(112) * c_ld);
        float* g_cgm_ptr = (float*)cgm;
        for(int i = 0;i < 2;i++){
            const int4 y_index = (int4)(thread_y + block_index_y * BLOCK_SIZE);
            int4 y_delta = (int4)(i * 64 + 0, i * 64 + 16, i * 64 + 32, i * 64 + 48);
            y_delta += y_index;
            y_delta = y_delta < kSizeM;
            int4 tmp_index = (int4)(g_index + i * 64 + 0, g_index + i * 64 + 16, g_index + i * 64 + 32, g_index + i * 64 + 48);
            if(y_delta.x)
            {
                int4 x_delta   = (int4)(0,16,32,48);
                const int4 x_index = block_index_x * BLOCK_SIZE + thread_x;
                x_delta += x_index;
                x_delta = x_delta < kSizeN;
                if(x_delta.x) g_cgm_ptr[tmp_index.x + step_index.x]   = arg_alpha * cpd0[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index.x] ;
                if(x_delta.y) g_cgm_ptr[tmp_index.x + step_index.y]   = arg_alpha * cpd1[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index.y] ;
                if(x_delta.z) g_cgm_ptr[tmp_index.x + step_index.z]   = arg_alpha * cpd2[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index.z] ;
                if(x_delta.w) g_cgm_ptr[tmp_index.x + step_index.w]   = arg_alpha * cpd3[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index.w] ;

                x_delta   = (int4)(64,80,96,112);
                x_delta += x_index;
                x_delta = x_delta < kSizeN;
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
                x_delta = x_delta < kSizeN;
                if(x_delta.x) g_cgm_ptr[tmp_index.y + step_index.x]   = arg_alpha * cpd0[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index.x] ;
                if(x_delta.y) g_cgm_ptr[tmp_index.y + step_index.y]   = arg_alpha * cpd1[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index.y] ;
                if(x_delta.z) g_cgm_ptr[tmp_index.y + step_index.z]   = arg_alpha * cpd2[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index.z] ;
                if(x_delta.w) g_cgm_ptr[tmp_index.y + step_index.w]   = arg_alpha * cpd3[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index.w] ;

                x_delta   = (int4)(64,80,96,112);
                x_delta += x_index;
                x_delta = x_delta < kSizeN;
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
                x_delta = x_delta < kSizeN;
                if(x_delta.x) g_cgm_ptr[tmp_index.z + step_index.x]   = arg_alpha * cpd0[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index.x] ;
                if(x_delta.y) g_cgm_ptr[tmp_index.z + step_index.y]   = arg_alpha * cpd1[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index.y] ;
                if(x_delta.z) g_cgm_ptr[tmp_index.z + step_index.z]   = arg_alpha * cpd2[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index.z] ;
                if(x_delta.w) g_cgm_ptr[tmp_index.z + step_index.w]   = arg_alpha * cpd3[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index.w] ;
                x_delta   = (int4)(64,80,96,112);
                x_delta += x_index;
                x_delta = x_delta < kSizeN;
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
                x_delta = x_delta < kSizeN;
                if(x_delta.x) g_cgm_ptr[tmp_index.w + step_index.x]   = arg_alpha * cpd0[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index.x] ; 
                if(x_delta.y) g_cgm_ptr[tmp_index.w + step_index.y]   = arg_alpha * cpd1[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index.y] ;  
                if(x_delta.z) g_cgm_ptr[tmp_index.w + step_index.z]   = arg_alpha * cpd2[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index.z] ;  
                if(x_delta.w) g_cgm_ptr[tmp_index.w + step_index.w]   = arg_alpha * cpd3[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index.w] ; 
                x_delta   = (int4)(64,80,96,112);
                x_delta += x_index;
                x_delta = x_delta < kSizeN;
                if(x_delta.x) g_cgm_ptr[tmp_index.w + step_index16.x] = arg_alpha * cpd4[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index16.x]; 
                if(x_delta.y) g_cgm_ptr[tmp_index.w + step_index16.y] = arg_alpha * cpd5[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index16.y];  
                if(x_delta.z) g_cgm_ptr[tmp_index.w + step_index16.z] = arg_alpha * cpd6[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index16.z];  
                if(x_delta.w) g_cgm_ptr[tmp_index.w + step_index16.w] = arg_alpha * cpd7[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index16.w]; 
            }    
        }
}
//symmA在左边，下三角，非对角非整数倍kernel
__kernel void ssymm_left_lower_normal_no_aligned(const int kSizeM, const int kSizeN, const int kSizeK,
                           const float arg_alpha, const float arg_beta,
                           const __global float* restrict agm,
                           const int a_offset, const int a_ld,
                           const __global float* restrict bgm,
                           const int b_offset, const int b_ld,
                           __global float* cgm, const int c_offset,
                           const int c_ld){
		const int4 group_th_index = (int4)(get_group_id(0), get_group_id(1), get_local_id(0), get_local_id(1));
#define block_index_x group_th_index.y
#define block_index_y group_th_index.x
#define thread_index_x group_th_index.w
#define thread_index_y group_th_index.z
		const int lid = get_local_linear_id();
		const int thread_x = lid / WARP_X;
        const int thread_y = lid % WARP_Y;
		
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
        
        for(int ki = 0; ki < block_index_y * BLOCK_SIZE; ki += K_DIM_SIZE){
            __private float4 apd0[2];
            apd0[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
            apd0[1] = (float4)(0.0f,0.0f,0.0f,0.0f);
            const int a_tmp_index = (ki + thread_x) * a_ld + block_index_y * BLOCK_SIZE + thread_y;
            if((ki + thread_x) < kSizeK){
                const int4 y_index = (int4)block_index_y * BLOCK_SIZE + thread_y;
                int4 delta   = (int4)(0,16,32,48);
                int4 tmp4 = delta + (int4)a_tmp_index;
                delta += y_index;
                delta = delta < kSizeM;
                if(delta.x) apd0[0].x = g_agm_ptr[tmp4.x];
                if(delta.y) apd0[0].y = g_agm_ptr[tmp4.y];
                if(delta.z) apd0[0].z = g_agm_ptr[tmp4.z];
                if(delta.w) apd0[0].w = g_agm_ptr[tmp4.w];

                delta   = (int4)(64,80,96,112);
                tmp4 = delta + (int4)a_tmp_index;
                delta += y_index;
                delta = delta < kSizeM;
                if(delta.x) apd0[1].x = g_agm_ptr[tmp4.x];
                if(delta.y) apd0[1].y = g_agm_ptr[tmp4.y];
                if(delta.z) apd0[1].z = g_agm_ptr[tmp4.z];
                if(delta.w) apd0[1].w = g_agm_ptr[tmp4.w];
            }

            alm[(thread_x) * 32 + thread_y] = apd0[0];
            alm[(thread_x) * 32 + thread_y + 16] = apd0[1];


            const int b_tmp_index = (ki + thread_y) + (block_index_x * BLOCK_SIZE + thread_x) * b_ld ;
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

        for(int ki = (block_index_y + 1) * BLOCK_SIZE; ki < kSizeK; ki += K_DIM_SIZE){
            __private float4 apd0[2];
            apd0[0] = (float4)(0.0f,0.0f,0.0f,0.0f);
            apd0[1] = (float4)(0.0f,0.0f,0.0f,0.0f);
            const int a_tmp_index = (ki + thread_y) + (block_index_y * BLOCK_SIZE + thread_x) * a_ld;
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

            const int b_tmp_index = (ki + thread_y) + (block_index_x * BLOCK_SIZE + thread_x) * b_ld ;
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


        int g_index = (block_index_x * BLOCK_SIZE + thread_x) * c_ld  + thread_y + block_index_y * BLOCK_SIZE;
        const int4 step_index   = (int4)(0,(16) * c_ld,(32) * c_ld,(48) * c_ld);
        const int4 step_index16 = (int4)((64) * c_ld,(80) * c_ld,(96) * c_ld,(112) * c_ld);
        float* g_cgm_ptr = (float*)cgm;
        for(int i = 0;i < 2;i++){
            const int4 y_index = (int4)(thread_y + block_index_y * BLOCK_SIZE);
            int4 y_delta = (int4)(i * 64 + 0, i * 64 + 16, i * 64 + 32, i * 64 + 48);
            y_delta += y_index;
            y_delta = y_delta < kSizeM;
            int4 tmp_index = (int4)(g_index + i * 64 + 0, g_index + i * 64 + 16, g_index + i * 64 + 32, g_index + i * 64 + 48);
            if(y_delta.x)
            {
                int4 x_delta   = (int4)(0,16,32,48);
                const int4 x_index = block_index_x * BLOCK_SIZE + thread_x;
                x_delta += x_index;
                x_delta = x_delta < kSizeN;
                if(x_delta.x) g_cgm_ptr[tmp_index.x + step_index.x]   = arg_alpha * cpd0[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index.x] ;
                if(x_delta.y) g_cgm_ptr[tmp_index.x + step_index.y]   = arg_alpha * cpd1[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index.y] ;
                if(x_delta.z) g_cgm_ptr[tmp_index.x + step_index.z]   = arg_alpha * cpd2[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index.z] ;
                if(x_delta.w) g_cgm_ptr[tmp_index.x + step_index.w]   = arg_alpha * cpd3[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index.w] ;

                x_delta   = (int4)(64,80,96,112);
                x_delta += x_index;
                x_delta = x_delta < kSizeN;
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
                x_delta = x_delta < kSizeN;
                if(x_delta.x) g_cgm_ptr[tmp_index.y + step_index.x]   = arg_alpha * cpd0[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index.x] ;
                if(x_delta.y) g_cgm_ptr[tmp_index.y + step_index.y]   = arg_alpha * cpd1[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index.y] ;
                if(x_delta.z) g_cgm_ptr[tmp_index.y + step_index.z]   = arg_alpha * cpd2[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index.z] ;
                if(x_delta.w) g_cgm_ptr[tmp_index.y + step_index.w]   = arg_alpha * cpd3[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index.w] ;

                x_delta   = (int4)(64,80,96,112);
                x_delta += x_index;
                x_delta = x_delta < kSizeN;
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
                x_delta = x_delta < kSizeN;
                if(x_delta.x) g_cgm_ptr[tmp_index.z + step_index.x]   = arg_alpha * cpd0[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index.x] ;
                if(x_delta.y) g_cgm_ptr[tmp_index.z + step_index.y]   = arg_alpha * cpd1[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index.y] ;
                if(x_delta.z) g_cgm_ptr[tmp_index.z + step_index.z]   = arg_alpha * cpd2[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index.z] ;
                if(x_delta.w) g_cgm_ptr[tmp_index.z + step_index.w]   = arg_alpha * cpd3[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index.w] ;
                x_delta   = (int4)(64,80,96,112);
                x_delta += x_index;
                x_delta = x_delta < kSizeN;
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
                x_delta = x_delta < kSizeN;
                if(x_delta.x) g_cgm_ptr[tmp_index.w + step_index.x]   = arg_alpha * cpd0[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index.x] ; 
                if(x_delta.y) g_cgm_ptr[tmp_index.w + step_index.y]   = arg_alpha * cpd1[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index.y] ;  
                if(x_delta.z) g_cgm_ptr[tmp_index.w + step_index.z]   = arg_alpha * cpd2[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index.z] ;  
                if(x_delta.w) g_cgm_ptr[tmp_index.w + step_index.w]   = arg_alpha * cpd3[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index.w] ; 
                x_delta   = (int4)(64,80,96,112);
                x_delta += x_index;
                x_delta = x_delta < kSizeN;
                if(x_delta.x) g_cgm_ptr[tmp_index.w + step_index16.x] = arg_alpha * cpd4[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index16.x]; 
                if(x_delta.y) g_cgm_ptr[tmp_index.w + step_index16.y] = arg_alpha * cpd5[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index16.y];  
                if(x_delta.z) g_cgm_ptr[tmp_index.w + step_index16.z] = arg_alpha * cpd6[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index16.z];  
                if(x_delta.w) g_cgm_ptr[tmp_index.w + step_index16.w] = arg_alpha * cpd7[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index16.w]; 
            }    
        }     
}
//symmA在左边，下三角，对角整数倍kernel
__kernel void ssymm_left_lower_diagonal(const int kSizeM, const int kSizeN, const int kSizeK,
                           const float arg_alpha, const float arg_beta,
                           const __global float* restrict agm,
                           const int a_offset, const int a_ld,
                           const __global float* restrict bgm,
                           const int b_offset, const int b_ld,
                           __global float* cgm, const int c_offset,
                           const int c_ld){

const int4 group_th_index = (int4)(get_group_id(0), get_group_id(1), get_local_id(0), get_local_id(1));
#define block_index_x group_th_index.y
#define block_index_y group_th_index.x
#define thread_index_x group_th_index.w
#define thread_index_y group_th_index.z
		const int lid = get_local_linear_id();
		const int thread_x = lid / WARP_X;
        const int thread_y = lid % WARP_Y;
		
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

        for(int ki = block_index_y * BLOCK_SIZE;ki < (block_index_y + 1) * BLOCK_SIZE; ki += K_DIM_SIZE)
		{
            __private float4 apd0[2];
            int4 idk = (ki + thread_x);
            int4 idm = block_index_y * BLOCK_SIZE + thread_y;
            int4 delta  = (int4)(0,16,32,48);
            int4 mask = idk <= (idm + delta);
            int4 a_tmp_index = idk * a_ld + idm;
            int4 tmp4 = delta + a_tmp_index;
            
            const int4 idk_tmp = idm;
            const int4 idm_tmp = idk;
            const int4 a_tmp_index_tmp = idk_tmp * a_ld + idm_tmp;
            int4 tmp4_tmp = delta * a_ld + a_tmp_index_tmp;


            if(mask.x) apd0[0].x = g_agm_ptr[tmp4.x];else apd0[0].x = g_agm_ptr[tmp4_tmp.x];
            if(mask.y) apd0[0].y = g_agm_ptr[tmp4.y];else apd0[0].y = g_agm_ptr[tmp4_tmp.y];
            if(mask.z) apd0[0].z = g_agm_ptr[tmp4.z];else apd0[0].z = g_agm_ptr[tmp4_tmp.z];
            if(mask.w) apd0[0].w = g_agm_ptr[tmp4.w];else apd0[0].w = g_agm_ptr[tmp4_tmp.w];

            delta  = (int4)(64,80,96,112);
            tmp4 = delta + a_tmp_index;
            tmp4_tmp = delta * a_ld + a_tmp_index_tmp;
            int4 mask16 = idk <= (idm + delta);

            if(mask16.x) apd0[1].x = g_agm_ptr[tmp4.x];else apd0[1].x = g_agm_ptr[tmp4_tmp.x];
            if(mask16.y) apd0[1].y = g_agm_ptr[tmp4.y];else apd0[1].y = g_agm_ptr[tmp4_tmp.y];
            if(mask16.z) apd0[1].z = g_agm_ptr[tmp4.z];else apd0[1].z = g_agm_ptr[tmp4_tmp.z];
            if(mask16.w) apd0[1].w = g_agm_ptr[tmp4.w];else apd0[1].w = g_agm_ptr[tmp4_tmp.w];


            alm[(thread_x) * 32 + thread_y] = apd0[0];
            alm[(thread_x) * 32 + thread_y + 16] = apd0[1];

            barrier(CLK_LOCAL_MEM_FENCE);

            const int b_tmp_index = (ki + thread_y) + (block_index_x * BLOCK_SIZE + thread_x) * b_ld ;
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
        int g_index = (block_index_x * BLOCK_SIZE + thread_x) * c_ld  + thread_y + block_index_y * BLOCK_SIZE;
        const int4 step_index   = (int4)(0,(16) * c_ld,(32) * c_ld,(48) * c_ld);
        const int4 step_index16 = (int4)((64) * c_ld,(80) * c_ld,(96) * c_ld,(112) * c_ld);
        float* g_cgm_ptr = (float*)cgm;
        for(int i = 0;i < 2;i++){
            
            int4 tmp_index = (int4)(g_index + i * 64 + 0, g_index + i * 64 + 16, g_index + i * 64 + 32, g_index + i * 64 + 48);
            g_cgm_ptr[tmp_index.x]                  = arg_alpha * cpd0[i].x + arg_beta * g_cgm_ptr[tmp_index.x] ;
            g_cgm_ptr[tmp_index.x + step_index.y]   = arg_alpha * cpd1[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index.y] ;
            g_cgm_ptr[tmp_index.x + step_index.z]   = arg_alpha * cpd2[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index.z] ;
            g_cgm_ptr[tmp_index.x + step_index.w]   = arg_alpha * cpd3[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index.w] ;

            g_cgm_ptr[tmp_index.x + step_index16.x] = arg_alpha * cpd4[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index16.x] ;
            g_cgm_ptr[tmp_index.x + step_index16.y] = arg_alpha * cpd5[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index16.y] ;
            g_cgm_ptr[tmp_index.x + step_index16.z] = arg_alpha * cpd6[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index16.z] ;
            g_cgm_ptr[tmp_index.x + step_index16.w] = arg_alpha * cpd7[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index16.w];
            
            g_cgm_ptr[tmp_index.y]                  = arg_alpha * cpd0[i].y + arg_beta * g_cgm_ptr[tmp_index.y] ;
            g_cgm_ptr[tmp_index.y + step_index.y]   = arg_alpha * cpd1[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index.y] ;
            g_cgm_ptr[tmp_index.y + step_index.z]   = arg_alpha * cpd2[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index.z] ;
            g_cgm_ptr[tmp_index.y + step_index.w]   = arg_alpha * cpd3[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index.w] ;

               
            g_cgm_ptr[tmp_index.y + step_index16.x] = arg_alpha * cpd4[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index16.x] ;
            g_cgm_ptr[tmp_index.y + step_index16.y] = arg_alpha * cpd5[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index16.y] ;
            g_cgm_ptr[tmp_index.y + step_index16.z] = arg_alpha * cpd6[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index16.z] ;
            g_cgm_ptr[tmp_index.y + step_index16.w] = arg_alpha * cpd7[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index16.w];
            
            g_cgm_ptr[tmp_index.z]                  = arg_alpha * cpd0[i].z + arg_beta * g_cgm_ptr[tmp_index.z] ;
            g_cgm_ptr[tmp_index.z + step_index.y]   = arg_alpha * cpd1[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index.y] ;
            g_cgm_ptr[tmp_index.z + step_index.z]   = arg_alpha * cpd2[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index.z] ;
            g_cgm_ptr[tmp_index.z + step_index.w]   = arg_alpha * cpd3[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index.w] ;
              
            g_cgm_ptr[tmp_index.z + step_index16.x] = arg_alpha * cpd4[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index16.x] ;
            g_cgm_ptr[tmp_index.z + step_index16.y] = arg_alpha * cpd5[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index16.y] ;
            g_cgm_ptr[tmp_index.z + step_index16.z] = arg_alpha * cpd6[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index16.z] ;
            g_cgm_ptr[tmp_index.z + step_index16.w] = arg_alpha * cpd7[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index16.w];
            
            g_cgm_ptr[tmp_index.w]                  = arg_alpha * cpd0[i].w + arg_beta * g_cgm_ptr[tmp_index.w] ; 
            g_cgm_ptr[tmp_index.w + step_index.y]   = arg_alpha * cpd1[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index.y] ;  
            g_cgm_ptr[tmp_index.w + step_index.z]   = arg_alpha * cpd2[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index.z] ;  
            g_cgm_ptr[tmp_index.w + step_index.w]   = arg_alpha * cpd3[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index.w] ; 
               
            g_cgm_ptr[tmp_index.w + step_index16.x] = arg_alpha * cpd4[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index16.x]; 
            g_cgm_ptr[tmp_index.w + step_index16.y] = arg_alpha * cpd5[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index16.y];  
            g_cgm_ptr[tmp_index.w + step_index16.z] = arg_alpha * cpd6[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index16.z];  
            g_cgm_ptr[tmp_index.w + step_index16.w] = arg_alpha * cpd7[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index16.w]; 
                
        }
}
//symmA在左边，下三角，非对角整数倍kernel
__kernel void ssymm_left_lower_normal(const int kSizeM, const int kSizeN, const int kSizeK,
                           const float arg_alpha, const float arg_beta,
                           const __global float* restrict agm,
                           const int a_offset, const int a_ld,
                           const __global float* restrict bgm,
                           const int b_offset, const int b_ld,
                           __global float* cgm, const int c_offset,
                           const int c_ld){
		const int4 group_th_index = (int4)(get_group_id(0), get_group_id(1), get_local_id(0), get_local_id(1));
#define block_index_x group_th_index.y
#define block_index_y group_th_index.x
#define thread_index_x group_th_index.w
#define thread_index_y group_th_index.z
		const int lid = get_local_linear_id();
		const int thread_x = lid / WARP_X;
        const int thread_y = lid % WARP_Y;
		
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
        
        for(int ki = 0; ki < block_index_y * BLOCK_SIZE; ki += K_DIM_SIZE){
            __private float4 apd0[2];
            
            const int a_tmp_index = (ki + thread_x) * a_ld + block_index_y * BLOCK_SIZE + thread_y;
            int4 delta   = (int4)(0,16,32,48);
            int4 tmp4 = delta + (int4)a_tmp_index;
            apd0[0].x = g_agm_ptr[tmp4.x];
            apd0[0].y = g_agm_ptr[tmp4.y];
            apd0[0].z = g_agm_ptr[tmp4.z];
            apd0[0].w = g_agm_ptr[tmp4.w];

            delta   = (int4)(64,80,96,112);
            tmp4 = delta + (int4)a_tmp_index;
            apd0[1].x = g_agm_ptr[tmp4.x];
            apd0[1].y = g_agm_ptr[tmp4.y];
            apd0[1].z = g_agm_ptr[tmp4.z];
            apd0[1].w = g_agm_ptr[tmp4.w];

            alm[(thread_x) * 32 + thread_y] = apd0[0];
            alm[(thread_x) * 32 + thread_y + 16] = apd0[1];


            const int b_tmp_index = (ki + thread_y) + (block_index_x * BLOCK_SIZE + thread_x) * b_ld ;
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

        for(int ki = (block_index_y + 1) * BLOCK_SIZE; ki < kSizeK; ki += K_DIM_SIZE){
            __private float4 apd0[2];
            
            const int a_tmp_index = (ki + thread_y) + (block_index_y * BLOCK_SIZE + thread_x) * a_ld;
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

            const int b_tmp_index = (ki + thread_y) + (block_index_x * BLOCK_SIZE + thread_x) * b_ld ;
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
        
        int g_index = (block_index_x * BLOCK_SIZE + thread_x) * c_ld  + thread_y + block_index_y * BLOCK_SIZE;
        const int4 step_index   = (int4)(0,(16) * c_ld,(32) * c_ld,(48) * c_ld);
        const int4 step_index16 = (int4)((64) * c_ld,(80) * c_ld,(96) * c_ld,(112) * c_ld);
        float* g_cgm_ptr = (float*)cgm;
        for(int i = 0;i < 2;i++){
            
            int4 tmp_index = (int4)(g_index + i * 64 + 0, g_index + i * 64 + 16, g_index + i * 64 + 32, g_index + i * 64 + 48);
            g_cgm_ptr[tmp_index.x]                  = arg_alpha * cpd0[i].x + arg_beta * g_cgm_ptr[tmp_index.x] ;
            g_cgm_ptr[tmp_index.x + step_index.y]   = arg_alpha * cpd1[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index.y] ;
            g_cgm_ptr[tmp_index.x + step_index.z]   = arg_alpha * cpd2[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index.z] ;
            g_cgm_ptr[tmp_index.x + step_index.w]   = arg_alpha * cpd3[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index.w] ;

            g_cgm_ptr[tmp_index.x + step_index16.x] = arg_alpha * cpd4[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index16.x] ;
            g_cgm_ptr[tmp_index.x + step_index16.y] = arg_alpha * cpd5[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index16.y] ;
            g_cgm_ptr[tmp_index.x + step_index16.z] = arg_alpha * cpd6[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index16.z] ;
            g_cgm_ptr[tmp_index.x + step_index16.w] = arg_alpha * cpd7[i].x + arg_beta * g_cgm_ptr[tmp_index.x + step_index16.w];
            
            g_cgm_ptr[tmp_index.y]                  = arg_alpha * cpd0[i].y + arg_beta * g_cgm_ptr[tmp_index.y] ;
            g_cgm_ptr[tmp_index.y + step_index.y]   = arg_alpha * cpd1[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index.y] ;
            g_cgm_ptr[tmp_index.y + step_index.z]   = arg_alpha * cpd2[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index.z] ;
            g_cgm_ptr[tmp_index.y + step_index.w]   = arg_alpha * cpd3[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index.w] ;

               
            g_cgm_ptr[tmp_index.y + step_index16.x] = arg_alpha * cpd4[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index16.x] ;
            g_cgm_ptr[tmp_index.y + step_index16.y] = arg_alpha * cpd5[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index16.y] ;
            g_cgm_ptr[tmp_index.y + step_index16.z] = arg_alpha * cpd6[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index16.z] ;
            g_cgm_ptr[tmp_index.y + step_index16.w] = arg_alpha * cpd7[i].y + arg_beta * g_cgm_ptr[tmp_index.y + step_index16.w];
            
            g_cgm_ptr[tmp_index.z]                  = arg_alpha * cpd0[i].z + arg_beta * g_cgm_ptr[tmp_index.z] ;
            g_cgm_ptr[tmp_index.z + step_index.y]   = arg_alpha * cpd1[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index.y] ;
            g_cgm_ptr[tmp_index.z + step_index.z]   = arg_alpha * cpd2[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index.z] ;
            g_cgm_ptr[tmp_index.z + step_index.w]   = arg_alpha * cpd3[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index.w] ;
              
            g_cgm_ptr[tmp_index.z + step_index16.x] = arg_alpha * cpd4[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index16.x] ;
            g_cgm_ptr[tmp_index.z + step_index16.y] = arg_alpha * cpd5[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index16.y] ;
            g_cgm_ptr[tmp_index.z + step_index16.z] = arg_alpha * cpd6[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index16.z] ;
            g_cgm_ptr[tmp_index.z + step_index16.w] = arg_alpha * cpd7[i].z + arg_beta * g_cgm_ptr[tmp_index.z + step_index16.w];
            
            g_cgm_ptr[tmp_index.w]                  = arg_alpha * cpd0[i].w + arg_beta * g_cgm_ptr[tmp_index.w] ; 
            g_cgm_ptr[tmp_index.w + step_index.y]   = arg_alpha * cpd1[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index.y] ;  
            g_cgm_ptr[tmp_index.w + step_index.z]   = arg_alpha * cpd2[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index.z] ;  
            g_cgm_ptr[tmp_index.w + step_index.w]   = arg_alpha * cpd3[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index.w] ; 
               
            g_cgm_ptr[tmp_index.w + step_index16.x] = arg_alpha * cpd4[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index16.x]; 
            g_cgm_ptr[tmp_index.w + step_index16.y] = arg_alpha * cpd5[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index16.y];  
            g_cgm_ptr[tmp_index.w + step_index16.z] = arg_alpha * cpd6[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index16.z];  
            g_cgm_ptr[tmp_index.w + step_index16.w] = arg_alpha * cpd7[i].w + arg_beta * g_cgm_ptr[tmp_index.w + step_index16.w]; 
                
        }
       
        
}
)"
