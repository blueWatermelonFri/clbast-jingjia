R"(
__kernel void strsm_diagonal_scalar_left_upper_NN(const int n_offset, const int block_index_y, const int m, const int n,const int k,
						  __global float4 *restrict agm,
						  const int    a_offset,
						  const int    a_ld,
						  const float  alpha,
						  __global float4 *restrict bgm,
						  const int             b_offset,
						  const int             b_ld,
						  const int             unit_diagonal){

	const int4 group_th_index = (int4)(get_group_id(0), get_group_id(1), get_local_id(0), get_local_id(1));
	if(group_th_index.x * BLOCK_SIZE > n){
			return;
	}
#define thread_index_x group_th_index.w
#define thread_index_y group_th_index.z
	const int lid = get_local_linear_id();
	__private float4 bpd[N_DIM_SIZE];
	__private float4 apd0;
	__private float4 apd1;
	__private float4 bpd0;
	__private float4 bpd1;
	__private float4 xpd;

    __local float4 alm[BLOCK_SIZE * N_DIM_SIZE / VEC_DIM_M];
	__local float4 blm[BLOCK_SIZE * N_DIM_SIZE / VEC_DIM_M];
	__local float4 xlm[BLOCK_SIZE];
	alm[thread_index_x * 32 + thread_index_y] = (float4)(0.0f,0.0f,0.0f,0.0f);
	alm[thread_index_x * 32 + thread_index_y + 16] = (float4)(0.0f,0.0f,0.0f,0.0f);
	for(int i = 0;i < N_DIM_SIZE;++i){
		bpd[i] = (float4)(0.0f,0.0f,0.0f,0.0f);
	}
	barrier(CLK_LOCAL_MEM_FENCE);
	const int4 g_id = (int4)(n_offset + group_th_index.x * BLOCK_SIZE + thread_index_x * VEC_DIM_M,
							 block_index_y * BLOCK_SIZE + thread_index_y * VEC_DIM_M,
							 n_offset + (group_th_index.x * BLOCK_SIZE + thread_index_x * VEC_DIM_M + 64),
							 block_index_y * BLOCK_SIZE + thread_index_y * VEC_DIM_M + 64);
#define g_idx g_id.x
#define g_idy g_id.y
#define g_idx16 g_id.z
#define g_idy16 g_id.w
	for(int nn = 0;nn < VEC_DIM_M;nn++)
	{
		if(g_idx + nn < n){
			for(int mm = 0; mm < VEC_DIM_M;mm++){
				int4 index = (int4)((g_idx + mm % 2 * 64 + nn) * b_ld,
									g_idy + 64 * (mm / 2),
									mm / 2,
									mm % 2 * VEC_DIM_M);
				bool bValid = g_idx + mm % 2 * 64 + nn < n;
				if(index.y < m && bValid){
					bpd[(nn + index.w) * 2 + index.z].x = alpha * ((float*)bgm)[index.x + index.y];
				}
				if(index.y + 1 < m && bValid){
					bpd[(nn + index.w) * 2 + index.z].y = alpha * ((float*)bgm)[index.x + index.y + 1];
				}
				if(index.y + 2 < m && bValid){
					bpd[(nn + index.w) * 2 + index.z].z = alpha * ((float*)bgm)[index.x + index.y + 2];
				}
				if(index.y + 3 < m && bValid){
					bpd[(nn + index.w) * 2 + index.z].w = alpha * ((float*)bgm)[index.x + index.y + 3];
				}
			}
		}				
	}
	barrier(CLK_LOCAL_MEM_FENCE);	
	
	for(int ki = (block_index_y + 1) * BLOCK_SIZE - VEC_DIM_M;  ki >= block_index_y * BLOCK_SIZE; ki -= VEC_DIM_M)
	{
		const int k_grid = ki / BLOCK_SIZE;
		const int local_index = ki % K_DIM_SIZE;
		const int K_zero = K_DIM_SIZE - VEC_DIM_M;
		if(local_index == K_zero){
			if(ki - K_zero + thread_index_x < k){	
				int index = (ki - K_zero + thread_index_x) * a_ld + g_idy;
				int local_indx = thread_index_x * 32 + thread_index_y;
				if(g_idy < m){
					alm[local_indx].x = ((float*)agm)[index];
				}
				if(g_idy + 1 < m){
					alm[local_indx].y = ((float*)agm)[index + 1];
				}
				if(g_idy + 2 < m){
					alm[local_indx].z = ((float*)agm)[index + 2];
				}
				if(g_idy + 3 < m){
					alm[local_indx].w = ((float*)agm)[index + 3];
				}
				index = (ki - K_zero+ thread_index_x) * a_ld + g_idy16;
				if(g_idy16 < m){
					alm[local_indx + 16].x = ((float*)agm)[index];
				}
				if(g_idy16 + 1 < m){
					alm[local_indx + 16].y = ((float*)agm)[index + 1];
				}
				if(g_idy16 + 2 < m){
					alm[local_indx + 16].z = ((float*)agm)[index + 2];
				}
				if(g_idy16 + 3 < m){
					alm[local_indx + 16].w = ((float*)agm)[index + 3];
				}
			}
		}
		barrier(CLK_LOCAL_MEM_FENCE);
		const int k_index = (ki - block_index_y * BLOCK_SIZE);
		const int offset = k_index / 64;
		
		if(thread_index_y == k_index / VEC_DIM_M  || (thread_index_y + 16 == k_index / VEC_DIM_M)){
			for(int i = 0;i < 2;i++){
				if(offset == 0){
					if(i == 0){
						apd0  = (float4)(bpd[0].x, bpd[2].x,bpd[4].x,bpd[6].x);
						apd1  = (float4)(bpd[0].y, bpd[2].y,bpd[4].y,bpd[6].y);
						bpd0  = (float4)(bpd[0].z, bpd[2].z,bpd[4].z,bpd[6].z);
						bpd1  = (float4)(bpd[0].w, bpd[2].w,bpd[4].w,bpd[6].w);
					}else{
						apd0   = (float4)(bpd[8].x, bpd[10].x,bpd[12].x,bpd[14].x);
						apd1   = (float4)(bpd[8].y, bpd[10].y,bpd[12].y,bpd[14].y);
						bpd0   = (float4)(bpd[8].z, bpd[10].z,bpd[12].z,bpd[14].z);
						bpd1   = (float4)(bpd[8].w, bpd[10].w,bpd[12].w,bpd[14].w);
					}
					
				}else if(offset == 1){
					if(i == 0){
						apd0 = (float4)(bpd[1].x, bpd[3].x,bpd[5].x,bpd[7].x);
						apd1 = (float4)(bpd[1].y, bpd[3].y,bpd[5].y,bpd[7].y);
						bpd0 = (float4)(bpd[1].z, bpd[3].z,bpd[5].z,bpd[7].z);
						bpd1 = (float4)(bpd[1].w, bpd[3].w,bpd[5].w,bpd[7].w);
					}else{
						apd0   = (float4)(bpd[9].x, bpd[11].x,bpd[13].x,bpd[15].x);
						apd1   = (float4)(bpd[9].y, bpd[11].y,bpd[13].y,bpd[15].y);
						bpd0   = (float4)(bpd[9].z, bpd[11].z,bpd[13].z,bpd[15].z);
						bpd1   = (float4)(bpd[9].w, bpd[11].w,bpd[13].w,bpd[15].w);
					}
				}
				xpd = alm[(local_index + 3) * 32 + thread_index_y + offset * 16];
				if(unit_diagonal == 1){
					xpd.w = 1.0f;
				}
				if(xpd.w !=0.0f) 
				{bpd1 /=xpd.w;
				bpd0 -=xpd.z * bpd1;
				apd1 -=xpd.y * bpd1;
				apd0 -=xpd.x * bpd1;
				}

				xpd = alm[(local_index + 2) * 32 + thread_index_y + offset * 16];
				if(unit_diagonal == 1){
					xpd.z = 1.0f;
				}
				if(xpd.z !=0.0f) 
				{bpd0 /= xpd.z;
				apd1 -=xpd.y * bpd0;
				apd0 -=xpd.x * bpd0;
				}
				xpd = alm[(local_index + 1) * 32 + thread_index_y + offset * 16];
				if(unit_diagonal == 1){
					xpd.y = 1.0f;
				}
				if(xpd.y !=0.0f) 
				{apd1 /= xpd.y;
				apd0 -=xpd.x * apd1;
				}
				xpd = alm[(local_index) * 32 + thread_index_y + offset * 16];
				if(unit_diagonal == 1){
					xpd.x = 1.0f;
				}
				if(xpd.x !=0.0f) {apd0 /= xpd.x;}

				xlm[thread_index_x + i * 16] = apd0;
				xlm[1 * 32 + thread_index_x + i * 16] = apd1;
				xlm[2 * 32 + thread_index_x + i * 16] = bpd0;
				xlm[3 * 32 + thread_index_x + i * 16] = bpd1;
				if(offset == 0){
					if(i == 0){
						bpd[0] = (float4)(apd0.x, apd1.x,bpd0.x,bpd1.x);
						bpd[2] = (float4)(apd0.y, apd1.y,bpd0.y,bpd1.y);
						bpd[4] = (float4)(apd0.z, apd1.z,bpd0.z,bpd1.z);
						bpd[6] = (float4)(apd0.w, apd1.w,bpd0.w,bpd1.w);
					}else{
						bpd[8]  = (float4)(apd0.x, apd1.x,bpd0.x,bpd1.x);
						bpd[10] = (float4)(apd0.y, apd1.y,bpd0.y,bpd1.y);
						bpd[12] = (float4)(apd0.z, apd1.z,bpd0.z,bpd1.z);
						bpd[14] = (float4)(apd0.w, apd1.w,bpd0.w,bpd1.w);
					}
				}else if(offset == 1){
					if(i == 0){
						bpd[1] = (float4)(apd0.x, apd1.x,bpd0.x,bpd1.x);
						bpd[3] = (float4)(apd0.y, apd1.y,bpd0.y,bpd1.y);
						bpd[5] = (float4)(apd0.z, apd1.z,bpd0.z,bpd1.z);
						bpd[7] = (float4)(apd0.w, apd1.w,bpd0.w,bpd1.w);
					}else{
						bpd[9]  = (float4)(apd0.x, apd1.x,bpd0.x,bpd1.x);
						bpd[11] = (float4)(apd0.y, apd1.y,bpd0.y,bpd1.y);
						bpd[13] = (float4)(apd0.z, apd1.z,bpd0.z,bpd1.z);
						bpd[15] = (float4)(apd0.w, apd1.w,bpd0.w,bpd1.w);
					}
				}
			}
		}
		barrier(CLK_LOCAL_MEM_FENCE);

		if(thread_index_y + 16== (ki - k_grid * BLOCK_SIZE) / VEC_DIM_M)
		{		
			for(int kk = 0;kk < VEC_DIM_M;kk++){
				apd0 = alm[(local_index + kk) * 32 + thread_index_y];
				bpd0 = xlm[kk * 32 + thread_index_x];
				bpd1 = xlm[kk * 32 + thread_index_x + 16];
				bpd[0]  -= apd0 * bpd0.x;
				bpd[8]  -= apd0 * bpd1.x;

				bpd[2]  -= apd0 * bpd0.y;
				bpd[10] -= apd0 * bpd1.y;

				bpd[4]  -= apd0 * bpd0.z;
				bpd[12] -= apd0 * bpd1.z;

				bpd[6]  -= apd0 * bpd0.w;
				bpd[14] -= apd0 * bpd1.w;
			}
		}
		barrier(CLK_LOCAL_MEM_FENCE);
		
		if(thread_index_y + 16!= (ki - k_grid * BLOCK_SIZE) / VEC_DIM_M)
		{
			if(thread_index_y + 16 < (ki - k_grid * BLOCK_SIZE) / VEC_DIM_M)
			{
				for(int kk = 0;kk < VEC_DIM_M;kk++){
					apd0 = alm[(local_index + kk) * 32 + thread_index_y + 16];
					bpd0 = xlm[kk * 32 + thread_index_x];
					bpd1 = xlm[kk * 32 + thread_index_x + 16];
					bpd[1]  -= apd0 * bpd0.x;
					bpd[9]  -= apd0 * bpd1.x;

					bpd[3]  -= apd0 * bpd0.y;
					bpd[11] -= apd0 * bpd1.y;

					bpd[5]  -= apd0 * bpd0.z;
					bpd[13] -= apd0 * bpd1.z;

					bpd[7]  -= apd0 * bpd0.w;
					bpd[15] -= apd0 * bpd1.w;
				}
			}

			if((thread_index_y) <  (ki - k_grid * BLOCK_SIZE) / VEC_DIM_M)
			{
				for(int kk = 0;kk < VEC_DIM_M;kk++)
				{
					apd0  = alm[(local_index + kk) * 32 + thread_index_y];
					bpd0  = xlm[kk * 32 + thread_index_x];
					bpd1  = xlm[kk * 32 + thread_index_x + 16];
					bpd[0]  -= apd0 * bpd0.x;
					bpd[8]  -= apd0 * bpd1.x;

					bpd[2]  -= apd0 * bpd0.y;
					bpd[10] -= apd0 * bpd1.y;

					bpd[4]  -= apd0 * bpd0.z;
					bpd[12] -= apd0 * bpd1.z;

					bpd[6]  -= apd0 * bpd0.w;
					bpd[14] -= apd0 * bpd1.w;
				}
			}
		}
		barrier(CLK_LOCAL_MEM_FENCE);
	}

	barrier(CLK_LOCAL_MEM_FENCE);	
	
	for(int nn = 0;nn < VEC_DIM_M;nn++)
	{
		if(g_idx + nn < n){
			for(int mm = 0; mm < VEC_DIM_M;mm++){
				int4 index = (int4)((g_idx + mm % 2 * 64 + nn) * b_ld,
									g_idy + 64 * (mm / 2),
									mm / 2,
									mm % 2 * VEC_DIM_M);
				bool bValid = g_idx + mm % 2 * 64 + nn < n;
				if(index.y < m && bValid){
					((float*)bgm)[index.x + index.y] = bpd[(nn + index.w) * 2 + index.z].x;
				}
				if(index.y + 1 < m && bValid){
					((float*)bgm)[index.x + index.y + 1] = bpd[(nn + index.w) * 2 + index.z].y;
				}
				if(index.y + 2 < m && bValid){
					((float*)bgm)[index.x + index.y + 2] = bpd[(nn + index.w) * 2 + index.z].z;
				}
				if(index.y + 3 < m && bValid){
					if(nn == 0)
					((float*)bgm)[index.x + index.y + 3] = bpd[(nn + index.w) * 2 + index.z].w;
					else if(nn == 1)
					((float*)bgm)[index.x + index.y + 3] = bpd[(nn + index.w) * 2 + index.z].w;
					else if(nn == 2)
					((float*)bgm)[index.x + index.y + 3] = bpd[(nn + index.w) * 2 + index.z].w;
					else if(nn == 3)
					((float*)bgm)[index.x + index.y + 3] = bpd[(nn + index.w) * 2 + index.z].w;
				}
				
			}
		}				
	}
	barrier(CLK_LOCAL_MEM_FENCE);
}

__kernel void strsm_normal_scalar_left_upper_NN(const int n_offset, const int block_index_y,const int m, const int n,const int k,
						  __global float4 *restrict agm,
						  const int    a_offset,
						  const int    a_ld,
						  const float  alpha,
						  __global    float4 *restrict bgm,
						  const int             b_offset,
						  const int             b_ld,
						  const int             unit_diagonal){

		const int4 group_th_index = (int4)(get_group_id(0), get_group_id(1), get_local_id(0), get_local_id(1));
		if(group_th_index.x * BLOCK_SIZE > n){
			return;
		}
#define thread_index_x group_th_index.w
#define thread_index_y group_th_index.z
		const int lid = get_local_linear_id();
		__private float4 bpd[N_DIM_SIZE];
		

        __local float4 alm[BLOCK_SIZE * N_DIM_SIZE / VEC_DIM_M];
		__local float4 blm[BLOCK_SIZE * N_DIM_SIZE / VEC_DIM_M];
		alm[thread_index_x * 32 + thread_index_y] = (float4)(0.0f,0.0f,0.0f,0.0f);
		alm[thread_index_x * 32 + thread_index_y + 16] = (float4)(0.0f,0.0f,0.0f,0.0f);
		for(int i = 0;i < N_DIM_SIZE;++i){
			bpd[i] = (float4)(0.0f,0.0f,0.0f,0.0f);
		}
		barrier(CLK_LOCAL_MEM_FENCE);
		const int4 g_id = (int4)(n_offset + group_th_index.x * BLOCK_SIZE + thread_index_x * VEC_DIM_M,
							 block_index_y * BLOCK_SIZE + thread_index_y * VEC_DIM_M,
							 n_offset + (group_th_index.x * BLOCK_SIZE + thread_index_x * VEC_DIM_M + 64),
							 block_index_y * BLOCK_SIZE + thread_index_y * VEC_DIM_M + 64);
#define g_idx g_id.x
#define g_idy g_id.y
#define g_idx16 g_id.z
#define g_idy16 g_id.w
		
		for(int nn = 0;nn < VEC_DIM_M;nn++)
		{
			if(g_idx + nn < n){
				for(int mm = 0; mm < VEC_DIM_M;mm++){
					int4 index = (int4)((g_idx + mm % 2 * 64 + nn) * b_ld,
										g_idy + 64 * (mm / 2),
										mm / 2,
										mm % 2 * VEC_DIM_M);
					bool kvakue = g_idx + mm % 2 * 64 + nn < n ;
					if(index.y < m && kvakue){
						bpd[(nn + index.w) * 2 + index.z].x = alpha * ((float*)bgm)[index.x + index.y];
					}
					if(index.y + 1 < m && kvakue){
						bpd[(nn + index.w) * 2 + index.z].y = alpha * ((float*)bgm)[index.x + index.y + 1];
					}
					if(index.y + 2 < m && kvakue){
						bpd[(nn + index.w) * 2 + index.z].z = alpha * ((float*)bgm)[index.x + index.y + 2];
					}
					if(index.y + 3 < m && kvakue){
						bpd[(nn + index.w) * 2 + index.z].w = alpha * ((float*)bgm)[index.x + index.y + 3];
					}
				}
			}				
		}
		barrier(CLK_LOCAL_MEM_FENCE);
        const int kup = ceil(k/128.0);
		for(int ki = (kup) * BLOCK_SIZE - K_DIM_SIZE;  ki >=(block_index_y+1)*BLOCK_SIZE ; ki -= K_DIM_SIZE)
		{
			if(ki + thread_index_x < k){	
				int index = (ki + thread_index_x) * a_ld + g_idy;
				int local_index = thread_index_x * 32 + thread_index_y;
				if(g_idy < m){
					alm[local_index].x = ((float*)agm)[index];
				}
				if(g_idy + 1 < m){
					alm[local_index].y = ((float*)agm)[index + 1];
				}
				if(g_idy + 2 < m){
					alm[local_index].z = ((float*)agm)[index + 2];
				}
				if(g_idy + 3 < m){
					alm[local_index].w = ((float*)agm)[index + 3];
				}
				index = (ki + thread_index_x) * a_ld + g_idy16;
				if(g_idy16 < m){
					alm[local_index + 16].x = ((float*)agm)[index];
				}
				if(g_idy16 + 1 < m){
					alm[local_index + 16].y = ((float*)agm)[index + 1];
				}
				if(g_idy16 + 2 < m){
					alm[local_index + 16].z = ((float*)agm)[index + 2];
				}
				if(g_idy16 + 3 < m){
					alm[local_index + 16].w = ((float*)agm)[index + 3];
				}
			}
			
			int idm = ki + lid % 4 * VEC_DIM_M;
			int idn = n_offset + group_th_index.x * BLOCK_SIZE + lid / 4;
			int g_index = (idm + idn * b_ld + b_offset);
			int l_index = lid / 4 + (lid % 4 * 4) * BLOCK_SIZE;
			__private float4 tmp = (float4)(0.0f,0.0f,0.0f,0.0f);
			if (idn < n && idm < m){
				if(idm < k){
					tmp.x = ((float*)bgm)[g_index];
				}
				if(idm + 1 < k){
					tmp.y = ((float*)bgm)[g_index + 1];
				}
				if(idm + 2 < k){
					tmp.z = ((float*)bgm)[g_index + 2];
				}
				if(idm + 3 < k){
					tmp.w = ((float*)bgm)[g_index + 3];
				}
				
			}
			
			((float*)blm)[l_index] = tmp.x;
			l_index += BLOCK_SIZE;
			((float*)blm)[l_index] = tmp.y;
			l_index += BLOCK_SIZE;
			((float*)blm)[l_index] = tmp.z;
			l_index += BLOCK_SIZE;
			((float*)blm)[l_index] = tmp.w;
			tmp = (float4)(0.0f,0.0f,0.0f,0.0f);
			if(idn < n && idm < m){
				if(idm < k){
					tmp.x = ((float*)bgm)[g_index + 64 * b_ld];
				}
				if(idm + 1 < k){
					tmp.y = ((float*)bgm)[g_index + 64 * b_ld + 1];
				}
				if(idm + 2 < k){
					tmp.z = ((float*)bgm)[g_index + 64 * b_ld + 2];
				}
				if(idm + 3 < k){
					tmp.w = ((float*)bgm)[g_index + 64 * b_ld + 3];
				}
			}
			l_index += 64;

			((float*)blm)[l_index] = tmp.w;
			l_index -= BLOCK_SIZE;
			((float*)blm)[l_index] = tmp.z;
			l_index -= BLOCK_SIZE;
			((float*)blm)[l_index] = tmp.y;
			l_index -= BLOCK_SIZE;
			((float*)blm)[l_index] = tmp.x;	
			
			barrier(CLK_LOCAL_MEM_FENCE);
			
			for(int kk = 0;kk < K_DIM_SIZE; kk++){
				__private float4 apd0 = alm[kk * 32 + thread_index_y];
				__private float4 bpd0 = blm[kk * 32 + thread_index_x];
				__private float4 apd1 = alm[kk * 32 + thread_index_y + 16];
				__private float4 bpd1 = blm[kk * 32 + thread_index_x + 16];

				bpd[0]  -= apd0 * bpd0.x;
				bpd[1]  -= apd1 * bpd0.x;
				bpd[2]  -= apd0 * bpd0.y;
				bpd[3]  -= apd1 * bpd0.y;
				bpd[4]  -= apd0 * bpd0.z;
				bpd[5]  -= apd1 * bpd0.z;
				bpd[6]  -= apd0 * bpd0.w;
				bpd[7]  -= apd1 * bpd0.w;
				

				bpd[8]  -= apd0 * bpd1.x;
				bpd[9]  -= apd1 * bpd1.x;
				bpd[10] -= apd0 * bpd1.y;
				bpd[11] -= apd1 * bpd1.y;
				bpd[12] -= apd0 * bpd1.z;
				bpd[13] -= apd1 * bpd1.z;
				bpd[14] -= apd0 * bpd1.w;
				bpd[15] -= apd1 * bpd1.w;

			}
			
			barrier(CLK_LOCAL_MEM_FENCE);
			
		}
		barrier(CLK_LOCAL_MEM_FENCE);
		for(int nn = 0;nn < VEC_DIM_M;nn++)
		{
			if(g_idx + nn < n){
				for(int mm = 0; mm < VEC_DIM_M;mm++){
					int4 index = (int4)((g_idx + mm % 2 * 64 + nn) * b_ld,
										g_idy + 64 * (mm / 2),
										mm / 2,
										mm % 2 * VEC_DIM_M);
					bool bValid = (g_idx + mm % 2 * 64 + nn) < n;
					if(index.y < m && bValid){
						((float*)bgm)[index.x + index.y] = bpd[(nn + index.w) * 2 + index.z].x;
					}
					if(index.y + 1 < m && bValid){
						((float*)bgm)[index.x + index.y + 1] = bpd[(nn + index.w) * 2 + index.z].y;
					}
					if(index.y + 2 < m && bValid){
						((float*)bgm)[index.x + index.y + 2] = bpd[(nn + index.w) * 2 + index.z].z;
					}
					if(index.y + 3 < m && bValid){
						if(nn == 0)
						((float*)bgm)[index.x + index.y + 3] = bpd[(nn + index.w) * 2 + index.z].w;
						else if(nn == 1)
						((float*)bgm)[index.x + index.y + 3] = bpd[(nn + index.w) * 2 + index.z].w;
						else if(nn == 2)
						((float*)bgm)[index.x + index.y + 3] = bpd[(nn + index.w) * 2 + index.z].w;
						else if(nn == 3)
						((float*)bgm)[index.x + index.y + 3] = bpd[(nn + index.w) * 2 + index.z].w;
					}
					
				}
			}				
		}
		
		barrier(CLK_LOCAL_MEM_FENCE);
}

__kernel void strsm_diagonal_left_upper_NN(const int n_offset, const int block_index_y, const int m, const int n,const int k,
						  __global float4 *restrict agm,
						  const int    a_offset,
						  const int    a_ld,
						  const float  alpha,
						  __global    float4 *restrict bgm,
						  const int             b_offset,
						  const int             b_ld,
						  const int             unit_diagonal){

		const int4 group_th_index = (int4)(get_group_id(0), get_group_id(1), get_local_id(0), get_local_id(1));
		if(group_th_index.x * BLOCK_SIZE > n){
			return;
		}
#define thread_index_x group_th_index.w
#define thread_index_y group_th_index.z
		const int lid = get_local_linear_id();
		const int4 vec_ld = (int4)(a_ld / VEC_DIM_M, b_ld / VEC_DIM_M, thread_index_x * 32 + thread_index_y, thread_index_x * 32 + thread_index_y + 16) ;
#define a_vec_ld vec_ld.x
#define b_vec_ld vec_ld.y	
#define lid_th_index vec_ld.z
#define lid_th_index16 vec_ld.w
		
		__private float4 bpd[N_DIM_SIZE];
		__private float4 apd0;
		__private float4 apd1;
		__private float4 bpd0;
		__private float4 bpd1;
		__private float4 xpd;

        __local float4 alm[BLOCK_SIZE * N_DIM_SIZE / VEC_DIM_M];
		__local float4 blm[BLOCK_SIZE * N_DIM_SIZE / VEC_DIM_M];
		__local float4 xlm[BLOCK_SIZE];
		barrier(CLK_LOCAL_MEM_FENCE);
		const int global_idx = n_offset + group_th_index.x * BLOCK_SIZE + thread_index_x;
		const int global_idy = block_index_y * 32 + thread_index_y;
		int g_index = (n_offset + group_th_index.x * BLOCK_SIZE + thread_index_x * VEC_DIM_M) * b_vec_ld  + global_idy;
		int g_index16 = (n_offset + group_th_index.x * BLOCK_SIZE + thread_index_x * VEC_DIM_M + 64) * b_vec_ld  + global_idy;
        if(n_offset + group_th_index.x * BLOCK_SIZE + thread_index_x * VEC_DIM_M >=n){return;}
		for(int nn = 0;nn < VEC_DIM_M;nn++){
			
			bpd[nn * 2]      = alpha * bgm[g_index + nn * b_vec_ld];
			bpd[nn * 2 + 1]  = alpha * bgm[g_index + nn * b_vec_ld + 16];
	
			bpd[(nn + VEC_DIM_M) * 2]      = alpha * bgm[g_index16 + (nn) * b_vec_ld];
			bpd[(nn + VEC_DIM_M) * 2 + 1]  = alpha * bgm[g_index16 + (nn) * b_vec_ld + 16];
		}			
		barrier(CLK_LOCAL_MEM_FENCE);	
		
		for(int ki = (block_index_y + 1) * BLOCK_SIZE - VEC_DIM_M;  ki >= block_index_y * BLOCK_SIZE; ki -= VEC_DIM_M)
		{
			const int k_grid = ki / BLOCK_SIZE;
			const int local_index = ki % K_DIM_SIZE;
            const int K_zero = K_DIM_SIZE - VEC_DIM_M;
			if(local_index == K_zero){
				alm[thread_index_x * 32 + thread_index_y]       = agm[(ki - K_zero + thread_index_x) * a_vec_ld + global_idy];
				alm[thread_index_x * 32 + thread_index_y + 16]  = agm[(ki - K_zero + thread_index_x) * a_vec_ld + global_idy + 16];
			}
			barrier(CLK_LOCAL_MEM_FENCE);
			const int k_index = (ki - block_index_y * BLOCK_SIZE);
			const int offset = k_index / 64;
			if(thread_index_y == k_index / VEC_DIM_M  || (thread_index_y + 16 == k_index / VEC_DIM_M)){
				for(int i = 0;i < 2;i++){
					if(offset == 0){
						if(i == 0){
							apd0  = (float4)(bpd[0].x, bpd[2].x,bpd[4].x,bpd[6].x);
							apd1  = (float4)(bpd[0].y, bpd[2].y,bpd[4].y,bpd[6].y);
							bpd0  = (float4)(bpd[0].z, bpd[2].z,bpd[4].z,bpd[6].z);
							bpd1  = (float4)(bpd[0].w, bpd[2].w,bpd[4].w,bpd[6].w);
						}else{
							apd0   = (float4)(bpd[8].x, bpd[10].x,bpd[12].x,bpd[14].x);
							apd1   = (float4)(bpd[8].y, bpd[10].y,bpd[12].y,bpd[14].y);
							bpd0   = (float4)(bpd[8].z, bpd[10].z,bpd[12].z,bpd[14].z);
							bpd1   = (float4)(bpd[8].w, bpd[10].w,bpd[12].w,bpd[14].w);
						}
						
					}else if(offset == 1){
						if(i == 0){
							apd0 = (float4)(bpd[1].x, bpd[3].x,bpd[5].x,bpd[7].x);
							apd1 = (float4)(bpd[1].y, bpd[3].y,bpd[5].y,bpd[7].y);
							bpd0 = (float4)(bpd[1].z, bpd[3].z,bpd[5].z,bpd[7].z);
							bpd1 = (float4)(bpd[1].w, bpd[3].w,bpd[5].w,bpd[7].w);
						}else{
							apd0   = (float4)(bpd[9].x, bpd[11].x,bpd[13].x,bpd[15].x);
							apd1   = (float4)(bpd[9].y, bpd[11].y,bpd[13].y,bpd[15].y);
							bpd0   = (float4)(bpd[9].z, bpd[11].z,bpd[13].z,bpd[15].z);
							bpd1   = (float4)(bpd[9].w, bpd[11].w,bpd[13].w,bpd[15].w);
						}
					}
                    xpd = alm[(local_index + 3) * 32 + thread_index_y + offset * 16];
					if(unit_diagonal == 1){
						xpd.w = 1.0f;
					}
                    bpd1 /=xpd.w;
                    bpd0 -=xpd.z * bpd1;
                    apd1 -=xpd.y * bpd1;
                    apd0 -=xpd.x * bpd1;

                    xpd = alm[(local_index + 2) * 32 + thread_index_y + offset * 16];
					if(unit_diagonal == 1){
						xpd.z = 1.0f;
					}
                    bpd0 /= xpd.z;
                    apd1 -=xpd.y * bpd0;
                    apd0 -=xpd.x * bpd0;

                    xpd = alm[(local_index + 1) * 32 + thread_index_y + offset * 16];
					if(unit_diagonal == 1){
						xpd.y = 1.0f;
					}
                    apd1 /= xpd.y;
                    apd0 -=xpd.x * apd1;

                    xpd = alm[(local_index) * 32 + thread_index_y + offset * 16];
					if(unit_diagonal == 1){
						xpd.x = 1.0f;
					}
                    apd0 /= xpd.x;
					xlm[thread_index_x + i * 16] = apd0;
					xlm[1 * 32 + thread_index_x + i * 16] = apd1;
					xlm[2 * 32 + thread_index_x + i * 16] = bpd0;
					xlm[3 * 32 + thread_index_x + i * 16] = bpd1;
					if(offset == 0){
						if(i == 0){
							bpd[0] = (float4)(apd0.x, apd1.x,bpd0.x,bpd1.x);
							bpd[2] = (float4)(apd0.y, apd1.y,bpd0.y,bpd1.y);
							bpd[4] = (float4)(apd0.z, apd1.z,bpd0.z,bpd1.z);
							bpd[6] = (float4)(apd0.w, apd1.w,bpd0.w,bpd1.w);
						}else{
							bpd[8]  = (float4)(apd0.x, apd1.x,bpd0.x,bpd1.x);
							bpd[10] = (float4)(apd0.y, apd1.y,bpd0.y,bpd1.y);
							bpd[12] = (float4)(apd0.z, apd1.z,bpd0.z,bpd1.z);
							bpd[14] = (float4)(apd0.w, apd1.w,bpd0.w,bpd1.w);
						}
					}else if(offset == 1){
						if(i == 0){
							bpd[1] = (float4)(apd0.x, apd1.x,bpd0.x,bpd1.x);
							bpd[3] = (float4)(apd0.y, apd1.y,bpd0.y,bpd1.y);
							bpd[5] = (float4)(apd0.z, apd1.z,bpd0.z,bpd1.z);
							bpd[7] = (float4)(apd0.w, apd1.w,bpd0.w,bpd1.w);
						}else{
							bpd[9]  = (float4)(apd0.x, apd1.x,bpd0.x,bpd1.x);
							bpd[11] = (float4)(apd0.y, apd1.y,bpd0.y,bpd1.y);
							bpd[13] = (float4)(apd0.z, apd1.z,bpd0.z,bpd1.z);
							bpd[15] = (float4)(apd0.w, apd1.w,bpd0.w,bpd1.w);
						}
					}
				}
			}
			barrier(CLK_LOCAL_MEM_FENCE);
			
			if(thread_index_y + 16 == (ki - k_grid * BLOCK_SIZE) / VEC_DIM_M)
			{		
				for(int kk = 0;kk < VEC_DIM_M;kk++){
					apd0 = alm[(local_index + kk) * 32 + thread_index_y];
					bpd0 = xlm[kk * 32 + thread_index_x];
					bpd1 = xlm[kk * 32 + thread_index_x + 16];
                    
					bpd[0]  -= apd0 * bpd0.x;
					bpd[8]  -= apd0 * bpd1.x;

					bpd[2]  -= apd0 * bpd0.y;
					bpd[10] -= apd0 * bpd1.y;

					bpd[4]  -= apd0 * bpd0.z;
					bpd[12] -= apd0 * bpd1.z;

					bpd[6]  -= apd0 * bpd0.w;
					bpd[14] -= apd0 * bpd1.w;
                    
				}
			}
			barrier(CLK_LOCAL_MEM_FENCE);
			
			if(thread_index_y + 16 != (ki - k_grid * BLOCK_SIZE) / VEC_DIM_M)
			{
				if(thread_index_y + 16 < (ki - k_grid * BLOCK_SIZE) / VEC_DIM_M)
				{
					for(int kk = 0;kk < VEC_DIM_M;kk++){
						apd0 = alm[(local_index + kk) * 32 + thread_index_y + 16];
						bpd0 = xlm[kk * 32 + thread_index_x];
						bpd1 = xlm[kk * 32 + thread_index_x + 16];
						bpd[1]  -= apd0 * bpd0.x;
						bpd[9]  -= apd0 * bpd1.x;

						bpd[3]  -= apd0 * bpd0.y;
						bpd[11] -= apd0 * bpd1.y;

						bpd[5]  -= apd0 * bpd0.z;
						bpd[13] -= apd0 * bpd1.z;

						bpd[7]  -= apd0 * bpd0.w;
						bpd[15] -= apd0 * bpd1.w;
					}
				}

				if((thread_index_y) <  (ki - k_grid * BLOCK_SIZE) / VEC_DIM_M)
				{
					for(int kk = 0;kk < VEC_DIM_M;kk++)
					{
						apd0  = alm[(local_index + kk) * 32 + thread_index_y];
						bpd0  = xlm[kk * 32 + thread_index_x];
						bpd1  = xlm[kk * 32 + thread_index_x + 16];
						bpd[0]  -= apd0 * bpd0.x;
						bpd[8]  -= apd0 * bpd1.x;

						bpd[2]  -= apd0 * bpd0.y;
						bpd[10] -= apd0 * bpd1.y;

						bpd[4]  -= apd0 * bpd0.z;
						bpd[12] -= apd0 * bpd1.z;

						bpd[6]  -= apd0 * bpd0.w;
						bpd[14] -= apd0 * bpd1.w;
					}
				}
			}
			barrier(CLK_LOCAL_MEM_FENCE);
		}
		barrier(CLK_LOCAL_MEM_FENCE);
		for(int nn = 0;nn < VEC_DIM_M;nn++){
			int g_index = (n_offset + group_th_index.x * BLOCK_SIZE + thread_index_x * VEC_DIM_M ) * b_vec_ld  + global_idy;
			int r_index = nn * 2;
			bgm[g_index + nn * b_vec_ld]      = bpd[r_index];
			bgm[g_index + nn * b_vec_ld + 16] = bpd[r_index + 1];
			
			g_index = (n_offset + group_th_index.x * BLOCK_SIZE + thread_index_x * VEC_DIM_M + 64) * b_vec_ld  + global_idy;
			r_index = (nn + VEC_DIM_M) * 2;
			bgm[g_index + nn * b_vec_ld]      = bpd[r_index];
			bgm[g_index + nn * b_vec_ld + 16] = bpd[r_index + 1];
		}
		barrier(CLK_LOCAL_MEM_FENCE);

}

__kernel void strsm_normal_left_upper_NN(const int n_offset, const int block_index_y,const int m, const int n,const int k,
						  __global float4 *restrict agm,
						  const int    a_offset,
						  const int    a_ld,
						  const float  alpha,
						  __global    float4 *restrict bgm,
						  const int             b_offset,
						  const int             b_ld,
						  const int             unit_diagonal){

		const int4 group_th_index = (int4)(get_group_id(0), get_group_id(1), get_local_id(0), get_local_id(1));
		if(group_th_index.x * BLOCK_SIZE > n){
			return;
		}
#define thread_index_x group_th_index.w
#define thread_index_y group_th_index.z
		const int lid = get_local_linear_id();
		
		__private float4 bpd[N_DIM_SIZE];

        __local float4 alm[BLOCK_SIZE * N_DIM_SIZE / VEC_DIM_M];
		__local float4 blm[BLOCK_SIZE * N_DIM_SIZE / VEC_DIM_M];
		__local float4 xlm[BLOCK_SIZE];
		barrier(CLK_LOCAL_MEM_FENCE);
		const int global_idx = n_offset + group_th_index.x * BLOCK_SIZE + thread_index_x;
		const int global_idy = block_index_y * 32 + thread_index_y;
		int g_index = (n_offset + group_th_index.x * BLOCK_SIZE + thread_index_x * VEC_DIM_M) * b_ld / VEC_DIM_M  + global_idy;
		int g_index16 = (n_offset + group_th_index.x * BLOCK_SIZE + thread_index_x * VEC_DIM_M + 64) * b_ld / VEC_DIM_M  + global_idy;
        if(n_offset + group_th_index.x * BLOCK_SIZE + thread_index_x * VEC_DIM_M >=n){return;}
		for(int nn = 0;nn < VEC_DIM_M;nn++){
			bpd[nn * 2]      = alpha * bgm[g_index + nn * b_ld / VEC_DIM_M];
			bpd[nn * 2 + 1]  = alpha * bgm[g_index + nn * b_ld / VEC_DIM_M + 16];
		
			bpd[(nn + VEC_DIM_M) * 2]      = alpha * bgm[g_index16 + (nn) * b_ld / VEC_DIM_M];
			bpd[(nn + VEC_DIM_M) * 2 + 1]  = alpha * bgm[g_index16 + (nn) * b_ld / VEC_DIM_M + 16];
		}
		barrier(CLK_LOCAL_MEM_FENCE);
        const int kup = (k + BLOCK_SIZE-1)/BLOCK_SIZE;
		for(int ki = (kup) * BLOCK_SIZE - K_DIM_SIZE;  ki >=(block_index_y+1)*BLOCK_SIZE ; ki -= K_DIM_SIZE)
		{
			alm[thread_index_x * 32 + thread_index_y]       = agm[(ki + thread_index_x) * a_ld / VEC_DIM_M + global_idy];
			alm[thread_index_x * 32 + thread_index_y + 16]  = agm[(ki + thread_index_x) * a_ld / VEC_DIM_M + global_idy + 16];
			const int tmp_lid = lid % 4;
			const int lid_4 = lid / 4;
			int idm = ki + tmp_lid * VEC_DIM_M;
			int idk = n_offset + (group_th_index.x) * BLOCK_SIZE + lid_4;
			int g_index = (idm + idk * b_ld + a_offset) / VEC_DIM_M;
			int l_index = lid_4 + (tmp_lid * 4) * BLOCK_SIZE;
			__private float4 tmp = bgm[g_index];
			
			((float*)blm)[l_index] = tmp.x;
			l_index += BLOCK_SIZE;
			((float*)blm)[l_index] = tmp.y;
			l_index += BLOCK_SIZE;
			((float*)blm)[l_index] = tmp.z;
			l_index += BLOCK_SIZE;
			((float*)blm)[l_index] = tmp.w;
			
			tmp = bgm[g_index + 16 * b_ld]; 
			l_index += 64;
			((float*)blm)[l_index] = tmp.w;
			l_index -= BLOCK_SIZE;
			((float*)blm)[l_index] = tmp.z;
			l_index -= BLOCK_SIZE;
			((float*)blm)[l_index] = tmp.y;
			l_index -= BLOCK_SIZE;
			((float*)blm)[l_index] = tmp.x;	
			

			barrier(CLK_LOCAL_MEM_FENCE);
			for(int kk = 0;kk < K_DIM_SIZE; kk++){
				__private float4 apd0 = alm[kk * 32 + thread_index_y];
				__private float4 apd1 = alm[kk * 32 + thread_index_y + 16];
				__private float4 bpd0 = blm[kk * 32 + thread_index_x];
				__private float4 bpd1 = blm[kk * 32 + thread_index_x + 16];

				bpd[0]  -= apd0 * bpd0.x;
				bpd[1]  -= apd1 * bpd0.x;
				bpd[2]  -= apd0 * bpd0.y;
				bpd[3]  -= apd1 * bpd0.y;
				bpd[4]  -= apd0 * bpd0.z;
				bpd[5]  -= apd1 * bpd0.z;
				bpd[6]  -= apd0 * bpd0.w;
				bpd[7]  -= apd1 * bpd0.w;
				

				bpd[8]  -= apd0 * bpd1.x;
				bpd[9]  -= apd1 * bpd1.x;
				bpd[10] -= apd0 * bpd1.y;
				bpd[11] -= apd1 * bpd1.y;
				bpd[12] -= apd0 * bpd1.z;
				bpd[13] -= apd1 * bpd1.z;
				bpd[14] -= apd0 * bpd1.w;
				bpd[15] -= apd1 * bpd1.w;
			}
			barrier(CLK_LOCAL_MEM_FENCE);
		}
		barrier(CLK_LOCAL_MEM_FENCE);
		for(int nn = 0;nn < VEC_DIM_M;nn++){
			int r_index = nn * 2;
			bgm[g_index + nn * b_ld / VEC_DIM_M]      = bpd[r_index];
			bgm[g_index + nn * b_ld / VEC_DIM_M + 16] = bpd[r_index + 1];
			
			r_index = (nn + VEC_DIM_M) * 2;
			bgm[g_index16 + nn * b_ld / VEC_DIM_M]      = bpd[r_index];
			bgm[g_index16 + nn * b_ld / VEC_DIM_M + 16] = bpd[r_index + 1];
		}
		barrier(CLK_LOCAL_MEM_FENCE);
}
)"