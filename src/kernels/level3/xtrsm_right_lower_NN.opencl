R"(
__kernel void strsm_normal_scalar_right_lower_NN(const int m_offset, const int block_index_x,const int m, const int n,const int k,
						  __global float4 *restrict agm,
						  const int    a_offset,
						  const int    a_ld,
						  const float  alpha,
						  __global    float4 *restrict bgm,
						  const int             b_offset,
						  const int             b_ld,
						  const int             unit_diagonal){
		
		const int4 group_th_index = (int4)(get_group_id(0), get_group_id(1), get_local_id(0), get_local_id(1));
		if(group_th_index.x * BLOCK_SIZE > m){
			return;
		}
#define thread_index_x group_th_index.w
#define thread_index_y group_th_index.z
		const int lid = get_local_linear_id();
		
		__private float4 bpd[N_DIM_SIZE];
		
       	__local float4 alm[BLOCK_SIZE * N_DIM_SIZE / VEC_DIM_M];
		__local float4 blm[BLOCK_SIZE * N_DIM_SIZE / VEC_DIM_M];
		for(int i = 0;i < N_DIM_SIZE;++i){
			bpd[i] = (float4)(0.0f,0.0f,0.0f,0.0f);
		}
		barrier(CLK_LOCAL_MEM_FENCE);
		const int4 g_id = (int4)(block_index_x *  BLOCK_SIZE + thread_index_x * VEC_DIM_M,
							 m_offset + group_th_index.x * BLOCK_SIZE + thread_index_y * VEC_DIM_M,
							 (block_index_x * BLOCK_SIZE + thread_index_x * VEC_DIM_M + 64),
							m_offset + group_th_index.x * BLOCK_SIZE + thread_index_y * VEC_DIM_M + 64);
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
		
		for(int ki = (block_index_x + 1) * BLOCK_SIZE;ki < k; ki += K_DIM_SIZE)
		{
			alm[thread_index_x * 32 + thread_index_y] = (float4)(0.0f,0.0f,0.0f,0.0f);
			alm[thread_index_x * 32 + thread_index_y + 16] = (float4)(0.0f,0.0f,0.0f,0.0f);
			blm[thread_index_x * 32 + thread_index_y] = (float4)(0.0f,0.0f,0.0f,0.0f);
			blm[thread_index_x * 32 + thread_index_y + 16] = (float4)(0.0f,0.0f,0.0f,0.0f);
			barrier(CLK_LOCAL_MEM_FENCE);
			if(ki + thread_index_x < k){	
				int index = (ki + thread_index_x) * b_ld + g_idy;
				int local_index = thread_index_x * 32 + thread_index_y;
				if(g_idy < m){
					blm[local_index].x = ((float*)bgm)[index];
				}
				if(g_idy + 1 < m){
					blm[local_index].y = ((float*)bgm)[index + 1];
				}
				if(g_idy + 2 < m){
					blm[local_index].z = ((float*)bgm)[index + 2];
				}
				if(g_idy + 3 < m){
					blm[local_index].w = ((float*)bgm)[index + 3];
				}
				index = (ki + thread_index_x) * b_ld + g_idy16;
				if(g_idy16 < m){
					blm[local_index + 16].x = ((float*)bgm)[index];
				}
				if(g_idy16 + 1 < m){
					blm[local_index + 16].y = ((float*)bgm)[index + 1];
				}
				if(g_idy16 + 2 < m){
					blm[local_index + 16].z = ((float*)bgm)[index + 2];
				}
				if(g_idy16 + 3 < m){
					blm[local_index + 16].w = ((float*)bgm)[index + 3];
				}
			}

			const int tmp_lid = lid % 4;
			const int lid_4 = lid / 4;
			int idk = ki + tmp_lid * VEC_DIM_M;
			int idn = block_index_x * BLOCK_SIZE + lid_4;
			int g_index = (idk + idn * a_ld + a_offset);
			int l_index = lid_4 + (tmp_lid * 4) * BLOCK_SIZE;
			__private float4 tmp = (float4)(0.0f,0.0f,0.0f,0.0f);
			if(idn < n){
				if(idk < k){
					tmp.x = ((float*)agm)[g_index];
				}
				if(idk + 1 < k){
					tmp.y = ((float*)agm)[g_index + 1];
				}
				if(idk + 2 < k){
					tmp.z = ((float*)agm)[g_index + 2];
				}
				if(idk + 3 < k){
					tmp.w = ((float*)agm)[g_index + 3];
				}
			}
			((float*)alm)[l_index] = tmp.x;
			l_index += BLOCK_SIZE;
			((float*)alm)[l_index] = tmp.y;
			l_index += BLOCK_SIZE;
			((float*)alm)[l_index] = tmp.z;
			l_index += BLOCK_SIZE;
			((float*)alm)[l_index] = tmp.w;
			if(idn < n){
				if(idk < k){
					tmp.x = ((float*)agm)[g_index + 64 * a_ld];
				}
				if(idk + 1 < k){
					tmp.y = ((float*)agm)[g_index + 64 * a_ld + 1];
				}
				if(idk + 2 < k){
					tmp.z = ((float*)agm)[g_index + 64 * a_ld + 2];
				}
				if(idk + 3 < k){
					tmp.w = ((float*)agm)[g_index + 64 * a_ld + 3];
				}
			}
			l_index += 64;
			((float*)alm)[l_index] = tmp.w;
			l_index -= BLOCK_SIZE;
			((float*)alm)[l_index] = tmp.z;
			l_index -= BLOCK_SIZE;
			((float*)alm)[l_index] = tmp.y;
			l_index -= BLOCK_SIZE;
			((float*)alm)[l_index] = tmp.x;	
			

			barrier(CLK_LOCAL_MEM_FENCE);
			
			for(int kk = 0;kk < K_DIM_SIZE; kk++){
				__private float4 apd0 = alm[kk * 32 + thread_index_x];
				__private float4 apd1 = alm[kk * 32 + thread_index_x + 16];
				__private float4 bpd0 = blm[kk * 32 + thread_index_y];
				__private float4 bpd1 = blm[kk * 32 + thread_index_y + 16];

				bpd[0]  -= apd0.x * bpd0;
				bpd[1]  -= apd0.x * bpd1;
				bpd[2]  -= apd0.y * bpd0;
				bpd[3]  -= apd0.y * bpd1;
				bpd[4]  -= apd0.z * bpd0;
				bpd[5]  -= apd0.z * bpd1;
				bpd[6]  -= apd0.w * bpd0;
				bpd[7]  -= apd0.w * bpd1;
				

				bpd[8]  -= apd1.x * bpd0;
				bpd[9]  -= apd1.x * bpd1;
				bpd[10] -= apd1.y * bpd0;
				bpd[11] -= apd1.y * bpd1;
				bpd[12] -= apd1.z * bpd0;
				bpd[13] -= apd1.z * bpd1;
				bpd[14] -= apd1.w * bpd0;
				bpd[15] -= apd1.w * bpd1;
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
__kernel void strsm_diagonal_scalar_right_lower_NN(const int m_offset, const int block_index_x, const int m, const int n,const int k,
						  __global float4 *restrict agm,
						  const int    a_offset,
						  const int    a_ld,
						  const float  alpha,
						  __global    float4 *restrict bgm,
						  const int             b_offset,
						  const int             b_ld,
						  const int             unit_diagonal){
		const int4 group_th_index = (int4)(get_group_id(0), get_group_id(1), get_local_id(0), get_local_id(1));
		if(group_th_index.x * BLOCK_SIZE > m){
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
		

      	__local float4 alm[BLOCK_SIZE * N_DIM_SIZE / VEC_DIM_M];
		__local float4 blm[BLOCK_SIZE * N_DIM_SIZE / VEC_DIM_M];
		__local float4 xlm[BLOCK_SIZE];
		alm[thread_index_x * 32 + thread_index_y] = (float4)(1.0f,1.0f,1.0f,1.0f);
		alm[thread_index_x * 32 + thread_index_y + 16] = (float4)(1.0f,1.0f,1.0f,1.0f);
		for(int i = 0;i < N_DIM_SIZE;++i){
			bpd[i] = (float4)(0.0f,0.0f,0.0f,0.0f);
		}
		barrier(CLK_LOCAL_MEM_FENCE);
		const int4 g_id = (int4)(block_index_x *  BLOCK_SIZE + thread_index_x * VEC_DIM_M,
							 m_offset + group_th_index.x * BLOCK_SIZE + thread_index_y * VEC_DIM_M,
							 (block_index_x * BLOCK_SIZE + thread_index_x * VEC_DIM_M + 64),
							m_offset + group_th_index.x * BLOCK_SIZE + thread_index_y * VEC_DIM_M + 64);
#define g_idx g_id.x
#define g_idy g_id.y
#define g_idx16 g_id.z
#define g_idy16 g_id.w
		for(int nn = 0;nn < VEC_DIM_M;nn++)
		{
			if(g_idx + nn < n){
				for(int mm = 0; mm < VEC_DIM_M;mm++){
					int4 index = (int4)((g_idx + (mm % 2) * 64 + nn) * b_ld,
										g_idy + 64 * (mm / 2),
										mm / 2,
										(mm % 2) * VEC_DIM_M);
					bool bValid = g_idx + (mm % 2) * 64 + nn < n;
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
		
		for(int ki = (block_index_x + 1) * BLOCK_SIZE - VEC_DIM_M; ki >= block_index_x * BLOCK_SIZE ; ki -= VEC_DIM_M)
		{
			const int k_grid = ki / BLOCK_SIZE;
			const int local_index = K_DIM_SIZE - VEC_DIM_M - (ki) % K_DIM_SIZE; 
			if(local_index == 0){
				const int tmp_lid = lid % 4;
				const int lid_4 = lid / 4;
				int idk = ki - tmp_lid * VEC_DIM_M;
				int idn = block_index_x * BLOCK_SIZE + lid_4;
				int g_index = (idk + idn * a_ld + a_offset);
				int l_index = lid_4 + (tmp_lid * 4) * BLOCK_SIZE;
				__private float4 tmp = (float4)(0.0f,0.0f,0.0f,0.0f);
				if(idn < n){
					if(idk < k){
						tmp.x = ((float*)agm)[g_index];
					}
					if(idk + 1 < k){
						tmp.y = ((float*)agm)[g_index + 1];
					}
					if(idk + 2 < k){
						tmp.z = ((float*)agm)[g_index + 2];
					}
					if(idk + 3 < k){
						tmp.w = ((float*)agm)[g_index + 3];
					}
				}
				((float*)alm)[l_index] = tmp.x;
				l_index += BLOCK_SIZE;
				((float*)alm)[l_index] = tmp.y;
				l_index += BLOCK_SIZE;
				((float*)alm)[l_index] = tmp.z;
				l_index += BLOCK_SIZE;
				((float*)alm)[l_index] = tmp.w;
				if(idn < n){
					if(idk < k){
						tmp.x = ((float*)agm)[g_index + 64 * a_ld];
					}
					if(idk + 1 < k){
						tmp.y = ((float*)agm)[g_index + 64 * a_ld + 1];
					}
					if(idk + 2 < k){
						tmp.z = ((float*)agm)[g_index + 64 * a_ld + 2];
					}
					if(idk + 3 < k){
						tmp.w = ((float*)agm)[g_index + 64 * a_ld + 3];
					}
				}
				l_index += 64;
				((float*)alm)[l_index] = tmp.w;
				l_index -= BLOCK_SIZE;
				((float*)alm)[l_index] = tmp.z;
				l_index -= BLOCK_SIZE;
				((float*)alm)[l_index] = tmp.y;
				l_index -= BLOCK_SIZE;
				((float*)alm)[l_index] = tmp.x;	
			}
			barrier(CLK_LOCAL_MEM_FENCE);
			const int k_index = (ki - block_index_x * BLOCK_SIZE);
			const int offset = (k_index) / 64;
			if(thread_index_x == k_index / VEC_DIM_M  || (thread_index_x + 16 == k_index / VEC_DIM_M)){
				for(int i = 0;i < 2;i++){
					if(offset == 0){
						if(i == 0){
							apd0 = bpd[1];
							apd1 = bpd[3];
							bpd0 = bpd[5];
							bpd1 = bpd[7];
						}else{
							apd0  = bpd[0];
							apd1  = bpd[2];
							bpd0  = bpd[4];
							bpd1  = bpd[6];
						}
						
					}else if(offset == 1){
						if(i == 0){
							apd0 = bpd[9];
							apd1 = bpd[11];
							bpd0 = bpd[13];
							bpd1 = bpd[15];
						}else{
							apd0  = bpd[8];
							apd1  = bpd[10];
							bpd0  = bpd[12];
							bpd1  = bpd[14];
						}
					}
					
					__private float4 xpd = alm[(local_index + 3) * 32 + thread_index_x + offset * 16];
					if(unit_diagonal == 1){
						xpd.w = 1.0f;
					}
					if(xpd.w != 0)
						bpd1 /= xpd.w;         
					bpd0 -= xpd.z * bpd1;
					apd1 -= xpd.y * bpd1;
					apd0 -= xpd.x * bpd1;

					xpd = alm[(local_index + 2) * 32 + thread_index_x + offset * 16];
					if(unit_diagonal == 1){
						xpd.z = 1.0f;
					}
					if(xpd.z != 0)
						bpd0 /= xpd.z;         
					apd1 -= xpd.y * bpd0;
					apd0 -= xpd.x * bpd0;

					xpd = alm[(local_index + 1) * 32 + thread_index_x + offset * 16];
					if(unit_diagonal == 1){
						xpd.y = 1.0f;
					}
					if(xpd.y != 0)
						apd1 /= xpd.y;         
					apd0 -= xpd.x * apd1;
					xpd = alm[(local_index) * 32 + thread_index_x + offset * 16];
					if(unit_diagonal == 1){
						xpd.x = 1.0f;
					}
					if(xpd.x != 0)
						apd0 /= xpd.x;

					xlm[thread_index_y + i * 16] = apd0;
					xlm[1 * 32 + thread_index_y + i * 16] = apd1;
					xlm[2 * 32 + thread_index_y + i * 16] = bpd0;
					xlm[3 * 32 + thread_index_y + i * 16] = bpd1;
					if(offset == 0){
						if(i == 1){
							bpd[0] = apd0;
							bpd[2] = apd1;
							bpd[4] = bpd0;
							bpd[6] = bpd1;
							
						}else{
							bpd[1] = apd0;
							bpd[3] = apd1;
							bpd[5] = bpd0;
							bpd[7] = bpd1;
						}
					}else if(offset == 1){
						if(i == 1){
							bpd[8]  = apd0;
							bpd[10] = apd1;
							bpd[12] = bpd0;
							bpd[14] = bpd1;
						}else{
							bpd[9]  = apd0;
							bpd[11] = apd1;
							bpd[13] = bpd0;
							bpd[15] = bpd1;
						}
					}
				}
			}
			barrier(CLK_LOCAL_MEM_FENCE);
			
			if((thread_index_x + 16) == (ki - k_grid * BLOCK_SIZE) / VEC_DIM_M)
			{		
				for(int kk = 0;kk < VEC_DIM_M;kk++){
					apd0 = alm[(local_index + kk) * 32 + thread_index_x];
					bpd0 = xlm[kk * 32 + thread_index_y];
					bpd1 = xlm[kk * 32 + thread_index_y + 16];

					bpd[1]  -= apd0.x * bpd0;
					bpd[0]  -= apd0.x * bpd1;
					bpd[3]  -= apd0.y * bpd0;
					bpd[2]  -= apd0.y * bpd1;
					bpd[5]  -= apd0.z * bpd0;
					bpd[4]  -= apd0.z * bpd1;
					bpd[7]  -= apd0.w * bpd0;
					bpd[6]  -= apd0.w * bpd1;
				}
			}
			barrier(CLK_LOCAL_MEM_FENCE);
			if((thread_index_x + 16) != (ki - k_grid * BLOCK_SIZE) / VEC_DIM_M)
			{
				if((thread_index_x + 16) < (ki - k_grid * BLOCK_SIZE) / VEC_DIM_M)
				{
					for(int kk = 0;kk < VEC_DIM_M;kk++){
						apd0 = alm[(local_index + kk) * 32 + thread_index_x + 16];
						bpd0 = xlm[kk * 32 + thread_index_y];
						bpd1 = xlm[kk * 32 + thread_index_y + 16];
		
						bpd[9]  -= apd0.x * bpd0;
						bpd[8]  -= apd0.x * bpd1;
						bpd[11] -= apd0.y * bpd0;
						bpd[10] -= apd0.y * bpd1;
						bpd[13] -= apd0.z * bpd0;
						bpd[12] -= apd0.z * bpd1;
						bpd[15] -= apd0.w * bpd0;
						bpd[14] -= apd0.w * bpd1;
						
					}
				}

				if((thread_index_x) <  (ki - k_grid * BLOCK_SIZE) / VEC_DIM_M)
				{
					for(int kk = 0;kk < VEC_DIM_M;kk++)
					{
						apd0  = alm[(local_index + kk) * 32 + thread_index_x];
						bpd0  = xlm[kk * 32 + thread_index_y];
						bpd1  = xlm[kk * 32 + thread_index_y + 16];
						bpd[1]  -= apd0.x * bpd0;
						bpd[0]  -= apd0.x * bpd1;
						bpd[3]  -= apd0.y * bpd0;
						bpd[2]  -= apd0.y * bpd1;
						bpd[5]  -= apd0.z * bpd0;
						bpd[4]  -= apd0.z * bpd1;
						bpd[7]  -= apd0.w * bpd0;
						bpd[6]  -= apd0.w * bpd1;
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


__kernel void strsm_normal_right_lower_NN(const int m_offset, const int block_index_x,const int m, const int n,const int k,
						  __global float4 *restrict agm,
						  const int    a_offset,
						  const int    a_ld,
						  const float  alpha,
						  __global    float4 *restrict bgm,
						  const int             b_offset,
						  const int             b_ld,
						  const int             unit_diagonal){
		
		const int4 group_th_index = (int4)(get_group_id(0), get_group_id(1), get_local_id(0), get_local_id(1));
		if(group_th_index.x * BLOCK_SIZE > m){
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
		const int global_idx = block_index_x * BLOCK_SIZE + thread_index_x;
		const int global_idy = m_offset / VEC_DIM_M + group_th_index.x * 32 + thread_index_y;
		int g_index = (block_index_x * BLOCK_SIZE + thread_index_x * VEC_DIM_M) * b_ld / VEC_DIM_M  + global_idy;
		int g_index16 = (block_index_x * BLOCK_SIZE + thread_index_x * VEC_DIM_M + 64) * b_ld / VEC_DIM_M  + global_idy;
		for(int nn = 0;nn < VEC_DIM_M;nn++){
			
			bpd[nn * 2]      = alpha * bgm[g_index + nn * b_ld / VEC_DIM_M];
			bpd[nn * 2 + 1]  = alpha * bgm[g_index + nn * b_ld / VEC_DIM_M + 16];
	
			bpd[(nn + VEC_DIM_M) * 2]      = alpha * bgm[g_index16 + (nn) * b_ld / VEC_DIM_M];
			bpd[(nn + VEC_DIM_M) * 2 + 1]  = alpha * bgm[g_index16 + (nn) * b_ld / VEC_DIM_M + 16];
		}			
		barrier(CLK_LOCAL_MEM_FENCE);	
		
		for(int ki = (block_index_x + 1) * BLOCK_SIZE;ki < k; ki += K_DIM_SIZE)
		{
			blm[thread_index_x * 32 + thread_index_y]       = bgm[(ki + thread_index_x) *  b_ld / VEC_DIM_M + global_idy];
			blm[thread_index_x * 32 + thread_index_y + 16]  = bgm[(ki + thread_index_x) *  b_ld / VEC_DIM_M + global_idy + 16];

			const int tmp_lid = lid % 4;
			const int lid_4 = lid / 4;
			int idk = ki + tmp_lid * VEC_DIM_M;
			int idn = block_index_x * BLOCK_SIZE + lid_4;
			int global_index = (idk + idn * a_ld + a_offset) / VEC_DIM_M;
			int l_index = lid_4 + (tmp_lid * 4) * BLOCK_SIZE;
			__private float4 tmp = agm[global_index];
			
			((float*)alm)[l_index] = tmp.x;
			l_index += BLOCK_SIZE;
			((float*)alm)[l_index] = tmp.y;
			l_index += BLOCK_SIZE;
			((float*)alm)[l_index] = tmp.z;
			l_index += BLOCK_SIZE;
			((float*)alm)[l_index] = tmp.w;
			
			tmp = agm[global_index + 16 * a_ld]; 
			l_index += 64;
			((float*)alm)[l_index] = tmp.w;
			l_index -= BLOCK_SIZE;
			((float*)alm)[l_index] = tmp.z;
			l_index -= BLOCK_SIZE;
			((float*)alm)[l_index] = tmp.y;
			l_index -= BLOCK_SIZE;
			((float*)alm)[l_index] = tmp.x;	
			

			barrier(CLK_LOCAL_MEM_FENCE);
			
			for(int kk = 0;kk < K_DIM_SIZE; kk++){
				__private float4 apd0 = alm[kk * 32 + thread_index_x];
				__private float4 apd1 = alm[kk * 32 + thread_index_x + 16];
				__private float4 bpd0 = blm[kk * 32 + thread_index_y];
				__private float4 bpd1 = blm[kk * 32 + thread_index_y + 16];


				bpd[0]  -= apd0.x * bpd0;
				bpd[1]  -= apd0.x * bpd1;
				bpd[2]  -= apd0.y * bpd0;
				bpd[3]  -= apd0.y * bpd1;
				bpd[4]  -= apd0.z * bpd0;
				bpd[5]  -= apd0.z * bpd1;
				bpd[6]  -= apd0.w * bpd0;
				bpd[7]  -= apd0.w * bpd1;
				

				bpd[8]  -= apd1.x * bpd0;
				bpd[9]  -= apd1.x * bpd1;
				bpd[10] -= apd1.y * bpd0;
				bpd[11] -= apd1.y * bpd1;
				bpd[12] -= apd1.z * bpd0;
				bpd[13] -= apd1.z * bpd1;
				bpd[14] -= apd1.w * bpd0;
				bpd[15] -= apd1.w * bpd1;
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
__kernel void strsm_diagonal_right_lower_NN(const int m_offset, const int block_index_x, const int m, const int n,const int k,
						  __global float4 *restrict agm,
						  const int    a_offset,
						  const int    a_ld,
						  const float  alpha,
						  __global    float4 *restrict bgm,
						  const int             b_offset,
						  const int             b_ld,
						  const int             unit_diagonal){
		const int4 group_th_index = (int4)(get_group_id(0), get_group_id(1), get_local_id(0), get_local_id(1));
		if(group_th_index.x * BLOCK_SIZE > m){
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
		

       __local float4 alm[BLOCK_SIZE * N_DIM_SIZE / VEC_DIM_M];
		__local float4 xlm[BLOCK_SIZE];
		barrier(CLK_LOCAL_MEM_FENCE);
		const int global_idx = block_index_x * BLOCK_SIZE + thread_index_x;
		const int global_idy = m_offset / VEC_DIM_M + group_th_index.x * 32 + thread_index_y;
		int g_index = (block_index_x * BLOCK_SIZE + thread_index_x * VEC_DIM_M) * b_vec_ld  + global_idy;
		int g_index16 = (block_index_x * BLOCK_SIZE + thread_index_x * VEC_DIM_M + 64) * b_vec_ld  + global_idy;
		for(int nn = 0;nn < VEC_DIM_M;nn++){
			
			bpd[nn * 2]      = alpha * bgm[g_index + nn * b_vec_ld];
			bpd[nn * 2 + 1]  = alpha * bgm[g_index + nn * b_vec_ld + 16];
	
			bpd[(nn + VEC_DIM_M) * 2]      = alpha * bgm[g_index16 + (nn) * b_vec_ld];
			bpd[(nn + VEC_DIM_M) * 2 + 1]  = alpha * bgm[g_index16 + (nn) * b_vec_ld + 16];
		}			
		barrier(CLK_LOCAL_MEM_FENCE);	
		
		for(int ki = (block_index_x + 1) * BLOCK_SIZE - VEC_DIM_M; ki >= block_index_x * BLOCK_SIZE ; ki -= VEC_DIM_M)
		{
			const int k_grid = ki / BLOCK_SIZE;
			const int local_index = K_DIM_SIZE - VEC_DIM_M - (ki) % K_DIM_SIZE; 
			if(local_index == 0){
				const int tmp_lid = lid % 4;
				const int lid_4 = lid / 4;
				int idk = ki - tmp_lid * VEC_DIM_M;
				int idn = block_index_x * BLOCK_SIZE + lid_4;
				int global_index = (idk + idn * a_ld + a_offset) / VEC_DIM_M;
				int l_index = lid_4 + (tmp_lid * 4) * BLOCK_SIZE;
				__private float4 tmp = agm[global_index];
				
				((float*)alm)[l_index] = tmp.x;
				l_index += BLOCK_SIZE;
				((float*)alm)[l_index] = tmp.y;
				l_index += BLOCK_SIZE;
				((float*)alm)[l_index] = tmp.z;
				l_index += BLOCK_SIZE;
				((float*)alm)[l_index] = tmp.w;
				
				tmp = agm[global_index + 16 * a_ld]; 
				l_index += 64;
				((float*)alm)[l_index] = tmp.w;
				l_index -= BLOCK_SIZE;
				((float*)alm)[l_index] = tmp.z;
				l_index -= BLOCK_SIZE;
				((float*)alm)[l_index] = tmp.y;
				l_index -= BLOCK_SIZE;
				((float*)alm)[l_index] = tmp.x;	
			}
			barrier(CLK_LOCAL_MEM_FENCE);
			
			const int k_index = (ki - block_index_x * BLOCK_SIZE);
			const int offset = (k_index) / 64;
			if(thread_index_x == k_index / VEC_DIM_M  || (thread_index_x + 16 == k_index / VEC_DIM_M)){
				for(int i = 0;i < 2;i++){
					if(offset == 0){
						if(i == 0){
							apd0 = bpd[1];
							apd1 = bpd[3];
							bpd0 = bpd[5];
							bpd1 = bpd[7];
						}else{
							apd0  = bpd[0];
							apd1  = bpd[2];
							bpd0  = bpd[4];
							bpd1  = bpd[6];
						}
						
					}else if(offset == 1){
						if(i == 0){
							apd0 = bpd[9];
							apd1 = bpd[11];
							bpd0 = bpd[13];
							bpd1 = bpd[15];
						}else{
							apd0  = bpd[8];
							apd1  = bpd[10];
							bpd0  = bpd[12];
							bpd1  = bpd[14];
						}
					}
					
					__private float4 xpd = alm[(local_index + 3) * 32 + thread_index_x + offset * 16];
					if(unit_diagonal == 1){
						xpd.w = 1.0f;
					}
					if(xpd.w != 0)
						bpd1 /= xpd.w;         
					bpd0 -= xpd.z * bpd1;
					apd1 -= xpd.y * bpd1;
					apd0 -= xpd.x * bpd1;

					xpd = alm[(local_index + 2) * 32 + thread_index_x + offset * 16];
					if(unit_diagonal == 1){
						xpd.z = 1.0f;
					}
					if(xpd.z != 0)
						bpd0 /= xpd.z;         
					apd1 -= xpd.y * bpd0;
					apd0 -= xpd.x * bpd0;

					xpd = alm[(local_index + 1) * 32 + thread_index_x + offset * 16];
					if(unit_diagonal == 1){
						xpd.y = 1.0f;
					}
					if(xpd.y != 0)
						apd1 /= xpd.y;         
					apd0 -= xpd.x * apd1;
					xpd = alm[(local_index) * 32 + thread_index_x + offset * 16];
					if(unit_diagonal == 1){
						xpd.x = 1.0f;
					}
					if(xpd.x != 0)
						apd0 /= xpd.x;

					xlm[thread_index_y + i * 16] = apd0;
					xlm[1 * 32 + thread_index_y + i * 16] = apd1;
					xlm[2 * 32 + thread_index_y + i * 16] = bpd0;
					xlm[3 * 32 + thread_index_y + i * 16] = bpd1;
					if(offset == 0){
						if(i == 1){
							bpd[0] = apd0;
							bpd[2] = apd1;
							bpd[4] = bpd0;
							bpd[6] = bpd1;
							
						}else{
							bpd[1] = apd0;
							bpd[3] = apd1;
							bpd[5] = bpd0;
							bpd[7] = bpd1;
						}
					}else if(offset == 1){
						if(i == 1){
							bpd[8]  = apd0;
							bpd[10] = apd1;
							bpd[12] = bpd0;
							bpd[14] = bpd1;
						}else{
							bpd[9]  = apd0;
							bpd[11] = apd1;
							bpd[13] = bpd0;
							bpd[15] = bpd1;
						}
					}
				}
			}
			barrier(CLK_LOCAL_MEM_FENCE);
			
			if((thread_index_x + 16) == (ki - k_grid * BLOCK_SIZE) / VEC_DIM_M)
			{		
				for(int kk = 0;kk < VEC_DIM_M;kk++){
					apd0 = alm[(local_index + kk) * 32 + thread_index_x];
					bpd0 = xlm[kk * 32 + thread_index_y];
					bpd1 = xlm[kk * 32 + thread_index_y + 16];

					bpd[1]  -= apd0.x * bpd0;
					bpd[0]  -= apd0.x * bpd1;
					bpd[3]  -= apd0.y * bpd0;
					bpd[2]  -= apd0.y * bpd1;
					bpd[5]  -= apd0.z * bpd0;
					bpd[4]  -= apd0.z * bpd1;
					bpd[7]  -= apd0.w * bpd0;
					bpd[6]  -= apd0.w * bpd1;
				}
			}
			barrier(CLK_LOCAL_MEM_FENCE);
			if((thread_index_x + 16) != (ki - k_grid * BLOCK_SIZE) / VEC_DIM_M)
			{
				if((thread_index_x + 16) < (ki - k_grid * BLOCK_SIZE) / VEC_DIM_M)
				{
					for(int kk = 0;kk < VEC_DIM_M;kk++){
						apd0 = alm[(local_index + kk) * 32 + thread_index_x + 16];
						bpd0 = xlm[kk * 32 + thread_index_y];
						bpd1 = xlm[kk * 32 + thread_index_y + 16];
		
						bpd[9]  -= apd0.x * bpd0;
						bpd[8]  -= apd0.x * bpd1;
						bpd[11] -= apd0.y * bpd0;
						bpd[10] -= apd0.y * bpd1;
						bpd[13] -= apd0.z * bpd0;
						bpd[12] -= apd0.z * bpd1;
						bpd[15] -= apd0.w * bpd0;
						bpd[14] -= apd0.w * bpd1;
						
					}
				}

				if((thread_index_x) <  (ki - k_grid * BLOCK_SIZE) / VEC_DIM_M)
				{
					for(int kk = 0;kk < VEC_DIM_M;kk++)
					{
						apd0  = alm[(local_index + kk) * 32 + thread_index_x];
						bpd0  = xlm[kk * 32 + thread_index_y];
						bpd1  = xlm[kk * 32 + thread_index_y + 16];
						bpd[1]  -= apd0.x * bpd0;
						bpd[0]  -= apd0.x * bpd1;
						bpd[3]  -= apd0.y * bpd0;
						bpd[2]  -= apd0.y * bpd1;
						bpd[5]  -= apd0.z * bpd0;
						bpd[4]  -= apd0.z * bpd1;
						bpd[7]  -= apd0.w * bpd0;
						bpd[6]  -= apd0.w * bpd1;
					}
				}
			}
			barrier(CLK_LOCAL_MEM_FENCE);
			
		}
		barrier(CLK_LOCAL_MEM_FENCE);
		
		for(int nn = 0;nn < VEC_DIM_M;nn++){
			int g_index = (block_index_x * BLOCK_SIZE + thread_index_x * VEC_DIM_M) * b_vec_ld  + global_idy;
			int r_index = nn * 2;
			bgm[g_index + nn * b_vec_ld]      = bpd[r_index];
			bgm[g_index + nn * b_vec_ld + 16] = bpd[r_index + 1];
			
			int g_index16 = (block_index_x * BLOCK_SIZE + thread_index_x * VEC_DIM_M + 64) * b_vec_ld  + global_idy;
			r_index = (nn + VEC_DIM_M) * 2;
			bgm[g_index16 + nn * b_vec_ld]      = bpd[r_index];
			bgm[g_index16 + nn * b_vec_ld + 16] = bpd[r_index + 1];
		}
		barrier(CLK_LOCAL_MEM_FENCE);
}


)"