R"(
#ifndef COPY_DIMX
  #define COPY_DIMX 8      // Local workgroup size in the first dimension (w)
#endif
#ifndef COPY_DIMY
  #define COPY_DIMY 8      // Local workgroup size in the second dimension (h)
#endif
#define BLOCK_DIMX 36
#define BLOCK_DIMY 32

INLINE_FUNC void Xim2col_8X8(const int input_h, const int input_w, const int channels,
                         const int output_h, const int output_w,
                         const int kernel_h, const int kernel_w,
                         const int pad_h, const int pad_w,
                         const int stride_h, const int stride_w,
                         const int dilation_h, const int dilation_w,
                         const bool kernel_flip,
                         const __global real* restrict im_buffer, const int im_offset,
                         __global real* col_buffer, const int col_offset,
                         __local real *local_image_data,
                         const int w_data_num_real, const int h_data_num_real,
                         const int w_data_num, const int h_data_num,
                         const int w_data_num_per_thread, const int h_data_num_per_thread,
                         const int w_data_num_per_block, const int h_data_num_per_block, const int padding_h,
                         const int padding_w, const int padding_h_real, const int padding_w_real, const int max_w,
                         const int max_h)
{

                //Thread IDs out_put_thread;
                const int w_id = get_global_id(0); // image width, max 'output_w'
                const int h_id = ((int)get_global_id(1)); // image height, max 'output_h'
                const int c_id = ((int)get_global_id(2)); // input channels
                
                const int group_id_x = get_group_id(0);
                const int group_id_y = get_group_id(1);
                const int group_id_z = get_group_id(2);

                const int w_block_offset_data_index = (w_data_num_real) * group_id_x - padding_w;
                const int h_block_offset_data_index = (h_data_num_real )* group_id_y - padding_h;

                const int temp_index = input_w * input_h * c_id;

                const int thread_x = get_global_id(0) % COPY_DIMX  ;
                const int thread_y = get_global_id(1) % COPY_DIMY  ;

                const int global_index_x = w_block_offset_data_index + thread_x * w_data_num_per_thread;
                const int global_index_y = h_block_offset_data_index + thread_y * h_data_num_per_thread;
                const int local_data_index_x = thread_x * w_data_num_per_thread;
                const int local_data_index_y = thread_y * h_data_num_per_thread;

                for(int i = 0;i < h_data_num_per_thread; ++i)
                {
                    const int global_index_y_i = (global_index_y + i);
                    const int local_data_index_y_i = (local_data_index_y  + i);
                    for(int j = 0;j < w_data_num_per_thread;++j)
                    {
                        const int global_index_x_j = global_index_x + j;
                        const int local_data_index_x_j = local_data_index_x + j;
                        const int global_index =  global_index_y_i * input_w + global_index_x_j + temp_index;
                        const int local_global_index = local_data_index_y_i * w_data_num_per_block + local_data_index_x_j;
                        if(global_index >= 0 && global_index_x_j >= 0 && global_index_y_i >= 0 &&
                            global_index_x_j < input_w && global_index_y_i < input_h)
                        {
                            local_image_data[local_global_index] = im_buffer[global_index];
                        }
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);

                const int h_temp_value = stride_h * (((int)get_global_id(1)) % COPY_DIMY) + padding_h_real;
                const int w_temp_value = stride_w * (((int)get_global_id(0)) % COPY_DIMX) + padding_w_real;
                const int kernel_wh = kernel_h * kernel_w;
                const int kernel_wh_1 = kernel_wh -1;
                const int output_wh = output_w * output_h;
                const int kernel_wh_output_wh_c_id_patch_index = c_id * output_wh * kernel_wh + w_id + output_w * h_id;
                const int flags = kernel_flip ? 0: 1;
                for (int kh_id = 0; kh_id < kernel_h; ++kh_id) { // kernel height
                   for (int kw_id = 0; kw_id < kernel_w; ++kw_id) { // kernel width
                            // Retrieves the input value
                            const int h_index = h_temp_value + kh_id * dilation_h ;
                            const int w_index = w_temp_value + kw_id * dilation_w ;

                            const int kernel_index = flags * (kw_id + kernel_w * kh_id) + (1 - flags) * (kernel_wh_1 - kw_id - kernel_w * kh_id);
                            const int output_index = kernel_wh_output_wh_c_id_patch_index + kernel_index * output_wh;
                            real val;SetToZero(val);
                            if (h_index >= padding_h_real &&
                                        h_index < max_h &&
                                        w_index >= padding_w_real&&
                                        w_index < max_w)
                            {
                                  val = local_image_data[h_index * w_data_num_per_block +  w_index];

                            }

                            if(c_id < channels && h_id < output_h && w_id < output_w)
                            {
                                  col_buffer[output_index + col_offset] = val;
                            }
                    }
                }


}
INLINE_FUNC void Xim2col_32X32(const int input_h, const int input_w, const int channels,
                         const int output_h, const int output_w,
                         const int kernel_h, const int kernel_w,
                         const int pad_h, const int pad_w,
                         const int stride_h, const int stride_w,
                         const int dilation_h, const int dilation_w,
                         const bool kernel_flip,
                         const __global real* restrict im_buffer, const int im_offset,
                         __global real* col_buffer, const int col_offset,
                         __local real local_image_data[BLOCK_DIMY][BLOCK_DIMX],
                         const int w_data_num_real, const int h_data_num_real,
                         const int w_data_num, const int h_data_num,
                         const int w_data_num_per_thread, const int h_data_num_per_thread,
                         const int w_data_num_per_block, const int h_data_num_per_block, const int padding_h,
                         const int padding_w, const int padding_h_real, const int padding_w_real, const int max_w,
                         const int max_h)
{

                //Thread IDs out_put_thread;
                const int w_id = get_global_id(0); // image width, max 'output_w'
                const int h_id = ((int)get_global_id(1)); // image height, max 'output_h'
                const int c_id = ((int)get_global_id(2)); // input channels

                const int group_id_x = get_group_id(0);
                const int group_id_y = get_group_id(1);


                const int w_block_offset_data_index = (w_data_num_real) * group_id_x - padding_w;
                const int h_block_offset_data_index = (h_data_num_real )* group_id_y - padding_h;

                const int temp_index = input_w * input_h * c_id;

                const int thread_x = get_global_id(0) % COPY_DIMX  ;
                const int thread_y = get_global_id(1) % COPY_DIMY  ;

                const int global_index_x = w_block_offset_data_index + thread_x * w_data_num_per_thread;
                const int global_index_y = h_block_offset_data_index + thread_y * h_data_num_per_thread;
                const int local_data_index_x = thread_x * w_data_num_per_thread;
                const int local_data_index_y = thread_y * h_data_num_per_thread;

                for(int i = 0;i < h_data_num_per_thread; ++i)
                {
                        const int global_index = (global_index_y + i) * input_w + global_index_x + temp_index;
                        const int local_global_index = (local_data_index_y  + i) * w_data_num_per_block + local_data_index_x;
                        const int local_pad_global_index_x = local_global_index % BLOCK_DIMX;
                        const int local_pad_global_index_y = local_global_index / BLOCK_DIMX;
                        //const int local_pad_global_index = local_pad_global_index_y * (w_data_num_per_block + w_data_num_per_thread)
                                //+ local_pad_global_index_x;
                        __local real *local_data_ptr = &local_image_data[local_pad_global_index_y][local_pad_global_index_x];
                        real4 temp_data4 = 0;
                        if(global_index >= 0 && global_index_x >= 0 && global_index_y >= 0 &&
                            global_index_x < input_w && global_index_y < input_h )
                        {
                            temp_data4 = vload4(0, &im_buffer[global_index]);
                        }
                        vstore4(temp_data4, 0 , local_data_ptr);
                }
                barrier(CLK_LOCAL_MEM_FENCE);

                const int h_temp_value = stride_h * (((int)get_global_id(1)) % COPY_DIMY) + padding_h_real;
                const int w_temp_value = stride_w * (((int)get_global_id(0)) % COPY_DIMX) + padding_w_real;
                const int kernel_wh = kernel_h * kernel_w;
                const int kernel_wh_1 = kernel_wh -1;
                const int output_wh = output_w * output_h;
                const int kernel_wh_output_wh_c_id_patch_index = c_id * output_wh * kernel_wh + w_id + output_w * h_id;
                const int flags = kernel_flip ? 0: 1;
                for (int kh_id = 0; kh_id < kernel_h; ++kh_id) { // kernel height
                   for (int kw_id = 0; kw_id < kernel_w; ++kw_id) { // kernel width
                            // Retrieves the input value
                            const int h_index = h_temp_value + kh_id * dilation_h ;
                            const int w_index = w_temp_value + kw_id * dilation_w ;

                            const int local_kernel_global_index = h_index * w_data_num_per_block + w_index;
                            const int local_kernel_pad_index_x = local_kernel_global_index % BLOCK_DIMX;
                            const int local_kernel_pad_index_y = local_kernel_global_index / BLOCK_DIMX;
                            
                            const int kernel_index = flags * (kw_id + kernel_w * kh_id) + (1 - flags) * (kernel_wh_1 - kw_id - kernel_w * kh_id);
                            const int output_index = kernel_wh_output_wh_c_id_patch_index + kernel_index * output_wh;
                            real val;SetToZero(val);
                            if (h_index >= padding_h_real &&
                                        h_index < max_h &&
                                        w_index >= padding_w_real&&
                                        w_index < max_w)
                            {
                                  val = local_image_data[local_kernel_pad_index_y][local_kernel_pad_index_x];
                            }
                            
                            if(c_id < channels && h_id < output_h && w_id < output_w)
                            {
                                  col_buffer[output_index + col_offset] = val;
                            }
                    }
                }
}
__kernel __attribute__((reqd_work_group_size(COPY_DIMX, COPY_DIMY, 1)))
void Xim2colKernelNormal_32X32(const int nkernel_flip_flag, const int input_h, const int input_w, const int channels,
                         const int output_h, const int output_w,
                         const int kernel_h, const int kernel_w,
                         const int pad_h, const int pad_w,
                         const int stride_h, const int stride_w,
                         const int dilation_h, const int dilation_w,
                         const __global real* restrict im_buffer, const int im_offset,
                         __global real* col_buffer, const int col_offset,
                         const int w_data_num_real, const int h_data_num_real,
                         const int w_data_num, const int h_data_num,
                         const int w_data_num_per_thread, const int h_data_num_per_thread,
                         const int w_data_num_per_block, const int h_data_num_per_block,
                         const int padding_h,const int padding_w, const int padding_h_real, const int padding_w_real,
                         const int max_w, const int max_h) {
        const bool kernel_flip = nkernel_flip_flag == 1;
        local real local_image_data[BLOCK_DIMY][BLOCK_DIMX];
        Xim2col_32X32(input_h, input_w, channels, output_h, output_w, kernel_h, kernel_w,
                pad_h, pad_w, stride_h, stride_w, dilation_h, dilation_w,
                kernel_flip,
                im_buffer, im_offset, col_buffer, col_offset, local_image_data,
                w_data_num_real,h_data_num_real,w_data_num, h_data_num,
                w_data_num_per_thread, h_data_num_per_thread,w_data_num_per_block,h_data_num_per_block,padding_h,
                padding_w, padding_h_real, padding_w_real,max_w, max_h);
}

__kernel __attribute__((reqd_work_group_size(COPY_DIMX, COPY_DIMY, 1)))
void Xim2colKernelNormal_8X8(const int nkernel_flip_flag,  const int input_h, const int input_w, const int channels,
                         const int output_h, const int output_w,
                         const int kernel_h, const int kernel_w,
                         const int pad_h, const int pad_w,
                         const int stride_h, const int stride_w,
                         const int dilation_h, const int dilation_w,
                         const __global real* restrict im_buffer, const int im_offset,
                         __global real* col_buffer, const int col_offset,
                         const int w_data_num_real, const int h_data_num_real,
                         const int w_data_num, const int h_data_num,
                         const int w_data_num_per_thread, const int h_data_num_per_thread,
                         const int w_data_num_per_block, const int h_data_num_per_block, __local real *local_image_data,
                         const int padding_h,const int padding_w, const int padding_h_real, const int padding_w_real,
                                                  const int max_w, const int max_h) {
        const bool kernel_flip = nkernel_flip_flag == 1;
        Xim2col_8X8(input_h, input_w, channels, output_h, output_w, kernel_h, kernel_w,
                pad_h, pad_w, stride_h, stride_w, dilation_h, dilation_w,
                kernel_flip,
                im_buffer, im_offset, col_buffer, col_offset, local_image_data,
                w_data_num_real,h_data_num_real,w_data_num, h_data_num,
                w_data_num_per_thread, h_data_num_per_thread,w_data_num_per_block,h_data_num_per_block,
                padding_h,padding_w, padding_h_real, padding_w_real,max_w, max_h);
}

INLINE_FUNC void Xim2col(const int input_h, const int input_w, const int channels,
                         const int output_h, const int output_w,
                         const int kernel_h, const int kernel_w,
                         const int pad_h, const int pad_w,
                         const int stride_h, const int stride_w,
                         const int dilation_h, const int dilation_w,
                         const bool kernel_flip,
                         const __global real* restrict im_buffer, const int im_offset,
                         __global real* col_buffer, const int col_offset) {

  // Thread IDs
  const int w_id = get_global_id(0); // image width, max 'output_w'
  const int h_id = ((int)get_global_id(1)) % output_h; // image height, max 'output_h'
  const int c_id = ((int)get_global_id(1)) / output_h; // input channels
  const int group_id_x = get_group_id(0);
  const int group_id_y = get_group_id(1);
  if (h_id < output_h && w_id < output_w && c_id < channels) {

    for (int kh_id = 0; kh_id < kernel_h; ++kh_id) { // kernel height
      for (int kw_id = 0; kw_id < kernel_w; ++kw_id) { // kernel width

        // Retrieves the input value
        const int h_index = -pad_h + kh_id * dilation_h + stride_h * h_id;
        const int w_index = -pad_w + kw_id * dilation_w + stride_w * w_id;

        real val;
        int input_index;
        if (h_index >= 0 && h_index < input_h &&
            w_index >= 0 && w_index < input_w) {
          input_index = w_index + input_w * (h_index + input_h * c_id);
          val = im_buffer[input_index + im_offset];

        }
        else {
          SetToZero(val);
        }

        // Sets the output value
        const int kernel_index = (kernel_flip)
                               ? (kernel_h * kernel_w - kw_id - kernel_w * kh_id - 1) : (kw_id + kernel_w * kh_id);
        const int patch_index = w_id + output_w * h_id;
        const int output_index = patch_index + kernel_index * output_w * output_h +
                                  c_id * output_w * output_h * kernel_h * kernel_w;

          //if(w_id < input_w && h_id < input_h && c_id < channels )
                  {
                       //printf("kw_id: %d, kh_id: %d, w_id: %d, h_id: %d, c_id: %d,h_index: %d, w_index: %d, input_index: %f, output_index: %d\n",
                               //kw_id, kh_id, w_id, h_id, c_id, h_index, w_index, val, output_index);
                 }
        col_buffer[output_index + col_offset] = val;
      }
    }
  }
}

// Normal version of the Xim2col kernel (for cross-correlation)
__kernel __attribute__((reqd_work_group_size(COPY_DIMX, COPY_DIMY, 1)))
void Xim2colKernelNormal(const int nkernel_flip_flag,  const int input_h, const int input_w, const int channels,
                         const int output_h, const int output_w,
                         const int kernel_h, const int kernel_w,
                         const int pad_h, const int pad_w,
                         const int stride_h, const int stride_w,
                         const int dilation_h, const int dilation_w,
                         const __global real* restrict im_buffer, const int im_offset,
                         __global real* col_buffer, const int col_offset) {
    bool kernel_flip = nkernel_flip_flag == 1;
    Xim2col(input_h, input_w, channels, output_h, output_w, kernel_h, kernel_w,
          pad_h, pad_w, stride_h, stride_w, dilation_h, dilation_w,
          kernel_flip,
          im_buffer, im_offset, col_buffer, col_offset);
}
)"

