R"(
#ifndef COPY_DIMX
  #define COPY_DIMX 8      // Local workgroup size in the first dimension (w)
#endif
#ifndef COPY_DIMY
  #define COPY_DIMY 8      // Local workgroup size in the second dimension (h)
#endif
#define KERNEL_W3 3
#define KERNEL_H3 3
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

      const int4 h_temp_value = (int4)(stride_h * h_id - pad_h);
      const int4 w_temp_value = (int4)(stride_w * w_id - pad_w);
      const int4 temp_index = (int4)(input_w * input_h * c_id);
      const int4 kernel_wh = (int4)(kernel_h * kernel_w);
      const int4 kernel_wh_1 = (int4)(kernel_wh -1);
      //const int patch_index = (int4)(w_id + output_w * h_id);
      const int4 output_wh = (int4)(output_w * output_h);
      const int4 kernel_wh_output_wh_c_id_patch_index = (int4)(c_id * output_wh * kernel_wh + w_id + output_w * h_id);
      const int4 flags = (int4)(kernel_flip ? 0: 1);
      const int4 dilation_h4 = (int4)(dilation_h);
      const int4 dilation_w4 = (int4)(dilation_w);
      const int4 im_offset4 = (int4)(im_offset);
      const int4 col_offset4 = (int4)(col_offset);
      const int4 input_w4 = (int4)(input_w);
      const int4 input_h4 = (int4)(input_h);
      const int4 kernel_w4 = (int4)(kernel_w);
      const int4 kernel_h4 = (int4)(kernel_h);
      const int4 ones4 = 1;
      real val;
      SetToZero(val);

      const int iter_num = ceil((real)kernel_w * kernel_h / 4);
      const int final_num = kernel_h * kernel_w % 4;
      int iter_i = 0;
      int4 temp_vec4 = 0;temp_vec4.y = 1; temp_vec4.z = 2; temp_vec4.w = 3;
      for( ;iter_i < iter_num; ++iter_i)
      {
          int4 start_index4 = iter_i * 4 + temp_vec4;
          int4 kh_id4 = start_index4 / kernel_w4;
          int4 kw_id4 = start_index4 % kernel_w4;
          const int4 w_kernel_mask4 = (int4)(kw_id4 >= (int4)kernel_w) + ones4;
          const int4 h_kernel_mask4 = (int4)(kh_id4 >= (int4)kernel_h) + ones4;

          int4 w_index4 = w_temp_value + kw_id4 * dilation_w4;
          int4 h_index4 = h_temp_value + kh_id4 * dilation_h4;

          int4 w_mask4 = (int4)(w_index4 >= (int4)input_w) + ones4;
          w_mask4 &= (int4)(w_index4 < (int4)0) + ones4;
          int4 h_mask4 = (int4)(h_index4 >= (int4)input_h) + ones4;
          h_mask4 &= (int4)(h_index4 < (int4)0) + ones4;

          const int4 mask4 = w_mask4 & h_mask4 & w_kernel_mask4 & h_kernel_mask4;

          int4 input_index4 = w_index4 + input_w4 * h_index4 + temp_index + im_offset4;
          input_index4 *= mask4;
          real4 val ;
          SetToZero(val);
          val.x = im_buffer[input_index4.x];
          val.y = im_buffer[input_index4.y];
          val.z = im_buffer[input_index4.z];
          val.w = im_buffer[input_index4.w];
          val *= convert_float4(mask4);

          const int4 kernel_index4 = flags * (kw_id4 + kernel_w4 * kh_id4) + (ones4 - flags) * (kernel_wh_1 - kw_id4 - kernel_w4 * kh_id4);
          int4 output_index4 = kernel_wh_output_wh_c_id_patch_index + kernel_index4 * output_wh + col_offset4;
          //const int4 output_mask4 = output_index4 >= (int4)(63) + ones4;

          output_index4 *= mask4;
          col_buffer[output_index4.x] = mask4.x * val.x + (1- mask4.x) * col_buffer[output_index4.x];
          col_buffer[output_index4.y] = mask4.y * val.y + (1- mask4.y) * col_buffer[output_index4.y];
          col_buffer[output_index4.z] = mask4.z * val.z + (1- mask4.z) * col_buffer[output_index4.z];
          col_buffer[output_index4.w] = mask4.w * val.w + (1- mask4.w) * col_buffer[output_index4.w];

      }
   }
}

// =================================================================================================

// Kernel flip version of the Xim2col kernel (for convolution)
__kernel __attribute__((reqd_work_group_size(COPY_DIMX, COPY_DIMY, 1)))
void Xim2colKernelFlip(const int input_h, const int input_w, const int channels,
                       const int output_h, const int output_w,
                       const int kernel_h, const int kernel_w,
                       const int pad_h, const int pad_w,
                       const int stride_h, const int stride_w,
                       const int dilation_h, const int dilation_w,
                       const __global real* restrict im_buffer, const int im_offset,
                       __global real* col_buffer, const int col_offset) {
  const bool kernel_flip = true;
  Xim2col(input_h, input_w, channels, output_h, output_w, kernel_h, kernel_w,
          pad_h, pad_w, stride_h, stride_w, dilation_h, dilation_w,
          kernel_flip,
          im_buffer, im_offset, col_buffer, col_offset);
}

// Normal version of the Xim2col kernel (for cross-correlation)
__kernel __attribute__((reqd_work_group_size(COPY_DIMX, COPY_DIMY, 1)))
void Xim2colKernelNormal(const int input_h, const int input_w, const int channels,
                         const int output_h, const int output_w,
                         const int kernel_h, const int kernel_w,
                         const int pad_h, const int pad_w,
                         const int stride_h, const int stride_w,
                         const int dilation_h, const int dilation_w,
                         const __global real* restrict im_buffer, const int im_offset,
                         __global real* col_buffer, const int col_offset) {
  const bool kernel_flip = false;
  Xim2col(input_h, input_w, channels, output_h, output_w, kernel_h, kernel_w,
          pad_h, pad_w, stride_h, stride_w, dilation_h, dilation_w,
          kernel_flip,
          im_buffer, im_offset, col_buffer, col_offset);
}
)"

