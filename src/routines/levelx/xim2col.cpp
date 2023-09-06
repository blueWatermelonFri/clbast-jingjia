
// =================================================================================================
// This file is part of the CLBlast project. The project is licensed under Apache Version 2.0. This
// project loosely follows the Google C++ styleguide and uses a tab-size of two spaces and a max-
// width of 100 characters per line.
//
// Author(s):
//   Cedric Nugteren <www.cedricnugteren.nl>
//
// This file implements the Xim2col class (see the header for information about the class).
//
// =================================================================================================

#include "routines/levelx/xim2col.hpp"

#include <string>
#include <vector>
//#define _IM2COL_OPT
#ifdef _IM2COL_OPT
#define _IM2COL_OPT_SIMD
#ifdef _IM2COL_OPT_SIMD
#else
#define _IM2COL_OPT_LOCAL_MEM
#endif
#endif
namespace clblast {
// =================================================================================================

// Constructor: forwards to base class constructor
template <typename T>
Xim2col<T>::Xim2col(Queue &queue, EventPointer event, const std::string &name):
    Routine(queue, event, name, {"Copy"}, PrecisionValue<T>(), {}, {
#ifdef _IM2COL_OPT
#include "../../kernels/levelx/im2col_local_mem.cl"
#include "../../kernels/levelx/im2col_simd.cl"
#else
#include "../../kernels/levelx/im2col.opencl"
#endif
              }) {
}

// =================================================================================================

// The main routine
template <typename T>
void Xim2col<T>::DoIm2col(const KernelMode kernel_mode,
                          const size_t channels, const size_t height, const size_t width,
                          const size_t kernel_h, const size_t kernel_w, const size_t pad_h,
                          const size_t pad_w, const size_t stride_h, const size_t stride_w,
                          const size_t dilation_h, const size_t dilation_w,
                          const Buffer<T> &im_buffer, const size_t im_offset,
                          const Buffer<T> &col_buffer, const size_t col_offset) {
#ifdef _IM2COL_OPT
#ifndef _IM2COL_OPT_SIMD
  bool bFlipMode = kernel_mode == KernelMode::kConvolution;
  // Makes sure all dimensions are larger than zero
        if ((channels == 0) || (height == 0) || (width == 0)) { throw BLASError(StatusCode::kInvalidDimension); }

  // Sets the height and width of the 'col' result
  const auto size_h = height + 2 * pad_h;
  const auto padding_h = dilation_h * (kernel_h - 1) + 1;
        const auto col_h = (size_h >= padding_h) ? (size_h - padding_h) / stride_h + 1 : 1;
  const auto size_w = width + 2 * pad_w;
  const auto padding_w = dilation_w * (kernel_w - 1) + 1;
        const auto col_w = (size_w >= padding_w) ? (size_w - padding_w) / stride_w + 1 : 1;

        std::string kernel_name ;//= bFlipMode ? "Xim2colKernelFlip" : "Xim2colKernelNormal";
        const int w_repeate_num = kernel_w + (kernel_w - 1)*(dilation_w - 1) - stride_w;
        const int h_repeate_num  = kernel_h + (kernel_h - 1)*(dilation_h - 1) - stride_h;
        const int w_data_num_real = (kernel_w + (kernel_w - 1)*(dilation_w - 1) - w_repeate_num) * db_["COPY_DIMX"] ;
        const int h_data_num_real  = (kernel_h + (kernel_h - 1)*(dilation_h - 1)- h_repeate_num) * db_["COPY_DIMY"] ;
        const int w_data_num = ceil((float)(w_data_num_real + w_repeate_num) / db_["COPY_DIMX"]) * db_["COPY_DIMX"];
        const int h_data_num = ceil((float)(h_data_num_real + h_repeate_num) / db_["COPY_DIMY"]) * db_["COPY_DIMY"] ;
  int w_data_num_per_thread = ceil((float)w_data_num / db_["COPY_DIMX"]);
        //w_data_num_per_thread = ceil((float)w_data_num_per_thread / 4) * 4;
  int h_data_num_per_thread = ceil((float)h_data_num / db_["COPY_DIMY"]);
        //h_data_num_per_thread = ceil((float)h_data_num_per_thread / 4) * 4;
        const size_t w_data_num_per_block = db_["COPY_DIMX"] * ceil((float)w_data_num / db_["COPY_DIMX"]);
        const size_t h_data_num_per_block = db_["COPY_DIMY"] * ceil((float)h_data_num / db_["COPY_DIMY"]);
        const int kernel_padding_h = ceil((float)pad_h / h_data_num_per_thread) * h_data_num_per_thread ;
        const int kernel_padding_w = ceil((float)pad_w / w_data_num_per_thread) * w_data_num_per_thread ;
  const int padding_h_real = kernel_padding_h - pad_h;
  const int padding_w_real = kernel_padding_w - pad_w;
        const int max_w = w_data_num_per_block >= width ? (width + kernel_padding_w): (w_data_num_per_block + kernel_padding_w);
        const int max_h = h_data_num_per_block >= height ? (height + kernel_padding_h): (h_data_num_per_block + kernel_padding_h);
  LocalMemoryConfigMode configMode;
        if(w_data_num_per_thread == 4 && height > db_["COPY_DIMY"] && width > db_["COPY_DIMX"])
        {
    kernel_name = "Xim2colKernelNormal_32X32";
    configMode = LocalMemoryConfigMode::k32X32;
        }
        else if(height <= db_["COPY_DIMY"] || width <= db_["COPY_DIMX"])
        {
    w_data_num_per_thread = 1;
    kernel_name = "Xim2colKernelNormal_8X8";
    configMode = LocalMemoryConfigMode::k32X32;
        }
        else
        {
    kernel_name = "Xim2colKernelNormal";
    configMode = LocalMemoryConfigMode::kNorMal;
  }
  // Retrieves the kernel from the compiled binary
  auto kernel = Kernel(program_, kernel_name);

  // Sets the kernel arguments
  kernel.SetArgument(0, static_cast<int>(bFlipMode));
  kernel.SetArgument(1, static_cast<int>(height));
  kernel.SetArgument(2, static_cast<int>(width));
  kernel.SetArgument(3, static_cast<int>(channels));
  kernel.SetArgument(4, static_cast<int>(col_h));
  kernel.SetArgument(5, static_cast<int>(col_w));
  kernel.SetArgument(6, static_cast<int>(kernel_h));
  kernel.SetArgument(7, static_cast<int>(kernel_w));
  kernel.SetArgument(8, static_cast<int>(pad_h));
  kernel.SetArgument(9, static_cast<int>(pad_w));
  kernel.SetArgument(10, static_cast<int>(stride_h));
  kernel.SetArgument(11, static_cast<int>(stride_w));
  kernel.SetArgument(12, static_cast<int>(dilation_h));
  kernel.SetArgument(13, static_cast<int>(dilation_w));
  kernel.SetArgument(14, im_buffer());
  kernel.SetArgument(15, static_cast<int>(im_offset));
  kernel.SetArgument(16, col_buffer());
  kernel.SetArgument(17, static_cast<int>(col_offset));
        if(configMode != LocalMemoryConfigMode::kNorMal)
        {
    kernel.SetArgument(18, static_cast<int>(w_data_num_real));
    kernel.SetArgument(19, static_cast<int>(h_data_num_real));
    kernel.SetArgument(20, static_cast<int>(w_data_num));
    kernel.SetArgument(21, static_cast<int>(h_data_num));
    kernel.SetArgument(22, static_cast<int>(w_data_num_per_thread));
    kernel.SetArgument(23, static_cast<int>(h_data_num_per_thread));
    kernel.SetArgument(24, static_cast<int>(w_data_num_per_block));
    kernel.SetArgument(25, static_cast<int>(h_data_num_per_block));
    kernel.SetArgument(26, static_cast<int>(kernel_padding_h));
    kernel.SetArgument(27, static_cast<int>(kernel_padding_w));
    kernel.SetArgument(28, static_cast<int>(padding_h_real));
    kernel.SetArgument(29, static_cast<int>(padding_w_real));
    kernel.SetArgument(30, static_cast<int>(max_w));
    kernel.SetArgument(31, static_cast<int>(max_h));
    const auto global_x = Ceil(col_w, w_data_num_per_block);
    const auto global_y = Ceil(col_h, h_data_num_per_block);
    const auto global = std::vector<size_t>{global_x, global_y, channels};
            const auto local = std::vector<size_t>{db_["COPY_DIMX"], db_["COPY_DIMY"],1};
    RunKernel(kernel, queue_, device_, global, local, event_);

        }
        else
        {
    const auto w_ceiled = Ceil(col_w, db_["COPY_DIMX"]);
    const auto h_ceiled = Ceil(col_h, db_["COPY_DIMY"]);
    const auto global = std::vector<size_t>{w_ceiled, h_ceiled * channels};
    const auto local = std::vector<size_t>{db_["COPY_DIMX"], db_["COPY_DIMY"]};
    RunKernel(kernel, queue_, device_, global, local, event_);
  }
#else
  // Flip the output along kernel_h and kernel_w, or not.
        const auto kernel_name = (kernel_mode == KernelMode::kConvolution) ? "Xim2colKernelFlip" : "Xim2colKernelNormal";

  // Makes sure all dimensions are larger than zero
        if ((channels == 0) || (height == 0) || (width == 0)) { throw BLASError(StatusCode::kInvalidDimension); }

  // Sets the height and width of the 'col' result
  const auto size_h = height + 2 * pad_h;
  const auto padding_h = dilation_h * (kernel_h - 1) + 1;
        const auto col_h = (size_h >= padding_h) ? (size_h - padding_h) / stride_h + 1 : 1;
  const auto size_w = width + 2 * pad_w;
  const auto padding_w = dilation_w * (kernel_w - 1) + 1;
        const auto col_w = (size_w >= padding_w) ? (size_w - padding_w) / stride_w + 1 : 1;

  // Retrieves the kernel from the compiled binary
  auto kernel = Kernel(program_, kernel_name);

  // Sets the kernel arguments
  kernel.SetArgument(0, static_cast<int>(height));
  kernel.SetArgument(1, static_cast<int>(width));
  kernel.SetArgument(2, static_cast<int>(channels));
  kernel.SetArgument(3, static_cast<int>(col_h));
  kernel.SetArgument(4, static_cast<int>(col_w));
  kernel.SetArgument(5, static_cast<int>(kernel_h));
  kernel.SetArgument(6, static_cast<int>(kernel_w));
  kernel.SetArgument(7, static_cast<int>(pad_h));
  kernel.SetArgument(8, static_cast<int>(pad_w));
  kernel.SetArgument(9, static_cast<int>(stride_h));
  kernel.SetArgument(10, static_cast<int>(stride_w));
  kernel.SetArgument(11, static_cast<int>(dilation_h));
  kernel.SetArgument(12, static_cast<int>(dilation_w));
  kernel.SetArgument(13, im_buffer());
  kernel.SetArgument(14, static_cast<int>(im_offset));
  kernel.SetArgument(15, col_buffer());
  kernel.SetArgument(16, static_cast<int>(col_offset));

  // Launches the kernel
  const auto w_ceiled = Ceil(col_w, db_["COPY_DIMX"]);
  const auto h_ceiled = Ceil(col_h, db_["COPY_DIMY"]);
  const auto global = std::vector<size_t>{w_ceiled, h_ceiled * channels};
  const auto local = std::vector<size_t>{db_["COPY_DIMX"], db_["COPY_DIMY"]};
  RunKernel(kernel, queue_, device_, global, local, event_);
#endif
#else
  // Flip the output along kernel_h and kernel_w, or not.
  const auto kernel_name = (kernel_mode == KernelMode::kConvolution) ? "Xim2colKernelFlip" : "Xim2colKernelNormal";

  // Makes sure all dimensions are larger than zero
  if ((channels == 0) || (height == 0) || (width == 0)) { throw BLASError(StatusCode::kInvalidDimension); }

  // Sets the height and width of the 'col' result
  const auto size_h = height + 2 * pad_h;
  const auto padding_h = dilation_h * (kernel_h - 1) + 1;
  const auto col_h = (size_h >= padding_h) ? (size_h - padding_h) / stride_h + 1 : 1;
  const auto size_w = width + 2 * pad_w;
  const auto padding_w = dilation_w * (kernel_w - 1) + 1;
  const auto col_w = (size_w >= padding_w) ? (size_w - padding_w) / stride_w + 1 : 1;

  // Retrieves the kernel from the compiled binary
  auto kernel = Kernel(program_, kernel_name);

  // Sets the kernel arguments
  kernel.SetArgument(0, static_cast<int>(height));
  kernel.SetArgument(1, static_cast<int>(width));
  kernel.SetArgument(2, static_cast<int>(channels));
  kernel.SetArgument(3, static_cast<int>(col_h));
  kernel.SetArgument(4, static_cast<int>(col_w));
  kernel.SetArgument(5, static_cast<int>(kernel_h));
  kernel.SetArgument(6, static_cast<int>(kernel_w));
  kernel.SetArgument(7, static_cast<int>(pad_h));
  kernel.SetArgument(8, static_cast<int>(pad_w));
  kernel.SetArgument(9, static_cast<int>(stride_h));
  kernel.SetArgument(10, static_cast<int>(stride_w));
  kernel.SetArgument(11, static_cast<int>(dilation_h));
  kernel.SetArgument(12, static_cast<int>(dilation_w));
  kernel.SetArgument(13, im_buffer());
  kernel.SetArgument(14, static_cast<int>(im_offset));
  kernel.SetArgument(15, col_buffer());
  kernel.SetArgument(16, static_cast<int>(col_offset));

  // Launches the kernel
  const auto w_ceiled = Ceil(col_w, db_["COPY_DIMX"]);
  const auto h_ceiled = Ceil(col_h, db_["COPY_DIMY"]);
  const auto global = std::vector<size_t>{w_ceiled, h_ceiled * channels};
  const auto local = std::vector<size_t>{db_["COPY_DIMX"], db_["COPY_DIMY"]};
  RunKernel(kernel, queue_, device_, global, local, event_);
#endif
}

template <typename T>
void Xim2col<T>::DoIm2colWithPad(
    const KernelMode kernel_mode, const size_t channels, const size_t height,
    const size_t width, const size_t kernel_h, const size_t kernel_w,
    const size_t pad_h, const size_t pad_w, const size_t stride_h,
    const size_t stride_w, const size_t dilation_h, const size_t dilation_w,
    const Buffer<T> &im_buffer, const size_t im_offset,
    const Buffer<T> &col_buffer, const size_t col_offset, const size_t col_pad,
    const size_t patch_pad) {
  // Flip the output along kernel_h and kernel_w, or not.
  const auto kernel_name = (kernel_mode == KernelMode::kConvolution)
                               ? "Xim2colKernelFlipPad"
                               : "Xim2colKernelNormalPad";

  // Makes sure all dimensions are larger than zero
  if ((channels == 0) || (height == 0) || (width == 0)) {
    throw BLASError(StatusCode::kInvalidDimension);
  }

  // Sets the height and width of the 'col' result
  const auto size_h = height + 2 * pad_h;
  const auto padding_h = dilation_h * (kernel_h - 1) + 1;
  const auto col_h =
      (size_h >= padding_h) ? (size_h - padding_h) / stride_h + 1 : 1;
  const auto size_w = width + 2 * pad_w;
  const auto padding_w = dilation_w * (kernel_w - 1) + 1;
  const auto col_w =
      (size_w >= padding_w) ? (size_w - padding_w) / stride_w + 1 : 1;

  const auto patch_size_ori = kernel_h * kernel_w * channels;
  const size_t pad_line = patch_pad - patch_size_ori;
  auto zero_event = Event();
  if (pad_line != 0) {
    auto kernel0 = Kernel(program_, "Xim2colFillZero");
    auto pad_offset = col_offset + patch_size_ori * col_pad;
    kernel0.SetArgument(0, static_cast<int>(pad_offset));
    kernel0.SetArgument(1, static_cast<int>(col_h));
    kernel0.SetArgument(2, static_cast<int>(col_w));
    kernel0.SetArgument(3, static_cast<int>(col_pad));
    kernel0.SetArgument(4, static_cast<int>(pad_line));
    kernel0.SetArgument(5, col_buffer());

    const auto w_ceiled = Ceil(col_w, db_["COPY_DIMX"]);
    const auto h_ceiled = Ceil(col_h, db_["COPY_DIMY"]);
    const auto global = std::vector<size_t>{w_ceiled, h_ceiled * pad_line};
    const auto local = std::vector<size_t>{db_["COPY_DIMX"], db_["COPY_DIMY"]};
    RunKernel(kernel0, queue_, device_, global, local, zero_event.pointer());
  }

  // Retrieves the kernel from the compiled binary
  auto kernel = Kernel(program_, kernel_name);
  // Sets the kernel arguments
  kernel.SetArgument(0, static_cast<int>(height));
  kernel.SetArgument(1, static_cast<int>(width));
  kernel.SetArgument(2, static_cast<int>(channels));
  kernel.SetArgument(3, static_cast<int>(col_h));
  kernel.SetArgument(4, static_cast<int>(col_w));
  kernel.SetArgument(5, static_cast<int>(kernel_h));
  kernel.SetArgument(6, static_cast<int>(kernel_w));
  kernel.SetArgument(7, static_cast<int>(pad_h));
  kernel.SetArgument(8, static_cast<int>(pad_w));
  kernel.SetArgument(9, static_cast<int>(stride_h));
  kernel.SetArgument(10, static_cast<int>(stride_w));
  kernel.SetArgument(11, static_cast<int>(dilation_h));
  kernel.SetArgument(12, static_cast<int>(dilation_w));
  kernel.SetArgument(13, im_buffer());
  kernel.SetArgument(14, static_cast<int>(im_offset));
  kernel.SetArgument(15, col_buffer());
  kernel.SetArgument(16, static_cast<int>(col_offset));
  kernel.SetArgument(17, static_cast<int>(col_pad));

  // Launches the kernel
  const auto w_ceiled = Ceil(col_w, db_["COPY_DIMX"]);
  const auto h_ceiled = Ceil(col_h, db_["COPY_DIMY"]);
  const auto global = std::vector<size_t>{w_ceiled, h_ceiled * channels};
  const auto local = std::vector<size_t>{db_["COPY_DIMX"], db_["COPY_DIMY"]};
  RunKernel(kernel, queue_, device_, global, local, event_);
  if (pad_line != 0) zero_event.WaitForCompletion();
}

// =================================================================================================

// Compiles the templated class
template class Xim2col<half>;
template class Xim2col<float>;
template class Xim2col<double>;
template class Xim2col<float2>;
template class Xim2col<double2>;

// =================================================================================================
} // namespace clblast
