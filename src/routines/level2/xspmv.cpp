
// =================================================================================================
// This file is part of the CLBlast project. The project is licensed under Apache Version 2.0. This
// project loosely follows the Google C++ styleguide and uses a tab-size of two spaces and a max-
// width of 100 characters per line.
//
// Author(s):
//   Cedric Nugteren <www.cedricnugteren.nl>
//
// This file implements the Xspmv class (see the header for information about the class).
//
// =================================================================================================

#include "routines/level2/xspmv.hpp"

#include <string>
#include <vector>

namespace clblast {
// =================================================================================================

// Constructor: forwards to base class constructor
template <typename T>
Xspmv<T>::Xspmv(Queue &queue, EventPointer event, const std::string &name):
    Xgemv<T>(queue, event, name) {
}

// =================================================================================================

// The main routine
template <typename T>
void Xspmv<T>::DoSpmv(const Layout layout, const Triangle triangle,
                      const size_t n,
                      const T alpha,
                      const Buffer<T> &ap_buffer, const size_t ap_offset,
                      const Buffer<T> &x_buffer, const size_t x_offset, const size_t x_inc,
                      const T beta,
                      const Buffer<T> &y_buffer, const size_t y_offset, const size_t y_inc) {

  // The data is either in the upper or lower triangle
  size_t is_upper = ((triangle == Triangle::kUpper && layout != Layout::kRowMajor) ||
                     (triangle == Triangle::kLower && layout == Layout::kRowMajor));

  // Make sure n dimension is larger than zero
  if (n == 0) { throw BLASError(StatusCode::kInvalidDimension); }

  // Test the matrix and the vector for validity
  TestMatrixAP(n, ap_buffer, ap_offset);
  TestVectorX(n, x_buffer, x_offset, x_inc);
  TestVectorY(n, y_buffer, y_offset, y_inc);

  // Computes whether or not the matrix has an alternative layout (row or
  // column-major).
  const auto a_altlayout = (layout == Layout::kRowMajor);

  if (n < 1792) {//1792
    const auto a_rotated = false ^ a_altlayout;
    size_t WGSX = 0, WGSY = 0;
    std::string kernel_name;
    std::vector<size_t> global, local;

    if (a_rotated == 0) {
      kernel_name = "XgemvCol";
      if (n <= 256) { 
        WGSX = 4; WGSY = 64;
      } else { 
        WGSX = 32; WGSY = 4;
      }
      global = std::vector<size_t>{CeilDiv(n, WGSX) * WGSX, WGSY};
      local = std::vector<size_t>{WGSX, WGSY};
    } else if (a_rotated == 1) {
      kernel_name = "XgemvRow";
      WGSX = 16; WGSY = 16;
      global = std::vector<size_t>{WGSX, CeilDiv(n, WGSY) * WGSY};
      local = std::vector<size_t>{WGSX, WGSY};
    }

    auto kernel = Kernel(program_, kernel_name);
    // Sets the kernel arguments
    kernel.SetArgument(0, static_cast<int>(n));
    kernel.SetArgument(1, static_cast<int>(n));
    kernel.SetArgument(2, GetRealArg(alpha));
    kernel.SetArgument(3, GetRealArg(beta));
    kernel.SetArgument(4, static_cast<int>(a_rotated));
    kernel.SetArgument(5, ap_buffer());
    kernel.SetArgument(6, static_cast<int>(ap_offset));
    kernel.SetArgument(7, static_cast<int>(n));
    kernel.SetArgument(8, x_buffer());
    kernel.SetArgument(9, static_cast<int>(x_offset));
    kernel.SetArgument(10, static_cast<int>(x_inc));
    kernel.SetArgument(11, y_buffer());
    kernel.SetArgument(12, static_cast<int>(y_offset));
    kernel.SetArgument(13, static_cast<int>(y_inc));
    kernel.SetArgument(14, static_cast<int>(0));
    kernel.SetArgument(15, static_cast<int>(is_upper));
    kernel.SetArgument(16, static_cast<int>(0)); 
    kernel.SetArgument(17, static_cast<int>(0));
    // Launches the kernel
    RunKernel(kernel, queue_, device_, global, local, event_);
  } else {
    // Set thread block size 64x4
    size_t WGSX = 0, WGSY = 0, BLSX = 0, BLSY = 0;
    WGSX = 64;
    WGSY = 4;
    BLSX = CeilDiv(n, WGSX) * WGSX;
    BLSY = WGSY;

    std::vector<size_t> global, local;
    global = std::vector<size_t>{BLSX, BLSY};
    local = std::vector<size_t>{WGSX, WGSY};

    // Allocate memory for partial result
    auto d_buffer = Buffer<T>(context_, CeilDiv(n, WGSX) * n);

    // Compute partial result
    std::string kernel_name;
    kernel_name = (is_upper) ? "XspmvL" : "XspmvU";
    auto kernel = Kernel(program_, kernel_name);
    // printf("%s\n", kernel_name.c_str());

    kernel.SetArgument(0, static_cast<int>(n));
    kernel.SetArgument(1, ap_buffer());
    kernel.SetArgument(2, static_cast<int>(ap_offset));
    kernel.SetArgument(3, static_cast<int>(n));
    kernel.SetArgument(4, x_buffer());
    kernel.SetArgument(5, static_cast<int>(x_offset));
    kernel.SetArgument(6, static_cast<int>(x_inc));
    kernel.SetArgument(7, d_buffer());
    kernel.SetArgument(8, static_cast<int>(a_altlayout));

    RunKernel(kernel, queue_, device_, global, local, event_);

    WGSX = 64;
    WGSY = 1;
    BLSX = CeilDiv(n, WGSX) * WGSX;
    BLSY = WGSY;
    global = std::vector<size_t>{BLSX, BLSY};
    local = std::vector<size_t>{WGSX, WGSY};

    // Partial result reduction
    kernel_name = (is_upper) ? "XspmvSumL" : "XspmvSumU";
    kernel = Kernel(program_, kernel_name);

    kernel.SetArgument(0, static_cast<int>(n));
    kernel.SetArgument(1, GetRealArg(alpha));
    kernel.SetArgument(2, static_cast<int>(n));
    kernel.SetArgument(3, GetRealArg(beta));
    kernel.SetArgument(4, y_buffer());
    kernel.SetArgument(5, static_cast<int>(y_offset));
    kernel.SetArgument(6, static_cast<int>(y_inc));
    kernel.SetArgument(7, d_buffer());

    RunKernel(kernel, queue_, device_, global, local, event_);
  }
}

// The Default implementation
template <typename T>
void Xspmv<T>::DoSpmvDefault(const Layout layout, const Triangle triangle,
                      const size_t n,
                      const T alpha,
                      const Buffer<T> &ap_buffer, const size_t ap_offset,
                      const Buffer<T> &x_buffer, const size_t x_offset, const size_t x_inc,
                      const T beta,
                      const Buffer<T> &y_buffer, const size_t y_offset, const size_t y_inc) {

  // The data is either in the upper or lower triangle
  size_t is_upper = ((triangle == Triangle::kUpper && layout != Layout::kRowMajor) ||
                     (triangle == Triangle::kLower && layout == Layout::kRowMajor));

  // Runs the generic matrix-vector multiplication, disabling the use of fast vectorized kernels.
  // The specific symmetric packed matrix-accesses are implemented in the kernel guarded by the
  // ROUTINE_SPMV define.
  bool fast_kernels = false;
  MatVec(layout, Transpose::kNo,
         n, n, alpha,
         ap_buffer, ap_offset, n,
         x_buffer, x_offset, x_inc, beta,
         y_buffer, y_offset, y_inc,
         fast_kernels, fast_kernels,
         is_upper, true, 0, 0);
}

// =================================================================================================

// Compiles the templated class
template class Xspmv<half>;
template class Xspmv<float>;
template class Xspmv<double>;

// =================================================================================================
} // namespace clblast
