
// =================================================================================================
// This file is part of the CLBlast project. The project is licensed under
// Apache Version 2.0. This project loosely follows the Google C++ styleguide
// and uses a tab-size of two spaces and a max- width of 100 characters per
// line.
//
// Author(s):
//   Cedric Nugteren <www.cedricnugteren.nl>
//
// This file implements the Xsymv class (see the header for information about
// the class).
//
// =================================================================================================

#include "routines/level2/xsymv.hpp"

#include <iostream>
#include <string>
#include <vector>

#define ceilDiv(a, b) (((a) + (b)-1) / (b))

namespace clblast {
// =================================================================================================

// Constructor: forwards to base class constructor
template <typename T>
Xsymv<T>::Xsymv(Queue &queue, EventPointer event, const std::string &name)
    : Xgemv<T>(queue, event, name) {}

// =================================================================================================

// The main routine
template <typename T>
void Xsymv<T>::DoSymv(const Layout layout, const Triangle triangle,
                      const size_t n, const T alpha, const Buffer<T> &a_buffer,
                      const size_t a_offset, const size_t a_ld,
                      const Buffer<T> &x_buffer, const size_t x_offset,
                      const size_t x_inc, const T beta,
                      const Buffer<T> &y_buffer, const size_t y_offset,
                      const size_t y_inc) {
  // The data is either in the upper or lower triangle
  size_t is_upper =
      ((triangle == Triangle::kUpper && layout != Layout::kRowMajor) ||
       (triangle == Triangle::kLower && layout == Layout::kRowMajor));

  // Make sure n dimension is larger than zero
  if (n == 0) {
    throw BLASError(StatusCode::kInvalidDimension);
  }

  // Test the matrix and the vector for validity
  TestMatrixA(n, n, a_buffer, a_offset, a_ld);
  TestVectorX(n, x_buffer, x_offset, x_inc);
  TestVectorY(n, y_buffer, y_offset, y_inc);

  // Computes whether or not the matrix has an alternative layout (row or
  // column-major).
  const auto a_altlayout = (layout == Layout::kRowMajor);

  if (n < 1792) {
    const auto a_rotated = false ^ a_altlayout;
    size_t WGSX = 0, WGSY = 0;
    std::string kernel_name;
    std::vector<size_t> global, local;

    if (a_rotated == 0) {

      kernel_name = "XgemvCol";

      // Choose size
      if (n <= 256) {
        WGSX = 4;
        WGSY = 64;
      } else {
        WGSX = 32;
        WGSY = 4;
      }

      global = std::vector<size_t>{ceilDiv(n, WGSX) * WGSX, WGSY};
      local = std::vector<size_t>{WGSX, WGSY};
    }
    if (a_rotated == 1) {
      kernel_name = "XgemvRow";

      WGSX = 16;
      WGSY = 16;
      global = std::vector<size_t>{WGSX, ceilDiv(n, WGSY) * WGSY};
      local = std::vector<size_t>{WGSX, WGSY};
    }

    auto kernel = Kernel(program_, kernel_name);

    // Sets the kernel arguments
    kernel.SetArgument(0, static_cast<int>(n));
    kernel.SetArgument(1, static_cast<int>(n));
    kernel.SetArgument(2, GetRealArg(alpha));
    kernel.SetArgument(3, GetRealArg(beta));
    kernel.SetArgument(4, static_cast<int>(a_rotated));
    kernel.SetArgument(5, a_buffer());
    kernel.SetArgument(6, static_cast<int>(a_offset));
    kernel.SetArgument(7, static_cast<int>(a_ld));
    kernel.SetArgument(8, x_buffer());
    kernel.SetArgument(9, static_cast<int>(x_offset));
    kernel.SetArgument(10, static_cast<int>(x_inc));
    kernel.SetArgument(11, y_buffer());
    kernel.SetArgument(12, static_cast<int>(y_offset));
    kernel.SetArgument(13, static_cast<int>(y_inc));
    kernel.SetArgument(14, static_cast<int>(0));
    kernel.SetArgument(
        15, static_cast<int>(is_upper)); // extra parameter used for symm/herm
    kernel.SetArgument(16,
                       static_cast<int>(0)); // only used for banded matrices
    kernel.SetArgument(17,
                       static_cast<int>(0)); // only used for banded matrices

    // Launches the kernel
    RunKernel(kernel, queue_, device_, global, local, event_);
  } else {
    // Set thread block size 64x4
    size_t WGSX = 0, WGSY = 0, BLSX = 0, BLSY = 0;
    WGSX = 64;
    WGSY = 4;
    BLSX = ceilDiv(n, WGSX) * WGSX;
    BLSY = WGSY;

    std::vector<size_t> global, local;
    global = std::vector<size_t>{BLSX, BLSY};
    local = std::vector<size_t>{WGSX, WGSY};

    // Allocate memory for partial result
    auto d_buffer = Buffer<T>(context_, ceilDiv(n, WGSX) * a_ld);

    // Compute partial result
    std::string kernel_name;
    kernel_name = (is_upper) ? "XsymvL" : "XsymvU";
    auto kernel = Kernel(program_, kernel_name);

    kernel.SetArgument(0, static_cast<int>(n));
    kernel.SetArgument(1, a_buffer());
    kernel.SetArgument(2, static_cast<int>(a_offset));
    kernel.SetArgument(3, static_cast<int>(a_ld));
    kernel.SetArgument(4, x_buffer());
    kernel.SetArgument(5, static_cast<int>(x_offset));
    kernel.SetArgument(6, static_cast<int>(x_inc));
    kernel.SetArgument(7, d_buffer());
    kernel.SetArgument(8, static_cast<int>(a_altlayout));

    RunKernel(kernel, queue_, device_, global, local, event_);

    WGSX = 64;
    WGSY = 1;
    BLSX = ceilDiv(n, WGSX) * WGSX;
    BLSY = WGSY;
    global = std::vector<size_t>{BLSX, BLSY};
    local = std::vector<size_t>{WGSX, WGSY};

    // Partial result reduction
    kernel_name = (is_upper) ? "XsymvSumL" : "XsymvSumU";
    kernel = Kernel(program_, kernel_name);

    kernel.SetArgument(0, static_cast<int>(n));
    kernel.SetArgument(1, GetRealArg(alpha));
    kernel.SetArgument(2, static_cast<int>(a_offset));
    kernel.SetArgument(3, static_cast<int>(a_ld));
    kernel.SetArgument(4, GetRealArg(beta));
    kernel.SetArgument(5, y_buffer());
    kernel.SetArgument(6, static_cast<int>(y_offset));
    kernel.SetArgument(7, static_cast<int>(y_inc));
    kernel.SetArgument(8, d_buffer());

    RunKernel(kernel, queue_, device_, global, local, event_);
  }
}

// The Default implementation
template <typename T>
void Xsymv<T>::DoSymvDefault(const Layout layout, const Triangle triangle,
                             const size_t n, const T alpha,
                             const Buffer<T> &a_buffer, const size_t a_offset,
                             const size_t a_ld, const Buffer<T> &x_buffer,
                             const size_t x_offset, const size_t x_inc,
                             const T beta, const Buffer<T> &y_buffer,
                             const size_t y_offset, const size_t y_inc) {

  // The data is either in the upper or lower triangle
  size_t is_upper =
      ((triangle == Triangle::kUpper && layout != Layout::kRowMajor) ||
       (triangle == Triangle::kLower && layout == Layout::kRowMajor));

  // Runs the generic matrix-vector multiplication, disabling the use of fast
  // vectorized kernels. The specific symmetric matrix-accesses are implemented
  // in the kernel guarded by the ROUTINE_SYMV define.
  bool fast_kernels = false;
  MatVec(layout, Transpose::kNo, n, n, alpha, a_buffer, a_offset, a_ld,
         x_buffer, x_offset, x_inc, beta, y_buffer, y_offset, y_inc,
         fast_kernels, fast_kernels, is_upper, false, 0, 0);
}

// =================================================================================================

// Compiles the templated class
template class Xsymv<half>;
template class Xsymv<float>;
template class Xsymv<double>;

// =================================================================================================
} // namespace clblast
