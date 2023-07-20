
// =================================================================================================
// This file is part of the CLBlast project. The project is licensed under Apache Version 2.0. This
// project loosely follows the Google C++ styleguide and uses a tab-size of two spaces and a max-
// width of 100 characters per line.
//
// Author(s):
//   Cedric Nugteren <www.cedricnugteren.nl>
//
// This file implements the Xsymv class (see the header for information about the class).
//
// =================================================================================================

#include "routines/level2/xsymv.hpp"

#include <string>
#include <vector>

#define ceilDiv(a, b) (((a) + (b) - 1) / (b))

namespace clblast {
// =================================================================================================

// Constructor: forwards to base class constructor
template <typename T>
Xsymv<T>::Xsymv(Queue &queue, EventPointer event, const std::string &name):
    Xgemv<T>(queue, event, name) {
}

// =================================================================================================

// The main routine
template <typename T>
void Xsymv<T>::DoSymv(const Layout layout, const Triangle triangle,
                      const size_t n,
                      const T alpha,
                      const Buffer<T> &a_buffer, const size_t a_offset, const size_t a_ld,
                      const Buffer<T> &x_buffer, const size_t x_offset, const size_t x_inc,
                      const T beta,
                      const Buffer<T> &y_buffer, const size_t y_offset, const size_t y_inc) {

    // The data is either in the upper or lower triangle
    size_t is_upper = ((triangle == Triangle::kUpper && layout != Layout::kRowMajor) ||
                       (triangle == Triangle::kLower && layout == Layout::kRowMajor));

    // Make sure n dimension is larger than zero
    if (n == 0) { throw BLASError(StatusCode::kInvalidDimension); }

    // Test the matrix and the vector for validity
    TestMatrixA(n, n, a_buffer, a_offset, a_ld);
    TestVectorX(n, x_buffer, x_offset, x_inc);
    TestVectorY(n, y_buffer, y_offset, y_inc);

    // Set thread block size
    size_t WGSX = 0, WGSY = 0, BLSX = 0, BLSY = 0;
    WGSX = 64; WGSY = 4;
    BLSX = ceilDiv(n, WGSX) * WGSX;
    BLSY = WGSY;

    std::vector<size_t> global, local;
    global = std::vector<size_t>{BLSX, BLSY};
    local  = std::vector<size_t>{WGSX, WGSY};

    // Allocate memory for partial result
    auto d_buffer = Buffer<T>(context_, a_ld * ceilDiv(n, WGSX));

    // Start launch block multiplication routine
    std::string kernel_name;
    //kernel_name = (is_upper) ? "XsymvU" : "XsymvL";
    kernel_name = "XsymvL";
    auto kernel = Kernel(program_, kernel_name);

    // Set the kernel arguments
    kernel.SetArgument(0, static_cast<int>(n));
    kernel.SetArgument(1, a_buffer());
    kernel.SetArgument(2, static_cast<int>(a_offset));
    kernel.SetArgument(3, static_cast<int>(a_ld));
    kernel.SetArgument(4, x_buffer());
    kernel.SetArgument(5, static_cast<int>(x_offset));
    kernel.SetArgument(6, static_cast<int>(x_inc));
    kernel.SetArgument(7, d_buffer());

    // Launch the kernel
    RunKernel(kernel, queue_, device_, global, local, event_);

    // Start launch sum up result routine
    // kernel_name = (is_upper) ? "XsymvSumU" : "XsymvSumL";
    kernel_name = "XsymvSumL";
    kernel = Kernel(program_, kernel_name);

    // Set the kernel arguments
    kernel.SetArgument(0, static_cast<int>(n));
    kernel.SetArgument(1, GetRealArg(alpha));
    kernel.SetArgument(2, static_cast<int>(a_offset));
    kernel.SetArgument(3, static_cast<int>(a_ld));
    kernel.SetArgument(4, GetRealArg(beta));
    kernel.SetArgument(5, y_buffer());
    kernel.SetArgument(6, static_cast<int>(y_offset));
    kernel.SetArgument(7, static_cast<int>(y_inc));
    kernel.SetArgument(8, d_buffer());

    // Launch the kernel
    RunKernel(kernel, queue_, device_, global, local, event_);
}

// =================================================================================================

// Compiles the templated class
template class Xsymv<half>;
template class Xsymv<float>;
template class Xsymv<double>;

// =================================================================================================
} // namespace clblast
