
// =================================================================================================
// This file is part of the CLBlast project. The project is licensed under Apache Version 2.0. This
// project loosely follows the Google C++ styleguide and uses a tab-size of two spaces and a max-
// width of 100 characters per line.
//
// Author(s):
//   Cedric Nugteren <www.cedricnugteren.nl>
//
// This file implements the Xsbmv class (see the header for information about the class).
//
// =================================================================================================

#include "routines/level2/xsbmv.hpp"

#include <string>
#include <vector>

#define ceilDiv(a, b) (((a) + (b)-1) / (b))

namespace clblast {
// =================================================================================================

// Constructor: forwards to base class constructor
template <typename T>
Xsbmv<T>::Xsbmv(Queue &queue, EventPointer event, const std::string &name):
    Xgemv<T>(queue, event, name) {
}

// =================================================================================================

// The main routine
template <typename T>
void Xsbmv<T>::DoSbmv(const Layout layout, const Triangle triangle,
                      const size_t n, const size_t k,
                      const T alpha,
                      const Buffer<T> &a_buffer, const size_t a_offset, const size_t a_ld,
                      const Buffer<T> &x_buffer, const size_t x_offset, const size_t x_inc,
                      const T beta,
                      const Buffer<T> &y_buffer, const size_t y_offset, const size_t y_inc) {

  // The data is either in the upper or lower triangle
  size_t is_upper = ((triangle == Triangle::kUpper && layout != Layout::kRowMajor) ||
                     (triangle == Triangle::kLower && layout == Layout::kRowMajor));

  // Runs the generic matrix-vector multiplication, disabling the use of fast vectorized kernels.
  // The specific symmetric banded matrix-accesses are implemented in the kernel guarded by the
  // ROUTINE_SBMV define.
  bool fast_kernels = false;

 // Makes sure all dimensions are larger than zero
  if (n == 0) { throw BLASError(StatusCode::kInvalidDimension); }

  // Computes whether or not the matrix has an alternative layout (row or column-major).
  const auto a_altlayout = (layout == Layout::kRowMajor);
  auto a_one = n;
  const auto a_two = n;

  // Swap m and n if the matrix is transposed
  const auto a_transposed = 0;
  const auto m_real = n;
  const auto n_real = n;

  // Special adjustments for banded matrices
  if (k != 0 ) {
    a_one = k+1;
  }

  // Determines whether the kernel needs to perform rotated access ('^' is the XOR operator)
  const auto a_rotated = a_transposed ^ a_altlayout;

  // In case of complex data-types, the transpose can also become a conjugate transpose
  const auto a_conjugate = 0;

  // Tests the matrix and the vectors for validity
  TestMatrixA(a_one, a_two, a_buffer, a_offset, a_ld);
  TestVectorX(n_real, x_buffer, x_offset, x_inc);
  TestVectorY(m_real, y_buffer, y_offset, y_inc);

  // Determines whether or not the fast-version can be used
  auto fast_kernel = fast_kernels && (y_inc == 0) && (y_offset == 0) && (a_offset == 0) && (a_rotated == 0) && (a_conjugate == 0) &&
                IsMultiple(a_ld, 4);
  auto fast_kernel_rot = fast_kernels && (x_inc == 0) && (x_offset == 0) && (a_offset == 0) && (a_rotated == 1) && (a_conjugate == 0) &&
                    IsMultiple(a_ld, 4);

  // If possible, run the fast-version (rotated or non-rotated) of the kernel
  std::string kernel_name;
  std::vector<size_t> global, local;
  if (a_rotated == 0){
    size_t WGSX = 0,  WGSY = 0, VEC_SIZE = 1;

    // Choose kernel
    if (fast_kernel) {
        VEC_SIZE = 4;
        kernel_name = "XgemvColFast";
    }
    else {
        kernel_name = "XgemvCol";
    }

    if     (m_real <= 256)   { WGSX =  4; WGSY = 64; }
    else if(m_real <= 1024)  { WGSX = 32; WGSY =  4; }
    else                     { WGSX = 32; WGSY =  32; }

    global = std::vector<size_t>{ceilDiv(m_real, VEC_SIZE * WGSX) * WGSX, WGSY};
    local = std::vector<size_t>{WGSX, WGSY};
  }
  if (a_rotated == 1) {
    size_t WGSX = 0,  WGSY = 0;
    if (fast_kernel_rot) {
        kernel_name = "XgemvRowFast";
    }
    else{
        kernel_name = "XgemvRow";
    }

    if     (n_real <= 256)   { WGSX = 16; WGSY = 16; }
    else if(n_real <= 1024)  { WGSX = 16; WGSY = 16; }
    else                     { WGSX = 16; WGSY = 64; }
    global = std::vector<size_t>{WGSX, ceilDiv(m_real, WGSY) * WGSY};
    local = std::vector<size_t>{WGSX, WGSY};
  }

  // Retrieves the Xgemv kernel from the compiled binary
  auto kernel = Kernel(program_, kernel_name);

  // Sets the kernel arguments
  kernel.SetArgument(0, static_cast<int>(m_real));
  kernel.SetArgument(1, static_cast<int>(n_real));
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
  kernel.SetArgument(14, static_cast<int>(a_conjugate));
  kernel.SetArgument(15, static_cast<int>(is_upper)); // extra parameter used for symm/herm
  kernel.SetArgument(16, static_cast<int>(k)); // only used for banded matrices
  kernel.SetArgument(17, static_cast<int>(0)); // only used for banded matrices

  // Launches the kernel
  RunKernel(kernel, queue_, device_, global, local, event_);
}

// =================================================================================================

// Compiles the templated class
template class Xsbmv<half>;
template class Xsbmv<float>;
template class Xsbmv<double>;

// =================================================================================================
} // namespace clblast
