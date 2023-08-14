
// =================================================================================================
// This file is part of the CLBlast project. The project is licensed under Apache Version 2.0. This
// project loosely follows the Google C++ styleguide and uses a tab-size of two spaces and a max-
// width of 100 characters per line.
//
// Author(s):
//   Cedric Nugteren <www.cedricnugteren.nl>
//
// This file implements the Xher class (see the header for information about the class).
//
// =================================================================================================

#include "routines/level2/xher.hpp"

#include <string>

namespace clblast
{
  // =================================================================================================

  // Constructor: forwards to base class constructor
  template <typename T, typename U>
  Xher<T, U>::Xher(Queue &queue, EventPointer event, const std::string &name) : Routine(queue, event, name, {"Xger"}, PrecisionValue<T>(), {}, {
#include "../../kernels/level2/level2.opencl"
#include "../../kernels/level2/xher_fast.opencl"
                                                                                                                                               })
  {
  }

  // =================================================================================================

  // Specializations to compute alpha of type 'T'
  template <>
  float2 Xher<float2, float>::GetAlpha(const float alpha) { return float2{alpha, 0.0f}; }
  template <>
  double2 Xher<double2, double>::GetAlpha(const double alpha) { return double2{alpha, 0.0}; }
  template <>
  float Xher<float, float>::GetAlpha(const float alpha) { return alpha; }
  template <>
  double Xher<double, double>::GetAlpha(const double alpha) { return alpha; }
  template <>
  half Xher<half, half>::GetAlpha(const half alpha) { return alpha; }

  // =================================================================================================

  // The main routine
  template <typename T, typename U>
  void Xher<T, U>::DoHer(const Layout layout, const Triangle triangle,
                         const size_t n,
                         const U alpha,
                         const Buffer<T> &x_buffer, const size_t x_offset, const size_t x_inc,
                         const Buffer<T> &a_buffer, const size_t a_offset, const size_t a_ld,
                         const bool packed)
  {

    // Makes sure the dimensions are larger than zero
    if (n == 0)
    {
      throw BLASError(StatusCode::kInvalidDimension);
    }

    // The data is either in the upper or lower triangle
    const auto is_upper = ((triangle == Triangle::kUpper && layout != Layout::kRowMajor) ||
                           (triangle == Triangle::kLower && layout == Layout::kRowMajor));
    const auto is_rowmajor = (layout == Layout::kRowMajor);

    // Tests the matrix and the vectors for validity
    if (packed)
    {
      TestMatrixAP(n, a_buffer, a_offset);
    }
    else
    {
      TestMatrixA(n, n, a_buffer, a_offset, a_ld);
    }
    TestVectorX(n, x_buffer, x_offset, x_inc);

    // If alpha is zero an update is not required
    if (alpha == U{0})
    {
      return;
    }

    // Creates a matching version of alpha
    const auto matching_alpha = GetAlpha(alpha);

    // Retrieves the kernel from the compiled binary
    auto kernel = Kernel(program_, "Xher");

    // Sets the kernel arguments
    kernel.SetArgument(0, static_cast<int>(n));
    kernel.SetArgument(1, GetRealArg(matching_alpha));
    kernel.SetArgument(2, x_buffer());
    kernel.SetArgument(3, static_cast<int>(x_offset));
    kernel.SetArgument(4, static_cast<int>(x_inc));
    kernel.SetArgument(5, a_buffer());
    kernel.SetArgument(6, static_cast<int>(a_offset));
    kernel.SetArgument(7, static_cast<int>(a_ld));
    kernel.SetArgument(8, static_cast<int>(is_upper));
    kernel.SetArgument(9, static_cast<int>(is_rowmajor));

    // Launches the kernel
    // Cache-line 64B
    size_t WGSX = 8;
    size_t WGSY = 8;
    size_t WPT = 1;
    if (sizeof(T) >= 4)
    {
      WPT = 1;
      // Complex and float
      if (n <= 32)
      {
        WGSX = 8;
        WGSY = 16;
      }
      else if (n <= 64)
      {
        WGSX = 8;
        WGSY = 64;
      }
      else if (n <= 112)
      {
        WGSX = 64;
        WGSY = 16;
      }
      else if (n <= 128)
      {
        WGSX = 128;
        WGSY = 8;
      }
      else if (n <= 224)
      {
        WGSX = 64;
        WGSY = 16;
      }
      else if (n <= 256)
      {
        WGSX = 256;
        WGSY = 4;
      }
      else if (n <= 384)
      {
        WGSX = 256;
        WGSY = 4;
      }
      else if (n <= 448)
      {
        WGSX = 128;
        WGSY = 8;
      }
      else if (n <= 512)
      {
        WGSX = 64;
        WGSY = 16;
      }
      else if (n <= 768)
      {
        WGSX = 128;
        WGSY = 8;
      }
      else if (n <= 1536)
      {
        WGSX = 64;
        WGSY = 16;
      }
      else if (n <= 1792)
      {
        WGSX = 256;
        WGSY = 4;
      }
      else if (n <= 2048)
      {
        WGSX = 128;
        WGSY = 8;
      }
      else if (n <= 3584)
      {
        WGSX = 256;
        WGSY = 4;
      }
      else if (n <= 4096)
      {
        WGSX = 256;
        WGSY = 4;
      }
      else
      {
        WGSX = 1024;
        WGSY = 1;
      }
    }
    else
    {
      // half
      WPT = 3;
      WGSX = 64;
      WGSY = 2;
    }
    auto global_one = Ceil(CeilDiv(n, WPT), WGSX);
    auto global_two = Ceil(CeilDiv(n, WPT), WGSY);
    auto global = std::vector<size_t>{global_one, global_two};
    auto local = std::vector<size_t>{WGSX, WGSY};
    RunKernel(kernel, queue_, device_, global, local, event_);
  }

  // =================================================================================================

  // Compiles the templated class
  template class Xher<half, half>;
  template class Xher<float, float>;
  template class Xher<double, double>;
  template class Xher<float2, float>;
  template class Xher<double2, double>;

  // =================================================================================================
} // namespace clblast
