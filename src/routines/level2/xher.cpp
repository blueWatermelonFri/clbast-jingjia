
// =================================================================================================
// This file is part of the CLBlast project. The project is licensed under
// Apache Version 2.0. This project loosely follows the Google C++ styleguide
// and uses a tab-size of two spaces and a max- width of 100 characters per
// line.
//
// Author(s):
//   Cedric Nugteren <www.cedricnugteren.nl>
//
// This file implements the Xher class (see the header for information about the
// class).
//
// =================================================================================================

#include "routines/level2/xher.hpp"

#include <string>

namespace clblast
{
  // =================================================================================================

  // Constructor: forwards to base class constructor
  template <typename T, typename U>
  Xher<T, U>::Xher(Queue &queue, EventPointer event, const std::string &name)
      : Routine(queue, event, name, {"Xger"}, PrecisionValue<T>(), {},
                {
#include "../../kernels/level2/level2.opencl"
#include "../../kernels/level2/xher_fast.opencl"
#include "../../kernels/level2/xher.opencl"
                })
  {
  }

  // =================================================================================================

  // Specializations to compute alpha of type 'T'
  template <>
  float2 Xher<float2, float>::GetAlpha(const float alpha)
  {
    return float2{alpha, 0.0f};
  }
  template <>
  double2 Xher<double2, double>::GetAlpha(const double alpha)
  {
    return double2{alpha, 0.0};
  }
  template <>
  float Xher<float, float>::GetAlpha(const float alpha)
  {
    return alpha;
  }
  template <>
  double Xher<double, double>::GetAlpha(const double alpha)
  {
    return alpha;
  }
  template <>
  half Xher<half, half>::GetAlpha(const half alpha)
  {
    return alpha;
  }

  // =================================================================================================

  // The main routine
  template <typename T, typename U>
  void Xher<T, U>::DoHer(const Layout layout, const Triangle triangle,
                         const size_t n, const U alpha, const Buffer<T> &x_buffer,
                         const size_t x_offset, const size_t x_inc,
                         const Buffer<T> &a_buffer, const size_t a_offset,
                         const size_t a_ld, const bool packed)
  {
    // Makes sure the dimensions are larger than zero
    if (n == 0)
    {
      throw BLASError(StatusCode::kInvalidDimension);
    }

    // The data is either in the upper or lower triangle
    const auto is_upper =
        ((triangle == Triangle::kUpper && layout != Layout::kRowMajor) ||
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
    if(n<=1024 || sizeof(T) == 8)
    {
      auto kernel = Kernel(program_, "Xher");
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
      auto global_one = Ceil(CeilDiv(n, db_["WPT"]), db_["WGS1"]);
      auto global_two = Ceil(CeilDiv(n, db_["WPT"]), db_["WGS2"]);
      auto global = std::vector<size_t>{global_one, global_two};
      auto local = std::vector<size_t>{db_["WGS1"], db_["WGS2"]};
      RunKernel(kernel, queue_, device_, global, local, event_);
    }
    else
    {
      auto kernel = Kernel(program_, "Xher_fast");
      // WPTX Can only be 1 at this version
      const size_t WPTX = 1;
      size_t VEC_SIZE = 1, WGSX = 64, WGSY = 4, WPTY = 16;
      if (sizeof(T) == 2)
      {
        if (n <= 1024)
        {
          VEC_SIZE = 4;
          WGSX = 64;
          WGSY = 2;
          WPTY = 3;
        }
        else if (n <= 2048)
        {
          VEC_SIZE = 4;
          WGSX = 64;
          WGSY = 2;
          WPTY = 5;
        }
        else
        {
          VEC_SIZE = 4;
          WGSX = 64;
          WGSY = 4;
          WPTY = 16;
        }
      }
      else if (sizeof(T) == 4)
      {
        VEC_SIZE = 4;
        WGSX = 64;
        WGSY = 8;
        WPTY = 16;
      }
      else if (sizeof(T) == 8)
      {
        VEC_SIZE = 1;
        WGSX = 256;
        WGSY = 1;
        WPTY = 1;
      }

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
      kernel.SetArgument(10, static_cast<int>(WPTX));
      kernel.SetArgument(11, static_cast<int>(WPTY));

      // Launches the kernel
      auto global_one = Ceil(CeilDiv(CeilDiv(n, VEC_SIZE), WPTX), WGSX);
      auto global_two = Ceil(CeilDiv(CeilDiv(n, VEC_SIZE), WPTY), WGSY);
      auto global = std::vector<size_t>{global_one, global_two};
      auto local = std::vector<size_t>{WGSX, WGSY};
      RunKernel(kernel, queue_, device_, global, local, event_);
    }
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
