
// =================================================================================================
// This file is part of the CLBlast project. The project is licensed under
// Apache Version 2.0. This project loosely follows the Google C++ styleguide
// and uses a tab-size of two spaces and a max- width of 100 characters per
// line.
//
// Author(s):
//   Cedric Nugteren <www.cedricnugteren.nl>
//
// This file implements the Xher2 class (see the header for information about
// the class).
//
// =================================================================================================

#include "routines/level2/xher2.hpp"

#include <string>
#include <typeinfo>  

namespace clblast
{
  // =================================================================================================

  // Constructor: forwards to base class constructor
  template <typename T>
  Xher2<T>::Xher2(Queue &queue, EventPointer event, const std::string &name)
      : Routine(queue, event, name, {"Xger"}, PrecisionValue<T>(), {},
                {
#include "../../kernels/level2/level2.opencl"
#include "../../kernels/level2/xher2_fast.opencl"
#include "../../kernels/level2/xher2.opencl"
                })
  {
  }

  // =================================================================================================

  // The main routine
  template <typename T>
  void Xher2<T>::DoHer2(const Layout layout, const Triangle triangle,
                        const size_t n, const T alpha, const Buffer<T> &x_buffer,
                        const size_t x_offset, const size_t x_inc,
                        const Buffer<T> &y_buffer, const size_t y_offset,
                        const size_t y_inc, const Buffer<T> &a_buffer,
                        const size_t a_offset, const size_t a_ld,
                        const bool packed)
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
    TestVectorY(n, y_buffer, y_offset, y_inc);

    double2 judge=std::complex<double>(alpha);

    if(abs(judge.real()-0.0)<pow(10,-6) && abs(judge.imag()-0.0)<pow(10,-6))
    {
      return;
    }

    // Retrieves the kernel from the compiled binary
    if (n<=1536 || sizeof(T) == 8)
    {
      auto kernel = Kernel(program_, "Xher2");

      // Sets the kernel arguments
      kernel.SetArgument(0, static_cast<int>(n));
      kernel.SetArgument(1, GetRealArg(alpha));
      kernel.SetArgument(2, x_buffer());
      kernel.SetArgument(3, static_cast<int>(x_offset));
      kernel.SetArgument(4, static_cast<int>(x_inc));
      kernel.SetArgument(5, y_buffer());
      kernel.SetArgument(6, static_cast<int>(y_offset));
      kernel.SetArgument(7, static_cast<int>(y_inc));
      kernel.SetArgument(8, a_buffer());
      kernel.SetArgument(9, static_cast<int>(a_offset));
      kernel.SetArgument(10, static_cast<int>(a_ld));
      kernel.SetArgument(11, static_cast<int>(is_upper));
      kernel.SetArgument(12, static_cast<int>(is_rowmajor));

      // Launches the kernel
      auto global_one = Ceil(CeilDiv(n, db_["WPT"]), db_["WGS1"]);
      auto global_two = Ceil(CeilDiv(n, db_["WPT"]), db_["WGS2"]);
      auto global = std::vector<size_t>{global_one, global_two};
      auto local = std::vector<size_t>{db_["WGS1"], db_["WGS2"]};
      RunKernel(kernel, queue_, device_, global, local, event_);
    }
    else
    {
      auto kernel = Kernel(program_, "Xher2_fast");

      const size_t WPTX = 1;
      size_t VEC_SIZE = 1, WGSX = 64, WGSY = 2, WPTY = 64;
      if (sizeof(T) == 2)
      {
        // ok
        VEC_SIZE = 4;
        if (n <= 512)
        {
          WGSX = 32;
          WGSY = 4;
          WPTY = 1;
        }
        else if (n <= 1024)
        {
          WGSX = 64;
          WGSY = 2;
          WPTY = 5;
        }
        else if (n <= 2048)
        {
          WGSX = 64;
          WGSY = 4;
          WPTY = 16;
        }
        else
        {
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

      // Sets the kernel arguments
      kernel.SetArgument(0, static_cast<int>(n));
      kernel.SetArgument(1, GetRealArg(alpha));
      kernel.SetArgument(2, x_buffer());
      kernel.SetArgument(3, static_cast<int>(x_offset));
      kernel.SetArgument(4, static_cast<int>(x_inc));
      kernel.SetArgument(5, y_buffer());
      kernel.SetArgument(6, static_cast<int>(y_offset));
      kernel.SetArgument(7, static_cast<int>(y_inc));
      kernel.SetArgument(8, a_buffer());
      kernel.SetArgument(9, static_cast<int>(a_offset));
      kernel.SetArgument(10, static_cast<int>(a_ld));
      kernel.SetArgument(11, static_cast<int>(is_upper));
      kernel.SetArgument(12, static_cast<int>(is_rowmajor));
      kernel.SetArgument(13, static_cast<int>(WPTX));
      kernel.SetArgument(14, static_cast<int>(WPTY));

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
  template class Xher2<half>;
  template class Xher2<float>;
  template class Xher2<double>;
  template class Xher2<float2>;
  template class Xher2<double2>;

  // =================================================================================================
} // namespace clblast
