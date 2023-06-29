
// =================================================================================================
// This file is part of the CLBlast project. The project is licensed under Apache Version 2.0. This
// project loosely follows the Google C++ styleguide and uses a tab-size of two spaces and a max-
// width of 100 characters per line.
//
// Author(s):
//   Cedric Nugteren <www.cedricnugteren.nl>
//
// This file implements the Xasum class (see the header for information about the class).
//
// =================================================================================================

#include "routines/level1/xasum.hpp"

#include <string>
#include <vector>

namespace clblast {
// =================================================================================================

// Constructor: forwards to base class constructor
template <typename T>
Xasum<T>::Xasum(Queue &queue, EventPointer event, const std::string &name):
    Routine(queue, event, name, {"Xdot"}, PrecisionValue<T>(), {}, {
    #include "../../kernels/level1/level1.opencl"
    #include "../../kernels/level1/xasum.opencl"
    #include "../../kernels/level1/xasum_faster.opencl"
    }) {
}

// =================================================================================================

// The main routine
template <typename T>
void Xasum<T>::DoAsum(const size_t n,
                      const Buffer<T> &asum_buffer, const size_t asum_offset,
                      const Buffer<T> &x_buffer, const size_t x_offset, const size_t x_inc) {

  // Makes sure all dimensions are larger than zero
  if (n == 0) { throw BLASError(StatusCode::kInvalidDimension); }

  // Tests the vectors for validity
  TestVectorX(n, x_buffer, x_offset, x_inc);
  TestVectorScalar(1, asum_buffer, asum_offset);

  std::vector<std::string> kernel_names(2);
  std::vector<size_t> kernel_param(2);//{wgs1, wgs2}
  bool optimization = false;
  if(x_inc == 1) optimization = true;

  if(optimization) {
    switch(Routine::precision_) {
      case Precision::kHalf:
        if(n >= 16384 && !(x_offset & 0xF)) {//16K;
          kernel_names = {"Xasum_VEC16", "XasumEpilogue_WARP"};
          kernel_param = {256, 32};
        } else optimization = false;
        break;
      case Precision::kSingle:     
        if(n >= 16384 && !(x_offset & 0x7)) {//16K;
          kernel_names = {"Xasum_VEC8", "XasumEpilogue_WARP"};
          kernel_param = {512, 32};
        } else optimization = false;
        break;
      case Precision::kComplexSingle:
        if(n >= 16384 && !(x_offset & 0x3)) {//16K;
          kernel_names = {"Xasum_VEC4", "XasumEpilogue_WARP"};
          kernel_param = {512, 32};
        } else optimization = false;
        break;
      default:
        optimization = false; break;
    }
  }

  if(!optimization) {
    kernel_names = {"Xasum", "XasumEpilogue"};
    kernel_param = {db_["WGS1"], db_["WGS2"]};
  }

  // Retrieves the Xasum kernels from the compiled binary
  auto kernel1 = Kernel(program_, kernel_names[0]);
  auto kernel2 = Kernel(program_, kernel_names[1]);

  // Creates the buffer for intermediate values
  auto temp_size = 2*kernel_param[1];
  auto temp_buffer = Buffer<T>(context_, temp_size);

  // Sets the kernel arguments
  kernel1.SetArgument(0, static_cast<int>(n));
  kernel1.SetArgument(1, x_buffer());
  kernel1.SetArgument(2, static_cast<int>(x_offset));
  kernel1.SetArgument(3, static_cast<int>(x_inc));
  kernel1.SetArgument(4, temp_buffer());

  // Event waiting list
  auto eventWaitList = std::vector<Event>();

  // Launches the main kernel
  auto global1 = std::vector<size_t>{kernel_param[0]*temp_size};
  auto local1 = std::vector<size_t>{kernel_param[0]};
  auto kernelEvent = Event();
  RunKernel(kernel1, queue_, device_, global1, local1, kernelEvent.pointer());
  eventWaitList.push_back(kernelEvent);

  // Sets the arguments for the epilogue kernel
  kernel2.SetArgument(0, temp_buffer());
  kernel2.SetArgument(1, asum_buffer());
  kernel2.SetArgument(2, static_cast<int>(asum_offset));

  // Launches the epilogue kernel
  auto global2 = std::vector<size_t>{kernel_param[1]};
  auto local2 = std::vector<size_t>{kernel_param[1]};
  RunKernel(kernel2, queue_, device_, global2, local2, event_, eventWaitList);
}

// =================================================================================================

// Compiles the templated class
template class Xasum<half>;
template class Xasum<float>;
template class Xasum<double>;
template class Xasum<float2>;
template class Xasum<double2>;

// =================================================================================================
} // namespace clblast
