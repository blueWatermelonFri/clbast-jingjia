
// =================================================================================================
// This file is part of the CLBlast project. The project is licensed under Apache Version 2.0. This
// project loosely follows the Google C++ styleguide and uses a tab-size of two spaces and a max-
// width of 100 characters per line.
//
// Author(s):
//   Cedric Nugteren <www.cedricnugteren.nl>
//
// This file implements the Xnrm2 class (see the header for information about the class).
//
// =================================================================================================

#include "routines/level1/xnrm2.hpp"

#include <string>
#include <vector>

namespace clblast {
// =================================================================================================

// Constructor: forwards to base class constructor
template <typename T>
Xnrm2<T>::Xnrm2(Queue &queue, EventPointer event, const std::string &name):
    Routine(queue, event, name, {"Xdot"}, PrecisionValue<T>(), {}, {
    #include "../../kernels/level1/level1.opencl"
    #include "../../kernels/level1/xnrm2.opencl"
    #include "../../kernels/level1/xnrm2_faster.opencl"
    }) {
}

// =================================================================================================

// The main routine
template <typename T>
void Xnrm2<T>::DoNrm2(const size_t n,
                      const Buffer<T> &nrm2_buffer, const size_t nrm2_offset,
                      const Buffer<T> &x_buffer, const size_t x_offset, const size_t x_inc) {

  // Makes sure all dimensions are larger than zero
  if (n == 0) { throw BLASError(StatusCode::kInvalidDimension); }

  // Tests the vectors for validity
  TestVectorX(n, x_buffer, x_offset, x_inc);
  TestVectorScalar(1, nrm2_buffer, nrm2_offset);

  // Choose Kernel & parameters;
  std::vector<std::string> kernel_names(2);
  std::vector<size_t> kernel_param(2);//{wgs1, wgs2}
  bool optimization = false;
  if(x_inc == 1) optimization = true;

  const size_t opt_size = 16384;
  if(optimization) {
    switch(Routine::precision_) {
      case Precision::kHalf:
        if(n >= opt_size && !(x_offset&0xF)) {//16K;
          kernel_names = {"Xnrm2_VEC16", "Xnrm2Epilogue_WARP"};
          kernel_param = {256, 32};
        } else {
          optimization = false;
        }
        break;
      case Precision::kSingle:     
        if(n >= opt_size && !(x_offset&0x7)) {//16K;
          kernel_names = {"Xnrm2_VEC8", "Xnrm2Epilogue_WARP"};
          kernel_param = {512, 32};
        } else {
          optimization = false;
        }
        break;
      case Precision::kComplexSingle:
        if(n >= opt_size && !(x_offset&0x3)) {//16K;
          kernel_names = {"Xnrm2_VEC4", "Xnrm2Epilogue_WARP"};
          kernel_param = {512, 32};
        } else {
          optimization = false;
        }
        break;
      default:
        optimization = false;
        break;
    }
  }

  if(!optimization) {
    kernel_names = {"Xnrm2", "Xnrm2Epilogue"};
    kernel_param = {db_["WGS1"], db_["WGS2"]};
  }

  // Retrieves the Xnrm2 kernels from the compiled binary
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
  kernel2.SetArgument(1, nrm2_buffer());
  kernel2.SetArgument(2, static_cast<int>(nrm2_offset));

  // Launches the epilogue kernel
  auto global2 = std::vector<size_t>{kernel_param[1]};
  auto local2 = std::vector<size_t>{kernel_param[1]};
  RunKernel(kernel2, queue_, device_, global2, local2, event_, eventWaitList);
}

// =================================================================================================

// Compiles the templated class
template class Xnrm2<half>;
template class Xnrm2<float>;
template class Xnrm2<double>;
template class Xnrm2<float2>;
template class Xnrm2<double2>;

// =================================================================================================
} // namespace clblast
