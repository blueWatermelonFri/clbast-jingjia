
// =================================================================================================
// This file is part of the CLBlast project. The project is licensed under Apache Version 2.0. This
// project loosely follows the Google C++ styleguide and uses a tab-size of two spaces and a max-
// width of 100 characters per line.
//
// Author(s):
//   Cedric Nugteren <www.cedricnugteren.nl>
//
// This file implements the Xtrmm class (see the header for information about the class).
//
// =================================================================================================

#include "routines/level3/xtrmm.hpp"


#include <string>
#include <vector>
#include <stdlib.h>
#include <chrono>
#include "cache.hpp"
namespace clblast {
// =================================================================================================

// Constructor: forwards to base class constructor
template <typename T>
Xtrmm<T>::Xtrmm(Queue &queue, EventPointer event, const std::string &name):
    Xgemm<T>(queue, event, name) {
}

// =================================================================================================

// The main routine
template <typename T>
void Xtrmm<T>::DoTrmm(const Layout layout, const Side side, const Triangle triangle,
                      const Transpose a_transpose, const Diagonal diagonal,
                      const size_t m, const size_t n,
                      const T alpha,
                      const Buffer<T> &a_buffer, const size_t a_offset, const size_t a_ld,
                      const Buffer<T> &b_buffer, const size_t b_offset, const size_t b_ld) {

  // Makes sure all dimensions are larger than zero
  if ((m == 0) || (n == 0)) { throw BLASError(StatusCode::kInvalidDimension); }
  if(a_transpose == Transpose::kYes && side == Side::kRight && layout == Layout::kColMajor){
      std::string build_option = "";
      std::string clBlast_build_option = "CLBLAST_BUILD_OPTIONS";
      std::string option_str = "";
      if(triangle == Triangle::kLower){
            option_str += std::string("-D_LOWER ");
      }
      if(diagonal == Diagonal::kUnit){
            option_str += std::string("-D_UNIT ");
      }
      setenv(clBlast_build_option.c_str(),option_str.c_str(), 1);
      auto k = (side == Side::kLeft) ? m : n;
       // Checks for validity of the triangular A matrix
      TestMatrixA(k, k, a_buffer, a_offset, a_ld);

      // Checks for validity of the input/output B matrix
      const auto b_one = (layout == Layout::kRowMajor) ? n : m;
      const auto b_two = (layout == Layout::kRowMajor) ? m : n;
      TestMatrixB(b_one, b_two, b_buffer, b_offset, b_ld);

      auto xtrmmJm = XtrmmJm<T>(option_str.c_str(), queue_, Routine::event_,std::string(""),
                                {"strmm_NT"},
                                PrecisionValue<T>(),{},{
        #include "../../kernels/level3/strmm_nt.opencl"
      });
      xtrmmJm.DoTrmm(layout, side, triangle, a_transpose, diagonal, m, n, alpha, a_buffer, a_offset, a_ld,
                      b_buffer, b_offset, b_ld);
      return;
  }

  // Computes the k dimension. This is based on whether or not matrix is A (on the left)
  // or B (on the right) in the Xgemm routine.
 
  auto k = (side == Side::kLeft) ? m : n;

  // Checks for validity of the triangular A matrix
  TestMatrixA(k, k, a_buffer, a_offset, a_ld);

  // Checks for validity of the input/output B matrix
  const auto b_one = (layout == Layout::kRowMajor) ? n : m;
  const auto b_two = (layout == Layout::kRowMajor) ? m : n;
  TestMatrixB(b_one, b_two, b_buffer, b_offset, b_ld);

  // Creates a copy of B to avoid overwriting input in GEMM while computing output
  const auto b_size = (b_ld * (b_two - 1) + b_one + b_offset);
  auto b_buffer_copy = Buffer<T>(context_, b_size);
  b_buffer.CopyTo(queue_, b_size, b_buffer_copy);

  // Determines which kernel to run based on the layout (the Xgemm kernel assumes column-major as
  // default) and on whether we are dealing with an upper or lower triangle of the triangular matrix
  bool is_upper = ((triangle == Triangle::kUpper && layout != Layout::kRowMajor) ||
                   (triangle == Triangle::kLower && layout == Layout::kRowMajor));
  auto kernel_name = (is_upper) ? "TriaUpperToSquared" : "TriaLowerToSquared";

  // Determines whether or not the triangular matrix is unit-diagonal
  auto unit_diagonal = (diagonal == Diagonal::kUnit) ? true : false;

  // Temporary buffer for a copy of the triangular matrix
  auto temp_triangular = Buffer<T>(context_, k*k);

  // Creates a general matrix from the triangular matrix to be able to run the regular Xgemm
  // routine afterwards
  auto kernel = Kernel(program_, kernel_name);

  // Sets the arguments for the triangular-to-squared kernel
  kernel.SetArgument(0, static_cast<int>(k));
  kernel.SetArgument(1, static_cast<int>(a_ld));
  kernel.SetArgument(2, static_cast<int>(a_offset));
  kernel.SetArgument(3, a_buffer());
  kernel.SetArgument(4, static_cast<int>(k));
  kernel.SetArgument(5, static_cast<int>(k));
  kernel.SetArgument(6, static_cast<int>(0));
  kernel.SetArgument(7, temp_triangular());
  kernel.SetArgument(8, static_cast<int>(unit_diagonal));

  // Uses the common padding kernel's thread configuration. This is allowed, since the
  // triangular-to-squared kernel uses the same parameters.
  auto global = std::vector<size_t>{Ceil(CeilDiv(k, db_["PAD_WPTX"]), db_["PAD_DIMX"]),
                                    Ceil(CeilDiv(k, db_["PAD_WPTY"]), db_["PAD_DIMY"])};
  auto local = std::vector<size_t>{db_["PAD_DIMX"], db_["PAD_DIMY"]};
  auto kernelEvent = Event();
  RunKernel(kernel, queue_, device_, global, local, kernelEvent.pointer());

  // Synchronize now: 'DoGemm' does not accept a list of events to wait for
  kernelEvent.WaitForCompletion();

  // Runs the regular Xgemm code with either "B := alpha*A*B" or ...
  if (side == Side::kLeft) {
    DoGemm(layout, a_transpose, Transpose::kNo,
           m, n, k,
           alpha,
           temp_triangular, 0, k,
           b_buffer_copy, b_offset, b_ld,
           ConstantZero<T>(),
           b_buffer, b_offset, b_ld);
  }

  // ... with "B := alpha*B*A". Note that A and B are now reversed.
  else {
    try {
      DoGemm(layout, Transpose::kNo, a_transpose,
             m, n, k,
             alpha,
             b_buffer_copy, b_offset, b_ld,
             temp_triangular, 0, k,
             ConstantZero<T>(),
             b_buffer, b_offset, b_ld);
    } catch (BLASError &e) {
      // A and B are now reversed, so also reverse the error codes returned from the Xgemm routine
      switch(e.status()) {
        case StatusCode::kInvalidMatrixA:      throw BLASError(StatusCode::kInvalidMatrixB, e.details());
        case StatusCode::kInvalidMatrixB:      throw BLASError(StatusCode::kInvalidMatrixA, e.details());
        case StatusCode::kInvalidLeadDimA:     throw BLASError(StatusCode::kInvalidLeadDimB, e.details());
        case StatusCode::kInvalidLeadDimB:     throw BLASError(StatusCode::kInvalidLeadDimA, e.details());
        case StatusCode::kInsufficientMemoryA: throw BLASError(StatusCode::kInsufficientMemoryB, e.details());
        case StatusCode::kInsufficientMemoryB: throw BLASError(StatusCode::kInsufficientMemoryA, e.details());
        default:                               throw;
      }
    }
  }
  
}

// =================================================================================================

// Compiles the templated class
template class Xtrmm<half>;
template class Xtrmm<float>;
template class Xtrmm<double>;
template class Xtrmm<float2>;
template class Xtrmm<double2>;


template <typename T>
XtrmmJm<T>::XtrmmJm(const char *_option_str, Queue &queue, EventPointer event, const std::string &name,
                    const std::vector<std::string> &kernel_names, const Precision precision,
                    const std::vector<database::DatabaseEntry> &userDatabase,
                    std::initializer_list<const char *> source):
                    precision_(precision),
                    routine_name_(name),
                    kernel_names_(kernel_names),
                    queue_(queue),
                    event_(event),
                    context_(queue_.GetContext()),
                    device_(queue_.GetDevice()),
                    db_(kernel_names)
{
  InitDatabase(device_, {"Xgemm"}, precision, userDatabase, db_);

  auto routine_info = routine_name_;
  // for (const auto &kernel_name : kernel_names_) {
  //   routine_info += "_" + kernel_name + db_(kernel_name).GetValuesString();
  // }
  // log_debug(routine_info);

  
  bool has_program;
  program_ = OptionProgramCache::Instance().Get(OptionProgramKeyRef{ context_(), device_(), precision_, routine_name_, std::string(_option_str)},
                                          &has_program);
  if (has_program) {return;}

  auto options = std::vector<std::string>();
  const auto environment_variable = std::getenv("CLBLAST_BUILD_OPTIONS");
  if (environment_variable != nullptr) {
    options.push_back(std::string(environment_variable));
  }
  

  const auto device_name = GetDeviceName(device_);
  const auto platform_id = device_.PlatformID();
  bool has_binary;
  auto binary = OptionBinaryCache::Instance().Get(OptionBinaryKeyRef{platform_id,  precision_, routine_info, device_name, std::string(_option_str)},
                                            &has_binary);
  if (has_binary) {
    program_ = std::make_shared<Program>(device_, context_, binary);
    SetOpenCLKernelStandard(device_, options);
    program_->Build(device_, options);
    OptionProgramCache::Instance().Store(OptionProgramKey{ context_(), device_(), precision_, routine_info , std::string(_option_str)},
                                    std::shared_ptr<Program>{program_});
    return;
  }

  if ((precision_ == Precision::kDouble && !PrecisionSupported<double>(device_)) ||
      (precision_ == Precision::kComplexDouble && !PrecisionSupported<double2>(device_))) {
    throw RuntimeErrorCode(StatusCode::kNoDoublePrecision);
  }
  if (precision_ == Precision::kHalf && !PrecisionSupported<half>(device_)) {
    throw RuntimeErrorCode(StatusCode::kNoHalfPrecision);
  }

  // Collects the parameters for this device in the form of defines
  auto source_string = std::string{""};
  // for (const auto &kernel_name : kernel_names_) {
  //   source_string += db_(kernel_name).GetDefines();
  // }

  for (const char *s: source) {
    source_string += s;
  }

  program_ = CompileFromSource(source_string, precision_, routine_name_,
                               device_, context_, options, 0);

  OptionBinaryCache::Instance().Store(OptionBinaryKey{platform_id, precision_, routine_info, device_name, std::string(_option_str)},
                                program_->GetIR());

  OptionProgramCache::Instance().Store(OptionProgramKey{context_(), device_(), precision_, routine_info, std::string(_option_str)},
                                 std::shared_ptr<Program>{program_});

}
template <typename T>
void XtrmmJm<T>::calDynamicGroupPara(cl_program program, cl_device_id device, cl_context context,
                         const Triangle triangle, const int M, const int N, const int _block_size, 
                         cl_mem &valid_block_index_buffer, int &_block_nums)
{
  int block_dim_x = ceil(double(N) / _block_size);
  int block_dim_y = ceil(double(M) / _block_size);
  block_dim_y = block_dim_y >=8 ? ceil(double(block_dim_y) / 8.0f) * 8 : block_dim_y;
  std::vector<int> valid_block_index_buffer_host;

  if(triangle == Triangle::kLower) {
    for (int j = block_dim_x - 1; j >= 0; --j)
    {
          for (int i = block_dim_y - 1; i >= 0; --i)
          {
              valid_block_index_buffer_host.push_back(i * block_dim_x + j);
          }
    }
  }else {
       for (int j = 0; j < block_dim_x; ++j)
        {
          for (int i = 0; i < block_dim_y; ++i)
          {
            
              valid_block_index_buffer_host.push_back(i * block_dim_x + j);
          }
        }
  }

  _block_nums = valid_block_index_buffer_host.size();
  cl_int error = 0;
  valid_block_index_buffer = clCreateBuffer(context, CL_MEM_USE_HOST_PTR,
                                            sizeof(int) * valid_block_index_buffer_host.size(), valid_block_index_buffer_host.data(), &error);
  if (error != 0)
  {
    printf("build program failed!!%d\n", error);
    return;
  }

}

template <typename T>
void XtrmmJm<T>::DoTrmm(const Layout layout, const Side side, const Triangle triangle,
                      const Transpose a_transpose, const Diagonal diagonal,
                      const size_t m, const size_t n,
                      const T alpha,
                      const Buffer<T> &a_buffer, const size_t a_offset, const size_t a_ld,
                      const Buffer<T> &b_buffer, const size_t b_offset, const size_t b_ld){

  if ((m == 0) || (n == 0)) { throw BLASError(StatusCode::kInvalidDimension); }

  std::string kernel_name = a_transpose == Transpose::kYes && side == Side::kRight ? "strmm_NT" : "strmm_NT";
  
  auto kernel = Kernel(program_, kernel_name);

  auto k = (side == Side::kLeft) ? m : n;
  const int is_A_Left = side == Side::kLeft  ? 1 : 0;
  const int isUnit = diagonal == Diagonal::kUnit ? 1 : 0;
  const int block_size = 128;

  int real_block_num = ceil(double(m) / block_size);
  real_block_num = real_block_num >= 8 ? 8 : real_block_num;
  //printf("real_block_num: %d\n", real_block_num);
  cl_mem valid_block_index_buffer;
  int block_nums = 0;
  const int beta = 0;
  calDynamicGroupPara((*program_)(), device_(), context_(), triangle, m, n, block_size, valid_block_index_buffer, block_nums);
  //printf("m: %d, n: %d, block_nums: %d, real_block_num: %d\n", m, n, block_nums, real_block_num);
  
  clSetKernelArg(kernel(), static_cast<cl_uint>(0), sizeof(int), &m);
  clSetKernelArg(kernel(), static_cast<cl_uint>(1), sizeof(int), &n);
  clSetKernelArg(kernel(), static_cast<cl_uint>(2), sizeof(int), &k);
  clSetKernelArg(kernel(), static_cast<cl_uint>(3), sizeof(float), &alpha);
  clSetKernelArg(kernel(), static_cast<cl_uint>(4), sizeof(float), &beta);
  if(side == Side::kRight){
      clSetKernelArg(kernel(), static_cast<cl_uint>(5), sizeof(cl_mem), &b_buffer());
      clSetKernelArg(kernel(), static_cast<cl_uint>(6), sizeof(int), &b_offset);
      clSetKernelArg(kernel(), static_cast<cl_uint>(7), sizeof(int), &b_ld);
  }else{
      clSetKernelArg(kernel(), static_cast<cl_uint>(5), sizeof(cl_mem), &a_buffer());
      clSetKernelArg(kernel(), static_cast<cl_uint>(6), sizeof(int), &a_offset);
      clSetKernelArg(kernel(), static_cast<cl_uint>(7), sizeof(int), &a_ld);
  }
 
  
  if(side == Side::kRight){
      clSetKernelArg(kernel(), static_cast<cl_uint>(8), sizeof(cl_mem), &a_buffer());
      clSetKernelArg(kernel(), static_cast<cl_uint>(9), sizeof(int), &a_offset);
      clSetKernelArg(kernel(), static_cast<cl_uint>(10), sizeof(int), &a_ld);
  }else{
      clSetKernelArg(kernel(), static_cast<cl_uint>(8), sizeof(cl_mem), &b_buffer());
      clSetKernelArg(kernel(), static_cast<cl_uint>(9), sizeof(int), &b_offset);
      clSetKernelArg(kernel(), static_cast<cl_uint>(10), sizeof(int), &b_ld);
  }
  
 
  clSetKernelArg(kernel(), static_cast<cl_uint>(11), sizeof(int), &is_A_Left);
  clSetKernelArg(kernel(), static_cast<cl_uint>(12), sizeof(int), &isUnit);
  clSetKernelArg(kernel(), static_cast<cl_uint>(13), sizeof(cl_mem), &valid_block_index_buffer);
  clSetKernelArg(kernel(), static_cast<cl_uint>(14), sizeof(cl_mem), &block_nums);
  clSetKernelArg(kernel(), static_cast<cl_uint>(15), sizeof(cl_mem), &real_block_num);

  std::vector<size_t> global;
  global.push_back(16 * real_block_num);
  global.push_back(16);
  std::vector<size_t> local;
  local.push_back(16);
  local.push_back(16);

  //auto kernelEvent = Event();
  RunKernel(kernel, queue_, device_, global, local, event_);
}

template class XtrmmJm<half>;
template class XtrmmJm<float>;
template class XtrmmJm<double>;
template class XtrmmJm<float2>;
template class XtrmmJm<double2>;
// =================================================================================================
} // namespace clblast
