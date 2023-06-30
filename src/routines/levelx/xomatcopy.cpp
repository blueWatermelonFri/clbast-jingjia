
// =================================================================================================
// This file is part of the CLBlast project. The project is licensed under Apache Version 2.0. This
// project loosely follows the Google C++ styleguide and uses a tab-size of two spaces and a max-
// width of 100 characters per line.
//
// Author(s):
//   Cedric Nugteren <www.cedricnugteren.nl>
//
// This file implements the Xomatcopy class (see the header for information about the class).
//
// =================================================================================================

#include "routines/levelx/xomatcopy.hpp"

#include <string>
#include <vector>

namespace clblast {
// =================================================================================================

// Constructor: forwards to base class constructor
template <typename T>
Xomatcopy<T>::Xomatcopy(Queue &queue, EventPointer event, const std::string &name):
    Routine(queue, event, name, {"Copy","Pad","Transpose","Padtranspose"}, PrecisionValue<T>(), {}, {
    #include "../../kernels/level3/level3.opencl"
    #include "../../kernels/level3/copy_fast.opencl"
    #include "../../kernels/level3/copy_pad.opencl"
    #include "../../kernels/level3/transpose_fast.opencl"
    #include "../../kernels/level3/transpose_pad.opencl"
    }) {
}

// =================================================================================================

// The main routine
template <typename T>
void Xomatcopy<T>::DoOmatcopy(const Layout layout, const Transpose a_transpose,
                              const size_t m, const size_t n, const T alpha,
                              const Buffer<T> &a_buffer, const size_t a_offset, const size_t a_ld,
                              const Buffer<T> &b_buffer, const size_t b_offset, const size_t b_ld) {

  // Makes sure all dimensions are larger than zero
  if ((m == 0) || (n == 0)) { throw BLASError(StatusCode::kInvalidDimension); }

  // Determines whether to transpose the matrix A
  const auto transpose = (a_transpose != Transpose::kNo);

  // In case of complex data-types, the transpose can also become a conjugate transpose
  const auto conjugate = (a_transpose == Transpose::kConjugate);

  // Computes the dimensions of the two matrices
  const auto rotated = (layout == Layout::kRowMajor);
  const auto a_one = (rotated) ? n : m;
  const auto a_two = (rotated) ? m : n;
  const auto b_one = (transpose) ? a_two : a_one;
  const auto b_two = (transpose) ? a_one : a_two;

  // Tests the matrices for validity, first from a perspective of the OpenCL buffers and their
  // sizes, and then from a perspective of parameter values (e.g. m, n). Tests whether the OpenCL
  // buffers are valid and non-zero and whether the OpenCL buffers have sufficient storage space.
  // Also tests that the leading dimensions of:
  //    matrix A cannot be less than N when rotated, or less than M when not-rotated
  //    matrix B cannot be less than M when rotated, or less than N when not-rotated
  TestMatrixA(a_one, a_two, a_buffer, a_offset, a_ld);
  TestMatrixB(b_one, b_two, b_buffer, b_offset, b_ld);

  auto emptyEventList = std::vector<Event>();
  PadCopyTransposeMatrix(queue_, device_, db_, event_, emptyEventList,
                         a_one, a_two, a_ld, a_offset, a_buffer,
                         b_one, b_two, b_ld, b_offset, b_buffer,
                         alpha, program_, false, transpose, conjugate);
}

// =================================================================================================

// Compiles the templated class
template class Xomatcopy<half>;
template class Xomatcopy<float>;
template class Xomatcopy<double>;
template class Xomatcopy<float2>;
template class Xomatcopy<double2>;

// =================================================================================================

// Constructor: forwards to base class constructor
// template <typename T>
// Xomatcopyopt<T>::Xomatcopyopt(Queue &queue, EventPointer event, const std::string &name):
//     Routine(queue, event, name, {"Copy","Pad","Transpose","Padtranspose"}, PrecisionValue<T>(), {}, {
//     #include "../../kernels/level3/level3.opencl"
//     #include "../../kernels/level3/copy_fast_opt.opencl"
//     #include "../../kernels/level3/copy_pad_opt.opencl"
//     #include "../../kernels/level3/transpose_fast_opt.opencl"
//     #include "../../kernels/level3/transpose_pad_opt.opencl"
//     }){
// }

// =================================================================================================

template <typename T>
Xomatcopyopt<T>::Xomatcopyopt(const char *_option_str, Queue &queue, EventPointer event,
                    const std::string &name,
                    const std::vector<std::string> &kernel_names,
                    const Precision precision,
                    const std::vector<database::DatabaseEntry> &userDatabase,
                    std::initializer_list<const char *> source)
    : precision_(precision), routine_name_(name), kernel_names_(kernel_names),
      queue_(queue), event_(event), context_(queue_.GetContext()),
      device_(queue_.GetDevice()), db_(kernel_names) {
  //InitDatabase(device_, kernel_names, precision, userDatabase, db_);

   auto routine_info = routine_name_;
//   for (const auto &kernel_name : kernel_names_) {
//     routine_info += "_" + kernel_name + db_(kernel_name).GetValuesString();
//   }
//   log_debug(routine_info);
  // std::cerr << "routine_info" << routine_info << std::endl;

  bool has_program;
  program_ = OptionProgramCache::Instance().Get(
      OptionProgramKeyRef{context_(), device_(), precision_, routine_name_,
                          std::string(_option_str)},
      &has_program);
  if (has_program) {
    return;
  }

  auto options = std::vector<std::string>();
  const auto environment_variable = std::getenv("CLBLAST_BUILD_OPTIONS");
  //printf("%s....LLLLl\n",environment_variable);
  if (environment_variable != nullptr) {
    options.push_back(std::string(environment_variable));
  }

  const auto device_name = GetDeviceName(device_);
  const auto platform_id = device_.PlatformID();
  bool has_binary;
  auto binary = OptionBinaryCache::Instance().Get(
      OptionBinaryKeyRef{platform_id, precision_, routine_info, device_name,
                         std::string(_option_str)},
      &has_binary);
  if (has_binary) {
    program_ = std::make_shared<Program>(device_, context_, binary);
    SetOpenCLKernelStandard(device_, options);
    program_->Build(device_, options);
    OptionProgramCache::Instance().Store(
        OptionProgramKey{context_(), device_(), precision_, routine_info,
                         std::string(_option_str)},
        std::shared_ptr<Program>{program_});
    return;
  }

  if ((precision_ == Precision::kDouble &&
       !PrecisionSupported<double>(device_)) ||
      (precision_ == Precision::kComplexDouble &&
       !PrecisionSupported<double2>(device_))) {
    throw RuntimeErrorCode(StatusCode::kNoDoublePrecision);
  }
  if (precision_ == Precision::kHalf && !PrecisionSupported<half>(device_)) {
    throw RuntimeErrorCode(StatusCode::kNoHalfPrecision);
  }

  // Collects the parameters for this device in the form of defines
  auto source_string = std::string{""};
//   for (const auto &kernel_name : kernel_names_) {
//     source_string += db_(kernel_name).GetDefines();
//   }
  // std::cerr << "source_string" << source_string << std::endl;

  for (const char *s : source) {
    source_string += s;
  }

  program_ = CompileFromSource(source_string, precision_, routine_name_,
                               device_, context_, options, 0);

  OptionBinaryCache::Instance().Store(OptionBinaryKey{platform_id, precision_,
                                                      routine_info, device_name,
                                                      std::string(_option_str)},
                                      program_->GetIR());

  OptionProgramCache::Instance().Store(
      OptionProgramKey{context_(), device_(), precision_, routine_info,
                       std::string(_option_str)},
      std::shared_ptr<Program>{program_});
}



template <class T>
void Xomatcopyopt<T>::InitDatabase(
    const Device &device, const std::vector<std::string> &kernel_names,
    const Precision precision,
    const std::vector<database::DatabaseEntry> &userDatabase, Databases &db) {
  const auto platform_id = device.PlatformID();
  for (const auto &kernel_name : kernel_names) {
    log_debug("Searching database for kernel '" + kernel_name + "'");
    // Queries the cache to see whether or not the kernel parameter database
    // is already there
    bool has_db;
    db(kernel_name) = DatabaseCache::Instance().Get(
        DatabaseKeyRef{platform_id, device(), precision, kernel_name}, &has_db);
    if (has_db) {
      continue;
    }

    // Builds the parameter database for this device and routine set and
    // stores it in the cache
    log_debug("Searching database for kernel '" + kernel_name + "'");
    db(kernel_name) = Database(device, kernel_name, precision, userDatabase);
    DatabaseCache::Instance().Store(
        DatabaseKey{platform_id, device(), precision, kernel_name},
        Database{db(kernel_name)});
  }
}



// The main routine
template <typename T>
void Xomatcopyopt<T>::DoOmatcopy(const Layout layout, const Transpose a_transpose,
                              const size_t m, const size_t n, const T alpha,
                              const Buffer<T> &a_buffer, const size_t a_offset, const size_t a_ld,
                              const Buffer<T> &b_buffer, const size_t b_offset, const size_t b_ld) {

  // Makes sure all dimensions are larger than zero
  if ((m == 0) || (n == 0)) { throw BLASError(StatusCode::kInvalidDimension); }

  // Determines whether to transpose the matrix A
  const auto transpose = (a_transpose != Transpose::kNo);

  // In case of complex data-types, the transpose can also become a conjugate transpose
  const auto conjugate = (a_transpose == Transpose::kConjugate);

  // Computes the dimensions of the two matrices
  const auto rotated = (layout == Layout::kRowMajor);
  const auto a_one = (rotated) ? n : m;
  const auto a_two = (rotated) ? m : n;
  const auto b_one = (transpose) ? a_two : a_one;
  const auto b_two = (transpose) ? a_one : a_two;

  // Tests the matrices for validity, first from a perspective of the OpenCL buffers and their
  // sizes, and then from a perspective of parameter values (e.g. m, n). Tests whether the OpenCL
  // buffers are valid and non-zero and whether the OpenCL buffers have sufficient storage space.
  // Also tests that the leading dimensions of:
  //    matrix A cannot be less than N when rotated, or less than M when not-rotated
  //    matrix B cannot be less than M when rotated, or less than N when not-rotated
  TestMatrixA(a_one, a_two, a_buffer, a_offset, a_ld);
  TestMatrixB(b_one, b_two, b_buffer, b_offset, b_ld);

  auto emptyEventList = std::vector<Event>();
  PadCopyTransposeMatrix_Matcopy(queue_, device_, event_, emptyEventList,
                         a_one, a_two, a_ld, a_offset, a_buffer,
                         b_one, b_two, b_ld, b_offset, b_buffer,
                         alpha, program_, false, transpose, conjugate);
}

// Compiles the templated class
template class Xomatcopyopt<half>;
template class Xomatcopyopt<float>;
template class Xomatcopyopt<double>;
template class Xomatcopyopt<float2>;
template class Xomatcopyopt<double2>;

} // namespace clblast
