
// =================================================================================================
// This file is part of the CLBlast project. The project is licensed under
// Apache Version 2.0. This project loosely follows the Google C++ styleguide
// and uses a tab-size of two spaces and a max- width of 100 characters per
// line.
//
// Author(s):
//   Cedric Nugteren <www.cedricnugteren.nl>
//
// This file implements the Xtrsv class (see the header for information about
// the class).
//
// =================================================================================================

#include "routines/level2/xtrsv.hpp"

#include <iostream>
#include <string>
#include <unistd.h>
#include <vector>

#define ceilDiv(a, b) (((a) + (b)-1) / (b))

namespace clblast {
// =================================================================================================

// Constructor: forwards to base class constructor
template <typename T>
Xtrsv<T>::Xtrsv(Queue &queue, EventPointer event, const std::string &name)
    : Xgemv<T>(queue, event, name) {}

// =================================================================================================

#ifdef CLBLAST_ENABLE_XTRSV_OPT_EVENT
template <typename T>
void Xtrsv<T>::Substitution(const Layout layout, const Triangle triangle,
                            const Transpose a_transpose,
                            const Diagonal diagonal, const size_t n,
                            const Buffer<T> &a_buffer, const size_t a_offset,
                            const size_t a_ld, const Buffer<T> &b_buffer,
                            const size_t b_offset, const size_t b_inc,
                            const Buffer<T> &x_buffer, const size_t x_offset,
                            const size_t x_inc, EventPointer event) {

  if (n > db_["TRSV_BLOCK_SIZE"]) {
    throw BLASError(StatusCode::kUnexpectedError);
  };

  // Translates CLBlast arguments to 0/1 integers for the OpenCL kernel
  const auto is_unit_diagonal = (diagonal == Diagonal::kNonUnit) ? 0 : 1;
  const auto is_transposed =
      ((a_transpose == Transpose::kNo && layout == Layout::kColMajor) ||
       (a_transpose != Transpose::kNo && layout != Layout::kColMajor))
          ? 0
          : 1;
  const auto do_conjugate = (a_transpose == Transpose::kConjugate) ? 1 : 0;

  // The data is either in the upper or lower triangle
  const auto is_upper =
      ((triangle == Triangle::kUpper && a_transpose == Transpose::kNo) ||
       (triangle == Triangle::kLower && a_transpose != Transpose::kNo));

  // Retrieves the kernel from the compiled binary
  const auto kernel_name = (is_upper) ? "trsv_backward" : "trsv_forward";
  auto kernel = Kernel(program_, kernel_name);

  // Sets the kernel arguments
  kernel.SetArgument(0, static_cast<int>(n));
  kernel.SetArgument(1, a_buffer());
  kernel.SetArgument(2, static_cast<int>(a_offset));
  kernel.SetArgument(3, static_cast<int>(a_ld));
  kernel.SetArgument(4, b_buffer());
  kernel.SetArgument(5, static_cast<int>(b_offset));
  kernel.SetArgument(6, static_cast<int>(b_inc));
  kernel.SetArgument(7, x_buffer());
  kernel.SetArgument(8, static_cast<int>(x_offset));
  kernel.SetArgument(9, static_cast<int>(x_inc));
  kernel.SetArgument(10, static_cast<int>(is_transposed));
  kernel.SetArgument(11, static_cast<int>(is_unit_diagonal));
  kernel.SetArgument(12, static_cast<int>(do_conjugate));

  // Launches the kernel
  const auto local = std::vector<size_t>{db_["TRSV_BLOCK_SIZE"]};
  const auto global = std::vector<size_t>{Ceil(n, db_["TRSV_BLOCK_SIZE"])};
  RunKernel(kernel, queue_, device_, global, local, event);
}

// =================================================================================================

// The main routine
template <typename T>
void Xtrsv<T>::DoTrsv(const Layout layout, const Triangle triangle,
                      const Transpose a_transpose, const Diagonal diagonal,
                      const size_t n, const Buffer<T> &a_buffer,
                      const size_t a_offset, const size_t a_ld,
                      const Buffer<T> &b_buffer, const size_t b_offset,
                      const size_t b_inc) {

  // std::cout << "-------------------------------------------" << std::endl;
  // Makes sure all dimensions are larger than zero
  if (n == 0) {
    throw BLASError(StatusCode::kInvalidDimension);
  }

  // Some parts of this kernel are not tunable and thus require some minimal
  // OpenCL properties
  if (device_.MaxWorkGroupSize() <
      16) { // minimum of total local work size of 16
    throw RuntimeErrorCode(StatusCode::kNotImplemented);
  }

  // Tests the matrix and vector
  TestMatrixA(n, n, a_buffer, a_offset, a_ld);
  TestVectorX(n, b_buffer, b_offset, b_inc);

  // Creates a copy of B to avoid overwriting input while computing output
  // TODO: Make x with 0 offset and unit increment by creating custom copy-to
  // and copy-from kernels
  const auto x_offset = b_offset;
  const auto x_inc = b_inc;
  const auto x_size = n * x_inc + x_offset;
  auto x_buffer = Buffer<T>(context_, x_size);
  b_buffer.CopyTo(queue_, x_size, x_buffer);

  // Fills the output buffer with zeros
  auto eventWaitList = std::vector<Event>();
  // auto fill_vector_event = Event();
  // FillVector(queue_, device_, program_, fill_vector_event.pointer(),
  //            eventWaitList, n, x_inc, x_offset, x_buffer, ConstantZero<T>(),
  //            16);
  // fill_vector_event.WaitForCompletion();
  FillVector(queue_, device_, program_, event_,
             eventWaitList, n, x_inc, x_offset, x_buffer, ConstantZero<T>(),
             16);

  // Derives properties based on the arguments
  const auto is_upper =
      ((triangle == Triangle::kUpper && a_transpose == Transpose::kNo) ||
       (triangle == Triangle::kLower && a_transpose != Transpose::kNo));
  const auto is_transposed =
      ((layout == Layout::kColMajor && a_transpose == Transpose::kNo) ||
       (layout != Layout::kColMajor && a_transpose != Transpose::kNo));

  // std::cout << "db_[TRSV_BLOCK_SIZE]: " << db_["TRSV_BLOCK_SIZE"] <<
  // std::endl; Loops over the blocks
  auto col = n; // the initial column position
  for (auto i = size_t{0}; i < n; i += db_["TRSV_BLOCK_SIZE"]) {
    // std::cout << "************************************" << std::endl;
    const auto block_size = std::min(db_["TRSV_BLOCK_SIZE"], n - i);
    // std::cout << "i: " << i << std::endl;
    // Sets the next column position
    col = (is_upper) ? col - block_size : i;

    // Sets the offsets for upper or lower triangular
    const auto extra_offset_a =
        (is_transposed)
            ? (is_upper ? col + (col + block_size) * a_ld : col)
            : (is_upper ? col + block_size + col * a_ld : col * a_ld);
    const auto extra_offset_x = (is_upper) ? (col + block_size) * x_inc : 0;
    const auto extra_offset_b = col * x_inc;

    // std::cout << "extra_offset_a: " << extra_offset_a << std::endl;
    // std::cout << "extra_offset_x: " << extra_offset_x << std::endl;
    // std::cout << "extra_offset_b: " << extra_offset_b << std::endl;

    // Runs the GEMV routine to compute x' = A * x
    if (i > 0) {
      // std::cout << "i gemv: " << i << std::endl;
      const auto gemv_m = (a_transpose == Transpose::kNo) ? block_size : i;
      const auto gemv_n = (a_transpose == Transpose::kNo) ? i : block_size;
      // std::cout << "gemv_m: " << gemv_m << std::endl;
      // std::cout << "gemv_n: " << gemv_n << std::endl;
      // auto gemv_event = Event();
      // auto gemv = Xgemv<T>(queue_, gemv_event.pointer());
      // gemv.DoGemv(layout, a_transpose, gemv_m, gemv_n, ConstantOne<T>(),
      //             a_buffer, a_offset + extra_offset_a, a_ld, x_buffer,
      //             x_offset + extra_offset_x, x_inc, ConstantOne<T>(), x_buffer,
      //             x_offset + extra_offset_b, x_inc);
      // gemv_event.WaitForCompletion();
      auto gemv = Xgemv<T>(queue_, event_);
      gemv.DoGemv(layout, a_transpose, gemv_m, gemv_n, ConstantOne<T>(),
                  a_buffer, a_offset + extra_offset_a, a_ld, x_buffer,
                  x_offset + extra_offset_x, x_inc, ConstantOne<T>(), x_buffer,
                  x_offset + extra_offset_b, x_inc);
    }

    // std::cout << "i Substitution: " << i << std::endl;
    // Runs the triangular substitution for the block size
    // auto sub_event = Event();
    Substitution(layout, triangle, a_transpose, diagonal, block_size, a_buffer,
                 a_offset + col + col * a_ld, a_ld, b_buffer,
                 b_offset + col * b_inc, b_inc, x_buffer,
                 x_offset + col * x_inc, x_inc, event_);
    // sub_event.WaitForCompletion();
    // std::cout << "************************************" << std::endl;
  }

  // Retrieves the results
  x_buffer.CopyToAsync(queue_, x_size, b_buffer, event_);
  // std::cout << "-------------------------------------------" << std::endl;
}
#endif

#ifdef CLBLAST_ENABLE_XTRSV_ORIGINAL
template <typename T>
void Xtrsv<T>::Substitution(const Layout layout, const Triangle triangle,
                            const Transpose a_transpose,
                            const Diagonal diagonal, const size_t n,
                            const Buffer<T> &a_buffer, const size_t a_offset,
                            const size_t a_ld, const Buffer<T> &b_buffer,
                            const size_t b_offset, const size_t b_inc,
                            const Buffer<T> &x_buffer, const size_t x_offset,
                            const size_t x_inc, EventPointer event) {

  if (n > db_["TRSV_BLOCK_SIZE"]) {
    throw BLASError(StatusCode::kUnexpectedError);
  };

  // Translates CLBlast arguments to 0/1 integers for the OpenCL kernel
  const auto is_unit_diagonal = (diagonal == Diagonal::kNonUnit) ? 0 : 1;
  const auto is_transposed =
      ((a_transpose == Transpose::kNo && layout == Layout::kColMajor) ||
       (a_transpose != Transpose::kNo && layout != Layout::kColMajor))
          ? 0
          : 1;
  const auto do_conjugate = (a_transpose == Transpose::kConjugate) ? 1 : 0;

  // The data is either in the upper or lower triangle
  const auto is_upper =
      ((triangle == Triangle::kUpper && a_transpose == Transpose::kNo) ||
       (triangle == Triangle::kLower && a_transpose != Transpose::kNo));

  // Retrieves the kernel from the compiled binary
  const auto kernel_name = (is_upper) ? "trsv_backward" : "trsv_forward";
  auto kernel = Kernel(program_, kernel_name);

  // Sets the kernel arguments
  kernel.SetArgument(0, static_cast<int>(n));
  kernel.SetArgument(1, a_buffer());
  kernel.SetArgument(2, static_cast<int>(a_offset));
  kernel.SetArgument(3, static_cast<int>(a_ld));
  kernel.SetArgument(4, b_buffer());
  kernel.SetArgument(5, static_cast<int>(b_offset));
  kernel.SetArgument(6, static_cast<int>(b_inc));
  kernel.SetArgument(7, x_buffer());
  kernel.SetArgument(8, static_cast<int>(x_offset));
  kernel.SetArgument(9, static_cast<int>(x_inc));
  kernel.SetArgument(10, static_cast<int>(is_transposed));
  kernel.SetArgument(11, static_cast<int>(is_unit_diagonal));
  kernel.SetArgument(12, static_cast<int>(do_conjugate));

  // Launches the kernel
  const auto local = std::vector<size_t>{db_["TRSV_BLOCK_SIZE"]};
  const auto global = std::vector<size_t>{Ceil(n, db_["TRSV_BLOCK_SIZE"])};
  RunKernel(kernel, queue_, device_, global, local, event);
}

// =================================================================================================

// The main routine
template <typename T>
void Xtrsv<T>::DoTrsv(const Layout layout, const Triangle triangle,
                      const Transpose a_transpose, const Diagonal diagonal,
                      const size_t n, const Buffer<T> &a_buffer,
                      const size_t a_offset, const size_t a_ld,
                      const Buffer<T> &b_buffer, const size_t b_offset,
                      const size_t b_inc) {

  // std::cout << "-------------------------------------------" << std::endl;
  // Makes sure all dimensions are larger than zero
  if (n == 0) {
    throw BLASError(StatusCode::kInvalidDimension);
  }

  // Some parts of this kernel are not tunable and thus require some minimal
  // OpenCL properties
  if (device_.MaxWorkGroupSize() <
      16) { // minimum of total local work size of 16
    throw RuntimeErrorCode(StatusCode::kNotImplemented);
  }

  // Tests the matrix and vector
  TestMatrixA(n, n, a_buffer, a_offset, a_ld);
  TestVectorX(n, b_buffer, b_offset, b_inc);

  // Creates a copy of B to avoid overwriting input while computing output
  // TODO: Make x with 0 offset and unit increment by creating custom copy-to
  // and copy-from kernels
  const auto x_offset = b_offset;
  const auto x_inc = b_inc;
  const auto x_size = n * x_inc + x_offset;
  auto x_buffer = Buffer<T>(context_, x_size);
  b_buffer.CopyTo(queue_, x_size, x_buffer);

  // Fills the output buffer with zeros
  auto eventWaitList = std::vector<Event>();
  auto fill_vector_event = Event();
  FillVector(queue_, device_, program_, fill_vector_event.pointer(),
             eventWaitList, n, x_inc, x_offset, x_buffer, ConstantZero<T>(),
             16);
  fill_vector_event.WaitForCompletion();

  // Derives properties based on the arguments
  const auto is_upper =
      ((triangle == Triangle::kUpper && a_transpose == Transpose::kNo) ||
       (triangle == Triangle::kLower && a_transpose != Transpose::kNo));
  const auto is_transposed =
      ((layout == Layout::kColMajor && a_transpose == Transpose::kNo) ||
       (layout != Layout::kColMajor && a_transpose != Transpose::kNo));

  // std::cout << "db_[TRSV_BLOCK_SIZE]: " << db_["TRSV_BLOCK_SIZE"] <<
  // std::endl; Loops over the blocks
  auto col = n; // the initial column position
  for (auto i = size_t{0}; i < n; i += db_["TRSV_BLOCK_SIZE"]) {
    // std::cout << "************************************" << std::endl;
    const auto block_size = std::min(db_["TRSV_BLOCK_SIZE"], n - i);
    // std::cout << "i: " << i << std::endl;
    // Sets the next column position
    col = (is_upper) ? col - block_size : i;

    // Sets the offsets for upper or lower triangular
    const auto extra_offset_a =
        (is_transposed)
            ? (is_upper ? col + (col + block_size) * a_ld : col)
            : (is_upper ? col + block_size + col * a_ld : col * a_ld);
    const auto extra_offset_x = (is_upper) ? (col + block_size) * x_inc : 0;
    const auto extra_offset_b = col * x_inc;

    // std::cout << "extra_offset_a: " << extra_offset_a << std::endl;
    // std::cout << "extra_offset_x: " << extra_offset_x << std::endl;
    // std::cout << "extra_offset_b: " << extra_offset_b << std::endl;

    // Runs the GEMV routine to compute x' = A * x
    if (i > 0) {
      // std::cout << "i gemv: " << i << std::endl;
      const auto gemv_m = (a_transpose == Transpose::kNo) ? block_size : i;
      const auto gemv_n = (a_transpose == Transpose::kNo) ? i : block_size;
      // std::cout << "gemv_m: " << gemv_m << std::endl;
      // std::cout << "gemv_n: " << gemv_n << std::endl;
      auto gemv_event = Event();
      auto gemv = Xgemv<T>(queue_, gemv_event.pointer());
      gemv.DoGemv(layout, a_transpose, gemv_m, gemv_n, ConstantOne<T>(),
                  a_buffer, a_offset + extra_offset_a, a_ld, x_buffer,
                  x_offset + extra_offset_x, x_inc, ConstantOne<T>(), x_buffer,
                  x_offset + extra_offset_b, x_inc);
      gemv_event.WaitForCompletion();
    }

    // std::cout << "i Substitution: " << i << std::endl;
    // Runs the triangular substitution for the block size
    auto sub_event = Event();
    Substitution(layout, triangle, a_transpose, diagonal, block_size, a_buffer,
                 a_offset + col + col * a_ld, a_ld, b_buffer,
                 b_offset + col * b_inc, b_inc, x_buffer,
                 x_offset + col * x_inc, x_inc, sub_event.pointer());
    sub_event.WaitForCompletion();
    // std::cout << "************************************" << std::endl;
  }

  // Retrieves the results
  x_buffer.CopyToAsync(queue_, x_size, b_buffer, event_);
  // std::cout << "-------------------------------------------" << std::endl;
}
#else
const size_t TRSV_BLOCK_SIZE = 64;
template <typename T>
void Xtrsv<T>::Substitution(const Layout layout, const Triangle triangle,
                            const Transpose a_transpose,
                            const Diagonal diagonal, const size_t n,
                            const Buffer<T> &a_buffer, const size_t a_offset,
                            const size_t a_ld, const Buffer<T> &b_buffer,
                            const size_t b_offset, const size_t b_inc,
                            const Buffer<T> &x_buffer, const size_t x_offset,
                            const size_t x_inc, EventPointer event) {

  if (n > TRSV_BLOCK_SIZE) {
    throw BLASError(StatusCode::kUnexpectedError);
  };

  // Translates CLBlast arguments to 0/1 integers for the OpenCL kernel
  const auto is_unit_diagonal = (diagonal == Diagonal::kNonUnit) ? 0 : 1;
  const auto is_transposed =
      ((a_transpose == Transpose::kNo && layout == Layout::kColMajor) ||
       (a_transpose != Transpose::kNo && layout != Layout::kColMajor))
          ? 0
          : 1;
  const auto do_conjugate = (a_transpose == Transpose::kConjugate) ? 1 : 0;

  // The data is either in the upper or lower triangle
  const auto is_upper =
      ((triangle == Triangle::kUpper && a_transpose == Transpose::kNo) ||
       (triangle == Triangle::kLower && a_transpose != Transpose::kNo));

  // Retrieves the kernel from the compiled binary
  const auto kernel_name =
      (is_upper) ? "trsv_backward_fast" : "trsv_forward_fast";
  auto kernel = Kernel(program_, kernel_name);

  // Sets the kernel arguments
  kernel.SetArgument(0, static_cast<int>(n));
  kernel.SetArgument(1, a_buffer());
  kernel.SetArgument(2, static_cast<int>(a_offset));
  kernel.SetArgument(3, static_cast<int>(a_ld));
  kernel.SetArgument(4, b_buffer());
  kernel.SetArgument(5, static_cast<int>(b_offset));
  kernel.SetArgument(6, static_cast<int>(b_inc));
  kernel.SetArgument(7, x_buffer());
  kernel.SetArgument(8, static_cast<int>(x_offset));
  kernel.SetArgument(9, static_cast<int>(x_inc));
  kernel.SetArgument(10, static_cast<int>(is_transposed));
  kernel.SetArgument(11, static_cast<int>(is_unit_diagonal));
  kernel.SetArgument(12, static_cast<int>(do_conjugate));

  // Launches the kernel
  const auto local = std::vector<size_t>{TRSV_BLOCK_SIZE};
  const auto global = std::vector<size_t>{Ceil(n, TRSV_BLOCK_SIZE)};
  // std::cout << "local: " << local[0] << std::endl;
  RunKernel(kernel, queue_, device_, global, local, event);
  // std::cout << "global: " << global[0] << std::endl;
}

// =================================================================================================

// The main routine
template <typename T>
void Xtrsv<T>::DoTrsv(const Layout layout, const Triangle triangle,
                      const Transpose a_transpose, const Diagonal diagonal,
                      const size_t n, const Buffer<T> &a_buffer,
                      const size_t a_offset, const size_t a_ld,
                      const Buffer<T> &x_buffer, const size_t x_offset,
                      const size_t x_inc) {

  // // std::cout << "-------------------------------------------" << std::endl;
  // Makes sure all dimensions are larger than zero
  if (n == 0) {
    throw BLASError(StatusCode::kInvalidDimension);
  }

  // Some parts of this kernel are not tunable and thus require some minimal
  // OpenCL properties
  if (device_.MaxWorkGroupSize() <
      16) { // minimum of total local work size of 16
    throw RuntimeErrorCode(StatusCode::kNotImplemented);
  }

  // Tests the matrix and vector
  TestMatrixA(n, n, a_buffer, a_offset, a_ld);
  TestVectorX(n, x_buffer, x_offset, x_inc);

  if (triangle == Triangle::kLower && a_transpose == Transpose::kNo &&
      layout == Layout::kRowMajor) {
    // std::cout << "OptDoTrsv" << std::endl;
    OptDoTrsv(layout, triangle, a_transpose, diagonal, n, a_buffer, a_offset,
              a_ld, x_buffer, x_offset, x_inc);
    return;
  }

  // std::cout << "DoTrsv" << std::endl;
  // TRSV_BLOCK_SIZE = 64;
  // std::cout << "TRSV_BLOCK_SIZE = " << TRSV_BLOCK_SIZE  << std::endl;
  // Creates a copy of B to avoid overwriting input while computing output
  // TODO: Make x with 0 offset and unit increment by creating custom copy-to
  // and copy-from kernels
  const auto b_offset = x_offset;
  const auto b_inc = x_inc;
  const auto b_size = n * x_inc + x_offset;
  auto b_buffer = Buffer<T>(context_, b_size);
  x_buffer.CopyTo(queue_, b_size, b_buffer);

  // auto event_ = Event();

  // Fills the output buffer with zeros
  auto eventWaitList = std::vector<Event>();
  // auto fill_vector_event = Event();
  // FillVector(queue_, device_, program_, fill_vector_event.pointer(),
  // eventWaitList,
  //            n, x_inc, x_offset, x_buffer, ConstantZero<T>(), 16);
  // fill_vector_event.WaitForCompletion();
  FillVector(queue_, device_, program_, event_, eventWaitList, n, x_inc,
             x_offset, x_buffer, ConstantZero<T>(), 16);

  // Derives properties based on the arguments
  const auto is_upper =
      ((triangle == Triangle::kUpper && a_transpose == Transpose::kNo) ||
       (triangle == Triangle::kLower && a_transpose != Transpose::kNo));
  const auto is_transposed =
      ((layout == Layout::kColMajor && a_transpose == Transpose::kNo) ||
       (layout != Layout::kColMajor && a_transpose != Transpose::kNo));

  // // std::cout << "db_[TRSV_BLOCK_SIZE]: " << TRSV_BLOCK_SIZE <<
  // std::endl; Loops over the blocks
  auto col = n; // the initial column position
  for (auto i = size_t{0}; i < n; i += TRSV_BLOCK_SIZE) {
    // // std::cout << "************************************" << std::endl;
    const auto block_size = std::min(TRSV_BLOCK_SIZE, n - i);
    // // std::cout << "i: " << i << std::endl;
    // Sets the next column position
    col = (is_upper) ? col - block_size : i;

    // Sets the offsets for upper or lower triangular
    const auto extra_offset_a =
        (is_transposed)
            ? (is_upper ? col + (col + block_size) * a_ld : col)
            : (is_upper ? col + block_size + col * a_ld : col * a_ld);
    const auto extra_offset_x = (is_upper) ? (col + block_size) * x_inc : 0;
    const auto extra_offset_b = col * x_inc;

    // // std::cout << "extra_offset_a: " << extra_offset_a << std::endl;
    // // std::cout << "extra_offset_x: " << extra_offset_x << std::endl;
    // // std::cout << "extra_offset_b: " << extra_offset_b << std::endl;

    // Runs the GEMV routine to compute x' = A * x
    if (i > 0) {
      // // std::cout << "i gemv: " << i << std::endl;
      const auto gemv_m = (a_transpose == Transpose::kNo) ? block_size : i;
      const auto gemv_n = (a_transpose == Transpose::kNo) ? i : block_size;
      // // std::cout << "gemv_m: " << gemv_m << std::endl;
      // // std::cout << "gemv_n: " << gemv_n << std::endl;
      // auto gemv_event = Event();
      // auto gemv = Xgemv<T>(queue_, gemv_event.pointer());
      // gemv.DoGemv(layout, a_transpose, gemv_m, gemv_n, ConstantOne<T>(),
      //             a_buffer, a_offset + extra_offset_a, a_ld,
      //             x_buffer, x_offset + extra_offset_x, x_inc,
      //             ConstantOne<T>(), x_buffer, x_offset + extra_offset_b,
      //             x_inc);
      // gemv_event.WaitForCompletion();
      auto gemv = Xgemv<T>(queue_, event_);
      gemv.DoGemv(layout, a_transpose, gemv_m, gemv_n, ConstantOne<T>(),
                  a_buffer, a_offset + extra_offset_a, a_ld, x_buffer,
                  x_offset + extra_offset_x, x_inc, ConstantOne<T>(), x_buffer,
                  x_offset + extra_offset_b, x_inc);
    }

    // // std::cout << "i Substitution: " << i << std::endl;
    // Runs the triangular substitution for the block size
    // auto sub_event = Event();
    // Substitution(layout, triangle, a_transpose, diagonal, block_size,
    //              a_buffer, a_offset + col + col*a_ld, a_ld,
    //              b_buffer, b_offset + col*b_inc, b_inc,
    //              x_buffer, x_offset + col*x_inc, x_inc, sub_event.pointer());
    // sub_event.WaitForCompletion();
    Substitution(layout, triangle, a_transpose, diagonal, block_size, a_buffer,
                 a_offset + col + col * a_ld, a_ld, b_buffer,
                 b_offset + col * b_inc, b_inc, x_buffer,
                 x_offset + col * x_inc, x_inc, event_);
    // // std::cout << "************************************" << std::endl;
  }

  // Retrieves the results
  // x_buffer.CopyToAsync(queue_, b_size, b_buffer, event_);
  // // std::cout << "-------------------------------------------" << std::endl;
}

template <typename T>
void Xtrsv<T>::OptSubstitution(const Layout layout, const Triangle triangle,
                               const Transpose a_transpose,
                               const Diagonal diagonal, const size_t n,
                               const Buffer<T> &a_buffer, const size_t a_offset,
                               const size_t a_ld, const Buffer<T> &b_buffer,
                               const size_t b_offset, const size_t b_inc,
                               const Buffer<T> &x_buffer, const size_t x_offset,
                               const size_t x_inc, EventPointer event) {

  if (n > TRSV_BLOCK_SIZE) {
    throw BLASError(StatusCode::kUnexpectedError);
  };

  // Translates CLBlast arguments to 0/1 integers for the OpenCL kernel
  const auto is_unit_diagonal = (diagonal == Diagonal::kNonUnit) ? 0 : 1;
  const auto is_transposed =
      ((a_transpose == Transpose::kNo && layout == Layout::kColMajor) ||
       (a_transpose != Transpose::kNo && layout != Layout::kColMajor))
          ? 0
          : 1;
  const auto do_conjugate = (a_transpose == Transpose::kConjugate) ? 1 : 0;

  // std::cout << "is_unit_diagonal: " << is_unit_diagonal << std::endl;
  // std::cout << "is_transposed: " << is_transposed << std::endl;
  // std::cout << "do_conjugate: " << do_conjugate << std::endl;

  // The data is either in the upper or lower triangle
  const auto is_upper =
      ((triangle == Triangle::kUpper && a_transpose == Transpose::kNo) ||
       (triangle == Triangle::kLower && a_transpose != Transpose::kNo));

  // Retrieves the kernel from the compiled binary
  const auto kernel_name =
      (is_upper) ? "trsv_backward_fast" : "trsv_forward_fast_opt";
  auto kernel = Kernel(program_, kernel_name);

  // Sets the kernel arguments
  kernel.SetArgument(0, static_cast<int>(n));
  kernel.SetArgument(1, a_buffer());
  kernel.SetArgument(2, static_cast<int>(a_offset));
  kernel.SetArgument(3, static_cast<int>(a_ld));
  kernel.SetArgument(4, b_buffer());
  kernel.SetArgument(5, static_cast<int>(b_offset));
  kernel.SetArgument(6, static_cast<int>(b_inc));
  kernel.SetArgument(7, x_buffer());
  kernel.SetArgument(8, static_cast<int>(x_offset));
  kernel.SetArgument(9, static_cast<int>(x_inc));
  kernel.SetArgument(10, static_cast<int>(is_transposed));
  kernel.SetArgument(11, static_cast<int>(is_unit_diagonal));
  kernel.SetArgument(12, static_cast<int>(do_conjugate));

  // Launches the kernel
  const auto local = std::vector<size_t>{TRSV_BLOCK_SIZE};
  const auto global = std::vector<size_t>{Ceil(n, TRSV_BLOCK_SIZE)};
  RunKernel(kernel, queue_, device_, global, local, event);
}

template <typename T>
void Xtrsv<T>::TrsvMatVec(const Layout layout, const Transpose a_transpose,
                          const size_t m, const size_t n,
                          const Buffer<T> &a_buffer, const size_t a_offset,
                          const size_t a_ld, const Buffer<T> &x_buffer,
                          const size_t x_offset, const size_t x_inc,
                          const Buffer<T> &y_buffer, const size_t y_offset,
                          const size_t y_inc, bool fast_kernel,
                          bool fast_kernel_rot) {

  // Makes sure all dimensions are larger than zero
  if (m == 0 || n == 0) {
    throw BLASError(StatusCode::kInvalidDimension);
  }

  // Computes whether or not the matrix has an alternative layout (row or
  // column-major).
  const auto a_altlayout = (layout == Layout::kRowMajor);

  // Swap m and n if the matrix is transposed
  const auto a_transposed = (a_transpose != Transpose::kNo);
  const auto m_real = (a_transposed) ? n : m;
  const auto n_real = (a_transposed) ? m : n;

  // Determines whether the kernel needs to perform rotated access ('^' is the
  // XOR operator)
  const auto a_rotated = a_transposed ^ a_altlayout;

  // In case of complex data-types, the transpose can also become a conjugate
  // transpose
  const auto a_conjugate = (a_transpose == Transpose::kConjugate);

  // Determines whether or not the fast-version can be used
  // fast_kernel = fast_kernel && (x_inc == 1) && (y_inc == 1) && (y_offset ==
  // 0) &&
  //               (a_offset == 0) && (a_rotated == 0) && (a_conjugate == 0) &&
  //               IsMultiple(a_ld, 4);
  // fast_kernel_rot = fast_kernel_rot && (x_inc == 1) &&  (y_inc == 1) &&
  // (x_offset == 0) &&
  //                   (a_offset == 0) && (a_rotated == 1) && (a_conjugate == 0)
  //                   && IsMultiple(a_ld, 4);
  fast_kernel = false;
  fast_kernel_rot = false;

  // If possible, run the fast-version (rotated or non-rotated) of the kernel
  std::string kernel_name;
  std::vector<size_t> global, local;
  if (a_rotated == 0) {
    size_t WGSX = 0, WGSY = 0, VEC_SIZE = 1;

    // Choose kernel
    if (fast_kernel) {
      VEC_SIZE = 4;
      kernel_name = "XgemvColFast";
    } else {
      kernel_name = "XgemvCol"; // TODO: profiling non fast version
    }

    // Choose size
    if (m_real <= 256) {
      WGSX = 4;
      WGSY = 64;
    } else if (m_real <= 1024) {
      WGSX = 16;
      WGSY = 16;
    } else if (m_real <= 4096) {
      WGSX = 32;
      WGSY = 4;
    } else {
      WGSX = 32;
      WGSY = 1;
    }

    global = std::vector<size_t>{ceilDiv(m_real, VEC_SIZE * WGSX) * WGSX, WGSY};
    local = std::vector<size_t>{WGSX, WGSY};
  }
  if (a_rotated == 1) {
    size_t WGSX = 0, WGSY = 0;
    if (fast_kernel_rot) {
      kernel_name = "XgemvRowFast";
    } else {
      // std::cout << "XtrsvgemvRow" << std::endl;
      kernel_name = "XtrsvgemvRow";
    }

    // WGSX = 0;
    // WGSY = 0;
    // if (m_real <= 256) {
    //   WGSX = 16;
    //   WGSY = 16;
    // } else if (m_real <= 1024) {
    //   WGSX = 16;
    //   WGSY = 16;
    // } else if (m_real <= 4096) {
    //   WGSX = 32;
    //   WGSY = 16;
    // } else {
    //   WGSX = 32;
    //   WGSY = 16;
    // }
    WGSX = 8;
    WGSY = 8;
    if (n_real < 128) {
      WGSX = 8;
    } else if (n_real < 256) {
      WGSX = 16;
    } else if (n_real < 512) {
      WGSX = 32;
    } else {
      WGSX = 64;
    }
    // std::cout << "WGSX" << WGSX << std::endl;
    // std::cout << "WGSY" << WGSY << std::endl;

    global = std::vector<size_t>{WGSX, ceilDiv(m_real, WGSY) * WGSY};
    local = std::vector<size_t>{WGSX, WGSY};
  }

  // Retrieves the Xgemv kernel from the compiled binary
  auto kernel = Kernel(program_, kernel_name);

  // Sets the kernel arguments
  kernel.SetArgument(0, static_cast<int>(m_real));
  kernel.SetArgument(1, static_cast<int>(n_real));
  kernel.SetArgument(2, static_cast<int>(a_rotated));
  kernel.SetArgument(3, a_buffer());
  kernel.SetArgument(4, static_cast<int>(a_offset));
  kernel.SetArgument(5, static_cast<int>(a_ld));
  kernel.SetArgument(6, x_buffer());
  kernel.SetArgument(7, static_cast<int>(x_offset));
  kernel.SetArgument(8, static_cast<int>(x_inc));
  kernel.SetArgument(9, y_buffer());
  kernel.SetArgument(10, static_cast<int>(y_offset));
  kernel.SetArgument(11, static_cast<int>(y_inc));
  kernel.SetArgument(12, static_cast<int>(a_conjugate));

  // Launches the kernel
  RunKernel(kernel, queue_, device_, global, local, event_);
}

template <typename T>
void Xtrsv<T>::OptDoTrsv(const Layout layout, const Triangle triangle,
                         const Transpose a_transpose, const Diagonal diagonal,
                         const size_t n, const Buffer<T> &a_buffer,
                         const size_t a_offset, const size_t a_ld,
                         const Buffer<T> &x_buffer, const size_t x_offset,
                         const size_t x_inc) {

  // Creates a copy of B to avoid overwriting input while computing output
  // TODO: Make x with 0 offset and unit increment by creating custom copy-to
  // and copy-from kernels
  const auto b_offset = x_offset;
  const auto b_inc = x_inc;
  const auto b_size = n * x_inc + x_offset;
  auto b_buffer = Buffer<T>(context_, b_size);
  x_buffer.CopyTo(queue_, b_size, b_buffer);

  // auto event_ = Event();

  // Fills the output buffer with zeros
  auto eventWaitList = std::vector<Event>();
  // auto fill_vector_event = Event();
  // FillVector(queue_, device_, program_, fill_vector_event.pointer(),
  // eventWaitList,
  //            n, x_inc, x_offset, x_buffer, ConstantZero<T>(), 16);
  // fill_vector_event.WaitForCompletion();
  FillVector(queue_, device_, program_, event_, eventWaitList, n, x_inc,
             x_offset, x_buffer, ConstantZero<T>(), 16);

  // Derives properties based on the arguments
  const auto is_upper =
      ((triangle == Triangle::kUpper && a_transpose == Transpose::kNo) ||
       (triangle == Triangle::kLower && a_transpose != Transpose::kNo));
  const auto is_transposed =
      ((layout == Layout::kColMajor && a_transpose == Transpose::kNo) ||
       (layout != Layout::kColMajor && a_transpose != Transpose::kNo));

  // // std::cout << "db_[TRSV_BLOCK_SIZE]: " << TRSV_BLOCK_SIZE <<
  // std::endl; Loops over the blocks
  auto col = n; // the initial column position
  for (auto i = size_t{0}; i < n; i += TRSV_BLOCK_SIZE) {
    // // std::cout << "************************************" << std::endl;
    const auto block_size = std::min(TRSV_BLOCK_SIZE, n - i);
    // // std::cout << "i: " << i << std::endl;
    // Sets the next column position
    col = (is_upper) ? col - block_size : i;

    // Sets the offsets for upper or lower triangular
    const auto extra_offset_a =
        (is_transposed)
            ? (is_upper ? col + (col + block_size) * a_ld : col)
            : (is_upper ? col + block_size + col * a_ld : col * a_ld);
    const auto extra_offset_x = (is_upper) ? (col + block_size) * x_inc : 0;
    const auto extra_offset_b = col * x_inc;

    // // std::cout << "extra_offset_a: " << extra_offset_a << std::endl;
    // // std::cout << "extra_offset_x: " << extra_offset_x << std::endl;
    // // std::cout << "extra_offset_b: " << extra_offset_b << std::endl;

    // Runs the GEMV routine to compute x' = A * x
    if (i > 0) {
      // // std::cout << "i gemv: " << i << std::endl;
      const auto gemv_m = (a_transpose == Transpose::kNo) ? block_size : i;
      const auto gemv_n = (a_transpose == Transpose::kNo) ? i : block_size;
      // // std::cout << "gemv_m: " << gemv_m << std::endl;
      // // std::cout << "gemv_n: " << gemv_n << std::endl;
      // auto gemv_event = Event();
      // auto gemv = Xgemv<T>(queue_, gemv_event.pointer());
      // gemv.DoGemv(layout, a_transpose, gemv_m, gemv_n, ConstantOne<T>(),
      //             a_buffer, a_offset + extra_offset_a, a_ld,
      //             x_buffer, x_offset + extra_offset_x, x_inc,
      //             ConstantOne<T>(), x_buffer, x_offset + extra_offset_b,
      //             x_inc);
      // gemv_event.WaitForCompletion();
      // auto gemv = Xgemv<T>(queue_, event_);
      // gemv.DoGemv(layout, a_transpose, gemv_m, gemv_n, ConstantOne<T>(),
      //             a_buffer, a_offset + extra_offset_a, a_ld, x_buffer,
      //             x_offset + extra_offset_x, x_inc, ConstantOne<T>(),
      //             x_buffer, x_offset + extra_offset_b, x_inc);
      TrsvMatVec(layout, a_transpose, gemv_m, gemv_n, a_buffer,
                 a_offset + extra_offset_a, a_ld, x_buffer,
                 x_offset + extra_offset_x, x_inc, x_buffer,
                 x_offset + extra_offset_b, x_inc, true, true);
    }

    // // std::cout << "i Substitution: " << i << std::endl;
    // Runs the triangular substitution for the block size
    // auto sub_event = Event();
    // Substitution(layout, triangle, a_transpose, diagonal, block_size,
    //              a_buffer, a_offset + col + col*a_ld, a_ld,
    //              b_buffer, b_offset + col*b_inc, b_inc,
    //              x_buffer, x_offset + col*x_inc, x_inc, sub_event.pointer());
    // sub_event.WaitForCompletion();
    OptSubstitution(layout, triangle, a_transpose, diagonal, block_size,
                    a_buffer, a_offset + col + col * a_ld, a_ld, b_buffer,
                    b_offset + col * b_inc, b_inc, x_buffer,
                    x_offset + col * x_inc, x_inc, event_);
    // // std::cout << "************************************" << std::endl;
  }

  // Retrieves the results
  // x_buffer.CopyToAsync(queue_, b_size, b_buffer, event_);
  // // std::cout << "-------------------------------------------" << std::endl;
}

#endif

// =================================================================================================

// Compiles the templated class
template class Xtrsv<half>;
template class Xtrsv<float>;
template class Xtrsv<double>;
template class Xtrsv<float2>;
template class Xtrsv<double2>;

// =================================================================================================
} // namespace clblast
