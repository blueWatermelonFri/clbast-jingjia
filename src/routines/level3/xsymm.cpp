
// =================================================================================================
// This file is part of the CLBlast project. The project is licensed under
// Apache Version 2.0. This project loosely follows the Google C++ styleguide
// and uses a tab-size of two spaces and a max- width of 100 characters per
// line.
//
// Author(s):
//   Cedric Nugteren <www.cedricnugteren.nl>
//
// This file implements the Xsymm class (see the header for information about
// the class).
//
// =================================================================================================

#include "routines/level3/xsymm.hpp"

#include <string>
#include <vector>

namespace clblast {
// =================================================================================================

// Constructor: forwards to base class constructor
template <typename T>
Xsymm<T>::Xsymm(Queue &queue, EventPointer event, const std::string &name)
    : Xgemm<T>(queue, event, name) {}

// The main routine
template <typename T>
void Xsymm<T>::DoSymm(const Layout layout, const Side side,
                      const Triangle triangle, const size_t m, const size_t n,
                      const T alpha, const Buffer<T> &a_buffer,
                      const size_t a_offset, const size_t a_ld,
                      const Buffer<T> &b_buffer, const size_t b_offset,
                      const size_t b_ld, const T beta,
                      const Buffer<T> &c_buffer, const size_t c_offset,
                      const size_t c_ld) {

  // Makes sure all dimensions are larger than zero
  if ((m == 0) || (n == 0)) {
    throw BLASError(StatusCode::kInvalidDimension);
  }

  // Computes the k dimension. This is based on whether or not the symmetric
  // matrix is A (on the left) or B (on the right) in the Xgemm routine.
  auto k = (side == Side::kLeft) ? m : n;

  // Checks for validity of the squared A matrix
  TestMatrixA(k, k, a_buffer, a_offset, a_ld);

  // Determines which kernel to run based on the layout (the Xgemm kernel
  // assumes column-major as default) and on whether we are dealing with an
  // upper or lower triangle of the symmetric matrix
  bool is_upper =
      ((triangle == Triangle::kUpper && layout != Layout::kRowMajor) ||
       (triangle == Triangle::kLower && layout == Layout::kRowMajor));
  auto kernel_name = (is_upper) ? "SymmUpperToSquared" : "SymmLowerToSquared";
  // printf("kernel_name: %s\n", kernel_name);
  // Temporary buffer for a copy of the symmetric matrix
  auto temp_symm = Buffer<T>(context_, k * k);

  // Creates a general matrix from the symmetric matrix to be able to run the
  // regular Xgemm routine afterwards
  auto kernel = Kernel(program_, kernel_name);

  // Sets the arguments for the symmetric-to-squared kernel
  kernel.SetArgument(0, static_cast<int>(k));
  kernel.SetArgument(1, static_cast<int>(a_ld));
  kernel.SetArgument(2, static_cast<int>(a_offset));
  kernel.SetArgument(3, a_buffer());
  kernel.SetArgument(4, static_cast<int>(k));
  kernel.SetArgument(5, static_cast<int>(k));
  kernel.SetArgument(6, static_cast<int>(0));
  kernel.SetArgument(7, temp_symm());

  // Uses the common padding kernel's thread configuration. This is allowed,
  // since the symmetric-to-squared kernel uses the same parameters.
  auto global =
      std::vector<size_t>{Ceil(CeilDiv(k, db_["PAD_WPTX"]), db_["PAD_DIMX"]),
                          Ceil(CeilDiv(k, db_["PAD_WPTY"]), db_["PAD_DIMY"])};
  auto local = std::vector<size_t>{db_["PAD_DIMX"], db_["PAD_DIMY"]};
  auto kernelEvent = Event();
  RunKernel(kernel, queue_, device_, global, local, kernelEvent.pointer());

  // Synchronize now: 'DoGemm' does not accept a list of events to wait for
  kernelEvent.WaitForCompletion();

  // Runs the regular Xgemm code with either "C := AB+C" or ...
  if (side == Side::kLeft) {
    DoGemm(layout, Transpose::kNo, Transpose::kNo, m, n, k, alpha, temp_symm, 0,
           k, b_buffer, b_offset, b_ld, beta, c_buffer, c_offset, c_ld);
  }

  // ... with "C := BA+C". Note that A and B are now reversed.
  else {
    try {
      DoGemm(layout, Transpose::kNo, Transpose::kNo, m, n, k, alpha, b_buffer,
             b_offset, b_ld, temp_symm, 0, k, beta, c_buffer, c_offset, c_ld);
    } catch (BLASError &e) {
      // A and B are now reversed, so also reverse the error codes returned from
      // the Xgemm routine
      switch (e.status()) {
      case StatusCode::kInvalidMatrixA:
        throw BLASError(StatusCode::kInvalidMatrixB, e.details());
      case StatusCode::kInvalidMatrixB:
        throw BLASError(StatusCode::kInvalidMatrixA, e.details());
      case StatusCode::kInvalidLeadDimA:
        throw BLASError(StatusCode::kInvalidLeadDimB, e.details());
      case StatusCode::kInvalidLeadDimB:
        throw BLASError(StatusCode::kInvalidLeadDimA, e.details());
      case StatusCode::kInsufficientMemoryA:
        throw BLASError(StatusCode::kInsufficientMemoryB, e.details());
      case StatusCode::kInsufficientMemoryB:
        throw BLASError(StatusCode::kInsufficientMemoryA, e.details());
      default:
        throw;
      }
    }
  }
}

template <>
void Xsymm<float>::DoSymm(const Layout layout, const Side side,
                          const Triangle triangle, const size_t m,
                          const size_t n, const float alpha,
                          const Buffer<float> &a_buffer, const size_t a_offset,
                          const size_t a_ld, const Buffer<float> &b_buffer,
                          const size_t b_offset, const size_t b_ld,
                          const float beta, const Buffer<float> &c_buffer,
                          const size_t c_offset, const size_t c_ld) {

  // Makes sure all dimensions are larger than zero
  if ((m == 0) || (n == 0)) {
    throw BLASError(StatusCode::kInvalidDimension);
  }

  // Computes the k dimension. This is based on whether or not the symmetric
  // matrix is A (on the left) or B (on the right) in the Xgemm routine.
  Side side_tmp = side;
  Triangle triangle_tmp = triangle;
  int m_ = m;
  int n_ = n;
  if (layout == Layout::kRowMajor) {
    std::swap(m_, n_);
    side_tmp = (side == Side::kLeft) ? Side::kRight : Side::kLeft;
    triangle_tmp =
        (triangle == Triangle::kLower) ? Triangle::kUpper : Triangle::kLower;
  }
  auto k = (side_tmp == Side::kLeft) ? m_ : n_;
  int b_one = (side_tmp == Side::kLeft) ? k : m_;
  int b_two = (side_tmp == Side::kLeft) ? n_ : k;
  int c_one = (side_tmp == Side::kLeft) ? n_ : m_;
  int c_two = (side_tmp == Side::kLeft) ? m_ : n_;
  // printf("\nk:%d, b_one: %d, b_two: %d,c_one: %d, c_two: %d,m_: %d, n_:
  // %d\n", k, b_one,b_two, c_one,c_two,m_,n_);
  TestMatrixA(k, k, a_buffer, a_offset, a_ld);
  TestMatrixB(b_one, b_two, b_buffer, b_offset, b_ld);
  TestMatrixC(m_, n_, c_buffer, c_offset, c_ld);
  XsymmJm<float> xsymmJm(queue_, Routine::event_, "SYMM");
  xsymmJm.DoSymm(Layout::kColMajor, side_tmp, triangle_tmp, m_, n_, alpha,
                 a_buffer, a_offset, a_ld, b_buffer, b_offset, b_ld, beta,
                 c_buffer, c_offset, c_ld);
}
// =================================================================================================

// Compiles the templated class
template class Xsymm<half>;
template class Xsymm<float>;
template class Xsymm<double>;
template class Xsymm<float2>;
template class Xsymm<double2>;
// =================================================================================================

template <typename T>
XsymmJm<T>::XsymmJm(Queue &queue, EventPointer event, const std::string &name)
    : Routine(queue, event, name, {}, PrecisionValue<T>(), {},
              {
#include "../../kernels/level3/symm/symm_left_lower.opencl"
#include "../../kernels/level3/symm/symm_left_upper.opencl"
#include "../../kernels/level3/symm/symm_right_lower.opencl"
#include "../../kernels/level3/symm/symm_right_upper.opencl"
              }) {
}

// The main routine
template <typename T>
void XsymmJm<T>::DoSymm(const Layout layout, const Side side,
                        const Triangle triangle, const size_t m, const size_t n,
                        const T alpha, const Buffer<T> &a_buffer,
                        const size_t a_offset, const size_t a_ld,
                        const Buffer<T> &b_buffer, const size_t b_offset,
                        const size_t b_ld, const T beta,
                        const Buffer<T> &c_buffer, const size_t c_offset,
                        const size_t c_ld) {

  // Makes sure all dimensions are larger than zero
  if ((m == 0) || (n == 0)) {
    throw BLASError(StatusCode::kInvalidDimension);
  }

  // Computes the k dimension. This is based on whether or not the symmetric
  // matrix is A (on the left) or B (on the right) in the Xgemm routine.
  auto k = (side == Side::kLeft) ? m : n;

  // Checks for validity of the squared A matrix
  TestMatrixA(k, k, a_buffer, a_offset, a_ld);

  // Determines which kernel to run based on the layout (the Xgemm kernel
  // assumes column-major as default) and on whether we are dealing with an
  // upper or lower triangle of the symmetric matrix
  bool is_upper =
      ((triangle == Triangle::kUpper && layout != Layout::kRowMajor) ||
       (triangle == Triangle::kLower && layout == Layout::kRowMajor));
  auto kernel_name_normal = "";
  auto kernel_name_diagonal = "";
  bool bScalar = (a_ld % 128 == 0 && b_ld % 128 == 0 && c_ld % 128 == 0 &&
                  m % 128 == 0 && n % 128 == 0)
                     ? false
                     : true;

  if (bScalar) {
    if ((layout == Layout::kColMajor && triangle == Triangle::kLower &&
         side == Side::kLeft) ||
        (layout == Layout::kRowMajor && triangle == Triangle::kUpper &&
         side == Side::kRight)) {
      kernel_name_normal = "ssymm_left_lower_normal_no_aligned";
      kernel_name_diagonal = "ssymm_left_lower_diagonal_no_aligned";
    } else if ((layout == Layout::kColMajor && triangle == Triangle::kUpper &&
                side == Side::kLeft) ||
               (layout == Layout::kRowMajor && triangle == Triangle::kLower &&
                side == Side::kRight)) {
      kernel_name_normal = "ssymm_left_upper_normal_no_aligned";
      kernel_name_diagonal = "ssymm_left_upper_diagonal_no_aligned";
    } else if ((layout == Layout::kColMajor && triangle == Triangle::kLower &&
                side == Side::kRight) ||
               (layout == Layout::kRowMajor && triangle == Triangle::kUpper &&
                side == Side::kLeft)) {
      kernel_name_normal = "ssymm_right_lower_normal_no_aligned";
      kernel_name_diagonal = "ssymm_right_lower_diagonal_no_aligned";
    } else if ((layout == Layout::kColMajor && triangle == Triangle::kUpper &&
                side == Side::kRight) ||
               (layout == Layout::kRowMajor && triangle == Triangle::kLower &&
                side == Side::kLeft)) {
      kernel_name_normal = "ssymm_right_upper_normal_no_aligned";
      kernel_name_diagonal = "ssymm_right_upper_diagonal_no_aligned";
    }
  } else {
    if ((layout == Layout::kColMajor && triangle == Triangle::kLower &&
         side == Side::kLeft) ||
        (layout == Layout::kRowMajor && triangle == Triangle::kUpper &&
         side == Side::kRight)) {
      kernel_name_normal = "ssymm_left_lower_normal";
      kernel_name_diagonal = "ssymm_left_lower_diagonal";
    } else if ((layout == Layout::kColMajor && triangle == Triangle::kUpper &&
                side == Side::kLeft) ||
               (layout == Layout::kRowMajor && triangle == Triangle::kLower &&
                side == Side::kRight)) {
      kernel_name_normal = "ssymm_left_upper_normal";
      kernel_name_diagonal = "ssymm_left_upper_diagonal";
    } else if ((layout == Layout::kColMajor && triangle == Triangle::kLower &&
                side == Side::kRight) ||
               (layout == Layout::kRowMajor && triangle == Triangle::kUpper &&
                side == Side::kLeft)) {
      kernel_name_normal = "ssymm_right_lower_normal";
      kernel_name_diagonal = "ssymm_right_lower_diagonal";
    } else if ((layout == Layout::kColMajor && triangle == Triangle::kUpper &&
                side == Side::kRight) ||
               (layout == Layout::kRowMajor && triangle == Triangle::kLower &&
                side == Side::kLeft)) {
      kernel_name_normal = "ssymm_right_upper_normal";
      kernel_name_diagonal = "ssymm_right_upper_diagonal";
    }
  }
  // printf("kernel_name: %s\n", kernel_name_normal);
  // printf("kernel_name: %s\n", kernel_name_diagonal);
  std::vector<Event> event_wait_list;
  // Creates a general matrix from the symmetric matrix to be able to run the
  // regular Xgemm routine afterwards
  auto kernel_diagonal = Kernel(program_, kernel_name_diagonal);

  if (side == Side::kLeft) {
    // Sets the arguments for the symmetric-to-squared kernel
    kernel_diagonal.SetArgument(0, static_cast<int>(m));
    kernel_diagonal.SetArgument(1, static_cast<int>(n));
    kernel_diagonal.SetArgument(2, static_cast<int>(k));
    kernel_diagonal.SetArgument(3, static_cast<T>(alpha));
    kernel_diagonal.SetArgument(4, static_cast<T>(beta));
    kernel_diagonal.SetArgument(5, a_buffer());
    kernel_diagonal.SetArgument(6, static_cast<int>(a_offset));
    kernel_diagonal.SetArgument(7, static_cast<int>(a_ld));
    kernel_diagonal.SetArgument(8, b_buffer());
    kernel_diagonal.SetArgument(9, static_cast<int>(b_offset));
    kernel_diagonal.SetArgument(10, static_cast<int>(b_ld));
    kernel_diagonal.SetArgument(11, c_buffer());
    kernel_diagonal.SetArgument(12, static_cast<int>(c_offset));
    kernel_diagonal.SetArgument(13, static_cast<int>(c_ld));

    const int WGDM = 128;
    const int WGDN = 128;
    const int MDIMCD = 16;
    const int NDIMCD = 16;
    const auto global = std::vector<size_t>{(Ceil(m, WGDM) * MDIMCD) / WGDM,
                                            (Ceil(n, WGDN) * NDIMCD) / WGDN};
    const auto local = std::vector<size_t>{MDIMCD, NDIMCD};
    auto event = Event();
    RunKernel(kernel_diagonal, queue_, device_, global, local, event.pointer());
    event_wait_list.push_back(event);
    event.WaitForCompletion();

    auto kernel_normal = Kernel(program_, kernel_name_normal);

    // Sets the arguments for the symmetric-to-squared kernel
    kernel_normal.SetArgument(0, static_cast<int>(m));
    kernel_normal.SetArgument(1, static_cast<int>(n));
    kernel_normal.SetArgument(2, static_cast<int>(k));
    kernel_normal.SetArgument(3, static_cast<T>(alpha));
    kernel_normal.SetArgument(4, static_cast<T>(1));
    kernel_normal.SetArgument(5, a_buffer());
    kernel_normal.SetArgument(6, static_cast<int>(a_offset));
    kernel_normal.SetArgument(7, static_cast<int>(a_ld));
    kernel_normal.SetArgument(8, b_buffer());
    kernel_normal.SetArgument(9, static_cast<int>(b_offset));
    kernel_normal.SetArgument(10, static_cast<int>(b_ld));
    kernel_normal.SetArgument(11, c_buffer());
    kernel_normal.SetArgument(12, static_cast<int>(c_offset));
    kernel_normal.SetArgument(13, static_cast<int>(c_ld));

    RunKernel(kernel_normal, queue_, device_, global, local, event_,
              event_wait_list);
  } else {
    // Sets the arguments for the symmetric-to-squared kernel
    kernel_diagonal.SetArgument(0, static_cast<int>(m));
    kernel_diagonal.SetArgument(1, static_cast<int>(n));
    kernel_diagonal.SetArgument(2, static_cast<int>(k));
    kernel_diagonal.SetArgument(3, static_cast<T>(alpha));
    kernel_diagonal.SetArgument(4, static_cast<T>(beta));
    kernel_diagonal.SetArgument(5, b_buffer());
    kernel_diagonal.SetArgument(6, static_cast<int>(b_offset));
    kernel_diagonal.SetArgument(7, static_cast<int>(b_ld));
    kernel_diagonal.SetArgument(8, a_buffer());
    kernel_diagonal.SetArgument(9, static_cast<int>(a_offset));
    kernel_diagonal.SetArgument(10, static_cast<int>(a_ld));
    kernel_diagonal.SetArgument(11, c_buffer());
    kernel_diagonal.SetArgument(12, static_cast<int>(c_offset));
    kernel_diagonal.SetArgument(13, static_cast<int>(c_ld));

    const int WGDM = 128;
    const int WGDN = 128;
    const int MDIMCD = 16;
    const int NDIMCD = 16;
    const auto global = std::vector<size_t>{(Ceil(m, WGDM) * MDIMCD) / WGDM,
                                            (Ceil(n, WGDN) * NDIMCD) / WGDN};
    const auto local = std::vector<size_t>{MDIMCD, NDIMCD};
    auto event = Event();
    RunKernel(kernel_diagonal, queue_, device_, global, local, event.pointer());
    event_wait_list.push_back(event);
    event.WaitForCompletion();

    auto kernel_normal = Kernel(program_, kernel_name_normal);

    // Sets the arguments for the symmetric-to-squared kernel
    kernel_normal.SetArgument(0, static_cast<int>(m));
    kernel_normal.SetArgument(1, static_cast<int>(n));
    kernel_normal.SetArgument(2, static_cast<int>(k));
    kernel_normal.SetArgument(3, static_cast<T>(alpha));
    kernel_normal.SetArgument(4, static_cast<T>(1));
    kernel_normal.SetArgument(5, b_buffer());
    kernel_normal.SetArgument(6, static_cast<int>(b_offset));
    kernel_normal.SetArgument(7, static_cast<int>(b_ld));
    kernel_normal.SetArgument(8, a_buffer());
    kernel_normal.SetArgument(9, static_cast<int>(a_offset));
    kernel_normal.SetArgument(10, static_cast<int>(a_ld));
    kernel_normal.SetArgument(11, c_buffer());
    kernel_normal.SetArgument(12, static_cast<int>(c_offset));
    kernel_normal.SetArgument(13, static_cast<int>(c_ld));

    RunKernel(kernel_normal, queue_, device_, global, local, event_,
              event_wait_list);
  }
}

// =================================================================================================

// Compiles the templated class
template class XsymmJm<half>;
template class XsymmJm<float>;
template class XsymmJm<double>;
template class XsymmJm<float2>;
template class XsymmJm<double2>;
// =================================================================================================
} // namespace clblast
