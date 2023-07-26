
// =================================================================================================
// This file is part of the CLBlast project. The project is licensed under
// Apache Version 2.0. This project loosely follows the Google C++ styleguide
// and uses a tab-size of two spaces and a max- width of 100 characters per
// line.
//
// Author(s):
//   Cedric Nugteren <www.cedricnugteren.nl>
//
// This file implements the Xtrmm class (see the header for information about
// the class).
//
// =================================================================================================

#include "routines/level3/xtrmm.hpp"

#include "cache.hpp"
#include <chrono>
#include <iostream>
#include <stdlib.h>
#include <string>
#include <vector>

#include "../../kernels/level3/cgemm/RuntimeContract.hpp"
#include "../../kernels/level3/ctrmm/ICTRMMKernel.hpp"

namespace {

using namespace clblast;

bool IsRNNN(Layout layout, Side side, Transpose a_transpose) {
  return (side == Side::kRight && layout == Layout::kColMajor &&
          a_transpose == Transpose::kNo) ||
         (side == Side::kLeft && layout == Layout::kRowMajor &&
          a_transpose == Transpose::kNo);
}

bool IsRNTN(Layout layout, Side side, Transpose a_transpose) {
  return (side == Side::kRight && layout == Layout::kColMajor &&
          (a_transpose == Transpose::kYes ||
           a_transpose == Transpose::kConjugate)) ||
         (side == Side::kLeft && layout == Layout::kRowMajor &&
          (a_transpose == Transpose::kYes ||
           a_transpose == Transpose::kConjugate));
}

bool IsLNNN(Layout layout, Side side, Transpose a_transpose) {
  return (side == Side::kRight && layout == Layout::kRowMajor &&
          a_transpose == Transpose::kNo) ||
         (side == Side::kLeft && layout == Layout::kColMajor &&
          a_transpose == Transpose::kNo);
}

bool IsLTNN(Layout layout, Side side, Transpose a_transpose) {
  return (side == Side::kLeft && layout == Layout::kColMajor &&
          (a_transpose == Transpose::kYes ||
           a_transpose == Transpose::kConjugate)) ||
         (side == Side::kRight && layout == Layout::kRowMajor &&
          (a_transpose == Transpose::kYes ||
           a_transpose == Transpose::kConjugate));
}
} // namespace

namespace clblast {
// =================================================================================================

// Constructor: forwards to base class constructor
template <typename T>
Xtrmm<T>::Xtrmm(Queue &queue, EventPointer event, const std::string &name)
    : Xgemm<T>(queue, event, name) {}

// half specialization
// =================================================================================================
template <>
void XtrmmJm<half>::DoTrmm(const Layout layout, const Side side,
                           const Triangle triangle, const Transpose a_transpose,
                           const Diagonal diagonal, const size_t m,
                           const size_t n, const half alpha,
                           const Buffer<half> &a_buffer, const size_t a_offset,
                           const size_t a_ld, const Buffer<half> &b_buffer,
                           const size_t b_offset, const size_t b_ld) {
  utility::RuntimeContract rtc;

  // std::cerr << "XtrmmJm<half>::DoTrmm" << std::endl;

  eventWaitList_.clear();

  /**
   * @brief Tria
   *
   */
  // Determines which kernel to run based on the layout (the Xgemm kernel
  // assumes column-major as default) and on whether we are dealing with an
  // upper or lower triangle of the triangular matrix
  bool is_upper =
      ((triangle == Triangle::kUpper && layout != Layout::kRowMajor) ||
       (triangle == Triangle::kLower && layout == Layout::kRowMajor));
  // bool is_upper = (triangle == Triangle::kUpper);
  // auto kernel_name = (is_upper) ? "TriaUpperToSquared" :
  // "TriaLowerToSquared";
  auto kernel_name =
      (is_upper) ? "TriaUpperToSquaredV2" : "TriaLowerToSquaredV2";

  // Determines whether or not the triangular matrix is unit-diagonal
  auto unit_diagonal = (diagonal == Diagonal::kUnit) ? true : false;

  // Temporary buffer for a copy of the triangular matrix
  auto k = (side == Side::kLeft) ? m : n;
  auto temp_triangular = Buffer<half>(context_, k * k);

  // Creates a general matrix from the triangular matrix to be able to run the
  // regular Xgemm routine afterwards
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

  // Uses the common padding kernel's thread configuration. This is allowed,
  // since the triangular-to-squared kernel uses the same parameters.
  const size_t PAD_WPTX = 1;
  const size_t PAD_DIMX = 8;
  const size_t PAD_WPTY = 1;
  const size_t PAD_DIMY = 8;
  // auto global =
  //     std::vector<size_t>{Ceil(CeilDiv(k, db_["PAD_WPTX"]), db_["PAD_DIMX"]),
  //                         Ceil(CeilDiv(k, db_["PAD_WPTY"]),
  //                         db_["PAD_DIMY"])};
  // std::cerr << "PAD_WPTX" << db_["PAD_WPTX"]  << std::endl;
  // std::cerr << "PAD_DIMX" << db_["PAD_DIMX"]  << std::endl;
  // std::cerr << "PAD_WPTY" << db_["PAD_WPTY"]  << std::endl;
  // std::cerr << "PAD_DIMY" << db_["PAD_DIMY"]  << std::endl;
  // auto local = std::vector<size_t>{db_["PAD_DIMX"], db_["PAD_DIMY"]};
  auto global = std::vector<size_t>{Ceil(CeilDiv(k, PAD_WPTX), PAD_DIMX),
                                    Ceil(CeilDiv(k, PAD_WPTY), PAD_DIMY)};
  auto local = std::vector<size_t>{PAD_DIMX, PAD_DIMY};
  auto kernelEvent = Event();
  RunKernel(kernel, queue_, device_, global, local, kernelEvent.pointer());
  eventWaitList_.push_back(kernelEvent);

  /**
   * @brief ctrmm
   *
   */
  bool is_unit_diagonal_ = (diagonal == Diagonal::kUnit);
  // col major
  bool is_upper_ = (triangle == Triangle::kUpper);
  bool is_left_ = side == Side::kLeft;
  size_t m_ = m;
  size_t n_ = n;
  size_t k_ = is_left_ ? m : n;
  const half beta_ = ConstantZero<half>();
  const half alpha_ = alpha;

  Buffer<half> a_buffer_ = temp_triangular;
  size_t a_offset_ = 0;
  size_t a_ld_ = k;
  Transpose a_transpose_ = a_transpose;
  Buffer<half> b_buffer_ = b_buffer;
  size_t b_offset_ = b_offset;
  size_t b_ld_ = b_ld;
  Transpose b_transpose_ = Transpose::kNo;
  Buffer<half> c_buffer_ = b_buffer;
  size_t c_offset_ = b_offset;
  size_t c_ld_ = b_ld;
  Transpose c_transpose_ = Transpose::kNo;
  if (!is_left_) {
    a_buffer_ = b_buffer;
    a_offset_ = b_offset;
    a_ld_ = b_ld;
    a_transpose_ = Transpose::kNo;
    b_buffer_ = temp_triangular;
    b_offset_ = 0;
    b_ld_ = k;
    b_transpose_ = a_transpose;
  }

  // TODO 行列变换
  if (layout == Layout::kRowMajor) {
    is_upper_ = !is_upper_;
    is_left_ = !is_left_;

    std::swap(m_, n_);
    std::swap(a_buffer_, b_buffer_);
    std::swap(a_offset_, b_offset_);
    std::swap(a_ld_, b_ld_);
    std::swap(a_transpose_, b_transpose_);
  }

  // Sets the tile sizes
  const size_t WGDM = 128;
  const size_t WGDN = 128;
  const size_t WGDK = 32;
  const size_t MDIMCD = 16;
  const size_t NDIMCD = 16;
  const int INDIRECT = 512;
  // Calculates the ceiled versions of m, n, and k
  size_t m_ceiled = Ceil(m_, WGDM);
  size_t n_ceiled = Ceil(n_, WGDN);
  size_t k_ceiled = Ceil(k_, WGDK);
  auto global_1_ = std::vector<size_t>{(m_ceiled * MDIMCD) / WGDM,
                                       (n_ceiled * NDIMCD) / WGDN};
  auto local_1_ = std::vector<size_t>{MDIMCD, NDIMCD};
  int block_mn_ = 1;
  // kernel
  std::string kernel_name_ = "";
  if (is_left_) {
    if (a_transpose_ == Transpose::kNo) { // B = A * B == B = A * B == NNN
      block_mn_ = global_1_[0] / local_1_[0];
      global_1_[0] = local_1_[0];
      kernel_name_ = "htrmm_left_nn";
    } else if (a_transpose_ ==
               Transpose::kYes) { // B = OpT(A) * B == B = OpT(A) * B == TNN
      block_mn_ = global_1_[0] / local_1_[0];
      global_1_[0] = local_1_[0];
      kernel_name_ = "hgemm_left_tn";
    }
  } else {
    if (b_transpose_ == Transpose::kNo) { // B = B * A == B = B * A == NNN
      block_mn_ = global_1_[1] / local_1_[1];
      global_1_[1] = local_1_[1];
      kernel_name_ = "htrmm_right_nn";
    } else if (b_transpose_ ==
               Transpose::kYes) { // B = B * OpT(A) == B = B * OpT(A) == NTN
      block_mn_ = global_1_[1] / local_1_[1];
      global_1_[1] = local_1_[1];
      kernel_name_ = "htrmm_right_nt";
    }
  }
  if (a_ld_ % 8 == 0 && b_ld_ % 8 == 0 && a_offset_ % 8 == 0 &&
      b_offset_ % 8 == 0 && k_ % 32 == 0) {
    kernel_name_ += "_vv";
  }
  // std::cerr << "kernel_name_ = " << kernel_name_ << std::endl;

  if (!kernel_name_.empty()) {
    auto kernel = Kernel(program_, kernel_name_);

    auto args = 0;
    kernel.SetArgument(args++, (int)m_);
    kernel.SetArgument(args++, (int)n_);
    kernel.SetArgument(args++, (int)k_); // k = m
    kernel.SetArgument(args++, alpha_);
    kernel.SetArgument(args++, beta_);

    kernel.SetArgument(args++, a_buffer_());
    kernel.SetArgument(args++, static_cast<int>(a_offset_));
    kernel.SetArgument(args++, static_cast<int>(a_ld_));
    kernel.SetArgument(args++, b_buffer_());
    kernel.SetArgument(args++, static_cast<int>(b_offset_));
    kernel.SetArgument(args++, static_cast<int>(b_ld_));
    kernel.SetArgument(args++, c_buffer_());
    kernel.SetArgument(args++, static_cast<int>(c_offset_));
    kernel.SetArgument(args++, static_cast<int>(c_ld_));
    kernel.SetArgument(args++, static_cast<int>(a_transpose_));
    kernel.SetArgument(args++, static_cast<int>(b_transpose_));
    kernel.SetArgument(args++, static_cast<int>(block_mn_));
    // kernel.SetArgument(args++, static_cast<int>(0));
    // kernel.SetArgument(17, static_cast<int>(a_conjugate_));
    // kernel.SetArgument(18, static_cast<int>(b_conjugate_));

    RunKernel(kernel, queue_, device_, global_1_, local_1_, event_,
              eventWaitList_);
    // kernelEvent.WaitForCompletion();
    // std::printf("WaitFOREV = %s\n", kname);
    return;
  }

  // if prev code covers all cases, then...
  rtc.Error("this part of code is supposed to be unreachable.");
  return;
}

// specialization for half
template <>
void Xtrmm<half>::DoTrmm(const Layout layout, const Side side,
                         const Triangle triangle, const Transpose a_transpose,
                         const Diagonal diagonal, const size_t m,
                         const size_t n, const half alpha,
                         const Buffer<half> &a_buffer, const size_t a_offset,
                         const size_t a_ld, const Buffer<half> &b_buffer,
                         const size_t b_offset, const size_t b_ld) {
  utility::RuntimeContract rtc;
  // Makes sure all dimensions are larger than zero
  if ((m == 0) || (n == 0)) {
    throw BLASError(StatusCode::kInvalidDimension);
  }

  // Computes the k dimension. This is based on whether or not matrix is A
  // (on the left) or B (on the right) in the Xgemm routine.
  auto k = (side == Side::kLeft) ? m : n;
  // Checks for validity of the triangular A matrix
  TestMatrixA(k, k, a_buffer, a_offset, a_ld);
  // Checks for validity of the input/output B matrix
  const auto b_one = (layout == Layout::kRowMajor) ? n : m;
  const auto b_two = (layout == Layout::kRowMajor) ? m : n;
  TestMatrixB(b_one, b_two, b_buffer, b_offset, b_ld);

  bool has_support = IsLTNN(layout, side, a_transpose) ||
                     IsLNNN(layout, side, a_transpose) ||
                     IsRNTN(layout, side, a_transpose) ||
                     IsRNNN(layout, side, a_transpose);
  // bool has_support = IsLNNN(layout, side, a_transpose) || IsLNNN(layout, side, a_transpose) ||
  //                    IsRNNN(layout, side, a_transpose);
  // bool has_support = IsLNNN(layout, side, a_transpose) || IsLNNN(layout, side, a_transpose);
  if (has_support) {
    std::string build_option = "";
    std::string clBlast_build_option = "CLBLAST_BUILD_OPTIONS";
    std::string option_str = "";
    const bool is_upper =
        ((triangle == Triangle::kUpper && layout != Layout::kRowMajor) ||
         (triangle == Triangle::kLower && layout == Layout::kRowMajor));
    if (!is_upper) {
      option_str += std::string("-D_LOWER ");
    }
    option_str += std::string("-DROUTINE_TRMM_V2 ");
    setenv(clBlast_build_option.c_str(), option_str.c_str(), 1);

    //"Copy", "Pad", "Transpose", "Padtranspose", "Xgemm", "XgemmDirect",
    //"GemmRoutine"
    auto xtrmmJm_instance =
        XtrmmJm<half>(option_str.c_str(), // no additional option required.
                      queue_, Routine::event_, std::string(""), {},
                      PrecisionValue<half>(), {},
                      {
#include "../../kernels/level3/convert_triangular_v2.opencl"
#include "../../kernels/level3/htrmm/htrmm_common.opencl"
#include "../../kernels/level3/htrmm/htrmm_common_vv.opencl"
#include "../../kernels/level3/htrmm/htrmm_indirect.opencl"
#include "../../kernels/level3/htrmm/htrmm_kernel_vv.opencl"
#include "../../kernels/level3/htrmm/htrmm_left_nn.opencl"
#include "../../kernels/level3/htrmm/htrmm_left_tn.opencl"
#include "../../kernels/level3/htrmm/htrmm_right_nn.opencl"
#include "../../kernels/level3/htrmm/htrmm_right_nt.opencl"
                      });
    xtrmmJm_instance.DoTrmm(layout, side, triangle, a_transpose, diagonal, m, n,
                            alpha, a_buffer, a_offset, a_ld, b_buffer, b_offset,
                            b_ld);
    return;
  }
  // if prev code covers all cases, then...
  // rtc.Error("this part of code is supposed to be unreachable.");

  // switch to default implementation.
  // std::cerr << "Xtrmm<half>::DoTrmm: fallback to default implementation."
  // << std::endl;
  DoTrmmDefault(layout, side, triangle, a_transpose, diagonal, m, n, alpha,
                a_buffer, a_offset, a_ld, b_buffer, b_offset, b_ld);
}
// =================================================================================================

// float2 specialization
#if 0
template <>
void XtrmmJm<float2>::DoTrmm(
    const Layout layout, const Side side, const Triangle triangle,
    const Transpose a_transpose, const Diagonal diagonal, const size_t m,
    const size_t n, const float2 alpha, const Buffer<float2> &a_buffer,
    const size_t a_offset, const size_t a_ld, const Buffer<float2> &b_buffer,
    const size_t b_offset, const size_t b_ld) {
  utility::RuntimeContract rtc;
  auto &ktype = ICTRMMKernel::GetKernel(triangle, side, a_transpose, diagonal);

  auto kname =
      ktype.GetKernelNameByArg(layout, a_transpose, side, triangle, diagonal, m,
                               n, a_ld, b_ld, a_offset, b_offset);

  if (kname) {
    auto kernel = Kernel(program_, kname);

    auto args = 0;
    kernel.SetArgument(args++, (int)m);
    kernel.SetArgument(args++, (int)n);
    kernel.SetArgument(args++, (int)m); // k = m

    kernel.SetArgument(args++, a_buffer()); // mat A
    kernel.SetArgument(args++, b_buffer()); // mat B
    kernel.SetArgument(args++, b_buffer()); // mat C (output), aka mat B.

    kernel.SetArgument(args++, (int)a_ld);
    kernel.SetArgument(args++, (int)b_ld);
    kernel.SetArgument(args++, (int)b_ld); // k = m

    kernel.SetArgument(args++, alpha.real());
    kernel.SetArgument(args++, alpha.imag());

    kernel.SetArgument(args++, 0); // cmem phase, ignored in kernel
    kernel.SetArgument(args++, alpha != float2{1.0}); // alpha phase
    kernel.SetArgument(args++, 0); // beta phase, ignored in kernel
    kernel.SetArgument(args++, 1); // compute phase, always true

    kernel.SetArgument(
        args++,
        ktype.GetAConjSign(
            a_transpose)); // conjugate sign adjustment for imag part, A.
    kernel.SetArgument(
        args++,
        ktype.GetBConjSign(Transpose::kNo)); // conjugate sign adjustment for
                                             // imag part, B is always N.
    kernel.SetArgument(
        args++,
        (int)(diagonal == Diagonal::kUnit)); // diagonal phase, force elements
                                             // on diagonal to be unit.

    const auto global_dim = ktype.GetGlobalDim(m, n);
    const auto block_dim = ktype.GetBlockDim(m, n);

    // std::printf("KName = %s\n", kname);
    auto kernelEvent = Event();
    RunKernel(kernel, queue_, device_,
              std::vector<size_t>{global_dim[0], global_dim[1]},
              std::vector<size_t>{block_dim[0], block_dim[1]},
              kernelEvent.pointer());

    kernelEvent.WaitForCompletion();
    // std::printf("WaitFOREV = %s\n", kname);
    return;
  }
  // if prev code covers all cases, then...
  rtc.Error("this part of code is supposed to be unreachable.");
}
#else
template <>
void XtrmmJm<float2>::DoTrmm(
    const Layout layout, const Side side, const Triangle triangle,
    const Transpose a_transpose, const Diagonal diagonal, const size_t m,
    const size_t n, const float2 alpha, const Buffer<float2> &a_buffer,
    const size_t a_offset, const size_t a_ld, const Buffer<float2> &b_buffer,
    const size_t b_offset, const size_t b_ld) {
  utility::RuntimeContract rtc;

  eventWaitList_.clear();

  /**
   * @brief Tria
   *
   */
  // Determines which kernel to run based on the layout (the Xgemm kernel
  // assumes column-major as default) and on whether we are dealing with an
  // upper or lower triangle of the triangular matrix
  bool is_upper =
      ((triangle == Triangle::kUpper && layout != Layout::kRowMajor) ||
       (triangle == Triangle::kLower && layout == Layout::kRowMajor));
  // bool is_upper = (triangle == Triangle::kUpper);
  // auto kernel_name = (is_upper) ? "TriaUpperToSquared" :
  // "TriaLowerToSquared";
  auto kernel_name =
      (is_upper) ? "TriaUpperToSquaredV2" : "TriaLowerToSquaredV2";

  // Determines whether or not the triangular matrix is unit-diagonal
  auto unit_diagonal = (diagonal == Diagonal::kUnit) ? true : false;

  // Temporary buffer for a copy of the triangular matrix
  auto k = (side == Side::kLeft) ? m : n;
  auto temp_triangular = Buffer<float2>(context_, k * k);

  // Creates a general matrix from the triangular matrix to be able to run
  // the regular Xgemm routine afterwards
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

  // Uses the common padding kernel's thread configuration. This is allowed,
  // since the triangular-to-squared kernel uses the same parameters.
  const size_t PAD_WPTX = 1;
  const size_t PAD_DIMX = 8;
  const size_t PAD_WPTY = 1;
  const size_t PAD_DIMY = 8;
  // auto global =
  //     std::vector<size_t>{Ceil(CeilDiv(k, db_["PAD_WPTX"]),
  //     db_["PAD_DIMX"]),
  //                         Ceil(CeilDiv(k, db_["PAD_WPTY"]),
  //                         db_["PAD_DIMY"])};
  // std::cerr << "PAD_WPTX" << db_["PAD_WPTX"]  << std::endl;
  // std::cerr << "PAD_DIMX" << db_["PAD_DIMX"]  << std::endl;
  // std::cerr << "PAD_WPTY" << db_["PAD_WPTY"]  << std::endl;
  // std::cerr << "PAD_DIMY" << db_["PAD_DIMY"]  << std::endl;
  // auto local = std::vector<size_t>{db_["PAD_DIMX"], db_["PAD_DIMY"]};
  auto global = std::vector<size_t>{Ceil(CeilDiv(k, PAD_WPTX), PAD_DIMX),
                                    Ceil(CeilDiv(k, PAD_WPTY), PAD_DIMY)};
  auto local = std::vector<size_t>{PAD_DIMX, PAD_DIMY};
  auto kernelEvent = Event();
  RunKernel(kernel, queue_, device_, global, local, kernelEvent.pointer());
  eventWaitList_.push_back(kernelEvent);

  /**
   * @brief ctrmm
   *
   */
  bool is_unit_diagonal_ = (diagonal == Diagonal::kUnit);
  // col major
  bool is_upper_ = (triangle == Triangle::kUpper);
  bool is_left_ = side == Side::kLeft;
  size_t m_ = m;
  size_t n_ = n;
  size_t k_ = is_left_ ? m : n;
  const float2 beta_ = ConstantZero<float2>();
  const float2 alpha_ = alpha;

  Buffer<float2> a_buffer_ = temp_triangular;
  size_t a_offset_ = 0;
  size_t a_ld_ = k;
  Transpose a_transpose_ = a_transpose;
  Buffer<float2> b_buffer_ = b_buffer;
  size_t b_offset_ = b_offset;
  size_t b_ld_ = b_ld;
  Transpose b_transpose_ = Transpose::kNo;
  Buffer<float2> c_buffer_ = b_buffer;
  size_t c_offset_ = b_offset;
  size_t c_ld_ = b_ld;
  Transpose c_transpose_ = Transpose::kNo;
  if (!is_left_) {
    a_buffer_ = b_buffer;
    a_offset_ = b_offset;
    a_ld_ = b_ld;
    a_transpose_ = Transpose::kNo;
    b_buffer_ = temp_triangular;
    b_offset_ = 0;
    b_ld_ = k;
    b_transpose_ = a_transpose;
  }

  // TODO 行列变换
  if (layout == Layout::kRowMajor) {
    is_upper_ = !is_upper_;
    is_left_ = !is_left_;

    std::swap(m_, n_);
    std::swap(a_buffer_, b_buffer_);
    std::swap(a_offset_, b_offset_);
    std::swap(a_ld_, b_ld_);
    std::swap(a_transpose_, b_transpose_);
  }

  // kernel
  auto &ktype_ = ICTRMMKernel::GetKernel(is_left_, a_transpose);
  auto kname_ =
      ktype_.GetKernelNameByArg(m_, n_, a_ld_, b_ld_, a_offset_, b_offset_);
  if (kname_) {
    auto kernel = Kernel(program_, kname_);

    auto args = 0;
    kernel.SetArgument(args++, (int)m_);
    kernel.SetArgument(args++, (int)n_);
    kernel.SetArgument(args++, (int)k_); // k = m

    kernel.SetArgument(args++, a_buffer_()); // mat A
    kernel.SetArgument(args++, b_buffer_()); // mat B
    kernel.SetArgument(args++, c_buffer_()); // mat C

    kernel.SetArgument(args++, (int)a_ld_);
    kernel.SetArgument(args++, (int)b_ld_);
    kernel.SetArgument(args++, (int)c_ld_); // k = m

    kernel.SetArgument(args++, alpha_.real());
    kernel.SetArgument(args++, alpha_.imag());

    kernel.SetArgument(args++, 0); // cmem phase, ignored in kernel
    kernel.SetArgument(args++, alpha_ != float2{1.0}); // alpha phase
    kernel.SetArgument(args++, 0); // beta phase, ignored in kernel
    kernel.SetArgument(args++, 1); // compute phase, always true

    kernel.SetArgument(
        args++,
        ktype_.GetAConjSign(
            a_transpose_)); // conjugate sign adjustment for imag part, A.
    kernel.SetArgument(
        args++,
        ktype_.GetBConjSign(b_transpose_)); // conjugate sign adjustment for
                                            // imag part, B is always N.
    // kernel.SetArgument(
    //     args++,
    //     (int)(is_unit_diagonal_)); // diagonal phase, force elements
    //                                // on diagonal to be unit.

    const auto global_dim = ktype_.GetGlobalDim(m_, n_);
    const auto block_dim = ktype_.GetBlockDim(m_, n_);

    // std::printf("KName = %s\n", kname);
    // auto kernelEvent = Event();

    RunKernel(kernel, queue_, device_,
              std::vector<size_t>{global_dim[0], global_dim[1]},
              std::vector<size_t>{block_dim[0], block_dim[1]}, event_,
              eventWaitList_);

    // kernelEvent.WaitForCompletion();
    // std::printf("WaitFOREV = %s\n", kname);
    return;
  }

  // if prev code covers all cases, then...
  rtc.Error("this part of code is supposed to be unreachable.");
  return;
}
#endif

// specialization for float2
template <>
void Xtrmm<float2>::DoTrmm(const Layout layout, const Side side,
                           const Triangle triangle, const Transpose a_transpose,
                           const Diagonal diagonal, const size_t m,
                           const size_t n, const float2 alpha,
                           const Buffer<float2> &a_buffer,
                           const size_t a_offset, const size_t a_ld,
                           const Buffer<float2> &b_buffer,
                           const size_t b_offset, const size_t b_ld) {
  utility::RuntimeContract rtc;
  // Makes sure all dimensions are larger than zero
  if ((m == 0) || (n == 0)) {
    throw BLASError(StatusCode::kInvalidDimension);
  }

  // Computes the k dimension. This is based on whether or not matrix is A
  // (on the left) or B (on the right) in the Xgemm routine.
  auto k = (side == Side::kLeft) ? m : n;
  // Checks for validity of the triangular A matrix
  TestMatrixA(k, k, a_buffer, a_offset, a_ld);
  // Checks for validity of the input/output B matrix
  const auto b_one = (layout == Layout::kRowMajor) ? n : m;
  const auto b_two = (layout == Layout::kRowMajor) ? m : n;
  TestMatrixB(b_one, b_two, b_buffer, b_offset, b_ld);

  bool has_support =
      IsLTNN(layout, side, a_transpose) || IsLNNN(layout, side, a_transpose) ||
      IsRNTN(layout, side, a_transpose) || IsRNNN(layout, side, a_transpose);
  // bool has_support = IsLNNN(layout, side, a_transpose);
  if (has_support) {
    std::string build_option = "";
    std::string clBlast_build_option = "CLBLAST_BUILD_OPTIONS";
    std::string option_str = "";
    const bool is_upper =
        ((triangle == Triangle::kUpper && layout != Layout::kRowMajor) ||
         (triangle == Triangle::kLower && layout == Layout::kRowMajor));
    if (!is_upper) {
      option_str += std::string("-D_LOWER ");
    }
    option_str += std::string("-DROUTINE_TRMM_V2 ");
    setenv(clBlast_build_option.c_str(), option_str.c_str(), 1);

    //"Copy", "Pad", "Transpose", "Padtranspose", "Xgemm", "XgemmDirect",
    //"GemmRoutine"
    auto xtrmmJm_instance = XtrmmJm<float2>(
        option_str.c_str(), // no additional option required.
        queue_, Routine::event_, std::string(""), {}, PrecisionValue<float2>(),
        {},
        {
// #include "../../kernels/level3/level3.opencl"
// ////////////////////////////////////////////
#include "../../kernels/level3/convert_triangular_v2.opencl"
            , // separated in multiple parts to prevent C1091 in MSVC 2013

            ICTRMMKernel::GetKernel<true, Transpose::kNo>().GetCLSource(),
            ICTRMMKernel::GetKernel<true, Transpose::kYes>().GetCLSource(),
            ICTRMMKernel::GetKernel<false, Transpose::kNo>().GetCLSource(),
            ICTRMMKernel::GetKernel<false, Transpose::kYes>().GetCLSource()

        });
    xtrmmJm_instance.DoTrmm(layout, side, triangle, a_transpose, diagonal, m, n,
                            alpha, a_buffer, a_offset, a_ld, b_buffer, b_offset,
                            b_ld);
    return;
  }
  // if prev code covers all cases, then...
  // rtc.Error("this part of code is supposed to be unreachable.");

  // switch to default implementation.
  // std::cerr << "Xtrmm<float2>::DoTrmm: fallback to default
  // implementation."
  // << std::endl;
  DoTrmmDefault(layout, side, triangle, a_transpose, diagonal, m, n, alpha,
                a_buffer, a_offset, a_ld, b_buffer, b_offset, b_ld);
}

// specialization for float
template <>
void Xtrmm<float>::DoTrmm(const Layout layout, const Side side,
                          const Triangle triangle, const Transpose a_transpose,
                          const Diagonal diagonal, const size_t m,
                          const size_t n, const float alpha,
                          const Buffer<float> &a_buffer, const size_t a_offset,
                          const size_t a_ld, const Buffer<float> &b_buffer,
                          const size_t b_offset, const size_t b_ld) {
  utility::RuntimeContract rtc;
  // Makes sure all dimensions are larger than zero
  if ((m == 0) || (n == 0)) {
    throw BLASError(StatusCode::kInvalidDimension);
  }

  // Computes the k dimension. This is based on whether or not matrix is A
  // (on the left) or B (on the right) in the Xgemm routine.
  auto k = (side == Side::kLeft) ? m : n;
  // Checks for validity of the triangular A matrix
  TestMatrixA(k, k, a_buffer, a_offset, a_ld);
  // Checks for validity of the input/output B matrix
  const auto b_one = (layout == Layout::kRowMajor) ? n : m;
  const auto b_two = (layout == Layout::kRowMajor) ? m : n;
  TestMatrixB(b_one, b_two, b_buffer, b_offset, b_ld);

  /**
   * @brief C = A * B
   *
   * # B
   * ## m * n
   * # A
   * ## right side n * n
   * ## left side m * m
   *
   * col major
   * # right side B_ = B_ * Op(A_)
   * ## B_ = B_ * A_、B_ = B_ * OpT(A_)
   * # left side B_ = Op(A_) * B_
   * ## B_ = A_ * B_、B_ = OpT(A_) * B_
   *
   * # row major , 上三角要变成下三角， 左乘变成右乘，
   * ## 假如是A转置，A变为不转置， BC要转置
   * # right side B_ = B_ * Op(A_)
   * ## B_ = B_ * A_ == B_ = A_ * B_
   * ## B_ = B_ * OpT(A_) == B_ = OpT(A_) * B_
   * # left side B_ = Op(A_) * B_
   * ## B_ = A_ * B_ == B_ = B_ * A_
   * ## B_ = OpT(A_) * B_ == B_ = B_ * OpT(A_)
   */
  bool is_right_side_nnn_ =
      (side == Side::kRight && layout == Layout::kColMajor &&
       a_transpose == Transpose::kNo) ||
      (side == Side::kLeft && layout == Layout::kRowMajor &&
       a_transpose == Transpose::kNo);
  bool is_right_side_ntn_ =
      (side == Side::kRight && layout == Layout::kColMajor &&
       a_transpose == Transpose::kYes) ||
      (side == Side::kLeft && layout == Layout::kRowMajor &&
       a_transpose == Transpose::kYes);
  bool is_left_side_nnn_ =
      (side == Side::kRight && layout == Layout::kRowMajor &&
       a_transpose == Transpose::kNo) ||
      (side == Side::kLeft && layout == Layout::kColMajor &&
       a_transpose == Transpose::kNo);
  bool is_left_side_tnn_ =
      (side == Side::kLeft && layout == Layout::kColMajor &&
       a_transpose == Transpose::kYes) ||
      (side == Side::kRight && layout == Layout::kRowMajor &&
       a_transpose == Transpose::kYes);
  // always float in DoGemm<float>
  // bool is_float_ = typeid(T) == typeid(float);
  if ((is_right_side_nnn_ || is_right_side_ntn_ || is_left_side_nnn_ ||
       is_left_side_tnn_)) {
    std::string build_option = "";
    std::string clBlast_build_option = "CLBLAST_BUILD_OPTIONS";
    std::string option_str = "";
    bool is_upper =
        ((triangle == Triangle::kUpper && layout != Layout::kRowMajor) ||
         (triangle == Triangle::kLower && layout == Layout::kRowMajor));
    if (!is_upper) {
      option_str += std::string("-D_LOWER ");
    }
    if (diagonal == Diagonal::kUnit) {
      option_str += std::string("-D_UNIT ");
    }
    setenv(clBlast_build_option.c_str(), option_str.c_str(), 1);

    auto xtrmmJm =
        XtrmmJm<float>(option_str.c_str(), queue_, Routine::event_,
                       std::string(""), {}, PrecisionValue<float>(), {},
                       {
#include "../../kernels/level3/strmm_common.opencl"
#include "../../kernels/level3/strmm_left_nnn.opencl"
#include "../../kernels/level3/strmm_left_tnn.opencl"
#include "../../kernels/level3/strmm_right_nnn.opencl"
#include "../../kernels/level3/strmm_right_ntn.opencl"
                       });
    xtrmmJm.DoTrmm(layout, side, triangle, a_transpose, diagonal, m, n, alpha,
                   a_buffer, a_offset, a_ld, b_buffer, b_offset, b_ld);
    return;
  }

  // if prev code covers all cases, then...
  rtc.Error("this part of code is supposed to be unreachable.");

  // switch to default implementation.
  DoTrmmDefault(layout, side, triangle, a_transpose, diagonal, m, n, alpha,
                a_buffer, a_offset, a_ld, b_buffer, b_offset, b_ld);
}

// The main routine
template <typename T>
void Xtrmm<T>::DoTrmm(const Layout layout, const Side side,
                      const Triangle triangle, const Transpose a_transpose,
                      const Diagonal diagonal, const size_t m, const size_t n,
                      const T alpha, const Buffer<T> &a_buffer,
                      const size_t a_offset, const size_t a_ld,
                      const Buffer<T> &b_buffer, const size_t b_offset,
                      const size_t b_ld) {
  utility::RuntimeContract rtc;
  // if prev code covers all cases, then...
  // rtc.Error("this part of code is supposed to be unreachable.");

  // switch to default implementation.
  DoTrmmDefault(layout, side, triangle, a_transpose, diagonal, m, n, alpha,
                a_buffer, a_offset, a_ld, b_buffer, b_offset, b_ld);
}

template <typename T>
void Xtrmm<T>::DoTrmmDefault(const Layout layout, const Side side,
                             const Triangle triangle,
                             const Transpose a_transpose,
                             const Diagonal diagonal, const size_t m,
                             const size_t n, const T alpha,
                             const Buffer<T> &a_buffer, const size_t a_offset,
                             const size_t a_ld, const Buffer<T> &b_buffer,
                             const size_t b_offset, const size_t b_ld) {

  // Makes sure all dimensions are larger than zero
  if ((m == 0) || (n == 0)) {
    throw BLASError(StatusCode::kInvalidDimension);
  }

  // Computes the k dimension. This is based on whether or not matrix is A
  // (on the left) or B (on the right) in the Xgemm routine.
  auto k = (side == Side::kLeft) ? m : n;
  // Checks for validity of the triangular A matrix
  TestMatrixA(k, k, a_buffer, a_offset, a_ld);
  // Checks for validity of the input/output B matrix
  const auto b_one = (layout == Layout::kRowMajor) ? n : m;
  const auto b_two = (layout == Layout::kRowMajor) ? m : n;
  TestMatrixB(b_one, b_two, b_buffer, b_offset, b_ld);

  // Creates a copy of B to avoid overwriting input in GEMM while computing
  // output
  const auto b_size = (b_ld * (b_two - 1) + b_one + b_offset);
  auto b_buffer_copy = Buffer<T>(context_, b_size);
  b_buffer.CopyTo(queue_, b_size, b_buffer_copy);

  // Determines which kernel to run based on the layout (the Xgemm kernel
  // assumes column-major as default) and on whether we are dealing with an
  // upper or lower triangle of the triangular matrix
  bool is_upper =
      ((triangle == Triangle::kUpper && layout != Layout::kRowMajor) ||
       (triangle == Triangle::kLower && layout == Layout::kRowMajor));
  auto kernel_name = (is_upper) ? "TriaUpperToSquared" : "TriaLowerToSquared";

  // Determines whether or not the triangular matrix is unit-diagonal
  auto unit_diagonal = (diagonal == Diagonal::kUnit) ? true : false;

  // Temporary buffer for a copy of the triangular matrix
  auto temp_triangular = Buffer<T>(context_, k * k);

  // Creates a general matrix from the triangular matrix to be able to run
  // the regular Xgemm routine afterwards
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

  // Uses the common padding kernel's thread configuration. This is allowed,
  // since the triangular-to-squared kernel uses the same parameters.
  auto global =
      std::vector<size_t>{Ceil(CeilDiv(k, db_["PAD_WPTX"]), db_["PAD_DIMX"]),
                          Ceil(CeilDiv(k, db_["PAD_WPTY"]), db_["PAD_DIMY"])};
  auto local = std::vector<size_t>{db_["PAD_DIMX"], db_["PAD_DIMY"]};
  auto kernelEvent = Event();
  RunKernel(kernel, queue_, device_, global, local, kernelEvent.pointer());

  // Synchronize now: 'DoGemm' does not accept a list of events to wait for
  kernelEvent.WaitForCompletion();

  // Runs the regular Xgemm code with either "B := alpha*A*B" or ...
  if (side == Side::kLeft) {
    DoGemm(layout, a_transpose, Transpose::kNo, m, n, k, alpha, temp_triangular,
           0, k, b_buffer_copy, b_offset, b_ld, ConstantZero<T>(), b_buffer,
           b_offset, b_ld);
  }

  // ... with "B := alpha*B*A". Note that A and B are now reversed.
  else {
    try {
      DoGemm(layout, Transpose::kNo, a_transpose, m, n, k, alpha, b_buffer_copy,
             b_offset, b_ld, temp_triangular, 0, k, ConstantZero<T>(), b_buffer,
             b_offset, b_ld);
    } catch (BLASError &e) {
      // A and B are now reversed, so also reverse the error codes returned
      // from the Xgemm routine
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

  // std::cerr << "Xtrmm<float2>::DoTrmm: fallback to default
  // implementation."
  //           << std::endl;
}

// =================================================================================================

// Compiles the templated class
template class Xtrmm<half>;
template class Xtrmm<float>;
template class Xtrmm<double>;
template class Xtrmm<float2>;
template class Xtrmm<double2>;

template <typename T>
XtrmmJm<T>::XtrmmJm(const char *_option_str, Queue &queue, EventPointer event,
                    const std::string &name,
                    const std::vector<std::string> &kernel_names,
                    const Precision precision,
                    const std::vector<database::DatabaseEntry> &userDatabase,
                    std::initializer_list<const char *> source)
    : precision_(precision), routine_name_(name), kernel_names_(kernel_names),
      queue_(queue), event_(event), context_(queue_.GetContext()),
      device_(queue_.GetDevice()), db_(kernel_names) {
  InitDatabase(device_, kernel_names, precision, userDatabase, db_);

  auto routine_info = routine_name_;
  for (const auto &kernel_name : kernel_names_) {
    routine_info += "_" + kernel_name + db_(kernel_name).GetValuesString();
  }
  log_debug(routine_info);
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
  for (const auto &kernel_name : kernel_names_) {
    source_string += db_(kernel_name).GetDefines();
  }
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

template <typename T>
void XtrmmJm<T>::DoTrmm(const Layout layout, const Side side,
                        const Triangle triangle, const Transpose a_transpose,
                        const Diagonal diagonal, const size_t m, const size_t n,
                        const T alpha, const Buffer<T> &a_buffer,
                        const size_t a_offset, const size_t a_ld,
                        const Buffer<T> &b_buffer, const size_t b_offset,
                        const size_t b_ld) {
  bool is_unit_diagonal_ = (diagonal == Diagonal::kUnit);
  // col major
  bool is_upper_ = (triangle == Triangle::kUpper);
  bool is_left_ = side == Side::kLeft;
  size_t m_ = m;
  size_t n_ = n;
  size_t k_ = is_left_ ? m : n;
  const T beta_ = ConstantZero<T>();
  const T alpha_ = alpha;

  Buffer<T> a_buffer_ = a_buffer;
  size_t a_offset_ = a_offset;
  size_t a_ld_ = a_ld;
  Transpose a_transpose_ = a_transpose;
  Buffer<T> b_buffer_ = b_buffer;
  size_t b_offset_ = b_offset;
  size_t b_ld_ = b_ld;
  Transpose b_transpose_ = Transpose::kNo;
  Buffer<T> c_buffer_ = b_buffer;
  size_t c_offset_ = b_offset;
  size_t c_ld_ = b_ld;
  if (!is_left_) {
    a_buffer_ = b_buffer;
    a_offset_ = b_offset;
    a_ld_ = b_ld;
    a_transpose_ = Transpose::kNo;
    b_buffer_ = a_buffer;
    b_offset_ = a_offset;
    b_ld_ = a_ld;
    b_transpose_ = a_transpose;
  }

  // TODO 行列变换
  if (layout == Layout::kRowMajor) {
    is_upper_ = !is_upper_;
    is_left_ = !is_left_;

    std::swap(m_, n_);
    std::swap(a_buffer_, b_buffer_);
    std::swap(a_offset_, b_offset_);
    std::swap(a_ld_, b_ld_);
    std::swap(a_transpose_, b_transpose_);
  }

  const int block_size_ = 128;
  int block_dim_x_ = ceil(double(n_) / block_size_);
  int block_dim_y_ = ceil(double(m_) / block_size_);
  int real_block_num_ = -1;
  std::vector<int> valid_block_index_buffer_host_;
  std::string kernel_name_ = "";

  if (is_left_) {
    // 按照N划分
    real_block_num_ = ceil(double(n_) / block_size_);
    real_block_num_ = real_block_num_ >= 8 ? 8 : real_block_num_;
    block_dim_x_ = block_dim_x_ >= 8 ? ceil(double(block_dim_x_) / 8.0f) * 8
                                     : block_dim_x_;
    if (a_transpose_ == Transpose::kNo) { // B = A * B == B = A * B == NNN
      kernel_name_ = "XtrmmLeftNNN";
      if (is_upper_) {
        for (int j = 0; j < block_dim_y_; ++j) {
          for (int i = 0; i < block_dim_x_; ++i) {
            valid_block_index_buffer_host_.push_back(i * block_dim_y_ + j);
          }
        }
      } else {
        for (int j = block_dim_y_ - 1; j >= 0; --j) {
          for (int i = 0; i < block_dim_x_; ++i) {
            valid_block_index_buffer_host_.push_back(i * block_dim_y_ + j);
          }
        }
      }
    } else if (a_transpose_ ==
               Transpose::kYes) { // B = OpT(A) * B == B = OpT(A) * B == TNN
      kernel_name_ = "XtrmmLeftTNN";
      if (is_upper_) {
        for (int j = block_dim_y_ - 1; j >= 0; --j) {
          for (int i = 0; i < block_dim_x_; ++i) {
            valid_block_index_buffer_host_.push_back(i * block_dim_y_ + j);
          }
        }
      } else {
        for (int j = 0; j < block_dim_y_; ++j) {
          for (int i = 0; i < block_dim_x_; ++i) {
            valid_block_index_buffer_host_.push_back(i * block_dim_y_ + j);
          }
        }
      }
    }
  } else {
    // 按照M划分
    real_block_num_ = ceil(double(m_) / block_size_);
    real_block_num_ = real_block_num_ >= 8 ? 8 : real_block_num_;
    block_dim_y_ = block_dim_y_ >= 8 ? ceil(double(block_dim_y_) / 8.0f) * 8
                                     : block_dim_y_;
    if (b_transpose_ == Transpose::kNo) { // B = B * A == B = B * A == NNN
      kernel_name_ = "XtrmmRightNNN";
      if (is_upper_) {
        for (int j = block_dim_x_ - 1; j >= 0; --j) {
          for (int i = 0; i < block_dim_y_; ++i) {
            valid_block_index_buffer_host_.push_back(i * block_dim_x_ + j);
          }
        }
      } else {
        for (int j = 0; j < block_dim_x_; j++) {
          for (int i = 0; i < block_dim_y_; ++i) {
            valid_block_index_buffer_host_.push_back(i * block_dim_x_ + j);
          }
        }
      }
    } else if (b_transpose_ ==
               Transpose::kYes) { // B = B * OpT(A) == B = B * OpT(A) == NTN
      kernel_name_ = "XtrmmRightNTN";
      if (is_upper_) {
        for (int j = 0; j < block_dim_x_; ++j) {
          for (int i = 0; i < block_dim_y_; ++i) {
            valid_block_index_buffer_host_.push_back(i * block_dim_x_ + j);
          }
        }
      } else {
        for (int j = block_dim_x_ - 1; j >= 0; --j) {
          for (int i = 0; i < block_dim_y_; ++i) {
            valid_block_index_buffer_host_.push_back(i * block_dim_x_ + j);
          }
        }
      }
    }
  }

  real_block_num_ = real_block_num_ >= 8 ? 8 : real_block_num_;
  int block_nums_ = valid_block_index_buffer_host_.size();
  cl_int error_ = 0;
  cl_mem valid_block_index_buffer_ =
      clCreateBuffer(context_(), CL_MEM_USE_HOST_PTR,
                     sizeof(int) * valid_block_index_buffer_host_.size(),
                     valid_block_index_buffer_host_.data(), &error_);
  if (error_ != 0) {
    printf("clCreateBuffer failed!!%d\n", error_);
    return;
  }
  Buffer<int> cpp_valid_block_index_buffer_(valid_block_index_buffer_);

  auto kernel_ = Kernel(program_, kernel_name_);

  kernel_.SetArgument(0, static_cast<int>(m_));
  kernel_.SetArgument(1, static_cast<int>(n_));
  kernel_.SetArgument(2, static_cast<int>(k_));
  kernel_.SetArgument(3, GetRealArg(alpha_));
  kernel_.SetArgument(4, GetRealArg(beta_));
  kernel_.SetArgument(5, a_buffer_());
  kernel_.SetArgument(6, static_cast<int>(a_offset_));
  kernel_.SetArgument(7, static_cast<int>(a_ld_));
  kernel_.SetArgument(8, b_buffer_());
  kernel_.SetArgument(9, static_cast<int>(b_offset_));
  kernel_.SetArgument(10, static_cast<int>(b_ld_));
  kernel_.SetArgument(11, c_buffer_());
  kernel_.SetArgument(12, static_cast<int>(c_offset_));
  kernel_.SetArgument(13, static_cast<int>(c_ld_));
  kernel_.SetArgument(14, static_cast<int>(is_unit_diagonal_));
  kernel_.SetArgument(15, cpp_valid_block_index_buffer_());
  kernel_.SetArgument(16, static_cast<int>(block_nums_));
  kernel_.SetArgument(17, static_cast<int>(real_block_num_));

  // run kernel_
  std::vector<size_t> global_1_;
  global_1_.push_back(16 * real_block_num_);
  global_1_.push_back(16);
  std::vector<size_t> local_1_;
  local_1_.push_back(16);
  local_1_.push_back(16);
  RunKernel(kernel_, queue_, device_, global_1_, local_1_, event_);

  // destory
  clReleaseMemObject(valid_block_index_buffer_);
}

template <class T>
void XtrmmJm<T>::InitDatabase(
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

template class XtrmmJm<half>;
template class XtrmmJm<float>;
template class XtrmmJm<double>;
template class XtrmmJm<float2>;
template class XtrmmJm<double2>;

// =================================================================================================
} // namespace clblast
