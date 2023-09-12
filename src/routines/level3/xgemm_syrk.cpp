
// =================================================================================================
// This file is part of the CLBlast project. The project is licensed under Apache Version 2.0. This
// project loosely follows the Google C++ styleguide and uses a tab-size of two spaces and a max-
// width of 100 characters per line.
// This file implements the Xgemm class (see the header for information about the class).
//
// =================================================================================================
//该文件实现XgemmSyrk类的成员函数，包括half、float和complex float三种类型的矩阵乘法成员函数（只算上/下三角部分）。
#include "routines/level3/xgemm_syrk.hpp"

#include <string>
#include <vector>

#include "../../kernels/level3/syrk/ICGEMMKernel_SYRK.hpp"

namespace clblast
{
  // =================================================================================================

  // Constructor: forwards to base class constructor
  template <typename T>
  XgemmSyrk<T>::XgemmSyrk(Queue &queue, EventPointer event, const std::string &name) : Routine(queue, event, name,
                                                                                       {"Copy", "Pad", "Transpose", "Padtranspose", "Xgemm", "XgemmDirect", "GemmRoutine"},
                                                                                       PrecisionValue<T>(), {}, {
#include "../../kernels/level3/level3.opencl"
#include "../../kernels/level3/copy_fast.opencl"
#include "../../kernels/level3/copy_pad.opencl"
#include "../../kernels/level3/transpose_fast.opencl"
#include "../../kernels/level3/transpose_pad.opencl"
#include "../../kernels/level3/convert_symmetric.opencl"
#include "../../kernels/level3/convert_triangular.opencl"
#include "../../kernels/level3/convert_hermitian.opencl"
                                                                                                                    , // separated in multiple parts to prevent C1091 in MSVC 2013
#include "../../kernels/level3/xgemm_direct_part1.opencl"
#include "../../kernels/level3/xgemm_direct_part2.opencl"
#include "../../kernels/level3/xgemm_direct_part3.opencl"
                                                                                                                    , // separated in multiple parts to prevent C1091 in MSVC 2013
#include "../../kernels/level3/xgemm_part1.opencl"
#include "../../kernels/level3/xgemm_part2.opencl"
                                                                                                                    , // separated in multiple parts to prevent C1091 in MSVC 2013
#include "../../kernels/level3/xgemm_part3.opencl"
#include "../../kernels/level3/xgemm_part4.opencl"
#include "../../kernels/level3/sgemm_common.opencl"
// #include "../../kernels/level3/sgemm_nt.opencl"
// #include "../../kernels/level3/sgemm_nn.opencl"
// #include "../../kernels/level3/sgemm_tt.opencl"
// #include "../../kernels/level3/sgemm_tn.opencl"
//--------------------float------------------------
//以下分别是float、half和cfloat三种类型的kernel文件路径
#include "../../kernels/level3/syrk/SSYRK_NT.opencl"
#include "../../kernels/level3/syrk/SSYRK_TN.opencl"
//---------------------half -----------------------
#include "../../kernels/level3/syrk/HSYRK_common.opencl"
#include "../../kernels/level3/syrk/HSYRK_nt.opencl"
#include "../../kernels/level3/syrk/HSYRK_tn.opencl"
#include "../../kernels/level3/syrk/HSYRK_common_vv.opencl"
#include "../../kernels/level3/syrk/HSYRK_kernel_vv.opencl"
#include "../../kernels/level3/syrk/HSYRK_indirect.opencl"
    , //----------------------- CGEMM complex float ----------------------
    ICGEMMKernel_SYRK::GetKernel<Transpose::kNo, Transpose::kYes>().GetCLSource(), ICGEMMKernel_SYRK::GetKernel<Transpose::kYes, Transpose::kNo>().GetCLSource()

                                                                                                                })
  {
  }

  // =================================================================================================
  // The main routine
  template <typename T>
  void XgemmSyrk<T>::DoGemmDefaultCLBlast(const Layout layout, 
                                      const Transpose a_transpose, const Transpose b_transpose,
                                      const size_t m, const size_t n, const size_t k,
                                      const T alpha,
                                      const Buffer<T> &a_buffer, const size_t a_offset, const size_t a_ld,
                                      const Buffer<T> &b_buffer, const size_t b_offset, const size_t b_ld,
                                      const T beta,
                                      const Buffer<T> &c_buffer, const size_t c_offset, const size_t c_ld,
                                      const Buffer<T> &temp_buffer, const bool temp_buffer_provided)
  { // optional arguments

    // Two methods to choose from, select which one to run
    const auto do_gemm_direct = UseDirectKernel(m, n, k, db_["XGEMM_MIN_INDIRECT_SIZE"]);
    const auto gemm_kernel_id = (do_gemm_direct) ? 0 : db_["GEMMK"];

    // Computes the transpose/conjugate options and sets the a/b/c sizes based on that
    bool a_do_transpose, b_do_transpose, c_do_transpose, a_conjugate, b_conjugate;
    size_t a_one, a_two, b_one, b_two, c_one, c_two;
    ProcessArguments(layout, a_transpose, b_transpose, m, n, k,
                     a_one, a_two, b_one, b_two, c_one, c_two,
                     a_do_transpose, b_do_transpose, c_do_transpose, a_conjugate, b_conjugate,
                     gemm_kernel_id);

    // Tests three matrices (A, B, C) for validity, first from a perspective of the OpenCL buffers and
    // their sizes, and then from a perspective of parameter values (e.g. m, n, k). Tests whether the
    // OpenCL buffers are valid and non-zero and whether the OpenCL buffers have sufficient storage
    // space. Also tests that the leading dimensions of:
    //    matrix A cannot be less than K when rotated, or less than M when not-rotated
    //    matrix B cannot be less than N when rotated, or less than K when not-rotated
    //    matrix C cannot be less than N when rotated, or less than M when not-rotated
    TestMatrixA(a_one, a_two, a_buffer, a_offset, a_ld);
    TestMatrixB(b_one, b_two, b_buffer, b_offset, b_ld);
    TestMatrixC(c_one, c_two, c_buffer, c_offset, c_ld);

    // Selects which version of GEMM to run
    if (do_gemm_direct)
    { // for small sizes (single kernel)
      GemmDirect(m, n, k, alpha,
                 a_buffer, a_offset, a_ld, b_buffer, b_offset, b_ld, beta,
                 c_buffer, c_offset, c_ld,
                 a_do_transpose, b_do_transpose, c_do_transpose, a_conjugate, b_conjugate);
    }
    else
    { // for larger sizes (pre/post-processing plus a very fast kernel)
      GemmIndirect(m, n, k, alpha,
                   a_buffer, a_offset, a_ld, b_buffer, b_offset, b_ld, beta,
                   c_buffer, c_offset, c_ld,
                   a_do_transpose, b_do_transpose, c_do_transpose, a_conjugate, b_conjugate,
                   a_one, a_two, b_one, b_two, c_one, c_two,
                   temp_buffer, temp_buffer_provided);
    }
  }
  // =================================================================================================

  // The main routine
  template <typename T>
  void XgemmSyrk<T>::DoGemmSYRK(const Layout layout, const Triangle triangle,
                        const Transpose a_transpose, const Transpose b_transpose,
                        const size_t m, const size_t n, const size_t k,
                        const T alpha,
                        const Buffer<T> &a_buffer, const size_t a_offset, const size_t a_ld,
                        const Buffer<T> &b_buffer, const size_t b_offset, const size_t b_ld,
                        const T beta,
                        const Buffer<T> &c_buffer, const size_t c_offset, const size_t c_ld,
                        const Buffer<T> &temp_buffer, const bool temp_buffer_provided, EventPointer final_event)
  { // optional arguments

    // Two methods to choose from, select which one to run
    const auto do_gemm_direct = UseDirectKernel(m, n, k, db_["XGEMM_MIN_INDIRECT_SIZE"]);
    const auto gemm_kernel_id = (do_gemm_direct) ? 0 : db_["GEMMK"];

    // Computes the transpose/conjugate options and sets the a/b/c sizes based on that
    bool a_do_transpose, b_do_transpose, c_do_transpose, a_conjugate, b_conjugate;
    size_t a_one, a_two, b_one, b_two, c_one, c_two;
    ProcessArguments(layout, a_transpose, b_transpose, m, n, k,
                     a_one, a_two, b_one, b_two, c_one, c_two,
                     a_do_transpose, b_do_transpose, c_do_transpose, a_conjugate, b_conjugate,
                     gemm_kernel_id);

    // Tests three matrices (A, B, C) for validity, first from a perspective of the OpenCL buffers and
    // their sizes, and then from a perspective of parameter values (e.g. m, n, k). Tests whether the
    // OpenCL buffers are valid and non-zero and whether the OpenCL buffers have sufficient storage
    // space. Also tests that the leading dimensions of:
    //    matrix A cannot be less than K when rotated, or less than M when not-rotated
    //    matrix B cannot be less than N when rotated, or less than K when not-rotated
    //    matrix C cannot be less than N when rotated, or less than M when not-rotated
    TestMatrixA(a_one, a_two, a_buffer, a_offset, a_ld);
    TestMatrixB(b_one, b_two, b_buffer, b_offset, b_ld);
    TestMatrixC(c_one, c_two, c_buffer, c_offset, c_ld);

    // Selects which version of GEMM to run
    if (do_gemm_direct)
    { // for small sizes (single kernel)
      GemmDirect(m, n, k, alpha,
                 a_buffer, a_offset, a_ld, b_buffer, b_offset, b_ld, beta,
                 c_buffer, c_offset, c_ld,
                 a_do_transpose, b_do_transpose, c_do_transpose, a_conjugate, b_conjugate);
    }
    else
    { // for larger sizes (pre/post-processing plus a very fast kernel)
      GemmIndirect(m, n, k, alpha,
                   a_buffer, a_offset, a_ld, b_buffer, b_offset, b_ld, beta,
                   c_buffer, c_offset, c_ld,
                   a_do_transpose, b_do_transpose, c_do_transpose, a_conjugate, b_conjugate,
                   a_one, a_two, b_one, b_two, c_one, c_two,
                   temp_buffer, temp_buffer_provided);
    }
  }
  // ===========================================================================================

  template <>
  void XgemmSyrk<float2>::DoGemmSYRK(const Layout layout, const Triangle triangle,
                             const Transpose a_transpose, const Transpose b_transpose,
                             const size_t m, const size_t n, const size_t k,
                             const float2 alpha,
                             const Buffer<float2> &a_buffer, const size_t a_offset, const size_t a_ld,
                             const Buffer<float2> &b_buffer, const size_t b_offset, const size_t b_ld,
                             const float2 beta,
                             const Buffer<float2> &c_buffer, const size_t c_offset, const size_t c_ld,
                             const Buffer<float2> &temp_buffer, const bool temp_buffer_provided, EventPointer final_event)
  {
    // Two methods to choose from, select which one to run
    const auto do_gemm_direct = UseDirectKernel(m, n, k, db_["XGEMM_MIN_INDIRECT_SIZE"]);
    const auto gemm_kernel_id = (do_gemm_direct) ? 0 : db_["GEMMK"];

    // Computes the transpose/conjugate options and sets the a/b/c sizes based on that
    bool a_do_transpose, b_do_transpose, c_do_transpose, a_conjugate, b_conjugate;
    size_t a_one, a_two, b_one, b_two, c_one, c_two;
    ProcessArguments(layout, a_transpose, b_transpose, m, n, k,
                     a_one, a_two, b_one, b_two, c_one, c_two,
                     a_do_transpose, b_do_transpose, c_do_transpose, a_conjugate, b_conjugate,
                     gemm_kernel_id);

    // Tests three matrices (A, B, C) for validity, first from a perspective of the OpenCL buffers and
    // their sizes, and then from a perspective of parameter values (e.g. m, n, k). Tests whether the
    // OpenCL buffers are valid and non-zero and whether the OpenCL buffers have sufficient storage
    // space. Also tests that the leading dimensions of:
    //    matrix A cannot be less than K when rotated, or less than M when not-rotated
    //    matrix B cannot be less than N when rotated, or less than K when not-rotated
    //    matrix C cannot be less than N when rotated, or less than M when not-rotated
    TestMatrixA(a_one, a_two, a_buffer, a_offset, a_ld);
    TestMatrixB(b_one, b_two, b_buffer, b_offset, b_ld);
    TestMatrixC(c_one, c_two, c_buffer, c_offset, c_ld);

    if (layout == Layout::kRowMajor) // convert row major to col major
    {
      auto rj_m = m;
      auto rj_n = n;
      auto rj_k = k;
      auto rj_a_buffer = a_buffer;
      auto rj_b_buffer = b_buffer;
      auto rj_c_buffer = c_buffer;
      auto rj_a_offset = a_offset;
      auto rj_b_offset = b_offset;
      auto rj_c_offset = c_offset;
      auto rj_a_ld = a_ld;
      auto rj_b_ld = b_ld;
      auto rj_c_ld = c_ld;
      auto rj_a_transpose = a_transpose;
      auto rj_b_transpose = b_transpose;
      auto rj_a_conjugate = a_conjugate;
      auto rj_b_conjugate = b_conjugate;
      auto rj_triangle = (triangle==Triangle::kUpper) ? Triangle::kLower : Triangle::kUpper;
      std::swap(rj_m, rj_n);
      std::swap(rj_a_buffer, rj_b_buffer);
      std::swap(rj_a_offset, rj_b_offset);
      std::swap(rj_a_ld, rj_b_ld);
      std::swap(rj_a_transpose, rj_b_transpose);
      std::swap(rj_a_conjugate, rj_b_conjugate);

      if (rj_a_conjugate)
        rj_a_transpose = Transpose::kConjugate;
      if (rj_b_conjugate)
        rj_b_transpose = Transpose::kConjugate;
      auto rj_layout = Layout::kColMajor;
      //printf("use rowmajor  float2\n");
      auto &kertype = ICGEMMKernel_SYRK::GetKernel(rj_a_transpose, rj_b_transpose);
      if (auto kername = kertype.GetKernelNameByArg(
              rj_layout, rj_triangle,
              rj_a_transpose, rj_b_transpose,
              rj_m, rj_n, rj_k,
              rj_a_ld, rj_b_ld, rj_c_ld,
              rj_a_offset, rj_b_offset, rj_c_offset))
      {
        //printf("kernel name: %s\n",kername);
        auto kernel = Kernel(program_, kername);
        int args = 0;
        kernel.SetArgument(args++, (int)rj_m);
        kernel.SetArgument(args++, (int)rj_n);
        kernel.SetArgument(args++, (int)rj_k);
        //////////////////
        kernel.SetArgument(args++, rj_a_buffer());
        kernel.SetArgument(args++, rj_b_buffer());
        kernel.SetArgument(args++, rj_c_buffer());
        ///////////////////
        kernel.SetArgument(args++, (int)rj_a_ld);
        kernel.SetArgument(args++, (int)rj_b_ld);
        kernel.SetArgument(args++, (int)rj_c_ld);
        //////////////////
        kernel.SetArgument(args++, alpha.real());
        kernel.SetArgument(args++, alpha.imag());
        kernel.SetArgument(args++, beta.real());
        kernel.SetArgument(args++, beta.imag());

        kernel.SetArgument(args++, 0);

        const int cmem_phase = (beta != float2{0, 0});
        const int alpha_phase = (alpha != float2{1, 0});
        const int beta_phase = (beta != float2{1, 0});
        const int compute_phase = (alpha != float2{0, 0});
        kernel.SetArgument(args++, cmem_phase);
        kernel.SetArgument(args++, alpha_phase);
        kernel.SetArgument(args++, beta_phase);
        kernel.SetArgument(args++, compute_phase);

        kernel.SetArgument(args++, (int)rj_a_offset);
        kernel.SetArgument(args++, (int)rj_b_offset);
        kernel.SetArgument(args++, (int)rj_c_offset);

        kernel.SetArgument(args++, kertype.GetAConjSign(rj_a_transpose));
        kernel.SetArgument(args++, kertype.GetBConjSign(rj_b_transpose));

        const auto global_dim = kertype.GetGlobalDim(rj_m, rj_n, rj_k);
        const auto block_dim = kertype.GetBlockDim(rj_m, rj_n, rj_k);
        //---------------------------cal block id -----------------------
        const auto total_block = (global_dim[0]/block_dim[0])*(global_dim[1]/block_dim[1]);
        const auto num_block_y = global_dim[1]/block_dim[1];
        const auto real_total_block = (num_block_y*(num_block_y +1))/2;
        const auto global_real_dim = real_total_block >=8 ? 8 : real_total_block;
        //printf("%d %d %d %d\n",num_block_y, real_total_block, block_dim[0], block_dim[1]);
        std::vector<int>gid_y(real_total_block);
        std::vector<int>gid_x(real_total_block);
        int idex_id=0;
        if(rj_triangle==Triangle::kLower) {//如果是下三角，则将下三角区域划分成多个block，并依次对每一行的block进行编号
          for(int i=0;i<num_block_y;i++)
          {
            for(int j=0;j<=i;j++){
              gid_y[idex_id]=i;
              gid_x[idex_id]=j;
              idex_id++;
            }
          }
        }
        else{
          for(int i=0;i<num_block_y;i++)//如果是上三角，则将上三角区域划分成多个block，并依次对每一行的block进行编号
          {
            for(int j=i;j<num_block_y;j++){
              gid_y[idex_id]=i;
              gid_x[idex_id]=j;
              idex_id++;
            }
          }
        }
        auto gid_y_buffer = Buffer<int>(context_,real_total_block);//申明存储x,y维方向编号的buffer
        auto gid_x_buffer = Buffer<int>(context_,real_total_block);

        gid_y_buffer.Write(queue_, real_total_block, gid_y);//将编号的数据写入到buffer
        gid_x_buffer.Write(queue_, real_total_block, gid_x);
        kernel.SetArgument(args++, gid_y_buffer);//将buffer数据传进kernel里面
        kernel.SetArgument(args++, gid_x_buffer);
        //--------------------------end ----------------------------------
        //for循环遍历所有的block，每次加8，global dim大小也为8，这是为了动态模拟block分配，充分利用显卡资源。
        for(int block_start_id = 0; block_start_id < real_total_block; block_start_id += global_real_dim){
            kernel.SetArgument(args, block_start_id);
            auto evt = (block_start_id + global_real_dim) >= real_total_block ? final_event : event_;
            if(real_total_block - block_start_id >=global_real_dim){
            RunKernel(
                kernel, queue_, device_,
                std::vector<size_t>{
                    global_real_dim*block_dim[0], block_dim[1]},
                std::vector<size_t>{
                    block_dim[0], block_dim[1]},
                evt);
            }
            else{
            RunKernel(
                kernel, queue_, device_,
                std::vector<size_t>{
                    (real_total_block - block_start_id)*block_dim[0], block_dim[1]},
                std::vector<size_t>{
                    block_dim[0], block_dim[1]},
                evt);
            }
        }
        // kernel.SetArgument(args, 0);
        // RunKernel(
        //     kernel, queue_, device_,
        //     std::vector<size_t>{
        //         global_dim[0], global_dim[1]},
        //     std::vector<size_t>{
        //         block_dim[0], block_dim[1]},
        //     event_);

        return;
      }
    }
    else if (layout == Layout::kColMajor)
    {
      auto &kertype = ICGEMMKernel_SYRK::GetKernel(a_transpose, b_transpose);
      if (auto kername = kertype.GetKernelNameByArg(
              layout, triangle, a_transpose, b_transpose, m, n, k, a_ld, b_ld, c_ld, a_offset, b_offset, c_offset))
      {
        auto kernel = Kernel(program_, kername);
        int args = 0;
        kernel.SetArgument(args++, (int)m);
        kernel.SetArgument(args++, (int)n);
        kernel.SetArgument(args++, (int)k);
        //////////////////
        kernel.SetArgument(args++, a_buffer());
        kernel.SetArgument(args++, b_buffer());
        kernel.SetArgument(args++, c_buffer());
        ///////////////////
        kernel.SetArgument(args++, (int)a_ld);
        kernel.SetArgument(args++, (int)b_ld);
        kernel.SetArgument(args++, (int)c_ld);
        //////////////////
        kernel.SetArgument(args++, alpha.real());
        kernel.SetArgument(args++, alpha.imag());
        kernel.SetArgument(args++, beta.real());
        kernel.SetArgument(args++, beta.imag());

        kernel.SetArgument(args++, 0);

        const int cmem_phase = (beta != float2{0, 0});
        const int alpha_phase = (alpha != float2{1, 0});
        const int beta_phase = (beta != float2{1, 0});
        const int compute_phase = (alpha != float2{0, 0});
        kernel.SetArgument(args++, cmem_phase);
        kernel.SetArgument(args++, alpha_phase);
        kernel.SetArgument(args++, beta_phase);
        kernel.SetArgument(args++, compute_phase);

        kernel.SetArgument(args++, (int)a_offset);
        kernel.SetArgument(args++, (int)b_offset);
        kernel.SetArgument(args++, (int)c_offset);

        kernel.SetArgument(args++, kertype.GetAConjSign(a_transpose));
        kernel.SetArgument(args++, kertype.GetBConjSign(b_transpose));

        const auto global_dim = kertype.GetGlobalDim(m, n, k);
        const auto block_dim = kertype.GetBlockDim(m, n, k);
        //---------------------------cal block id -----------------------
        //与行主序功能类似
        const auto total_block = (global_dim[0]/block_dim[0])*(global_dim[1]/block_dim[1]);
        const auto num_block_y = global_dim[1]/block_dim[1];
        const auto real_total_block = (num_block_y*(num_block_y +1))/2;
        const auto global_real_dim = real_total_block >=8 ? 8 : real_total_block;

        std::vector<int>gid_y(real_total_block);
        std::vector<int>gid_x(real_total_block);
        int idex_id=0;
        if(triangle==Triangle::kLower) {
          for(int i=0;i<num_block_y;i++)
          {
            for(int j=0;j<=i;j++){
              gid_y[idex_id]=i;
              gid_x[idex_id]=j;
              idex_id++;
            }
          }
        }
        else{
          for(int i=0;i<num_block_y;i++)
          {
            for(int j=i;j<num_block_y;j++){
              gid_y[idex_id]=i;
              gid_x[idex_id]=j;
              idex_id++;
            }
          }
        }
        auto gid_y_buffer = Buffer<int>(context_,real_total_block);
        auto gid_x_buffer = Buffer<int>(context_,real_total_block);

        gid_y_buffer.Write(queue_, real_total_block, gid_y);
        gid_x_buffer.Write(queue_, real_total_block, gid_x);
        kernel.SetArgument(args++, gid_y_buffer);
        kernel.SetArgument(args++, gid_x_buffer);
        //--------------------------end ----------------------------------
        for(int block_start_id = 0; block_start_id < real_total_block; block_start_id += global_real_dim){
            kernel.SetArgument(args, block_start_id);
            auto evt = (block_start_id + global_real_dim) >= real_total_block ? final_event : event_;
            if(real_total_block - block_start_id >=global_real_dim){
            RunKernel(
                kernel, queue_, device_,
                std::vector<size_t>{
                    global_real_dim*block_dim[0], block_dim[1]},
                std::vector<size_t>{
                    block_dim[0], block_dim[1]},
                evt);
            }
            else{
            RunKernel(
                kernel, queue_, device_,
                std::vector<size_t>{
                    (real_total_block - block_start_id)*block_dim[0], block_dim[1]},
                std::vector<size_t>{
                    block_dim[0], block_dim[1]},
                evt);
            }
        }
        return;
      }
    }

    DoGemmDefaultCLBlast(layout, a_transpose, b_transpose, m, n, k, alpha, a_buffer, a_offset, a_ld, b_buffer, b_offset, b_ld,
                         beta, c_buffer, c_offset, c_ld, temp_buffer, temp_buffer_provided);
  }

  // ============================================================================================
  template <>
  void XgemmSyrk<float>::DoGemmSYRK(const Layout layout, const Triangle triangle,
                            const Transpose a_transpose, const Transpose b_transpose,
                            const size_t m, const size_t n, const size_t k,
                            const float alpha,
                            const Buffer<float> &a_buffer, const size_t a_offset, const size_t a_ld,
                            const Buffer<float> &b_buffer, const size_t b_offset, const size_t b_ld,
                            const float beta,
                            const Buffer<float> &c_buffer, const size_t c_offset, const size_t c_ld,
                            const Buffer<float> &temp_buffer, const bool temp_buffer_provided, EventPointer final_event)
  {
    // Two methods to choose from, select which one to run
    const auto do_gemm_direct = UseDirectKernel(m, n, k, db_["XGEMM_MIN_INDIRECT_SIZE"]);
    const auto gemm_kernel_id = (do_gemm_direct) ? 0 : db_["GEMMK"];

    // Computes the transpose/conjugate options and sets the a/b/c sizes based on that
    bool a_do_transpose, b_do_transpose, c_do_transpose, a_conjugate, b_conjugate;
    size_t a_one, a_two, b_one, b_two, c_one, c_two;
    ProcessArguments(layout, a_transpose, b_transpose, m, n, k,
                     a_one, a_two, b_one, b_two, c_one, c_two,
                     a_do_transpose, b_do_transpose, c_do_transpose, a_conjugate, b_conjugate,
                     gemm_kernel_id);

    // Tests three matrices (A, B, C) for validity, first from a perspective of the OpenCL buffers and
    // their sizes, and then from a perspective of parameter values (e.g. m, n, k). Tests whether the
    // OpenCL buffers are valid and non-zero and whether the OpenCL buffers have sufficient storage
    // space. Also tests that the leading dimensions of:
    //    matrix A cannot be less than K when rotated, or less than M when not-rotated
    //    matrix B cannot be less than N when rotated, or less than K when not-rotated
    //    matrix C cannot be less than N when rotated, or less than M when not-rotated
    TestMatrixA(a_one, a_two, a_buffer, a_offset, a_ld);
    TestMatrixB(b_one, b_two, b_buffer, b_offset, b_ld);
    TestMatrixC(c_one, c_two, c_buffer, c_offset, c_ld);

    // Process the layout parameter
    auto m_ = m;
    auto n_ = n;
    auto a_buffer_ = a_buffer;
    auto b_buffer_ = b_buffer;
    auto a_offset_ = a_offset;
    auto b_offset_ = b_offset;
    auto a_ld_ = a_ld;
    auto b_ld_ = b_ld;
    auto a_transpose_ = a_transpose;
    auto b_transpose_ = b_transpose;
    auto a_conjugate_ = a_conjugate;
    auto b_conjugate_ = b_conjugate;
    auto triangle_ = triangle;
    if (layout == Layout::kRowMajor)
    {
      std::swap(m_, n_);
      std::swap(a_buffer_, b_buffer_);
      std::swap(a_offset_, b_offset_);
      std::swap(a_ld_, b_ld_);
      std::swap(a_transpose_, b_transpose_);
      std::swap(a_conjugate_, b_conjugate_);
      triangle_ = (triangle_ ==Triangle::kUpper) ? Triangle::kLower : Triangle::kUpper;
    }
    bool bScalar = !(a_ld_ % 128 == 0 && b_ld_ % 128 == 0 && c_ld % 128 == 0 && m_ % 128 == 0 && n_ % 128 == 0 && k % 128 == 0);
    // Selects which version of GEMM to run
    // Run sgemm kernel optimized for JM9200
    std::string kernel_name;
    if (a_transpose_ == Transpose::kYes)
    {
      if (b_transpose_ == Transpose::kYes)
      {
        kernel_name = "";
        return;
      }
      else//TN
      {
        if(triangle_ == Triangle::kUpper){
            kernel_name = bScalar ? "sgemm_tn_scalar_upper" : "sgemm_tn_upper";
        }
        else{
             kernel_name = bScalar ? "sgemm_tn_scalar_lower" : "sgemm_tn_lower";
        }
      }
    }
    else
    {
      if (b_transpose_ == Transpose::kYes)//NT
      {
        if(triangle_ == Triangle::kUpper){
            kernel_name = bScalar ? "sgemm_nt_scalar_upper" : "sgemm_nt_upper";
        }
        else{
             kernel_name = bScalar ? "sgemm_nt_scalar_lower" : "sgemm_nt_lower";
        }
      }
      else
      {
        kernel_name = "";
        return;
      }
    }
    auto kernel = Kernel(program_, kernel_name);

    // Sets the kernel arguments
    kernel.SetArgument(0, static_cast<int>(m_));
    kernel.SetArgument(1, static_cast<int>(n_));
    kernel.SetArgument(2, static_cast<int>(k));
    kernel.SetArgument(3, GetRealArg(alpha));
    kernel.SetArgument(4, GetRealArg(beta));
    kernel.SetArgument(5, a_buffer_());
    kernel.SetArgument(6, static_cast<int>(a_offset_));
    kernel.SetArgument(7, static_cast<int>(a_ld_));
    kernel.SetArgument(8, b_buffer_());
    kernel.SetArgument(9, static_cast<int>(b_offset_));
    kernel.SetArgument(10, static_cast<int>(b_ld_));
    kernel.SetArgument(11, c_buffer());
    kernel.SetArgument(12, static_cast<int>(c_offset));
    kernel.SetArgument(13, static_cast<int>(c_ld));
    kernel.SetArgument(14, static_cast<int>(a_transpose_));
    kernel.SetArgument(15, static_cast<int>(b_transpose_));
    kernel.SetArgument(16, static_cast<int>(0));
    kernel.SetArgument(17, static_cast<int>(a_conjugate_));
    kernel.SetArgument(18, static_cast<int>(b_conjugate_));

    // Sets the tile sizes
    const int WGDM = 128;
    const int WGDN = 128;
    const int MDIMCD = 16;
    const int NDIMCD = 16;
    // Computes the global and local thread sizes
    const auto m_ceiled = Ceil(m_, WGDM);
    const auto n_ceiled = Ceil(n_, WGDN);
    const auto global = std::vector<size_t>{
        (m_ceiled * MDIMCD) / WGDM,
        (n_ceiled * NDIMCD) / WGDN};
    const auto local = std::vector<size_t>{MDIMCD, NDIMCD};
    //---------------------------cal block id -----------------------
    const auto total_block = (global[0]/local[0])*(global[1]/local[1]);
    const auto num_block_y = global[1]/local[1];
    const auto real_total_block = (num_block_y*(num_block_y +1))/2;
    const auto global_real_dim = real_total_block >=8 ? 8 : real_total_block;

    std::vector<int>gid_y(real_total_block);
    std::vector<int>gid_x(real_total_block);
    int idex_id=0;
    if(triangle_==Triangle::kLower) {
      for(int i=0;i<num_block_y;i++)
      {
        for(int j=0;j<=i;j++){
          gid_y[idex_id]=i;
          gid_x[idex_id]=j;
          idex_id++;
        }
      }
    }
    else{
      for(int i=0;i<num_block_y;i++)
      {
        for(int j=i;j<num_block_y;j++){
          gid_y[idex_id]=i;
          gid_x[idex_id]=j;
          idex_id++;
        }
      }
    }
    auto gid_y_buffer = Buffer<int>(context_,real_total_block);
    auto gid_x_buffer = Buffer<int>(context_,real_total_block);

    gid_y_buffer.Write(queue_, real_total_block, gid_y);
    gid_x_buffer.Write(queue_, real_total_block, gid_x);
    kernel.SetArgument(19, gid_y_buffer);
    kernel.SetArgument(20, gid_x_buffer);
    //--------------------------end ----------------------------------
    for(int block_start_id = 0; block_start_id < real_total_block; block_start_id += global_real_dim){
        kernel.SetArgument(21, block_start_id);
        auto evt = (block_start_id + global_real_dim) >= real_total_block ? final_event : event_;
        if(real_total_block - block_start_id >=global_real_dim){
        RunKernel(
            kernel, queue_, device_,
            std::vector<size_t>{
                global_real_dim*local[0], local[1]},
            std::vector<size_t>{
                local[0], local[1]},
            evt);
        }
        else{
        RunKernel(
            kernel, queue_, device_,
            std::vector<size_t>{
                (real_total_block - block_start_id)*local[0], local[1]},
            std::vector<size_t>{
                local[0], local[1]},
            evt);
        }
    }
    return;

    //kernel.SetArgument(21, 0);
    // Launches the kernel
    //RunKernel(kernel, queue_, device_, global, local, event_);
  }

  template <>
  void XgemmSyrk<half>::DoGemmSYRK(const Layout layout, const Triangle triangle,
                           const Transpose a_transpose, const Transpose b_transpose,
                           const size_t m, const size_t n, const size_t k,
                           const half alpha,
                           const Buffer<half> &a_buffer, const size_t a_offset, const size_t a_ld,
                           const Buffer<half> &b_buffer, const size_t b_offset, const size_t b_ld,
                           const half beta,
                           const Buffer<half> &c_buffer, const size_t c_offset, const size_t c_ld,
                           const Buffer<half> &temp_buffer, const bool temp_buffer_provided, EventPointer final_event)
  {
    // Two methods to choose from, select which one to run
    const auto do_gemm_direct = UseDirectKernel(m, n, k, db_["XGEMM_MIN_INDIRECT_SIZE"]);
    const auto gemm_kernel_id = (do_gemm_direct) ? 0 : db_["GEMMK"];

    // Sets the tile sizes
    const size_t WGDM = 128;
    const size_t WGDN = 128;
    const size_t WGDK = 32;
    const size_t MDIMCD = 16;
    const size_t NDIMCD = 16;
    const int INDIRECT = 512;

    // Calculates the ceiled versions of m, n, and k
    size_t m_ceiled = Ceil(m, WGDM);
    size_t n_ceiled = Ceil(n, WGDN);
    size_t k_ceiled = Ceil(k, WGDK);

    // Computes the transpose/conjugate options and sets the a/b/c sizes based on that
    bool a_do_transpose, b_do_transpose, c_do_transpose, a_conjugate, b_conjugate;
    size_t a_one, a_two, b_one, b_two, c_one, c_two;
    ProcessArguments(layout, a_transpose, b_transpose, m, n, k,
                     a_one, a_two, b_one, b_two, c_one, c_two,
                     a_do_transpose, b_do_transpose, c_do_transpose, a_conjugate, b_conjugate,
                     gemm_kernel_id);

    // Tests three matrices (A, B, C) for validity, first from a perspective of the OpenCL buffers and
    // their sizes, and then from a perspective of parameter values (e.g. m, n, k). Tests whether the
    // OpenCL buffers are valid and non-zero and whether the OpenCL buffers have sufficient storage
    // space. Also tests that the leading dimensions of:
    //    matrix A cannot be less than K when rotated, or less than M when not-rotated
    //    matrix B cannot be less than N when rotated, or less than K when not-rotated
    //    matrix C cannot be less than N when rotated, or less than M when not-rotated
    TestMatrixA(a_one, a_two, a_buffer, a_offset, a_ld);
    TestMatrixB(b_one, b_two, b_buffer, b_offset, b_ld);
    TestMatrixC(c_one, c_two, c_buffer, c_offset, c_ld);

    // Process the layout parameter
    auto m_ = m;
    auto n_ = n;
    auto a_buffer_ = a_buffer;
    auto b_buffer_ = b_buffer;
    auto a_offset_ = a_offset;
    auto b_offset_ = b_offset;
    auto a_ld_ = a_ld;
    auto b_ld_ = b_ld;
    auto a_transpose_ = a_transpose;
    auto b_transpose_ = b_transpose;
    auto a_conjugate_ = a_conjugate;
    auto b_conjugate_ = b_conjugate;
    auto triangle_ = triangle;
    if (layout == Layout::kRowMajor)
    {
      std::swap(m_, n_);
      std::swap(m_ceiled, n_ceiled);
      std::swap(a_buffer_, b_buffer_);
      std::swap(a_offset_, b_offset_);
      std::swap(a_ld_, b_ld_);
      std::swap(a_transpose_, b_transpose_);
      std::swap(a_conjugate_, b_conjugate_);
      std::swap(a_one, b_one);
      std::swap(a_two, b_two);
      triangle_ = (triangle_ ==Triangle::kUpper) ? Triangle::kLower : Triangle::kUpper;
    }

    // Inderect kernel
    bool use_indirect = !(a_ld % 8 == 0 && b_ld % 8 == 0 && a_offset % 8 == 0 && b_offset % 8 == 0 && k % 32 == 0)
                        && (m * n * k > INDIRECT * INDIRECT * INDIRECT);
    if (use_indirect) {
      //printf("use indeirect\n");
      // Calculate if need transpose
      bool a_need_transpose = (a_transpose_ != Transpose::kNo);
      bool b_need_transpose = (b_transpose_ == Transpose::kNo);

      // Calculate temp buffer size
      size_t a_temp_size = m_ceiled * k_ceiled;
      size_t b_temp_size = n_ceiled * k_ceiled;

      // Calculate temp
      auto a_temp = Buffer<half>(context_, a_temp_size);
      auto b_temp = Buffer<half>(context_, b_temp_size);

      // Create events for opencl
      auto eventWaitList = std::vector<Event>();
      auto emptyEventList = std::vector<Event>();

      // Do transpose
      auto eventProcessA = Event();
      PadCopyTransposeMatrix(queue_, device_, db_, eventProcessA.pointer(), emptyEventList,
                            a_one, a_two, a_ld_, a_offset_, a_buffer_,
                            m_ceiled, k_ceiled, m_ceiled, 0, a_temp,
                            ConstantOne<half>(), program_,
                            true, a_need_transpose, false);
      eventWaitList.push_back(eventProcessA);

      // As above, but now for matrix B
      auto eventProcessB = Event();
      PadCopyTransposeMatrix(queue_, device_, db_, eventProcessB.pointer(), emptyEventList,
                            b_one, b_two, b_ld_, b_offset_, b_buffer_,
                            n_ceiled, k_ceiled, n_ceiled, 0, b_temp,
                            ConstantOne<half>(), program_,
                            true, b_need_transpose, false);
      eventWaitList.push_back(eventProcessB);

      // Retrieves the Xgemm kernel from the compiled binary
      auto kernel_name = (triangle_ ==Triangle::kUpper) ? "hgemm_indirect_upper" : "hgemm_indirect_lower";
      auto kernel = Kernel(program_, kernel_name);

      // Sets the kernel arguments
      kernel.SetArgument(0, static_cast<int>(m_ceiled));
      kernel.SetArgument(1, static_cast<int>(n_ceiled));
      kernel.SetArgument(2, static_cast<int>(k_ceiled));
      kernel.SetArgument(3, static_cast<int>(m_));
      kernel.SetArgument(4, static_cast<int>(n_));
      kernel.SetArgument(5, alpha);
      kernel.SetArgument(6, beta);
      kernel.SetArgument(7, a_temp());
      kernel.SetArgument(8, static_cast<int>(0));
      kernel.SetArgument(9, static_cast<int>(m_ceiled));
      kernel.SetArgument(10, b_temp());
      kernel.SetArgument(11, static_cast<int>(0));
      kernel.SetArgument(12, static_cast<int>(n_ceiled));
      kernel.SetArgument(13, c_buffer());
      kernel.SetArgument(14, static_cast<int>(c_offset));
      kernel.SetArgument(15, static_cast<int>(c_ld));

      // Computes the global and local thread sizes
      const auto global = std::vector<size_t>{
          (m_ceiled * MDIMCD) / WGDM,
          (n_ceiled * NDIMCD) / WGDN};
      const auto local = std::vector<size_t>{MDIMCD, NDIMCD};
          //---------------------------cal block id -----------------------
      const auto total_block = (global[0]/local[0])*(global[1]/local[1]);
      const auto num_block_y = global[1]/local[1];
      const auto real_total_block = (num_block_y*(num_block_y +1))/2;
      const auto global_real_dim = real_total_block >=8 ? 8 : real_total_block;

      std::vector<int>gid_y(real_total_block);
      std::vector<int>gid_x(real_total_block);
      int idex_id=0;
      if(triangle_==Triangle::kLower) {
        for(int i=0;i<num_block_y;i++)
        {
          for(int j=0;j<=i;j++){
            gid_y[idex_id]=i;
            gid_x[idex_id]=j;
            idex_id++;
          }
        }
      }
      else{
        for(int i=0;i<num_block_y;i++)
        {
          for(int j=i;j<num_block_y;j++){
            gid_y[idex_id]=i;
            gid_x[idex_id]=j;
            idex_id++;
          }
        }
      }
      auto gid_y_buffer = Buffer<int>(context_,real_total_block);
      auto gid_x_buffer = Buffer<int>(context_,real_total_block);

      gid_y_buffer.Write(queue_, real_total_block, gid_y);
      gid_x_buffer.Write(queue_, real_total_block, gid_x);
      kernel.SetArgument(16, gid_y_buffer);
      kernel.SetArgument(17, gid_x_buffer);
      //--------------------------end ----------------------------------
      for(int block_start_id = 0; block_start_id < real_total_block; block_start_id += global_real_dim){
          kernel.SetArgument(18, block_start_id);
          auto evt0 = (block_start_id + global_real_dim) >= real_total_block ? final_event : event_;
          auto evt = block_start_id==0 ? eventWaitList : emptyEventList;
          if(real_total_block - block_start_id >=global_real_dim){
          RunKernel(
              kernel, queue_, device_,
              std::vector<size_t>{
                  global_real_dim*local[0], local[1]},
              std::vector<size_t>{
                  local[0], local[1]},
              evt0, evt);
          }
          else{
          RunKernel(
              kernel, queue_, device_,
              std::vector<size_t>{
                  (real_total_block - block_start_id)*local[0], local[1]},
              std::vector<size_t>{
                  local[0], local[1]},
              evt0, evt);
          }
      }
      // Launches the kernel
      //RunKernel(kernel, queue_, device_, global, local, event_, eventWaitList);
      // queue_.Finish();
      // half b[n_ceiled * k_ceiled];
      // b_buffer.Read(queue_, n_ * k, b);
      // for (size_t i = 0; i < n_; i++) {
      //   for (size_t j = 0; j < k; j++) {
      //     printf("%.2f ", GetRealArg(b[i + j * n_]));
      //   }
      //   printf("\n");
      // }
      // printf("\n");

      // b_temp.Read(queue_, n_ceiled * k_ceiled, b, b_temp_offset);
      // for (size_t i = 0; i < n_ceiled; i++) {
      //   for (size_t j = 0; j < k_ceiled; j++) {
      //     printf("%.2f ", GetRealArg(b[i + j * n_ceiled]));
      //   }
      //   printf("\n");
      // }
      // printf("\n");

      return;
    } else {
      // Direct kernels
      //printf("use deirect kernels\n");
      // Run hgemm kernel optimized for JM9200
      std::string kernel_name;
      if (a_transpose_ == Transpose::kYes)
      {
        if (b_transpose_ == Transpose::kYes)
        {
          kernel_name = "";
          return;
        }
        else
        {
          kernel_name = (triangle_ ==Triangle::kUpper) ? "hgemmtn_upper" : "hgemmtn_lower";
        }
      }
      else
      {
        if (b_transpose_ == Transpose::kYes)
        {
          kernel_name = (triangle_ ==Triangle::kUpper) ? "hgemmnt_upper" : "hgemmnt_lower";
        }
        else
        {
          kernel_name = "";
          return;
        }
      }
      if (a_ld % 8 == 0 && b_ld % 8 == 0 && a_offset % 8 == 0 && b_offset % 8 == 0 && k % 32 == 0)
      {
        kernel_name += "_vv";
      }

      auto kernel = Kernel(program_, kernel_name);

      // Sets the kernel arguments
      kernel.SetArgument(0, static_cast<int>(m_));
      kernel.SetArgument(1, static_cast<int>(n_));
      kernel.SetArgument(2, static_cast<int>(k));
      kernel.SetArgument(3, alpha);
      kernel.SetArgument(4, beta);
      kernel.SetArgument(5, a_buffer_());
      kernel.SetArgument(6, static_cast<int>(a_offset_));
      kernel.SetArgument(7, static_cast<int>(a_ld_));
      kernel.SetArgument(8, b_buffer_());
      kernel.SetArgument(9, static_cast<int>(b_offset_));
      kernel.SetArgument(10, static_cast<int>(b_ld_));
      kernel.SetArgument(11, c_buffer());
      kernel.SetArgument(12, static_cast<int>(c_offset));
      kernel.SetArgument(13, static_cast<int>(c_ld));
      kernel.SetArgument(14, static_cast<int>(a_transpose_));
      kernel.SetArgument(15, static_cast<int>(b_transpose_));
      kernel.SetArgument(16, static_cast<int>(0));
      kernel.SetArgument(17, static_cast<int>(a_conjugate_));
      kernel.SetArgument(18, static_cast<int>(b_conjugate_));

      // Computes the global and local thread sizes
      const auto global = std::vector<size_t>{
          (m_ceiled * MDIMCD) / WGDM,
          (n_ceiled * NDIMCD) / WGDN};
      const auto local = std::vector<size_t>{MDIMCD, NDIMCD};
          //---------------------------cal block id -----------------------
      const auto total_block = (global[0]/local[0])*(global[1]/local[1]);
      const auto num_block_y = global[1]/local[1];
      const auto real_total_block = (num_block_y*(num_block_y +1))/2;
      const auto global_real_dim = real_total_block >=8 ? 8 : real_total_block;


      std::vector<int>gid_y(real_total_block);
      std::vector<int>gid_x(real_total_block);
      int idex_id=0;
      if(triangle_==Triangle::kLower) {
        for(int i=0;i<num_block_y;i++)
        {
          for(int j=0;j<=i;j++){
            gid_y[idex_id]=i;
            gid_x[idex_id]=j;
            idex_id++;
          }
        }
      }
      else{
        for(int i=0;i<num_block_y;i++)
        {
          for(int j=i;j<num_block_y;j++){
            gid_y[idex_id]=i;
            gid_x[idex_id]=j;
            idex_id++;
          }
        }
      }
      auto gid_y_buffer = Buffer<int>(context_,real_total_block);
      auto gid_x_buffer = Buffer<int>(context_,real_total_block);

      gid_y_buffer.Write(queue_, real_total_block, gid_y);
      gid_x_buffer.Write(queue_, real_total_block, gid_x);
      kernel.SetArgument(19, gid_y_buffer());
      kernel.SetArgument(20, gid_x_buffer());
      //printf("%d %d %d %d kernel name: %s\n",total_block, num_block_y,real_total_block,global_real_dim, kernel_name.c_str());
      //--------------------------end ----------------------------------
      for(int block_start_id = 0; block_start_id < real_total_block; block_start_id += global_real_dim){
          kernel.SetArgument(21, block_start_id);
          auto evt = (block_start_id + global_real_dim) >= real_total_block ? final_event : event_;
          if(real_total_block - block_start_id >=global_real_dim){
          RunKernel(
              kernel, queue_, device_,
              std::vector<size_t>{
                  global_real_dim*local[0], local[1]},
              std::vector<size_t>{
                  local[0], local[1]},
              evt);
          }
          else{
          RunKernel(
              kernel, queue_, device_,
              std::vector<size_t>{
                  (real_total_block - block_start_id)*local[0], local[1]},
              std::vector<size_t>{
                  local[0], local[1]},
              evt);
          }
      }
      // Launches the kernel
      //kernel.SetArgument(21, 0);
      //RunKernel(kernel, queue_, device_, global, local, event_);
      return;
    }
  }


  // =================================================================================================

  // The indirect version of GEMM. This uses the faster but non-general kernel. It has specific
  // requirements, but several pre and post-processing kernels take care of those. However, the
  // overhead of these extra kernels might not be ideal for certain devices/arguments.
  template <typename T>
  void XgemmSyrk<T>::GemmIndirect(const size_t m, const size_t n, const size_t k,
                              const T alpha,
                              const Buffer<T> &a_buffer, const size_t a_offset, const size_t a_ld,
                              const Buffer<T> &b_buffer, const size_t b_offset, const size_t b_ld,
                              const T beta,
                              const Buffer<T> &c_buffer, const size_t c_offset, const size_t c_ld,
                              const bool a_do_transpose, const bool b_do_transpose, const bool c_do_transpose,
                              const bool a_conjugate, const bool b_conjugate,
                              const size_t a_one, const size_t a_two,
                              const size_t b_one, const size_t b_two,
                              const size_t c_one, const size_t c_two,
                              const Buffer<T> &temp_buffer, const bool temp_buffer_provided)
  {

    // Calculates the ceiled versions of m, n, and k
    const auto m_ceiled = Ceil(m, db_["MWG"]);
    const auto n_ceiled = Ceil(n, db_["NWG"]);
    const auto k_ceiled = Ceil(k, db_["KWG"] * db_["KREG"]);

    // Computes the first and second "internal" (ceiled) dimensions of the 3 matrices taking into account
    // whether the matrices need to be rotated or not for the kernel.
    size_t a_one_i, a_two_i, b_one_i, b_two_i, c_one_i, c_two_i;
    CalculateInternalDimensions(m, n, k, db_["MWG"], db_["NWG"], db_["KWG"] * db_["KREG"],
                                a_one_i, a_two_i, b_one_i, b_two_i, c_one_i, c_two_i,
                                db_["GEMMK"]);

    // Determines whether or not temporary matrices are needed
    auto a_no_temp = NoTempBuffer(a_one, a_one_i, a_two, a_two_i, a_ld, a_offset, a_do_transpose, a_conjugate);
    auto b_no_temp = NoTempBuffer(b_one, b_one_i, b_two, b_two_i, b_ld, b_offset, b_do_transpose, b_conjugate);
    auto c_no_temp = NoTempBuffer(c_one, c_one_i, c_two, c_two_i, c_ld, c_offset, c_do_transpose, false);

    // Computes the sizes and offsets for (optional) temporary buffers for the 3 matrices
    auto b_temp_offset = size_t{0};
    auto c_temp_offset = size_t{0};
    const auto temp_size = ComputeTempSize(a_no_temp, b_no_temp, c_no_temp,
                                           a_one_i * a_two_i, b_one_i * b_two_i, c_one_i * c_two_i,
                                           b_temp_offset, c_temp_offset);
    if (!IsMultiple(b_temp_offset, db_["VWN"]))
    {
      throw BLASError(StatusCode::kUnexpectedError);
    }
    if (!IsMultiple(c_temp_offset, db_["VWM"]))
    {
      throw BLASError(StatusCode::kUnexpectedError);
    }

    // Creates the buffer for the (optional) temporary matrices. Note that we use 'a_buffer' in case
    // when no temporary buffer is needed, but that's just to make it compile: it is never used.
    const auto temp_buffer_all = (temp_buffer_provided) ? temp_buffer : ((temp_size > 0) ? Buffer<T>(context_, temp_size) : a_buffer);

    // Verifies if the provided temporary buffer is large enough
    if (temp_buffer_provided)
    {
      const auto required_size = temp_size * sizeof(T);
      if (temp_buffer_all.GetSize() < required_size)
      {
        throw BLASError(StatusCode::kInsufficientMemoryTemp);
      }
    }

    // Sets the buffer pointers for (temp) matrices A, B, and C
    const auto a_temp = (a_no_temp) ? a_buffer : temp_buffer_all;
    const auto b_temp = (b_no_temp) ? b_buffer : temp_buffer_all;
    const auto c_temp = (c_no_temp) ? c_buffer : temp_buffer_all;

    // Events of all kernels (including pre/post processing kernels)
    auto eventWaitList = std::vector<Event>();
    auto emptyEventList = std::vector<Event>();

    // Runs the pre-processing kernel for matrix A. This transposes the matrix, but also pads zeros
    // to fill it up until it reaches a certain multiple of size (kernel parameter dependent). In
    // case nothing has to be done, these kernels can be skipped.
    if (!a_no_temp)
    {
      auto eventProcessA = Event();
      PadCopyTransposeMatrix(queue_, device_, db_, eventProcessA.pointer(), emptyEventList,
                             a_one, a_two, a_ld, a_offset, a_buffer,
                             a_one_i, a_two_i, a_one_i, 0, a_temp,
                             ConstantOne<T>(), program_,
                             true, a_do_transpose, a_conjugate);
      eventWaitList.push_back(eventProcessA);
    }

    // As above, but now for matrix B
    if (!b_no_temp)
    {
      auto eventProcessB = Event();
      PadCopyTransposeMatrix(queue_, device_, db_, eventProcessB.pointer(), emptyEventList,
                             b_one, b_two, b_ld, b_offset, b_buffer,
                             b_one_i, b_two_i, b_one_i, b_temp_offset, b_temp,
                             ConstantOne<T>(), program_,
                             true, b_do_transpose, b_conjugate);
      eventWaitList.push_back(eventProcessB);
    }

    // As above, but now for matrix C. This is only necessary if C is used both as input and output.
    if (!c_no_temp && beta != static_cast<T>(0))
    {
      auto eventProcessC = Event();
      PadCopyTransposeMatrix(queue_, device_, db_, eventProcessC.pointer(), emptyEventList,
                             c_one, c_two, c_ld, c_offset, c_buffer,
                             c_one_i, c_two_i, c_one_i, c_temp_offset, c_temp,
                             ConstantOne<T>(), program_,
                             true, c_do_transpose, false);
      eventWaitList.push_back(eventProcessC);
    }

    // Retrieves the Xgemm kernel from the compiled binary
    auto kernel = Kernel(program_, "Xgemm");

    // Sets the kernel arguments
    kernel.SetArgument(0, static_cast<int>(m_ceiled));
    kernel.SetArgument(1, static_cast<int>(n_ceiled));
    kernel.SetArgument(2, static_cast<int>(k_ceiled));
    kernel.SetArgument(3, GetRealArg(alpha));
    kernel.SetArgument(4, GetRealArg(beta));
    kernel.SetArgument(5, a_temp());
    kernel.SetArgument(6, b_temp());
    kernel.SetArgument(7, c_temp());
    kernel.SetArgument(8, static_cast<int>(b_temp_offset / db_["VWN"]));
    kernel.SetArgument(9, static_cast<int>(c_temp_offset / db_["VWM"]));

    // Computes the global and local thread sizes
    const auto global_divider_one = c_want_rotated_(db_["GEMMK"]) ? db_["NWG"] : db_["MWG"];
    const auto global_divider_two = c_want_rotated_(db_["GEMMK"]) ? db_["MWG"] : db_["NWG"];
    const auto global = std::vector<size_t>{
        (c_one_i * db_["MDIMC"]) / global_divider_one,
        (c_two_i * db_["NDIMC"]) / global_divider_two};
    const auto local = std::vector<size_t>{db_["MDIMC"], db_["NDIMC"]};

    // Launches the kernel
    auto eventKernel = Event();
    auto eventPointer = (!c_no_temp) ? eventKernel.pointer() : event_;
    RunKernel(kernel, queue_, device_, global, local, eventPointer, eventWaitList);

    // Runs the post-processing kernel if needed
    if (!c_no_temp)
    {
      eventWaitList.push_back(eventKernel);
      PadCopyTransposeMatrix(queue_, device_, db_, event_, eventWaitList,
                             c_one_i, c_two_i, c_one_i, c_temp_offset, c_temp,
                             c_one, c_two, c_ld, c_offset, c_buffer,
                             ConstantOne<T>(), program_,
                             false, c_do_transpose, false);
    }
  }

  // =================================================================================================

  // The direct version of GEMM, requiring just one kernel, no pre or post-processing kernels.
  template <typename T>
  void XgemmSyrk<T>::GemmDirect(const size_t m, const size_t n, const size_t k,
                            const T alpha,
                            const Buffer<T> &a_buffer, const size_t a_offset, const size_t a_ld,
                            const Buffer<T> &b_buffer, const size_t b_offset, const size_t b_ld,
                            const T beta,
                            const Buffer<T> &c_buffer, const size_t c_offset, const size_t c_ld,
                            const bool a_do_transpose, const bool b_do_transpose, const bool c_do_transpose,
                            const bool a_conjugate, const bool b_conjugate)
  {

    // Retrieves the proper XgemmDirect kernel from the compiled binary
    const auto name = (a_do_transpose) ? (b_do_transpose ? "XgemmDirectTT" : "XgemmDirectTN") : (b_do_transpose ? "XgemmDirectNT" : "XgemmDirectNN");
    auto kernel = Kernel(program_, name);

    // Sets the kernel arguments
    kernel.SetArgument(0, static_cast<int>(m));
    kernel.SetArgument(1, static_cast<int>(n));
    kernel.SetArgument(2, static_cast<int>(k));
    kernel.SetArgument(3, GetRealArg(alpha));
    kernel.SetArgument(4, GetRealArg(beta));
    kernel.SetArgument(5, a_buffer());
    kernel.SetArgument(6, static_cast<int>(a_offset));
    kernel.SetArgument(7, static_cast<int>(a_ld));
    kernel.SetArgument(8, b_buffer());
    kernel.SetArgument(9, static_cast<int>(b_offset));
    kernel.SetArgument(10, static_cast<int>(b_ld));
    kernel.SetArgument(11, c_buffer());
    kernel.SetArgument(12, static_cast<int>(c_offset));
    kernel.SetArgument(13, static_cast<int>(c_ld));
    kernel.SetArgument(14, static_cast<int>(c_do_transpose));
    kernel.SetArgument(15, static_cast<int>(a_conjugate));
    kernel.SetArgument(16, static_cast<int>(b_conjugate));

    // Computes the global and local thread sizes
    const auto m_ceiled = Ceil(m, db_["WGD"]);
    const auto n_ceiled = Ceil(n, db_["WGD"]);
    const auto global = std::vector<size_t>{
        //  CeilDiv(m * db_["MDIMCD"], db_["WGD"]),
        //  CeilDiv(n * db_["NDIMCD"], db_["WGD"])
        (m_ceiled * db_["MDIMCD"]) / db_["WGD"],
        (n_ceiled * db_["NDIMCD"]) / db_["WGD"]};
    const auto local = std::vector<size_t>{db_["MDIMCD"], db_["NDIMCD"]};

    // Launches the kernel
    RunKernel(kernel, queue_, device_, global, local, event_);
  }

  // =================================================================================================

  // Compiles the templated class
  template class XgemmSyrk<half>;
  template class XgemmSyrk<float>;
  template class XgemmSyrk<double>;
  template class XgemmSyrk<float2>;
  template class XgemmSyrk<double2>;

  // =================================================================================================
} // namespace clblast
