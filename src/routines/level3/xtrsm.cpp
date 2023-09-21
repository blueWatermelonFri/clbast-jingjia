
// =================================================================================================
// This file is part of the CLBlast project. The project is licensed under Apache Version 2.0. This
// project loosely follows the Google C++ styleguide and uses a tab-size of two spaces and a max-
// width of 100 characters per line.
//
// Author(s):
//   Cedric Nugteren <www.cedricnugteren.nl>
//
// This file implements the triangular matrix solver (A * X = B) TRSM class. This code is based
// on the TRSM implementation in the CUDA version of Magma version 2.2.0 and the poster "Triangular
// Linear System Solver for GPU with CUDA and OpenCL" by Peng Du, Stanimire Tomov, Piotr Luszczek,
// and Jack Dongarra and the OpenCL implementation in clBLAS.
//
// =================================================================================================

#include "routines/level3/xtrsm.hpp"
#include "routines/levelx/xinvert.hpp"

#include <string>
#include <vector>

#include "../../kernels/level3/ctrsm/ICTRSMKernel.hpp"
#include "../../kernels/level3/cgemm/RuntimeContract.hpp"

namespace clblast
{

  namespace
  {
    template <typename T>
    class XtrsmJm
    {
    public:
      // Constructor
      XtrsmJm(const char *_option_str, Queue &queue, EventPointer event,
              const std::string &name, const std::vector<std::string> &kernel_names,
              const Precision precision,
              const std::vector<database::DatabaseEntry> &userDatabase,
              std::initializer_list<const char *> source) : precision_(precision), routine_name_(name), kernel_names_(kernel_names),
                                                            queue_(queue), event_(event), context_(queue_.GetContext()),
                                                            device_(queue_.GetDevice()), db_(kernel_names)
      {
        InitDatabase(device_, {"Xgemm"}, precision, userDatabase, db_);

        auto routine_info = routine_name_;
        // for (const auto &kernel_name : kernel_names_) {
        //   routine_info += "_" + kernel_name + db_(kernel_name).GetValuesString();
        // }
        // log_debug(routine_info);

        bool has_program;
        program_ = OptionProgramCache::Instance().Get(
            OptionProgramKeyRef{context_(), device_(), precision_, routine_name_,
                                std::string(_option_str)},
            &has_program);
        if (has_program)
        {
          return;
        }

        auto options = std::vector<std::string>();
        const auto environment_variable = std::getenv("CLBLAST_BUILD_OPTIONS");
        if (environment_variable != nullptr)
        {
          options.push_back(std::string(environment_variable));
        }

        const auto device_name = GetDeviceName(device_);
        const auto platform_id = device_.PlatformID();
        bool has_binary;
        auto binary = OptionBinaryCache::Instance().Get(
            OptionBinaryKeyRef{platform_id, precision_, routine_info, device_name,
                               std::string(_option_str)},
            &has_binary);
        if (has_binary)
        {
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
             !PrecisionSupported<double2>(device_)))
        {
          throw RuntimeErrorCode(StatusCode::kNoDoublePrecision);
        }
        if (precision_ == Precision::kHalf && !PrecisionSupported<half>(device_))
        {
          throw RuntimeErrorCode(StatusCode::kNoHalfPrecision);
        }

        // Collects the parameters for this device in the form of defines
        auto source_string = std::string{""};
        // for (const auto &kernel_name : kernel_names_) {
        //   source_string += db_(kernel_name).GetDefines();
        // }

        for (const char *s : source)
        {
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

      // Templated-precision implementation of the routine
      bool DoTrsm(const Layout layout, const Side side, const Triangle triangle,
                  const Transpose a_transpose, const Diagonal diagonal,
                  const size_t m, const size_t n, const T alpha,
                  const Buffer<T> &a_buffer, const size_t a_offset,
                  const size_t a_ld, const Buffer<T> &b_buffer,
                  const size_t b_offset, const size_t b_ld);

    protected:
      static void InitDatabase(
          const Device &device, const std::vector<std::string> &kernel_names,
          const Precision precision,
          const std::vector<database::DatabaseEntry> &userDatabase, Databases &db)
      {
        const auto platform_id = device.PlatformID();
        for (const auto &kernel_name : kernel_names)
        {

          // Queries the cache to see whether or not the kernel parameter database
          // is already there
          bool has_db;
          db(kernel_name) = DatabaseCache::Instance().Get(
              DatabaseKeyRef{platform_id, device(), precision, kernel_name},
              &has_db);
          if (has_db)
          {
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
      // moved implementation to cpp, no longer exposed to public domain.

      const Precision precision_;

      // The routine's name and the corresponding kernels
      const std::string routine_name_;
      const std::vector<std::string> kernel_names_;
      // The OpenCL objects, accessible only from derived classes
      Queue queue_;
      EventPointer event_;
      const Context context_;
      const Device device_;
      // Compiled program (either retrieved from cache or compiled in slow path)
      std::shared_ptr<Program> program_;

      // Connection to the database for all the device-specific parameters
      Databases db_;
    };

    template <>
    bool XtrsmJm<float>::DoTrsm(const Layout layout, const Side side, const Triangle triangle,
                                const Transpose a_transpose, const Diagonal diagonal,
                                const size_t m, const size_t n, const float alpha,
                                const Buffer<float> &a_buffer, const size_t a_offset,
                                const size_t a_ld, const Buffer<float> &b_buffer,
                                const size_t b_offset, const size_t b_ld)
    {
      if ((m == 0) || (n == 0)) { throw BLASError(StatusCode::kInvalidDimension); }
      const auto k = (side == Side::kLeft) ? m : n;
      TestMatrixA(k, k, a_buffer, a_offset, a_ld);
      TestMatrixB(m, n, b_buffer, b_offset, b_ld);
      const int isUnit = diagonal == Diagonal::kUnit ? 1 : 0;
      const int block_size = 128;
      std::string kernel_name_diagonal = "";
      std::string kernel_name_normal = "";
      bool bScalar = (a_ld % 128 == 0 && b_ld % 128 == 0 && m % 128 == 0 && n % 128 == 0) ? false : true;
      if(bScalar){
        if(triangle == Triangle::kLower && a_transpose == Transpose::kNo && side == Side::kLeft){
          kernel_name_diagonal = "strsm_diagonal_scalar_left_lower_NN";
          kernel_name_normal = "strsm_normal_scalar_left_lower_NN";
        }else if(triangle == Triangle::kUpper && a_transpose == Transpose::kYes && side == Side::kLeft){
          kernel_name_diagonal = "strsm_diagonal_scalar_left_upper_TN";
          kernel_name_normal = "strsm_normal_scalar_left_upper_TN";
        }else if(triangle == Triangle::kUpper && a_transpose == Transpose::kNo && side == Side::kLeft){
          kernel_name_diagonal = "strsm_diagonal_scalar_left_upper_NN";
          kernel_name_normal = "strsm_normal_scalar_left_upper_NN";
        }else if(triangle == Triangle::kLower && a_transpose == Transpose::kYes && side == Side::kLeft){
          kernel_name_diagonal = "strsm_diagonal_scalar_left_lower_TN";
          kernel_name_normal = "strsm_normal_scalar_left_lower_TN";
        }else if(triangle == Triangle::kLower && a_transpose == Transpose::kNo && side == Side::kRight){
            kernel_name_diagonal = "strsm_diagonal_scalar_right_lower_NN";
            kernel_name_normal = "strsm_normal_scalar_right_lower_NN";
        }else if(triangle == Triangle::kUpper && a_transpose == Transpose::kNo && side == Side::kRight){
            kernel_name_diagonal = "strsm_diagonal_scalar_right_upper_NN";
            kernel_name_normal = "strsm_normal_scalar_right_upper_NN";
        }else if(triangle == Triangle::kUpper && a_transpose == Transpose::kYes && side == Side::kRight){
            kernel_name_diagonal = "strsm_diagonal_scalar_right_upper_TN";
            kernel_name_normal = "strsm_normal_scalar_right_upper_TN";
        }else if(triangle == Triangle::kLower && a_transpose == Transpose::kYes && side == Side::kRight){
            kernel_name_diagonal = "strsm_diagonal_scalar_right_lower_TN";
            kernel_name_normal = "strsm_normal_scalar_right_lower_TN";
        }
      }else{
        if(triangle == Triangle::kLower && a_transpose == Transpose::kNo && side == Side::kLeft){
            kernel_name_diagonal = "strsm_diagonal_left_lower_NN";
            kernel_name_normal = "strsm_normal_left_lower_NN";
        }else if(triangle == Triangle::kUpper && a_transpose == Transpose::kYes && side == Side::kLeft){
            kernel_name_diagonal = "strsm_diagonal_left_upper_TN";
            kernel_name_normal = "strsm_normal_left_upper_TN";
        }else if(triangle == Triangle::kUpper && a_transpose == Transpose::kNo && side == Side::kLeft){
            kernel_name_diagonal = "strsm_diagonal_left_upper_NN";
            kernel_name_normal = "strsm_normal_left_upper_NN";
        }else if(triangle == Triangle::kLower && a_transpose == Transpose::kYes && side == Side::kLeft){
            kernel_name_diagonal = "strsm_diagonal_left_lower_TN";
            kernel_name_normal = "strsm_normal_left_lower_TN";
        }else if(triangle == Triangle::kLower && a_transpose == Transpose::kNo && side == Side::kRight){
            kernel_name_diagonal = "strsm_diagonal_right_lower_NN";
            kernel_name_normal = "strsm_normal_right_lower_NN";
        }else if(triangle == Triangle::kUpper && a_transpose == Transpose::kNo && side == Side::kRight){
            kernel_name_diagonal = "strsm_diagonal_right_upper_NN";
            kernel_name_normal = "strsm_normal_right_upper_NN";
        }else if(triangle == Triangle::kUpper && a_transpose == Transpose::kYes && side == Side::kRight){
            kernel_name_diagonal = "strsm_diagonal_right_upper_TN";
            kernel_name_normal = "strsm_normal_right_upper_TN";
        }else if(triangle == Triangle::kLower && a_transpose == Transpose::kYes && side == Side::kRight){
            kernel_name_diagonal = "strsm_diagonal_right_lower_TN";
            kernel_name_normal = "strsm_normal_right_lower_TN";
        }
      }

      //printf("kernel_name_diagonal: %s, kernel_name_normal: %s \n", kernel_name_diagonal.c_str(), kernel_name_normal.c_str());
      auto kernel_diagonal = Kernel(program_, kernel_name_diagonal);
      auto kernel_normal   = Kernel(program_, kernel_name_normal);
      const int thread_divide_dim = side == Side::kLeft ? n : m;
      //printf("thread_divide_dim: %d\n", thread_divide_dim);
      int real_block_num = ceil(double(thread_divide_dim) / block_size);
      real_block_num = real_block_num >= 8 ? 8 : real_block_num;
      std::vector<size_t> global;
      global.push_back(16 * real_block_num);
      global.push_back(16);
      std::vector<size_t> local;
      local.push_back(16);
      local.push_back(16);
      std::vector<Event> event_wait_list;
      const int tmp_m = ceil(float(m)/float(block_size)) * block_size;
      const int tmp_n = ceil(float(n)/float(block_size)) * block_size;
      if(side == Side::kLeft && triangle == Triangle::kUpper && a_transpose == Transpose::kYes ||
        side == Side::kLeft && triangle == Triangle::kLower && a_transpose == Transpose::kNo)
      {
        for(int mi = 0;mi < m;mi += block_size)
        {
            const int block_index_y = mi / block_size; 
            const auto trsm_alpha = (block_index_y == 0) ? alpha : ConstantOne<float>();
            for(int ni = 0; ni < n; ni += 8 * block_size){
                const int n_offset = ni;
                for(int ki = 0;ki < block_index_y * block_size; ki += block_index_y * block_size){
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(0), sizeof(int), &n_offset);
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(1), sizeof(int), &block_index_y);
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(2), sizeof(int), &m);
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(3), sizeof(int), &n);
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(4), sizeof(int), &k);
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(5), sizeof(cl_mem), &a_buffer());
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(6), sizeof(int), &a_offset);
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(7), sizeof(int), &a_ld);
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(8), sizeof(float), &alpha);
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(9), sizeof(cl_mem), &b_buffer());
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(10), sizeof(int), &b_offset);
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(11), sizeof(int), &b_ld);
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(12), sizeof(int), &isUnit);
                  //printf("kernel_normal : ni: %d, block_index_y: %d\n",ni, block_index_y);
                  auto event = Event();
                  RunKernel(kernel_normal, queue_, device_, global, local, event.pointer(),event_wait_list);
                  event_wait_list.push_back(event);     
              }
              for(int ki = block_index_y * block_size;ki < (block_index_y + 1) * block_size; ki += (block_index_y + 1) * block_size){
                  
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(0), sizeof(int), &n_offset);
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(1), sizeof(int), &block_index_y);
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(2), sizeof(int), &m);
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(3), sizeof(int), &n);
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(4), sizeof(int), &k);
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(5), sizeof(cl_mem), &a_buffer());
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(6), sizeof(int), &a_offset);
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(7), sizeof(int), &a_ld);
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(8), sizeof(float), &trsm_alpha);
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(9), sizeof(cl_mem), &b_buffer());
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(10), sizeof(int), &b_offset);
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(11), sizeof(int), &b_ld);
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(12), sizeof(int), &isUnit);
                  bool is_last_kernel = ((mi + block_size) >= m && (ni + 8 * block_size) >= n);
                  //printf("kernel_diagonal :is_last_kernel: %d,ni: %d, block_index_y: %d\n",is_last_kernel,ni, block_index_y);
                  auto event = Event();
                  auto event_pointer = is_last_kernel ? event_: event.pointer();
                  RunKernel(kernel_diagonal, queue_, device_, global, local, event_pointer,event_wait_list);
                  if(!is_last_kernel){
                    event_wait_list.push_back(event);
                  }
              }
            }
        }
      }else if(side == Side::kRight && triangle == Triangle::kLower && a_transpose == Transpose::kNo || 
              side == Side::kRight && triangle == Triangle::kUpper && a_transpose == Transpose::kYes)
      {
        //printf("tmp_n: %d,tmp_m: %d\n", tmp_n,tmp_m);
        for(int ni = tmp_n - block_size;ni >=0 ;ni -= block_size)
        {
            const int block_index_x = ni / block_size; 
            const auto trsm_alpha = (block_index_x == (tmp_n / block_size - 1)) ? alpha : ConstantOne<float>();
            for(int mi = 0; mi < m; mi += real_block_num * block_size){
                const int m_offset = mi;
                for(int ki =(block_index_x + 1) * block_size;ki < k; ki += k){
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(0), sizeof(int), &m_offset);
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(1), sizeof(int), &block_index_x);
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(2), sizeof(int), &m);
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(3), sizeof(int), &n);
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(4), sizeof(int), &k);
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(5), sizeof(cl_mem), &a_buffer());
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(6), sizeof(int), &a_offset);
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(7), sizeof(int), &a_ld);
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(8), sizeof(float), &alpha);
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(9), sizeof(cl_mem), &b_buffer());
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(10), sizeof(int), &b_offset);
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(11), sizeof(int), &b_ld);
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(12), sizeof(int), &isUnit);
                  //printf("kernel_normal : ni: %d, block_index_x: %d\n",ni, block_index_x);
                  auto event = Event();
                  RunKernel(kernel_normal, queue_, device_, global, local, event.pointer(),event_wait_list);
                  event_wait_list.push_back(event);        
              }
              for(int ki = block_index_x * block_size;ki < (block_index_x + 1) * block_size; ki += (block_index_x + 1) * block_size){
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(0), sizeof(int), &m_offset);
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(1), sizeof(int), &block_index_x);
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(2), sizeof(int), &m);
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(3), sizeof(int), &n);
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(4), sizeof(int), &k);
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(5), sizeof(cl_mem), &a_buffer());
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(6), sizeof(int), &a_offset);
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(7), sizeof(int), &a_ld);
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(8), sizeof(float), &trsm_alpha);
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(9), sizeof(cl_mem), &b_buffer());
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(10), sizeof(int), &b_offset);
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(11), sizeof(int), &b_ld);
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(12), sizeof(int), &isUnit);
                  bool is_last_kernel = ((ni - block_size) < 0 && (mi + 8 * block_size) >= m);
                  //printf("kernel_diagonal : is_last_kernel: %d,ni: %d, block_index_x: %d\n",is_last_kernel,ni, block_index_x);
                  auto event = Event();
                  auto event_pointer = is_last_kernel ? event_: event.pointer();
                  RunKernel(kernel_diagonal, queue_, device_, global, local, event_pointer,event_wait_list);
                  if(!is_last_kernel){
                    event_wait_list.push_back(event);
                  }
              }
            }
        }
      }else if(side == Side::kRight && triangle == Triangle::kUpper && a_transpose == Transpose::kNo ||
              side == Side::kRight && triangle == Triangle::kLower && a_transpose == Transpose::kYes){
        for(int ni = 0;ni < n ;ni += block_size)
        {
            const int block_index_x = ni / block_size; 
            const auto trsm_alpha = (block_index_x == 0) ? alpha : ConstantOne<float>();
            for(int mi = 0; mi < m; mi += 8 * block_size){
                const int m_offset = mi;
                for(int ki =0;ki < (block_index_x) * block_size; ki += (block_index_x) * block_size){
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(0), sizeof(int), &m_offset);
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(1), sizeof(int), &block_index_x);
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(2), sizeof(int), &m);
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(3), sizeof(int), &n);
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(4), sizeof(int), &k);
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(5), sizeof(cl_mem), &a_buffer());
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(6), sizeof(int), &a_offset);
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(7), sizeof(int), &a_ld);
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(8), sizeof(float), &alpha);
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(9), sizeof(cl_mem), &b_buffer());
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(10), sizeof(int), &b_offset);
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(11), sizeof(int), &b_ld);
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(12), sizeof(int), &isUnit);
                  //printf("kernel_normal ni: %d,block_index_x: %d\n", ni, block_index_x);
                  auto event = Event();
                  RunKernel(kernel_normal, queue_, device_, global, local, event.pointer(),event_wait_list);
                  event_wait_list.push_back(event);       
              }
              for(int ki = block_index_x * block_size;ki < (block_index_x + 1) * block_size; ki += (block_index_x + 1) * block_size){
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(0), sizeof(int), &m_offset);
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(1), sizeof(int), &block_index_x);
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(2), sizeof(int), &m);
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(3), sizeof(int), &n);
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(4), sizeof(int), &k);
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(5), sizeof(cl_mem), &a_buffer());
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(6), sizeof(int), &a_offset);
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(7), sizeof(int), &a_ld);
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(8), sizeof(float), &trsm_alpha);
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(9), sizeof(cl_mem), &b_buffer());
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(10), sizeof(int), &b_offset);
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(11), sizeof(int), &b_ld);
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(12), sizeof(int), &isUnit);
                  bool is_last_kernel = ((ni + block_size) >= n && (mi + 8 * block_size) >= m);
                  //printf("kernel_diagonal : is_last_kernel: %d,ni: %d, block_index_x: %d\n",is_last_kernel,ni, block_index_x);
                  auto event = Event();
                  auto event_pointer = is_last_kernel ? event_: event.pointer();
                  RunKernel(kernel_diagonal, queue_, device_, global, local, event_pointer,event_wait_list);
                  if(!is_last_kernel){
                    event_wait_list.push_back(event);
                  }
              }
            }
        }
      }else if(side == Side::kLeft && triangle == Triangle::kUpper && a_transpose == Transpose::kNo ||
              side == Side::kLeft && triangle == Triangle::kLower && a_transpose == Transpose::kYes)
      {
        for(int mi = tmp_m - block_size;mi >= 0;mi -= block_size)
        {
            const int block_index_y = mi / block_size; 
            const auto trsm_alpha = (block_index_y == (tmp_m / block_size - 1)) ? alpha : ConstantOne<float>();
            for(int ni = 0; ni < n; ni += 8 * block_size)
            {
                const int n_offset = ni;
                for(int ki = tmp_m - block_size; ki > block_index_y * block_size; ki -= (tmp_m - block_size - block_index_y * block_size))
                {
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(0), sizeof(int), &n_offset);
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(1), sizeof(int), &block_index_y);
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(2), sizeof(int), &m);
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(3), sizeof(int), &n);
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(4), sizeof(int), &k);
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(5), sizeof(cl_mem), &a_buffer());
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(6), sizeof(int), &a_offset);
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(7), sizeof(int), &a_ld);
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(8), sizeof(float), &alpha);
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(9), sizeof(cl_mem), &b_buffer());
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(10), sizeof(int), &b_offset);
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(11), sizeof(int), &b_ld);
                  clSetKernelArg(kernel_normal(), static_cast<cl_uint>(12), sizeof(int), &isUnit);
                  //printf("kernel_normal : ni: %d,block_index_y: %d\n", ni, block_index_y);
                  auto event = Event();
                  RunKernel(kernel_normal, queue_, device_, global, local, event.pointer(),event_wait_list);
                  event_wait_list.push_back(event);    
               }
              for(int ki = block_index_y * block_size;ki < (block_index_y + 1) * block_size; ki += (block_index_y + 1) * block_size)
              {
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(0), sizeof(int), &n_offset);
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(1), sizeof(int), &block_index_y);
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(2), sizeof(int), &m);
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(3), sizeof(int), &n);
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(4), sizeof(int), &k);
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(5), sizeof(cl_mem), &a_buffer());
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(6), sizeof(int), &a_offset);
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(7), sizeof(int), &a_ld);
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(8), sizeof(float), &trsm_alpha);
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(9), sizeof(cl_mem), &b_buffer());
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(10), sizeof(int), &b_offset);
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(11), sizeof(int), &b_ld);
                  clSetKernelArg(kernel_diagonal(), static_cast<cl_uint>(12), sizeof(int), &isUnit);
                  bool is_last_kernel = ((mi - block_size) < 0 && (ni + 8 * block_size) >= n);
                  //printf("kernel_diagonal :is_last_kernel: %d,ni: %d, block_index_y: %d\n",is_last_kernel,ni, block_index_y);
                  auto event = Event();
                  auto event_pointer = is_last_kernel ? event_: event.pointer();
                  RunKernel(kernel_diagonal, queue_, device_, global, local, event_pointer,event_wait_list);
                  if(!is_last_kernel){
                    event_wait_list.push_back(event);
                  }
              }
           }
        }
      }
      return true;
    }

    template <>
    bool XtrsmJm<float2>::DoTrsm(const Layout layout, const Side side, const Triangle triangle,
                                 const Transpose a_transpose, const Diagonal diagonal,
                                 const size_t m, const size_t n, const float2 alpha,
                                 const Buffer<float2> &a_buffer, const size_t a_offset,
                                 const size_t a_ld, const Buffer<float2> &b_buffer,
                                 const size_t b_offset, const size_t b_ld)
    {
      using namespace utility;

      RuntimeContract rtc;
      auto &ktype = ICTRSMKernel::GetKernel(triangle, side, a_transpose, diagonal);

      auto kdiag_name = ktype.GetDiagPhaseKernelName(layout, a_transpose, side, triangle, diagonal, m, n, a_ld, b_ld, a_offset, b_offset);
      auto kndg_name = ktype.GetNonDiagPhaseKernelName(layout, a_transpose, side, triangle, diagonal, m, n, a_ld, b_ld, a_offset, b_offset);

      auto extra_size = ktype.GetExtraDevMemSize(
          layout, a_transpose, side, triangle, diagonal, m, n, a_ld, b_ld, a_offset, b_offset);
      auto buf_rhs_temp = Buffer<float2>(context_, extra_size);
      // std::printf("TRSMKERNEL %ld,%ld,%ld\n", m, n, m);
      if (kdiag_name && kndg_name)
      {
        rtc.EnsureExpect(layout, Layout::kColMajor);

        auto kernel_diag = Kernel(program_, kdiag_name);
        auto kernel_ndg = Kernel(program_, kndg_name);

        auto work = ktype.BatchBegin(layout, a_transpose, side, triangle, diagonal, m, n);
        while (work)
        {
          if (side == Side::kLeft)
          {
            {
              auto args = 0;
              kernel_ndg.SetArgument(args++, (int)m);
              kernel_ndg.SetArgument(args++, (int)n);
              kernel_ndg.SetArgument(args++, (int)m);
              kernel_ndg.SetArgument(args++, buf_rhs_temp());
              kernel_ndg.SetArgument(args++, ktype.GetBatchGm());
              kernel_ndg.SetArgument(args++, a_buffer());
              kernel_ndg.SetArgument(args++, (int)a_ld);
              kernel_ndg.SetArgument(args++, b_buffer());
              kernel_ndg.SetArgument(args++, (int)b_ld);
              kernel_ndg.SetArgument(args++, b_buffer());
              kernel_ndg.SetArgument(args++, (int)b_ld);
              kernel_ndg.SetArgument(args++, alpha.real());
              kernel_ndg.SetArgument(args++, alpha.imag());
              kernel_ndg.SetArgument(args++, ktype.GetAConjSign(a_transpose));
              kernel_ndg.SetArgument(args++, ktype.GetBConjSign(Transpose::kNo));
              kernel_ndg.SetArgument(args++, (int)(alpha != float2{0}));
            }
            {
              auto args = 0;
              kernel_diag.SetArgument(args++, (int)m);
              kernel_diag.SetArgument(args++, (int)n);
              kernel_diag.SetArgument(args++, (int)m);
              kernel_diag.SetArgument(args++, buf_rhs_temp());
              kernel_diag.SetArgument(args++, ktype.GetBatchGm());
              kernel_diag.SetArgument(args++, a_buffer());
              kernel_diag.SetArgument(args++, (int)a_ld);
              kernel_diag.SetArgument(args++, b_buffer());
              kernel_diag.SetArgument(args++, (int)b_ld);
              kernel_diag.SetArgument(args++, b_buffer());
              kernel_diag.SetArgument(args++, (int)b_ld);
              kernel_diag.SetArgument(args++, ktype.GetAConjSign(a_transpose));
              kernel_diag.SetArgument(args++, ktype.GetBConjSign(Transpose::kNo));
              kernel_diag.SetArgument(args++, (int)(diagonal == Diagonal::kUnit));
            }
          }
          else if (side == Side::kRight)
          {

            {
              auto args = 0;
              kernel_ndg.SetArgument(args++, (int)m);
              kernel_ndg.SetArgument(args++, (int)n);
              kernel_ndg.SetArgument(args++, (int)n);
              kernel_ndg.SetArgument(args++, a_buffer());
              kernel_ndg.SetArgument(args++, (int)a_ld);
              kernel_ndg.SetArgument(args++, b_buffer());
              kernel_ndg.SetArgument(args++, (int)b_ld);
              kernel_ndg.SetArgument(args++, b_buffer());
              kernel_ndg.SetArgument(args++, (int)b_ld);
              kernel_ndg.SetArgument(args++, alpha.real());
              kernel_ndg.SetArgument(args++, alpha.imag());
              kernel_ndg.SetArgument(args++, ktype.GetAConjSign(a_transpose));
              kernel_ndg.SetArgument(args++, ktype.GetBConjSign(Transpose::kNo));
              kernel_ndg.SetArgument(args++, (int)(alpha != float2{0}));
              kernel_ndg.SetArgument(args++, (int)(diagonal == Diagonal::kUnit));
              kernel_ndg.SetArgument(args++, ktype.GetBatchGm());
            }
            {
              auto args = 0;
              kernel_diag.SetArgument(args++, (int)m);
              kernel_diag.SetArgument(args++, (int)n);
              kernel_diag.SetArgument(args++, (int)n);
              kernel_diag.SetArgument(args++, a_buffer());
              kernel_diag.SetArgument(args++, (int)a_ld);
              kernel_diag.SetArgument(args++, b_buffer());
              kernel_diag.SetArgument(args++, (int)b_ld);
              kernel_diag.SetArgument(args++, b_buffer());
              kernel_diag.SetArgument(args++, (int)b_ld);
              kernel_diag.SetArgument(args++, alpha.real());
              kernel_diag.SetArgument(args++, alpha.imag());
              kernel_diag.SetArgument(args++, ktype.GetAConjSign(a_transpose));
              kernel_diag.SetArgument(args++, ktype.GetBConjSign(Transpose::kNo));
              kernel_diag.SetArgument(args++, (int)(alpha != float2{0}));
              kernel_diag.SetArgument(args++, (int)(diagonal == Diagonal::kUnit));
              kernel_diag.SetArgument(args++, ktype.GetBatchGm());
            }
          }
          else
          {
            rtc.Error("unhandled side.");
          }
          //////////////////////////////////////////////////////////////////////////////////////////
          const auto global_dim = ktype.GetGlobalDim(m, n);
          const auto block_dim = ktype.GetBlockDim(m, n);
          /*
          printf(
              "Workload %d, grid:%ld,%ld (4xtra=%ld) m,n = %ld,%ld, lda,ldb = %ld,%ld\n",
              ktype.GetBatchGm(),
              global_dim[0], global_dim[1], extra_size, m, n, a_ld, b_ld);
*/

          {
            auto ndg_event = Event();
            RunKernel(
                kernel_ndg, queue_, device_,
                std::vector<size_t>{
                    global_dim[0], global_dim[1]},
                std::vector<size_t>{
                    block_dim[0], block_dim[1]},
                ndg_event.pointer());
            ndg_event.WaitForCompletion();
          }
          // printf("offdiag phase = %s complete \n", kndg_name);
          {
            auto dg_event = Event();
            RunKernel(
                kernel_diag, queue_, device_,
                std::vector<size_t>{
                    global_dim[0], global_dim[1]},
                std::vector<size_t>{
                    block_dim[0], block_dim[1]},
                dg_event.pointer());
            dg_event.WaitForCompletion();
          }
          // printf("diag phase = %s complete \n", kdiag_name);
          work = ktype.BatchNext(layout, a_transpose, side, triangle, diagonal, m, n);
        }
        return true;
      }
      return false;
    }

    template <>
    bool XtrsmJm<double>::DoTrsm(const Layout layout, const Side side, const Triangle triangle,
                                 const Transpose a_transpose, const Diagonal diagonal,
                                 const size_t m, const size_t n, const double alpha,
                                 const Buffer<double> &a_buffer, const size_t a_offset,
                                 const size_t a_ld, const Buffer<double> &b_buffer,
                                 const size_t b_offset, const size_t b_ld)
    {
      return false;
    }

    template <>
    bool XtrsmJm<double2>::DoTrsm(const Layout layout, const Side side, const Triangle triangle,
                                  const Transpose a_transpose, const Diagonal diagonal,
                                  const size_t m, const size_t n, const double2 alpha,
                                  const Buffer<double2> &a_buffer, const size_t a_offset,
                                  const size_t a_ld, const Buffer<double2> &b_buffer,
                                  const size_t b_offset, const size_t b_ld)
    {
      return false;
    }

    template <>
    bool XtrsmJm<half>::DoTrsm(const Layout layout, const Side side, const Triangle triangle,
                               const Transpose a_transpose, const Diagonal diagonal,
                               const size_t m, const size_t n, const half alpha,
                               const Buffer<half> &a_buffer, const size_t a_offset,
                               const size_t a_ld, const Buffer<half> &b_buffer,
                               const size_t b_offset, const size_t b_ld)
    {
      return false;
    }

  } // namespace
  // =================================================================================================

  // Constructor: forwards to base class constructor
  template <typename T>
  Xtrsm<T>::Xtrsm(Queue &queue, EventPointer event, const std::string &name) : Xgemm<T>(queue, event, name) {}
  // =================================================================================================
  template <>
  void Xtrsm<float>::DoTrsm(const Layout layout, Side side, Triangle triangle,
                             const Transpose a_transpose, const Diagonal diagonal,
                             size_t m, size_t n,
                             const float alpha,
                             const Buffer<float> &a_buffer, const size_t a_offset, const size_t a_ld,
                             const Buffer<float> &b_buffer, const size_t b_offset, const size_t b_ld)
  {
       if((layout == Layout::kColMajor && triangle == Triangle::kLower && a_transpose == Transpose::kNo && side == Side::kLeft) ||
          (layout == Layout::kRowMajor && triangle == Triangle::kUpper && a_transpose == Transpose::kNo && side == Side::kRight)){
          
          auto xtrsmJm = XtrsmJm<float>("l_l_n",queue_, Routine::event_,std::string(""),
                                    {"strsm_normal"},
                                    PrecisionValue<float>(),{},{
            #include "../../kernels/level3/xtrsm_common.opencl"
            #include "../../kernels/level3/xtrsm_left_lower_NN.opencl"
          });
          if (layout == Layout::kRowMajor) {
              std::swap(m, n);
              side = (side == Side::kLeft) ? Side::kRight : Side::kLeft;
              triangle = (triangle == Triangle::kLower) ? Triangle::kUpper : Triangle::kLower;
          }
          xtrsmJm.DoTrsm(layout, side, triangle, a_transpose, diagonal, m, n, alpha, a_buffer, a_offset, a_ld,
                          b_buffer, b_offset, b_ld);
          return;
      }else if((layout == Layout::kColMajor && triangle == Triangle::kUpper && a_transpose == Transpose::kYes && side == Side::kLeft) ||
              (layout == Layout::kRowMajor && triangle == Triangle::kLower && a_transpose == Transpose::kYes && side == Side::kRight)){
          auto xtrsmJm = XtrsmJm<float>("l_u_t",queue_, Routine::event_,std::string(""),
                                    {"strsm_normal"},
                                    PrecisionValue<float>(),{},{
            #include "../../kernels/level3/xtrsm_common.opencl"
            #include "../../kernels/level3/xtrsm_left_upper_TN.opencl"

          });
          if (layout == Layout::kRowMajor) {
              std::swap(m, n);
              side = (side == Side::kLeft) ? Side::kRight : Side::kLeft;
              triangle = (triangle == Triangle::kLower) ? Triangle::kUpper : Triangle::kLower;
          }
          xtrsmJm.DoTrsm(layout, side, triangle, a_transpose, diagonal, m, n, alpha, a_buffer, a_offset, a_ld,
                          b_buffer, b_offset, b_ld);
          return;
      }else if( (layout == Layout::kColMajor && triangle == Triangle::kUpper && a_transpose == Transpose::kNo && side == Side::kLeft ) ||
                (layout == Layout::kRowMajor && triangle == Triangle::kLower && a_transpose == Transpose::kNo && side == Side::kRight)){
          auto xtrsmJm = XtrsmJm<float>("l_u_n",queue_, Routine::event_,std::string(""),
                                    {"strsm_normal"},
                                    PrecisionValue<float>(),{},{
            #include "../../kernels/level3/xtrsm_common.opencl"
            #include "../../kernels/level3/xtrsm_left_upper_NN.opencl"
          });
          if (layout == Layout::kRowMajor) {
              std::swap(m, n);
              side = (side == Side::kLeft) ? Side::kRight : Side::kLeft;
              triangle = (triangle == Triangle::kLower) ? Triangle::kUpper : Triangle::kLower;
          }
          xtrsmJm.DoTrsm(layout, side, triangle, a_transpose, diagonal, m, n, alpha, a_buffer, a_offset, a_ld,
                          b_buffer, b_offset, b_ld);
          return;
      }else if((layout == Layout::kColMajor && triangle == Triangle::kLower && a_transpose == Transpose::kYes && side == Side::kLeft) ||
              (layout == Layout::kRowMajor && triangle == Triangle::kUpper && a_transpose == Transpose::kYes && side == Side::kRight)){
          auto xtrsmJm = XtrsmJm<float>("l_l_t",queue_, Routine::event_,std::string(""),
                                    {"strsm_normal"},
                                    PrecisionValue<float>(),{},{
            #include "../../kernels/level3/xtrsm_common.opencl"
            #include "../../kernels/level3/xtrsm_left_lower_TN.opencl"
          });
          if (layout == Layout::kRowMajor) {
              std::swap(m, n);
              side = (side == Side::kLeft) ? Side::kRight : Side::kLeft;
              triangle = (triangle == Triangle::kLower) ? Triangle::kUpper : Triangle::kLower;
          }
          xtrsmJm.DoTrsm(layout, side, triangle, a_transpose, diagonal, m, n, alpha, a_buffer, a_offset, a_ld,
                          b_buffer, b_offset, b_ld);
          return;
      }
      else if((layout == Layout::kColMajor && triangle == Triangle::kLower && a_transpose == Transpose::kNo && side == Side::kRight) ||
              (layout == Layout::kRowMajor && triangle == Triangle::kUpper && a_transpose == Transpose::kNo && side == Side::kLeft ) ){

          auto xtrsmJm = XtrsmJm<float>("r_l_n",queue_, Routine::event_,std::string(""),
                                    {"strsm_normal"},
                                    PrecisionValue<float>(),{},{
            #include "../../kernels/level3/xtrsm_common.opencl"
            #include "../../kernels/level3/xtrsm_right_lower_NN.opencl"           
          });
          if (layout == Layout::kRowMajor) {
              std::swap(m, n);
              side = (side == Side::kLeft) ? Side::kRight : Side::kLeft;
              triangle = (triangle == Triangle::kLower) ? Triangle::kUpper : Triangle::kLower;
          }
          xtrsmJm.DoTrsm(layout, side, triangle, a_transpose, diagonal, m, n, alpha, a_buffer, a_offset, a_ld,
                          b_buffer, b_offset, b_ld);
          return;
      }else if((layout == Layout::kColMajor && triangle == Triangle::kUpper && a_transpose == Transpose::kNo && side == Side::kRight) ||
              (layout == Layout::kRowMajor && triangle == Triangle::kLower && a_transpose == Transpose::kNo && side == Side::kLeft )){
          auto xtrsmJm = XtrsmJm<float>("r_u_n",queue_, Routine::event_,std::string(""),
                                    {"strsm_normal"},
                                    PrecisionValue<float>(),{},{
            #include "../../kernels/level3/xtrsm_common.opencl"
            #include "../../kernels/level3/xtrsm_right_upper_NN.opencl"
          });
          if (layout == Layout::kRowMajor) {
              std::swap(m, n);
              side = (side == Side::kLeft) ? Side::kRight : Side::kLeft;
              triangle = (triangle == Triangle::kLower) ? Triangle::kUpper : Triangle::kLower;
          }
          xtrsmJm.DoTrsm(layout, side, triangle, a_transpose, diagonal, m, n, alpha, a_buffer, a_offset, a_ld,
                          b_buffer, b_offset, b_ld);
          return;
      }else if((layout == Layout::kColMajor && triangle == Triangle::kUpper && a_transpose == Transpose::kYes && side == Side::kRight) ||
              (layout == Layout::kRowMajor && triangle == Triangle::kLower && a_transpose == Transpose::kYes && side == Side::kLeft) ){
          auto xtrsmJm = XtrsmJm<float>("r_u_t",queue_, Routine::event_,std::string(""),
                                    {"strsm_normal"},
                                    PrecisionValue<float>(),{},{
            #include "../../kernels/level3/xtrsm_common.opencl"
            #include "../../kernels/level3/xtrsm_right_upper_TN.opencl"
          });
          if (layout == Layout::kRowMajor) {
              std::swap(m, n);
              side = (side == Side::kLeft) ? Side::kRight : Side::kLeft;
              triangle = (triangle == Triangle::kLower) ? Triangle::kUpper : Triangle::kLower;
          }
          xtrsmJm.DoTrsm(layout, side, triangle, a_transpose, diagonal, m, n, alpha, a_buffer, a_offset, a_ld,
                          b_buffer, b_offset, b_ld);
          return;
      }else if((layout == Layout::kColMajor && triangle == Triangle::kLower && a_transpose == Transpose::kYes && side == Side::kRight) ||
              (layout == Layout::kRowMajor && triangle == Triangle::kUpper && a_transpose == Transpose::kYes && side == Side::kLeft)){
          auto xtrsmJm = XtrsmJm<float>("r_l_t",queue_, Routine::event_,std::string(""),
                                    {"strsm_normal"},
                                    PrecisionValue<float>(),{},{
            #include "../../kernels/level3/xtrsm_common.opencl"
            #include "../../kernels/level3/xtrsm_right_lower_TN.opencl"
          });
          if (layout == Layout::kRowMajor) {
              std::swap(m, n);
              side = (side == Side::kLeft) ? Side::kRight : Side::kLeft;
              triangle = (triangle == Triangle::kLower) ? Triangle::kUpper : Triangle::kLower;
          }
          xtrsmJm.DoTrsm(layout, side, triangle, a_transpose, diagonal, m, n, alpha, a_buffer, a_offset, a_ld,
                          b_buffer, b_offset, b_ld);
          return;
      }
  }
  // The entry point: transforming into col-major (if needed) and then running the col-major version
  template <>
  void Xtrsm<float2>::DoTrsm(const Layout layout, Side side, Triangle triangle,
                             const Transpose a_transpose, const Diagonal diagonal,
                             size_t m, size_t n,
                             const float2 alpha,
                             const Buffer<float2> &a_buffer, const size_t a_offset, const size_t a_ld,
                             const Buffer<float2> &b_buffer, const size_t b_offset, const size_t b_ld)
  {
    {
      if ((m == 0) || (n == 0))
      {
        throw BLASError(StatusCode::kInvalidDimension);
      }
      // Computes the k dimension. This is based on whether or not matrix is A (on the left)
      // or B (on the right) in the Xgemm routine.
      const auto k = (side == Side::kLeft) ? m : n;
      // Checks for validity of the triangular A matrix
      TestMatrixA(k, k, a_buffer, a_offset, a_ld);

      // Checks for validity of the input B matrix
      TestMatrixB(m, n, b_buffer, b_offset, b_ld);
      // Converts row-major to a col-major problem:
      // The idea is that
      //   B = A*X
      // can be computed as
      //   B' = (A*X)' = X'*A'
      // Since changing the order is basically a transpose on each matrix, the formula becomes:
      //   B = X*A
      // So only the side (left/right) and the triangle (upper/lower) are changed and M/N are swapped
    }
    if (layout == Layout::kRowMajor)
    {
      std::swap(m, n);
      side = (side == Side::kLeft) ? Side::kRight : Side::kLeft;
      triangle = (triangle == Triangle::kLower) ? Triangle::kUpper : Triangle::kLower;
    }

    static XtrsmJm<float2> xtrsm_instance("", queue_, Routine::event_, "", {}, PrecisionValue<float2>(), {},
                                          {
                                              //
                                              ICTRSMKernel::GetKernel<Triangle::kLower, Side::kLeft, Transpose::kNo>().GetCLSource(),   //
                                              ICTRSMKernel::GetKernel<Triangle::kUpper, Side::kLeft, Transpose::kNo>().GetCLSource(),   //
                                              ICTRSMKernel::GetKernel<Triangle::kLower, Side::kLeft, Transpose::kYes>().GetCLSource(),  //
                                              ICTRSMKernel::GetKernel<Triangle::kUpper, Side::kLeft, Transpose::kYes>().GetCLSource(),  //
                                                                                                                                        ////////////////////////////////////////
                                              ICTRSMKernel::GetKernel<Triangle::kLower, Side::kRight, Transpose::kNo>().GetCLSource(),  //
                                              ICTRSMKernel::GetKernel<Triangle::kUpper, Side::kRight, Transpose::kNo>().GetCLSource(),  //
                                              ICTRSMKernel::GetKernel<Triangle::kLower, Side::kRight, Transpose::kYes>().GetCLSource(), //
                                              ICTRSMKernel::GetKernel<Triangle::kUpper, Side::kRight, Transpose::kYes>().GetCLSource(), //
                                                                                                                                        //
                                          });             
    if (xtrsm_instance.DoTrsm(Layout::kColMajor, side, triangle, a_transpose, diagonal,
                              m, n, alpha,
                              a_buffer, a_offset, a_ld,
                              b_buffer, b_offset, b_ld))
    {
      // std::printf("skip default impl\n");
      return;
    }
    else
    {
      // Runs the col-major version of TRSM
      TrsmColMajorDefault(side, triangle, a_transpose, diagonal,
                          m, n, alpha,
                          a_buffer, a_offset, a_ld,
                          b_buffer, b_offset, b_ld);
    }
  }

  // The entry point: transforming into col-major (if needed) and then running the col-major version
  template <typename T>
  void Xtrsm<T>::DoTrsm(const Layout layout, Side side, Triangle triangle,
                        const Transpose a_transpose, const Diagonal diagonal,
                        size_t m, size_t n,
                        const T alpha,
                        const Buffer<T> &a_buffer, const size_t a_offset, const size_t a_ld,
                        const Buffer<T> &b_buffer, const size_t b_offset, const size_t b_ld)
  {
    {
      if ((m == 0) || (n == 0))
      {
        throw BLASError(StatusCode::kInvalidDimension);
      }
      // Computes the k dimension. This is based on whether or not matrix is A (on the left)
      // or B (on the right) in the Xgemm routine.
      const auto k = (side == Side::kLeft) ? m : n;
      // Checks for validity of the triangular A matrix
      TestMatrixA(k, k, a_buffer, a_offset, a_ld);

      // Checks for validity of the input B matrix
      TestMatrixB(m, n, b_buffer, b_offset, b_ld);
      // Converts row-major to a col-major problem:
      // The idea is that
      //   B = A*X
      // can be computed as
      //   B' = (A*X)' = X'*A'
      // Since changing the order is basically a transpose on each matrix, the formula becomes:
      //   B = X*A
      // So only the side (left/right) and the triangle (upper/lower) are changed and M/N are swapped
    }
    // Converts row-major to a col-major problem:
    // The idea is that
    //   B = A*X
    // can be computed as
    //   B' = (A*X)' = X'*A'
    // Since changing the order is basically a transpose on each matrix, the formula becomes:
    //   B = X*A
    // So only the side (left/right) and the triangle (upper/lower) are changed and M/N are swapped
    if (layout == Layout::kRowMajor)
    {
      std::swap(m, n);
      side = (side == Side::kLeft) ? Side::kRight : Side::kLeft;
      triangle = (triangle == Triangle::kLower) ? Triangle::kUpper : Triangle::kLower;
    }

    static XtrsmJm<T> xtrsm_instance("", queue_, Routine::event_, "", {}, PrecisionValue<T>(), {}, {});
    if (xtrsm_instance.DoTrsm(Layout::kColMajor, side, triangle, a_transpose, diagonal,
                              m, n, alpha,
                              a_buffer, a_offset, a_ld,
                              b_buffer, b_offset, b_ld))
    {
      return;
    }
    else
    {
      // Runs the col-major version of TRSM
      TrsmColMajorDefault(side, triangle, a_transpose, diagonal,
                          m, n, alpha,
                          a_buffer, a_offset, a_ld,
                          b_buffer, b_offset, b_ld);
    }
  }

  // =================================================================================================

  // The main routine
  template <typename T>
  void Xtrsm<T>::TrsmColMajorDefault(const Side side, const Triangle triangle,
                                     const Transpose a_transpose, const Diagonal diagonal,
                                     const size_t m, const size_t n,
                                     const T alpha,
                                     const Buffer<T> &a_buffer, const size_t a_offset, const size_t a_ld,
                                     const Buffer<T> &b_buffer, const size_t b_offset, const size_t b_ld)
  {

    // Settings
    constexpr auto block_size = size_t{16}; // tuneable

    // Makes sure all dimensions are larger than zero
    if ((m == 0) || (n == 0))
    {
      throw BLASError(StatusCode::kInvalidDimension);
    }

    // Some parts of this kernel are not tunable and thus require some minimal OpenCL properties
    if (device_.MaxWorkGroupSize() < 16)
    { // minimum of total local work size of 16
      throw RuntimeErrorCode(StatusCode::kNotImplemented);
    }

    // Computes the k dimension. This is based on whether or not matrix is A (on the left)
    // or B (on the right) in the Xgemm routine.
    const auto k = (side == Side::kLeft) ? m : n;

    // Checks for validity of the triangular A matrix
    TestMatrixA(k, k, a_buffer, a_offset, a_ld);

    // Checks for validity of the input B matrix
    TestMatrixB(m, n, b_buffer, b_offset, b_ld);

    // Creates a copy of B to avoid overwriting input in GEMM while computing output
    const auto b_size = b_ld * (n - 1) + m + b_offset;
    const auto x_one = m;
    const auto x_two = n;
    const auto x_size = b_size;
    const auto x_ld = b_ld;
    const auto x_offset = b_offset;
    auto x_buffer = Buffer<T>(context_, x_size);
    b_buffer.CopyTo(queue_, x_size, x_buffer);

    // Temporary buffer for the inverse of the A matrix
    const auto a_inv_size = Ceil(k, block_size) * block_size;
    auto a_inv_buffer = Buffer<T>(context_, a_inv_size);

    // Fills the output buffer with zeros
    auto eventWaitList = std::vector<Event>();
    auto fill_matrix_event = Event();
    FillMatrix(queue_, device_, program_, fill_matrix_event.pointer(), eventWaitList,
               x_one, x_two, x_ld, x_offset, x_buffer, ConstantZero<T>(), 16);
    fill_matrix_event.WaitForCompletion();

    // Inverts the diagonal blocks
    auto diagonal_invert_event = Event();
    auto inverter = Xinvert<T>(queue_, diagonal_invert_event.pointer());
    inverter.InvertMatrixDiagonalBlocks(Layout::kColMajor, triangle, diagonal,
                                        k, block_size, a_buffer, a_offset, a_ld, a_inv_buffer);
    diagonal_invert_event.WaitForCompletion();

    // Derives properties based on the arguments
    const auto condition = ((triangle == Triangle::kUpper && a_transpose != Transpose::kNo) ||
                            (triangle == Triangle::kLower && a_transpose == Transpose::kNo));

    // Left side
    if (side == Side::kLeft)
    {

      // True when (lower triangular) or (upper triangular and transposed)
      if (condition)
      {
        for (auto i = size_t{0}; i < m; i += block_size)
        {
          const auto gemm_alpha = (i == 0) ? alpha : ConstantOne<T>();
          const auto current_block_size = std::min(m - i, block_size);
          auto gemm1_event = Event();
          auto gemm1 = Xgemm<T>(queue_, gemm1_event.pointer());
          gemm1.DoGemm(Layout::kColMajor, a_transpose, Transpose::kNo,
                       current_block_size, n, current_block_size, gemm_alpha,
                       a_inv_buffer, i * block_size, block_size,
                       b_buffer, b_offset + i, b_ld, ConstantZero<T>(),
                       x_buffer, x_offset + i, x_ld);
          gemm1_event.WaitForCompletion();
          if (i + block_size >= m)
          {
            break;
          }

          const auto this_a_offset = (a_transpose == Transpose::kNo) ? (i + block_size) + i * a_ld : i + (block_size + i) * a_ld;
          auto gemm2_event = Event();
          auto gemm2 = Xgemm<T>(queue_, gemm2_event.pointer());
          gemm2.DoGemm(Layout::kColMajor, a_transpose, Transpose::kNo,
                       m - i - block_size, n, block_size, ConstantNegOne<T>(),
                       a_buffer, this_a_offset + a_offset, a_ld,
                       x_buffer, x_offset + i, x_ld, gemm_alpha,
                       b_buffer, b_offset + i + block_size, b_ld);
          gemm2_event.WaitForCompletion();
        }
      }

      // True when (upper triangular) or (lower triangular and transposed)
      else
      {
        const auto special_block_size = (m % block_size == 0) ? block_size : (m % block_size);
        const auto i_start = static_cast<int>(m) - static_cast<int>(special_block_size);
        for (auto i = i_start; i >= 0; i -= static_cast<int>(block_size))
        {
          const auto current_block_size = (i == i_start) ? special_block_size : block_size;
          const auto gemm_alpha = (i == i_start) ? alpha : ConstantOne<T>();
          auto gemm1_event = Event();
          auto gemm1 = Xgemm<T>(queue_, gemm1_event.pointer());
          gemm1.DoGemm(Layout::kColMajor, a_transpose, Transpose::kNo,
                       current_block_size, n, current_block_size, gemm_alpha,
                       a_inv_buffer, i * block_size, block_size,
                       b_buffer, b_offset + i, b_ld, ConstantZero<T>(),
                       x_buffer, x_offset + i, x_ld);
          gemm1_event.WaitForCompletion();
          if (i - static_cast<int>(block_size) < 0)
          {
            break;
          }

          const auto this_a_offset = (a_transpose == Transpose::kNo) ? i * a_ld : i;
          auto gemm2_event = Event();
          auto gemm2 = Xgemm<T>(queue_, gemm2_event.pointer());
          gemm2.DoGemm(Layout::kColMajor, a_transpose, Transpose::kNo,
                       i, n, current_block_size, ConstantNegOne<T>(),
                       a_buffer, this_a_offset + a_offset, a_ld,
                       x_buffer, x_offset + i, x_ld, gemm_alpha,
                       b_buffer, b_offset, b_ld);
          gemm2_event.WaitForCompletion();
        }
      }
    }

    // Right side
    else
    {

      // True when (lower triangular) or (upper triangular and transposed)
      if (condition)
      {
        const auto special_block_size = (n % block_size == 0) ? block_size : (n % block_size);
        const auto i_start = static_cast<int>(n) - static_cast<int>(special_block_size);
        for (auto i = i_start; i >= 0; i -= static_cast<int>(block_size))
        {
          const auto current_block_size = (i == i_start) ? special_block_size : block_size;
          const auto gemm_alpha = (i == i_start) ? alpha : ConstantOne<T>();
          auto gemm1_event = Event();
          auto gemm1 = Xgemm<T>(queue_, gemm1_event.pointer());
          gemm1.DoGemm(Layout::kColMajor, Transpose::kNo, a_transpose,
                       m, current_block_size, current_block_size, gemm_alpha,
                       b_buffer, b_offset + i * b_ld, b_ld,
                       a_inv_buffer, i * block_size, block_size, ConstantZero<T>(),
                       x_buffer, x_offset + i * x_ld, x_ld);
          gemm1_event.WaitForCompletion();
          if (i - static_cast<int>(block_size) < 0)
          {
            break;
          }

          const auto this_a_offset = (a_transpose == Transpose::kNo) ? i : i * a_ld;
          auto gemm2_event = Event();
          auto gemm2 = Xgemm<T>(queue_, gemm2_event.pointer());
          gemm2.DoGemm(Layout::kColMajor, Transpose::kNo, a_transpose,
                       m, i, current_block_size, ConstantNegOne<T>(),
                       x_buffer, x_offset + i * x_ld, x_ld,
                       a_buffer, this_a_offset + a_offset, a_ld, gemm_alpha,
                       b_buffer, b_offset, b_ld);
          gemm2_event.WaitForCompletion();
        }
      }

      // True when (upper triangular) or (lower triangular and transposed)
      else
      {
        for (auto i = size_t{0}; i < n; i += block_size)
        {
          const auto gemm_alpha = (i == 0) ? alpha : ConstantOne<T>();
          const auto current_block_size = std::min(n - i, block_size);
          auto gemm1_event = Event();
          auto gemm1 = Xgemm<T>(queue_, gemm1_event.pointer());
          gemm1.DoGemm(Layout::kColMajor, Transpose::kNo, a_transpose,
                       m, current_block_size, current_block_size, gemm_alpha,
                       b_buffer, b_offset + i * b_ld, b_ld,
                       a_inv_buffer, i * block_size, block_size, ConstantZero<T>(),
                       x_buffer, x_offset + i * x_ld, x_ld);
          gemm1_event.WaitForCompletion();
          if (i + block_size >= n)
          {
            break;
          }

          const auto this_a_offset = (a_transpose == Transpose::kNo) ? i + (block_size + i) * a_ld : (i + block_size) + i * a_ld;
          auto gemm2_event = Event();
          auto gemm2 = Xgemm<T>(queue_, gemm2_event.pointer());
          gemm2.DoGemm(Layout::kColMajor, Transpose::kNo, a_transpose,
                       m, n - i - block_size, block_size, ConstantNegOne<T>(),
                       x_buffer, x_offset + i * x_ld, x_ld,
                       a_buffer, this_a_offset + a_offset, a_ld, gemm_alpha,
                       b_buffer, b_offset + (i + block_size) * b_ld, b_ld);
          gemm2_event.WaitForCompletion();
        }
      }
    }

    // Retrieves the results
    x_buffer.CopyToAsync(queue_, b_size, b_buffer, event_);
  }

  // The main routine
  template <typename T>
  void Xtrsm<T>::TrsmColMajor(const Side side, const Triangle triangle,
                              const Transpose a_transpose, const Diagonal diagonal,
                              const size_t m, const size_t n,
                              const T alpha,
                              const Buffer<T> &a_buffer, const size_t a_offset, const size_t a_ld,
                              const Buffer<T> &b_buffer, const size_t b_offset, const size_t b_ld)
  {

    // Settings
    constexpr auto block_size = size_t{16}; // tuneable

    // Makes sure all dimensions are larger than zero
    if ((m == 0) || (n == 0))
    {
      throw BLASError(StatusCode::kInvalidDimension);
    }

    // Some parts of this kernel are not tunable and thus require some minimal OpenCL properties
    if (device_.MaxWorkGroupSize() < 16)
    { // minimum of total local work size of 16
      throw RuntimeErrorCode(StatusCode::kNotImplemented);
    }

    // Computes the k dimension. This is based on whether or not matrix is A (on the left)
    // or B (on the right) in the Xgemm routine.
    const auto k = (side == Side::kLeft) ? m : n;

    // Checks for validity of the triangular A matrix
    TestMatrixA(k, k, a_buffer, a_offset, a_ld);

    // Checks for validity of the input B matrix
    TestMatrixB(m, n, b_buffer, b_offset, b_ld);

    // Creates a copy of B to avoid overwriting input in GEMM while computing output
    const auto b_size = b_ld * (n - 1) + m + b_offset;
    const auto x_one = m;
    const auto x_two = n;
    const auto x_size = b_size;
    const auto x_ld = b_ld;
    const auto x_offset = b_offset;
    auto x_buffer = Buffer<T>(context_, x_size);
    b_buffer.CopyTo(queue_, x_size, x_buffer);

    // Temporary buffer for the inverse of the A matrix
    const auto a_inv_size = Ceil(k, block_size) * block_size;
    auto a_inv_buffer = Buffer<T>(context_, a_inv_size);

    // Fills the output buffer with zeros
    auto eventWaitList = std::vector<Event>();
    auto fill_matrix_event = Event();
    FillMatrix(queue_, device_, program_, fill_matrix_event.pointer(), eventWaitList,
               x_one, x_two, x_ld, x_offset, x_buffer, ConstantZero<T>(), 16);
    fill_matrix_event.WaitForCompletion();

    // Inverts the diagonal blocks
    auto diagonal_invert_event = Event();
    auto inverter = Xinvert<T>(queue_, diagonal_invert_event.pointer());
    inverter.InvertMatrixDiagonalBlocks(Layout::kColMajor, triangle, diagonal,
                                        k, block_size, a_buffer, a_offset, a_ld, a_inv_buffer);
    diagonal_invert_event.WaitForCompletion();

    // Derives properties based on the arguments
    const auto condition = ((triangle == Triangle::kUpper && a_transpose != Transpose::kNo) ||
                            (triangle == Triangle::kLower && a_transpose == Transpose::kNo));

    // Left side
    if (side == Side::kLeft)
    {

      // True when (lower triangular) or (upper triangular and transposed)
      if (condition)
      {
        for (auto i = size_t{0}; i < m; i += block_size)
        {
          const auto gemm_alpha = (i == 0) ? alpha : ConstantOne<T>();
          const auto current_block_size = std::min(m - i, block_size);
          auto gemm1_event = Event();
          auto gemm1 = Xgemm<T>(queue_, gemm1_event.pointer());
          gemm1.DoGemm(Layout::kColMajor, a_transpose, Transpose::kNo,
                       current_block_size, n, current_block_size, gemm_alpha,
                       a_inv_buffer, i * block_size, block_size,
                       b_buffer, b_offset + i, b_ld, ConstantZero<T>(),
                       x_buffer, x_offset + i, x_ld);
          gemm1_event.WaitForCompletion();
          if (i + block_size >= m)
          {
            break;
          }

          const auto this_a_offset = (a_transpose == Transpose::kNo) ? (i + block_size) + i * a_ld : i + (block_size + i) * a_ld;
          auto gemm2_event = Event();
          auto gemm2 = Xgemm<T>(queue_, gemm2_event.pointer());
          gemm2.DoGemm(Layout::kColMajor, a_transpose, Transpose::kNo,
                       m - i - block_size, n, block_size, ConstantNegOne<T>(),
                       a_buffer, this_a_offset + a_offset, a_ld,
                       x_buffer, x_offset + i, x_ld, gemm_alpha,
                       b_buffer, b_offset + i + block_size, b_ld);
          gemm2_event.WaitForCompletion();
        }
      }

      // True when (upper triangular) or (lower triangular and transposed)
      else
      {
        const auto special_block_size = (m % block_size == 0) ? block_size : (m % block_size);
        const auto i_start = static_cast<int>(m) - static_cast<int>(special_block_size);
        for (auto i = i_start; i >= 0; i -= static_cast<int>(block_size))
        {
          const auto current_block_size = (i == i_start) ? special_block_size : block_size;
          const auto gemm_alpha = (i == i_start) ? alpha : ConstantOne<T>();
          auto gemm1_event = Event();
          auto gemm1 = Xgemm<T>(queue_, gemm1_event.pointer());
          gemm1.DoGemm(Layout::kColMajor, a_transpose, Transpose::kNo,
                       current_block_size, n, current_block_size, gemm_alpha,
                       a_inv_buffer, i * block_size, block_size,
                       b_buffer, b_offset + i, b_ld, ConstantZero<T>(),
                       x_buffer, x_offset + i, x_ld);
          gemm1_event.WaitForCompletion();
          if (i - static_cast<int>(block_size) < 0)
          {
            break;
          }

          const auto this_a_offset = (a_transpose == Transpose::kNo) ? i * a_ld : i;
          auto gemm2_event = Event();
          auto gemm2 = Xgemm<T>(queue_, gemm2_event.pointer());
          gemm2.DoGemm(Layout::kColMajor, a_transpose, Transpose::kNo,
                       i, n, current_block_size, ConstantNegOne<T>(),
                       a_buffer, this_a_offset + a_offset, a_ld,
                       x_buffer, x_offset + i, x_ld, gemm_alpha,
                       b_buffer, b_offset, b_ld);
          gemm2_event.WaitForCompletion();
        }
      }
    }

    // Right side
    else
    {

      // True when (lower triangular) or (upper triangular and transposed)
      if (condition)
      {
        const auto special_block_size = (n % block_size == 0) ? block_size : (n % block_size);
        const auto i_start = static_cast<int>(n) - static_cast<int>(special_block_size);
        for (auto i = i_start; i >= 0; i -= static_cast<int>(block_size))
        {
          const auto current_block_size = (i == i_start) ? special_block_size : block_size;
          const auto gemm_alpha = (i == i_start) ? alpha : ConstantOne<T>();
          auto gemm1_event = Event();
          auto gemm1 = Xgemm<T>(queue_, gemm1_event.pointer());
          gemm1.DoGemm(Layout::kColMajor, Transpose::kNo, a_transpose,
                       m, current_block_size, current_block_size, gemm_alpha,
                       b_buffer, b_offset + i * b_ld, b_ld,
                       a_inv_buffer, i * block_size, block_size, ConstantZero<T>(),
                       x_buffer, x_offset + i * x_ld, x_ld);
          gemm1_event.WaitForCompletion();
          if (i - static_cast<int>(block_size) < 0)
          {
            break;
          }

          const auto this_a_offset = (a_transpose == Transpose::kNo) ? i : i * a_ld;
          auto gemm2_event = Event();
          auto gemm2 = Xgemm<T>(queue_, gemm2_event.pointer());
          gemm2.DoGemm(Layout::kColMajor, Transpose::kNo, a_transpose,
                       m, i, current_block_size, ConstantNegOne<T>(),
                       x_buffer, x_offset + i * x_ld, x_ld,
                       a_buffer, this_a_offset + a_offset, a_ld, gemm_alpha,
                       b_buffer, b_offset, b_ld);
          gemm2_event.WaitForCompletion();
        }
      }

      // True when (upper triangular) or (lower triangular and transposed)
      else
      {
        for (auto i = size_t{0}; i < n; i += block_size)
        {
          const auto gemm_alpha = (i == 0) ? alpha : ConstantOne<T>();
          const auto current_block_size = std::min(n - i, block_size);
          auto gemm1_event = Event();
          auto gemm1 = Xgemm<T>(queue_, gemm1_event.pointer());
          gemm1.DoGemm(Layout::kColMajor, Transpose::kNo, a_transpose,
                       m, current_block_size, current_block_size, gemm_alpha,
                       b_buffer, b_offset + i * b_ld, b_ld,
                       a_inv_buffer, i * block_size, block_size, ConstantZero<T>(),
                       x_buffer, x_offset + i * x_ld, x_ld);
          gemm1_event.WaitForCompletion();
          if (i + block_size >= n)
          {
            break;
          }

          const auto this_a_offset = (a_transpose == Transpose::kNo) ? i + (block_size + i) * a_ld : (i + block_size) + i * a_ld;
          auto gemm2_event = Event();
          auto gemm2 = Xgemm<T>(queue_, gemm2_event.pointer());
          gemm2.DoGemm(Layout::kColMajor, Transpose::kNo, a_transpose,
                       m, n - i - block_size, block_size, ConstantNegOne<T>(),
                       x_buffer, x_offset + i * x_ld, x_ld,
                       a_buffer, this_a_offset + a_offset, a_ld, gemm_alpha,
                       b_buffer, b_offset + (i + block_size) * b_ld, b_ld);
          gemm2_event.WaitForCompletion();
        }
      }
    }

    // Retrieves the results
    x_buffer.CopyToAsync(queue_, b_size, b_buffer, event_);
  }

  // =================================================================================================

  // Compiles the templated class
  template class Xtrsm<half>;
  template class Xtrsm<float>;
  template class Xtrsm<double>;
  template class Xtrsm<float2>;
  template class Xtrsm<double2>;

  // =================================================================================================
} // namespace clblast
