
// =================================================================================================
// This file is part of the CLBlast project. The project is licensed under Apache Version 2.0. This
// project loosely follows the Google C++ styleguide and uses a tab-size of two spaces and a max-
// width of 100 characters per line.
//
// Author(s):
//   Cedric Nugteren <www.cedricnugteren.nl>
//
// This file implements the Xtrmm routine. The implementation is based on first transforming the
// upper/lower unit/non-unit triangular matrix into a regular matrix and then calling the GEMM
// routine. Therefore, this class inherits from the Xgemm class.
//
// =================================================================================================

#ifndef CLBLAST_ROUTINES_XTRMM_H_
#define CLBLAST_ROUTINES_XTRMM_H_

#include "routines/level3/xgemm.hpp"

namespace clblast {
// =================================================================================================

// See comment at top of file for a description of the class
template <typename T>
class Xtrmm: public Xgemm<T> {
 public:

  // Uses methods and variables the regular Xgemm routine
  using Xgemm<T>::routine_name_;
  using Xgemm<T>::queue_;
  using Xgemm<T>::context_;
  using Xgemm<T>::device_;
  using Xgemm<T>::program_;
  using Xgemm<T>::db_;
  using Xgemm<T>::DoGemm;

  // Constructor
  Xtrmm(Queue &queue, EventPointer event, const std::string &name = "TRMM");

  // Templated-precision implementation of the routine
  void DoTrmm(const Layout layout, const Side side, const Triangle triangle,
              const Transpose a_transpose, const Diagonal diagonal,
              const size_t m, const size_t n,
              const T alpha,
              const Buffer<T> &a_buffer, const size_t a_offset, const size_t a_ld,
              const Buffer<T> &b_buffer, const size_t b_offset, const size_t b_ld);
};

template <typename T>
class XtrmmJm{
 public:

  // Constructor
  XtrmmJm(const char *_option_str, Queue &queue, EventPointer event, const std::string &name,
                 const std::vector<std::string> &kernel_names, const Precision precision,
                 const std::vector<database::DatabaseEntry> &userDatabase,
                 std::initializer_list<const char *> source);

  // Templated-precision implementation of the routine
  void DoTrmm(const Layout layout, const Side side, const Triangle triangle,
              const Transpose a_transpose, const Diagonal diagonal,
              const size_t m, const size_t n,
              const T alpha,
              const Buffer<T> &a_buffer, const size_t a_offset, const size_t a_ld,
              const Buffer<T> &b_buffer, const size_t b_offset, const size_t b_ld);
    //
  void calDynamicGroupPara(cl_program program, cl_device_id device, cl_context context,
                         const Triangle triangle, const int M, const int N, const int _block_size, 
                         cl_mem &valid_block_index_buffer, int &_block_nums);


  static void InitDatabase(const Device &device, const std::vector<std::string> &kernel_names,
                           const Precision precision, const std::vector<database::DatabaseEntry> &userDatabase,
                           Databases &db) {
    const auto platform_id = device.PlatformID();
    for (const auto &kernel_name : kernel_names) {

      // Queries the cache to see whether or not the kernel parameter database is already there
      bool has_db;
      db(kernel_name) = DatabaseCache::Instance().Get(DatabaseKeyRef{platform_id, device(), precision, kernel_name},
                                                       &has_db);
      if (has_db) { continue; }

      // Builds the parameter database for this device and routine set and stores it in the cache
      log_debug("Searching database for kernel '" + kernel_name + "'");
      db(kernel_name) = Database(device, kernel_name, precision, userDatabase);
      DatabaseCache::Instance().Store(DatabaseKey{platform_id, device(), precision, kernel_name},
                                      Database{db(kernel_name)});
    }
  }

  protected:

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
// =================================================================================================
} // namespace clblast

// CLBLAST_ROUTINES_XTRMM_H_
#endif
