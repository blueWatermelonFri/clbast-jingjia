
// =================================================================================================
// This file is part of the CLBlast project. The project is licensed under Apache Version 2.0. This
// project loosely follows the Google C++ styleguide and uses a tab-size of two spaces and a max-
// width of 100 characters per line.
//
// Author(s):
//   Cedric Nugteren <www.cedricnugteren.nl>
//
// This file implements the Xomatcopy routine. The precision is implemented using a template argument.
//
// =================================================================================================

#ifndef CLBLAST_ROUTINES_XOMATCOPY_H_
  #define CLBLAST_ROUTINES_XOMATCOPY_H_

#include "routine.hpp"

namespace clblast {
// =================================================================================================

// See comment at top of file for a description of the class
template <typename T>
class Xomatcopy: public Routine {
 public:

  // Constructor
  Xomatcopy(Queue &queue, EventPointer event, const std::string &name = "OMATCOPY");

  // Templated-precision implementation of the routine
  void DoOmatcopy(const Layout layout, const Transpose a_transpose,
                  const size_t m, const size_t n, const T alpha,
                  const Buffer<T> &a_buffer, const size_t a_offset, const size_t a_ld,
                  const Buffer<T> &b_buffer, const size_t b_offset, const size_t b_ld);
};



template <typename T>
class Xomatcopyopt {
public:
  // Constructor
    Xomatcopyopt(const char *_option_str, Queue &queue, EventPointer event,
          const std::string &name, const std::vector<std::string> &kernel_names,
          const Precision precision,
          const std::vector<database::DatabaseEntry> &userDatabase,
          std::initializer_list<const char *> source);


  // Templated-precision implementation of the routine
  void DoOmatcopy(const Layout layout, const Transpose a_transpose,
                  const size_t m, const size_t n, const T alpha,
                  const Buffer<T> &a_buffer, const size_t a_offset, const size_t a_ld,
                  const Buffer<T> &b_buffer, const size_t b_offset, const size_t b_ld);

protected:
  static void InitDatabase(
      const Device &device, const std::vector<std::string> &kernel_names,
      const Precision precision,
      const std::vector<database::DatabaseEntry> &userDatabase, Databases &db);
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
  std::vector<Event> eventWaitList_;


};


// =================================================================================================
} // namespace clblast

// CLBLAST_ROUTINES_XOMATCOPY_H_
#endif
