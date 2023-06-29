
#include "ICTRMMKernel.hpp"

#include "../cgemm/RuntimeContract.hpp"

using namespace clblast;
using namespace utility;

int ICTRMMKernel::GetAConjSign(Transpose ta) {
  return ta == Transpose::kConjugate ? -1 : 1;
}

int ICTRMMKernel::GetBConjSign(Transpose tb) {
  return tb == Transpose::kConjugate ? -1 : 1;
}

template <bool is_left>
static ICTRMMKernel &ChooseKernelByTranspose(Transpose a_transpose) {
  RuntimeContract rtc;
  switch (a_transpose) {
  case Transpose::kNo:
    return ICTRMMKernel::GetKernel<is_left, Transpose::kNo>();

  case Transpose::kYes:
  case Transpose::kConjugate:
    return ICTRMMKernel::GetKernel<is_left, Transpose::kYes>();
  default:
    rtc.EnumValueOutOfRange(a_transpose, EnumClassName(Transpose));
  }
}

static ICTRMMKernel &ChooseKernelBySide(bool is_left, Transpose a_transpose) {
  RuntimeContract rtc;
  if (is_left)
    return ChooseKernelByTranspose<true>(a_transpose);
  else
    return ChooseKernelByTranspose<false>(a_transpose);
}

ICTRMMKernel &ICTRMMKernel::GetKernel(bool is_left, Transpose a_transpose) {
  return ChooseKernelBySide(is_left, a_transpose);
}