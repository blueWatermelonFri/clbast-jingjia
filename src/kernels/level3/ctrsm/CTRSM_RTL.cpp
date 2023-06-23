#include "ICTRSMKernel.hpp"

#include "../cgemm/RuntimeContract.hpp"


using namespace clblast;
using namespace utility;



template <>
ICTRSMKernel &ICTRSMKernel::GetKernel<Triangle::kLower, Side::kRight, Transpose::kYes, Diagonal::kNonUnit>()
{
    return ICTRSMKernel::GetNullKernel();
}

template <>
ICTRSMKernel &ICTRSMKernel::GetKernel<Triangle::kLower, Side::kRight, Transpose::kYes, Diagonal::kUnit>()
{
    return ICTRSMKernel::GetKernel<Triangle::kLower, Side::kRight, Transpose::kYes, Diagonal::kNonUnit>();
}

template <>
ICTRSMKernel &ICTRSMKernel::GetKernel<Triangle::kLower, Side::kRight, Transpose::kConjugate, Diagonal::kUnit>()
{
    return ICTRSMKernel::GetKernel<Triangle::kLower, Side::kRight, Transpose::kYes, Diagonal::kNonUnit>();
}

template <>
ICTRSMKernel &ICTRSMKernel::GetKernel<Triangle::kLower, Side::kRight, Transpose::kConjugate, Diagonal::kNonUnit>()
{
    return ICTRSMKernel::GetKernel<Triangle::kLower, Side::kRight, Transpose::kConjugate, Diagonal::kUnit>();
}