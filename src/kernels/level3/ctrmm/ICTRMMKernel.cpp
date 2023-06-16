
#include "ICTRMMKernel.hpp"

#include "../cgemm/RuntimeContract.hpp"

using namespace clblast;
using namespace utility;

int ICTRMMKernel::GetAConjSign(Transpose ta)
{
    return ta == Transpose::kConjugate ? -1 : 1;
}

int ICTRMMKernel::GetBConjSign(Transpose tb)
{
    // b never conjugate or transpose
    RuntimeContract rtc;
    rtc.EnsureExpect(tb, Transpose::kNo);
    return tb == Transpose::kConjugate ? -1 : 1;
}

template <Triangle TrLU, Side S, Transpose Trans>
static ICTRMMKernel &ChooseKernelByDiag(Diagonal a_unit_dg)
{
    RuntimeContract rtc;
    switch (a_unit_dg)
    {
    case Diagonal::kNonUnit:
        return ICTRMMKernel::GetKernel<TrLU, S, Trans, Diagonal::kNonUnit>();
    case Diagonal::kUnit:
        return ICTRMMKernel::GetKernel<TrLU, S, Trans, Diagonal::kNonUnit>();
    default:
        rtc.EnumValueOutOfRange(a_unit_dg, EnumClassName(Diagonal));
    }
}

template <Triangle TrLU, Side S>
static ICTRMMKernel &ChooseKernelByTranspose(Transpose a_trans, Diagonal a_unit_dg)
{
    RuntimeContract rtc;
    switch (a_trans)
    {
    case Transpose::kNo:
        return ChooseKernelByDiag<TrLU, S, Transpose::kNo>(a_unit_dg);

    case Transpose::kYes:
    case Transpose::kConjugate:
    default:
        rtc.EnumValueOutOfRange(a_unit_dg, EnumClassName(Transpose));
    }
}

template <Triangle TrLU>
static ICTRMMKernel &ChooseKernelBySide(Side a_side, Transpose a_trans, Diagonal a_unit_dg)
{
    RuntimeContract rtc;
    switch (a_side)
    {
    case Side::kLeft:
        return ChooseKernelByTranspose<TrLU, Side::kLeft>(a_trans, a_unit_dg);
    case Side::kRight:
    default:
        rtc.EnumValueOutOfRange(a_side, EnumClassName(Side));
    }
}

static ICTRMMKernel &ChooseKernelByTriangle(Triangle a_lu, Side a_side, Transpose a_trans, Diagonal a_unit_dg)
{
    RuntimeContract rtc;
    switch (a_lu)
    {
    case Triangle::kLower:
        return ChooseKernelBySide<Triangle::kLower>(a_side, a_trans, a_unit_dg);
    case Triangle::kUpper:
    default:
        rtc.EnumValueOutOfRange(a_lu, EnumClassName(Triangle));
    }
}

ICTRMMKernel &ICTRMMKernel::GetKernel(Triangle a_lu, Side a_side, Transpose a_trans, Diagonal a_unit_dg)
{
    return ChooseKernelByTriangle(a_lu, a_side, a_trans, a_unit_dg);
}