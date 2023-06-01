
#include "ICGEMMKernel.hpp"
#include "RuntimeAssertion.hpp"

using namespace clblast;
using namespace utility;

static size_t CeilDiv(size_t a, size_t b)
{
    return (a + b - 1) / b;
}

std::array<size_t, 3> ICGEMMKernel::GetBlockCount(const size_t m, const size_t n, const size_t k)
{
    RuntimeContract rtc;
    rtc.Assert(m > 0 && n > 0 && k > 0, "invalid [m,n,k = %ld,%ld,%ld]", m, n, k);
    return {
        CeilDiv(m, this->GetBlockingDx()),
        CeilDiv(n, this->GetBlockingDy()),
        1};
}
std::array<size_t, 3> ICGEMMKernel::GetBlockDim(const size_t m, const size_t n, const size_t k)
{
    RuntimeContract rtc;
    rtc.Assert(m > 0 && n > 0 && k > 0, "invalid [m,n,k = %ld,%ld,%ld]", m, n, k);
    return {
        this->GetThreadingDx(),
        this->GetThreadingDy(),
        1};
}

std::array<size_t, 3> ICGEMMKernel::GetGlobalDim(const size_t m, const size_t n, const size_t k)
{
    auto block_dim = GetBlockDim(m, n, k);
    auto block_count = GetBlockCount(m, n, k);

    return {
        block_dim[0] * block_count[0],
        block_dim[1] * block_count[1],
        1};
}

template <Transpose Ta>
static ICGEMMKernel &ChooseKernelByB(Transpose tb)
{
    RuntimeContract rtc;
    switch (tb)
    {
    case Transpose::kYes:
    case Transpose::kConjugate:
        return ICGEMMKernel::GetKernel<Ta, Transpose::kYes>();

    case Transpose::kNo:
        return ICGEMMKernel::GetKernel<Ta, Transpose::kNo>();
    default:
        rtc.EnumValueOutOfRange(tb, EnumClassName(Transpose));
    }
}

static ICGEMMKernel &ChooseKernelByA(Transpose ta, Transpose tb)
{
    RuntimeContract rtc;
    switch (ta)
    {
    case Transpose::kYes:
    case Transpose::kConjugate:
        return ChooseKernelByB<Transpose::kYes>(tb);

    case Transpose::kNo:
        return ChooseKernelByB<Transpose::kNo>(tb);

    default:
        rtc.EnumValueOutOfRange(ta, EnumClassName(Transpose));
    }
}

ICGEMMKernel &ICGEMMKernel::GetKernel(Transpose ta, Transpose tb)
{
    return ChooseKernelByA(ta, tb);
}

int ICGEMMKernel::GetAConjSign(Transpose ta)
{
    return ta == Transpose::kConjugate ? -1 : 1;
}
int ICGEMMKernel::GetBConjSign(Transpose tb)
{
    return tb == Transpose::kConjugate ? -1 : 1;
}