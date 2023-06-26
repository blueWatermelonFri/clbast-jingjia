#include "ICTRSMKernel.hpp"

#include "../cgemm/RuntimeContract.hpp"

using namespace clblast;
using namespace utility;

int ICTRSMKernel::GetAConjSign(Transpose ta)
{
    return ta == Transpose::kConjugate ? -1 : 1;
}

int ICTRSMKernel::GetBConjSign(Transpose tb)
{
    // b never conjugate or transpose
    RuntimeContract rtc;
    rtc.EnsureExpect(tb, Transpose::kNo);
    return tb == Transpose::kConjugate ? -1 : 1;
}

template <Triangle TrLU, Side S, Transpose Trans>
static ICTRSMKernel &ChooseKernelByDiag(Diagonal a_unit_dg)
{
    RuntimeContract rtc;
    switch (a_unit_dg)
    {
    case Diagonal::kNonUnit:
        return ICTRSMKernel::GetKernel<TrLU, S, Trans, Diagonal::kNonUnit>();
    case Diagonal::kUnit:
        return ICTRSMKernel::GetKernel<TrLU, S, Trans, Diagonal::kNonUnit>();
    default:
        rtc.EnumValueOutOfRange(a_unit_dg, EnumClassName(Diagonal));
    }
}

template <Triangle TrLU, Side S>
static ICTRSMKernel &ChooseKernelByTranspose(Transpose a_trans, Diagonal a_unit_dg)
{
    RuntimeContract rtc;
    switch (a_trans)
    {
    case Transpose::kNo:
        return ChooseKernelByDiag<TrLU, S, Transpose::kNo>(a_unit_dg);
    case Transpose::kYes:
        return ChooseKernelByDiag<TrLU, S, Transpose::kYes>(a_unit_dg);
    case Transpose::kConjugate:
        return ChooseKernelByDiag<TrLU, S, Transpose::kConjugate>(a_unit_dg);
    default:
        rtc.EnumValueOutOfRange(a_unit_dg, EnumClassName(Transpose));
    }
}

template <Triangle TrLU>
static ICTRSMKernel &ChooseKernelBySide(Side a_side, Transpose a_trans, Diagonal a_unit_dg)
{
    RuntimeContract rtc;
    switch (a_side)
    {
    case Side::kLeft:
        return ChooseKernelByTranspose<TrLU, Side::kLeft>(a_trans, a_unit_dg);
    case Side::kRight:
        return ChooseKernelByTranspose<TrLU, Side::kRight>(a_trans, a_unit_dg);
    default:
        rtc.EnumValueOutOfRange(a_side, EnumClassName(Side));
    }
}

static ICTRSMKernel &ChooseKernelByTriangle(Triangle a_lu, Side a_side, Transpose a_trans, Diagonal a_unit_dg)
{
    RuntimeContract rtc;
    switch (a_lu)
    {
    case Triangle::kLower:
        return ChooseKernelBySide<Triangle::kLower>(a_side, a_trans, a_unit_dg);
    case Triangle::kUpper:
        return ChooseKernelBySide<Triangle::kUpper>(a_side, a_trans, a_unit_dg);
    default:
        rtc.EnumValueOutOfRange(a_lu, EnumClassName(Triangle));
    }
}

ICTRSMKernel &ICTRSMKernel::GetKernel(Triangle a_lu, Side a_side, Transpose a_trans, Diagonal a_unit_dg)
{
    return ChooseKernelByTriangle(a_lu, a_side, a_trans, a_unit_dg);
}

namespace
{
    class NullKernel : public virtual ICTRSMKernel
    {
        virtual const char *GetDiagPhaseKernelName(
            const Layout layout,
            const Transpose a_transpose,
            const Side a_side,
            const Triangle a_tri_lu,
            const Diagonal a_diag,
            const size_t m, const size_t n,
            const size_t lda, const size_t ldb,
            const size_t off_a, const size_t off_b) override
        {
            RuntimeContract rtc;
            rtc.Error("using null TRSM implementation.");
        }

        virtual const char *GetNonDiagPhaseKernelName(
            const Layout layout,
            const Transpose a_transpose,
            const Side a_side,
            const Triangle a_tri_lu,
            const Diagonal a_diag,
            const size_t m, const size_t n,
            const size_t lda, const size_t ldb,
            const size_t off_a, const size_t off_b) override
        {
            RuntimeContract rtc;
            rtc.Error("using null TRSM implementation.");
        }

        virtual std::array<size_t, 3> GetBlockCount(const size_t m, const size_t n) override
        {
            RuntimeContract rtc;
            rtc.Error("using null TRSM implementation.");
        }
        virtual std::array<size_t, 3> GetBlockDim(const size_t m, const size_t n) override
        {
            RuntimeContract rtc;
            rtc.Error("using null TRSM implementation.");
        }
        virtual std::array<size_t, 3> GetGlobalDim(const size_t m, const size_t n) override
        {
            RuntimeContract rtc;
            rtc.Error("using null TRSM implementation.");
        }

        virtual bool BatchBegin(const Layout layout,
                                const Transpose a_transpose,
                                const Side a_side,
                                const Triangle a_tri_lu,
                                const Diagonal a_diag,
                                const size_t m, const size_t n) override
        {
            RuntimeContract rtc;
            rtc.Error("using null TRSM implemenation.");
        }
        virtual int GetBatchGm() override
        {
            RuntimeContract rtc;
            rtc.Error("using null TRSM implemenation.");
        }
        virtual bool BatchNext(const Layout layout,
                               const Transpose a_transpose,
                               const Side a_side,
                               const Triangle a_tri_lu,
                               const Diagonal a_diag,
                               const size_t m, const size_t n) override
        {
            RuntimeContract rtc;
            rtc.Error("using null TRSM implemenation.");
        }

        virtual size_t GetBlockingDx() override
        {
            RuntimeContract rtc;
            rtc.Error("using null TRSM implemenation.");
        }
        virtual size_t GetBlockingDy() override
        {
            RuntimeContract rtc;
            rtc.Error("using null TRSM implemenation.");
        }
        virtual size_t GetThreadingDx() override
        {
            RuntimeContract rtc;
            rtc.Error("using null TRSM implemenation.");
        }
        virtual size_t GetThreadingDy() override
        {
            RuntimeContract rtc;
            rtc.Error("using null TRSM implemenation.");
        }

        virtual size_t GetExtraDevMemSize(const Layout layout,
                                          const Transpose a_transpose,
                                          const Side a_side,
                                          const Triangle a_tri_lu,
                                          const Diagonal a_diag,
                                          const size_t m, const size_t n,
                                          const size_t lda, const size_t ldb,
                                          const size_t off_a, const size_t off_b) override
        {
            RuntimeContract rtc;
            rtc.Error("using null TRSM implementation");
        }

        virtual const char *GetCLSource() override
        {
            RuntimeContract rtc;
            rtc.Error("using null TRSM implementation");
        }
    };
}

ICTRSMKernel &ICTRSMKernel::GetNullKernel()
{
    static NullKernel nker;
    RuntimeContract rtc;
    rtc.Error("using Null kernel.");
    return nker;
}