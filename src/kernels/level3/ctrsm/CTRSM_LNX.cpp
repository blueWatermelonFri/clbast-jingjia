#include "ICTRSMKernel.hpp"

#include "CTRSM_LNX.opencl"

#include "../cgemm/RuntimeContract.hpp"

using namespace clblast;
using namespace utility;

namespace
{
    static size_t CeilDiv(size_t a, size_t b)
    {
        return (a + b - 1) / b;
    }

    class CTRSM_LNX : public virtual ICTRSMKernel
    {
    public:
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
            const auto blocked_m = (m % GetBlockingDx()) == 0;
            const auto blocked_n = (n % GetBlockingDy()) == 0;
            const auto vec_lda = (lda % 2 == 0);
            const auto vec_ldb = (ldb % 2 == 0);
            const auto mnk_blocked = blocked_m && blocked_n;
            const auto vec_ldx = vec_lda && vec_ldb;

            RuntimeContract rtc;
            rtc.EnsureExpect(layout, Layout::kColMajor);
            rtc.EnsureExpect(a_transpose, Transpose::kNo);
            rtc.EnsureExpect(a_side, Side::kLeft);

            if (off_a > 0 || off_b > 0)
                return nullptr;

            if (mnk_blocked && vec_ldx)
            {
                return KER_DIAG_PHASE_ALIGNED_PACKED_BLOCKED;
            }
            else
            {
                return KER_DIAG_PHASE_NORMAL;
            }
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
            const auto blocked_m = (m % GetBlockingDx()) == 0;
            const auto blocked_n = (n % GetBlockingDy()) == 0;
            const auto vec_lda = (lda % 2 == 0);
            const auto vec_ldb = (ldb % 2 == 0);
            const auto mnk_blocked = blocked_m && blocked_n;
            const auto vec_ldx = vec_lda && vec_ldb;

            RuntimeContract rtc;
            rtc.EnsureExpect(layout, Layout::kColMajor);
            rtc.EnsureExpect(a_transpose, Transpose::kNo);
            rtc.EnsureExpect(a_side, Side::kLeft);

            if (off_a > 0 || off_b > 0)
                return nullptr;

            if (mnk_blocked && vec_ldx)
            {
                return KER_NDIAG_PHASE_ALIGNED_PACKED_BLOCKED;
            }
            else
            {
                return KER_NDIAG_PHASE_NORMAL;
            }
        }

        virtual std::array<size_t, 3> GetBlockCount(const size_t m, const size_t n)
        {
            RuntimeContract rtc;
            rtc.Assert(m > 0 && n > 0, "invalid [m,n,k = %ld,%ld]", m, n);
            return {
                1, // CeilDiv(m, this->GetBlockingDx()), // kernel itself loop by m
                CeilDiv(n, this->GetBlockingDy()),
                1};
        }
        virtual std::array<size_t, 3> GetBlockDim(const size_t m, const size_t n)
        {
            RuntimeContract rtc;
            rtc.Assert(m > 0 && n > 0, "invalid [m,n,k = %ld,%ld]", m, n);
            return {
                this->GetThreadingDx(),
                this->GetThreadingDy(),
                1};
        }
        virtual std::array<size_t, 3> GetGlobalDim(const size_t m, const size_t n)
        {
            auto block_dim = GetBlockDim(m, n);
            auto block_count = GetBlockCount(m, n);
            return {
                block_dim[0] * block_count[0],
                block_dim[1] * block_count[1],
                1};
        }

        virtual size_t GetBlockingDx()
        {
            return CTRSM_LNX_LBSizeDX;
        }
        virtual size_t GetBlockingDy()
        {
            return CTRSM_LNX_LBSizeDY;
        }
        virtual size_t GetThreadingDx()
        {
            return CTRSM_LNX_LThreadX;
        }
        virtual size_t GetThreadingDy()
        {
            return CTRSM_LNX_LThreadY;
        }
        virtual const char *GetCLSource()
        {
            return CTRSM_LNX_Source;
        }

        virtual bool BatchBegin(const Layout layout,
                                const Transpose a_transpose,
                                const Side a_side,
                                const Triangle a_tri_lu,
                                const Diagonal a_diag,
                                const size_t m, const size_t n) override
        {
            RuntimeContract rtc;
            rtc.EnsureExpect(layout, Layout::kColMajor);
            rtc.EnsureExpect(a_transpose, Transpose::kNo);
            rtc.EnsureExpect(a_side, Side::kLeft);
            rtc.EnsureExpect(a_tri_lu, Triangle::kLower);

            gm = 0;
            return gm < (int)m;
        }
        virtual int GetBatchGm() override
        {
            return gm;
        }
        virtual bool BatchNext(const Layout layout,
                               const Transpose a_transpose,
                               const Side a_side,
                               const Triangle a_tri_lu,
                               const Diagonal a_diag,
                               const size_t m, const size_t n) override
        {
            RuntimeContract rtc;
            rtc.EnsureExpect(layout, Layout::kColMajor);
            rtc.EnsureExpect(a_transpose, Transpose::kNo);
            rtc.EnsureExpect(a_side, Side::kLeft);
            rtc.EnsureExpect(a_tri_lu, Triangle::kLower);

            gm += GetBlockingDx();

            return gm < (int)m;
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
            return CeilDiv(n, GetBlockingDy()) * GetBlockingDy() * GetBlockingDx();
        }

    private:
        mutable int gm;
    };
}

template <>
ICTRSMKernel &ICTRSMKernel::GetKernel<Triangle::kLower, Side::kLeft, Transpose::kNo, Diagonal::kNonUnit>()
{
    static CTRSM_LNX lnx_ker;

    return lnx_ker;
}

template <>
ICTRSMKernel &ICTRSMKernel::GetKernel<Triangle::kLower, Side::kLeft, Transpose::kNo, Diagonal::kUnit>()
{
    return ICTRSMKernel::GetKernel<Triangle::kLower, Side::kLeft, Transpose::kNo, Diagonal::kNonUnit>();
}

