#include "ICTRMMKernel.hpp"

#include "../cgemm/RuntimeContract.hpp"

using namespace clblast;
using namespace utility;

#include "CTRMM_LNX.opencl"

namespace
{
    static size_t CeilDiv(size_t a, size_t b)
    {
        return (a + b - 1) / b;
    }

    class CTRMM_LNX : public virtual ICTRMMKernel
    {

        virtual const char *GetKernelNameByArg(
            const Layout layout,
            const Transpose a_transpose,
            const Side a_side,
            const Triangle a_tri_lu,
            const Diagonal a_diag,
            const size_t m, const size_t n,
            const size_t lda, const size_t ldb,
            const size_t off_a, const size_t off_b)
        {
            const auto blocked_m = (m % GetBlockingDx()) == 0;
            const auto blocked_n = (n % GetBlockingDy()) == 0;
            const auto vec_lda = (lda % 2 == 0);
            const auto vec_ldb = (ldb % 2 == 0);
            const auto mnk_blocked = blocked_m && blocked_n;
            const auto vec_ldx = vec_lda && vec_ldb;

            if(off_a > 0 || off_b > 0) return nullptr;

            if (mnk_blocked && vec_ldx)
            {
                return KER_ALIGNED_PACKED_BLOCKED;
            }
            else
            {
                return KER_NORMAL;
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
            return CTRMM_LNX_LBSizeDX;
        }
        virtual size_t GetBlockingDy()
        {
            return CTRMM_LNX_LBSizeDY;
        }
        virtual size_t GetThreadingDx()
        {
            return CTRMM_LNX_LThreadX;
        }
        virtual size_t GetThreadingDy()
        {
            return CTRMM_LNX_LThreadY;
        }
        virtual const char *GetCLSource()
        {
            return CTRMM_LNX_Source;
        }
    };

}

template <>
ICTRMMKernel &ICTRMMKernel::GetKernel<Triangle::kLower, Side::kLeft, Transpose::kNo, Diagonal::kNonUnit>()
{
    static CTRMM_LNX lnx_ker;

    return lnx_ker;
}

template <>
ICTRMMKernel &ICTRMMKernel::GetKernel<Triangle::kLower, Side::kLeft, Transpose::kNo, Diagonal::kUnit>()
{
    return ICTRMMKernel::GetKernel<Triangle::kLower, Side::kLeft, Transpose::kNo, Diagonal::kNonUnit>();
}