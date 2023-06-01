#include "ICGEMMKernel.hpp"
#include "RuntimeAssertion.hpp"

using namespace clblast;
using namespace utility;

#include "CGEMM_TT.opencl"

#include "ICGEMMKernel.hpp"
#include "RuntimeAssertion.hpp"

using namespace clblast;
using namespace utility;

namespace
{
    class CGEMMKernelTT final : public ICGEMMKernel
    {
        virtual const char *GetKernelNameByArg(
            const Layout layout,
            const Transpose a_transpose, const Transpose b_transpose,
            const size_t m, const size_t n, const size_t k,
            const size_t lda, const size_t ldb, const size_t ldc,
            const size_t off_a, const size_t off_b, const size_t off_c) override
        {
            RuntimeContract rtc;

            if (off_a || off_b || off_c)
                return nullptr;

            rtc.EnsureAny(a_transpose, Transpose::kYes, Transpose::kConjugate);
            rtc.EnsureAny(b_transpose, Transpose::kYes, Transpose::kConjugate);

            const auto blocked_m = (m % GetBlockingDx()) == 0;
            const auto blocked_n = (n % GetBlockingDy()) == 0;
            const auto blocked_k = (k % GetBlockingDk()) == 0;

            const auto mnk_blocked = blocked_m && blocked_n && blocked_k;

            const auto packed_m = (m % 2) == 0;
            const auto packed_n = (n % 2) == 0;
            const auto packed_k = (k % 2) == 0;

            const auto mnk_packed = packed_m && packed_n && packed_k;

            const auto vec_lda = (lda % 2 == 0);
            const auto vec_ldb = (ldb % 2 == 0);
            const auto vec_ldc = (ldc % 2 == 0);

            const auto vec_ldx = vec_lda && vec_ldb && vec_ldc;

            if (mnk_blocked && mnk_packed && vec_ldx)
                return KER_ALIGNED_PACKED_BLOCKED;

            if (mnk_packed && vec_ldx)
                return KER_ALIGNED_PACKED;

            return KER_NORMAL;
        }

        virtual size_t GetBlockingDx() override
        {
            return CGEMM_TT_LBSizeDX;
        }
        virtual size_t GetBlockingDy() override
        {
            return CGEMM_TT_LBSizeDY;
        }

        virtual size_t GetBlockingDk() override
        {
            return CGEMM_TT_LBSizeDK;
        }

        virtual size_t GetThreadingDx() override
        {
            return CGEMM_TT_LThreadX;
        }
        virtual size_t GetThreadingDy() override
        {
            return CGEMM_TT_LThreadY;
        }

        virtual const char *GetCLSource() override
        {
            return CGEMMTTSource;
        }
    };

}

template <>
ICGEMMKernel &ICGEMMKernel::GetKernel<Transpose::kYes, Transpose::kYes>()
{
    static CGEMMKernelTT tt_ker;

    return tt_ker;
}