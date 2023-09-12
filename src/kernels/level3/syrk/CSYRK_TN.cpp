#include "ICGEMMKernel_SYRK.hpp"
#include "../cgemm/RuntimeContract.hpp"

using namespace clblast;
using namespace utility;

#include "CSYRK_TN.opencl"
//该文件实现syrk 在复数类型和TN情况下不同kernel name的选择，同时实现global dim 和block dim的计算。
namespace
{
    class CGEMMKernelTN_SYRK final : public ICGEMMKernel_SYRK
    {
        virtual const char *GetKernelNameByArg(
            const Layout layout, const Triangle triangle,
            const Transpose a_transpose, const Transpose b_transpose,
            const size_t m, const size_t n, const size_t k,
            const size_t lda, const size_t ldb, const size_t ldc,
            const size_t off_a, const size_t off_b, const size_t off_c) override
        {
            RuntimeContract rtc;

            //if (off_a || off_b || off_c)
            //    return nullptr;

            rtc.EnsureExpect(layout, Layout::kColMajor);
            rtc.EnsureAny(a_transpose, Transpose::kYes, Transpose::kConjugate);
            rtc.EnsureExpect(b_transpose, Transpose::kNo);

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

            // if (mnk_blocked && mnk_packed && vec_ldx)
            //     if(triangle==Triangle::kLower){ 
            //         return KER_ALIGNED_PACKED_BLOCKED_LOWER;}
            //     else{
            //         return KER_ALIGNED_PACKED_BLOCKED_UPPER;}

            // if (mnk_packed && vec_ldx)
            //     return KER_ALIGNED_PACKED;

            //return KER_NORMAL;
            if(triangle==Triangle::kLower){ 
                return KER_NORMAL_Lower;}
            else{
                return KER_NORMAL_Upper;}
            // return KER_NORMAL_Lower;
        }

        virtual size_t GetBlockingDx() override
        {
            return CGEMM_NT_LBSizeDX;
        }
        virtual size_t GetBlockingDy() override
        {
            return CGEMM_NT_LBSizeDY;
        }

        virtual size_t GetBlockingDk() override
        {
            return CGEMM_NT_LBSizeDK;
        }

        virtual size_t GetThreadingDx() override
        {
            return CGEMM_NT_LThreadX;
        }
        virtual size_t GetThreadingDy() override
        {
            return CGEMM_NT_LThreadY;
        }

        virtual const char *GetCLSource() override
        {
            return CGEMMTNSource;
        }
    };

}

template <>
ICGEMMKernel_SYRK &ICGEMMKernel_SYRK::GetKernel<Transpose::kYes, Transpose::kNo>()
{
    static CGEMMKernelTN_SYRK tn_ker;

    return tn_ker;
}
