#pragma once

#include "clblast.h"

#include <array>

namespace clblast
{
    // abstract inferace class for CGEMM kernel information.
    class ICGEMMKernel_SYRK
    {
    public:
        virtual const char *GetKernelNameByArg(
            const Layout layout, const Triangle triangle,
            const Transpose a_transpose, const Transpose b_transpose,
            const size_t m, const size_t n, const size_t k,
            const size_t lda, const size_t ldb, const size_t ldc,
            const size_t off_a, const size_t off_b, const size_t off_c) = 0;

        virtual std::array<size_t, 3> GetBlockCount(const size_t m, const size_t n, const size_t k);
        virtual std::array<size_t, 3> GetBlockDim(const size_t m, const size_t n, const size_t k);
        virtual std::array<size_t, 3> GetGlobalDim(const size_t m, const size_t n, const size_t k);

        virtual size_t GetBlockingDx() = 0;
        virtual size_t GetBlockingDy() = 0;
        virtual size_t GetBlockingDk() = 0;
        virtual size_t GetThreadingDx() = 0;
        virtual size_t GetThreadingDy() = 0;

        virtual int GetAConjSign(Transpose ta);
        virtual int GetBConjSign(Transpose tb);

        virtual const char *GetCLSource() = 0;

        template <Transpose Ta, Transpose Tb>
        static ICGEMMKernel_SYRK &GetKernel();

        static ICGEMMKernel_SYRK &GetKernel(Transpose ta, Transpose tb);
    };

} // namespace clblast
