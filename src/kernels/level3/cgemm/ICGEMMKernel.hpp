#pragma once

#include "clblast.h"

#include <array>

namespace clblast
{
    class ICGEMMKernel
    {
    public:
        virtual const char *GetKernelNameByArg(
            const Layout layout,
            const Transpose a_transpose, const Transpose b_transpose,
            const size_t m, const size_t n, const size_t k,
            const size_t lda, const size_t ldb, const size_t ldc) = 0;

        virtual std::array<size_t, 3> GetBlockCount(const size_t m, const size_t n, const size_t k);
        virtual std::array<size_t, 3> GetBlockDim(const size_t m, const size_t n, const size_t k);

        virtual const char *GetCLSource() = 0;
    };

    template<Transpose Ta, Transpose Tb>
    ICGEMMKernel* GetKernel();

    extern template ICGEMMKernel* GetKernel<Transpose::kNo, Transpose::kNo>();
    extern template ICGEMMKernel* GetKernel<Transpose::kYes, Transpose::kNo>();
    extern template ICGEMMKernel* GetKernel<Transpose::kNo, Transpose::kYes>();
    extern template ICGEMMKernel* GetKernel<Transpose::kYes, Transpose::kYes>();
} // namespace clblast
