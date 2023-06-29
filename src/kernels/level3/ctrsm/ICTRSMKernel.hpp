#pragma once

#pragma once

#include "clblast.h"

#include <array>

namespace clblast
{
    // abstract inferace class for CGEMM kernel information.
    class ICTRSMKernel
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
            const size_t off_a, const size_t off_b) = 0;

        virtual const char *GetNonDiagPhaseKernelName(
            const Layout layout,
            const Transpose a_transpose,
            const Side a_side,
            const Triangle a_tri_lu,
            const Diagonal a_diag,
            const size_t m, const size_t n,
            const size_t lda, const size_t ldb,
            const size_t off_a, const size_t off_b) = 0;

        virtual std::array<size_t, 3> GetBlockCount(const size_t m, const size_t n) = 0;
        virtual std::array<size_t, 3> GetBlockDim(const size_t m, const size_t n) = 0;
        virtual std::array<size_t, 3> GetGlobalDim(const size_t m, const size_t n) = 0;

        virtual bool BatchBegin(const Layout layout,
                                const Transpose a_transpose,
                                const Side a_side,
                                const Triangle a_tri_lu,
                                const Diagonal a_diag,
                                const size_t m, const size_t n) = 0;
        virtual int GetBatchGm() = 0;
        virtual bool BatchNext(const Layout layout,
                               const Transpose a_transpose,
                               const Side a_side,
                               const Triangle a_tri_lu,
                               const Diagonal a_diag,
                               const size_t m, const size_t n) = 0;

        virtual size_t GetBlockingDx() = 0;
        virtual size_t GetBlockingDy() = 0;
        virtual size_t GetThreadingDx() = 0;
        virtual size_t GetThreadingDy() = 0;

        virtual size_t GetExtraDevMemSize(const Layout layout,
                                          const Transpose a_transpose,
                                          const Side a_side,
                                          const Triangle a_tri_lu,
                                          const Diagonal a_diag,
                                          const size_t m, const size_t n,
                                          const size_t lda, const size_t ldb,
                                          const size_t off_a, const size_t off_b) = 0;

        int GetAConjSign(Transpose ta);
        int GetBConjSign(Transpose ta);
        virtual const char *GetCLSource() = 0;

        template <Triangle LU, Side ASide, Transpose ATrans, Diagonal ADiag = Diagonal::kNonUnit>
        static ICTRSMKernel &GetKernel();
        static ICTRSMKernel &GetKernel(Triangle, Side, Transpose, Diagonal);

        static ICTRSMKernel &GetNullKernel();
    };
} // namespace clblast