/* **************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *
 * 1. Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE AUTHOR AND CONTRIBUTORS ``AS IS'' AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED.  IN NO EVENT SHALL THE AUTHOR OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS
 * OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
 * HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 * LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY
 * OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF
 * SUCH DAMAGE.
 * *************************************************************************/

#pragma once

#include "common/misc/client_util.hpp"
#include "common/misc/clientcommon.hpp"
#include "common/misc/lapack_host_reference.hpp"
#include "common/misc/norm.hpp"
#include "common/misc/rocsolver.hpp"
#include "common/misc/rocsolver_arguments.hpp"
#include "common/misc/rocsolver_test.hpp"
#include "common/misc/rocsolver_timer.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <vector>

template <typename T, typename I = rocblas_int>
void geev_checkBadArgs(const rocblas_handle handle,
                       const rocblas_evect jobvl,
                       const rocblas_evect jobvr,
                       const I n,
                       T* dA,
                       const I lda,
                       T* dWr,
                       T* dWi,
                       T* dVL,
                       const I ldvl,
                       T* dVR,
                       const I ldvr,
                       I* dInfo)
{
    const bool wantvl = (jobvl == rocblas_evect_original);
    const bool wantvr = (jobvr == rocblas_evect_original);

    // handle
    EXPECT_ROCBLAS_STATUS(
        rocsolver_geev(nullptr, jobvl, jobvr, n, dA, lda, dWr, dWi, dVL, ldvl, dVR, ldvr, dInfo),
        rocblas_status_invalid_handle);

    // values
    EXPECT_ROCBLAS_STATUS(rocsolver_geev(handle, rocblas_evect(0), jobvr, n, dA, lda, dWr, dWi, dVL,
                                         ldvl, dVR, ldvr, dInfo),
                          rocblas_status_invalid_value);
    EXPECT_ROCBLAS_STATUS(rocsolver_geev(handle, jobvl, rocblas_evect(0), n, dA, lda, dWr, dWi, dVL,
                                         ldvl, dVR, ldvr, dInfo),
                          rocblas_status_invalid_value);

    // sizes
    EXPECT_ROCBLAS_STATUS(
        rocsolver_geev(handle, jobvl, jobvr, I(-1), dA, lda, dWr, dWi, dVL, ldvl, dVR, ldvr, dInfo),
        rocblas_status_invalid_size);
    EXPECT_ROCBLAS_STATUS(rocsolver_geev(handle, jobvl, jobvr, n, dA, I(n - 1), dWr, dWi, dVL, ldvl,
                                         dVR, ldvr, dInfo),
                          rocblas_status_invalid_size);
    if(wantvl && n > 1)
        EXPECT_ROCBLAS_STATUS(rocsolver_geev(handle, jobvl, jobvr, n, dA, lda, dWr, dWi, dVL,
                                             I(n - 1), dVR, ldvr, dInfo),
                              rocblas_status_invalid_size);
    if(wantvr && n > 1)
        EXPECT_ROCBLAS_STATUS(rocsolver_geev(handle, jobvl, jobvr, n, dA, lda, dWr, dWi, dVL, ldvl,
                                             dVR, I(n - 1), dInfo),
                              rocblas_status_invalid_size);

    // pointers
    if(n > 0)
    {
        EXPECT_ROCBLAS_STATUS(rocsolver_geev(handle, jobvl, jobvr, n, (T*)nullptr, lda, dWr, dWi,
                                             dVL, ldvl, dVR, ldvr, dInfo),
                              rocblas_status_invalid_pointer);
        EXPECT_ROCBLAS_STATUS(rocsolver_geev(handle, jobvl, jobvr, n, dA, lda, (T*)nullptr, dWi,
                                             dVL, ldvl, dVR, ldvr, dInfo),
                              rocblas_status_invalid_pointer);
        if(!rocblas_is_complex<T>)
            EXPECT_ROCBLAS_STATUS(rocsolver_geev(handle, jobvl, jobvr, n, dA, lda, dWr, (T*)nullptr,
                                                 dVL, ldvl, dVR, ldvr, dInfo),
                                  rocblas_status_invalid_pointer);
        EXPECT_ROCBLAS_STATUS(rocsolver_geev(handle, jobvl, jobvr, n, dA, lda, dWr, dWi, dVL, ldvl,
                                             dVR, ldvr, (I*)nullptr),
                              rocblas_status_invalid_pointer);
        if(wantvl)
            EXPECT_ROCBLAS_STATUS(rocsolver_geev(handle, jobvl, jobvr, n, dA, lda, dWr, dWi,
                                                 (T*)nullptr, ldvl, dVR, ldvr, dInfo),
                                  rocblas_status_invalid_pointer);
        if(wantvr)
            EXPECT_ROCBLAS_STATUS(rocsolver_geev(handle, jobvl, jobvr, n, dA, lda, dWr, dWi, dVL,
                                                 ldvl, (T*)nullptr, ldvr, dInfo),
                                  rocblas_status_invalid_pointer);
    }

    // quick return with invalid pointers
    EXPECT_ROCBLAS_STATUS(rocsolver_geev(handle, jobvl, jobvr, I(0), (T*)nullptr, lda, (T*)nullptr,
                                         (T*)nullptr, (T*)nullptr, ldvl, (T*)nullptr, ldvr, dInfo),
                          rocblas_status_success);
}

template <bool BATCHED, bool STRIDED, typename T, typename I = rocblas_int>
void testing_geev_bad_arg()
{
    // safe arguments
    rocblas_local_handle handle;
    I n = 2;
    I lda = 2, ldvl = 2, ldvr = 2;

#ifndef ROCSOLVER_ENABLE_GEEV
    if constexpr(std::is_same_v<I, int64_t>)
    {
        // memory allocations
        device_strided_batch_vector<T> dA(1, 1, 1, 1);
        device_strided_batch_vector<T> dWr(1, 1, 1, 1);
        device_strided_batch_vector<T> dWi(1, 1, 1, 1);
        device_strided_batch_vector<T> dVL(1, 1, 1, 1);
        device_strided_batch_vector<T> dVR(1, 1, 1, 1);
        device_strided_batch_vector<I> dInfo(1, 1, 1, 1);
        EXPECT_ROCBLAS_STATUS(rocsolver_geev(handle, rocblas_evect_none, rocblas_evect_none, n,
                                             dA.data(), lda, dWr.data(), dWi.data(), dVL.data(),
                                             ldvl, dVR.data(), ldvr, dInfo.data()),
                              rocblas_status_not_implemented);
        return;
    }
#endif

    // memory allocations
    device_strided_batch_vector<T> dA(n * lda, 1, n * lda, 1);
    device_strided_batch_vector<T> dWr(n, 1, n, 1);
    device_strided_batch_vector<T> dWi(n, 1, n, 1);
    device_strided_batch_vector<T> dVL(n * ldvl, 1, n * ldvl, 1);
    device_strided_batch_vector<T> dVR(n * ldvr, 1, n * ldvr, 1);
    device_strided_batch_vector<I> dInfo(1, 1, 1, 1);
    CHECK_HIP_ERROR(dA.memcheck());
    CHECK_HIP_ERROR(dWr.memcheck());
    CHECK_HIP_ERROR(dInfo.memcheck());

    // check bad arguments (non-batched path only)
    geev_checkBadArgs<T, I>(handle, rocblas_evect_none, rocblas_evect_none, n, dA.data(), lda,
                            dWr.data(), dWi.data(), dVL.data(), ldvl, dVR.data(), ldvr, dInfo.data());
    // additionally covers ldvl/ldvr invalid-size checks
    geev_checkBadArgs<T, I>(handle, rocblas_evect_original, rocblas_evect_original, n, dA.data(),
                            lda, dWr.data(), dWi.data(), dVL.data(), ldvl, dVR.data(), ldvr,
                            dInfo.data());
}

template <bool CPU, bool GPU, typename T, typename I, typename Td, typename Th>
void geev_initData(const rocblas_handle handle,
                   const I n,
                   Td& dA,
                   const I lda,
                   const rocblas_int bc,
                   Th& hA)
{
    if(CPU)
    {
        rocblas_init<T>(hA, true);

        // scale to avoid singularities
        for(rocblas_int b = 0; b < bc; b++)
        {
            for(I i = 0; i < n; i++)
            {
                for(I j = 0; j < n; j++)
                {
                    if(i == j)
                        hA[b][i + j * lda] += 400;
                    else
                        hA[b][i + j * lda] -= 4;
                }
            }
        }
    }

    if(GPU)
        CHECK_HIP_ERROR(dA.transfer_from(hA));
}

// Build the nxn eigenvalue matrix W for eigvec backward residual checks (column-major).
// right (conj=false): A*VR   = VR*W    -- quasi-diag with 2x2 [[wr,wi],[-wi,wr]] blocks
// left  (conj=true):  A^H*VL = VL*W^H  -- W^H = W^T for real T, conj diagonal for complex T
template <typename T>
static void geev_build_W(rocblas_int n, const T* Wr, const T* Wi, T* W, bool conj)
{
    std::fill(W, W + size_t(n) * n, T(0));
    if constexpr(rocblas_is_complex<T>)
    {
        for(rocblas_int j = 0; j < n; j++)
            W[j + size_t(n) * j] = conj ? T(std::real(Wr[j]), -std::imag(Wr[j])) : Wr[j];
    }
    else
    {
        for(rocblas_int j = 0; j < n; j++)
        {
            W[j + size_t(n) * j] = Wr[j];
            if(j < n - 1 && Wi[j] > T(0))
            {
                W[(j + 1) + size_t(n) * j] = conj ? T(Wi[j]) : T(-Wi[j]);
                W[j + size_t(n) * (j + 1)] = conj ? T(-Wi[j]) : T(Wi[j]);
                W[(j + 1) + size_t(n) * (j + 1)] = Wr[j + 1];
            }
        }
    }
}

template <bool STRIDED, typename T, typename I, typename Td, typename Wd, typename Id, typename Th, typename Wh, typename Ih>
void geev_getError(const rocblas_handle handle,
                   const rocblas_evect jobvl,
                   const rocblas_evect jobvr,
                   const I n,
                   Td& dA,
                   const I lda,
                   Wd& dWr,
                   Wd& dWi,
                   Td& dVL,
                   const I ldvl,
                   Td& dVR,
                   const I ldvr,
                   Id& dInfo,
                   const rocblas_int bc,
                   Th& hA,
                   Wh& hWr,
                   Wh& hWi,
                   Th& hVL,
                   Th& hVR,
                   Ih& hInfo,
                   Ih& hInfoRes,
                   double max_errors[5])
{
    using S = decltype(std::real(T{}));

    const bool wantvl = (jobvl == rocblas_evect_original);
    const bool wantvr = (jobvr == rocblas_evect_original);

    // CPU reference buffers (eigenvalues only -- eigvec checks use GPU path)
    host_strided_batch_vector<T> hAcpy(size_t(lda) * n, 1, size_t(lda) * n, bc);
    host_strided_batch_vector<T> hWrC(n, 1, n, bc);
    host_strided_batch_vector<T> hWiC(n, 1, n, bc);

    // device scratch for GPU backward residual and normalization computations
    const size_t sizeAcpy = (n > 0) ? size_t(lda) * n : 1;
    const size_t n2 = (n > 0) ? size_t(n) * n : 1;
    device_strided_batch_vector<T> dAcpy(sizeAcpy, 1, sizeAcpy, bc);
    device_strided_batch_vector<T> dW(n2, 1, n2, bc);
    device_strided_batch_vector<T> dR(n2, 1, n2, bc);
    device_strided_batch_vector<S> dnorm(1, 1, 1, 1);
    host_strided_batch_vector<S> hnorm(1, 1, 1, 1);

    // initialize data
    geev_initData<true, true, T>(handle, n, dA, lda, bc, hA);

    // save original A before GPU call overwrites it
    for(rocblas_int b = 0; b < bc; b++)
        for(size_t k = 0; k < size_t(lda) * n; k++)
            hAcpy[b][k] = hA[b][k];

    // GPU execution
    rocblas_stride stA = rocblas_stride(lda) * n;
    rocblas_stride stWr = rocblas_stride(n);
    rocblas_stride stWi = rocblas_stride(n);
    rocblas_stride stVL
        = (jobvl == rocblas_evect_original) ? rocblas_stride(ldvl) * n : rocblas_stride(1);
    rocblas_stride stVR
        = (jobvr == rocblas_evect_original) ? rocblas_stride(ldvr) * n : rocblas_stride(1);
    CHECK_ROCBLAS_ERROR(rocsolver_geev(STRIDED, handle, jobvl, jobvr, n, dA.data(), lda, stA,
                                       dWr.data(), stWr, dWi.data(), stWi, dVL.data(), ldvl, stVL,
                                       dVR.data(), ldvr, stVR, dInfo.data(), bc));

    // download GPU results
    CHECK_HIP_ERROR(hWr.transfer_from(dWr));
    if constexpr(!rocblas_is_complex<T>)
        CHECK_HIP_ERROR(hWi.transfer_from(dWi));
    if(wantvl)
        CHECK_HIP_ERROR(hVL.transfer_from(dVL));
    if(wantvr)
        CHECK_HIP_ERROR(hVR.transfer_from(dVR));
    CHECK_HIP_ERROR(hInfoRes.transfer_from(dInfo));

    // CPU LAPACK reference -- eigenvalues only, no eigenvectors needed
    const I lwork = std::max(I(1), 3 * n) + 128;
    std::vector<T> work(lwork);
    std::vector<S> rwork(2 * n);

    for(rocblas_int b = 0; b < bc; b++)
    {
        std::vector<T> hAscratch(size_t(lda) * n);
        for(size_t k = 0; k < size_t(lda) * n; k++)
            hAscratch[k] = hAcpy[b][k];

        cpu_geev<T, S>(rocblas_evect_none, rocblas_evect_none, n, hAscratch.data(), lda,
                       reinterpret_cast<S*>(hWrC[b]),
                       rocblas_is_complex<T> ? nullptr : reinterpret_cast<S*>(hWiC[b]), nullptr, 1,
                       nullptr, 1, work.data(), lwork, rwork.data(),
                       reinterpret_cast<rocblas_int*>(hInfo[b]));
    }

    // check info and initialize error accumulators
    max_errors[0] = max_errors[1] = max_errors[2] = max_errors[3] = max_errors[4] = 0;
    for(rocblas_int b = 0; b < bc; b++)
    {
        EXPECT_EQ(hInfo[b][0], hInfoRes[b][0]) << "where b = " << b;
        if(hInfo[b][0] != hInfoRes[b][0])
            max_errors[0] += 1;
    }

    // set pointer mode for GEMM alpha/beta scalars
    CHECK_ROCBLAS_ERROR(rocblas_set_pointer_mode(handle, rocblas_pointer_mode_host));
    const T one = T(1), negone = T(-1), zero = T(0);

    for(rocblas_int b = 0; b < bc; b++)
    {
        if(hInfoRes[b][0] != 0)
            continue;

        //--------------------
        // Check 0: Eigenvalue forward error (sorted): norm( W_cpu - W_gpu ) / norm( W_cpu ).
        //   1. Collect GPU and CPU eigenvalues into complex vectors.
        //   2. Sort both vectors lexicographically by (real, imag).
        //   3. Compute norm_error.

        // Use a complex type for both real and complex T so norm_error sees
        // the full (re, im) pair in a single element.
        using C = std::conditional_t<
            rocblas_is_complex<T>, T,
            std::conditional_t<std::is_same_v<S, float>, rocblas_float_complex, rocblas_double_complex>>;

        std::vector<C> gpuW(n), cpuW(n);
        for(I j = 0; j < n; j++)
        {
            if constexpr(rocblas_is_complex<T>)
            {
                gpuW[j] = hWr[b][j];
                cpuW[j] = hWrC[b][j];
            }
            else
            {
                gpuW[j] = C(hWr[b][j], hWi[b][j]);
                cpuW[j] = C(hWrC[b][j], hWiC[b][j]);
            }
        }

        auto cmp = [](const C& a, const C& b) {
            return std::real(a) != std::real(b) ? std::real(a) < std::real(b)
                                                : std::imag(a) < std::imag(b);
        };
        std::sort(gpuW.begin(), gpuW.end(), cmp);
        std::sort(cpuW.begin(), cpuW.end(), cmp);

        // Compute norm( W_cpu - W_gpu ).
        max_errors[0]
            = rocblas_max_nan(max_errors[0], norm_error('F', n, 1, 1, cpuW.data(), gpuW.data()));

        if((wantvr || wantvl) && n > 0)
        {
            // Upload original A to device scratch and compute norm( A ).
            CHECK_HIP_ERROR(
                hipMemcpy(dAcpy[b], hAcpy[b], sizeof(T) * size_t(lda) * n, hipMemcpyHostToDevice));
            CHECK_ROCBLAS_ERROR(
                rocsolver_lange(handle, rocsolver_norm_type_one, n, n, dAcpy[b], lda, dnorm[0]));
            CHECK_HIP_ERROR(hnorm.transfer_from(dnorm));
            S Anorm = hnorm[0][0];

            //--------------------
            // Check 1: Right eigenvector backward residual:
            //          norm( A*VR - VR*W ) / (n * norm( A )), using 1-norm.
            //   1. Build W on host, upload to GPU.
            //   2. Compute R = A*VR on GPU using GEMM.
            //   3. Compute R -= VR*W on GPU using GEMM.
            //   4. Compute norm( R ) on GPU.
            if(wantvr)
            {
                // Build W on host, upload to GPU.
                std::vector<T> hW(n2, T(0));
                geev_build_W(n, hWr[b], hWi[b], hW.data(), /*conj=*/false);
                CHECK_HIP_ERROR(hipMemcpy(dW[b], hW.data(), sizeof(T) * n2, hipMemcpyHostToDevice));

                // Compute R = A * VR.
                CHECK_ROCBLAS_ERROR(rocsolver_gemm(false, handle, rocblas_operation_none,
                                                   rocblas_operation_none, n, n, n, &one, dAcpy[b],
                                                   lda, 0, dVR[b], ldvr, 0, &zero, dR[b], n, 0, 1));
                // Compute R -= VR * W.
                CHECK_ROCBLAS_ERROR(rocsolver_gemm(false, handle, rocblas_operation_none,
                                                   rocblas_operation_none, n, n, n, &negone, dVR[b],
                                                   ldvr, 0, dW[b], n, 0, &one, dR[b], n, 0, 1));
                // Compute norm( R ).
                CHECK_ROCBLAS_ERROR(
                    rocsolver_lange(handle, rocsolver_norm_type_one, n, n, dR[b], n, dnorm[0]));
                CHECK_HIP_ERROR(hnorm.transfer_from(dnorm));
                double err = hnorm[0][0];
                if(n > 0)
                    err /= n;
                if(Anorm != S(0))
                    err /= Anorm;
                max_errors[1] = rocblas_max_nan(max_errors[1], err);
            }

            //--------------------
            // Check 2: Left eigenvector backward residual:
            //          norm( A^H*VL - VL*W^H ) / (n * norm( A )), using 1-norm.
            //   1. Build W^H on host, upload to GPU.
            //   2. Compute R = A^H*VL on GPU using GEMM.
            //   3. Compute R -= VL*W^H on GPU using GEMM.
            //   4. Compute norm( R ) on GPU.
            if(wantvl)
            {
                // Build W^H on host, upload to GPU.
                std::vector<T> hW(n2, T(0));
                geev_build_W(n, hWr[b], hWi[b], hW.data(), /*conj=*/true);
                CHECK_HIP_ERROR(hipMemcpy(dW[b], hW.data(), sizeof(T) * n2, hipMemcpyHostToDevice));

                rocblas_operation opA = rocblas_is_complex<T> ? rocblas_operation_conjugate_transpose
                                                              : rocblas_operation_transpose;

                // Compute R = A^H * VL.
                CHECK_ROCBLAS_ERROR(rocsolver_gemm(false, handle, opA, rocblas_operation_none, n, n,
                                                   n, &one, dAcpy[b], lda, 0, dVL[b], ldvl, 0,
                                                   &zero, dR[b], n, 0, 1));
                // Compute R -= VL * W^H.
                CHECK_ROCBLAS_ERROR(rocsolver_gemm(false, handle, rocblas_operation_none,
                                                   rocblas_operation_none, n, n, n, &negone, dVL[b],
                                                   ldvl, 0, dW[b], n, 0, &one, dR[b], n, 0, 1));
                // Compute norm( R ).
                CHECK_ROCBLAS_ERROR(
                    rocsolver_lange(handle, rocsolver_norm_type_one, n, n, dR[b], n, dnorm[0]));
                CHECK_HIP_ERROR(hnorm.transfer_from(dnorm));
                double err = hnorm[0][0];
                if(n > 0)
                    err /= n;
                if(Anorm != S(0))
                    err /= Anorm;
                max_errors[2] = rocblas_max_nan(max_errors[2], err);
            }
        }

        //--------------------
        // Check 3: Right eigenvector normalization: 1-norm of VR = 1 (each column has 1-norm = 1).
        if(wantvr && n > 0)
        {
            CHECK_ROCBLAS_ERROR(
                rocsolver_lange(handle, rocsolver_norm_type_one, n, n, dVR[b], ldvr, dnorm[0]));
            CHECK_HIP_ERROR(hnorm.transfer_from(dnorm));
            max_errors[3] = rocblas_max_nan(max_errors[3], std::abs((double)hnorm[0][0] - 1.0));
        }

        //--------------------
        // Check 4: Left eigenvector normalization: 1-norm of VL = 1 (each column has 1-norm = 1).
        if(wantvl && n > 0)
        {
            CHECK_ROCBLAS_ERROR(
                rocsolver_lange(handle, rocsolver_norm_type_one, n, n, dVL[b], ldvl, dnorm[0]));
            CHECK_HIP_ERROR(hnorm.transfer_from(dnorm));
            max_errors[4] = rocblas_max_nan(max_errors[4], std::abs((double)hnorm[0][0] - 1.0));
        }
    }
}

template <bool STRIDED, typename T, typename I, typename Td, typename Wd, typename Id, typename Th>
void geev_getPerfData(const rocblas_handle handle,
                      const rocblas_evect jobvl,
                      const rocblas_evect jobvr,
                      const I n,
                      Td& dA,
                      const I lda,
                      Wd& dWr,
                      Wd& dWi,
                      Td& dVL,
                      const I ldvl,
                      Td& dVR,
                      const I ldvr,
                      Id& dInfo,
                      const rocblas_int bc,
                      Th& hA,
                      double* gpu_time_used,
                      double* cpu_time_used,
                      const rocblas_int hot_calls,
                      const int profile,
                      const bool profile_kernels,
                      const bool perf)
{
    using S = decltype(std::real(T{}));

    const I lwork = std::max(I(1), 3 * n + n) + 128;
    std::vector<T> work(lwork);
    std::vector<S> rwork(2 * n);

    if(!perf)
    {
        geev_initData<true, false, T>(handle, n, dA, lda, bc, hA);

        std::vector<T> hWr_cpu(n), hWi_cpu(n);
        rocblas_int info_cpu = 0;
        *cpu_time_used = get_time_us_no_sync();
        for(rocblas_int b = 0; b < bc; b++)
            cpu_geev<T, S>(jobvl, jobvr, n, hA[b], lda, reinterpret_cast<S*>(hWr_cpu.data()),
                           rocblas_is_complex<T> ? nullptr : reinterpret_cast<S*>(hWi_cpu.data()),
                           nullptr, 1, nullptr, 1, work.data(), lwork, rwork.data(), &info_cpu);
        *cpu_time_used = get_time_us_no_sync() - *cpu_time_used;
    }

    geev_initData<true, false, T>(handle, n, dA, lda, bc, hA);

    rocblas_stride stA = rocblas_stride(lda) * n;
    rocblas_stride stWr = rocblas_stride(n);
    rocblas_stride stWi = rocblas_stride(n);
    rocblas_stride stVL
        = (jobvl == rocblas_evect_original) ? rocblas_stride(ldvl) * n : rocblas_stride(1);
    rocblas_stride stVR
        = (jobvr == rocblas_evect_original) ? rocblas_stride(ldvr) * n : rocblas_stride(1);

    // cold calls
    for(int iter = 0; iter < 2; iter++)
    {
        geev_initData<false, true, T>(handle, n, dA, lda, bc, hA);
        CHECK_ROCBLAS_ERROR(rocsolver_geev(STRIDED, handle, jobvl, jobvr, n, dA.data(), lda, stA,
                                           dWr.data(), stWr, dWi.data(), stWi, dVL.data(), ldvl,
                                           stVL, dVR.data(), ldvr, stVR, dInfo.data(), bc));
    }

    // gpu-lapack performance
    hipStream_t stream;
    CHECK_ROCBLAS_ERROR(rocblas_get_stream(handle, &stream));
    rocsolver_timer timer;

    if(profile > 0)
    {
        if(profile_kernels)
            rocsolver_log_set_layer_mode(rocblas_layer_mode_log_profile
                                         | rocblas_layer_mode_ex_log_kernel);
        else
            rocsolver_log_set_layer_mode(rocblas_layer_mode_log_profile);
        rocsolver_log_set_max_levels(profile);
    }

    for(int iter = 0; iter < hot_calls; iter++)
    {
        geev_initData<false, true, T>(handle, n, dA, lda, bc, hA);
        timer.start(stream);
        rocsolver_geev(STRIDED, handle, jobvl, jobvr, n, dA.data(), lda, stA, dWr.data(), stWr,
                       dWi.data(), stWi, dVL.data(), ldvl, stVL, dVR.data(), ldvr, stVR,
                       dInfo.data(), bc);
        timer.end(stream);
    }
    *gpu_time_used = timer.get_combined();
}

template <bool BATCHED, bool STRIDED, typename T, typename I = rocblas_int>
void testing_geev(Arguments& argus)
{
    using S = decltype(std::real(T{}));

    // get arguments
    rocblas_local_handle handle;

    rocblas_evect jobvl = char2rocblas_evect(argus.get<char>("jobvl"));
    rocblas_evect jobvr = char2rocblas_evect(argus.get<char>("jobvr"));
    I n = argus.get<rocblas_int>("n");
    I lda = argus.get<rocblas_int>("lda");

    const bool wantvl = (jobvl == rocblas_evect_original);
    const bool wantvr = (jobvr == rocblas_evect_original);
    I ldvl = wantvl ? std::max(I(1), n) : I(1);
    I ldvr = wantvr ? std::max(I(1), n) : I(1);

    rocblas_int bc = argus.batch_count;
    rocblas_int hot_calls = argus.iters;

    rocblas_stride stA = rocblas_stride(lda) * n;
    rocblas_stride stWr = rocblas_stride(n);
    rocblas_stride stWi = rocblas_stride(n);
    rocblas_stride stVL = wantvl ? rocblas_stride(ldvl) * n : rocblas_stride(1);
    rocblas_stride stVR = wantvr ? rocblas_stride(ldvr) * n : rocblas_stride(1);

// check feature flag
#ifndef ROCSOLVER_ENABLE_GEEV
    if constexpr(std::is_same_v<I, int64_t>)
    {
        device_strided_batch_vector<T> dA(1, 1, 1, 1);
        device_strided_batch_vector<T> dWr(1, 1, 1, 1);
        device_strided_batch_vector<T> dWi(1, 1, 1, 1);
        device_strided_batch_vector<T> dVL(1, 1, 1, 1);
        device_strided_batch_vector<T> dVR(1, 1, 1, 1);
        device_strided_batch_vector<I> dInfo(1, 1, 1, 1);
        EXPECT_ROCBLAS_STATUS(rocsolver_geev(handle, jobvl, jobvr, n, dA.data(), lda, dWr.data(),
                                             dWi.data(), dVL.data(), ldvl, dVR.data(), ldvr,
                                             dInfo.data()),
                              rocblas_status_not_implemented);

        if(argus.timing)
            rocsolver_bench_inform(inform_not_implemented);

        return;
    }
#endif

    // check invalid sizes
    bool invalid_size = (n < 0 || lda < n || bc < 0);
    if(invalid_size)
    {
        if(BATCHED)
            EXPECT_ROCBLAS_STATUS(rocsolver_geev(STRIDED, handle, jobvl, jobvr, n,
                                                 (T* const*)nullptr, lda, stA, (T*)nullptr, stWr,
                                                 (T*)nullptr, stWi, (T* const*)nullptr, ldvl, stVL,
                                                 (T* const*)nullptr, ldvr, stVR, (I*)nullptr, bc),
                                  rocblas_status_invalid_size);
        else
            EXPECT_ROCBLAS_STATUS(rocsolver_geev(STRIDED, handle, jobvl, jobvr, n, (T*)nullptr, lda,
                                                 stA, (T*)nullptr, stWr, (T*)nullptr, stWi,
                                                 (T*)nullptr, ldvl, stVL, (T*)nullptr, ldvr, stVR,
                                                 (I*)nullptr, bc),
                                  rocblas_status_invalid_size);

        if(argus.timing)
            rocsolver_bench_inform(inform_invalid_size);

        return;
    }

    // memory size query
    if(argus.mem_query)
    {
        CHECK_ROCBLAS_ERROR(rocblas_start_device_memory_size_query(handle));
        if(BATCHED)
            CHECK_ALLOC_QUERY(rocsolver_geev(STRIDED, handle, jobvl, jobvr, n, (T* const*)nullptr,
                                             lda, stA, (T*)nullptr, stWr, (T*)nullptr, stWi,
                                             (T* const*)nullptr, ldvl, stVL, (T* const*)nullptr,
                                             ldvr, stVR, (I*)nullptr, bc));
        else
            CHECK_ALLOC_QUERY(rocsolver_geev(STRIDED, handle, jobvl, jobvr, n, (T*)nullptr, lda,
                                             stA, (T*)nullptr, stWr, (T*)nullptr, stWi, (T*)nullptr,
                                             ldvl, stVL, (T*)nullptr, ldvr, stVR, (I*)nullptr, bc));
        size_t size;
        CHECK_ROCBLAS_ERROR(rocblas_stop_device_memory_size_query(handle, &size));
        rocsolver_bench_inform(inform_mem_query, size);
        return;
    }

    // determine sizes
    size_t size_A = size_t(lda) * n;
    size_t size_W = n;
    size_t size_VL = wantvl ? size_t(ldvl) * n : 1;
    size_t size_VR = wantvr ? size_t(ldvr) * n : 1;

    double max_errors[5] = {0, 0, 0, 0, 0}, gpu_time_used = 0, cpu_time_used = 0;

    // shared host allocations (eigenvalues, info -- always strided)
    host_strided_batch_vector<T> hWr(size_W, 1, size_W, bc);
    host_strided_batch_vector<T> hWi(size_W, 1, size_W, bc);
    host_strided_batch_vector<I> hInfo(1, 1, 1, bc);
    host_strided_batch_vector<I> hInfoRes(1, 1, 1, bc);

    // device allocations (eigenvalues, info -- always strided)
    device_strided_batch_vector<T> dWr(size_W, 1, stWr, bc);
    device_strided_batch_vector<T> dWi(size_W, 1, stWi, bc);
    device_strided_batch_vector<I> dInfo(1, 1, 1, bc);

    CHECK_HIP_ERROR(dWr.memcheck());
    CHECK_HIP_ERROR(dInfo.memcheck());

    if(BATCHED)
    {
        // host and device allocations for A, VL, VR as batch pointers
        host_batch_vector<T> hA(size_A, 1, bc);
        host_batch_vector<T> hVL(size_VL, 1, bc);
        host_batch_vector<T> hVR(size_VR, 1, bc);
        device_batch_vector<T> dA(size_A, 1, bc);
        device_batch_vector<T> dVL(size_VL, 1, bc);
        device_batch_vector<T> dVR(size_VR, 1, bc);
        if(size_A)
            CHECK_HIP_ERROR(dA.memcheck());

        // check quick return
        if(n == 0 || bc == 0)
        {
            EXPECT_ROCBLAS_STATUS(rocsolver_geev(STRIDED, handle, jobvl, jobvr, n, dA.data(), lda,
                                                 stA, dWr.data(), stWr, dWi.data(), stWi,
                                                 dVL.data(), ldvl, stVL, dVR.data(), ldvr, stVR,
                                                 dInfo.data(), bc),
                                  rocblas_status_success);

            if(argus.timing)
                rocsolver_bench_inform(inform_quick_return);

            return;
        }

        // check computations
        if(argus.unit_check || argus.norm_check)
            geev_getError<STRIDED, T, I>(handle, jobvl, jobvr, n, dA, lda, dWr, dWi, dVL, ldvl, dVR,
                                         ldvr, dInfo, bc, hA, hWr, hWi, hVL, hVR, hInfo, hInfoRes,
                                         max_errors);

        // collect performance data
        if(argus.timing && hot_calls > 0)
            geev_getPerfData<STRIDED, T, I>(handle, jobvl, jobvr, n, dA, lda, dWr, dWi, dVL, ldvl,
                                            dVR, ldvr, dInfo, bc, hA, &gpu_time_used,
                                            &cpu_time_used, hot_calls, argus.profile,
                                            argus.profile_kernels, argus.perf);
    }
    else
    {
        // host and device allocations for A, VL, VR as strided arrays
        host_strided_batch_vector<T> hA(size_A, 1, stA, bc);
        host_strided_batch_vector<T> hVL(size_VL, 1, stVL, bc);
        host_strided_batch_vector<T> hVR(size_VR, 1, stVR, bc);
        device_strided_batch_vector<T> dA(size_A, 1, stA, bc);
        device_strided_batch_vector<T> dVL(size_VL, 1, stVL, bc);
        device_strided_batch_vector<T> dVR(size_VR, 1, stVR, bc);
        if(size_A)
            CHECK_HIP_ERROR(dA.memcheck());

        // check quick return
        if(n == 0 || bc == 0)
        {
            EXPECT_ROCBLAS_STATUS(rocsolver_geev(STRIDED, handle, jobvl, jobvr, n, dA.data(), lda,
                                                 stA, dWr.data(), stWr, dWi.data(), stWi,
                                                 dVL.data(), ldvl, stVL, dVR.data(), ldvr, stVR,
                                                 dInfo.data(), bc),
                                  rocblas_status_success);

            if(argus.timing)
                rocsolver_bench_inform(inform_quick_return);

            return;
        }

        // check computations
        if(argus.unit_check || argus.norm_check)
            geev_getError<STRIDED, T, I>(handle, jobvl, jobvr, n, dA, lda, dWr, dWi, dVL, ldvl, dVR,
                                         ldvr, dInfo, bc, hA, hWr, hWi, hVL, hVR, hInfo, hInfoRes,
                                         max_errors);

        // collect performance data
        if(argus.timing && hot_calls > 0)
            geev_getPerfData<STRIDED, T, I>(handle, jobvl, jobvr, n, dA, lda, dWr, dWi, dVL, ldvl,
                                            dVR, ldvr, dInfo, bc, hA, &gpu_time_used,
                                            &cpu_time_used, hot_calls, argus.profile,
                                            argus.profile_kernels, argus.perf);
    }

    // validate results for rocsolver-test
    if(argus.unit_check)
    {
        ROCSOLVER_TEST_CHECK(T, max_errors[0], 5 * n); // eigenvalue forward error
        if(wantvr)
        {
            ROCSOLVER_TEST_CHECK(T, max_errors[1], 15); // right eigenvector backward residual
            ROCSOLVER_TEST_CHECK(T, max_errors[3], 15); // right eigenvector normalization
        }
        if(wantvl)
        {
            ROCSOLVER_TEST_CHECK(T, max_errors[2], 15); // left eigenvector backward residual
            ROCSOLVER_TEST_CHECK(T, max_errors[4], 15); // left eigenvector normalization
        }
    }

    // output results for rocsolver-bench
    if(argus.timing)
    {
        if(!argus.perf)
        {
            rocsolver_bench_header("Arguments:");
            rocsolver_bench_output("jobvl", "jobvr", "n", "lda");
            rocsolver_bench_output(jobvl, jobvr, n, lda);
            rocsolver_bench_header("Results:");
            if(argus.norm_check)
            {
                rocsolver_bench_output("cpu_time_us", "gpu_time_us", "eig_error", "right_resid",
                                       "left_resid", "right_norm", "left_norm");
                rocsolver_bench_output(cpu_time_used, gpu_time_used, max_errors[0], max_errors[1],
                                       max_errors[2], max_errors[3], max_errors[4]);
            }
            else
            {
                rocsolver_bench_output("cpu_time_us", "gpu_time_us");
                rocsolver_bench_output(cpu_time_used, gpu_time_used);
            }
            rocsolver_bench_endl();
        }
        else
        {
            if(argus.norm_check)
                rocsolver_bench_output(gpu_time_used, max_errors[0], max_errors[1], max_errors[2],
                                       max_errors[3], max_errors[4]);
            else
                rocsolver_bench_output(gpu_time_used);
        }
    }

    // ensure all arguments were consumed
    argus.validate_consumed();
}

#define EXTERN_TESTING_GEEV(...)                                              \
    extern template void testing_geev<false, false, __VA_ARGS__>(Arguments&); \
    extern template void testing_geev<false, true, __VA_ARGS__>(Arguments&);  \
    extern template void testing_geev<true, false, __VA_ARGS__>(Arguments&);
#define EXTERN_TESTING_GEEV_BAD_ARG(...)                                    \
    extern template void testing_geev_bad_arg<false, false, __VA_ARGS__>(); \
    extern template void testing_geev_bad_arg<false, true, __VA_ARGS__>();  \
    extern template void testing_geev_bad_arg<true, false, __VA_ARGS__>();

INSTANTIATE(EXTERN_TESTING_GEEV, FOREACH_SCALAR_TYPE, FOREACH_INT_TYPE, APPLY_STAMP)
INSTANTIATE(EXTERN_TESTING_GEEV_BAD_ARG, FOREACH_SCALAR_TYPE, FOREACH_INT_TYPE, APPLY_STAMP)
