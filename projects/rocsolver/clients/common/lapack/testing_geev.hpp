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

// ============================================================================
// Bad-argument tests
// ============================================================================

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
                       I* dinfo)
{
    const bool wantvl = (jobvl == rocblas_evect_original);
    const bool wantvr = (jobvr == rocblas_evect_original);

    // null handle
    EXPECT_ROCBLAS_STATUS(
        rocsolver_geev(nullptr, jobvl, jobvr, n, dA, lda, dWr, dWi, dVL, ldvl, dVR, ldvr, dinfo),
        rocblas_status_invalid_handle);

    // invalid jobvl/jobvr
    EXPECT_ROCBLAS_STATUS(rocsolver_geev(handle, rocblas_evect(0), jobvr, n, dA, lda, dWr, dWi, dVL,
                                         ldvl, dVR, ldvr, dinfo),
                          rocblas_status_invalid_value);
    EXPECT_ROCBLAS_STATUS(rocsolver_geev(handle, jobvl, rocblas_evect(0), n, dA, lda, dWr, dWi, dVL,
                                         ldvl, dVR, ldvr, dinfo),
                          rocblas_status_invalid_value);

    // invalid sizes
    EXPECT_ROCBLAS_STATUS(
        rocsolver_geev(handle, jobvl, jobvr, I(-1), dA, lda, dWr, dWi, dVL, ldvl, dVR, ldvr, dinfo),
        rocblas_status_invalid_size);
    EXPECT_ROCBLAS_STATUS(rocsolver_geev(handle, jobvl, jobvr, n, dA, I(n - 1), dWr, dWi, dVL, ldvl,
                                         dVR, ldvr, dinfo),
                          rocblas_status_invalid_size);
    if(wantvl && n > 1)
        EXPECT_ROCBLAS_STATUS(rocsolver_geev(handle, jobvl, jobvr, n, dA, lda, dWr, dWi, dVL,
                                             I(n - 1), dVR, ldvr, dinfo),
                              rocblas_status_invalid_size);
    if(wantvr && n > 1)
        EXPECT_ROCBLAS_STATUS(rocsolver_geev(handle, jobvl, jobvr, n, dA, lda, dWr, dWi, dVL, ldvl,
                                             dVR, I(n - 1), dinfo),
                              rocblas_status_invalid_size);

    // null pointers (n > 0)
    if(n > 0)
    {
        EXPECT_ROCBLAS_STATUS(rocsolver_geev(handle, jobvl, jobvr, n, (T*)nullptr, lda, dWr, dWi,
                                             dVL, ldvl, dVR, ldvr, dinfo),
                              rocblas_status_invalid_pointer);
        EXPECT_ROCBLAS_STATUS(rocsolver_geev(handle, jobvl, jobvr, n, dA, lda, (T*)nullptr, dWi,
                                             dVL, ldvl, dVR, ldvr, dinfo),
                              rocblas_status_invalid_pointer);
        if(!rocblas_is_complex<T>)
            EXPECT_ROCBLAS_STATUS(rocsolver_geev(handle, jobvl, jobvr, n, dA, lda, dWr, (T*)nullptr,
                                                 dVL, ldvl, dVR, ldvr, dinfo),
                                  rocblas_status_invalid_pointer);
        EXPECT_ROCBLAS_STATUS(rocsolver_geev(handle, jobvl, jobvr, n, dA, lda, dWr, dWi, dVL, ldvl,
                                             dVR, ldvr, (I*)nullptr),
                              rocblas_status_invalid_pointer);
    }

    // null VL/VR when eigenvectors requested
    if(wantvl && n > 0)
        EXPECT_ROCBLAS_STATUS(rocsolver_geev(handle, jobvl, jobvr, n, dA, lda, dWr, dWi,
                                             (T*)nullptr, ldvl, dVR, ldvr, dinfo),
                              rocblas_status_invalid_pointer);
    if(wantvr && n > 0)
        EXPECT_ROCBLAS_STATUS(rocsolver_geev(handle, jobvl, jobvr, n, dA, lda, dWr, dWi, dVL, ldvl,
                                             (T*)nullptr, ldvr, dinfo),
                              rocblas_status_invalid_pointer);

    // quick return: n=0 is valid
    EXPECT_ROCBLAS_STATUS(rocsolver_geev(handle, jobvl, jobvr, I(0), (T*)nullptr, lda, (T*)nullptr,
                                         (T*)nullptr, (T*)nullptr, ldvl, (T*)nullptr, ldvr, dinfo),
                          rocblas_status_success);
}

template <typename T, typename I = rocblas_int>
void testing_geev_bad_arg()
{
    rocblas_local_handle handle;
    I n = 2;
    I lda = 2, ldvl = 2, ldvr = 2;

#ifndef ROCSOLVER_ENABLE_GEEV
    if constexpr(std::is_same_v<I, int64_t>)
    {
        device_strided_batch_vector<T> dA(1, 1, 1, 1);
        device_strided_batch_vector<T> dWr(1, 1, 1, 1);
        device_strided_batch_vector<T> dWi(1, 1, 1, 1);
        device_strided_batch_vector<T> dVL(1, 1, 1, 1);
        device_strided_batch_vector<T> dVR(1, 1, 1, 1);
        device_strided_batch_vector<I> dinfo(1, 1, 1, 1);
        EXPECT_ROCBLAS_STATUS(rocsolver_geev(handle, rocblas_evect_none, rocblas_evect_none, n,
                                             dA.data(), lda, dWr.data(), dWi.data(), dVL.data(),
                                             ldvl, dVR.data(), ldvr, dInfo.data()),
                              rocblas_status_not_implemented);
        return;
    }
#endif

    device_strided_batch_vector<T> dA(n * lda, 1, n * lda, 1);
    device_strided_batch_vector<T> dWr(n, 1, n, 1);
    device_strided_batch_vector<T> dWi(n, 1, n, 1);
    device_strided_batch_vector<T> dVL(n * ldvl, 1, n * ldvl, 1);
    device_strided_batch_vector<T> dVR(n * ldvr, 1, n * ldvr, 1);
    device_strided_batch_vector<I> dInfo(1, 1, 1, 1);
    CHECK_HIP_ERROR(dA.memcheck());
    CHECK_HIP_ERROR(dWr.memcheck());
    CHECK_HIP_ERROR(dInfo.memcheck());

    // Test with N,N (no eigenvectors) -- covers size/pointer checks
    geev_checkBadArgs<T, I>(handle, rocblas_evect_none, rocblas_evect_none, n, dA.data(), lda,
                            dWr.data(), dWi.data(), dVL.data(), ldvl, dVR.data(), ldvr, dInfo.data());
    // Test with V,V -- additionally covers ldvl/ldvr invalid-size checks
    geev_checkBadArgs<T, I>(handle, rocblas_evect_original, rocblas_evect_original, n, dA.data(),
                            lda, dWr.data(), dWi.data(), dVL.data(), ldvl, dVR.data(), ldvr,
                            dInfo.data());
}

// ============================================================================
// Data initialization
// ============================================================================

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

// ============================================================================
// Error computation
// ============================================================================

// Build the nxn Lambda matrix for eigvec backward residual checks (column-major).
// right (left=false): A*VR   = VR*Lambda_R  -- quasi-diag with 2x2 [[wr,wi],[-wi,wr]] blocks
// left  (left=true):  A^T*VL = VL*Lambda_L  -- Lambda_L = Lambda_R^T
// complex T: diagonal; right: W[j], left: conj(W[j]).
template <typename T>
static void geev_build_lambda(rocblas_int n, const T* Wr, const T* Wi, T* Lambda, bool left)
{
    std::fill(Lambda, Lambda + size_t(n) * n, T(0));
    if constexpr(rocblas_is_complex<T>)
    {
        for(rocblas_int j = 0; j < n; j++)
            Lambda[j + size_t(n) * j] = left ? T(std::real(Wr[j]), -std::imag(Wr[j])) : Wr[j];
    }
    else
    {
        for(rocblas_int j = 0; j < n; j++)
        {
            Lambda[j + size_t(n) * j] = Wr[j];
            if(j < n - 1 && Wi[j] > T(0))
            {
                Lambda[(j + 1) + size_t(n) * j] = left ? T(Wi[j]) : T(-Wi[j]);
                Lambda[j + size_t(n) * (j + 1)] = left ? T(-Wi[j]) : T(Wi[j]);
                Lambda[(j + 1) + size_t(n) * (j + 1)] = Wr[j + 1];
            }
        }
    }
}

template <typename T, typename I, typename Td, typename Id, typename Th, typename Ih>
void geev_getError(const rocblas_handle handle,
                   const rocblas_evect jobvl,
                   const rocblas_evect jobvr,
                   const I n,
                   Td& dA,
                   const I lda,
                   Td& dWr,
                   Td& dWi,
                   Td& dVL,
                   const I ldvl,
                   Td& dVR,
                   const I ldvr,
                   Id& dInfo,
                   const rocblas_int bc,
                   Th& hA,
                   Th& hWr,
                   Th& hWi,
                   Th& hVL,
                   Th& hVR,
                   Ih& hInfo,
                   Ih& hInfoRes,
                   double max_errors[3])
{
    using S = decltype(std::real(T{}));

    const bool wantvl = (jobvl == rocblas_evect_original);
    const bool wantvr = (jobvr == rocblas_evect_original);
    const rocblas_int n_i = static_cast<rocblas_int>(n);
    const rocblas_int lda_i = static_cast<rocblas_int>(lda);
    const rocblas_int ldvr_i = static_cast<rocblas_int>(ldvr);
    const rocblas_int ldvl_i = static_cast<rocblas_int>(ldvl);

    // CPU reference buffers (eigenvalues only -- eigvec checks use GPU path)
    host_strided_batch_vector<T> hAcpy(size_t(lda) * n, 1, size_t(lda) * n, bc);
    host_strided_batch_vector<T> hWrC(n, 1, n, bc);
    host_strided_batch_vector<T> hWiC(n, 1, n, bc);

    // Device scratch for GPU backward residual computation
    const size_t sizeAcpy = (n_i > 0) ? size_t(lda_i) * n_i : 1;
    const size_t n2 = (n_i > 0) ? size_t(n_i) * n_i : 1;
    device_strided_batch_vector<T> dAcpy(sizeAcpy, 1, sizeAcpy, bc);
    device_strided_batch_vector<T> dLambda(n2, 1, n2, bc);
    device_strided_batch_vector<T> dR(n2, 1, n2, bc);
    device_strided_batch_vector<S> dnorm(1, 1, 1, 1);
    host_strided_batch_vector<S> hnorm(1, 1, 1, 1);

    // Initialize and upload data
    geev_initData<true, true, T>(handle, n, dA, lda, bc, hA);

    // Save original A before GPU call overwrites it
    for(rocblas_int b = 0; b < bc; b++)
        for(size_t k = 0; k < size_t(lda) * n; k++)
            hAcpy[b][k] = hA[b][k];

    // GPU execution
    CHECK_ROCBLAS_ERROR(rocsolver_geev(handle, jobvl, jobvr, n, dA.data(), lda, dWr.data(),
                                       dWi.data(), dVL.data(), ldvl, dVR.data(), ldvr, dInfo.data()));

    // Download GPU results
    CHECK_HIP_ERROR(hWr.transfer_from(dWr));
    if constexpr(!rocblas_is_complex<T>)
        CHECK_HIP_ERROR(hWi.transfer_from(dWi));
    if(wantvl)
        CHECK_HIP_ERROR(hVL.transfer_from(dVL));
    if(wantvr)
        CHECK_HIP_ERROR(hVR.transfer_from(dVR));
    CHECK_HIP_ERROR(hInfoRes.transfer_from(dInfo));

    // CPU LAPACK reference -- eigenvalues only, no eigenvectors needed
    const rocblas_int lwork = std::max(1, 3 * n_i) + 128;
    std::vector<T> work(lwork);
    std::vector<S> rwork(2 * n_i);

    for(rocblas_int b = 0; b < bc; b++)
    {
        std::vector<T> hAscratch(size_t(lda) * n_i);
        for(size_t k = 0; k < size_t(lda) * n_i; k++)
            hAscratch[k] = hAcpy[b][k];

        cpu_geev<T, S>(rocblas_evect_none, rocblas_evect_none, n_i, hAscratch.data(),
                       static_cast<rocblas_int>(lda), reinterpret_cast<S*>(hWrC[b]),
                       rocblas_is_complex<T> ? nullptr : reinterpret_cast<S*>(hWiC[b]), nullptr, 1,
                       nullptr, 1, work.data(), lwork, rwork.data(),
                       reinterpret_cast<rocblas_int*>(hInfo[b]));
    }

    // Check info
    max_errors[0] = max_errors[1] = max_errors[2] = 0;
    for(rocblas_int b = 0; b < bc; b++)
    {
        EXPECT_EQ(hInfo[b][0], hInfoRes[b][0]) << "where b = " << b;
        if(hInfo[b][0] != hInfoRes[b][0])
            max_errors[0] += 1;
    }

    // Host pointer mode so GEMM alpha/beta scalars are read from host memory
    CHECK_ROCBLAS_ERROR(rocblas_set_pointer_mode(handle, rocblas_pointer_mode_host));
    const T one = T(1), negone = T(-1), zero = T(0);

    for(rocblas_int b = 0; b < bc; b++)
    {
        if(hInfoRes[b][0] != 0)
            continue;

        // ----------------------------------------------------------------
        // Check 0: eigenvalue forward error (sort then norm_error)
        // ----------------------------------------------------------------
        // Use a complex type for both real and complex T so norm_error sees
        // the full (re, im) pair in a single element.
        using C = std::conditional_t<
            rocblas_is_complex<T>, T,
            std::conditional_t<std::is_same_v<S, float>, rocblas_float_complex, rocblas_double_complex>>;

        std::vector<C> gpuW(n_i), cpuW(n_i);
        for(rocblas_int j = 0; j < n_i; j++)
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

        max_errors[0]
            = rocblas_max_nan(max_errors[0], norm_error('F', n_i, 1, 1, cpuW.data(), gpuW.data()));

        // ----------------------------------------------------------------
        // GPU backward residual checks (GEEV output order, no sorting)
        // ----------------------------------------------------------------
        if((wantvr || wantvl) && n_i > 0)
        {
            // Upload original A to device scratch (synchronous, stream is idle)
            CHECK_HIP_ERROR(hipMemcpy(dAcpy[b], hAcpy[b], sizeof(T) * size_t(lda_i) * n_i,
                                      hipMemcpyHostToDevice));

            // ||A||_1 on GPU
            CHECK_ROCBLAS_ERROR(rocsolver_lange(handle, rocsolver_norm_type_one, n_i, n_i, dAcpy[b],
                                                lda_i, dnorm[0]));
            CHECK_HIP_ERROR(hnorm.transfer_from(dnorm));
            S Anorm = hnorm[0][0];

            // Check 1: right eigenvector residual ||A*VR - VR*Lambda_R||_F / (n * ||A||_1)
            if(wantvr)
            {
                std::vector<T> hLambda(n2, T(0));
                geev_build_lambda(n_i, hWr[b], hWi[b], hLambda.data(), /*left=*/false);
                CHECK_HIP_ERROR(
                    hipMemcpy(dLambda[b], hLambda.data(), sizeof(T) * n2, hipMemcpyHostToDevice));

                // R = A * VR
                CHECK_ROCBLAS_ERROR(rocsolver_gemm(
                    false, handle, rocblas_operation_none, rocblas_operation_none, n_i, n_i, n_i,
                    &one, dAcpy[b], lda_i, 0, dVR[b], ldvr_i, 0, &zero, dR[b], n_i, 0, 1));
                // R -= VR * Lambda_R
                CHECK_ROCBLAS_ERROR(rocsolver_gemm(
                    false, handle, rocblas_operation_none, rocblas_operation_none, n_i, n_i, n_i,
                    &negone, dVR[b], ldvr_i, 0, dLambda[b], n_i, 0, &one, dR[b], n_i, 0, 1));
                // ||R||_F
                CHECK_ROCBLAS_ERROR(rocsolver_lange(handle, rocsolver_norm_type_frobenius, n_i, n_i,
                                                    dR[b], n_i, dnorm[0]));
                CHECK_HIP_ERROR(hnorm.transfer_from(dnorm));
                double err = hnorm[0][0];
                if(n_i > 0)
                    err /= n_i;
                if(Anorm != S(0))
                    err /= Anorm;
                max_errors[1] = rocblas_max_nan(max_errors[1], err);
            }

            // Check 2: left eigenvector residual ||A^(T/H)*VL - VL*Lambda_L||_F / (n * ||A||_1)
            if(wantvl)
            {
                std::vector<T> hLambda(n2, T(0));
                geev_build_lambda(n_i, hWr[b], hWi[b], hLambda.data(), /*left=*/true);
                CHECK_HIP_ERROR(
                    hipMemcpy(dLambda[b], hLambda.data(), sizeof(T) * n2, hipMemcpyHostToDevice));

                rocblas_operation opA = rocblas_is_complex<T> ? rocblas_operation_conjugate_transpose
                                                              : rocblas_operation_transpose;

                // R = A^(T/H) * VL
                CHECK_ROCBLAS_ERROR(rocsolver_gemm(false, handle, opA, rocblas_operation_none, n_i,
                                                   n_i, n_i, &one, dAcpy[b], lda_i, 0, dVL[b],
                                                   ldvl_i, 0, &zero, dR[b], n_i, 0, 1));
                // R -= VL * Lambda_L
                CHECK_ROCBLAS_ERROR(rocsolver_gemm(
                    false, handle, rocblas_operation_none, rocblas_operation_none, n_i, n_i, n_i,
                    &negone, dVL[b], ldvl_i, 0, dLambda[b], n_i, 0, &one, dR[b], n_i, 0, 1));
                // ||R||_F
                CHECK_ROCBLAS_ERROR(rocsolver_lange(handle, rocsolver_norm_type_frobenius, n_i, n_i,
                                                    dR[b], n_i, dnorm[0]));
                CHECK_HIP_ERROR(hnorm.transfer_from(dnorm));
                double err = hnorm[0][0];
                if(n_i > 0)
                    err /= n_i;
                if(Anorm != S(0))
                    err /= Anorm;
                max_errors[2] = rocblas_max_nan(max_errors[2], err);
            }
        }
    }
}

// ============================================================================
// Performance measurement
// ============================================================================

template <typename T, typename I, typename Td, typename Id, typename Th>
void geev_getPerfData(const rocblas_handle handle,
                      const rocblas_evect jobvl,
                      const rocblas_evect jobvr,
                      const I n,
                      Td& dA,
                      const I lda,
                      Td& dWr,
                      Td& dWi,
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

    const rocblas_int n_i = static_cast<rocblas_int>(n);
    const rocblas_int lwork = std::max(1, 3 * n_i + n_i) + 128;
    std::vector<T> work(lwork);
    std::vector<S> rwork(2 * n_i);

    if(!perf)
    {
        geev_initData<true, false, T>(handle, n, dA, lda, bc, hA);

        std::vector<T> hWr_cpu(n_i), hWi_cpu(n_i);
        rocblas_int info_cpu = 0;
        *cpu_time_used = get_time_us_no_sync();
        for(rocblas_int b = 0; b < bc; b++)
            cpu_geev<T, S>(jobvl, jobvr, n_i, hA[b], static_cast<rocblas_int>(lda),
                           reinterpret_cast<S*>(hWr_cpu.data()),
                           rocblas_is_complex<T> ? nullptr : reinterpret_cast<S*>(hWi_cpu.data()),
                           nullptr, 1, nullptr, 1, work.data(), lwork, rwork.data(), &info_cpu);
        *cpu_time_used = get_time_us_no_sync() - *cpu_time_used;
    }

    geev_initData<true, false, T>(handle, n, dA, lda, bc, hA);

    // cold calls
    for(int iter = 0; iter < 2; iter++)
    {
        geev_initData<false, true, T>(handle, n, dA, lda, bc, hA);
        CHECK_ROCBLAS_ERROR(rocsolver_geev(handle, jobvl, jobvr, n, dA.data(), lda, dWr.data(),
                                           dWi.data(), dVL.data(), ldvl, dVR.data(), ldvr,
                                           dInfo.data()));
    }

    // hot calls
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
        rocsolver_geev(handle, jobvl, jobvr, n, dA.data(), lda, dWr.data(), dWi.data(), dVL.data(),
                       ldvl, dVR.data(), ldvr, dInfo.data());
        timer.end(stream);
    }
    *gpu_time_used = timer.get_combined();
}

// ============================================================================
// Main test function
// ============================================================================

template <typename T, typename I = rocblas_int>
void testing_geev(Arguments& argus)
{
    using S = decltype(std::real(T{}));

    rocblas_local_handle handle;

    rocblas_evect jobvl = char2rocblas_evect(argus.get<char>("jobvl"));
    rocblas_evect jobvr = char2rocblas_evect(argus.get<char>("jobvr"));
    I n = argus.get<rocblas_int>("n");
    I lda = argus.get<rocblas_int>("lda");

    const bool wantvl = (jobvl == rocblas_evect_original);
    const bool wantvr = (jobvr == rocblas_evect_original);
    I ldvl = wantvl ? std::max(I(1), n) : I(1);
    I ldvr = wantvr ? std::max(I(1), n) : I(1);

    rocblas_int bc = 1; // non-batched prototype
    rocblas_int hot_calls = argus.iters;

    // check feature flag
#ifndef ROCSOLVER_ENABLE_GEEV
    if constexpr(std::is_same_v<I, int64_t>)
    {
        device_strided_batch_vector<T> dA(1, 1, 1, 1);
        device_strided_batch_vector<T> dWr(1, 1, 1, 1);
        device_strided_batch_vector<T> dWi(1, 1, 1, 1);
        device_strided_batch_vector<T> dVL(1, 1, 1, 1);
        device_strided_batch_vector<T> dVR(1, 1, 1, 1);
        device_strided_batch_vector<I> dinfo(1, 1, 1, 1);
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
    bool invalid_size = (n < 0 || lda < n);
    if(invalid_size)
    {
        EXPECT_ROCBLAS_STATUS(rocsolver_geev(handle, jobvl, jobvr, n, (T*)nullptr, lda, (T*)nullptr,
                                             (T*)nullptr, (T*)nullptr, ldvl, (T*)nullptr, ldvr,
                                             (I*)nullptr),
                              rocblas_status_invalid_size);

        if(argus.timing)
            rocsolver_bench_inform(inform_invalid_size);

        return;
    }

    // memory size query
    if(argus.mem_query)
    {
        CHECK_ROCBLAS_ERROR(rocblas_start_device_memory_size_query(handle));
        CHECK_ALLOC_QUERY(rocsolver_geev(handle, jobvl, jobvr, n, (T*)nullptr, lda, (T*)nullptr,
                                         (T*)nullptr, (T*)nullptr, ldvl, (T*)nullptr, ldvr,
                                         (I*)nullptr));
        size_t size;
        CHECK_ROCBLAS_ERROR(rocblas_stop_device_memory_size_query(handle, &size));
        rocsolver_bench_inform(inform_mem_query, size);
        return;
    }

    // sizes
    size_t size_A = size_t(lda) * n;
    size_t size_W = n;
    size_t size_VL = wantvl ? size_t(ldvl) * n : 1;
    size_t size_VR = wantvr ? size_t(ldvr) * n : 1;
    size_t size_res = (argus.unit_check || argus.norm_check) ? std::max(size_VL, size_VR) : 0;

    double max_errors[3] = {0, 0, 0}, gpu_time_used = 0, cpu_time_used = 0;

    // memory allocations
    host_strided_batch_vector<T> hA(size_A, 1, size_A, bc);
    host_strided_batch_vector<T> hWr(size_W, 1, size_W, bc);
    host_strided_batch_vector<T> hWi(size_W, 1, size_W, bc);
    host_strided_batch_vector<T> hVL(size_VL, 1, size_VL, bc);
    host_strided_batch_vector<T> hVR(size_VR, 1, size_VR, bc);
    host_strided_batch_vector<I> hInfo(1, 1, 1, bc);
    host_strided_batch_vector<I> hInfoRes(1, 1, 1, bc);

    device_strided_batch_vector<T> dA(size_A, 1, size_A, bc);
    device_strided_batch_vector<T> dWr(size_W, 1, size_W, bc);
    device_strided_batch_vector<T> dWi(size_W, 1, size_W, bc);
    device_strided_batch_vector<T> dVL(size_VL, 1, size_VL, bc);
    device_strided_batch_vector<T> dVR(size_VR, 1, size_VR, bc);
    device_strided_batch_vector<I> dInfo(1, 1, 1, bc);

    if(size_A)
        CHECK_HIP_ERROR(dA.memcheck());
    CHECK_HIP_ERROR(dWr.memcheck());
    CHECK_HIP_ERROR(dInfo.memcheck());

    // quick return check
    if(n == 0)
    {
        EXPECT_ROCBLAS_STATUS(rocsolver_geev(handle, jobvl, jobvr, n, dA.data(), lda, dWr.data(),
                                             dWi.data(), dVL.data(), ldvl, dVR.data(), ldvr,
                                             dInfo.data()),
                              rocblas_status_success);

        if(argus.timing)
            rocsolver_bench_inform(inform_quick_return);

        return;
    }

    // correctness checks
    if(argus.unit_check || argus.norm_check)
        geev_getError<T, I>(handle, jobvl, jobvr, n, dA, lda, dWr, dWi, dVL, ldvl, dVR, ldvr, dInfo,
                            bc, hA, hWr, hWi, hVL, hVR, hInfo, hInfoRes, max_errors);

    // performance
    if(argus.timing && hot_calls > 0)
        geev_getPerfData<T, I>(handle, jobvl, jobvr, n, dA, lda, dWr, dWi, dVL, ldvl, dVR, ldvr,
                               dInfo, bc, hA, &gpu_time_used, &cpu_time_used, hot_calls,
                               argus.profile, argus.profile_kernels, argus.perf);

    // validate results for rocsolver-test
    if(argus.unit_check)
    {
        ROCSOLVER_TEST_CHECK(T, max_errors[0], 5 * n); // eigenvalue forward error
        if(wantvr)
            ROCSOLVER_TEST_CHECK(T, max_errors[1], 15); // right eigenvector residual
        if(wantvl)
            ROCSOLVER_TEST_CHECK(T, max_errors[2], 15); // left eigenvector residual
    }

    // bench output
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
                                       "left_resid");
                rocsolver_bench_output(cpu_time_used, gpu_time_used, max_errors[0], max_errors[1],
                                       max_errors[2]);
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
                rocsolver_bench_output(gpu_time_used, max_errors[0], max_errors[1], max_errors[2]);
            else
                rocsolver_bench_output(gpu_time_used);
        }
    }

    argus.validate_consumed();
}

#define EXTERN_TESTING_GEEV(...) extern template void testing_geev<__VA_ARGS__>(Arguments&);
#define EXTERN_TESTING_GEEV_BAD_ARG(...) extern template void testing_geev_bad_arg<__VA_ARGS__>();

INSTANTIATE(EXTERN_TESTING_GEEV, FOREACH_SCALAR_TYPE, FOREACH_INT_TYPE, APPLY_STAMP)
INSTANTIATE(EXTERN_TESTING_GEEV_BAD_ARG, FOREACH_SCALAR_TYPE, FOREACH_INT_TYPE, APPLY_STAMP)
