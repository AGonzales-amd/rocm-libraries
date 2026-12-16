/************************************************************************
 * Derived from the BSD3-licensed
 * LAPACK routine (version 3.7.0) --
 *     Univ. of Tennessee, Univ. of California Berkeley,
 *     Univ. of Colorado Denver and NAG Ltd..
 *     December 2016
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

/*
 * Prototype GEEV: computes eigenvalues and optionally eigenvectors of a
 * general real or complex matrix.
 *
 * Pipeline: GEBAL -> GEHRD -> ORGHR/UNGHR -> HSEQR -> TREVC -> GEBAK
 *
 * GPU path: GEHRD, ORGHR/UNGHR (available in rocsolver)
 * CPU path: GEBAL, HSEQR, TREVC, GEBAK (delegated to LAPACK)
 *
 * Data transfers:
 *   D2H: A (before GEBAL)
 *   H2D: balanced A (before GEHRD)
 *   D2H: A=H (Hessenberg), Z=Q (after GEHRD+ORGHR)
 *   H2D: eigenvalues, eigenvectors (final upload)
 *
 * Limitation: non-batched only (prototype).
 */

#pragma once

#include "auxiliary/rocauxiliary_orghr_unghr.hpp"
#include "rocblas.hpp"
#include "roclapack_gehrd.hpp"
#include "rocsolver/rocsolver.h"
#include "rocsolver_workspace_helper.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <vector>

// ============================================================================
// Fortran LAPACK declarations for missing routines
// ============================================================================
#ifdef __cplusplus
extern "C" {
#endif

// GEBAL: balance a general matrix
void sgebal_(char* job, int* n, float* A, int* lda, int* ilo, int* ihi, float* scale, int* info);
void dgebal_(char* job, int* n, double* A, int* lda, int* ilo, int* ihi, double* scale, int* info);
void cgebal_(char* job,
             int* n,
             rocblas_float_complex* A,
             int* lda,
             int* ilo,
             int* ihi,
             float* scale,
             int* info);
void zgebal_(char* job,
             int* n,
             rocblas_double_complex* A,
             int* lda,
             int* ilo,
             int* ihi,
             double* scale,
             int* info);

// HSEQR: QR iteration to compute Schur form and eigenvalues
void shseqr_(char* job,
             char* compz,
             int* n,
             int* ilo,
             int* ihi,
             float* H,
             int* ldh,
             float* wr,
             float* wi,
             float* Z,
             int* ldz,
             float* work,
             int* lwork,
             int* info);
void dhseqr_(char* job,
             char* compz,
             int* n,
             int* ilo,
             int* ihi,
             double* H,
             int* ldh,
             double* wr,
             double* wi,
             double* Z,
             int* ldz,
             double* work,
             int* lwork,
             int* info);
void chseqr_(char* job,
             char* compz,
             int* n,
             int* ilo,
             int* ihi,
             rocblas_float_complex* H,
             int* ldh,
             rocblas_float_complex* W,
             rocblas_float_complex* Z,
             int* ldz,
             rocblas_float_complex* work,
             int* lwork,
             int* info);
void zhseqr_(char* job,
             char* compz,
             int* n,
             int* ilo,
             int* ihi,
             rocblas_double_complex* H,
             int* ldh,
             rocblas_double_complex* W,
             rocblas_double_complex* Z,
             int* ldz,
             rocblas_double_complex* work,
             int* lwork,
             int* info);

// TREVC: compute eigenvectors of an upper triangular/quasi-triangular matrix
void strevc_(char* side,
             char* howmny,
             int* select,
             int* n,
             float* T,
             int* ldt,
             float* VL,
             int* ldvl,
             float* VR,
             int* ldvr,
             int* mm,
             int* m,
             float* work,
             int* info);
void dtrevc_(char* side,
             char* howmny,
             int* select,
             int* n,
             double* T,
             int* ldt,
             double* VL,
             int* ldvl,
             double* VR,
             int* ldvr,
             int* mm,
             int* m,
             double* work,
             int* info);
void ctrevc_(char* side,
             char* howmny,
             int* select,
             int* n,
             rocblas_float_complex* T,
             int* ldt,
             rocblas_float_complex* VL,
             int* ldvl,
             rocblas_float_complex* VR,
             int* ldvr,
             int* mm,
             int* m,
             rocblas_float_complex* work,
             float* rwork,
             int* info);
void ztrevc_(char* side,
             char* howmny,
             int* select,
             int* n,
             rocblas_double_complex* T,
             int* ldt,
             rocblas_double_complex* VL,
             int* ldvl,
             rocblas_double_complex* VR,
             int* ldvr,
             int* mm,
             int* m,
             rocblas_double_complex* work,
             double* rwork,
             int* info);

// GEBAK: back-transform eigenvectors using GEBAL scaling/permutations
void sgebak_(char* job,
             char* side,
             int* n,
             int* ilo,
             int* ihi,
             float* scale,
             int* m,
             float* V,
             int* ldv,
             int* info);
void dgebak_(char* job,
             char* side,
             int* n,
             int* ilo,
             int* ihi,
             double* scale,
             int* m,
             double* V,
             int* ldv,
             int* info);
void cgebak_(char* job,
             char* side,
             int* n,
             int* ilo,
             int* ihi,
             float* scale,
             int* m,
             rocblas_float_complex* V,
             int* ldv,
             int* info);
void zgebak_(char* job,
             char* side,
             int* n,
             int* ilo,
             int* ihi,
             double* scale,
             int* m,
             rocblas_double_complex* V,
             int* ldv,
             int* info);

#ifdef __cplusplus
} // extern "C"
#endif

ROCSOLVER_BEGIN_NAMESPACE

// ============================================================================
// Host LAPACK call wrappers (type-dispatched)
// ============================================================================

namespace geev_lapack_wrappers
{
// GEBAL
template <typename T, typename S = decltype(std::real(T{}))>
inline void call_gebal(int n, T* A, int lda, int& ilo, int& ihi, S* scale, int& info)
{
    char job = 'B';
    if constexpr(std::is_same_v<T, float>)
        sgebal_(&job, &n, A, &lda, &ilo, &ihi, scale, &info);
    else if constexpr(std::is_same_v<T, double>)
        dgebal_(&job, &n, A, &lda, &ilo, &ihi, scale, &info);
    else if constexpr(std::is_same_v<T, rocblas_float_complex>)
        cgebal_(&job, &n, A, &lda, &ilo, &ihi, scale, &info);
    else
        zgebal_(&job, &n, A, &lda, &ilo, &ihi, scale, &info);
}

// HSEQR -- Wi is used by real types (separate wr/wi); complex types use only Wr (single W array)
template <typename T, typename S = decltype(std::real(T{}))>
inline void call_hseqr(char job,
                       char compz,
                       int n,
                       int ilo,
                       int ihi,
                       T* H,
                       int ldh,
                       T* Wr,
                       S* Wi,
                       T* Z,
                       int ldz,
                       T* work,
                       int lwork,
                       int& info)
{
    if constexpr(std::is_same_v<T, float>)
        shseqr_(&job, &compz, &n, &ilo, &ihi, H, &ldh, Wr, Wi, Z, &ldz, work, &lwork, &info);
    else if constexpr(std::is_same_v<T, double>)
        dhseqr_(&job, &compz, &n, &ilo, &ihi, H, &ldh, Wr, Wi, Z, &ldz, work, &lwork, &info);
    else if constexpr(std::is_same_v<T, rocblas_float_complex>)
        chseqr_(&job, &compz, &n, &ilo, &ihi, H, &ldh, Wr, Z, &ldz, work, &lwork, &info);
    else
        zhseqr_(&job, &compz, &n, &ilo, &ihi, H, &ldh, Wr, Z, &ldz, work, &lwork, &info);
}

// TREVC -- rwork is used by complex types; real types do not pass it to Fortran
template <typename T, typename S = decltype(std::real(T{}))>
inline void call_trevc(char side,
                       int n,
                       T* Tmat,
                       int ldt,
                       T* VL,
                       int ldvl,
                       T* VR,
                       int ldvr,
                       int mm,
                       int& m,
                       T* work,
                       S* rwork,
                       int& info)
{
    char howmny = 'B';
    if constexpr(std::is_same_v<T, float>)
        strevc_(&side, &howmny, nullptr, &n, Tmat, &ldt, VL, &ldvl, VR, &ldvr, &mm, &m, work, &info);
    else if constexpr(std::is_same_v<T, double>)
        dtrevc_(&side, &howmny, nullptr, &n, Tmat, &ldt, VL, &ldvl, VR, &ldvr, &mm, &m, work, &info);
    else if constexpr(std::is_same_v<T, rocblas_float_complex>)
        ctrevc_(&side, &howmny, nullptr, &n, Tmat, &ldt, VL, &ldvl, VR, &ldvr, &mm, &m, work, rwork,
                &info);
    else
        ztrevc_(&side, &howmny, nullptr, &n, Tmat, &ldt, VL, &ldvl, VR, &ldvr, &mm, &m, work, rwork,
                &info);
}

// GEBAK -- scale is always S* (real type); for real T, S == T
template <typename T, typename S = decltype(std::real(T{}))>
inline void call_gebak(char side, int n, int ilo, int ihi, S* scale, int m, T* V, int ldv, int& info)
{
    char job = 'B';
    if constexpr(std::is_same_v<T, float>)
        sgebak_(&job, &side, &n, &ilo, &ihi, scale, &m, V, &ldv, &info);
    else if constexpr(std::is_same_v<T, double>)
        dgebak_(&job, &side, &n, &ilo, &ihi, scale, &m, V, &ldv, &info);
    else if constexpr(std::is_same_v<T, rocblas_float_complex>)
        cgebak_(&job, &side, &n, &ilo, &ihi, scale, &m, V, &ldv, &info);
    else
        zgebak_(&job, &side, &n, &ilo, &ihi, scale, &m, V, &ldv, &info);
}

} // namespace geev_lapack_wrappers

// ============================================================================
// GPU kernel: normalize complex eigenvectors
// blockIdx.x = column j within one eigenvector matrix.
// blockIdx.y = batch index bid; matrix bid starts at V + bid * stride.
// Steps per column:
//   1. Scale to unit Euclidean norm.
//   2. Find the index k of the largest-magnitude element.
//   3. Apply phase conj(V[k,j])/|V[k,j]| so V[k,j] becomes real+positive.
// Only called for complex T (rocblas_float_complex / rocblas_double_complex).
// ============================================================================

template <int MAX_THDS, typename T, typename S>
ROCSOLVER_KERNEL void __launch_bounds__(MAX_THDS)
    geev_normalize_eigvecs_kernel(const int n,
                                  T* __restrict__ V,
                                  const int ldv,
                                  const rocblas_stride stride)
{
    const int j = blockIdx.x;
    const int bid = blockIdx.y;
    const int tid = threadIdx.x;

    T* Vb = V + bid * stride;

    // Shared memory layout:
    //   snrm   [MAX_THDS/32]: partial 1-norm sums, one per warp
    //   smx    [MAX_THDS]:    per-thread local max |V[i,j]|^2 (for phase rotation)
    //   sidx   [MAX_THDS]:    per-thread index of that local max
    //   sscl   [1]:           1 / 1-norm broadcast
    //   sk     [1]:           global argmax index broadcast
    //   sphase [1]:           phase factor broadcast
    extern __shared__ double lmem[];
    S* snrm = reinterpret_cast<S*>(lmem);
    S* smx = snrm + (MAX_THDS / 32);
    int* sidx = reinterpret_cast<int*>(smx + MAX_THDS);
    S* sscl = reinterpret_cast<S*>(sidx + MAX_THDS);
    int* sk = reinterpret_cast<int*>(sscl + 1);
    T* sphase = reinterpret_cast<T*>(sk + 1);

    // ---- step 1: compute 1-norm = sum_i |V[i,j]| (complex magnitude) ----
    S norm1 = S(0);
    for(int i = tid; i < n; i += MAX_THDS)
    {
        S re = std::real(Vb[i + (size_t)j * ldv]);
        S im = std::imag(Vb[i + (size_t)j * ldv]);
        norm1 += sqrt(re * re + im * im);
    }
    reduce_wave_sum(norm1);
    if(tid % warpSize == 0)
        snrm[tid / warpSize] = norm1;
    __syncthreads();

    if(tid == 0)
    {
        S tot = snrm[0];
        for(int r = 1; r < MAX_THDS / warpSize; r++)
            tot += snrm[r];
        sscl[0] = tot > S(0) ? S(1) / tot : S(0);
    }
    __syncthreads();

    // ---- step 2: scale to 1-norm = 1 ----
    const S scl = sscl[0];
    for(int i = tid; i < n; i += MAX_THDS)
        Vb[i + (size_t)j * ldv] *= T(scl);
    __syncthreads();

    // ---- step 3: find argmax |V[i,j]|^2 (after scaling) ----
    S lmax = S(0);
    int lk = 0;
    for(int i = tid; i < n; i += MAX_THDS)
    {
        S re = std::real(Vb[i + (size_t)j * ldv]);
        S im = std::imag(Vb[i + (size_t)j * ldv]);
        S m2 = re * re + im * im;
        if(m2 > lmax)
        {
            lmax = m2;
            lk = i;
        }
    }
    smx[tid] = lmax;
    sidx[tid] = lk;
    __syncthreads();

    if(tid == 0)
    {
        S gmax = S(0);
        int gk = 0;
        for(int r = 0; r < MAX_THDS; r++)
        {
            if(smx[r] > gmax)
            {
                gmax = smx[r];
                gk = sidx[r];
            }
        }
        sk[0] = gk;
        T vk = Vb[gk + (size_t)j * ldv];
        S mag = sqrt(gmax);
        sphase[0] = mag > S(0) ? conj(vk) / T(mag) : T{S(1), S(0)};
    }
    __syncthreads();

    // ---- step 4: phase-rotate so dominant entry is real+positive (preserves 1-norm) ----
    const T phase = sphase[0];
    const int k = sk[0];
    for(int i = tid; i < n; i += MAX_THDS)
    {
        T v = Vb[i + (size_t)j * ldv] * phase;
        if(i == k)
            v = T{std::real(v), S(0)};
        Vb[i + (size_t)j * ldv] = v;
    }
}

// ============================================================================
// GPU kernel: normalize real eigenvectors (float/double)
// blockIdx.x = eigenvalue index i, blockIdx.y = batch index bid.
// wi[i] tells us which case applies:
//   wi[i] == 0: real eigenvalue -> scale column i to 1-norm = 1.
//   wi[i]  > 0: first of a conjugate pair -> scale both columns i and i+1
//               by 1/max(sum|col_i|, sum|col_{i+1}|) so that the larger
//               column has 1-norm = 1 and the two are consistently scaled.
//   wi[i]  < 0: second of a conjugate pair -> skip (handled with i-1).
// Only called for real T (float, double).
// ============================================================================

template <int MAX_THDS, typename T>
ROCSOLVER_KERNEL void __launch_bounds__(MAX_THDS)
    geev_normalize_real_eigvecs_kernel(const int n,
                                       T* __restrict__ V,
                                       const int ldv,
                                       const rocblas_stride stride,
                                       const T* __restrict__ wi,
                                       const rocblas_stride strideWi)
{
    const int i = blockIdx.x;
    const int bid = blockIdx.y;
    const int tid = threadIdx.x;

    T wii = wi[i + bid * strideWi];
    if(wii < T(0))
        return;

    T* Vb = V + bid * stride;

    // Shared memory layout:
    //   snrm [MAX_THDS/32]: partial norm? sums, one per warp
    //   smx  [MAX_THDS]:    per-thread local max mod? (used for complex pair)
    //   sidx [MAX_THDS]:    per-thread argmax index
    //   sscl [1]:           broadcast 1/norm
    //   sk   [1]:           broadcast argmax index
    //   scs  [1]:           broadcast Givens cs
    //   ssn  [1]:           broadcast Givens sn
    extern __shared__ double lmem[];
    T* snrm = reinterpret_cast<T*>(lmem);
    T* smx = snrm + (MAX_THDS / 32);
    int* sidx = reinterpret_cast<int*>(smx + MAX_THDS);
    T* sscl = reinterpret_cast<T*>(sidx + MAX_THDS);
    int* sk = reinterpret_cast<int*>(sscl + 1);
    T* scs = reinterpret_cast<T*>(sk + 1);
    T* ssn = reinterpret_cast<T*>(scs + 1);

    if(wii == T(0))
    {
        // ---- real eigenvalue: scale column i to 1-norm = 1 ----
        T lsum = T(0);
        for(int k = tid; k < n; k += MAX_THDS)
        {
            T v = Vb[k + (size_t)i * ldv];
            lsum += (v < T(0)) ? -v : v;
        }
        reduce_wave_sum(lsum);
        if(tid % warpSize == 0)
            snrm[tid / warpSize] = lsum;
        __syncthreads();

        if(tid == 0)
        {
            T tot = snrm[0];
            for(int r = 1; r < MAX_THDS / warpSize; r++)
                tot += snrm[r];
            sscl[0] = tot > T(0) ? T(1) / tot : T(0);
        }
        __syncthreads();

        T scl = sscl[0];
        for(int k = tid; k < n; k += MAX_THDS)
            Vb[k + (size_t)i * ldv] *= scl;
    }
    else
    {
        // ---- complex conjugate pair: scale both columns by 1/max(sum|col_i|, sum|col_{i+1}|)
        //      so the larger column has 1-norm = 1 and the pair is consistently scaled. ----
        T lsum_re = T(0), lsum_im = T(0);
        for(int k = tid; k < n; k += MAX_THDS)
        {
            T vi = Vb[k + (size_t)i * ldv];
            T vi1 = Vb[k + (size_t)(i + 1) * ldv];
            lsum_re += (vi < T(0)) ? -vi : vi;
            lsum_im += (vi1 < T(0)) ? -vi1 : vi1;
        }
        reduce_wave_sum(lsum_re);
        reduce_wave_sum(lsum_im);
        if(tid % warpSize == 0)
        {
            snrm[tid / warpSize] = lsum_re;
            smx[tid / warpSize] = lsum_im;
        }
        __syncthreads();

        if(tid == 0)
        {
            T tot_re = snrm[0], tot_im = smx[0];
            for(int r = 1; r < MAX_THDS / warpSize; r++)
            {
                tot_re += snrm[r];
                tot_im += smx[r];
            }
            T mx = (tot_re > tot_im) ? tot_re : tot_im;
            sscl[0] = mx > T(0) ? T(1) / mx : T(0);
        }
        __syncthreads();

        T scl = sscl[0];
        for(int k = tid; k < n; k += MAX_THDS)
        {
            Vb[k + (size_t)i * ldv] *= scl;
            Vb[k + (size_t)(i + 1) * ldv] *= scl;
        }
    }
}

// Host launcher for real eigenvector normalization.
template <typename T>
void geev_normalize_real_eigvecs(rocblas_handle handle,
                                 int n,
                                 T* V,
                                 int ldv,
                                 rocblas_stride stride,
                                 int batch_count,
                                 const T* wi,
                                 rocblas_stride strideWi)
{
    if(n == 0 || batch_count == 0)
        return;

    hipStream_t stream;
    rocblas_get_stream(handle, &stream);

    constexpr int MAX_THDS = BS1;
    const size_t lmem_sz = sizeof(T) * (MAX_THDS / 32) // snrm
        + sizeof(T) * MAX_THDS // smx
        + sizeof(int) * MAX_THDS // sidx
        + sizeof(T) // sscl
        + sizeof(int) // sk
        + sizeof(T) // scs
        + sizeof(T); // ssn

    ROCSOLVER_LAUNCH_KERNEL((geev_normalize_real_eigvecs_kernel<MAX_THDS, T>),
                            dim3(n, batch_count, 1), dim3(MAX_THDS, 1, 1), lmem_sz, stream, n, V,
                            ldv, stride, wi, strideWi);
}

// Host launcher: normalize all n columns of a strided-batched complex device matrix V.
template <typename T>
void geev_normalize_eigvecs(rocblas_handle handle,
                            int n,
                            T* V,
                            int ldv,
                            rocblas_stride stride,
                            int batch_count)
{
    if(n == 0 || batch_count == 0)
        return;

    using S = decltype(std::real(T{}));

    hipStream_t stream;
    rocblas_get_stream(handle, &stream);

    constexpr int MAX_THDS = BS1;
    const size_t lmem_sz = sizeof(S) * (MAX_THDS / 32) // snrm
        + sizeof(S) * MAX_THDS // smx
        + sizeof(int) * MAX_THDS // sidx
        + sizeof(S) // sscl
        + sizeof(int) // sk
        + sizeof(T); // sphase

    ROCSOLVER_LAUNCH_KERNEL((geev_normalize_eigvecs_kernel<MAX_THDS, T, S>), dim3(n, batch_count, 1),
                            dim3(MAX_THDS, 1, 1), lmem_sz, stream, n, V, ldv, stride);
}

// ============================================================================
// Argument checking
// ============================================================================

template <typename T, typename W, typename Wr, typename I>
rocblas_status rocsolver_geev_argCheck(rocblas_handle handle,
                                       const rocblas_evect jobvl,
                                       const rocblas_evect jobvr,
                                       const I n,
                                       W A,
                                       const I lda,
                                       Wr wr,
                                       Wr wi,
                                       W VL,
                                       const I ldvl,
                                       W VR,
                                       const I ldvr,
                                       I* info,
                                       const I batch_count = 1)
{
    const bool wantvl = (jobvl == rocblas_evect_original);
    const bool wantvr = (jobvr == rocblas_evect_original);

    if(jobvl != rocblas_evect_none && jobvl != rocblas_evect_original)
        return rocblas_status_invalid_value;
    if(jobvr != rocblas_evect_none && jobvr != rocblas_evect_original)
        return rocblas_status_invalid_value;

    if(n < 0 || lda < n || batch_count < 0)
        return rocblas_status_invalid_size;
    if(wantvl && ldvl < n)
        return rocblas_status_invalid_size;
    if(wantvr && ldvr < n)
        return rocblas_status_invalid_size;

    if(rocblas_is_device_memory_size_query(handle))
        return rocblas_status_continue;

    if((n && !A) || (n && !wr) || (n && !rocblas_is_complex<T> && !wi) || (batch_count && !info))
        return rocblas_status_invalid_pointer;
    if(wantvl && n && !VL)
        return rocblas_status_invalid_pointer;
    if(wantvr && n && !VR)
        return rocblas_status_invalid_pointer;

    return rocblas_status_continue;
}

// ============================================================================
// Workspace sizing
// ============================================================================

template <bool BATCHED, typename T, typename I>
void rocsolver_geev_getMemorySize(const rocblas_evect jobvl,
                                  const rocblas_evect jobvr,
                                  const I n,
                                  const I batch_count,
                                  rocsolver_workspace_helper* work_helper)
{
    const bool wantvec = (jobvl == rocblas_evect_original) || (jobvr == rocblas_evect_original);

    work_helper->add_scalars<T>();
    work_helper->set_nested_capacity(2);
    rocsolver_workspace_helper* gehrd_h = work_helper->add_nested("gehrd");
    rocsolver_workspace_helper* orghr_h = work_helper->add_nested("orghr");

    if(n == 0 || batch_count == 0)
        return;

    // Query GEHRD workspace sizes (worst case: ilo=1, ihi=n)
    size_t unused, s_gw, s_gn, s_gd, s_gF, s_gv, s_gY;
    rocsolver_gehrd_getMemorySize<BATCHED, T>(n, I(1), n, batch_count, &unused, &s_gw, &s_gn, &s_gd,
                                              &s_gF, &s_gv, &s_gY);

    // Query ORGHR workspace sizes (worst case: ilo=1, ihi=n)
    size_t s_ow, s_oa, s_ot, s_owA;
    rocsolver_orghr_unghr_getMemorySize<false, T>(n, I(1), n, batch_count, &unused, &s_ow, &s_oa,
                                                  &s_ot, &s_owA);

    // tau: one (n-1)-element slice per batch element
    // Z: one n*n matrix per batch element (only when vectors are requested)
    size_t s_tau
        = sizeof(T) * static_cast<size_t>(std::max<I>(n - 1, 1)) * static_cast<size_t>(batch_count);
    size_t s_Z = wantvec ? sizeof(T) * static_cast<size_t>(n) * static_cast<size_t>(n)
            * static_cast<size_t>(batch_count)
                         : 0;

    work_helper->assign_sizes({{"tau", s_tau}, {"Z", s_Z}});

    // GEHRD and ORGHR workspaces go in separate nested helpers so they overlap in memory
    gehrd_h->assign_sizes(
        {{"work", s_gw}, {"norms", s_gn}, {"diag", s_gd}, {"F", s_gF}, {"workvec", s_gv}, {"Y", s_gY}});
    orghr_h->assign_sizes({{"work", s_ow}, {"abyx", s_oa}, {"trfact", s_ot}, {"workArr", s_owA}});
}

// ============================================================================
// Template implementation
// ============================================================================

template <bool BATCHED, bool STRIDED, typename T, typename I, typename U>
rocblas_status rocsolver_geev_template(rocblas_handle handle,
                                       const rocblas_evect jobvl,
                                       const rocblas_evect jobvr,
                                       const I n,
                                       U A,
                                       const rocblas_stride shiftA,
                                       const I lda,
                                       const rocblas_stride strideA,
                                       T* wr,
                                       const rocblas_stride strideWr,
                                       T* wi,
                                       const rocblas_stride strideWi,
                                       U VL,
                                       const rocblas_stride shiftVL,
                                       const I ldvl,
                                       const rocblas_stride strideVL,
                                       U VR,
                                       const rocblas_stride shiftVR,
                                       const I ldvr,
                                       const rocblas_stride strideVR,
                                       I* info,
                                       const I batch_count,
                                       rocsolver_workspace_helper* work_helper)
{
    ROCSOLVER_ENTER("geev", "jobvl:", jobvl, "jobvr:", jobvr, "n:", n, "lda:", lda, "ldvl:", ldvl,
                    "ldvr:", ldvr, "bc:", batch_count);

    if(!batch_count)
        return rocblas_status_success;

    hipStream_t stream;
    rocblas_get_stream(handle, &stream);

    // Write info=0 to device for all batches
    const rocblas_int blocksReset = (static_cast<rocblas_int>(batch_count) - 1) / BS1 + 1;
    ROCSOLVER_LAUNCH_KERNEL(reset_info, dim3(blocksReset, 1, 1), dim3(BS1, 1, 1), 0, stream, info,
                            batch_count, 0);

    if(n == 0)
        return rocblas_status_success;

    // Extract workspace pointers
    T* scalars = work_helper->get_scalars<T>();
    T* tau_dev = work_helper->at<T>("tau");
    T* Z_dev = work_helper->at<T>("Z");
    rocsolver_workspace_helper* gehrd_h = work_helper->get_nested("gehrd");
    void* gehrd_work = gehrd_h->at<void>("work");
    T* gehrd_norms = gehrd_h->at<T>("norms");
    void* gehrd_diag = gehrd_h->at<void>("diag");
    T* gehrd_F = gehrd_h->at<T>("F");
    T* gehrd_workvec = gehrd_h->at<T>("workvec");
    T* gehrd_Y = gehrd_h->at<T>("Y");
    rocsolver_workspace_helper* orghr_h = work_helper->get_nested("orghr");
    T* orghr_work = orghr_h->at<T>("work");
    T* orghr_abyx = orghr_h->at<T>("abyx");
    T* orghr_trfact = orghr_h->at<T>("trfact");
    T** orghr_workArr = orghr_h->at<T*>("workArr");

    HIP_CHECK(hipStreamSynchronize(stream));

    using namespace geev_lapack_wrappers;
    using S = decltype(std::real(T{}));

    const bool wantvl = (jobvl == rocblas_evect_original);
    const bool wantvr = (jobvr == rocblas_evect_original);
    const bool wantvec = wantvl || wantvr;

    // For BATCHED=true, A/VL/VR are T* const* arrays stored in device memory.
    // Dereferencing them on the host to get per-batch device pointers would read device
    // memory from the host.  Copy the pointer arrays to host once so the loops below
    // can feed the per-batch device pointers directly to hipMemcpy.
    std::vector<T*> hA_ptrs, hVL_ptrs, hVR_ptrs;
    if constexpr(BATCHED)
    {
        hA_ptrs.resize(batch_count);
        HIP_CHECK(hipMemcpy(hA_ptrs.data(), A, static_cast<size_t>(batch_count) * sizeof(T*),
                            hipMemcpyDeviceToHost));
        if(wantvr && VR)
        {
            hVR_ptrs.resize(batch_count);
            HIP_CHECK(hipMemcpy(hVR_ptrs.data(), VR, static_cast<size_t>(batch_count) * sizeof(T*),
                                hipMemcpyDeviceToHost));
        }
        if(wantvl && VL)
        {
            hVL_ptrs.resize(batch_count);
            HIP_CHECK(hipMemcpy(hVL_ptrs.data(), VL, static_cast<size_t>(batch_count) * sizeof(T*),
                                hipMemcpyDeviceToHost));
        }
    }

    // Helpers that return the device pointer to batch element b's matrix, safe on the host.
    auto get_dA = [&](I b) -> T* {
        if constexpr(BATCHED)
            return hA_ptrs[static_cast<size_t>(b)] + shiftA;
        else
            return A + static_cast<rocblas_stride>(b) * strideA + shiftA;
    };
    auto get_dVR = [&](I b) -> T* {
        if constexpr(BATCHED)
            return hVR_ptrs[static_cast<size_t>(b)] + shiftVR;
        else
            return VR + static_cast<rocblas_stride>(b) * strideVR + shiftVR;
    };
    auto get_dVL = [&](I b) -> T* {
        if constexpr(BATCHED)
            return hVL_ptrs[static_cast<size_t>(b)] + shiftVL;
        else
            return VL + static_cast<rocblas_stride>(b) * strideVL + shiftVL;
    };

    const int n_i = static_cast<int>(n);
    const int lda_i = static_cast<int>(lda);
    const rocblas_stride strideTau = static_cast<rocblas_stride>(std::max<I>(n - 1, 1));
    const rocblas_stride strideZ = static_cast<rocblas_stride>(n) * static_cast<rocblas_stride>(n);
    const size_t a_elems = static_cast<size_t>(lda) * static_cast<size_t>(n);

    // Per-batch GEBAL outputs needed by the subsequent CPU LAPACK calls
    std::vector<int> ilo_all(batch_count, 1), ihi_all(batch_count, n_i);
    std::vector<std::vector<S>> scale_all(batch_count, std::vector<S>(n_i));
    std::vector<bool> gebal_failed(batch_count, false);

    // Host scratch reused across batch iterations
    std::vector<T> hA(a_elems);
    std::vector<T> hH(static_cast<size_t>(n_i) * n_i);
    std::vector<T> hQ(wantvec ? static_cast<size_t>(n_i) * n_i : 1);
    std::vector<T> hWr(n_i);
    std::vector<S> hWi(n_i);
    std::vector<T> hVR(wantvr ? static_cast<size_t>(ldvr) * n_i : 1);
    std::vector<T> hVL(wantvl ? static_cast<size_t>(ldvl) * n_i : 1);
    const int trevc_lwork = rocblas_is_complex<T> ? 2 * n_i : 3 * n_i;
    std::vector<T> trevc_work(trevc_lwork);
    std::vector<S> trevc_rwork(n_i);

    // HSEQR workspace query once (worst case ilo=1, ihi=n covers all batches)
    int hseqr_lwork;
    {
        int lwork_q = -1, dummy_info = 0;
        T wq = T(0);
        call_hseqr('S', wantvec ? 'V' : 'N', n_i, 1, n_i, hH.data(), n_i, hWr.data(), hWi.data(),
                   wantvec ? hQ.data() : nullptr, wantvec ? n_i : 1, &wq, lwork_q, dummy_info);
        hseqr_lwork = std::max(1, static_cast<int>(std::real(wq)));
    }
    std::vector<T> hseqr_work(hseqr_lwork);

    // ---- Loop 1: D2H + CPU GEBAL + H2D (per batch) ----
    for(I b = 0; b < batch_count; b++)
    {
        T* dA_b = get_dA(b);
        HIP_CHECK(hipMemcpyAsync(hA.data(), dA_b, a_elems * sizeof(T), hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipStreamSynchronize(stream));

        int gebal_info = 0;
        call_gebal<T, S>(n_i, hA.data(), lda_i, ilo_all[b], ihi_all[b], scale_all[b].data(),
                         gebal_info);
        if(gebal_info != 0)
        {
            gebal_failed[b] = true;
            I info_h = static_cast<I>(gebal_info);
            HIP_CHECK(hipMemcpyAsync(info + b, &info_h, sizeof(I), hipMemcpyHostToDevice, stream));
            HIP_CHECK(hipStreamSynchronize(stream));
            continue;
        }

        HIP_CHECK(hipMemcpyAsync(dA_b, hA.data(), a_elems * sizeof(T), hipMemcpyHostToDevice, stream));
    }
    HIP_CHECK(hipStreamSynchronize(stream));

    // ---- GPU GEHRD for all batches ----
    ROCBLAS_CHECK(rocsolver_gehrd_template<BATCHED, STRIDED, T>(
        handle, n, I(1), n, A, shiftA, lda, strideA, tau_dev, strideTau, batch_count, scalars,
        gehrd_work, gehrd_norms, gehrd_diag, gehrd_F, gehrd_workvec, gehrd_Y));
    HIP_CHECK(hipStreamSynchronize(stream));

    // ---- Loop 2: D2D copy A->Z per batch, then GPU ORGHR for all batches ----
    if(wantvec)
    {
        for(I b = 0; b < batch_count; b++)
        {
            T* dA_b = get_dA(b);
            T* dZ_b = Z_dev + static_cast<size_t>(b) * strideZ;
            HIP_CHECK(hipMemcpy2DAsync(dZ_b, static_cast<size_t>(n) * sizeof(T), dA_b,
                                       static_cast<size_t>(lda) * sizeof(T),
                                       static_cast<size_t>(n) * sizeof(T), static_cast<size_t>(n),
                                       hipMemcpyDeviceToDevice, stream));
        }
        HIP_CHECK(hipStreamSynchronize(stream));

        ROCBLAS_CHECK(rocsolver_orghr_unghr_template<false, true, T>(
            handle, n, I(1), n, Z_dev, rocblas_stride(0), n, strideZ, tau_dev, strideTau,
            batch_count, scalars, orghr_work, orghr_abyx, orghr_trfact, orghr_workArr));
        HIP_CHECK(hipStreamSynchronize(stream));
    }

    // ---- Loop 3: D2H + CPU HSEQR/TREVC/GEBAK + H2D (per batch) ----
    for(I b = 0; b < batch_count; b++)
    {
        if(gebal_failed[b])
            continue;

        T* dA_b = get_dA(b);
        T* dZ_b = wantvec ? Z_dev + static_cast<size_t>(b) * strideZ : nullptr;
        T* dVR_b = wantvr ? get_dVR(b) : nullptr;
        T* dVL_b = wantvl ? get_dVL(b) : nullptr;

        // D2H: Hessenberg from dA_b, Q from dZ_b
        HIP_CHECK(hipMemcpy2DAsync(hH.data(), static_cast<size_t>(n_i) * sizeof(T), dA_b,
                                   static_cast<size_t>(lda) * sizeof(T),
                                   static_cast<size_t>(n_i) * sizeof(T), static_cast<size_t>(n_i),
                                   hipMemcpyDeviceToHost, stream));
        if(wantvec)
            HIP_CHECK(hipMemcpyAsync(hQ.data(), dZ_b, static_cast<size_t>(n_i) * n_i * sizeof(T),
                                     hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipStreamSynchronize(stream));

        // Zero strict lower Hessenberg portion (GEHRD stores reflectors there)
        for(int j = 0; j < n_i - 2; ++j)
            for(int i = j + 2; i < n_i; ++i)
                hH[i + static_cast<size_t>(j) * n_i] = T(0);

        // CPU HSEQR -- use 1..n bounds since GEHRD(1,n) reduced the full matrix
        int hseqr_info = 0;
        call_hseqr('S', wantvec ? 'V' : 'N', n_i, 1, n_i, hH.data(), n_i, hWr.data(), hWi.data(),
                   wantvec ? hQ.data() : nullptr, wantvec ? n_i : 1, hseqr_work.data(), hseqr_lwork,
                   hseqr_info);

        // Upload eigenvalues even on HSEQR failure (partial results)
        HIP_CHECK(hipMemcpyAsync(wr + b * strideWr, hWr.data(), static_cast<size_t>(n_i) * sizeof(T),
                                 hipMemcpyHostToDevice, stream));
        if constexpr(!rocblas_is_complex<T>)
            HIP_CHECK(hipMemcpyAsync(wi + b * strideWi, hWi.data(),
                                     static_cast<size_t>(n_i) * sizeof(S), hipMemcpyHostToDevice,
                                     stream));

        if(hseqr_info != 0)
        {
            I info_h = static_cast<I>(hseqr_info);
            HIP_CHECK(hipMemcpyAsync(info + b, &info_h, sizeof(I), hipMemcpyHostToDevice, stream));
            HIP_CHECK(hipStreamSynchronize(stream));
            continue;
        }

        // CPU TREVC + GEBAK for right eigenvectors
        if(wantvr)
        {
            for(int j = 0; j < n_i; ++j)
                for(int i = 0; i < n_i; ++i)
                    hVR[i + static_cast<size_t>(j) * ldvr] = hQ[i + static_cast<size_t>(j) * n_i];

            int m_trevc = 0, trevc_info = 0;
            call_trevc('R', n_i, hH.data(), n_i, (T*)nullptr, 1, hVR.data(), static_cast<int>(ldvr),
                       n_i, m_trevc, trevc_work.data(), trevc_rwork.data(), trevc_info);

            int gebak_info = 0;
            call_gebak('R', n_i, ilo_all[b], ihi_all[b], scale_all[b].data(), n_i, hVR.data(),
                       static_cast<int>(ldvr), gebak_info);

            HIP_CHECK(hipMemcpy2DAsync(dVR_b, static_cast<size_t>(ldvr) * sizeof(T), hVR.data(),
                                       static_cast<size_t>(ldvr) * sizeof(T),
                                       static_cast<size_t>(n_i) * sizeof(T),
                                       static_cast<size_t>(n_i), hipMemcpyHostToDevice, stream));
            HIP_CHECK(hipStreamSynchronize(stream));
            if constexpr(rocblas_is_complex<T>)
                geev_normalize_eigvecs(handle, n_i, dVR_b, static_cast<int>(ldvr),
                                       rocblas_stride(0), 1);
            else
                geev_normalize_real_eigvecs(handle, n_i, dVR_b, static_cast<int>(ldvr),
                                            rocblas_stride(0), 1, wi + b * strideWi,
                                            rocblas_stride(0));
        }

        // CPU TREVC + GEBAK for left eigenvectors
        if(wantvl)
        {
            for(int j = 0; j < n_i; ++j)
                for(int i = 0; i < n_i; ++i)
                    hVL[i + static_cast<size_t>(j) * ldvl] = hQ[i + static_cast<size_t>(j) * n_i];

            int m_trevc = 0, trevc_info = 0;
            call_trevc('L', n_i, hH.data(), n_i, hVL.data(), static_cast<int>(ldvl), (T*)nullptr, 1,
                       n_i, m_trevc, trevc_work.data(), trevc_rwork.data(), trevc_info);

            int gebak_info = 0;
            call_gebak('L', n_i, ilo_all[b], ihi_all[b], scale_all[b].data(), n_i, hVL.data(),
                       static_cast<int>(ldvl), gebak_info);

            HIP_CHECK(hipMemcpy2DAsync(dVL_b, static_cast<size_t>(ldvl) * sizeof(T), hVL.data(),
                                       static_cast<size_t>(ldvl) * sizeof(T),
                                       static_cast<size_t>(n_i) * sizeof(T),
                                       static_cast<size_t>(n_i), hipMemcpyHostToDevice, stream));
            HIP_CHECK(hipStreamSynchronize(stream));
            if constexpr(rocblas_is_complex<T>)
                geev_normalize_eigvecs(handle, n_i, dVL_b, static_cast<int>(ldvl),
                                       rocblas_stride(0), 1);
            else
                geev_normalize_real_eigvecs(handle, n_i, dVL_b, static_cast<int>(ldvl),
                                            rocblas_stride(0), 1, wi + b * strideWi,
                                            rocblas_stride(0));
        }

        // Upload info=0 for this batch element
        I info_h = 0;
        HIP_CHECK(hipMemcpyAsync(info + b, &info_h, sizeof(I), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
    }

    return rocblas_status_success;
}

ROCSOLVER_END_NAMESPACE
