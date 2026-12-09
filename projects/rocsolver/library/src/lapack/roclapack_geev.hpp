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

    // Shared memory layout (worst-case warpSize=32 -> MAX_THDS/32 warps):
    //   snrm   [MAX_THDS/32]: partial norm? sums, one per warp
    //   smx    [MAX_THDS]:    per-thread local max |V[i,j]|? (after scaling)
    //   sidx   [MAX_THDS]:    per-thread index of that local max
    //   sscl   [1]:           1/norm broadcast
    //   sk     [1]:           global argmax index broadcast
    //   sphase [1]:           phase factor broadcast
    extern __shared__ double lmem[];
    S* snrm = reinterpret_cast<S*>(lmem);
    S* smx = snrm + (MAX_THDS / 32);
    int* sidx = reinterpret_cast<int*>(smx + MAX_THDS);
    S* sscl = reinterpret_cast<S*>(sidx + MAX_THDS);
    int* sk = reinterpret_cast<int*>(sscl + 1);
    T* sphase = reinterpret_cast<T*>(sk + 1);

    // ---- step 1: compute squared norm ----
    S nrm2 = 0;
    for(int i = tid; i < n; i += MAX_THDS)
    {
        S re = std::real(Vb[i + (size_t)j * ldv]);
        S im = std::imag(Vb[i + (size_t)j * ldv]);
        nrm2 += re * re + im * im;
    }
    reduce_wave_sum(nrm2);
    if(tid % warpSize == 0)
        snrm[tid / warpSize] = nrm2;
    __syncthreads();

    if(tid == 0)
    {
        S tot = snrm[0];
        for(int r = 1; r < MAX_THDS / warpSize; r++)
            tot += snrm[r];
        sscl[0] = tot > S(0) ? S(1) / sqrt(tot) : S(0);
    }
    __syncthreads();

    // ---- step 2: scale to unit norm ----
    const S scl = sscl[0];
    for(int i = tid; i < n; i += MAX_THDS)
        Vb[i + (size_t)j * ldv] *= T(scl);
    __syncthreads();

    // ---- step 3: find argmax |V[i,j]|? (after scaling) ----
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

    // ---- step 4: apply phase rotation ----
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
//   wi[i] == 0: real eigenvalue -> scale column i to unit norm.
//   wi[i]  > 0: first of a conjugate pair -> scale both columns i and i+1
//               and apply a Givens rotation so that position argmax has zero
//               imaginary part (i.e. column i+1 entry is zeroed there).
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
        // ---- real eigenvalue: scale column i to unit norm ----
        T nrm2 = 0;
        for(int k = tid; k < n; k += MAX_THDS)
        {
            T v = Vb[k + (size_t)i * ldv];
            nrm2 += v * v;
        }
        reduce_wave_sum(nrm2);
        if(tid % warpSize == 0)
            snrm[tid / warpSize] = nrm2;
        __syncthreads();

        if(tid == 0)
        {
            T tot = snrm[0];
            for(int r = 1; r < MAX_THDS / warpSize; r++)
                tot += snrm[r];
            sscl[0] = tot > T(0) ? T(1) / sqrt(tot) : T(0);
        }
        __syncthreads();

        T scl = sscl[0];
        for(int k = tid; k < n; k += MAX_THDS)
            Vb[k + (size_t)i * ldv] *= scl;
    }
    else
    {
        // ---- complex conjugate pair: normalize columns i and i+1 jointly ----
        // norm? = sum_k( col_i[k]? + col_{i+1}[k]? )
        T nrm2 = 0;
        for(int k = tid; k < n; k += MAX_THDS)
        {
            T vi = Vb[k + (size_t)i * ldv];
            T vi1 = Vb[k + (size_t)(i + 1) * ldv];
            nrm2 += vi * vi + vi1 * vi1;
        }
        reduce_wave_sum(nrm2);
        if(tid % warpSize == 0)
            snrm[tid / warpSize] = nrm2;
        __syncthreads();

        if(tid == 0)
        {
            T tot = snrm[0];
            for(int r = 1; r < MAX_THDS / warpSize; r++)
                tot += snrm[r];
            sscl[0] = tot > T(0) ? T(1) / sqrt(tot) : T(0);
        }
        __syncthreads();

        T scl = sscl[0];
        for(int k = tid; k < n; k += MAX_THDS)
        {
            Vb[k + (size_t)i * ldv] *= scl;
            Vb[k + (size_t)(i + 1) * ldv] *= scl;
        }
        __syncthreads();

        // find argmax k of col_i[k]? + col_{i+1}[k]?
        T lmax = T(0);
        int lk = 0;
        for(int k = tid; k < n; k += MAX_THDS)
        {
            T vi = Vb[k + (size_t)i * ldv];
            T vi1 = Vb[k + (size_t)(i + 1) * ldv];
            T m2 = vi * vi + vi1 * vi1;
            if(m2 > lmax)
            {
                lmax = m2;
                lk = k;
            }
        }
        smx[tid] = lmax;
        sidx[tid] = lk;
        __syncthreads();

        if(tid == 0)
        {
            T gmax = T(0);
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
            T a = Vb[gk + (size_t)i * ldv];
            T b = Vb[gk + (size_t)(i + 1) * ldv];
            T mag = sqrt(gmax);
            scs[0] = mag > T(0) ? a / mag : T(1);
            ssn[0] = mag > T(0) ? b / mag : T(0);
        }
        __syncthreads();

        // apply Givens rotation to both columns
        T cs = scs[0];
        T sn = ssn[0];
        int kk = sk[0];
        for(int k = tid; k < n; k += MAX_THDS)
        {
            T vi = Vb[k + (size_t)i * ldv];
            T vi1 = Vb[k + (size_t)(i + 1) * ldv];
            Vb[k + (size_t)i * ldv] = cs * vi + sn * vi1;
            Vb[k + (size_t)(i + 1) * ldv] = (k == kk) ? T(0) : (-sn * vi + cs * vi1);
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

    // Use batch_count=1 for workspace computation (prototype: non-batched only)
    const I bc = 1;

    // Query GEHRD workspace sizes (worst case: ilo=1, ihi=n)
    size_t unused, s_gw, s_gn, s_gd, s_gF, s_gv, s_gY;
    rocsolver_gehrd_getMemorySize<false, T>(n, I(1), n, bc, &unused, &s_gw, &s_gn, &s_gd, &s_gF,
                                            &s_gv, &s_gY);

    // Query ORGHR workspace sizes (worst case: ilo=1, ihi=n)
    size_t s_ow, s_oa, s_ot, s_owA;
    rocsolver_orghr_unghr_getMemorySize<false, T>(n, I(1), n, bc, &unused, &s_ow, &s_oa, &s_ot,
                                                  &s_owA);

    // tau is exclusive: needed across GEHRD and ORGHR
    // Z is exclusive: needed for Q copy and download (only when vectors are requested)
    size_t s_tau = sizeof(T) * static_cast<size_t>(std::max<I>(n - 1, 1));
    size_t s_Z = wantvec ? sizeof(T) * static_cast<size_t>(n) * static_cast<size_t>(n) : 0;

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
                                       T* VL,
                                       const rocblas_stride shiftVL,
                                       const I ldvl,
                                       const rocblas_stride strideVL,
                                       T* VR,
                                       const rocblas_stride shiftVR,
                                       const I ldvr,
                                       const rocblas_stride strideVR,
                                       I* info,
                                       const I batch_count,
                                       rocsolver_workspace_helper* work_helper)
{
    ROCSOLVER_ENTER("geev", "jobvl:", jobvl, "jobvr:", jobvr, "n:", n, "lda:", lda, "ldvl:", ldvl,
                    "ldvr:", ldvr, "bc:", batch_count);

    // Prototype limitation: batched not yet supported
    if(batch_count > 1)
        return rocblas_status_not_implemented;

    if(!batch_count)
        return rocblas_status_success;

    hipStream_t stream;
    rocblas_get_stream(handle, &stream);

    // Write info=0 to device
    const rocblas_int blocksReset = 1;
    ROCSOLVER_LAUNCH_KERNEL(reset_info, dim3(blocksReset, 1, 1), dim3(BS1, 1, 1), 0, stream, info,
                            batch_count, 0);

    if(n == 0)
        return rocblas_status_success;

    // Extract workspace pointers from helper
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

    const int n_i = static_cast<int>(n);
    const int lda_i = static_cast<int>(lda);
    const size_t a_elems = static_cast<size_t>(lda) * static_cast<size_t>(n);

    // Get device pointer for A (non-batched, non-strided)
    T* dA = reinterpret_cast<T*>(A) + shiftA;

    // ---- Step 1: D2H copy of A for GEBAL ----
    std::vector<T> hA(a_elems);
    HIP_CHECK(hipMemcpyAsync(hA.data(), dA, a_elems * sizeof(T), hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipStreamSynchronize(stream));

    // ---- Step 2: CPU LAPACK GEBAL ----
    int ilo = 1, ihi = n_i, gebal_info = 0;
    std::vector<S> scale(static_cast<size_t>(n));
    call_gebal<T, S>(n_i, hA.data(), lda_i, ilo, ihi, scale.data(), gebal_info);
    if(gebal_info != 0)
    {
        I info_h = static_cast<I>(gebal_info);
        HIP_CHECK(hipMemcpyAsync(info, &info_h, sizeof(I), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
        return rocblas_status_success;
    }

    // ---- Step 3: H2D upload balanced A ----
    HIP_CHECK(hipMemcpyAsync(dA, hA.data(), a_elems * sizeof(T), hipMemcpyHostToDevice, stream));
    HIP_CHECK(hipStreamSynchronize(stream));

    // ---- Step 4: GPU GEHRD ----
    ROCBLAS_CHECK(rocsolver_gehrd_template<false, false, T>(
        handle, n, static_cast<I>(ilo), static_cast<I>(ihi), A, shiftA, lda, strideA, tau_dev,
        rocblas_stride(0), I(1), scalars, gehrd_work, gehrd_norms, gehrd_diag, gehrd_F,
        gehrd_workvec, gehrd_Y));
    HIP_CHECK(hipStreamSynchronize(stream));

    // ---- Step 5: D2D copy A -> Z, GPU ORGHR ----
    // After GEHRD: A contains Hessenberg form (upper part) + reflectors (lower part).
    // We copy A to Z_dev, then run ORGHR on Z_dev to produce Q.
    // A retains the Hessenberg form for HSEQR.
    if(wantvec)
    {
        HIP_CHECK(hipMemcpy2DAsync(Z_dev, (size_t)n * sizeof(T), // dst (Z), pitch = n cols
                                   dA, (size_t)lda * sizeof(T), // src (A), pitch = lda cols
                                   (size_t)n * sizeof(T), // width: n elements per row
                                   (size_t)n, // height: n rows
                                   hipMemcpyDeviceToDevice, stream));
        HIP_CHECK(hipStreamSynchronize(stream));

        ROCBLAS_CHECK(rocsolver_orghr_unghr_template<false, false, T>(
            handle, n, static_cast<I>(ilo), static_cast<I>(ihi), Z_dev, rocblas_stride(0), n,
            rocblas_stride(0), tau_dev, rocblas_stride(0), I(1), scalars, orghr_work, orghr_abyx,
            orghr_trfact, orghr_workArr));
        HIP_CHECK(hipStreamSynchronize(stream));
    }

    // ---- Step 6: D2H download H (Hessenberg) and Q ----
    std::vector<T> hH(static_cast<size_t>(n_i) * n_i);
    // Download A (Hessenberg form) in square nxn layout
    HIP_CHECK(hipMemcpy2DAsync(hH.data(), (size_t)n_i * sizeof(T), dA, (size_t)lda * sizeof(T),
                               (size_t)n_i * sizeof(T), (size_t)n_i, hipMemcpyDeviceToHost, stream));

    std::vector<T> hQ;
    if(wantvec)
    {
        hQ.resize(static_cast<size_t>(n_i) * n_i);
        HIP_CHECK(hipMemcpy2DAsync(hQ.data(), (size_t)n_i * sizeof(T), Z_dev, (size_t)n * sizeof(T),
                                   (size_t)n_i * sizeof(T), (size_t)n_i, hipMemcpyDeviceToHost,
                                   stream));
    }
    HIP_CHECK(hipStreamSynchronize(stream));

    // Zero out strict lower triangle of hH (below first subdiagonal) -- GEHRD stores
    // reflector vectors there, but HSEQR requires a valid upper-Hessenberg matrix.
    for(int j = 0; j < n_i - 2; ++j)
        for(int i = j + 2; i < n_i; ++i)
            hH[i + (size_t)j * n_i] = T(0);

    // ---- Step 7: CPU LAPACK HSEQR ----
    // hH: nxn, ldh=n. hQ: nxn, ldz=n (Q from ORGHR, used as initial Z for HSEQR).
    std::vector<T> hWr(static_cast<size_t>(n_i));
    std::vector<S> hWi(
        static_cast<size_t>(n_i)); // imaginary parts for real T; allocated but unused for complex T

    int hseqr_info = 0;
    {
        const char job = 'S';
        const char compz = wantvec ? 'V' : 'N';
        int lwork_q = -1;
        T wq;
        call_hseqr(job, compz, n_i, ilo, ihi, hH.data(), n_i, hWr.data(), hWi.data(),
                   wantvec ? hQ.data() : nullptr, wantvec ? n_i : 1, &wq, lwork_q, hseqr_info);
        lwork_q = static_cast<int>(std::real(wq));
        lwork_q = std::max(1, lwork_q);
        std::vector<T> work(lwork_q);
        hseqr_info = 0;
        call_hseqr(job, compz, n_i, ilo, ihi, hH.data(), n_i, hWr.data(), hWi.data(),
                   wantvec ? hQ.data() : nullptr, wantvec ? n_i : 1, work.data(), lwork_q,
                   hseqr_info);
    }

    // Upload eigenvalues and info even on HSEQR failure (partial results)
    HIP_CHECK(hipMemcpyAsync(wr, hWr.data(), (size_t)n_i * sizeof(T), hipMemcpyHostToDevice, stream));
    if constexpr(!rocblas_is_complex<T>)
    {
        HIP_CHECK(
            hipMemcpyAsync(wi, hWi.data(), (size_t)n_i * sizeof(S), hipMemcpyHostToDevice, stream));
    }

    if(hseqr_info != 0)
    {
        I info_h = static_cast<I>(hseqr_info);
        HIP_CHECK(hipMemcpyAsync(info, &info_h, sizeof(I), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
        return rocblas_status_success;
    }

    // ---- Step 8: CPU LAPACK TREVC + GEBAK ----
    int trevc_info = 0;

    // work size: 3*n for real TREVC, 2*n for complex TREVC
    const int trevc_lwork = rocblas_is_complex<T> ? 2 * n_i : 3 * n_i;
    std::vector<T> trevc_work(trevc_lwork);
    std::vector<S> trevc_rwork(n_i); // used by complex TREVC; allocated but unused for real T

    if(wantvr)
    {
        std::vector<T> hVR(static_cast<size_t>(ldvr) * n_i);
        for(int j = 0; j < n_i; ++j)
            for(int i = 0; i < n_i; ++i)
                hVR[i + (size_t)j * ldvr] = hQ[i + (size_t)j * n_i];

        int m_trevc = 0;
        char side = 'R';
        call_trevc(side, n_i, hH.data(), n_i, (T*)nullptr, 1, hVR.data(), static_cast<int>(ldvr),
                   n_i, m_trevc, trevc_work.data(), trevc_rwork.data(), trevc_info);

        int gebak_info = 0;
        call_gebak(side, n_i, ilo, ihi, scale.data(), n_i, hVR.data(), static_cast<int>(ldvr),
                   gebak_info);

        T* dVR = VR + shiftVR;
        HIP_CHECK(hipMemcpy2DAsync(dVR, (size_t)ldvr * sizeof(T), hVR.data(),
                                   (size_t)ldvr * sizeof(T), (size_t)n_i * sizeof(T), (size_t)n_i,
                                   hipMemcpyHostToDevice, stream));
        // Sync ensures pageable H2D upload is visible to the normalization kernel.
        HIP_CHECK(hipStreamSynchronize(stream));
        if constexpr(rocblas_is_complex<T>)
            geev_normalize_eigvecs(handle, n_i, dVR, static_cast<int>(ldvr), strideVR,
                                   static_cast<int>(batch_count));
        else
            geev_normalize_real_eigvecs(handle, n_i, dVR, static_cast<int>(ldvr), strideVR,
                                        static_cast<int>(batch_count), wi, strideWi);
    }

    if(wantvl)
    {
        std::vector<T> hVL(static_cast<size_t>(ldvl) * n_i);
        for(int j = 0; j < n_i; ++j)
            for(int i = 0; i < n_i; ++i)
                hVL[i + (size_t)j * ldvl] = hQ[i + (size_t)j * n_i];

        int m_trevc = 0;
        char side = 'L';
        call_trevc(side, n_i, hH.data(), n_i, hVL.data(), static_cast<int>(ldvl), (T*)nullptr, 1,
                   n_i, m_trevc, trevc_work.data(), trevc_rwork.data(), trevc_info);

        int gebak_info = 0;
        call_gebak(side, n_i, ilo, ihi, scale.data(), n_i, hVL.data(), static_cast<int>(ldvl),
                   gebak_info);

        T* dVL = VL + shiftVL;
        HIP_CHECK(hipMemcpy2DAsync(dVL, (size_t)ldvl * sizeof(T), hVL.data(),
                                   (size_t)ldvl * sizeof(T), (size_t)n_i * sizeof(T), (size_t)n_i,
                                   hipMemcpyHostToDevice, stream));
        // Sync ensures pageable H2D upload is visible to the normalization kernel.
        HIP_CHECK(hipStreamSynchronize(stream));
        if constexpr(rocblas_is_complex<T>)
            geev_normalize_eigvecs(handle, n_i, dVL, static_cast<int>(ldvl), strideVL,
                                   static_cast<int>(batch_count));
        else
            geev_normalize_real_eigvecs(handle, n_i, dVL, static_cast<int>(ldvl), strideVL,
                                        static_cast<int>(batch_count), wi, strideWi);
    }

    // Upload info=0 (success)
    I info_h = 0;
    HIP_CHECK(hipMemcpyAsync(info, &info_h, sizeof(I), hipMemcpyHostToDevice, stream));
    HIP_CHECK(hipStreamSynchronize(stream));

    return rocblas_status_success;
}

ROCSOLVER_END_NAMESPACE
