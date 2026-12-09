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

#include "roclapack_geev.hpp"
#include "exceptions.hpp"

ROCSOLVER_BEGIN_NAMESPACE

// Unified entry point: for real T, wr/wi are separate real arrays; for complex T, wr=W and wi=nullptr
template <typename T, typename I = rocblas_int>
rocblas_status rocsolver_geev_impl(rocblas_handle handle,
                                   const rocblas_evect jobvl,
                                   const rocblas_evect jobvr,
                                   const I n,
                                   T* A,
                                   const I lda,
                                   T* wr,
                                   T* wi,
                                   T* VL,
                                   const I ldvl,
                                   T* VR,
                                   const I ldvr,
                                   I* info)
try
{
    ROCSOLVER_ENTER_TOP("geev", "--jobvl", jobvl, "--jobvr", jobvr, "-n", n, "--lda", lda, "--ldvl",
                        ldvl, "--ldvr", ldvr);

    if(!handle)
        return rocblas_status_invalid_handle;

    rocblas_status st = rocsolver_geev_argCheck<T>(handle, jobvl, jobvr, n, A, lda, wr, wi, VL,
                                                   ldvl, VR, ldvr, info);
    if(st != rocblas_status_continue)
        return st;

    rocblas_stride shiftA = 0, strideA = 0;
    rocblas_stride shiftVL = 0, strideVL = 0;
    rocblas_stride shiftVR = 0, strideVR = 0;
    rocblas_stride strideWr = 0, strideWi = 0;
    I batch_count = 1;

    rocsolver_workspace_helper work_helper;
    rocsolver_geev_getMemorySize<false, T>(jobvl, jobvr, n, batch_count, &work_helper);

    if(rocblas_is_device_memory_size_query(handle))
        return rocblas_set_optimal_device_memory_size(handle, work_helper.get_total_size<T>());

    rocblas_device_malloc mem(handle, work_helper.get_total_size<T>());
    if(!mem)
        return rocblas_status_memory_error;

    ROCBLAS_CHECK(work_helper.assign_buffer<T>(handle, mem[0]));

    return rocsolver_geev_template<false, false, T>(
        handle, jobvl, jobvr, n, A, shiftA, lda, strideA, wr, strideWr, wi, strideWi, VL, shiftVL,
        ldvl, strideVL, VR, shiftVR, ldvr, strideVR, info, batch_count, &work_helper);
}
catch(...)
{
    return exception2rocblas_status();
}

ROCSOLVER_END_NAMESPACE

/*
 * ===========================================================================
 *    C wrapper
 * ===========================================================================
 */

extern "C" {

rocblas_status rocsolver_sgeev(rocblas_handle handle,
                               const rocblas_evect jobvl,
                               const rocblas_evect jobvr,
                               const rocblas_int n,
                               float* A,
                               const rocblas_int lda,
                               float* wr,
                               float* wi,
                               float* VL,
                               const rocblas_int ldvl,
                               float* VR,
                               const rocblas_int ldvr,
                               rocblas_int* info)
{
#if defined(ROCSOLVER_ENABLE_GEEV)
    return rocsolver::rocsolver_geev_impl<float>(handle, jobvl, jobvr, n, A, lda, wr, wi, VL, ldvl,
                                                 VR, ldvr, info);
#else
    return rocblas_status_not_implemented;
#endif
}

rocblas_status rocsolver_dgeev(rocblas_handle handle,
                               const rocblas_evect jobvl,
                               const rocblas_evect jobvr,
                               const rocblas_int n,
                               double* A,
                               const rocblas_int lda,
                               double* wr,
                               double* wi,
                               double* VL,
                               const rocblas_int ldvl,
                               double* VR,
                               const rocblas_int ldvr,
                               rocblas_int* info)
{
#if defined(ROCSOLVER_ENABLE_GEEV)
    return rocsolver::rocsolver_geev_impl<double>(handle, jobvl, jobvr, n, A, lda, wr, wi, VL, ldvl,
                                                  VR, ldvr, info);
#else
    return rocblas_status_not_implemented;
#endif
}

rocblas_status rocsolver_cgeev(rocblas_handle handle,
                               const rocblas_evect jobvl,
                               const rocblas_evect jobvr,
                               const rocblas_int n,
                               rocblas_float_complex* A,
                               const rocblas_int lda,
                               rocblas_float_complex* W,
                               rocblas_float_complex* VL,
                               const rocblas_int ldvl,
                               rocblas_float_complex* VR,
                               const rocblas_int ldvr,
                               rocblas_int* info)
{
#if defined(ROCSOLVER_ENABLE_GEEV)
    return rocsolver::rocsolver_geev_impl<rocblas_float_complex>(handle, jobvl, jobvr, n, A, lda, W,
                                                                 nullptr, VL, ldvl, VR, ldvr, info);
#else
    return rocblas_status_not_implemented;
#endif
}

rocblas_status rocsolver_zgeev(rocblas_handle handle,
                               const rocblas_evect jobvl,
                               const rocblas_evect jobvr,
                               const rocblas_int n,
                               rocblas_double_complex* A,
                               const rocblas_int lda,
                               rocblas_double_complex* W,
                               rocblas_double_complex* VL,
                               const rocblas_int ldvl,
                               rocblas_double_complex* VR,
                               const rocblas_int ldvr,
                               rocblas_int* info)
{
#if defined(ROCSOLVER_ENABLE_GEEV)
    return rocsolver::rocsolver_geev_impl<rocblas_double_complex>(
        handle, jobvl, jobvr, n, A, lda, W, nullptr, VL, ldvl, VR, ldvr, info);
#else
    return rocblas_status_not_implemented;
#endif
}

rocblas_status rocsolver_sgeev_64(rocblas_handle handle,
                                  const rocblas_evect jobvl,
                                  const rocblas_evect jobvr,
                                  const int64_t n,
                                  float* A,
                                  const int64_t lda,
                                  float* wr,
                                  float* wi,
                                  float* VL,
                                  const int64_t ldvl,
                                  float* VR,
                                  const int64_t ldvr,
                                  int64_t* info)
{
#if defined(ROCSOLVER_ENABLE_GEEV) && defined(HAVE_ROCBLAS_64)
    return rocsolver::rocsolver_geev_impl<float, int64_t>(handle, jobvl, jobvr, n, A, lda, wr, wi,
                                                          VL, ldvl, VR, ldvr, info);
#else
    return rocblas_status_not_implemented;
#endif
}

rocblas_status rocsolver_dgeev_64(rocblas_handle handle,
                                  const rocblas_evect jobvl,
                                  const rocblas_evect jobvr,
                                  const int64_t n,
                                  double* A,
                                  const int64_t lda,
                                  double* wr,
                                  double* wi,
                                  double* VL,
                                  const int64_t ldvl,
                                  double* VR,
                                  const int64_t ldvr,
                                  int64_t* info)
{
#if defined(ROCSOLVER_ENABLE_GEEV) && defined(HAVE_ROCBLAS_64)
    return rocsolver::rocsolver_geev_impl<double, int64_t>(handle, jobvl, jobvr, n, A, lda, wr, wi,
                                                           VL, ldvl, VR, ldvr, info);
#else
    return rocblas_status_not_implemented;
#endif
}

rocblas_status rocsolver_cgeev_64(rocblas_handle handle,
                                  const rocblas_evect jobvl,
                                  const rocblas_evect jobvr,
                                  const int64_t n,
                                  rocblas_float_complex* A,
                                  const int64_t lda,
                                  rocblas_float_complex* W,
                                  rocblas_float_complex* VL,
                                  const int64_t ldvl,
                                  rocblas_float_complex* VR,
                                  const int64_t ldvr,
                                  int64_t* info)
{
#if defined(ROCSOLVER_ENABLE_GEEV) && defined(HAVE_ROCBLAS_64)
    return rocsolver::rocsolver_geev_impl<rocblas_float_complex, int64_t>(
        handle, jobvl, jobvr, n, A, lda, W, nullptr, VL, ldvl, VR, ldvr, info);
#else
    return rocblas_status_not_implemented;
#endif
}

rocblas_status rocsolver_zgeev_64(rocblas_handle handle,
                                  const rocblas_evect jobvl,
                                  const rocblas_evect jobvr,
                                  const int64_t n,
                                  rocblas_double_complex* A,
                                  const int64_t lda,
                                  rocblas_double_complex* W,
                                  rocblas_double_complex* VL,
                                  const int64_t ldvl,
                                  rocblas_double_complex* VR,
                                  const int64_t ldvr,
                                  int64_t* info)
{
#if defined(ROCSOLVER_ENABLE_GEEV) && defined(HAVE_ROCBLAS_64)
    return rocsolver::rocsolver_geev_impl<rocblas_double_complex, int64_t>(
        handle, jobvl, jobvr, n, A, lda, W, nullptr, VL, ldvl, VR, ldvr, info);
#else
    return rocblas_status_not_implemented;
#endif
}

} // extern "C"
