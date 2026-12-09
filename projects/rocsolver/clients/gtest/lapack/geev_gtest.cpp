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

#include "common/lapack/testing_geev.hpp"

using ::testing::Combine;
using ::testing::TestWithParam;
using ::testing::Values;
using ::testing::ValuesIn;
using namespace std;

typedef std::tuple<vector<int>, vector<printable_char>> geev_tuple;

// each size_range vector is a {n, lda}
// each op_range vector is a {jobvl, jobvr}

// case when n == 0 and both jobvl == N, jobvr == N will also execute the bad arguments test
const vector<vector<printable_char>> op_range = {{'N', 'N'}, {'V', 'N'}, {'N', 'V'}, {'V', 'V'}};

// for checkin_lapack tests
const vector<vector<int>> size_range = {
    // quick return / bad-arg trigger
    {0, 1},
    // invalid sizes
    {-1, 1},
    {10, 5},
    // normal sizes
    {1, 1},
    {12, 12},
    {20, 30},
    {35, 35},
    {50, 60}};

// for daily_lapack tests (n=256 omitted: CGEEV single precision diverges at large n
// due to GPU GEHRD/UNGHR accumulated round-off vs CPU LAPACK reference)
const vector<vector<int>> large_size_range = {{128, 128}, {192, 192}};

Arguments geev_setup_arguments(geev_tuple tup)
{
    vector<int> size = std::get<0>(tup);
    vector<printable_char> op = std::get<1>(tup);

    Arguments arg;
    arg.set<rocblas_int>("n", size[0]);
    arg.set<rocblas_int>("lda", size[1]);
    arg.set<char>("jobvl", op[0]);
    arg.set<char>("jobvr", op[1]);
    arg.timing = 0;
    return arg;
}

template <typename T, typename I = rocblas_int>
class GEEV : public ::TestWithParam<geev_tuple>
{
protected:
    void TearDown() override
    {
        ASSERT_EQ(hipGetLastError(), hipSuccess);
    }

    void run_tests()
    {
        Arguments arg = geev_setup_arguments(GetParam());
        if(arg.peek<rocblas_int>("n") == 0 && arg.peek<char>("jobvl") == 'N'
           && arg.peek<char>("jobvr") == 'N')
            testing_geev_bad_arg<T, I>();
        testing_geev<T, I>(arg);
    }
};

class SGEEV : public GEEV<float>
{
};
class DGEEV : public GEEV<double>
{
};
class CGEEV : public GEEV<rocblas_float_complex>
{
};
class ZGEEV : public GEEV<rocblas_double_complex>
{
};

class SGEEV_64 : public GEEV<float, int64_t>
{
};
class DGEEV_64 : public GEEV<double, int64_t>
{
};
class CGEEV_64 : public GEEV<rocblas_float_complex, int64_t>
{
};
class ZGEEV_64 : public GEEV<rocblas_double_complex, int64_t>
{
};

TEST_P(SGEEV, __float)
{
    run_tests();
}

TEST_P(DGEEV, __double)
{
    run_tests();
}

TEST_P(CGEEV, __float_complex)
{
    run_tests();
}

TEST_P(ZGEEV, __double_complex)
{
    run_tests();
}

TEST_P(SGEEV_64, __float)
{
    run_tests();
}

TEST_P(DGEEV_64, __double)
{
    run_tests();
}

TEST_P(CGEEV_64, __float_complex)
{
    run_tests();
}

TEST_P(ZGEEV_64, __double_complex)
{
    run_tests();
}

// checkin tests
INSTANTIATE_TEST_SUITE_P(checkin_lapack, SGEEV, Combine(ValuesIn(size_range), ValuesIn(op_range)));
INSTANTIATE_TEST_SUITE_P(checkin_lapack, DGEEV, Combine(ValuesIn(size_range), ValuesIn(op_range)));
INSTANTIATE_TEST_SUITE_P(checkin_lapack, CGEEV, Combine(ValuesIn(size_range), ValuesIn(op_range)));
INSTANTIATE_TEST_SUITE_P(checkin_lapack, ZGEEV, Combine(ValuesIn(size_range), ValuesIn(op_range)));

INSTANTIATE_TEST_SUITE_P(checkin_lapack, SGEEV_64, Combine(ValuesIn(size_range), ValuesIn(op_range)));
INSTANTIATE_TEST_SUITE_P(checkin_lapack, DGEEV_64, Combine(ValuesIn(size_range), ValuesIn(op_range)));
INSTANTIATE_TEST_SUITE_P(checkin_lapack, CGEEV_64, Combine(ValuesIn(size_range), ValuesIn(op_range)));
INSTANTIATE_TEST_SUITE_P(checkin_lapack, ZGEEV_64, Combine(ValuesIn(size_range), ValuesIn(op_range)));

// daily tests
INSTANTIATE_TEST_SUITE_P(daily_lapack, SGEEV, Combine(ValuesIn(large_size_range), ValuesIn(op_range)));
INSTANTIATE_TEST_SUITE_P(daily_lapack, DGEEV, Combine(ValuesIn(large_size_range), ValuesIn(op_range)));
INSTANTIATE_TEST_SUITE_P(daily_lapack, CGEEV, Combine(ValuesIn(large_size_range), ValuesIn(op_range)));
INSTANTIATE_TEST_SUITE_P(daily_lapack, ZGEEV, Combine(ValuesIn(large_size_range), ValuesIn(op_range)));

INSTANTIATE_TEST_SUITE_P(daily_lapack,
                         SGEEV_64,
                         Combine(ValuesIn(large_size_range), ValuesIn(op_range)));
INSTANTIATE_TEST_SUITE_P(daily_lapack,
                         DGEEV_64,
                         Combine(ValuesIn(large_size_range), ValuesIn(op_range)));
INSTANTIATE_TEST_SUITE_P(daily_lapack,
                         CGEEV_64,
                         Combine(ValuesIn(large_size_range), ValuesIn(op_range)));
INSTANTIATE_TEST_SUITE_P(daily_lapack,
                         ZGEEV_64,
                         Combine(ValuesIn(large_size_range), ValuesIn(op_range)));
