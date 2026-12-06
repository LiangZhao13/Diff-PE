#include <complex>
#include <vector>
#include <cstdint>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

template <typename T>
void thomas_batch_impl(
    int64_t B,
    int64_t N,
    const std::complex<T>* dl,
    const std::complex<T>* d,
    const std::complex<T>* du,
    const std::complex<T>* rhs,
    std::complex<T>* x)
{
    if (B <= 0 || N <= 0) return;

    #ifdef _OPENMP
    #pragma omp parallel if (B > 1)
    #endif
    {
        std::vector<std::complex<T>> c_prime(N);
        std::vector<std::complex<T>> y_prime(N);

        #ifdef _OPENMP
        #pragma omp for schedule(static)
        #endif
        for (int64_t b = 0; b < B; ++b) {
            const std::complex<T>* dl_b = dl + b * (N - 1);
            const std::complex<T>* d_b = d + b * N;
            const std::complex<T>* du_b = du + b * (N - 1);
            const std::complex<T>* rhs_b = rhs + b * N;
            std::complex<T>* x_b = x + b * N;

            if (N == 1) {
                x_b[0] = rhs_b[0] / d_b[0];
                continue;
            }

            std::complex<T> denom = d_b[0];
            c_prime[0] = du_b[0] / denom;
            y_prime[0] = rhs_b[0] / denom;

            for (int64_t i = 1; i < N - 1; ++i) {
                const std::complex<T> a = dl_b[i - 1];
                denom = d_b[i] - a * c_prime[i - 1];
                c_prime[i] = du_b[i] / denom;
                y_prime[i] = (rhs_b[i] - a * y_prime[i - 1]) / denom;
            }

            {
                const int64_t i = N - 1;
                const std::complex<T> a = dl_b[i - 1];
                denom = d_b[i] - a * c_prime[i - 1];
                y_prime[i] = (rhs_b[i] - a * y_prime[i - 1]) / denom;
            }

            x_b[N - 1] = y_prime[N - 1];
            for (int64_t i = N - 2; i >= 0; --i) {
                x_b[i] = y_prime[i] - c_prime[i] * x_b[i + 1];
            }
        }
    }
}

}  // namespace

extern "C" {

void solve_tridiag_complex128(
    int64_t B,
    int64_t N,
    const double* dl,
    const double* d,
    const double* du,
    const double* rhs,
    double* x)
{
    thomas_batch_impl<double>(
        B,
        N,
        reinterpret_cast<const std::complex<double>*>(dl),
        reinterpret_cast<const std::complex<double>*>(d),
        reinterpret_cast<const std::complex<double>*>(du),
        reinterpret_cast<const std::complex<double>*>(rhs),
        reinterpret_cast<std::complex<double>*>(x));
}

void solve_tridiag_complex64(
    int64_t B,
    int64_t N,
    const float* dl,
    const float* d,
    const float* du,
    const float* rhs,
    float* x)
{
    thomas_batch_impl<float>(
        B,
        N,
        reinterpret_cast<const std::complex<float>*>(dl),
        reinterpret_cast<const std::complex<float>*>(d),
        reinterpret_cast<const std::complex<float>*>(du),
        reinterpret_cast<const std::complex<float>*>(rhs),
        reinterpret_cast<std::complex<float>*>(x));
}

}  // extern "C"
