#include <arm_neon.h>
#include <omp.h>
#include <iostream>
#include <iomanip>
#include <vector>
#include <cstddef>
#include <cmath>

constexpr long ITERATIONS = 50000000;
constexpr std::size_t N = 16 * 1024 * 1024;
constexpr int REPEATS = 10;

volatile float checksum = 0.0f;

// Capacidad aritmetica FP32 vectorial.
double benchmark_fma(int threads)
{
    float result = 0.0f;
    double start = omp_get_wtime();

    #pragma omp parallel num_threads(threads) reduction(+:result)
    {
        float32x4_t a = vdupq_n_f32(0.9999999f);
        float32x4_t b = vdupq_n_f32(0.000001f);

        float32x4_t x0 = vdupq_n_f32(0.1f);
        float32x4_t x1 = vdupq_n_f32(0.2f);
        float32x4_t x2 = vdupq_n_f32(0.3f);
        float32x4_t x3 = vdupq_n_f32(0.4f);
        float32x4_t x4 = vdupq_n_f32(0.5f);
        float32x4_t x5 = vdupq_n_f32(0.6f);
        float32x4_t x6 = vdupq_n_f32(0.7f);
        float32x4_t x7 = vdupq_n_f32(0.8f);

        for (long i = 0; i < ITERATIONS; ++i)
        {
            x0 = vfmaq_f32(x0, a, b);
            x1 = vfmaq_f32(x1, a, b);
            x2 = vfmaq_f32(x2, a, b);
            x3 = vfmaq_f32(x3, a, b);
            x4 = vfmaq_f32(x4, a, b);
            x5 = vfmaq_f32(x5, a, b);
            x6 = vfmaq_f32(x6, a, b);
            x7 = vfmaq_f32(x7, a, b);
        }

        float32x4_t sum = vaddq_f32(
            vaddq_f32(
                vaddq_f32(x0, x1),
                vaddq_f32(x2, x3)
            ),
            vaddq_f32(
                vaddq_f32(x4, x5),
                vaddq_f32(x6, x7)
            )
        );

        alignas(16) float values[4];
        vst1q_f32(values, sum);

        for (float value : values)
            result += value;
    }

    double elapsed = omp_get_wtime() - start;

    checksum = result;

    double flops =
        double(threads) * ITERATIONS * 8 * 4 * 2;

    return flops / elapsed / 1e9;
}

// Ancho de banda de memoria: Triad.
double benchmark_triad(
    float* a,
    const float* b,
    const float* c,
    float scalar,
    int threads)
{
    double start = omp_get_wtime();

    #pragma omp parallel for simd num_threads(threads) schedule(static)
    for (std::size_t i = 0; i < N; ++i)
        a[i] = b[i] + scalar * c[i];

    double elapsed = omp_get_wtime() - start;

    checksum = a[N / 2];

    double bytes = 3.0 * N * sizeof(float);

    return bytes / elapsed / 1e9;
}

int main(int argc, char**)
{
    omp_set_dynamic(0);

    int threads = 0;

    #pragma omp parallel
    {
        #pragma omp single
        threads = omp_get_num_threads();
    }

    std::vector<float> a(N);
    std::vector<float> b(N);
    std::vector<float> c(N);

    #pragma omp parallel for schedule(static)
    for (std::size_t i = 0; i < N; ++i)
    {
        a[i] = 0.0f;
        b[i] = 1.0f;
        c[i] = 2.0f;
    }

    std::cout << std::fixed << std::setprecision(6);

    std::cout
        << "threads,test,repetition,value,unit\n";

    if (argc == 1) {
    // Calentamiento FP32.
    benchmark_fma(threads);

    for (int r = 1; r <= REPEATS; ++r)
    {
        double value = benchmark_fma(threads);

        std::cout << threads << ",FMA,"
                  << r << "," << value
                  << ",GFLOP/s\n";
    }

    }

    // Calentamiento de memoria.
    for (int r = 0; r < 3; ++r)
        benchmark_triad(
            a.data(), b.data(), c.data(), 3.0f, threads);

    for (int r = 1; r <= REPEATS; ++r)
    {
        double value = benchmark_triad(
            a.data(), b.data(), c.data(),
            3.0f + 0.01f * r, threads);

        std::cout << threads << ",Triad,"
                  << r << "," << value
                  << ",GB/s\n";
    }

    return 0;
}
