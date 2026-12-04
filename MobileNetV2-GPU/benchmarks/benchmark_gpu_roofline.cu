#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "%s\n", cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

constexpr int BLOCKS = 128;
constexpr int THREADS = 128;
constexpr int ITERATIONS = 8192;
constexpr int REPEATS = 10;
constexpr int N = 16 * 1024 * 1024;

__global__ void benchmark_fma(float* out)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    float x[8];

    #pragma unroll
    for (int j = 0; j < 8; ++j)
        x[j] = 0.1f * (j + 1) + tid * 1e-7f;

    #pragma unroll 1
    for (int i = 0; i < ITERATIONS; ++i)
    {
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            x[j] = __fmaf_rn(x[j], 0.9999999f, 0.000001f);
    }

    float sum = 0;

    #pragma unroll
    for (int j = 0; j < 8; ++j)
        sum += x[j];

    out[tid] = sum;
}

__global__ void initialize(float* a, float* b, float* c)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < N)
    {
        a[i] = 0.0f;
        b[i] = 1.0f + (i % 1024) * 0.001f;
        c[i] = 2.0f;
    }
}

__global__ void benchmark_triad(
    float* a, const float* b,
    const float* c, float scalar)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < N)
        a[i] = b[i] + scalar * c[i];
}

int main()
{
    CHECK(cudaSetDevice(0));

    float *out, *a, *b, *c;

    CHECK(cudaMalloc(&out, BLOCKS * THREADS * sizeof(float)));
    CHECK(cudaMalloc(&a, N * sizeof(float)));
    CHECK(cudaMalloc(&b, N * sizeof(float)));
    CHECK(cudaMalloc(&c, N * sizeof(float)));

    int grid = (N + 255) / 256;

    initialize<<<grid, 256>>>(a, b, c);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;

    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    printf("test,repetition,value,unit\n");

    benchmark_fma<<<BLOCKS, THREADS>>>(out);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    for (int r = 1; r <= REPEATS; ++r)
    {
        CHECK(cudaEventRecord(start));

        benchmark_fma<<<BLOCKS, THREADS>>>(out);

        CHECK(cudaGetLastError());
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));

        float ms;
        CHECK(cudaEventElapsedTime(&ms, start, stop));

        double flops = double(BLOCKS) * THREADS
                     * ITERATIONS * 8 * 2;

        printf("FMA,%d,%.6f,GFLOP/s\n",
               r, flops / (ms * 1e6));
    }

    for (int r = 0; r < 3; ++r)
        benchmark_triad<<<grid, 256>>>(a, b, c, 3.0f);

    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    for (int r = 1; r <= REPEATS; ++r)
    {
        CHECK(cudaEventRecord(start));

        benchmark_triad<<<grid, 256>>>(
            a, b, c, 3.0f + 0.01f * r);

        CHECK(cudaGetLastError());
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));

        float ms;
        CHECK(cudaEventElapsedTime(&ms, start, stop));

        double bytes = 3.0 * N * sizeof(float);

        printf("Triad,%d,%.6f,GB/s\n",
               r, bytes / (ms * 1e6));
    }

    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));

    CHECK(cudaFree(out));
    CHECK(cudaFree(a));
    CHECK(cudaFree(b));
    CHECK(cudaFree(c));

    return 0;
}
