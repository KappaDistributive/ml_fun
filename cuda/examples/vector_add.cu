// c[i] = a[i] + b[i]: one thread per element, grid-stride loop.
#include <cmath>
#include <vector>
#include "common.cuh"

__global__ void vector_add(const float* a, const float* b, float* c, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
    c[i] = a[i] + b[i];
}

int main() {
  print_device();
  const int n = 1 << 20;
  std::vector<float> a(n), b(n), c(n);
  for (int i = 0; i < n; ++i) { a[i] = float(i); b[i] = 2.0f * i; }

  float *da, *db, *dc;
  CUDA_CHECK(cudaMalloc(&da, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&db, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dc, n * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(da, a.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(db, b.data(), n * sizeof(float), cudaMemcpyHostToDevice));

  const int threads = 256, blocks = 64;
  vector_add<<<blocks, threads>>>(da, db, dc, n);
  CUDA_CHECK_LAUNCH();
  CUDA_CHECK(cudaMemcpy(c.data(), dc, n * sizeof(float), cudaMemcpyDeviceToHost));

  for (int i = 0; i < n; ++i)
    if (std::fabs(c[i] - 3.0f * i) > 1e-3f) { std::printf("FAIL at %d: %f\n", i, c[i]); return 1; }
  std::printf("vector_add: OK (%d elements)\n", n);

  cudaFree(da); cudaFree(db); cudaFree(dc);
  return 0;
}
