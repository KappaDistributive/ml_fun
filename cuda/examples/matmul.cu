// C = A * B for square matrices: naive kernel vs. shared-memory tiling.
#include <cmath>
#include <vector>
#include "common.cuh"

constexpr int TILE = 16;

__global__ void matmul_naive(const float* A, const float* B, float* C, int n) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= n || col >= n) return;
  float acc = 0.0f;
  for (int k = 0; k < n; ++k) acc += A[row * n + k] * B[k * n + col];
  C[row * n + col] = acc;
}

__global__ void matmul_tiled(const float* A, const float* B, float* C, int n) {
  __shared__ float As[TILE][TILE];
  __shared__ float Bs[TILE][TILE];
  int row = blockIdx.y * TILE + threadIdx.y;
  int col = blockIdx.x * TILE + threadIdx.x;
  float acc = 0.0f;
  for (int t = 0; t < (n + TILE - 1) / TILE; ++t) {
    int ac = t * TILE + threadIdx.x, br = t * TILE + threadIdx.y;
    As[threadIdx.y][threadIdx.x] = (row < n && ac < n) ? A[row * n + ac] : 0.0f;
    Bs[threadIdx.y][threadIdx.x] = (br < n && col < n) ? B[br * n + col] : 0.0f;
    __syncthreads();
    for (int k = 0; k < TILE; ++k) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
    __syncthreads();
  }
  if (row < n && col < n) C[row * n + col] = acc;
}

int main() {
  print_device();
  const int n = 100;  // deliberately not a multiple of TILE
  std::vector<float> A(n * n), B(n * n), C(n * n), ref(n * n, 0.0f);
  for (int i = 0; i < n * n; ++i) { A[i] = float(i % 13) / 13.0f; B[i] = float(i % 7) / 7.0f; }
  for (int i = 0; i < n; ++i)
    for (int k = 0; k < n; ++k)
      for (int j = 0; j < n; ++j) ref[i * n + j] += A[i * n + k] * B[k * n + j];

  size_t bytes = n * n * sizeof(float);
  float *dA, *dB, *dC;
  CUDA_CHECK(cudaMalloc(&dA, bytes));
  CUDA_CHECK(cudaMalloc(&dB, bytes));
  CUDA_CHECK(cudaMalloc(&dC, bytes));
  CUDA_CHECK(cudaMemcpy(dA, A.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dB, B.data(), bytes, cudaMemcpyHostToDevice));

  dim3 block(TILE, TILE);
  dim3 grid((n + TILE - 1) / TILE, (n + TILE - 1) / TILE);
  bool ok = true;
  for (int v = 0; v < 2; ++v) {
    CUDA_CHECK(cudaMemset(dC, 0, bytes));
    if (v == 0) matmul_naive<<<grid, block>>>(dA, dB, dC, n);
    else matmul_tiled<<<grid, block>>>(dA, dB, dC, n);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaMemcpy(C.data(), dC, bytes, cudaMemcpyDeviceToHost));
    float max_err = 0.0f;
    for (int i = 0; i < n * n; ++i) max_err = std::fmax(max_err, std::fabs(C[i] - ref[i]));
    bool pass = max_err < 1e-3f;
    ok &= pass;
    std::printf("%-12s max_err=%.2e  %s\n", v == 0 ? "naive" : "tiled", max_err, pass ? "OK" : "FAIL");
  }
  cudaFree(dA); cudaFree(dB); cudaFree(dC);
  return ok ? 0 : 1;
}
