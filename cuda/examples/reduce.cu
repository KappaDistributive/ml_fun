// Sum of an array, three ways:
//   1. shared-memory tree reduction with __syncthreads (dynamic shared memory)
//   2. warp-shuffle reduction (__shfl_down_sync), one atomicAdd per warp
//   3. a naive atomicAdd per element, for comparison
#include <vector>
#include "common.cuh"

__global__ void reduce_shared(const int* in, int* out, int n) {
  extern __shared__ int sdata[];
  unsigned tid = threadIdx.x;
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  sdata[tid] = i < n ? in[i] : 0;
  __syncthreads();
  for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) sdata[tid] += sdata[tid + s];
    __syncthreads();
  }
  if (tid == 0) atomicAdd(out, sdata[0]);
}

__device__ int warp_sum(int v) {
  for (int offset = warpSize / 2; offset > 0; offset /= 2)
    v += __shfl_down_sync(0xffffffff, v, offset);
  return v;
}

__global__ void reduce_warp(const int* in, int* out, int n) {
  int sum = 0;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
    sum += in[i];
  sum = warp_sum(sum);
  if ((threadIdx.x & (warpSize - 1)) == 0) atomicAdd(out, sum);
}

__global__ void reduce_atomic(const int* in, int* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) atomicAdd(out, in[i]);
}

int main() {
  print_device();
  const int n = 1 << 16;
  std::vector<int> h(n);
  long long expected = 0;
  for (int i = 0; i < n; ++i) { h[i] = i % 7 - 3; expected += h[i]; }

  int *din, *dout;
  CUDA_CHECK(cudaMalloc(&din, n * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&dout, sizeof(int)));
  CUDA_CHECK(cudaMemcpy(din, h.data(), n * sizeof(int), cudaMemcpyHostToDevice));

  const int threads = 256;
  const int blocks = (n + threads - 1) / threads;
  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  auto run = [&](const char* name, auto launch_fn) {
    CUDA_CHECK(cudaMemset(dout, 0, sizeof(int)));
    cudaEventRecord(start);
    launch_fn();
    CUDA_CHECK_LAUNCH();
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    int got = 0;
    CUDA_CHECK(cudaMemcpy(&got, dout, sizeof(int), cudaMemcpyDeviceToHost));
    std::printf("%-14s sum=%d expected=%lld  %s  (%.2f ms)\n", name, got, expected,
                got == expected ? "OK" : "FAIL", ms);
    return got == expected;
  };

  bool ok = true;
  ok &= run("shared-tree", [&] { reduce_shared<<<blocks, threads, threads * sizeof(int)>>>(din, dout, n); });
  ok &= run("warp-shuffle", [&] { reduce_warp<<<64, threads>>>(din, dout, n); });
  ok &= run("atomic-only", [&] { reduce_atomic<<<blocks, threads>>>(din, dout, n); });

  cudaEventDestroy(start); cudaEventDestroy(stop);
  cudaFree(din); cudaFree(dout);
  return ok ? 0 : 1;
}
