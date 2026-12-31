// cudasim.h — run CUDA C++ kernels on the CPU.
//
// Only included in simulator builds: `bin/cucc` puts cudasim/include on the
// include path (so <cuda_runtime.h> resolves here) and rewrites the launch
// syntax `k<<<grid, block[, smem[, stream]]>>>(args)` into
// `cudasim::launch(k, grid, block, ...)(args)`. With real nvcc none of this is
// used, so sources stay plain CUDA.
//
// Execution model:
//   * every CUDA thread of a block is an OS thread, so __syncthreads(), warp
//     shuffles and data races behave like they do on a GPU (minus timing);
//   * blocks run one after another (static __shared__ arrays are function-level
//     statics, so two blocks cannot be in flight at once);
//   * launches are synchronous; streams and events exist for API compatibility.
//   * warp intrinsics ignore their mask: every live lane of the warp must call.
#pragma once

#define CUDASIM 1

// Editor support. clangd parses .cu files in clang's CUDA mode (see ../.clangd),
// where the launch syntax and host/device checks are built in but the CUDA SDK
// headers are missing. In that mode, map the qualifiers onto clang's own
// attributes and take the built-in index variables from clang. Simulator
// builds compile plain C++ and never see __CUDA__.
#if defined(__clang__) && defined(__CUDA__)
#define CUDASIM_CLANG_CUDA 1
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#define __constant__ __attribute__((constant))
#define __shared__ __attribute__((shared))
#define __managed__ __attribute__((managed))
#define __forceinline__ inline __attribute__((always_inline))
#define __noinline__ __attribute__((noinline))
#define __align__(n) alignas(n)
#define __launch_bounds__(...) __attribute__((launch_bounds(__VA_ARGS__)))
#include <__clang_cuda_builtin_vars.h>
#endif

#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <thread>
#include <type_traits>
#include <vector>

// In editor mode every simulator function counts as host+device, so kernels
// may call the intrinsics below without host/device mismatch errors.
#ifdef CUDASIM_CLANG_CUDA
#pragma clang force_cuda_host_device begin
#endif

// ---------------------------------------------------------------------------
// Qualifiers
// ---------------------------------------------------------------------------
#ifndef CUDASIM_CLANG_CUDA
#define __global__
#define __device__
#define __host__
#define __constant__
#define __shared__ static
#define __managed__
#define __forceinline__ inline
#define __noinline__ __attribute__((noinline))
#define __align__(n) alignas(n)
#define __launch_bounds__(...)
#endif

// ---------------------------------------------------------------------------
// Built-in types and variables
// ---------------------------------------------------------------------------
struct uint3 {
  unsigned x = 0, y = 0, z = 0;
};

struct dim3 {
  unsigned x, y, z;
  constexpr dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
  constexpr dim3(uint3 v) : x(v.x), y(v.y), z(v.z) {}
};

#define CUDASIM_VEC2(T, N) struct N##2 { T x, y; }; \
  inline N##2 make_##N##2(T x, T y) { return {x, y}; }
#define CUDASIM_VEC3(T, N) struct N##3 { T x, y, z; }; \
  inline N##3 make_##N##3(T x, T y, T z) { return {x, y, z}; }
#define CUDASIM_VEC4(T, N) struct alignas(4 * sizeof(T)) N##4 { T x, y, z, w; }; \
  inline N##4 make_##N##4(T x, T y, T z, T w) { return {x, y, z, w}; }
CUDASIM_VEC2(float, float) CUDASIM_VEC3(float, float) CUDASIM_VEC4(float, float)
CUDASIM_VEC2(int, int) CUDASIM_VEC3(int, int) CUDASIM_VEC4(int, int)
CUDASIM_VEC2(double, double) CUDASIM_VEC3(double, double)
inline uint3 make_uint3(unsigned x, unsigned y, unsigned z) { return {x, y, z}; }

#ifndef CUDASIM_CLANG_CUDA
inline thread_local uint3 threadIdx;
inline thread_local uint3 blockIdx;
inline thread_local dim3 blockDim;
inline thread_local dim3 gridDim;
constexpr int warpSize = 32;
#endif

// ---------------------------------------------------------------------------
// Runtime API: errors, devices, memory, streams, events
// ---------------------------------------------------------------------------
enum cudaError_t {
  cudaSuccess = 0,
  cudaErrorInvalidValue = 1,
  cudaErrorMemoryAllocation = 2,
  cudaErrorInvalidConfiguration = 9,
  cudaErrorInvalidDevice = 101,
};
using cudaError = cudaError_t;

enum cudaMemcpyKind {
  cudaMemcpyHostToHost = 0,
  cudaMemcpyHostToDevice = 1,
  cudaMemcpyDeviceToHost = 2,
  cudaMemcpyDeviceToDevice = 3,
  cudaMemcpyDefault = 4,
};

struct CUstream_st {};
using cudaStream_t = CUstream_st*;
struct CUevent_st {
  std::chrono::steady_clock::time_point t;
};
using cudaEvent_t = CUevent_st*;

struct cudaDeviceProp {
  char name[256];
  size_t totalGlobalMem;
  size_t sharedMemPerBlock;
  int regsPerBlock;
  int warpSize;
  int maxThreadsPerBlock;
  int maxThreadsDim[3];
  int maxGridSize[3];
  int multiProcessorCount;
  int maxThreadsPerMultiProcessor;
  int clockRate;
  int major;
  int minor;
};

namespace cudasim {
constexpr unsigned kMaxThreadsPerBlock = 1024;
constexpr size_t kSharedMemPerBlock = 48 * 1024;
inline thread_local cudaError_t last_error = cudaSuccess;
inline cudaError_t fail(cudaError_t e) { return last_error = e; }
}  // namespace cudasim

inline const char* cudaGetErrorString(cudaError_t e) {
  switch (e) {
    case cudaSuccess: return "no error";
    case cudaErrorInvalidValue: return "invalid argument";
    case cudaErrorMemoryAllocation: return "out of memory";
    case cudaErrorInvalidConfiguration: return "invalid configuration argument";
    case cudaErrorInvalidDevice: return "invalid device ordinal";
  }
  return "unknown error";
}
inline const char* cudaGetErrorName(cudaError_t e) {
  switch (e) {
    case cudaSuccess: return "cudaSuccess";
    case cudaErrorInvalidValue: return "cudaErrorInvalidValue";
    case cudaErrorMemoryAllocation: return "cudaErrorMemoryAllocation";
    case cudaErrorInvalidConfiguration: return "cudaErrorInvalidConfiguration";
    case cudaErrorInvalidDevice: return "cudaErrorInvalidDevice";
  }
  return "cudaErrorUnknown";
}
inline cudaError_t cudaGetLastError() {
  cudaError_t e = cudasim::last_error;
  cudasim::last_error = cudaSuccess;
  return e;
}
inline cudaError_t cudaPeekAtLastError() { return cudasim::last_error; }

#ifdef CUDASIM_CLANG_CUDA
// clang lowers k<<<g, b, smem, stream>>>(...) to one of these.
extern "C" cudaError_t cudaConfigureCall(dim3, dim3, size_t = 0, cudaStream_t = nullptr);
extern "C" unsigned __cudaPushCallConfiguration(dim3, dim3, size_t = 0, void* = nullptr);
#endif

inline cudaError_t cudaGetDeviceCount(int* n) { *n = 1; return cudaSuccess; }
inline cudaError_t cudaSetDevice(int d) {
  return d == 0 ? cudaSuccess : cudasim::fail(cudaErrorInvalidDevice);
}
inline cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
inline cudaError_t cudaDeviceReset() { return cudaSuccess; }
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int d) {
  if (d != 0) return cudasim::fail(cudaErrorInvalidDevice);
  *p = {};
  std::snprintf(p->name, sizeof p->name, "cudasim (CPU)");
  p->totalGlobalMem = size_t(8) << 30;
  p->sharedMemPerBlock = cudasim::kSharedMemPerBlock;
  p->regsPerBlock = 65536;
  p->warpSize = warpSize;
  p->maxThreadsPerBlock = cudasim::kMaxThreadsPerBlock;
  p->maxThreadsDim[0] = 1024; p->maxThreadsDim[1] = 1024; p->maxThreadsDim[2] = 64;
  p->maxGridSize[0] = 0x7fffffff; p->maxGridSize[1] = 65535; p->maxGridSize[2] = 65535;
  p->multiProcessorCount = int(std::max(1u, std::thread::hardware_concurrency()));
  p->maxThreadsPerMultiProcessor = 2048;
  p->major = 0;
  p->minor = 0;
  return cudaSuccess;
}

inline cudaError_t cudaMalloc(void** p, size_t n) {
  // Round up so aligned_alloc accepts it; 256 B matches cudaMalloc's alignment.
  *p = std::aligned_alloc(256, std::max<size_t>(256, (n + 255) / 256 * 256));
  return *p ? cudaSuccess : cudasim::fail(cudaErrorMemoryAllocation);
}
template <class T> cudaError_t cudaMalloc(T** p, size_t n) {
  return cudaMalloc(reinterpret_cast<void**>(p), n);
}
inline cudaError_t cudaMallocManaged(void** p, size_t n, unsigned = 1) { return cudaMalloc(p, n); }
template <class T> cudaError_t cudaMallocManaged(T** p, size_t n, unsigned f = 1) {
  return cudaMallocManaged(reinterpret_cast<void**>(p), n, f);
}
inline cudaError_t cudaMallocHost(void** p, size_t n) { return cudaMalloc(p, n); }
template <class T> cudaError_t cudaMallocHost(T** p, size_t n) {
  return cudaMalloc(reinterpret_cast<void**>(p), n);
}
inline cudaError_t cudaFree(void* p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaFreeHost(void* p) { std::free(p); return cudaSuccess; }

inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t n, cudaMemcpyKind) {
  std::memmove(dst, src, n);
  return cudaSuccess;
}
inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind k,
                                   cudaStream_t = nullptr) {
  return cudaMemcpy(dst, src, n, k);
}
inline cudaError_t cudaMemset(void* p, int v, size_t n) { std::memset(p, v, n); return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void* p, int v, size_t n, cudaStream_t = nullptr) {
  return cudaMemset(p, v, n);
}
template <class T>
cudaError_t cudaMemcpyToSymbol(T& symbol, const void* src, size_t n, size_t offset = 0,
                               cudaMemcpyKind = cudaMemcpyHostToDevice) {
  std::memcpy(reinterpret_cast<char*>(&symbol) + offset, src, n);
  return cudaSuccess;
}
template <class T>
cudaError_t cudaMemcpyFromSymbol(void* dst, const T& symbol, size_t n, size_t offset = 0,
                                 cudaMemcpyKind = cudaMemcpyDeviceToHost) {
  std::memcpy(dst, reinterpret_cast<const char*>(&symbol) + offset, n);
  return cudaSuccess;
}

inline cudaError_t cudaStreamCreate(cudaStream_t* s) { *s = new CUstream_st; return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t s) { delete s; return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }

inline cudaError_t cudaEventCreate(cudaEvent_t* e) { *e = new CUevent_st; return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t e) { delete e; return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t = nullptr) {
  e->t = std::chrono::steady_clock::now();
  return cudaSuccess;
}
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t a, cudaEvent_t b) {
  *ms = std::chrono::duration<float, std::milli>(b->t - a->t).count();
  return cudaSuccess;
}

// ---------------------------------------------------------------------------
// Kernel execution engine
// ---------------------------------------------------------------------------
namespace cudasim {

struct LaunchContext {
  unsigned nthreads = 0;                          // threads per block
  std::optional<std::barrier<>> block_bar;        // __syncthreads
  std::unique_ptr<std::optional<std::barrier<>>[]> warp_bars;  // shuffles, __syncwarp
  std::vector<uint64_t> lane_slots;               // one exchange slot per thread
  std::vector<std::byte> dyn_smem;                // extern __shared__
};

inline thread_local LaunchContext* ctx = nullptr;
inline thread_local unsigned tid_linear = 0;

inline void* dynamic_smem() { return ctx ? ctx->dyn_smem.data() : nullptr; }

template <class Body>
inline void run_grid(dim3 grid, dim3 block, size_t smem, Body&& body) {
  const unsigned long long nthreads = 1ull * block.x * block.y * block.z;
  const unsigned long long nblocks = 1ull * grid.x * grid.y * grid.z;
  if (nthreads == 0 || nblocks == 0 || nthreads > kMaxThreadsPerBlock || block.z > 64 ||
      grid.y > 65535 || grid.z > 65535) {
    std::fprintf(stderr, "cudasim: invalid launch config grid=(%u,%u,%u) block=(%u,%u,%u)\n",
                 grid.x, grid.y, grid.z, block.x, block.y, block.z);
    fail(cudaErrorInvalidConfiguration);
    return;
  }
  if (smem > kSharedMemPerBlock) {
    std::fprintf(stderr, "cudasim: %zu B dynamic shared memory exceeds %zu B\n", smem,
                 kSharedMemPerBlock);
    fail(cudaErrorInvalidValue);
    return;
  }

  LaunchContext c;
  c.nthreads = unsigned(nthreads);
  const unsigned nwarps = (c.nthreads + warpSize - 1) / warpSize;
  c.warp_bars = std::make_unique<std::optional<std::barrier<>>[]>(nwarps);
  c.lane_slots.assign(c.nthreads, 0);
  c.dyn_smem.assign(smem + 16, std::byte{0});

  // Reset the per-block barriers while every worker is parked between blocks.
  auto rearm = [&c, nwarps]() noexcept {
    c.block_bar.emplace(c.nthreads);
    for (unsigned w = 0; w < nwarps; ++w) {
      unsigned lanes = std::min<unsigned>(warpSize, c.nthreads - w * warpSize);
      c.warp_bars[w].emplace(lanes);
    }
  };
  std::barrier between_blocks(c.nthreads, rearm);

  auto worker = [&](unsigned t) {
    ctx = &c;
    tid_linear = t;
    blockDim = block;
    gridDim = grid;
    threadIdx = {t % block.x, (t / block.x) % block.y, t / (block.x * block.y)};
    for (unsigned long long b = 0; b < nblocks; ++b) {
      between_blocks.arrive_and_wait();
      blockIdx = {unsigned(b % grid.x), unsigned((b / grid.x) % grid.y),
                  unsigned(b / (1ull * grid.x * grid.y))};
      body();
      // A finished thread no longer takes part in this block's barriers, so
      // threads that `return` early don't deadlock the ones still syncing.
      c.block_bar->arrive_and_drop();
      c.warp_bars[t / warpSize]->arrive_and_drop();
    }
    ctx = nullptr;
  };

  std::vector<std::thread> pool;
  pool.reserve(c.nthreads);
  for (unsigned t = 0; t < c.nthreads; ++t) pool.emplace_back(worker, t);
  for (auto& th : pool) th.join();
}

template <class... P>
struct Launch {
  void (*kernel)(P...);
  dim3 grid, block;
  size_t smem;
  template <class... A>
  void operator()(A&&... args) const {
    static_assert(sizeof...(A) == sizeof...(P), "kernel launched with wrong number of arguments");
    run_grid(grid, block, smem, [&] { kernel(args...); });
  }
};

template <class... P>
Launch<P...> launch(void (*kernel)(P...), dim3 grid, dim3 block, size_t smem = 0,
                    cudaStream_t = nullptr) {
  return {kernel, grid, block, smem};
}

// Warp helpers. Every lane deposits its value, the warp meets at a barrier,
// lanes read, and the warp meets again before the slots may be reused.
inline unsigned lane_id() { return tid_linear % warpSize; }
inline unsigned warp_base() { return tid_linear - lane_id(); }
inline unsigned warp_size_live() {
  return std::min<unsigned>(warpSize, ctx->nthreads - warp_base());
}
inline std::barrier<>& warp_bar() { return *ctx->warp_bars[tid_linear / warpSize]; }

template <class T, class SrcFn>
T warp_exchange(T v, SrcFn src_lane) {
  static_assert(sizeof(T) <= sizeof(uint64_t) && std::is_trivially_copyable_v<T>,
                "warp shuffles need a trivially copyable type of at most 8 bytes");
  if (!ctx) return v;
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(T));
  ctx->lane_slots[tid_linear] = bits;
  warp_bar().arrive_and_wait();
  int src = src_lane(int(lane_id()));
  T out = v;
  if (src >= 0 && unsigned(src) < warp_size_live()) {
    uint64_t got = ctx->lane_slots[warp_base() + src];
    std::memcpy(&out, &got, sizeof(T));
  }
  warp_bar().arrive_and_wait();
  return out;
}

template <class T>
T atomic_cas_op(T* addr, auto op) {
  using Bits = std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>;
  static_assert(sizeof(T) == sizeof(Bits));
  Bits* p = reinterpret_cast<Bits*>(addr);
  Bits old = __atomic_load_n(p, __ATOMIC_RELAXED);
  for (;;) {
    T cur, next;
    std::memcpy(&cur, &old, sizeof(T));
    next = op(cur);
    Bits nb;
    std::memcpy(&nb, &next, sizeof(T));
    if (__atomic_compare_exchange_n(p, &old, nb, true, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED))
      return cur;
  }
}

}  // namespace cudasim

// ---------------------------------------------------------------------------
// Device intrinsics
// ---------------------------------------------------------------------------
inline void __syncthreads() {
  if (cudasim::ctx) cudasim::ctx->block_bar->arrive_and_wait();
}
inline void __syncwarp(unsigned = 0xffffffffu) {
  if (cudasim::ctx) cudasim::warp_bar().arrive_and_wait();
}
inline void __threadfence() { std::atomic_thread_fence(std::memory_order_seq_cst); }
inline void __threadfence_block() { std::atomic_thread_fence(std::memory_order_seq_cst); }

template <class T> T __shfl_sync(unsigned, T v, int src, int width = warpSize) {
  return cudasim::warp_exchange(v, [=](int lane) { return (lane & ~(width - 1)) + (src % width); });
}
template <class T> T __shfl_down_sync(unsigned, T v, unsigned delta, int width = warpSize) {
  return cudasim::warp_exchange(v, [=](int lane) {
    int s = lane + int(delta);
    return (s / width == lane / width) ? s : lane;
  });
}
template <class T> T __shfl_up_sync(unsigned, T v, unsigned delta, int width = warpSize) {
  return cudasim::warp_exchange(v, [=](int lane) {
    int s = lane - int(delta);
    return (s >= 0 && s / width == lane / width) ? s : lane;
  });
}
template <class T> T __shfl_xor_sync(unsigned, T v, int mask, int width = warpSize) {
  return cudasim::warp_exchange(v, [=](int lane) {
    int s = lane ^ mask;
    return (s / width == lane / width) ? s : lane;
  });
}
inline unsigned __ballot_sync(unsigned, int pred) {
  if (!cudasim::ctx) return pred ? 1u : 0u;
  unsigned result = 0;
  for (int i = 0; i < warpSize; ++i) {
    int p = __shfl_sync(0xffffffffu, pred ? 1 : 0, i);
    if (unsigned(i) < cudasim::warp_size_live() && p) result |= 1u << i;
  }
  return result;
}
inline int __any_sync(unsigned m, int pred) { return __ballot_sync(m, pred) != 0; }
inline int __all_sync(unsigned m, int pred) {
  unsigned live = cudasim::ctx ? cudasim::warp_size_live() : 1;
  unsigned full = live == 32 ? 0xffffffffu : ((1u << live) - 1);
  return __ballot_sync(m, pred) == full;
}
inline unsigned __activemask() {
  unsigned live = cudasim::ctx ? cudasim::warp_size_live() : 1;
  return live == 32 ? 0xffffffffu : ((1u << live) - 1);
}

// Atomics (return the old value, like CUDA).
template <class T> T atomicAdd(T* a, T v) {
  if constexpr (std::is_floating_point_v<T>) return cudasim::atomic_cas_op(a, [v](T x) { return x + v; });
  else return __atomic_fetch_add(a, v, __ATOMIC_SEQ_CST);
}
template <class T> T atomicSub(T* a, T v) { return __atomic_fetch_sub(a, v, __ATOMIC_SEQ_CST); }
template <class T> T atomicAnd(T* a, T v) { return __atomic_fetch_and(a, v, __ATOMIC_SEQ_CST); }
template <class T> T atomicOr(T* a, T v) { return __atomic_fetch_or(a, v, __ATOMIC_SEQ_CST); }
template <class T> T atomicXor(T* a, T v) { return __atomic_fetch_xor(a, v, __ATOMIC_SEQ_CST); }
template <class T> T atomicExch(T* a, T v) {
  if constexpr (std::is_floating_point_v<T>) return cudasim::atomic_cas_op(a, [v](T) { return v; });
  else return __atomic_exchange_n(a, v, __ATOMIC_SEQ_CST);
}
template <class T> T atomicMax(T* a, T v) {
  return cudasim::atomic_cas_op(a, [v](T x) { return x < v ? v : x; });
}
template <class T> T atomicMin(T* a, T v) {
  return cudasim::atomic_cas_op(a, [v](T x) { return v < x ? v : x; });
}
template <class T> T atomicCAS(T* a, T compare, T v) {
  __atomic_compare_exchange_n(a, &compare, v, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
  return compare;  // holds the old value either way
}
inline unsigned atomicInc(unsigned* a, unsigned limit) {
  return cudasim::atomic_cas_op(a, [limit](unsigned x) { return x >= limit ? 0u : x + 1; });
}
inline unsigned atomicDec(unsigned* a, unsigned limit) {
  return cudasim::atomic_cas_op(a, [limit](unsigned x) { return (x == 0 || x > limit) ? limit : x - 1; });
}

// Math helpers that CUDA provides as device functions.
inline int min(int a, int b) { return a < b ? a : b; }
inline int max(int a, int b) { return a > b ? a : b; }
inline unsigned min(unsigned a, unsigned b) { return a < b ? a : b; }
inline unsigned max(unsigned a, unsigned b) { return a > b ? a : b; }
inline long long min(long long a, long long b) { return a < b ? a : b; }
inline long long max(long long a, long long b) { return a > b ? a : b; }
inline float min(float a, float b) { return std::fmin(a, b); }
inline float max(float a, float b) { return std::fmax(a, b); }
inline double min(double a, double b) { return std::fmin(a, b); }
inline double max(double a, double b) { return std::fmax(a, b); }
inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
inline double rsqrt(double x) { return 1.0 / std::sqrt(x); }
inline float __expf(float x) { return std::exp(x); }
inline float __logf(float x) { return std::log(x); }
inline float __sinf(float x) { return std::sin(x); }
inline float __cosf(float x) { return std::cos(x); }
inline float __powf(float x, float y) { return std::pow(x, y); }
inline float __fdividef(float x, float y) { return x / y; }
inline float __saturatef(float x) { return std::fmin(1.0f, std::fmax(0.0f, x)); }
inline int __float2int_rn(float x) { return int(std::nearbyint(x)); }
inline int __popc(unsigned x) { return __builtin_popcount(x); }
inline int __popcll(unsigned long long x) { return __builtin_popcountll(x); }
inline int __clz(int x) { return x == 0 ? 32 : __builtin_clz(unsigned(x)); }
inline int __ffs(int x) { return __builtin_ffs(x); }
template <class T> T __ldg(const T* p) { return *p; }

#ifdef CUDASIM_CLANG_CUDA
#pragma clang force_cuda_host_device end
#endif
