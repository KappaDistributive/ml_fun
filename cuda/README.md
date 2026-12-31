# CUDA playground

Plain CUDA C++ that builds with **nvcc** on a machine with an NVIDIA GPU, and with a
**CPU simulator** (`cudasim/`) everywhere else, e.g. on an Apple Silicon Mac.
Sources contain no simulator-specific code.

```sh
make            # build examples/*.cu -> build/
make run        # build and run all of them
make CUDASIM=1  # force the simulator even if nvcc exists (rebuild after `make clean`)
bin/cucc -O2 my_kernel.cu -o build/my_kernel   # single file, nvcc-style flags
```

`bin/cucc` uses nvcc when it's on `PATH` (or in `$CUDA_HOME/bin`), otherwise the
simulator. `CUDASIM=1` / `CUDASIM=0` forces the backend. In simulator mode it drops
GPU-only flags (`-arch`, `-gencode`, `-lineinfo`, ...), rewrites `k<<<g, b, smem>>>(...)`
and `extern __shared__ T x[];` into plain C++ (line numbers unchanged, so errors point
at your `.cu`), and compiles with `clang++ -std=c++20` against stand-ins for
`<cuda_runtime.h>`.

## What the simulator does

- Every CUDA thread in a block is a real OS thread, so `__syncthreads()`, shared
  memory, atomics and races behave as on a GPU. Threads that `return` early don't
  deadlock the threads still waiting at a barrier.
- Warp intrinsics work: `__shfl_sync`, `__shfl_{up,down,xor}_sync`, `__ballot_sync`,
  `__any_sync`, `__all_sync`, `__syncwarp` (warps are 32 consecutive linear thread
  ids, as on hardware).
- Runtime API: malloc/memcpy/memset (incl. managed and symbol variants), errors
  and `cudaGetLastError`, device properties, streams and events (events time on
  the wall clock).
- Launch validation: more than 1024 threads per block, or more than 48 KB of
  dynamic shared memory, sets `cudaErrorInvalidConfiguration` /
  `cudaErrorInvalidValue`, as on a GPU.

## Limits

- **Timings mean nothing.** Blocks run one after another, and barriers cost
  microseconds instead of nanoseconds. Use it to check correctness, not speed.
- Warp intrinsics ignore their `mask`: every live lane of the warp must call them.
- No warp-divergence or memory-coalescing model, no texture/surface memory,
  cooperative groups, dynamic parallelism, cuBLAS/cuDNN, or PTX/inline asm.
- On the simulator, "device" pointers are ordinary host memory, so dereferencing
  one on the host works there but crashes on a real GPU. Always `cudaMemcpy`.
- `__CUDA_ARCH__` / `__CUDACC__` are not defined; `CUDASIM` is.

## Editor (clangd)

`.clangd` makes clangd parse `.cu`/`.cuh` files in clang's own CUDA mode, without
the CUDA SDK and against `cudasim/include`. You get real CUDA diagnostics (calling a
host function from a kernel, wrong launch arguments, ...) plus completion for the
simulator API. In that mode `cudasim.h` maps the qualifiers to clang's attributes
and marks its intrinsics `__host__ __device__`. The include path in `.clangd` is
absolute, so update it if you move the repo. On a machine with a CUDA toolkit,
replace `-nocudainc -nocudalib` with `--cuda-path=/usr/local/cuda` and drop the
`-include`/`-I` lines.
