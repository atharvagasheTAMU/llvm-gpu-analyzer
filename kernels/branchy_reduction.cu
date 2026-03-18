// branchy_reduction.cu
// Naive parallel reduction - the canonical warp-divergence anti-pattern.
//
// Each step halves the active thread count with an explicit if-condition:
//   if (tid % stride == 0) { sdata[tid] += sdata[tid + stride/2]; }
//
// Divergence: HIGH
//   In SIMT execution all 32 threads in a warp execute the same instruction.
//   The predicate (tid % stride == 0) evaluates differently across threads:
//
//     Step 1 (stride=2) : 16 of 32 threads active  -> 50 % warp efficiency
//     Step 2 (stride=4) :  8 of 32 threads active  -> 25 %
//     Step 3 (stride=8) :  4 of 32 threads active  -> 12.5 %
//     Step 4 (stride=16):  2 of 32 threads active  ->  6.25 %
//
//   Average warp efficiency over 4 steps ≈ 24 %.
//
// Better alternative: warp shuffle reduction eliminates all branches.
//   val += __shfl_down_sync(0xffffffff, val, 16);
//   val += __shfl_down_sync(0xffffffff, val,  8);
//   ...
//
// Compile to IR:
//   clang++ -x cuda -nocudainc -nocudalib --cuda-gpu-arch=sm_86
//           -S -emit-llvm branchy_reduction.cu -o branchy_reduction.ll

#include <cuda_runtime.h>

__global__ void naive_reduction(float* data, int n) {
    __shared__ float sdata[256];

    unsigned int tid = threadIdx.x;
    unsigned int i   = blockIdx.x * blockDim.x + threadIdx.x;

    sdata[tid] = (i < (unsigned)n) ? data[i] : 0.0f;
    __syncthreads();

    // Divergent reduction - the classic anti-pattern
    if (tid % 2  == 0) { sdata[tid] += sdata[tid + 1];  } __syncthreads();
    if (tid % 4  == 0) { sdata[tid] += sdata[tid + 2];  } __syncthreads();
    if (tid % 8  == 0) { sdata[tid] += sdata[tid + 4];  } __syncthreads();
    if (tid % 16 == 0) { sdata[tid] += sdata[tid + 8];  } __syncthreads();
    if (tid % 32 == 0) { sdata[tid] += sdata[tid + 16]; } __syncthreads();

    if (tid == 0) data[blockIdx.x] = sdata[0];
}
