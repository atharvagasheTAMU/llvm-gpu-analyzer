// strided_access.cu
// Kernel demonstrating strided (non-coalesced) global memory access.
//
// Thread i reads data[i * stride] instead of data[i].
// When stride > 1, consecutive threads access addresses that are
// stride * sizeof(float) bytes apart.
//
// Memory access: NON-COALESCED
//   Ideal case  (stride=1): one 128-byte L2 transaction covers all 32 threads.
//   Stride = 4 : 32 separate, spaced-16-byte transactions -> ~32x bandwidth waste.
//   Stride = 32: 32 transactions of 4 bytes each  -> 1/32 of peak bandwidth.
//
//   A common real-world culprit: AoS (Array-of-Structs) layout.
//     struct Particle { float x, y, z, w; };
//     float x = particles[tid].x;   // stride 4 through the struct field x
//   Fix: transpose to SoA (Struct-of-Arrays):
//     float x = xs[tid];            // stride 1
//
// Divergence: LOW
//   One bounds check only.
//
// Compile to IR:
//   clang++ -x cuda -nocudainc -nocudalib --cuda-gpu-arch=sm_86
//           -S -emit-llvm strided_access.cu -o strided_access.ll

#include <cuda_runtime.h>

__global__ void strided_read(const float* __restrict__ data,
                             float*       __restrict__ out,
                             int stride,
                             int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        // Non-coalesced read: index = tid * stride
        out[tid] = data[tid * stride] * 2.0f;
    }
}
