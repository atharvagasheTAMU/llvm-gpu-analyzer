// vec_add.cu
// Simple element-wise vector addition: out[i] = a[i] + b[i]
//
// Memory access: COALESCED
//   global_tid = blockIdx.x * blockDim.x + threadIdx.x
//   Thread i reads a[i], b[i] and writes out[i].
//   Consecutive threads touch consecutive 4-byte floats -> one 128-byte
//   transaction covers an entire warp.
//
// Divergence:   LOW
//   A single bounds-check branch (idx < n). When n is a multiple of
//   blockDim.x every thread in a warp takes the same path.
//
// Compile to IR:
//   clang++ -x cuda -nocudainc -nocudalib --cuda-gpu-arch=sm_86
//           -S -emit-llvm vec_add.cu -o vec_add.ll
//   -- or --
//   nvcc --cuda -arch sm_86 -ptx vec_add.cu   (produces PTX, not LLVM IR)

#include <cuda_runtime.h>

__global__ void vec_add(const float* __restrict__ a,
                        const float* __restrict__ b,
                        float*       __restrict__ out,
                        int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n)
        out[idx] = a[idx] + b[idx];
}

// Host driver (optional for testing without GPU)
#ifndef DEVICE_ONLY
int main() {
    const int N = 1 << 20;
    float *h_a, *h_b, *h_out;
    float *d_a, *d_b, *d_out;

    h_a   = new float[N];
    h_b   = new float[N];
    h_out = new float[N];

    for (int i = 0; i < N; i++) { h_a[i] = static_cast<float>(i); h_b[i] = 1.0f; }

    cudaMalloc(&d_a,   N * sizeof(float));
    cudaMalloc(&d_b,   N * sizeof(float));
    cudaMalloc(&d_out, N * sizeof(float));

    cudaMemcpy(d_a, h_a, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, N * sizeof(float), cudaMemcpyHostToDevice);

    int blockSize = 256;
    int gridSize  = (N + blockSize - 1) / blockSize;
    vec_add<<<gridSize, blockSize>>>(d_a, d_b, d_out, N);

    cudaMemcpy(h_out, d_out, N * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(d_a); cudaFree(d_b); cudaFree(d_out);
    delete[] h_a; delete[] h_b; delete[] h_out;
    return 0;
}
#endif
