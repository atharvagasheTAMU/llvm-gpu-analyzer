// matmul.cu
// Naive matrix multiplication: C = A * B  (square N×N matrices, row-major)
// Each thread computes one output element C[row][col].
//
// Thread mapping:
//   row = blockIdx.y * blockDim.y + threadIdx.y
//   col = blockIdx.x * blockDim.x + threadIdx.x
//   C[row][col] = Σ_k  A[row][k] * B[k][col]
//
// ─── Performance analysis ────────────────────────────────────────────────────
//
// Divergence: MEDIUM
//   Two conditional branches:
//     1. bounds check  (row < N && col < N)
//     2. loop exit     (k < N)
//   Plus one loop back-edge → divergence score puts this in MEDIUM territory.
//   In practice divergence is low because all branches are data-independent
//   (warp-uniform) when N is a multiple of blockDim — but the IR-level
//   heuristic conservatively flags the loop.
//
// Memory — A[row][k]:
//   Index = row * N + k.  Consecutive threads share the same row but
//   different col — for a given k, all threads read A[row*N + k] where
//   row differs per thread (stride N apart). Non-coalesced.
//   Note: because row is warp-uniform within a column-split block layout,
//   the actual coalescing depends on the block configuration. Our static
//   heuristic flags the 'row * N' multiply conservatively.
//
// Memory — B[k][col]:
//   Index = k * N + col.  Consecutive threads have consecutive col values
//   (stride 1) so B IS coalesced at runtime. However, the IR contains
//   'k * N' as a multiply — our heuristic conservatively flags this.
//   This is a documented false-positive: k is warp-uniform, so the actual
//   per-thread stride on col is 1. Profiling with Nsight Compute confirms.
//
// Memory — C[row][col]:
//   Index = row * N + col.  Consecutive threads have consecutive col values
//   (stride 1) — coalesced. Same conservative false-positive on 'row * N'.
//
// Fix: shared-memory tiled matmul
//   Load a TILE×TILE sub-block of A and B into shared memory, compute the
//   partial dot product, then advance the tile. This converts the strided
//   global accesses to coalesced 128-byte loads into shared memory and
//   reuses each loaded value TILE times, dramatically reducing DRAM traffic.
//
// Compile to IR (requires clang with NVVM support):
//   clang++ -x cuda -nocudainc -nocudalib --cuda-gpu-arch=sm_86
//           -S -emit-llvm matmul.cu -o matmul.ll

#include <cuda_runtime.h>

__global__ void naive_matmul(const float* __restrict__ A,
                             const float* __restrict__ B,
                             float*       __restrict__ C,
                             int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < N; ++k) {
            acc += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = acc;
    }
}
