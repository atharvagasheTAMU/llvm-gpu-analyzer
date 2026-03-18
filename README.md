# GPU Kernel Analyzer

A command-line tool that reads LLVM IR produced from CUDA/GPU kernels and
reports two performance risks statically, without running the code:

- **Warp divergence** – conditional branches that cause threads in a warp to
  serialise, reducing effective GPU throughput.
- **Non-coalesced memory access** – strided GEP index patterns that break
  the 128-byte warp memory transaction and collapse bandwidth by up to 32×.

```
$ gpu-analyzer kernels/branchy_reduction.ll

[HIGH  ]  naive_reduction
           Conditional branches  : 4
           Diagnosis: High conditional branch density. In SIMT execution
           each divergent 'br i1' forces the warp to serialise both paths …

[WARN  ]  strided_read
           Issue type           : NON_COALESCED_LOAD
           Detail: GEP index uses a runtime multiply (e.g. tid * stride).
           Threads in a warp access addresses stride*4 bytes apart …
```

---

## Why LLVM IR?

CUDA source hides the performance structure. LLVM IR makes it explicit:

| Pattern                          | CUDA source            | LLVM IR signal                              |
|----------------------------------|------------------------|---------------------------------------------|
| Divergent branch                 | `if (tid % stride == 0)` | `br i1 %cmp` with per-thread condition    |
| Non-coalesced load               | `data[tid * stride]`   | `GEP … mul i64 %tid64, %stride64`          |
| Redundant global load            | repeated `arr[i]` read | same `ptr` operand loaded multiple times    |

The tool works on any `.ll` (human-readable IR) or `.bc` (bitcode) file,
including kernels written for any GPU target.

---

## Repository Layout

```
gpu-analyzer/
├── CMakeLists.txt          – CMake build (requires LLVM ≥ 15)
├── include/
│   ├── DivergenceAnalysis.h
│   └── MemoryAccessAnalysis.h
├── src/
│   ├── main.cpp            – CLI entry point, IR loader
│   ├── DivergenceAnalysis.cpp
│   └── MemoryAccessAnalysis.cpp
├── kernels/
│   ├── vec_add.cu / .ll           – coalesced, low divergence (baseline)
│   ├── branchy_reduction.cu / .ll – HIGH divergence (naive reduction)
│   ├── strided_access.cu / .ll    – NON-COALESCED load (AoS pattern)
│   └── matmul.cu / .ll            – MEDIUM divergence + loop back-edge + NON-COALESCED A/C
├── docs/
│   └── design.md           – analysis design, limitations, extensions
└── results/
    ├── vec_add_output.txt
    ├── branchy_reduction_output.txt
    ├── strided_access_output.txt
    └── matmul_output.txt
```

---

## Build

### Prerequisites

| Requirement | Minimum | Notes |
|-------------|---------|-------|
| LLVM        | 15      | Must include development headers and CMake config |
| CMake       | 3.20    | |
| C++ compiler| C++17   | MSVC 2022, GCC 11, Clang 14 all work |

#### Install LLVM

**Windows** – download the official LLVM installer from
[releases.llvm.org](https://releases.llvm.org/), e.g. `LLVM-18.1.8-win64.exe`.
Install to `C:\Program Files\LLVM`.

```powershell
# Verify
"C:\Program Files\LLVM\bin\llvm-config.exe" --version
```

**Ubuntu / Debian**

```bash
sudo apt install llvm-18-dev libclang-18-dev cmake build-essential
```

**macOS (Homebrew)**

```bash
brew install llvm cmake
```

---

### Configure and Build

**Windows (PowerShell + MSVC via Visual Studio 2022)**

```powershell
cmake -S . -B build `
      -DLLVM_DIR="C:/Program Files/LLVM/lib/cmake/llvm" `
      -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
```

Binary output: `build\Release\gpu-analyzer.exe`

**Linux / macOS**

```bash
cmake -S . -B build \
      -DLLVM_DIR=$(llvm-config-18 --cmakedir) \
      -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

Binary output: `build/gpu-analyzer`

---

## Usage

```
gpu-analyzer <file.ll> [--divergence | --memory | --all]

  <file.ll>     LLVM IR (.ll) or bitcode (.bc) file
  --divergence  Warp divergence analysis only
  --memory      Memory access analysis only
  --all         Both analyses (default)
```

### Run the included examples

```bash
# Baseline: coalesced access, one bounds-check branch
./build/gpu-analyzer kernels/vec_add.ll

# High divergence: classic naive reduction anti-pattern
./build/gpu-analyzer kernels/branchy_reduction.ll

# Non-coalesced: strided load via runtime multiply in GEP index
./build/gpu-analyzer kernels/strided_access.ll

# Naive matmul: loop back-edge + non-coalesced A access + heuristic flag on B
./build/gpu-analyzer kernels/matmul.ll

# Divergence only
./build/gpu-analyzer kernels/branchy_reduction.ll --divergence
```

Pre-computed outputs for all three are in `results/`.

---

### Generate your own IR from CUDA source

If you have `clang` with NVVM support:

```bash
clang++ -x cuda -nocudainc -nocudalib \
        --cuda-gpu-arch=sm_86 \
        -S -emit-llvm kernels/vec_add.cu -o kernels/vec_add_new.ll
```

If you have `nvcc` (generates PTX rather than LLVM IR, but useful for comparison):

```bash
nvcc --ptx -arch=sm_86 kernels/vec_add.cu -o kernels/vec_add.ptx
```

---

## Sample Output

### vec_add.ll — Healthy kernel

```
[LOW   ]  vec_add
           Conditional branches  : 1
           Loop back-edges       : 0
           Diagnosis: Low branch complexity. Warp utilisation should remain
           high for typical inputs.

[OK    ]  vec_add
           Issue type           : COALESCED_OK
           Count                : 2
           Detail: No strided GEP patterns detected.
```

### branchy_reduction.ll — Divergence hotspot

```
[HIGH  ]  naive_reduction
           Basic blocks          : 9
           Conditional branches  : 4
           Loop back-edges       : 0
           Diagnosis: High conditional branch density. In SIMT execution
           each divergent 'br i1' forces the warp to serialise both paths,
           halving effective throughput per divergent step …
```

**Why this kernel is problematic at IR level:**

```llvm
; Each step is a separate divergent branch:
  %rem1 = urem i32 %tid, 2
  %cmp1 = icmp eq i32 %rem1, 0
  br i1 %cmp1, label %step1_active, label %step2_gate   ; ← warp splits here
```

**Fix:** Replace with `__shfl_down_sync()` intrinsics — they operate within
the warp without branching.

### strided_access.ll — Memory bandwidth collapse

```
[WARN  ]  strided_read
           Issue type           : NON_COALESCED_LOAD
           Count                : 1
           Detail: GEP index uses a runtime multiply (e.g. tid * stride).
           Threads in a warp access addresses stride*4 bytes apart …
```

**Why this kernel is problematic at IR level:**

```llvm
  ; The index for the load GEP contains a mul:
  %strided_idx = mul i64 %gtid64, %stride64   ; ← analyzer detects this
  %psrc        = getelementptr inbounds float, ptr %data, i64 %strided_idx
  %val         = load float, ptr %psrc, align 4
```

**Fix:** Transpose the data layout from AoS (Array-of-Structs) to SoA
(Struct-of-Arrays) so consecutive threads read consecutive elements.

### matmul.ll — Loop + non-coalesced A access

```
[MEDIUM]  naive_matmul
           Basic blocks          : 6
           Conditional branches  : 2
           Loop back-edges       : 1
           Diagnosis: Moderate branching. The k-loop contributes a
           back-edge; branches are warp-uniform when N % blockDim == 0.

[WARN  ]  naive_matmul
           Issue type           : NON_COALESCED_LOAD
           Count                : 2
           Detail: GEP index uses a runtime multiply. A[row*N+k]: row
           differs per thread (stride N). B[k*N+col]: conservative
           false-positive — k is warp-uniform, col is stride-1 (coalesced
           at runtime). Confirm with Nsight Compute.
```

**Why this kernel matters for interviews:**

The naive matmul is the entry point for almost every GPU performance
conversation. The standard fix — shared-memory tiling — reuses each loaded
value TILE times, reducing DRAM traffic by a factor of TILE and achieving
>80 % of theoretical FP32 throughput on Ampere/Hopper GPUs.

**IR-level signal for the loop:**

```llvm
loop_header:
  %k   = phi i32 [ 0, %loop_init ], [ %k_next, %loop_body ]
  %acc = phi float [ 0.0, %loop_init ], [ %acc_new, %loop_body ]
  %cmp_k = icmp slt i32 %k, %N
  br i1 %cmp_k, label %loop_body, label %store_result

loop_body:
  ...
  br label %loop_header    ; ← back-edge: loop_body → loop_header
```

---

## Architecture

```
  kernel.cu  ──clang/nvcc──►  kernel.ll
                                  │
                           parseIRFile()
                                  │
                           llvm::Module
                          /              \
               Divergence              MemoryAccess
               Analysis                Analysis
                 │                         │
                 └──────── Report ─────────┘
```

**Key LLVM APIs used:**

| Task | API |
|------|-----|
| Load IR file | `llvm::parseIRFile()` |
| Iterate functions | `for (auto& F : Module)` |
| Iterate instructions | `for (auto& I : BasicBlock)` |
| Detect conditional branch | `llvm::BranchInst::isConditional()` |
| Inspect GEP indices | `GetElementPtrInst::idx_begin/end()` |
| Detect multiply in index | `llvm::BinaryOperator + Instruction::Mul` |

---

## Design Decisions and Trade-offs

See [`docs/design.md`](docs/design.md) for the full design note.

Key trade-offs in brief:

- **Heuristic, not formal** – a `mul` in a GEP index is a strong signal for
  non-unit stride but not a proof. Explicitly calling it a heuristic in the
  output is intentional; it is defensible in an interview and honest to the
  user.
- **Linear back-edge detection** – uses textual BB order rather than a
  dominance tree. This is simpler to implement, works well for the kernels in
  this repo, and is a clear extension point to discuss.
- **Address-space agnostic** – does not distinguish `addrspace(1)` (global)
  from `addrspace(3)` (shared). Flagging a shared-memory strided access is
  technically a false positive. Noted as a known limitation.

---

## Extending the Tool

The codebase is structured so each analysis is a self-contained class.
Adding a new pass means:

1. Create `include/NewAnalysis.h` with a `run()` and `printReport()`.
2. Create `src/NewAnalysis.cpp` with the implementation.
3. Add the new class to `src/main.cpp`.

Suggested next analysis: **Occupancy limiter** – count the number of live
values at each point in a function as a register-pressure proxy.
High register pressure reduces the number of warps a SM can schedule,
lowering latency-hiding effectiveness.

---

## Resume Bullet

> Built a C++ LLVM IR analysis tool for GPU kernels (NVVM IR / CUDA) that
> statically detects warp divergence and non-coalesced memory access patterns
> by walking LLVM IR data structures; validated on three kernels including a
> classic naive reduction anti-pattern.

---

## Interview Talking Points

**Q: Why LLVM IR and not source analysis?**
At source level an `if` or array subscript gives no information about
whether the condition is warp-uniform or whether the index is unit-stride.
At IR level these are explicit: a `br i1 %cond` and a GEP index that
contains a `mul` are directly inspectable without executing the code.

**Q: How accurate is the heuristic?**
It is conservative — it will flag a `mul` in a GEP index even when the
stride is `1` at runtime. In a real workflow the output is a starting point
for profiling with Nsight Compute, not a final verdict. The design doc
lists every known limitation explicitly.

**Q: What would you do next?**
The most impactful extension is address-space awareness: currently the tool
treats shared memory (addrspace 3) and global memory (addrspace 1) the same.
Global-memory non-coalescing is expensive; shared-memory bank conflicts are
a different problem. Distinguishing them eliminates the false-positive class.

**Q: Why LLVM passes rather than a script on PTX?**
PTX is already partly optimised and architecture-specific. LLVM IR is
target-independent, machine-independent, and directly produced by
`clang++`. Working at IR level means the analysis port to any LLVM-targeted
GPU backend (AMDGPU, SPIR-V) for free.
