# Design Notes: GPU Kernel Analyzer

## Problem Statement

GPU kernels achieve peak performance only when two conditions are met:

1. **Warp utilisation is high** – all 32 threads in a warp execute the same
   instruction at every clock cycle.
2. **Memory transactions are coalesced** – a warp's 32 load/store requests
   collapse into a single 128-byte L2 transaction.

Both conditions are easy to violate accidentally, and neither is visible at
the CUDA source level. This tool operates on LLVM IR (the compiler's
intermediate representation) where the access patterns are explicit and
inspectable without running the code.

---

## Architecture

```
┌─────────────┐   clang/nvcc   ┌───────────┐
│  kernel.cu  │ ─────────────► │ kernel.ll │
└─────────────┘                └─────┬─────┘
                                     │  parseIRFile()
                               ┌─────▼─────────────────┐
                               │  llvm::Module          │
                               └──────┬─────────────────┘
                              iterate │ Functions / BBs / Instructions
                    ┌─────────────────┴──────────────────────┐
                    │                                         │
             ┌──────▼──────┐                        ┌────────▼────────┐
             │  Divergence  │                        │  MemoryAccess   │
             │  Analysis    │                        │  Analysis       │
             └──────┬──────┘                        └────────┬────────┘
                    │                                         │
             ┌──────▼──────────────────────────────────────▼──┐
             │                  Text Report                     │
             └──────────────────────────────────────────────────┘
```

---

## Analysis 1: Warp Divergence

### What the pass measures

For every non-declaration function:

| Metric | LLVM API | Why |
|--------|----------|-----|
| Conditional branches | `BranchInst::isConditional()` | Each divergent `br i1` serialises paths in a warp |
| Loop back-edges | Successor appears earlier in linear BB order | Loops with data-dependent trip counts cause persistent divergence |

### Scoring

```
score = conditional_branches + back_edges * 2
```

Back-edges are weighted ×2 because a loop that iterates N times while
threads disagree on N creates N×(serialisation overhead), not just 1×.

| Score | Risk   |
|-------|--------|
| ≥ 6   | HIGH   |
| 2–5   | MEDIUM |
| 0–1   | LOW    |

### Why IR level is useful

At source level, an `if` can look harmless. At IR level you can see
exactly which basic blocks are guarded by a `br i1 %cond` and trace
whether `%cond` is uniform (same for all threads in a warp) or not.
The tool conservatively flags all conditional branches and lets the user
decide based on domain knowledge whether they are warp-uniform.

---

## Analysis 2: Memory Access Coalescing

### The fundamental rule

A warp of 32 threads issues a 128-byte coalesced transaction when all
threads access addresses inside a naturally aligned 128-byte window.
This requires consecutive threads to access consecutive 4-byte (float)
addresses — i.e. a **unit-stride** index.

### What the pass detects

For each `load` / `store`, the pass walks the pointer's definition chain:

```
LoadInst
  └─ GetElementPtrInst
       └─ index operand
            └─ BinaryOperator (Mul or Shl)  ← detected
                 ├─ non-constant operand    ← confirmed runtime stride
                 └─ ...
```

A GEP index that contains a runtime `mul` (or `shl`, which compilers use
for power-of-two strides) means the per-thread address offset is not
constant — it scales with a variable (the stride). This breaks coalescing
when adjacent threads carry different stride multiples.

The pass also peels `sext`/`zext` casts: compilers typically widen a
32-bit thread index to 64 bits before the GEP, so the chain looks like
`sext (mul i32 %tid, %stride)` — the pass handles this correctly.

### Repeated-load detection

Any `llvm::Value*` pointer loaded more than once within the same function
is flagged as a `REPEATED_LOAD`. This is a signal that a value fetched
from (potentially global) memory could be cached in a register or shared
memory to save bandwidth.

---

## Limitations and Accuracy

This is a **heuristic** analysis, not a formal proof:

- A `mul` in a GEP index does not always mean non-coalesced access.
  If the multiplier is `1` at runtime, access is fine. The pass cannot
  know runtime values, so it conservatively flags the pattern.
- Shared memory (`addrspace(3)`) and constant memory (`addrspace(4)`)
  have different coalescing rules; the pass does not currently
  distinguish address spaces.
- The back-edge heuristic uses linear textual order, not dominance trees.
  It can produce false positives for certain structured IR patterns.

These limitations are intentional scope decisions for a 4-day project.
Each one is a clear extension point, and explaining the trade-offs
confidently in an interview is more valuable than silently over-engineering.

---

## Extension Ideas (Stretch Goals)

1. **Address-space awareness** – skip shared/constant memory, flag
   `addrspace(1)` (global) loads specifically.
2. **Dominance-based back-edge detection** – use `llvm::DominatorTree` for
   precise loop detection instead of linear-order heuristic.
3. **Warp-uniformity inference** – trace whether a branch condition is
   derived solely from `llvm.nvvm.read.ptx.sreg.ctaid.*` (block-uniform)
   vs. `tid.*` (per-thread divergent).
4. **LLVM transformation pass** – convert the analysis into a proper
   `llvm::FunctionPass` that can be run via `opt -load`.
5. **HTML report** – emit structured JSON or HTML output for CI integration.
