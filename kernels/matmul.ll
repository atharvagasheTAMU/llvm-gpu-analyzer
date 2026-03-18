; ModuleID = 'matmul'
; source_filename = "matmul.cu"
;
; ─────────────────────────────────────────────────────────────────────────────
; naive_matmul  –  C[row][col] = Σ_k  A[row][k] * B[k][col]
;
; Divergence profile : MEDIUM
;   Two conditional branches + one loop back-edge.
;   Branches are data-independent (warp-uniform) when N % blockDim == 0,
;   but the IR-level heuristic conservatively scores the loop.
;
; Memory profile : NON-COALESCED (A and C) + heuristic flag on B
;
;   A[row * N + k]  → 'mul i64 %row64, %N64' in GEP index
;     Consecutive threads have different row values (stride N apart). True
;     non-coalesced access.
;
;   B[k * N + col]  → 'mul i64 %k64, %N64' in GEP index
;     At runtime k is warp-uniform and col provides the stride-1 variation,
;     so B IS coalesced. Our heuristic flags the multiply conservatively.
;     This is a known, documented false-positive; Nsight Compute confirms
;     full coalescing for B in practice.
;
;   C[row * N + col] → 'mul i64 %row64, %N64' in GEP index
;     Same situation as A: row varies per thread → stride N → non-coalesced.
;
; Recommended fix: shared-memory tiled matmul
;   Load TILE×TILE tiles of A and B into __shared__ memory with coalesced
;   128-byte transactions, accumulate the partial dot product in registers,
;   and advance the tile. Each global load is reused TILE times, converting
;   O(N³) global memory traffic to O(N³/TILE) transactions.
; ─────────────────────────────────────────────────────────────────────────────

target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define void @naive_matmul(ptr %A, ptr %B, ptr %C, i32 %N) {
entry:
  %tidy  = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %tidx  = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %bidy  = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
  %bidx  = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %bdimy = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
  %bdimx = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()

  %row_blk = mul i32 %bidy, %bdimy
  %row     = add i32 %row_blk, %tidy
  %col_blk = mul i32 %bidx, %bdimx
  %col     = add i32 %col_blk, %tidx

  ; ── Bounds check (conditional branch 1) ────────────────────────────────────
  %cmp_row    = icmp slt i32 %row, %N
  %cmp_col    = icmp slt i32 %col, %N
  %in_bounds  = and i1 %cmp_row, %cmp_col
  br i1 %in_bounds, label %loop_init, label %exit

loop_init:
  %row64 = sext i32 %row to i64
  %col64 = sext i32 %col to i64
  %N64   = sext i32 %N   to i64
  br label %loop_header

  ; ── k-loop header (conditional branch 2 + back-edge) ───────────────────────
loop_header:
  %k   = phi i32   [ 0,       %loop_init ]
                 , [ %k_next, %loop_body ]
  %acc = phi float [ 0.0,     %loop_init ]
                 , [ %acc_new, %loop_body ]
  %cmp_k = icmp slt i32 %k, %N
  br i1 %cmp_k, label %loop_body, label %store_result

loop_body:
  %k64 = sext i32 %k to i64

  ; ── A[row * N + k]: row*N contains a runtime multiply ──────────────────────
  ; Consecutive threads differ by row → stride N between threads → non-coalesced
  %a_row_stride = mul i64 %row64, %N64          ; row * N  ← mul flagged
  %a_idx        = add i64 %a_row_stride, %k64   ; row * N + k
  %pA           = getelementptr inbounds float, ptr %A, i64 %a_idx
  %va           = load float, ptr %pA, align 4

  ; ── B[k * N + col]: k*N contains a runtime multiply ───────────────────────
  ; k is warp-uniform; col varies per thread (stride 1) → coalesced at runtime.
  ; Heuristic flags 'k * N' as a multiply → conservative false-positive.
  %b_k_stride   = mul i64 %k64, %N64            ; k * N    ← mul flagged
  %b_idx        = add i64 %b_k_stride, %col64   ; k * N + col
  %pB           = getelementptr inbounds float, ptr %B, i64 %b_idx
  %vb           = load float, ptr %pB, align 4

  %prod    = fmul float %va, %vb
  %acc_new = fadd float %acc, %prod

  %k_next = add i32 %k, 1
  br label %loop_header                         ; ← back-edge detected

store_result:
  ; ── C[row * N + col]: write accumulated result ─────────────────────────────
  ; col varies per thread (stride 1) → coalesced at runtime.
  ; Heuristic flags 'row * N' multiply conservatively.
  %c_row_stride = mul i64 %row64, %N64          ; row * N  ← mul flagged
  %c_idx        = add i64 %c_row_stride, %col64 ; row * N + col
  %pC           = getelementptr inbounds float, ptr %C, i64 %c_idx
  store float %acc, ptr %pC, align 4
  br label %exit

exit:
  ret void
}

declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.y()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.y()

!nvvm.annotations = !{!0}
!0 = !{ptr @naive_matmul, !"kernel", i32 1}
