; ModuleID = 'strided_access'
; source_filename = "strided_access.cu"
;
; ─────────────────────────────────────────────────────────────────────────────
; strided_read  –  data[tid * stride]  (non-coalesced global memory)
;
; CUDA source pattern:
;   int idx = tid * stride;          // runtime multiply
;   out[tid] = data[idx] * 2.0f;
;
; Memory profile : NON-COALESCED (load), COALESCED (store)
;
;   The load GEP index is: %strided_idx = mul i64 %gtid64, %stride64
;   This is the IR-level signal the analyzer detects.
;
;   Physical impact (stride = 32, float = 4 bytes):
;     Warp threads 0..31 access byte offsets 0, 128, 256, ..., 3968.
;     That is 32 separate 128-byte cache line requests per warp
;     instead of 1 → effective memory bandwidth ≈ 3 % of peak.
;
;   Common real-world cause: Array-of-Structs layout.
;     struct Particle { float x, y, z, w; };   // AoS
;     float v = particles[tid].x;              // stride 4
;   Fix: Struct-of-Arrays (SoA) – store x[], y[], z[], w[] separately.
;
; Divergence profile : LOW
;   One bounds-check branch. No per-data-value conditionals.
; ─────────────────────────────────────────────────────────────────────────────

target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define void @strided_read(ptr %data, ptr %out, i32 %stride, i32 %n) {
entry:
  %tid    = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %bid    = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %bdim   = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %blk    = mul  i32 %bid, %bdim
  %gtid   = add  i32 %blk, %tid
  %cmp    = icmp slt i32 %gtid, %n
  br i1 %cmp, label %body, label %exit

body:
  %stride64    = sext i32 %stride to i64
  %gtid64      = sext i32 %gtid   to i64
  ; ─── Non-coalesced load: GEP index contains a runtime multiply ───────────
  %strided_idx = mul  i64 %gtid64, %stride64
  %psrc        = getelementptr inbounds float, ptr %data, i64 %strided_idx
  %val         = load float, ptr %psrc, align 4

  ; ─── Coalesced store: GEP index is the plain thread id (no multiply) ─────
  %result      = fmul float %val, 2.000000e+00
  %pout        = getelementptr inbounds float, ptr %out, i64 %gtid64
  store float %result, ptr %pout, align 4
  br label %exit

exit:
  ret void
}

declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()

!nvvm.annotations = !{!0}
!0 = !{ptr @strided_read, !"kernel", i32 1}
