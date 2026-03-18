; ModuleID = 'vec_add'
; source_filename = "vec_add.cu"
;
; ─────────────────────────────────────────────────────────────────────────────
; vec_add kernel  –  out[i] = a[i] + b[i]
;
; Memory profile : COALESCED
;   Index = blockIdx.x * blockDim.x + threadIdx.x
;   Consecutive threads access consecutive float addresses (stride-1).
;   A single 128-byte L2 transaction covers an entire warp.
;
; Divergence profile : LOW
;   One conditional branch (bounds check). If n % blockDim.x == 0, all
;   threads in the last block also take the same path.
; ─────────────────────────────────────────────────────────────────────────────

target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define void @vec_add(ptr %a, ptr %b, ptr %out, i32 %n) {
entry:
  %tid  = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %bid  = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %bdim = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %blk  = mul  i32 %bid, %bdim
  %idx  = add  i32 %blk, %tid
  %cmp  = icmp slt i32 %idx, %n
  br i1 %cmp, label %body, label %exit

body:
  %idx64 = sext i32 %idx to i64
  ; Unit-stride GEPs: no multiply in the index -> coalesced
  %pa    = getelementptr inbounds float, ptr %a,   i64 %idx64
  %pb    = getelementptr inbounds float, ptr %b,   i64 %idx64
  %pout  = getelementptr inbounds float, ptr %out, i64 %idx64
  %va    = load  float, ptr %pa,  align 4
  %vb    = load  float, ptr %pb,  align 4
  %vc    = fadd  float %va, %vb
  store  float %vc, ptr %pout, align 4
  br label %exit

exit:
  ret void
}

declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()

!nvvm.annotations = !{!0}
!0 = !{ptr @vec_add, !"kernel", i32 1}
