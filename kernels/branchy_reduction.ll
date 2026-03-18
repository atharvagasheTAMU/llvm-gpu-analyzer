; ModuleID = 'branchy_reduction'
; source_filename = "branchy_reduction.cu"
;
; ─────────────────────────────────────────────────────────────────────────────
; naive_reduction  –  classic per-warp divergent reduction
;
; CUDA source pattern:
;   if (tid % 2  == 0) data[tid] += data[tid + 1];
;   if (tid % 4  == 0) data[tid] += data[tid + 2];
;   if (tid % 8  == 0) data[tid] += data[tid + 4];
;   if (tid % 16 == 0) data[tid] += data[tid + 8];
;
; Divergence profile : HIGH
;   Each 'br i1' where the condition is (tid % stride == 0) causes exactly
;   half the threads in a warp to take a different path than the other half.
;
;     Step 1  → 16/32 threads active   50 % efficiency
;     Step 2  →  8/32 threads active   25 %
;     Step 3  →  4/32 threads active   12.5 %
;     Step 4  →  2/32 threads active    6.25 %
;   Average warp efficiency ≈ 24 % over all reduction steps.
;
; Memory profile : COALESCED (unit-stride GEPs, no multiplier)
;
; Recommended fix: replace the per-step if-chain with __shfl_down_sync()
; or a warp-converged tree reduction (stride-from-top pattern).
; ─────────────────────────────────────────────────────────────────────────────

target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define void @naive_reduction(ptr %data, i32 %n) {
entry:
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()

  ; ── Step 1: if (tid % 2 == 0) ──────────────────────────────────────────────
  %rem1 = urem i32 %tid, 2
  %cmp1 = icmp eq i32 %rem1, 0
  br i1 %cmp1, label %step1_active, label %step2_gate

step1_active:
  %t1      = sext i32 %tid to i64
  %p1c     = getelementptr inbounds float, ptr %data, i64 %t1
  %n1      = add  i64 %t1, 1
  %p1n     = getelementptr inbounds float, ptr %data, i64 %n1
  %v1c     = load float, ptr %p1c, align 4
  %v1n     = load float, ptr %p1n, align 4
  %s1      = fadd float %v1c, %v1n
  store float %s1, ptr %p1c, align 4
  br label %step2_gate

  ; ── Step 2: if (tid % 4 == 0) ──────────────────────────────────────────────
step2_gate:
  %rem2 = urem i32 %tid, 4
  %cmp2 = icmp eq i32 %rem2, 0
  br i1 %cmp2, label %step2_active, label %step3_gate

step2_active:
  %t2      = sext i32 %tid to i64
  %p2c     = getelementptr inbounds float, ptr %data, i64 %t2
  %n2      = add  i64 %t2, 2
  %p2n     = getelementptr inbounds float, ptr %data, i64 %n2
  %v2c     = load float, ptr %p2c, align 4
  %v2n     = load float, ptr %p2n, align 4
  %s2      = fadd float %v2c, %v2n
  store float %s2, ptr %p2c, align 4
  br label %step3_gate

  ; ── Step 3: if (tid % 8 == 0) ──────────────────────────────────────────────
step3_gate:
  %rem3 = urem i32 %tid, 8
  %cmp3 = icmp eq i32 %rem3, 0
  br i1 %cmp3, label %step3_active, label %step4_gate

step3_active:
  %t3      = sext i32 %tid to i64
  %p3c     = getelementptr inbounds float, ptr %data, i64 %t3
  %n3      = add  i64 %t3, 4
  %p3n     = getelementptr inbounds float, ptr %data, i64 %n3
  %v3c     = load float, ptr %p3c, align 4
  %v3n     = load float, ptr %p3n, align 4
  %s3      = fadd float %v3c, %v3n
  store float %s3, ptr %p3c, align 4
  br label %step4_gate

  ; ── Step 4: if (tid % 16 == 0) ─────────────────────────────────────────────
step4_gate:
  %rem4 = urem i32 %tid, 16
  %cmp4 = icmp eq i32 %rem4, 0
  br i1 %cmp4, label %step4_active, label %done

step4_active:
  %t4      = sext i32 %tid to i64
  %p4c     = getelementptr inbounds float, ptr %data, i64 %t4
  %n4      = add  i64 %t4, 8
  %p4n     = getelementptr inbounds float, ptr %data, i64 %n4
  %v4c     = load float, ptr %p4c, align 4
  %v4n     = load float, ptr %p4n, align 4
  %s4      = fadd float %v4c, %v4n
  store float %s4, ptr %p4c, align 4
  br label %done

done:
  ret void
}

declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()

!nvvm.annotations = !{!0}
!0 = !{ptr @naive_reduction, !"kernel", i32 1}
