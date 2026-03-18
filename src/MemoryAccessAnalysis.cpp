#include "MemoryAccessAnalysis.h"

#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Operator.h>

#include <iostream>
#include <map>
#include <string>

namespace gpu_analyzer {

MemoryAccessAnalysis::MemoryAccessAnalysis(llvm::Module &M) : M_(M) {}

// Walk the pointer definition chain looking for a GEP whose index involves a
// runtime multiply or shift - the hallmark of a strided access pattern.
//
// The typical NVVM IR pattern for data[tid * stride] is:
//   %strided_idx = mul i64 %tid64, %stride64
//   %ptr = getelementptr inbounds float, ptr %base, i64 %strided_idx
//
// We also unwrap sext/zext that frequently appear when widening a 32-bit
// thread index to 64 bits before the GEP.
bool MemoryAccessAnalysis::hasStridedIndex(llvm::Value *ptr) const {
    // Peel through bitcasts (typed-pointer IR compatibility).
    while (auto *BC = llvm::dyn_cast<llvm::BitCastInst>(ptr))
        ptr = BC->getOperand(0);

    auto *GEP = llvm::dyn_cast<llvm::GetElementPtrInst>(ptr);
    if (!GEP)
        return false;

    for (auto it = GEP->idx_begin(), end = GEP->idx_end(); it != end; ++it) {
        llvm::Value *idx = it->get();

        // Peel sign/zero extension: the index is often `sext i32 %mul to i64`.
        if (auto *cast = llvm::dyn_cast<llvm::CastInst>(idx))
            idx = cast->getOperand(0);

        auto *binOp = llvm::dyn_cast<llvm::BinaryOperator>(idx);
        if (!binOp)
            continue;

        llvm::Instruction::BinaryOps op = binOp->getOpcode();
        if (op == llvm::Instruction::Mul || op == llvm::Instruction::Shl) {
            // Confirm at least one operand is not a constant (i.e. it is a
            // runtime value so the stride is not necessarily 1).
            if (!llvm::isa<llvm::ConstantInt>(binOp->getOperand(0)) ||
                !llvm::isa<llvm::ConstantInt>(binOp->getOperand(1))) {
                return true;
            }
        }
    }
    return false;
}

void MemoryAccessAnalysis::run() {
    results_.clear();

    for (auto &F : M_) {
        if (F.isDeclaration())
            continue;

        int stridedLoads = 0;
        int stridedStores = 0;
        int totalLoads = 0;

        // Track how many times each pointer value is loaded to detect
        // redundant global memory traffic.
        std::map<llvm::Value *, int> ptrLoadCount;

        for (auto &BB : F) {
            for (auto &I : BB) {
                if (auto *LI = llvm::dyn_cast<llvm::LoadInst>(&I)) {
                    ++totalLoads;
                    llvm::Value *ptr = LI->getPointerOperand();
                    ptrLoadCount[ptr]++;
                    if (hasStridedIndex(ptr))
                        ++stridedLoads;
                } else if (auto *SI = llvm::dyn_cast<llvm::StoreInst>(&I)) {
                    llvm::Value *ptr = SI->getPointerOperand();
                    if (hasStridedIndex(ptr))
                        ++stridedStores;
                }
            }
        }

        int repeatedLoads = 0;
        for (auto &kv : ptrLoadCount)
            if (kv.second > 1)
                ++repeatedLoads;

        // Emit one entry per issue type found.
        if (stridedLoads > 0) {
            results_.push_back(
                {F.getName().str(),
                 MemoryIssueKind::NON_COALESCED_LOAD,
                 "GEP index uses a runtime multiply (e.g. tid * stride). "
                 "Threads in a warp access addresses stride*4 bytes apart. "
                 "A coalesced warp transaction covers 128 contiguous bytes; "
                 "with stride>1 each thread needs a separate L2 fetch, "
                 "collapsing peak bandwidth by up to 32x.",
                 stridedLoads});
        }

        if (stridedStores > 0) {
            results_.push_back(
                {F.getName().str(),
                 MemoryIssueKind::NON_COALESCED_STORE,
                 "Store pointer uses a strided index. Non-coalesced writes "
                 "generate one partial memory transaction per thread instead "
                 "of one transaction per warp, saturating the memory bus.",
                 stridedStores});
        }

        if (repeatedLoads > 0) {
            results_.push_back(
                {F.getName().str(),
                 MemoryIssueKind::REPEATED_LOAD,
                 "Same pointer address is loaded more than once within the "
                 "function without an intervening store. Cache the value in a "
                 "register or shared memory to eliminate redundant global "
                 "memory traffic.",
                 repeatedLoads});
        }

        if (stridedLoads == 0 && stridedStores == 0 && totalLoads > 0) {
            results_.push_back(
                {F.getName().str(),
                 MemoryIssueKind::COALESCED_OK,
                 "No strided GEP patterns detected. Memory accesses look "
                 "coalescing-friendly (unit-stride index with no runtime "
                 "multiply).",
                 totalLoads});
        }
    }
}

void MemoryAccessAnalysis::printReport() const {
    std::cout << "╔══════════════════════════════════════════════════════╗\n";
    std::cout << "║          MEMORY ACCESS ANALYSIS                      ║\n";
    std::cout << "╚══════════════════════════════════════════════════════╝\n";
    std::cout << "Background: A warp of 32 threads should access a contiguous\n"
              << "128-byte region per transaction (coalesced). A strided index\n"
              << "like data[tid*stride] breaks coalescing and may reduce\n"
              << "effective global memory bandwidth by up to 32x.\n\n";

    if (results_.empty()) {
        std::cout << "  (no non-declaration functions found)\n\n";
        return;
    }

    for (const auto &issue : results_) {
        const char *badge;
        switch (issue.kind) {
        case MemoryIssueKind::NON_COALESCED_LOAD:  badge = "[WARN  ]"; break;
        case MemoryIssueKind::NON_COALESCED_STORE: badge = "[WARN  ]"; break;
        case MemoryIssueKind::REPEATED_LOAD:       badge = "[NOTE  ]"; break;
        case MemoryIssueKind::COALESCED_OK:        badge = "[OK    ]"; break;
        default:                                    badge = "[?     ]"; break;
        }

        const char *kindStr;
        switch (issue.kind) {
        case MemoryIssueKind::NON_COALESCED_LOAD:  kindStr = "NON_COALESCED_LOAD";  break;
        case MemoryIssueKind::NON_COALESCED_STORE: kindStr = "NON_COALESCED_STORE"; break;
        case MemoryIssueKind::REPEATED_LOAD:       kindStr = "REPEATED_LOAD";       break;
        case MemoryIssueKind::COALESCED_OK:        kindStr = "COALESCED_OK";        break;
        default:                                    kindStr = "UNKNOWN";             break;
        }

        std::cout << badge << "  " << issue.functionName << "\n";
        std::cout << "           Issue type           : " << kindStr << "\n";
        std::cout << "           Count                : " << issue.count << "\n";
        std::cout << "           Detail               :\n";

        const std::string &det = issue.detail;
        size_t pos = 0;
        while (pos < det.size()) {
            size_t end = std::min(pos + 70, det.size());
            if (end < det.size()) {
                size_t space = det.rfind(' ', end);
                if (space != std::string::npos && space > pos)
                    end = space;
            }
            std::cout << "             " << det.substr(pos, end - pos) << "\n";
            pos = end + (end < det.size() ? 1 : 0);
        }
        std::cout << "\n";
    }
}

} // namespace gpu_analyzer
