#include "DivergenceAnalysis.h"

#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>

#include <algorithm>
#include <iostream>
#include <string>
#include <vector>

namespace gpu_analyzer {

DivergenceAnalysis::DivergenceAnalysis(llvm::Module &M) : M_(M) {}

void DivergenceAnalysis::run() {
    results_.clear();

    for (auto &F : M_) {
        if (F.isDeclaration())
            continue;

        int conditionalBranches = 0;
        int backEdges = 0;
        int bbCount = 0;

        // Collect basic blocks in linear (textual) order.
        std::vector<const llvm::BasicBlock *> order;
        for (auto &BB : F) {
            order.push_back(&BB);
            ++bbCount;
        }

        for (size_t i = 0; i < order.size(); ++i) {
            const auto *term = order[i]->getTerminator();
            if (!term)
                continue;

            // Count conditional branches.
            if (const auto *br = llvm::dyn_cast<llvm::BranchInst>(term)) {
                if (br->isConditional())
                    ++conditionalBranches;
            }

            // Back-edge heuristic: if a successor appears earlier in the
            // linear ordering, that edge goes "backwards" in control flow -
            // a reliable signal for a loop back-edge at the IR level.
            for (unsigned s = 0; s < term->getNumSuccessors(); ++s) {
                const llvm::BasicBlock *succ = term->getSuccessor(s);
                for (size_t j = 0; j < i; ++j) {
                    if (order[j] == succ) {
                        ++backEdges;
                        break;
                    }
                }
            }
        }

        RiskLevel risk = computeRisk(conditionalBranches, backEdges);

        std::string explanation;
        switch (risk) {
        case RiskLevel::HIGH:
            explanation =
                "High conditional branch density. In SIMT execution each "
                "divergent 'br i1' forces the warp to serialise both paths, "
                "halving effective throughput per divergent step. Loops with "
                "per-thread trip counts make this worse because the back-edge "
                "is taken a different number of times across threads. "
                "Consider restructuring with warp-uniform predicates or "
                "sorting work items by branch outcome before launching.";
            break;
        case RiskLevel::MEDIUM:
            explanation =
                "Moderate branching. Some divergence is expected depending on "
                "the data distribution at runtime. Profile with Nsight Compute "
                "'branch efficiency' counter before optimising.";
            break;
        case RiskLevel::LOW:
            explanation =
                "Low branch complexity. Warp utilisation should remain high "
                "for typical inputs.";
            break;
        }

        results_.push_back(
            {F.getName().str(), conditionalBranches, backEdges, bbCount, risk,
             explanation});
    }
}

RiskLevel DivergenceAnalysis::computeRisk(int conditionalBranches,
                                           int backEdges) const {
    // Back-edges (loops) are weighted heavier: a loop with a data-dependent
    // trip count produces divergence on every iteration, not just once.
    int score = conditionalBranches + backEdges * 2;
    if (score >= 6)
        return RiskLevel::HIGH;
    if (score >= 2)
        return RiskLevel::MEDIUM;
    return RiskLevel::LOW;
}

void DivergenceAnalysis::printReport() const {
    std::cout << "╔══════════════════════════════════════════════════════╗\n";
    std::cout << "║          WARP DIVERGENCE ANALYSIS                    ║\n";
    std::cout << "╚══════════════════════════════════════════════════════╝\n";
    std::cout << "Background: In GPU SIMT execution all 32 threads in a warp\n"
              << "must execute the same instruction at each clock. A 'br i1'\n"
              << "where threads disagree on the condition causes the warp to\n"
              << "run both sides serially - reducing occupancy for that warp.\n\n";

    if (results_.empty()) {
        std::cout << "  (no non-declaration functions found)\n\n";
        return;
    }

    for (const auto &r : results_) {
        const char *badge =
            r.risk == RiskLevel::HIGH   ? "[HIGH  ]" :
            r.risk == RiskLevel::MEDIUM ? "[MEDIUM]" :
                                          "[LOW   ]";

        std::cout << badge << "  " << r.functionName << "\n";
        std::cout << "           Basic blocks          : " << r.maxBasicBlocks << "\n";
        std::cout << "           Conditional branches  : " << r.conditionalBranches << "\n";
        std::cout << "           Loop back-edges       : " << r.backEdges << "\n";
        std::cout << "           Diagnosis             :\n";

        // Word-wrap the explanation at ~70 chars for readability.
        const std::string &exp = r.explanation;
        size_t pos = 0;
        while (pos < exp.size()) {
            size_t end = std::min(pos + 70, exp.size());
            if (end < exp.size()) {
                size_t space = exp.rfind(' ', end);
                if (space != std::string::npos && space > pos)
                    end = space;
            }
            std::cout << "             " << exp.substr(pos, end - pos) << "\n";
            pos = end + (end < exp.size() ? 1 : 0);
        }
        std::cout << "\n";
    }
}

} // namespace gpu_analyzer
