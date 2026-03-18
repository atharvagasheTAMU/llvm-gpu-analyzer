#pragma once

#include <llvm/IR/Module.h>
#include <string>
#include <vector>

namespace gpu_analyzer {

enum class RiskLevel { LOW, MEDIUM, HIGH };

struct FunctionDivergenceInfo {
    std::string functionName;
    int conditionalBranches;
    int backEdges;
    int maxBasicBlocks;
    RiskLevel risk;
    std::string explanation;
};

/// Analyzes LLVM IR functions for warp divergence risk.
///
/// In GPU SIMT execution, all 32 threads in a warp execute the same instruction.
/// When threads take different paths through a conditional branch, the warp
/// must serialize both paths - one side idles while the other runs. This is
/// called warp divergence and it halves throughput at each divergent branch.
///
/// This pass walks every non-declaration function in the module and measures:
///   - number of conditional branches (br i1 ...)
///   - number of loop back-edges (detected via simple linear-order heuristic)
/// A composite score drives a LOW / MEDIUM / HIGH risk classification.
class DivergenceAnalysis {
public:
    explicit DivergenceAnalysis(llvm::Module &M);

    /// Run the analysis over all functions in the module.
    void run();

    /// Print a human-readable report to stdout.
    void printReport() const;

    const std::vector<FunctionDivergenceInfo> &getResults() const {
        return results_;
    }

private:
    RiskLevel computeRisk(int conditionalBranches, int backEdges) const;

    llvm::Module &M_;
    std::vector<FunctionDivergenceInfo> results_;
};

} // namespace gpu_analyzer
