#pragma once

#include <llvm/IR/Module.h>
#include <string>
#include <vector>

namespace gpu_analyzer {

/// Classification of a memory access issue found in a kernel function.
enum class MemoryIssueKind {
    NON_COALESCED_LOAD,   ///< Load through GEP with strided (multiplied) index
    NON_COALESCED_STORE,  ///< Store through GEP with strided (multiplied) index
    REPEATED_LOAD,        ///< Same address loaded multiple times - consider register/shared mem
    COALESCED_OK,         ///< No issues detected
};

struct MemoryIssue {
    std::string functionName;
    MemoryIssueKind kind;
    std::string detail;
    int count;
};

/// Analyzes LLVM IR for global memory access patterns that hurt GPU throughput.
///
/// On GPUs, a warp of 32 threads ideally accesses a contiguous 128-byte
/// region in a single memory transaction (coalesced access). When the index
/// expression involves a per-thread multiplier (e.g. data[tid * stride]),
/// consecutive threads access addresses that are stride*4 bytes apart,
/// breaking the transaction into up to 32 separate requests - a 32x bandwidth
/// penalty.
///
/// This pass inspects every load/store instruction and walks its pointer
/// operand to detect:
///   - GEP indices that involve a MUL or SHL instruction (stride pattern)
///   - The same pointer being loaded more than once (redundant traffic)
class MemoryAccessAnalysis {
public:
    explicit MemoryAccessAnalysis(llvm::Module &M);

    /// Run the analysis over all functions in the module.
    void run();

    /// Print a human-readable report to stdout.
    void printReport() const;

    const std::vector<MemoryIssue> &getResults() const { return results_; }

private:
    /// Returns true if the GEP's index chain contains a multiply/shift,
    /// which is a strong indicator of a strided (non-unit stride) access.
    bool hasStridedIndex(llvm::Value *ptr) const;

    llvm::Module &M_;
    std::vector<MemoryIssue> results_;
};

} // namespace gpu_analyzer
