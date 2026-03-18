#include "DivergenceAnalysis.h"
#include "MemoryAccessAnalysis.h"

#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IRReader/IRReader.h>
#include <llvm/Support/InitLLVM.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/raw_ostream.h>

#include <iostream>
#include <string>

static void printUsage(const char *prog) {
    std::cerr << "Usage: " << prog
              << " <file.ll> [--divergence|--memory|--all]\n"
              << "\n"
              << "  <file.ll>     LLVM IR or bitcode file to analyse\n"
              << "  --divergence  Warp divergence analysis only\n"
              << "  --memory      Memory access analysis only\n"
              << "  --all         Both analyses (default)\n";
}

int main(int argc, char **argv) {
    llvm::InitLLVM X(argc, argv);

    if (argc < 2) {
        printUsage(argv[0]);
        return 1;
    }

    std::string inputFile;
    bool runDivergence = true;
    bool runMemory = true;
    bool modeSet = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--divergence") {
            if (!modeSet) { runDivergence = true; runMemory = false; modeSet = true; }
            else            runDivergence = true;
        } else if (arg == "--memory") {
            if (!modeSet) { runDivergence = false; runMemory = true; modeSet = true; }
            else            runMemory = true;
        } else if (arg == "--all") {
            runDivergence = runMemory = true;
            modeSet = true;
        } else if (arg[0] != '-') {
            inputFile = arg;
        } else {
            std::cerr << "Unknown option: " << arg << "\n";
            printUsage(argv[0]);
            return 1;
        }
    }

    if (inputFile.empty()) {
        std::cerr << "Error: no input file specified.\n";
        printUsage(argv[0]);
        return 1;
    }

    // ── Load the IR module ────────────────────────────────────────────────────
    llvm::LLVMContext ctx;
    llvm::SMDiagnostic err;

    std::cout << "============================================================\n";
    std::cout << "  GPU Kernel Analyzer  |  LLVM IR Performance Diagnostics\n";
    std::cout << "============================================================\n";
    std::cout << "Input file : " << inputFile << "\n\n";

    auto M = llvm::parseIRFile(inputFile, err, ctx);
    if (!M) {
        err.print(argv[0], llvm::errs());
        return 1;
    }

    // Count non-declaration functions for a quick module summary.
    int kernelCount = 0;
    for (auto &F : *M)
        if (!F.isDeclaration())
            ++kernelCount;

    std::cout << "Module ID   : " << M->getModuleIdentifier() << "\n";
    std::cout << "Target      : " << M->getTargetTriple() << "\n";
    std::cout << "Functions   : " << kernelCount << " kernel(s) + "
              << (std::distance(M->begin(), M->end()) - kernelCount)
              << " declaration(s)\n\n";

    // ── Run requested analyses ────────────────────────────────────────────────
    if (runDivergence) {
        gpu_analyzer::DivergenceAnalysis da(*M);
        da.run();
        da.printReport();
    }

    if (runMemory) {
        gpu_analyzer::MemoryAccessAnalysis ma(*M);
        ma.run();
        ma.printReport();
    }

    std::cout << "============================================================\n";
    std::cout << "Analysis complete.\n";
    return 0;
}
