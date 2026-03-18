cmake_minimum_required(VERSION 3.20)
project(gpu-analyzer VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ── LLVM ──────────────────────────────────────────────────────────────────────
#
# Point CMake at your LLVM installation if it is not on the default search path.
# Typical paths:
#   Windows  (official installer): -DLLVM_DIR="C:/Program Files/LLVM/lib/cmake/llvm"
#   Linux    (apt llvm-17-dev):    -DLLVM_DIR=/usr/lib/llvm-17/lib/cmake/llvm
#   macOS    (Homebrew):           -DLLVM_DIR=$(brew --prefix llvm)/lib/cmake/llvm
#
find_package(LLVM REQUIRED CONFIG)

message(STATUS "Found LLVM ${LLVM_PACKAGE_VERSION}")
message(STATUS "LLVM install prefix : ${LLVM_INSTALL_PREFIX}")
message(STATUS "LLVM include dirs   : ${LLVM_INCLUDE_DIRS}")

include_directories(${LLVM_INCLUDE_DIRS})
add_definitions(${LLVM_DEFINITIONS})

# ── Sources ───────────────────────────────────────────────────────────────────
set(SOURCES
    src/main.cpp
    src/DivergenceAnalysis.cpp
    src/MemoryAccessAnalysis.cpp
)

add_executable(gpu-analyzer ${SOURCES})
target_include_directories(gpu-analyzer PRIVATE include)

# ── Link LLVM libraries ───────────────────────────────────────────────────────
# LLVMCore      - IR types, Module, Function, BasicBlock, etc.
# LLVMIRReader  - parseIRFile()
# LLVMSupport   - InitLLVM, raw_ostream, SMDiagnostic
# LLVMBitReader - bitcode (.bc) parsing (pulled in transitively but explicit is safe)
llvm_map_components_to_libnames(LLVM_LIBS
    core
    irreader
    support
    bitreader
)

target_link_libraries(gpu-analyzer PRIVATE ${LLVM_LIBS})

# ── Compiler flags ────────────────────────────────────────────────────────────
if(MSVC)
    # LLVM headers on Windows require exception handling and no RTTI.
    target_compile_options(gpu-analyzer PRIVATE /EHsc /W3 /GR-)
else()
    target_compile_options(gpu-analyzer PRIVATE -Wall -Wextra -fno-rtti)
endif()

# ── Install ───────────────────────────────────────────────────────────────────
install(TARGETS gpu-analyzer RUNTIME DESTINATION bin)
