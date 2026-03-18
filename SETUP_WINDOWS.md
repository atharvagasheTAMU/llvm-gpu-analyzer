# Windows Setup Guide

You have Visual Studio 2022 Community installed. You need two more things:
**LLVM** and **CMake**. Follow these steps in order.

---

## Step 1: Install CMake

Download the Windows installer from https://cmake.org/download/  
(e.g. `cmake-3.29.x-windows-x86_64.msi`)

During install, choose **"Add CMake to the system PATH for all users"**.

Verify:
```powershell
cmake --version
# cmake version 3.29.x
```

---

## Step 2: Install LLVM (with development headers)

Download the pre-built installer from https://releases.llvm.org/  
Look for: `LLVM-18.1.8-win64.exe` (or latest stable 18.x / 19.x)

During install:
- Choose **"Add LLVM to the system PATH for all users"**
- Install to the default location: `C:\Program Files\LLVM`

Verify:
```powershell
llvm-config --version
# 18.1.8
```

> **Why the official installer?**  
> It includes both the binaries AND the CMake config files that `find_package(LLVM)`
> needs. Pre-built packages from `winget` or `choco` sometimes omit the dev headers.

---

## Step 3: Open a Developer Command Prompt

CMake needs MSVC to be on the PATH. Open one of:
- **"x64 Native Tools Command Prompt for VS 2022"** (from Start menu)
- Or run this in PowerShell to activate the MSVC environment:

```powershell
& "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
```

---

## Step 4: Build the Analyzer

Navigate to the project directory and run:

```powershell
cd d:\Atharva\Projects\Systems\P1

cmake -S . -B build `
      -DLLVM_DIR="C:/Program Files/LLVM/lib/cmake/llvm" `
      -G "Visual Studio 17 2022" -A x64

cmake --build build --config Release
```

The binary will be at: `build\Release\gpu-analyzer.exe`

---

## Step 5: Run the Examples

```powershell
# Coalesced access, low divergence
.\build\Release\gpu-analyzer.exe kernels\vec_add.ll

# Classic warp-divergence anti-pattern
.\build\Release\gpu-analyzer.exe kernels\branchy_reduction.ll

# Non-coalesced strided load
.\build\Release\gpu-analyzer.exe kernels\strided_access.ll
```

Compare with the pre-computed expected outputs in `results\`.

---

## Troubleshooting

**`find_package(LLVM)` fails**  
Check that the path passed to `-DLLVM_DIR` contains an `LLVMConfig.cmake` file:
```powershell
Test-Path "C:\Program Files\LLVM\lib\cmake\llvm\LLVMConfig.cmake"
# Must return True
```

**Linker errors about `__declspec(dllimport)`**  
LLVM on Windows ships as a static library by default. Make sure you are
not accidentally linking against a dynamic build. The `LLVMConfig.cmake`
from the official installer handles this automatically.

**`LINK : fatal error LNK1181: cannot open input file 'LLVMCore.lib'`**  
The LLVM installer may not have added its lib directory to the linker search
path. Add explicitly in CMakeLists.txt:
```cmake
target_link_directories(gpu-analyzer PRIVATE "${LLVM_LIBRARY_DIR}")
```
Or add `C:\Program Files\LLVM\lib` to your system `LIB` environment variable.

---

## Optional: Generate Your Own IR from CUDA

If you want to compile `kernels/*.cu` to LLVM IR yourself, you need
`clang` with NVVM support (shipped with the CUDA Toolkit) and a GPU driver.

```powershell
# With CUDA Toolkit and clang installed:
clang++ -x cuda -nocudainc -nocudalib `
        --cuda-gpu-arch=sm_86 `
        -S -emit-llvm kernels/vec_add.cu -o kernels/vec_add_live.ll
```

The pre-generated `.ll` files in `kernels/` are sufficient to run the tool
and replicate every result in `results/` without a CUDA installation.
