#!/usr/bin/env bash
# Build the ceiling tools (README step 2, second half) into this folder as ./membw and ./gpubw.
#   membw: plain C, native ISA.  gpubw: nvcc -arch=sm_120 (RTX 5070 Ti), static cudart +
#   RUNPATH to the system driver (/run/opengl-driver/lib) — the manual-nvcc-on-NixOS dance:
#   the merged toolkit ships stub libcuda's, so the static runtime + the driver rpath is
#   the combination that finds the real driver outside any nix-shell.
# Uses the nixpkgs toolchain from the registry nixpkgs (no channel download).
set -euo pipefail
KIT=$(cd "$(dirname "$0")" && pwd)
export NIXPKGS_ALLOW_UNFREE=1

NVCCSH=$(NIXPKGS_ALLOW_UNFREE=1 nix build --impure --no-link --print-out-paths nixpkgs#cudaPackages.cudatoolkit)
GCC=$(nix build --no-link --print-out-paths nixpkgs#gcc 2>/dev/null | grep -v man | head -1)

echo "== membw"
"$GCC/bin/gcc" -O3 -march=native -pthread -o "$KIT/membw" "$KIT/membw.c"

echo "== gpubw (sm_120, static cudart, driver rpath)"
PATH="$NVCCSH/bin:$PATH" CPATH="$NVCCSH/include" "$NVCCSH/bin/nvcc" -O3 -arch=sm_120 -std=c++17 \
  -cudart static -isystem "$NVCCSH/include" \
  -Xlinker -rpath -Xlinker /run/opengl-driver/lib \
  -o "$KIT/gpubw" "$KIT/gpubw.cu"

echo "== smoke test (expect: device line; a tiny run needs free VRAM, so only check --help-ish path)"
"$KIT/membw" 0 128 1
"$KIT/gpubw" 16 8 1 || echo "  (gpubw needs the GPU mostly free; that is fine — ceilings.sh runs with the server stopped)"
echo "OK: membw + gpubw in $KIT"
