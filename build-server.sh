#!/usr/bin/env bash
# Build the profiling llama-server (README step 2) and put it where serve.sh looks for it:
#   <fork>/build/bin/llama-server  (a symlink into the Nix store).
# Safe to run while the server is up — it only uses CPU/toolchain, not the GPU.
# ~15-30 min on a cold store (CUDA kernels). Re-run after pulling the fork to rebuild.
set -euo pipefail
KIT=$(cd "$(dirname "$0")" && pwd)
SRC=${SRC:-/home/melody/Projects/ruby-llamacppfork}
export NIXPKGS_ALLOW_UNFREE=1

# the nixpkgs source the registry currently resolves to (no channel download)
PKGS_SRC=$(nix flake metadata nixpkgs --json | grep -oE '"path": ?"[^"]*"' | head -1 | cut -d'"' -f4)
[ -n "$PKGS_SRC" ] || { echo "could not resolve the nixpkgs flake source path"; exit 1; }
echo "== nixpkgs source: $PKGS_SRC"

echo "== building llama-server (NVTX + debug symbols + frame pointers) from $SRC"
RES=$(nix build --impure -f "$KIT/build-server.nix" --argstr pkgsSrc "$PKGS_SRC" \
      --argstr src "$SRC" --no-link --print-out-paths)
echo "== built: $RES"

mkdir -p "$SRC/build/bin"
ln -sf "$RES/bin/llama-server" "$SRC/build/bin/llama-server"
# Nix splits the libs into $RES/lib (the in-tree README grep expects build/bin/*.so);
# the MOE_NVTX strings live in libggml-*.so / libllama*.so, not the loader binary.
grep -q MOE_NVTX "$RES"/lib/lib*.so \
  && echo "OK: MOE_NVTX compiled in; $SRC/build/bin/llama-server ready" \
  || { echo "WARNING: MOE_NVTX string not found in the libraries — NVTX may not be compiled in"; exit 1; }
