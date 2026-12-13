#!/usr/bin/env bash
# Re-point the pinned tool symlinks in bin/ at the store paths the current
# nixpkgs resolves to. Run whenever a rebuild/gc leaves dead links (run.sh
# preflights for exactly that). Run as the normal user, not root.
set -euo pipefail
KIT=$(cd "$(dirname "$0")" && pwd)
cd "$KIT"

resolve() { # $1 = nixpkgs attr path -> prints out path of bin/<name>
  local pkg=$1 name=$2 out
  out=$(NIXPKGS_ALLOW_UNFREE=1 nix build --impure --no-link --print-out-paths "nixpkgs#$pkg" 2>&1 | tail -1)
  [ -x "$out/bin/$name" ] || { echo "could not resolve $pkg (got: $out)" >&2; return 1; }
  echo "$out/bin/$name"
}

for pair in "perf:linuxPackages_latest.perf:perf" \
            "nsys:cudaPackages.nsight_systems:nsys" \
            "fio:fio:fio" \
            "zstd:zstd:zstd" \
            "python3:python3:python3" \
            "dmidecode:dmidecode:dmidecode" \
            "lspci:pciutils:lspci"; do
  link=${pair%%:*}; rest=${pair#*:}; pkg=${rest%%:*}; name=${rest#*:}
  if [ -x "bin/$link" ]; then echo "OK   bin/$link"; continue; fi
  echo "== re-pointing bin/$link -> nixpkgs#$pkg"
  ln -sf "$(resolve "$pkg" "$name")" "bin/$link"
done

echo "== bin/ ready:"; for f in bin/*; do echo "   $f -> $(readlink "$f")"; done
