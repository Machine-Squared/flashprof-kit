#!/usr/bin/env bash
# One-shot prep: profiling llama-server build + ceiling tools.
# Safe any time (CPU-only; the live server is untouched). Re-run after pulling the fork.
set -euo pipefail
KIT=$(cd "$(dirname "$0")" && pwd)
"$KIT/fix-bin.sh"
"$KIT/build-tools.sh"
"$KIT/build-server.sh"
echo "== prep complete. Next step is Melody's: sudo systemctl stop llama-swap && sudo $KIT/run.sh"
