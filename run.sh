#!/usr/bin/env bash
# ============================================================================
# The whole decode profile in one command (README steps 3-10), except the parts
# only a human can do around it:
#
#   sudo systemctl stop llama-swap      <- YOU do this first (the server must
#   sudo ~/Projects/flashprof-kit/run.sh   stop before this script can start)
#
# Then keep using opencode normally for the 30-minute capture — but FIRST
# switch the session's model to qwen-profiler/qwen-profiler
# (llama-swap is stopped, so the usual llama-swap/<model> entries are dead;
# :8080 is the profiling server directly — that traffic is the real workload
# being profiled). This script then stops the server, runs a clean bench, and
# packs the result folder. Total ~40 min. Keep this terminal open.
#
# Output: <kit>/flashprof/<mmdd-HHMM>/ (run folders, git-ignored) and the
# packed flashprof-<mmdd-HHMM>.tar.zst in the kit folder itself.
# Env: MIN=<minutes> for the capture (default 30).
set -u
KIT=$(cd "$(dirname "$0")" && pwd)
SRC=${SRC:-/home/melody/Projects/ruby-llamacppfork}
OWNER=melody
MIN=${MIN:-30}
PORT=8080
PATH="$KIT/bin:/run/setuid-programs:/run/current-system/sw/bin:/usr/bin:/bin"
export PATH

# bench.py + a 1 Hz record of the server's GET /progress (per-slot phase,
# prefill/gen token counts, in-flight batch size, last-32 finished requests) into
# $PROF/progress-<label>.jsonl — one JSON line per poll: {"ts":<unix>,"progress":{...}}.
# Lets the bench timings be correlated with what the slots were actually doing.
run_bench() { # $1 = label
  local out="$PROF/progress-$1.jsonl" body poll
  ( while :; do
      body=$(curl -s -m 2 "http://127.0.0.1:$PORT/progress" 2>/dev/null)
      [ -n "$body" ] && printf '{"ts":%s,"progress":%s}\n' "$(date +%s.%N)" "$body"
      sleep 1
    done ) > "$out" 2>/dev/null &
  poll=$!
  python3 "$KIT/bench.py" "$PROF" "$PORT"
  kill "$poll" 2>/dev/null; wait "$poll" 2>/dev/null
  echo "   /progress timeline: $out"
}

[ "$(id -u)" = 0 ] || { echo "run as root: sudo $0 (perf, uncore counters, GPU metrics need it)"; exit 1; }
pgrep -x llama-server > /dev/null && { echo "a llama-server is still running. Stop llama-swap first:"; echo "  sudo systemctl stop llama-swap"; exit 1; }
systemctl is-active --quiet llama-swap && { echo "the llama-swap service is active (even if no model is loaded: it owns port $PORT). Run:"; echo "  sudo systemctl stop llama-swap"; exit 1; }
[ -x "$SRC/build/bin/llama-server" ] || { echo "no profiling build yet — run: $KIT/build-server.sh"; exit 1; }
[ -x "$KIT/membw" ] && [ -x "$KIT/gpubw" ] || { echo "no ceiling tools yet — run: $KIT/build-tools.sh"; exit 1; }
dead=""
for f in "$KIT"/bin/*; do [ -e "$f" ] || dead="$dead $f"; done
[ -z "$dead" ] || { echo "dead symlinks in $KIT/bin (garbage-collected store paths):$dead"; echo "fix as your normal user: $KIT/fix-bin.sh"; exit 1; }

PROF="$KIT/flashprof/$(date +%m%d-%H%M)"
mkdir -p "$PROF"
cp "$KIT/notes.txt" "$PROF/notes.txt" 2>/dev/null
echo "== output: $PROF"

# ------------------------------------------------------- step 3: build facts
{
  echo "--- git"; cd "$SRC"; git log -1 --format='%H %cd %s'; git status --short | head -50
  echo "--- cmake"; grep -E '^(CMAKE_BUILD_TYPE|CMAKE_CUDA_ARCHITECTURES|GGML_NATIVE|GGML_CUDA[A-Z_]*|GGML_AVX[A-Z0-9_]*|CMAKE_C_FLAGS|CMAKE_CXX_FLAGS|CMAKE_CUDA_FLAGS|CMAKE_C_COMPILER|CMAKE_CXX_COMPILER|CMAKE_CUDA_COMPILER)[:=]' build/CMakeCache.txt 2>/dev/null \
    || { echo "(Nix build: cmake flags from the derivation instead)"; nix derivation show "$(readlink -f build/bin/llama-server | xargs nix path-info --derivation 2>/dev/null)" 2>/dev/null | python3 -c 'import json,sys; [print("cmakeFlags:", v["env"].get("cmakeFlags","-"), "\nNIX_CFLAGS_COMPILE:", v["env"].get("NIX_CFLAGS_COMPILE","-"), "\nNVCC_PREPEND_FLAGS:", v["env"].get("NVCC_PREPEND_FLAGS","-")) for v in json.load(sys.stdin).values()]'; }
  echo "--- nvcc"; nvcc --version 2>&1 | tail -2
  echo "--- launcher diff"; git diff -- launch/
} > "$PROF/build.txt" 2>&1
cp "$SRC/launch/Qwen3.8-Flash-Next/serve.sh" "$PROF/serve.sh.used" 2>/dev/null
echo "== build facts written"

# ------------------------------------------------- step 5: hardware ceilings
echo "== hardware ceilings (~5 min, machine idle, GPU to itself)..."
PINNED=0-15 "$KIT/ceilings.sh" "$PROF" "$SRC/models/flash-next.rama"

# ------------------------------------------- step 6: start server under nsys
# Reproduce llama-swap's PRODUCTION launch of this model (NIXOS-ruby
# modules/llm/llama-swap/helpers.nix `tiered` + the models.nix NoBoost entry),
# not a stock serve.sh run:
#   * taskset -c 0-15 — production pins the whole launcher to the P-cores
#     (models.nix `cpus`); a stock serve.sh run is unpinned.
#   * the fork's serve.sh with the model's env exported right before its
#     final exec (tieredServe substitutes exactly there — the later export
#     wins over serve.sh's hardcoded ones): presets defaults (MOE_DYN_VK,
#     MOE_POOL_PIN_MB=16384) + NoBoost's switches + MOE_THINK_CHAIN_OPENAI.
#     ONE deviation: MOE_THINK_MAXTOK_ERROR=0 — the README's fixed bench sends
#     max_tokens=600, and per SERVE.md the fitting mode (=0) is exactly the
#     one for test/bench clients; opencode's own requests always fit the gate,
#     so that branch is never taken by the real workload.
#   * trailing -c 262144 (serve.sh appends "$@"; last -c wins) — llama-swap
#     overrides serve.sh's standalone CTX=163840 fallback the same way;
#     presets.nix's ctx is the source of truth, not serve.sh's.
# ulimit -l unlimited for the 16 GiB pinned pool (llama-swap's unit sets the
# same LimitMEMLOCK).
ulimit -l unlimited
LAUNCH="$SRC/launch/Qwen3.8-Flash-Next"
awk '!done && /^exec "\$SRV"/ { print "export MOE_DYN_VK=3 MOE_POOL_PIN_MB=16384 MOE_THINK_CHAIN_OPENAI=1 MOE_DYN_BOOST=1 MOE_DYN_BOOST_THINK=1 MOE_PREFILL_K=0 MOE_HOT_BOOST_PREFILL=1 MOE_THINK_MAXTOK_ERROR=0"; done=1 } { print }' \
  "$LAUNCH/serve.sh" > "$LAUNCH/serve.sh.flashprof"
chmod +x "$LAUNCH/serve.sh.flashprof"
grep -q 'MOE_POOL_PIN_MB' "$LAUNCH/serve.sh.flashprof" || { echo "FATAL: could not patch serve.sh (its exec line changed?)"; exit 1; }
cp "$LAUNCH/serve.sh.flashprof" "$PROF/serve.sh.flashprof"
echo "== starting server under nsys (log: $PROF/server.log)..."
LLAMA_SERVER="$KIT/nsys-server.sh" MOE_NVTX=1 \
  MOE_TIMERS_FILE="$PROF/timers.bin" MOE_TIMERS_TOKENS=1 \
  MOE_DYN_STATS=1 MOE_POOL_STATS=1 MOE_POOL_TRACE=500 \
  taskset -c 0-15 "$LAUNCH/serve.sh.flashprof" -c 262144 > "$PROF/server.log" 2>&1 &
SERVER_BG=$!

echo -n "== waiting for the server on :$PORT "
ok=""
for i in $(seq 1 180); do
  if python3 - <<'EOF' 2>/dev/null
import urllib.request, sys
urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=3).read()
EOF
  then ok=1; break; fi
  kill -0 "$SERVER_BG" 2>/dev/null || { echo; echo "server died during load — tail of server.log:"; tail -20 "$PROF/server.log"; exit 1; }
  echo -n "."; sleep 5
done
[ -n "$ok" ] || { echo; echo "server did not become healthy in 15 min; see $PROF/server.log"; exit 1; }
echo " up."

# --------------------------------------------------------- step 7: bench
echo "== short fixed bench (~2-3 min; don't use opencode right now)..."
run_bench bench

# --------------------------------------------------------- step 8: capture
echo ""
echo "================================================================"
echo "  CAPTURE STARTING: $MIN minutes."
echo "  In opencode: switch this session's model to"
echo "    qwen-profiler/qwen-profiler (llama-claw provider, image-capable)"
echo "  (llama-swap is down; :8080 is the profiling server directly) and work"
echo "  normally — your turns here are the workload. Do NOT: rebuild llama.cpp,"
echo "  touch llama-swap, run other GPU programs, big downloads, or open $PROF."
echo "  For anything heavy (>30 s) you start, append 'date +%T  <what>'"
echo "  to $PROF/notes.txt."
echo "================================================================"
"$KIT/flashprof.sh" "$PROF" "$MIN"

# ------------------------------------- step 10.1: stop the server (SIGINT)
echo "== stopping the server (SIGINT, so it prints its exit statistics)..."
SRVPID=$(pgrep -x llama-server)
[ -n "$SRVPID" ] && kill -INT $SRVPID
for i in $(seq 1 120); do pgrep -x llama-server > /dev/null || break; sleep 1; done
kill -0 "$SERVER_BG" 2>/dev/null && { kill -INT "$SERVER_BG" 2>/dev/null; sleep 5; kill "$SERVER_BG" 2>/dev/null; }
sleep 2
echo "== exit stats in server.log:"; grep -E 'MOE_(POOL|DYN)_STATS|pool:|dyn:' "$PROF/server.log" | tail -15

# -------------------------------- step 10.2: optional bench without nsys
if [ "${NO_BENCH2:-0}" != 1 ]; then
  echo "== restarting the server exactly as usual (no wrapper, no MOE_* extras) for a clean bench..."
  YAML=$(systemctl cat llama-swap 2>/dev/null | grep -oE '/nix/store/[^ ]*validated-config[^ ]*\.yaml' | head -1)
  NORM=$(grep -oE '/nix/store/[^" ]*-ruby-serve-Qwen3.8[^" ]*/bin/ruby-serve-Qwen3.8[^" ]*' "$YAML" 2>/dev/null | head -1)
  # the ruby-serve wrapper already carries the model env (tieredServe baked it
  # in); llama-swap's cmd additionally does taskset -c 0-15 and appends
  # -c 262144 — reproduce both (production binary, production launch).
  if [ -n "$NORM" ] && [ -x "$NORM" ]; then
    HOME=/var/cache/llama-swap taskset -c 0-15 "$NORM" --port "$PORT" -c 262144 > "$PROF/server-normal.log" 2>&1 &
  else
    echo "  (usual launcher not found in the llama-swap config; using the fork build instead)"
    ulimit -l unlimited; taskset -c 0-15 "$LAUNCH/serve.sh.flashprof" -c 262144 > "$PROF/server-normal.log" 2>&1 &
  fi
  SERVER2=$!
  echo -n "== waiting for the server on :$PORT "
  ok=""
  for i in $(seq 1 180); do
    if python3 - <<'EOF' 2>/dev/null
import urllib.request, sys
urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=3).read()
EOF
    then ok=1; break; fi
    kill -0 "$SERVER2" 2>/dev/null || break
    echo -n "."; sleep 5
  done
  if [ -n "$ok" ]; then
    echo " up."
    run_bench bench-clean
  else
    echo; echo "  server did not come up; skipping the clean bench"
  fi
  SRVPID=$(pgrep -x llama-server)
  [ -n "$SRVPID" ] && kill -INT $SRVPID
  for i in $(seq 1 120); do pgrep -x llama-server > /dev/null || break; sleep 1; done
fi

# ------------------------------------------------------------ step 10.3: pack
cd "$(dirname "$PROF")"
tar --exclude='*.data' -cf - "$(basename "$PROF")" | zstd -T0 -10 > "flashprof-$(basename "$PROF").tar.zst"
chown -R "$OWNER:users" "$(basename "$PROF")" "flashprof-$(basename "$PROF").tar.zst" 2>/dev/null
ls -lh "flashprof-$(basename "$PROF").tar.zst"
echo ""
echo "== DONE. Send this file back: $(pwd)/flashprof-$(basename "$PROF").tar.zst"
echo "== Restore service:  sudo systemctl start llama-swap"
