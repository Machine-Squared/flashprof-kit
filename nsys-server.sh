#!/usr/bin/env bash
# README step 6 wrapper: start llama-server inside an nsys session named "flashprof".
# Nothing is collected until flashprof.sh opens a window (nsys start/stop).
# serve.sh calls this as $LLAMA_SERVER; the real binary comes from SERVBIN.
HERE=$(cd "$(dirname "$0")" && pwd)
SERVBIN=${SERVBIN:-/home/melody/Projects/ruby-llamacppfork/build/bin/llama-server}
[ -x "$SERVBIN" ] || { echo "nsys-server.sh: no server binary at $SERVBIN (run build-server.sh)" >&2; exit 1; }
exec "$HERE/bin/nsys" launch --session=flashprof -t cuda,nvtx --cuda-graph-trace=node "$SERVBIN" "$@"
