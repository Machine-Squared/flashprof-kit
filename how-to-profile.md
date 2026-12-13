# Decode profile for Qwen3.8-Flash-Next on llama-server (Linux, NixOS-friendly)

This captures where decode time goes while the server handles your normal agent work. It rests on two profilers:

- **perf** for the CPU side: samples with call graphs on all CPUs, scheduler events, per-CPU counters, and the memory
  controllers' DRAM read/write counters every 100 ms;
- **nsys** for the GPU side: CUDA traces of the running server (kernels, CUDA graph nodes, copies, and the runtime's
  NVTX ranges per layer and split), and GPU hardware metrics (SM busy, VRAM read/write bandwidth, PCIe traffic).

Around them: the server's own per-pass phase timers, 1 Hz system counters, and ceiling measurements of DRAM, VRAM,
PCIe and NVMe bandwidth. With the ceilings, the in-use numbers can be read as a fraction of what the hardware can do.

**Build:** use GitHub main at commit `COMMIT_TBD` or newer. It contains the expert-pool memory changes we want profiled.

You get one folder (a few hundred MB compressed) to send back. It contains no prompt or reply text. It does contain
process names, the server's command line and environment (only the `MOE_*`, `GGML_*`, `CUDA*`, `OMP_*` and `LLAMA*`
variables), and hardware and kernel settings. Look through it before sending if you want.

**Roles.** Most steps can be done by an AI agent. If the agent's own model is served by this llama-server, a **human**
must do steps 5, 6 and 10, because they stop or restart the server. The agent's job during the capture (step 9) is to
keep working on a real task through the server.

**Time:** ~20 min build and setup, ~5 min ceilings, ~3 min bench, 30 min capture, a few minutes to finish.

**Files** (next to this README, or at the end of it): `flashprof.sh` (capture driver, runs as root), `sampler.py`
(1 Hz counters), `ceilings.sh` with `membw.c` and `gpubw.cu` (bandwidth ceilings), `bench.py` (short fixed decode
bench). Put them all in one folder, e.g. `~/flashprof-kit/`, and run `chmod +x` on the `.sh` and `.py` files.

## 1. Tools

These are needed on the PATH of the shell that runs the scripts:

| tool | NixOS package (example) |
|---|---|
| `perf` | `linuxPackages_latest.perf` (best: the one from the running kernel's `kernelPackages`) |
| `nsys` (Nsight Systems, 2024.x or newer) | `cudaPackages.nsight_systems` (unfree) |
| `python3`, `zstd`, `fio`, `dmidecode`, `lspci` | `python3 zstd fio dmidecode pciutils` |
| `gcc`, `nvcc` | the toolchain you build llama.cpp with |

```sh
NIXPKGS_ALLOW_UNFREE=1 nix-shell -p linuxPackages_latest.perf cudaPackages.nsight_systems python3 zstd fio dmidecode pciutils
nsys status -e      # should end with "System environment is OK" or list only CPU-sampling items (perf covers those)
```

Pick the `cudaPackages` set that matches your CUDA toolkit if several are available. Use one shell (or the same
nix-shell) for everything below. The root steps use `sudo env PATH="$PATH" ...`, because sudo resets PATH on NixOS.

## 2. Build the server for profiling

In the llama.cpp checkout, at the commit above. The flags add three things:
- NVTX ranges, which are compiled in but off unless `MOE_NVTX=1` is set at run time;
- debug symbols (`-g`, which does not change the code);
- frame pointers, so that perf call graphs are complete. Their cost is small.

Also build for the GPU's own architecture (`native`, sm_120 on a 5070 Ti) rather than an older one that runs
JIT-compiled.

```sh
NVTX_INC=$(dirname "$(dirname "$(find /nix/store -maxdepth 4 -path '*/include/nvtx3/nvToolsExt.h' 2>/dev/null | head -1)")")
echo "$NVTX_INC"    # must be an include folder that contains nvtx3/; if empty, point it at your CUDA toolkit's include
FL="-DMOE_NVTX -I$NVTX_INC -g -fno-omit-frame-pointer"
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_NATIVE=ON -DCMAKE_CUDA_ARCHITECTURES=native \
      -DLLAMA_CURL=OFF -DCMAKE_C_FLAGS="$FL" -DCMAKE_CXX_FLAGS="$FL" -DCMAKE_CUDA_FLAGS="-DMOE_NVTX -I$NVTX_INC"
cmake --build build -j --target llama-server
grep -l MOE_NVTX build/bin/*.so build/bin/llama-server     # at least one file must match (NVTX compiled in)
```

Keep any other cmake options you normally use. This binary can stay your everyday build.

Build the ceiling tools in the kit folder:

```sh
cd ~/flashprof-kit
gcc -O3 -march=native -pthread -o membw membw.c
nvcc -O3 -arch=native -std=c++17 -o gpubw gpubw.cu
cd -
```

## 3. Output folder and build facts

From the llama.cpp checkout:

```sh
export PROF=$HOME/flashprof/$(date +%m%d-%H%M)
mkdir -p "$PROF"
{
  echo "--- git"; git log -1 --format='%H %cd %s'; git status --short | head -50
  echo "--- cmake"; grep -E '^(CMAKE_BUILD_TYPE|CMAKE_CUDA_ARCHITECTURES|GGML_NATIVE|GGML_CUDA[A-Z_]*|GGML_AVX[A-Z0-9_]*|CMAKE_C_FLAGS|CMAKE_CXX_FLAGS|CMAKE_CUDA_FLAGS|CMAKE_C_COMPILER|CMAKE_CXX_COMPILER|CMAKE_CUDA_COMPILER)[:=]' build/CMakeCache.txt
  echo "--- nvcc"; nvcc --version 2>&1 | tail -2
  echo "--- launcher diff"; git diff -- launch/
} > "$PROF/build.txt" 2>&1
cp launch/Qwen3.8-Flash-Next/serve.sh "$PROF/serve.sh.used"   # or the launcher you actually use
```

Write a few lines into `$PROF/notes.txt`:
- how the server is pinned to the P cores (taskset, a systemd unit, a wrapper) and the exact CPU list;
- the client or harness (for example Claude Code or opencode) with its version, and its context-limit setting;
- settings changed from the shipped launcher, and whether the MTP sidecar is used;
- what "60 t/s" referred to: which client display or log line, at roughly what context length;
- anything else that runs on the machine during the capture.

## 4. Stop the server

Everything from here on runs on a freshly started server, and step 5 needs the GPU to itself.

## 5. Hardware ceilings (root, server stopped, machine idle)

```sh
sudo env PATH="$PATH" PINNED=0-15 ~/flashprof-kit/ceilings.sh "$PROF" models/flash-next.moe.rama
```

Set `PINNED` to the CPU list the server is pinned to. The last argument is the pool data file (or the GGUF). This takes
about 5 minutes and writes `$PROF/ceilings.txt`, which covers:
- DIMM speed and configuration;
- DRAM read, write and copy bandwidth: on 1 and 4 P cores, on all physical P cores, on all P threads, on all CPUs,
  and on your pinned set;
- VRAM read, write and copy bandwidth;
- PCIe transfers: host to device, device to host and both at once, pinned and pageable, and in 64 KiB to 4 MiB pieces.
  The PCIe link generation and width are sampled during the test;
- O_DIRECT reads of the model file: sequential, and random at 1 MiB, 256 KiB and 64 KiB.

The disk test only reads.

## 6. Start the server under nsys, with profiling switches (human, if the agent runs on this server)

From the llama.cpp checkout, create a small wrapper that starts llama-server inside an nsys session. It collects
nothing until the capture script opens a window:

```sh
cat > ~/flashprof-kit/nsys-server.sh <<EOF
#!/usr/bin/env bash
exec $(command -v nsys) launch --session=flashprof -t cuda,nvtx --cuda-graph-trace=node $PWD/build/bin/llama-server "\$@"
EOF
chmod +x ~/flashprof-kit/nsys-server.sh
```

Start the server the way you normally do, with your usual P-core pinning, plus these variables. The launcher exports
its own settings, and these are not among them, so they pass through:

```sh
LLAMA_SERVER=~/flashprof-kit/nsys-server.sh MOE_NVTX=1 \
MOE_TIMERS_FILE=$PROF/timers.bin MOE_TIMERS_TOKENS=1 \
MOE_DYN_STATS=1 MOE_POOL_STATS=1 MOE_POOL_TRACE=500 \
  launch/Qwen3.8-Flash-Next/serve.sh 2>&1 | tee "$PROF/server.log"
```

If you pin with `taskset -c LIST`, put it in front of `launch/...`; the pinning carries over to the server.

- `LLAMA_SERVER` makes the launcher start the server through the wrapper. `nsys sessions list` (as the same user)
  should now show `flashprof`.
- `MOE_NVTX=1` turns on the NVTX ranges compiled in during step 2.
- `MOE_TIMERS_FILE` appends 88 bytes per forward pass: the time spent in each scheduler phase (inputs, GPU wait, CPU
  expert compute, time between calls). Its cost is a few clock reads per pass.
- `MOE_DYN_STATS` and `MOE_POOL_STATS` print the GPU expert cache and host expert pool counters **when the server exits
  cleanly** (step 10). `MOE_POOL_TRACE=500` prints one pool line every 500 decode steps.
- Keep `PROF` absolute. Run this in its own terminal or tty, since the server stays in the foreground.

Wait until the log shows the model loaded and the server listening. Close other heavy programs.

## 7. Short fixed bench (2-3 min, nothing else talking to the server)

```sh
python3 ~/flashprof-kit/bench.py "$PROF" 8080      # port of your server
```

This sends one warm-up and three short chat requests with 600-token replies. It prints prompt and decode speed for
each, read from the server's own timings: a short-context number we can compare with ours. Your agent sessions run at
much longer contexts, which decode slower.

## 8. Start the capture (root)

In a second terminal or tty:

```sh
sudo env PATH="$PATH" ~/flashprof-kit/flashprof.sh "$PROF" 30
```

If several llama-server processes run, add `PID=<server pid>` after `env`. The script runs for 30 minutes and records:

- **Once:** OS, kernel command line, CPU topology, frequency governor and EPP, DIMMs, memory, swap/zram, THP,
  `nvidia-smi -q`, the GPU's PCIe link, the server's command line, environment, limits and CPU affinity, the model files'
  filesystem and mount options, NVMe model and link, and the top processes.
- **Throughout:** DRAM read/write traffic from the memory controllers every 100 ms. Every second: per-thread CPU time
  and which core each server thread is on, per-core busy time and frequency, page faults, reclaim, swap, memory
  pressure, disk reads, and the size of the timer file (which shows when the server decodes). GPU clocks, power,
  utilization and PCIe link every 0.5 s.
- **perf:** four 40 s windows of system-wide sampling with call graphs, 10 s of scheduler events (switches, wakeups,
  migrations), and 20 s of per-CPU counters.
- **nsys:** two 20 s windows of GPU metrics at 20 kHz, then two 6 s CUDA trace windows in the server's session.

Every window starts only while the server is decoding, which the script checks through the timer file. The first
window opens after 3 minutes. At the end it writes text reports from the perf data on your machine, where the
binaries' symbols are, then logs "reports done". Its log is `$PROF/profile.log`. If decode pauses for a long stretch
(long tool runs), the windows wait. A run with fewer windows is still useful.

The traces slow the server a little while a window is open. Speeds measured during the capture are not the result;
the shares and timings inside them are.

## 9. During the capture (agent)

Keep working on your current task through this server, as you normally would. The capture is meant to show real agent
turns: long contexts, thinking, tool calls, and replies of all sizes.

- Keep going for the whole 30 minutes. Many turns with real decode are what matter. Long sessions are fine; do not
  clear or compact the context just for the profile.
- Running the task's own tools (tests, builds of the project you work on, searches) is fine; that is the real load.
  Do **not**, during the capture: rebuild llama.cpp, restart or reconfigure the server, run other GPU programs, start
  large downloads or copies, or open the capture files.
- Each time you start something heavy that takes more than ~30 s (a full test suite, a compile), append a line to
  `$PROF/notes.txt` with `date '+%T'` and what it was.
- When `$PROF/profile.log` shows "reports done", finish your current turn normally.

## 10. Stop the server, optional untraced bench, pack (human, if the agent runs on this server)

1. Stop the server with **Ctrl-C** in its terminal (SIGINT), or with `kill -INT <llama-server pid>`. Do not use
   `kill -9`. Wait for it to exit: the counters from step 6 are printed at exit and end up in `server.log`.
2. Optional, 5 minutes, and useful: start the server once more exactly as you normally do (no wrapper, no extra
   variables), wait for it to load, and run `python3 ~/flashprof-kit/bench.py "$PROF" 8080` again. This gives the bench
   without nsys in the process. The results are appended to the same `bench.jsonl`.
3. Pack the folder. The raw perf files are left out, since their reports and symbolized dumps are already in it:

```sh
cd "$(dirname "$PROF")"
tar --exclude='*.data' -cf - "$(basename "$PROF")" | zstd -T0 -10 > "flashprof-$(basename "$PROF").tar.zst"
ls -lh flashprof-*.tar.zst
```

Send that file back. If something failed or the server crashed, send the folder anyway, along with a note about what
happened.

## What is in the folder

| file | content |
|---|---|
| `build.txt`, `serve.sh.used`, `notes.txt` | build options, launcher, your notes |
| `ceilings.txt`, `ceilings_gpu_samples.csv` | DRAM / VRAM / PCIe / NVMe ceilings, GPU clocks and link during the test |
| `server.log` | server output incl. per-request timings and exit statistics |
| `bench.jsonl` | bench requests with the server's timings (under nsys, then optionally without) |
| `timers.bin` | per-pass scheduler phase times (monotonic clock) |
| `imc.csv` | DRAM controller read/write traffic every 100 ms |
| `info/*.txt` | system snapshot |
| `samples.jsonl`, `gpu.csv`, `dmon.txt` | 1 Hz system and thread counters, 0.5 s GPU samples |
| `perfN.top.txt`, `.cpu.txt`, `.threads.txt`, `.server_callgraph.txt` | perf reports per window |
| `perfN.flat.zst`, `perfN.server_stacks.zst` | symbolized samples (all processes flat; the server with stacks) |
| `sched.script.zst`, `sched.timehist_summary.txt`, `perfstat_percpu.csv` | scheduler events, per-CPU counters |
| `gpumetricsN.nsys-rep` | GPU hardware metrics windows |
| `cudaN.nsys-rep` | CUDA trace windows (kernels, graph nodes, copies, NVTX) |
| `nsys.log`, `perf.err`, `profile.log` | tool output and the capture timeline (monotonic timestamps) |

## Appendix: the kit files

Save each block under its name in one folder (e.g. `~/flashprof-kit/`).

### `flashprof.sh`

```bash
#!/usr/bin/env bash
# Profile a running llama-server while it serves normal work. Run as root:
#   sudo env PATH="$PATH" ./flashprof.sh OUTDIR [MINUTES]        (default 30 minutes)
# The server should run under `nsys launch --session=flashprof` (see README) for the CUDA trace windows.
# Env: PID=server pid (default: the only llama-server), PERF / NSYS = binaries, SKIP=seconds before the first window
#      (default 180), GAP=seconds between perf windows (default 90), WIN=seconds per perf window (default 40),
#      CWIN=seconds per CUDA trace window (default 6), NCUDA=number of CUDA trace windows (default 2).
set -u
OUT=$(realpath "${1:?usage: sudo $0 OUTDIR [MINUTES]}")
MIN=${2:-30}
PERF=$(command -v "${PERF:-perf}")
NSYS=$(command -v "${NSYS:-nsys}")
SKIP=${SKIP:-180}
GAP=${GAP:-90}
WIN=${WIN:-40}
CWIN=${CWIN:-6}
NCUDA=${NCUDA:-2}
SESSION=flashprof
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT/info"
[ "$(id -u)" = 0 ] || { echo "run as root (sudo): system-wide perf, uncore counters and GPU metrics need it"; exit 1; }
for t in python3 zstd runuser; do command -v $t > /dev/null || { echo "$t not found"; exit 1; }; done
[ -n "$PERF" ] || { echo "perf not found (set PERF=/path/to/perf)"; exit 1; }
[ -n "$NSYS" ] || { echo "nsys not found (set NSYS=/path/to/nsys)"; exit 1; }

PID=${PID:-$(pgrep -x llama-server)}
[ -n "$PID" ] || { echo "no llama-server process found"; exit 1; }
[ "$(echo "$PID" | wc -w)" = 1 ] || { echo "several llama-server processes ($PID): set PID=..."; exit 1; }
OWNER=$(stat -c %U "/proc/$PID")
TIMERS=$(tr '\0' '\n' < "/proc/$PID/environ" | sed -n 's/^MOE_TIMERS_FILE=//p')
case "$TIMERS" in ""|/*) ;; *) TIMERS="$(readlink -f "/proc/$PID/cwd")/$TIMERS" ;; esac
asowner() { runuser -u "$OWNER" -- "$@"; }

mono() { python3 -c 'import time; print(time.monotonic_ns())'; }
log() { echo "$(date '+%F %T') mono_ns=$(mono) $*" | tee -a "$OUT/profile.log"; }
START=$(date +%s)
END=$((START + MIN * 60))
log "start: server pid $PID (user $OWNER), $MIN min, timers file '${TIMERS:-none}'"
[ -n "$TIMERS" ] || log "WARNING: the server has no MOE_TIMERS_FILE; windows start at fixed times instead of during decode"
if asowner "$NSYS" sessions list 2>/dev/null | grep -qw "$SESSION"; then HAVE_SESSION=1; else HAVE_SESSION=0
  log "WARNING: no nsys session '$SESSION' for user $OWNER: the server was not started under nsys launch; CUDA trace windows skipped"; fi
tr '\0' '\n' < "/proc/$PID/environ" | grep -q '^MOE_NVTX=1$' || log "WARNING: MOE_NVTX=1 is not set for the server: CUDA traces will have no per-layer ranges"

# ---------------------------------------------------------------- one-time system snapshot
I="$OUT/info"
{
  uname -a; cat /etc/os-release 2>/dev/null; command -v nixos-version >/dev/null && nixos-version
  echo "--- cmdline"; cat /proc/cmdline
  echo "--- uptime"; uptime
} > "$I/os.txt" 2>&1
{
  lscpu; echo "--- lscpu -e"; lscpu -e=CPU,CORE,SOCKET,ONLINE,MAXMHZ,MINMHZ 2>/dev/null
  echo "--- P cores (cpu_core)"; cat /sys/devices/cpu_core/cpus 2>/dev/null
  echo "--- E cores (cpu_atom)"; cat /sys/devices/cpu_atom/cpus 2>/dev/null
  echo "--- driver / governor / EPP per cpu"
  cat /sys/devices/system/cpu/intel_pstate/status 2>/dev/null
  for c in /sys/devices/system/cpu/cpu[0-9]*; do
    echo "$(basename "$c") $(cat "$c/cpufreq/scaling_driver" "$c/cpufreq/scaling_governor" \
      "$c/cpufreq/energy_performance_preference" "$c/cpufreq/scaling_max_freq" 2>/dev/null | tr '\n' ' ')"
  done
} > "$I/cpu.txt" 2>&1
{
  free -m; echo "--- meminfo"; cat /proc/meminfo
  echo "--- swap"; swapon --show 2>/dev/null; zramctl 2>/dev/null
  echo "--- sysctl"; sysctl vm.swappiness vm.min_free_kbytes vm.watermark_scale_factor vm.dirty_ratio \
    vm.dirty_background_ratio vm.vfs_cache_pressure vm.overcommit_memory kernel.numa_balancing 2>/dev/null
  echo "--- THP"; cat /sys/kernel/mm/transparent_hugepage/enabled /sys/kernel/mm/transparent_hugepage/defrag
  echo "--- MGLRU"; cat /sys/kernel/mm/lru_gen/enabled 2>/dev/null
  echo "--- hugepages"; grep -i huge /proc/meminfo
} > "$I/mem.txt" 2>&1
{
  nvidia-smi; nvidia-smi -q
  echo "--- driver"; cat /proc/driver/nvidia/version; cat /proc/driver/nvidia/params 2>/dev/null
  echo "--- lspci"; for d in $(lspci -D 2>/dev/null | awk '/VGA|3D controller/ && /NVIDIA/ {print $1}'); do
    lspci -vvv -s "$d"; done
} > "$I/gpu.txt" 2>&1
{
  echo "--- server pid $PID"; tr '\0' ' ' < "/proc/$PID/cmdline"; echo
  echo "--- server env (MOE_/GGML_/CUDA/OMP/LLAMA only)"
  tr '\0' '\n' < "/proc/$PID/environ" | grep -E '^(MOE_|GGML_|CUDA|OMP_|LLAMA|GOMP|KMP_)' | sort
  echo "--- limits"; cat "/proc/$PID/limits"
  echo "--- status"; cat "/proc/$PID/status"
  echo "--- cpu affinity"; taskset -pc "$PID" 2>/dev/null
  echo "--- cgroup"; cat "/proc/$PID/cgroup"
  BIN=$(readlink -f "/proc/$PID/exe"); echo "--- binary $BIN"; file "$BIN"
  echo "--- mapped ggml/llama libraries"
  for l in $(awk '{print $6}' "/proc/$PID/maps" | grep -E 'ggml|llama|libcuda|libcublas|libgomp' | sort -u); do
    file -L "$l"; done
  echo "--- open model files"
  for fd in /proc/$PID/fd/*; do
    t=$(readlink "$fd"); case "$t" in *.gguf|*.rama) ls -lL "$t"; df -T "$t" | tail -1; findmnt -T "$t" -o TARGET,SOURCE,FSTYPE,OPTIONS | tail -1;;
    esac; done | sort -u
} > "$I/server.txt" 2>&1
{
  lsblk -o NAME,MODEL,SIZE,ROTA,TRAN,FSTYPE,MOUNTPOINT 2>/dev/null
  echo "--- nvme"; for n in /sys/class/nvme/nvme*; do echo "$(basename "$n") $(cat "$n/model" 2>/dev/null) \
    link $(cat "$n/device/current_link_speed" "$n/device/current_link_width" 2>/dev/null | tr '\n' ' ')"; done
  for q in /sys/block/nvme*n*/queue; do echo "$q sched=$(cat $q/scheduler) ra_kb=$(cat $q/read_ahead_kb) nr_req=$(cat $q/nr_requests)"; done
  echo "--- sensors"; command -v sensors >/dev/null && sensors
} > "$I/disk.txt" 2>&1
{
  echo "--- top CPU"; ps -eo pid,pcpu,pmem,rss,comm --sort=-pcpu | head -25
  echo "--- top RSS"; ps -eo pid,pcpu,pmem,rss,comm --sort=-rss | head -25
  echo "--- server threads"; ps -L -p "$PID" -o tid,psr,stat,pcpu,comm
} > "$I/procs.txt" 2>&1
{ "$PERF" version; "$NSYS" --version; echo "--- nsys status -e"; "$NSYS" status -e; echo "--- sessions"; asowner "$NSYS" sessions list
  echo "--- perf PMUs"; ls /sys/bus/event_source/devices/; } > "$I/tools.txt" 2>&1
dmidecode -t memory 2>/dev/null | grep -E '^\s+(Size|Speed|Configured Memory Speed|Part Number|Rank|Locator):' | grep -v 'No Module' > "$I/dimms.txt"
log "snapshot done"

# ---------------------------------------------------------------- continuous samplers (until END)
python3 "$HERE/sampler.py" "$PID" "$OUT" "$END" "${TIMERS:-}" 2> "$OUT/sampler.err" &
SAMPLER=$!
timeout $((END - $(date +%s))) nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,clocks.sm,clocks.mem,power.draw,temperature.gpu,pcie.link.gen.current,pcie.link.width.current,memory.used,clocks_throttle_reasons.active \
  --format=csv -lms 500 > "$OUT/gpu.csv" 2>&1 &
timeout $((END - $(date +%s))) nvidia-smi dmon -s puct -o DT > "$OUT/dmon.txt" 2>&1 &
# DRAM traffic from the memory controllers' counters, every 100 ms (client Intel: uncore_imc_free_running_*)
IMC=""
for d in /sys/bus/event_source/devices/uncore_imc*; do
  [ -d "$d/events" ] || continue
  for e in data_read data_write data_reads data_writes cas_count_read cas_count_write; do
    [ -f "$d/events/$e" ] && IMC+="${IMC:+,}$(basename "$d")/$e/"
  done
done
if [ -n "$IMC" ]; then
  log "DRAM counters every 100 ms: $IMC"
  "$PERF" stat -a -x, -I 100 -e "$IMC" -o "$OUT/imc.csv" -- sleep $((END - $(date +%s))) 2>> "$OUT/perf.err" &
else
  log "WARNING: no uncore_imc PMU found; no DRAM bandwidth timeline"
fi
log "samplers running"

# ---------------------------------------------------------------- windows, each started while the server decodes
decoding() {   # the timer file grows by >= one 256-record flush within 12 s while the server decodes
  [ -n "$TIMERS" ] || { sleep 12; return 0; }
  local a b; a=$(stat -c %s "$TIMERS" 2>/dev/null || echo 0); sleep 12; b=$(stat -c %s "$TIMERS" 2>/dev/null || echo 0)
  [ $((b - a)) -ge 22528 ]
}
wait_decode() { while [ "$(date +%s)" -lt $((END - WIN)) ]; do decoding && return 0; done; return 1; }
sleep_until() { local d=$(($1 - $(date +%s))); [ $d -gt 0 ] && sleep $d; }

sleep_until $((START + SKIP))
GM=--gpu-metrics-devices=all
"$NSYS" profile --help 2>/dev/null | grep -q -- --gpu-metrics-devices || GM=--gpu-metrics-device=all
gpu_metrics() {   # system-wide GPU counters, no attach: SM busy, VRAM read/write bandwidth, PCIe rx/tx
  wait_decode || return
  log "nsys GPU metrics $1 (20 s, 20 kHz)"
  "$NSYS" profile -t none -s none --cpuctxsw=none $GM --gpu-metrics-frequency=20000 \
    -o "$OUT/gpumetrics$1" -f true sleep 20 >> "$OUT/nsys.log" 2>&1
  log "nsys GPU metrics $1 done rc=$?"
}
# phase A: perf windows (CPU side), GPU metrics, scheduler events, per-CPU counters; leaves time for phase B
CRES=$(( HAVE_SESSION ? NCUDA * (CWIN + 75) + 60 : 0 ))
for i in 1 2 3 4; do
  [ "$(date +%s)" -lt $((END - CRES - WIN)) ] || { log "phase A: out of time after $((i - 1)) perf windows"; break; }
  wait_decode || { log "no more decode before the end"; break; }
  log "perf window $i (${WIN}s, all CPUs, 499 Hz, call graphs)"
  "$PERF" record -a -g -F 499 -k CLOCK_MONOTONIC -o "$OUT/perf$i.data" -- sleep "$WIN" 2>> "$OUT/perf.err"
  log "perf window $i done"
  case $i in
    1) gpu_metrics 1
       if wait_decode; then log "sched window (10 s: switches, wakeups, migrations)"
         "$PERF" record -a -k CLOCK_MONOTONIC -e sched:sched_switch -e sched:sched_wakeup -e sched:sched_migrate_task \
           -o "$OUT/sched.data" -- sleep 10 2>> "$OUT/perf.err"; log "sched window done"; fi ;;
    2) if wait_decode; then log "perf stat per CPU (20 s)"
         "$PERF" stat -a -A -x, -e cycles,instructions,cpu-clock,context-switches,cpu-migrations,page-faults \
           -o "$OUT/perfstat_percpu.csv" -- sleep 20 2>> "$OUT/perf.err"; log "perf stat done"; fi ;;
    3) gpu_metrics 2 ;;
  esac
  [ $i -lt 4 ] && sleep_until $(( $(date +%s) + GAP < END - CRES ? $(date +%s) + GAP : END - CRES ))
done
# phase B: CUDA trace windows in the server's nsys session (kernels, graph nodes, copies, NVTX split ranges)
if [ "$HAVE_SESSION" = 1 ]; then
  for i in $(seq "$NCUDA"); do
    wait_decode || { log "no decode for a CUDA trace window"; break; }
    log "CUDA trace window $i (${CWIN}s)"
    asowner "$NSYS" start --session=$SESSION -s none --cpuctxsw=none -o "$OUT/cuda$i" -f true >> "$OUT/nsys.log" 2>&1 \
      || { log "nsys start failed (see nsys.log)"; break; }
    sleep "$CWIN"
    asowner "$NSYS" stop --session=$SESSION >> "$OUT/nsys.log" 2>&1
    log "CUDA trace window $i done rc=$?"
    [ "$i" -lt "$NCUDA" ] && sleep 60
  done
fi
sleep_until "$END"
wait "$SAMPLER" 2>/dev/null
log "capture done, writing reports"

# ---------------------------------------------------------------- text reports (symbols resolve here, not on our side)
for d in "$OUT"/perf[0-9].data; do
  [ -f "$d" ] || continue
  b=${d%.data}
  "$PERF" report -i "$d" --stdio --no-children -g none --sort comm,dso,sym --percent-limit 0.1 > "$b.top.txt" 2>/dev/null
  "$PERF" report -i "$d" --stdio --no-children -g none --sort cpu --percent-limit 0 > "$b.cpu.txt" 2>/dev/null
  "$PERF" report -i "$d" --stdio --no-children -g none --pid "$PID" --sort pid,sym --percent-limit 0.2 > "$b.threads.txt" 2>/dev/null
  "$PERF" report -i "$d" --stdio --no-children --pid "$PID" --sort dso,sym -g graph,0.5,caller,function,percent \
    --percent-limit 1 > "$b.server_callgraph.txt" 2>/dev/null
  "$PERF" script -i "$d" -G -F comm,pid,tid,cpu,time,period,ip,sym,dso 2>/dev/null | zstd -q -T0 -6 > "$b.flat.zst"
  "$PERF" script -i "$d" --pid "$PID" -F tid,cpu,time,period,ip,sym,dso 2>/dev/null | zstd -q -T0 -6 > "$b.server_stacks.zst"
done
if [ -f "$OUT/sched.data" ]; then
  "$PERF" script -i "$OUT/sched.data" -F comm,pid,tid,cpu,time,event,trace 2>/dev/null | zstd -q -T0 -6 > "$OUT/sched.script.zst"
  "$PERF" sched timehist -i "$OUT/sched.data" -s 2>/dev/null | tail -200 > "$OUT/sched.timehist_summary.txt"
fi
chown -R "$OWNER" "$OUT" 2>/dev/null
log "reports done. Next: stop the server with Ctrl-C (SIGINT) so it prints its exit statistics, then pack the folder."
```

### `sampler.py`

```python
#!/usr/bin/env python3
"""1 Hz sampler for a llama-server profile. Usage: sampler.py PID OUTDIR END_EPOCH_SECONDS [TIMERS_FILE]

Writes OUTDIR/samples.jsonl, one JSON object per second with raw counters (the reader computes deltas):
mono_ns / wall_ns (CLOCK_MONOTONIC = the clock of perf -k CLOCK_MONOTONIC and of the server's timer file),
server process + per-thread CPU time / state / last CPU, per-CPU busy jiffies and frequency, vmstat, meminfo (every 5 s),
pressure, disk counters, size of the server's timer file (grows while it decodes).
"""
import json, os, re, sys, time

pid, out, end = int(sys.argv[1]), sys.argv[2], float(sys.argv[3])
timers = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] else None

VMSTAT = ("pgmajfault", "pgfault", "pswpin", "pswpout", "pgscan_kswapd", "pgscan_direct", "pgsteal_kswapd",
          "pgsteal_direct", "workingset_refault_file", "workingset_refault_anon", "allocstall_normal",
          "allocstall_movable", "compact_stall", "thp_fault_alloc", "thp_fault_fallback", "nr_free_pages",
          "nr_mlock", "oom_kill", "pgpgin", "pgpgout")
MEMINFO = ("MemTotal", "MemFree", "MemAvailable", "Cached", "Buffers", "Mlocked", "AnonPages", "Shmem", "Unevictable",
           "SwapTotal", "SwapFree", "Dirty", "Writeback", "AnonHugePages", "HugePages_Free")
DISK = re.compile(r"^(nvme\d+n\d+|sd[a-z]+|vd[a-z]+|zram\d+|dm-\d+|md\d+)$")
NCPU = os.cpu_count() or 1


def read(path):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return None


def stat_fields(text):
    # fields after "(comm)": index k-3 holds field k of proc(5)
    r = text.rfind(")")
    return text[text.find("(") + 1:r], text[r + 2:].split()


def sample(tick):
    s = {"mono_ns": time.monotonic_ns(), "wall_ns": time.time_ns()}
    t = read(f"/proc/{pid}/stat")
    if t is None:
        s["server_gone"] = True
        return s
    _, f = stat_fields(t)
    s["proc"] = {"minflt": int(f[7]), "majflt": int(f[9]), "utime": int(f[11]), "stime": int(f[12]),
                 "threads": int(f[17]), "rss_pages": int(f[21])}
    io = read(f"/proc/{pid}/io")
    if io:
        s["proc_io"] = {k: int(v) for k, v in (l.split(": ") for l in io.splitlines()) if k in ("read_bytes", "rchar")}
    th = []
    try:
        tids = os.listdir(f"/proc/{pid}/task")
    except OSError:
        tids = []
    for tid in tids:
        t = read(f"/proc/{pid}/task/{tid}/stat")
        if not t:
            continue
        comm, f = stat_fields(t)
        # tid, name, state, utime, stime, last cpu, majflt (jiffies are USER_HZ = 100 Hz)
        th.append([int(tid), comm, f[0], int(f[11]), int(f[12]), int(f[36]), int(f[9])])
    s["threads"] = th
    cpus = {}
    for line in (read("/proc/stat") or "").splitlines():
        if line.startswith("cpu") and line[3:4].isdigit():
            p = line.split()
            v = list(map(int, p[1:9]))
            cpus[p[0][3:]] = [sum(v) - v[3] - v[4], v[3] + v[4], v[4]]   # busy, idle (+iowait), iowait
        elif line.startswith("ctxt") or line.startswith("procs_running") or line.startswith("procs_blocked"):
            a, b = line.split()
            s[a] = int(b)
    s["cpu"] = cpus
    fr = {}
    for c in range(NCPU):
        v = read(f"/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq")
        if v:
            fr[c] = int(v) // 1000
    s["mhz"] = fr
    vm = {}
    for line in (read("/proc/vmstat") or "").splitlines():
        k, v = line.split()
        if k in VMSTAT or k.startswith("pgsteal_") or k.startswith("pgscan_"):
            vm[k] = int(v)
    s["vmstat"] = vm
    if tick % 5 == 0:
        mi = {}
        for line in (read("/proc/meminfo") or "").splitlines():
            k, v = line.split(":", 1)
            if k in MEMINFO:
                mi[k] = int(v.split()[0])
        s["meminfo_kb"] = mi
    pr = {}
    for r in ("cpu", "memory", "io"):
        t = read(f"/proc/pressure/{r}")
        if t:
            for line in t.splitlines():
                kind, rest = line.split(" ", 1)
                pr[f"{r}_{kind}_total_us"] = int(rest.rsplit("total=", 1)[1])
    s["pressure"] = pr
    dk = {}
    for line in (read("/proc/diskstats") or "").splitlines():
        p = line.split()
        if len(p) >= 14 and DISK.match(p[2]):
            # reads done, sectors read, ms reading, writes done, sectors written, in flight, ms busy
            dk[p[2]] = [int(p[3]), int(p[5]), int(p[6]), int(p[7]), int(p[9]), int(p[11]), int(p[12])]
    s["disk"] = dk
    if timers:
        try:
            s["timers_bytes"] = os.path.getsize(timers)
        except OSError:
            pass
    return s


def main():
    with open(os.path.join(out, "samples.jsonl"), "a") as fo:
        tick, nxt = 0, time.monotonic()
        while time.time() < end:
            s = sample(tick)
            fo.write(json.dumps(s, separators=(",", ":")) + "\n")
            fo.flush()
            if s.get("server_gone"):
                break
            tick += 1
            nxt += 1.0
            time.sleep(max(0.0, nxt - time.monotonic()))


main()
```

### `ceilings.sh`

```bash
#!/usr/bin/env bash
# Hardware ceilings: DRAM bandwidth per CPU set, VRAM and PCIe bandwidth, NVMe reads of the model file.
# Run as root with the server STOPPED and the machine otherwise idle:
#   sudo env PATH="$PATH" ./ceilings.sh OUTDIR [MODEL_FILE]
# Env: PINNED=cpu list the server is pinned to (e.g. 0-15 or 0,2,4,6), added as its own DRAM row.
set -u
OUT=$(realpath "${1:?usage: sudo $0 OUTDIR [MODEL_FILE]}")
MODELF=${2:-}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
R="$OUT/ceilings.txt"
[ "$(id -u)" = 0 ] || { echo "run as root (dmidecode, page-cache drop for the disk test)"; exit 1; }
pgrep -x llama-server > /dev/null && { echo "llama-server is running: stop it first (the GPU test needs the whole GPU)"; exit 1; }
[ -x "$HERE/membw" ] && [ -x "$HERE/gpubw" ] || { echo "build membw and gpubw first (see README)"; exit 1; }
exec > >(tee -a "$R") 2>&1
echo "=== ceilings $(date '+%F %T')"

echo "--- DIMMs"
dmidecode -t memory 2>/dev/null | grep -E '^\s+(Size|Speed|Configured Memory Speed|Part Number|Manufacturer|Rank|Configured Voltage|Locator):' | grep -v 'No Module'

# CPU sets: one thread per physical P core (first SMT sibling), 1 / 4 of them, all P logical CPUs, every CPU
expand() { python3 -c '
import sys
out = []
for part in sys.argv[1].split(","):
    if "-" in part:
        a, b = map(int, part.split("-")); out += range(a, b + 1)
    elif part:
        out.append(int(part))
print(",".join(map(str, out)))' "$1"; }
ALL=$(expand "$(cat /sys/devices/system/cpu/online)")
PLOG=$(expand "$(cat /sys/devices/cpu_core/cpus 2>/dev/null || cat /sys/devices/system/cpu/online)")
PPHYS=$(for c in ${PLOG//,/ }; do s=$(cut -d, -f1 < /sys/devices/system/cpu/cpu$c/topology/thread_siblings_list); s=${s%%-*}; [ "$s" = "$c" ] && echo -n "$c,"; done); PPHYS=${PPHYS%,}
P1=${PPHYS%%,*}
P4=$(echo "$PPHYS" | cut -d, -f1-4)
echo "--- DRAM bandwidth (membw, 4 GiB buffer, best of 7)"
for set in "$P1" "$P4" "$PPHYS" "$PLOG" "$ALL" ${PINNED:+"$(expand "$PINNED")"}; do
  "$HERE/membw" "$set" 4096 7
done

echo "--- GPU (gpubw), with nvidia-smi samples during the test"
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,pcie.link.gen.current,pcie.link.width.current,power.draw \
  --format=csv,noheader -lms 250 > "$OUT/ceilings_gpu_samples.csv" 2>&1 &
SMI=$!
"$HERE/gpubw" 2048 1024 10
kill $SMI 2>/dev/null
echo "PCIe link during the test (gen, width; most common):"
awk -F', ' '{print $4, $5}' "$OUT/ceilings_gpu_samples.csv" | sort | uniq -c | sort -rn | head -3
echo "max clocks during the test (SM, mem):"
awk -F', ' '{gsub(/ MHz/,""); if ($2>s) s=$2; if ($3>m) m=$3} END {print s, m}' "$OUT/ceilings_gpu_samples.csv"

if [ -n "$MODELF" ] && command -v fio > /dev/null; then
  echo "--- NVMe reads of $MODELF (O_DIRECT, 20 s each)"
  df -T "$MODELF" | tail -1
  for j in "seq 4m 4" "rand 1m 32" "rand 256k 64" "rand 64k 64"; do
    set -- $j
    rw=$([ "$1" = seq ] && echo read || echo randread)
    fio --name=c --filename="$MODELF" --readonly --direct=1 --ioengine=io_uring --rw=$rw --bs=$2 --iodepth=$3 \
      --runtime=20 --time_based --numjobs=1 --group_reporting --output-format=terse --terse-version=3 2>/dev/null |
      awk -F';' -v j="$1 bs=$2 qd=$3" '{printf "%-20s %8.0f MB/s  %8.0f IOPS  mean lat %.0f us\n", j, $7/1000*1.024, $8, $40}'
  done
elif [ -n "$MODELF" ]; then
  echo "--- NVMe: fio not found, disk test skipped"
fi
echo "=== done"
```

### `membw.c`

```c
// membw: DRAM bandwidth with threads pinned to given CPUs.
//   gcc -O3 -march=native -pthread -o membw membw.c
//   ./membw CPULIST [SIZE_MIB=4096] [REPS=7]        e.g. ./membw 0,2,4,6,8,10,12,14
// One buffer (far larger than the last-level cache), split evenly across the threads. Reports the best of REPS for
// read (sum of 64-bit words), write (store of a constant) and copy (half the buffer to the other half; bytes counted
// = read + write). GB = 1e9 bytes.
#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

static uint8_t * buf;
static size_t size;
static int nth, reps, cpus[1024];
static pthread_barrier_t bar;
static volatile uint64_t sink;
static double best[3];

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static uint64_t rd(const uint64_t * p, size_t n) {
    uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    for (size_t i = 0; i < n; i += 8) {
        a0 += p[i]; a1 += p[i + 1]; a2 += p[i + 2]; a3 += p[i + 3];
        a4 += p[i + 4]; a5 += p[i + 5]; a6 += p[i + 6]; a7 += p[i + 7];
    }
    return a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}

static void * worker(void * arg) {
    int id = (int) (intptr_t) arg;
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(cpus[id], &cs);
    if (pthread_setaffinity_np(pthread_self(), sizeof cs, &cs) != 0) fprintf(stderr, "pin to cpu %d failed\n", cpus[id]);
    size_t chunk = size / nth / 64 * 64, off = chunk * id;
    memset(buf + off, 1, chunk);   // first touch on this thread
    size_t half = chunk / 2 / 64 * 64;
    for (int test = 0; test < 3; test++) {
        for (int r = 0; r < reps; r++) {
            pthread_barrier_wait(&bar);
            double t0 = now();
            if (test == 0) sink += rd((const uint64_t *) (buf + off), chunk / 8);
            else if (test == 1) memset(buf + off, r + 2, chunk);
            else memcpy(buf + off + half, buf + off, half);
            pthread_barrier_wait(&bar);
            if (id == 0) {
                double dt = now() - t0, bytes = test == 2 ? 2.0 * half * nth : (double) chunk * nth;
                double gbs = bytes / dt / 1e9;
                if (gbs > best[test]) best[test] = gbs;
            }
        }
    }
    return NULL;
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s CPULIST [SIZE_MIB] [REPS]\n", argv[0]); return 1; }
    char * s = strdup(argv[1]);
    for (char * tok = strtok(s, ","); tok && nth < 1024; tok = strtok(NULL, ",")) cpus[nth++] = atoi(tok);
    size = (size_t) (argc > 2 ? atol(argv[2]) : 4096) << 20;
    reps = argc > 3 ? atoi(argv[3]) : 7;
    buf = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (buf == MAP_FAILED) { perror("mmap"); return 1; }
    madvise(buf, size, MADV_HUGEPAGE);
    pthread_barrier_init(&bar, NULL, nth);
    pthread_t th[1024];
    for (int i = 0; i < nth; i++) pthread_create(&th[i], NULL, worker, (void *) (intptr_t) i);
    for (int i = 0; i < nth; i++) pthread_join(th[i], NULL);
    printf("threads %2d  cpus %-40s  read %6.1f GB/s  write %6.1f GB/s  copy %6.1f GB/s\n", nth, argv[1], best[0], best[1],
           best[2]);
    return 0;
}
```

### `gpubw.cu`

```cuda
// gpubw: VRAM and PCIe bandwidth ceilings. Run with nothing else on the GPU.
//   nvcc -O3 -arch=native -o gpubw gpubw.cu
//   ./gpubw [VRAM_MIB=2048] [HOST_MIB=1024] [REPS=10]
// VRAM: read kernel (16-byte loads, one sum per thread), write kernel, device-to-device copy (bytes = read + write).
// PCIe: pinned host <-> device copies one way at a time and both ways at once, pageable host -> device.
// Best of REPS, timed with CUDA events. GB = 1e9 bytes.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)

__global__ void kread(const int4 * __restrict__ p, size_t n, int * out) {
    int acc = 0;
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        int4 v = p[i]; acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x7fffffff) *out = acc;   // practically never true; keeps the loads
}
__global__ void kwrite(int4 * __restrict__ p, size_t n, int v) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        p[i] = make_int4(v, v, v, v);
}

int main(int argc, char ** argv) {
    size_t vbytes = (size_t) (argc > 1 ? atol(argv[1]) : 2048) << 20;
    size_t hbytes = (size_t) (argc > 2 ? atol(argv[2]) : 1024) << 20;
    int reps = argc > 3 ? atoi(argv[3]) : 10;
    cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0));
    int sms = pr.multiProcessorCount;
    printf("device %s, %d SMs, %.1f GiB, bus %d-bit\n", pr.name, sms, pr.totalGlobalMem / 1073741824.0, pr.memoryBusWidth);
    char *d, *d2, *hp, *hp2, *hpg; int * dout;
    CK(cudaMalloc(&d, vbytes)); CK(cudaMalloc(&d2, vbytes)); CK(cudaMalloc(&dout, 4));
    CK(cudaMallocHost(&hp, hbytes)); CK(cudaMallocHost(&hp2, hbytes));
    hpg = (char *) malloc(hbytes); memset(hpg, 1, hbytes); memset(hp, 1, hbytes); memset(hp2, 1, hbytes);
    CK(cudaMemset(d, 1, vbytes)); CK(cudaMemset(d2, 1, vbytes));
    cudaStream_t s1, s2; CK(cudaStreamCreate(&s1)); CK(cudaStreamCreate(&s2));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    size_t n4 = vbytes / 16;
    auto timeit = [&](const char * name, double bytes, auto fn) {
        float best = 1e30f;
        for (int r = 0; r < reps + 1; r++) {   // first rep = warm-up
            CK(cudaEventRecord(a, s1)); fn(); CK(cudaEventRecord(b, s1)); CK(cudaEventSynchronize(b));
            float ms; CK(cudaEventElapsedTime(&ms, a, b)); if (r > 0 && ms < best) best = ms;
        }
        printf("%-34s %8.1f GB/s  (%.3f ms for %.0f MiB)\n", name, bytes / (best * 1e-3) / 1e9, best, bytes / 1048576.0);
    };
    timeit("VRAM read (kernel)", (double) vbytes, [&] { kread<<<sms * 8, 512, 0, s1>>>((const int4 *) d, n4, dout); });
    timeit("VRAM write (kernel)", (double) vbytes, [&] { kwrite<<<sms * 8, 512, 0, s1>>>((int4 *) d, n4, 3); });
    timeit("VRAM copy D2D (read+write)", 2.0 * vbytes, [&] { CK(cudaMemcpyAsync(d2, d, vbytes, cudaMemcpyDeviceToDevice, s1)); });
    timeit("PCIe H2D pinned", (double) hbytes, [&] { CK(cudaMemcpyAsync(d, hp, hbytes, cudaMemcpyHostToDevice, s1)); });
    timeit("PCIe D2H pinned", (double) hbytes, [&] { CK(cudaMemcpyAsync(hp, d, hbytes, cudaMemcpyDeviceToHost, s1)); });
    timeit("PCIe both ways pinned (sum)", 2.0 * hbytes, [&] {
        cudaEvent_t e; CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming)); CK(cudaEventRecord(e, s1));
        CK(cudaStreamWaitEvent(s2, e, 0));
        CK(cudaMemcpyAsync(d, hp, hbytes, cudaMemcpyHostToDevice, s1));
        CK(cudaMemcpyAsync(hp2, d2, hbytes, cudaMemcpyDeviceToHost, s2));
        CK(cudaEventRecord(e, s2)); CK(cudaStreamWaitEvent(s1, e, 0)); CK(cudaEventDestroy(e));
    });
    timeit("PCIe H2D pageable", (double) hbytes, [&] { CK(cudaMemcpyAsync(d, hpg, hbytes, cudaMemcpyHostToDevice, s1)); });
    for (size_t kb : {64, 512, 4096}) {
        char nm[64]; snprintf(nm, sizeof nm, "PCIe H2D pinned, %zu KiB pieces", kb);
        size_t piece = kb << 10, cnt = (64u << 20) / piece;
        timeit(nm, (double) piece * cnt, [&] {
            for (size_t i = 0; i < cnt; i++) CK(cudaMemcpyAsync(d + i * piece, hp + i * piece, piece, cudaMemcpyHostToDevice, s1));
        });
    }
    return 0;
}
```

### `bench.py`

```python
#!/usr/bin/env python3
"""Short fixed decode bench against a running llama-server. Usage: bench.py OUTDIR [PORT]

One warm-up and three measured chat requests with distinct prompts (no prompt-cache reuse), 600-token replies,
non-streaming; the server's own timings are saved to OUTDIR/bench.jsonl and printed. Run it while nothing else is
talking to the server.
"""
import json, os, sys, time, urllib.request

out = sys.argv[1]
port = int(sys.argv[2]) if len(sys.argv) > 2 else 8080
PROMPTS = [
    "Write a short Python function that checks whether a string is a palindrome, ignoring case and punctuation.",
    "Explain the difference between a mutex and a semaphore, with one small C example of each.",
    "Write a Rust function that merges two sorted vectors of i32 into one sorted vector, and explain its complexity.",
    "Describe how a hash map handles collisions with open addressing, and write a tiny lookup function in Go.",
]
with open(os.path.join(out, "bench.jsonl"), "a") as fo:
    for i, p in enumerate(PROMPTS):
        body = {"messages": [{"role": "user", "content": p}], "max_tokens": 600, "stream": False}
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        t0m, t0 = time.monotonic_ns(), time.time()
        with urllib.request.urlopen(req, timeout=600) as r:
            resp = json.load(r)
        tm = resp.get("timings", {})
        rec = {"i": i, "warmup": i == 0, "mono_ns_start": t0m, "mono_ns_end": time.monotonic_ns(),
               "wall_s": round(time.time() - t0, 3), "timings": tm, "usage": resp.get("usage")}
        fo.write(json.dumps(rec) + "\n")
        print(f"{'warm-up ' if i == 0 else 'run     '}{i}: prompt {tm.get('prompt_n')} tok "
              f"{tm.get('prompt_per_second', 0):.1f} t/s, decode {tm.get('predicted_n')} tok "
              f"{tm.get('predicted_per_second', 0):.1f} t/s")
```
