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
