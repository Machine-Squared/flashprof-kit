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
