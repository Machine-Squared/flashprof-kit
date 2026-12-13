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

VMSTAT = (
    "pgmajfault",
    "pgfault",
    "pswpin",
    "pswpout",
    "pgscan_kswapd",
    "pgscan_direct",
    "pgsteal_kswapd",
    "pgsteal_direct",
    "workingset_refault_file",
    "workingset_refault_anon",
    "allocstall_normal",
    "allocstall_movable",
    "compact_stall",
    "thp_fault_alloc",
    "thp_fault_fallback",
    "nr_free_pages",
    "nr_mlock",
    "oom_kill",
    "pgpgin",
    "pgpgout",
)
MEMINFO = (
    "MemTotal",
    "MemFree",
    "MemAvailable",
    "Cached",
    "Buffers",
    "Mlocked",
    "AnonPages",
    "Shmem",
    "Unevictable",
    "SwapTotal",
    "SwapFree",
    "Dirty",
    "Writeback",
    "AnonHugePages",
    "HugePages_Free",
)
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
    return text[text.find("(") + 1 : r], text[r + 2 :].split()


def sample(tick):
    s = {"mono_ns": time.monotonic_ns(), "wall_ns": time.time_ns()}
    t = read(f"/proc/{pid}/stat")
    if t is None:
        s["server_gone"] = True
        return s
    _, f = stat_fields(t)
    s["proc"] = {
        "minflt": int(f[7]),
        "majflt": int(f[9]),
        "utime": int(f[11]),
        "stime": int(f[12]),
        "threads": int(f[17]),
        "rss_pages": int(f[21]),
    }
    io = read(f"/proc/{pid}/io")
    if io:
        s["proc_io"] = {
            k: int(v)
            for k, v in (l.split(": ") for l in io.splitlines())
            if k in ("read_bytes", "rchar")
        }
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
            cpus[p[0][3:]] = [
                sum(v) - v[3] - v[4],
                v[3] + v[4],
                v[4],
            ]  # busy, idle (+iowait), iowait
        elif (
            line.startswith("ctxt")
            or line.startswith("procs_running")
            or line.startswith("procs_blocked")
        ):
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
            dk[p[2]] = [
                int(p[3]),
                int(p[5]),
                int(p[6]),
                int(p[7]),
                int(p[9]),
                int(p[11]),
                int(p[12]),
            ]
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
