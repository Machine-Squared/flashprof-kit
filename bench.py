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
        body = {
            "messages": [{"role": "user", "content": p}],
            "max_tokens": 600,
            "stream": False,
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        t0m, t0 = time.monotonic_ns(), time.time()
        with urllib.request.urlopen(req, timeout=600) as r:
            resp = json.load(r)
        tm = resp.get("timings", {})
        rec = {
            "i": i,
            "warmup": i == 0,
            "mono_ns_start": t0m,
            "mono_ns_end": time.monotonic_ns(),
            "wall_s": round(time.time() - t0, 3),
            "timings": tm,
            "usage": resp.get("usage"),
        }
        fo.write(json.dumps(rec) + "\n")
        print(
            f"{'warm-up ' if i == 0 else 'run     '}{i}: prompt {tm.get('prompt_n')} tok "
            f"{tm.get('prompt_per_second', 0):.1f} t/s, decode {tm.get('predicted_n')} tok "
            f"{tm.get('predicted_per_second', 0):.1f} t/s"
        )
