# flashprof-kit (this machine's copy)

Set-up for the Qwen3.8-Flash-Next decode profile described in `how-to-profile.md`
(the README from the rama fork people — original included in this folder).
Built for this box: i7-14700K (P 0-15 / E 16-27), RTX 5070 Ti, NixOS, fork at
`~/Projects/ruby-llamacppfork`, server normally under llama-swap (clients hit :9930,
the upstream llama-server it spawns binds :5832; standalone serve.sh binds :8080).

## The one command (Melody)

```sh
sudo systemctl stop llama-swap
sudo ~/Projects/flashprof-kit/run.sh
```

`run.sh` does everything else, in order: build facts → hardware ceilings (~5 min,
server must be stopped) → starts the profiling server under nsys on :8080, replicating
the llama-swap production launch exactly (taskset -c 0-15, `-c 262144`, HOME=/var/cache/
llama-swap env, the NoBoost MOE_* env via a patched `launch/Qwen3.8-Flash-Next/serve.sh.
flashprof` copy) plus the MOE_NVTX/MOE_TIMERS_FILE/MOE_*_STATS switches and
MOE_THINK_MAXTOK_ERROR=0 (so the README's 600-token bench requests aren't refused — the
stock serve.sh hardcodes =1 which 400s anything under 13k tokens) → fixed bench → 30-min
capture → SIGINT stop (exit stats land in server.log) → clean re-bench without nsys →
packs `~/flashprof/flashprof-<stamp>.tar.zst`. Both bench runs are wrapped by a 1 Hz
`GET /progress` recorder (`progress-bench.jsonl`, `progress-bench-clean.jsonl`:
`{"ts":...,"progress":{slots,pool,experts,ring,recent,...}}`) so the bench timings can
be correlated with what the slots/pinned pool were doing. Run output lands in
`~/Projects/flashprof-kit/flashprof/<mmdd-HHMM>/` (git-ignored; older runs from the
`~/flashprof` days were moved into the same folder) and the packed
`flashprof-<mmdd-HHMM>.tar.zst` goes in the kit folder itself.

**During the capture**, switch this opencode session's model to
**qwen-profiler/qwen-profiler** (the llama-claw provider the NixOS config adds for
:8080, with `image = true` on its extraModels entry so mmproj/vision works; the
llama-swap one points at :9930 and is dead while llama-swap is stopped)
and then work normally — the agent runs on the profile server itself. Keep the run.sh
terminal open. `MIN=45 sudo MIN=45 -E ... run.sh` for a longer capture.

Afterwards: `sudo systemctl start llama-swap`, then send the .tar.zst (see the original
README for what's inside; no prompt text is captured).

## Prep / rebuilds (agent or you, safe while the server runs)

```sh
~/Projects/flashprof-kit/prep.sh   # bin/ symlink repair + ceiling tools +
                                   # profiling llama-server (~15-30 min)
```

- `fix-bin.sh` re-points dead `bin/` symlinks (it's what bit us on 2026-12-12: a
  rebuild + gc removed the perf/nsys/fio store paths the symlinks pinned, and the
  first two run.sh attempts died on `nsys: No such file or directory` right after
  the ceilings — run.sh now preflights for this; `prep.sh` runs fix-bin.sh first).

- `build-server.sh` builds the fork through the fork's own Nix expression with
  `-DMOE_NVTX -g -fno-omit-frame-pointer` (CFLAGS/CXXFLAGS + NVCC_PREPEND_FLAGS —
  this cc-wrapper ignores runtime NIX_CFLAGS_COMPILE, so CMake env vars are used) and
  symlinks the binary to `<fork>/build/bin/llama-server` where serve.sh expects it.
- `build-tools.sh` compiles `membw` (plain gcc) and `gpubw` (nvcc sm_120, **static cudart
  + RUNPATH `/run/opengl-driver/lib`** — manual nvcc on NixOS otherwise picks the
  toolkit's stub libcuda and reports "driver insufficient").
- `bin/` holds pinned store symlinks: perf (7.3.8, matches the running kernel), nsys
  (2026.5.2), python3, zstd, fio, dmidecode, lspci. `run.sh`/`flashprof.sh` use this PATH;
  if a NixOS rebuild garbage-collects them, re-point the symlinks (same store paths can be
  re-resolved with `nix build nixpkgs#cudaPackages.nsight_systems` etc.).
- The server itself is launched by `nsys-server.sh` (serve.sh calls it via LLAMA_SERVER).

## Gotchas found while setting this up (2026-12-12)

- llama-swap listens on :9930 (that's what opencode's providers use) and spawns the
  upstream llama-server on :5832. It must be **stopped**, not just switched away: its
  upstream holds all the VRAM, so the profile server can't load the model, and ceiling
  measurements need the GPU/NVMe uncontended. Standalone serve.sh binds :8080.
- llama-swap's unit sets LimitMEMLOCK=infinity; run.sh re-applies `ulimit -l unlimited`
  for the 16 GiB pinned expert pool (MOE_POOL_PIN_MB=16384, matching production NoBoost).
- Production launch is `taskset -c 0-15` + `-c 262144` + the NoBoost MOE_* env exported
  just before exec (tieredServe in the NIXOS module). run.sh replicates all of it via
  `serve.sh.flashprof` (patched copy in the fork's launch dir — serve.sh resolves
  models/ + build/ from $0, so it must live there) and adds MOE_THINK_MAXTOK_ERROR=0,
  because stock serve.sh hardcodes =1, which 400s the README bench's 600-token requests
  (the fork demands >= thinking-cap + 12000 when =1; =0 fits silently, per SERVE.md this
  is exactly what benchmarks are supposed to use).
- `MOE_TIMERS_FILE` must be an absolute path (it is: $PROF/timers.bin).
- Run output used to go to `~/flashprof/` (root-owned, since run.sh runs as root);
  it now goes to `flashprof/` inside the kit. The old root-owned folders need a one-time
  `sudo mv ~/flashprof/12* ~/Projects/flashprof-kit/flashprof/ && rmdir ~/flashprof`
  if they were never moved. The two aborted 2026-12-12 runs (19:05, 19:11 — died on
  the dead nsys symlink, ceilings only) are still at `~/flashprof/` as of this commit.
- The fork's serve.sh resolves models/ + build/ from the checkout root; the model files
  are symlinks into /var/lib/llm-models. Same files llama-swap opens.
