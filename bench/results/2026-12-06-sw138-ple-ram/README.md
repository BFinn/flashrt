# sw138: the n-gram (PLE) table in RAM, and a memory guard with a kill switch (2026-12-06)

The owner's next item after sw137: if the PLE rows fit in RAM, use RAM; if memory gets tight,
the system needs a kill switch for the inference. Same model, box and inputs as sw134-sw137
(Qwen4-35B-A3B UD-IQ4_XS, RTX 5080 16 GB, 61 GiB RAM, `$BENCH/sw134/wiki.ids.txt`). GPU runs in
`take_gpu` windows (the live server stopped, then started again).

**Result: decode +2.0% (193.4 against 189.6 tok/s, same process, windows alternating), bit-exact
(the same rows, the same tokens, KLD to the last digit). The table (10.73 GiB) loads in 1.5 s
(7.5 GB/s) with no memory pressure. A guard gives the table back under pressure and stops the
inference (exit code 75, which the server and its unit pass on) when memory runs out.**

## Results (`sw138b.sh` as run in window b2: `sw138b2.out`, `b2/`; the load alone: `sw138c.sh`, `c/`)

**Decode at 2K, one process, windows alternating RAM / SSD** (`fr_bench --windows 8 --ple-ab`:
the RAM copy is switched on and off, not reloaded; a process's speed can sit ~5% apart from
another's for its whole life, sw137, so this is the comparison that counts), tok/s:

| run | RAM (windows 1, 3, 5, 7) | SSD (windows 2, 4, 6, 8) |
|---|---|---|
| 1 | 191.68 193.96 194.39 193.38 | 189.91 188.80 190.19 189.50 |
| 2 | 192.91 193.98 194.41 193.40 | 190.15 189.07 190.13 190.21 |
| 3 | 192.90 193.91 194.39 193.40 | 190.00 189.27 189.87 190.05 |
| mean | 193.56 | 189.76 (**+2.0%** for RAM; every pair +0.9 to +2.7%) |

- **Exact:** the separate arms (`b2/d2k-*-r*.log`) generate the same 128 x 3 tokens from RAM as from
  the SSD; KLD from RAM (`b2/kld-ram*.log`) is 0.016944 on the decode path and on verify
  windows, sw137's to the last digit (the row bytes are the same: `c/ple-ram-r*.log` compares a
  32K prompt's 524,288 rows byte for byte).
- **Memory:** peak RSS 27.9 GiB with the table, 17.1 GiB without (`b2/d2k-*`).
- **32K, one run each** (separate processes): prefill 7,525 (SSD) and 8,046 tok/s (RAM, +6.9%;
  the chunks' rows no longer wait on the SSD), decode 177.8 / 176.9 and 188.0 / 187.5. One run
  per arm in two processes: the decode gap is within the processes' spread; the prefill gap
  wants the repeat it gets in sw139.
- **MTP spec 2** (`b2/mtp-ab-r*.log`): windows alternate too, but there a window's text (so its
  draft acceptance) belongs to its position; the per-window rates (225-239 RAM, 202-236 SSD)
  compare different texts. sw139 runs both orders (`--ab-swap`).
- **The load** (`c/`, CPU only, twice): 10.73 GiB in 1.5 s (7.5 GB/s), pressure full avg10 0.0%
  throughout; a decode token's 16 rows 0.5 us from RAM (p99 0.9) against 99 us from the SSD (p99
  140-147).

**The guard, live** (made-up MemAvailable through `FLASHRT_MEM_MEMINFO`; `b2/guard-*.log`):

- fr_bench decoding 1,024-token windows: 30 GiB, then 3 GiB after window 1: the soft stage
  released 10.73 GiB (RSS 27.87 -> 17.15 GiB) and decode went on from the SSD (193.7 -> 191.2 /
  191.5 tok/s); 1 GiB after window 3: the kill switch, and the next step threw ("inference
  stopped by the memory guard").
- An idle engine started at 1 GiB: the table stays on the SSD (below table + reserve), soft,
  hard, and 2 s later (grace set to 2,000 ms) the process exits with code **75**.
- The checks on this build: `engine_smoke.py` plain and MTP pass (the default: the table loading in
  the background); `server_smoke.py` against flashrt-server under `MemoryMax=56G` (the live
  unit's limit) passes all checks, and its engine logged "PLE table in RAM (10.73 GiB, 1.6 s)";
  ctest's CPU tests (with `mem_guard`, and `row_reader`'s RAM mode) pass; the server's 54 unit
  tests pass.

## What it does

- **The table in RAM** (`core/row_reader`, `arch/qwen4exp/forward.cu`). After the engine is
  built, a thread reads `per_layer_token_embd` (160,003,584 rows of 72 bytes, IQ4_NL) into an
  anonymous allocation: O_DIRECT, so the page cache keeps no second copy (the range's cached
  pages are dropped first), 4 threads, 8 MiB pieces. Until it is done, rows come from the SSD as
  before. Then a decode step's 16 rows are 16 `memcpy`s on the calling thread (0.5 us against
  99 us from the SSD, `c/ple-ram-r*.log`), so the step no longer starts a thread for the read and
  the post-PLE graph launches right after the pre graph. Prefill chunks take the rows from RAM
  too (32K prompt's rows: 11 ms).
- **When it loads.** Only if available memory (below) is at least the table plus a reserve
  (`FLASHRT_PLE_RAM_RESERVE_GB`, 8), and only once the host is calm: memory pressure (PSI full
  avg10) under 5% for 2 s, waiting up to 120 s (an engine start leaves avg10 at 12-16%). The load
  stops, and frees what it read, if it pushes the pressure to 10%. `FLASHRT_PLE_RAM=0` keeps the
  table on the SSD, `wait` loads before the first step (benchmarks), `1` skips the reserve check.
- **The memory guard** (`core/mem_guard`), a thread polling every 250 ms:
  - *available* = MemAvailable, or less where the process's cgroup (v2) or one above it has a
    `memory.max` (the live unit's `MemoryMax=56G`): `memory.max - (memory.current - file pages)`;
  - *pressure* = the largest "full avg10" of `/proc/pressure/memory` and those cgroups'
    `memory.pressure` (systemd-oomd watches the cgroups: user-1000.slice at 60% held 20 s, which
    took the user manager down on 2026-09-27; see `bench/p0/lib.sh`);
  - **soft** (available < 4 GiB on two polls, or pressure >= 20% held 5 s): give the table back;
    reads go to the SSD again (the engine keeps serving, ~2% slower);
  - **hard, the kill switch** (available < 1.5 GiB on two polls, or pressure >= 40% held 3 s):
    the engine's next step throws, the engine reports the error and exits with code 75. If the
    condition still holds 10 s later (an idle engine takes no step), the process exits with 75
    itself. The server exits with 75 when its engine did, and `deploy/flashrt-server.service`
    has `RestartPreventExitStatus=75`, so systemd does not start it again into the same
    pressure.
  - Pressure readings count only after 15 s (avg10 remembers the seconds before the process).
  - All settings: `FLASHRT_MEM_*` (`core/mem_guard.hpp`); `FLASHRT_MEM_GUARD=0` turns it off.

## The load that made the pressure (sw138b, stopped)

The first version asked for transparent huge pages (`MADV_HUGEPAGE`) on the table's allocation
and read with 8 threads. <host>'s THP defrag setting is `madvise`, so every fault in that region
compacted memory synchronously. Each load held the host's pressure (full avg10) at 50-60% while
30 GB were still available (`b/ab-r*.log`): the guard's kill switch stopped three fr_bench runs
(correctly: the pressure was real), and the separate arms, each loading once, kept the host near
37%. The window was stopped by hand at 59% host pressure; systemd-oomd did not act and the kernel
logged no OOM. (Stopping the script ran its trap, which started the live server while one
orphaned fr_bench was still loading; it was killed with SIGKILL.)

With 4 KiB pages and 4 threads the load takes 1.5 s and the pressure stays at 0.0% (`c/`,
`fr_ple --ram 1`, CPU only, twice). The windows after it run a watchdog beside the engine's own
guard (`watchdog.sh`: SIGKILL the tools if the host's or user-1000.slice's pressure reaches 30%).

The first window (sw138, `sw138.out`) is not a measurement either: the guard of that build read
pressure from the first poll, and every start's 12-16% triggered the soft stage, so its "RAM"
arms ran from the SSD (its other checks are below).
