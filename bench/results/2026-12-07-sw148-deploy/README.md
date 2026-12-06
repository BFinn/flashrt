# sw146 and sw148: the live server on 532cdcb, then 16b40df (2026-12-07)

Two more deploys of the live flashrt-server (Qwen3.8-Flash-Next Q2_0, MTP spec 2, port 8082), each
with sw141's `deploy.sh <rev>`: installed beside the old build, restarted with memory pressure
logged, `server_smoke.py --key-file` against it, automatic rollback on failure (not needed).

| | revision | what | ready | smoke | peak pressure |
|---|---|---|---:|---|---:|
| `sw146/` | 532cdcb | sw145: k_gdn_fused for Flash-Next | 21 s | all pass | 0.0% |
| `sw148/` | 16b40df | sw147: MTP verify windows (fused GDN, attention halves / 2 x 6) | 21 s | all pass | 0.0% |

For the live model both are speed-neutral (sw145, sw147: ±0.3%): its rounds are bound by CPU expert
misses. Flash-Next's PLE table (26.82 GiB) stays on the SSD (20.56 GiB available < table + 8 GiB).
The previous installs stay for rollback.
