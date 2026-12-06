# sw141: the live server on 78b9063 (2026-12-07)

The live flashrt-server (Qwen3.8-Flash-Next Q2_0, MTP spec 2, port 8082) moved from 260c399 to
78b9063: sw138's memory guard and kill switch, sw139's dependent launches and 4 KiB expert arena,
sw140. `deploy.sh`: the build installed beside the old one (`~/opt/flashrt/<rev>`, `current` a
symlink; `install.sha256`), the unit given `RestartPreventExitStatus=75` (`unit.diff`), the server
restarted with memory pressure logged every second (`psi.log`: time, host and user-1000.slice full
avg10, MemAvailable GiB), then `server_smoke.py` against it (`smoke.txt`; new `--key-file`, so the
key stays off the command line). Rollback to the old install was automatic on failure; not needed.

- Ready 23 s after the restart; experts registered in 7.5 s; all smoke checks pass.
- **Peak memory pressure 0.0%** (host and user slice). The old build's restarts reached ~50% (sw139:
  the THP arena).
- Flash-Next's PLE table (26.82 GiB) stays on the SSD: 20.56 GiB available < table + 8 GiB reserve,
  as sw138 designed. The guard runs (soft 4 GiB / 20%, kill switch 1.5 GiB / 40%).
