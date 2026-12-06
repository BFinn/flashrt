# sw144: the live server on 6a35087 (2026-12-07)

The live flashrt-server (Qwen3.8-Flash-Next Q2_0, MTP spec 2, port 8082) moved from 78b9063 (sw141)
to 6a35087: sw142's q, k, v in one launch (Flash-Next +0.3%) and sw143 (Qwen4's shape only;
Flash-Next keeps its kernels). `deploy.sh <rev>` as sw141's: installed beside the old build,
restarted with memory pressure logged (`psi.log`), `server_smoke.py --key-file` against it
(`smoke.txt`), automatic rollback on failure (not needed). The unit already had
`RestartPreventExitStatus=75` (`unit.diff` empty).

- Ready 21 s after the restart; all smoke checks pass.
- Peak memory pressure 0.0% (host and user slice).
- Flash-Next's PLE table (26.82 GiB) stays on the SSD (20.56 GiB available < table + 8 GiB), as before.
