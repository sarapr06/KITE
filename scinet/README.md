# Running KITE on SciNet Trillium

Account `sarapr06`, allocation `def-azauft`. Log in with `ssh trillium` (key + Duo; `~/.ssh/config` on the Mac).

| What | Where |
|---|---|
| Code (git-tracked files, copied with rsync) | `/project/def-azauft/sarapr06/kite` |
| Python environment | `/project/def-azauft/sarapr06/venv` (built by `scinet/setup_env.sh`) |
| SHHS data, private (`chmod 700`, SHHS data use agreement) | `/scratch/sarapr06/kite_data`, linked as `kite/data` |
| Caches | `/scratch/sarapr06/kite_cache`, linked as `kite/cache` |
| Job logs | `/scratch/sarapr06/kite_logs` |

Scratch is not backed up and old files are purged: keep results that matter in `/project` or copy them back.

Every job script starts with `source /project/def-azauft/sarapr06/kite/scinet/env.sh`. Trillium allocates whole
nodes (192 cores, 755 GB); `debug` takes jobs up to 1 h, `compute` up to 24 h. `scinet/smoke_job.sh` is a minimal
example.

Versions match the Mac environment the results were produced with as closely as the Alliance builds allow (numpy
2.5.3 vs 2.5.1, SciPy 1.18.1 vs 1.18.0, the rest identical; parquet through fastparquet). Checked on three SHHS2
recordings: v3 onset windows identical to the Mac cache, STFT within 2.4e-7, scalogram within 7.5e-9, features exact.
