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

## Getting the SHHS data onto Trillium

* `scinet/copy_data.sh` (on the Mac) copies from the MAK drive with rsync: about 10 MB/s on campus, far slower from
  home. It copied the SHHS2 annotations and 2,310 SHHS2 EDFs.
* `scinet/nsrr_parallel.sh` (on a Trillium login node, in tmux) downloads the rest straight from NSRR, several files
  at a time (sleepdata.org gives about 1.5 MB/s per connection). It needs `~/.nsrr_token` (put there by the account
  owner, `chmod 600`) and `~/.certs/nsrr-bundle.pem` (system CA bundle plus the Sectigo DV R36 intermediate that
  sleepdata.org does not send). File lists come from the MAK drive; finished files are skipped on a re-run.
  Spot-checked: downloaded files are byte-identical (md5) to the copies on the MAK drive.
* `scinet/nsrr_download.sh` is the simpler one-folder-at-a-time version.

Remove macOS `._*` files if any are copied (`find ... -name '._*' -delete`): they are drive metadata, not data.
