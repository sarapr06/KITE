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

`/project` is read-only from compute nodes, and so is the home directory. Everything a job writes therefore lives on
scratch: `kite/cache` and the output folders jobs write (`pipeline_outputs/v3`, `v3_retrain`, `paper_analysis`, and
the other sessions' `vetter`, `stride`) are symlinks into `/scratch/sarapr06/kite_outputs`. Compute nodes have no
internet either, so the ImageNet weights the CNNs start from were downloaded once on a login node into
`/project/def-azauft/sarapr06/torch` (`TORCH_HOME`, set in `env.sh`; the same files, by hash, as on the Mac).
Torch on CPU nodes runs best as many processes per node at 4-16 threads each, not one process on 192 cores.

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

## SHHS1 retraining (E25 on visit 1)

1. `scinet/copy_shhs1_outputs.sh` (Mac): the original v3 SHHS1 checkpoints, their saved scores, the patient passes
   and the SHHS1 runs already done on the Mac (EfficientNet h5 and ctx).
2. `sbatch scinet/build_v3_shhs1.sh`: v3 10 s caches rebuilt from the EDFs (2 min). Window metadata identical to the
   Mac caches for all 5,710 recordings; arrays identical (MU features, scalogram) or within 3e-7 (STFT).
3. `sbatch scinet/build_horizon_shhs1.sh` and `sbatch scinet/build_ctx_shhs1.sh`: test positives moved 1, 5 and 10 s
   before onset, training positives for the h<h> runs, arousal-matched windows. Positive counts per recording
   identical to the Mac build logs.
4. `sbatch scinet/smoke_retrain.sh` (debug): one epoch on 60 recordings per split, scored and evaluated.
5. `sbatch scinet/retrain_shhs1.sh`: the twelve trainings, scoring and `analysis.retrain_cnn --phase eval`.
