#!/bin/bash
# v3 chin-EMG window caches (STFT, scalogram, MU features) for the SHHS1 10 s windows, rebuilt from the EDFs
# (bit-identical to the Mac caches on SHHS2). Resumable: recordings already cached are skipped.
#   sbatch scinet/build_v3_shhs1.sh
#SBATCH --account=def-azauft
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=192
#SBATCH --time=12:00:00
#SBATCH --job-name=kite-v3-shhs1
#SBATCH --output=/scratch/sarapr06/kite_logs/%x-%j.out
source /project/def-azauft/sarapr06/kite/scinet/env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u -m pipeline.preprocess_v3 --dataset shhs1 --windows 10 --workers 180
