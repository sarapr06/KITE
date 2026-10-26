#!/bin/bash
# Smoke test: the KITE environment on a Trillium compute node (whole node, debug partition).
#   sbatch scinet/smoke_job.sh
#SBATCH --account=def-azauft
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=192
#SBATCH --time=00:05:00
#SBATCH --job-name=kite-smoke
#SBATCH --output=/scratch/sarapr06/kite_logs/%x-%j.out
source /project/def-azauft/sarapr06/kite/scinet/env.sh
echo "node $(hostname), $(nproc) cores, $(free -g | awk '/Mem/{print $2}') GB"
python -c "
import numpy, scipy, torch, pywt, sklearn
from pipeline.config import PROJECT_ROOT, config_for_run
cfg = config_for_run(10.0, 'shhs2', design='v3')
print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'torch', torch.__version__, 'threads', torch.get_num_threads())
print('project', PROJECT_ROOT, '| edf dir exists', cfg.paths.edf_dir.exists(), '| edfs', len(list(cfg.paths.edf_dir.glob('*.edf'))))
"
