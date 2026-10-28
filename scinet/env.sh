# Source on Trillium (login node or job script) to get the KITE environment:
#   source /project/def-azauft/sarapr06/kite/scinet/env.sh
module load StdEnv/2023
module load python/3.12
export KITE=/project/def-azauft/sarapr06/kite
export KITE_VENV=/project/def-azauft/sarapr06/venv
source "$KITE_VENV/bin/activate"
cd "$KITE"
# Pretrained ImageNet weights (downloaded once on a login node; compute nodes have no internet and a read-only home)
export TORCH_HOME=/project/def-azauft/sarapr06/torch
