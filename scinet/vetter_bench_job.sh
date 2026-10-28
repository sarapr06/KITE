#!/bin/bash
# Training throughput of the E27 model against torch threads (decides how many runs share a node).
#SBATCH --account=def-azauft
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=192
#SBATCH --time=00:15:00
#SBATCH --job-name=kite-vetter-bench
#SBATCH --output=/scratch/sarapr06/kite_logs/%x-%j.out
source /project/def-azauft/sarapr06/kite/scinet/env.sh
python - <<'PY'
import time, torch, numpy as np
from analysis.vetter_nam import _nets, SIGNALS
for th in (1, 2, 4, 8, 16):
    torch.set_num_threads(th)
    net = _nets()(SIGNALS); opt = torch.optim.AdamW(net.parameters(), 1e-4, weight_decay=0.01); f = torch.nn.BCELoss()
    xs = [torch.randn(64, 1, n) for n in (150, 150, 30, 30)]; y = torch.randint(0, 2, (64, 1)).float()
    for i in range(5): opt.zero_grad(); f(net(xs), y).backward(); opt.step()
    t = time.perf_counter(); n = 60
    for i in range(n): opt.zero_grad(); f(net(xs), y).backward(); opt.step()
    print(f"threads {th:3d}: {64 * n / (time.perf_counter() - t):7.0f} windows/s", flush=True)
PY
