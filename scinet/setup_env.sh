#!/bin/bash
# One-time Python environment for KITE on Trillium (run on a login node: compute nodes have no internet).
# Alliance wheels, at the closest versions to the Mac environment the results were produced with:
#   numpy 2.5.3 (Mac 2.5.1), SciPy 1.18.1 (1.18.0), pandas 3.0.5 (same); parquet through fastparquet,
#   because the arrow module needs the older scipy-stack module (numpy 1.26). PyPI wheels are not usable
#   here (the Alliance Python only accepts its own builds), so scikit-learn 1.9.0 (the version the random
#   forests were pickled with), PyWavelets 1.9.0 (reports itself as 1.8.0; it has the cwt precision argument
#   the scalogram cache relies on) and pyedflib are compiled from source by pip.
set -e
module load StdEnv/2023
module load python/3.12
VENV=/project/def-azauft/sarapr06/venv
rm -rf "$VENV"
virtualenv --no-download "$VENV"
source "$VENV/bin/activate"
pip install --no-index --upgrade pip
pip install --no-index numpy==2.5.3 scipy==1.18.1 pandas==3.0.5 fastparquet torch torchvision matplotlib openpyxl \
    python-pptx joblib tqdm mne
pip install scikit-learn==1.9.0 PyWavelets==1.9.0 pyedflib
python - <<'EOF'
import numpy, scipy, pandas, sklearn, pywt, torch, pyedflib, fastparquet, mne
print("python ok:", "numpy", numpy.__version__, "scipy", scipy.__version__, "pandas", pandas.__version__,
      "sklearn", sklearn.__version__, "pywt", pywt.__version__, "torch", torch.__version__,
      "pyedflib", pyedflib.__version__, "fastparquet", fastparquet.__version__, "mne", mne.__version__)
print("numpy from", numpy.__file__)
EOF
