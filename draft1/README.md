# Draft 1 — MobileNetV2 chin-EMG pre-apnea detector

Archived single-architecture pipeline (STFT spectrograms → MobileNetV2).

The active multi-model system lives in [`../pipeline/`](../pipeline/).
Original module docs are in the files under `src/`.

Usage (from this folder, with `src` on `PYTHONPATH` or `cd src`)::

    cd draft1/src
    python preprocess.py --limit 50
    python train.py
    python evaluate.py
