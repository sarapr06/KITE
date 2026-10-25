"""Which of oxygen, ECG and EEG carries the full set's quiet-sleep signal (follow-up to E19)?

E19 (analysis.modality_ablation, re-scored by analysis.modality_reeval) found that the full set
(chin EMG, airflow, thorax, abdomen, SpO2, ECG, EEG) keeps a within-stage AUC of about 0.62 on
the strictest test even when positive windows end 5 s before onset, while breathing alone drops
to about the chin's level. This trains, with the E19 recipe unchanged (LateFusion of one small 1D
encoder per channel, Adam 1e-3, batch 64, at most 6 epochs, early stopping on validation AUC with
patience 2), models on:

  emg, spo2, ecg, eeg                 one signal each (chin EMG re-trained as the reference)
  all                                 the full set, re-trained so it shares seeds with the next three
  all_no_spo2, all_no_ecg, all_no_eeg the full set minus one signal

with 3 seeds each (torch.manual_seed), on the cached SHHS2 v3 windows and patient split of E19.
The cached windows are held in memory (the E19 loader decompressed a whole recording per window),
which changes speed only.

Evaluation as analysis.modality_reeval: the E15 slices (strictest = consolidated positives with no
event in the previous 120 s or none that night, against consolidated negatives, within-stage
AUC, B = 1000 subject bootstrap) on the windows ending at onset and on the positives moved 5 s
earlier (reeval/h5, same negatives). Scores of the 3 seeds are averaged per window. Paired tests:
5-s change of each config, and AUC(all) - AUC(all without X) for each dropped signal, at onset and
at 5 s, all with one shared bootstrap; Holm over every test in the file.

Outputs
  pipeline_outputs/modality_ablation/signals/{config}_s{seed}.pt, train_log.csv, scores.parquet
  pipeline_outputs/modality_ablation/signals_metrics.csv          AUC per config, slice, horizon (+ seed range)
  pipeline_outputs/modality_ablation/signals_paired.csv           5-s changes and drop-one contributions

    python -m analysis.modality_signals --device mps
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from analysis import stats as st
from analysis.modality_ablation import CACHE, CHANNELS, OUT, WINDOW, LateFusion, _auc
from analysis.modality_reeval import REEVAL, STRICT, isolated, slices
from analysis.v3_horizon import _change
from analysis.v3_scores import B, clusters
from pipeline.config import config_for_run

SIG = OUT / "signals"
NAMES = [c[0] for c in CHANNELS]
FULL = NAMES
CONFIGS = {
    "emg": ["chin_emg"],
    "spo2": ["spo2"],
    "ecg": ["ecg"],
    "eeg": ["eeg"],
    "all": FULL,
    "all_no_spo2": [n for n in FULL if n != "spo2"],
    "all_no_ecg": [n for n in FULL if n != "ecg"],
    "all_no_eeg": [n for n in FULL if n != "eeg"],
}
SEEDS = (0, 1, 2)
EPOCHS = 6


def load_split(files) -> dict:
    """x (n, 7, 640), mask (n, 7), label, record, row for the given cache files, in file order."""
    def one(f):
        z = np.load(f, allow_pickle=False)
        n = len(z["label"])
        return z["x"], z["mask"], z["label"].astype(np.float32), np.array([f.stem] * n), np.arange(n)

    with ThreadPoolExecutor(max_workers=8) as ex:
        parts = list(ex.map(one, files))
    return {k: np.concatenate([p[i] for p in parts]) for i, k in enumerate(("x", "mask", "label", "record", "row"))}


def channel_idx(chans) -> list[int]:
    return [i for i, n in enumerate(NAMES) if n in chans]


@torch.no_grad()
def predict(model, x, mask, device, bs=1024) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        xb, mb = torch.from_numpy(x[i:i + bs]).to(device), torch.from_numpy(mask[i:i + bs]).to(device)
        out.append(torch.sigmoid(model(xb, mb)).cpu().numpy())
    return np.concatenate(out)


def take(a: np.ndarray, idx: list[int]) -> np.ndarray:
    """a[:, idx] as a contiguous array, without a copy when idx is every channel."""
    return a if idx == list(range(a.shape[1])) else np.ascontiguousarray(a[:, idx])


def train(name: str, seed: int, data: dict, device, chans=None) -> tuple[dict, list]:
    """modality_ablation.train_one's recipe on in-memory arrays; returns the best state and the epoch log."""
    idx = channel_idx(CONFIGS[name] if chans is None else chans)
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr, va = data["train"], data["val"]
    ds = TensorDataset(torch.from_numpy(take(tr["x"], idx)), torch.from_numpy(take(tr["mask"], idx)),
                       torch.from_numpy(tr["label"]))
    loader = DataLoader(ds, batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(seed))
    xva, mva = take(va["x"], idx), take(va["mask"], idx)
    model = LateFusion(len(idx)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    best, best_state, wait, log = -1.0, None, 0, []
    for ep in range(EPOCHS):
        model.train()
        t0 = time.time()
        for x, m, y in loader:
            x, m, y = x.to(device), m.to(device), y.to(device)
            opt.zero_grad()
            loss_fn(model(x, m), y).backward()
            opt.step()
        auc = _auc(va["label"], predict(model, xva, mva, device))
        log.append({"config": name, "seed": seed, "epoch": ep + 1, "val_auc": auc, "seconds": round(time.time() - t0, 1)})
        print(f"  {name} s{seed} epoch {ep + 1} val AUC {auc:.4f} ({log[-1]['seconds']}s)", flush=True)
        if np.isnan(auc):
            continue
        if auc > best:
            best, best_state, wait = auc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= 2:
                break
    return best_state, log


def main() -> None:
    ap = argparse.ArgumentParser(description="Single-signal and drop-one ablation for oxygen, ECG and EEG.")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--limit", type=int, default=0, help="patients per split (smoke test)")
    ap.add_argument("--configs", nargs="*", default=list(CONFIGS))
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    args = ap.parse_args()
    device = torch.device(args.device)
    split = json.loads(config_for_run(WINDOW, "shhs2", design="v3").paths.split_path.read_text())
    files = {k: [CACHE / f"{r}.npz" for r in sorted(ids) if (CACHE / f"{r}.npz").exists()] for k, ids in split.items()}
    if args.limit:
        files = {k: v[:args.limit] for k, v in files.items()}
    t0 = time.time()
    data = {k: load_split(v) for k, v in files.items()}
    print({k: len(v["label"]) for k, v in data.items()}, f"loaded in {time.time() - t0:.0f}s", flush=True)

    # moved positives (5 s before onset), built by analysis.modality_reeval --horizon 5
    meta = pd.read_parquet(REEVAL / "window_meta.parquet")
    meta_h = pd.read_parquet(REEVAL / "h5" / "meta.parquet")
    test_recs = sorted(set(data["test"]["record"]))
    meta_h = meta_h[meta_h.record.isin(test_recs)]
    xh, mh = [], []
    for rec, m in meta_h.groupby("record", sort=True):
        z = np.load(REEVAL / "h5" / f"{rec}.npz", allow_pickle=False)
        xh.append(z["x"])
        mh.append(z["mask"])
    meta_h = pd.concat([m for _, m in meta_h.groupby("record", sort=True)], ignore_index=True)
    xh, mh = np.concatenate(xh), np.concatenate(mh)

    out = SIG if not args.limit else SIG / "smoke"
    out.mkdir(parents=True, exist_ok=True)
    te = data["test"]
    scores, logs = [], []
    for name in args.configs:
        idx = channel_idx(CONFIGS[name])
        for seed in args.seeds:
            path = out / f"{name}_s{seed}.pt"
            if path.exists():
                state = torch.load(path, map_location="cpu")
            else:
                state, log = train(name, seed, data, device)
                torch.save(state, path)
                logs += log
            model = LateFusion(len(idx))
            model.load_state_dict(state)
            model.to(device)
            p0 = predict(model, np.ascontiguousarray(te["x"][:, idx]), np.ascontiguousarray(te["mask"][:, idx]), device)
            p5 = predict(model, np.ascontiguousarray(xh[:, idx]), np.ascontiguousarray(mh[:, idx]), device)
            scores.append(pd.DataFrame({"config": name, "seed": seed, "horizon_sec": 0.0, "record": te["record"],
                                        "row": te["row"], "label": te["label"].astype(int), "prob": p0}))
            scores.append(pd.DataFrame({"config": name, "seed": seed, "horizon_sec": 5.0, "record": meta_h.record.values,
                                        "row": meta_h.row0.values, "label": 1, "prob": p5}))
            print(f"{name} s{seed}: test AUC at onset {_auc(te['label'], p0):.4f} ({time.time() - t0:.0f}s)", flush=True)
    sc = pd.concat(scores, ignore_index=True)
    sc.to_parquet(out / "scores.parquet", index=False)
    if logs:
        pd.DataFrame(logs).to_csv(out / "train_log.csv", mode="a", index=False,
                                  header=not (out / "train_log.csv").exists())
    evaluate(sc, meta, meta_h, out if args.limit else OUT)


def frames(sc: pd.DataFrame, meta: pd.DataFrame, meta_h: pd.DataFrame, name: str, seed=None):
    """Windows at onset and with positives 5 s earlier (same negatives), seed-averaged unless seed is given."""
    s = sc[sc.config == name] if seed is None else sc[(sc.config == name) & (sc.seed == seed)]
    s = s.groupby(["horizon_sec", "record", "row", "label"], as_index=False).prob.mean()
    cols = ["record", "row", "stage", "t_start", "prev_gap", "context"]
    d0 = s[s.horizon_sec == 0].drop(columns="horizon_sec").merge(meta[cols], on=["record", "row"], validate="one_to_one")
    pos5 = s[s.horizon_sec == 5].drop(columns="horizon_sec").rename(columns={"row": "row0"}).merge(
        meta_h[["record", "row0", "stage", "t_start", "prev_gap", "context"]], on=["record", "row0"], validate="one_to_one")
    d5 = pd.concat([pos5, d0[d0.label == 0]], ignore_index=True)
    return d0, d5


def evaluate(sc: pd.DataFrame, meta: pd.DataFrame, meta_h: pd.DataFrame, dest=OUT) -> None:
    from analysis.common import SLEEP_CODES
    from analysis.modality_reeval import paired

    rows, pairs = [], []
    seed_auc = {}
    for name in CONFIGS:
        d0, d5 = frames(sc, meta, meta_h, name)
        base = {"config": name, "channels": "+".join(CONFIGS[name]), "seeds": sc[sc.config == name].seed.nunique()}
        rows += [dict(r, horizon_sec=0.0) for r in slices(d0, base)]
        rows += [dict(r, horizon_sec=5.0) for r in slices(d5, {**base, "horizon_sec": 5.0})]
        pairs += [dict(p, comparison="5 s before minus at onset") for p in paired(d0, d5, name, 5.0)]
        for seed in sorted(sc[sc.config == name].seed.unique()):
            a0, a5 = frames(sc, meta, meta_h, name, seed)
            for h, d in ((0.0, a0), (5.0, a5)):
                seed_auc[(name, h, seed)] = strict_auc(d)

    # drop-one contributions: AUC(all) - AUC(all without X), same windows, shared bootstrap
    full0, full5 = frames(sc, meta, meta_h, "all")
    uniq = np.unique(clusters(full0.record.values))
    Wb = st.replicate_weights(len(uniq), B, st.SEED)
    sleep = lambda d: d[d.stage.isin(SLEEP_CODES)]

    def strict(d):
        pos, neg = d[d.label == 1], d[d.label == 0]
        return pd.concat([sleep(pos[(pos.context == "consolidated") & isolated(pos)]),
                          sleep(neg[neg.context == "consolidated"])])

    for drop in ("spo2", "ecg", "eeg"):
        m0, m5 = frames(sc, meta, meta_h, f"all_no_{drop}")
        for h, full, minus in ((0.0, full0, m0), (5.0, full5, m5)):
            for sl, sel, strat in (("all windows (plain ROC-AUC)", lambda d: d, False), (STRICT, strict, True)):
                c = _change(sel(minus), sel(full), strat, Wb, uniq)
                pairs.append({"config": f"all vs all_no_{drop}", "horizon_sec": h, "slice": sl, "events": "same windows",
                              "auc_type": "within-stage" if strat else "plain ROC-AUC", **c,
                              "comparison": f"contribution of {drop} (all minus all_no_{drop})"})
    met = pd.DataFrame(rows)
    rng = pd.Series(seed_auc).rename("auc").reset_index().rename(columns={"level_0": "config", "level_1": "horizon_sec",
                                                                          "level_2": "seed"})
    span = rng.groupby(["config", "horizon_sec"]).auc.agg(seed_min="min", seed_max="max").reset_index()
    met = met.merge(span.assign(slice=STRICT), on=["config", "horizon_sec", "slice"], how="left")
    met.to_csv(dest / "signals_metrics.csv", index=False)
    pc = pd.DataFrame(pairs)
    pc.assign(p_holm=st.holm(pc.p.values)).to_csv(dest / "signals_paired.csv", index=False)
    print(f"wrote {dest / 'signals_metrics.csv'} and {dest / 'signals_paired.csv'}", flush=True)


def strict_auc(d: pd.DataFrame) -> float:
    """Point estimate of the strictest within-stage AUC (no bootstrap), for the per-seed range."""
    from analysis.common import SLEEP_CODES

    pos, neg = d[d.label == 1], d[d.label == 0]
    pp = pos[(pos.context == "consolidated") & isolated(pos) & pos.stage.isin(SLEEP_CODES)]
    nn = neg[(neg.context == "consolidated") & neg.stage.isin(SLEEP_CODES)]
    y = np.r_[np.ones(len(pp)), np.zeros(len(nn))]
    return st.stratified_auc(y, np.r_[pp.prob.values, nn.prob.values], np.r_[pp.stage.values, nn.stage.values],
                             np.r_[pp.record.values, nn.record.values], B=1)["est"]


if __name__ == "__main__":
    main()
