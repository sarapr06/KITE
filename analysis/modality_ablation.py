"""Channel-list ablation for pre-apnea (Task 5).

One small 1D encoder per signal, then the embeddings are concatenated.
A missing signal is masked. It is not silently replaced with zeros that the
model could treat as a real flat line: the mask multiplies that embedding
by zero and the head is told the channel was absent.

Configurations, all on the same v3 10 s windows and the SHHS2 patient split:
  emg        chin EMG
  resp       airflow, thorax, abdomen
  emg_resp   chin EMG plus those three
  all        plus SpO2, ECG, and EEG

A separate Wang-style run uses 90 s of airflow + thorax + abdomen to predict
whether an obstructive event starts in the next 30 s.

Signals are resampled to 64 Hz so every encoder sees the same length.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.signal import butter, iirnotch, sosfiltfilt, tf2sos
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

from analysis.common import parse_annotations_full, pre_event_context
from pipeline.config import PROJECT_ROOT, config_for_run
from pipeline.io.annotations import filter_guard_events, parse_annotations, parse_hypnogram
from pipeline.io.edf import read_edf_header, resample_to
from pipeline.windows_v3 import extract_windows_v3, stable_seed

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = PROJECT_ROOT
CACHE = ROOT / "pipeline_outputs" / "modality_ablation" / "cache"
OUT = ROOT / "pipeline_outputs" / "modality_ablation"
FS = 64.0
WINDOW = 10.0

# name, EDF label candidates, bandpass (low, high) or None for a low-passed slowly varying signal
CHANNELS = [
    ("chin_emg", ["EMG", "Chin", "EMG1"], (10.0, 45.0)),
    # SHHS1 nights with "AIRFLOW" next to a second airflow label have a dead "AIRFLOW" channel (analysis.airflow_check),
    # so the second label comes first; SHHS2 has only "AIRFLOW". The E22/E23 SHHS1 caches in cohorts/ predate this.
    ("airflow", ["NEW AIR", "NEWAIR", "New A/F", "AUX", "AIRFLOW", "NASAL"], (0.05, 5.0)),
    ("thorax", ["THOR RES", "THOR", "THORACIC"], (0.05, 5.0)),
    ("abdomen", ["ABDO RES", "ABDO", "ABDOMEN"], (0.05, 5.0)),
    ("spo2", ["SaO2", "SAO2", "SpO2"], None),
    ("ecg", ["ECG", "EKG"], (0.5, 20.0)),
    ("eeg", ["EEG", "C4", "C3"], (0.5, 20.0)),
]
CONFIGS = {
    "emg": ["chin_emg"],
    "resp": ["airflow", "thorax", "abdomen"],
    "emg_resp": ["chin_emg", "airflow", "thorax", "abdomen"],
    "all": [c[0] for c in CHANNELS],
}


def _read_selected(edf: Path, wanted: list[str]) -> dict[str, tuple[np.ndarray, float]]:
    """One sequential read of the EDF. Returns name -> (signal, fs)."""
    h = read_edf_header(edf)
    labels = h["labels"]
    found = {}
    for name, cands, _band in CHANNELS:
        if name not in wanted:
            continue
        for cand in cands:
            hits = [i for i, lab in enumerate(labels) if lab.lower() == cand.lower() or cand.lower() in lab.lower()]
            if hits:
                found[name] = hits[0]
                break
    if not found:
        return {}
    nsamp = h["nsamp"]
    total = int(sum(nsamp))
    with open(edf, "rb") as fh:
        hdr = fh.read(256)
        ns = int(hdr[252:256].decode().strip())
        fh.read(ns * 256)
        data = np.fromfile(fh, dtype="<i2")
    n_rec = data.size // total
    data = data[: n_rec * total].reshape(n_rec, total)
    rec_dur = float(h["record_sec"])
    out = {}
    for name, idx in found.items():
        off = int(sum(nsamp[:idx]))
        dig = data[:, off : off + nsamp[idx]].reshape(-1).astype(np.float64)
        span = h["dmax"][idx] - h["dmin"][idx]
        gain = (h["pmax"][idx] - h["pmin"][idx]) / span if span else 1.0
        offset = h["pmax"][idx] / gain - h["dmax"][idx] if gain else 0.0
        phys = gain * (dig + offset)
        fs = nsamp[idx] / rec_dur
        out[name] = (phys, fs)
    return out


def _condition(x: np.ndarray, fs_in: float, band) -> np.ndarray:
    y = resample_to(np.asarray(x, dtype=np.float64), fs_in, FS)
    if band is None:
        # SpO2 is already a slow percentage. Clip and center later.
        return np.clip(y, 50, 100).astype(np.float32)
    low, high = band
    if 55 < FS / 2 and low < 1:
        # respiratory: no notch
        pass
    elif 50 < FS / 2:
        b, a = iirnotch(min(60.0, 0.4 * FS), 30.0, fs=FS)
        y = sosfiltfilt(tf2sos(b, a), y)
    high = min(high, 0.45 * FS)
    if high <= low:
        return y.astype(np.float32)
    sos = butter(4, [low / (FS / 2), high / (FS / 2)], btype="band", output="sos")
    return sosfiltfilt(sos, y).astype(np.float32)


def _slice(sig: np.ndarray, t0: float, dur: float) -> np.ndarray | None:
    i0 = int(round(t0 * FS))
    n = int(round(dur * FS))
    if i0 < 0 or i0 + n > sig.size:
        return None
    x = sig[i0 : i0 + n]
    if not np.isfinite(x).all():
        return None
    sd = float(x.std())
    if sd < 1e-6:
        return x * 0
    return ((x - x.mean()) / sd).astype(np.float32)


def build_patient(record: str, split: str) -> dict | None:
    cfg = config_for_run(WINDOW, "shhs2", design="v3")
    edf = cfg.paths.edf_dir / f"{record}.edf"
    xml = cfg.paths.annot_dir / f"{record}-nsrr.xml"
    if not edf.exists() or not xml.exists():
        return None
    raw = _read_selected(edf, [c[0] for c in CHANNELS])
    if "chin_emg" not in raw:
        return None
    processed = {}
    for name, _c, band in CHANNELS:
        if name not in raw:
            continue
        sig, fs_in = raw[name]
        processed[name] = _condition(sig, fs_in, band)
    ann = parse_annotations_full(xml)
    events = parse_annotations(xml)
    hyp = parse_hypnogram(xml, record_sec=ann.record_sec)
    n_samples = int(processed["chin_emg"].size)
    wins = extract_windows_v3(
        n_samples, FS, events, hyp, cfg, np.random.default_rng(stable_seed(record, WINDOW, "v3"))
    )
    names = [c[0] for c in CHANNELS]
    rows = []
    cubes = []
    for w in wins:
        cube = np.zeros((len(names), int(WINDOW * FS)), dtype=np.float32)
        mask = np.zeros(len(names), dtype=np.float32)
        ok = True
        for i, name in enumerate(names):
            if name not in processed:
                continue
            sl = _slice(processed[name], w.t_start, WINDOW)
            if sl is None or sl.size != cube.shape[1]:
                ok = False
                break
            cube[i] = sl
            mask[i] = 1.0
        if not ok or mask[0] == 0:
            continue
        gap = float(w.prev_gap) if np.isfinite(w.prev_gap) else -1.0
        onset = w.t_start + WINDOW if w.label == 1 else w.t_start
        ctx = pre_event_context(onset, ann.arousals, hyp) if w.label == 1 else "negative"
        strict = int(w.label == 1 and ctx == "consolidated" and gap >= 120)
        rows.append((w.label, int(w.stage), ctx, gap, strict))
        cubes.append(cube * mask[:, None])  # absent channels stay zero; mask is stored separately
    if not rows:
        return None
    # Wang-style: 90 s of the three respiratory channels, label = event in the next 30 s.
    resp_idx = [names.index(n) for n in ("airflow", "thorax", "abdomen")]
    wang = _wang_windows(processed, events, cfg, names, resp_idx)
    path = CACHE / f"{record}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = np.array(rows, dtype=object)
    np.savez_compressed(
        path,
        x=np.stack(cubes),
        mask=np.stack([np.array([1.0 if names[i] in processed else 0.0 for i in range(len(names))], np.float32)] * len(cubes)),
        label=np.array([r[0] for r in rows], np.int8),
        stage=np.array([r[1] for r in rows], np.int8),
        context=np.array([r[2] for r in rows]),
        prev_gap=np.array([r[3] for r in rows], np.float32),
        strict=np.array([r[4] for r in rows], np.int8),
        wang_x=wang["x"],
        wang_y=wang["y"],
        split=split,
    )
    return {"record": record, "n": len(rows), "channels": sorted(processed)}


def _wang_windows(processed, events, cfg, names, resp_idx) -> dict:
    """90 s ending at t; positive if an included event starts in (t, t+30]."""
    guard = filter_guard_events(events, cfg, include_unsure=True)
    starts = np.array([e.start for e in guard if e.concept], dtype=np.float64)
    # use positive kinds only for the label
    from pipeline.io.annotations import event_kind

    pos_starts = np.array(
        [e.start for e in guard if event_kind(e.concept) in cfg.window.positive_kinds],
        dtype=np.float64,
    )
    dur = 90.0
    n = int(dur * FS)
    xs, ys = [], []
    if "chin_emg" not in processed:
        return {"x": np.zeros((0, len(resp_idx), n), np.float32), "y": np.zeros(0, np.int8)}
    rec_sec = processed["chin_emg"].size / FS
    rng = np.random.default_rng(0)
    # positives: t = onset - 30, so the next 30 s contains the onset, and the input is the 90 s before t
    for onset in pos_starts:
        t = onset - 30.0
        t0 = t - dur
        if t0 < 0 or t + 30 > rec_sec:
            continue
        cube = []
        good = True
        for name in ("airflow", "thorax", "abdomen"):
            if name not in processed:
                good = False
                break
            sl = _slice(processed[name], t0, dur)
            if sl is None:
                good = False
                break
            cube.append(sl)
        if good:
            xs.append(np.stack(cube))
            ys.append(1)
        if len(ys) >= 40:
            break
    # negatives: no positive onset in (t, t+30] and no event overlapping the 90 s
    tries = 0
    n_neg = 0
    while n_neg < min(40, sum(ys)) and tries < 400:
        tries += 1
        t0 = float(rng.uniform(0, max(rec_sec - dur - 30, 1)))
        t = t0 + dur
        if np.any((pos_starts > t) & (pos_starts <= t + 30)):
            continue
        if starts.size and np.any((starts > t0) & (starts < t + 30)):
            continue
        cube = []
        good = True
        for name in ("airflow", "thorax", "abdomen"):
            if name not in processed:
                good = False
                break
            sl = _slice(processed[name], t0, dur)
            if sl is None:
                good = False
                break
            cube.append(sl)
        if good:
            xs.append(np.stack(cube))
            ys.append(0)
            n_neg += 1
    if not xs:
        return {"x": np.zeros((0, 3, n), np.float32), "y": np.zeros(0, np.int8)}
    return {"x": np.stack(xs).astype(np.float32), "y": np.array(ys, np.int8)}


class WinSet(Dataset):
    def __init__(self, files: list[Path], channels: list[str], wang: bool = False):
        self.files = files
        self.chan_idx = [i for i, (n, _, _) in enumerate(CHANNELS) if n in channels]
        self.wang = wang
        self.index = []
        for fi, f in enumerate(files):
            with np.load(f, allow_pickle=False) as z:
                n = len(z["wang_y"] if wang else z["label"])
            for j in range(n):
                self.index.append((fi, j))
        self._cache = {}

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        fi, j = self.index[i]
        if fi not in self._cache:
            z = np.load(self.files[fi], allow_pickle=False)
            self._cache[fi] = z
        z = self._cache[fi]
        if self.wang:
            x = z["wang_x"][j]
            y = int(z["wang_y"][j])
            mask = np.ones(x.shape[0], np.float32)
        else:
            x = z["x"][j][self.chan_idx]
            mask = z["mask"][j][self.chan_idx]
            y = int(z["label"][j])
        return torch.from_numpy(x), torch.from_numpy(mask), torch.tensor(y, dtype=torch.float32)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, 7, stride=2, padding=3),
            nn.ReLU(),
            nn.Conv1d(16, 32, 5, stride=2, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )

    def forward(self, x):
        return self.net(x).flatten(1)


class LateFusion(nn.Module):
    def __init__(self, n_channels: int):
        super().__init__()
        self.encoders = nn.ModuleList([Encoder() for _ in range(n_channels)])
        self.head = nn.Linear(32 * n_channels + n_channels, 1)

    def forward(self, x, mask):
        parts = []
        for i, enc in enumerate(self.encoders):
            parts.append(enc(x[:, i : i + 1]) * mask[:, i : i + 1])
        return self.head(torch.cat(parts + [mask], dim=1)).squeeze(1)


def _auc(y, s):
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def _boot(records, y, s, n_boot=1000):
    point = _auc(y, s)
    rng = np.random.default_rng(42)
    patients = np.unique(records)
    groups = {p: np.flatnonzero(records == p) for p in patients}
    stats = []
    for _ in range(n_boot):
        draw = rng.choice(patients, size=len(patients), replace=True)
        idx = np.concatenate([groups[p] for p in draw])
        if len(np.unique(y[idx])) < 2:
            continue
        stats.append(_auc(y[idx], s[idx]))
    if not stats:
        return point, float("nan"), float("nan")
    lo, hi = np.quantile(stats, [0.025, 0.975])
    return point, float(lo), float(hi)


def train_one(name: str, channels: list[str], files_by_split: dict, device, epochs: int, wang: bool = False):
    train_ds = WinSet(files_by_split["train"], channels, wang=wang)
    val_ds = WinSet(files_by_split["val"], channels, wang=wang)
    test_ds = WinSet(files_by_split["test"], channels, wang=wang)
    if len(train_ds) < 20 or len(test_ds) < 10:
        print(f"skip {name}: too few windows", flush=True)
        return None
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    model = LateFusion(len(channels)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    best, best_state, wait = -1.0, None, 0
    for ep in range(epochs):
        model.train()
        for x, m, y in train_loader:
            x, m, y = x.to(device), m.to(device), y.to(device)
            opt.zero_grad()
            loss_fn(model(x, m), y).backward()
            opt.step()
        # val AUC
        model.eval()
        ys, ss = [], []
        with torch.no_grad():
            for x, m, y in DataLoader(val_ds, batch_size=128):
                s = torch.sigmoid(model(x.to(device), m.to(device))).cpu().numpy()
                ys.append(y.numpy())
                ss.append(s)
        auc = _auc(np.concatenate(ys), np.concatenate(ss)) if ys else float("nan")
        print(f"  {name} epoch {ep+1} val AUC {auc:.3f}", flush=True)
        if np.isnan(auc):
            continue
        if auc > best:
            best, best_state, wait = auc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= 2:
                break
    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    # score test with metadata
    records, labels, scores, contexts, gaps, stricts = [], [], [], [], [], []
    with torch.no_grad():
        for fi, f in enumerate(files_by_split["test"]):
            z = np.load(f, allow_pickle=False)
            rec = f.stem
            if wang:
                x = torch.from_numpy(z["wang_x"])
                y = z["wang_y"]
                mask = torch.ones(x.shape[0], x.shape[1])
                ctx = np.array(["wang"] * len(y))
                gap = np.full(len(y), np.nan)
                strict = np.zeros(len(y), np.int8)
            else:
                idx = [i for i, (n, _, _) in enumerate(CHANNELS) if n in channels]
                x = torch.from_numpy(z["x"][:, idx])
                mask = torch.from_numpy(z["mask"][:, idx])
                y = z["label"]
                ctx, gap, strict = z["context"], z["prev_gap"], z["strict"]
            s = torch.sigmoid(model(x.to(device), mask.to(device))).cpu().numpy()
            records.extend([rec] * len(y))
            labels.append(y)
            scores.append(s)
            contexts.append(ctx)
            gaps.append(gap)
            stricts.append(strict)
    y = np.concatenate(labels)
    s = np.concatenate(scores)
    ctx = np.concatenate(contexts)
    gap = np.concatenate(gaps)
    strict = np.concatenate(stricts)
    rec = np.array(records)
    rows = []
    slices = {"all test windows": np.ones(len(y), dtype=bool)}
    if not wang:
        slices["strictest: consolidated, gap >= 120 s"] = (y == 0) | (strict == 1)
        slices["arousal-preceded positives vs negatives"] = (y == 0) | (ctx == "arousal")
    for slice_name, keep in slices.items():
        auc, lo, hi = _boot(rec[keep], y[keep], s[keep])
        rows.append(
            {
                "config": name,
                "channels": "+".join(channels) if not wang else "airflow+thorax+abdomen (90s -> 30s ahead)",
                "slice": slice_name,
                "roc_auc": auc,
                "lo": lo,
                "hi": hi,
                "n_windows": int(keep.sum()),
                "n_pos": int(y[keep].sum()),
                "n_patients": int(len(np.unique(rec[keep]))),
                "val_auc": best,
            }
        )
        print(f"  {name} {slice_name}: {auc:.3f} [{lo:.3f}-{hi:.3f}]", flush=True)
    torch.save(model.state_dict(), OUT / f"{name}.pt")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="If >0, cap patients per split (smoke test).")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()
    cfg = config_for_run(WINDOW, "shhs2", design="v3")
    split = json.loads(Path(cfg.paths.split_path).read_text())
    files_by_split = {k: [] for k in ("train", "val", "test")}
    n_done = 0
    for name, ids in split.items():
        take = sorted(ids)
        if args.limit:
            take = take[: args.limit]
        for record in take:
            dest = CACHE / f"{record}.npz"
            if not dest.exists():
                info = build_patient(record, name)
                if info is None:
                    continue
                if n_done % 25 == 0:
                    print(f"cached {n_done} {record} windows={info['n']}", flush=True)
            if dest.exists():
                files_by_split[name].append(dest)
            n_done += 1
    print({k: len(v) for k, v in files_by_split.items()}, flush=True)
    device = torch.device(args.device if args.device != "mps" or torch.backends.mps.is_available() else "cpu")
    all_rows = []
    for name, chans in CONFIGS.items():
        print(f"train {name}", flush=True)
        rows = train_one(name, chans, files_by_split, device, args.epochs, wang=False)
        if rows:
            all_rows.extend(rows)
    print("train wang90", flush=True)
    rows = train_one("wang90", ["airflow", "thorax", "abdomen"], files_by_split, device, args.epochs, wang=True)
    if rows:
        all_rows.extend(rows)
    import pandas as pd

    df = pd.DataFrame(all_rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "ablation_metrics.csv", index=False)
    print(df.to_string(index=False), flush=True)
    print(f"wrote {OUT / 'ablation_metrics.csv'}", flush=True)


if __name__ == "__main__":
    main()
