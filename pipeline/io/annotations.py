"""NSRR XML annotation parsing for SHHS2."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

from pipeline.config import CONFIG, Config


@dataclass
class ScoredEvent:
    concept: str
    start: float
    duration: float

    @property
    def end(self) -> float:
        return self.start + self.duration


def parse_annotations(xml_path: Path) -> List[ScoredEvent]:
    events: List[ScoredEvent] = []
    tree = ET.parse(xml_path)
    root = tree.getroot()
    for se in root.iter("ScoredEvent"):
        concept_el = se.find("EventConcept")
        start_el = se.find("Start")
        dur_el = se.find("Duration")
        if concept_el is None or start_el is None or dur_el is None:
            continue
        try:
            start = float(start_el.text)
            duration = float(dur_el.text)
        except (TypeError, ValueError):
            continue
        events.append(
            ScoredEvent(
                concept=(concept_el.text or "").strip(),
                start=start,
                duration=duration,
            )
        )
    return events


def filter_respiratory_events(
    events: Sequence[ScoredEvent], cfg: Config = CONFIG
) -> List[ScoredEvent]:
    keywords = cfg.window.apnea_keywords + cfg.window.hypopnea_keywords
    out = []
    for ev in events:
        low = ev.concept.lower()
        if any(k in low for k in keywords):
            out.append(ev)
    return sorted(out, key=lambda e: e.start)


def event_label(concept: str, cfg: Config = CONFIG) -> str:
    low = concept.lower()
    if any(k in low for k in cfg.window.hypopnea_keywords):
        return "hypopnea"
    if any(k in low for k in cfg.window.apnea_keywords):
        return "apnea"
    return "other"


def annotation_for(patient_id: str, cfg: Config = CONFIG) -> Optional[Path]:
    matches = list(cfg.paths.annot_dir.glob(f"{patient_id}*.xml"))
    for m in matches:
        if "nsrr" in m.name.lower():
            return m
    return matches[0] if matches else None


# --- Sleep staging and event types (used by the v3 sampling design) ----------

EPOCH_SEC = 30.0
# AASM codes; SHHS was scored with R&K, so Stage 4 is merged into N3.
STAGE_W, STAGE_N1, STAGE_N2, STAGE_N3, STAGE_REM, STAGE_UNSCORED = 0, 1, 2, 3, 5, -1
SLEEP_STAGES = (STAGE_N1, STAGE_N2, STAGE_N3, STAGE_REM)


def event_kind(concept: str) -> str:
    """OA / CA / MA / H for respiratory concepts, else 'other'."""
    name = concept.lower().split("|", 1)[0].strip()
    return {
        "obstructive apnea": "OA",
        "central apnea": "CA",
        "mixed apnea": "MA",
        "hypopnea": "H",
    }.get(name, "other")


def filter_guard_events(
    events: Sequence[ScoredEvent], cfg: Config = CONFIG, include_unsure: bool = True
) -> List[ScoredEvent]:
    """Every scored respiratory event that should keep windows away from it."""
    out = list(filter_respiratory_events(events, cfg))
    if include_unsure:
        out += [ev for ev in events if ev.concept.lower().startswith("unsure")]
    return sorted(out, key=lambda e: e.start)


def parse_hypnogram(xml_path: Path, record_sec: Optional[float] = None):
    """One AASM stage code per 30-s epoch (int8); unscored epochs are -1."""
    import numpy as np

    stages = []
    rec = 0.0
    for se in ET.parse(xml_path).getroot().iter("ScoredEvent"):
        concept = (se.findtext("EventConcept") or "").strip()
        etype = (se.findtext("EventType") or "").strip()
        try:
            start, dur = float(se.findtext("Start")), float(se.findtext("Duration"))
        except (TypeError, ValueError):
            continue
        if concept == "Recording Start Time":
            rec = dur
        elif etype.startswith("Stages"):
            try:
                raw = int(concept.rsplit("|", 1)[1])
            except (IndexError, ValueError):
                continue
            code = {0: STAGE_W, 1: STAGE_N1, 2: STAGE_N2, 3: STAGE_N3, 4: STAGE_N3, 5: STAGE_REM}.get(
                raw, STAGE_UNSCORED
            )
            stages.append((start, dur, code))
    total = record_sec or rec or (max((s + d for s, d, _ in stages), default=0.0))
    n_ep = int(np.ceil(total / EPOCH_SEC)) if total > 0 else 0
    hyp = np.full(n_ep, STAGE_UNSCORED, dtype=np.int8)
    for s, d, code in stages:
        e0 = int(round(s / EPOCH_SEC))
        e1 = max(e0 + 1, int(round((s + d) / EPOCH_SEC)))
        hyp[e0:min(e1, n_ep)] = code
    return hyp
