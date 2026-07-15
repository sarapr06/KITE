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
