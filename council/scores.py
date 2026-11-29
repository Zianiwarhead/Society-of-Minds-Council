"""Empirical measured quality score tracker.

Records real PASS/FAIL and latency outcomes per model into a local JSON
cache (~/.cache/council/measured-scores.json) so `council` can learn which
models actually perform best on your codebase without relying solely on
manual quality_score overrides.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Dict, Optional

from council.discovery import default_cache_dir
from council.registry import ModelRegistry, QualityScore

_LOCK = threading.Lock()


def _scores_path(cache_dir: Optional[Path] = None) -> Path:
    base = cache_dir or default_cache_dir()
    return base / "measured-scores.json"


def load_scores(cache_dir: Optional[Path] = None) -> Dict[str, dict]:
    path = _scores_path(cache_dir)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def record_outcome(
    model_id: str,
    passed: bool,
    latency_seconds: float = 0.0,
    cache_dir: Optional[Path] = None,
) -> None:
    """Update pass/total counts and moving average latency for `model_id`."""
    path = _scores_path(cache_dir)
    with _LOCK:
        scores = load_scores(cache_dir)
        entry = scores.get(model_id, {"passes": 0, "total": 0, "avg_latency_s": 0.0})
        total = int(entry.get("total", 0)) + 1
        passes = int(entry.get("passes", 0)) + (1 if passed else 0)
        prev_lat = float(entry.get("avg_latency_s", 0.0))
        avg_lat = ((prev_lat * (total - 1)) + latency_seconds) / total
        scores[model_id] = {
            "passes": passes,
            "total": total,
            "win_rate": round(passes / total, 4),
            "avg_latency_s": round(avg_lat, 2),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(scores, indent=2), encoding="utf-8")
        tmp.replace(path)


def apply_measured_scores(
    registry: ModelRegistry,
    cache_dir: Optional[Path] = None,
    min_samples: int = 2,
) -> int:
    """Populate `quality_score` (source='measured') for models that don't have
    an explicit `user_override` and have at least `min_samples` recorded runs."""
    scores = load_scores(cache_dir)
    updated = 0
    for m in registry.all():
        if m.quality_score.source == "user_override" and m.quality_score.value is not None:
            continue
        stat = scores.get(m.id)
        if not stat or int(stat.get("total", 0)) < min_samples:
            continue
        m.quality_score = QualityScore(
            value=float(stat["win_rate"]),
            source="measured",
        )
        updated += 1
    return updated
