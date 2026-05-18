from __future__ import annotations
import json
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass
from code_eval_harness.agents.schemas import EvalResult
from code_eval_harness.config import SNAPSHOTS_DIR


def save_snapshot(results: list[EvalResult]) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = SNAPSHOTS_DIR / f"snap_{ts}.json"
    data = [r.model_dump() for r in results]
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def load_snapshot(path: str | Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@dataclass
class MetricDiff:
    entry_id: str
    question: str
    metric: str
    old_val: float
    new_val: float

    @property
    def delta(self) -> float:
        return self.new_val - self.old_val

    def __str__(self) -> str:
        arrow = "⬆" if self.delta > 0 else "⬇"
        return f"{self.entry_id} [{self.metric}]: {self.old_val:.3f} → {self.new_val:.3f} {arrow} ({self.delta:+.3f})"


def compare(snap_a_path: str | Path, snap_b_path: str | Path, threshold: float = 0.1) -> list[MetricDiff]:
    a_data = {r["entry_id"]: r for r in load_snapshot(snap_a_path)}
    b_data = {r["entry_id"]: r for r in load_snapshot(snap_b_path)}

    diffs = []
    for eid in a_data:
        if eid not in b_data:
            continue
        a, b = a_data[eid], b_data[eid]
        metrics = [
            ("file_overlap", a["deterministic"]["file_overlap"], b["deterministic"]["file_overlap"]),
            ("line_overlap", a["deterministic"]["line_overlap"], b["deterministic"]["line_overlap"]),
            ("faithfulness", a["model_graded"]["faithfulness"], b["model_graded"]["faithfulness"]),
            ("context_precision", a["model_graded"]["context_precision"], b["model_graded"]["context_precision"]),
            ("answer_relevance", a["model_graded"]["answer_relevance"], b["model_graded"]["answer_relevance"]),
        ]
        for metric, old, new in metrics:
            if abs(new - old) >= threshold:
                diffs.append(MetricDiff(
                    entry_id=eid,
                    question=a["question"],
                    metric=metric,
                    old_val=old,
                    new_val=new,
                ))
    return diffs
