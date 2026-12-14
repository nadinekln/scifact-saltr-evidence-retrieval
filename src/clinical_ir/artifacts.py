from __future__ import annotations
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "data" / "experiments"
METADATA = ROOT / "data" / "metadata"

def load_metrics(split: str = "test") -> pd.DataFrame:
    name = "results_test_metrics.csv" if split == "test" else "results_train_cv.csv"
    frame = pd.read_csv(ARTIFACTS / name)
    if frame.columns[0].startswith("Unnamed"):
        frame = frame.rename(columns={frame.columns[0]: "system"})
    if "system" not in frame:
        frame = frame.rename(columns={frame.columns[0]: "system"})
    return frame

def load_rag_records() -> list[dict]:
    path = ARTIFACTS / "rag_answers.jsonl"
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def load_runs() -> dict:
    with (ARTIFACTS / "runs_test.json").open(encoding="utf-8") as f:
        return json.load(f)

def load_metadata() -> dict:
    with (METADATA / "s2_meta.json").open(encoding="utf-8") as f:
        return json.load(f)

def load_json(name: str):
    with (ARTIFACTS / name).open(encoding="utf-8") as f:
        return json.load(f)
