from __future__ import annotations
import pandas as pd

def best_system(frame: pd.DataFrame, metric: str = "ndcg@10") -> pd.Series:
    if metric not in frame.columns:
        raise ValueError(f"Metric not found: {metric}")
    return frame.loc[frame[metric].idxmax()]

def metric_delta(frame: pd.DataFrame, candidate: str, baseline: str, metric: str = "ndcg@10") -> float:
    rows = frame.set_index("system")
    return float(rows.loc[candidate, metric] - rows.loc[baseline, metric])
