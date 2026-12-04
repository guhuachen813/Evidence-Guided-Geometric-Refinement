"""Aggregation and paired resampling used in the reported tables.

Scores are averaged over photographs within a grouping key, keys within a
digital-source by finding cell, and cells are weighted equally. Paired intervals
resample grouping keys within each digital source, so repeated views of one
display and multiple findings of one photograph keep a shared multiplicity.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def aggregate(df: pd.DataFrame, metric: str = "iou", key: str = "key") -> float:
    """Photograph -> key -> (source, finding) cell -> equal-weight mean."""
    per_key = df.groupby(["ds", "finding", key])[metric].mean()
    per_cell = per_key.groupby(["ds", "finding"]).mean()
    return float(per_cell.mean())


def paired_bootstrap(df: pd.DataFrame, full: str = "MechLoc", base: str = "LayerCAM",
                     metric: str = "iou", n: int = 4000, seed: int = 20261121) -> dict:
    """Paired difference (full - base) with a source-stratified key bootstrap.

    ``df`` needs columns ds, finding, key, arm and the metric.
    """
    per_key = (df.groupby(["ds", "finding", "key", "arm"])[metric]
                 .mean().unstack("arm"))
    delta = (per_key[full] - per_key[base]).rename("delta").reset_index()
    point = float(delta.groupby(["ds", "finding"])["delta"].mean().mean())

    rng = np.random.default_rng(seed)
    reps = np.zeros(n)
    cells = 0
    for _ds, part in delta.groupby("ds"):
        findings = sorted(part.finding.unique())
        mat = (part.pivot(index="key", columns="finding", values="delta")
                   .reindex(columns=findings).to_numpy())
        finite = np.isfinite(mat)
        v = np.where(finite, mat, 0.0)
        counts = rng.multinomial(len(v), np.full(len(v), 1 / len(v)), size=n)
        den = counts @ finite.astype(float)
        num = counts @ v
        cell = np.divide(num, np.maximum(den, 1.0),
                         out=np.full_like(num, np.nan), where=den > 0)
        reps += np.nansum(cell, axis=1)
        cells += len(findings)
    reps /= max(cells, 1)
    return {
        "delta": point,
        "ci_low": float(np.quantile(reps, 0.025)),
        "ci_high": float(np.quantile(reps, 0.975)),
        "replicates": n,
    }
