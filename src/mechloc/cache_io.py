"""Keyed photograph caches; table ordering is never inferred from array shape."""
from pathlib import Path

import numpy as np
import pandas as pd

from mechloc.descriptor import DEFAULT_DESCRIPTOR as DESCRIPTOR_VERSION
from mechloc.metrics import SIZE

SAMPLE_KEY = ("ds", "key", "finding")
ID_COLUMNS = (*SAMPLE_KEY, "patient", "pid")


def read_samples(path: Path, required=()):
    # Read just the identity fields as text; keep_default_na=False preserves
    # legitimate IDs such as "NA" and lets us validate blank fields explicitly.
    frame = pd.read_csv(path, dtype={key: str for key in ID_COLUMNS}, keep_default_na=False)
    missing = set((*SAMPLE_KEY, *required)) - set(frame)
    if missing:
        raise ValueError(f"samples CSV is missing columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("samples CSV is empty")
    for key in set(ID_COLUMNS) & set(frame):
        if frame[key].isna().any() or frame[key].str.strip().eq("").any():
            raise ValueError(f"blank sample identifier in {key}")
    if frame.duplicated(list(SAMPLE_KEY)).any():
        raise ValueError("duplicate samples CSV source/photo/finding key")
    return frame


def sample_ids(frame):
    return frame[list(SAMPLE_KEY)].to_numpy(dtype=str)


def read_keyed_arrays(path: Path, frame, fields, *, evidence=False, version=DESCRIPTOR_VERSION):
    with np.load(path, allow_pickle=False) as archive:
        required = {"sample_ids", *fields}
        if evidence:
            required.update(("descriptor_version", "grid_size"))
        missing = required - set(archive.files)
        if missing:
            raise ValueError(f"NPZ is missing {sorted(missing)}; rebuild the keyed cache")
        ids = archive["sample_ids"]
        if ids.ndim != 2 or ids.shape[1] != len(SAMPLE_KEY) or ids.dtype.kind != "U":
            raise ValueError("sample_ids must be an (N,3) Unicode array in ds/key/finding order")
        cache_keys = [tuple(row) for row in ids.tolist()]
        if any(not value.strip() for key in cache_keys for value in key):
            raise ValueError("blank NPZ sample identifier")
        positions = {key: i for i, key in enumerate(cache_keys)}
        if len(positions) != len(cache_keys):
            raise ValueError("duplicate NPZ source/photo/finding key")
        table_keys = [tuple(row) for row in sample_ids(frame).tolist()]
        missing_keys = set(table_keys) - positions.keys()
        extra_keys = positions.keys() - set(table_keys)
        if missing_keys or extra_keys:
            raise ValueError(f"CSV/NPZ sample key mismatch: {len(missing_keys)} missing, {len(extra_keys)} extra")
        if evidence:
            declared, grid = archive["descriptor_version"], archive["grid_size"]
            if declared.shape != () or declared.item() != version:
                raise ValueError(f"descriptor_version must be {version!r}")
            if grid.shape != () or grid.dtype.kind not in "iu" or grid.item() != SIZE:
                raise ValueError(f"grid_size must be the integer {SIZE}")
        order = np.array([positions[key] for key in table_keys], dtype=np.intp)
        out = {}
        for name in fields:
            values = archive[name]
            if values.ndim == 0 or values.shape[0] != len(ids):
                raise ValueError(f"{name} must contain one row per NPZ sample key")
            out[name] = values[order]
    return out


def require_grid_boxes(boxes, name):
    pixels = boxes.astype(np.float64) * SIZE
    if (np.abs(pixels - np.rint(pixels)) > 1e-5).any():
        raise ValueError(f"{name} must already be quantized to the {SIZE}-pixel grid; rebuild the descriptor cache")
