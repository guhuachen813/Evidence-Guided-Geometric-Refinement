"""Audit fitting/evaluation identity intersections; report counts without IDs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

SETTINGS = ("CXP-to-P70", "CXP-to-R80", "P70-to-P70", "P70-to-R80", "R80-to-R80")
FIT_ROLES = ("digital_teacher", "geo_student", "resp_adapter", "refiner")
ROLES = (*FIT_ROLES, "evaluation", "unlabeled_target")
FIELDS = ("setting", "role", "dataset", "image_id", "group_id")


def keyset(rows, col):
    return set(zip(rows.dataset, rows[col]))


def audit(frame):
    if not set(FIELDS) <= set(frame):
        raise ValueError("manifest requires " + ", ".join(FIELDS))
    frame = frame[list(FIELDS)]
    if frame.isna().any().any() or any(frame[c].str.strip().eq("").any() for c in FIELDS):
        raise ValueError("blank identity or partition fields")
    if not set(frame.setting) <= set(SETTINGS) or not set(frame.role) <= set(ROLES):
        raise ValueError("unknown setting or role")
    if frame.groupby(["dataset", "image_id"]).group_id.nunique().gt(1).any():
        raise ValueError("one original image was assigned to multiple groups")
    output = {}
    for setting in SETTINGS:
        parts = {role: d for role, d in frame.loc[frame.setting.eq(setting)].groupby("role")}
        test = parts.get("evaluation")
        out = {}
        for role in ROLES:
            part = parts.get(role)
            if part is None:
                out[role] = {"status": "not_audited"}
                continue
            row = {"images": len(keyset(part, "image_id")), "groups": len(keyset(part, "group_id"))}
            if role != "evaluation" and test is not None:
                row.update({f"{unit}_overlap": len(keyset(part, col) & keyset(test, col))
                            for unit, col in [("image", "image_id"), ("group", "group_id")]})
            out[role] = row
        output[setting] = out
    return output


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path)
    args = ap.parse_args()
    result = audit(pd.read_csv(args.manifest, dtype=str, keep_default_na=False))
    print(json.dumps(result, indent=2))
    if any(result[s][role].get("group_overlap", 0) or result[s][role].get("image_overlap", 0)
           for s in SETTINGS for role in FIT_ROLES):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
