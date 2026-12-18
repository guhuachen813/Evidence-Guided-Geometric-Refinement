"""One-setting summaries and paired, source-stratified group bootstrap."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def _weights(cells: pd.MultiIndex, weighting: str = 'finding') -> np.ndarray:
    """Give each finding equal weight, split over its eligible digital sources.

    For the four-finding evaluation, a finding represented by one source
    receives 1/4; with two sources each receives 1/8. Both point estimates
    and paired bootstrap replicates use these same weights.
    """
    if not len(cells):
        raise ValueError('no eligible source–finding cells')
    if weighting == 'finding':
        findings = cells.get_level_values('finding')
        sources_per_finding = findings.value_counts()
        return 1 / (len(sources_per_finding) * sources_per_finding.loc[findings].to_numpy())
    if weighting == 'cell':  # Explicit opt-in for historical summaries only.
        return np.full(len(cells), 1 / len(cells))
    raise ValueError("weighting must be 'finding' or 'cell'")


def _check_findings(cells, expected_findings):
    if expected_findings is not None:
        actual = set(cells.get_level_values('finding'))
        if actual != set(expected_findings):
            raise ValueError(f'eligible findings {sorted(actual)} differ from expected {sorted(expected_findings)}')


def aggregate(df: pd.DataFrame, metric: str = 'iou', key: str = 'key', *,
              weighting: str = 'finding', expected_findings=None) -> float:
    """Average views within group, groups within cell, sources within finding.

    Pass ``key='pid'`` when the grouping key and photograph ID differ. Set
    ``expected_findings=['cardi', 'eff', 'atel', 'ede']`` to require all four.
    ``weighting='cell'`` reproduces the legacy equal-cell average only.
    Filter to one setting, method and (if applicable) seed before calling.
    """
    data = df.loc[np.isfinite(df[metric]), ['ds', 'finding', key, metric]]
    if data[['ds', 'finding', key]].isna().any().any():
        raise ValueError('missing source, finding or group identifier')
    cells = data.groupby(['ds', 'finding', key], observed=True)[metric].mean()
    cells = cells.groupby(level=['ds', 'finding'], observed=True).mean()
    _check_findings(cells.index, expected_findings)
    return float(cells.to_numpy() @ _weights(cells.index, weighting))


def paired_intervals(df: pd.DataFrame, metrics, *, full: str = 'EGRLoc',
                     base: str = 'LayerCAM', group: str = 'key', photo: str | None = None,
                     weighting: str = 'finding', expected_findings=None,
                     strict_pairs: bool = False, expected_seeds=None,
                     n: int = 4000, seed: int = 20261121) -> pd.DataFrame:
    """Paired intervals for one setting, sharing group multiplicities by source.

    Average seeds within each photograph–finding–method first. Keep only finite
    matched pairs, then average contrasts within groups. Set ``photo`` when the
    photograph identifier differs from ``group``. Empty cells are excluded from
    both the point and bootstrap; a draw omitting any eligible cell is redrawn
    within that source. ``expected_seeds`` requires exactly one finite result
    per seed, photograph, finding and arm before any averaging. With
    ``strict_pairs=True`` and a seed column, the observed seed set is used if
    no explicit set is supplied. Provide all five seeds to detect globally
    absent runs as well.
    """
    metrics = list(metrics)
    if full == base or n < 1 or not metrics or len(set(metrics)) != len(metrics):
        raise ValueError('distinct arms and metrics and a positive replicate count are required')
    identity = list(dict.fromkeys(['ds', 'finding', group, photo or group]))
    validate_seeds = expected_seeds is not None or (strict_pairs and 'seed' in df)
    if validate_seeds and 'seed' not in df:
        raise ValueError('seed column is required with expected_seeds')
    columns = identity + ['arm', *metrics] + (['seed'] if validate_seeds else [])
    data = df.loc[df.arm.isin([full, base]), columns].copy()
    if data[identity].isna().any().any():
        raise ValueError('missing pairing identifier')
    if set(data.arm) != {full, base}:
        raise ValueError('both comparison arms must be present')
    if validate_seeds:
        seeds = tuple(data['seed'].dropna().unique() if expected_seeds is None else expected_seeds)
        if not seeds or pd.isna(list(seeds)).any() or len(seeds) != len(set(seeds)):
            raise ValueError('expected_seeds must be nonempty, unique and non-null')
        if not data['seed'].isin(seeds).all():
            raise ValueError('unexpected or missing seed identifier')
        units = identity + ['arm']
        if data.duplicated(units + ['seed']).any():
            raise ValueError('duplicate seed result for a photograph–finding–arm')
        counts = data.groupby(units, observed=True)['seed'].size()
        if not counts.eq(len(seeds)).all():
            raise ValueError('incomplete seed results for a photograph–finding–arm')
        if not data.groupby(identity, observed=True)['arm'].nunique().eq(2).all():
            raise ValueError('missing comparison arm for a photograph–finding unit')
        if not np.isfinite(data[metrics]).all().all():
            raise ValueError('non-finite per-seed metrics before pairing')
    data[metrics] = data[metrics].where(np.isfinite(data[metrics]))
    paired = data.groupby(identity + ['arm'], observed=True)[metrics].mean().unstack('arm')
    a = paired.xs(full, axis=1, level='arm')
    b = paired.xs(base, axis=1, level='arm')
    dropped = (~(np.isfinite(a) & np.isfinite(b))).sum()
    if dropped.any():
        message = f'excluding incomplete/nonfinite paired units per metric: {dropped.to_dict()}'
        if strict_pairs:
            raise ValueError(message)
        warnings.warn(message, RuntimeWarning, stacklevel=2)
    delta = (a - b).groupby(level=['ds', 'finding', group], observed=True).mean().dropna(how='all')
    cells = delta.groupby(level=['ds', 'finding'], observed=True).mean()
    point, weights, cell_counts = [], {}, []
    for m in metrics:
        eligible = cells[m].dropna()
        _check_findings(eligible.index, expected_findings)
        w = _weights(eligible.index, weighting)
        point.append(float(eligible.to_numpy() @ w))
        cell_counts.append(len(eligible))
        weights[m] = dict(zip(eligible.index, w))

    rng = np.random.default_rng(seed)
    reps = np.zeros((n, len(metrics)))
    for ds, part in delta.groupby(level='ds', observed=True):
        fs = sorted(part.index.get_level_values('finding').unique())
        cols = pd.MultiIndex.from_product([metrics, fs])
        mat = part.droplevel('ds').unstack('finding').sort_index().reindex(columns=cols).to_numpy()
        eligible = np.isfinite(mat).any(0)
        finite = np.isfinite(mat[:, eligible]).astype(float)
        values = np.nan_to_num(mat[:, eligible])
        p = np.full(len(mat), 1 / len(mat))
        counts = rng.multinomial(len(mat), p, size=n)
        den = counts @ finite
        for _ in range(1000):
            bad = (den == 0).any(axis=1)
            if not bad.any():
                break
            counts[bad] = rng.multinomial(len(mat), p, size=bad.sum())
            den = counts @ finite
        else:
            raise ValueError(f'source {ds!r}: too many empty-cell draws; inspect sparse pair support')
        av = np.zeros((n, len(cols)))
        av[:, eligible] = (counts @ values) / den
        w = np.array([weights[m].get((ds, f), 0.0) for m, f in cols])
        reps += (av * w).reshape(n, len(metrics), len(fs)).sum(axis=2)
    lo, hi = np.quantile(reps, [.025, .975], axis=0)
    return pd.DataFrame(dict(delta=point, ci_low=lo, ci_high=hi, replicates=n,
                             eligible_cells=cell_counts, incomplete_pairs=dropped.reindex(metrics).to_numpy()),
                        index=pd.Index(metrics, name='metric'))


def paired_bootstrap(df: pd.DataFrame, full: str = 'EGRLoc', base: str = 'LayerCAM',
                     metric: str = 'iou', n: int = 4000, seed: int = 20261121, **kwargs) -> dict:
    """Single-metric wrapper around :func:`paired_intervals`."""
    result = paired_intervals(df, [metric], full=full, base=base, n=n, seed=seed, **kwargs)
    return result.to_dict('index')[metric]
