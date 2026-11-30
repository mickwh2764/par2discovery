"""Rhythmicity test and the two-axis persistence x rhythmicity scan."""

import math
from typing import Dict, List, Optional, Sequence

import numpy as np

from .core import fit_ar2

CLASS_LABELS = (
    "persistent_rhythmic",
    "rhythmic_only",
    "persistent_only",
    "neither",
    "unclassified",
)


def cosinor_test(
    expression: Sequence[float],
    times: Sequence[float],
    period: float = 24.0,
) -> Dict:
    """Test one series for a rhythm of a fixed period (single-component cosinor).

    Fits y = m + b*cos(2*pi*t/period) + c*sin(2*pi*t/period) by least squares
    and tests b = c = 0 with the F test on (2, n - 3) degrees of freedom. For
    two numerator degrees of freedom the F tail has the closed form
    p = (RSS_full / RSS_null) ** ((n - 3) / 2). The p-value is exact when the
    residuals are independent Gaussian noise; autocorrelated noise makes it
    anti-conservative, as it does for JTK_CYCLE and Lomb-Scargle.

    Missing values (NaN) are dropped together with their times, so uneven
    sampling is handled.

    Returns
    -------
    dict with keys n, amplitude, acrophase (time of peak in [0, period), in the
    units of `times`) and p_value. All but n are NaN when fewer than 4 values
    remain or the series is constant.
    """
    y = np.asarray(expression, dtype=float)
    t = np.asarray(times, dtype=float)
    if y.shape != t.shape or y.ndim != 1:
        raise ValueError("expression and times must be 1-D and the same length")
    if not period > 0:
        raise ValueError("period must be positive")
    if np.any(np.isinf(y)):
        raise ValueError("expression must not contain infinite values")
    keep = ~np.isnan(y)
    y, t = y[keep], t[keep]
    n = int(y.size)
    out = {"n": n, "amplitude": math.nan, "acrophase": math.nan, "p_value": math.nan}
    if n < 4:
        return out
    if np.ptp(y) <= 1e-12 * np.max(np.abs(y)):
        return out
    rss_null = float(np.sum((y - y.mean()) ** 2))
    w = 2.0 * math.pi * t / period
    design = np.column_stack([np.ones(n), np.cos(w), np.sin(w)])
    singular = np.linalg.svd(design, compute_uv=False)
    if singular[-1] < 1e-8 * singular[0]:
        return out
    coef = np.linalg.lstsq(design, y, rcond=None)[0]
    rss_full = float(np.sum((y - design @ coef) ** 2))
    b, c = float(coef[1]), float(coef[2])
    out["amplitude"] = math.hypot(b, c)
    out["acrophase"] = (math.atan2(c, b) * period / (2.0 * math.pi)) % period
    out["p_value"] = min(1.0, max(0.0, rss_full / rss_null)) ** ((n - 3) / 2.0)
    return out


def _bh_adjust(p: List[float]) -> List[float]:
    """Benjamini-Hochberg adjustment over the non-NaN entries (as R's p.adjust)."""
    p_arr = np.asarray(p, dtype=float)
    q = np.full(p_arr.shape, math.nan)
    ok = np.flatnonzero(~np.isnan(p_arr))
    m = ok.size
    if m == 0:
        return q.tolist()
    order = ok[np.argsort(-p_arr[ok], kind="stable")]
    ranks = np.arange(m, 0, -1)
    q[order] = np.minimum(1.0, np.minimum.accumulate(m / ranks * p_arr[order]))
    return q.tolist()


def _validate_times(times: Sequence[float], n_cols: int) -> np.ndarray:
    t = np.asarray(times, dtype=float)
    if t.ndim != 1 or t.size != n_cols:
        raise ValueError("times must have one entry per column of expression")
    if not np.all(np.isfinite(t)):
        raise ValueError("times must be finite")
    steps = np.diff(t)
    if np.any(steps <= 0):
        raise ValueError("times must be strictly increasing")
    if steps.size and np.max(np.abs(steps - steps[0])) > 1e-8 * max(1.0, abs(steps[0])):
        raise ValueError(
            "times must be evenly spaced: the AR(2) fit assumes one sampling "
            "interval between consecutive columns"
        )
    return t


def scan_2d(
    expression_matrix,
    times: Sequence[float],
    period: float = 24.0,
    lambda_cutoff: float = 0.6,
    q_cutoff: float = 0.05,
    gene_names: Optional[List[str]] = None,
) -> List[Dict]:
    """Place every gene on two axes: AR(2) persistence and rhythmicity.

    Each gene gets its |lambda| (as fit_ar2) and a cosinor test for a rhythm of
    `period` (see cosinor_test), with Benjamini-Hochberg q-values over every gene
    with a rhythm p-value. The two axes are computed independently, so a gene
    can have one without the other. Genes are then labelled:

        persistent_rhythmic  |lambda| >= lambda_cutoff and q < q_cutoff
        rhythmic_only        |lambda| <  lambda_cutoff and q < q_cutoff
        persistent_only      |lambda| >= lambda_cutoff and q >= q_cutoff
        neither              |lambda| <  lambda_cutoff and q >= q_cutoff
        unclassified         either metric unavailable (constant series,
                             fewer than 6 values, a missing value inside
                             the series, or a failed AR(2) fit)

    Leading and trailing missing values are trimmed; a gap inside the series
    leaves |lambda| unavailable, because the AR(2) lags assume consecutive
    samples.

    The labels are threshold summaries, not findings. The axes are not
    independent: a strong rhythm alone raises |lambda|, and trends or random
    walks are "persistent" without being oscillators (check `unstable` and
    `root_type`). "neither" means neither test passed, not that the gene is
    noise. |lambda| is per sample, so `lambda_cutoff` should be chosen for the
    sampling design; `timescale` (decay time constant in the units of `times`)
    is reported so results can be compared across designs.

    Parameters
    ----------
    expression_matrix : array-like of shape (n_genes, n_timepoints)
        NaN marks a missing value.
    times : sequence of float
        Sampling time of each column, strictly increasing and evenly spaced.
    period : float, default 24
        Period tested for rhythmicity, in the units of `times`.
    lambda_cutoff, q_cutoff : float
        Thresholds for the two axes.
    gene_names : optional list of unique gene identifiers.

    Returns
    -------
    List of dicts, one per input row and in input order, with keys gene, n,
    eigenvalue, root_type, timescale, unstable, amplitude, acrophase, p_value,
    q_value and class_2d. Use pandas.DataFrame(...) for a table.
    """
    m = np.asarray(expression_matrix, dtype=float)
    if m.ndim != 2:
        raise ValueError("expression_matrix must be 2-D (genes x timepoints)")
    t = _validate_times(times, m.shape[1])
    if gene_names is None:
        gene_names = [f"Gene_{i}" for i in range(m.shape[0])]
    gene_names = [str(g) for g in gene_names]
    if len(gene_names) != m.shape[0]:
        raise ValueError("gene_names must have one entry per row of expression")
    if len(set(gene_names)) != len(gene_names):
        raise ValueError("gene_names must be unique")
    dt = float(t[1] - t[0]) if t.size > 1 else None

    rows = []
    for i, gene in enumerate(gene_names):
        row = m[i]
        rhythm = cosinor_test(row, t, period=period)
        observed = np.flatnonzero(~np.isnan(row))
        contiguous = observed.size > 0 and observed[-1] - observed[0] + 1 == observed.size
        fit = None
        values = row[observed]
        varying = observed.size > 0 and np.ptp(values) > 1e-12 * np.max(np.abs(values))
        if observed.size >= 6 and contiguous and varying:
            try:
                fit = fit_ar2(values, sampling_interval=dt)
            except Exception:
                fit = None
        rows.append(
            {
                "gene": gene,
                "n": rhythm["n"],
                "eigenvalue": fit["eigenvalue"] if fit else math.nan,
                "root_type": fit["root_type"] if fit else None,
                "timescale": _number(fit.get("timescale")) if fit else math.nan,
                "unstable": bool(fit["eigenvalue"] >= 1.0) if fit else None,
                "amplitude": rhythm["amplitude"],
                "acrophase": rhythm["acrophase"],
                "p_value": rhythm["p_value"],
            }
        )

    q = _bh_adjust([r["p_value"] for r in rows])
    for r, q_i in zip(rows, q):
        r["q_value"] = q_i
        r["class_2d"] = _classify(r["eigenvalue"], q_i, lambda_cutoff, q_cutoff)
    return rows


def _number(value) -> float:
    return math.nan if value is None else float(value)


def _classify(eigenvalue: float, q: float, lambda_cutoff: float, q_cutoff: float) -> str:
    if math.isnan(eigenvalue) or math.isnan(q):
        return "unclassified"
    persistent = eigenvalue >= lambda_cutoff
    rhythmic = q < q_cutoff
    if persistent and rhythmic:
        return "persistent_rhythmic"
    if rhythmic:
        return "rhythmic_only"
    if persistent:
        return "persistent_only"
    return "neither"
