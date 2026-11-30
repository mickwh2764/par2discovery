"""Tests for cosinor_test and scan_2d."""

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from par2 import cosinor_test, scan_2d
from par2.rhythm import _bh_adjust

T24 = np.arange(0, 48, 2.0)


def test_closed_form_matches_f_distribution():
    stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(3)
    y = np.cos(2 * np.pi * T24 / 24) * 0.5 + rng.normal(size=T24.size)
    res = cosinor_test(y, T24)
    design = np.column_stack([np.ones(T24.size), np.cos(2 * np.pi * T24 / 24), np.sin(2 * np.pi * T24 / 24)])
    coef = np.linalg.lstsq(design, y, rcond=None)[0]
    rss1 = np.sum((y - design @ coef) ** 2)
    rss0 = np.sum((y - y.mean()) ** 2)
    f = ((rss0 - rss1) / 2) / (rss1 / (T24.size - 3))
    assert res["p_value"] == pytest.approx(stats.f.sf(f, 2, T24.size - 3), rel=1e-10)


def test_amplitude_and_acrophase():
    y = 5 + 2 * np.cos(2 * np.pi * (T24 - 6) / 24)
    res = cosinor_test(y, T24)
    assert res["amplitude"] == pytest.approx(2)
    assert res["acrophase"] == pytest.approx(6)
    assert res["p_value"] < 1e-100


def test_constant_and_short_series_are_untestable():
    assert math.isnan(cosinor_test(np.ones(24), T24)["p_value"])
    assert math.isnan(cosinor_test([1.0, 2.0, 3.0], [0.0, 1.0, 2.0])["p_value"])


def test_missing_values_drop_with_their_times():
    y = np.cos(2 * np.pi * T24 / 24)
    y_missing = y.copy()
    y_missing[[3, 10]] = np.nan
    keep = ~np.isnan(y_missing)
    a = cosinor_test(y_missing, T24)
    b = cosinor_test(y[keep], T24[keep])
    assert a["n"] == 22
    assert a["acrophase"] == pytest.approx(b["acrophase"])


def test_white_noise_false_positive_rate_is_nominal():
    rng = np.random.default_rng(20261130)
    p = np.array([cosinor_test(rng.normal(size=T24.size), T24)["p_value"] for _ in range(4000)])
    assert 0.04 < np.mean(p < 0.05) < 0.06


def test_bh_matches_r_p_adjust():
    # p.adjust(c(0.01, 0.04, 0.03, 0.2), "BH") in R
    q = _bh_adjust([0.01, 0.04, 0.03, math.nan, 0.2])
    expected = [0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, math.nan, 0.2]
    for a, b in zip(q, expected):
        assert (math.isnan(a) and math.isnan(b)) or a == pytest.approx(b)


def _matrix():
    rng = np.random.default_rng(1)
    rhythmic = [3 * np.cos(2 * np.pi * (T24 - k) / 24) + rng.normal(0, 0.3, T24.size) for k in range(5)]
    noise = [rng.normal(size=T24.size) for _ in range(5)]
    short = np.full(T24.size, np.nan)
    short[:4] = [1, 2, 3, 4]
    return np.vstack(rhythmic + noise + [np.ones(T24.size), short])


def test_scan_returns_every_gene_in_input_order():
    m = _matrix()
    names = [f"g{i}" for i in range(m.shape[0])]
    res = scan_2d(m, T24, gene_names=names)
    assert [r["gene"] for r in res] == names
    assert all(r["class_2d"] == "persistent_rhythmic" for r in res[:5])
    assert res[10]["class_2d"] == "unclassified"  # constant
    assert res[11]["class_2d"] == "unclassified"  # 4 values
    assert not math.isnan(res[11]["q_value"]) and math.isnan(res[11]["eigenvalue"])


def test_q_values_use_only_testable_genes():
    res = scan_2d(_matrix(), T24)
    p = [r["p_value"] for r in res if not math.isnan(r["p_value"])]
    assert len(p) == 11
    assert [r["q_value"] for r in res if not math.isnan(r["p_value"])] == pytest.approx(_bh_adjust(p))


def test_scan_does_not_depend_on_row_order():
    m = _matrix()
    names = [f"g{i}" for i in range(m.shape[0])]
    order = np.random.default_rng(7).permutation(m.shape[0])
    a = {r["gene"]: r for r in scan_2d(m, T24, gene_names=names)}
    b = {r["gene"]: r for r in scan_2d(m[order], T24, gene_names=[names[i] for i in order])}
    for gene in names:
        assert a[gene]["class_2d"] == b[gene]["class_2d"]
        if not math.isnan(a[gene]["q_value"]):
            assert a[gene]["q_value"] == pytest.approx(b[gene]["q_value"])


def test_cutoffs_are_inclusive_for_lambda_exclusive_for_q():
    res = scan_2d(_matrix()[:1], T24)
    lam, q = res[0]["eigenvalue"], res[0]["q_value"]
    assert scan_2d(_matrix()[:1], T24, lambda_cutoff=lam)[0]["class_2d"] == "persistent_rhythmic"
    assert scan_2d(_matrix()[:1], T24, lambda_cutoff=lam, q_cutoff=q)[0]["class_2d"] == "persistent_only"


def test_timescale_is_in_time_units():
    res = scan_2d(_matrix()[:1], T24)[0]
    assert res["timescale"] == pytest.approx(-2 / math.log(res["eigenvalue"]), abs=1e-4)


def test_random_walk_is_flagged_not_called_an_oscillator():
    rng = np.random.default_rng(5)
    walk = np.cumsum(rng.normal(size=48))
    res = scan_2d(walk[None, :], np.arange(48.0))[0]
    assert res["eigenvalue"] > 0.9
    assert res["root_type"] == "Real"


@pytest.mark.parametrize(
    "times, message",
    [
        (np.arange(23.0), "one entry per column"),
        (np.r_[np.arange(0, 46, 2.0), 47.0], "evenly spaced"),
        (T24[::-1], "strictly increasing"),
        (np.r_[np.nan, T24[1:]], "finite"),
    ],
)
def test_bad_times_are_rejected(times, message):
    with pytest.raises(ValueError, match=message):
        scan_2d(_matrix(), times)


def test_duplicate_gene_names_are_rejected():
    with pytest.raises(ValueError, match="unique"):
        scan_2d(_matrix()[:2], T24, gene_names=["a", "a"])


def test_infinite_values_are_rejected():
    y = np.cos(2 * np.pi * T24 / 24)
    y[3] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        cosinor_test(y, T24)


@pytest.mark.parametrize("transform", [lambda y: y * 1e-9, lambda y: 1e6 + y])
def test_constant_check_does_not_depend_on_units(transform):
    rng = np.random.default_rng(2)
    y = np.cos(2 * np.pi * T24 / 24) + rng.normal(0, 0.5, T24.size)
    assert cosinor_test(transform(y), T24)["p_value"] == pytest.approx(cosinor_test(y, T24)["p_value"], rel=1e-6)


def test_half_period_sampling_is_untestable():
    t = np.arange(0, 96, 12.0)
    y = np.cos(2 * np.pi * t / 24) + np.random.default_rng(4).normal(0, 0.1, t.size)
    assert math.isnan(cosinor_test(y, t)["p_value"])


def test_interior_gap_leaves_persistence_unavailable():
    m = _matrix()[:2].copy()
    m[0, 10] = np.nan
    m[1, [0, 23]] = np.nan
    res = scan_2d(m, T24)
    assert res[0]["class_2d"] == "unclassified" and math.isnan(res[0]["eigenvalue"])
    assert res[1]["class_2d"] != "unclassified" and res[1]["n"] == 22


def test_a_failed_fit_does_not_abort_the_scan(monkeypatch):
    import par2.rhythm as rhythm

    def failing(*args, **kwargs):
        raise np.linalg.LinAlgError("singular")

    monkeypatch.setattr(rhythm, "fit_ar2", failing)
    res = rhythm.scan_2d(_matrix(), T24)
    assert len(res) == 12 and all(r["class_2d"] == "unclassified" for r in res)


def test_axes_are_computed_independently():
    m = _matrix().copy()
    m[0, 10] = np.nan
    res = scan_2d(m, T24)
    assert not math.isnan(res[0]["p_value"]) and math.isnan(res[0]["eigenvalue"])
    p = [r["p_value"] for r in res]
    assert [r["q_value"] for r in res] == pytest.approx(list(_bh_adjust(p)), nan_ok=True)
    t = np.arange(0, 96, 12.0)
    half = scan_2d(np.random.default_rng(5).normal(size=(2, t.size)), t)
    assert all(math.isnan(r["p_value"]) and not math.isnan(r["eigenvalue"]) for r in half)
    assert all(r["class_2d"] == "unclassified" for r in half)


def _ar_noise(n, phi, rng, burn=200):
    e = np.zeros(n + burn)
    z = rng.normal(size=n + burn)
    for i in range(1, n + burn):
        e[i] = phi * e[i - 1] + z[i]
    return e[burn:]


def test_residual_persistence_is_unchanged_by_the_rhythm():
    rng = np.random.default_rng(11)
    t = np.arange(48.0)
    noise = np.array([_ar_noise(48, 0.5, rng) for _ in range(20)])
    wave = 5 * np.cos(2 * np.pi * (t - 3) / 24)
    plain = scan_2d(noise, t)
    rhythmic = scan_2d(noise + wave + 100, t)
    for a, b in zip(plain, rhythmic):
        assert b["residual_eigenvalue"] == pytest.approx(a["residual_eigenvalue"], abs=1e-8)
    raw_gain = np.median([b["eigenvalue"] - a["eigenvalue"] for a, b in zip(plain, rhythmic)])
    assert raw_gain > 0.2


def test_residual_persistence_availability_is_unchanged_by_the_rhythm():
    rng = np.random.default_rng(13)
    t = np.arange(12.0)
    walks = np.cumsum(rng.normal(size=(200, 12)), axis=1)
    plain = scan_2d(walks, t)
    rhythmic = scan_2d(walks + 50 * np.cos(2 * np.pi * t / 24), t)
    for a, b in zip(plain, rhythmic):
        assert math.isnan(a["residual_eigenvalue"]) == math.isnan(b["residual_eigenvalue"])
        if not math.isnan(a["residual_eigenvalue"]):
            assert b["residual_eigenvalue"] == pytest.approx(a["residual_eigenvalue"], abs=1e-8)


def test_residual_persistence_tracks_the_noise_persistence():
    rng = np.random.default_rng(12)
    t = np.arange(480.0)
    wave = 3 * np.cos(2 * np.pi * t / 24)
    for phi in (0.3, 0.8):
        rows = scan_2d(np.array([wave + _ar_noise(480, phi, rng) for _ in range(10)]), t)
        assert np.median([r["residual_eigenvalue"] for r in rows]) == pytest.approx(phi, abs=0.08)


def test_residual_persistence_timescale_uses_time_units():
    rng = np.random.default_rng(13)
    t = np.arange(0, 96.0, 2.0)
    r = scan_2d(np.array([_ar_noise(48, 0.6, rng)]), t)[0]
    assert r["residual_timescale"] == pytest.approx(-2.0 / math.log(r["residual_eigenvalue"]))


def test_residual_persistence_unavailable_cases():
    t = np.arange(24.0)
    gap = np.cos(2 * np.pi * t / 24) + np.random.default_rng(14).normal(0, 0.3, 24)
    gap[10] = np.nan
    short = np.full(24, np.nan)
    short[:7] = np.random.default_rng(15).normal(size=7)
    rows = scan_2d(np.array([gap, short, np.full(24, 2.0), 3 + np.cos(2 * np.pi * t / 24)]), t)
    assert all(math.isnan(r["residual_eigenvalue"]) for r in rows)
    assert all(math.isnan(r["residual_timescale"]) for r in rows)
