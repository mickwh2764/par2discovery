"""Simulation check of scan_2d: what each class contains under known truths.

Each scenario is 2,000 simulated series scanned together (so q-values are
Benjamini-Hochberg over 2,000 genes), under two designs: 24 samples 2-hourly
and 48 samples hourly, both over 48 h. Noise is unit-variance Gaussian.

Usage:
    python benchmarks/scan_2d_check.py   # writes benchmarks/results/scan_2d_check.csv
"""

import csv
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from par2 import CLASS_LABELS, scan_2d  # noqa: E402

N = 2000
SEED = 20261130
BURN = 200
DESIGNS = {"24 pts, 2-hourly": 2.0, "48 pts, hourly": 1.0}


def ar_process(rng, phi1, phi2, n):
    x = np.zeros(n + BURN)
    e = rng.normal(size=n + BURN)
    for i in range(2, n + BURN):
        x[i] = phi1 * x[i - 1] + phi2 * x[i - 2] + e[i]
    x = x[BURN:]
    return x / x.std()


def scenarios(dt):
    t = np.arange(0, 48, dt)
    n = t.size
    # Stochastic damped oscillator: 24 h period, 24 h decay time constant.
    r, theta = math.exp(-dt / 24), 2 * math.pi * dt / 24
    phi1_ar1 = 0.7 ** dt  # 0.7 per hour
    return t, {
        "white noise": lambda rng: rng.normal(size=n),
        "AR(1) noise, 0.7 per hour": lambda rng: ar_process(rng, phi1_ar1, 0.0, n),
        "random walk": lambda rng: np.cumsum(rng.normal(size=n)),
        "linear trend + noise": lambda rng: 0.1 * t + rng.normal(size=n),
        "24 h cosine, amplitude 0.5": lambda rng: 0.5 * np.cos(2 * np.pi * (t - rng.uniform(0, 24)) / 24) + rng.normal(size=n),
        "24 h cosine, amplitude 1": lambda rng: np.cos(2 * np.pi * (t - rng.uniform(0, 24)) / 24) + rng.normal(size=n),
        "damped 24 h oscillator": lambda rng: ar_process(rng, 2 * r * math.cos(theta), -r * r, n),
    }


def main():
    rng = np.random.default_rng(SEED)
    rows = []
    for design, dt in DESIGNS.items():
        t, scen = scenarios(dt)
        for name, draw in scen.items():
            m = np.vstack([draw(rng) for _ in range(N)])
            res = scan_2d(m, t)
            counts = {c: 0 for c in CLASS_LABELS}
            for r in res:
                counts[r["class_2d"]] += 1
            raw = np.mean([r["p_value"] < 0.05 for r in res])
            rows.append({"design": design, "scenario": name, "raw_p_below_0.05": round(100 * float(raw), 1),
                         **{c: round(100 * counts[c] / N, 1) for c in CLASS_LABELS}})
            print(design, "|", name, "|", rows[-1])
    out = os.path.join(os.path.dirname(__file__), "results", "scan_2d_check.csv")
    with open(out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
