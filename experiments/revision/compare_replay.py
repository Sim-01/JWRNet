"""Numerical checks against the stored reference CSVs."""
import csv
import math


def compare_csv(actual, reference, *, rtol=1e-5, atol=1e-6):
    with actual.open(newline="") as f:
        observed = list(csv.DictReader(f))
    with reference.open(newline="") as f:
        expected = list(csv.DictReader(f))
    if len(observed) != len(expected):
        raise ValueError(f"{reference.name}: {len(observed)} rows, expected {len(expected)}")
    max_delta = 0.0
    for idx, (ref, obs) in enumerate(zip(expected, observed), start=1):
        if ref.keys() != obs.keys():
            raise ValueError(f"{reference.name}: unexpected columns")
        for key, val in ref.items():
            try:
                a, b = float(val), float(obs[key])
            except ValueError:
                if val != obs[key]:
                    raise ValueError(f"{reference.name} row {idx} {key}: {obs[key]!r} vs {val!r}")
            else:
                delta = abs(a - b)
                max_delta = max(max_delta, delta)
                if not math.isclose(a, b, rel_tol=rtol, abs_tol=atol):
                    raise ValueError(f"{reference.name} row {idx} {key}: {b:.10g} vs {a:.10g}")
    print(f"{reference.name}: {len(expected)} rows verified (max absolute difference {max_delta:.3g})")
