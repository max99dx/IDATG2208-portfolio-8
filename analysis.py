"""Compare model accuracies on the same training seeds."""
import argparse
import csv
from collections import defaultdict
from itertools import product
from math import fsum, sqrt
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t


AFFINE = [f"brightness:{x:g}" for x in (-0.4, -0.2, 0.2, 0.4)]
AFFINE += [f"contrast:{x:g}" for x in (0.35, 0.65, 1.35, 1.75)]
GROUPS = {
    "affine": AFFINE,
    "clipped": ["clipped_" + name for name in AFFINE],
    "nonaffine": [f"{kind}:{level}" for kind in ("gamma", "noise", "blur", "jpeg")
                  for level in (1, 2, 3)],
}
PLANNED = [
    ("seqsi", "cnn", "affine"),
    ("seqsi_aug", "seqsi", "nonaffine"),
    ("cnn_aug_std", "seqsi", "clipped"),
    ("seqsi", "bias_free", "affine"),
    ("seqsi", "zero_sum", "affine"),
]


def read_accuracy(path):
    runs = defaultdict(lambda: defaultdict(dict))
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            model = row["dataset"], row["model"]
            seed, condition = int(row["seed"]), row["condition"]
            scores = runs[model][seed]
            if condition in scores:
                raise ValueError(f"Duplicate measurement for {model}, seed {seed}, {condition}.")
            value = float(row["accuracy"])
            if not 0 <= value <= 1:
                raise ValueError(f"Invalid accuracy for {model}, seed {seed}, {condition}.")
            scores[condition] = value
    if not runs:
        raise ValueError(f"No measurements in {path}.")
    return runs


def mean_ci(values):
    """Mean and half-width of a 95% t interval across independent training seeds."""
    n = len(values)
    half_width = t.ppf(0.975, n - 1) * stdev(values) / sqrt(n) if n > 1 else None
    return mean(values), half_width


def sign_flip_p(differences):
    """Exact two-sided p-value under exchangeability within each seed pair."""
    observed = abs(fsum(differences))
    extreme = 0
    for signs in product((-1, 1), repeat=len(differences)):
        permuted = fsum(sign * value for sign, value in zip(signs, differences))
        if abs(permuted) >= observed - 1e-12:
            extreme += 1
    return extreme / 2 ** len(differences)


def holm_adjust(tests):
    ordered = sorted(tests, key=lambda row: row["p"])
    adjusted = 0.0
    for rank, row in enumerate(ordered):
        adjusted = max(adjusted, min(1.0, (len(ordered) - rank) * row["p"]))
        row["holm_p"] = adjusted


def paired_tests(runs):
    tests = []
    skipped = []
    for dataset in sorted({dataset for dataset, _ in runs}):
        for a, b, group in PLANNED:
            if (dataset, a) not in runs or (dataset, b) not in runs:
                skipped.append(f"{dataset}: {a} vs {b}")
                continue
            left, right = runs[dataset, a], runs[dataset, b]
            if left.keys() != right.keys():
                raise ValueError(f"{dataset}: {a} and {b} have different seed sets.")
            seeds = sorted(left)
            differences = []
            for seed in seeds:
                conditions = GROUPS[group]
                missing = set(conditions) - (left[seed].keys() & right[seed].keys())
                if missing:
                    raise ValueError(f"{dataset}, {a} vs {b}, seed {seed}: missing {sorted(missing)}.")
                delta = mean(left[seed][c] - right[seed][c] for c in conditions)
                differences.append(100 * delta)
            estimate, half_width = mean_ci(differences)
            tests.append(dict(dataset=dataset, a=a, b=b, group=group, seeds=seeds,
                              differences=differences, mean=estimate, ci=half_width,
                              p=sign_flip_p(differences)))
    holm_adjust(tests)
    return tests, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=Path("results"),
                        help="Run folder containing metrics.csv (default: results)")
    args = parser.parse_args()
    try:
        tests, skipped = paired_tests(read_accuracy(args.folder / "metrics.csv"))
    except (ValueError, KeyError, OSError) as error:
        parser.exit(1, f"Analysis failed: {error}\n")
    print(f"Accuracy differences in percentage points. Holm family: {len(tests)} tests.")
    print("Dataset | Model A minus model B | Conditions | Seeds | Mean | 95% CI | p | Holm p")
    for row in tests:
        m, h = row["mean"], row["ci"]
        interval = f"[{m - h:.2f}, {m + h:.2f}]" if h is not None else "unavailable (one seed)"
        seeds = ",".join(map(str, row["seeds"]))
        print(f"{row['dataset']} | {row['a']} minus {row['b']} | {row['group']} | {seeds} | "
              f"{m:.2f} | {interval} | {row['p']:.4f} | {row['holm_p']:.4f}")
    if skipped:
        print("Skipped comparisons with absent models:", "; ".join(skipped))


if __name__ == "__main__":
    main()
