"""Compare paired runs and draw the four experiment figures."""
import argparse
import csv
import json
from collections import defaultdict
from itertools import product
from math import fsum, sqrt
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from scipy.stats import t


DATASETS = {"cifar10": "CIFAR-10", "fashion": "Fashion-MNIST"}
MODELS = {
    "cnn": "Standard CNN", "seqsi": "SEqSI", "cnn_deep": "Deep CNN",
    "seqsi_deep": "Deep SEqSI", "cnn_bn": "CNN + BN", "seqsi_bn": "SEqSI + BN",
    "cnn_aug": "CNN + aug.", "cnn_std": "CNN + std.",
    "cnn_aug_std": "CNN + aug. + std.", "seqsi_aug": "SEqSI + aug.",
    "bias_free": "Bias-free only", "zero_sum": "Zero-sum only",
}
COLORS = dict(zip(MODELS, plt.cm.tab20.colors[::2] + plt.cm.tab20.colors[1::2]))
COMPARE = ("cnn", "seqsi", "cnn_aug", "cnn_std", "cnn_aug_std", "seqsi_aug")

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


def print_pairs(tests, skipped):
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


def write_figure_collection(out, figures):
    target = out / "figures.pdf"
    scratch = out / "figures.tmp.pdf"
    try:
        with PdfPages(scratch) as pdf:
            for fig in figures:
                pdf.savefig(fig)
                plt.close(fig)
        scratch.replace(target)
    finally:
        scratch.unlink(missing_ok=True)


def write_full_results(out, metadata, tests):
    datasets, names = metadata["datasets"], metadata["models"]
    seeds = sorted(metadata["seeds"])
    measures = ("accuracy", "confidence", "ece")
    metrics = {}
    with (out / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = row["dataset"], row["model"], int(row["seed"]), row["condition"]
            scores = {name: float(row[name]) for name in measures}
            if any(not 0 <= score <= 1 for score in scores.values()):
                raise ValueError(f"Invalid measurement at {key}.")
            metrics[key] = scores  # Duplicate keys were checked during paired analysis.

    conditions = {"clean", *AFFINE, *GROUPS["clipped"], *GROUPS["nonaffine"],
                  "local:1", "local:2", "local:3", "paper_shift", "paper_scale_low",
                  "paper_scale_high", "paper_affine"}
    if metrics.keys() != set(product(datasets, names, seeds, conditions)):
        raise ValueError("The full analysis expects all 36 conditions for each model and seed.")

    def values(ds, model, conditions, metric="accuracy"):
        return np.array([100 * np.mean([metrics[ds, model, seed, c][metric] for c in conditions])
                         for seed in seeds])

    def series(ax, ds, model, conditions, positions, metric="accuracy"):
        estimates = np.array([mean_ci(values(ds, model, [c], metric)) for c in conditions])
        m, ci = estimates.T
        ax.plot(positions, m, marker="o", ms=3, lw=1.25, color=COLORS[model], label=MODELS[model])
        ax.fill_between(positions, m - ci, m + ci, color=COLORS[model], alpha=0.12)

    condition_names = list(dict.fromkeys(key[3] for key in metrics))
    with (out / "condition_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "model", "condition", "measure", "mean_pct", "ci95_half_width"])
        for ds, name, condition, measure in product(
                datasets, names, condition_names, ("accuracy", "confidence", "ece")):
            estimate = mean_ci(values(ds, name, [condition], measure))
            writer.writerow([ds, name, condition, measure, *estimate])

    groups = {"clean": ["clean"], "affine": AFFINE, "clipped": ["clipped_"+c for c in AFFINE],
              "nonaffine": GROUPS["nonaffine"], "local": ["local:3"]}
    summary = {}
    for ds in datasets:
        summary[ds] = {name: {group: dict(zip(("mean", "ci"), mean_ci(values(ds, name, conditions))))
                              for group, conditions in groups.items()} for name in names}
    # Seed order is given by the sorted seed list in environment.json.
    fields = ("dataset", "a", "b", "group", "mean", "ci", "p", "differences", "holm_p")
    saved_tests = [{field: row[field] for field in fields} for row in tests]
    (out / "summary.json").write_text(
        json.dumps({"accuracy": summary, "tests": saved_tests}, indent=2),
        encoding="utf-8",
    )

    published = [
        ("Clean", "clean", 91.7, 91.2),
        ("Shift", "paper_shift", 51.1, 91.2),
        ("Scale below 1", "paper_scale_low", 68.0, 91.2),
        ("Scale above 1", "paper_scale_high", 91.0, 91.2),
        ("Scale and shift", "paper_affine", 64.1, 91.2),
    ]
    rows = []
    if "cifar10" in datasets and {"cnn", "seqsi"} <= set(names):
        for label, condition, published_cnn, published_seqsi in published:
            cnn_mean, cnn_ci = mean_ci(values("cifar10", "cnn", [condition]))
            seqsi_mean, seqsi_ci = mean_ci(values("cifar10", "seqsi", [condition]))
            rows.append((
                label, condition, published_cnn, published_seqsi,
                cnn_mean, cnn_ci, seqsi_mean, seqsi_ci,
            ))
    with (out / "paper_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow((
            "setting", "condition", "paper_cnn", "paper_seqsi",
            "small_cnn_mean_pct", "small_cnn_ci95_half_width",
            "small_seqsi_mean_pct", "small_seqsi_ci95_half_width",
        ))
        writer.writerows(rows)

    figures = []
    fig, axes = plt.subplots(len(datasets), 2, figsize=(7.0, 2.3 * len(datasets)), squeeze=False,
                            layout="constrained")
    for ds, (left, right) in zip(datasets, axes):
        for name in COMPARE:
            if name in names:
                series(left, ds, name, ["brightness:-0.4","brightness:-0.2","clean",
                                         "brightness:0.2","brightness:0.4"], [-.4,-.2,0,.2,.4])
                series(right, ds, name, ["contrast:0.35","contrast:0.65","clean",
                                          "contrast:1.35","contrast:1.75"], [.35,.65,1,1.35,1.75])
        left.set(xlabel="Brightness offset", ylabel=f"{DATASETS[ds]} accuracy (%)")
        right.set(xlabel="Contrast multiplier", ylabel="Accuracy (%)")
        left.grid(alpha=.2)
        right.grid(alpha=.2)
    axes[0,1].legend(fontsize=6, ncol=2)
    figures.append(fig)

    fig, axes = plt.subplots(len(datasets), 4, figsize=(8.1, 2.35*len(datasets)), squeeze=False,
                            layout="constrained")
    for ds, row in zip(datasets, axes):
        for ax, kind in zip(row, ("gamma", "noise", "blur", "jpeg")):
            for name in COMPARE:
                if name in names:
                    series(ax, ds, name, ["clean", *[f"{kind}:{k}" for k in (1,2,3)]], range(4))
            ax.set(title=kind.upper() if kind=="jpeg" else kind.capitalize(), xticks=range(4),
                   xlabel="Level")
            ax.grid(alpha=.2)
        row[0].set_ylabel(f"{DATASETS[ds]}\nAccuracy (%)")
    axes[0,-1].legend(fontsize=5.8)
    figures.append(fig)

    fig, axes = plt.subplots(len(datasets), 3, figsize=(7.5, 2.25*len(datasets)), squeeze=False,
                            layout="constrained")
    conditions = ["contrast:0.35", "contrast:0.65", "clean", "contrast:1.35", "contrast:1.75"]
    for ds, row in zip(datasets, axes):
        for ax, metric, label in zip(row, ("accuracy", "confidence", "ece"),
                                    ("Accuracy", "Confidence", "ECE")):
            for name in ("cnn", "seqsi", "cnn_std", "seqsi_bn"):
                if name in names:
                    series(ax, ds, name, conditions, (.35, .65, 1, 1.35, 1.75), metric)
            ax.set(title=f"{label} (%)", xlabel="Contrast multiplier")
            ax.grid(alpha=.2)
        row[0].set_ylabel(DATASETS[ds])
    axes[0, 2].legend(fontsize=6)
    figures.append(fig)

    fig, axes = plt.subplots(1, len(datasets), figsize=(7, 2.5), squeeze=False, layout="constrained")
    for ds, ax in zip(datasets, axes[0]):
        for name in ("cnn", "seqsi", "cnn_std"):
            if name not in names:
                continue
            for prefix, marker, strength in (("brightness", "o", [-.4,-.2,0,.2,.4]),
                                              ("local", "s", [0,.10,.25,.4])):
                keys = [("clean" if b == 0 else f"brightness:{b:g}") if prefix=="brightness"
                        else ("clean" if i==0 else f"local:{i}") for i,b in enumerate(strength)]
                stat = np.array([mean_ci(values(ds, name, [k])) for k in keys])
                ax.errorbar(strength, stat[:,0], yerr=stat[:,1], marker=marker, ms=3, lw=1,
                            label=f"{MODELS[name]} {prefix}", color=COLORS[name],
                            linestyle="-" if prefix == "brightness" else "--")
        ax.set(title=DATASETS[ds], xlabel="Additive shift", ylabel="Accuracy (%)")
        ax.grid(alpha=.2)
    axes[0,-1].legend(fontsize=5.5, ncol=2)
    figures.append(fig)
    write_figure_collection(out, figures)

def summarize(out):
    """Print paired tests for any run and rebuild the figures for a complete run."""
    out = Path(out)
    runs = read_accuracy(out / "metrics.csv")
    tests, skipped = paired_tests(runs)
    print_pairs(tests, skipped)
    environment = out / "environment.json"
    if not environment.is_file():
        return
    metadata = json.loads(environment.read_text(encoding="utf-8"))
    if (set(metadata["datasets"]) == set(DATASETS) and set(metadata["models"]) == set(MODELS)
            and len(set(metadata["seeds"])) >= 2):
        with plt.rc_context({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False}):
            write_full_results(out, metadata, tests)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=Path("results"),
                        help="Run folder containing metrics.csv (default: results)")
    args = parser.parse_args()
    try:
        summarize(args.folder)
    except (ValueError, KeyError, OSError) as error:
        parser.exit(1, f"Analysis failed: {error}\n")


if __name__ == "__main__":
    main()
