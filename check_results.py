"""Check the published full-run tables and, optionally, local training checkpoints."""
import argparse
import csv
import json
import math
from collections import Counter
from itertools import product
from pathlib import Path

from model import MODEL_NAMES


DATASETS = ("cifar10", "fashion")
SEEDS = (42, 43, 44, 45, 46)
AFFINE = [f"brightness:{b:g}" for b in (-0.4, -0.2, 0.2, 0.4)]
AFFINE += [f"contrast:{a:g}" for a in (0.35, 0.65, 1.35, 1.75)]
PAPER = ["paper_shift", "paper_scale_low", "paper_scale_high", "paper_affine"]
CONDITIONS = ["clean", *AFFINE, *["clipped_" + c for c in AFFINE], *PAPER]
CONDITIONS += [f"{kind}:{level}" for kind in ("local", "gamma", "noise", "blur", "jpeg")
               for level in (1, 2, 3)]
TRANSFORMS = ((1.0, 0.3), (0.6, 0.0), (1.7, -0.23))
SEQSI = ("seqsi", "seqsi_deep", "seqsi_aug")


def checked_table(path, key, expected):
    rows = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            index = key(row)
            if index in rows:
                raise ValueError(f"{path.name}: duplicate {index}")
            rows[index] = row
    if rows.keys() != expected:
        raise ValueError(f"{path.name}: missing {len(expected - rows.keys())} rows, "
                         f"unexpected {len(rows.keys() - expected)} rows")
    return rows


def run_key(row):
    return row["dataset"], row["model"], int(row["seed"])


def invariant(name, scale, shift):
    return (name in SEQSI or (name == "zero_sum" and scale == 1.0)
            or (name == "bias_free" and shift == 0.0))


def check_prediction_changes(out, runs, scores, size):
    conditions = ("brightness:0.4", "local:3")
    changes = checked_table(out / "prediction_changes.csv",
                            lambda r: (*run_key(r), r["condition"]),
                            {(*run, c) for run in runs for c in conditions})
    for key, row in changes.items():
        changed = int(row["changed"])
        lost = int(row["correct_to_wrong"])
        gained = int(row["wrong_to_correct"])
        other = int(row["wrong_to_other_wrong"])
        clean = round(size * float(scores[(*key[:3], "clean")]["accuracy"]))
        shifted = round(size * float(scores[key]["accuracy"]))
        if (int(row["n"]) != size or min(lost, gained, other) < 0
                or changed != lost + gained + other or lost > clean
                or gained + other > size - clean or clean - lost + gained != shifted
                or not math.isclose(float(row["change_rate"]), changed / size)):
            raise ValueError(f"Inconsistent prediction changes at {key}")
        if key[1] in SEQSI and key[3] == "brightness:0.4" and changed > 1:
            raise ValueError(f"Unexpected class changes under global lighting at {key}")
    return len(changes)


def check_tables(out):
    setup = json.loads((out / "environment.json").read_text(encoding="utf-8"))
    for field, expected in (("datasets", DATASETS), ("models", MODEL_NAMES), ("seeds", SEEDS)):
        if sorted(setup[field]) != sorted(expected):
            raise ValueError(f"Unexpected {field} in environment.json")
    settings = setup["settings"]
    expected = {"train_size": 12000, "val_size": 2000, "test_size": 2000, "epochs": 8,
                "local_jpeg": False}
    if any(settings[k] != v for k, v in expected.items()):
        raise ValueError("Expected the full split, eight epochs and official CIFAR JPEG images")
    runs = set(product(DATASETS, MODEL_NAMES, SEEDS))
    scores = checked_table(out / "metrics.csv", lambda r: (*run_key(r), r["condition"]),
                           {(*run, c) for run in runs for c in CONDITIONS})
    for key, row in scores.items():
        if not all(0 <= float(row[m]) <= 1 for m in ("accuracy", "confidence", "ece")):
            raise ValueError(f"Invalid metric at {key}")
    for dataset, name, seed in product(DATASETS, SEQSI, SEEDS):
        clean = float(scores[dataset, name, seed, "clean"]["accuracy"])
        for c in AFFINE + PAPER:
            shifted = float(scores[dataset, name, seed, c]["accuracy"])
            if abs(clean - shifted) > 1 / settings["test_size"] + 1e-7:
                raise ValueError(f"SEqSI accuracy changed for {dataset}, {name}, {seed}, {c}")

    checks = checked_table(out / "invariance.csv",
                           lambda r: (*run_key(r), float(r["scale"]), float(r["shift"])),
                           {(*run, a, b) for run in runs for a, b in TRANSFORMS})
    for key, row in checks.items():
        errors = [float(row[m]) for m in ("max_logit_error", "max_unit_error")]
        agreement = float(row["agreement"])
        if not (0 <= agreement <= 1 and all(math.isfinite(x) and x >= 0 for x in errors)):
            raise ValueError(f"Invalid invariance result at {key}")
        _, name, _, a, b = key
        if invariant(name, a, b) and (max(errors) > 1e-4 or agreement < 511 / 512):
            raise ValueError(f"Expected numerical invariance at {key}")

    fits = checked_table(out / "compute.csv", run_key, runs)
    for key, row in fits.items():
        seconds = float(row["seconds"])
        if not (math.isfinite(seconds) and seconds > 0 and int(row["parameters"]) > 0
                and 1 <= int(row["best_epoch"]) <= settings["epochs"]):
            raise ValueError(f"Invalid training record at {key}")
    size = settings["test_size"]
    n_changes = check_prediction_changes(out, runs, scores, size)
    manifest = checked_table(out / "test_images.csv", lambda r: (r["dataset"], int(r["subset_position"])),
                             set(product(DATASETS, range(size))))
    for dataset in DATASETS:
        rows = [manifest[dataset, i] for i in range(size)]
        indices = {int(r["test_index"]) for r in rows}
        counts = Counter(int(r["class_id"]) for r in rows)
        if (len(indices) != size or min(indices) < 0 or max(indices) >= 10000
                or counts != {i: size // 10 for i in range(10)}):
            raise ValueError(f"Invalid test indices or class balance for {dataset}")
    print(f"Checked {len(scores):,} metric rows, {len(checks)} invariance rows, "
          f"{n_changes} prediction change rows, "
          f"{len(fits)} fits and {len(manifest):,} test image indices.")
    return settings, fits, manifest


def check_weights(out, settings, fits, manifest):
    import torch
    from data import load, stratified_indices
    from model import SmallCNN
    from run import invariance_checks

    for (dataset, name, seed), row in fits.items():
        meta = json.loads((out / dataset / f"{name}_{seed}.json").read_text(encoding="utf-8"))
        history = meta["history"]
        if len(history) != settings["epochs"] or not all(math.isfinite(v) for epoch in history for v in epoch):
            raise ValueError(f"Invalid training history for {dataset}, {name}, {seed}")
        best = min(range(len(history)), key=lambda i: history[i][1]) + 1
        if not (meta["settings"] == settings and meta["seed"] == seed and meta["model"] == name
                and best == meta["best_epoch"] == int(row["best_epoch"])):
            raise ValueError(f"Training metadata differs for {dataset}, {name}, {seed}")
    torch.set_num_threads(4)
    for dataset in DATASETS:
        images, labels = load(dataset, train=False)
        indices = stratified_indices(labels, settings["test_size"], 2026)
        if labels[indices].bincount().tolist() != [settings["test_size"] // 10] * 10:
            raise ValueError(f"Test split is unbalanced for {dataset}")
        for position, index in enumerate(indices.tolist()):
            row = manifest[dataset, position]
            if (int(row["test_index"]), int(row["class_id"])) != (index, int(labels[index])):
                raise ValueError(f"Test manifest disagrees with {dataset} at position {position}")
        images = images[indices[:512]].double() / 255
        for name in (*SEQSI, "zero_sum", "bias_free"):
            model = SmallCNN(images.shape[1], name).double().eval()
            model.load_state_dict(torch.load(out / dataset / f"{name}_42.pt", map_location="cpu",
                                             weights_only=True))
            for row in invariance_checks(model, images):
                if invariant(name, row["scale"], row["shift"]):
                    if row["agreement"] != 1 or not row["max_logit_error"] < 1e-9:
                        raise ValueError(f"Float64 invariance failed for {dataset}, {name}: {row}")
        print(f"{dataset}: balanced split and five seed-42 checkpoint checks passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--with-weights", action="store_true",
                        help="Also check local training histories and reload seed-42 model weights.")
    args = parser.parse_args()
    try:
        settings, fits, manifest = check_tables(args.folder)
        if args.with_weights:
            check_weights(args.folder, settings, fits, manifest)
    except (ValueError, OSError, KeyError) as err:
        parser.exit(1, f"Result check failed: {err}\n")


if __name__ == "__main__":
    main()
