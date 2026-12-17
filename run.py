"""Train image classifiers on CIFAR-10 and Fashion-MNIST and evaluate them on held-out images."""

import argparse
import csv
import json
import os
import platform
import time
from pathlib import Path

# Required by deterministic CUDA matrix operations on the GPU.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torchvision
from torch.nn import functional as F

from data import jpeg_conditions, load, stratified_indices, test_conditions
from model import MODEL_NAMES, SmallCNN

BATCH = 256
SEEDS = (42, 43, 44, 45, 46)
LIGHTING = ("brightness:0.4", "local:3")


def set_seed(seed):
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def tensors(dataset, n_train, n_val, n_test):
    """Split a jointly balanced training pool and select a separate test set."""
    if n_train < 0 or n_val < 0:
        raise ValueError("Training and validation sizes must be nonnegative.")
    images, labels = load(dataset, train=True)
    rows = stratified_indices(labels, n_train + n_val, 2208)
    fit, val = rows[:n_train], rows[n_train:]

    test_images, test_labels = load(dataset, train=False)
    test = stratified_indices(test_labels, n_test, 2026)
    return (
        (images[fit], labels[fit]),
        (images[val], labels[val]),
        (test_images[test].float() / 255, test_labels[test]),
        test,
    )


@torch.inference_mode()
def logits(model, images):
    return torch.cat([model(batch) for batch in images.split(BATCH)])


def metrics(scores, labels):
    """Measure accuracy, mean top-class confidence and 15-bin calibration error."""
    confidence, predicted = scores.softmax(dim=1).max(dim=1)
    correct = predicted.eq(labels).float()
    bins = (confidence * 15).long().clamp(max=14)
    # The sum within a bin includes its sample count as a weight.
    gap = correct - confidence
    errors = torch.stack([gap[bins == i].sum().abs() for i in range(15)])
    return {
        "accuracy": correct.mean().item(),
        "confidence": confidence.mean().item(),
        "ece": (errors.sum() / labels.numel()).item(),
    }


def prediction_changes(predictions, labels):
    """Compare the top class of each image with its original prediction."""
    clean = predictions["clean"]
    correct = clean.eq(labels)
    for condition in LIGHTING:
        shifted = predictions[condition]
        changed = clean.ne(shifted)
        count = changed.sum().item()
        yield {
            "condition": condition,
            "n": len(labels),
            "changed": count,
            "change_rate": count / len(labels),
            "correct_to_wrong": (changed & correct).sum().item(),
            "wrong_to_correct": (changed & shifted.eq(labels)).sum().item(),
            "wrong_to_other_wrong": (changed & ~correct & shifted.ne(labels)).sum().item(),
        }


def invariance_checks(model, images):
    """Compare f(a*x+b) with a*f(x) before rounding or clipping the pixels."""
    images = images[:512]
    original = logits(model, images)
    rows = []
    for scale, shift in ((1.0, 0.3), (0.6, 0.0), (1.7, -0.23)):
        changed = logits(model, scale * images + shift)
        same_label = changed.argmax(1).eq(original.argmax(1))
        unit_error = (F.normalize(changed, dim=1) - F.normalize(original, dim=1)).abs()
        rows.append({
            "scale": scale, "shift": shift,
            "max_logit_error": (changed - scale * original).abs().max().item(),
            "max_unit_error": unit_error.max().item(),
            "agreement": same_label.float().mean().item(),
        })
    return rows


def fit(model, fit_set, val_set, epochs, device, seed=SEEDS[0], history=None):
    train_x, train_y = (part.to(device) for part in fit_set)
    val_x = val_set[0].to(device).float() / 255
    val_y = val_set[1].to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    shuffle = torch.Generator().manual_seed(seed + 1000)
    best_loss = float("inf")
    best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(train_y), generator=shuffle).to(device)
        train_loss = torch.zeros((), device=device)
        for rows in order.split(BATCH):
            batch = train_x[rows].float().div_(255).contiguous(memory_format=torch.channels_last)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(batch), train_y[rows])
            loss.backward()
            optimizer.step()
            train_loss += loss.detach() * len(rows)
        schedule.step()
        model.eval()
        scores = logits(model, val_x)
        val_loss = F.cross_entropy(scores, val_y).item()
        if history is not None:
            val_accuracy = scores.argmax(1).eq(val_y).float().mean().item()
            history.append([train_loss.item() / len(train_y), val_loss, val_accuracy])
        print(f"Epoch {epoch}/{epochs}: validation loss {val_loss:.4f}", flush=True)
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if best_state is None:
        raise RuntimeError("Training did not produce finite validation loss.")
    model.load_state_dict(best_state)
    return model.eval()


def write_rows(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def write_json(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temp.replace(path)


def run_dataset(dataset, args, device, settings):
    folder = args.out / dataset
    folder.mkdir(parents=True, exist_ok=True)
    train, val, (test_x, test_y), indices = tensors(dataset, args.train_size, args.val_size, args.test_size)
    conditions = test_conditions(test_x)
    conditions.update(jpeg_conditions(dataset, test_x, test_y, indices, args.local_jpeg))
    conditions = {
        name: images.to(device, memory_format=torch.channels_last)
        for name, images in conditions.items()
    }
    test_y = test_y.to(device)
    measurements, checks, timings, changes = [], [], [], []
    for name in args.models:
        for seed in args.seeds:
            set_seed(seed)
            model = SmallCNN(train[0].shape[1], name).to(device, memory_format=torch.channels_last)
            history = []
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            fit(model, train, val, args.epochs, device, seed, history)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            seconds = time.perf_counter() - started
            best_epoch = min(range(len(history)), key=lambda epoch: history[epoch][1]) + 1
            run_id = {"dataset": dataset, "model": name, "seed": seed}
            timing = {"seconds": seconds, "best_epoch": best_epoch,
                      "parameters": sum(p.numel() for p in model.parameters())}
            timings.append({**run_id, **timing})
            # fit restores the weights with the lowest validation loss.
            weights = folder / f"{name}_{seed}.pt"
            temp = weights.with_suffix(".pt.tmp")
            torch.save(model.state_dict(), temp)
            temp.replace(weights)
            write_json(weights.with_suffix(".json"), {"settings": settings, "model": name,
                       "seed": seed, "history": history, **timing})
            checks.extend({**run_id, **row} for row in invariance_checks(model, conditions["clean"]))
            predictions = {}
            for condition, images in conditions.items():
                scores = logits(model, images)
                if condition in ("clean", *LIGHTING):
                    predictions[condition] = scores.argmax(dim=1)
                result = metrics(scores, test_y)
                measurements.append({**run_id, "condition": condition, **result})
                if condition == "clean":
                    print(f"{dataset} {name} seed {seed} clean test accuracy: {result['accuracy']:.1%}")
            changes.extend({**run_id, **row} for row in prediction_changes(predictions, test_y))
    return measurements, checks, timings, changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-size", type=int, default=12000)
    parser.add_argument("--val-size", type=int, default=2000)
    parser.add_argument("--test-size", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--datasets", nargs="+", choices=["cifar10", "fashion"], default=["cifar10", "fashion"])
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=MODEL_NAMES)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--local-jpeg", action="store_true", help="Encode CIFAR images locally for a quick test")
    parser.add_argument("--no-report", action="store_true", help="Skip summaries, graphs and image examples")
    args = parser.parse_args()
    default_grid = (args.train_size == 12000 and args.val_size == 2000 and args.test_size == 2000
                    and args.epochs == 8 and tuple(args.seeds) == SEEDS
                    and tuple(args.models) == tuple(MODEL_NAMES)
                    and args.datasets == ["cifar10", "fashion"] and not args.local_jpeg)
    if not default_grid and args.out.resolve() == Path(__file__).resolve().parent / "results":
        parser.error("Use a separate --out folder for a modified run.")
    for option in ("datasets", "models", "seeds"):
        values = getattr(args, option)
        if len(set(values)) != len(values):
            parser.error(f"Give each --{option} value only once.")
    if min(args.train_size, args.val_size, args.test_size, args.epochs) < 1:
        parser.error("Use positive subset sizes and at least one epoch.")
    if (args.train_size + args.val_size) % 10 or args.test_size % 10:
        parser.error("Training plus validation size and test size must be multiples of ten.")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(args.device)
    torch.set_num_threads(4)
    settings = {"train_size": args.train_size, "val_size": args.val_size, "test_size": args.test_size,
                "epochs": args.epochs, "torch": torch.__version__, "device": str(device),
                "local_jpeg": args.local_jpeg, "protocol": 1}
    environment = {"settings": settings, "seeds": list(args.seeds), "models": list(args.models),
                   "datasets": args.datasets, "python": platform.python_version(),
                   "torchvision": torchvision.__version__, "cuda": torch.version.cuda,
                   "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"}
    measurements, checks, timings, changes = [], [], [], []
    for dataset in args.datasets:
        dataset_metrics, dataset_checks, dataset_timings, dataset_changes = run_dataset(
            dataset, args, device, settings)
        measurements.extend(dataset_metrics)
        checks.extend(dataset_checks)
        timings.extend(dataset_timings)
        changes.extend(dataset_changes)
    write_rows(args.out / "metrics.csv", measurements)
    write_rows(args.out / "prediction_changes.csv", changes)
    write_rows(args.out / "invariance.csv", checks)
    write_rows(args.out / "compute.csv", timings)
    write_json(args.out / "environment.json", environment)

    if default_grid and not args.no_report:
        from analysis import summarize, write_demo
        summarize(args.out)
        write_demo(args.out)


if __name__ == "__main__":
    main()
