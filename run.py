"""Train a CIFAR-10 classifier and evaluate it on held-out images."""

import argparse
import csv
import os
from pathlib import Path

# Required by deterministic CUDA matrix operations on the GPU.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from torch.nn import functional as F

from data import load, stratified_indices
from model import SmallCNN

BATCH = 256
SEED = 42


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


def fit(model, fit_set, val_set, epochs, device):
    train_x, train_y = (part.to(device) for part in fit_set)
    val_x = val_set[0].to(device).float() / 255
    val_y = val_set[1].to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    shuffle = torch.Generator().manual_seed(SEED + 1000)
    best_loss = float("inf")
    best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(train_y), generator=shuffle).to(device)
        for rows in order.split(BATCH):
            batch = train_x[rows].float().div_(255).contiguous(memory_format=torch.channels_last)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(batch), train_y[rows])
            loss.backward()
            optimizer.step()
        schedule.step()
        model.eval()
        val_loss = F.cross_entropy(logits(model, val_x), val_y).item()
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-size", type=int, default=12000)
    parser.add_argument("--val-size", type=int, default=2000)
    parser.add_argument("--test-size", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    if min(args.train_size, args.val_size, args.test_size, args.epochs) < 1:
        parser.error("Use positive subset sizes and at least one epoch.")
    if (args.train_size + args.val_size) % 10 or args.test_size % 10:
        parser.error("Training plus validation size and test size must be multiples of ten.")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(args.device)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    train, val, (test_x, test_y), _ = tensors("cifar10", args.train_size, args.val_size, args.test_size)
    torch.manual_seed(SEED)
    model = SmallCNN(train[0].shape[1]).to(device, memory_format=torch.channels_last)
    fit(model, train, val, args.epochs, device)
    scores = logits(model, test_x.to(device, memory_format=torch.channels_last))
    accuracy = scores.argmax(1).eq(test_y.to(device)).float().mean().item()
    args.out.mkdir(exist_ok=True, parents=True)
    row = {"dataset": "cifar10", "model": "cnn", "seed": SEED, "condition": "clean", "accuracy": accuracy}
    write_rows(args.out / "metrics.csv", [row])
    print(f"Clean test accuracy: {accuracy:.1%}")


if __name__ == "__main__":
    main()
