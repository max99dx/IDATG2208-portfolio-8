"""Load CIFAR-10 or Fashion-MNIST and sample an equal number from each class."""

from hashlib import file_digest
from io import BytesIO
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image
import torch
from torchvision import datasets
from torchvision.transforms.functional import gaussian_blur

DATA = Path(__file__).resolve().parent / "data"


CIFAR_C_URL = "https://zenodo.org/records/2535967/files/CIFAR-10-C.tar?download=1"
CIFAR_C_HASHES = {
    "jpeg_compression.npy": "60bd735b9bba513df1f22adc460942de6ef03f9e5870340464db1fc7e6331d51",
    "labels.npy": "e6d972b1238665d8ef54aae5affe8e292dda1eb88a6840bf0f5988cdb649da7b",
}


def _sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _fetch_range(start, size):
    end = start + size - 1
    request = Request(f"{CIFAR_C_URL}&offset={start}", headers={"Range": f"bytes={start}-{end}"})
    response = urlopen(request, timeout=60)
    if response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {start}-{end}/"):
        response.close()
        raise RuntimeError(f"The archive server did not return bytes {start} through {end}.")
    return response


def fetch_cifar_c(data):
    """Cache the two verified NumPy files without downloading the whole archive."""
    folder = data / "CIFAR-10-C"
    folder.mkdir(parents=True, exist_ok=True)
    pending = {f"CIFAR-10-C/{name}": name for name, digest in CIFAR_C_HASHES.items()
               if not (folder / name).is_file() or _sha256(folder / name) != digest}
    offset = 0
    while pending:
        with _fetch_range(offset, 512) as response:
            member = tarfile.TarInfo.frombuf(response.read(), "utf-8", "strict")
        if member.name in pending:
            name = pending.pop(member.name)
            if not member.isfile() or member.size <= 0:
                raise ValueError(f"Expected a regular file for {name}.")
            with TemporaryDirectory(dir=folder) as temp:
                path = Path(temp) / name
                with _fetch_range(offset + 512, member.size) as response, path.open("wb") as out:
                    shutil.copyfileobj(response, out, length=1024 * 1024)
                if path.stat().st_size != member.size or _sha256(path) != CIFAR_C_HASHES[name]:
                    raise ValueError(f"Invalid CIFAR-10-C download for {name}.")
                path.replace(folder / name)
        offset += 512 + ((member.size + 511) // 512) * 512


def cifar_c(indices, labels):
    """Read the selected official CIFAR-10-C JPEG images at severities 1, 3 and 5."""
    fetch_cifar_c(DATA)
    folder = DATA / "CIFAR-10-C"
    images = np.load(folder / "jpeg_compression.npy", mmap_mode="r")
    targets = np.load(folder / "labels.npy", mmap_mode="r")
    clean_rows = indices.cpu().numpy()
    clean_labels = labels.cpu().numpy()
    if np.any((clean_rows < 0) | (clean_rows >= 10000)):
        raise ValueError("Expected indices from the 10,000 clean CIFAR-10 test images.")
    for severity in (1, 3, 5):
        rows = clean_rows + (severity - 1) * 10000
        if not np.array_equal(targets[rows], clean_labels):
            raise ValueError(f"CIFAR-10-C labels differ from the clean labels at severity {severity}.")
        yield torch.from_numpy(images[rows]).permute(0, 3, 1, 2).float() / 255


def reencode_jpeg(x, quality):
    """Compress and decode a batch of clean RGB or grayscale images with Pillow."""
    images = x.mul(255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    outputs = []
    for image in images:
        pixels = image[:, :, 0] if image.shape[2] == 1 else image
        with BytesIO() as buffer:
            Image.fromarray(pixels).save(buffer, format="JPEG", quality=quality)
            buffer.seek(0)
            with Image.open(buffer) as decoded:
                outputs.append(np.array(decoded))
    pixels = torch.from_numpy(np.stack(outputs))
    return (pixels.unsqueeze(1) if pixels.ndim == 3 else pixels.permute(0, 3, 1, 2)).float() / 255


def jpeg_conditions(dataset, x, labels, indices, local_jpeg=False):
    if dataset == "cifar10" and not local_jpeg:
        batches = cifar_c(indices, labels)
    else:
        batches = (reencode_jpeg(x, quality) for quality in (65, 30, 10))
    return {f"jpeg:{level}": pixels for level, pixels in enumerate(batches, start=1)}


def load(dataset, train):
    """Return images in channel-first order and their integer labels."""
    if dataset == "cifar10":
        split = datasets.CIFAR10(str(DATA), train=train, download=True)
        pixels = torch.as_tensor(split.data).permute(0, 3, 1, 2)
    elif dataset == "fashion":
        split = datasets.FashionMNIST(str(DATA), train=train, download=True)
        pixels = torch.as_tensor(split.data).unsqueeze(1)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")
    return pixels.contiguous(), torch.as_tensor(split.targets, dtype=torch.long)


def stratified_indices(y, total, seed):
    if total < 0 or total % 10:
        raise ValueError("The subset size must be a nonnegative multiple of 10.")
    per_class = total // 10
    rng = torch.Generator().manual_seed(seed)
    groups = []
    for label in range(10):
        rows = torch.where(y == label)[0]
        if len(rows) < per_class:
            raise ValueError(f"Class {label} has only {len(rows)} images.")
        order = torch.randperm(len(rows), generator=rng)
        groups.append(rows[order[:per_class]])
    merged = torch.cat(groups)
    return merged[torch.randperm(len(merged), generator=rng)]


def test_conditions(x):
    """Apply each test condition to the same original images in the same order."""
    conditions = {"clean": x}
    for factor in (0.35, 0.65, 1.35, 1.75):
        name = f"contrast:{factor:g}"
        adjusted = factor * (x - 0.5) + 0.5
        conditions[name] = adjusted
        conditions[f"clipped_{name}"] = adjusted.clamp(0, 1)
    for offset in (-0.4, -0.2, 0.2, 0.4):
        name = f"brightness:{offset:g}"
        adjusted = x + offset
        conditions[name] = adjusted
        conditions[f"clipped_{name}"] = adjusted.clamp(0, 1)
    # The paper samples one lighting change per image, shared across all pixels.
    generator = torch.Generator().manual_seed(2027)
    shape = (len(x), 1, 1, 1)

    def draw():
        return torch.rand(shape, generator=generator, dtype=x.dtype).to(x.device)

    conditions["paper_shift"] = x + (4 * draw() - 2)
    conditions["paper_scale_low"] = draw() * x
    conditions["paper_scale_high"] = (1 + 3 * draw()) * x
    conditions["paper_affine"] = (4 * draw()) * x + (4 * draw() - 2)
    # Reuse one noise pattern so that only its strength changes between levels.
    noise = torch.randn(x.shape, dtype=x.dtype, generator=torch.Generator().manual_seed(280)).to(x.device)
    levels = ((0.75, 0.04, 0.5), (0.45, 0.10, 1.0), (0.20, 0.20, 2.0))
    for level, (gamma, noise_std, blur_sigma) in enumerate(levels, start=1):
        conditions[f"gamma:{level}"] = x.pow(gamma)
        conditions[f"noise:{level}"] = (x + noise_std * noise).clamp(0, 1)
        conditions[f"blur:{level}"] = gaussian_blur(x, [9, 9], [blur_sigma, blur_sigma])
    for level, offset in enumerate((0.10, 0.25, 0.40), start=1):
        brighter = x.clone()
        brighter[..., :x.shape[-1] // 2] += offset
        conditions[f"local:{level}"] = brighter
    return conditions
