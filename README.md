# Brightness and contrast on CIFAR-10

For IDATG2208 topic 8, we study whether an image classifier keeps its prediction when the brightness or contrast of the same image changes.

## Python setup

From the project folder in PowerShell, create a Python 3.12 environment and install the dependencies.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run the experiment

To try one training epoch on a small CIFAR-10 sample, run the following command.

```powershell
.\.venv\Scripts\python.exe run.py --epochs 1 --train-size 200 --val-size 100 --test-size 100 --out smoke
```

The first run downloads CIFAR-10. For both the baseline CNN and SEqSI, the epoch with the lowest validation loss is used to measure test accuracy in `smoke/metrics.csv`.

Each model sees the same test images under 17 conditions. Alongside the clean images, the experiment changes brightness by adding a constant or adjusts contrast around 0.5. Each change is tested twice. Rows starting with `clipped_` limit pixel values to the range from 0 to 1.

SEqSI subtracts the mean from each first-layer filter and uses no biases. In `smoke/invariance.csv`, `agreement` is the fraction of images that keep their predicted label after a global lighting change. For an unclipped change `a*x + b` with positive `a`, SEqSI's output scores should equal `a` times the original scores, up to rounding. The baseline provides a comparison. [SEqSI paper](https://openreview.net/pdf/ae9f33537b74e3e6ac20b684768c77b22dc5c0bc.pdf)
.
