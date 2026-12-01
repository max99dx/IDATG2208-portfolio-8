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

The first run downloads CIFAR-10. The model is selected by validation loss. Its accuracy on the separate test set is saved in `smoke/metrics.csv`.
