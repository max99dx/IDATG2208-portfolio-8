# Brightness and contrast on CIFAR-10 and Fashion-MNIST

For IDATG2208 topic 8, we study whether an image classifier keeps its prediction when the brightness or contrast of the same image changes.

## Python setup

From the project folder in PowerShell, create a Python 3.12 environment and install the dependencies.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run the experiment

Run the full experiment with the project interpreter. It trains 12 model variants on both datasets with five seeds and writes the measurements and [four graphs](results/figures.pdf) to `results/`.

```powershell
.\.venv\Scripts\python.exe run.py
```

To try one training epoch on small samples from both datasets, run the following command.

```powershell
.\.venv\Scripts\python.exe run.py --epochs 1 --train-size 200 --val-size 100 --test-size 100 --seeds 42 --models cnn seqsi --local-jpeg --out smoke
```

To verify the published tables, run `python check_results.py`. After training locally, run `python check_results.py --with-weights` to check the saved training histories and repeat the numerical tests on the trained models. To check a full run stored elsewhere, give its output folder as the positional argument.

The released [measurements](results/metrics.csv) cover 4,320 combinations of dataset, model, seed and test condition. The [training table](results/compute.csv) records the duration and selected epoch of each of the 120 fits.

## How often does the predicted class change?

We added 0.40 to every pixel or just to the left half of each image, without clipping. For each image and training seed, we compared the predicted class with the one the same model gave the original image. Page 4 of the [graphs](results/figures.pdf) shows accuracy. The [prediction counts](results/prediction_changes.csv) show how many answers changed.

| Dataset | Model | Changed, whole image | Changed, left half | Accuracy, whole image | Accuracy, left half |
| --- | --- | ---: | ---: | ---: | ---: |
| CIFAR-10 | Standard CNN | 61.12% | 45.23% | 27.96% | 35.68% |
| CIFAR-10 | SEqSI | 0.00% | 26.29% | 50.24% | 47.12% |
| Fashion-MNIST | Standard CNN | 60.31% | 52.32% | 35.61% | 43.11% |
| Fashion-MNIST | SEqSI | 0.00% | 12.55% | 83.04% | 78.21% |

Each percentage averages five seeds on the same 2,000 test images. For SEqSI on CIFAR-10, lighting the left half changed 2,629 of 10,000 predictions. Of these, 946 went from correct to wrong, 634 went from wrong to correct and 1,049 switched between two wrong classes. The net loss was 312 correct answers, so accuracy dropped by 3.12 percentage points.

`run.py` writes two rows per model, dataset and seed. In each row, `change_rate` is `changed / n`, relative to the clean prediction. The conditions are `brightness:0.4` and `local:3`. After training, run `python analysis.py results --changes` to rebuild the table from the saved weights without retraining. For the quick test above, use `python analysis.py smoke --changes`. The repository includes the measurements. Training creates the weights locally.

## Datasets and test conditions

The first run downloads the selected datasets. CIFAR-10 contains 32 × 32 colour images. Fashion-MNIST contains 28 × 28 grayscale images of clothing and accessories. To run just the latter, add `--datasets fashion`. For both the baseline CNN and SEqSI, the epoch with the lowest validation loss is used to measure test accuracy in `smoke/metrics.csv`.

The same table reports mean confidence in the predicted class and expected calibration error (ECE). For ECE, predictions are grouped into 15 equal confidence intervals. Each interval contributes its absolute gap between accuracy and mean confidence, weighted by its share of the images. For example, one correct prediction at 80% and one wrong prediction at 60% give 50% accuracy, 70% mean confidence and 40% ECE.

Each model sees the same test images under 36 conditions. Alongside the clean images, the experiment changes brightness by adding a constant or adjusts contrast around 0.5. Each of these lighting changes is tested twice. Rows starting with `clipped_` limit pixel values to the range from 0 to 1.

Four further conditions use the random shift and scale ranges from the SEqSI paper. Each image gets one draw per transformation, shared across its pixels and channels.

The [image examples](results/demo_images.png) show the same airplane (CIFAR-10 ID 6797) and sneaker (Fashion-MNIST ID 1938) under five lighting conditions. The [index list](results/test_images.csv) links each test sample to the original dataset. After a full training run, use `python analysis.py results --examples` to rebuild these two files from the seed 42 SEqSI weights.

The local lighting test adds 0.10, 0.25 or 0.40 to the left half of each image and keeps the right half unchanged.

Three other tests change the image at three strengths. Gamma brightens midtones while keeping black and white fixed, Gaussian noise adds pixel variation, and Gaussian blur softens edges. Levels 1 to 3 increase the strength of each change. These tests use the original image each time.

For JPEG compression, the default CIFAR run uses the official images at severities 1, 3 and 5. The loader checks the file hashes and matches their labels to the original test indices. Fashion-MNIST images are encoded locally at JPEG qualities 65, 30 and 10. The quick command above uses the local encoder for CIFAR too, so it can run without downloading the extra archive files. [CIFAR-10-C dataset](https://zenodo.org/records/2535967)

## Training and model comparisons

The default run trains all model variants from scratch with seeds 42, 43, 44, 45 and 46. Each seed changes the starting weights and training order. The training, validation and test images stay fixed, so models can be compared within each seed.

To test training augmentation, run `--models cnn cnn_aug`. During training, `cnn_aug` draws a contrast factor from 0.5 to 1.5 and a brightness offset from −0.25 to +0.25 for each image, then clips pixels to [0, 1]. Validation and testing use the given images directly.

Use `--models seqsi seqsi_aug` to compare SEqSI with and without the same random lighting during training. Within each seed the two runs start with the same weights and use the same images in the same order.

Use `--models cnn cnn_aug cnn_std cnn_aug_std` to compare the four preprocessing choices on the same split. `cnn_std` subtracts each image’s own mean and divides by its standard deviation across channels and pixels. It applies the same rule to training, validation and test images. `cnn_aug_std` applies random lighting first during training, then standardizes. The denominator has a lower limit of 1e-6 so even a flat image can be processed.

Run `python analysis.py results` after a five-seed run to compare model pairs. The script averages the relevant test conditions within each seed and reports the difference in percentage points with a 95% t interval. It tries all 32 sign assignments for the five paired differences and applies Holm’s correction across the comparisons shown. For a shorter run, replace `results` with its output folder.

The baseline CNN and SEqSI each use three convolutional layers. Their deeper variants use five and keep the same pooling stages and classifier. To compare depths for the ordinary CNN, use `--models cnn cnn_deep`. For SEqSI, use `--models seqsi seqsi_deep`.

The `cnn_bn` and `seqsi_bn` variants add batch normalization before each ReLU in the three-layer networks. During evaluation they use the running means and variances learned during training. To see how this affects SEqSI, compare the scaling errors for `seqsi` and `seqsi_bn` in `invariance.csv`.

To test the two constraints separately, run `--models cnn bias_free zero_sum seqsi`. The `bias_free` model removes biases from the convolutions and the classifier but keeps ordinary first-layer filters. The `zero_sum` model centers each first-layer filter and keeps the biases. In `invariance.csv`, use the rows with scale 1 and shift 0.3 for a pure brightness change, and scale 0.6 and shift 0 for a pure change in scale.

SEqSI subtracts the mean from each first-layer filter and uses no biases. In `smoke/invariance.csv`, `agreement` is the fraction of images that keep their predicted label after a global lighting change. For an unclipped change `a*x + b` with positive `a`, SEqSI's output scores should equal `a` times the original scores, up to rounding. The baseline provides a comparison. [SEqSI paper](https://openreview.net/pdf/ae9f33537b74e3e6ac20b684768c77b22dc5c0bc.pdf)
