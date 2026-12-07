# Traffic Sign Recognition under Noise and Motion Blur

ECE 253 (Fall 2026) course project. We measure how much sensor noise and motion blur hurt
a traffic-sign classifier, and how much of that loss image restoration wins back, comparing
a classical method with a learning-based one for each artifact.

This repository holds the **shared pipeline**: the fixed sample list, the fixed classifier,
the degradations, and the evaluation function. Everything either team member reports must
come out of this pipeline so the numbers are comparable.

| Artifact | Classical method | Learning-based method |
|---|---|---|
| A: sensor noise | BM3D | DnCNN |
| [B: motion blur](#motion-blur-experiments-artifact-b) | Wiener deconvolution | NAFNet |

## The task

```
clean full frame -> degrade (noise / blur) -> restore (none / classical / AI)
                 -> crop 112x112 window on the sign -> frozen classifier -> Top-1 accuracy
```

Degradation and restoration always act on the **full frame**; the window is cropped last.
The classifier is trained once on clean windows and never changes afterwards, so any change
in accuracy comes from the degradation and the restoration.

![Pipeline examples](examples/pipeline_examples.png)

*Four test samples. Left to right: clean frame (red = sign box, yellow = classification
window), the raw window, the pipeline's clean window, then noise at sigma = 15, 25, 50.
Windows are shown upsampled 2x, as the classifier sees them.*

## The classification task (fixed)

- **Input**: a 112 x 112 window centred on the sign's bounding-box centre, reflect-padded
  at frame borders, **not** resized when cropped. Inside the model it is bilinearly
  upsampled 2x to 224 x 224.
- **Output**: one of 10 US sign classes.
- **Model**: ResNet-18 pretrained on ImageNet, final layer replaced. Trained on the clean
  training windows for 30 epochs (AdamW, lr 3e-4, batch 64, cosine schedule, rotation
  up to 10 degrees, scale 0.8-1.2), checkpoint chosen by validation accuracy.
- **Metric**: Top-1 accuracy. Clean validation accuracy is **98.0%**; this is the upper bound.
- **Checkpoint**: `data/classifier.pt`. Use this file. Do **not** retrain it: GPU training
  is not bit-reproducible, and two different classifiers make our results incomparable.

| Label | Class | Train | Val | Test |
|---|---|---|---|---|
| 0 | stop | 491 | 84 | 91 |
| 1 | pedestrianCrossing | 402 | 45 | 102 |
| 2 | signalAhead | 285 | 41 | 79 |
| 3 | addedLane | 126 | 41 | 20 |
| 4 | speedLimit35 | 105 | 33 | 19 |
| 5 | merge | 76 | 54 | 20 |
| 6 | stopAhead | 91 | 19 | 6 |
| 7 | speedLimit25 | 84 | 17 | 13 |
| 8 | laneEnds | 72 | 11 | 31 |
| 9 | yield | 44 | 8 | 26 |
| | **Total** | **1776** | **353** | **407** |
| | road-segment groups | 149 | 32 | 32 |

## The dataset (fixed)

Source: the [LISA Traffic Sign Dataset](https://cvrr.ucsd.edu/lisa-traffic-signs-dataset)
(7,855 annotations on 6,618 frames, 47 classes). The images are not in this repository;
download them as described under Setup.

`data/manifest.csv` **is** the processed dataset: one row per sample, 2,536 samples on
2,372 frames. It is built from the LISA annotations by `python -m tsr.prepare`, which is
deterministic (rebuilding gives a byte-identical file).

1. Keep signs whose bounding box is at least 32 x 32 px: 7,855 -> 3,633.
2. Drop the least sharp 10% (variance of the Laplacian inside the box): -> 3,269.
3. Keep the 10 most frequent classes: -> 2,536.
4. Split 70/15/15 **by road segment**, not by frame: tracks of the same video within 300
   frames of each other form one group and always land in the same split, so consecutive
   frames of one physical sign never straddle a split.

| Column | Meaning |
|---|---|
| `file` | frame path inside the LISA folder |
| `cls`, `label` | class name and integer label (0-9) |
| `x1, y1, x2, y2` | sign bounding box in the frame |
| `cx, cy` | window centre (bounding-box centre) |
| `camera` | `aiua` (1024x522, greyscale) or `vid` (704x480 / 640x480, colour) |
| `group` | road-segment id used for splitting and for confidence intervals |
| `split` | `train`, `val` or `test` |
| `sharpness` | variance of the Laplacian inside the box |

**Clean frames.** `tsr.data.load_clean_frame` returns the reference image. The `aiua`
frames (64% of the samples) are un-demosaiced greyscale mosaics with a 2x2 checkerboard
pattern; the loader removes it with a 3x3 bilinear kernel. `vid` frames are used as they are.

## Degradations

`tsr.degrade.degrade(frame, file, sigma=0, blur_len=0)` applies blur first, then noise.

- **Noise** (implemented): additive Gaussian, independent per colour channel,
  sigma in {15, 25, 50} on the 0-255 scale, rounded and clipped to [0, 255].
- **Motion blur** uses a centered, unit-sum linear point spread function (PSF) with a
  travel distance of 10, 20, or 30 px. The exposure is uniformly sampled at eight
  points per pixel and distributed bilinearly onto an odd-sized grid. Angles increase
  clockwise from horizontal. Each RGB channel uses the same PSF and reflected borders.
- **Combined**: blur length 20, then noise sigma 25.

Every random draw is seeded by the frame's file name, so a frame always gets the same
noise field and blur angle on every machine. `numpy` is pinned for this reason.

## Setup

```bash
git clone https://github.com/incisors/Traffic-Sign-Rec.git
cd Traffic-Sign-Rec
python -m venv .venv
.venv/Scripts/activate            # Windows; on Linux/macOS: source .venv/bin/activate
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Download LISA (8.57 GB zip, no login needed) and extract it to
`data/LISA/signDatabasePublicFramesOnly/`:

```bash
mkdir -p data/LISA
curl -L -o data/LISA/lisa-traffic-sign.zip https://www.kaggle.com/api/v1/datasets/download/omkarnadkarni/lisa-traffic-sign
unzip -q data/LISA/lisa-traffic-sign.zip -d data/LISA/signDatabasePublicFramesOnly
```

The zip's MD5 is `7647e13a04c6db9210848f51d1d1c510`. After extraction
`data/LISA/signDatabasePublicFramesOnly/allAnnotations.csv` must exist. (The official UCSD
download link only resolves on the campus network.)

**Check your setup.** This must print the table below; if it does, your data, clean
frames, noise and classifier match:

```bash
python -m tsr.evaluate
```

```
val (353 samples), no restoration
  sigma   top-1    aiua     vid    PSNR    SSIM
      0  0.9802  0.9784  0.9836     inf  1.0000
     15  0.7819  0.7316  0.8770   24.90  0.5701
     25  0.4986  0.3723  0.7377   20.69  0.3993
     50  0.1501  0.0346  0.3689   15.27  0.2081
```

## Using the pipeline

A restoration method is a function that takes a degraded image and returns a restored one
(both `uint8`, H x W x 3):

```python
from tsr.evaluate import evaluate, group_ci

res = evaluate(restore=my_method, sigma=25, split="val")   # or blur_len=20
print(res["top1"], res["psnr"], res["ssim"], res["seconds"])
low, high = group_ci(res["correct"], "val")                # 95% interval
```

Rules we both follow:

- **Develop on `val`.** The test split is evaluated once, at the very end. (While the
  pipeline was being set up, clean and no-restoration accuracy were printed once on the
  test split; no restoration method has been run on it.)
- **Report intervals with `group_ci`.** Frames of one road segment show the same sign and
  are not independent; with only 32 groups per split the intervals are wide (several
  points), so small differences between methods are not meaningful.
- **Compare methods on the same samples.** `group_ci(a["correct"].astype(int) -
  b["correct"].astype(int), "val")` gives the interval of the accuracy difference.

## Differences from the proposal

| Proposal | What the pipeline does | Why |
|---|---|---|
| 224 x 224 window, not resized | 112 x 112 window, upsampled 2x | The median sign is 43 px. Clean validation accuracy over 3 training seeds: 93.9% (92.4-95.8) with 224, 98.5% (98.0-98.9) with 112 upsampled |
| LISA frames used as they are | `aiua` checkerboard removed | The noise estimate on a "clean" `aiua` frame was sigma ~12; it is ~0.7 after removal |
| Split by video sequence | Split by road-segment group | There are only 17 videos and one holds 27% of the samples |
| 10-15 classes, 3,000-5,000 samples | 10 classes, 2,536 samples | Only 3,633 signs are at least 32 px; classes 11-15 appear on too few road segments to split |
| BM3D on the full frame | BM3D on the window plus a 64 px margin (noise ablation only) | 6.3 s -> 1.5 s per sign; identical predictions and PSNR on a 48-sample check. `evaluate` restores the full frame unless `roi_margin` is given |

The first two are switches in `tsr/config.py` (`WINDOW`, `UPSAMPLE`, `DEMOSAIC_AIUA`).
Changing either one means retraining the classifier and rerunning everything.

## Noise results (Artifact A, validation split)

Status on 2026-11-18. 353 validation signs from 32 road segments; clean accuracy is 98.0%.
The test split has not been used to compare methods.

![Top-1 accuracy against noise level](results/noise_ablation.png)

**Top-1 accuracy (%)**, with the 95% interval from resampling road segments:

| Method | sigma 15 | sigma 25 | sigma 50 |
|---|---|---|---|
| No restoration | 78.2 [68.0, 88.3] | 49.9 [37.3, 64.3] | 15.0 [4.9, 28.9] |
| BM3D, oracle sigma | 96.9 [93.0, 100] | 94.3 [90.1, 98.5] | 84.7 [77.5, 91.9] |
| BM3D, estimated sigma | 96.6 [92.3, 100] | 93.5 [89.4, 97.6] | 82.2 [73.6, 90.5] |
| DnCNN-B, pretrained | 96.9 [93.5, 99.7] | 93.2 [88.3, 97.6] | 83.0 [74.6, 91.5] |
| DnCNN-B, fine-tuned on LISA | 97.2 [93.8, 100] | 95.2 [91.4, 98.8] | 85.0 [77.9, 92.2] |

**PSNR (dB) / SSIM** of the restored window against the clean window:

| Method | sigma 15 | sigma 25 | sigma 50 |
|---|---|---|---|
| No restoration | 24.90 / 0.570 | 20.69 / 0.399 | 15.27 / 0.208 |
| BM3D, oracle sigma | 36.50 / 0.957 | 33.33 / 0.927 | 27.88 / 0.846 |
| BM3D, estimated sigma | 36.28 / 0.955 | 33.02 / 0.921 | 27.59 / 0.831 |
| DnCNN-B, pretrained | 36.38 / 0.956 | 33.23 / 0.926 | 27.76 / 0.845 |
| DnCNN-B, fine-tuned on LISA | 37.10 / 0.960 | 34.46 / 0.936 | 30.62 / 0.875 |

**Accuracy differences on the same samples** (points, 95% interval):

| Comparison | sigma 15 | sigma 25 | sigma 50 |
|---|---|---|---|
| Fine-tuned minus pretrained DnCNN | +0.3 [0.0, +1.1] | +2.0 [+0.3, +3.8] | +2.0 [-0.5, +4.4] |
| Fine-tuned DnCNN minus oracle BM3D | +0.3 [-0.7, +1.2] | +0.8 [-0.5, +2.3] | +0.3 [-3.0, +3.3] |
| Fine-tuned DnCNN minus estimated BM3D | +0.6 [-0.7, +1.8] | +1.7 [+0.5, +3.3] | +2.8 [-0.8, +6.7] |
| Oracle minus estimated BM3D | +0.3 [0.0, +0.8] | +0.8 [0.0, +1.9] | +2.5 [-0.7, +5.8] |

What these show:

- **Denoising recovers most of the loss.** At sigma 50 accuracy goes from 15% to 82-85%;
  at sigma 15 every method is within about a point of the clean accuracy.
- **Fine-tuning DnCNN helps.** It adds 2.0 points over the pretrained model at sigma 25
  (interval excludes zero) and at sigma 50 (interval includes zero).
- **Fine-tuned DnCNN and BM3D are tied in accuracy.** It is numerically ahead of
  oracle-sigma BM3D at every level, but by less than a point, well inside the intervals.
  Against the deployable estimated-sigma BM3D it is ahead by 1.7 points at sigma 25
  (interval excludes zero).
- **PSNR is not a stand-in for recognition.** Fine-tuned DnCNN gains 2.7 dB over BM3D at
  sigma 50, yet accuracy is the same.
- **The blind sigma estimate is biased low at heavy noise**, because noisy pixels are
  clipped to [0, 255]: its mean absolute error is 0.8, 2.2 and 8.3 at sigma 15, 25, 50.
  This is what separates estimated-sigma from oracle-sigma BM3D.
- **Runtime.** DnCNN takes about 0.04 s per full frame on an RTX 4080. BM3D takes about
  6 s per full frame on a 16-core CPU (1.5 s for the region around one sign).

**Accuracy-tuned BM3D** (running BM3D at `alpha * estimated sigma`, with `alpha` chosen for
recognition instead of PSNR) has one pilot run only: `alpha = 1.25` at sigma 50 gives
85.0% [78.4, 91.8], which closes the gap to oracle-sigma BM3D (84.7%). The rest of the
`alpha` scan has not been run.

Full numbers are in `results/noise_ablation.csv`; per-sample outcomes are in
`results/noise_ablation_correct.npz`.

```bash
python -m tsr.noise_ablation dncnn_pretrained dncnn_finetuned   # GPU, about a minute
python -m tsr.noise_ablation bm3d_estimated                     # CPU, about 30 minutes
```

BM3D ignores `OMP_NUM_THREADS` and otherwise takes every core, so these runs are pinned to
8 logical CPUs by default (`--cores N` to change).

The pretrained DnCNN weights come from [cszn/KAIR](https://github.com/cszn/KAIR):

```bash
curl -L -o data/dncnn/dncnn_color_blind.pth https://github.com/cszn/KAIR/releases/download/v1.0/dncnn_color_blind.pth
```

## Motion blur experiments (Artifact B)

**LISA validation Top-1 accuracy (%)**, with 353 signs from 32 road segments.
Clean accuracy is 98.02% (346/353).

| Restoration | 10 px | 20 px | 30 px |
|---|---:|---:|---:|
| No restoration | 60.06 | 16.43 | 9.92 |
| Oracle Wiener | 95.75 | 89.80 | 83.85 |
| Estimated-PSF Wiener | 95.75 | 89.24 | 82.72 |
| Adaptive Wiener | 95.75 | 89.24 | 82.72 |
| GoPro NAFNet | 96.60 | 94.33 | 71.95 |
| LISA-tuned NAFNet (150 updates) | 96.60 | 95.47 | 93.77 |

At 30 px, fine-tuning recovered 77 additional correct predictions relative to the
GoPro checkpoint, a gain of 21.81 percentage points (paired 95% road-segment
bootstrap interval 13.47 to 30.33 points). Every populated Wiener bin selected
K = 0.003. These are development-set results because K and the fine-tuned checkpoint
were selected using validation data.

![Validation accuracy at three motion blur lengths](results/motion_blur/val/accuracy.png)

Run the following commands from the repository root in PowerShell. The configured
RTX 5080 environment uses PyTorch 2.14.1 and torchvision 0.29.1 with CUDA 13.0.
On Linux or macOS, use the Python executable from your activated environment.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m tsr.blur_ablation none --lengths 20
```

This quick check evaluates the clean reference and 20 px blur on all 353 validation
signs. It requires only LISA, the manifest and the shared classifier. Development
commands default to validation. All six methods see identical blurred full frames.
The classifier uses the same 112 px window and frozen weights as the noise experiments.

### Wiener deconvolution

```powershell
& $py -m tsr.blur_ablation --tune
& $py -m tsr.blur_ablation none oracle estimated adaptive
```

The first command searches K in {0.0003, 0.003, 0.03} on the validation split
at all three blur lengths. It saves the global K with the most correct predictions,
plus a per-bin lookup, in `results/motion_blur/wiener.json`. The second command
can use the saved settings directly. The Wiener filter uses reflected margins
before the FFT and preserves the mean brightness (unit DC gain).

| Method | Information available to the restorer |
|---|---|
| `oracle` | The exact synthetic length and angle, with global K |
| `estimated` | Length and angle estimated from the degraded pixels, with the same global K |
| `adaptive` | The same blind PSF estimate, with K selected by estimated length and Haar noise level |

The estimator averages log spectra from 16 Hann-windowed luminance patches across
the frame and matches their real cepstrum against line-kernel templates (6–35 px,
3-degree angle spacing). Adaptive bins split estimated lengths at 15 and 25 px
and noise estimates at 1 gray level. Bins with fewer than 20 validation sign/length
observations use global K. Only blur-only validation images contribute to tuning.

### NAFNet

On a fresh checkout, install `requirements.txt` after PyTorch, then download the
official **GoPro width-32** checkpoint. The loader verifies its SHA-256. This
workspace already has the checkpoint.

```powershell
New-Item -ItemType Directory -Force data/nafnet | Out-Null
curl.exe -fL -o data/nafnet/NAFNet-GoPro-width32.pth "https://drive.usercontent.google.com/download?id=1Fr2QadtDCEXg6iwWX8OzeZLbHOx2t5Bj&export=download&confirm=t"
& $py -m tsr.blur_ablation nafnet_pretrained
& $py -m tsr.nafnet --steps 150 --batch-size 4 --check-every 50
& $py -m tsr.blur_ablation nafnet_finetuned
```

Fine-tuning starts from GoPro each time. Each update draws four sign-centered
96 px patches from synthetic blurred/clean pairs on **LISA train** and minimizes
L1 loss with AdamW (learning rate 0.00005). Each pair is blurred before cropping.
Checkpoint selection uses a fixed 48-sign validation subset with 16 signs per
length. PSNR is measured on the central 112 px of 160 px validation patches.
The best post-update checkpoint is saved to `data/nafnet/NAFNet-LISA-width32.pth`.
Both NAFNet variants use the same full-frame inference path with global channel
attention in Spandrel's base NAFNet. The upstream GoPro benchmark uses NAFNetLocal.
[Official NAFNet models](https://github.com/megvii-research/NAFNet#results-and-pre-trained-models)

### Reproduce the comparison

```powershell
& $py -m tsr.blur_ablation
& $py -m tsr.blur_ablation --report
```

With the fitted Wiener settings and both NAFNet checkpoints present, the first
command runs all six methods at 10, 20, and 30 px, plus the clean reference.
A single method and length can be rerun independently. Each completed condition
replaces its own result file. The report command regenerates the following outputs
from the completed conditions in `results/motion_blur/val/`:

- `summary.csv` contains Top-1 accuracy and its 95% road-segment bootstrap
  interval, NLL, clean-reference window PSNR/SSIM, mean restoration seconds per
  full frame, and blind length/angle MAE (pixels/degrees, averaged over frames).
- `paired_differences.csv` gives the paired Top-1 differences and group-bootstrap
  intervals for the oracle, adaptive and learning-based comparisons.
- `accuracy.png` plots recognition accuracy by blur length. The individual
  `.npz` records retain correctness in manifest order for further paired analyses.

After the team freezes its choices, `python -m tsr.blur_ablation --split test`
runs the same comparison once on LISA test and writes to a separate folder.

### Evaluate collected photographs

Create `data/photos/manifest.csv` when the clean phone images and annotations
are ready. Keep one row per sign, with this header:

```csv
file,cls,group,x1,y1,x2,y2
images/stop_01.jpg,stop,physical_stop_01,610,430,825,650
```

Paths are relative to the CSV. Use one of the ten LISA class names and give all
views of the same physical sign the same group. Mark the bounding box on the
original **upright** image in pixels, before resizing. The loader applies EXIF
orientation, downsizes the longer edge to at most 1024 px and maps the box center
to the resized frame before blur synthesis. Once the parameters and weights
are frozen, run `python -m tsr.blur_ablation --split photos`. The outputs in
`results/motion_blur/photos/` include the clean accuracy of the phone dataset
and confidence intervals grouped by physical sign.

## Repository layout

| Path | What it is |
|---|---|
| `tsr/config.py` | every shared setting |
| `tsr/prepare.py` | builds `data/manifest.csv` |
| `tsr/data.py` | clean frames, window cropping, noise-level estimate, manifest loader |
| `tsr/degrade.py` | noise, motion PSF, full-frame blur, per-frame seeding |
| `tsr/wiener.py`, `tsr/nafnet.py`, `tsr/blur_ablation.py` | motion deblurring, fine-tuning and evaluation |
| `tsr/classifier.py` | the classifier (training script and loader) |
| `tsr/evaluate.py` | `evaluate` and `group_ci` |
| `tsr/denoise.py`, `tsr/dncnn_finetune.py`, `tsr/noise_ablation.py` | Artifact A |
| `data/manifest.csv`, `data/classifier.pt` | the fixed dataset and classifier |
| `data/dncnn/dncnn_finetuned.pth` | DnCNN fine-tuned on the LISA training split |
| `results/` | noise results on the validation split |

## Collected photographs

Photos we take ourselves are degraded and evaluated with the same code. To be usable they
must show one of the 10 classes above, and after downscaling the photo to a longer side of
about 1024 px the sign must be between 32 and 110 px across.

## Credits

- LISA Traffic Sign Dataset: A. Møgelmose, M. M. Trivedi, T. B. Moeslund, "Vision-based
  traffic sign detection and analysis for intelligent driver assistance systems:
  Perspectives and survey," IEEE Trans. ITS, 2012. Released under an academic license.
- BM3D: the `bm3d` Python package by Y. Mäkinen, L. Azzari, A. Foi.
- DnCNN weights: K. Zhang et al., via [cszn/KAIR](https://github.com/cszn/KAIR).
