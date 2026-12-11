# Traffic Sign Recognition under Noise and Motion Blur

ECE 253 (Fall 2026) course project. We measure how much sensor noise and motion blur hurt
a traffic-sign classifier, and how much of that loss image restoration wins back, comparing
a classical method with a learning-based one for each artifact, alone and combined.
We evaluate on LISA and on two sets we collected ourselves: dashcam frames, to which the
same noise and blur are added, and phone photos taken at low and high ISO, which carry
real sensor noise.

| Artifact | Classical method | Learning-based method |
|---|---|---|
| A: sensor noise | BM3D | DnCNN |
| B: motion blur | Wiener deconvolution | NAFNet |

**Main findings** (test splits only):

- For a single artifact every restoration method brings accuracy back close to the clean
  level. The learning-based methods fine-tuned on LISA are the best, and their lead is
  largest at the strongest degradation.
- For blur plus noise, only denoising first and deblurring second works, and only the
  learning-based chain (DnCNN then NAFNet) does it well. Adding Wiener to BM3D makes it worse.
- Adapting the networks to our own camera raises PSNR but does not raise accuracy.
- On real sensor noise (phone photos at ISO 12000) every method wins back only about half
  of the loss, 75.0% to 81-85% against 92.2% for the low-ISO photo, and the learning-based
  methods are no longer ahead of BM3D. With blur added, a denoiser alone does as well as
  any chain.

## Experimental setup

```
added degradation:  clean full frame -> degrade (noise / blur / both) -> restore
                    -> crop 112x112 window on the sign -> frozen classifier -> Top-1 accuracy
real noise:         high-ISO photo of the 112x112 window -> restore -> frozen classifier,
                    compared with the low-ISO photo of the same window
```

![Pipeline examples](examples/pipeline_examples.png)

- **Classifier.** ResNet-18 (ImageNet weights, new final layer) trained once on clean LISA
  training windows, then frozen (`data/classifier.pt`). The 112 px window is centred on the
  sign and upsampled 2x inside the model. Any change in accuracy therefore comes from the
  degradation and the restoration.
- **Degradations.** Noise is studied in two forms, added and real:
  - added noise: Gaussian, sigma in {15, 25, 50} on the 0-255 scale, on LISA and on our
    dashcam frames;
  - real noise: the sensor noise of our phone photos, ISO 12000 against ISO 54;
  - motion blur: linear PSF of length 10, 20 or 30 px at a per-frame angle;
  - combined: blur first, then noise, at 20 px + sigma 25, at 10 px + sigma 15, and at
    10 and 20 px with the real noise.

  The added degradations (`tsr.degrade`) are seeded by the file name.
- **Metrics.** Top-1 accuracy, and PSNR of the restored window against the clean window.
  95% intervals resample groups (LISA: road segments; our own data: physical signs), and
  methods are compared on the same samples.
- **Protocol.** Every choice (Wiener K, checkpoints, the order of the combined chains) was
  made on the validation splits. Nothing was tuned on the test splits or on the real-noise
  pairs reported below.

## Data

Ten US sign classes, evaluated on three sets: LISA test, our dashcam frames (collected
test) and our phone photos (real-noise pairs). Images are not in this repository.

| Label | Class | LISA train | LISA val | LISA test | Collected test | Real-noise pairs |
|---|---|---|---|---|---|---|
| 0 | stop | 491 | 84 | 91 | 186 | 14 |
| 1 | pedestrianCrossing | 402 | 45 | 102 | 179 | 14 |
| 2 | signalAhead | 285 | 41 | 79 | 88 | 14 |
| 3 | addedLane | 126 | 41 | 20 | 49 | 14 |
| 4 | speedLimit35 | 105 | 33 | 19 | 11 | 14 |
| 5 | merge | 76 | 54 | 20 | 51 | 14 |
| 6 | stopAhead | 91 | 19 | 6 | 67 | 13 |
| 7 | speedLimit25 | 84 | 17 | 13 | 24 | 14 |
| 8 | laneEnds | 72 | 11 | 31 | 32 | 14 |
| 9 | yield | 44 | 8 | 26 | 3 | 3 |
| | **Total** | **1776** | **353** | **407** | **690** | **128** |
| | groups | 149 | 32 | 32 | 690 | 128 |

### LISA

The [LISA Traffic Sign Dataset](https://cvrr.ucsd.edu/lisa-traffic-signs-dataset).
`python -m tsr.prepare` builds `data/manifest.csv` (2,536 samples) deterministically:
keep signs of at least 32 x 32 px, drop the least sharp 10%, keep the 10 most frequent
classes, and split 70/15/15 by road segment so frames of one physical sign never straddle
a split. The greyscale `aiua` frames carry a 2x2 mosaic pattern that the loader removes.
Clean test accuracy is **98.0%**.

### Collected data

We collected two sets: dashcam frames, used with added noise and blur, and phone photo
pairs, which carry real sensor noise.

#### Dashcam frames

Frames from our own dashcam (2880 x 1620): 3,795 annotations of 894 physical signs on
36 recording days, day and night together. Signs were found with a YOLO11s detector
fine-tuned on LISA and the labels were then checked. Each frame is downscaled to a longer
side of 1024 px to match the largest LISA frames.

Source: [collected data on Google Drive](https://drive.google.com/file/d/1LNyV_0VmUk_EhGbOX8uYvYeQuO41dQrJ/view?usp=sharing)
(UCSD email accounts only).

`python -m tsr.collected` builds `data/collected_manifest.csv` and splits
**by recording day**:

| Split | Signs | Frames | Use |
|---|---|---|---|
| `collected_train` | 130 | 574 (all frames) | adapting DnCNN and NAFNet to our camera |
| `collected_val` | 74 | 74 | checkpoint selection for the adaptation |
| `collected_test` | 690 | 690 | final evaluation |

Validation and test keep one frame per sign, the one whose sign is closest in size to the
median LISA sign (45 px). Clean test accuracy is **96.1%** with the LISA-trained classifier.

#### Real-noise pairs

128 daytime sign windows from the dashcam frames (124 from `collected_test`, 4 speedLimit35
from `collected_train`), each shown on a 4K monitor and photographed twice with a phone:
once at low ISO for the clean reference and once at high ISO for the noisy input. The
noise is that of the sensor.

![The two photos of one sheet, and three windows cut from each](results/real_noise/capture.png)

| | Clean photo | Noisy photo |
|---|---|---|
| ISO | 54 | 12000 |
| Shutter | 1/30 s | 1/4000 s |
| Noise std on flat grey patches, window scale | 1.4 (1.1-1.8) | 18.6 (16.2-21.1) |

Phone: iPhone 17 Pro Max, with the Halide Mark II camera app for manual ISO and shutter.
Each window is cut from the photo, aligned to the original and downscaled from 448 to
112 px. The noisy photo is also about 1.4 times brighter than the clean one (ISO x time is
1.67 times larger).

Source: [phone_pairs.zip on Google Drive](https://drive.google.com/file/d/1jFAiU-MpmAwdUTZVA0FeVAPVSrhnYyQs/view?usp=sharing)
(200 MB, UCSD email accounts only). It unpacks to `collected/phone_pairs/`: the eight
photos (`raw/`), the four sheets that were shown on the monitor (`sheets/`), the windows
and their table (`pairs.csv`). The scripts that made the sheets and cut the windows from
the photos are in `tools/phone_pairs/`.

## Artifact A: noise

- **BM3D** (`bm3d` package) on the sign window plus a 64 px margin. *Oracle* is given the
  true sigma; *estimated* measures it from the image (Haar wavelet MAD).
- **DnCNN-B** (blind, colour) with three sets of weights: *pretrained* (public KAIR
  weights), *LISA fine-tuned* (6,000 steps on LISA train, sigma drawn from [5, 55]), and
  *adapted* (the LISA model trained further on `collected_train`).

Noise is evaluated in two forms: Gaussian noise added at three levels to LISA and to our
dashcam frames, and the real sensor noise of our phone pairs.

### Added Gaussian noise

Cells are Top-1 % (PSNR dB).

**LISA test** (407 samples, clean 98.0%)

![Top-1 accuracy against noise level, LISA test](results/noise_ablation_test.png)

| Method | sigma 15 | sigma 25 | sigma 50 |
|---|---|---|---|
| No restoration | 87.7 (24.79) | 54.3 (20.56) | 17.9 (15.14) |
| BM3D, oracle sigma | 98.0 (36.41) | 96.6 (33.31) | 86.7 (28.08) |
| BM3D, estimated sigma | 96.8 (36.28) | 95.1 (33.12) | 85.0 (27.91) |
| DnCNN, pretrained | 97.5 (36.34) | 95.8 (33.23) | 88.0 (27.98) |
| DnCNN, LISA fine-tuned | 98.3 (36.89) | 96.8 (34.15) | 91.4 (30.28) |
| DnCNN, adapted | 98.0 (36.13) | 96.3 (33.46) | 86.7 (29.51) |

All methods recover to above 95% at sigma 15 and 25, and the differences between them are
not significant. At sigma 50 the fine-tuned DnCNN is ahead of estimated-sigma BM3D by 6.4 points
[+1.6, +12.3] and of the pretrained DnCNN by 3.4 points [+0.6, +7.0]. Estimating sigma
costs BM3D 1.2-1.7 points, not significant.

**Collected test** (690 samples, clean 96.1%)

![Top-1 accuracy against noise level, collected test](results/noise_ablation_collected_test.png)

| Method | sigma 15 | sigma 25 | sigma 50 |
|---|---|---|---|
| No restoration | 86.1 (25.19) | 73.8 (21.00) | 46.5 (15.55) |
| BM3D, estimated sigma | 95.7 (32.45) | 93.8 (28.97) | 87.0 (23.93) |
| DnCNN, pretrained | 96.7 (32.50) | 95.4 (29.22) | 89.6 (24.20) |
| DnCNN, LISA fine-tuned | 97.1 (31.18) | 96.1 (28.66) | 91.3 (25.28) |
| DnCNN, adapted | 96.2 (33.42) | 94.5 (30.66) | 90.4 (26.86) |

The ranking is the same. The fine-tuned DnCNN beats estimated-sigma BM3D at every level
(+1.4, +2.3, +4.3 points, all intervals exclude zero). The adapted DnCNN gains 1.6-2.2 dB
of PSNR over the fine-tuned one but no accuracy, and is 1.6 points worse at sigma 25
[-2.8, -0.6].

### Real sensor noise

The same methods and weights on the [real-noise pairs](#real-noise-pairs), with nothing
tuned on them:

- the input is the high-ISO photo and the clean reference is the low-ISO photo of the same
  window;
- restoration runs on the 112 px window;
- BM3D is run with the sigma measured on the flat grey patches of the same photo
  (18.1-19.3) and with the sigma estimated from the window;
- PSNR is against the low-ISO photo after fitting one gain and offset per channel, because
  the two photos differ in exposure.

![Top-1 accuracy on real sensor noise](results/real_noise/accuracy.png)

| Input or method | Top-1 % [95% interval] | PSNR dB |
|---|---|---|
| Original window, not photographed | 95.3 [91.4, 98.4] | |
| Low-ISO photo (clean) | 92.2 [87.5, 96.1] | |
| High-ISO photo, no restoration | 75.0 [67.2, 82.1] | 24.10 |
| BM3D, sigma measured on grey patches | 85.2 [78.9, 90.6] | 28.61 |
| BM3D, estimated sigma | 82.8 [75.8, 89.1] | 27.65 |
| DnCNN, pretrained | 81.2 [74.2, 87.5] | 26.97 |
| DnCNN, LISA fine-tuned | 83.6 [77.3, 89.8] | 28.77 |
| DnCNN, adapted | 81.2 [74.2, 88.3] | 27.05 |

![Examples of the real-noise pairs and the restored windows](results/real_noise/examples.png)

- Photographing the screen costs 3.1 points and the sensor noise another 17.2
  [-25.0, -9.4].
- Every method improves on no restoration (+6.2 to +10.2 points, all intervals exclude
  zero), and every method stays below the low-ISO photo (-7.0 to -10.9 points, all
  intervals exclude zero). With added noise of a similar strength (sigma 15-25) the
  same methods came back to within 2.3 points of clean.
- The methods cannot be told apart: fine-tuned DnCNN against estimated-sigma BM3D is
  +0.8 [-3.9, +5.5], against the pretrained DnCNN +2.3 [+0.0, +5.5], and the adapted DnCNN
  against the fine-tuned one is -2.3 [-5.5, +0.8]. The lead of the fine-tuned DnCNN on
  added noise does not carry over.
- Leaving out the 4 windows from `collected_train` changes no row by more than 0.8 points.

The noise here is not the white Gaussian noise that DnCNN was trained on and that BM3D
assumes. Measured as the noisy window minus the exposure-matched clean one, it is
stronger in red and blue than in green (std 22.6, 20.1 and 17.4) and
correlated between the colour channels (0.42-0.56), so part of it survives as colour
blotches, visible in the examples above.

## Artifact B: motion blur

- **Wiener deconvolution** with a line PSF and K = 0.003 (chosen on LISA validation).
  *Oracle* is given the true length and angle; *estimated* measures them from the blurred
  frame by matching its cepstrum against line-kernel templates. An adaptive variant that
  looks K up by estimated length and noise level selected the same K everywhere and gives
  identical results.
- **NAFNet** (width 32) with three sets of weights: *GoPro* (public), *LISA fine-tuned*
  (150 updates on LISA train), and *adapted* (1,000 further updates on `collected_train`).

**LISA test** (407 samples, clean 98.0%)

![Top-1 accuracy against blur length, LISA test](results/motion_blur/test/accuracy.png)

| Method | 10 px | 20 px | 30 px |
|---|---|---|---|
| No restoration | 60.2 (26.24) | 17.4 (22.27) | 11.3 (20.53) |
| Wiener, oracle PSF | 96.3 (33.98) | 93.6 (28.98) | 89.4 (25.85) |
| Wiener, estimated PSF | 96.1 (33.85) | 92.9 (28.83) | 88.7 (25.70) |
| NAFNet, GoPro | 97.5 (35.21) | 96.1 (32.00) | 78.6 (27.33) |
| NAFNet, LISA fine-tuned | 98.8 (35.95) | 96.3 (33.02) | 94.1 (30.90) |
| NAFNet, adapted | 98.5 (35.46) | 95.8 (32.61) | 93.4 (30.72) |

Blur is more damaging than noise: 17.4% is left at 20 px. Blind PSF estimation costs
Wiener less than a point. The GoPro weights fail at 30 px; fine-tuning adds 15.5 points
[+11.5, +21.8]. The fine-tuned NAFNet beats estimated-PSF Wiener at every length
(+2.7, +3.4, +5.4 points, all intervals exclude zero).

**Collected test** (690 samples, clean 96.1%)

![Top-1 accuracy against blur length, collected test](results/motion_blur/collected_test/accuracy.png)

| Method | 10 px | 20 px | 30 px |
|---|---|---|---|
| No restoration | 70.0 (21.21) | 22.8 (19.34) | 11.4 (18.37) |
| Wiener, estimated PSF | 94.6 (27.35) | 92.0 (24.46) | 88.7 (22.94) |
| NAFNet, GoPro | 96.5 (24.99) | 91.6 (23.74) | 76.4 (21.93) |
| NAFNet, LISA fine-tuned | 97.1 (25.33) | 93.5 (24.20) | 90.3 (23.26) |
| NAFNet, adapted | 96.2 (26.24) | 93.9 (24.97) | 89.1 (24.06) |

LISA fine-tuning carries over to our camera (+13.9 points over GoPro at 30 px), but the
lead over Wiener shrinks: it is significant only at 10 px (+2.5 [+1.2, +3.9]). The adapted
NAFNet gains about 0.8 dB of PSNR and no accuracy. Wiener has the highest PSNR at 10 px and
the lowest accuracy of the restoration methods, so PSNR does not stand in for recognition.

### Wiener deconvolution

| Method | Information available to the restorer |
|---|---|
| `oracle` | The exact synthetic length and angle, with the global K |
| `estimated` | Length and angle estimated from the degraded pixels, with the same global K |
| `adaptive` | The same blind PSF estimate, with K selected by estimated length and Haar noise level |

- **Filter.** Reflected margins before the FFT, and unit DC gain so the mean brightness is
  preserved.
- **PSF estimate.** Log spectra of 16 Hann-windowed luminance patches across the frame are
  averaged, and their real cepstrum is matched against line-kernel templates (6-35 px,
  3-degree angle spacing).
- **Tuning.** `python -m tsr.blur_ablation --tune` searches K in {0.0003, 0.003, 0.03} on
  blur-only LISA validation images at all three lengths and saves the global K with the
  most correct predictions, plus the per-bin lookup, in `results/motion_blur/wiener.json`.
- **Adaptive bins** split the estimated length at 15 and 25 px and the noise estimate at
  1 grey level; bins with fewer than 20 validation observations use the global K. Every
  populated bin selected K = 0.003.

### NAFNet

- **Weights.** The official GoPro width-32 checkpoint; the loader verifies its SHA-256.
- **Fine-tuning on LISA** starts from GoPro. Each update draws four sign-centred 96 px
  patches from synthetic blurred/clean pairs on LISA train (each frame is blurred before
  cropping) and minimises the L1 loss with AdamW, learning rate 0.00005.
- **Checkpoint selection** uses a fixed 48-sign validation subset, 16 signs per blur
  length, with PSNR measured on the central 112 px of 160 px patches. The best checkpoint
  after 150 updates is saved to `data/nafnet/NAFNet-LISA-width32.pth`.
- **Adaptation** repeats the same procedure for 1,000 updates on `collected_train`,
  starting from the LISA checkpoint and selecting on `collected_val`.
- **Inference.** All variants run on the full frame with the global channel attention of
  Spandrel's base NAFNet (the upstream GoPro benchmark uses NAFNetLocal).

## Combined: blur, then noise

Each method alone, both orders of the classical chain and both orders of the
learning-based chain. The settings are those of the single-artifact experiments, unchanged:
Wiener's K was not retuned for noisy input and NAFNet was not retrained with noise.
As in Artifact A, the noise is either added Gaussian noise (LISA and our dashcam frames)
or the real noise of our phone pairs.

**LISA test** (407 samples, clean 98.0%)

![Top-1 accuracy under blur plus noise, LISA test](results/combined/test.png)

| Method | 10 px + sigma 15 | 20 px + sigma 25 |
|---|---|---|
| No restoration | 27.0 (22.22) | 14.7 (18.12) |
| BM3D only | 59.0 (25.97) | 22.1 (22.08) |
| Wiener only | 12.0 (9.81) | 6.1 (8.61) |
| BM3D, then Wiener | 22.6 (12.40) | 18.7 (17.29) |
| Wiener, then BM3D | 25.8 (13.24) | 17.2 (15.44) |
| DnCNN only | 57.2 (26.02) | 20.1 (22.15) |
| NAFNet only | 12.8 (4.76) | 16.5 (4.43) |
| DnCNN, then NAFNet | 85.7 (29.09) | 27.0 (22.67) |
| NAFNet, then DnCNN | 8.8 (6.41) | 8.6 (6.00) |
| DnCNN, then NAFNet (adapted) | 83.0 (28.66) | 28.7 (23.07) |

- A deblurring method applied directly to a noisy image collapses (PSNR 4-10 dB).
- Order decides the learning-based chain: denoising first is 76.9 points better
  [+64.7, +85.0] at the milder level.
- The two classical orders do not differ significantly, and both are 33-36 points worse
  than BM3D alone at the milder level: Wiener amplifies what BM3D leaves behind.
- At the milder level DnCNN then NAFNet reaches 85.7%, 63.1 points above BM3D then Wiener
  [+54.0, +72.0]. At 20 px + sigma 25 every method stays below 30%.

**Collected test** (690 samples, clean 96.1%)

![Top-1 accuracy under blur plus noise, collected test](results/combined/collected_test.png)

| Method | 10 px + sigma 15 | 20 px + sigma 25 |
|---|---|---|
| No restoration | 36.4 (19.20) | 12.6 (16.53) |
| BM3D, then Wiener | 46.2 (18.40) | 24.8 (18.15) |
| Wiener, then BM3D | 43.6 (15.75) | 27.1 (14.75) |
| DnCNN, then NAFNet | 81.7 (22.81) | 39.4 (20.20) |
| NAFNet, then DnCNN | 8.1 (6.18) | 5.9 (5.92) |
| DnCNN, then NAFNet (adapted) | 82.0 (23.11) | 35.5 (20.23) |

The same pattern as on LISA:

- Denoising first is 73.6 points better than deblurring first [+70.1, +77.0] at the milder
  level and 33.5 points better [+29.1, +37.8] at 20 px + sigma 25.
- The two classical orders do not differ significantly at either level
  (+2.6 [-0.9, +6.2] and -2.3 [-5.7, +1.2], BM3D first minus Wiener first). Unlike on LISA,
  both are above no restoration.
- DnCNN then NAFNet is above the better classical order by 35.5 points [+31.3, +39.7] at
  the milder level and by 12.3 points [+7.8, +16.8] at 20 px + sigma 25.
- The adapted chain equals the LISA one at the milder level (+0.3 [-1.7, +2.3]) and is
  3.9 points worse at 20 px + sigma 25 [-6.8, -1.2].

**Real sensor noise** (128 [real-noise pairs](#real-noise-pairs), low-ISO photo 92.2%)

The low-ISO window is blurred with the same PSF, then the noise of the high-ISO photo of
the same window is added (that photo minus the exposure-matched low-ISO one). Restoration
runs on the 112 px window, and PSNR is measured as in the real-noise experiment of Artifact A.

![Top-1 accuracy under blur plus real sensor noise](results/real_combined/accuracy.png)

| Method | 10 px + real noise | 20 px + real noise |
|---|---|---|
| No restoration | 28.9 (21.14) | 21.1 (20.04) |
| BM3D only | 55.5 (22.80) | 31.2 (21.27) |
| Wiener only | 10.9 (16.58) | 7.8 (16.66) |
| BM3D, then Wiener | 13.3 (17.15) | 14.1 (17.41) |
| Wiener, then BM3D | 15.6 (17.21) | 14.8 (17.32) |
| DnCNN only | 60.2 (23.32) | 32.0 (21.62) |
| NAFNet only | 10.9 (16.07) | 10.9 (16.06) |
| DnCNN, then NAFNet | 57.0 (23.72) | 34.4 (22.03) |
| NAFNet, then DnCNN | 12.5 (16.09) | 10.9 (16.09) |
| DnCNN, then NAFNet (adapted) | 25.8 (18.67) | 21.1 (18.03) |

- Denoising first is still far better than deblurring first: +44.5 points [+34.4, +54.7]
  at 10 px and +23.4 [+14.1, +33.6] at 20 px.
- NAFNet no longer adds anything after DnCNN: the chain against DnCNN alone is
  -3.1 [-10.9, +5.5] and +2.3 [-7.0, +11.7], and against BM3D alone +1.6 [-6.2, +10.2] and
  +3.1 [-6.2, +13.3]. With added noise the same chain reached 82-86% at 10 px; here it
  stops at 57%, because the denoisers leave part of the real noise behind.
- Both classical chains are about 40 points below BM3D alone at 10 px
  (-42.2 [-50.8, -33.6] and -39.8 [-49.2, -30.5]) and 16-17 points below at 20 px.
- The adapted chain is 31.2 points worse than the LISA one at 10 px [-40.6, -22.7] and
  13.3 points worse at 20 px [-22.7, -4.7].

## Limitations

- Wiener's K was tuned on noise-free images and NAFNet never saw noise in training, so part
  of the failure of both in the combined experiment comes from this choice.
- On the collected set the combined experiment has no "BM3D only" row, which was the best
  classical option on LISA.
- The collected signs were selected with a detector fine-tuned on LISA, and the same
  physical sign can appear on different days in `collected_train` and `collected_test`.
  A check of the labels found 8 wrong ones among the 3,795 annotations; they were left in place.
- The classical methods have no adapted version: the adaptive Wiener equals the plain one.
- The real-noise pairs are photos of a monitor, not of the street: the scene content has
  already passed through our dashcam, and the two photos of a pair differ in exposure as
  well as in noise. With 128 windows the intervals are 4 to 8 points wide on each side.

## Reproducing

```bash
git clone https://github.com/incisors/Traffic-Sign-Rec.git
cd Traffic-Sign-Rec
python -m venv .venv
.venv/Scripts/activate            # Windows; on Linux/macOS: source .venv/bin/activate
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Data and public weights:

```bash
# LISA (8.57 GB zip, MD5 7647e13a04c6db9210848f51d1d1c510)
mkdir -p data/LISA
curl -L -o data/LISA/lisa-traffic-sign.zip https://www.kaggle.com/api/v1/datasets/download/omkarnadkarni/lisa-traffic-sign
unzip -q data/LISA/lisa-traffic-sign.zip -d data/LISA/signDatabasePublicFramesOnly

# DnCNN (KAIR) and NAFNet (GoPro, width 32)
curl -L -o data/dncnn/dncnn_color_blind.pth https://github.com/cszn/KAIR/releases/download/v1.0/dncnn_color_blind.pth
mkdir -p data/nafnet
curl -fL -o data/nafnet/NAFNet-GoPro-width32.pth "https://drive.usercontent.google.com/download?id=1Fr2QadtDCEXg6iwWX8OzeZLbHOx2t5Bj&export=download&confirm=t"
```

The collected frames go in `collected/images/`; download them from the
[Google Drive link](https://drive.google.com/file/d/1LNyV_0VmUk_EhGbOX8uYvYeQuO41dQrJ/view?usp=sharing)
(UCSD email accounts only). The real-noise pairs are in
[phone_pairs.zip](https://drive.google.com/file/d/1jFAiU-MpmAwdUTZVA0FeVAPVSrhnYyQs/view?usp=sharing)
(same access), which unpacks to `collected/phone_pairs/`.
`python -m tsr.evaluate` checks the setup: on LISA validation it must print Top-1
0.9802, 0.7819, 0.4986, 0.1501 for sigma 0, 15, 25, 50 without restoration.

```bash
# training (the DnCNN weights are in git; the NAFNet weights are not)
python -m tsr.dncnn_finetune                 # pretrained -> LISA
python -m tsr.dncnn_finetune --collected     # LISA -> collected_train
python -m tsr.nafnet --steps 150             # GoPro -> LISA
python -m tsr.nafnet --collected --steps 1000

# evaluation; --split is val, test, collected_val or collected_test
python -m tsr.noise_ablation --split test
python -m tsr.blur_ablation --split test
python -m tsr.combined_ablation --split test                          # 20 px + sigma 25
python -m tsr.combined_ablation --split test --blur-len 10 --sigma 15
python -m tsr.combined_ablation --split test --plot                   # results/combined/test.png
python -m tsr.real_noise                     # needs phone_pairs.zip unpacked in collected/
python -m tsr.real_combined                  # blur plus the real noise, same data
python -m tsr.report                         # gathers every run into results/final/
```

BM3D takes every core unless restricted, so the noise and combined runs are pinned to 8
logical CPUs (`--cores N`). BM3D needs about 1.5 s per sign; DnCNN about 0.04 s per frame on
an RTX 4080.

## Results files

| Path | Contents |
|---|---|
| `results/final/RESULTS.md` | every table, including the validation splits, with paired differences |
| `results/final/all_runs.csv` | one row per run: split, degradation level, method, weights, scores, source file |
| `results/final/paired_differences.csv` | accuracy differences between methods on the same samples |
| `results/final/logs/` | the command and the start and finish time of every evaluation job |
| `results/noise_ablation*`, `results/motion_blur/`, `results/combined/`, `results/real_noise/`, `results/real_combined/` | raw outputs per experiment, with per-sample outcomes |

## Repository layout

| Path | What it is |
|---|---|
| `tsr/config.py` | every shared setting |
| `tsr/prepare.py`, `tsr/collected.py` | build the LISA and the collected sample lists |
| `tsr/data.py`, `tsr/degrade.py` | clean frames, window cropping, noise and blur |
| `tsr/classifier.py`, `tsr/evaluate.py` | the frozen classifier, `evaluate` and `group_ci` |
| `tsr/denoise.py`, `tsr/dncnn_finetune.py`, `tsr/noise_ablation.py`, `tsr/real_noise.py` | Artifact A |
| `tsr/wiener.py`, `tsr/nafnet.py`, `tsr/blur_ablation.py` | Artifact B |
| `tsr/combined_ablation.py`, `tsr/real_combined.py` | the combined experiment |
| `tsr/plots.py` | the shared figure style |
| `tsr/report.py` | collects all results into `results/final/` |
| `tools/phone_pairs/` | how the real-noise pairs were made: the screen sheets, and cutting the windows from the photos (needs `opencv-python`) |

## Differences from the proposal

| Proposal | What we did | Why |
|---|---|---|
| 224 x 224 window, not resized | 112 x 112 window, upsampled 2x | The median sign is 43 px; clean validation accuracy 93.9% with 224, 98.5% with 112 upsampled |
| LISA frames used as they are | `aiua` mosaic pattern removed | The noise estimate on a "clean" `aiua` frame was sigma ~12; it is ~0.7 after removal |
| Split by video sequence | Split by road segment | There are only 17 videos and one holds 27% of the samples |
| 10-15 classes, 3,000-5,000 samples | 10 classes, 2,536 samples | Only 3,633 signs are at least 32 px |
| BM3D on the full frame | BM3D on the window plus a 64 px margin | 6.3 s -> 1.5 s per sign with identical predictions on a 48-sample check |
| Phone photos as our own data | Dashcam frames for the signs, phone photos for the real sensor noise | 894 signs from 36 days of driving were available, and the phone gives manual control of ISO and shutter |

## Credits

- LISA Traffic Sign Dataset: A. Møgelmose, M. M. Trivedi, T. B. Moeslund, "Vision-based
  traffic sign detection and analysis for intelligent driver assistance systems:
  Perspectives and survey," IEEE Trans. ITS, 2012. Released under an academic license.
- BM3D: the `bm3d` Python package by Y. Mäkinen, L. Azzari, A. Foi.
- DnCNN weights: K. Zhang et al., via [cszn/KAIR](https://github.com/cszn/KAIR).
- NAFNet: L. Chen et al., [megvii-research/NAFNet](https://github.com/megvii-research/NAFNet), loaded with Spandrel.
