# Traffic Sign Recognition on GTSRB

[![CI](https://github.com/Pedram-G/traffic-sign-recognition-gtsrb/actions/workflows/ci.yml/badge.svg)](https://github.com/Pedram-G/traffic-sign-recognition-gtsrb/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A convolutional neural network that classifies German traffic signs into the
43 classes of the [German Traffic Sign Recognition Benchmark
(GTSRB)](https://benchmark.ini.rub.de/gtsrb_news.html), trained and evaluated
under a leakage-free protocol: the data is split **before** any augmentation,
augmentation happens on the fly on the training partition only, and the
official test set is never used for training or model selection.

**Official test accuracy: 98.58%** for the shipped 48×48 model (seed 42,
12,630 images, never used for training or model selection). The 32×32
configuration over 3 seeds reached 97.79% ± 0.40% (97.94% ± 0.38% with
test-time augmentation) — see Results.

## Why this rewrite: the original notebook leaked data

The original notebook (superseded by this package; still available in the
git history) reported **98.26% validation accuracy**, but that number
is not defensible:

- Augmented copies of class-5 images were generated and **saved into the
  training folder before the train/validation/test split**. An augmented copy
  of an image could therefore land in validation while the original sat in
  training — classic data leakage that inflates the score.
- Augmentation was applied to one class only, with no fixed seed.
- The split used no `random_state` and no stratification.
- The held-out set was never actually evaluated: no `evaluate`, no confusion
  matrix, no per-class report.
- Paths pointed at a personal Google Drive, so the notebook only ran in the
  author's Colab.

This version fixes each point:

| Issue | Fix |
|---|---|
| Augmentation before splitting (leakage) | Split first (track-aware, see Method); augmentation on the fly inside the model, training partition only, never written to disk |
| Augmentation for one class, unseeded | Same seeded augmentation for every training image (rotation/translation/zoom/contrast; no flips — signs are directional) |
| Unseeded, unstratified split | Track-aware ~90/10 train/validation split (whole video tracks), fixed seeds |
| No test evaluation | Evaluation on the official 12,630-image test set (never used for training or model selection), with confusion matrix and per-class precision/recall/F1 |
| Colab/Drive paths | Installable package; dataset downloaded by script with SHA-256 verification, never committed |
| Class imbalance ignored | Inverse-frequency class weights (GTSRB classes differ ~10:1) |
| Results as screenshots | Machine-readable `results/results.json`, CSV tables and figures |

## Dataset

GTSRB (Stallkamp et al., 2011): 39,209 official training images and 12,630
official test images across 43 sign classes, photographed under varying
lighting, distance and occlusion. Images are resized to 32×32 and normalised
inside the model (rescaling to [0, 1]).

`gtsrb-download` fetches the official archives (training images, test images,
test ground truth) from the ERDA public mirror of the benchmark release and
verifies SHA-256 checksums. The dataset is **not** committed to this
repository; it remains the property of its creators and is provided for
research use — see the benchmark site for terms. If you use the data, cite
the original paper (see References).

## Method

- **Split:** track-aware ~90/10 split of the official training set
  (35,219 train / 3,990 validation; 133 of 1,307 video tracks held out),
  before any augmentation. Official training filenames encode the track
  (`<track>_<frame>.ppm`, 30 frames per track), and whole tracks are
  assigned to one side only, so near-duplicate frames of the same physical
  sign cannot straddle the split — the remaining leakage channel of a
  random split. Per-class track counts make the achieved fraction
  approximate (10.2% validation overall).
- **Augmentation (training only, on the fly):** random rotation (±~15°),
  translation (±10%), zoom (±10%) and contrast (±10%) via Keras preprocessing
  layers inside the model; inactive at validation/test/prediction time.
- **Architecture:** three convolutional blocks (32/64/128 filters, batch
  normalisation, ReLU, max-pooling, dropout), global average pooling, a
  128-unit dense layer and a 43-way softmax — 310,411 parameters.
- **Training:** Adam (lr 1e-3, reduce-on-plateau), label smoothing 0.05,
  inverse-frequency class weights, batch size 64, early stopping on
  validation loss (patience 6, best weights restored), 25 epochs
  (reduced from 30 in v1.0.0 for CPU time across seeds; validation had
  plateaued). Repeated for seeds 42, 1 and 7, each with its own
  track-aware split; the shipped model is the seed with the best
  *validation* accuracy (seed 42), never selected on test.
- **Evaluation:** one pass over the official test set per seed; metrics are
  reported as mean ± sample std over the 3 seeds. Deterministic test-time augmentation (8 views:
  ±2 px shifts, brightness ×0.9/×1.1, centre zoom; no flips) and a
  48×48-input ablation (seed 42, 20 epochs) are reported separately.

## Results

| Configuration | Validation accuracy | Official test accuracy |
|---|---:|---:|
| 32×32, 3 seeds (42/1/7), track-aware split | 99.45% ± 0.52% | **97.79% ± 0.40%** |
| 32×32 + test-time augmentation (8 views) | — | 97.94% ± 0.38% |
| **48×48 shipped model (seed 42, 20 epochs)** | 99.50% | **98.58%** |
| MobileNetV2 frozen + head (96×96, seed 42) | 75.89% | 75.28% |
| v1.0.0 for comparison (random split, 30 epochs, seed 42) | 99.85% | 98.09% |

Per-seed test accuracies: 97.71% (seed 42, shipped model), 98.23%
(seed 1), 97.44% (seed 7); macro F1 0.9658 ± 0.0104. TTA helped every
seed (+0.03 to +0.25 points). Since v1.2.0 the 48×48 run is the shipped
main model: its +0.8-point gap over the 32×32 mean suggests input
resolution, not architecture, was the bottleneck. It remains a single
seed at 20 epochs, so the multi-seed 32×32 figures are kept alongside
as the variance estimate. Note the track-aware validation accuracy
(99.45%) is only slightly below the random-split figure (99.85%):
near-duplicate frames were inflating validation, but GTSRB signs are
similar enough across tracks that the effect is small; the honest
internal estimate is now the track-aware one.

Training took ~44 minutes per 32×32 seed and ~78 minutes for the 48×48
run on CPU. Full numbers: [`results/results.json`](results/results.json),
[`results/multi_seed_results.json`](results/multi_seed_results.json),
[`results/per_class_metrics.csv`](results/per_class_metrics.csv),
[`results/classification_report.json`](results/classification_report.json).

Weakest classes of the 32×32 seed-42 model (error analysis below) on the test set: Pedestrians
(class 27, F1 0.667, recall 0.500 on only 60 images), Beware of ice/snow
(class 30, F1 0.752) and Double curve (class 21, F1 0.821) — small-support
warning signs that resemble each other.

## Transfer learning and real photos (v1.2.0)

A frozen ImageNet-pretrained MobileNetV2 (96×96 inputs, 2.26M backbone
parameters) with a trained MLP head, under the same track-aware split
(seed 42) and official test set, reached only **75.28% test accuracy**
(macro F1 0.670; [`results/transfer_mobilenet.json`](results/transfer_mobilenet.json)).
Pretraining alone does not transfer here: without fine-tuning or
augmentation, generic ImageNet features are far weaker than the small
from-scratch CNN trained on the signs themselves.

As a qualitative sanity check, the shipped 48×48 model was run on three
street photographs of German signs downloaded at run time (Stop, Speed
limit 30, No vehicles; centre-cropped, not committed). All three were
classified correctly with 89–96% confidence
([`results/real_photo_check.json`](results/real_photo_check.json)).
Three photos are not a benchmark, but they show the model is not only
memorising benchmark crops. Reproduce both with `gtsrb-transfer`.

## Error analysis (Grad-CAM)

![Grad-CAM examples](results/gradcam_examples.png)

Grad-CAM overlays for correct predictions and weakest-class failures
(example record: [`results/gradcam_examples.json`](results/gradcam_examples.json)).
Correct predictions concentrate on the sign pictogram. The failures are
confusions between visually similar triangular warning signs:
Pedestrians → Beware of ice/snow and Beware of ice/snow → Slippery road,
where the discriminating detail is a small pictogram inside the same red
triangle — exactly the detail 32×32 inputs discard, consistent with the
48×48 gain (the shipped model since v1.2.0). Pedestrians recall is the standout weakness
(30 of 60 test images missed, precision 1.000): the model only predicts
the class when certain, reflecting its tiny training support
(240 images, 8 tracks).

![Example predictions](results/example_predictions.png)

![Training history](results/training_history.png)

![Confusion matrix](results/confusion_matrix.png)

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
gtsrb-download   # official GTSRB archives + SHA-256 verification (~365 MB)
gtsrb-train --epochs 25 --ablation-epochs 20   # 3 seeds + TTA + 48x48 ablation
pytest -q        # synthetic-data tests; no dataset needed
ruff check . && ruff format --check .
```

Predict a single image with the trained model (Keras or ONNX):

```bash
gtsrb-predict path/to/sign.png
gtsrb-predict-onnx path/to/sign.png        # needs the onnx extra
gtsrb-predict-onnx --export                # regenerate results/best_model.onnx
```

The shipped ONNX model (`results/best_model.onnx`, 1.2 MB) matches the
Keras model to a max probability difference of 5.4e-07 on a 64-image
sample. A minimal local Gradio demo (upload an image, top-5 predictions,
ONNX inference) is in `app.py`:

```bash
pip install -e ".[onnx,demo]"
python app.py
```

## Project layout

```text
src/gtsrb/
  classes.py    43 sign names in official class-ID order
  data.py       download (SHA-256 verified), load, track-aware split, class weights
  model.py      CNN with training-only on-the-fly augmentation
  train.py      multi-seed training, TTA, 48x48 ablation, ONNX export
  evaluate.py   confusion matrix and per-class report (NumPy only)
  tta.py        deterministic test-time augmentation views
  gradcam.py    Grad-CAM explanations for error analysis
  onnx_export.py  ONNX export + inference CLI
  plotting.py   training-history, confusion-matrix, Grad-CAM figures
  predict.py    single-image prediction CLI
  transfer.py   MobileNetV2 comparison + real-photo check
app.py          local Gradio demo (ONNX inference)
tests/          split-integrity, augmentation, TTA, Grad-CAM, ONNX tests
results/        results.json/csv, multi-seed tables, figures, Keras+ONNX models
```

## Limitations

- Validation is now track-aware, so near-duplicate frames no longer leak
  across the split; validation accuracy (99.45% ± 0.52%) still exceeds
  test accuracy (97.79% ± 0.40%), reflecting distribution shift between
  the official train and test tracks rather than split leakage.
- Three seeds quantify run-to-run variance (test std 0.40 points) but
  this is not cross-validation; each seed uses its own track-aware split.
- The shipped 48×48 result is a single seed at 20 epochs; a multi-seed
  48×48 evaluation would give its variance, as the 32×32 runs do.
- 25 epochs (20 for the ablation) instead of 30 in v1.0.0, for CPU time
  across seeds; best epochs were 23-25, so a small gain from longer
  training cannot be ruled out.
- No hyperparameter search was performed; the architecture is a solid,
  conventional baseline rather than a tuned optimum.
- GTSRB signs are German and mostly centred in the frame; performance does
  not directly transfer to detection in full road scenes or other countries'
  sign designs.

## References

- Stallkamp, J., Schlipsing, M., Salmen, J., & Igel, C. (2011). The German
  Traffic Sign Recognition Benchmark: A multi-class classification
  competition. *Proceedings of the IEEE International Joint Conference on
  Neural Networks*, 1453–1460.
- Stallkamp, J., Schlipsing, M., Salmen, J., & Igel, C. (2012). Man vs.
  computer: Benchmarking machine learning algorithms for traffic sign
  recognition. *Neural Networks*, 32, 323–332.

## Licence

Code: MIT (see [LICENSE](LICENSE)). Dataset: see the GTSRB benchmark terms;
not redistributed here.
