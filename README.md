# Traffic Sign Recognition on GTSRB

A convolutional neural network that classifies German traffic signs into the
43 classes of the [German Traffic Sign Recognition Benchmark
(GTSRB)](https://benchmark.ini.rub.de/gtsrb_news.html), trained and evaluated
under a leakage-free protocol: the data is split **before** any augmentation,
augmentation happens on the fly on the training partition only, and the model
is evaluated exactly once on the official test set.

**Official test accuracy: 98.09%** (12,630 images, never used for
training or model selection).

## Why this rewrite: the original notebook leaked data

The original notebook (`02-Implementation/TrafficSignRecognition_GTSRB.ipynb`,
kept for provenance) reported **98.26% validation accuracy**, but that number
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
| Augmentation before splitting (leakage) | Split first (stratified, seed 42); augmentation on the fly inside the model, training partition only, never written to disk |
| Augmentation for one class, unseeded | Same seeded augmentation for every training image (rotation/translation/zoom/contrast; no flips — signs are directional) |
| Unseeded, unstratified split | Stratified 90/10 train/validation split of the official training set, fixed seed |
| No test evaluation | Single final evaluation on the official 12,630-image test set, with confusion matrix and per-class precision/recall/F1 |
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

- **Split:** stratified 90/10 split of the official training set
  (35,288 train / 3,921 validation), seed 42, before any augmentation.
- **Augmentation (training only, on the fly):** random rotation (±~15°),
  translation (±10%), zoom (±10%) and contrast (±10%) via Keras preprocessing
  layers inside the model; inactive at validation/test/prediction time.
- **Architecture:** three convolutional blocks (32/64/128 filters, batch
  normalisation, ReLU, max-pooling, dropout), global average pooling, a
  128-unit dense layer and a 43-way softmax — 310,411 parameters.
- **Training:** Adam (lr 1e-3, reduce-on-plateau), label smoothing 0.05,
  inverse-frequency class weights, batch size 64, early stopping on
  validation loss (patience 6, best weights restored), max 30 epochs.
- **Evaluation:** one pass over the official test set; per-class metrics and
  the confusion matrix are saved under `results/`.

## Results

| Split | Images | Loss | Accuracy |
|---|---:|---:|---:|
| Validation (from official train) | 3,921 | 0.3959 | 99.85% |
| **Official test** | **12,630** | **0.4556** | **98.09%** |

Macro F1 on the test set: 0.9701; weighted F1: 0.9809.
Training ran 30 epochs (best: 30) in 51 minutes on CPU.
Full numbers: [`results/results.json`](results/results.json),
[`results/per_class_metrics.csv`](results/per_class_metrics.csv),
[`results/classification_report.json`](results/classification_report.json).

Weakest classes on the test set: Pedestrians (class 27, F1 0.819, recall 0.717), Beware of ice/snow (class 30, F1 0.865) and Bicycles crossing (class 29, F1 0.874, precision 0.776) — mostly small-support warning signs that resemble each other.

![Training history](results/training_history.png)

![Confusion matrix](results/confusion_matrix.png)

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
gtsrb-download   # official GTSRB archives + SHA-256 verification (~365 MB)
gtsrb-train      # train, evaluate on the official test set, write results/
pytest -q        # synthetic-data tests; no dataset needed
ruff check . && ruff format --check .
```

Predict a single image with the trained model:

```bash
gtsrb-predict path/to/sign.png
# 1. class 14: Stop (99.12%)
# ...
```

## Project layout

```text
src/gtsrb/
  classes.py    43 sign names in official class-ID order
  data.py       download (SHA-256 verified), load, stratified split, class weights
  model.py      CNN with training-only on-the-fly augmentation
  train.py      training protocol + single official-test evaluation
  evaluate.py   confusion matrix and per-class report (NumPy only)
  plotting.py   training-history, confusion-matrix and example figures
  predict.py    single-image prediction CLI
tests/          split-integrity, augmentation, model and metric tests
results/        results.json/csv, per-class metrics, figures, trained model
02-Implementation/  original notebook, kept for provenance (superseded; see above)
01-Reference Paper/ reference paper PDF from the original project
```

## Limitations

- Validation accuracy (99.85%) is optimistic relative to the official test
  set (98.09%): GTSRB training images come from video tracks, so a random
  split puts near-duplicate frames of the same physical sign on both sides.
  That is why the headline number is the official test accuracy, whose
  images come from separate tracks. A track-aware validation split would be
  a stricter internal estimate.
- A single train/validation split and a single seed; no cross-validation or
  seed variance is reported.
- 32×32 inputs discard detail that larger inputs (e.g. 48×48) would keep;
  published GTSRB systems with bigger inputs, ensembles or test-time
  augmentation reach higher accuracy.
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
