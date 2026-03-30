# MNIST Classification Pipeline

PyTorch-based pipeline covering four experiments on MNIST:
- **Q1** Logistic regression (linear model, 4 vs 9)
- **Q2** Binary MLP with parametric hidden layers (4 vs 9)
- **Q3** 10-class softmax MLP
- **Q4** 10-class MLP with skip connection + LayerNorm

---

## Project Structure

```
hk3/
├── setup.py              # Download & preprocess MNIST → .pt files
├── data.py               # DataLoader factory (reads .pt files)
├── models.py             # Model definitions + get_model() factory
├── train.py              # Training loop with early stopping
├── test.py               # Evaluation on test set → metrics.json
├── run_experiments.py    # Load config.json and call train()
├── tools.py              # save/load_preprocessed_data helpers
├── visualize.py          # Visualize learned weights (Q1)
│
├── requirements.txt
├── report.md / report.pdf
│
├── Q1/
│   ├── config.json       # Experiment config for Q1
│   ├── performance.md    # Analysis / results writeup
│   ├── metrics.json      # Test accuracy output
│   ├── meta.json         # Training metadata (best epoch, val loss…)
│   ├── train.log.md      # Per-epoch training log
│   └── weight_image.png  # Visualization of logistic regression weights
│
├── Q2/
│   ├── config_template.json       # Template for binary MLP configs
│   ├── performance.md
│   ├── paramb_256_128/            # Experiment: hidden dims 256→128
│   │   ├── config.json
│   │   ├── metrics.json
│   │   ├── meta.json
│   │   └── train.log.md
│   ├── paramb_256_256/
│   └── paramb_512_256/
│
├── Q3/
│   ├── config.json       # 10-class softmax MLP (256→256)
│   ├── metrics.json
│   ├── meta.json
│   ├── train.log.md
│   └── performance.md
│
└── Q4/
    ├── config.json       # Skip-connection + LayerNorm MLP
    ├── metrics.json
    ├── meta.json
    ├── train.log.md
    └── performance.md
```

---

## Setup

```bash
pip install -r requirements.txt

# Download MNIST and preprocess into .pt files
python3 setup.py --mode both      # creates processed_mnist_49.pt and processed_mnist_10.pt
# --mode 49   → only 4-vs-9 binary dataset
# --mode 10   → only full 10-class dataset
```

---

## Model Keys (models.py)

| Key pattern | Class | Task |
|---|---|---|
| `linear` | Logistic regression | Binary (4 vs 9) |
| `paramb_<d1>_<d2>` | `ParamMLP` | Binary (4 vs 9) |
| `paramb_<d1>_<d2>_softmax` | `ParamMLPSoftmax` | 10-class |
| `skipnorm_<d1>_<d2>_softmax` | `SkipNormMLP` | 10-class, skip + LN |

---

## config.json Fields

```json
{
  "name":        "experiment name",
  "model":       "model key (see table above)",
  "num_classes": 1,
  "data":        "./processed_mnist_49.pt",
  "batch_size":  64,
  "lr":          0.01,
  "epochs":      1000,
  "patience":    5
}
```

- `num_classes=1` → binary (`BCELoss` + sigmoid)
- `num_classes=10` → multiclass (`CrossEntropyLoss`, raw logits)

---

## Running Experiments

```bash
# Train using a config directory (reads config.json inside)
python3 run_experiments.py --config Q1/

# Train from an explicit JSON file
python3 run_experiments.py --config Q2/paramb_256_128/config.json

# Dry-run (print config without training)
python3 run_experiments.py --config Q1/ --dry-run
```

Outputs saved alongside `config.json`:
- `best_model.pth` — best checkpoint (gitignored)
- `meta.json` — best epoch, final val loss/acc
- `train.log.md` — per-epoch log

---

## Testing

```bash
# Evaluate on test set (reads config.json in the directory)
python3 test.py --config Q1/
python3 test.py --config Q2/paramb_256_256/
python3 test.py --config Q3/
python3 test.py --config Q4/
```

Writes `metrics.json` with test accuracy (and TP/FP/FN/TN for binary).

---

## Quick Reproduction

```bash
# 1. Preprocess
python3 setup.py --mode both

# 2. Train all four experiments
python3 run_experiments.py --config Q1/
python3 run_experiments.py --config Q2/paramb_256_128/
python3 run_experiments.py --config Q2/paramb_256_256/
python3 run_experiments.py --config Q2/paramb_512_256/
python3 run_experiments.py --config Q3/
python3 run_experiments.py --config Q4/

# 3. Evaluate
python3 test.py --config Q1/
python3 test.py --config Q2/paramb_256_128/
python3 test.py --config Q2/paramb_256_256/
python3 test.py --config Q2/paramb_512_256/
python3 test.py --config Q3/
python3 test.py --config Q4/

# 4. (Optional) Visualize Q1 weights
python3 visualize.py
```
