# Homework 3 Report

## Q1 — Logistic Regression (Linear Classifier)

### (a) Setup

Input: 28×28 MNIST images flattened to $\mathbf{x} \in \mathbb{R}^{784}$.
Model: $p(Y=4 \mid X=\mathbf{x}) = \sigma(\mathbf{w}^\top \mathbf{x} + b)$, with $\mathbf{w} \in \mathbb{R}^{784}$, $b \in \mathbb{R}$.
Loss: BCELoss. Optimizer: SGD, batch size 64, up to 1000 epochs, early stopping (patience=5).

Dataset split (digit 4 vs digit 9 only):

| Split | Samples |
|-------|---------|
| Train | 9,432 |
| Val   | 2,359 |
| Test  | 1,991 |

### (b) Performance

Test accuracy: **97.04%** (early stopped at epoch 151).
Learned weight map $\mathbf{w}$ reshaped to 28×28 is shown in ![Learned weight map](Q1/weight_image.png)
Full details: [Q1/performance.md](Q1/performance.md).

### (c) Code & Reproduction

Models defined in [models.py](models.py) (`linear`), training in [train.py](train.py), evaluation in [test.py](test.py).

```bash
python3 run_experiments.py --config Q1/config.json   # train
python3 test.py --config Q1/config.json              # evaluate
```

---

## Q2 — Multilayer Perceptron (Binary Classification)

### (a) Setup

Model: $p(Y=4 \mid X=\mathbf{x}_i) = \sigma(\mathbf{w}^\top \mathbf{z}_i + b)$,
where $\mathbf{z}_i = B \cdot f(A\mathbf{x}_i + \boldsymbol{\beta})$.

- $A \in \mathbb{R}^{d_1 \times 784}$ (with bias $\boldsymbol{\beta}$), $B \in \mathbb{R}^{d_2 \times d_1}$ (no bias), $\mathbf{w} \in \mathbb{R}^{d_2}$, $b \in \mathbb{R}$
- Activation $f$: **ReLU**
- Three $(d_1, d_2)$ configurations tested: $(256,128)$, $(256,256)$, $(512,256)$
- Loss: BCELoss. Optimizer: SGD, batch size 64, lr 0.01, early stopping patience 5.

### (b) Performance

| Config | $d_1$ | $d_2$ | Stopped epoch | Test accuracy |
|--------|------|------|--------------|--------------|
| `paramb_256_128` | 256 | 128 | 220 | 98.69% |
| `paramb_256_256` | 256 | 256 | 220 | 98.79% |
| `paramb_512_256` | 512 | 256 | 230 | 98.79% |

Best: **98.79%**. Full details: [Q2/performance.md](Q2/performance.md).

#### It seems like the d2 has more influences on accurarcy than d1

### (c) Code & Reproduction

`ParamMLP` class in [models.py](models.py).

```bash
python3 run_experiments.py --config Q2/paramb_256_256/config.json
python3 test.py --config Q2/paramb_256_256/config.json
```

---

## Q3 — MLP with Softmax (10-Class Classification)

### (a) Setup

Model: $p(Y=y \mid X=\mathbf{x}_i) = \dfrac{\exp(\mathbf{w}_y^\top \mathbf{z}_i + b_y)}{\sum_{c=0}^{9} \exp(\mathbf{w}_c^\top \mathbf{z}_i + b_c)}$,
where $\mathbf{z}_i = B \cdot f(A\mathbf{x}_i + \boldsymbol{\beta})$ as in Q2.

- Same MLP structure as Q2 with $(d_1, d_2) = (256, 256)$
- Output layer: $W \in \mathbb{R}^{10 \times d_2}$, $\mathbf{b} \in \mathbb{R}^{10}$ (raw logits, softmax via CrossEntropyLoss)
- Activation $f$: **ReLU**
- Loss: CrossEntropyLoss. Optimizer: SGD, batch size 64, lr 0.05, early stopping patience 5.

Dataset: full 10-class MNIST (48,000 train / 12,000 val / 10,000 test).

### (b) Performance

Test accuracy: **97.80%** (early stopped at epoch 80).
Full details and training curve: [Q3/performance.md](Q3/performance.md).

### (c) Code & Reproduction

`ParamMLPSoftmax` class in [models.py](models.py).

```bash
python3 run_experiments.py --config Q3/config.json
python3 test.py --config Q3/config.json
```

---

## Q4 — Skip Connections + Layer Normalization

### (a) Setup

Extends Q3 by adding pre-norm LayerNorm before each linear layer and a skip connection from the raw input $\mathbf{x}$ to the output of the second hidden layer. $d_2$ is fixed to 784 to match input dimension, enabling a parameter-free skip addition.

Architecture:

```
x [N, 784] ──────────────────────────────────┐
│                                             │  (skip)
LayerNorm(784) → A → ReLU → h1 [N, d1]      │
                                             │
LayerNorm(d1)  → B         → h2 [N, 784]    │
                  └──── ⊕ ──────────────────┘
                h_out [N, 784]
                     │
               LayerNorm(784) → W → logits [N, 10]
```

- $(d_1, d_2) = (256, 784)$
- Same training config as Q3 (lr 0.05, batch 64, patience 5).

### (b) Performance

Test accuracy: **97.92%** (+0.12pp vs Q3 97.80%), early stopped at epoch 70.
Full comparison: [Q4/performance.md](Q4/performance.md).

### (c) Code & Reproduction

`SkipNormMLP` class in [models.py](models.py).

```bash
python3 run_experiments.py --config Q4/config.json
python3 test.py --config Q4/config.json
```
