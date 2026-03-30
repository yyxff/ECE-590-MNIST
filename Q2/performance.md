# Performance Report — Q2

## Model Architecture

All Q2 experiments use the `paramb_d1_d2` model — a two-layer MLP with an explicit scalar bias term. The activation function $f$ is **ReLU**.

Given input $\mathbf{x} \in \mathbb{R}^{784}$, the forward pass is:

$$\hat{y} = \sigma\!\left(\mathbf{w}^\top f\!\left(B\, f(A\mathbf{x}+\boldsymbol{\beta})\right) + b\right)$$

where:

| Symbol | Definition | Shape |
|--------|-----------|-------|
| $A$, $\boldsymbol{\beta}$ | First linear layer (`Linear(784 → d1, bias=True)`) | $A \in \mathbb{R}^{d_1 \times 784}$, $\boldsymbol{\beta} \in \mathbb{R}^{d_1}$ |
| $B$ | Second linear layer (`Linear(d1 → d2, bias=False)`) | $B \in \mathbb{R}^{d_2 \times d_1}$ |
| $\mathbf{w}$ | Output weight (`Linear(d2 → 1, bias=True)`) | $\mathbf{w} \in \mathbb{R}^{d_2}$ |
| $f$ | Activation function: **ReLU** | — |
| $\sigma$ | Sigmoid | — |

**Loss**: BCELoss (binary classification, digit 4 vs digit 9)

The three experiments vary only in $(d_1, d_2)$:

| Experiment       | $d_1$ | $d_2$ |
|-----------------|------|------|
| `paramb_256_128` | 256  | 128  |
| `paramb_256_256` | 256  | 256  |
| `paramb_512_256` | 512  | 256  |

## Training Configuration

| Parameter               | Value                     |
|------------------------|---------------------------|
| Dataset                 | `processed_mnist_49.pt`   |
| `num_classes`           | 1 (binary: digit 4 vs 9) |
| Batch size              | 64                        |
| Learning rate           | 0.01                      |
| Max epochs              | 1000                      |
| Early-stopping patience | 5                         |
| Optimizer               | SGD                       |

## Dataset Sizes

| Split      | Samples |
|-----------|---------|
| Train      | 9,432   |
| Validation | 2,359   |
| Test       | 1,991   |

## Test Performance

| Model            | $d_1$ | $d_2$ | Stopped epoch | Test accuracy  | Precision | Recall | F1     |
|-----------------|------|------|--------------|---------------|----------|-------|-------|
| `paramb_256_128` | 256  | 128  | 220          | **98.69%**    | 98.58%   | 98.78% | 98.68% |
| `paramb_256_256` | 256  | 256  | 220          | **98.79%**    | 98.98%   | 98.57% | 98.78% |
| `paramb_512_256` | 512  | 256  | 230          | **98.79%**    | 98.78%   | 98.78% | 98.78% |

## Confusion Matrices (test set, 1991 samples)

### `paramb_256_128`

|               | Predicted 4 | Predicted 9 |
|--------------|------------|------------|
| **Actual 4** | 970 (TP)   | 12 (FN)    |
| **Actual 9** | 14 (FP)    | 995 (TN)   |

### `paramb_256_256`

|               | Predicted 4 | Predicted 9 |
|--------------|------------|------------|
| **Actual 4** | 968 (TP)   | 14 (FN)    |
| **Actual 9** | 10 (FP)    | 999 (TN)   |

### `paramb_512_256`

|               | Predicted 4 | Predicted 9 |
|--------------|------------|------------|
| **Actual 4** | 970 (TP)   | 12 (FN)    |
| **Actual 9** | 12 (FP)    | 997 (TN)   |

## Observations

- All three models early-stop well before 1000 epochs (epoch 220–230), confirming quick convergence.
- Doubling $d_2$ from 128 to 256 (with $d_1 = 256$) improves accuracy from 98.69% to 98.79%.
- Increasing $d_1$ from 256 to 512 (with $d_2 = 256$) yields equivalent accuracy (98.79%), with `paramb_512_256` achieving symmetric TP/FP/FN while `paramb_256_256` has fewer FP (10 vs 12).
- Using ReLU as $f$ in both hidden layers enables the model to learn non-linear decision boundaries effectively for this binary task.
