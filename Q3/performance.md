# Performance Report — Q3

## Model Architecture

Q3 extends the Q2 `paramb_d1_d2` architecture to multiclass classification by replacing the binary output head with a $K$-class linear layer and using Softmax over the logits.

Given input $\mathbf{x} \in \mathbb{R}^{784}$, the forward pass is:

$$\hat{\mathbf{y}} = \text{softmax}\!\left(W\, f\!\left(B\, f(A\mathbf{x}+\boldsymbol{\beta})\right) + \mathbf{b}\right)$$

where:

| Symbol | Definition | Shape |
|--------|-----------|-------|
| $A$, $\boldsymbol{\beta}$ | First linear layer (`Linear(784 → d1, bias=True)`) | $A \in \mathbb{R}^{d_1 \times 784}$, $\boldsymbol{\beta} \in \mathbb{R}^{d_1}$ |
| $B$ | Second linear layer (`Linear(d1 → d2, bias=False)`) | $B \in \mathbb{R}^{d_2 \times d_1}$ |
| $W$, $\mathbf{b}$ | Output layer (`Linear(d2 → K, bias=True)`) | $W \in \mathbb{R}^{K \times d_2}$, $\mathbf{b} \in \mathbb{R}^K$ |
| $f$ | Activation function: **ReLU** | — |
| $K$ | Number of classes: **10** (digits 0–9) | — |

The model outputs raw logits; Softmax is applied implicitly by **CrossEntropyLoss** during training.

Config key: `paramb_<d1>_<d2>_softmax`

### Experiment parameters

| Parameter | Value |
|-----------|-------|
| $d_1$     | 256   |
| $d_2$     | 256   |
| $K$       | 10    |

## Training Configuration

| Parameter               | Value                     |
|------------------------|---------------------------|
| Dataset                 | `processed_mnist_10.pt` (full MNIST, 10 classes) |
| `num_classes`           | 10                        |
| Batch size              | 64                        |
| Learning rate           | 0.05                      |
| Max epochs              | 1000                      |
| Early-stopping patience | 5                         |
| Optimizer               | SGD                       |
| Loss                    | CrossEntropyLoss          |

## Dataset Sizes

| Split      | Samples |
|-----------|---------|
| Train      | 48,000  |
| Validation | 12,000  |
| Test       | 10,000  |

## Test Performance

| Model                  | $d_1$ | $d_2$ | $K$ | Stopped epoch | Test accuracy |
|-----------------------|------|------|-----|--------------|--------------|
| `paramb_256_256_softmax` | 256  | 256  | 10  | 80           | **97.80%**   |

## Training Curve (selected epochs)

| Epoch | Train Loss | Val Loss | Val Acc |
|------|-----------|---------|--------|
| 10   | 0.0614    | 0.0988  | 97.07% |
| 20   | 0.0171    | 0.0860  | 97.52% |
| 30   | 0.0053    | 0.0852  | 97.91% |
| 40   | 0.0025    | 0.0898  | 97.85% |
| 50   | 0.0015    | 0.0944  | 97.87% |
| 60   | 0.0011    | 0.0985  | 97.88% |
| 70   | 0.0008    | 0.1004  | 97.92% |
| 80   | 0.0007    | 0.1028  | 97.89% |
| **80** | — | — | **Early stop** |

## Observations

- The model converges very quickly: train loss drops to near zero by epoch 30, while validation loss plateaus and slightly increases — a sign of overfitting on the training set.
- Early stopping (patience=5) triggers at epoch 80, with best val accuracy of ~97.92% at epoch 70.
- Test accuracy of **97.80%** is competitive for a two-hidden-layer MLP on full MNIST with SGD.
- Compared to Q2 (binary 4 vs 9, ~98.7–98.8%), the harder 10-class task achieves slightly lower accuracy as expected.
