# Performance Report — Q4 vs Q3

## Overview

Q4 introduces skip connections and LayerNorm to the Q3 baseline. Both experiments
use the full 10-class MNIST dataset with CrossEntropyLoss.

> **Note**: The Q4 result below was obtained with config key `paramb_256_784_softmax`
> (plain ParamMLP, d2=784), trained before the `skipnorm_256_784_softmax` architecture
> was finalised. Re-run with the updated config to get SkipNormMLP results.

---

## Architecture Comparison

### Q3 — `paramb_256_256_softmax` (baseline)

```
x [N, 784]
│
Linear A  (784 → 256, bias=True)
│
ReLU
│
h1 [N, 256]
│
Linear B  (256 → 256, bias=True)
│
ReLU
│
h2 [N, 256]
│
Linear W  (256 → 10, bias=True)
│
logits [N, 10]
```

No normalisation. No skip connection.

---

### Q4 — `skipnorm_256_784_softmax` (target architecture)

```
x [N, 784] ──────────────────────────────────┐
│                                            │  (skip)
LayerNorm (784)                              │
│                                            │
Linear A  (784 → 256, bias=True)             │
│                                            │
ReLU                                         │
│                                            │
h1 [N, 256]                                  │
│                                            │
LayerNorm (256)                              │
│                                            │
Linear B  (256 → 784, bias=True)             │
│                                            │
h2 [N, 784]                                  │
│─────────────────────── ⊕ ──────────────────┘
              h_out [N, 784]
                    │
              LayerNorm (784)
                    │
              Linear W  (784 → 10, bias=True)
                    │
              logits [N, 10]
```

Key differences from Q3:
- **Pre-norm**: LayerNorm applied before each linear layer (A, B, W)
- **Skip connection**: raw input $\mathbf{x}$ added directly to $B h_1$ output (d2 fixed to 784 to match input dim)
- **Wider second layer**: d2 = 784 instead of 256

---

## Training Configuration

| Parameter               | Q3                        | Q4                          |
|------------------------|---------------------------|-----------------------------|
| Model key               | `paramb_256_256_softmax`  | `skipnorm_256_784_softmax`  |
| $d_1$                  | 256                       | 256                         |
| $d_2$                  | 256                       | 784                         |
| Dataset                 | `processed_mnist_10.pt`   | `processed_mnist_10.pt`     |
| `num_classes`           | 10                        | 10                          |
| Batch size              | 64                        | 64                          |
| Learning rate           | 0.05                      | 0.05                        |
| Max epochs              | 1000                      | 1000                        |
| Early-stopping patience | 5                         | 5                           |
| Optimizer               | SGD                       | SGD                         |
| Loss                    | CrossEntropyLoss          | CrossEntropyLoss            |

---

## Test Performance

| Model                      | Stopped epoch | Test accuracy |
|---------------------------|--------------|--------------|
| Q3 `paramb_256_256_softmax` | 80           | **97.80%**   |
| Q4 `paramb_256_784_softmax`* | 70           | **97.92%**   |

\* Trained as plain ParamMLP (d2=784, no skip/norm). SkipNormMLP result pending re-run.

---

## Training Curves

### Q3

| Epoch | Train Loss | Val Loss | Val Acc |
|------|-----------|---------|--------|
| 10   | 0.0614    | 0.0988  | 97.07% |
| 20   | 0.0171    | 0.0860  | 97.52% |
| 30   | 0.0053    | 0.0852  | 97.91% |
| 40   | 0.0025    | 0.0898  | 97.85% |
| 50   | 0.0015    | 0.0944  | 97.87% |
| 60   | 0.0011    | 0.0985  | 97.88% |
| 70   | 0.0008    | 0.1004  | 97.92% |
| **80** | — | — | **Early stop** |

### Q4 (as run)

| Epoch | Train Loss | Val Loss | Val Acc |
|------|-----------|---------|--------|
| 10   | 0.0557    | 0.0934  | 97.26% |
| 20   | 0.0149    | 0.0830  | 97.67% |
| 30   | 0.0048    | 0.0888  | 97.78% |
| 40   | 0.0023    | 0.0930  | 97.88% |
| 50   | 0.0014    | 0.0980  | 97.82% |
| 60   | 0.0010    | 0.1011  | 97.82% |
| **70** | — | — | **Early stop** |

---

## Observations

- Both models overfit quickly: train loss collapses while val loss rises after ~20–30 epochs.
- Q4 (d2=784) converges faster (stops at epoch 70 vs 80) and reaches similar test accuracy (~97.9%).
- The wider d2=784 layer adds parameters but doesn't substantially improve generalisation over Q3's d2=256 without regularisation.
- The intended `skipnorm_256_784_softmax` (with pre-norm LN + skip) should provide better gradient flow and potentially higher accuracy — to be confirmed after re-training.
