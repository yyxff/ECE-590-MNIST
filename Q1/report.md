# Model Setup Report

Summary of how the MNIST (4 vs 9) binary classifier was prepared and trained.

## Data preprocessing
- Source: raw MNIST images from `torchvision.datasets.MNIST`.
- Filtered to include only digits 4 and 9.
- Images flattened from 28x28 to 784 and normalized to [0,1].
- Labels mapped as: 4 -> 1.0 (positive), 9 -> 0.0 (negative).

## Dataset sizes (explicit)
- Training samples: 9,432
- Validation samples: 2,359
- Test samples: 1,991

These counts come from the preprocessing step and are saved in `processed_mnist_49.pt`.

## Model architecture
- Simple linear binary classifier implemented as:
  - `nn.Linear(784, 1)` followed by `nn.Sigmoid()`

## Training configuration
- Loss: Binary Cross Entropy (`BCELoss`)
- Optimizer: SGD with learning rate 0.1
- Batch size: 64
- Early stopping: patience = 5 (best model saved to `best_mnist_49_model.pth`)

## Notes
- Validation is used to select the best model (early stopping); the final saved model is evaluated on the test set.
- If you want the exact training run hyperparameters (total epochs run, final val/test accuracies), I can append the training log details.
