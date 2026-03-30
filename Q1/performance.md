# Performance Report

This file reports test performance and displays the learned weight map for the linear classifier trained to distinguish digit 4 (positive) vs digit 9 (negative).

## Test performance
- Test set size: 1,991 samples
- Test accuracy: 97.04% (from evaluation of `best_mnist_49_model.pth`)

## Training details
- Batch size: 64
- Training run: early stopped at epoch 151 (training loop configured with `epochs = 1000`, early stopping with patience = 5)

## Dataset sizes
- Training samples: 9,432
- Validation samples: 2,359
- Test samples: 1,991

These numbers are taken from `info.md` and the preprocessing printout.

## Learned weight map
- The trained linear layer weight vector `w` has shape `(1, 784)` and has been reshaped to `28x28` for visualization.
- The saved image of the weight map is shown below:

![Learned weight map](weight_image.png)

To regenerate the image run:

```bash
python3 save_weight_image.py
```

If you want me to embed the numeric confusion matrix, precision/recall, or plots of train/val loss across epochs, I can compute and append them.
