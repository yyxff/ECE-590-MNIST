import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import TensorDataset, DataLoader, random_split
from tools import save_preprocessed_data, load_preprocessed_data

# --- Step 1: define preprocessing functions ---
def preprocess_mnist_49(raw_dataset):
    # 1. extract raw data (images: 0~255, labels: 0~9)
    x_raw = raw_dataset.data      # shape [N, 28, 28]
    y_raw = raw_dataset.targets   # shape [N]

    # 2. filter: keep only digits 4 and 9
    mask = (y_raw == 4) | (y_raw == 9)
    x_filtered = x_raw[mask]
    y_filtered = y_raw[mask]

    # 3. flatten & normalize
    # reshape [N, 28, 28] -> [N, 784] and convert to float scaled to [0,1]
    x_processed = x_filtered.view(-1, 28*28).float() / 255.0

    # 4. label mapping
    # map: 4 -> positive (1.0), 9 -> negative (0.0)
    y_mapped = (y_filtered == 4).float().unsqueeze(1)

    # wrap into a preprocessed dataset
    return TensorDataset(x_processed, y_mapped)


def preprocess_mnist_full(raw_dataset):
    """Preprocess full MNIST for 10-class classification.

    Steps:
    - extract raw tensors
    - flatten to [N, 784]
    - normalize to [0,1]
    - keep labels as integer class ids 0..9 (LongTensor)
    """
    x_raw = raw_dataset.data
    y_raw = raw_dataset.targets

    # flatten and normalize to [0,1]
    x_processed = x_raw.view(-1, 28*28).float() / 255.0

    # labels as integers 0..9 (no one-hot)
    y_processed = y_raw.long()

    return TensorDataset(x_processed, y_processed)

def main(mode='both'):
    # download raw datasets
    train_raw = datasets.MNIST(root='./data', train=True, download=True)
    test_raw = datasets.MNIST(root='./data', train=False, download=True)

    if mode in ('49', 'both'):
        processed_train_val = preprocess_mnist_49(train_raw)
        processed_test = preprocess_mnist_49(test_raw)

        train_size = int(0.8 * len(processed_train_val))
        val_size = len(processed_train_val) - train_size
        train_ds, val_ds = random_split(processed_train_val, [train_size, val_size])

        SAVE_PATH = "./processed_mnist_49.pt"
        save_preprocessed_data(train_ds, val_ds, processed_test, SAVE_PATH)
        print(f"Saved 4-vs-9 dataset to {SAVE_PATH} (Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(processed_test)})")

    if mode in ('10', 'both'):
        processed_train_val_full = preprocess_mnist_full(train_raw)
        processed_test_full = preprocess_mnist_full(test_raw)

        train_size_full = int(0.8 * len(processed_train_val_full))
        val_size_full = len(processed_train_val_full) - train_size_full
        train_ds_full, val_ds_full = random_split(processed_train_val_full, [train_size_full, val_size_full])

        SAVE_PATH_FULL = "./processed_mnist_10.pt"
        save_preprocessed_data(train_ds_full, val_ds_full, processed_test_full, SAVE_PATH_FULL)
        print(f"Saved full 10-class dataset to {SAVE_PATH_FULL} (Train: {len(train_ds_full)}, Val: {len(val_ds_full)}, Test: {len(processed_test_full)})")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['49', '10', 'both'], default='both',
                        help='Which preprocessed dataset to create: 49 (4-vs-9), 10 (full 10-class), or both')
    args = parser.parse_args()
    main(mode=args.mode)