import os
import torch
from torch.utils.data import DataLoader
from tools import load_preprocessed_data

def get_dataloaders(save_path='./processed_mnist_49.pt', batch_size=64):
    data = load_preprocessed_data(save_path)
    if data is None:
        raise FileNotFoundError(f"Preprocessed data not found at {save_path}")
    train_ds, val_ds, test_ds = data
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)
    test_loader = DataLoader(test_ds, batch_size=batch_size)
    return train_loader, val_loader, test_loader

def get_dataset_counts(save_path='./processed_mnist_49.pt'):
    data = load_preprocessed_data(save_path)
    if data is None:
        return None
    train_ds, val_ds, test_ds = data
    try:
        return len(train_ds), len(val_ds), len(test_ds)
    except Exception:
        return None
