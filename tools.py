import os
import torch

def save_preprocessed_data(train_ds, val_ds, test_ds, path):
    # Pack multiple datasets into a single dictionary and save
    data_to_save = {
        'train': train_ds,
        'val': val_ds,
        'test': test_ds
    }
    torch.save(data_to_save, path)
    print(f"Preprocessed data saved to: {path}")

def load_preprocessed_data(path):
    if os.path.exists(path):
        print(f"Loading preprocessed data from local file...")
        data = torch.load(path, weights_only=False)
        return data['train'], data['val'], data['test']
    else:
        return None