import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
from tools import load_preprocessed_data

SAVE_PATH = "./processed_mnist_49.pt"
train_ds, val_ds, test_ds = load_preprocessed_data(SAVE_PATH)

# set dimension
d = 784 

# initialize parameters theta = (w, b)
# requires_grad=True indicates PyTorch should compute gradients for these tensors
w = torch.randn(d, 1, requires_grad=True) 
b = torch.zeros(1, requires_grad=True)

# 1. define linear model
model = nn.Sequential(
    nn.Linear(784, 1),
    nn.Sigmoid()
)

# set hyperparameters
learning_rate = 0.1
epochs = 1000
batch_size = 64
import argparse
import os
import copy
import torch
import torch.nn as nn
from data import get_dataloaders
from models import get_model
import json


def train(model_name='linear', save_path='./processed_mnist_49.pt', batch_size=64,
    learning_rate=0.1, epochs=1000, patience=5, output_dir='output', model_filename='best_model.pth', num_classes=1):
    # output_dir is the final directory where results should be saved
    final_output = output_dir
    os.makedirs(final_output, exist_ok=True)

    # training log file
    log_path = os.path.join(final_output, 'train.log.md')
    _log = open(log_path, 'w')
    def log(msg):
        print(msg)
        _log.write(msg + '\n')
        _log.flush()

    log(f"model={model_name}  num_classes={num_classes}  lr={learning_rate}  "
        f"batch_size={batch_size}  epochs={epochs}  patience={patience}")

    # data
    train_loader, val_loader, test_loader = get_dataloaders(save_path, batch_size)

    # model
    model = get_model(model_name, num_classes=int(num_classes))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    # training setup
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    if int(num_classes) == 1:
        criterion = nn.BCELoss()
        multiclass = False
    else:
        # use CrossEntropyLoss for multi-class (expects raw logits)
        criterion = nn.CrossEntropyLoss()
        multiclass = True

    best_val_loss = float('inf')
    best_model_state = None
    early_stop_counter = 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            outputs = model(batch_x)
            if multiclass:
                # CrossEntropyLoss expects labels as LongTensor of shape [N]
                loss = criterion(outputs, batch_y.long().squeeze())
            else:
                loss = criterion(outputs, batch_y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        # run validation every 10 epochs
        if epoch % 10 != 0:
            continue

        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for val_x, val_y in val_loader:
                val_x = val_x.to(device)
                val_y = val_y.to(device)
                outputs = model(val_x)
                if multiclass:
                    loss = criterion(outputs, val_y.long().squeeze())
                    preds = torch.argmax(outputs, dim=1)
                    correct += (preds == val_y.long()).sum().item()
                else:
                    loss = criterion(outputs, val_y)
                    preds = (outputs > 0.5).float()
                    correct += (preds == val_y).sum().item()
                val_loss += loss.item()
                total += val_y.size(0)

        avg_train_loss = total_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        val_acc = correct / total

        log(f"Epoch [{epoch}/{epochs}] Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc:.2%}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_model_state = copy.deepcopy(model.state_dict())
            early_stop_counter = 0
        else:
            early_stop_counter += 1
            if early_stop_counter >= patience:
                log(f"Early stopping at epoch {epoch}")
                break

    _log.close()

    # save best model into final_output directory using provided filename
    if best_model_state is not None:
        model_path = os.path.join(final_output, model_filename)
        torch.save(best_model_state, model_path)
        print(f"Saved best model to {model_path}")

        # save metadata (include explicit bias b if present on model)
        meta = {
            'model_filename': model_filename,
            'model_name': model_name,
            'num_classes': int(num_classes)
        }
        try:
            if hasattr(model, 'b'):
                meta['b'] = float(model.b.detach().cpu().item())
        except Exception:
            pass

        meta_path = os.path.join(final_output, 'meta.json')
        try:
            with open(meta_path, 'w') as mf:
                json.dump(meta, mf, indent=2)
            print(f"Saved metadata to {meta_path}")
        except Exception as ex:
            print(f"Failed to save metadata: {ex}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='linear', help='model name: linear|mlp|mlp_small')
    parser.add_argument('--data', default='./processed_mnist_49.pt', help='preprocessed data path')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.1)
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--output-dir', default='output')
    parser.add_argument('--model-filename', default='best_model.pth', help='filename to save the trained model into the output dir')
    parser.add_argument('--num-classes', type=int, default=1, help='number of output classes (1 for binary using Sigmoid+BCE, >1 for CrossEntropyLoss)')
    args = parser.parse_args()

    train(model_name=args.model, save_path=args.data, batch_size=args.batch_size,
          learning_rate=args.lr, epochs=args.epochs, patience=args.patience,
          output_dir=args.output_dir, model_filename=args.model_filename, num_classes=args.num_classes)


if __name__ == '__main__':
    main()