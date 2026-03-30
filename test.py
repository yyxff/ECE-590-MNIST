import argparse
import os
import json
import torch
from data import get_dataloaders
from models import get_model


def test(model_path, model_name='linear', data_path='./processed_mnist_49.pt', batch_size=64, num_classes=1):
    train_loader, val_loader, test_loader = get_dataloaders(data_path, batch_size)

    model = get_model(model_name, num_classes=int(num_classes))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Loaded model weights from {model_path}")
    else:
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model.eval()
    correct = 0
    total = 0
    # confusion metrics for binary only
    tp = tn = fp = fn = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            if num_classes == 1:
                preds = (outputs > 0.5).float()
                correct += (preds == labels).sum().item()
                # compute confusion components per batch
                tp += int(((preds == 1) & (labels == 1)).sum().item())
                tn += int(((preds == 0) & (labels == 0)).sum().item())
                fp += int(((preds == 1) & (labels == 0)).sum().item())
                fn += int(((preds == 0) & (labels == 1)).sum().item())
            else:
                # multi-class: outputs are logits [N, C]
                preds = torch.argmax(outputs, dim=1)
                correct += (preds == labels.long()).sum().item()
            total += labels.size(0)

    accuracy = correct / total if total > 0 else 0.0
    print(f"\n--- Test Results ---")
    print(f"Test set size: {total}")
    print(f"Accuracy: {accuracy:.2%}")
    if num_classes == 1:
        precision = tp / (tp + fp) if (tp + fp) > 0 else None
        recall = tp / (tp + fn) if (tp + fn) > 0 else None
        if precision is not None and recall is not None and (precision + recall) > 0:
            f1 = 2 * precision * recall / (precision + recall)
        else:
            f1 = None
    else:
        # for multi-class, don't compute binary confusion matrix
        tp = tn = fp = fn = None
        precision = recall = f1 = None

    metrics = {
        'test_size': total,
        'accuracy': accuracy,
        'tp': tp,
        'tn': tn,
        'fp': fp,
        'fn': fn,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'num_classes': num_classes
    }

    # save metrics next to model file
    model_dir = os.path.dirname(os.path.abspath(model_path))
    metrics_path = os.path.join(model_dir, 'metrics.json')
    try:
        with open(metrics_path, 'w') as mf:
            json.dump(metrics, mf, indent=2)
        print(f"Saved metrics to {metrics_path}")
    except Exception as ex:
        print(f"Failed to save metrics: {ex}")

    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', help='path to experiment directory or single-experiment JSON (optional)')
    parser.add_argument('--model-path', help='direct path to a .pth file (used if --config is not provided)')
    parser.add_argument('--model', default='linear')
    parser.add_argument('--data', default='./processed_mnist_49.pt')
    parser.add_argument('--batch-size', type=int, default=64)
    args = parser.parse_args()

    # If user accidentally passed a JSON config to --model-path, treat it as --config
    if args.model_path and args.model_path.endswith('.json') and not args.config:
        args.config = args.model_path
        args.model_path = None

    # If config is provided, derive model path and other params from it
    if args.config:
        cfg = args.config
        if os.path.isdir(cfg):
            cfg_file = os.path.join(cfg, 'config.json')
            if not os.path.exists(cfg_file):
                raise FileNotFoundError(f"No config.json in directory {cfg}")
            with open(cfg_file, 'r') as f:
                e = json.load(f)
            config_dir = cfg
        else:
            if not os.path.exists(cfg):
                raise FileNotFoundError(f"Config file not found: {cfg}")
            with open(cfg, 'r') as f:
                e = json.load(f)
            config_dir = os.path.dirname(os.path.abspath(cfg))

        model_filename = e.get('model_filename', 'best_model.pth')
        model_path = os.path.join(config_dir, model_filename)
        model_name = e.get('model', args.model)
        data_path = e.get('data', args.data)
        batch_size = e.get('batch_size', args.batch_size)
        num_classes = int(e.get('num_classes', 1))
        test(model_path, model_name=model_name, data_path=data_path, batch_size=batch_size, num_classes=num_classes)
    else:
        if not args.model_path:
            raise ValueError('Either --config or --model-path must be provided')
        test(args.model_path, model_name=args.model, data_path=args.data, batch_size=args.batch_size)


if __name__ == '__main__':
    main()