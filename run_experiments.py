import json
import argparse
import os
from train import train


def run_one(config_path='experiments.json', dry_run=False, verbose=False):
    """Run a single experiment. `config_path` can be either:
    - a directory containing `config.json`, or
    - a JSON file describing one experiment.

    The JSON must be an object with fields like `model`, `data`, `batch_size`, `lr`, `epochs`, `patience`, `output_dir`.
    """
    # load from directory
    if os.path.isdir(config_path):
        cfg_file = os.path.join(config_path, 'config.json')
        if not os.path.exists(cfg_file):
            raise FileNotFoundError(f"No config.json found in directory {config_path}")
        with open(cfg_file, 'r') as f:
            e = json.load(f)
        name = e.get('name', os.path.basename(config_path))
        config_dir = config_path
    else:
        # assume a single-experiment JSON file
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Config file not found: {config_path}")
        with open(config_path, 'r') as f:
            e = json.load(f)
        # if user accidentally provided a multi-experiment JSON, inform them
        if isinstance(e, dict) and 'experiments' in e:
            raise ValueError("Provided JSON contains multiple experiments; supply a single-experiment JSON or a directory with config.json")
        if not isinstance(e, dict):
            raise ValueError("Config JSON must be an object describing one experiment")
        name = e.get('name', os.path.basename(config_path))
        config_dir = os.path.dirname(os.path.abspath(config_path))

    if verbose:
        print(f"Loaded config for experiment: {name}")
        print(e)

    if dry_run:
        print('Dry-run: would call train with above configuration')
        return
    # final output dir is the config directory (do not include `name` in path)
    final_output_dir = config_dir

    # allow model filename to be configured in config.json
    model_filename = e.get('model_filename', 'best_model.pth')
    num_classes = int(e.get('num_classes', 1))

    train(model_name=e.get('model', 'linear'),
          save_path=e.get('data', './processed_mnist_49.pt'),
          batch_size=e.get('batch_size', 64),
          learning_rate=e.get('lr', 0.1),
          epochs=e.get('epochs', 1000),
          patience=e.get('patience', 5),
          output_dir=final_output_dir,
          model_filename=model_filename,
          num_classes=num_classes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='experiments.json', help='path to experiment directory or single-experiment JSON')
    parser.add_argument('--dry-run', action='store_true', help='show configuration without running')
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args()

    run_one(config_path=args.config, dry_run=args.dry_run, verbose=args.verbose)


if __name__ == '__main__':
    main()
