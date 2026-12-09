from pathlib import Path
import sys

from ultralytics import YOLO
from ultralytics.engine.trainer import BaseTrainer
import yaml

from scripts.github import confirm_clean_tree, confirm_git_state, git


def main(config_arg: str) -> Path:
    """Train a model from a config and return the path to its best.pt."""
    config_path = Path(config_arg)

    with config_path.open('r', encoding='utf-8') as file:
        config = yaml.safe_load(file)

    # These fields are required to run
    for field in ('base_model', 'dataset'):
        if field not in config:
            sys.exit(f'{config_path}: missing required field "{field}"')

    # Load the starting weights named in the config
    model = YOLO(config.pop('base_model'))

    # Every other config key (epochs, imgsz, device, batch, ...) is passed
    # straight through to Ultralytics as a training argument
    model.train(
        data=config.pop('dataset'),
        # Must be absolute: Ultralytics puts a relative project inside its own
        # runs_dir/<task>/ folder (e.g. runs/detect/runs/)
        project=str(Path('runs').resolve()),
        name=config_path.stem,  # Name is the same as the yaml file
        **config,
    )

    # A single dataset always gets a regular trainer (MultiTrainer is only used
    # when data is a list), and only a regular trainer has a best.pt path
    trainer = model.trainer
    if not isinstance(trainer, BaseTrainer):
        raise TypeError(f'Expected a BaseTrainer, got {type(trainer).__name__}')

    # Ultralytics never overwrites a run: if runs/<name> exists it saves to
    # runs/<name>-2, -3, ... so return the path it actually used
    print(f'Best weights: {trainer.best}')
    return Path(trainer.best)


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit(f'Usage: {sys.argv[0]} <config> (eg. configs/bouy.yaml)')

    confirm_clean_tree()
    confirm_git_state(git('rev-parse', 'HEAD'))
    main(sys.argv[1])
