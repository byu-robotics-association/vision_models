from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.engine.results import Results
import yaml

FORMATS: list[str] = ['onnx']

# Number of val images used to compare the original and exported models
NUM_TEST_IMAGES = 20

# Since the models in different formats do math differently, there is a margin of error.
ATOL = 1e-3


def to_numpy(values: torch.Tensor | np.ndarray) -> np.ndarray:
    """Convert a tensor or array to a NumPy array on the CPU."""
    if isinstance(values, torch.Tensor):
        return values.cpu().numpy()
    return np.asarray(values)


def detect(model: YOLO, image: Path, **kwargs: Any) -> dict[str, np.ndarray]:
    """
    Run a model on one image and return its detections as NumPy arrays.

    Returns a dictionary with 'cls' (class IDs), 'boxes' (normalized xyxy) and
    'conf' (confidences), all sorted by confidence like Ultralytics returns them.
    """
    result = list(model.predict(image, device='cpu', verbose=False, **kwargs))[0]
    if not isinstance(result, Results) or result.boxes is None:
        raise TypeError(f'{image.name}: expected detection results from {model}')

    return {
        'cls': to_numpy(result.boxes.cls),
        'boxes': to_numpy(result.boxes.xyxyn),
        'conf': to_numpy(result.boxes.conf),
    }


def compare_models(
    original: YOLO, exported: YOLO, images: list[Path], atol: float = ATOL
) -> list[str]:
    """
    Run both models on the same images and compare their detections.

    Returns a list of mismatch descriptions. An empty list means the models agree.
    """
    problems: list[str] = []

    for image in images:
        # rect=False makes the .pt model use the same fixed square input as the
        # exported model. Otherwise .pt pads less, and the outputs differ for
        # reasons that have nothing to do with the export.
        expected = detect(original, image, rect=False)
        actual = detect(exported, image)

        if len(expected['cls']) != len(actual['cls']):
            problems.append(
                f'{image.name}: {len(expected["cls"])} boxes from original, '
                f'{len(actual["cls"])} from exported'
            )
            continue

        # Both outputs are sorted by confidence, so boxes line up by index
        if not np.array_equal(expected['cls'], actual['cls']):
            problems.append(
                f'{image.name}: classes differ ({expected["cls"]} vs {actual["cls"]})'
            )
            continue

        for name in ('boxes', 'conf'):
            if not np.allclose(expected[name], actual[name], atol=atol):
                max_diff = np.abs(expected[name] - actual[name]).max()
                problems.append(
                    f'{image.name}: {name} differ by up to {max_diff:.2e} '
                    f'(tolerance {atol:.0e})'
                )

    return problems


def val_images_dir(model: YOLO) -> Path:
    """Find the val images of the dataset the model was trained on."""
    data_yaml = Path(model.ckpt['train_args']['data'])
    with data_yaml.open('r', encoding='utf-8') as file:
        data = yaml.safe_load(file)
    return Path(data['path']) / data['val']


def main(model_path: str | Path) -> None:
    model_path = Path(model_path) if isinstance(model_path, str) else model_path
    model = YOLO(model_path)

    images_dir = val_images_dir(model)
    images = (
        sorted(images_dir.iterdir())[:NUM_TEST_IMAGES] if images_dir.is_dir() else []
    )
    if not images:
        raise FileNotFoundError(
            f'No images in {images_dir}. Run scripts/pull_dataset.py first.'
        )

    # Export formats
    model_paths: list[str] = []
    for model_format in FORMATS:
        path = model.export(format=model_format)
        model_paths.append(path)

        # Validate behavior
        problems = compare_models(model, YOLO(path), images)
        if problems:
            print(f'{path} does NOT match the original model:')
            for problem in problems:
                print(f'  {problem}')
            raise SystemExit(1)

        print(f'{path} matches the original model on {len(images)} images')


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit(f'Usage: {sys.argv[0]} <model> (eg. runs/bouy/weights/best.pt)')

    main(sys.argv[1])
