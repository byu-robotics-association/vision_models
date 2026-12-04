import hashlib
import json
from pathlib import Path
import shutil
import sys

from export import FORMATS
import jsonschema
import torch
import yaml

SCHEMA_VERSION = 1
SCHEMA_PATH = Path(f'manifest/v{SCHEMA_VERSION}/manifest.schema.json')


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def dataset_id() -> str:
    with open('datasets/sources.yaml') as f:
        sources = yaml.safe_load(f)['sources']
    return '+'.join(
        f'roboflow:{s["workspace"]}/{s["project"]}@v{s["version"]}' for s in sources
    )


def make_manifest(model: str, version: str, release_path: Path) -> None:
    ckpt = torch.load(
        release_path / f'{model}.pt', map_location='cpu', weights_only=False
    )
    # Ultralytics strips the final best.pt: the EMA weights move to 'model' and
    # 'ema' is set to None. Mid-training checkpoints still have 'ema'.
    names = (ckpt.get('ema') or ckpt['model']).names
    imgsz = ckpt['train_args']['imgsz']
    metrics = ckpt['train_metrics']

    manifest = {
        'schema_version': SCHEMA_VERSION,
        'name': model,
        'version': version.removeprefix('v'),
        # Must be sorted
        'classes': [names[i] for i in sorted(names)],
        # If just one number, it's square
        'imgsz': [imgsz, imgsz] if isinstance(imgsz, int) else list(imgsz),
        'dataset': dataset_id(),
        'training_commit': ckpt['git']['commit'],
        'ultralytics_version': ckpt['version'],
        'metrics': {
            'map50': metrics['metrics/mAP50(B)'],
            'map50_95': metrics['metrics/mAP50-95(B)'],
        },
        'files': [
            {'filename': p.name, 'sha256': sha256(p)}
            for p in sorted(release_path.iterdir())
            if p.suffix in ('.pt', *(f'.{fmt}' for fmt in FORMATS))
        ],
    }

    schema = json.loads(SCHEMA_PATH.read_text())
    jsonschema.validate(manifest, schema)  # raises ValidationError if invalid
    (release_path / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


def main(model: str, version: str) -> None:
    release_name = f'{model}-{version}'

    release_path = Path('releases')
    release_path /= release_name

    release_path.mkdir(parents=True, exist_ok=True)

    # Copy files
    shutil.copy2(f'runs/{model}/weights/best.pt', release_path / f'{model}.pt')
    for file_format in FORMATS:
        shutil.copy2(
            f'runs/{model}/weights/best.{file_format}',
            release_path / f'{model}.{file_format}',
        )
    make_manifest(model, version, release_path)
    shutil.copy2(f'manifest/v{SCHEMA_VERSION}/manifest.schema.json', release_path)


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(f'Usage: {sys.argv[0]} <model> <version> (eg. configs/bouy.yaml v1.0)')
    if not sys.argv[2].startswith('v'):
        sys.exit(f'Usage: <version> {sys.argv[2]} must start with v')
    main(sys.argv[1], sys.argv[2])
