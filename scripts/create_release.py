import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any

from export import FORMATS
import jsonschema
import torch
from ultralytics import YOLO
import yaml

SCHEMA_VERSION = 1
SCHEMA_PATH = Path(f'manifest/v{SCHEMA_VERSION}/manifest.schema.json')

# Used by github_release.py as the GitHub release description (not uploaded)
NOTES_FILENAME = 'release_notes.md'


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def dataset_id(model: str) -> str:
    with open(f'datasets/sources/{model}.yaml') as f:
        sources = yaml.safe_load(f)['sources']
    return '+'.join(
        f'roboflow:{s["workspace"]}/{s["project"]}@v{s["version"]}' for s in sources
    )


def base_model_info(base_path: str) -> dict[str, Any]:
    """
    Describe the weights a model was trained from.

    A file from an earlier release (with its manifest.json beside it, listing
    the file with the same hash) is recorded by that release's name and
    version. Anything else, such as yolov8n.pt, is recorded by filename.
    """
    path = Path(base_path)
    info: dict[str, Any] = {'name': path.name}

    if not path.is_file():
        # Can't hash or trace a file that is no longer here, so keep the name
        print(f'Warning: base model {base_path} not found; recording name only')
        return info

    info['sha256'] = sha256(path)

    manifest_path = path.parent / 'manifest.json'
    if manifest_path.is_file():
        base_manifest = json.loads(manifest_path.read_text())
        listed = {f['filename']: f['sha256'] for f in base_manifest.get('files', [])}
        if listed.get(path.name) == info['sha256']:
            info['name'] = base_manifest['name']
            info['version'] = base_manifest['version']
        else:
            print(
                f'Warning: {path} does not match the hash in {manifest_path}; '
                'recording it as a plain file'
            )

    return info


def make_manifest(model: str, version: str, release_path: Path) -> dict[str, Any]:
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
        'dataset': dataset_id(model),
        'base_model': base_model_info(ckpt['train_args']['model']),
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
    return manifest


def format_base_model(base_model: dict[str, Any]) -> str:
    """Render a base_model entry for the release notes."""
    if 'version' in base_model:
        return f'{base_model["name"]} v{base_model["version"]}'
    return f'`{base_model["name"]}`'


def write_release_notes(
    model_path: Path, manifest: dict[str, Any], release_path: Path
) -> None:
    """Evaluate the model on the val split and write a per-class metrics table."""
    ckpt = torch.load(model_path, map_location='cpu', weights_only=False)
    data = ckpt['train_args']['data']

    model = YOLO(model_path)
    # The metrics object doesn't keep the total image count, so read it from the
    # validator when it finishes
    seen: list[int] = []
    model.add_callback('on_val_end', lambda validator: seen.append(validator.seen))

    # Keep Ultralytics' output folder out of runs/
    with tempfile.TemporaryDirectory() as tmp:
        results = model.val(
            data=data, split='val', plots=False, project=tmp, name='val'
        )

    box = results.box
    rows = [
        '| Class | Images | Instances | Precision | Recall | mAP50 | mAP50-95 |',
        '|---|---:|---:|---:|---:|---:|---:|',
        f'| **all** | {seen[0]} | {int(results.nt_per_class.sum())} '
        f'| {box.mp:.3f} | {box.mr:.3f} '
        f'| {box.map50:.3f} | {box.map:.3f} |',
    ]
    for class_id, name in enumerate(manifest['classes']):
        images = int(results.nt_per_image[class_id])
        instances = int(results.nt_per_class[class_id])
        if class_id in results.ap_class_index:
            i = list(results.ap_class_index).index(class_id)
            p, r, ap50, ap = box.class_result(i)
            scores = f'{p:.3f} | {r:.3f} | {ap50:.3f} | {ap:.3f}'
        else:
            # No examples of this class in the val split, so no score
            scores = '— | — | — | —'
        rows.append(f'| {name} | {images} | {instances} | {scores} |')

    notes = [
        f'Trained on commit {manifest["training_commit"]} with Ultralytics '
        f'{manifest["ultralytics_version"]}.',
        '',
        f'- Dataset: `{manifest["dataset"]}`',
        f'- Base model: {format_base_model(manifest["base_model"])}',
        f'- Input size: {manifest["imgsz"][0]}x{manifest["imgsz"][1]}',
        '',
        '## Validation metrics',
        '',
        *rows,
        '',
    ]
    (release_path / NOTES_FILENAME).write_text('\n'.join(notes) + '\n')


def main(model: str, version: str, weights: Path | None = None) -> Path:
    """
    Build releases/<model>-<version>/ and return its path.

    weights is the best.pt to release, with its exported formats beside it.
    Defaults to runs/<model>/weights/best.pt.
    """
    if weights is None:
        weights = Path(f'runs/{model}/weights/best.pt')

    release_name = f'{model}-{version}'

    release_path = Path('releases')
    release_path /= release_name

    release_path.mkdir(parents=True, exist_ok=True)

    # Copy files
    shutil.copy2(weights, release_path / f'{model}.pt')
    for file_format in FORMATS:
        shutil.copy2(
            weights.with_suffix(f'.{file_format}'),
            release_path / f'{model}.{file_format}',
        )
    manifest = make_manifest(model, version, release_path)
    write_release_notes(release_path / f'{model}.pt', manifest, release_path)
    shutil.copy2(f'manifest/v{SCHEMA_VERSION}/manifest.schema.json', release_path)

    print('Release path:', release_path)
    return release_path


if __name__ == '__main__':
    if len(sys.argv) not in (3, 4):
        sys.exit(
            f'Usage: {sys.argv[0]} <model> <version> [weights] '
            '(eg. bouy v1.0.0 runs/bouy-2/weights/best.pt)'
        )
    if not sys.argv[2].startswith('v'):
        sys.exit(f'Usage: <version> {sys.argv[2]} must start with v')
    main(
        sys.argv[1],
        sys.argv[2],
        Path(sys.argv[3]) if len(sys.argv) == 4 else None,
    )
