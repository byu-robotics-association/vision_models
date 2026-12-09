import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

from export import FORMATS
from github import calculate_new_version, get_latest_version, git, NOTES_FILENAME
import jsonschema
import torch
from ultralytics import YOLO
import yaml

SCHEMA_VERSION = 2
SCHEMA_PATH = Path(f'manifest/v{SCHEMA_VERSION}/manifest.schema.json')
VERSION_PATTERN = re.compile(r'^v\d+\.\d+\.\d+$')

# Config keys left out of the manifest's training.config: base_model and
# dataset have their own fields, and device depends on the machine, not the model
CONFIG_KEYS_RECORDED_ELSEWHERE = {'base_model', 'dataset', 'device'}

# Matches the dataset IDs in a manifest's sources
ROBOFLOW_ID_PATTERN = re.compile(r'^roboflow:([^/]+)/(.+)@v(\d+)$')


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def sources_info(model: str) -> list[dict[str, Any]]:
    """
    Describe the datasets a model is trained on, for the manifest's sources.

    Only fields that change the training data are kept (not notes like
    license). Sorted, so reordering the sources file doesn't look like a change.
    """
    with open(f'datasets/sources/{model}.yaml') as f:
        sources = yaml.safe_load(f)['sources']

    info = [
        {
            'dataset': f'roboflow:{s["workspace"]}/{s["project"]}@v{s["version"]}',
            'use': sorted(s['use']),
            'class_map': dict(s['class_map']),
        }
        for s in sources
    ]
    return sorted(info, key=lambda s: s['dataset'])


def training_config(model: str, training_commit: str) -> dict[str, Any]:
    """
    Read the training config exactly as it was when the model was trained.

    train.py refuses to run with uncommitted changes, so the config at the
    training commit is the one that was used, even if it has changed since.
    """
    path = f'configs/{model}.yaml'
    try:
        text = git('show', f'{training_commit}:{path}')
    except subprocess.CalledProcessError:
        print(
            f'Warning: could not read {path} at commit {training_commit[:8]}; '
            'recording the current file instead'
        )
        text = Path(path).read_text()

    config = yaml.safe_load(text) or {}
    return {
        key: value
        for key, value in config.items()
        if key not in CONFIG_KEYS_RECORDED_ELSEWHERE
    }


def training_info(model: str, ckpt: dict[str, Any]) -> dict[str, Any]:
    """Describe how a model was trained, including how many epochs really ran."""
    results = ckpt['train_results']
    epochs = results['epoch']
    # Ultralytics keeps the weights with the highest fitness, which for
    # detection is mAP50-95. It only replaces them on a strictly higher score,
    # so the best epoch is the first one with the top score.
    scores = results['metrics/mAP50-95(B)']
    best_index = scores.index(max(scores))

    return {
        'config': training_config(model, ckpt['git']['commit']),
        'epochs': ckpt['train_args']['epochs'],
        # Fewer than epochs if early stopping (patience) ended training
        'epochs_trained': epochs[-1],
        'best_epoch': epochs[best_index],
    }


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


def describe_model(model: str, weights: Path) -> dict[str, Any]:
    """
    Read everything the manifest records about a model except its version and files.

    This is all known before the release folder exists, so the version can be
    worked out from it first.
    """
    ckpt = torch.load(weights, map_location='cpu', weights_only=False)
    # Ultralytics strips the final best.pt: the EMA weights move to 'model' and
    # 'ema' is set to None. Mid-training checkpoints still have 'ema'.
    names = (ckpt.get('ema') or ckpt['model']).names
    imgsz = ckpt['train_args']['imgsz']

    return {
        # Must be sorted
        'classes': [names[i] for i in sorted(names)],
        # If just one number, it's square
        'imgsz': [imgsz, imgsz] if isinstance(imgsz, int) else list(imgsz),
        'sources': sources_info(model),
        'base_model': base_model_info(ckpt['train_args']['model']),
        'training': training_info(model, ckpt),
        'training_commit': ckpt['git']['commit'],
        'ultralytics_version': ckpt['version'],
    }


def evaluate_model(weights: Path, classes: list[str]) -> dict[str, Any]:
    """Evaluate a model on the val split of its dataset, overall and per class."""
    ckpt = torch.load(weights, map_location='cpu', weights_only=False)
    data = ckpt['train_args']['data']

    model = YOLO(weights)
    # The metrics object doesn't keep the total image count, so read it from the
    # validator when it finishes
    seen: list[int] = []
    model.add_callback('on_val_end', lambda validator: seen.append(validator.seen))

    # Keep Ultralytics' output folder out of runs/
    with tempfile.TemporaryDirectory() as tmp:
        results = model.val(
            data=data, split='val', plots=False, project=tmp, name='val'
        )

    def scores(p: float, r: float, ap50: float, ap: float) -> dict[str, float]:
        return {
            'precision': round(float(p), 5),
            'recall': round(float(r), 5),
            'map50': round(float(ap50), 5),
            'map50_95': round(float(ap), 5),
        }

    box = results.box
    per_class = []
    for class_id, name in enumerate(classes):
        entry: dict[str, Any] = {
            'class': name,
            'images': int(results.nt_per_image[class_id]),
            'instances': int(results.nt_per_class[class_id]),
        }
        if class_id in results.ap_class_index:
            i = list(results.ap_class_index).index(class_id)
            entry.update(scores(*box.class_result(i)))
        else:
            # No examples of this class in the val split, so no score
            entry.update(dict.fromkeys(('precision', 'recall', 'map50', 'map50_95')))
        per_class.append(entry)

    return {
        'split': 'val',
        'all': {
            'images': seen[0],
            'instances': int(results.nt_per_class.sum()),
            **scores(box.mp, box.mr, box.map50, box.map),
        },
        'per_class': per_class,
    }


def file_format(path: Path) -> str:
    """Name a release file's format: pytorch for .pt, else its export format."""
    return 'pytorch' if path.suffix == '.pt' else path.suffix.removeprefix('.')


def make_manifest(
    model: str,
    version: str,
    description: dict[str, Any],
    metrics: dict[str, Any],
    release_path: Path,
) -> dict[str, Any]:
    """Write and return manifest.json for the files in the release folder."""
    manifest = {
        'schema_version': SCHEMA_VERSION,
        'name': model,
        'version': version.removeprefix('v'),
        **description,
        'metrics': metrics,
        'files': [
            {'filename': p.name, 'format': file_format(p), 'sha256': sha256(p)}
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


def format_source(source: dict[str, Any]) -> str:
    """Render a manifest source for the release notes, linked if possible."""
    splits = ', '.join(source['use'])
    match = ROBOFLOW_ID_PATTERN.match(source['dataset'])
    if not match:
        return f'`{source["dataset"]}` ({splits})'
    workspace, project, version = match.groups()
    url = f'https://universe.roboflow.com/{workspace}/{project}/dataset/{version}'
    return f'[{workspace}/{project} v{version}]({url}) ({splits})'


def format_metrics_row(label: str, entry: dict[str, Any]) -> str:
    """Render one row of the metrics table. Missing scores show as a dash."""
    scores = [
        '—' if entry[key] is None else f'{entry[key]:.3f}'
        for key in ('precision', 'recall', 'map50', 'map50_95')
    ]
    return (
        f'| {label} | {entry["images"]} | {entry["instances"]} | '
        + ' | '.join(scores)
        + ' |'
    )


def write_release_notes(manifest: dict[str, Any], release_path: Path) -> None:
    """Write the release notes (the GitHub release description) from a manifest."""
    metrics = manifest['metrics']
    training = manifest['training']

    if training['epochs_trained'] < training['epochs']:
        epochs = f'{training["epochs_trained"]} of {training["epochs"]} (stopped early)'
    else:
        epochs = str(training['epochs_trained'])

    notes = [
        f'Trained on commit {manifest["training_commit"]} with Ultralytics '
        f'{manifest["ultralytics_version"]}.',
        '',
        '- Datasets:',
        *(f'  - {format_source(source)}' for source in manifest['sources']),
        f'- Base model: {format_base_model(manifest["base_model"])}',
        f'- Input size: {manifest["imgsz"][0]}x{manifest["imgsz"][1]}',
        f'- Epochs: {epochs}, best was epoch {training["best_epoch"]}',
        '',
        f'## Metrics ({metrics["split"]} split)',
        '',
        '| Class | Images | Instances | Precision | Recall | mAP50 | mAP50-95 |',
        '|---|---:|---:|---:|---:|---:|---:|',
        format_metrics_row('**all**', metrics['all']),
        *(format_metrics_row(e['class'], e) for e in metrics['per_class']),
        '',
    ]
    (release_path / NOTES_FILENAME).write_text('\n'.join(notes) + '\n')


def main(model: str, weights: Path | None = None, version: str | None = None) -> Path:
    """
    Build releases/<model>-<version>/ and return its path.

    weights is the best.pt to release, with its exported formats beside it.
    Defaults to runs/<model>/weights/best.pt.

    version (eg. v1.2.0) is normally left out: it's then worked out from the
    model's latest release on GitHub (see calculate_new_version). Pass one only
    to override that.
    """
    if weights is None:
        weights = Path(f'runs/{model}/weights/best.pt')

    # Needed before the version, which depends on what changed
    description = describe_model(model, weights)

    if version is None:
        version = 'v' + '.'.join(map(str, calculate_new_version(model, description)))
        print(f'Version: {version} (worked out from the latest release)')
    else:
        check_version_format(version)
        print(f'Version: {version}')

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
    metrics = evaluate_model(release_path / f'{model}.pt', description['classes'])
    manifest = make_manifest(model, version, description, metrics, release_path)
    write_release_notes(manifest, release_path)
    shutil.copy2(f'manifest/v{SCHEMA_VERSION}/manifest.schema.json', release_path)

    print('Release path:', release_path)
    return release_path


def planned_description(model: str) -> dict[str, Any]:
    """
    Predict the parts of a model's description that decide its version.

    Read from the config and sources files, so it works before training. The
    trained model's classes come from canonical_classes (via the merged
    data.yaml) and its imgsz from the config (Ultralytics' default is 640).
    """
    config_path = Path(f'configs/{model}.yaml')
    sources_path = Path(f'datasets/sources/{model}.yaml')
    for path in (config_path, sources_path):
        if not path.is_file():
            sys.exit(f'{path} not found')

    config = yaml.safe_load(config_path.read_text()) or {}
    sources = yaml.safe_load(sources_path.read_text()) or {}

    imgsz = config.get('imgsz', 640)
    return {
        'classes': list(sources.get('canonical_classes', [])),
        'imgsz': [imgsz, imgsz] if isinstance(imgsz, int) else list(imgsz),
        'sources': sources_info(model),
    }


def ask_yes_no(question: str) -> bool:
    """Ask until the answer is yes or no. Just pressing Enter means yes."""
    answers = {'': True, 'y': True, 'yes': True, 'n': False, 'no': False}
    while True:
        answer = input(f'{question} (Y/n) ')
        try:
            return answers[answer.strip().lower()]
        except KeyError:
            print(f'{answer!r} is not a valid answer. Please enter y or n.')


def confirm_version(model: str, description: dict[str, Any]) -> str:
    """
    Work out the next version, and ask the user to accept it or type another.

    Exits if the user declines and doesn't give a replacement.
    """
    latest = get_latest_version(model)
    version = 'v' + '.'.join(map(str, calculate_new_version(model, description)))

    if latest is None:
        print(f'{model} has no releases yet.')
    else:
        print(f'Latest release: {model}-v{".".join(map(str, latest))}')

    if ask_yes_no(f'Release this as {model}-{version}?'):
        return version

    while True:
        typed = input('Version to use instead (eg. v1.2.0), or blank to quit: ')
        typed = typed.strip()
        if not typed:
            sys.exit('No version chosen. Quitting.')
        if VERSION_PATTERN.match(typed):
            return typed
        print(f'{typed!r} must look like v1.2.3')


def check_version_format(version: str) -> None:
    """Exit unless version looks like v1.2.3."""
    if not VERSION_PATTERN.match(version):
        sys.exit(f'Version {version!r} must look like v1.2.3')


def pop_version_flag(args: list[str]) -> str | None:
    """Remove `--version vX.Y.Z` from args and return the version, if given."""
    if '--version' not in args:
        return None
    index = args.index('--version')
    if index + 1 >= len(args):
        sys.exit('--version needs a value (eg. --version v1.2.0)')
    version = args[index + 1]
    del args[index : index + 2]
    return version


if __name__ == '__main__':
    args = sys.argv[1:]
    version = pop_version_flag(args)
    if len(args) not in (1, 2):
        sys.exit(
            f'Usage: {sys.argv[0]} <model> [weights] [--version vX.Y.Z] '
            '(eg. bouy runs/bouy-2/weights/best.pt)'
        )
    model = args[0]
    weights = Path(args[1]) if len(args) == 2 else Path(f'runs/{model}/weights/best.pt')

    # Settle the version before doing any work
    if version is None:
        version = confirm_version(model, describe_model(model, weights))
    else:
        check_version_format(version)

    main(model, weights, version)
