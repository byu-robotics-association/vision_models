import json
from pathlib import Path
import sys

import jsonschema
import pytest

# The scripts import their sibling modules by bare name (eg. `from github
# import ...`), so the scripts folder must be importable directly
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import create_release  # noqa: E402
from github import change_level  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
EXAMPLE = json.loads((REPO / 'manifest/v2/manifest.example.json').read_text())
SCHEMA = json.loads((REPO / 'manifest/v2/manifest.schema.json').read_text())

SOURCES = [
    {
        'dataset': 'roboflow:ws/a@v1',
        'use': ['train', 'val'],
        'class_map': {'0': 'red_buoy', '1': None},
    }
]
V2 = {
    'schema_version': 2,
    'classes': ['red_buoy'],
    'imgsz': [640, 640],
    'sources': SOURCES,
}
V1 = {
    'schema_version': 1,
    'classes': ['red_buoy'],
    'imgsz': [640, 640],
    'dataset': 'roboflow:ws/a@v1',
}
NEW = {'classes': ['red_buoy'], 'imgsz': [640, 640], 'sources': SOURCES}


def changed_sources(**changes: object) -> dict:
    return {**NEW, 'sources': [{**SOURCES[0], **changes}]}


# --- change_level -----------------------------------------------------------


def test_same_everything_is_patch() -> None:
    assert change_level(V2, NEW) == 'patch'


def test_classes_change_is_major() -> None:
    assert change_level(V2, {**NEW, 'classes': ['green_buoy']}) == 'major'


def test_imgsz_change_is_major() -> None:
    assert change_level(V2, {**NEW, 'imgsz': [1280, 1280]}) == 'major'


def test_class_map_change_is_minor() -> None:
    new = changed_sources(class_map={'0': 'red_buoy', '1': 'red_buoy'})
    assert change_level(V2, new) == 'minor'


def test_use_change_is_minor() -> None:
    assert change_level(V2, changed_sources(use=['train'])) == 'minor'


def test_dataset_version_change_is_minor() -> None:
    assert change_level(V2, changed_sources(dataset='roboflow:ws/a@v2')) == 'minor'


def test_v1_same_dataset_is_patch() -> None:
    # v1 never recorded class_map, so a mapping change can't be seen
    new = changed_sources(class_map={'0': 'red_buoy', '1': 'red_buoy'})
    assert change_level(V1, new) == 'patch'


def test_v1_reordered_datasets_is_patch() -> None:
    last = {**V1, 'dataset': 'roboflow:ws/b@v1+roboflow:ws/a@v1'}
    new = {
        **NEW,
        'sources': [SOURCES[0], {**SOURCES[0], 'dataset': 'roboflow:ws/b@v1'}],
    }
    assert change_level(last, new) == 'patch'


def test_v1_different_dataset_is_minor() -> None:
    assert change_level(V1, changed_sources(dataset='roboflow:ws/a@v2')) == 'minor'


# --- training_info ----------------------------------------------------------


def make_ckpt(scores: list[float], epochs: int) -> dict:
    return {
        'train_args': {'epochs': epochs},
        'train_results': {
            'epoch': list(range(1, len(scores) + 1)),
            'metrics/mAP50-95(B)': scores,
        },
        'git': {'commit': 'a' * 40},
    }


@pytest.fixture
def config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        create_release, 'training_config', lambda model, commit: {'epochs': 15}
    )


def test_early_stop(config: None) -> None:
    info = create_release.training_info('m', make_ckpt([0.1, 0.5, 0.3], epochs=15))
    assert info == {
        'config': {'epochs': 15},
        'epochs': 15,
        'epochs_trained': 3,
        'best_epoch': 2,
    }


def test_best_epoch_is_first_of_a_tie(config: None) -> None:
    # Ultralytics only replaces best.pt on a strictly higher score
    info = create_release.training_info('m', make_ckpt([0.1, 0.5, 0.5], epochs=3))
    assert info['best_epoch'] == 2


def test_training_config_leaves_out_recorded_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text = 'base_model: x.pt\ndataset: d.yaml\ndevice: mps\nepochs: 15\npatience: 10\n'
    monkeypatch.setattr(create_release, 'git', lambda *args: text)
    assert create_release.training_config('m', 'a' * 40) == {
        'epochs': 15,
        'patience': 10,
    }


# --- files and release notes ------------------------------------------------


def test_file_format() -> None:
    assert create_release.file_format(Path('bouy.pt')) == 'pytorch'
    assert create_release.file_format(Path('bouy.onnx')) == 'onnx'


def test_sources_info_is_sorted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / 'datasets/sources').mkdir(parents=True)
    (tmp_path / 'datasets/sources/m.yaml').write_text(
        """
sources:
  - {name: b, workspace: ws, project: b, version: 1, license: x,
     use: [val, train], class_map: {'0': red_buoy}}
  - {name: a, workspace: ws, project: a, version: 2,
     use: [train], class_map: {'0': null}}
"""
    )
    monkeypatch.chdir(tmp_path)
    assert create_release.sources_info('m') == [
        {'dataset': 'roboflow:ws/a@v2', 'use': ['train'], 'class_map': {'0': None}},
        {
            'dataset': 'roboflow:ws/b@v1',
            'use': ['train', 'val'],
            'class_map': {'0': 'red_buoy'},
        },
    ]


def test_release_notes(tmp_path: Path) -> None:
    jsonschema.validate(EXAMPLE, SCHEMA)
    create_release.write_release_notes(EXAMPLE, tmp_path)
    notes = (tmp_path / create_release.NOTES_FILENAME).read_text()

    assert (
        '[roboboat-soe01/buoys-dkb8e v1]'
        '(https://universe.roboflow.com/roboboat-soe01/buoys-dkb8e/dataset/1) '
        '(train, val)'
    ) in notes
    assert 'Epochs: 12 of 15 (stopped early), best was epoch 2' in notes
    assert '| **all** | 106 | 258 | 0.990 | 0.975 | 0.991 | 0.671 |' in notes


def test_release_notes_missing_scores(tmp_path: Path) -> None:
    manifest = json.loads(json.dumps(EXAMPLE))
    manifest['metrics']['per_class'][0].update(
        images=0, instances=0, precision=None, recall=None, map50=None, map50_95=None
    )
    jsonschema.validate(manifest, SCHEMA)
    create_release.write_release_notes(manifest, tmp_path)
    notes = (tmp_path / create_release.NOTES_FILENAME).read_text()

    assert '| red_buoy | 0 | 0 | — | — | — | — |' in notes
