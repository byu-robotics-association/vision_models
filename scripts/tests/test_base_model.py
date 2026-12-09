import json
from pathlib import Path
import sys

import jsonschema
import pytest

# create_release imports its sibling modules by bare name (eg. `from export
# import ...`), so the scripts folder must be importable directly
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from create_release import base_model_info, format_base_model, sha256  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def test_plain_file(tmp_path: Path) -> None:
    weights = tmp_path / 'yolov8n.pt'
    weights.write_bytes(b'weights')

    info = base_model_info(str(weights))

    assert info == {'name': 'yolov8n.pt', 'sha256': sha256(weights)}
    assert format_base_model(info) == '`yolov8n.pt`'


def test_missing_file_records_name_only(tmp_path: Path) -> None:
    info = base_model_info(str(tmp_path / 'gone.pt'))

    assert info == {'name': 'gone.pt'}


def test_release_file(tmp_path: Path) -> None:
    weights = tmp_path / 'bouy.pt'
    weights.write_bytes(b'weights')
    manifest = {
        'name': 'bouy',
        'version': '1.0.0',
        'files': [{'filename': 'bouy.pt', 'sha256': sha256(weights)}],
    }
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))

    info = base_model_info(str(weights))

    assert info == {'name': 'bouy', 'version': '1.0.0', 'sha256': sha256(weights)}
    assert format_base_model(info) == 'bouy v1.0.0'


def test_modified_release_file_is_not_trusted(tmp_path: Path) -> None:
    weights = tmp_path / 'bouy.pt'
    weights.write_bytes(b'retrained weights')
    manifest = {
        'name': 'bouy',
        'version': '1.0.0',
        'files': [{'filename': 'bouy.pt', 'sha256': '0' * 64}],
    }
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))

    info = base_model_info(str(weights))

    assert 'version' not in info
    assert info['name'] == 'bouy.pt'


@pytest.mark.parametrize('schema_version', [1, 2])
def test_example_manifest_matches_schema(schema_version: int) -> None:
    folder = REPO / f'manifest/v{schema_version}'
    schema = json.loads((folder / 'manifest.schema.json').read_text())
    example = json.loads((folder / 'manifest.example.json').read_text())

    jsonschema.validate(example, schema)
