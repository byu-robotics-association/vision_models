from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from scripts.pull_dataset import write_data_yaml

with TemporaryDirectory() as temp_dir:
    merged_dir = Path(temp_dir) / 'merged'
    (merged_dir / 'images' / 'train').mkdir(parents=True)
    (merged_dir / 'images' / 'val').mkdir(parents=True)

    data_yaml_path = write_data_yaml(merged_dir, ['red_buoy', 'green_buoy', 'dock'])

    with data_yaml_path.open('r', encoding='utf-8') as file:
        result = yaml.safe_load(file)

    expected = {
        'path': str(merged_dir.resolve()),
        'train': 'images/train',
        'val': 'images/val',
        'names': {0: 'red_buoy', 1: 'green_buoy', 2: 'dock'},
    }

    assert data_yaml_path == merged_dir.resolve() / 'data.yaml'
    assert result == expected, f'Expected {expected}, got {result}'

    print('data.yaml writing test passed!')
    print(result)
