import copy

from scripts.pull_dataset import validate_sources

VALID = {
    'canonical_classes': ['red_buoy', 'green_buoy'],
    'sources': [
        {
            'name': 'example',
            'workspace': 'ws',
            'project': 'proj',
            'version': 1,
            'format': 'yolov8',
            'use': ['train', 'val'],
            'class_map': {'0': 'green_buoy', '1': None, '2': 'red_buoy'},
        }
    ],
}


def with_source(**changes: object) -> dict:
    config = copy.deepcopy(VALID)
    config['sources'][0].update(changes)
    return config


def test_valid_config_has_no_problems() -> None:
    assert validate_sources(VALID) == []


def test_empty_file() -> None:
    assert validate_sources(None) == ['The file is empty or is not a YAML mapping']


def test_missing_class_map() -> None:
    config = copy.deepcopy(VALID)
    del config['sources'][0]['class_map']
    assert validate_sources(config) == ['example: missing "class_map"']


def test_unquoted_numeric_key() -> None:
    problems = validate_sources(with_source(class_map={0: 'green_buoy'}))
    assert problems == ['example: class_map key 0 must be quoted ("0")']


def test_unknown_canonical_class() -> None:
    problems = validate_sources(with_source(class_map={'0': 'blue_buoy'}))
    assert problems == [
        'example: class_map maps "0" to "blue_buoy", which is not in canonical_classes'
    ]


def test_unknown_split() -> None:
    problems = validate_sources(with_source(use=['train', 'valid']))
    assert len(problems) == 1
    assert 'unknown split "valid"' in problems[0]


def test_duplicate_names() -> None:
    config = copy.deepcopy(VALID)
    config['sources'].append(copy.deepcopy(config['sources'][0]))
    assert validate_sources(config) == ['example: duplicate name']


def test_expected_images_must_be_positive_int() -> None:
    for bad in ('1036', 0, -5, True):
        problems = validate_sources(with_source(expected_images=bad))
        assert problems == ['example: "expected_images" must be a positive integer']


def test_expected_images_is_optional() -> None:
    assert 'expected_images' not in VALID['sources'][0]
    assert validate_sources(VALID) == []


def test_unmapped_modes() -> None:
    assert validate_sources(with_source(unmapped='drop')) == []
    assert validate_sources(with_source(unmapped='background')) == []
    assert validate_sources(with_source(unmapped='skip')) == [
        'example: "unmapped" must be one of background, drop'
    ]
