from pathlib import Path

from scripts.pull_dataset import count_images, image_count_problem

SOURCE = {
    'name': 'example',
    'workspace': 'ws',
    'project': 'proj',
    'version': 1,
}


def make_download(root: Path) -> Path:
    """Make a fake Roboflow download with 2 train, 1 valid and 1 test image."""
    for split, names in {
        'train': ['a.jpg', 'b.PNG'],
        'valid': ['c.jpeg'],
        'test': ['d.jpg'],
    }.items():
        images = root / split / 'images'
        images.mkdir(parents=True)
        for name in names:
            (images / name).write_bytes(b'')
    # Not images, so not counted
    (root / 'train' / 'images' / 'notes.txt').write_text('')
    (root / 'data.yaml').write_text('')
    return root


def test_count_images(tmp_path: Path) -> None:
    assert count_images(make_download(tmp_path)) == 4


def test_matching_count(tmp_path: Path) -> None:
    source = {**SOURCE, 'expected_images': 4}
    assert image_count_problem(source, make_download(tmp_path)) is None


def test_mismatched_count(tmp_path: Path) -> None:
    source = {**SOURCE, 'expected_images': 5}
    problem = image_count_problem(source, make_download(tmp_path))
    assert problem is not None
    assert 'expected 5 images' in problem
    assert 'has 4' in problem


def test_no_expected_images(tmp_path: Path) -> None:
    assert image_count_problem(SOURCE, make_download(tmp_path)) is None
