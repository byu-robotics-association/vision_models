
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.pull_dataset import process_dataset


def test_process_dataset():
    with TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        source = root / "source"
        output = root / "merged"

        # Build a tiny fake dataset
        (source / "train" / "images").mkdir(parents=True)
        (source / "train" / "labels").mkdir(parents=True)

        (source / "data.yaml").write_text(
            "names: [green_buoy, red_buoy, dock]\n",
            encoding="utf-8"
        )

        # The image contents are irrelevant to the copy test
        (source / "train" / "images" / "example.jpg").write_bytes(
            b"fake image data"
        )

        (source / "train" / "labels" / "example.txt").write_text(
            "0 0.50 0.50 0.20 0.20\n"
            "1 0.30 0.40 0.10 0.10\n",
            encoding="utf-8"
        )

        source_config = {
            "name": "test-source",
            "use": ["train"],
            "class_map": {
                "green_buoy": "green_buoy",
                "red_buoy": "red_buoy",
                "dock": "dock"
            }
        }

        canonical_classes = [
            "red_buoy",
            "green_buoy",
            "dock"
        ]

        process_dataset(
            source,
            output,
            source_config,
            canonical_classes
        )

        # Verify image was copied
        new_image = (
            output / "images" / "train" / "test-source__example.jpg"
        )
        assert new_image.read_bytes() == b"fake image data"

        # Verify annotation class IDs were converted
        new_label = (
            output / "labels" / "train" / "test-source__example.txt"
        )

        assert new_label.read_text(encoding="utf-8") == (
            "1 0.50 0.50 0.20 0.20\n"
            "0 0.30 0.40 0.10 0.10\n"
        )


def make_source(root: Path, labels: dict[str, str]) -> Path:
    """Build a fake dataset with one image per entry in labels."""
    source = root / 'source'
    (source / 'train' / 'images').mkdir(parents=True)
    (source / 'train' / 'labels').mkdir(parents=True)
    (source / 'data.yaml').write_text('names: [green_buoy, red_buoy, dock]\n')
    for stem, text in labels.items():
        (source / 'train' / 'images' / f'{stem}.jpg').write_bytes(b'image')
        (source / 'train' / 'labels' / f'{stem}.txt').write_text(text)
    return source


def run_with_unmapped(root: Path, unmapped: str | None) -> set[str]:
    """Merge a source whose 'dock' class is unmapped; return the kept stems."""
    source = make_source(
        root,
        {
            'buoy_only': '0 0.5 0.5 0.2 0.2\n',
            'buoy_and_dock': '0 0.5 0.5 0.2 0.2\n2 0.1 0.1 0.1 0.1\n',
            'dock_only': '2 0.1 0.1 0.1 0.1\n',
            'empty': '',
        },
    )
    config = {
        'name': 's',
        'use': ['train'],
        'class_map': {'green_buoy': 'green_buoy', 'red_buoy': 'red_buoy'},
    }
    if unmapped is not None:
        config['unmapped'] = unmapped

    output = root / 'merged'
    process_dataset(source, output, config, ['red_buoy', 'green_buoy'])

    images = {p.stem for p in (output / 'images' / 'train').iterdir()}
    labels = {p.stem for p in (output / 'labels' / 'train').iterdir()}
    assert images == labels  # every kept image has a label file
    return {stem.removeprefix('s__') for stem in images}


def test_unmapped_drop_skips_images_with_unmapped_classes(tmp_path: Path) -> None:
    assert run_with_unmapped(tmp_path, 'drop') == {'buoy_only', 'empty'}


def test_unmapped_background_keeps_images(tmp_path: Path) -> None:
    kept = run_with_unmapped(tmp_path, 'background')
    assert kept == {'buoy_only', 'buoy_and_dock', 'dock_only', 'empty'}

    labels = tmp_path / 'merged' / 'labels' / 'train'
    assert (labels / 's__buoy_and_dock.txt').read_text() == '1 0.5 0.5 0.2 0.2\n'
    assert (labels / 's__dock_only.txt').read_text() == ''


def test_unmapped_defaults_to_background(tmp_path: Path) -> None:
    assert len(run_with_unmapped(tmp_path, None)) == 4
