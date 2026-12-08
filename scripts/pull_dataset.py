import os
from pathlib import Path
import shutil
import sys
from typing import Any

from dotenv import load_dotenv
from roboflow import Roboflow
import yaml

# Roboflow often names its validation split "valid"
SPLIT_NAMES = {'train': 'train', 'valid': 'val', 'val': 'val', 'test': 'test'}
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png'}


def build_class_mapping(
    source_classes: list[str],
    canonical_classes: list[str],
    class_map: dict[str, str | None],
) -> dict[int, int]:
    """
    Create a mapping from source class IDs to canonical class IDs.

    Returns a dictionary like:
        {0: 1, 1: 0, 2: 5}
    """
    canonical_ids = {name: index for index, name in enumerate(canonical_classes)}

    # Keys are matched against source class names, so a key that isn't one
    # (eg. a class ID like "17" when the names are words) would silently map
    # nothing and leave its images unlabeled
    unknown = [key for key in class_map if key not in source_classes]
    if unknown:
        raise ValueError(
            f'class_map keys {unknown} are not class names in the source dataset. '
            f'Its classes are: {source_classes}'
        )

    mapping = {}

    for source_id, source_name in enumerate(source_classes):
        target_name = class_map.get(source_name)

        # Skip classes that aren't included
        if target_name is None:
            continue

        if target_name not in canonical_ids:
            raise ValueError(f'Unknown canonical class: {target_name}')

        mapping[source_id] = canonical_ids[target_name]

    return mapping


def load_source_classes(data_yaml_path: str | Path) -> list[str]:
    """
    Read class names from an exported YOLO data.yaml file.

    Returns class names ordered by their numeric class IDs.
    """
    data_yaml_path = Path(data_yaml_path)

    with data_yaml_path.open('r', encoding='utf-8') as file:
        data = yaml.safe_load(file)

    names = data['names']

    # Some YOLO files use a list, others use a dictionary.
    if isinstance(names, list):
        return names

    if isinstance(names, dict):
        class_ids = [int(key) for key in names]

        if sorted(class_ids) != list(range(len(class_ids))):
            raise ValueError('Class IDs must be consecutive starting at 0')

        return [
            value for _, value in sorted(names.items(), key=lambda item: int(item[0]))
        ]

    raise ValueError('Unsupported class names format')


def polygon_to_bbox(
    coords: list[float], input_path: Path, line_number: int
) -> list[str]:
    """
    Convert normalized polygon points to a YOLO box.

    Points are x1 y1 x2 y2 ...; the box is cx cy w h, clipped to the image.
    """
    xs = [min(max(x, 0.0), 1.0) for x in coords[0::2]]
    ys = [min(max(y, 0.0), 1.0) for y in coords[1::2]]

    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    if x_max <= x_min or y_max <= y_min:
        raise ValueError(f'{input_path}:{line_number}: Degenerate polygon.')

    box = [
        (x_min + x_max) / 2,
        (y_min + y_max) / 2,
        x_max - x_min,
        y_max - y_min,
    ]
    return [f'{value:.6f}' for value in box]


def convert_yolo_labels(
    input_path: str | Path, mapping: dict[int, int]
) -> tuple[list[str], bool]:
    """
    Convert a YOLO annotation file using a class-ID mapping.

    Returns the converted label lines, and whether the file had any label whose
    class is not in the mapping (those labels are left out of the lines).
    """
    input_path = Path(input_path)

    converted_lines = []
    has_unmapped = False

    with input_path.open('r', encoding='utf-8') as file:
        for line_number, line in enumerate(file, start=1):
            parts = line.strip().split()

            if not parts:
                continue

            old_class_id = int(parts[0])

            # Leave out classes not included in our mapping
            if old_class_id not in mapping:
                has_unmapped = True
                continue

            new_class_id = mapping[old_class_id]

            if len(parts) == 5:
                # Bounding box: preserve the original coordinates
                box = parts[1:]
            elif len(parts) >= 7 and len(parts) % 2 == 1:
                # Polygon (segmentation) label: use its enclosing bounding box
                box = polygon_to_bbox(
                    [float(value) for value in parts[1:]], input_path, line_number
                )
            else:
                raise ValueError(
                    f'{input_path}:{line_number}: Expected a YOLO box (5 values) '
                    f'or polygon (odd count >= 7), got {len(parts)} values.'
                )

            converted_lines.append(' '.join([str(new_class_id)] + box))

    return converted_lines, has_unmapped


def process_dataset(
    source_dir: str | Path,
    output_dir: str | Path,
    source_config: dict[str, Any],
    canonical_classes: list[str],
) -> None:
    """
    Copy source images into a standardized dataset and convert their class IDs.

    Assumes a YOLO object-detection dataset. The source's 'unmapped' setting
    decides what happens to an image with a class not in its class_map:
    'drop' skips the image, and 'background' (the default) keeps it without
    those labels, so the objects count as background.
    """
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)

    # 1. Read the source dataset's class ordering
    source_classes = load_source_classes(source_dir / 'data.yaml')

    # 2. Create the mapping from original IDs to our IDs
    try:
        mapping = build_class_mapping(
            source_classes, canonical_classes, source_config['class_map']
        )
    except ValueError as error:
        # Say which source is wrong, since a model can merge several
        raise ValueError(f'{source_config["name"]}: {error}') from error

    unmapped = source_config.get('unmapped', 'background')

    for source_split, output_split in SPLIT_NAMES.items():
        images_dir = source_dir / source_split / 'images'
        labels_dir = source_dir / source_split / 'labels'

        if not images_dir.exists():
            continue

        # Only process splits listed in the source's 'use'
        if output_split not in source_config['use']:
            continue

        output_images = output_dir / 'images' / output_split
        output_labels = output_dir / 'labels' / output_split

        output_images.mkdir(parents=True, exist_ok=True)
        output_labels.mkdir(parents=True, exist_ok=True)

        copied = 0
        dropped = 0

        for image_path in images_dir.iterdir():
            if not image_path.is_file():
                continue

            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            # Prefix names to avoid collisions across datasets
            new_stem = f'{source_config["name"]}__{image_path.stem}'

            new_image = output_images / (new_stem + image_path.suffix)
            new_label = output_labels / (new_stem + '.txt')

            original_label = labels_dir / (image_path.stem + '.txt')

            if new_image.exists() or new_label.exists():
                raise FileExistsError(f'Output already exists for {image_path.name}')

            if original_label.exists():
                lines, has_unmapped = convert_yolo_labels(original_label, mapping)
            else:
                # An image without objects is a negative example
                lines, has_unmapped = [], False

            # The unmapped objects are still in the picture, so keeping it
            # without their labels would teach the model they're background
            if has_unmapped and unmapped == 'drop':
                dropped += 1
                continue

            shutil.copy2(image_path, new_image)
            new_label.write_text(
                ''.join(line + '\n' for line in lines), encoding='utf-8'
            )
            copied += 1

        print(
            f'Processed {source_config["name"]}: {source_split} '
            f'({copied} images, {dropped} dropped for unmapped classes)'
        )


def write_data_yaml(output_dir: str | Path, canonical_classes: list[str]) -> Path:
    """
    Write the Ultralytics data.yaml for the merged dataset.

    Only splits that have an images folder are listed. The dataset path is
    absolute because Ultralytics resolves relative paths against its own
    datasets_dir setting, not the current working directory.
    """
    output_dir = Path(output_dir).resolve()

    data: dict[str, Any] = {'path': str(output_dir)}

    for split in ('train', 'val', 'test'):
        if (output_dir / 'images' / split).is_dir():
            data[split] = f'images/{split}'

    data['names'] = dict(enumerate(canonical_classes))

    data_yaml_path = output_dir / 'data.yaml'
    output_dir.mkdir(parents=True, exist_ok=True)

    with data_yaml_path.open('w', encoding='utf-8') as file:
        yaml.safe_dump(data, file, sort_keys=False)

    return data_yaml_path


REQUIRED_SOURCE_FIELDS = ('name', 'workspace', 'project', 'version', 'format', 'use')
VALID_SPLITS = {'train', 'val', 'test'}
UNMAPPED_MODES = {'drop', 'background'}


def validate_sources(config: Any) -> list[str]:
    """
    Check a sources file for mistakes that would otherwise only show up later.

    Returns a list of problems. An empty list means the file is valid. This
    runs before anything is downloaded, so a mistake doesn't cost a download.
    """
    if not isinstance(config, dict):
        return ['The file is empty or is not a YAML mapping']

    problems: list[str] = []

    canonical = config.get('canonical_classes')
    if not isinstance(canonical, list) or not canonical:
        problems.append('canonical_classes must be a non-empty list')
        canonical = []
    elif len(set(canonical)) != len(canonical):
        problems.append('canonical_classes has duplicate entries')

    sources = config.get('sources')
    if not isinstance(sources, list) or not sources:
        problems.append('sources must be a non-empty list')
        return problems

    seen_names: set[str] = set()
    for index, source in enumerate(sources):
        if not isinstance(source, dict):
            problems.append(f'sources[{index}] is not a mapping')
            continue

        label = source.get('name') or f'sources[{index}]'

        for field in REQUIRED_SOURCE_FIELDS:
            if field not in source:
                problems.append(f'{label}: missing "{field}"')

        # The name is used as a folder name and file prefix, so it must be unique
        if 'name' in source:
            if source['name'] in seen_names:
                problems.append(f'{label}: duplicate name')
            seen_names.add(source['name'])

        use = source.get('use')
        if 'use' in source:
            if not isinstance(use, list) or not use:
                problems.append(f'{label}: "use" must be a non-empty list')
            else:
                for split in use:
                    if split not in VALID_SPLITS:
                        problems.append(
                            f'{label}: unknown split "{split}" in "use" '
                            f'(expected {", ".join(sorted(VALID_SPLITS))})'
                        )

        # Optional, but if present it's checked against the download
        expected = source.get('expected_images')
        if 'expected_images' in source and (
            not isinstance(expected, int) or isinstance(expected, bool) or expected < 1
        ):
            problems.append(f'{label}: "expected_images" must be a positive integer')

        # Optional: what to do with images that have classes not in class_map
        if 'unmapped' in source and source['unmapped'] not in UNMAPPED_MODES:
            problems.append(
                f'{label}: "unmapped" must be one of '
                f'{", ".join(sorted(UNMAPPED_MODES))}'
            )

        class_map = source.get('class_map')
        if 'class_map' not in source:
            problems.append(f'{label}: missing "class_map"')
        elif not isinstance(class_map, dict) or not class_map:
            problems.append(f'{label}: "class_map" must be a non-empty mapping')
        else:
            for key, target in class_map.items():
                # Unquoted numbers become ints in YAML, which never match the
                # string class names read from the dataset, so they'd be
                # silently dropped
                if not isinstance(key, str):
                    problems.append(
                        f'{label}: class_map key {key!r} must be quoted ("{key}")'
                    )
                if target is not None and target not in canonical:
                    problems.append(
                        f'{label}: class_map maps "{key}" to "{target}", '
                        'which is not in canonical_classes'
                    )

    return problems


def roboflow_url(source: dict[str, Any]) -> str:
    """Link to the exact dataset version on Roboflow Universe."""
    return (
        f'https://universe.roboflow.com/{source["workspace"]}/'
        f'{source["project"]}/dataset/{source["version"]}'
    )


def print_source_urls(config: Any) -> None:
    """
    Print a link to each source, so it's easy to look at the data.

    Runs before validation, so it skips any source too incomplete to link to.
    """
    sources = config.get('sources') if isinstance(config, dict) else None
    if not isinstance(sources, list):
        return

    print('Sources:')
    for index, source in enumerate(sources):
        if not isinstance(source, dict):
            continue
        label = source.get('name') or f'sources[{index}]'
        if all(field in source for field in ('workspace', 'project', 'version')):
            print(f'  {label}: {roboflow_url(source)}')
        else:
            print(f'  {label}: (no link, needs workspace, project and version)')
    print()


def count_images(download_dir: Path) -> int:
    """Count the images in every split of a downloaded dataset."""
    total = 0
    for split in SPLIT_NAMES:
        images_dir = download_dir / split / 'images'
        if images_dir.is_dir():
            total += sum(
                1
                for p in images_dir.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
    return total


def image_count_problem(source: dict[str, Any], download_dir: Path) -> str | None:
    """
    Compare a download with the source's expected_images.

    Returns a description of the mismatch, or None if it matches or the source
    has no expected_images.
    """
    expected = source.get('expected_images')
    if expected is None:
        return None

    actual = count_images(download_dir)
    if actual == expected:
        return None

    return (
        f'{source["name"]}: expected {expected} images but {download_dir} has '
        f'{actual}. Check "version" and "expected_images" against '
        f'{roboflow_url(source)}. If the download is incomplete, delete '
        f'{download_dir} and run again.'
    )


def raw_dir(source: dict[str, Any]) -> Path:
    """Folder a source's Roboflow download goes in (shared by all models)."""
    return Path(f'datasets/raw/{source["name"]}-v{source["version"]}')


def main(model: str, dry_run: bool = False) -> Path:
    """
    Pull and merge the datasets for a model. Returns the merged data.yaml.

    With dry_run, only check the sources file and API key and show what would
    be downloaded. Nothing is downloaded, written or deleted.
    """
    load_dotenv()
    # Each model has its own list of sources
    config_path = Path(f'datasets/sources/{model}.yaml')
    if not config_path.is_file():
        sys.exit(f'{config_path} not found. Create it to list the sources for {model}.')

    with config_path.open('r', encoding='utf-8') as file:
        config = yaml.safe_load(file)

    # Before validating, so the links show up even if the file has problems
    # (e.g. to look up the class names needed for a missing class_map)
    print_source_urls(config)

    # Catch mistakes before downloading anything or deleting the merged dataset
    problems = validate_sources(config)
    if problems:
        sys.exit(
            f'{config_path} has problems:\n' + '\n'.join(f'  {p}' for p in problems)
        )

    # Read API key from environment
    api_key = os.environ.get('ROBOFLOW_API_KEY')

    if not api_key:
        raise RuntimeError('ROBOFLOW_API_KEY environment variable is missing.')

    # Rebuild the merged dataset from scratch so it always matches the sources file.
    # Each model gets its own folder so pulling one doesn't overwrite another.
    merged_dir = Path(f'datasets/merged/{model}')

    if dry_run:
        print(f'{config_path} is valid.\n')
        for source in config['sources']:
            download_dir = raw_dir(source)
            # Same test as the real run: a folder without data.yaml is incomplete
            if not (download_dir / 'data.yaml').exists():
                print(f'  {source["name"]}: would download to {download_dir}')
                continue

            print(
                f'  {source["name"]}: already downloaded to {download_dir} '
                f'({count_images(download_dir)} images)'
            )
            # A cached download can be checked without downloading anything
            problem = image_count_problem(source, download_dir)
            if problem:
                print(f'    WARNING: {problem}')
        print(f"\nWould rebuild {merged_dir}. Remove '--dry-run' to pull.")
        return merged_dir / 'data.yaml'

    rf = Roboflow(api_key=api_key)

    if merged_dir.exists():
        shutil.rmtree(merged_dir)

    # Process each configured source
    for source in config['sources']:
        print(f'Processing: {source["name"]}')

        workspace = source['workspace']
        project_name = source['project']
        version_number = source['version']
        export_format = source['format']

        project = rf.workspace(workspace).project(project_name)
        version = project.version(version_number)

        download_dir = raw_dir(source)
        # A folder without data.yaml is an incomplete or damaged download
        already_downloaded = (download_dir / 'data.yaml').exists()

        # Roboflow skips the download if the folder exists, so force it when the
        # existing folder is incomplete
        dataset = version.download(
            export_format,
            location=str(download_dir),
            overwrite=not already_downloaded,
        )

        if already_downloaded:
            print(
                f'Skipped download: version {version_number} already exists at '
                f'{dataset.location}'
            )
        else:
            print(f'Downloaded to: {dataset.location}')

        # Catch a wrong version number or a broken download before using it
        problem = image_count_problem(source, Path(dataset.location))
        if problem:
            sys.exit(problem)

        # Process the downloaded dataset
        process_dataset(
            source_dir=dataset.location,
            output_dir=merged_dir,
            source_config=source,
            canonical_classes=config['canonical_classes'],
        )

        print(f'Finished processing {source["name"]}')

    data_yaml_path = write_data_yaml(merged_dir, config['canonical_classes'])
    print(f'Wrote {data_yaml_path.relative_to(Path.cwd().resolve())}')
    return data_yaml_path


if __name__ == '__main__':
    args = sys.argv[1:]
    dry_run = '--dry-run' in args
    if dry_run:
        args.remove('--dry-run')
    if len(args) != 1:
        sys.exit(f'Usage: {sys.argv[0]} <model> [--dry-run] (eg. bouy)')

    main(args[0], dry_run)
