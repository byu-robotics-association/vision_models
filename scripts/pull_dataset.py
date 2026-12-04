import os
from pathlib import Path
import shutil
import sys
from typing import Any

from dotenv import load_dotenv
from roboflow import Roboflow
import yaml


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


def convert_yolo_labels(
    input_path: str | Path, output_path: str | Path, mapping: dict[int, int]
) -> None:
    """
    Convert a YOLO annotation file using a class-ID mapping.

    Labels without a matching class are excluded.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)

    converted_lines = []

    with input_path.open('r', encoding='utf-8') as file:
        for line_number, line in enumerate(file, start=1):
            parts = line.strip().split()

            if not parts:
                continue

            if len(parts) != 5:
                raise ValueError(
                    f'{input_path}:{line_number}: Expected 5 values per YOLO detection.'
                )

            old_class_id = int(parts[0])

            # Drop classes not included in our mapping
            if old_class_id not in mapping:
                continue

            new_class_id = mapping[old_class_id]

            # Preserve the original bounding-box coordinates
            converted_lines.append(' '.join([str(new_class_id)] + parts[1:]))

    # Create output directory if needed
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open('w', encoding='utf-8') as file:
        if converted_lines:
            file.write('\n'.join(converted_lines) + '\n')


def process_dataset(
    source_dir: str | Path,
    output_dir: str | Path,
    source_config: dict[str, Any],
    canonical_classes: list[str],
) -> None:
    """
    Copy source images into a standardized dataset and convert their class IDs.

    Assumes a YOLO object-detection dataset.
    """
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)

    # 1. Read the source dataset's class ordering
    source_classes = load_source_classes(source_dir / 'data.yaml')

    # 2. Create the mapping from original IDs to our IDs
    mapping = build_class_mapping(
        source_classes, canonical_classes, source_config['class_map']
    )

    # Roboflow often names its validation split "valid"
    split_names = {'train': 'train', 'valid': 'val', 'val': 'val', 'test': 'test'}

    image_extensions = {'.jpg', '.jpeg', '.png'}

    for source_split, output_split in split_names.items():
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

        for image_path in images_dir.iterdir():
            if not image_path.is_file():
                continue

            if image_path.suffix.lower() not in image_extensions:
                continue

            # Prefix names to avoid collisions across datasets
            new_stem = f'{source_config["name"]}__{image_path.stem}'

            new_image = output_images / (new_stem + image_path.suffix)
            new_label = output_labels / (new_stem + '.txt')

            original_label = labels_dir / (image_path.stem + '.txt')

            if new_image.exists() or new_label.exists():
                raise FileExistsError(f'Output already exists for {image_path.name}')

            # Copy the original image
            shutil.copy2(image_path, new_image)

            if original_label.exists():
                # Convert its annotations
                convert_yolo_labels(original_label, new_label, mapping)
            else:
                # An image without objects is a negative example
                new_label.write_text('', encoding='utf-8')

        print(f'Processed {source_config["name"]}: {source_split}')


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


def main(model: str) -> Path:
    """Pull and merge the datasets for a model. Returns the merged data.yaml."""
    load_dotenv()
    # Each model has its own list of sources
    config_path = Path(f'datasets/sources/{model}.yaml')
    if not config_path.is_file():
        sys.exit(f'{config_path} not found. Create it to list the sources for {model}.')

    with config_path.open('r', encoding='utf-8') as file:
        config = yaml.safe_load(file)

    # Read API key from environment
    api_key = os.environ.get('ROBOFLOW_API_KEY')

    if not api_key:
        raise RuntimeError('ROBOFLOW_API_KEY environment variable is missing.')

    rf = Roboflow(api_key=api_key)

    # Rebuild the merged dataset from scratch so it always matches the sources file.
    # Each model gets its own folder so pulling one doesn't overwrite another.
    merged_dir = Path(f'datasets/merged/{model}')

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

        download_dir = Path(f'datasets/raw/{source["name"]}-v{version_number}')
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
    if len(sys.argv) != 2:
        sys.exit(f'Usage: {sys.argv[0]} <model> (eg. bouy)')

    main(sys.argv[1])
