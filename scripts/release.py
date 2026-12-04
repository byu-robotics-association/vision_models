from pathlib import Path
import shutil
import sys

from export import FORMATS


def make_manifest() -> None:
    pass


def main(model: str, version: str) -> None:
    release_name = f'{model}-{version}'

    release_path = Path('releases')
    release_path /= release_name

    release_path.mkdir(parents=True, exist_ok=True)

    # Copy files
    shutil.copy2(f'runs/{model}/weights/best.pt', release_path / f'{model}.pt')
    for file_format in FORMATS:
        shutil.copy2(
            f'runs/{model}/weights/best.{file_format}',
            release_path / f'{model}.{file_format}',
        )
    make_manifest()
    shutil.copy2('manifest/v1/manifest.schema.json', release_path)


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(f'Usage: {sys.argv[0]} <model> <version> (eg. configs/bouy.yaml v1.0)')
    if not sys.argv[2].startswith('v'):
        sys.exit(f'Usage: <version> {sys.argv[2]} must start with v')
    main(sys.argv[1], sys.argv[2])
