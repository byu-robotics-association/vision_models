import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

from validate_manifest import validate_manifest

# Written by create_release.py and used as the GitHub release description
# (not uploaded). Defined here so create_release.py can import from this file
# without the two importing each other.
NOTES_FILENAME = 'release_notes.md'

# Files in a release folder that are not listed in the manifest's 'files'
METADATA_FILES = {'manifest.json', 'manifest.schema.json', NOTES_FILENAME}


def git(*args: str) -> str:
    return subprocess.run(
        ['git', *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def list_versions(model: str) -> list[tuple[int, int, int]]:
    """Return every published version of a model, oldest first."""
    releases = json.loads(
        subprocess.run(
            ['gh', 'release', 'list', '--json', 'tagName,isDraft', '--limit', '1000'],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    prefix = f'{model}-v'
    versions = []
    for r in releases:
        tag = r['tagName']
        if r['isDraft'] or not tag.startswith(prefix):
            continue
        parts = tag.removeprefix(prefix).split('.')
        if len(parts) == 3 and all(p.isdigit() for p in parts):
            versions.append(tuple(int(p) for p in parts))
    return sorted(versions)


def get_latest_version(model: str) -> tuple[int, int, int] | None:
    """Return the latest version for a model."""
    versions = list_versions(model)
    if not versions:
        return None
    return versions[-1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def confirm_gh_ready() -> None:
    """Exit unless gh is installed and logged in."""
    try:
        status = subprocess.run(
            ['gh', 'auth', 'status'], capture_output=True, text=True
        )
    except FileNotFoundError:
        sys.exit('gh is not installed. See https://cli.github.com')
    if status.returncode != 0:
        sys.exit(f'gh is not logged in. Run `gh auth login`.\n{status.stderr.strip()}')


def pull_release_manifest(model: str, version: str = 'latest') -> dict[str, Any]:
    if version == 'latest':
        if latest_version := get_latest_version(model):
            version = '.'.join(map(str, latest_version))
        else:
            sys.exit(f'No releases found for {model}')
    tag = f'{model}-v{version.removeprefix("v")}'

    result = subprocess.run(
        [
            'gh',
            'release',
            'download',
            tag,
            '--pattern',
            'manifest.json',
            '--output',
            '-',
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        sys.exit(f'Could not download the manifest for {tag}:\n{result.stderr.strip()}')
    return json.loads(result.stdout)


def compare_v1_datasets(old: str, new: str) -> bool:
    return sorted(old.split('+')) == sorted(new.split('+'))


def v1_dataset_string(sources: list[dict[str, Any]]) -> str:
    """Rebuild a v1 manifest's dataset string from v2 sources."""
    return '+'.join(source['dataset'] for source in sources)


def change_level(last: dict[str, Any], new: dict[str, Any]) -> str:
    """
    Say how a new model differs from the last release: major, minor or patch.

    last is the last release's manifest (v1 or v2). new needs classes, imgsz
    and sources.
    """
    if last['classes'] != new['classes'] or last['imgsz'] != new['imgsz']:
        return 'major'

    if last.get('schema_version', 1) == 1:
        # v1 only recorded dataset IDs, so a class_map change since a v1
        # release can't be detected
        same_data = compare_v1_datasets(
            last['dataset'], v1_dataset_string(new['sources'])
        )
    else:
        # Both are sorted when the manifest is made, so they compare directly
        same_data = last['sources'] == new['sources']

    return 'patch' if same_data else 'minor'


def calculate_new_version(model: str, manifest: dict[str, Any]) -> tuple[int, int, int]:
    """
    Calculate the appropriate version number for this release based on conventions.

    Version number format: <major>.<minor>.<bump>
    Major: Changes to classes recognized or input size
    Minor: Changes to datasets used, or how their classes are mapped
    Bump: Simple retrainings such as using an updated base model or additional epochs
    """
    last_version = get_latest_version(model)
    # If there's no prior release, default to v1.0.0
    if not last_version:
        return (1, 0, 0)

    last_manifest = pull_release_manifest(model, '.'.join(map(str, last_version)))
    major, minor, patch = last_version
    level = change_level(last_manifest, manifest)

    if level == 'major':
        return (major + 1, 0, 0)
    if level == 'minor':
        return (major, minor + 1, 0)
    return (major, minor, patch + 1)


def confirm_tag_is_new(tag: str) -> None:
    """Exit if a release with this tag already exists on GitHub."""
    view = subprocess.run(
        ['gh', 'release', 'view', tag], capture_output=True, text=True
    )
    if view.returncode == 0:
        sys.exit(f'Release {tag} already exists. Bump the version.')
    # Any failure other than "not found" (network, permissions, ...) is a real error
    if 'release not found' not in view.stderr:
        sys.exit(f'Could not check for release {tag}:\n{view.stderr.strip()}')


def confirm_files(release_path: Path, manifest: dict[str, Any]) -> list[Path]:
    """
    Exit unless the folder exactly matches its manifest.

    The manifest must be valid, and the folder must hold exactly the files it
    lists, with matching hashes. Returns every file to upload (everything but
    the release notes, which become the release description).
    """
    schema = json.loads((release_path / 'manifest.schema.json').read_text())
    if not validate_manifest(manifest, schema):
        sys.exit(1)

    expected = {f['filename']: f['sha256'] for f in manifest['files']}
    present = {p.name for p in release_path.iterdir() if p.is_file()}

    problems: list[str] = []
    for name in sorted(METADATA_FILES - present):
        problems.append(f'{name} is missing')
    for name in sorted(expected.keys() - present):
        problems.append(f'{name} is listed in the manifest but missing')
    for name in sorted(present - expected.keys() - METADATA_FILES):
        problems.append(f'{name} is not listed in the manifest')
    for name in sorted(expected.keys() & present):
        if sha256(release_path / name).lower() != expected[name].lower():
            problems.append(f'{name} does not match its sha256 in the manifest')

    if problems:
        sys.exit(
            f'{release_path} does not match its manifest:\n'
            + '\n'.join(f'  {p}' for p in problems)
        )

    return sorted(release_path / name for name in present - {NOTES_FILENAME})


def confirm_git_state(training_commit: str) -> None:
    """Exit unless the commit the model was trained on is on origin/main."""
    # Make sure origin/main is up to date before comparing against it
    git('fetch', 'origin', 'main')

    # The commit must exist in this clone, or git can't check where it is
    exists = subprocess.run(
        ['git', 'cat-file', '-e', f'{training_commit}^{{commit}}'],
        capture_output=True,
    )
    if exists.returncode != 0:
        sys.exit(f'Training commit {training_commit} is not in this repository')

    # Exit code 0 means the commit is origin/main or one of its ancestors
    on_main = subprocess.run(
        ['git', 'merge-base', '--is-ancestor', training_commit, 'origin/main'],
        capture_output=True,
    )
    if on_main.returncode != 0:
        sys.exit(
            f'Training commit {training_commit[:8]} is not on origin/main. '
            'Merge and push it before releasing.'
        )


def confirm_clean_tree() -> None:
    if status := git('status', '--porcelain'):
        sys.exit(
            f'Working tree is not clean:\n {status}\nCommit changes before releasing.'
        )


def release(tag: str, files: list[Path], training_commit: str, notes_path: Path) -> str:
    """Create the GitHub release, upload the files and return the release URL."""
    return subprocess.run(
        [
            'gh',
            'release',
            'create',
            tag,
            *(str(f) for f in files),
            '--target',
            training_commit,
            '--title',
            tag,
            '--notes-file',
            str(notes_path),
        ],
        check=True,
        stdout=subprocess.PIPE,  # gh prints the release URL here
        text=True,
    ).stdout.strip()


def main(release_path: Path | str, dry_run: bool) -> None:
    release_path = Path(release_path) if isinstance(release_path, str) else release_path
    manifest_path = release_path / 'manifest.json'
    if not manifest_path.is_file():
        sys.exit(f'{manifest_path} not found. Run scripts/create_release.py first.')
    manifest = json.loads(manifest_path.read_text())

    files = confirm_files(release_path, manifest)
    tag = f'{manifest["name"]}-v{manifest["version"]}'
    training_commit = manifest['training_commit']

    confirm_gh_ready()
    confirm_tag_is_new(tag)
    # Only allow publishing if the results can be replicated by someone else
    confirm_git_state(training_commit)

    print(f'Tag:    {tag}')
    print(f'Target: {training_commit}')
    print('Files:')
    for f in files:
        print(f'  {f.name}')
    notes_path = release_path / NOTES_FILENAME
    print(f'\nRelease notes ({notes_path}):\n')
    print(notes_path.read_text(), end='')

    if dry_run:
        print("\nAll checks passed. Remove '--dry-run' to publish to GitHub.")
        return

    print(release(tag, files, training_commit, notes_path))


if __name__ == '__main__':
    args = sys.argv[1:]
    dry_run = '--dry-run' in args
    if dry_run:
        args.remove('--dry-run')
    if len(args) != 1:
        sys.exit(
            f'Usage: {sys.argv[0]} <release_dir> [--dry-run] (eg. releases/bouy-v1.0.0)'
        )

    try:
        main(args[0], dry_run)
    except subprocess.CalledProcessError as e:
        # git's stderr is captured; gh's goes straight to the terminal
        details = f'\n{e.stderr.strip()}' if e.stderr else ''
        sys.exit(f'`{" ".join(e.cmd[:3])}` failed (exit {e.returncode}){details}')
