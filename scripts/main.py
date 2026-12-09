import sys

from create_release import (
    ask_yes_no,
    check_version_format,
    confirm_version,
    planned_description,
    pop_version_flag,
)
from create_release import main as create_release
from export import FORMATS
from export import main as export_formats
from github import confirm_clean_tree, confirm_git_state, git
from github import main as github_release
from pull_dataset import main as pull_dataset
from train import main as train


def main(
    model: str,
    version: str | None = None,
    dry_run: bool = True,
    preapprove: bool = False,
) -> None:
    """
    Run the whole pipeline for a model.

    version is normally left out and worked out from the latest release.
    """
    # pull dataset
    print('main.py - Pulling Dataset')
    pull_dataset(model)

    # train
    print(f'main.py - training {model}')
    weights = train(f'configs/{model}.yaml')

    # export filetypes
    print(f'main.py - exporting ({FORMATS})')
    export_formats(weights)

    # create release dir
    print('main.py - creating release')
    release_path = create_release(model, weights, version)

    # release to Github
    if not dry_run and not preapprove:
        github_release(release_path, dry_run=True)

        if not ask_yes_no('Do you want to release to Github?'):
            return

    github_release(release_path, dry_run and not preapprove)


if __name__ == '__main__':
    args = sys.argv[1:]
    dry_run = '--dry-run' in args
    if dry_run:
        args.remove('--dry-run')
    preapprove = '--preapprove' in args
    if preapprove:
        args.remove('--preapprove')

    version = pop_version_flag(args)

    if len(args) != 1:
        sys.exit(
            f'Usage: {sys.argv[0]} <model> [--version vX.Y.Z] [--dry-run] '
            '[--preapprove] (eg. bouy)'
        )
    if not dry_run:
        confirm_clean_tree()
        # With a clean tree, HEAD is exactly the code that will be trained
        confirm_git_state(git('rev-parse', 'HEAD'))
    model = args[0]

    # Settle the version now, before hours of training. The model doesn't exist
    # yet, so predict what decides the version from its config and sources.
    if version is None:
        version = confirm_version(model, planned_description(model))
    else:
        check_version_format(version)

    if preapprove:
        print(
            "WARNING: This model will release to Github once it's finished "
            'without asking for confirmation.'
        )

    main(model, version, dry_run=dry_run, preapprove=preapprove)
