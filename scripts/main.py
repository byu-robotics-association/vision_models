import sys

from create_release import main as create_release
from export import FORMATS
from export import main as export_formats
from pull_dataset import main as pull_dataset
from train import main as train

from scripts.github import confirm_clean_tree, confirm_git_state, git
from scripts.github import main as github_release


def main(
    model: str, version: str, dry_run: bool = True, preapprove: bool = False
) -> None:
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
    release_path = create_release(model, version, weights)

    # release to Github
    if not dry_run and not preapprove:
        github_release(release_path, dry_run=True)

        BOOL_MAP = {
            '': True,  # Just pressing Enter picks the default (the capital Y)
            'y': True,
            'yes': True,
            'n': False,
            'no': False,
        }

        # Keep asking until the answer is one we recognize
        while True:
            answer = input('Do you want to release to Github? (Y/n) ')
            try:
                should_continue = BOOL_MAP[answer.strip().lower()]
                break
            except KeyError:
                print(f'{answer!r} is not a valid answer. Please enter y or n.')

        if not should_continue:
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

    if len(args) != 2:
        sys.exit(
            f'Usage: {sys.argv[0]} <model> <version> [--dry-run] (eg. bouy v1.0.0)'
        )
    if not args[1].startswith('v'):
        sys.exit(f'Usage: <version> {args[1]} must start with v')
    if not dry_run:
        confirm_clean_tree()
        # With a clean tree, HEAD is exactly the code that will be trained
        confirm_git_state(git('rev-parse', 'HEAD'))
    if preapprove:
        print(
            "WARNING: This model will release to Github once it's finished "
            'without asking for confirmation.'
        )

    main(args[0], args[1], dry_run=dry_run, preapprove=preapprove)
