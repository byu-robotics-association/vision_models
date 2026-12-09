# Vision Models

Training and testing of YOLO models for `y_boat_core`.

## Setup

Run `uv sync` to install the necessary dependencies.  You may need to run `brew install uv`, or a windows equivalent to instal it first.

### RoboFlow

In order to download datasets, you'll need an API secret from RoboFlow.  Create your `.env` file, then put your own API secret in that file.  **Do not put your secret in the `example.env` or commit it**.

```bash
cp example.env .env
```

## Layout

```
configs/                    # Training configs, one per model (file name = model name)
  bouy.yaml
  dummy.yaml
datasets/
  sources/<model>.yaml      # Which Roboflow datasets each model uses and how to map their classes
  raw/                      # Raw Roboflow downloads, shared by all models (git-ignored)
  merged/<model>/           # Merged, class-mapped YOLO dataset (git-ignored, rebuilt each run)
manifest/
  v2/                       # Current manifest format
    manifest.schema.json    # Schema every new release manifest must match
    manifest.example.json   # Example manifest
  v1/                       # Older format, kept so earlier releases still validate
scripts/
  main.py                   # Runs the whole pipeline: pull, train, export, release
  pull_dataset.py           # Download and merge the datasets in sources/<model>.yaml
  train.py                  # Train a model from a config in configs/
  export.py                 # Export best.pt to other formats (ONNX) and check they match
  create_release.py         # Build releases/<model>-<version>/ with manifest and notes
  github_release.py         # Check a release folder and publish it as a GitHub release
  validate_manifest.py      # Check a manifest against the schema
  tests/                    # Unit tests for the dataset tooling
runs/                       # Training output from Ultralytics (git-ignored)
  <model>/weights/best.pt
releases/                   # Built releases (git-ignored)
  <model>-v<version>/
    <model>.pt
    <model>.onnx
    <model>.<file_format>   # Any other file formats that may be included
    manifest.json
    manifest.schema.json
    release_notes.md        # Used as the GitHub release description, not uploaded
example.env                 # Template for your .env file (Roboflow API key)
pyproject.toml              # Dependencies, managed with uv
```

## Usage

Here's an outline of the steps of each script in `scripts/`


#### `pull_dataset.py`

- Reads from `/datasets/sources/<model>.yaml`

- Writes to `/datasets/raw/` and `/datasets/merged/<model>/`

  ```
  Usage: ./scripts/pull_dataset.py <model> [--dry-run]
  # eg. bouy
  ```

#### `train.py`

- Reads from `/configs/<model>.yaml`

- `<model>.yaml` contains a `dataset` path, which points to `/datasets/merged/<model>/data.yaml` from the previous step

- Writes to `runs/<model>/`

  ```
  Usage: ./scripts/train.py <config>
  # eg. configs/bouy.yaml
  ```

#### `export.py`

- Reads from `runs/<model>-<n>/weights/best.pt`

- Writes the other file formats, such as `.onnx` in the same path

  ```
  Usage: ./scripts/export.py <model>
  # eg. runs/bouy/weights/best.pt
  ```

#### `create_release.py`

- Reads from `runs/<model>-<n>/weights/best.*` (output of previous step)

- Reads from `manifest/<version>/manifest.schema.json`

- Writes to `releases/<model>-<version>/`

- Records the weights the model was trained from as `base_model` in the
  manifest. To build on an earlier release, set `base_model` in the config to
  its `.pt` inside the release folder (eg.
  `releases/bouy-v1.0.0/bouy.pt`), so its `manifest.json` sits beside it and
  the new release records it by name and version

- Evaluates the released weights on the val split and writes the overall and
  per-class scores to the manifest's `metrics` and to `release_notes.md`

- The manifest (format v2) also records each dataset with the splits used and
  its `class_map` (`sources`), and the training settings from
  `configs/<model>.yaml` as they were at the training commit, with how many
  epochs actually ran and which was best (`training`)

- If no `--version` is given, suggests one by comparing with the latest
  release and asks you to confirm it:
  - **major**: classes or input size changed
  - **minor**: datasets, the splits used, or a `class_map` changed
  - **patch**: anything else, such as more epochs or a new base model

  ```
  Usage: ./scripts/create_release.py <model> [weights] [--version vX.Y.Z]
  # eg. bouy runs/bouy-2/weights/best.pt
  ```

#### `github_release.py`

- Reads from `releases/<model>-<version>/`

- Publishes release to Github using `gh` and `git` commands

  ```
  Usage: ./scripts/create_release.py <release_dir> [--dry-run]
  # eg. releases/bouy-v1.0.0 --dry-run
  ```

### `main.py`

If you just want to run everything all together, `main.py` will run the above steps, asking for confirmation before releasing it to Github.

```
Usage: ./scripts/main.py <model> [--version vX.Y.Z] [--dry-run] [--preapprove]
# eg. bouy v1.0.0 --dry-run
```