# Low-Resolution Tomato Leaf Recognition: source code

Authored by: Rajkumar Kushwaha

Group 3 project team: Girishya, G; Rajkumar Kushwaha.

This source package contains the implemented data preparation, model architectures, training, validation-based checkpoint selection, final evaluation, paired recognition study, and automated tests. The report is submitted separately.

## Install and test

Use Python 3.11 on macOS or Linux/WSL2. Native Windows is not supported because the coordinator uses POSIX file locking. From this `Code` directory:

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pip check
python -m pytest -m 'not integration' -q
```

The data-free tests require no downloaded dataset, pretrained weights or GPU. Data-dependent tests have the `integration` marker. Tests do not reproduce the report's training scores. After acquiring data, run the diagnostics and full integration checks before starting a new formal training queue.

## Inspect and reproduce

- `src/tomato_cv/models.py`: custom classifiers and both FSRCNN-style SR variants.
- `src/tomato_cv/datasets.py`, `splits.py`, `sr_data.py`: preprocessing, grouped splits and paired SR data.
- `src/tomato_cv/training.py`, `checkpoint.py`, `run_state.py`: optimization, checkpointing and recovery.
- `src/tomato_cv/evaluation.py`, `downstream.py`, `release.py`: metrics, paired inference and frozen releases.
- `configs/experiments/`: all eight classifier configurations and four SR configurations.
- `scripts/`: acquisition, checks, training, monitoring, evaluation and evidence-generation entry points.
- `tests/`: automated software and numerical checks.
- [Full reproduction steps](docs/REPRODUCING.md): acquisition through final and paired evaluation.
- [Runtime profiles](docs/RUNTIME.md): maintained code versus the original experiment environment.
- [Third-party attribution](THIRD_PARTY.md): architectures, reference implementations and data sources.
- `tools/check_publication.py`: repository publication helper; its validation functions are covered by the tests. Its command-line entry point requires a Git checkout and is not needed for this standalone export.

Run `python scripts/acquire_data.py --help`, `python scripts/train_classifier.py --help`, or another script's `--help` to inspect its options. Dataset acquisition requires internet access and substantial disk space. Full-budget training requires completing the readiness gates described in the reproduction guide.

## What can run immediately

The installation and data-free tests above run without a GPU, dataset, saved model, or earlier project folder. Internet access is needed to install dependencies. The package uses paths relative to its own `Code` directory; it does not require the original computer's folder layout.

Data-dependent commands require the downloaded datasets and generated manifests. Full training additionally requires the diagnostic gates, adequate disk space and compute. Predictions require a trained checkpoint. Since the submission excludes data, weights and experimental outputs, it cannot immediately reproduce the reported predictions or provide a pretrained demo. Run the acquisition and training steps to generate those artifacts locally.

CPU testing and help commands were verified from this ZIP in a new Python 3.11 virtual environment. Linux/WSL2 are supported by the implementation but were not independently tested for this submission; native Windows requires WSL2. GPU checks and training must be verified on the backend being used.

## Code version and reported results

This export is based on the merged main code at `9abeeb9613499ab5d0c48f47c49d4b66400b148e`, including the reviewed acquisition, crash-recovery and dependency fixes, plus the submission revisions described in `CODE_VERSION.md`. The maintained defaults are PyTorch 2.15.0, TorchVision 0.29.2 and Pillow 13.0.0. The report records the original November experiment using PyTorch 2.4.0 / TorchVision 0.19.0 on Apple M4/MPS. The new dependency profile has not regenerated those measurements. See `CODE_VERSION.md` and the runtime guide for exact provenance and historical inspection.

## Verification

The source includes automated checks for architecture shapes, gradients, image metrics, split leakage, sampler replay, checkpoint recovery, release protection and invalid evaluation scores. Core APIs explain tensor dimensions, preprocessing, optimization and checkpoint selection. See `CODE_VERSION.md` for the tested environment and revision history.

Historical checkpoints require their matching source and runtime because compatibility checks use file fingerprints. Fresh reproduction must generate its own readiness evidence.

## Exclusions

No datasets, trained models, experimental results/outputs, local environments, Git history, credentials or generated caches are included. Training and evaluation scripts regenerate their outputs after setup and acquisition. The original ten-category proposal was reduced to eight verified categories; keep that declared scope and the fixed grouped splits.
