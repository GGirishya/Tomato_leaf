# Source provenance

Authored by: Rajkumar Kushwaha

Repository: https://github.com/soyRex-codes/tomato-leaf-super-resolution

## Base revision

- Merged main revision: `9abeeb9613499ab5d0c48f47c49d4b66400b148e`.
- Git source tree: `c11a574bfffc9f69e960e5d5e684e0da622b00b5`.
- The checked tree was byte-identical to merged main before the standalone export.
- The initial export adapted README/provenance and reproduction/runtime wording to exclude repository result summaries and charts.

## Local submission audit: December 5, 2026

This submission includes local changes on top of that base. It is not a byte-identical checkout of merged main, and these audit changes have not been pushed to GitHub.

- `validation.py`: reject nonfinite classifier logits/losses, incorrect eight-class output dimensions, and invalid confusion matrices before producing scores.
- `run_state.py`: validate selection metrics even for the first candidate; reject unknown tasks and undefined/nonfinite scores while preserving positive infinite PSNR for exact image matches.
- `provenance.py`: include `sr_data.py` in the source contract so changed LR/HR alignment cannot silently reuse checkpoint compatibility metadata.
- `tests/test_evaluation_safety.py`: 17 regression cases covering those failure modes.
- Core modules: 66 additional explanatory docstrings and comments on tensor shapes, coordinate alignment, common chroma, metric definitions, learning schedules, selection and checkpoint transactions.
- Python files: consistent expanded formatting and removal of 18 unused imports.
- Dependency files, class lists and experiment configurations are unchanged. The descriptive scope-approval field now names Rajkumar Kushwaha instead of a generic role label. Model architecture, training loss/schedule, splitting, SR metric calculations and paired-analysis calculations have unchanged executable statements apart from the stated safety guards.

Verification: 122 data-free tests and three real-data loader tests passed. Eight command help checks, dependency consistency and selected static checks passed. A separate Python 3.11 virtual environment installed this source package and its dependencies successfully, with system site-packages disabled; imports and tests ran from outside the project directory. The maintained test environment used Python 3.11.14, PyTorch 2.15.0, TorchVision 0.29.2 and Pillow 13.0.0.

## Submission wording and fresh-install check

- Replaced conversational approval wording with the category-verification rationale and named approval record.
- Clarified immediate CPU testing versus acquisition/training/inference prerequisites; native Windows needs WSL2. The fresh installation was verified on macOS, not independently on Linux/CUDA.
- Corrected a documentation link to experimental summaries excluded from the archive, and kept the private-folder exclusion check in the publication helper.
- Updated the final-evaluation report generator to use the supplied release's classifier, selected updates, completion timestamp and measured requirement checks. It no longer repeats fixed November selections, success claims, or a test-pass count that it did not execute. A header-only error CSV is valid when there are no classifier mistakes.
- Added six report-generation regression cases. The optional Stage 2 narrative generator is explicitly labeled as a historical template.

## Historical results and checkpoint compatibility

Original experiment import: `2feaaccf0a00991426ddcdeedafc987075819a44`. Its runtime used PyTorch 2.4.0 / TorchVision 0.19.0 on Apple M4/MPS. Read `docs/RUNTIME.md` for historical inspection.

Even comment or formatting edits change byte-level source fingerprints. Fresh runs must regenerate readiness evidence; historical checkpoints require their matching archived source and runtime. Do not alter saved source/version fingerprints or disable compatibility checks.

No full-budget training, GPU replay verification, or final model scoring was run during this submission audit. The report and its LaTeX assets remain byte-identical to the previously reviewed edition and contain the original verified experiment results.
