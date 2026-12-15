"""Invalid predictions must fail before they can influence model selection."""

from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import TensorDataset

from tomato_cv.provenance import DATA_CONTRACT_FILES, training_metadata
from tomato_cv.run_state import is_better
from tomato_cv.validation import classification_metrics, evaluate_classifier


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -float("inf")])
def test_classifier_rejects_nonfinite_logits(bad_value):
    logits = torch.zeros(2, 8)
    logits[0, 0] = bad_value
    with pytest.raises(RuntimeError, match="Nonfinite classifier"):
        evaluate_classifier(
            torch.nn.Identity(), TensorDataset(logits, torch.tensor([0, 1])), "cpu"
        )


def test_classifier_rejects_finite_logits_with_overflowing_loss():
    limit = torch.finfo(torch.float32).max
    logits = torch.zeros(1, 8)
    logits[0, :2] = torch.tensor([limit, -limit])
    with pytest.raises(RuntimeError, match="Nonfinite classifier"):
        evaluate_classifier(
            torch.nn.Identity(), TensorDataset(logits, torch.tensor([1])), "cpu"
        )


@pytest.mark.parametrize("classes", [7, 9])
def test_classifier_enforces_declared_eight_class_output(classes):
    with pytest.raises(ValueError, match="eight-class"):
        evaluate_classifier(
            torch.nn.Identity(),
            TensorDataset(torch.zeros(2, classes), torch.tensor([0, 1])),
            "cpu",
        )


@pytest.mark.parametrize(
    "confusion",
    [
        np.zeros((8, 8)),
        np.ones((2, 3)),
        np.array([[1.0, -1.0], [0.0, 1.0]]),
        np.array([[np.nan, 0.0], [0.0, 1.0]]),
    ],
)
def test_invalid_confusion_matrices_do_not_produce_scores(confusion):
    with pytest.raises(ValueError, match="confusion"):
        classification_metrics(confusion)


@pytest.mark.parametrize(
    "best", [None, {"val_accuracy": 0.5, "val_loss": 1.0, "global_step": 1}]
)
@pytest.mark.parametrize(
    "field,value", [("val_accuracy", float("nan")), ("val_loss", float("inf"))]
)
def test_nonfinite_classifier_metrics_cannot_be_selected(best, field, value):
    candidate = {"val_accuracy": 0.6, "val_loss": 0.8, "global_step": 2, field: value}
    with pytest.raises(ValueError, match="selection"):
        is_better("classification", candidate, best)


def test_sr_selection_preserves_exact_match_psnr_but_rejects_nan():
    candidate = {"val_psnr_db": float("inf"), "val_ssim": 1.0, "global_step": 1}
    assert is_better("super_resolution", candidate, None)
    with pytest.raises(ValueError, match="selection"):
        is_better("super_resolution", candidate | {"val_psnr_db": float("nan")}, None)


def test_unknown_task_is_rejected_even_without_a_best_checkpoint():
    with pytest.raises(ValueError, match="Unknown task"):
        is_better("typo", {}, None)


def test_sr_alignment_source_is_part_of_checkpoint_contract(tmp_path):
    root = Path(__file__).resolve().parents[1]
    paths = list(DATA_CONTRACT_FILES) + [
        str(p.relative_to(root)) for p in (root / "src/tomato_cv").glob("*.py")
    ]
    for relative in paths:
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(
            (root / relative).read_bytes() if (root / relative).exists() else b"fixture"
        )
    original = training_metadata(tmp_path)
    alignment = tmp_path / "src/tomato_cv/sr_data.py"
    alignment.write_bytes(
        alignment.read_bytes() + b"\n# changed alignment implementation\n"
    )
    assert training_metadata(tmp_path) != original
