"""Report generation must describe the supplied run, including negative outcomes."""

import csv
from pathlib import Path
import runpy

import pytest


@pytest.fixture
def report_helpers(tmp_path, monkeypatch):
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "matplotlib"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    script = (
        Path(__file__).resolve().parents[1] / "scripts/build_final_evaluation_report.py"
    )
    return runpy.run_path(str(script))


def test_report_uses_actual_checkpoint_selections(report_helpers):
    release = {
        "classification_candidates": [{}, {}],
        "models": [
            {
                "task": "classification",
                "run_id": "C03",
                "validation_selection": {"global_step": 123, "epoch": 2},
            },
            {
                "task": "super_resolution",
                "run_id": "S-A2",
                "validation_selection": {"global_step": 45000},
            },
            {
                "task": "super_resolution",
                "run_id": "S-B3",
                "validation_selection": {"global_step": 60000},
            },
        ],
    }
    text = report_helpers["selection_description"](release)
    assert "2 classifier candidates" in text
    assert "C03 at update 123, epoch 3" in text
    assert "S-A2 at update 45,000" in text and "S-B3 at update 60,000" in text
    assert "B02" not in text and "9,481" not in text


@pytest.mark.parametrize("success", [True, False])
def test_report_preserves_failing_as_well_as_passing_sr_results(
    report_helpers, success
):
    checks = [
        {
            "dataset": "Set5",
            "beats_bilinear_and_bicubic_psnr_and_ssim": success,
            "set5_target_met": success,
        },
        {
            "dataset": "Set14",
            "beats_bilinear_and_bicubic_psnr_and_ssim": True,
            "set5_target_met": None,
        },
    ]
    text = report_helpers["sr_requirement_summary"](checks)
    assert f"{2 if success else 1} of 2 model/dataset comparisons" in text
    assert f"{1 if success else 0} of 1 Set5 evaluations" in text


def test_report_does_not_claim_success_without_checks(report_helpers):
    with pytest.raises(ValueError, match="No SR requirement"):
        report_helpers["sr_requirement_summary"]([])


@pytest.mark.parametrize(
    "errors", [[], [{"path": "leaf.png", "true_label": 1, "predicted_label": 2}]]
)
def test_error_csv_supports_zero_or_more_errors(report_helpers, tmp_path, errors):
    path = tmp_path / "errors.csv"
    fields = ["path", "true_label", "predicted_label"]
    report_helpers["write_error_table"](path, errors, fields)
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == fields
        assert len(list(reader)) == len(errors)
    assert not path.with_suffix(".csv.part").exists()
