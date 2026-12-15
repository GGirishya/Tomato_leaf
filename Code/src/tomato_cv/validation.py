"""Deterministic partition evaluation, separate from model training/selection."""

from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from tomato_cv.evaluation import rgb_to_y, resize_plane, evaluate_y, reconstruct_rgb
from tomato_cv.sr_data import load_rgb, aligned_hr


def classification_metrics(confusion: np.ndarray) -> dict:
    """Compute image accuracy, macro F1, per-class recall, and the confusion matrix.

    Rows represent true labels and columns predicted labels. A class with no
    support or no predictions contributes zero to the corresponding undefined
    precision/recall/F1 term; invalid or empty counts cannot produce a score.
    """
    confusion = np.asarray(confusion)
    if (
        confusion.ndim != 2
        or confusion.shape[0] != confusion.shape[1]
        or not confusion.size
        or not np.isfinite(confusion).all()
        or (confusion < 0).any()
        or confusion.sum() <= 0
    ):
        raise ValueError(
            "Expected a nonempty square confusion matrix with finite nonnegative counts"
        )
    true = confusion.sum(1)
    predicted = confusion.sum(0)
    correct = np.diag(confusion)
    recall = np.divide(
        correct, true, out=np.zeros_like(correct, dtype=float), where=true > 0
    )
    precision = np.divide(
        correct, predicted, out=np.zeros_like(correct, dtype=float), where=predicted > 0
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(recall),
        where=precision + recall > 0,
    )
    return {
        "accuracy": float(correct.sum() / confusion.sum()),
        "macro_f1": float(f1.mean()),
        "per_class_recall": recall.tolist(),
        "confusion_matrix": confusion.tolist(),
    }


def evaluate_classifier(
    model,
    dataset,
    device: str,
    *,
    batch_size: int = 16,
    collect_predictions: bool = False,
) -> tuple[dict, list[dict]]:
    """Evaluate the fixed eight-class classifier with gradients and augmentation off.

    Loss is summed over samples and divided by the total image count, including
    the smaller final batch. Nonfinite predictions/losses are rejected before
    selection. Prediction collection expects LeafDataset rows or a direct Subset.
    The caller restores train mode when continuing optimization.
    """
    model.eval()
    count = 0
    loss_sum = 0.0
    confusion = np.zeros((8, 8), dtype=np.int64)
    predictions = []
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        generator=torch.Generator().manual_seed(0),
    )
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to(device))
            target = labels.to(device)
            if logits.ndim != 2 or tuple(logits.shape) != (len(labels), 8):
                raise ValueError(
                    "Expected N x 8 logits for the fixed eight-class experiment"
                )
            if not torch.isfinite(logits).all():
                raise RuntimeError(
                    "Nonfinite classifier logits; evaluation cannot produce valid scores"
                )
            batch_loss = torch.nn.functional.cross_entropy(
                logits, target, reduction="sum"
            )
            if not torch.isfinite(batch_loss):
                raise RuntimeError(
                    "Nonfinite classifier loss; evaluation cannot produce valid scores"
                )
            loss_sum += float(batch_loss.cpu())
            probs = logits.softmax(1).cpu()
            chosen = probs.argmax(1)
            confusion += (
                torch.bincount(labels * 8 + chosen, minlength=64).reshape(8, 8).numpy()
            )
            if collect_predictions:
                for j in range(len(labels)):
                    index = count + j
                    actual = (
                        dataset.indices[index] if hasattr(dataset, "indices") else index
                    )
                    base = dataset.dataset if hasattr(dataset, "dataset") else dataset
                    row = base.rows[actual]
                    predictions.append(
                        {
                            "path": row["path"],
                            "leaf_id": row["leaf_id"],
                            "true_label": int(labels[j]),
                            "predicted_label": int(chosen[j]),
                            **{f"p_{k}": float(probs[j, k]) for k in range(8)},
                        }
                    )
            count += len(labels)
    if count == 0:
        raise ValueError("Empty evaluation partition")
    return (
        classification_metrics(confusion) | {"loss": loss_sum / count, "images": count},
        predictions,
    )


def sr_records(root: Path, scale: int, dataset: str = "DIV2K") -> list[dict]:
    """Return only held-out DIV2K validation or the requested final benchmark pairs."""
    if dataset not in {"DIV2K", "Set5", "Set14"}:
        raise ValueError("Unknown SR dataset")
    with (root / "artifacts/manifests/sr_pairs.csv").open() as stream:
        records = [
            r
            for r in csv.DictReader(stream)
            if r["dataset"] == dataset
            and int(r["scale"]) == scale
            and r["split"] == ("valid" if dataset == "DIV2K" else "benchmark")
        ]
    expected = {"DIV2K": 100, "Set5": 5, "Set14": 14}[dataset]
    if len(records) != expected:
        raise ValueError("Unexpected evaluation image count")
    return records


def evaluate_sr(
    model,
    root: Path,
    config: dict,
    device: str,
    *,
    dataset: str = "DIV2K",
    save_images: Path | None = None,
) -> tuple[dict, list[dict]]:
    """Evaluate full aligned images, clip output Y to [0,1], then average image scores.

    Smoke mode uses a small DIV2K center crop and cannot score final benchmarks.
    Optional saved RGB images use the common bicubic chroma reconstruction.
    The caller restores train mode when continuing optimization.
    """
    model.eval()
    records = sr_records(root, config["scale"], dataset)
    smoke = config["mode"] == "smoke"
    if smoke and dataset != "DIV2K":
        raise ValueError("Smoke models cannot be evaluated on final benchmarks")
    if smoke:
        records = records[: config["smoke_val_images"]]
    scores = []
    with torch.inference_mode():
        for record in records:
            lr = load_rgb(root / record["lr_path"])
            hr = aligned_hr(load_rgb(root / record["hr_path"]), lr, config["scale"])
            if smoke:
                p = config["smoke_val_lr_crop"]
                h, w = lr.shape[:2]
                top = (h - p) // 2
                left = (w - p) // 2
                f = config["scale"]
                lr = lr[top : top + p, left : left + p]
                hr = hr[f * top : f * (top + p), f * left : f * (left + p)]
            y = rgb_to_y(lr)
            reference = rgb_to_y(hr)
            shortcut = resize_plane(y, reference.shape)
            x = torch.from_numpy(y[None, None].astype(np.float32)).to(device)
            bicubic = torch.from_numpy(shortcut[None, None].astype(np.float32)).to(
                device
            )
            output = model(x, bicubic=bicubic) if model.residual else model(x)
            prediction = output[0, 0].cpu().numpy().astype(np.float64)
            if not np.isfinite(prediction).all():
                raise RuntimeError("Nonfinite SR output")
            prediction = np.clip(prediction, 0, 1)
            scores.append(
                {
                    "dataset": dataset,
                    "image_id": record["image_id"],
                    "scale": config["scale"],
                    **evaluate_y(reference, prediction, config["scale"]),
                }
            )
            if save_images is not None:
                from PIL import Image

                save_images.mkdir(parents=True, exist_ok=True)
                np.save(
                    save_images / f"{record['image_id']}_predicted_y.npy", prediction
                )
                Image.fromarray(
                    np.rint(reconstruct_rgb(lr, prediction) * 255).astype(np.uint8)
                ).save(save_images / f"{record['image_id']}_predicted_rgb.png")
    return {
        "psnr_db": float(np.mean([r["psnr_db"] for r in scores])),
        "ssim": float(np.mean([r["ssim"] for r in scores])),
        "images": len(scores),
        "protocol": (
            "smoke_center_crop" if smoke else "full_image_Y_div255_factor_border"
        ),
    }, scores
