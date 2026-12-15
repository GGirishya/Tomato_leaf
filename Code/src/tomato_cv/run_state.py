"""Exclusive run ownership, durable CSV journals and validation-only selection."""

from __future__ import annotations
import csv
import fcntl
import math
import os
from pathlib import Path
import shutil
import tempfile


def json_numbers(value):
    """Serialize valid infinite PSNR as a string while rejecting undefined NaN metrics."""
    if isinstance(value, float):
        if math.isnan(value):
            raise ValueError("NaN metric")
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
    if isinstance(value, dict):
        return {k: json_numbers(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_numbers(v) for v in value]
    return value


def is_better(task: str, candidate: dict, best: dict | None) -> bool:
    """Compare validation scores lexicographically with deterministic tie breaking.

    Classifiers maximize accuracy, then minimize loss, then keep the earlier
    update. SR maximizes PSNR, then SSIM, then keeps the earlier update.
    Training accuracy and final test/benchmark scores never enter this decision.
    """
    if task == "classification":

        def key(x):
            accuracy, loss = float(x["val_accuracy"]), float(x["val_loss"])
            if not math.isfinite(accuracy) or not math.isfinite(loss):
                raise ValueError("Nonfinite classifier selection metrics")
            return accuracy, -loss, -int(x["global_step"])

    elif task == "super_resolution":

        def key(x):
            psnr, ssim = float(x["val_psnr_db"]), float(x["val_ssim"])
            # Positive infinity is valid PSNR for an exact pixel match.
            if math.isnan(psnr) or psnr == -math.inf or not math.isfinite(ssim):
                raise ValueError("Invalid SR selection metrics")
            return psnr, ssim, -int(x["global_step"])

    else:
        raise ValueError("Unknown task")
    candidate_key = key(candidate)
    return best is None or candidate_key > key(best)


class RunLock:
    """Hold a POSIX advisory lock so two training processes cannot own one run."""

    def __init__(self, path: Path):
        self.path = path

    def __enter__(self):
        self.stream = (self.path / ".run.lock").open("a")
        try:
            fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.stream.close()
            raise RuntimeError("Another process owns this run")
        return self

    def __exit__(self, *args):
        fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
        self.stream.close()


class Journal:
    """Append metric CSVs with checkpointed row counts for crash recovery.

    On resume, validate every journal before changing files and atomically trim
    uncheckpointed tail rows. Missing committed rows are an error, not fabricated.
    Call sync before saving state and close when leaving the training runner.
    """

    def __init__(
        self, path: Path, schemas: dict[str, list[str]], counts: dict | None = None
    ):
        self.streams = {}
        self.writers = {}
        self.counts = {}
        if counts is not None:
            if set(counts) != set(schemas):
                raise ValueError("Checkpoint journal names differ")
            retained = {}
            # Validate every log before changing any. A bad later log must not
            # destroy the earlier files needed to diagnose or retry recovery.
            for name, fields in schemas.items():
                expected = counts[name]
                if type(expected) is not int or expected < 0:
                    raise ValueError("Invalid checkpoint journal row count")
                file = path / f"{name}.csv"
                with file.open(newline="") as stream:
                    reader = csv.DictReader(stream)
                    if reader.fieldnames != fields:
                        raise ValueError("Journal schema differs")
                    rows = list(reader)
                if len(rows) < expected:
                    raise RuntimeError("Checkpoint refers to missing durable log rows")
                if any(
                    set(row) != set(fields)
                    or any(value is None for value in row.values())
                    for row in rows[:expected]
                ):
                    raise ValueError("Incomplete durable journal row")
                if len(rows) > expected:
                    retained[name] = rows[:expected]
            for name, rows in retained.items():
                file = path / f"{name}.csv"
                temporary = None
                try:
                    with tempfile.NamedTemporaryFile(
                        mode="w",
                        newline="",
                        dir=path,
                        prefix=file.name + ".",
                        suffix=".part",
                        delete=False,
                    ) as stream:
                        temporary = Path(stream.name)
                        writer = csv.DictWriter(stream, fieldnames=schemas[name])
                        writer.writeheader()
                        writer.writerows(rows)
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.replace(temporary, file)
                finally:
                    if temporary is not None:
                        temporary.unlink(missing_ok=True)
        try:
            for name, fields in schemas.items():
                self.counts[name] = counts[name] if counts is not None else 0
                stream = (path / f"{name}.csv").open("a", newline="")
                self.streams[name] = stream
                writer = csv.DictWriter(stream, fieldnames=fields)
                if counts is None:
                    writer.writeheader()
                self.writers[name] = writer
        except BaseException:
            self.close()
            raise

    def append(self, name: str, row: dict):
        self.writers[name].writerow(row)
        self.counts[name] += 1

    def sync(self):
        for stream in self.streams.values():
            stream.flush()
            os.fsync(stream.fileno())

    def close(self):
        for stream in self.streams.values():
            stream.close()


def publish_best(run: Path, relative: str | None):
    """Atomically publish the immutable selected snapshot as best.pt after last.pt commits."""
    if relative is None:
        return
    destination = run / "best.pt"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=run, suffix=".part", delete=False
        ) as stream:
            temporary = Path(stream.name)
            with (run / relative).open("rb") as source:
                shutil.copyfileobj(source, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
