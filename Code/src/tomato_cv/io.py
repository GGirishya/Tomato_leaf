"""Shared strict file I/O and SHA-256 identities for project artifacts."""

from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path


def file_sha256(path: Path) -> str:
    """Stream the SHA-256 identity of a file without loading it into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path: Path, value: object) -> None:
    """Write strict JSON through a sibling temporary file before replacing the destination.

    Callers own the output path; a run lock serializes training writers. Checkpoint
    durability uses its separate fsync-backed implementation in checkpoint.py.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_csv(path: Path, records: list[dict]) -> None:
    """Write a nonempty sequence of equally shaped records via a temporary sibling file."""
    if not records:
        raise ValueError("Cannot write an empty manifest")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(path)
