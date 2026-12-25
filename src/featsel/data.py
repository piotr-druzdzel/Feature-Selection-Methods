"""Download, verify and read the UCI Breast Cancer data.

The data are not part of the repository. The notebook downloads them once from the UCI
Machine Learning Repository, checks the SHA-256 of the data file against the value below,
and keeps it under ``data/`` for the next run.
"""

from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/14/breast+cancer.zip"
MEMBER = "breast-cancer.data"
SHA256 = "ca7d3fa97b62ff967b6894ffbb3acaaf4a51062e0149e5950b3ad6f685970b65"

TARGET = "recurrence"
LABELS = {
    "age": "Age group",
    "menopause": "Menopause",
    "tumor_size": "Tumour size",
    "inv_nodes": "Affected lymph nodes",
    "node_caps": "Node capsule broken",
    "deg_malig": "Degree of malignancy",
    "breast": "Left or right breast",
    "breast_quad": "Quadrant of the breast",
    "irradiat": "Radiotherapy",
}
FEATURES = list(LABELS)
ORDERED = ["age", "tumor_size", "inv_nodes", "deg_malig"]
UNKNOWN = "unknown"


def sha256(content: bytes) -> str:
    """The SHA-256 of ``content`` as a hexadecimal string."""
    return hashlib.sha256(content).hexdigest()


def fetch(
    destination: Path,
    *,
    url: str = URL,
    member: str = MEMBER,
    expected_sha256: str = SHA256,
    timeout: float = 60.0,
) -> Path:
    """Download the archive at ``url`` and save its ``member`` to ``destination``.

    Nothing is downloaded if ``destination`` already holds a file with the expected checksum.
    A downloaded file with any other checksum is rejected and not written.
    """
    if destination.is_file() and sha256(destination.read_bytes()) == expected_sha256:
        return destination
    with urllib.request.urlopen(url, timeout=timeout) as response:
        archive = response.read()
    with zipfile.ZipFile(io.BytesIO(archive)) as zipped:
        content = zipped.read(member)
    actual = sha256(content)
    if actual != expected_sha256:
        raise ValueError(
            f"checksum mismatch for {member}: expected {expected_sha256}, got {actual}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    partial.write_bytes(content)
    partial.replace(destination)
    return destination


def read_breast_cancer(path: Path) -> tuple[pd.DataFrame, pd.Series[int]]:
    """The nine categorical attributes as strings, and whether the cancer came back (0 or 1).

    A missing value ("?" in the file) becomes a category of its own.
    """
    frame = pd.read_csv(path, header=None, names=[TARGET, *FEATURES], dtype=str)
    recurrence = (frame.pop(TARGET) == "recurrence-events").astype(int)
    return frame.replace("?", UNKNOWN), recurrence


def lower_bound(column: pd.Series[str]) -> pd.Series[float]:
    """The first number of a range such as ``"30-34"``, so that ranges keep their order."""
    return column.str.split("-").str[0].astype(float)


def encode(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Numeric columns for models, and the attribute that each column came from.

    Ordered attributes (ranges and grades) become one number; the others one 0/1 column per
    category.
    """
    parts: list[pd.DataFrame] = []
    origin: list[str] = []
    for name in frame.columns:
        if name in ORDERED:
            part = lower_bound(frame[name]).to_frame(name)
        else:
            part = pd.get_dummies(frame[name], prefix=name, dtype=float)
        parts.append(part)
        origin += [name] * part.shape[1]
    return pd.concat(parts, axis=1), origin
