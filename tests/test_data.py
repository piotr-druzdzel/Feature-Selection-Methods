from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from featsel.data import FEATURES, MEMBER, UNKNOWN, encode, fetch, read_breast_cancer, sha256

ROWS = (
    b"no-recurrence-events,30-39,premeno,30-34,0-2,no,3,left,left_low,no\n"
    b"recurrence-events,50-59,ge40,5-9,0-2,?,2,right,?,yes\n"
)


@pytest.fixture
def archive(tmp_path: Path) -> str:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zipped:
        zipped.writestr(MEMBER, ROWS)
    path = tmp_path / "archive.zip"
    path.write_bytes(buffer.getvalue())
    return path.as_uri()


def test_fetch_extracts_checks_and_caches(archive: str, tmp_path: Path) -> None:
    target = tmp_path / "data" / MEMBER

    assert fetch(target, url=archive, expected_sha256=sha256(ROWS)) == target
    assert target.read_bytes() == ROWS
    # The cached file is used: a second call works although the address does not exist.
    fetch(target, url="file:///does/not/exist", expected_sha256=sha256(ROWS))


def test_fetch_rejects_a_changed_file(archive: str, tmp_path: Path) -> None:
    target = tmp_path / "data" / MEMBER

    with pytest.raises(ValueError, match="checksum mismatch"):
        fetch(target, url=archive, expected_sha256="0" * 64)
    assert not target.exists()


def test_read_makes_missing_values_a_category(tmp_path: Path) -> None:
    path = tmp_path / MEMBER
    path.write_bytes(ROWS)

    features, recurrence = read_breast_cancer(path)

    assert list(features.columns) == FEATURES
    assert recurrence.tolist() == [0, 1]
    assert features["node_caps"].tolist() == ["no", UNKNOWN]


def test_encode_keeps_the_order_of_ranges(tmp_path: Path) -> None:
    path = tmp_path / MEMBER
    path.write_bytes(ROWS)
    features, _ = read_breast_cancer(path)

    encoded, origin = encode(features)

    assert encoded["tumor_size"].tolist() == [30.0, 5.0]
    assert encoded["deg_malig"].tolist() == [3.0, 2.0]
    assert encoded[["node_caps_no", "node_caps_unknown"]].to_numpy().tolist() == [[1, 0], [0, 1]]
    assert len(origin) == encoded.shape[1]
    assert set(origin) == set(FEATURES)
    pd.testing.assert_index_equal(encoded.columns, encoded.columns.unique())
