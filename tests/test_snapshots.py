"""Tests for tribunal.snapshots: local CSV/Parquet snapshotting and verification."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from tribunal.snapshots import (
    ColumnSchemaEntry,
    SnapshotIntegrityError,
    SnapshotManifest,
    create_snapshot,
    load_manifest,
    verify_snapshot,
)


def test_create_snapshot_from_csv_deterministic_column_order(tmp_path: Path) -> None:
    """Identical data with permuted CSV column order yields identical snapshot_id."""
    csv_a = tmp_path / "prices.csv"
    csv_a.write_text(
        "z_ret,date,a_vol\n0.01,2024-01-01,1.2\n-0.02,2024-01-02,1.5\n", encoding="utf-8"
    )

    csv_b_dir = tmp_path / "other"
    csv_b_dir.mkdir()
    csv_b = csv_b_dir / "prices.csv"
    csv_b.write_text(
        "date,a_vol,z_ret\n2024-01-01,1.2,0.01\n2024-01-02,1.5,-0.02\n", encoding="utf-8"
    )

    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"

    pq_a, man_a_path, man_a = create_snapshot(csv_a, out_a)
    pq_b, man_b_path, man_b = create_snapshot(csv_b, out_b)

    assert pq_a.exists()
    assert pq_b.exists()
    assert man_a_path.exists()
    assert man_b_path.exists()
    assert [c.name for c in man_a.column_schema] == ["a_vol", "date", "z_ret"]
    assert man_a.row_count == 2
    assert man_a.source_file_name == "prices.csv"
    assert man_a.parquet_sha256 == man_b.parquet_sha256
    assert man_a.snapshot_id == man_b.snapshot_id

    verified = verify_snapshot(pq_a, man_a_path, expected_snapshot_id=man_a.snapshot_id)
    assert verified == man_a
    assert load_manifest(man_a_path) == man_a


def test_create_snapshot_from_parquet_with_dtypes_and_order(tmp_path: Path) -> None:
    """Parquet input supports explicit column_order and deterministic dtypes."""
    source_pq = tmp_path / "input.parquet"
    df = pl.DataFrame({"b": [1, 2, 3], "a": [1.0, 2.0, 3.0]})
    df.write_parquet(source_pq)

    pq_path, _, manifest = create_snapshot(
        source_pq,
        tmp_path / "snap",
        column_order=["b", "a"],
        dtypes={"b": pl.Int64, "a": pl.Float32},
    )
    assert manifest.column_schema == (
        ColumnSchemaEntry(name="b", dtype="Int64"),
        ColumnSchemaEntry(name="a", dtype="Float32"),
    )
    verified = verify_snapshot(pq_path, manifest, expected_snapshot_id=manifest.snapshot_id)
    assert verified.row_count == 3


def test_verify_snapshot_raises_on_tampering(tmp_path: Path) -> None:
    """verify_snapshot raises SnapshotIntegrityError on byte, manifest, or ID mismatch."""
    csv_path = tmp_path / "data.csv"
    csv_path.write_text("x,y\n1,2\n3,4\n", encoding="utf-8")
    pq_path, man_path, manifest = create_snapshot(csv_path, tmp_path / "out")

    # Wrong expected_snapshot_id.
    with pytest.raises(SnapshotIntegrityError, match="Snapshot ID mismatch"):
        verify_snapshot(pq_path, man_path, expected_snapshot_id="0" * 64)

    # Tampered manifest row_count with matching parquet bytes.
    bad_manifest = SnapshotManifest(
        source_file_name=manifest.source_file_name,
        row_count=999,
        column_schema=manifest.column_schema,
        parquet_sha256=manifest.parquet_sha256,
        creation_tool_version=manifest.creation_tool_version,
    )
    with pytest.raises(SnapshotIntegrityError, match="Row count mismatch"):
        verify_snapshot(pq_path, bad_manifest)

    # Tampered manifest column_schema.
    bad_schema = SnapshotManifest(
        source_file_name=manifest.source_file_name,
        row_count=manifest.row_count,
        column_schema=(ColumnSchemaEntry(name="wrong", dtype="Int64"),),
        parquet_sha256=manifest.parquet_sha256,
        creation_tool_version=manifest.creation_tool_version,
    )
    with pytest.raises(SnapshotIntegrityError, match="Column schema mismatch"):
        verify_snapshot(pq_path, bad_schema)

    # Tampered Parquet file bytes.
    pq_path.write_bytes(pq_path.read_bytes() + b"\x00")
    with pytest.raises(SnapshotIntegrityError, match="Parquet SHA-256 mismatch"):
        verify_snapshot(pq_path, man_path)


def test_snapshot_rejects_invalid_inputs(tmp_path: Path) -> None:
    """Unsupported extensions, remote URIs, and mismatched column_order fail."""
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match=r"Only local \.csv and \.parquet"):
        create_snapshot(txt_file, tmp_path / "out")

    with pytest.raises(ValueError, match="Snapshot source is not a file"):
        create_snapshot(tmp_path, tmp_path / "out")

    with pytest.raises(FileNotFoundError, match="Snapshot manifest not found"):
        load_manifest(tmp_path / "nonexistent.manifest.json")

    with pytest.raises(ValueError, match="Remote URIs are not permitted"):
        create_snapshot(Path("https://example.com/data.csv"), tmp_path / "out")

    csv_path = tmp_path / "ok.csv"
    csv_path.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="column_order must match"):
        create_snapshot(csv_path, tmp_path / "out", column_order=["a", "missing"])

    with pytest.raises(FileNotFoundError):
        create_snapshot(tmp_path / "missing.csv", tmp_path / "out")

    with pytest.raises(FileNotFoundError):
        verify_snapshot(tmp_path / "missing.parquet", tmp_path / "missing.json")
