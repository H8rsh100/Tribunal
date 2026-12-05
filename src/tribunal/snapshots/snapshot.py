"""Local CSV and Parquet snapshotting, manifest serialization, and verification."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path

import polars as pl
from pydantic import BaseModel, ConfigDict

from tribunal import __version__
from tribunal.spec import canonical_json_str, sha256_canonical

_REMOTE_PREFIXES: tuple[str, ...] = ("http:", "https:", "s3:", "gs:", "az:", "ftp:")


class SnapshotIntegrityError(ValueError):
    """Raised when a snapshot Parquet file or manifest fails integrity verification."""


class ColumnSchemaEntry(BaseModel):
    """Deterministic column name and Polars dtype record."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    dtype: str


class SnapshotManifest(BaseModel):
    """Canonical manifest metadata for a materialized Parquet snapshot."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_file_name: str
    row_count: int
    column_schema: tuple[ColumnSchemaEntry, ...]
    parquet_sha256: str
    creation_tool_version: str

    @property
    def snapshot_id(self) -> str:
        """Return the SHA-256 hex digest of the canonical manifest JSON."""
        return sha256_canonical(self.model_dump(mode="json"))


def _ensure_local_source(source: Path | str) -> Path:
    raw = str(source)
    lower = raw.lower()
    if "://" in lower or lower.startswith(_REMOTE_PREFIXES):
        msg = f"Remote URIs are not permitted for snapshots: {raw!r}."
        raise ValueError(msg)
    path = Path(source)
    if path.parts and path.parts[0].lower() in _REMOTE_PREFIXES:
        msg = f"Remote URIs are not permitted for snapshots: {raw!r}."
        raise ValueError(msg)
    if not path.exists():
        msg = f"Snapshot source file not found: {path}"
        raise FileNotFoundError(msg)
    if not path.is_file():
        msg = f"Snapshot source is not a file: {path}"
        raise ValueError(msg)
    if path.suffix.lower() not in {".csv", ".parquet"}:
        msg = f"Only local .csv and .parquet files are supported, got {path.suffix!r}."
        raise ValueError(msg)
    return path


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def create_snapshot(
    source_path: Path | str,
    output_dir: Path | str,
    *,
    column_order: Sequence[str] | None = None,
    dtypes: Mapping[str, pl.DataType | type[pl.DataType]] | None = None,
) -> tuple[Path, Path, SnapshotManifest]:
    """Read a local CSV or Parquet file, write deterministic Parquet, and emit a manifest."""
    src = _ensure_local_source(source_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pl.read_csv(src) if src.suffix.lower() == ".csv" else pl.read_parquet(src)

    if dtypes:
        cast_exprs = [pl.col(col).cast(dtype) for col, dtype in dtypes.items()]
        df = df.with_columns(cast_exprs)

    if column_order is not None:
        ordered = list(column_order)
        if sorted(ordered) != sorted(df.columns) or len(ordered) != len(df.columns):
            msg = "column_order must match the exact set of source columns."
            raise ValueError(msg)
    else:
        ordered = sorted(df.columns)

    df = df.select(ordered)

    parquet_path = out_dir / f"{src.stem}.parquet"
    df.write_parquet(parquet_path, compression="zstd", statistics=True)

    parquet_sha = _sha256_file(parquet_path)
    schema_entries = tuple(
        ColumnSchemaEntry(name=name, dtype=str(dtype)) for name, dtype in df.schema.items()
    )
    manifest = SnapshotManifest(
        source_file_name=src.name,
        row_count=df.height,
        column_schema=schema_entries,
        parquet_sha256=parquet_sha,
        creation_tool_version=__version__,
    )

    manifest_path = out_dir / f"{src.stem}.manifest.json"
    manifest_path.write_text(
        canonical_json_str(manifest.model_dump(mode="json")) + "\n",
        encoding="utf-8",
    )
    return parquet_path, manifest_path, manifest


def load_manifest(manifest_path: Path | str) -> SnapshotManifest:
    """Load and validate a SnapshotManifest JSON file."""
    path = Path(manifest_path)
    if not path.is_file():
        msg = f"Snapshot manifest not found: {path}"
        raise FileNotFoundError(msg)
    return SnapshotManifest.model_validate_json(path.read_text(encoding="utf-8"))


def verify_snapshot(
    parquet_path: Path | str,
    manifest: SnapshotManifest | Path | str,
    *,
    expected_snapshot_id: str | None = None,
) -> SnapshotManifest:
    """Verify Parquet SHA-256, schema, row count, and optional snapshot ID."""
    pq_path = Path(parquet_path)
    if not pq_path.is_file():
        msg = f"Snapshot Parquet file not found: {pq_path}"
        raise FileNotFoundError(msg)

    resolved_manifest = (
        manifest if isinstance(manifest, SnapshotManifest) else load_manifest(manifest)
    )

    if expected_snapshot_id is not None and resolved_manifest.snapshot_id != expected_snapshot_id:
        msg = (
            f"Snapshot ID mismatch: expected {expected_snapshot_id}, "
            f"got {resolved_manifest.snapshot_id}."
        )
        raise SnapshotIntegrityError(msg)

    actual_sha = _sha256_file(pq_path)
    if actual_sha != resolved_manifest.parquet_sha256:
        msg = (
            f"Parquet SHA-256 mismatch: expected {resolved_manifest.parquet_sha256}, "
            f"got {actual_sha}."
        )
        raise SnapshotIntegrityError(msg)

    df = pl.read_parquet(pq_path)
    if df.height != resolved_manifest.row_count:
        msg = f"Row count mismatch: expected {resolved_manifest.row_count}, got {df.height}."
        raise SnapshotIntegrityError(msg)

    actual_schema = tuple(
        ColumnSchemaEntry(name=name, dtype=str(dtype)) for name, dtype in df.schema.items()
    )
    if actual_schema != resolved_manifest.column_schema:
        msg = (
            f"Column schema mismatch: expected {resolved_manifest.column_schema}, "
            f"got {actual_schema}."
        )
        raise SnapshotIntegrityError(msg)

    return resolved_manifest
