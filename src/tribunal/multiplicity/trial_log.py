"""Append-only local trial log with hash chain and content-addressed series storage."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import polars as pl
import scipy.stats as stats
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, ValidationError

from tribunal.spec import PrimaryMetric, canonical_json_str, sha256_canonical

FloatArray = NDArray[np.float64]
GENESIS_PREV_HASH: str = "0" * 64


class TrialLogTamperError(ValueError):
    """Raised when the trial log hash chain or stored series bytes fail verification."""


class ReturnSummaryStats(BaseModel):
    """Summary statistics for a per-period return series."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    n_obs: int
    mean: float
    std: float
    skewness: float
    kurtosis: float
    sharpe: float


class TrialRecord(BaseModel):
    """Immutable trial record stored in the append-only trial log."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    family_id: str
    trial_id: str
    config_hash: str
    sequence_number: int
    previous_record_hash: str
    metric_name: PrimaryMetric
    summary_stats: ReturnSummaryStats | None
    series_sha256: str
    label: str | None = None
    timestamp: str | None = None


def _record_body_for_hash(record: TrialRecord) -> dict[str, object]:
    return {
        "family_id": record.family_id,
        "config_hash": record.config_hash,
        "sequence_number": record.sequence_number,
        "previous_record_hash": record.previous_record_hash,
        "metric_name": record.metric_name.value,
        "summary_stats": (
            record.summary_stats.model_dump(mode="json")
            if record.summary_stats is not None
            else None
        ),
        "series_sha256": record.series_sha256,
        "label": record.label,
        "timestamp": record.timestamp,
    }


def compute_return_summary_stats(series: FloatArray) -> ReturnSummaryStats:
    """Compute per-period summary statistics with non-excess kurtosis."""
    arr = np.asarray(series, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2 or not np.all(np.isfinite(arr)):
        msg = "Return series must be 1D with at least 2 finite observations."
        raise ValueError(msg)
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=1))
    if std_val <= 0.0:
        msg = "Return series must have strictly positive standard deviation."
        raise ValueError(msg)
    skew_val = float(stats.skew(arr, bias=True))
    kurt_val = float(stats.kurtosis(arr, fisher=False, bias=True))
    return ReturnSummaryStats(
        n_obs=int(arr.size),
        mean=mean_val,
        std=std_val,
        skewness=skew_val,
        kurtosis=kurt_val,
        sharpe=mean_val / std_val,
    )


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _series_path(store_dir: Path, series_sha256: str) -> Path:
    return store_dir / "series" / f"{series_sha256}.parquet"


def _store_series(store_dir: Path, series: FloatArray) -> str:
    arr = np.asarray(series, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 1 or not np.all(np.isfinite(arr)):
        msg = "series must be a non-empty 1D finite array."
        raise ValueError(msg)
    series_dir = store_dir / "series"
    series_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = series_dir / "_pending.parquet"
    pl.DataFrame({"value": arr}).write_parquet(tmp_path, compression="zstd", statistics=True)
    raw_bytes = tmp_path.read_bytes()
    digest = _sha256_bytes(raw_bytes)
    target = _series_path(store_dir, digest)
    if target.exists():
        tmp_path.unlink()
        if _sha256_bytes(target.read_bytes()) != digest:
            msg = f"Existing stored series failed SHA-256 check: {target}"
            raise TrialLogTamperError(msg)
    else:
        tmp_path.replace(target)
    return digest


def load_series(store_dir: Path | str, series_sha256: str) -> FloatArray:
    """Load and SHA-256 verify a stored Parquet series."""
    path = _series_path(Path(store_dir), series_sha256)
    if not path.is_file():
        msg = f"Stored series not found: {path}"
        raise FileNotFoundError(msg)
    actual_sha = _sha256_bytes(path.read_bytes())
    if actual_sha != series_sha256:
        msg = f"Series SHA-256 mismatch: expected {series_sha256}, got {actual_sha}."
        raise TrialLogTamperError(msg)
    df = pl.read_parquet(path)
    return np.asarray(df["value"].to_numpy(), dtype=np.float64)


def verify_chain(
    log_path: Path | str,
    *,
    store_dir: Path | str | None = None,
) -> tuple[TrialRecord, ...]:
    """Verify the entire append-only JSONL hash chain and optional series store."""
    path = Path(log_path)
    if not path.exists():
        return ()
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        return ()

    records: list[TrialRecord] = []
    expected_prev = GENESIS_PREV_HASH

    for expected_seq, line in enumerate(lines):
        if not line.strip():
            msg = f"Blank line detected at sequence {expected_seq}."
            raise TrialLogTamperError(msg)
        try:
            record = TrialRecord.model_validate_json(line)
        except ValidationError as exc:
            msg = f"Invalid trial record at line {expected_seq}: {exc}"
            raise TrialLogTamperError(msg) from exc

        if record.sequence_number != expected_seq:
            msg = f"Sequence number mismatch at line {expected_seq}: got {record.sequence_number}."
            raise TrialLogTamperError(msg)
        if record.previous_record_hash != expected_prev:
            msg = (
                f"Previous record hash mismatch at sequence {expected_seq}: "
                f"expected {expected_prev}, got {record.previous_record_hash}."
            )
            raise TrialLogTamperError(msg)

        expected_id = sha256_canonical(_record_body_for_hash(record))
        if record.trial_id != expected_id:
            msg = (
                f"trial_id hash mismatch at sequence {expected_seq}: "
                f"expected {expected_id}, got {record.trial_id}."
            )
            raise TrialLogTamperError(msg)

        if store_dir is not None:
            load_series(store_dir, record.series_sha256)

        records.append(record)
        expected_prev = record.trial_id

    return tuple(records)


def append_trial(
    log_path: Path | str,
    store_dir: Path | str,
    *,
    family_id: str,
    config: Mapping[str, object] | BaseModel,
    metric_name: PrimaryMetric,
    series: FloatArray,
    label: str | None = None,
    timestamp: str | None = None,
) -> TrialRecord:
    """Verify chain integrity, store series bytes, and append a new TrialRecord."""
    clean_family = family_id.strip()
    if not clean_family:
        msg = "family_id must be a non-empty string."
        raise ValueError(msg)

    resolved_log = Path(log_path)
    resolved_store = Path(store_dir)
    existing = verify_chain(resolved_log, store_dir=resolved_store)

    config_hash = sha256_canonical(config)
    summary_stats = (
        compute_return_summary_stats(series)
        if metric_name == PrimaryMetric.MEAN_EXCESS_RETURN_NET
        else None
    )
    series_sha = _store_series(resolved_store, series)

    seq = len(existing)
    prev_hash = GENESIS_PREV_HASH if seq == 0 else existing[-1].trial_id
    body: dict[str, object] = {
        "family_id": clean_family,
        "config_hash": config_hash,
        "sequence_number": seq,
        "previous_record_hash": prev_hash,
        "metric_name": metric_name.value,
        "summary_stats": (
            summary_stats.model_dump(mode="json") if summary_stats is not None else None
        ),
        "series_sha256": series_sha,
        "label": label,
        "timestamp": timestamp,
    }
    trial_id = sha256_canonical(body)
    record = TrialRecord(
        family_id=clean_family,
        trial_id=trial_id,
        config_hash=config_hash,
        sequence_number=seq,
        previous_record_hash=prev_hash,
        metric_name=metric_name,
        summary_stats=summary_stats,
        series_sha256=series_sha,
        label=label,
        timestamp=timestamp,
    )

    resolved_log.parent.mkdir(parents=True, exist_ok=True)
    with resolved_log.open("a", encoding="utf-8") as handle:
        handle.write(canonical_json_str(record.model_dump(mode="json")) + "\n")
    return record


def list_family(log_path: Path | str, family_id: str) -> tuple[TrialRecord, ...]:
    """Verify chain integrity and return all records belonging to ``family_id``."""
    records = verify_chain(log_path)
    return tuple(r for r in records if r.family_id == family_id)


def count_distinct(log_path: Path | str, family_id: str) -> int:
    """Count distinct ``config_hash`` values logged for ``family_id``."""
    family_records = list_family(log_path, family_id)
    return len({r.config_hash for r in family_records})
