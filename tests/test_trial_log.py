"""Tests for tribunal.multiplicity trial log, series store, and tamper detection."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tribunal.multiplicity import (
    ReturnSummaryStats,
    TrialLogTamperError,
    TrialRecord,
    append_trial,
    compute_return_summary_stats,
    count_distinct,
    list_family,
    load_series,
    verify_chain,
)
from tribunal.spec import PrimaryMetric


def test_append_list_count_distinct_and_load_series(tmp_path: Path) -> None:
    """Appending trials builds a hash chain, counts distinct configs, and loads series."""
    log_path = tmp_path / "trials.jsonl"
    store_dir = tmp_path / "store"

    rng = np.random.default_rng(10)
    s0 = rng.normal(0.001, 0.01, size=60)
    s1 = rng.normal(0.002, 0.01, size=60)
    s2 = rng.normal(-0.001, 0.01, size=60)

    r0 = append_trial(
        log_path,
        store_dir,
        family_id="mom_us",
        config={"lookback": 20, "rebalance": "daily"},
        metric_name=PrimaryMetric.MEAN_EXCESS_RETURN_NET,
        series=s0,
        label="baseline_lb20",
        timestamp="2026-12-01T09:00:00Z",
    )
    # Rerun of identical config_hash counts once in count_distinct.
    r1 = append_trial(
        log_path,
        store_dir,
        family_id="mom_us",
        config={"rebalance": "daily", "lookback": 20},
        metric_name=PrimaryMetric.MEAN_EXCESS_RETURN_NET,
        series=s0,
        label="rerun_lb20",
    )
    r2 = append_trial(
        log_path,
        store_dir,
        family_id="mom_us",
        config={"lookback": 60, "rebalance": "daily"},
        metric_name=PrimaryMetric.MEAN_EXCESS_RETURN_NET,
        series=s1,
    )
    r3 = append_trial(
        log_path,
        store_dir,
        family_id="other_fam",
        config={"lookback": 10},
        metric_name=PrimaryMetric.SQUARED_ERROR,
        series=s2,
    )

    assert isinstance(r0, TrialRecord)
    assert r0.sequence_number == 0
    assert r0.previous_record_hash == "0" * 64
    assert r0.timestamp == "2026-12-01T09:00:00Z"
    assert r1.sequence_number == 1
    assert r1.previous_record_hash == r0.trial_id
    assert r1.config_hash == r0.config_hash
    assert r1.timestamp is None
    assert r2.sequence_number == 2
    assert r2.previous_record_hash == r1.trial_id
    assert r3.sequence_number == 3
    assert r3.summary_stats is None

    assert r0.summary_stats is not None
    assert isinstance(r0.summary_stats, ReturnSummaryStats)
    assert r0.summary_stats.n_obs == 60
    assert r0.summary_stats.kurtosis > 0.0

    chain = verify_chain(log_path, store_dir=store_dir)
    assert len(chain) == 4
    assert len(list_family(log_path, "mom_us")) == 3
    assert len(list_family(log_path, "other_fam")) == 1
    assert list_family(log_path, "missing") == ()
    assert count_distinct(log_path, "mom_us") == 2
    assert count_distinct(log_path, "other_fam") == 1

    loaded = load_series(store_dir, r2.series_sha256)
    np.testing.assert_allclose(loaded, s1)


def test_verify_chain_detects_tampering(tmp_path: Path) -> None:
    """verify_chain rejects edited, deleted, reordered, or corrupted records and tampered series."""
    log_path = tmp_path / "trials.jsonl"
    store_dir = tmp_path / "store"
    rng = np.random.default_rng(99)
    for idx in range(3):
        append_trial(
            log_path,
            store_dir,
            family_id="fam",
            config={"idx": idx},
            metric_name=PrimaryMetric.MEAN_EXCESS_RETURN_NET,
            series=rng.normal(0.0, 0.01, size=30),
        )

    original_lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(original_lines) == 3

    # 1. Edited record payload (without recomputing trial_id).
    tampered_0 = json.loads(original_lines[0])
    tampered_0["label"] = "edited"
    edited_lines = [json.dumps(tampered_0), original_lines[1], original_lines[2]]
    log_path.write_text("\n".join(edited_lines) + "\n", encoding="utf-8")
    with pytest.raises(TrialLogTamperError, match="trial_id hash mismatch"):
        verify_chain(log_path)

    # 2. Deleted middle record (sequence/prev hash break).
    deleted_lines = [original_lines[0], original_lines[2]]
    log_path.write_text("\n".join(deleted_lines) + "\n", encoding="utf-8")
    with pytest.raises(TrialLogTamperError, match="Sequence number mismatch"):
        verify_chain(log_path)

    # 3. Deleted first record (genesis previous hash / sequence break).
    log_path.write_text("\n".join(original_lines[1:]) + "\n", encoding="utf-8")
    with pytest.raises(TrialLogTamperError, match="Sequence number mismatch"):
        verify_chain(log_path)

    # 4. Reordered records.
    reordered = [original_lines[1], original_lines[0], original_lines[2]]
    log_path.write_text("\n".join(reordered) + "\n", encoding="utf-8")
    with pytest.raises(TrialLogTamperError, match="Sequence number mismatch"):
        verify_chain(log_path)

    # 5. Corrupted JSON line.
    log_path.write_text(original_lines[0] + "\n{bad json\n", encoding="utf-8")
    with pytest.raises(TrialLogTamperError, match="Invalid trial record"):
        verify_chain(log_path)

    # 6. Restore valid log, then tamper with stored Parquet bytes.
    log_path.write_text("\n".join(original_lines) + "\n", encoding="utf-8")
    records = verify_chain(log_path, store_dir=store_dir)
    pq_file = store_dir / "series" / f"{records[0].series_sha256}.parquet"
    pq_file.write_bytes(pq_file.read_bytes() + b"\x00")
    with pytest.raises(TrialLogTamperError, match="Series SHA-256 mismatch"):
        verify_chain(log_path, store_dir=store_dir)

    with pytest.raises(TrialLogTamperError, match="Series SHA-256 mismatch"):
        load_series(store_dir, records[0].series_sha256)

    # Appending onto a tampered log is refused.
    with pytest.raises(TrialLogTamperError, match="Series SHA-256 mismatch"):
        append_trial(
            log_path,
            store_dir,
            family_id="fam",
            config={"idx": 99},
            metric_name=PrimaryMetric.MEAN_EXCESS_RETURN_NET,
            series=rng.normal(0.0, 0.01, size=30),
        )


def test_trial_log_empty_and_validation_edges(tmp_path: Path) -> None:
    """Empty/nonexistent logs and invalid series raise or return clean empty defaults."""
    missing_log = tmp_path / "missing.jsonl"
    assert verify_chain(missing_log) == ()
    assert list_family(missing_log, "fam") == ()
    assert count_distinct(missing_log, "fam") == 0

    with pytest.raises(FileNotFoundError, match="Stored series not found"):
        load_series(tmp_path / "store", "a" * 64)

    with pytest.raises(ValueError, match="at least 2 finite"):
        compute_return_summary_stats(np.array([0.01]))

    with pytest.raises(ValueError, match="positive standard deviation"):
        compute_return_summary_stats(np.array([0.01, 0.01, 0.01]))
