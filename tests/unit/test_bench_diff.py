"""Tests for tools/bench_diff.py — zero-baseline edge cases."""
from __future__ import annotations

import json
import os
import sys
import tempfile

import pytest

# bench_diff lives in tools/, add it to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
import bench_diff  # noqa: E402


def _write_bench(tmp: str, name: str, records: list[dict]) -> str:
    path = os.path.join(tmp, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"records": records}, f)
    return path


def _record(gops: float, backend: str = "cpu", op: str = "matmul",
            m: int = 128, n: int = 128, k: int = 128) -> dict:
    return {"backend": backend, "op": op, "m": m, "n": n, "k": k,
            "giga_ops_per_s": gops}


class TestZeroBaseline:
    """When baseline giga_ops_per_s is 0 and candidate is positive,
    bench_diff must NOT report the record as 'ok' with 0% delta."""

    def test_zero_baseline_positive_candidate_is_not_ok(self, tmp_path):
        base_path = _write_bench(str(tmp_path), "base.json",
                                 [_record(0.0)])
        cand_path = _write_bench(str(tmp_path), "cand.json",
                                 [_record(50.0)])
        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with redirect_stdout(buf):
            bench_diff.main([base_path, cand_path, "--threshold-pct=0"])
        output = buf.getvalue()
        assert "improved" in output.lower(), (
            "Zero-to-positive jump should be flagged as improved, not ok"
        )

    def test_zero_baseline_positive_candidate_delta_not_zero(self, tmp_path):
        """The delta for 0 -> 50 must not be 0.0."""
        base_path = _write_bench(str(tmp_path), "base.json",
                                 [_record(0.0)])
        cand_path = _write_bench(str(tmp_path), "cand.json",
                                 [_record(50.0)])
        # Capture stdout to check the output
        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with redirect_stdout(buf):
            bench_diff.main([base_path, cand_path])
        output = buf.getvalue()
        # The output must NOT contain "delta=  +0.0%" for a 0->50 jump
        assert "+0.0%" not in output, (
            "Zero baseline with positive candidate should not show +0.0% delta"
        )

    def test_both_zero_is_ok(self, tmp_path):
        """0 -> 0 is genuinely unchanged, should be 'ok'."""
        base_path = _write_bench(str(tmp_path), "base.json",
                                 [_record(0.0)])
        cand_path = _write_bench(str(tmp_path), "cand.json",
                                 [_record(0.0)])
        rc = bench_diff.main([base_path, cand_path])
        assert rc == 0
