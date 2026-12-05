"""Integration Test for Benchmark Runner."""

import pytest
import os
import shutil
from adv_xcmd.evaluation.benchmark_runner import BenchmarkRunner


def test_benchmark_quick_run(tmp_path):
    out_dir = str(tmp_path / "reports")
    runner = BenchmarkRunner(output_dir=out_dir, device="cpu")
    
    # Fast micro-run for test verification
    report = runner.run_benchmark(n_samples=200, epochs=4)
    
    assert "baseline" in report
    assert "robust" in report
    assert "figures" in report
    assert report["baseline"]["clean_metrics"]["accuracy"] >= 0.60
    assert report["robust"]["clean_metrics"]["accuracy"] >= 0.60
    assert os.path.exists(os.path.join(out_dir, "benchmark_report.json"))
