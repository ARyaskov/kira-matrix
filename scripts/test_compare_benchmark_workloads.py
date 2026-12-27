"""Exercise benchmark baseline matching and regression thresholds."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from compare_benchmark_workloads import compare_reports


def fixture():
    return {
        "schema": 2, "host_profile": {"cpu_model": "cpu", "logical_cpus": 4},
        "build_profile": "release/default/rustc", "scratch_sample_seconds": 0.01,
        "comparison_versions": {}, "operation": "rows", "right_columns": None,
        "external_sort_run_entries": None, "repetitions": 5, "warmups": 1,
        "datasets": [{
            "matrix_sha256": "same-fixture-digest", "input": "fixture.mtx",
            "measurements": [{
                "implementation": "kira-eager", "requested_threads": 1,
                "median_wall_seconds": 1, "mad_wall_seconds": 0.05,
                "median_peak_rss_bytes": 32 << 20, "max_sampled_scratch_bytes": 0,
                "stored_entries_per_second": 100, "max_absolute_error": 0,
            }],
        }],
    }


def reading(report):
    return report["datasets"][0]["measurements"][0]


class CompareBenchmarkWorkloadsTest(unittest.TestCase):
    def test_stable_and_noisy_comparisons_keep_raw_metrics(self):
        base = fixture()
        current = deepcopy(base)
        reading(current).update(median_wall_seconds=1.25, mad_wall_seconds=0.2,
                                stored_entries_per_second=80)
        result, = compare_reports(current, base, 0.2)
        self.assertEqual(result["regressions"], [])
        self.assertEqual(result["metrics"]["stored_entries_per_second"]["relative_change"], -0.2)

    def test_flags_time_rss_scratch_and_oracle_regressions(self):
        base = fixture()
        current = deepcopy(base)
        reading(current).update(
            median_wall_seconds=1.3, median_peak_rss_bytes=48 << 20,
            max_sampled_scratch_bytes=128 << 10, max_absolute_error=1,
        )
        result, = compare_reports(current, base, 0.2)
        self.assertEqual(result["regressions"], [
            "median_wall_seconds", "median_peak_rss_bytes",
            "max_sampled_scratch_bytes", "max_absolute_error",
        ])
        self.assertIsNone(result["metrics"]["max_sampled_scratch_bytes"]["relative_change"])

    def test_cli_selects_a_matching_prior_run(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            past = root / "past"
            original = fixture()
            for run, report in [(1, deepcopy(original)), (2, deepcopy(original)), (3, deepcopy(original))]:
                if run == 2:
                    report["datasets"][0]["matrix_sha256"] = "different-fixture"
                if run == 3:
                    report["host_profile"]["cpu_model"] = "different-cpu"
                directory = past / str(run)
                directory.mkdir(parents=True)
                (directory / "sample.json").write_text(json.dumps(report), encoding="utf-8")
            current = root / "sample.json"
            output = root / "comparison.json"
            reading(original)["median_wall_seconds"] = 2
            current.write_text(json.dumps(original), encoding="utf-8")
            completed = subprocess.run(
                [sys.executable, str(Path(__file__).with_name("compare_benchmark_workloads.py")),
                 current, "--baseline-dir", past, "--output", output, "--fail-on-regressions"],
                capture_output=True,
            )
            self.assertEqual(completed.returncode, 1, completed.stderr)
            comparison = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(comparison["reports"][0]["baseline_run"], 1)
            self.assertEqual(comparison["regressions"], 1)


if __name__ == "__main__":
    unittest.main()
