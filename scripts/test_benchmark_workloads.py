"""Exercise the benchmark fixture, exact oracle and child-process sampler."""

from pathlib import Path
import sys
import tempfile
import unittest

from benchmark_workloads import generate, inspect_input, run_trial, summarize, thread_environment, verify_output


class BenchmarkWorkloadsTest(unittest.TestCase):
    def test_exact_oracle_checks_duplicate_coordinates_and_axes(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "counts.mtx"
            source.write_text(
                "%%MatrixMarket matrix coordinate integer general\n"
                "2 3 4\n1 1 9007199254740993\n1 1 1\n2 3 8\n2 1 2\n",
                encoding="ascii",
            )
            rows = inspect_input(source, "rows", 2)
            self.assertEqual(rows.result, [9007199254740994, 10])
            self.assertEqual(rows.total, 9007199254741004)
            self.assertIsNone(rows.order)
            canonical = inspect_input(source, "canonicalize", 2)
            self.assertEqual(canonical.result, [2, 3, 3, 1, 1, 9007199254740994, 2, 1, 2, 2, 3, 8])
            columns = inspect_input(source, "columns", 2)
            self.assertEqual(columns.result, [9007199254740996, 0, 8])
            verify_output("9007199254740994.0 10", rows.result)
            with self.assertRaisesRegex(ValueError, "position 1"):
                verify_output("9007199254740993 11", rows.result)
            with self.assertRaisesRegex(ValueError, "output values"):
                verify_output("9007199254741004", rows.result)

    def test_integral_real_panel_uses_source_coordinates(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "counts.mtx"
            source.write_text(
                "%%MatrixMarket matrix coordinate real general\n"
                "2 3 3\n1 1 3.0\n2 1 7\n2 3 8e0\n",
                encoding="ascii",
            )
            fixture = inspect_input(source, "spmm", 2)
            self.assertEqual(fixture.result, [9, 3, 21, 31])
            self.assertEqual(fixture.order, "csr")
            source.write_text(source.read_text(encoding="ascii").replace("3.0", "3.5"), encoding="ascii")
            with self.assertRaisesRegex(ValueError, "integer count"):
                inspect_input(source, "spmm", 2)

    def test_generators_are_reproducible_and_diverse(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for mode in ("uniform", "zipf", "long-segment", "duplicates"):
                left, right = root / "left.mtx", root / "right.mtx"
                generate(left, mode, 15, 20, 5, 42)
                generate(right, mode, 15, 20, 5, 42)
                self.assertEqual(left.read_bytes(), right.read_bytes())
                fixture = inspect_input(left, "rows", 2)
                self.assertEqual((fixture.rows, fixture.columns), (15, 20))
                self.assertEqual(sum(fixture.result), fixture.total)
                if mode == "duplicates":
                    self.assertGreater(fixture.entries, 75)
                    self.assertIsNone(fixture.order)
                else:
                    self.assertEqual(fixture.order, "csr")

    @unittest.skipUnless(sys.platform in ("darwin", "linux"), "requires process RSS accounting")
    def test_sampler_measures_a_fresh_child_and_rejects_wrong_results(self):
        with tempfile.TemporaryDirectory() as temp:
            metrics = Path(temp) / "metrics.json"
            command = [sys.executable, "-c", "print(3)"]
            readings = run_trial(command, metrics, thread_environment(1), 10, [3])
            self.assertGreater(readings["wall_seconds"], 0)
            self.assertGreater(readings["peak_rss_bytes"], 0)
            self.assertEqual(readings["max_absolute_error"], 0)
            self.assertEqual(readings["sampled_peak_scratch_bytes"], 0)
            with self.assertRaises(ValueError):
                run_trial(command, metrics, thread_environment(1), 10, [4])

    @unittest.skipUnless(sys.platform in ("darwin", "linux"), "requires process RSS accounting")
    def test_scratch_sampler_observes_a_removed_run(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scratch = root / "scratch"
            scratch.mkdir()
            command = [sys.executable, "-c", (
                "from pathlib import Path; import time; import sys; "
                "path = Path(sys.argv[1]); "
                "path.write_bytes(b'x' * 16384); time.sleep(0.2); path.unlink(); print(3)"
            ), scratch / "run"]
            sample = run_trial(command, root / "metrics.json", thread_environment(1),
                               10, [3], scratch=scratch)
            self.assertEqual(sample["sampled_peak_scratch_bytes"], 16384)
            self.assertEqual(list(scratch.iterdir()), [])

    def test_summary_uses_nearest_rank_p95(self):
        samples = [
            {"wall_seconds": value, "peak_rss_bytes": value * 10,
             "sampled_peak_scratch_bytes": 2 * value, "max_absolute_error": 0}
            for value in range(20, 0, -1)
        ]
        summary = summarize(samples, 21)
        self.assertEqual(summary["p95_wall_seconds"], 19)
        self.assertEqual(summary["median_wall_seconds"], 10.5)
        self.assertEqual(summary["mad_wall_seconds"], 5)
        self.assertEqual(summary["max_sampled_scratch_bytes"], 40)
        self.assertEqual(summary["max_absolute_error"], 0)
        self.assertEqual(summary["max_peak_rss_bytes"], 200)
        self.assertEqual(summary["stored_entries_per_second"], 2)


if __name__ == "__main__":
    unittest.main()
