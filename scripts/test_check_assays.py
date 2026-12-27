"""Regression tests for the independent assay comparator."""

import io
import subprocess
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse

from check_assays import bounded_blocks, max_absolute_error, normalization_error, read_header, run_r_peers


class AssayValidationTests(unittest.TestCase):
    def test_normalization_rejects_nonfinite_actual_values(self):
        counts = sparse.csc_matrix([[3.0], [1.0]])
        features = np.array(["rna", "rna"])
        good = sparse.csr_matrix([[7500.0], [2500.0]])
        self.assertEqual(normalization_error(good, counts, features), 0.0)
        for bad in [float("nan"), float("inf"), -float("inf")]:
            with self.subTest(bad=bad), self.assertRaisesRegex(AssertionError, "output must be finite"):
                actual = sparse.csr_matrix([[bad], [2500.0]])
                normalization_error(actual, counts, features)
        swapped = sparse.csr_matrix([[2500.0], [7500.0]])
        self.assertEqual(normalization_error(swapped, counts, features), 5000.0)

    def test_factors_and_residuals_must_be_finite(self):
        features = np.array(["rna"])
        counts = sparse.csc_matrix([[np.nextafter(0.0, 1.0)]])
        with np.errstate(over="ignore"), self.assertRaisesRegex(AssertionError, "factors must be finite"):
            normalization_error(sparse.csr_matrix([[0.0]]), counts, features)
        for bad in [float("nan"), float("inf"), -float("inf")]:
            with self.subTest(bad=bad), self.assertRaisesRegex(AssertionError, "difference must be finite"):
                max_absolute_error("test", np.array([0.0, bad]))

    def test_streaming_has_bounded_blocks_and_retains_empty_columns(self):
        stream = io.StringIO(
            "%%MatrixMarket matrix coordinate integer general\n"
            "% test fixture\n2 7 4\n2 2 2\n1 2 4\n2 6 8\n1 7 3\n"
        )
        blocks = list(bounded_blocks(stream, *read_header(stream), 2, 2))
        self.assertEqual([x.shape[1] for x in blocks], [2, 2, 2, 1])
        np.testing.assert_array_equal(
            sparse.hstack(blocks).toarray(), [[0, 4, 0, 0, 0, 0, 3], [0, 2, 0, 0, 0, 8, 0]]
        )

    def test_streaming_rejects_unsorted_oversized_and_truncated_inputs(self):
        cases = [
            ("1 3 2\n2 1 1\n", "nondecreasing"),
            ("1 1 2\n2 1 1\n", "max-block-entries"),
            ("1 1 1\n", "count differs"),
            ("3 1 1\n", "outside"),
            ("1 1 1\n2 2 1\n2 3 1\n", "exceeds Matrix Market header"),
        ]
        for text, reason in cases:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                list(bounded_blocks(io.StringIO(text), 2, 3, 2, "integer", 1, 1))
        for measurement in ["nan", "inf", "-1"]:
            with self.subTest(measurement=measurement), self.assertRaisesRegex(ValueError, "nonnegative finite"):
                list(bounded_blocks(io.StringIO(f"1 1 {measurement}\n"), 1, 1, 1, "real", 1, 1))

    def test_requested_r_peer_must_be_installed(self):
        with patch("check_assays.shutil.which", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "require Rscript"):
                run_r_peers("kira-matrix", ["sce"])
        failure = subprocess.CompletedProcess([], 1, "", "package not installed")
        with patch("check_assays.shutil.which", return_value="/test/Rscript"):
            with patch("check_assays.subprocess.run", return_value=failure):
                with self.assertRaisesRegex(RuntimeError, "requested R peer BPCells is unavailable"):
                    run_r_peers("kira-matrix", ["bpcells"])


if __name__ == "__main__":
    unittest.main()
