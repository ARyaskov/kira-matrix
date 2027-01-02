"""Regression checks for the cold, full-workspace CI build."""

from pathlib import Path
import unittest


class WorkflowBudget(unittest.TestCase):
    def test_full_matrix_has_time_for_optimized_tests(self):
        workflow = Path(__file__).resolve().parents[1] / ".github/workflows/ci.yml"
        check = workflow.read_text(encoding="utf-8").split("\n  check:\n", 1)[1]
        setup, steps = check.split("\n    steps:", 1)
        for runner in ("macos-26-intel", "windows-11-arm"):
            self.assertIn(f"- {runner}\n", setup)
        timeouts = [
            int(line.split(":", 1)[1])
            for line in setup.splitlines()
            if line.startswith("    timeout-minutes:")
        ]
        self.assertEqual(len(timeouts), 1)
        # Two cold Intel runs hit 30 minutes while linking the release tests.
        self.assertGreaterEqual(timeouts[0], 60)
        for command in (
            "cargo test --locked --workspace --all-targets --all-features",
            "cargo test --locked --workspace --all-features --release",
            "cargo build --locked --workspace --release",
        ):
            self.assertIn(f"- run: {command}\n", steps)


if __name__ == "__main__":
    unittest.main()
