"""Negative controls for third-party decoded bundle reports."""

from decimal import Decimal
import unittest

from check_consumers import validate_readback


class ReadbackTest(unittest.TestCase):
    def test_axes_units_and_exact_coordinates(self):
        raw = 2**53 + 1
        report = dict(features=["b", "a"], samples=["s"], value_units="integer_assignments",
                      entries=[[1, 1, str(raw)]])
        expected = (["b", "a"], ["s"], {(1, 1): raw}, "integer_assignments")
        validate_readback(report, *expected)
        for change in [
            dict(features=["a", "b"]), dict(samples=["t"]), dict(entries=[[1, 1, raw - 1]]),
            dict(entries=report["entries"] * 2), dict(value_units="weighted_assignments"),
            dict(entries=[[2, 1, str(raw)]]),
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_readback(report | change, *expected)
        validate_readback(report | dict(value_units="weighted_assignments", entries=[[1, 1, "0.125"]]),
                          ["b", "a"], ["s"], {(1, 1): Decimal("0.125")}, "weighted_assignments")
