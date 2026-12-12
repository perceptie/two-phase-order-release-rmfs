"""Check that corrupt or incomplete run records fail verification."""
import csv
import gzip
import sys
import tempfile
from pathlib import Path
from unittest import TestCase

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from verify_archive import check_per_run_archive


class RunRecords(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "runs.csv.gz"
        self.run_data = dict(orders=10, delivered=10, unfinished=0,
                             engine_assertion_failures=0, fleet=160, ticks=1200)

    def verify(self, row):
        with gzip.open(self.path, "wt", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        check_per_run_archive(self.path, 1, 192000)

    def test_valid(self):
        self.verify(self.run_data)

    def test_missing_columns(self):
        for key in self.run_data:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "missing fields"):
                self.verify({k: v for k, v in self.run_data.items() if k != key})

    def test_native_failure(self):
        with self.assertRaisesRegex(ValueError, "Native assertion failure"):
            self.verify(dict(self.run_data, engine_assertion_failures=1))

    def test_incomplete_delivery(self):
        for change in [dict(unfinished=1), dict(delivered=9), dict(delivered=9, unfinished=1)]:
            with self.subTest(change=change), self.assertRaisesRegex(AssertionError, "censored"):
                self.verify(dict(self.run_data, **change))

    def test_wrong_exposure(self):
        with self.assertRaisesRegex(AssertionError, "robot-ticks"):
            self.verify(dict(self.run_data, ticks=1199))
