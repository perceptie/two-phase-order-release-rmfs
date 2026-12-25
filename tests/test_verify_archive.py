"""Check that corrupt or incomplete run records fail verification."""
import csv
import hashlib
import struct
import gzip
import sys
import tempfile
from pathlib import Path
from unittest import TestCase

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from verify_archive import check_cpu_runs, check_per_run_archive, event_payload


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


class CpuPairs(TestCase):
    def setUp(self):
        row = dict(planner="PIBT", method="FlowGate-ResMP", seed="80001", model_seed="731",
                   orders="20", stream_sha256="a"*64, raw_sha256="b"*64,
                   early_sha256="c"*64, controls_sha256="d"*64, drain_tick="1700",
                   mean_o2d="12", bank0_o2d="18", healthy_o2d="9",
                   rebind_pct="50", tardiness_600="0")
        self.a = dict(row, regime="L2-HealthyCounterfactual")
        self.b = dict(row, regime="L2-StationDegradation", raw_sha256="e"*64)
        self.ledger = {("PIBT", "FlowGate-ResMP", "80001", "731", r["regime"]): ("a"*64, 20)
                       for r in (self.a, self.b)}

    def test_different_full_runs_allowed(self):
        self.assertEqual(check_cpu_runs([self.b, self.a], self.ledger), 1)

    def test_missing_repeated_or_unknown_run(self):
        for rows in [[self.b], [self.a, self.b, self.a], [self.a, dict(self.b, seed="7")]]:
            with self.assertRaises(ValueError):
                check_cpu_runs(rows, self.ledger)

    def test_bad_prefix_input_or_measurement(self):
        for change in [dict(controls_sha256="f"*64), dict(early_sha256="b"*64),
                       dict(orders=21), dict(stream_sha256="d"*64), dict(raw_sha256=""),
                       dict(drain_tick=12100), dict(healthy_o2d="nan"), dict(rebind_pct=-1)]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                check_cpu_runs([self.a, dict(self.b, **change)], self.ledger)


class EventRecords(TestCase):
    def setUp(self):
        header = b"{'descr': '<i4', 'fortran_order': False, 'shape': (2,12)}".ljust(117) + b"\n"
        self.prefix = b"\x93NUMPY\x01\x00" + struct.pack("<H",len(header)) + header
        rows = (struct.pack("<12i",0,3,7,1,0,2,3,4,8,12,10,8),
                struct.pack("<12i",1,6,2,2,0,1,8,9,13,17,24,2))
        self.raw = b"".join(rows)
        self.row = {"orders":2}
        for name,a,b in (("raw",0,48),("stream",0,24),("event",24,44),("destination",44,48)):
            self.row[name+"_sha256"] = hashlib.sha256(b"".join(row[a:b] for row in rows)).hexdigest()

    def test_four_part_digests(self):
        blob = self.prefix+self.raw
        self.assertEqual(event_payload(blob,self.row),self.raw)
        for name in ("stream","event","destination","raw"):
            row = self.row.copy()
            row[name+"_sha256"] = "0"*64
            with self.subTest(name=name), self.assertRaisesRegex(ValueError,name):
                event_payload(blob,row)

    def test_reject_invalid_arrays(self):
        blob = self.prefix+self.raw
        for invalid in (blob[:-4],blob.replace(b"<i4",b">i4"),blob.replace(b"False",b"True "),
                        blob.replace(b"(2,12)",b"(3,12)"),blob.replace(b"\x01\x00v",b"\x02\x00v")):
            with self.assertRaises(ValueError):
                event_payload(invalid,self.row)
