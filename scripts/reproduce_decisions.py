"""Recompute the secondary analyses from the released ledgers and event data."""
from contextlib import redirect_stdout
from pathlib import Path
import runpy

SCRIPTS=Path(__file__).resolve().parent
BASE=SCRIPTS.parent/"outputs/decisions"


def run():
    BASE.mkdir(parents=True,exist_ok=True)
    for script in ("paired_decisions","operating_checks","order_phases","reopening",
                   "queue_floor","penalty_regions","policy_sensitivity","scope_checks"):
        with (BASE/(script+".log")).open("w") as f, redirect_stdout(f):
            runpy.run_path(str(SCRIPTS/(script+".py")),run_name="__main__")
        print("Recomputed",script,flush=True)


if __name__=="__main__":
    run()
