"""Render all data panels after running scripts/reproduce_decisions.py."""
from operations import snapshots, opening, gates, phases, groups
from pricing import prices, regions
from supplement import stock, transfer, fleet, severity, tuning, timing


if __name__=="__main__":
    for render in (snapshots,opening,gates,phases,groups,prices,regions,
                   stock,transfer,fleet,severity,tuning,timing):
        render()
