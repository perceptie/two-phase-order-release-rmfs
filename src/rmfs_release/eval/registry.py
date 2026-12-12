"""Evaluation design. Importing this module never loads a simulator or generates orders."""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import product


MAIN, NARROW, LARGE, XL, KIVA = (
    "W-RMFS-6Z", "W-RMFS-Narrow", "W-RMFS-8Z", "W-RMFS-12Z", "W-Kiva-Asym"
)
FLEET = {MAIN: 160, NARROW: 160, LARGE: 240, XL: 360, KIVA: 160}
PLANNERS = ("PIBT", "TG-PIBT")
RH = "RHCR-PP"
SHORT = ("R1-Steady", "R2-SingleSurge", "R3-HotspotShift", "R4-RotatingWaves",
         "R5-CorrelatedCorridor", "R6-HeteroSurge")
WAVE, FAULT, HEALTH = LONG = ("L1-ContinuousWaves", "L2-StationDegradation", "L2-HealthyCounterfactual")
IMM, ZONE, PHASE, DWELL, DUAL = BASE = (
    "Imm+FlowTA", "ZoneCap", "PhaseCap", "AdaptiveDwell-PhaseCap", "PrimalDual+PhaseCap"
)
RANKED = ("OriginCap-ranked", "PickCap-Only", "BankCap-Only", "PhaseCap-ranked", "AdaptiveDwell-ranked")
GEO, NAIVE, E2DW, EALL = ("GeoBank-AdaptiveDwell-PhaseCap", "Elastic2-Naive",
                          "Elastic2-AdaptiveDwell", "ElasticAll-AdaptiveDwell")
V4, RES, E2RES = "FlowGate-v4", "FlowGate-ResMP", "Elastic2-ResMP"
CONWIP,WLC,BATCH,JSQ,E3="CONWIP","WLC-Norm","Wave-Batch","JSQ-Bind","Elastic3-AdaptiveDwell"
LEARNED = (V4, RES)
MODEL_SEEDS = (731, 1731, 2731, 3731, 4731)
WEIGHTS = {V4: MODEL_SEEDS[:3], RES: MODEL_SEEDS, E2RES: MODEL_SEEDS}


@dataclass(frozen=True, order=True)
class Run:
    layout: str
    planner: str
    regime: str
    seed: int
    method: str
    model_seed: int = 0
    fleet_n: int = 0
    fault_dwell: int = 16
    fault_start: int = 200
    fault_end: int = 700
    p_hot: float = -1.
    wave: int = 120
    cap_mult: float = 1.


@lru_cache(maxsize=1)
def registry():
    suites = defaultdict(set)

    def add(suite, layouts, planners, regimes, seeds, methods, **settings):
        for layout, planner, regime, seed, method in product(layouts, planners, regimes, seeds, methods):
            for model_seed in WEIGHTS.get(method, (0,)):
                suites[Run(layout, planner, regime, seed, method, model_seed, **settings)].add(suite)

    add("T1",[MAIN],PLANNERS,SHORT,range(70000,70020),(*BASE,CONWIP,WLC,BATCH,*LEARNED))
    for layout,regimes,first in [(MAIN,SHORT,70000),(MAIN,LONG,80000),(KIVA,LONG,80200)]:
        add("T2",[layout],PLANNERS,regimes,range(first,first+15),(IMM,*RANKED))
    add("T3",[MAIN],PLANNERS,LONG,range(80000,80020),
        (*BASE,CONWIP,WLC,BATCH,JSQ,*LEARNED,NAIVE,E2DW,E2RES,EALL))
    add("T4",[NARROW,LARGE],PLANNERS,SHORT,range(70100,70120),(IMM,CONWIP,ZONE,PHASE,GEO,DUAL,*LEARNED))
    add("T4",[XL],PLANNERS,SHORT,range(70200,70220),(IMM,CONWIP,ZONE,PHASE,GEO,*LEARNED))
    add("T4",[XL],PLANNERS,LONG,range(80100,80120),(IMM,CONWIP,ZONE,PHASE,GEO,E2DW,*LEARNED,E2RES))
    add("T5",[KIVA],PLANNERS,LONG,range(80200,80220),(IMM,CONWIP,ZONE,GEO,E2DW,*LEARNED,E2RES))
    add("T5",[KIVA],[RH],LONG,range(80200,80215),(IMM,CONWIP,ZONE,PHASE,GEO,*LEARNED))
    add("T6",[MAIN],[RH],(*SHORT[::2],*LONG),range(80300,80315),(*BASE,CONWIP,*LEARNED))
    for method,model_seed in [(DWELL,0),(RES,731)]:
        suites[Run(MAIN,RH,SHORT[-1],80300,method,model_seed)].add("T6-cadence")
    for n in (80,120,160,200,240):
        add("S1",[MAIN],PLANNERS,LONG,range(90000,90010),(IMM,BATCH,CONWIP,ZONE,DWELL,RES,E2RES),fleet_n=n)
    for dwell,duration in product((8,12,16,24),(250,500,1000)):
        add("S2",[MAIN],PLANNERS,(FAULT,HEALTH),range(90100,90110),(CONWIP,ZONE,DWELL,RES,E2RES),
            fault_dwell=dwell,fault_end=200+duration)
    for hot in (.20,.40,.65,.85):
        add("S3",[MAIN],PLANNERS,LONG,range(90200,90210),(DWELL,E2DW,E3,EALL,RES,E2RES),p_hot=hot)
    for w in (60,120,180,300):
        add("S4a",[MAIN],PLANNERS,(*SHORT,WAVE),range(90300,90310),(BATCH,),wave=w)
    add("S4a",[MAIN],PLANNERS,(*SHORT,WAVE),range(90300,90310),(CONWIP,ZONE,DWELL,RES))
    for mult in (.75,1.,1.25,1.5,1.75,2.):
        add("S4b",[XL],PLANNERS,(*SHORT,WAVE),range(90300,90310),(DWELL,),cap_mult=mult)
    return {r:tuple(sorted(labels)) for r,labels in sorted(suites.items())}

@lru_cache(maxsize=2)
def design(sensitivity=False):
    return {r:labels for r,labels in registry().items() if labels[0].startswith("S")==sensitivity}

def require_run(run):
    if run not in registry():
        raise ValueError(f"Unregistered episode: {run}")
    return registry()[run]


if __name__=="__main__":
    import csv
    from dataclasses import asdict
    import sys
    with open(sys.argv[1],"x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=[*Run.__dataclass_fields__,"suites"])
        writer.writeheader()
        for run,labels in registry().items():
            writer.writerow(dict(**asdict(run),suites="|".join(labels)))
