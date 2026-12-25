"""Audit admission scans with fixed archived events. No rematching, movement or inference.
The optional argument is the root containing data/ and figures/. Requires Python 3.12 and NumPy.
"""
import csv
import gzip
import json
from argparse import ArgumentParser
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import numpy as np

AD = "AdaptiveDwell-PhaseCap"
ST = "PhaseCap"
F = "L2-StationDegradation"
N = "L2-HealthyCounterfactual"


def load(root):
    with gzip.open(root / "data/events/signals.csv.gz", "rt") as fid:
        signal = defaultdict(list)
        for row in csv.DictReader(fid):
            vec = signal[row["planner"], int(row["seed"])]
            assert int(row["tick"]) == len(vec)
            vec.append(np.float32(row["dwell_seen"]))
    assert sum(map(len,signal.values())) == 58056
    with gzip.open(root / "data/locked/per_run.csv.gz", "rt") as fid:
        digest = {}
        for r in csv.DictReader(fid):
            if (r["layout"]=="W-RMFS-6Z" and "T3" in r["suites"] and
                    r["regime"] in (N,F) and r["method"] in (ST,AD)):
                key = r["planner"], int(r["seed"]), r["regime"], r["method"]
                assert key not in digest
                digest[key] = r["raw_sha256"]
    assert len(digest)==160
    cfg = json.loads((root/"data/calibration/calibration.json").read_text())
    geom = json.loads((root/"figures/src/map_6z_geom.json").read_text())
    walk = [d for d in geom["cells"] if d["kind"]!="rack"]
    stations = [i for i,d in enumerate(walk) if d["kind"]=="station"]
    assert stations==[4,7,11,14,18,21,574,577,581,584,588,591]
    # Graph nodes on opposite sides are separated by the intervening aisles.
    assert [walk[i]["node"] for i in stations]==[7,7,8,8,9,9,48,48,49,49,50,50]
    return signal, digest, cfg["layouts"]["W-RMFS-6Z"]["resource_anchors"], {
        cell:j//2 for j,cell in enumerate(stations)}


@lru_cache(maxsize=None)
def room(loaded, before, cap, num):
    exact = 20*loaded + num*before < 20*cap
    machine = np.float32(loaded) + np.float32(num/20)*np.float32(before)
    assert (machine < np.float32(cap)) == exact
    return exact


def scan(key, rows, station, params, series, permuted=False):
    planner, seed, reg, method = key
    c, b, alpha = params
    num = round(20*alpha)
    assert num/20==alpha
    last = int(rows[:,9].max())
    cut = [b]*last
    if (reg,method)==(F,AD):
        assert len(series)==last
        for t,s in enumerate(series):
            f = np.float32(b)*min(np.float32(1),np.float32(4)/max(np.float32(4),s))
            cut[t]=max(4,int(float(f)+.5))
        if (planner,seed)==("PIBT",80000):
            assert list(series[200:202])==[4.,16.] and cut[200:202]==[48,12]
    orders=rows.tolist()
    arriving, picked, done = (defaultdict(list) for _ in range(3))
    zone, bank, releases = [], [], []
    for i, (j, _, original, arrive, _, z, release, assign, pick, drop, _, dest) in enumerate(orders):
        assert j==i and original==dest and 0<=arrive<=release<=assign<pick<drop
        arriving[arrive].append(i)
        picked[pick].append(i)
        done[drop].append(i)
        zone.append(z)
        bank.append(station[dest])
        releases.append(release)
    # Endogenous decisions below see the bank signal, pickups and completions.
    # The ordinary scan does not consult the release column when choosing.
    in_zone, before, loaded, waiting = ([0]*6 for _ in range(4))
    queue=[]
    seen=set()
    unused=[]
    area=[0]*6
    for t in range(last+1):
        limits=[cut[t] if t<last else b,b,b,b,b,b]
        for i in done[t]:
            w=bank[i]
            assert loaded[w]>0
            loaded[w]-=1
        for i in picked[t]:
            assert i in seen
            z,w=zone[i],bank[i]
            assert before[w]>0 and in_zone[z]>0
            before[w]-=1
            in_zone[z]-=1
            loaded[w]+=1
        new=arriving[t]
        for i in new:
            waiting[bank[i]]+=1
        if queue:
            queue=sorted(queue+new)
        else:
            queue=sorted(new,key=zone.__getitem__)
        if permuted:
            # Would restoring ordinary priority at this tick change the
            # target set? Earlier scans follow the modified schedule here.
            zones,work=in_zone.copy(),before.copy()
            missed,extra=[],[]
            for i in queue:
                z,w=zone[i],bank[i]
                take=zones[z]<c and room(loaded[w],work[w],limits[w],num)
                if take:
                    zones[z]+=1
                    work[w]+=1
                if take and releases[i]!=t:
                    extra.append(i)
                if not take and releases[i]==t:
                    missed.append(i)
            if missed or extra:
                print("Restoring ordinary priority on stream",seed,"at",t,"instead admits",extra,"holds",missed,
                      "misses recorded dispatch for",[i for i in missed if orders[i][7]==t])
            # Construct a witness order at each scan. Chosen entries must be
            # feasible in sequence and no eligible order may remain afterwards.
            queue.sort(key=lambda i: releases[i]!=t)
        blocked=[]
        for i in queue:
            z,w=zone[i],bank[i]
            accept=in_zone[z]<c and room(loaded[w],before[w],limits[w],num)
            assert accept==(releases[i]==t), (key,t,i,z,w,in_zone[z],before[w],loaded[w],limits[w])
            if accept:
                assert i not in seen
                seen.add(i)
                waiting[w]-=1
                in_zone[z]+=1
                before[w]+=1
            else:
                blocked.append(i)
        queue=blocked
        assert sum(waiting)==len(queue)
        for w,q in enumerate(waiting):
            area[w]+=q
            if q and room(loaded[w],before[w],limits[w],num):
                unused.append((t,w,q))
    assert not queue and len(seen)==len(rows) and not any(in_zone+before+loaded)
    by_bank=[0]*6
    for i,r in enumerate(orders):
        by_bank[bank[i]]+=r[6]-r[3]
    assert by_bank==area
    return area,unused,last


def main(root):
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    signal,digest,params,station=load(root)
    times, n_orders, deficits, paths = 0,0,[],0
    for planner in ("PIBT","TG-PIBT"):
        with np.load(root/"data/events"/(planner+".npz"),allow_pickle=False) as source:
            for seed in range(80000,80020):
                for reg in (F,N):
                    for method in (ST,AD):
                        key=planner,seed,reg,method
                        a=source[f"{seed}_{reg}_{method}"]
                        assert sha256(a.tobytes()).hexdigest()==digest[key]
                        args=station,params[planner],signal[planner,seed]
                        area,unused,end=scan(key,a,*args)
                        paths+=1
                        times+=end
                        n_orders+=len(a)
                        if reg==F and method==AD:
                            deficits.extend((planner,seed,t,q) for t,w,q in unused if w==0)
                        if key==("PIBT",80006,F,AD):
                            trial=a.copy()
                            assert trial[[1111,1170,1348],6].tolist()==[1015,1042,1034]
                            trial[[1111,1170,1348],6]=[1042,1015,1020]
                            alt,_,_=scan(key,trial,*args,permuted=True)
                            assert np.array_equal(trial[:,7:],a[:,7:])
                            assert alt[0]==area[0] and sum(alt)+14==sum(area)
                            print("Fixed-event feasibility witness", key, "per-bank areas",area,alt)
                            print("Total pre-release order-ticks",sum(area),"to",sum(alt),
                                  "with dispatch and delivery held fixed")
                        if key==("PIBT",80009,F,AD):
                            # Exchange two orders for the same station from different
                            # pickup zones. A third order can then use zone 3 at 1069.
                            trial=a.copy()
                            ids=[1308,1312,1365]
                            assert trial[ids,6].tolist()==[1068,1076,1070]
                            assert trial[ids,5].tolist()==[3,4,3]
                            assert trial[ids,2].tolist()==[574,574,4]
                            trial[ids,6]=[1076,1068,1069]
                            alt,free,_=scan(key,trial,*args,permuted=True)
                            assert not any(w==0 for t,w,q in free)
                            assert alt[0]+1==area[0] and alt[1:]==area[1:]
                            assert np.array_equal(trial[:,7:],a[:,7:])
                            for j in ids:
                                print("Stream 80009 order, zone, bank, arrival, before, after, assignment",
                                      j,int(a[j,5]),station[a[j,2]],int(a[j,3]),int(a[j,6]),
                                      int(trial[j,6]),int(a[j,7]))
                            print("Tight bank 0 witness",key,"per-bank areas",area,alt)
    print("Ordinary scans on paths",paths,"ticks before clearance",times,"orders",n_orders)
    print("Distinct loaded / before / limit / weight cases",room.cache_info().currsize)
    print("40 slowdown Adaptive paths, bank 0 queue with spare capacity",deficits)
    assert paths==160 and len(deficits)==1 and deficits[0][:3]==("PIBT",80009,1069)
    print("All 40 Adaptive slowdown histories admit their bank 0 minima",
          "under fixed dispatch records and flexible scan priority.")
    print("PIBT 80000 at 200 and 201. Observed service",signal["PIBT",80000][200:202],
          "limits 48 and 12")
    print("The witnesses change priority at multiple scans. Fixed dispatch keeps delivery times unchanged.")


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path,nargs="?",default=Path(__file__).resolve().parent)
    main(parser.parse_args().root)
