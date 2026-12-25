"""Execute the original registered grid with a native simulation process per available CPU."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import torch

from preflight import OUT,store
from registry import registry,RH,PLANNERS,MODEL_SEEDS
from evaluate import evaluate,event_file
from broker import cuda_owner,client_init
sys.path.append(str(Path(__file__).resolve().parents[1]))
from train_launch import devices

def main():
    exp=OUT.parent
    for planner in PLANNERS:
        for seed in MODEL_SEEDS:
            path=exp/f"models/flowgate_resmp/{planner}/s{seed}"
            assert torch.load(path/"last.pt",map_location="cpu",weights_only=True)["update"]==120
            assert (path/"best.pt").is_file()
    add=exp/"data/calibration/statistical_families.json"
    assert hashlib.sha256(add.read_bytes()).hexdigest() in (exp/"LOCKED_TEST_PROTOCOL_PREREG.md").read_text()
    from frozen_inputs import check
    check()
    jobs=registry()
    # Mix slow RHCR and native/learned trajectories early, keep adjacent checkpoint requests coherent.
    pending=sorted((r for r in jobs if not event_file(r).exists()),
                   key=lambda r:(r.planner!=RH,r.layout,r.method,r.model_seed,r.regime,r.seed))
    if not pending:return
    OUT.mkdir(exist_ok=True)
    ctx=mp.get_context("fork")
    workers=len(os.sched_getaffinity(0))
    gpus=[uuid for uuid,free,_ in devices() if free>=1200]
    if not gpus:raise RuntimeError("No GPU with memory for a resident evaluation actor")
    store(OUT/"execution.json",dict(available_cpus=sorted(os.sched_getaffinity(0)),devices=devices(),actor_gpus=gpus,
          workers=workers,python=sys.version,torch=str(torch.__version__),registered=len(jobs),
          suite_memberships=dict(Counter(l for ls in jobs.values() for l in ls)),native_library=os.environ["STAGE3_ENGINE"]))
    q=ctx.Queue()
    servers=[]
    for i,uuid in enumerate(gpus):
        channels=[ctx.Pipe() for _ in range(i,workers,len(gpus))]
        own,control=ctx.Pipe()
        ready,notice=ctx.Pipe(False)
        process=ctx.Process(target=cuda_owner,args=(uuid,[pair[0] for pair in channels],own,notice))
        process.start()
        if not ready.poll(180):raise RuntimeError(f"CUDA owner startup failed {uuid}")
        print("actor",ready.recv(),flush=True)
        servers.append((process,control))
        for _,client in channels:q.put(client)
    last=time.monotonic()
    try:
        with ProcessPoolExecutor(workers,mp_context=ctx,initializer=client_init,initargs=(q,)) as pool:
            # Consume completions as they arrive. A failed archive remains absent and can be retried.
            from concurrent.futures import as_completed
            futures={pool.submit(evaluate,r):r for r in pending}
            for i,f in enumerate(as_completed(futures),1):
                try:f.result()
                except BaseException:
                    for other in futures:other.cancel()
                    print("failed",futures[f],flush=True)
                    raise
                if time.monotonic()-last>=45:
                    print("completed",len(jobs)-len(pending)+i,"of",len(jobs),flush=True)
                    last=time.monotonic()
    finally:
        for _,control in servers:control.send("finish")
        for process,_ in servers:
            process.join()
            if process.exitcode:raise RuntimeError(f"GPU owner exited with status {process.exitcode}")

if __name__=="__main__":main()

