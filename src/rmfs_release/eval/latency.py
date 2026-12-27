"""Uncontended inference latency benchmark on resident FP32 input tensors."""
import csv
import os
import subprocess
import time
import numpy as np
import torch
from episode import load_model, fg
from registry import design, MODEL_SEEDS, PLANNERS, FLEET, MAIN, RES, V4
from preflight import OUT, store
from evaluate import event_file


def main():
    missing = sum(not event_file(r).is_file() for r in design())
    if missing:
        raise RuntimeError(f"Incomplete evaluation; {missing} runs missing before exclusive timing")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    assert torch.cuda.device_count()==1
    def gpu_state():
        return subprocess.check_output(["nvidia-smi","-i",os.environ["CUDA_VISIBLE_DEVICES"],"--query-compute-apps=pid,used_memory",
                                        "--format=csv,noheader,nounits"],text=True).splitlines()
    others = gpu_state()
    cp_rows=[]
    for planner in PLANNERS:
        for family,seeds in [(RES,MODEL_SEEDS),(V4,MODEL_SEEDS[:3])]:
            for seed in seeds:
                model,_,_=load_model(MAIN,planner,family,seed,"cpu")
                cp_rows.append(dict(planner=planner,method=family,model_seed=seed,
                                    parameters=sum(p.numel() for p in model.parameters())))
    assert all(len({r["parameters"] for r in cp_rows if r["method"]==f})==1 for f in (V4,RES))
    store(OUT/"architecture_counts.json",cp_rows)
    rows=[];raw=[]
    with torch.inference_mode():
        for planner in PLANNERS:
            for layout in FLEET:
                for device in ("cpu","cuda"):
                    model,graph,m=load_model(layout,planner,RES,731,device)
                    def fixed(count,dim):
                        return ((torch.arange(count*dim,device=device,dtype=torch.float32)%31)/31).reshape(1,count,dim)
                    x,e=fixed(m["nodes"],fg.NODE_DIM+4),fixed(m["edge_count"],fg.EDGE_DIM)
                    for _ in range(20):
                        torch.sigmoid(model(x,e,graph)[0])
                    if device=="cuda":torch.cuda.synchronize()
                    elapsed=[]
                    for i in range(200):
                        start=time.perf_counter_ns()
                        torch.sigmoid(model(x,e,graph)[0])
                        if device=="cuda":torch.cuda.synchronize()
                        ms=(time.perf_counter_ns()-start)/1e6
                        elapsed.append(ms)
                        raw.append(dict(layout=layout,planner=planner,device=device,pass_index=i,ms=ms))
                    rows.append(dict(layout=layout,planner=planner,device=device,model_seed=731,
                                     warmup=20,passes=200,median_ms=float(np.median(elapsed)),
                                     p95_ms=float(np.percentile(elapsed,95)),mean_ms=float(np.mean(elapsed))))
    for name,data in [("latency_raw.csv",raw),("latency.csv",rows)]:
        with (OUT/name).open("w",newline="") as out:
            w=csv.DictWriter(out,fieldnames=data[0]);w.writeheader();w.writerows(data)
    store(OUT/"latency_context.json",dict(gpu=torch.cuda.get_device_name(0),threads=2,worker_pid=os.getpid(),
          gpu_contexts_before=others,gpu_contexts_after=gpu_state(),affinity=sorted(os.sched_getaffinity(0)),
          input="resident deterministic fp32 tensors at actual geometry shapes; batch one",
          cuda_timing="synchronized wall time",exclusive_project_timing=True))

if __name__=="__main__":
    main()
