"""Train and select entirely within 6Z nominal streams."""
import math
import json
import os
import sys
import time
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED
from common import OUT, wh, fg, MAIN, PLANNERS, INIT_SEEDS, THETA_BANK
from policy import MultiEpisode, MultiPolicy, MultiActor, graph_for, noise3, base
import numpy as np
import torch

def main(planner, init_seed):
    assert planner in PLANNERS and init_seed in INIT_SEEDS
    preflight=json.loads((OUT/"gate_preflight.json").read_text())
    assert preflight["passed"] and preflight["theta_bank"] == THETA_BANK
    torch.manual_seed(init_seed)
    demand_rng, action_rng=[np.random.default_rng(i) for i in np.random.SeedSequence(init_seed).spawn(2)]
    # Inject env and state dimensions only in this isolated training process.
    base.Episode=MultiEpisode; base.antithetic_noise=noise3; base.NODE_DIM=fg.NODE_DIM+4
    cfg=fg.Config(psi_max=8.)
    out=OUT/"models"/planner/f"s{init_seed}"
    assert (out/"init.pt").is_file() and not (out/"curve.csv").exists()
    os.environ["RMFS_TRAINING_ARCHIVES"]=str(out/"order_archives")
    workers=base.Workers(planner,cfg)
    try:
        assert torch.cuda.device_count()==1
        m=wh.map_info(MAIN);graph=graph_for(m,"cuda")
        model=MultiPolicy().cuda().eval()
        init=torch.load(out/"init.pt",weights_only=True,map_location="cpu")["model"]
        assert all(torch.equal(v.cpu(),init[k]) for k,v in model.state_dict().items())
        actor=MultiActor(model,graph,m)
        opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=1e-4)
        opts=SimpleNamespace(epochs=4,batch=128)
        def save(name,update,score):
            torch.save(dict(model=model.state_dict(),planner=planner,update=update,score=score,
                            seed=init_seed,version="resmp-v3-tre"),out/name)
        def curve(update,steps,metrics,groups,lr,score,duration):
            base.record(out/"curve.csv",dict(planner=planner,update=update,steps=steps,loss=metrics[0],
                       kl_per_dim=metrics[1],clip_fraction=metrics[2],used_groups=groups,lr=lr,
                       validation_mean_o2d=score,update_seconds=duration,seconds=time.perf_counter()-start))
        start=time.perf_counter()
        best=base.validate(workers,actor,planner,0,out)
        save("best.pt",0,best)
        curve(0,0,["","",""],0,"",best,0.)
        envkeys=["CUDA_DEVICE_ORDER","CUDA_VISIBLE_DEVICES","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"]
        info=dict(torch=str(torch.__version__),numpy=np.__version__,python=sys.version,gpu=torch.cuda.get_device_name(0),
                  threads=torch.get_num_threads(),interop=torch.get_num_interop_threads(),workers=len(workers.procs),
                  affinity=sorted(os.sched_getaffinity(0)),nice=os.getpriority(os.PRIO_PROCESS,0),
                  env={k:os.environ.get(k) for k in envkeys},epochs=4,batch=128,updates=120,init_seed=init_seed,
                  layout=MAIN,regimes=list(wh.REGIMES),nominal_dwell=[4,4],selection_every=10,theta_bank=json.loads((OUT/"gate_preflight.json").read_text())["theta_bank"],anchors=[30,24,.35] if planner=="TG-PIBT" else [40,48,1.],kl_stop=.015,device_index=0)
        (out/"config.json").write_text(json.dumps(info,indent=2))
        steps=0
        with ZipFile(out/"active_masks.npz","x",compression=ZIP_DEFLATED) as masks:
            for update in range(1,121):
                tic=time.perf_counter(); batches=[]
                for i,reg in enumerate(wh.REGIMES):
                    seed=int(demand_rng.integers(10000))
                    group=(update-1)*6+i
                    rows,hashes,data=base.rollout(workers,actor,[("train",reg,seed)]*6,action_rng,masks,group)
                    for s,(row,h) in enumerate(zip(rows,hashes)):
                        # Frozen trainer's last field pools both trailing heads.
                        row["active_bank_plus_price"]=row.pop("active_price")
                        base.record(out/"episodes.csv",dict(update=update,group=group,sibling=s,regime=reg,
                                      seed=seed,stream_sha256=h,used=int(data is not None),**row))
                    if data is not None:batches.append(data)
                lr=.0003*(.1+.9*(1+math.cos(math.pi*(update-1)/119))/2)
                metrics,n=base.optimize(model,graph,opt,batches,opts,lr)
                steps+=n;score=None
                if update%10==0:
                    score=base.validate(workers,actor,planner,update,out)
                    if score<best:
                        best=score;save("best.pt",update,score)
                curve(update,steps,metrics,len(batches),lr,score,time.perf_counter()-tic)
                print(planner,update,"/ 120",round(time.perf_counter()-tic,2),"s",score,flush=True)
        save("last.pt",120,score)
    finally:workers.close()
if __name__=="__main__":main(sys.argv[1], int(sys.argv[2]))
