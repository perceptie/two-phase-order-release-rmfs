"""Run the ten independent learner processes on GPUs with sufficient free memory."""
import os
from pathlib import Path
import subprocess
import sys
import time
from itertools import product
from common import INIT_SEEDS, OUT, PLANNERS
def devices():
    s=subprocess.check_output(["nvidia-smi","--query-gpu=uuid,memory.free,utilization.gpu",
                               "--format=csv,noheader,nounits"],text=True)
    return [(u.strip(),int(f),int(load)) for u,f,load in (line.split(",") for line in s.splitlines())]

def main():
    jobs=list(product(INIT_SEEDS,PLANNERS))
    alive={}
    reserved={}
    while jobs or alive:
        for child,(key,log,uuid) in list(alive.items()):
            if child.poll() is None: continue
            log.close()
            del alive[child]
            if child.returncode:
                raise RuntimeError(f"training failed {key}, exit {child.returncode}")
        if not jobs: time.sleep(2); continue
        # Reserve memory for this project's admitted jobs until CUDA contexts appear.
        options=[(f-sum(size for dt,size in reserved.get(u,[]) if time.monotonic()-dt<45),-load,u)
                 for u,f,load in devices()]
        free,_,uuid=max(options,key=lambda row: (row[0]>=1200, row[0]/(1+sum(job[2]==row[2] for job in alive.values()))))
        if free<1200: time.sleep(2); continue
        seed,planner=jobs.pop(0)
        target=OUT/"models"/planner/f"s{seed}"
        log=(target/"training.log").open("x")
        env=dict(os.environ,CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES=uuid)
        child=subprocess.Popen([sys.executable,"-B","-u","train_mp.py",planner,str(seed)],stdout=log,stderr=subprocess.STDOUT,env=env)
        alive[child]=((planner,seed),log,uuid)
        reserved.setdefault(uuid,[]).append((time.monotonic(),1200))
        print(planner,seed,uuid,child.pid,flush=True)
if __name__=="__main__": main()

