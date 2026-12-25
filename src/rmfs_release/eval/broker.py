"""One GPU context serves the fixed six-row training actor to five simulation clients."""
from functools import lru_cache
import multiprocessing.connection as ipc
import os
import traceback


def cuda_owner(uuid,connections,control,ready):
    os.environ["CUDA_VISIBLE_DEVICES"]=uuid
    import torch
    import numpy as np
    from unittest.mock import patch
    from episode import load_model, fg, V4
    import ppo
    assert torch.cuda.device_count()==1
    @lru_cache(maxsize=6)
    def weights(layout,planner,family,seed):
        model,_,_=load_model(layout,planner,family,seed,"cuda")
        return model.state_dict()

    shapes={}
    verified={}

    def forward(key,x,e):
        layout,planner,family,seed=key
        shape=(layout,family)
        if shape not in shapes:
            model,graph,m=load_model(layout,planner,family,seed,"cuda")
            with patch.object(ppo,"NODE_DIM",fg.NODE_DIM+(0 if family==V4 else 4)):
                policy=ppo.RolloutActor(model,graph,m)
            shapes[shape]=[key,policy]
        current,policy=shapes[shape]
        if current!=key:
            # load_state_dict copies parameter values in place, as does the Adam optimizer.
            policy.model.load_state_dict(weights(*key))
            shapes[shape][0]=key
        xb,eb=np.repeat(x[None],6,axis=0),np.repeat(e[None],6,axis=0)
        mean=policy.means(xb,eb)[0]
        if key not in verified:
            import hashlib
            independent,graph,_=load_model(layout,planner,family,seed,"cuda")
            with torch.inference_mode():
                ref=independent(torch.from_numpy(xb).cuda(),torch.from_numpy(eb).cuda(),graph)[0][0].cpu().numpy()
            if not np.array_equal(mean,ref):
                raise AssertionError(("checkpoint output parity",key,float(np.abs(mean-ref).max())))
            verified[key]=hashlib.sha256(mean.tobytes()).hexdigest()
        return 1/(1+np.exp(-np.clip(mean,-30,30)))
    ready.send((os.getpid(),torch.cuda.get_device_name(0)))
    while True:
        for pipe in ipc.wait([control,*connections]):
            if pipe is control:
                from preflight import OUT,store
                store(OUT/f"shared_actor_parity_{uuid}.json",{"device":"cuda:0","rows":[
                    {"layout":key[0],"planner":key[1],"family":key[2],"seed":key[3],"mean_sha256":value}
                    for key,value in sorted(verified.items())]})
                return
            key,x,e=pipe.recv()
            try:
                answer=forward(key,x,e)
                pipe.send((True,answer))
            except BaseException:
                pipe.send((False,traceback.format_exc()))


def client_init(pipes):
    import torch
    import evaluate
    pipe=pipes.get()
    def remote_actor(*key):
        def action(x,e):
            pipe.send((key,x,e))
            if not pipe.poll(180):
                raise RuntimeError("CUDA owner did not return the action within 180 seconds")
            ok,result=pipe.recv()
            if not ok:
                raise RuntimeError(result)
            return result
        return action
    evaluate.actor=remote_actor
    assert not torch.cuda.is_initialized()

