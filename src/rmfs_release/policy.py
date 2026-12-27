from common import THETA_BANK
import numpy as np
import torch
from torch import nn
from common import wh, fg, active_banks, alpha, resource_obs, configure, INF
from model import PolicyV4, ExplorationHead, topology
import ppo as base

def graph_for(m,device):
    src,eid,mask,z,_=topology(m,device)
    ids=np.r_[np.arange(m["zones"]),active_banks(m)]
    return src,eid,mask,z,torch.as_tensor(ids,device=device)

class MultiPolicy(PolicyV4):
    def __init__(self,dim=128,heads=4):
        super().__init__(dim,heads)
        self.embed[0]=nn.Linear(fg.NODE_DIM+4,dim)
        self.bank=ExplorationHead(dim,0.5877867)
        with torch.no_grad():
            for head,bias in ((self.cap,-0.5108256),(self.bank,0.5877867)):
                head.mean.weight.zero_()
                head.mean.weight[:,64].fill_(bias)
            self.price.mean.weight[:,64].fill_(-2.2)
        self.log_std=nn.Parameter(torch.full((3,),-.3))
    def forward(self,x,e,graph):
        local,_=self.encode(x,e,graph)
        z=len(graph[3])
        outputs=[self.cap(local[:,graph[3]]),self.bank(local[:,graph[4][z:]]),self.price(local[:,graph[4]])]
        return tuple(torch.cat(h,1) for h in zip(*outputs))
    def scales(self,features,z):
        sd=self.log_std.clamp(-2.2,.2).exp()
        p=features.size(1)//2
        return torch.cat((sd[0].expand(z),sd[1].expand(p-z),sd[2].expand(p)))
    def explore(self,mean,features,noise,z):
        p=features.size(1)//2
        parts=features[:,:z],features[:,z:p],features[:,p:]
        proj=torch.cat([(v*noise[:,i,None,:]).sum(-1) for i,v in enumerate(parts)],1)
        return mean+self.scales(features,z)*proj

class MultiEpisode(fg.Episode):
    def __init__(self,split,layout,regime,seed,planner,cfg=fg.Config(psi_max=8.),fleet=160):
        self.alpha=alpha(planner)
        self.cp,self.cb=(30,24) if planner=="TG-PIBT" else (40,48)
        self.theta=THETA_BANK
        super().__init__(split,layout,regime,seed,planner,cfg,fleet)
    def features(self):
        x,e=super().features()
        if self.tick==0:
            self.banks=active_banks(self.sim.map)
            self.priced=np.r_[np.arange(self.z),self.banks]
            self.upper=(3*self.cap[:self.z]).astype(np.int32)
            self.pick_anchor=self.cp*self.cap[:self.z]/24.
            self.bank_anchor=np.full(len(self.banks),self.cb*self.z/len(self.banks),np.float32)
            configure(self.sim,9,self.upper,256,self.alpha)
        raw=resource_obs(self.sim)
        b=self.banks
        self.pk=raw[:self.z,0]; self.bw=raw[b,1]; self.bp=raw[b,3]
        eff=np.maximum(4.,self.bank_anchor*np.minimum(1.,4./np.maximum(4.,raw[b,2])))
        self.bank_pressure=float(np.max((self.bw+self.bp)/eff))
        self.price_gate=float(max(self.price_gate,np.clip((self.bank_pressure-self.theta)/.25,0.,1.)))
        ext=np.zeros_like(raw)
        ext[:self.z,0]=self.pk/self.pick_anchor
        ext[b,1]=self.bw/eff
        ext[b,2]=raw[b,2]/4.
        ext[b,3]=self.bp/eff
        self.obs=np.concatenate((x,ext),axis=1),e
        return self.obs
    def controls(self,cap_action,rest):
        b=len(self.banks)
        # Neutral projection at directly observed light load. Dwell modulation
        # remains active each tick even between two decision epochs.
        live=self.price_gate>0.
        pk=(np.maximum(4,np.rint(self.pick_anchor*(.4+1.6*cap_action))).astype(np.int32)
            if live else self.upper)
        self.nominal=(np.maximum(4,np.rint(self.bank_anchor*(.55+.7*rest[:b]))).astype(np.int32)
                      if live else np.maximum(256,np.rint(4.*self.bank_anchor)).astype(np.int32))
        banks=np.full(self.sim.map["nodes"],INF,np.int32)
        banks[self.banks]=self.nominal
        configure(self.sim,9,pk,banks,self.alpha)
        price=np.zeros_like(self.price)
        price[self.priced]=rest[b:]*(8.*self.price_gate)
        return pk,price
    def activity_mask(self,caps):
        p=self.price_gate>0.
        # A prospective pending order or near-cap work can be affected by that head.
        return np.r_[p&((self.pending>0)|(self.pk+self.pending>=.75*caps)),
                     p&((self.bp>0)|(self.bw+self.bp>=.75*self.nominal)),
                     np.full(self.priced.shape,p)]
class MultiActor(base.GSDEActor):
    def __init__(self,model,graph,mapping):
        self.noise=torch.zeros(base.G,3,65,device="cuda")
        base.RolloutActor.__init__(self,model,graph,mapping)
def noise3(rng):
    positive=rng.standard_normal((base.G//2,3,65),dtype=np.float32)
    return np.stack((positive,-positive),axis=1).reshape(base.G,3,65)
