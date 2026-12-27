"""Batched, locally masked edge-featured GATv2, without a graph-library dependency."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Normal

from env import NODE_DIM, EDGE_DIM


def topology(mapping,device):
    """Incoming neighbor lists plus self loops; padding never carries a message."""
    n = mapping["nodes"]
    edges = mapping["edges"]
    groups = [[(i,len(edges))] for i in range(n)]
    for j,(src,dst,_,_) in enumerate(edges):
        groups[dst].append((src,j))
    width = max(map(len,groups))
    src = np.zeros((n,width),np.int64)
    eid = np.full_like(src,len(edges))
    mask = np.zeros_like(src,dtype=bool)
    for i,group in enumerate(groups):
        src[i,:len(group)],eid[i,:len(group)] = zip(*group)
        mask[i,:len(group)] = True
    zones = np.flatnonzero(mapping["node_type"]==0)
    priced = np.flatnonzero(np.isin(mapping["node_type"], (0, 2)))
    return tuple(torch.as_tensor(a,device=device) for a in (src,eid,mask,zones,priced))


class GraphAttention(nn.Module):
    def __init__(self,dim,heads):
        super().__init__()
        self.heads, self.width = heads,dim//heads
        self.qkv = nn.Linear(dim,3*dim)
        self.edge = nn.Linear(EDGE_DIM,dim,bias=False)
        self.att = nn.Parameter(torch.empty(heads,self.width))
        nn.init.xavier_uniform_(self.att)
        self.out = nn.Linear(dim,dim)
        self.norm1, self.norm2 = nn.LayerNorm(dim),nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim,2*dim),nn.SiLU(),nn.Linear(2*dim,dim))

    def forward(self,x,e,graph):
        src,eid,mask,_,_ = graph
        b,n,d = x.shape
        q,k,v = self.qkv(x).reshape(b,n,3,self.heads,self.width).unbind(2)
        edge = self.edge(F.pad(e,(0,0,0,1))).reshape(b,-1,self.heads,self.width)[:,eid]
        score = (F.leaky_relu(q[:,:,None]+k[:,src]+edge,.2)*self.att).sum(-1)
        alpha = score.masked_fill(~mask[None,:,:,None],float("-inf")).softmax(dim=2)
        msg = (alpha[...,None]*v[:,src]).sum(2).reshape(b,n,d)
        h = self.norm1(x+self.out(msg))
        return self.norm2(h+self.ff(h))


class GraphPolicy(nn.Module):
    def __init__(self,dim=128,heads=4):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(NODE_DIM,dim),nn.LayerNorm(dim),nn.SiLU())
        self.layers = nn.ModuleList(GraphAttention(dim,heads) for _ in range(3))
        self.pool = nn.Linear(dim,1)

    def encode(self,x,e,graph):
        h = self.embed(x)
        for layer in self.layers:
            h = layer(h,e,graph)
        context = (h*self.pool(h).softmax(1)).sum(1)
        return torch.cat((h,context[:,None].expand_as(h)),dim=-1), context

    def deterministic(self,x,e,graph):
        return self(x,e,graph)[0].sigmoid()


class Policy(GraphPolicy):
    def __init__(self,dim=128,heads=4):
        super().__init__(dim,heads)
        self.cap = nn.Sequential(nn.Linear(2*dim,64),nn.SiLU(),nn.Linear(64,1))
        self.price = nn.Sequential(nn.Linear(2*dim,64),nn.SiLU(),nn.Linear(64,1))
        self.value = nn.Sequential(nn.Linear(dim,128),nn.SiLU(),nn.Linear(128,1))
        for head,bias in ((self.cap,.4),(self.price,-1.6)):
            nn.init.normal_(head[-1].weight,std=.05)
            nn.init.constant_(head[-1].bias,bias)
        self.log_std = nn.Parameter(torch.tensor([-.15,-.35]))

    def forward(self,x,e,graph):
        local, context = self.encode(x,e,graph)
        cap = self.cap(local[:,graph[3]]).squeeze(-1)
        price = self.price(local[:,graph[4]]).squeeze(-1)
        return torch.cat((cap,price),dim=1), self.value(context).squeeze(-1)

    def distribution(self,mean,z):
        log_std = self.log_std.clamp(-2.2,.4)
        sd = torch.cat((log_std[0].expand(z),log_std[1].expand(mean.size(1)-z))).exp()
        return Normal(mean,sd,validate_args=False)

    def act(self,x,e,graph,greedy=False):
        mean,value = self(x,e,graph)
        dist = self.distribution(mean,len(graph[3]))
        raw = mean if greedy else dist.sample()
        # A fixed sigmoid bijection cancels from the PPO likelihood ratio.
        return raw,dist.log_prob(raw),value

class ExplorationHead(nn.Module):
    def __init__(self, dim, bias):
        super().__init__()
        self.features = nn.Sequential(nn.Linear(2*dim,64), nn.LayerNorm(64), nn.Tanh())
        self.mean = nn.Linear(65,1,bias=False)
        with torch.no_grad():
            self.mean.weight[:,:64].normal_(std=.05)
            self.mean.weight[:,64].fill_(bias)

    def forward(self, local):
        h = self.features(local) / 8.
        h = torch.cat((h,torch.ones_like(h[...,:1])), dim=-1)
        return self.mean(h).squeeze(-1), h


class PolicyV4(GraphPolicy):
    def __init__(self,dim=128,heads=4):
        super().__init__(dim,heads)
        self.cap = ExplorationHead(dim,1.4)
        self.price = ExplorationHead(dim,-2.6)
        self.log_std = nn.Parameter(torch.tensor([-.30,-.30]))

    def forward(self,x,e,graph):
        local,_ = self.encode(x,e,graph)
        cap, cap_h = self.cap(local[:,graph[3]])
        price, price_h = self.price(local[:,graph[4]])
        return torch.cat((cap,price),1), torch.cat((cap_h,price_h),1)

    def scales(self, features, z):
        sd = self.log_std.clamp(-2.2,.2).exp()
        return torch.cat((sd[0].expand(z), sd[1].expand(features.size(1)-z)))

    def marginal(self, mean, features, z):
        return Normal(mean,self.scales(features,z)*features.norm(dim=-1),validate_args=False)

    def explore(self, mean, features, noise, z):
        # A head shares one vector across its nodes and all decisions of the episode.
        cap = (features[:,:z] * noise[:,0,None,:]).sum(-1)
        price = (features[:,z:] * noise[:,1,None,:]).sum(-1)
        return mean + self.scales(features,z)*torch.cat((cap,price),1)


def checkpoint_policy(checkpoint):
    model = PolicyV4() if checkpoint.get("version",3) == 4 else Policy()
    model.load_state_dict(checkpoint["model"])
    return model.eval()
