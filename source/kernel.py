"""Shared sequential, harmonic and multilinear relation kernel for local research.

W has ten independently addressed real d-by-d matrices. Input and output
adapters and the 32-channel local interfaces are counted separately.
"""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np

from .contract import need
from .events import HIST,VIEW,T,Q,OP,D

WIDTH={"P":20,"3P":34,"10P":64}
BLOCKS=("wave.real","wave.imag","key.real","key.imag","mode.a","mode.b","mode.c",
        "residual","peer","relation")
K=len(BLOCKS)
CONFIG={"harm":True,"tensor":True,"order":"affine","flow":"recurrent","roles":True,
        "arms":2,"direct":True,"identity":True,"auxiliary":True,"columns":4}


def deterministic(seed):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def ball(x,radius=1.):
    return x*(radius/torch.sqrt(torch.clamp(x.square().sum(-1,keepdim=True),min=radius**2)))


def phase(ar,ai,t):
    if t is None:return ar,ai
    c,s=math.cos(t),math.sin(t)
    return c*ar-s*ai,s*ar+c*ai


def ranks(d,rho=1.0):
    """Integer nearest allocation by largest absolute improvement, then physical ID."""
    n=K*d*d*rho
    r=[min(d,max(1,int(d*rho/2)))for _ in range(K)]
    while sum(r)<K*d:
        dist=abs(n-2*d*sum(r))
        if abs(n-2*d*(sum(r)+1))>=dist:break
        j=min((i for i in range(K)if r[i]<d),key=lambda j:(r[j],BLOCKS[j]))
        r[j]+=1
    return tuple(r)


def packed_rank(d,rs,device=None):
    sizes=torch.tensor(rs,device=device)
    return (torch.arange(max(rs),device=device)<sizes[:,None]).to(torch.float32)


def project(x,W,local=None,stop=K):
    """G independent projects, N query/branch items, D channels. Factor path computes B(Ax)."""
    g,n,d=x.shape
    y=F.linear(x,W[:stop].flatten(0,1)).view(g,n,stop,d)
    if local is None or ("A"not in local and "delta"not in local):return y
    u=x[:,None].expand(-1,stop,-1,-1).reshape(g*stop,n,d)
    if "delta"in local:
        diff=local["delta"][:,:stop].flatten(0,1)
        added=torch.bmm(u,diff.transpose(-1,-2))
    else:
        a,b=local["A"][:,:stop].flatten(0,1),local["B"][:,:stop].flatten(0,1)
        mid=torch.bmm(u,a.transpose(-1,-2))
        added=torch.bmm(mid,b.transpose(-1,-2))
    return y+added.view(g,stop,n,d).transpose(1,2)


def wave_block(h,v,W):
    a,b=W[0],W[1]
    rb=torch.cat([torch.cat([a,-b],1),torch.cat([b,a],1)],0)
    return F.linear(torch.cat([h,v],-1),rb).chunk(2,-1)


def relative(ar,ai,br,bi):
    """(a * conjugate(b)), with a second harmonic in the same relative frame."""
    return ar*br+ai*bi, ai*br-ar*bi


def local_dot(x,w):
    return (x*w.reshape(w.shape[0],*([1]*(x.ndim-2)),w.shape[-1])).sum(-1)


class Kernel(nn.Module):
    def __init__(self,width=20,**options):
        super().__init__()
        need(not set(options)-set(CONFIG),"unrecognized model mode")
        self.opts=dict(CONFIG,**options)
        self.d=d=width
        self.W=nn.Parameter(torch.randn(K,d,d)/math.sqrt(d))
        self.encoder=nn.Linear(HIST,d)
        self.view=nn.Linear(VIEW,d,bias=False)
        # Shared learned type embedding yields a diagonal gain and a displacement per operation.
        self.word=nn.Linear(OP,2*d,bias=False)
        self.probe=nn.Linear(d,32)
        self.reader=nn.Linear(d,64)
        self.point=nn.Parameter(torch.randn(2,32)*.18)
        self.bias=nn.Parameter(torch.zeros(2))
        self.choose=nn.Linear(2*d,1)
        if self.opts["tensor"]=="full":
            # Explicit, uncompressed tri-linear map at a 4-channel measurement surface.
            self.full=nn.Parameter(torch.randn(4,4,4,d)/8.)

    def encode(self,x):
        g,n=x.shape[:2]
        role=torch.tanh(self.encoder(x[...,:HIST]))
        obj=self.view(x[...,HIST:HIST+VIEW])
        if not self.opts["roles"]:
            role=torch.tanh(obj+role)
            obj=role
        return role,obj

    def fold(self,x,z):
        """One ordered stream per trial. No direct readout of raw operations or positions."""
        ops=x[...,HIST+VIEW:].reshape(*x.shape[:2],T+Q,OP)
        ab=torch.tanh(self.word(ops))
        gain,shift=ab.chunk(2,-1)
        tok=ops[...,-1:]
        gain=1+.8*gain*tok
        shift=shift*tok
        def seq(first,last,w):
            if self.opts["order"]=="sum":
                return torch.tanh(w+shift[...,first:last,:].sum(-2))
            for j in range(first,last):w=w*gain[...,j,:]+shift[...,j,:]
            return torch.tanh(w)
        return seq(0,T,z),seq(T,T+Q,z)

    def forward(self,x,local=None,*,trace=None,block=False,rotate=None,donor=None,
                level=2,independent=None):
        """X [projects, items, D]. Output joint logits [...,4], signed acquisition [...]."""
        g,n=x.shape[:2];d=self.d
        r,obj=self.encode(x)
        if donor is not None:r=donor
        target,query=self.fold(x,r)
        seed=torch.tanh(r+obj+.6*(target+query))
        step=torch.tanh(project(seed,self.W,local,1).squeeze(-2))
        # Two soft associations are updated concurrently. The single-path control scores
        # both terminal hypotheses with the same common state plus the readout coordinate.
        if self.opts["arms"]==1:
            h=seed
            direction=query-target
        else:
            h=torch.stack([seed+step,seed-step],2).reshape(g,2*n,d)
            direction=torch.stack([query-target,target-query],2).reshape(g,2*n,d)
        h0=h
        if trace is not None:
            trace.update(role=r,object=obj,source=seed,target=target,question=query,initial=h)
        for k in range(level):
            flow=self.opts["flow"]
            inp=h0 if k and flow in ("first","repeat")else h
            peer=direction if self.opts["arms"]==1 else inp.view(g,n,2,d).flip(2).reshape(g,2*n,d)
            # Critically, a new relation becomes an input to the next interaction.
            carrier=direction+.5*peer if flow!="noreturn" else direction
            proj=project(inp,self.W,local)
            ar,ai,br,bi,a,b,c,inherit,context,link=proj.unbind(-2)
            if block:
                need(local is None and self.opts["harm"],"same-weight block check")
                ar,ai=wave_block(inp,carrier,self.W)
            else:
                kr,ki=project(carrier,self.W,local,2).unbind(-2)
                if self.opts["harm"]:ar,ai=ar-ki,ai+kr
                else:ar,ai=ar+kr,ai-ki
            ar,ai,br,bi=(torch.tanh(v)for v in (ar,ai,br,bi))
            if self.opts["harm"]:
                ar,ai=phase(ar,ai,rotate);br,bi=phase(br,bi,rotate)
                cos,sin=relative(ar,ai,br,bi)
                wave=cos+.5*sin+.25*(cos.square()-sin.square())+.25*cos*sin
            else:
                wave=ar*br+ai*bi+.5*(ar*bi+ai*br)+.25*(ar+br)+.25*(bi-ai)
            a,b,c=torch.tanh(a),torch.tanh(b+carrier),torch.tanh(c+context)
            if self.opts["tensor"]=="full":
                tensor=torch.einsum("gni,gnj,gnk,ijkd->gnd",a[...,:4],b[...,:4],c[...,:4],self.full)
            elif self.opts["tensor"]:tensor=a*b*c
            else:tensor=(a*b+b*c+a*c)*.5
            z=ball(self.probe(inp+.25*carrier+.15*k))
            gate=1.
            if local is not None and "u"in local:
                gate=1+.25*torch.tanh(local_dot(z,local["u"])).unsqueeze(-1)
            raw=torch.tanh(wave+tensor+.6*link+.2*context)
            msg=raw*gate
            factor=1+.25*torch.tanh(z.sum(-1,keepdim=True)*.5)
            # The positive project-specific gain precedes the sum and the recurrent operation.
            acc=msg*factor+.6*inherit+.35*inp
            if flow=="noreturn":acc=msg*factor+.6*inherit
            if independent is not None and k==0:acc=independent
            relation=torch.tanh(acc)
            if k and flow=="repeat":relation=.5*(relation+h)
            if k and flow=="first":relation=h
            h=relation
            if trace is not None:
                trace.update({f"generation{k+1}":relation,f"message{k+1}":msg,
                        f"ungated{k+1}":raw,f"z{k+1}":z,f"wave{k+1}":wave,
                        f"tensor{k+1}":tensor,f"maps{k+1}":proj})
        if self.opts["arms"]==1:
            h=torch.stack((h+step,h-step),dim=2)
        else:h=h.reshape(g,n,2,d)
        q=torch.tanh(self.reader(h).view(g,n,2,2,32))
        if local is not None and "head"in local:
            point=self.point[None]+local["head"].view(g,2,32)
            scores=(q*point[:,None,None]).sum(-1)+self.bias
        else:scores=(q*self.point).sum(-1)+self.bias
        if local is not None and "v"in local:
            scores=scores+local_dot(ball(q),local["v"])
        utility=self.choose(h.flatten(-2)).squeeze(-1)
        if trace is not None:trace.update(final=h,q=ball(q),scores=scores,choice=utility)
        return scores.flatten(-2),utility

    def packet(self):
        return dict(width=self.d,config=self.opts,weights={
            k:v.detach().cpu().contiguous().numpy().copy()for k,v in self.state_dict().items()})

    @classmethod
    def restore(cls,packet):
        model=cls(packet["width"],**packet["config"])
        model.load_state_dict({k:torch.from_numpy(v.copy())for k,v in packet["weights"].items()})
        return model


def target_only(logits):
    return torch.logsumexp(logits.unflatten(-1,(2,2)),-1)


def total_parameters(net):
    return {k:v.numel()for k,v in net.named_parameters()}
