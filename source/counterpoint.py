"""K010. Synthetic unordered pairs. Delayed proof by finite moments and conditional measurement.

Valid only for two distinct records from a single known object, 16 discrete clocks/sources and a
binary operation. Outputs a list, never a guess. No per-pair codebook is available at inference.
"""
import numpy as np
from itertools import combinations_with_replacement
from functools import lru_cache
from .measure import choose,Budget


ROOTS=np.exp(2j*np.pi*np.arange(16)/16)
PAIRS=np.array(list(combinations_with_replacement(range(16),2)))
GRID=np.stack([ROOTS[PAIRS].sum(1),(ROOTS[PAIRS]**2).sum(1)],-1)
SEP=float(np.abs(GRID[:,None]-GRID[None]).max(-1)[np.triu_indices(136,1)].min())


def moments(x,variant):
    """x[...,event,role]. One shared object. The bit's sign is distinct from the pitch."""
    a,b,c,t=np.moveaxis(np.asarray(x),-1,0)
    if a.shape[-1]!=2 or not (b[...,0]==b[...,1]).all():raise ValueError('scope')
    if not ((a>=0)&(a<16)&(b>=0)&(b<16)&(c>=0)&(c<=1)&(t>=0)&(t<16)).all():raise ValueError('role')
    x=ROOTS[a];y=ROOTS[t];s=1.-2.*c
    wave=[np.ones_like(x),s,x,x*x,y,y*y,x*y]
    if variant=='delta':wave.append(s*x/y)
    elif variant=='source':wave.append(s*x)
    elif variant=='time':wave.append(s*y)
    elif variant=='weighted':wave.append((s*x+.125*s*y)/1.125)
    elif variant=='flipped':wave.append((.125*s*x+s*y)/1.125)
    elif variant=='symmetric':wave.append(.5*(s*x+s*y))
    elif variant=='both':wave.extend([s*x,s*y])
    elif variant!='short':raise ValueError('variant')
    return np.stack(wave,-1).sum(-2)


def resolve(z,b,variant,eps=1.e-10):
    """Returns candidate pairs plus a validity mask. Inputs are sums only. No labels."""
    n=len(z)
    if not np.isfinite(z).all()or not (0<=b<16)or not 0<=2*eps<min(SEP,2.):raise ValueError('outside proof range')
    def axis(q):
        # Disjoint bounded-error cells in two complex moments (136 cells stand for 16 phases).
        d=np.abs(q[:,None]-GRID[None]).max(-1)
        return PAIRS[d.argmin(-1)]
    a=axis(z[:,2:4]);t=axis(z[:,4:6])
    c=np.array([[0,0],[0,1],[1,1]])[np.argmin(np.abs(z[:,1:2]-np.array([2,0,-2])),axis=1)]
    alts=[];valid=[]
    for r,s in [(0,0),(0,1),(1,0),(1,1)]:
        raw=np.stack([a,np.full_like(a,b),c[:,::1-2*s],t[:,::1-2*r]],-1)
        # Lexicographic canonicalization. Distinct records, no arbitrary order recovered.
        ids=(raw[...,0]*2+raw[...,2])*16+raw[...,3]
        reverse=ids[:,0]>ids[:,1]
        raw[reverse]=raw[reverse,::-1]
        valid0=(ids[:,0]!=ids[:,1])&(np.abs(moments(raw,variant)-z).max(-1)<=eps)
        for u in alts:valid0&=(raw!=u).any((-2,-1))
        alts.append(raw);valid.append(valid0)
    return np.stack(alts,1),np.stack(valid,1)


def audition(batch,name):
    x=np.asarray(batch,dtype=np.int32)
    if name=='A':angle=x[...,0]
    elif name=='B':angle=x[...,3]
    elif name=='N':angle=np.zeros_like(x[...,0])
    else:raise ValueError('channel')
    # Canonical ID of unordered 16th roots. All opposite pairs have zero sum.
    p=(angle+8*x[...,2])%16
    i,j=p.min(-1),p.max(-1)
    return np.where(j-i==8,256,i*16+j).astype(np.int16)


@lru_cache(maxsize=256)
def decision(informative,menu,prices):
    # Quotient under renaming of a sensor's outcomes. Called only on doubletons.
    # R4 can see which outcomes differ among the alternatives, never which one occurred.
    states=[dict(action=str(i),measure={k:str(i if k in informative else 0)for k in menu})for i in range(2)]
    offers=[dict(id=k,price=v,max_rows=1,outcomes=['0','1'])for k,v in zip(menu,prices)]
    rule=choose(states,offers,Budget(1,2.,1),horizon=1)
    return rule['id']if rule else '-'


def route(alternatives,profile,reverse_price=False):
    """Return one sealed channel per pair before the new observation."""
    a,b,n=(audition(alternatives,k)for k in 'ABN')
    if alternatives.shape[1]!=2:raise ValueError('unresolved doubletons required')
    fees={'A':2 if reverse_price else 1,'B':1 if reverse_price else 2,'N':.5}
    same=np.stack([x[:,0]==x[:,1]for x in [a,b,n]],-1)
    if not same[:,2].all():raise ValueError('invalid placebo')
    selected=np.zeros((len(a),3),np.uint8)
    if profile=='none':return selected
    if profile=='both':selected[:,:2]=1;return selected
    if profile in ('A','B','N'):selected[:,'ABN'.index(profile)]=1;return selected
    if profile=='cheap':selected[:,2]=1;return selected
    if profile not in ('AB','BA','missing'):raise ValueError('strategy')
    menu='ABN'if profile=='AB'else 'BAN'if profile=='BA'else 'N'
    for mask in range(4):
        hit=((~same[:,0]).astype(int)+2*(~same[:,1]).astype(int))==mask
        if not hit.any():continue
        info=''.join(v for i,v in enumerate('AB')if mask&(1<<i))
        need=decision(info,menu,tuple(fees[k]for k in menu))
        if need!='-':selected[hit,'ABN'.index(need)]=1
    return selected
