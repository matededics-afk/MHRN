"""Sparse Fourier basis, constructive predictive geometry and training-only calibration."""
from .common import *
# Rows are integer covectors. Frequency is on a bounded log axis without octave folding.
def modes():
    I=np.eye(10,dtype=np.int16)
    a=list(I)
    for block in (0,5):
        i,j,h,p,f=I[block:block+5]
        a.extend([2*i,3*i,4*i,5*i,2*j,i-j,i-h,j-p,h-p,i+f])
    for i,j in zip(I[:5],I[5:]):a.extend([i-j,i+j])
    for i in [0,2,3,4]:
        a.extend([3*I[i]-2*I[i+5],2*I[i]-3*I[i+5]])
    for i,j in [(0,2),(0,3),(1,3),(2,3),(0,4),(2,4)]:
        a.append(I[i]-I[i+5]-I[j]+I[j+5])
    return np.array(a)
K=modes()
def angles(x):
    v=np.asarray(x,float).reshape(-1,2,5)
    valid=v[:,:,1]>0
    a=np.stack([1.3*np.log(np.maximum(1,v[:,:,0])/70),
                (v[:,:,1]-54)*.058,(v[:,:,2]-3)*.35,(v[:,:,3]-4.5)*.42,v[:,:,4]*(np.pi/16)],axis=2)
    return a.reshape(-1,10),np.repeat(valid,5,axis=1)
def field(x):
    a,m=angles(x)
    return np.exp(1j*a@K.T)*((~m).astype(int)@abs(K.T)==0)
def metric(z,W):
    # Local real pullback for the complex coordinate map. Centring vanishes in d/dx.
    J=1j*np.einsum('md,bm,mk->bdk',W,z,K,optimize=True)
    return np.real(J.conj().transpose(0,2,1)@J)
def same_pair(series):
    return tuple(np.concatenate([t[s] for t in series],axis=0) for s in (slice(None,-1),slice(1,None)))
def ls(x,y,lam=.001):
    # SVD solve with scale-relative ridge. Safe under exactly redundant observations.
    u,s,v=np.linalg.svd(x,full_matrices=False)
    return (v.conj().T*(s/(s*s+lam*s[0]**2+1e-12)))@(u.conj().T@y)
def norm2(x):return float((abs(x)**2).sum())
def predict_loss(x,y,W,T):
    p=x@W@T@W.conj().T
    return norm2(y-p)/max(1e-12,norm2(y))
def discover(fit,valid,cap=16,penalty=.003):
    """No rank or geometry supplied. Only directions explaining repeatable changes compete."""
    x,y=fit
    center=x.mean(0);x=x-center;y=y-center
    checks=[(a-center,b-center) for a,b in valid]
    # Remove predictable components one by one in SVD order. Projection acts on both sides.
    _,sing,vh=np.linalg.svd(x@ls(x,y),full_matrices=False)
    full=vh.conj().T
    curve=[];ops=[]
    for r in range(min(len(sing),cap)+1):
        W=full[:,:r]
        T=ls(x@W,y@W) if r else np.empty((0,0),complex)
        errors=[predict_loss(a,b,W,T) for a,b in checks]
        score=float(np.mean(errors)+penalty*r)
        curve.append(dict(rank=r,loss=errors,cost=score))
        ops.append(T)
    best=int(np.argmin([a['cost'] for a in curve]))
    return dict(rank=best,mean=center,W=full[:,:best],T=ops[best],full=full,curve=curve,singular=sing)
def decode(m,x):
    W=m['W'];return (x-m['mean'])@W@m['T']@W.conj().T+m['mean']
def pairs_on(s):return s[:-1],s[1:]
def segment(x):
    # A query never contributes to its own geometry or its continuation operator.
    n=len(x);a,b,c=[int(q*n) for q in (.45,.60,.75)]
    return pairs_on(x[:a]),[pairs_on(x[a:b]),pairs_on(x[b:c])],pairs_on(x[c:])
def initial():
    t=time.perf_counter()
    meta=read('inventory');bank=frozen('audio')
    def part(role):
        return [field(bank[r['id']]) for r in meta['rows'] if r['role']==role]
    a,b,c=[part(k) for k in ('train','val1','val2')]
    m=discover(same_pair(a),[same_pair(b),same_pair(c)],cap=24)
    check(m['rank']>0,'no learnable predictive geometry, retain null model')
    arrays('geometry',**{k:m[k] for k in ('mean','W','T','full','singular')},K=K)
    save('geometry',dict(utc=now(),source=codehash('geometry'),plan=sha(D/'plan.json'),rank=m['rank'],curve=m['curve'],modes=len(K),duration=time.perf_counter()-t))
    print('chosen',m['rank'],len(K),'modes',m['curve'][m['rank']])
def synthetic():
    # Held-out mixtures. Rank labels are consumed by the scorer, never by discover().
    result=[]
    for seed in range(32):
        rng=np.random.default_rng(S+100+seed)
        def noise(shape):return (rng.normal(size=shape)+1j*rng.normal(size=shape))/np.sqrt(2)
        def orth():return np.linalg.qr(noise((12,12)))[0]
        u=orth();v=orth()
        prev=None;memory=[]
        for tag,r,U,sigma in [('start',2,u,.08),('rotation',2,v,.08),('addition',4,v,.08),('noise',4,v,.4),('return',2,u,.08),('empty',0,u,.25)]:
            n=720
            s=np.exp(1j*(rng.uniform(0,6.28,r)+np.arange(n)[:,None]*np.array([.34,.73,1.14,1.73])[:r]))
            x=s@U[:,:r].conj().T+sigma*noise((n,12))
            xfit,cv,blind=segment(x)
            m=discover(xfit,cv,cap=8);W=m['W'];P=W@W.conj().T
            signal=U[:,:r]@U[:,:r].conj().T
            dist=float(np.linalg.norm(P-signal))
            fresh=norm2(blind[1]-decode(m,blind[0]))/norm2(blind[1])
            stale=None if prev is None else norm2(blind[1]-decode(prev,blind[0]))/norm2(blind[1])
            recall=None
            if W.shape[1]:
                near=[(float(np.linalg.norm(P-g)),name) for name,g in memory]
                if near and min(near)[0]<.35:recall=min(near)[1]
                else:memory.append((tag,P))
            result.append(dict(seed=seed,kind=tag,truth=r,rank=m['rank'],projector_distance=dist,fresh=fresh,stale=stale,recall=recall))
            prev=m
    save('synthetic',dict(utc=now(),rows=result))
def fit_music():
    # Selected rank is frozen before test inference.
    initial()
    synthetic()
if __name__=='__main__':fit_music()
