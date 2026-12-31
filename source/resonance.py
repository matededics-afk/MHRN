"""K009. Finite channel addresses, separate vs joint frequencies and delayed role probes.

This is an engineered, unordered observation memory, not a recurrent model. Interleaved
real and imaginary coordinates have a real block equivalent. No question at write time.
"""
import numpy as np


def dictionary(key):
    if key=='index':return np.eye(16,dtype=np.complex128)
    if key not in ('flat','wave'):raise ValueError(key)
    k=np.arange(16)
    return np.exp(2j*np.pi*np.outer(k,k if key=='wave'else k*0)/16)/4


def frequencies(events,mix):
    """Integer exponents, mod 16. The values in a channel are sums of roots of unity."""
    a,b,c,t=np.moveaxis(np.asarray(events,dtype=np.int32),-1,0)
    if not ((a>=0)&(a<16)&(b>=0)&(b<16)&(c>=0)&(c<=1)&(t>=0)&(t<16)).all():raise ValueError('role')
    out=[0*a,8*c,a,2*a,t,2*t]
    if mix=='independent':out+=[3*a,3*t]
    elif mix=='coupled':out+=[a+t,a-t+8*c]
    elif mix=='wide':out+=[i*a for i in range(3,8)]+[i*t for i in range(3,8)]
    else:raise ValueError('mix')
    return np.stack(out,-1)%16


def product(x,y,real=False):
    if not real:return x@y
    return (x.real@y.real-x.imag@y.imag)+1j*(x.imag@y.real+x.real@y.imag)


def write(batch,key,mix,real=False,reverse=False):
    n=len(batch);p=max(1,max(map(len,batch)))
    a=np.zeros((n,p,4),int);mask=np.zeros((n,p,1),bool)
    for i,events in enumerate(batch):
        if events:a[i,:len(events)]=(events[::-1]if reverse else events);mask[i,:len(events)]=True
    angles=frequencies(a,mix)
    value=np.exp(2j*np.pi*angles/16)*mask
    u=dictionary(key).T[a[...,1]]
    return product(u.swapaxes(-1,-2),value,real)


def retrieve(state,key,order=None,real=False):
    u=dictionary(key).conj().T
    if order is not None:
        if order.shape!=(len(state),16)or not np.all(np.sort(order,axis=1)==np.arange(16)):raise ValueError('queries')
        u=u[order]
    return product(u,np.asarray(state,dtype=np.complex128),real)


def decode(projected):
    """Predefined singleton inverse. Holds if the object is absent or not unique."""
    n=projected[...,0].real
    def phase(v):
        return (np.rint(np.angle(v)*(8/np.pi)).astype(int)%16)+1
    d=np.stack([phase(projected[...,2]),1+(projected[...,1].real<0),phase(projected[...,4])],-1)
    return np.where((np.abs(n-1)<0.25)[...,None],d,0).astype(np.uint8)


def features(x):
    return np.concatenate([x.real,x.imag,np.ones_like(x[...,0:1].real)],axis=-1)


def fit(projected,roles):
    x=features(projected)
    y=np.concatenate([np.eye(size)[roles[...,axis]]for axis,size in enumerate([17,3,17])],axis=-1)
    f=x.reshape(-1,x.shape[-1]);g=y.reshape(-1,37)
    a=f.T@f+np.eye(f.shape[1])*1.e-4
    return np.linalg.solve(a,f.T@g)


def predict(projected,model):
    score=features(projected)@model
    if not np.isfinite(score).all():raise ValueError('nonfinite')
    return np.stack([z.argmax(-1)for z in np.split(score,[17,20],axis=-1)],-1).astype(np.uint8)


def exact_coordinates(events,mix):
    """Integral coefficients in 1,ζ,...,ζ^7; ζ=e^(2πi/16). No decimal equalities."""
    e=frequencies(events,mix)
    return np.eye(8,dtype=np.int8)[e%8]*np.where(e[...,None]<8,1,-1).astype(np.int8)
