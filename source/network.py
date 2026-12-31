"""Joint prediction in a complex Fourier field. No note annotations or identifiers."""
from .common import *
from .geometry import field,K
import copy,torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
L=8
SEEDS=[S,S+1,S+2]
KINDS=['field','no_feedback','no_solver','vector','random']
EPOCHS=12
def real(z):return torch.view_as_real(z).flatten(-2)
def tor(z):return torch.as_tensor(np.asarray(z,dtype='complex64'))
def data_stack(split):
    a=read('inventory')['rows'];bank=frozen('audio')
    return [field(bank[r['id']]) for r in a if r['role'] in split]
def state_data(waves,mean):
    return [tor(w-mean) for w in waves]
def frames(series):
    return torch.cat([x.unfold(0,L+1,1).transpose(1,2).contiguous() for x in series])
class Encoder(nn.Module):
    def __init__(self,W,solver=True):
        super().__init__()
        self.weight=nn.Parameter(tor(W).clone())
        self.solver=solver
    def basis(self):
        # Keeps a full rank complex basis, avoiding a trainable zero field.
        B=self.weight
        return B@torch.linalg.inv(torch.linalg.cholesky(B.mH@B).mH)
    def forward(self,x):
        W=self.basis()
        z=x@W
        if not self.solver:return real(z)
        # One differentiable Huber reweighting, right-acting row coordinates.
        # The penalty on displacement from the unweighted solution bounds the update.
        w=(.65/((x-z@W.mH).abs()+1.e-6)).clamp(max=1.)
        w=w.to(x.dtype)
        eye=torch.eye(W.shape[1],dtype=x.dtype,device=x.device)
        A=(W.mH*w.unsqueeze(-2))@W+.12*eye
        rhs=(x*w)@W+.12*z
        z=torch.linalg.solve(A.mT,rhs.unsqueeze(-1)).squeeze(-1)
        return real(z)
class VEncoder(nn.Module):
    def __init__(self,W):
        super().__init__()
        m,d=W.shape
        self.network=nn.Linear(2*m,2*d,bias=False)
        nn.init.orthogonal_(self.network.weight)
    def forward(self,x):return self.network(real(x))
class Dynamics(nn.Module):
    def __init__(self,d,T,feedback):
        super().__init__();self.feedback=feedback
        self.lags=nn.Parameter(torch.zeros(L,d,d,dtype=torch.complex64))
        self.fast=nn.Parameter(torch.randn(d,d,dtype=torch.complex64)*.03)
        self.slow=nn.Parameter(torch.randn(d,d,dtype=torch.complex64)*.03)
        with torch.no_grad():self.lags[-1].copy_(tor(T))
        self.register_buffer('mask',1.-torch.eye(d))
    def forward(self,x):
        z=torch.view_as_complex(x.contiguous().reshape(*x.shape[:-1],-1,2))
        pred=z.flatten(1)@self.lags.flatten(0,1)
        if self.feedback:
            v=z/(1+z.abs())
            # Two consecutive disjoint histories, excluding the current frame.
            def link(h):return h.transpose(1,2)@h.conj()/h.shape[1]
            old=link(v[:,:3]);recent=link(v[:,3:-1])
            delta=recent*old.conj()
            coupling=(recent*self.fast+delta*self.slow)*self.mask
            pred=pred+(coupling@v[:,-1,:,None]).squeeze(-1)
        return real(pred)
class VDynamics(nn.Module):
    # Same number of trainable real scalars as the full complex model at the chosen width.
    def __init__(self,m,d):
        super().__init__()
        n=(L+2)*d-m
        check(n>=2*d,'vector budget')
        # Last state and a fixed, orthogonal sketch of older states.
        buf=torch.empty(n-2*d,(L-1)*2*d);nn.init.orthogonal_(buf)
        self.register_buffer('history',buf)
        self.layer=nn.Linear(n,2*d,bias=False)
    def forward(self,x):
        return self.layer(torch.cat([x[:,-1],x[:,:-1].flatten(1)@self.history.T],1))
class Net(nn.Module):
    def __init__(self,kind,g):
        super().__init__();W=g['W'];m,d=W.shape
        if kind=='vector':
            self.enc=VEncoder(W);self.pred=VDynamics(m,d)
        else:
            if kind=='random':
                W=np.linalg.qr((torch.randn(m,d,dtype=torch.complex64)).numpy())[0]
            self.enc=Encoder(W,kind!='no_solver')
            self.pred=Dynamics(d,g['T'] if kind!='random' else np.eye(d),kind!='no_feedback')
    def forward(self,past):
        check(past.shape[1]==L,'prefix length')
        return self.pred(self.enc(past))
def params(model):return sum(p.numel()*(2 if p.is_complex() else 1) for p in model.parameters())
def optimize(kind,seed,g,stack):
    torch.manual_seed(seed);net=Net(kind,g);target=copy.deepcopy(net.enc).requires_grad_(False)
    opt=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.002)
    history=[];rng=torch.Generator().manual_seed(seed+500)
    for _ in range(EPOCHS if kind!='random' else 0):
        batch_loss=[]
        for ids in torch.randperm(len(stack),generator=rng).split(256):
            if len(ids)<3:continue
            u=stack[ids];x=u[:,:L];y=u[:,L]
            h=net.enc(x)
            hhat=net.pred(h)
            with torch.no_grad():z=target(y)
            flat=h.flatten(0,1);a=flat-flat.mean(0)
            cov=(a.T@a)/len(a);diag=cov.diagonal()
            loss=F.mse_loss(hhat,z)+1.8*F.relu(.40-torch.sqrt(diag+1.e-6)).mean()+.025*(cov-torch.diag(diag)).square().sum()/len(diag)
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
            with torch.no_grad():
                for p,q in zip(target.parameters(),net.enc.parameters()):p.lerp_(q,.025)
            batch_loss.append(float(loss.detach()))
        history.append(float(np.mean(batch_loss)))
    check(np.isfinite(history).all(),'fit')
    return net.eval(),target.eval(),history
def store_weights(kind,seed,net,target):
    arrays(f'weights/{kind}-{seed}',**{p+k:t.detach().numpy() for p,m in (('n_',net),('t_',target)) for k,t in m.state_dict().items()})
def restore(kind,seed,g=None):
    if g is None:g=frozen('geometry')
    net=Net(kind,g);target=copy.deepcopy(net.enc)
    bank=frozen(f'weights/{kind}-{seed}')
    for p,m in [('n_',net),('t_',target)]:m.load_state_dict({k:torch.from_numpy(bank[p+k]) for k in m.state_dict()})
    return net.eval(),target.eval()
@torch.no_grad()
def encode(net,x):
    states=torch.cat([net.enc(y) for y in x.split(512)])
    padded=torch.cat([states.new_zeros((L-1,states.shape[1])),states])
    context=padded.unfold(0,L,1).transpose(1,2)
    predicted=net.pred(context)
    return states.numpy().astype(float),predicted.numpy().astype(float)
def run():
    g=frozen('geometry');x=frames(state_data(data_stack(['train']),g['mean']))
    save('training-plan',dict(utc=now(),source=codehash('network','geometry'),geometry=sha(D/'geometry.npz'),K=K.tolist(),kinds=KINDS,
          epochs=EPOCHS,seeds=SEEDS,examples=len(x),horizon_s=.25,context_s=2,solver_delta=.65,ema=.025,
          note='No test retrieval or target note data. Teachers are per-frame, disjoint. Frozen common heads will be fitted on train.'))
    results=[]
    for seed in SEEDS:
        for kind in KINDS:
            t=time.perf_counter();net,target,h=optimize(kind,seed,g,x)
            store_weights(kind,seed,net,target)
            rec=dict(kind=kind,seed=seed,params=params(net),history=h,seconds=time.perf_counter()-t,
                     sha=sha(D/f'weights/{kind}-{seed}.npz'))
            results.append(rec)
            print(seed,kind,rec['params'],round(rec['seconds'],2),h[-1:],flush=True)
    save('learned',dict(utc=now(),results=results))
if __name__=='__main__':run()
