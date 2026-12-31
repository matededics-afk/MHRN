"""Two real 64-vectors per visible question, one native A11 codec, same head.
No sources or labels stored by the transition. A0 mirrors the two actual Kernel rounds.
"""
import math,hashlib,time
import torch,numpy as np
from torch import nn
from torch.nn import functional as F
from mhrn.cognicore.a9.kernel import Kernel,project,relative,ball,target_only,deterministic

def key(st):
 h=hashlib.sha256()
 for k,w in sorted(st.items()):
  a=w.detach().cpu().contiguous().numpy()
  h.update(str((k,a.shape,a.dtype.str)).encode());h.update(a.data)
 return h.hexdigest()
def clone(st,grad=False):
 return {k:v.detach().clone().requires_grad_(grad) for k,v in st.items()}
def check(x):
 mag=x.detach().abs().amax()
 if not (mag<=1e6):raise FloatingPointError('numeric_error')
 return mag
def init(seed,dtype):
 rng=np.random.default_rng(seed)
 def t(x):return nn.Parameter(torch.tensor(x,dtype=dtype))
 bank=[]
 for _ in range(16):
  q,r=np.linalg.qr(rng.normal(size=(64,64)))
  bank.append(.1*q*np.where(np.diag(r)<0,-1.,1.))
 def uniform(m,n):
  v=math.sqrt(6/(m+n))
  return t(rng.uniform(-v,v,(m,n)))
 return nn.ParameterDict(dict(O=t(np.stack(bank)),b=t(np.zeros((16,64))),U=uniform(83,128),u=t(np.zeros(83)),V=uniform(16,83),v=t(np.zeros(16)),norm_gain=t(np.ones(64)),norm_bias=t(np.zeros(64)),amp_logit=t(np.zeros(16))))
def ranks():
 # Monotonically increasing in L above historic 40960; lexicographic at minimal max fraction.
 best=None
 for u in range(1,84):
  for v in range(1,17):
   n=max(16,math.ceil((.9*78755-u*211-v*99)/128))
   if n>1024:continue
   L=n*128+u*211+v*99
   ratio=max(math.ceil(n/16)/64,u/83,v/16)
   r=[];cap=int(64*ratio)
   for j in range(16):r.append(max(1,n-sum(r)-cap*(15-j)))
   item=(abs(L-40960),ratio,tuple(r+[u,v]))
   if best is None or item<best:best=item
 return best[2]
def module_shape(a,parity=False,nominal=False):
 if not a:return [('W',(10,),64,64,56 if parity else 32)]
 if nominal:return [('O',(16,),64,64,32),('U',(),83,128,55),('V',(),16,83,16)]
 return [('I',(1,),64,64,28),('J',(15,),64,64,32),('U',(),83,128,24),('V',(),16,83,8)]
def mul(x,w,loc,k):
 y=F.linear(x,w)
 if loc is not None:
  y=y+torch.bmm(torch.bmm(x,loc['A'+k].mT),loc['B'+k].mT)
 return y
def op(x,w,loc):
 g,n,d=x.shape
 y=F.linear(x,w.flatten(0,1)).reshape(g,n,16,64)
 if loc is None:return y
 parts=[]
 for k in (('O',)if 'AO'in loc else ('I','J')):
  a,b=loc['A'+k],loc['B'+k]
  parts.append((x[:,None]@a.mT)@b.mT)
 return y+torch.cat(parts,1).transpose(1,2)
def opcore(p,h,e,local=None,mode=None):
 norm=F.layer_norm(h,(64,),p['norm_gain'],p['norm_bias'],1e-5)
 f=torch.cat((norm,e),-1)
 r=(mul(f,p['U'],local,'U')+p['u']).tanh()
 prob=(mul(r,p['V'],local,'V')+p['v']).softmax(-1)
 gain=2*p['amp_logit'].sigmoid()
 x=h+e
 mix=op(x,p['O'],local)+p['b']
 if mode=='mute':mix=torch.zeros_like(mix)
 if mode=='uniform':prob=torch.full_like(prob,1/16)
 if mode=='roll':mix=mix.roll(1,2)
 if mode=='first_off':mix=mix*torch.arange(16,device=h.device).ne(0)[None,None,:,None]
 return x+((prob*gain)[...,None]*mix).sum(-2),prob
def waves(net,h,e,loc):
 # Exact defaults in a9/kernel.py, from h0 through both tied generations.
 g,n,d=h.shape
 for k in range(2):
  peer=h.view(g,n//2,2,d).flip(2).reshape(g,n,d)
  carrier=e+.5*peer
  ar,ai,br,bi,a,b,c,inherit,context,link=project(h,net.W,loc).unbind(-2)
  kr,ki=project(carrier,net.W,loc,2).unbind(-2)
  cs,sn=relative((ar-ki).tanh(),(ai+kr).tanh(),br.tanh(),bi.tanh())
  wave=cs+.5*sn+.25*(cs.square()-sn.square())+.25*cs*sn
  tensor=a.tanh()*(b+carrier).tanh()*(c+context).tanh()
  probe=ball(net.probe(h+.25*carrier+.15*k))
  gain=1+.25*torch.tanh(probe.sum(-1,keepdim=True)*.5)
  msg=torch.tanh(wave+tensor+.6*link+.2*context)
  h=torch.tanh(msg*gain+.6*inherit+.35*h)
 return h,None
def refine(fun,h,e,K=1,beta=.5,eta=.5,mode='anchored',trace=None,mask=True):
 if K<1:raise ValueError('K')
 if mask is False:return h
 check(h);check(e)
 p0=None;z=h;prev=None
 for k in range(K):
  f,p=fun(z,e);check(f)
  if k==0:
   p0=f;delta=f-h;out=f
  else:
   c=f-z-delta
   r=p0+beta*c-z
   if mode=='naive':r=f-z;out=f
   elif mode=='damped':r=f-z;out=z+eta*r
   elif mode=='anchored':out=z+eta*r
   else:raise ValueError('method')
  if mask is not True:out=torch.where(mask[...,None],out,h)
  check(out)
  if trace is not None:
   with torch.no_grad():
    zeros=torch.zeros_like(out[...,0]);norm=lambda x:x.norm(dim=-1)
    step=norm(out-z)
    rn=norm(r) if k else zeros
    osc=(norm(out-prev)/(1+norm(out))<=1e-4)&(step/(1+norm(out))>1e-3)if k>=2 else zeros.bool()
    trace.append((out.detach(),torch.stack([norm(out),out.abs().amax(-1),rn,rn/(1+norm(z)),norm(c) if k else zeros,step,osc.to(step)],-1),None if p is None else p.detach()))
  prev,z=z,out
 return z

class Core(nn.Module):
 def __init__(self,a,seed,*,K=1,historic=None,parity=False,nominal=False,dtype=torch.float32):
  super().__init__();deterministic(seed)
  self.a,self.seed,self.K=a,seed,K
  self.codec=Kernel(64).to(dtype)
  if a:
   del self.codec.W,self.codec.probe
   self.bank=init(seed,dtype)
  self.head=nn.Parameter(torch.zeros(64,dtype=dtype))
  rng=np.random.default_rng(seed+1000)
  self.shapes=module_shape(a,parity,nominal)
  self.bases=nn.ParameterDict()
  for k,shape,m,n,r in self.shapes:
   bound=math.sqrt(6/(r+n))
   self.bases[k]=nn.Parameter(torch.as_tensor(rng.uniform(-bound,bound,shape+(r,n)),dtype=dtype))
  if historic is not None:
   assert not a and not parity
   self.codec.load_state_dict(historic['model'].state_dict())
   with torch.no_grad():
    self.head.copy_(historic['head']);self.bases['W'].copy_(historic['A'])
  self.calls=self.items=0;self.control=None;self.sink=None;self.last=None
 def fresh(self,g,meta=False):
  out={'head':self.head.unsqueeze(0).expand(g,-1).clone()}
  for k,shape,m,n,r in self.shapes:
   suff=''if k=='W'else k
   out['A'+suff]=self.bases[k].expand(g,*shape,r,n).clone()
   out['B'+suff]=self.head.new_zeros((g,*shape,m,r),requires_grad=True)
  return out if meta else clone(out,True)
 def encode(self,x,loc=None):
  g,n=x.shape[:2];net=self.codec
  r,obj=net.encode(x);target,question=net.fold(x,r)
  seed=torch.tanh(r+obj+.6*(target+question))
  # The A1 initialization uses its own operator bank symmetrically, no extra trainable matrix.
  w=op(seed,self.bank['O'],loc).mean(-2) if self.a else project(seed,net.W,loc,1).squeeze(-2)
  h=torch.stack((seed+w.tanh(),seed-w.tanh()),2).reshape(g,2*n,64)
  e=torch.stack((question-target,target-question),2).reshape(g,2*n,64)
  return h,e
 def step(self,h,e,local=None,mask=True,trace=None,**controls):
  if self.a:fun=lambda z,u:opcore(self.bank,z,u,local,self.control)
  else:fun=lambda z,u:waves(self.codec,z,u,local)
  k=controls.pop('K',self.K)
  return refine(fun,h,e,k,trace=trace,mask=mask,**controls)
 def read(self,z,loc=None):
  net=self.codec;g=z.shape[0];h=z.reshape(g,-1,2,64)
  q=torch.tanh(net.reader(h).view(g,h.shape[1],2,2,32))
  hd=self.head.expand(g,64)if loc is None else loc['head']
  point=net.point[None]+hd.view(g,2,32)
  score=(q*point[:,None,None]).sum(-1)+net.bias
  return score.flatten(-2),net.choose(h.flatten(-2)).squeeze(-1)
 def forward(self,x,loc=None,trace=None,**kw):
  h,e=self.encode(x,loc)
  if self.sink is not None and trace is None:trace=[]
  z=self.step(h,e,loc,trace=trace,**kw)
  if self.sink is not None:self.sink(trace)
  self.calls+=kw.get('K',self.K);self.items+=x.shape[0]*x.shape[1]*kw.get('K',self.K)
  self.last=z.detach()
  return self.read(z,loc)
def inner(model,loc,x,y,*,higher=False,lr=.01,audit=None):
 # Compute the prediction before looking at y. Sum over projects, never pool local gradients.
 if x.shape[1]!=1 or tuple(y.shape)!=(x.shape[0],)or not bool(((y==0)|(y==1)).all()):raise ValueError('one confirmed fact per project')
 def obj(st):
  logits=target_only(model(x,st)[0])[:,0]
  return F.cross_entropy(logits,y,reduction='sum'),logits.detach()
 # In later rounds the head and the factors share earlier update nodes as well.
 loc={k:v.clone() for k,v in loc.items()}
 loss,pre=obj(loc)
 g=torch.autograd.grad(loss,loc['head'],create_graph=higher)[0]
 # Sibling copies make the second partial derivative hold the updated head fixed,
 # while keeping both paths through the meta-objective on the unrolled graph.
 st={k:v.clone() for k,v in loc.items() if k!='head'}|{'head':loc['head']-lr*g}
 names=[k for k in st if k!='head']
 loss2,_=obj(st)
 grads=torch.autograd.grad(loss2,[st[k]for k in names],create_graph=higher)
 after=st|{k:st[k]-lr*grad for k,grad in zip(names,grads)}
 if audit is not None:
  audit.append(dict(head=float(g.detach().norm()),factors={k:float(v.detach().norm())for k,v in zip(names,grads)},pre=pre.tolist(),before=key(loc),after=key(after),lr=lr))
 return (after if higher else clone(after,True)),pre

class Project:
 def __init__(self,model):
  self.model=model;self.original=key(model.state_dict());self.state=model.fresh(1);self.records=[];self.audit=[]
 def snapshot(self):
  return (self.original,[(s,x.clone(),y.clone())for s,x,y in self.records],clone(self.state),key(self.state))
 def restore(self,snap):
  origin,rows,st,ck=snap
  if self.original!=origin or key(st)!=ck:raise ValueError('wrong state')
  self.records=list(rows);self.state=clone(st,True)
 def local_update(self,s,x,y):
  if any(k==s for k,_,_ in self.records):raise ValueError('source already committed')
  st,pre=inner(self.model,self.state,x,y,audit=self.audit)
  if key(self.model.state_dict())!=self.original:raise ValueError('global change')
  self.records.append((s,x.clone(),y.clone()));self.state=st
  return pre
 def revoke(self,source):
  if not any(k==source for k,_,_ in self.records):raise ValueError('unknown source')
  rows=self.records;self.records=[];self.state=self.model.fresh(1)
  for s,x,y in rows:
   if s!=source:self.local_update(s,x,y)
