"""Shared loss and checkpoint protocol for pilot, 8-arm training and isolated bridge."""
from meter import *
from core import *
from mhrn.cognicore.a10.apprenticeship import project as historical_projection
from takeover import restore as legacy
import io,gzip,struct
from collections import Counter
import ctypes
TRAIN=runs/'course02'
SEEDS=[17,43,89]
def memory():
 a=(ctypes.c_size_t*11)()
 assert ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(a),ctypes.sizeof(a))
 return int(a[1])
def npybytes(t):return t.detach().contiguous().numpy().tobytes()
def saved(d,obj,replace=False):
 b=io.BytesIO();torch.save(obj,b);write(d,b.getvalue(),replace)
 return sha(d)
def loaded(path):return torch.load(path,weights_only=True,map_location='cpu')
def loadbank(*names):
 docs=read(TRAIN/'course.json');z={}
 for name in names:
  f=TRAIN/(name+'.npz');spec=docs['packs'][name]
  assert sha(f)==spec['sha']
  with np.load(f,allow_pickle=False)as d:
   x=torch.tensor(d['x']);y=torch.tensor(d['y'],dtype=torch.long)
   if x.shape[-1]==4:x=historical_projection(x)
   z[name]=dict(x=x,y=y,root=d['root'],family=d['family'],data_hash=spec['canonical'])
 return z
def js(a,b):
 x,y=a.log_softmax(-1),b.log_softmax(-1)
 z=torch.logaddexp(x,y)-math.log(2)
 return .5*((x.exp()*(x-z)).sum(-1)+(y.exp()*(y-z)).sum(-1))
def loss(scores,y,T,utility=None,weight=None):
 # Common CE plus normalized targets. Absent positions are ignored, never negative.
 valid=y>=0;truth=y.clamp(min=0)
 n=y.numel();classes=scores.size(-1)
 ce=F.cross_entropy(scores.flatten(0,1),truth.flatten(),reduction='none').reshape_as(y)
 if classes==4:
  grouped=scores.unflatten(-1,(2,2))
  branch_logits=torch.stack([grouped.logsumexp(-1).diff(dim=-1).squeeze(-1),grouped.logsumexp(-2).diff(dim=-1).squeeze(-1)],-1)
  bits=torch.stack((truth//2,truth%2),-1)
  cond=F.binary_cross_entropy_with_logits(branch_logits,bits.float(),reduction='none').mean(-1)
  aux=F.binary_cross_entropy_with_logits(utility,((truth==1)|(truth==2)).float(),reduction='none')
  v=(ce+cond+aux)/3
 else:
  cond=F.binary_cross_entropy_with_logits(scores[...,1]-scores[...,0],truth.float(),reduction='none')
  v=ce
 base=v[valid].mean();out=base;components={'supervised':float(base.detach()),'CE':float(ce[valid].mean().detach()),'BCE':float(cond[valid].mean().detach())}
 if T:
  # Groups of four are co-located by construction. No artificial geometric repulsion.
  both=valid[0::4]&valid[1::4]
  inv=js(scores[0::4],scores[1::4])[both].mean()
  sep=0.;num=0
  for off in (2,3):
   use=valid[0::4]&valid[off::4]&(y[0::4]!=y[off::4])
   sep=sep+.5*(v[0::4]+v[off::4])[use].sum()
   num+=int(use.sum())
  sep=sep/max(num,1)
  # Multi-label signal applies only where it exists. M has binary factual targets only.
  c=cond[valid].mean() if classes==4 else base*0.
  out=base+.25*(inv+sep+c)
  components.update(inv=float(inv.detach()),sep=float(sep.detach()),sep_count=num,JS_count=int(both.sum()),conditional=float(c.detach()))
 components.update(hits=int((scores.argmax(-1)[valid]==truth[valid]).sum()),n=int(valid.sum()),missing=n-int(valid.sum()))
 return out,components
def pick(bank,ix):
 return bank['x'][ix],bank['y'][ix]
def pretrain(model,bank,i,T):
 x,y=pick(bank,i);scores,utility=model(x)
 return loss(scores,y,T,utility)
def trajectory(model,bank,ix,T,prefix,audit):
 x,y=pick(bank,ix);st=model.fresh(len(ix),True)
 for j in range(prefix):
  st,_=inner(model,st,x[:,j:j+1],y[:,j],higher=True,audit=audit)
 scores=target_only(model(x[:,16:],st)[0])
 return loss(scores,y[:,16:],T)
def optimizer(net,phase):
 return torch.optim.AdamW(net.parameters(),lr=(3.e-4 if phase=='P'else 1.e-4),betas=(.9,.999),eps=1.e-8,weight_decay=.0001,foreach=True)
def opt_key(opt):
 h=hashlib.sha256()
 for j,v in opt.state_dict()['state'].items():
  h.update(str(j).encode())
  for k,w in v.items():h.update(k.encode());h.update(npybytes(w))
 h.update(raw(opt.state_dict()['param_groups']));return h.hexdigest()
class Trace:
 # Binary record: little-endian uint32 header length, canonical JSON header, FP32 slot diagnostics,
 # optional FP32 router probabilities. Per call and iteration state and gate hashes.
 def __init__(self,file):
  self.f=file;self.bytes=0;self.peak=0.;self.index=0;self.calls=0;self.all=hashlib.sha256()
 def __call__(self,states):
  for j,(z,t,p)in enumerate(states):
   body=npybytes(t)+(npybytes(p)if p is not None else b'')
   shape=list(t.shape[:-1]);self.peak=max(self.peak,float(t[...,1].max()))
   header=raw([self.index,self.calls,j,shape,p is not None,hashlib.sha256(npybytes(z)).hexdigest()])
   rec=struct.pack('<I',len(header))+header+body
   if self.f is not None:self.f.write(rec)
   self.all.update(rec);self.bytes+=len(rec)
  self.calls+=1
def update(net,opt,bank,ix,T,stage,k,replay=None,trace=None):
 t=time.perf_counter();before=key(net.state_dict());count=net.items;calls=net.calls
 opt.zero_grad(set_to_none=True);audit=[]
 net.sink=trace
 if stage=='P':objective,parts=pretrain(net,bank,ix,T)
 else:objective,parts=trajectory(net,bank,ix,T,k,audit)
 nr=0
 if replay is not None:
  old,comp=pretrain(net,*replay,False);objective=objective+.25*old
  nr=comp['n'];parts.update(replay=comp['supervised'])
 net.sink=None
 if not torch.isfinite(objective):raise FloatingPointError('loss')
 objective.backward()
 norm=float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True))
 opt.step()
 for p in net.parameters():check(p)
 return dict(stage=stage,data_hash=bank['data_hash'],parent_weight_hash=before,optimizer_hash=opt_key(opt),inner_head_step=k*len(ix),inner_factor_step=k*len(ix),meta_step=int(stage!='P'),prefix=k,forward_calls=net.calls-calls,forward_case_calls=net.items-count,backward_calls=k*2+1,target_counts_by_type=dict(CE4=parts['n']if stage=='P'else 0,bit_targets=3*parts['n']if stage=='P'else 0,CE2=parts['n']if stage!='P'else 0,observed_support=k*len(ix),replay_CE4=nr,replay_bit=3*nr),observed_count=parts['n']+k*len(ix),replay_count=nr,loss_components=parts,objective=float(objective.detach()),grad_norm=norm,lr=opt.param_groups[0]['lr'],clip=norm>1,numeric_status='finite',peak_RAM=memory(),peak_VRAM=0,weight_hash=key(net.state_dict()),inner=audit,wall_time_s=time.perf_counter()-t)
def init_run(arm,seed,parity=False,nominal=False):
 bridge=arm.startswith('B')
 if bridge:
  a,t,d=0,int(arm[1]),int(arm[2])
 else:
  j=int(arm[1]);a=j&1;t=j>>1&1;d=j>>2&1
 model=Core(a,seed,K=4 if d else 1,historic=legacy(seed)if bridge else None,parity=parity,nominal=nominal)
 return model,dict(arm=arm,A=a,T=t,D=d,K=model.K,seed=seed,bridge=bridge,parity=parity,nominal=nominal)
def state(net,opt,cfg,done):
 return dict(weights=net.state_dict(),optimizer=opt.state_dict(),config=cfg,torch_rng=torch.get_rng_state(),step=done,weight_hash=key(net.state_dict()),optimizer_hash=opt_key(opt))
def reload_model(path,freeze=True):
 pack=loaded(path);cfg=pack['config']
 z=Core(cfg['A'],cfg['seed'],K=cfg['K'],parity=cfg['parity'],nominal=cfg['nominal'])
 z.load_state_dict(pack['weights'],strict=True);assert key(z.state_dict())==pack['weight_hash']
 if freeze:z.requires_grad_(False).eval()
 return z
def pilot():
 t=time.perf_counter();bank=loadbank('P0','P1','R','M0','M1','D','E','B0','B1')
 records=[];out=[]
 for arm,par,nom in [('M'+str(i),False,False)for i in range(8)]+[('M0',True,False),('M1',False,True),('B00',False,False),('B11',False,False)]:
  if paused():sys.exit(75)
  start=time.perf_counter()
  model,cfg=init_run(arm,17,par,nom);n=sum(p.numel()for p in model.parameters())
  label=arm+('-p'if par else '-n'if nom else '')
  T=cfg['T'];suffix=str(T);stages=[]
  if not cfg['bridge']:stages.extend([('P',16,[0,0])])
  stages.append(('B'if cfg['bridge']else 'M',16 if cfg['bridge']else 8,[1,4,16,16]))
  tinit=time.perf_counter()-start
  io_time=0.;io_bytes=0;dt=[]
  for stage,b,klist in stages:
   opt=optimizer(model,stage)
   for j,k in enumerate(klist):
    if paused():sys.exit(75)
    with (job/(label+'-'+stage+str(j)+'.bin')).open('xb')as handle:
     trace=Trace(handle);trace.index=j
     row=update(model,opt,bank[stage+suffix],np.arange(j*b,(j+1)*b),T,stage,k,(bank['R'],np.arange(16))if not cfg['bridge']else None,trace)
    tick=time.perf_counter();path=job/(label+'-'+stage+str(j)+'.pt')
    if j==len(klist)-1:
     saved(path,state(model,opt,cfg,j+1));restored=reload_model(path)
     assert key(restored.state_dict())==row['weight_hash']
     io_time+=time.perf_counter()-tick;io_bytes+=path.stat().st_size
    rec=dict(cfg=cfg,stage=stage,prefix=k,n=n,trace_bytes=trace.bytes,trace_peak=trace.peak,trace_sha=trace.all.hexdigest(),cold=j==0,**{k:v for k,v in row.items()if k not in('stage','prefix')})
    log(job/'open.jsonl',rec);records.append(rec);dt.append(round(row['wall_time_s'],4))
  row=dict(tag=label,init=tinit,save_load_s=io_time,save_bytes=io_bytes,steps_s=dt,total=time.perf_counter()-start,RAM=memory())
  print(row,flush=True);out.append(row);write(job/(label+'.json'),row)
 time_max=max(v['wall_time_s']for v in records if v['stage']=='M')
 pmax=max(v['wall_time_s']for v in records if v['stage']=='P')
 save=max(v['save_load_s']for v in out)
 bmax=max(v['wall_time_s']for v in records if v['stage']=='B')
 choices={str(sc):math.ceil(1.2*24*(256*sc*(time_max+pmax)+5*save+max(v['init']for v in out)+10))for sc in (1,.5,.25)}
 results=dict(arms=out,phase_seconds=time.perf_counter()-t,slowest_M=time_max,slowest_P=pmax,peak_RSS=memory(),device='CPU',slowest_B=bmax,worst_save_and_load=save,F1_projection=choices,F2_projection=math.ceil(1.2*12*(16*bmax+5*save+20)))
 print(choices);write(job/'pilot.json',results)
if __name__=='__main__':pilot()
