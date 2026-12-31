from fit import *
import traceback
FROZEN=('core.py','fit.py','course.py','origin.py','train.py','takeover.py','instruments.py','teachsol.py')
LABELS={'P':'pretrain','M':'meta','B':'continue'}
def schedule(seed,bridge=False):
 rng=np.random.default_rng(seed+643)
 sched=[]
 # Reproduce paired project order at group level across T. Whole quartets stay together.
 for phase,n,bs,epochs in ([('B',256,16,1)]if bridge else [('P',1024,16,4),('M',512,8,4)]):
  for ep in range(epochs):
   ids=(rng.permutation(n//4)[:,None]*4+np.arange(4)[None,:]).reshape(-1,bs)
   for i,ix in enumerate(ids):
    prefix=0 if phase=='P'else (1,4,16)[(ep*len(ids)+i)%3]
    replay=[]
    if not bridge and (i+1)%4==0:
     # A complete permutation over 256 replay roots per epoch of P and M independently.
     if i==3:sweep=rng.permutation(256).reshape(16,16)
     replay=sweep[i//4].tolist()
    sched.append([phase,ep,i,ix.tolist(),prefix,replay])
 return sched
def lock():
 summary=read(runs/'pilot01/pilot.json')
 assert summary['F1_projection']['1']<50400 and summary['F2_projection']<7200
 protocol=read(brief/'spec/protocol.json')
 ini=dict(group='T0-matched and structured T1',precision='fp32',walk='one physical project per row, matched permutation of quartets, chronological support, detached between projects',loss='CE4, mean BCE of two bits, auxiliary dependence BCE equally weighted. CE2 meta. T1 JS for nuisance pairs, normalized paired differences where labels differ and conditional bit BCE when present, .25 each. R .25 both every fourth. M uses no synthetic extra conditional labels.',higher=True,inner_partial='sibling graphs at both head and factors',init='QR signed 0.1, Xavier U/V and A, B=0, head0=0, A0 codec shared seed, historical bridge from authenticated R0',recipe='fixed final step, no early score selection',anchors={'beta':.5,'eta':.5},C=[78755,130238],L=[40960,70880],A1=ranks(),A0=32,inputs='348 visible coordinates, 2x64 real slots, native joint four-outcome and utility head',device='CPU',threads=1,grouped_prefix=True)
 course=read(TRAIN/'course.json')
 assert course['teacher']==sha(data/'teacher.json')
 checks=read(runs/'inst03/checks.json')
 assert all(r['native_bitwise'] for r in checks['native'].values())
 info=dict(version='1.0',utc=utc(),seeds=SEEDS,protocol=sha(brief/'spec/protocol.json'),config=ini,code={k:sha(src/k)for k in FROZEN},course=sha(TRAIN/'course.json'),roots_manifest=sha(TRAIN/'roots.jsonl'),teacher=course['teacher'],programs=protocol['matched_training'],pilot=summary,whole_batches=512,optimizer_reset_at='P→M',checkpoint_steps=[0,128,256,384,512],continuation=[0,4,8,12,16],origin=sha(a12/'inventory/training_origin.json'),reference=sha(a12/'inventory/r0.json'),instrument=sha(runs/'inst03/checks.json'),sequences={},order={},r0_pins={},runtime=dict(python=sys.version,numpy=np.__version__,torch=str(torch.__version__),blas=torch.__config__.show(),deterministic=True,dropout=False))
 for j,s in enumerate(SEEDS):
  for bridges in (False,True):
   slots=['B00','B10','B01','B11']if bridges else [f'M{i}'for i in range(8)]
   tag=('B'if bridges else 'M')+str(s);tasks=schedule(s,bridges)
   info['order'][tag]=slots[j:]+slots[:j];info['sequences'][tag]=digest(tasks)
   write(job/(tag+'.json'),tasks)
  info['r0_pins'][str(s)]=sha(a12/'inventory'/f'R0-{s}.dat')
 info['source_job']=job.name
 write(job/'train.lock.json',info)
 print(digest(info),info['order'],summary['F1_projection'])
def evaluate(net,bank,kmax=16):
 # Local diagnostics only. Isolated clones; no gradient or label is returned to the trainer.
 was=net.training;enabled=[w.requires_grad for w in net.parameters()]
 net.eval().requires_grad_(False)
 tick=time.perf_counter();h=key(net.state_dict());out={};diag={}
 try:
  with torch.no_grad():
   count=hit=0;ce=0.
   for ix in np.arange(128).reshape(-1,16):
    x,y=pick(bank['D'],ix);scores,_=net(x);mask=y>=0
    count+=int(mask.sum());hit+=int((scores[mask].argmax(-1)==y[mask]).sum());ce+=float(F.cross_entropy(scores[mask],y[mask],reduction='sum'))
   out['P']=dict(n=count,hit=hit,ce=ce/count)
  x,y=pick(bank['E'],np.arange(64));st=net.fresh(64);swap=torch.arange(64).roll(1)
  for n in range(kmax+1):
   if n in (0,1,4,16):
    with torch.no_grad():
     pred=target_only(net(x[:,16:],st)[0]).softmax(-1)[...,1]
     if n==0:baseline=pred
     other=target_only(net(x[:,16:],{k:v[swap]for k,v in st.items()})[0]).softmax(-1)[...,1]
     ys=y[:,16:];cmp=lambda p:dict(brier=float((p-ys).square().mean()),correct=int(((p>.5)==ys).sum()),n=ys.numel())
     out[str(n)]=dict(adapt=cmp(pred),no_update=cmp(baseline),different_project=cmp(other),local=key(st))
     for key0,p in [('Q',pred),('swap',other)]:diag[key0+str(n)]=p.numpy()
   if n<kmax:st,_=inner(net,st,x[:,n:n+1],y[:,n])
  assert key(net.state_dict())==h
 finally:
  net.train(was)
  for p,flag in zip(net.parameters(),enabled):p.requires_grad_(flag)
 out['seconds']=time.perf_counter()-tick
 return out,diag
def current_lock(name):
 f=runs/name/'train.lock.json';info=read(f)
 assert info['protocol']==sha(brief/'spec/protocol.json') and info['course']==sha(TRAIN/'course.json')
 for k,w in info['code'].items():assert sha(src/k)==w,k
 assert sha(TRAIN/'roots.jsonl')==info['roots_manifest']
 return info,sha(f)
def resume(parent,arm,seed,lockhash,net,sch):
 f=runs/parent/'resume.pt';p=loaded(f);c=p['config']
 assert c['arm']==arm and c['seed']==seed and c['lock']==lockhash
 net.load_state_dict(p['weights']);assert key(net.state_dict())==p['weight_hash']
 opt=optimizer(net,sch[p['step']-1][0]);opt.load_state_dict(p['optimizer'])
 assert opt_key(opt)==p['optimizer_hash']
 torch.set_rng_state(p['torch_rng'])
 return p['step'],opt
def main(name,arm,seed,parent=None):
 seed=int(seed);assert seed in SEEDS
 info,lockhash=current_lock(name)
 bridge=arm.startswith('B');tag=arm[0]+str(seed)
 assert arm in info['order'][tag]
 sch=schedule(seed,bridge);assert digest(sch)==info['sequences'][tag]
 assert sha(a12/'inventory'/f'R0-{seed}.dat')==info['r0_pins'][str(seed)]
 model,cfg=init_run(arm,seed)
 cfg.update(lock=lockhash,code=digest(info['code']),data=info['course'],order=digest(sch),restart=parent,initial=key(model.state_dict()),parameters=sum(p.numel()for p in model.parameters()),source=info['r0_pins'][str(seed)]if bridge else 'fresh',local_factors=sum(w.numel()for k,w in model.fresh(1).items()if k!='head'))
 nsteps=len(sch);cuts=info['continuation'if bridge else 'checkpoint_steps']
 T=cfg['T'];suffix=str(T)
 bank=loadbank('D','E','R',*([f'B{T}']if bridge else [f'P{T}',f'M{T}']))
 write(job/'config.json',cfg)
 os_start=time.perf_counter()
 start,opt=resume(parent,arm,seed,lockhash,model,sch)if parent else(0,optimizer(model,sch[0][0]))
 def checkpoint(i):
  before=key(model.state_dict())
  f=job/f'step{i:04}.pt';ck=saved(f,state(model,opt,cfg,i))
  assert key(reload_model(f).state_dict())==before
  metrics,arrays=evaluate(model,bank)
  f2=job/f'open{i:04}.npz';np.savez_compressed(f2,**arrays)
  item=dict(step=i,weight=before,checkpoint=ck,bytes=f.stat().st_size,seconds=time.perf_counter()-os_start,dev=metrics,arrays=sha(f2))
  log(job/'checkpoints.jsonl',item);print(arm,seed,i,round(item['seconds'],2),flush=True)
 if not parent:checkpoint(0)
 stats=Counter();curve={'P':[],'M':[],'B':[]}
 first=utc()
 try:
  with (job/'diagnostic.bin').open('xb')as handle:
   trace=Trace(handle)
   for j in range(start,nsteps):
    stage,epoch,batch,idx,prefix,rep=sch[j]
    if paused():
     saved(job/'resume.pt',state(model,opt,cfg,j),True);write(job/'paused.json',dict(step=j,utc=utc()));sys.exit(75)
    if j and stage!=sch[j-1][0]:opt=optimizer(model,stage)
    group=bank[stage+suffix];ix=np.array(idx);trace.index=j;trace.peak=0;offset=trace.bytes
    t=time.perf_counter()
    r=update(model,opt,group,ix,T,stage,prefix,(bank['R'],np.array(rep))if rep else None,trace)
    extra=dict(batch=batch,epoch=epoch,step_count=j+1,run_id=job.name,family_id=group['family'][ix].tolist(),root_id=group['root'][ix].tolist(),replay_roots=bank['R']['root'][rep].tolist()if rep else [],seed=seed,arm=arm,trace_offset=offset,trace_bytes=trace.bytes-offset,peak_z=trace.peak,utc=utc())
    handle.flush()
    log(job/'training_receipts.jsonl',r|extra)
    stats.update({k:r[k]for k in ('observed_count','replay_count','inner_head_step','inner_factor_step','forward_calls','forward_case_calls','backward_calls','meta_step','clip')})
    curve[stage].append(r['objective'])
    if (j+1)%16==0 or bridge:saved(job/'resume.pt',state(model,opt,cfg,j+1),True)
    if j+1 in cuts:checkpoint(j+1)
    if j%4==0 or j+1==nsteps:write(job/'progress.json',dict(step=j+1,total=nsteps,phase=stage,seconds=time.perf_counter()-os_start),True)
  assert sha(job/'diagnostic.bin')==trace.all.hexdigest()
  write(job/'trained.json',dict(run_id=job.name,start=first,end=utc(),seconds=time.perf_counter()-os_start,stats=stats,processed=nsteps-start,final_step=nsteps,final_weights=key(model.state_dict()),checkpoint=sha(job/f'step{nsteps:04}.pt'),curve={k:[float(np.mean(z[:16])),float(np.mean(z[-16:]))]for k,z in curve.items()if z},config=sha(job/'config.json'),receipts=sha(job/'training_receipts.jsonl'),diagnostics=sha(job/'diagnostic.bin'),peak_RAM=memory(),cpu_s=time.process_time(),GPU_s=0.))
 except Exception as e:
  write(job/'fault.json',dict(error=type(e).__name__,index=j,phase=stage,utc=utc(),recovery='last complete checkpoint, replay deterministic prefix and compare'))
  raise
if __name__=='__main__':
 if sys.argv[1]=='lock':lock()
 else:main(*sys.argv[1:])
