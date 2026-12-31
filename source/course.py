"""Training-only packer. No benchmark or private evaluator dependency."""
from meter import *
from tools.cc_lab.a6_wire import unblob
import numpy as np
from collections import Counter,defaultdict
C=a12.parents[1]
def sha_array(x):return hashlib.sha256(np.ascontiguousarray(x).data).hexdigest()
def getteacher():
 t=read(data/'teacher.json')
 assert len(set(t['programs']))==len(t['programs'])==512
 maps={}
 for k,m in t['labels'].items():
  assert m['proposals'][0]==m['proposals'][1]==m['y']
  maps[k]={tuple(a):b for a,b in zip(m['inputs'],m['proposals'][0])}
 return t['programs'],maps
def bits(c):return [(c>>j)&1 for j in range(4)]
def seq(s):return [int(c,16) for c in s]
def p_exercise(cat,pr,i,variant,maps):
 # Four snapshots of history, eight interventions and four later questions.
 # The question is asked from the present observation before its label is attached.
 prog=seq(pr);length=(2,3,4,6)[(i//4)%4]
 mark=variant==1;flip=variant==2;counter=variant==3
 x=np.zeros((16,348),np.float32);targets=[];visible=[]
 for j in range(16):
  at=min(j,11);n=min(length,1+j)
  indices=list(range(at-n+1,at+1))if j<12 else list(range(j-n+1,j+1))
  ops=[prog[v]%4 for v in indices]
  current=prog[j];prev=prog[j-1]if j else prog[0]
  # Different late source carries the counterfactual change. Never encode a hidden class directly.
  before=bits((prog[0]+i//16)%16)
  if cat==1:
   u,v=before[0]^int(flip),before[1]
   if counter and j>=6:ops[-1]=(ops[-1]+1)%4
   obs=[u,v,0,0]
   for o in ops:
    u,v=divmod(maps['p'][u,v,o],2)
   y=2*u+v
  elif cat==2:
   known=int(j>=4 and (bool(current&4) or j in (6,13)))
   witness=(prev&1)^int(flip)^int(counter and j>=6)
   obs=[known,witness*known,(current>>1)&1,(current>>2)&1]
   y=maps['c2'][tuple(obs)]
  elif cat==3:
   in_scope=(prev>>1)&1
   revoked=int(j>=5 and bool(current&4))^int(counter and j>=6)
   obs=[in_scope,revoked,(current&1)^int(flip),before[1]]
   y=maps['c3'][tuple(obs)]
  else:
   kx=((current>>1)&1)^int(flip)
   ky=((current>>2)&1)^int(counter and j>=6)
   obs=[kx,kx*(prev&1),ky,ky*((prev>>1)&1)]
   y=maps['c4'][tuple(obs)]
  surface=(current>>3)^mark
  row=x[j];row[:8]=np.eye(2)[obs].ravel()
  row[8+cat]=1;row[13+surface]=1
  row[16+min(j//4,3)]=1
  row[20+int(j>=12)]=1
  row[80+obs[0]]=1;row[82+obs[1]]=1
  for v,k in enumerate(ops):
   a=96+36*v;row[a+k]=1;row[a+4+cat]=1;row[a+35]=1
  row[-1]=1;row[-36+8+cat]=1
  # Only the previous, currently available marks go into history. No answers, IDs or future slots.
  hist=prog[max(0,j-4):j]
  for r,c in enumerate(hist):row[24+8*r+(c&7)]=1
  visible.append([obs,ops,hist,surface]);targets.append(y)
 return x,np.array(targets,np.int64),dict(skill=cat,events=visible,max_operations=length)
def project(pr,qp,rule,variant,tables):
 s=seq(pr);q=seq(qp)
 # 3 ordinary and one exception on different query objects.
 q=[c for c in q if not c&4][:3]+[c for c in q if c&4][:1]
 q=np.roll(q,int(qp[-1],16)%4).tolist()
 examples=np.array([bits(c)for c in s+q],np.int64)
 if variant==1:examples[:,3]^=1
 if variant==2:rule^=1
 if variant==3:rule^=2
 y=np.array([tables['m'][mark,rule,action,exc]for mark,action,exc,_ in examples],np.int64)
 return examples,y,rule
def align(x,y,codes,tab):
 ref=np.array([[tab['m'][a,k,b,c]for a,b,c,_ in v]for v,k in zip(x,codes)])
 assert np.array_equal(ref,y)
def make():
 source=read(a12/'inventory/training_origin.json')
 for f,sha0 in source['files'].items():assert sha(base/f)==sha0
 programs,tab=getteacher()
 allrows={};audit=[];by_family={};signatures={};exposure={};packs={}
 def add(tag,x,y,fam,desc):
  split={'P':'P','M':'M','R':'R','B':'B','D':'devP','E':'devM'}[tag[0]]
  assert len(fam)==len(x)==len(desc)==len(y)
  ids=[digest([tag,ff,j])for j,ff in enumerate(fam)]
  for f,xi in zip(fam,x):
   if by_family.setdefault(f,split)!=split:raise ValueError('family overlap')
   if signatures.setdefault(sha_array(xi),split)!=split:raise ValueError('observation overlap')
  h=digest([sha_array(x),sha_array(y),digest(fam)])
  path=data/(tag+'.npz')
  np.savez_compressed(job/(tag+'.npz'),x=x,y=y,family=np.array(fam),root=np.array(ids))
  packs[tag]=dict(n=len(x),family=len(set(fam)),observed=int((y>=0).sum()),masked=int((y<0).sum()),x=list(x.shape),y=list(y.shape),sha=sha(job/(tag+'.npz')),canonical=h,label_counts=np.bincount(y[y>=0].ravel()).tolist())
  for r,f,d in zip(ids,fam,desc):log(job/'roots.jsonl',dict(root=r,family=f,split=split,arm=tag,provenance=d))
  allrows[tag]=(x,y)
 def inherit(n):return unblob(C/'evidence/A9/learnset02'/n)
 old=inherit('software-000.dat')
 replay=inherit('software-001.dat')
 dev=inherit('val-000.dat')
 for k,v,n,tag in [('P0',old,1024,'train-000'),('R',replay,256,'train-001'),('D',dev,128,'validation')]:
  X=v['x'][:n];y=v['y'][:n].astype(np.int64)
  desc=[dict(source='A9 learnset02 '+tag,offset=j,cell=int(f),ordered_inputs=sha_array(x))for j,(x,f)in enumerate(zip(X,v['family']))]
  add(k,X,y,[digest(['ACDB',d['cell'],d['ordered_inputs'],sha_array(z)])for d,z in zip(desc,y)],desc)
  packs[k]['cells']=np.bincount(v['family'][:n]).tolist()
 # Interleave all four skills and keep quartets together at every scale.
 samples=[];fam=[];desc=[];counts=Counter()
 for i in range(256):
  cat=i%4+1;idx=(cat-1)*64+i//4;prog=programs[idx]
  group=[p_exercise(cat,prog,i,v,tab) for v in range(4)]
  assert np.array_equal(group[0][1],group[1][1])
  h=digest(['P',cat,seq(prog),group[0][2]['max_operations'],[y.tolist()for _,y,_ in group],'synthetic counterfactual episode'])
  for v,(x,y,meta)in enumerate(group):
   mask=old['y'][len(samples)]<0
   y=y.copy();y[mask]=-1;x[mask]=0
   samples.append((x,y));fam.append(h);desc.append(meta|dict(variant=v,lesson=idx,masked=mask.tolist()))
   counts[f'C{cat}v{v}']+=1
 add('P1',np.stack([z[0]for z in samples]),np.stack([z[1]for z in samples]),fam,desc)
 assert set(counts.values())=={64}and packs['P1']['masked']==packs['P0']['masked']
 for name in ('train','validation'):
  with np.load(C/f'evidence/A10/localdata01/{name}.npz',allow_pickle=False)as v:
   xp=np.concatenate((v['observed'],v['x'][:,:4]),1)
   yp=np.concatenate((v['past'],v['target'][:,:4]),1)
   codes=v['code'];align(xp,yp,codes,tab)
   assert np.unique(v['objects']).size==v['objects'].size
   ix=np.stack([np.where(codes==k)[0]for k in range(4)],1).flatten()
   for k,r in ([('M0',ix[:512]),('B0',ix[512:768])]if name=='train'else [('E',ix[:64])]):
    X=xp[r];Y=yp[r]
    desc=[dict(source='A10 localdata01 '+name,offset=int(j),objects=sha_array(v['objects'][j]),rule=int(codes[j]))for j in r]
    fam=[digest(['old local',x[:,:3].tolist(),j['rule'],'old bank'])for x,j in zip(X,desc)]
    add(k,X,Y,fam,desc)
 for k,n,off in [('M1',128,0),('B1',64,160)]:
  X=[];Y=[];desc=[];fam=[]
  for j in range(n):
   a=256+j+off;b=(384+j%32 if k=='M1'else 480+j%32)
   s,u=programs[a],programs[b]
   rule=(j%4)^((j//4)%4)
   for v in range(4):
    x,y,r=project(s,u,rule,v,tab)
    assert x[:16,2].sum()==4 and len(y)==20
    if not v:key=digest(['intervention quartet',x[:,:3].tolist(),'toggle name or action',rule])
    fam.append(key)
    desc.append(dict(lesson=a,question=b,rule=r,variant=v,scope='separate objects'))
    X.append(x);Y.append(y)
  add(k,np.stack(X),np.stack(Y),fam,desc)
 for phase in ('M','B','P'):
  assert packs[phase+'0']['observed']==packs[phase+'1']['observed']
  if phase=='P':assert np.array_equal(allrows['P0'][1]<0,allrows['P1'][1]<0)
 for k in ('P1','M1','B1'):
  x,y=allrows[k];ok=0;bad=0;shift=[];same=[]
  for a in range(0,len(x),4):
   truth=y[a]
   for j in range(1,4):
    mask=(truth>=0)&(y[a+j]>=0)
    d=np.sum(truth[mask]!=y[a+j][mask]);same.append(int(d==0)if j==1 else None)
    if j>1:shift.append(int(d))
    if j==1:assert d==0
  audit.append(dict(pack=k,inv_pairs=same.count(1),negative_with_change=sum(v>0 for v in shift),negative_without_label_change=shift.count(0),relevant_changes=sum(shift)))
 print('counts',counts,'pairs',audit,flush=True)
 for k,v in packs.items():print(k,v['n'],v['observed'],v['masked'],v['family'])
 y=dict(version=1,run=job.name,packs=packs,teacher=sha(data/'teacher.json'),input_split_count=len(signatures),family_splits=len(by_family),T1=counts,pair_audit=audit,roots_sha=sha(job/'roots.jsonl'),effective_at=utc(),retention='A9 train only, never benchmark or knowledge documents')
 write(job/'course.json',y)
if __name__=='__main__':make()
