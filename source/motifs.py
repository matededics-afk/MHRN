"""Independent natural matching, unrestricted past lookup, altered repeats, local Qwen."""
from .common import *
from .network import *
from .geometry import angles,field
from .tasks import timeline,notes
from .forecast import cr
import zipfile
def distance(u,r,starts,L):
    # All windows lie before R. No wraparound or forward context in the state.
    refs=u[r:r+L]
    c=u[np.array(starts)[:,None]+np.arange(L)]
    def mse(a,b):return np.mean((a-b)**2,axis=(1,2))
    return np.minimum.reduce([mse(refs,c),mse(refs[1:],c[:,:-1])+.05,mse(refs[:-1],c[:,1:])+.05])
def score_roll(a,r,ss,L):
    # Independent annotation evaluation after selection. Exactly the same Dice as in tasks.py.
    x=a[2*r:2*(r+L)]
    y=a[np.array(ss)[:,None]*2+np.arange(2*L)]
    den=x.sum()+y.sum((1,2,3))
    return np.maximum.reduce([2*(y*np.roll(x,j,axis=0)*((np.arange(len(x))-j>=0)&(np.arange(len(x))-j<len(x)))[None,:,None,None]).sum((1,2,3))/np.maximum(den,1) for j in range(-2,3)])
def records(x,models,g,cal):
    a=field(x)
    yield 'modes',cr(a)
    ang,valid=angles(x)
    yield 'raw',ang*valid
    yield 'pitch',ang[:,[0,5]]*valid[:,[0,5]]
    yield 'svd',cr((a-g['mean'])@g['W'])
    for k,nets in models.items():
        for seed,net in zip(SEEDS,nets):
            z,p=encode(net,tor(a-g['mean']))
            std=cal[k+str(seed)+'s']
            yield k+str(seed),np.column_stack([z/std,.5*p/std])
def correct(v):return float((np.sign(v)+1)/2)
def aggregate(rows):
    sets={}
    for role in ['test','world','validation']:
        rs=[x for x in rows if x['split']==role]
        for tag,test in [('short',lambda x:x['n']==18),('long',lambda x:x['n']>18),('combined',lambda x:True),('strong',lambda x:x.get('match',0)>=.45)]:
            v=[x for x in rs if test(x)]
            if not v:continue
            groups=[x['work'] for x in v]
            a={k:group([x['score'][k] for x in v],groups) for k in v[0]['score']}
            ext={}
            if 'search' in v[0]:
                for k in v[0]['search']:
                    ext[k]={j:float(np.mean([q['search'][k][j] for q in v])) for j in ('score','chance','best','top3','regret')}
            sets[role+'_'+tag]=dict(n=len(v),works=len(set(groups)),scores=a,lookup=ext,order_inconsistent=np.mean([q['q_disagree'] for q in v]))
    return sets
def run():
    clock=time.perf_counter()
    g=frozen('geometry');w=frozen('probes')
    meta=read('inventory');bank=frozen('audio')
    models={k:[restore(k,s,g)[0] for s in SEEDS] for k in KINDS}
    tasks=read('tasks')['cases']
    qwen=[json.loads(t) for t in (D/'qwen.jsonl').read_text().splitlines()]
    check(len(qwen)==2*len(tasks),'qwen pairs')
    with zipfile.ZipFile(DATA/'originals/urmp/URMP-full.zip') as ar:
        ann={r['id']:notes(r,ar)[0] for r in meta['rows'] if r['role'] not in ['train','world']}
    res=[];last=None
    for p in tasks:
        i=p['id'];k=p['rec'];n=p['n'];s=p['start'];r=p['ref'];L=p['L'];pos=p['pos'];neg=p['neg']
        if last!=(k,n):
            x=timeline(p,bank)
            enc=dict(records(x,models,g,w));last=(k,n)
        jobs=qwen[2*i:2*i+2];check(all(q['id']==i for q in jobs) and jobs[0]['gold']!=jobs[1]['gold'],'orientation')
        qv=np.mean([1 if q['correct'] else -1 for q in jobs])
        # Include every earlier non-overlapping start, including rests and both given choices.
        starts=np.arange(r-L-1);check(len(starts)>max(pos,neg),'starts')
        dist={key:distance(u,r,starts,L) for key,u in enc.items()}
        for name in KINDS:dist[name]=np.mean([dist[name+str(seed)] for seed in SEEDS],axis=0)
        gap={m:v[neg]-v[pos] for m,v in dist.items()}
        score={key:correct(margin) for key,margin in gap.items()}
        score['qwen']=correct(qv)
        score['qwen_both']=int(qv==1)
        score['recency']=correct(pos-neg)
        row=dict(**p,split='validation' if p['role'].startswith('val') else p['role'],
                 score=score,margin=gap['field'],qv=qv,q_disagree=int(qv==0))
        if p['kind']=='natural':
            target=score_roll(ann[k][2*s:2*(s+4*n)],r,starts,L)
            check(abs(target[pos]-p['match'])<1e-5 and abs(target[neg]-p['other'])<1e-5,'annotation')
            row['search']={}
            for name in ('field','vector','svd','pitch','raw','modes','random','no_solver','no_feedback'):
                v=dist[name];winners=[]
                for b in np.argsort(v,kind='stable'):
                    if all(abs(b-j)>=L for j in winners):winners.append(int(b))
                    if len(winners)==3:break
                best=winners[0];roll=float(target[best])
                row['search'][name]=dict(found=best,score=roll,best=float(target.max()),chance=float(target.mean()),
                       top3=float(target[winners].max()),regret=float(target.max()-roll))
        res.append(row)
    va=[a for a in res if a['split']=='validation']
    scale=max(1e-8,float(np.median([abs(a['margin']) for a in va])))
    def blend(a,l):return correct(a['margin']/scale+l*a['qv'])
    val=[(l,float(np.mean([blend(a,l) for a in va]))) for l in [0,.25,.5,1,2]]
    best=max(val,key=lambda p:p[1])[0]
    for row in res:row['score']['hybrid']=blend(row,best)
    save('motifs',dict(utc=now(),source=codehash('motifs'),seconds=time.perf_counter()-clock,
        fusion=dict(scale=scale,options=val,weight=best),summary=aggregate(res),rows=res))
if __name__=='__main__':run()
