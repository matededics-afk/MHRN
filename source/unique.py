"""Sensitivity to duplicated two-stem measurements. No changes to training or test choices."""
from .common import *
from .audit import choose,metrics
from .review import lines

def unique():
    bank=frozen('audio');items=read('inventory')['rows'];seen={};dupes={}
    for r in items:
        k=r['id'];a=bank[k]
        h=hashlib.sha256(a.tobytes()).hexdigest()
        if h in seen:
            s=seen[h]
            check(np.array_equal(a,bank[s['id']]) and s['role']==r['role'] and s['work']==r['work'],'split contamination')
            dupes[k]=s['id']
        else:seen[h]=r
    lookup=read('lookup')['rows'];audit=read('audit')['results'];q=read('margin')['observations']
    tasks=read('motifs')['rows'];original=lines('qwen')
    report=dict(source=codehash('unique'),parent=sha(D/'audit.json'),duplicates=dupes,scope='Keep first per full feature matrix in original order. Train unchanged. Report thresholds frozen and recalibrated on unique validation records.',scores={})
    for tag in ('short','long'):
        ids=[t['id'] for t in tasks if t['role']=='test' and t['rec'] not in dupes and (t['n']==18)==(tag=='short')]
        ab={k:sum(tasks[i]['score'][k] for i in ids) for k in ('field','vector','random','svd')}
        full=sum(original[2*i+j]['correct'] for i in ids for j in (0,1))
        ab['margin']=sum(.5+.5*np.sign((q[2*i]['pa']-q[2*i+1]['pa'])*(1 if q[2*i]['gold']=='A' else -1)) for i in ids)
        selection=[i for i,a in enumerate(lookup) if a['id'] not in dupes and a['kind']==tag]
        scored={k:sum(lookup[i]['score'][k]>=.60 for i in selection) for k in ('field','vector','svd','random')}
        details={}
        for kind,res in audit.items():
            ab[kind]=sum(res['ab']['rows'][i]['credit'] for i in ids)
            train=[r for r in res['validation'] if r['kind']==tag and r['id'] not in dupes]
            grid=[res['test'][i] for i in selection]
            t=choose(train);fixed=res['decisions'][tag]['threshold']
            scored[kind]=sum(r['found']>=.60 for r in grid)
            details[kind]=dict(fixed=metrics(grid,fixed),unique_validation=metrics(grid,t),threshold=t)
        dist={}
        for lag in (30,60):
            cases=[i for i in selection if lookup[i]['oracle']>=.6 and lookup[i]['frame']-lookup[i]['oracle_start']>=4*lag]
            found=[audit['grow']['test'][i] for i in cases]
            dist[str(lag)]=dict(n=len(cases),hits=sum(a['found']>=.6 and a['frame']-a['pick']>=4*lag for a in found))
        report['scores'][tag]=dict(questions=len(ids),pairs=ab,qwen_direct=[full,len(ids)*2],grid=len(selection),
              possible=sum(lookup[i]['oracle']>=.60 for i in selection),hits=scored,distance=dist,decision=details)
    return report

if __name__=='__main__':
    r=unique()
    if '--check' in sys.argv:check(data(r)==data(read('unique')),'duplicates')
    else:save('unique',r)
    for k,v in r['scores'].items():print(k,{n:x for n,x in v.items() if n!='decision'},v['decision']['grow'])
