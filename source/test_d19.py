"""D19 reproducible tests without network, additional Qwen calls or retraining."""
import unittest as ut
from mhrn.d19.common import *
from mhrn.d19.geometry import *
from mhrn.d19.network import *
from mhrn.d19.extra import unseal,extended,features
from mhrn.d19.growth import interaction,CAND
from mhrn.d19.mathlab import exact,smith,observe,ask,test_exact,Q
from mhrn.d19.spectral import identify,shifted
from mhrn.d19.__main__ import infer
from mhrn.d19.audio import measure
from mhrn.d19.tasks import timeline
from mhrn.d19.qwen import pack
from mhrn.d19.player import build
from mhrn.d19.review import qscore
class D19(ut.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g=frozen('geometry');cls.b=frozen('audio')
    def test_partition(self):
        p=read('plan');sets=[set(v) for v in (p['train'],*p['validation'],p['test'])]
        self.assertEqual(len(set.union(*sets)),sum(map(len,sets)))
        self.assertEqual(sum(r['role']=='test' for r in read('inventory')['rows']),12)
    def test_silence(self):
        x=np.zeros((80,10));self.assertFalse(field(x).any())
        self.assertEqual(infer(x)['status'],'quiet')
        x[-8:,1]=1;self.assertEqual(infer(x)['status'],'unknown')
    def test_frame_causal(self):
        g=np.random.default_rng(S)
        a=g.normal(size=(12000,2))*.1;b=a.copy();b[6000:]=0
        self.assertTrue(np.array_equal(measure(a,12000)[:2],measure(b,12000)[:2]))
    def test_shared_field(self):
        a,valid=angles(self.b['u05']);ids=valid.all(1)
        z=field(self.b['u05'])[ids]
        self.assertGreater(len(z),20)
        self.assertTrue(np.allclose(interaction(z),np.exp(1j*a[ids]@np.array([K[i]+s*K[j] for i,j,s in CAND]).T)))
        self.assertTrue(np.allclose(z[:,0]*z[:,5].conj(),z[:,30]))
    def test_metric(self):
        z=field(self.b['u06']);G=metric(z,self.g['W'])
        self.assertGreater(np.linalg.eigvalsh(G).min(),-1e-8)
        self.assertTrue(np.allclose(G,G.transpose(0,2,1)))
    def test_growth(self):
        r=read('growth')
        for s in r['music']:
            self.assertTrue(all(min(t['gain'])>.0005 for t in s['trace'] if t['accept']))
            self.assertTrue(all(not t['accept'] for t in s['trace'][len(s['axes']):]))
        self.assertGreater(sum(q['target'] in q['selected'] for q in r['synthetic'] if q['mode']=='same'),60)
    def test_no_future(self):
        a=self.b['u07'];b=a.copy();b[70:]=0
        n,_=restore('field',SEEDS[0],self.g)
        u,v=[encode(n,tor(field(q)-self.g['mean'])) for q in (a,b)]
        for q,p in zip(u,v):
            self.assertTrue(np.allclose(q[:70],p[:70]))
            self.assertFalse(np.allclose(q[75:],p[75:]))
    def test_retrieval_causal(self):
        a=self.b['u07'];b=a.copy();b[200:]=0
        self.assertEqual(infer(a,40,4),infer(b,40,4))
    def test_dimension(self):
        a=read('synthetic')['rows']
        self.assertTrue(all(z['rank']==z['truth'] for z in a))
        m=read('geometry')
        self.assertEqual(m['rank'],min(m['curve'],key=lambda x:x['cost'])['rank'])
    def test_lattice(self):
        self.assertEqual(len(test_exact()),24)
        a=exact();self.assertEqual(a['equivalent'],16);self.assertEqual(a['relative']['worst'],1)
        self.assertEqual(a['capped'],'budget')
        self.assertEqual(a['free_query'],'unknown')
        self.assertEqual(a['restored'][-1]['goals'],['unique','unique'])
        self.assertEqual(a['contradiction']['status'],'contradiction')
    def test_exact_input(self):
        with self.assertRaises(TypeError):smith([[1]],[.1])
        sol=smith([[2,0],[0,3]],[Q(0),Q(1,2)])
        self.assertEqual(len(sol['points']),6)
        self.assertEqual(ask(sol,[0,3]),('unique',[Q(1,2)]))
    def test_geometry_replay(self):
        valid=[same_pair(data_stack([k])) for k in ['val1','val2']]
        m=discover(same_pair(data_stack(['train'])),valid,cap=24)
        self.assertEqual(m['rank'],self.g['W'].shape[1])
        self.assertTrue(np.allclose(m['W']@m['W'].conj().T,self.g['W']@self.g['W'].conj().T))
    def test_temporal_and_spatial(self):
        q=identify(shifted(2,'collinear')[:256])
        self.assertEqual((q['modes'],q['axes']),(3,2))
    def test_restored(self):
        for s in SEEDS:
            for k in KINDS:
                net,target=restore(k,s,self.g)
                self.assertEqual(params(net),3608)
                self.assertEqual(tuple(target(tor(field(self.b['u05'][:3]))).shape),(3,22))
    def test_grown_checkpoint(self):
        for s in SEEDS:
            for variant in ('continue','grow','matched'):
                n,x=unseal(variant,s);a=extended(field(self.b['u10']),x['idx'])
                f,p=features(n,a,x['mean'],x['std'])
                self.assertTrue(np.isfinite(p).all())
                self.assertEqual(p.shape,(len(a),22 if variant=='continue' else 26))
                self.assertEqual(params(n),3608 if variant=='continue' else 4836)
    def test_qwen(self):
        r=qscore()
        self.assertEqual(r,read('review')['qwen'])
        self.assertEqual(r['full']['test']['n'],120)
        for t in (D/'qwen.jsonl').read_text().splitlines():
            p=json.loads(t);self.assertFalse(p['truncated']);self.assertLess(p['tokens'],16384)
    def test_pack(self):
        for p in read('tasks')['cases']:
            a=timeline(p,self.b)
            msg=pack(a);self.assertEqual(len(msg.splitlines()),p['n']*4)
            self.assertTrue(all(len(x)==19 for x in msg.splitlines()))
    def test_physical(self):
        q=read('physical/report')['meta'];self.assertEqual(len(q),120)
        self.assertFalse(set(r['id'] for r in q if r['role']=='test')&set(r['id'] for r in q if r['role']=='source'))
    def test_presence_loss(self):
        from mhrn.d19.audit import choose,metrics
        rows=[dict(found=.65,oracle=.80,ratio=.4),dict(found=.20,oracle=.20,ratio=.5),
              dict(found=.10,oracle=.70,ratio=.6),dict(found=0.,oracle=0.,ratio=2.)]
        self.assertEqual(choose(rows),.4)
        scores=metrics(rows,1)
        self.assertEqual([scores[k] for k in ('announced','hits','missed','false_calls','no_match_calls')],[3,1,1,2,1])
        self.assertEqual(choose(rows[1:]),-1.)
    def test_presence_thresholds(self):
        from mhrn.d19.audit import choose,metrics
        plan=read('audit-replay-plan')
        self.assertEqual(plan['source'],codehash('audit'))
        self.assertEqual(plan['original'],sha(D/'audit-plan.json'))
        self.assertEqual(read('audit')['plan'],sha(D/'audit-replay-plan.json'))
        for m in read('audit')['results'].values():
            self.assertFalse(set(x['id'] for x in m['test'])&set(x['id'] for x in m['validation']))
            self.assertEqual(len(m['test']),902)
            for tag in ('short','long'):
                val=[x for x in m['validation'] if x['kind']==tag]
                test=[x for x in m['test'] if x['kind']==tag]
                t=choose(val)
                self.assertEqual(m['decisions'][tag]['threshold'],t)
                self.assertEqual(m['decisions'][tag]['test'],metrics(test,t))
    def test_frozen_consistency(self):
        a=read('audit')['results']
        old=read('lookup')['rows']
        for k,r in a.items():
            self.assertEqual(len(r['ab']['rows']),138)
            self.assertEqual(len(r['physical']['details']),3)
            for x,y in zip(r['test'],old):
                self.assertEqual((x['id'],x['frame'],x['kind']),(y['id'],y['frame'],y['kind']))
                self.assertAlmostEqual(x['oracle'],y['oracle'])
                self.assertLess(x['pick'],y['count'])
                self.assertLessEqual(x['found'],x['oracle']+1e-6)
    def test_gallery(self):
        self.assertEqual(build(),(D/'EREDMENYEK.html').read_text(encoding='utf-8'))
        rows=read('listening/cases')
        self.assertEqual(sum(len(x['items']) for x in rows),902)
        for a in rows:
            for t in a['items']:
                for k,s in t['hit'].items():
                    self.assertLessEqual(s+a['L']+3,t['t'])
                    self.assertLessEqual(t['score'][k],t['best']+1e-6)
if __name__=='__main__':ut.main()
