import unittest
import numpy as np
from mhrn.cognicore.a11.resonance import write,retrieve,decode,exact_coordinates
from mhrn.cognicore.a11.counterpoint import moments,resolve,route,SEP
from mhrn.cognicore.a11.claims import reason


class TestPairReading(unittest.TestCase):
    def setUp(self):
        self.x=np.array([[[0,0,0,0],[1,0,1,1]],[[0,0,1,0],[1,0,0,1]]])

    def test_equal_waves_hold(self):
        z=moments(self.x,'delta')
        np.testing.assert_allclose(z[0],z[1],atol=1.e-12)
        a,k=resolve(z,0,'delta')
        self.assertTrue((k.sum(1)==2).all())
        for p,m in zip(a,k):
            self.assertEqual(sorted(p[m].tolist()),sorted(self.x.tolist()))
        self.assertTrue(np.all(decode(retrieve(write(self.x.tolist(),'wave','coupled'),'wave'))==0))

    def test_unequal_wave(self):
        for v in ('weighted','flipped','both'):
            z=moments(self.x,v)
            a,k=resolve(z,0,v)
            self.assertTrue((k.sum(1)==1).all())
            np.testing.assert_array_equal(a[k],self.x)

    def test_permutation_and_block(self):
        p=[[[3,12,1,4],[12,3,0,8]],[]]
        q=write(p,'wave','coupled')
        np.testing.assert_allclose(q,write(p,'wave','coupled',real=True,reverse=True),atol=1.e-12)
        x=decode(retrieve(q,'wave'))
        self.assertTrue((x[0,12]==[4,2,5]).all()and(x[0,3]==[13,1,9]).all())
        self.assertTrue((x[1]==0).all())

    def test_omitted_channel(self):
        x=self.x.copy();x[:,:,0]=0
        a,m=resolve(moments(x,'short'),0,'short')
        b=a[m].reshape(2,2,2,4)
        self.assertTrue((route(b,'AB')==[0,1,0]).all())
        self.assertFalse(route(b,'missing').any())
        self.assertTrue((route(b,'BA')==[0,1,0]).all())

    def test_natural_upper_bound(self):
        self.assertRaises(ValueError,resolve,moments(self.x,'delta'),0,'delta',SEP)
        self.assertRaises(ValueError,resolve,moments(self.x,'delta')*np.nan,0,'delta')
        self.assertRaises(ValueError,resolve,moments(self.x,'delta'),0,'delta',-.01)
        raw=self.x.copy();raw[:,0,1]=1
        self.assertRaises(ValueError,moments,raw,'weighted')

    def test_codec_bounds(self):
        self.assertRaises(ValueError,exact_coordinates,[[0,0,2,0]],'coupled')
        self.assertRaises(ValueError,exact_coordinates,[[0,17,0,0]],'coupled')
        z=write(self.x.tolist(),'wave','coupled')
        self.assertRaises(ValueError,retrieve,z,'wave',np.zeros((2,16),int))

    def test_source_is_not_the_variable(self):
        p=dict(roots=['a','b'],gates=[],objects=['a','b','c'])
        cp=dict(ledger=dict(log=[{'id':'one'}]),s1=dict(readings=[dict(key='one',obj='b',bit=0,at=20)]))
        for claim,cause in [([0,2,1,4],'not-variable'),([0,0,1,4],'object'),([0,1,0,4],'bit'),
                            ([0,1,1,5],'clock'),([0,1,1,4],''),([True,1,1,4],'syntax'),([1,1,1,4],'source')]:
            self.assertEqual(reason(p,cp,[claim]),cause)
