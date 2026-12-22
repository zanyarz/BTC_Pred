import unittest
from unittest.mock import patch
from types import SimpleNamespace as NS
import json
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from framework.live_ensemble import mean_price, fusion_inputs, EnsembleEngine, info_box, eligible_groups, choose_settings

class EnsembleTests(unittest.TestCase):
    def test_mean_horizon(self):
        self.assertEqual(mean_price([100,120],[5,5],5),110)
        self.assertAlmostEqual(mean_price([110,121],[5,10],5,100),110)
        with self.assertRaises(ValueError): mean_price([100],[5],15)
    def test_fusion_inputs(self):
        np.testing.assert_allclose(fusion_inputs([[110,90],[220,180]],[100,200]),[[.1,-.1],[.1,-.1]])
    def test_engine(self):
        def expert(i,h,raw,center,scale,target):
            return NS(id=i,label=i,cfg=NS(horizon=h,feature_set='basic',target=target),meta=dict(features=['x'],center=[10],scale=[2]),scale=dict(center=center,scale=scale),model=lambda x,training: np.array([[raw]]) if training is False else self.fail("Inference must disable training"))
        experts=[expert('a',5,2,100,5,'absolute'),expert('b',5,1,0,10,'difference'),expert('c',30,1,0,.2,'return')]
        engine=EnsembleEngine(experts,5,'mean',60,2); engine.history.extend([2,4])
        with patch('framework.live_ensemble.make_features',return_value=pd.DataFrame({'x':[12]})) as f:
            r=engine.predict(pd.DataFrame({'Close':[100]}),1000)
            self.assertEqual(f.call_count,1)
        expected=mean_price([110,110,120],[5,5,30],5,100)
        self.assertAlmostEqual(r['predicted'],expected); self.assertAlmostEqual(r['bias_corrected'],expected+3); self.assertEqual(r['target_utc'],1300)
        self.assertEqual(json.loads(r['expert_prices']),[110,110,120]); self.assertEqual(engine.native_pending[-1]['target_utc'],2800)
        self.assertIsNone(engine.predict(None,1000))
        with tempfile.TemporaryDirectory() as d:
            engine.mature_experts(1300,111,5,NS(path=Path(d)))
            self.assertEqual(engine.native_stats['a'],[1,1,11]); self.assertEqual(len(engine.native_pending),1)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(); info_box(ax,r,experts,'mean',5); self.assertNotIn('[display only]',ax.texts[0].get_text()); plt.close(fig)
    def test_chronological_training(self):
        from framework.offline_fusion import split_rows
        f=pd.DataFrame(dict(current=100.,actual=101.,expert_0=102.),index=np.arange(200)*60)
        train,val=split_rows(f,5)
        self.assertEqual(len(train[0]),155); self.assertEqual(len(val[0]),40)
        with self.assertRaises(ValueError): split_rows(f.iloc[:100],5)

    def test_strategies(self):
        def e(i,h,b): return NS(id=i,cfg=NS(model='attention',horizon=h,blocks=b),meta={'features':['x']})
        experts=[e('a',5,1),e('b',5,2),e('c',15,1),e('d',15,2)]
        for method in ('mean','learned'):
            for strategy,ids in [('architectural',['a','b']),('temporal',['a','c']),('hybrid',['a','d'])]:
                with self.subTest(method=method,strategy=strategy), patch('sys.stdin.isatty',return_value=False):
                    h,m,s,g=choose_settings(experts,5,method,5,strategy,ids)
                    self.assertEqual((h,m,s,[x.id for x in g]),(5,method,strategy,ids))
        self.assertFalse(eligible_groups(experts[:2],'hybrid',5))
