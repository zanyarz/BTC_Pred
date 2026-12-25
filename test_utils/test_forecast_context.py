import unittest
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pandas as pd
from config import Config
from framework.dataset import prepare_dataset
from framework.features import make_features
from framework.forecast_context import latest, valid_ends
from framework.online_learning import samples

class ContextTests(unittest.TestCase):
    def test_alignment(self):
        c=np.arange(200,dtype=float)+100
        df=pd.DataFrame(dict(Timestamp=np.arange(200)*60,Open=c,High=c,Low=c,Close=c,Volume=1))
        cfg=Config(feature_set='basic',horizon=5,lookback=16)
        parts,meta=prepare_dataset(df,cfg)
        e=SimpleNamespace(cfg=cfg,meta=meta,scale=dict(center=0,scale=1))
        _,x,y,t=samples(df,e)
        for p in parts.values():
            self.assertEqual(p.X.shape[1:],(16,5))
            for j in (0,-1):
                i=p.issue_time[j]//60-1
                np.testing.assert_allclose(p.X[j],latest(make_features(df.iloc[:i+1],'basic'),cfg,meta),rtol=1e-6)
                k=np.flatnonzero(t==p.target_time[j])[0]
                np.testing.assert_array_equal(p.X[j],x[k])
                self.assertEqual(y[k],p.future[j])
        self.assertEqual(parts['validation'].issue_time[0],161*60)
        self.assertLess(parts['train'].target_time[-1],parts['validation'].issue_time[0])
        legacy,_=prepare_dataset(df,replace(cfg,lookback=1))
        self.assertEqual(legacy['train'].X.ndim,2)
    def test_invalid_history(self):
        x=np.ones((20,2)); x[5]=np.nan
        np.testing.assert_array_equal(np.flatnonzero(valid_ends(x,Config(lookback=4))),[3,4,*range(9,20)])
    def test_models(self):
        try: import tensorflow as tf
        except ImportError: self.skipTest('TensorFlow unavailable')
        from framework.model import create_model,list_models
        for name in list_models():
            with self.subTest(name=name):
                cfg=Config(model=name,lookback=4,heads=2,key_dim=4,ff_dim=8,blocks=2)
                model=create_model(5,cfg)
                x=np.ones((2,4,5),dtype='float32')
                self.assertEqual(tuple(model(x).shape),(2,1))
                model.train_on_batch(x,np.ones((2,1),dtype='float32'))
