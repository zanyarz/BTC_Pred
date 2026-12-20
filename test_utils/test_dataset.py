import unittest
import numpy as np
import pandas as pd
from config import Config
from framework.features import make_features
from framework.dataset import prepare_dataset,reconstruct
class Tests(unittest.TestCase):
    def test_pipeline(self):
        rng=np.random.default_rng(42); c=100*np.exp(np.cumsum(rng.normal(0,.001,1000)))
        df=pd.DataFrame(dict(Timestamp=np.arange(1000)*60,Open=c,High=c*1.001,Low=c*.999,Close=c,Volume=rng.random(1000)))
        for f in ('basic','relative','extended'):
            pd.testing.assert_frame_equal(make_features(df,f).iloc[:500],make_features(df.iloc[:500],f))
            for t in ('absolute','difference','return','log_return'):
                p,m=prepare_dataset(df,Config(feature_set=f,target=t,horizon=5))
                self.assertLess(p['train'].target_time[-1],p['validation'].issue_time[0]); self.assertLess(p['validation'].target_time[-1],p['test'].issue_time[0])
                for v in p.values():
                    np.testing.assert_allclose(reconstruct(v.current,v.y,t),v.future,rtol=1e-6)
                    self.assertTrue(np.isfinite(v.X).all())
                np.testing.assert_allclose(p['train'].X.mean(axis=0),0,atol=1e-5)
if __name__=='__main__': unittest.main()
