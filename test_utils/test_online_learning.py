import unittest
from types import SimpleNamespace
import numpy as np
import pandas as pd
from framework.online_learning import samples,extend

class OnlineTests(unittest.TestCase):
    def test_delayed_labels(self):
        f=pd.DataFrame(dict(Timestamp=np.arange(10)*60,Open=np.arange(10)+100,High=np.arange(10)+100,Low=np.arange(10)+100,Close=np.arange(10)+100,Volume=1))
        e=SimpleNamespace(cfg=SimpleNamespace(feature_set='basic',horizon=3,target='absolute'),meta=dict(features=['Open','High','Low','Close','Volume'],center=[0]*5,scale=[1]*5),scale=dict(center=0,scale=1))
        x,xx,y,t=samples(f,e)
        self.assertEqual(len(y),7); self.assertEqual(y[0],103); self.assertEqual(t[0],240); self.assertEqual(t[-1],600)
        self.assertEqual(xx[0,3],100)
    def test_gap_rejected(self):
        f=pd.DataFrame(dict(Timestamp=[0],Open=[1],High=[1],Low=[1],Close=[1],Volume=[1]))
        with self.assertRaises(ValueError): extend(f,120,lambda a,b:f)
    def test_no_duplicate(self):
        f=pd.DataFrame(dict(Timestamp=[0],Open=[1],High=[1],Low=[1],Close=[1],Volume=[1]))
        self.assertEqual(len(extend(f,0)),1)
    def test_fresh_startup_cursor(self):
        from framework.online_learning import prepare_startup
        def fetch(a,b):
            t=np.arange(a,b+1,60); c=100+t/60
            return pd.DataFrame(dict(Timestamp=t,Open=c,High=c,Low=c,Close=c,Volume=1))
        e=SimpleNamespace(cfg=SimpleNamespace(feature_set='basic',horizon=3,target='absolute'),meta=dict(features=['Open','High','Low','Close','Volume'],center=[0]*5,scale=[1]*5),scale=dict(center=0,scale=1))
        original=fetch(0,540)
        frame,cursor=prepare_startup(original,[e],[1],1200,fetch)
        self.assertEqual(cursor,1260); self.assertEqual(len(original),10)
        _,_,_,t=samples(frame,e); self.assertEqual(sum(t>cursor),0)
        _,_,_,t=samples(extend(frame,1260,fetch),e); self.assertEqual(sum(t>cursor),1)
    def test_startup_retry(self):
        f=pd.DataFrame(dict(Timestamp=[0],Open=[1],High=[1],Low=[1],Close=[1],Volume=[1]))
        calls=[]; waits=[]
        def fetch(a,b):
            calls.append((a,b))
            if len(calls)<3: raise ValueError('not published')
            return f.assign(Timestamp=60)
        self.assertEqual(len(extend(f,60,fetch,attempts=4,sleep=waits.append)),2)
        self.assertEqual(calls,[(60,60)]*3); self.assertEqual(waits,[1,2])
        with self.assertRaisesRegex(ValueError,'60..60'):
            extend(f,60,lambda a,b:f,attempts=2,sleep=lambda _:None)
    def test_publication_grace(self):
        from framework.online_learning import completed_cutoff
        self.assertEqual(completed_cutoff(120),0)
        self.assertEqual(completed_cutoff(124.999),0)
        self.assertEqual(completed_cutoff(125),60)
        self.assertEqual(completed_cutoff(179),60)
    def test_numeric_metrics(self):
        from framework.online_learning import numeric_metrics
        self.assertEqual(numeric_metrics({'loss':np.float32(.5),'mae':[np.array(.25)]}),{'loss':.5,'mae':[.25]})


class DisplayProviderTests(unittest.TestCase):
    def test_bitstamp_reuses_ticker(self):
        from framework.online_learning import display_price, BITSTAMP_TICKER
        from unittest.mock import Mock
        session=Mock()
        self.assertEqual(display_price(session, ('Bitstamp', BITSTAMP_TICKER, 'last'), 123.), 123.)
        session.get.assert_not_called()

    def test_other_provider_uses_display_only_fetch(self):
        from framework.online_learning import display_price
        from unittest.mock import patch, Mock
        session=Mock()
        with patch('framework.online_learning.fetch_chart_price', return_value=456.) as fetch:
            self.assertEqual(display_price(session, ('Other', 'https://example.com', 'price'), 123.), 456.)
            fetch.assert_called_once_with(session, 'https://example.com', 'price')
