import unittest, tempfile, json
from pathlib import Path
import pandas as pd
import numpy as np
from framework.evaluator import metrics
from framework.dashboard import save_dashboard

class DashboardTests(unittest.TestCase):
    def test_both_modes(self):
        import matplotlib
        matplotlib.use('Agg')
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); t=pd.date_range('2026-01-01',periods=65,freq='min',tz='UTC'); c=np.full(65,100.); a=c+np.sin(np.arange(65)); q=c+.5*np.sin(np.arange(65)); f=pd.DataFrame(dict(issue_utc=t,target_utc=t+pd.Timedelta(minutes=1),current=c,actual=a,predicted=q,persistence=c)); f.to_csv(p/'predictions.csv',index=False); r=metrics(c,a,q); (p/'evaluation.json').write_text(json.dumps(r)); save_dashboard(p); self.assertGreater((p/'dashboard.png').stat().st_size,1000)
            f=f.assign(bias_corrected=q,affine_corrected=q,alpha=1.,bias_return=0.,intercept=0.); f.to_csv(p/'calibration_predictions.csv',index=False); (p/'calibration.json').write_text(json.dumps({'metrics':{'raw':r,'bias':r,'affine':r}})); save_dashboard(p); self.assertGreater((p/'dashboard.png').stat().st_size,1000)
