import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import pandas as pd
from framework.evaluator import metrics
from framework.visualization import plot_forecasts

class VisualizationTests(unittest.TestCase):
    def test_artifacts(self):
        for n in (1,120):
            c=np.full(n,100.); a=c+np.resize([-1,0,1],n); p=c.copy()
            frame=pd.DataFrame(dict(target_utc=pd.date_range('2026-01-01',periods=n,freq='min',tz='UTC'),actual=a,predicted=p,current=c,persistence=c))
            with TemporaryDirectory() as tmp:
                path=Path(tmp); plot_forecasts(frame,metrics(c,a,p),path)
                for name in ('forecast_prices.png','forecast_analytics.png','forecast_diagnostics.csv'): self.assertGreater((path/name).stat().st_size,0)
                self.assertEqual(len(pd.read_csv(path/'forecast_diagnostics.csv')),n)
