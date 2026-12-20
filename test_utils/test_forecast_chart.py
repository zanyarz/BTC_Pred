import unittest
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from framework.live import forecast_chart

class ForecastChartTests(unittest.TestCase):
    def test_pending_visible_before_maturity(self):
        frame=pd.DataFrame({'Timestamp':[60,120],'Close':[100,101]})
        row=dict(issue_utc=180,current=101,target_utc=240,predicted=103,bias_corrected=102,affine_corrected=104,persistence=101)
        for correction in (0, -1):
            with self.subTest(correction=correction):
                fig,ax=plt.subplots()
                try:
                    calibrated = row['predicted'] + correction
                    forecast_chart(ax,frame,[],[{**row,'bias_corrected':calibrated,'bias_correction_usd':correction}])
                    lines={line.get_label():line for line in ax.lines}
                    self.assertEqual(pd.Timestamp(lines['Actual Price: $101.00 (Bitstamp)'].get_xdata()[-1]).timestamp(),180)
                    self.assertEqual(pd.Timestamp(lines['Latest actual'].get_xdata()[-1]).timestamp(),180)
                    self.assertEqual(pd.Timestamp(lines['Prediction Price: $103.00'].get_xdata()[-1]).timestamp(),240)
                    self.assertEqual(lines['Prediction Price: $103.00'].get_ydata()[-1],103)
                    self.assertGreater(ax.get_xlim()[1], ax.convert_xunits(pd.Timestamp(240,unit='s',tz='UTC')))
                    calibrated_line = lines[f'Calibrated Price: ${calibrated:,.2f}']
                    self.assertEqual(pd.Timestamp(calibrated_line.get_xdata()[-1]).timestamp(),240)
                    self.assertEqual(calibrated_line.get_ydata()[-1],calibrated)
                finally: plt.close(fig)

    def test_movement_and_gaps(self):
        from framework.live import forecast_movement
        rows=[dict(issue_utc=t,predicted=p,current=100) for t,p in [(60,101),(120,103),(180,106),(300,110),(360,112)]]
        f=forecast_movement(rows)
        self.assertEqual(f.momentum.iloc[2],3)
        self.assertEqual(f.acceleration.iloc[2],1)
        self.assertTrue(pd.isna(f.momentum.iloc[3]))
        self.assertTrue(pd.isna(f.acceleration.iloc[4]))

    def test_dashboard_pending_and_matured(self):
        from framework.live import draw
        import numpy as np
        frame=pd.DataFrame({'Timestamp':[60,120],'Close':[100,101]})
        row=dict(issue_utc=180,target_utc=240,current=101,predicted=103,bias_corrected=102,affine_corrected=104,persistence=101,alpha=1,bias_return=0,max_abs_normalized_feature=101)
        old={**row,'issue_utc':120,'target_utc':180,'current':100,'actual':101}
        fig,axes=plt.subplots(4,2)
        try:
            for scored in ([],[old]):
                draw(fig,axes,scored,row,len(scored),np.zeros(4),1,frame,[row])
                fig.canvas.draw()
                self.assertEqual(pd.Timestamp(axes[1,1].lines[-1].get_xdata()[-1]).timestamp(),240)
        finally: plt.close(fig)
