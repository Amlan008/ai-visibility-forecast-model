import json, sys, unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from charts import *
from engine import ROOT, decode_rows, predict

class ChartTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results={}
        for s in STATIONS:
            rp=json.loads((ROOT/'tests'/f'{s}_replay.json').read_text())
            init=pd.Timestamp(rp['init']); d=decode_rows(s,rp['reports'])
            p,q,d=predict(s,d,init,48)
            cls.results[s]=(p,q,d,'Historical replay',init)

    def test_station_charts(self):
        for s,(p,*_) in self.results.items():
            for hours,n in [(12,24),(24,36),(48,60)]:
                with self.subTest(s=s,hours=hours):
                    frame=p[p.lead_minutes<=hours*60]; t=minima(s)['CAT-I']
                    fig=probability_lines(frame,s,[t]); self.assertEqual(len(fig.data),1)
                    np.testing.assert_allclose(fig.data[0].y,frame.loc[frame.lead_minutes>0,f'p_below_{t}']*100,equal_nan=True)
                    self.assertEqual(len(fig.data[0].x),n); self.assertFalse(fig.data[0].connectgaps)
                    heat=probability_heatmap(frame,s,annotate=hours==12)
                    self.assertEqual(np.asarray(heat.data[0].z).shape,(len(thresholds(s)),n))
                    np.testing.assert_allclose(heat.data[0].z,frame.loc[frame.lead_minutes>0,[f'p_below_{v}' for v in thresholds(s)]].to_numpy().T*100,equal_nan=True)
                    self.assertIn('CAT-I',str(heat.layout.yaxis.ticktext)); self.assertEqual(heat.data[0].colorscale[0][1],'#ffffff')
                    fig.to_json(); heat.to_json()

    def test_missing_probability(self):
        p=self.results['VIDP'][0].copy(); p.loc[p.lead_minutes==30,'supported']=False
        t=minima('VIDP')['CAT-I']; self.assertTrue(np.isnan(probability_lines(p,'VIDP',[t]).data[0].y[0]))
        self.assertTrue(np.isnan(probability_heatmap(p,'VIDP',[t],True).data[0].z[0][0]))

    def test_all_station_replay(self):
        p=pd.concat([v[0] for v in self.results.values()],ignore_index=True)
        fig=all_station_heatmap(p,self.results,False); h=fig.data[0]
        self.assertEqual(np.asarray(h.z).shape,(17,61)); self.assertEqual(h.x[-1],48)
        self.assertIn('UTC',h.customdata[0][0][1]); self.assertEqual(h.customdata[0][0][2],'T+00:00')
        self.assertEqual(h.customdata[0][1][2],'T+00:30'); self.assertIn('Forecast median',h.customdata[0][1][4]); self.assertIn('<extra></extra>',h.hovertemplate)
        self.assertEqual(len(h.colorbar.ticktext),8); fig.to_json()

    def test_all_station_common(self):
        init=pd.Timestamp('2025-01-15T00:00Z'); results={}
        for s,v in self.results.items():
            p=v[0].copy(); p['valid_utc']=init+pd.to_timedelta(p.lead_minutes,unit='min'); results[s]=(p,v[1],v[2],v[3],init)
        results['VIDP'][0].loc[results['VIDP'][0].lead_minutes==30,'supported']=False
        p=pd.concat([v[0] for v in results.values()],ignore_index=True)
        fig=all_station_heatmap(p,results,True); h=fig.data[0]
        self.assertEqual(np.asarray(h.z).shape,(17,61)); self.assertTrue(np.isnan(h.z[0][1]))
        self.assertEqual(h.customdata[0][2][1],'15 Jan 2025 01:00 UTC'); self.assertEqual(h.customdata[0][2][2],'T+01:00'); fig.to_json()

if __name__=='__main__': unittest.main()
