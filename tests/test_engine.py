import json, unittest, sys
from pathlib import Path
from unittest.mock import patch
import numpy as np, pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from engine import *
from live import fetch,manual_csv
class EngineTests(unittest.TestCase):
    def test_metar(self):
        t='2025-01-15 02:30Z'
        x=parse_report('VIDP',t,'METAR VIDP 150230Z 28003KT 0800 R28/1200 FG SCT002 10/10 Q1018 BECMG 9999')
        self.assertEqual(x['vis'],800); self.assertEqual(x['qnh'],1018); self.assertEqual(x['fg'],1)
        self.assertEqual(parse_report('VIDP',t,'VIDP 150230Z 00000KT 0000 FG VV001 10/10 Q1018')['vis'],25)
        self.assertEqual(parse_report('VIDP',t,'VIDP 150230Z VRB03KT CAVOK 15/10 Q1018')['vis'],10000)
        self.assertIsNone(parse_report('VIDP',t,'VIDP 150230Z 00000KT //// FG Q1018 TEMPO 0400'))
        self.assertIsNone(parse_report('VIDP',t,'VIAR 150230Z 00000KT 0400 FG 10/10 Q1018'))
        self.assertIsNone(parse_report('VIDP',t,'VIDP 150300Z 00000KT 0400 FG 10/10 Q1018'))
    def test_replays_all(self):
        for s in STATIONS:
            with self.subTest(s=s):
                rp=json.loads((ROOT/'tests'/f'{s}_replay.json').read_text()); d=decode_rows(s,rp['reports']); init=pd.Timestamp(rp['init'])
                for hours,n in [(12,25),(24,37),(48,61)]:
                    p,q,obs=predict(s,d,init,hours); self.assertEqual(len(p),n); self.assertEqual(p.lead_minutes.tolist(),[0]+[h for h in LEADS if h<=hours*60]); self.assertEqual(str(p.valid_utc.dt.tz),'UTC'); self.assertTrue((obs.utc<=init).all()); self.assertTrue((obs.utc>init-pd.Timedelta(hours=24)).all()); self.assertTrue(p.supported.all()); self.assertTrue((p.q50.dropna().between(0,10000)).all()); self.assertTrue((p.q10.iloc[1:]<=p.q50.iloc[1:]).all()); self.assertTrue((p.q50.iloc[1:]<=p.q90.iloc[1:]).all()); a=p[[f'p_below_{t}' for t in thresholds(s)]].iloc[1:].to_numpy(); self.assertTrue(((a>=0)&(a<=1)).all()); self.assertTrue((np.diff(a,axis=1)>=-1e-12).all()); summary(p,s)
    def test_future_report_is_excluded(self):
        rp=json.loads((ROOT/'tests'/'VIDP_replay.json').read_text()); d=decode_rows('VIDP',rp['reports']); init=pd.Timestamp(rp['init']); p,_,_=predict('VIDP',d,init,12); more=d.iloc[[-1]].copy(); more['utc']=init+pd.Timedelta(minutes=10); more['vis']=0; q,_,_=predict('VIDP',pd.concat([d,more]),init,12); np.testing.assert_allclose(p.q50,q.q50)
    def test_missing_data_rejected(self):
        with self.assertRaises(ValueError): predict('VIDP',decode_rows('VIDP',[]),pd.Timestamp('2025-01-15T02:30Z'),12)
    def test_mock_awc(self):
        rp=json.loads((ROOT/'tests'/'VIDP_replay.json').read_text()); init=pd.Timestamp(rp['init']); payload=[{'icaoId':'VIDP','obsTime':pd.Timestamp(t).timestamp(),'rawOb':r} for t,r in rp['reports']]
        with patch('live.awc_batch',return_value=payload):
            data,sources,errors=fetch(['VIDP'],init,False); self.assertEqual(sources['VIDP'],'NOAA AWC'); self.assertTrue(len(data['VIDP'])>=4); self.assertFalse(errors['VIDP']); p,_,_=predict('VIDP',data['VIDP'],init,12); self.assertEqual(len(p),25)
    def test_manual_csv(self):
        data=b'station,utc,metar\nVIDP,2025-01-15T02:30Z,VIDP 150230Z 00000KT 0800 FG 10/10 Q1018\n'; d=manual_csv(data,['VIDP']); self.assertEqual(d['VIDP'].iloc[0].vis,800)
if __name__=='__main__': unittest.main()
