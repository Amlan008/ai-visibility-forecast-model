"""UTC-only feature construction shared by offline training and live inference."""
import re, json, math
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from config import *
ROOT=Path(__file__).resolve().parent
HEADER=re.compile(r'\b([A-Z]{4})\s+(?:(?:COR|AUTO)\s+)*(\d{6})Z\b')
SPLIT=re.compile(r'\s+(?:TEMPO|BECMG|NOSIG|RMK|PROB30|PROB40|FM\d{4})\b|=')
WIND=re.compile(r'^(\d{3}|VRB)(\d{2,3})(?:G(\d{2,3}))?(KT|MPS|KMH)$')
CLOUD=re.compile(r'^(FEW|SCT|BKN|OVC|VV)(\d{3}|///)(?:CB|TCU)?$')
TEMP=re.compile(r'^(M?\d{2}|//)/(M?\d{2}|//)$')
WEATHER=re.compile(r'^(?:[+-]|VC)?(?:MI|PR|BC|DR|BL|SH|TS|FZ)?(?:DZ|RA|SN|SG|IC|PL|GR|GS|UP|BR|FG|FU|VA|DU|SA|HZ|PY|PO|SQ|FC|SS|DS|TS){1,3}$')
FIELDS=['vis','temp','dew','spread','rh','wind','gust','u','v','qnh','ceiling','cloud','fg','br','hz','precip','cavok','left50','right10k']

def parse_report(station, timestamp, raw):
    if not isinstance(raw,str): return None
    t=pd.Timestamp(timestamp)
    if t.tzinfo is None: t=t.tz_localize('UTC')
    else: t=t.tz_convert('UTC')
    m=HEADER.search(raw.upper())
    if not m or m[1]!=station or m[2]!=t.strftime('%d%H%M'): return None
    body=SPLIT.split(raw.upper()[m.end():].strip())[0]
    if HEADER.search(body): return None
    tokens=body.split(); out={k:np.nan for k in FIELDS}; out.update(utc=t,raw=raw,station=station,vis_code='',censor='unknown')
    out.update(fg=0.,br=0.,hz=0.,precip=0.,cavok=0.,left50=0.,right10k=0.)
    # Observation visibility must be in the visibility slot, not RVR, QNH, or trend.
    i=0
    while i<len(tokens) and tokens[i] in ('AUTO','COR','RTD'): i+=1
    if i<len(tokens):
        w=WIND.fullmatch(tokens[i]); missingwind=bool(re.fullmatch(r'[/]{3,6}(?:KT|MPS|KMH)',tokens[i]))
        if w:
            factor={'KT':1.,'MPS':1.943844,'KMH':0.539957}[w[4]]; speed=float(w[2])*factor
            if speed<=150:
                out['wind']=speed; out['gust']=float(w[3])*factor if w[3] else np.nan
                if speed==0: out['u']=out['v']=0.
                elif w[1]!='VRB' and int(w[1])<=360:
                    a=math.radians(int(w[1])); out['u']=-speed*math.sin(a); out['v']=-speed*math.cos(a)
            i+=1
        elif missingwind: i+=1
    if i<len(tokens) and re.fullmatch(r'\d{3}V\d{3}',tokens[i]): i+=1
    if i<len(tokens):
        v=tokens[i]; val=np.nan; code=v; censor='reported'
        if v in ('9999','9999NDV','CAVOK'):
            val=10000.; censor='right10k'; out['right10k']=1.; out['cavok']=float(v=='CAVOK')
        elif v=='0000': val=25.; censor='left50'; out['left50']=1.
        elif re.fullmatch(r'\d{4}(?:NDV)?',v) and int(v[:4])<=9998: val=float(v[:4])
        else:
            # Statute-mile visibility: exact fractions only; ambiguous M/P values excluded,
            # except P6SM (above every configured threshold, capped target proxy).
            if i+1<len(tokens) and v.isdigit() and re.fullmatch(r'\d+/\d+SM',tokens[i+1]): code=v+' '+tokens[i+1]
            if code=='P6SM': val=9656.064; censor='right_sm'
            elif re.fullmatch(r'(?:\d+ )?(?:\d+/\d+|\d+(?:\.\d+)?)SM',code):
                try:
                    sm=sum(float(x.split('/')[0])/float(x.split('/')[1]) if '/' in x else float(x) for x in code[:-2].split()); val=sm*1609.344 if sm>0 else np.nan
                except (ValueError,ZeroDivisionError): pass
        if np.isfinite(val): out.update(vis=min(val,10000.),vis_code=code,censor=censor)
    ceilings=[]; covers=[]
    for tok in tokens:
        m2=TEMP.fullmatch(tok)
        if m2:
            def cv(x): return np.nan if x=='//' else -float(x[1:]) if x.startswith('M') else float(x)
            out['temp'],out['dew']=cv(m2[1]),cv(m2[2])
        if re.fullmatch(r'Q\d{4}',tok): out['qnh']=float(tok[1:])
        elif re.fullmatch(r'A\d{4}',tok): out['qnh']=float(tok[1:])/100*33.8638867
        cl=CLOUD.fullmatch(tok)
        if cl:
            covers.append({'FEW':2,'SCT':4,'BKN':7,'OVC':8,'VV':8}[cl[1]])
            if cl[1] in ('BKN','OVC','VV') and cl[2]!='///': ceilings.append(int(cl[2])*100.)
        elif tok in ('NSC','NCD','SKC','CLR','CAVOK'): covers.append(0.)
        if WEATHER.fullmatch(tok):
            for k,c in [('fg','FG'),('br','BR'),('hz','HZ')]: out[k]=max(out[k],float(c in tok))
            out['precip']=max(out['precip'],float(any(x in tok for x in ('RA','DZ','SN','PL','GR','GS'))))
    if ceilings: out['ceiling']=min(ceilings)
    if covers: out['cloud']=max(covers)
    if not -70<=out['temp']<=60: out['temp']=np.nan
    if not -90<=out['dew']<=60: out['dew']=np.nan
    if out['dew']>out['temp']: out['dew']=np.nan
    if not 850<=out['qnh']<=1100: out['qnh']=np.nan
    if np.isfinite(out['temp']) and np.isfinite(out['dew']):
        out['spread']=out['temp']-out['dew']; out['rh']=100*math.exp(17.625*out['dew']/(243.04+out['dew'])-17.625*out['temp']/(243.04+out['temp']))
    return out if np.isfinite(out['vis']) else None

def decode_rows(station, rows):
    items=[]
    for t,raw in rows:
        try:
            x=parse_report(station,t,raw)
            if x is not None: items.append(x)
        except (ValueError,TypeError,OverflowError): continue
    if not items: return pd.DataFrame(columns=['utc','raw','station','vis_code','censor']+FIELDS)
    d=pd.DataFrame(items).sort_values('utc',kind='stable')
    # Identical reports collapse; conflicting same-time reports are dropped unless a single COR exists.
    d=d.drop_duplicates(['utc','raw']); dup=d.utc.duplicated(False)
    if dup.any():
        q=d[dup]; cor=q.raw.str.contains(r'\bCOR\b'); counts=q.loc[cor].groupby('utc').size(); good=q[cor & q.utc.map(counts).eq(1)]
        d=pd.concat([d[~dup],good]).sort_values('utc')
    return d.reset_index(drop=True)

def season(t): return t.year - (t.month<11).astype(int)

def build_features(d,start=None,end=None):
    """Half-hour UTC anchors; each bin is (anchor-30min,anchor], no future fill.
    Latest valid observation allowed <=180 min; at least four observed bins in past 24 h.
    """
    d=d.copy(); d['utc']=pd.to_datetime(d.utc,utc=True)
    if start is None: start=d.utc.min().floor('30min')
    if end is None: end=d.utc.max().ceil('30min')
    idx=pd.date_range(start,end,freq='30min',tz='UTC')
    d=d.sort_values('utc'); d['anchor']=d.utc.dt.ceil('30min')
    g=d.drop_duplicates('anchor',keep='last').set_index('anchor').reindex(idx)
    obs=g.utc.notna(); n=obs.astype('float32').rolling(48,min_periods=1).sum(); latest=g.utc.ffill(limit=6)
    age=(pd.Series(idx,index=idx)-latest).dt.total_seconds()/60
    a=g[FIELDS].astype('float32'); recent=a.ffill(limit=6)
    f={k:recent[k] for k in FIELDS}; f['age_min']=age; f['n24']=n; f['n6']=obs.astype(float).rolling(12,min_periods=1).sum()
    for k in ['vis','temp','dew','spread','rh','wind','u','v','qnh']:
        v=a[k]; cur=recent[k]
        for lag in [1,2,4,6,12,24,47]:
            # Lag 47 includes only reports inside the 24-hour lookback.
            old=v.shift(lag); f[f'{k}_lag{lag}']=old; f[f'{k}_delta{lag}']=cur-old
        for win in [6,12,24,48]:
            roll=v.rolling(win,min_periods=1); f[f'{k}_mean{win}']=roll.mean()
            if k in ('vis','spread','wind'): f[f'{k}_min{win}']=roll.min()
            if k=='vis': f[f'{k}_max{win}']=roll.max()
    for win in [6,12,48]:
        f[f'low_frac{win}']=a.vis.lt(1000).where(a.vis.notna()).rolling(win,min_periods=1).mean()
        f[f'fg_frac{win}']=a.fg.rolling(win,min_periods=1).mean()
    hour=idx.hour+idx.minute/60; day=idx.dayofyear
    f['hour_sin']=np.sin(2*np.pi*hour/24); f['hour_cos']=np.cos(2*np.pi*hour/24)
    f['day_sin']=np.sin(2*np.pi*day/365.25); f['day_cos']=np.cos(2*np.pi*day/365.25)
    f=pd.DataFrame(f,index=idx,dtype='float32')
    valid=(age<=MAX_AGE_MIN)&(n>=MIN_REPORTS)&recent.vis.notna()&idx.month.isin(WINTER)
    return f,valid,latest

def with_lead(f, leads):
    z=f.copy(); h=np.asarray(leads,dtype='float32')/60
    z['lead_hours']=h; target=z.index+pd.to_timedelta(h,unit='h'); hr=target.hour+target.minute/60
    z['target_hour_sin']=np.sin(2*np.pi*hr/24); z['target_hour_cos']=np.cos(2*np.pi*hr/24)
    z['target_day_sin']=np.sin(2*np.pi*target.dayofyear/365.25); z['target_day_cos']=np.cos(2*np.pi*target.dayofyear/365.25)
    return z.astype('float32')

def groups(pred,lead):
    return np.clip(np.searchsorted(LEAD_BOUNDS[1:],lead,side='left'),0,len(LEAD_BOUNDS)-2),np.clip(np.searchsorted(PRED_BOUNDS[1:],pred,side='right'),0,len(PRED_BOUNDS)-2)

def distribution(y,ts):
    y=np.asarray(y,float); y=y[np.isfinite(y)]
    if len(y)<MIN_CAL: return None
    q=np.quantile(y,[.1,.5,.9],method='inverted_cdf')
    return {'n':len(y),'q10':float(q[0]),'q50':float(q[1]),'q90':float(q[2]),'p':{str(t):float(np.mean(y<(50 if t==0 else t))) for t in ts}}

def fit_calibration(pred,lead,y,ts):
    b,c=groups(pred,lead); out={}
    for i in range(len(LEAD_BOUNDS)-1):
        out[f'{i}:all']=distribution(y[b==i],ts)
        for j in range(len(PRED_BOUNDS)-1): out[f'{i}:{j}']=distribution(y[(b==i)&(c==j)],ts)
    return out

def calibrate(pred,lead,cal,ts):
    b,c=groups(np.asarray(pred),np.asarray(lead)); rows=[]
    for i,j in zip(b,c):
        v=cal.get(f'{i}:{j}'); fallback=v is None
        if fallback: v=cal.get(f'{i}:all')
        if v is None: rows.append({'q10':np.nan,'q50':np.nan,'q90':np.nan,'cal_n':0,'cal_pool':'unsupported',**{f'p_below_{t}':np.nan for t in ts}})
        else: rows.append({'q10':v['q10'],'q50':v['q50'],'q90':v['q90'],'cal_n':v['n'],'cal_pool':'lead-only' if fallback else 'lead+prediction',**{f'p_below_{t}':v['p'][str(t)] for t in ts}})
    return pd.DataFrame(rows)

def predict(station,decoded,init,hours,model=None,meta=None):
    init=pd.Timestamp(init); init=init.tz_localize('UTC') if init.tzinfo is None else init.tz_convert('UTC')
    if init!=init.floor('30min'): raise ValueError('Initialization must be on a UTC half-hour boundary.')
    if init.month not in WINTER: raise ValueError('Model is trained only for November–March UTC.')
    if hours not in (12,24,48): raise ValueError('Unsupported duration.')
    decoded=decoded.copy(); decoded['utc']=pd.to_datetime(decoded.utc,utc=True)
    d=decoded[(decoded.utc>init-pd.Timedelta(hours=24))&(decoded.utc<=init)].copy()
    if d.empty: raise ValueError('No valid observations in the previous 24 hours.')
    f,valid,latest=build_features(d,init-pd.Timedelta(hours=24),init)
    if not valid.iloc[-1]: raise ValueError(f'Insufficient fresh data: {int(f.n24.iloc[-1])} observed half-hour bins; latest observation age {f.age_min.iloc[-1]:.0f} min. Need ≥{MIN_REPORTS} bins and age ≤{MAX_AGE_MIN} min.')
    if model is None: model=lgb.Booster(model_file=str(ROOT/'models'/f'{station}.txt'))
    if meta is None: meta=json.loads((ROOT/'models'/f'{station}.json').read_text())
    leads=np.array([h for h in LEADS if h<=hours*60]); x=with_lead(f.iloc[[-1]].iloc[np.zeros(len(leads),int)],leads)
    raw=np.clip(np.expm1(model.predict(x[meta['features']],num_threads=1)),0,10000)
    ts=thresholds(station); p=calibrate(raw,leads,meta['calibration'],ts)
    p.insert(0,'lead_minutes',leads); p.insert(1,'valid_utc',init+pd.to_timedelta(leads,unit='min')); p['raw_model_m']=raw
    p['test_n']=p.lead_minutes.map({int(k):v for k,v in meta['test_n'].items()}).fillna(0).astype(int)
    p['skill_status']=p.lead_minutes.map({int(k):v for k,v in meta['skill_status'].items()}).fillna('insufficient test')
    p['supported']=(p.test_n>=MIN_TEST)&p.q50.notna()&p.valid_utc.dt.month.isin(WINTER)
    p.loc[~p.supported,['q10','q50','q90','raw_model_m']+[f'p_below_{t}' for t in ts]]=np.nan
    obs=d.sort_values('utc').iloc[-1]; zero={'lead_minutes':0,'valid_utc':init,'q50':obs.vis,'q10':np.nan,'q90':np.nan,'raw_model_m':np.nan,'cal_n':0,'cal_pool':'observation','test_n':0,'skill_status':'observation','supported':True}
    p=pd.concat([pd.DataFrame([zero]),p],ignore_index=True); p.insert(0,'station',station); p['initialization_utc']=init
    quality={'latest_utc':obs.utc,'latest_age_min':(init-obs.utc).total_seconds()/60,'reports':len(d),'bins24':int(f.n24.iloc[-1]),'current_visibility_m':float(obs.vis),'current_code':obs.vis_code,'current_censor':obs.censor}
    return p,quality,d

def summary(p,station):
    f=p[(p.lead_minutes>0)&p.q50.notna()].reset_index(drop=True); events=[]
    if f.empty: return None,events
    lowest=f.loc[f.q50.idxmin()]
    # Contiguous forecast samples, never bridge missing/unsupported lead times.
    for cat,t in minima(station).items():
        q=p[p.lead_minutes>0].reset_index(drop=True); active=None
        initial=p.iloc[0].q50
        for _,r in q.iterrows():
            if pd.isna(r.q50):
                if active is not None: events.append((cat,t,active,None,'gap before recovery')); active=None
            elif r.q50<t and active is None: active=r.valid_utc
            elif r.q50>=t and active is not None: events.append((cat,t,active,r.valid_utc,'recovery at/above threshold')); active=None
        if active is not None: events.append((cat,t,active,None,'no recovery in displayed horizon'))
    return lowest,events
