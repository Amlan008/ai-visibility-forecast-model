"""Live observation access. No forecast or observation is invented on source failure."""
import io
import requests
import pandas as pd
from engine import decode_rows, HEADER
AWC='https://aviationweather.gov/api/data/metar'
IEM='https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py'
HEADERS={'User-Agent':'StationVisibilityResearch/1.0 (Streamlit aviation weather research application)'}

def timestamp(value):
    if isinstance(value,(int,float)) or (isinstance(value,str) and value.isdigit()): return pd.to_datetime(float(value),unit='s',utc=True)
    return pd.to_datetime(value,utc=True)

def awc_batch(stations):
    r=requests.get(AWC,params={'ids':','.join(stations),'format':'json','hours':25},headers=HEADERS,timeout=20)
    if r.status_code==204: return []
    r.raise_for_status(); rows=r.json()
    if not isinstance(rows,list): raise ValueError('Unexpected AWC response')
    # Avoid a potential server record cap truncating an all-station batch.
    if len(rows)>=400 and len(stations)>1:
        mid=len(stations)//2; return awc_batch(stations[:mid])+awc_batch(stations[mid:])
    return rows

def iem_station(station,init):
    start=init-pd.Timedelta(hours=24); end=init+pd.Timedelta(days=1)
    params={'network':'NP__ASOS' if station=='VNKT' else 'IN__ASOS','station':station,'data':'metar','year1':start.year,'month1':start.month,'day1':start.day,'year2':end.year,'month2':end.month,'day2':end.day,'tz':'Etc/UTC','format':'comma','missing':'M','trace':'T','direct':'yes','report_type':[3,4]}
    r=requests.get(IEM,params=params,headers=HEADERS,timeout=15); r.raise_for_status(); d=pd.read_csv(io.StringIO(r.text),comment='#'); return decode_rows(station,zip(pd.to_datetime(d.valid,utc=True),d.metar))

def fetch(stations,init,backup=True):
    raw={s:[] for s in stations}; errors={s:[] for s in stations}; out={}; sources={}
    for i in range(0,len(stations),3):
        batch=stations[i:i+3]
        try:
            for row in awc_batch(batch):
                s=row.get('icaoId'); t=row.get('obsTime')
                if s in raw and t is not None and row.get('rawOb'):
                    try: raw[s].append((timestamp(t),row['rawOb']))
                    except (ValueError,TypeError,OverflowError): pass
        except Exception as e:
            for s in batch: errors[s].append(f'AWC: {type(e).__name__}: {str(e)[:180]}')
    for s in stations:
        d=decode_rows(s,raw[s]); d=d[(pd.to_datetime(d.utc,utc=True)>init-pd.Timedelta(hours=24))&(pd.to_datetime(d.utc,utc=True)<=init)]; source='NOAA AWC'
        if backup and (len(d)<4 or (not d.empty and (init-d.utc.max()).total_seconds()>180*60)):
            try:
                q=iem_station(s,init); q=q[(pd.to_datetime(q.utc,utc=True)>init-pd.Timedelta(hours=24))&(pd.to_datetime(q.utc,utc=True)<=init)]
                if not q.empty:
                    # Prefer the fresher usable source; do not merge conflicting archive/live reports.
                    if d.empty or (q.utc.max()>=d.utc.max() and len(q)>=len(d)): d=q; source='IEM archive fallback'
            except Exception as e: errors[s].append(f'IEM: {type(e).__name__}: {str(e)[:180]}')
        out[s]=d; sources[s]=source
    return out,sources,errors

def manual_csv(data,stations):
    d=pd.read_csv(io.BytesIO(data)); required={'station','utc','metar'}
    if not required.issubset(d.columns): raise ValueError('CSV must contain station, utc, metar columns.')
    d['utc']=pd.to_datetime(d.utc,utc=True,errors='coerce'); d=d.dropna(subset=['utc','metar']); return {s:decode_rows(s,zip(d.loc[d.station==s,'utc'],d.loc[d.station==s,'metar'])) for s in stations}
