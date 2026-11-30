import json
from pathlib import Path
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import streamlit as st
import lightgbm as lgb
from config import *
from engine import ROOT,predict,summary,decode_rows
from live import fetch,manual_csv
from charts import probability_lines, probability_heatmap, all_station_heatmap, threshold_label
st.set_page_config(page_title='AI Visibility Forecast Model',page_icon='🌫️',layout='wide')
APP_VERSION = '1.1.1'
st.title('AI Visibility Forecast Model')
st.caption(f'Version {APP_VERSION} · Updated probability charts and all-station heatmap')
with st.expander('Installation details (version check)'):
    st.code(f"Version: {APP_VERSION}\nApplication: {Path(__file__).resolve()}\nChart module: {Path(__file__).resolve().with_name('charts.py')}\nWorking directory: {Path.cwd()}", language='text')
st.caption('Independent airport models · UTC / Zulu · November–March · Research decision support')
st.warning('Experimental prevailing-visibility guidance, not an official TAF or RVR forecast. Supplied minima are screening thresholds only. Do not use this application for landing authorization or dispatch decisions.')

def stamp(t): return '—' if pd.isna(t) else pd.Timestamp(t).strftime('%d %b %Y %H:%MZ')
def vis(v):
    if pd.isna(v): return 'Unavailable'
    if v>=10000: return '≥10,000 m (capped)'
    if v<50: return '<50 m (category/proxy)'
    return f'{v:,.0f} m'
@st.cache_resource(show_spinner=False)
def model_for(s):
    return lgb.Booster(model_file=str(ROOT/'models'/f'{s}.txt')),json.loads((ROOT/'models'/f'{s}.json').read_text())
@st.cache_data(ttl=180,show_spinner=False)
def observations(stations,init,backup): return fetch(list(stations),init,backup)
@st.cache_data(show_spinner=False)
def metrics(s):
    return pd.read_csv(ROOT/'verification'/f'{s}_lead.csv'),pd.read_csv(ROOT/'verification'/f'{s}_threshold.csv')
def get_replay(s):
    payload=json.loads((ROOT/'tests'/f'{s}_replay.json').read_text()); return pd.Timestamp(payload['init']),decode_rows(s,payload['reports'])
def csv_download(df,label,name,key): st.download_button(label,df.to_csv(index=False).encode('utf-8'),name,'text/csv',key=key)
def event_table(p,s):
    lo,ev=summary(p,s); return lo,pd.DataFrame([{'Threshold':cat,'Metres':t,'First sampled below UTC':stamp(a),'First sampled recovery UTC':stamp(b),'Note':note} for cat,t,a,b,note in ev])

def station_view(s,res):
    p,q,d,source,init=res; lo,ev=event_table(p,s); real=p[p.lead_minutes>0]; unsupported=int((~real.supported).sum()); no_skill=int((real.supported&(real.skill_status!='beats both MAE baselines')).sum()); fallback=int((real.supported&(real.cal_pool=='lead-only')).sum())
    st.subheader(f'{s} — {STATIONS[s][0]}'); st.caption(f'Initialization {stamp(init)} · Source: {source} · Last observation {stamp(q["latest_utc"])} ({q["latest_age_min"]:.0f} min old)')
    a,b,c,e=st.columns(4); a.metric('Latest visibility',vis(q['current_visibility_m'])); b.metric('Lowest forecast median',vis(lo.q50) if lo is not None else 'Unavailable'); c.metric('Time of lowest',stamp(lo.valid_utc) if lo is not None else '—'); e.metric('Input coverage',f'{q["bins24"]}/48 bins')
    if q['bins24']<36: st.warning('Sparse 24-hour input history. Missingness-aware model; reliability may be poor.')
    if unsupported or no_skill or fallback: st.warning(f'{unsupported} unsupported lead(s), {no_skill} supported lead(s) did not beat both MAE baselines, {fallback} lead(s) use pooled calibration. See verification. Counts refer to the selected horizon.')
    fig=go.Figure(); fig.add_trace(go.Scatter(x=d.utc,y=d.vis,mode='lines+markers',name='Observed visibility (proxy)',line=dict(color='#737b86'),connectgaps=False,customdata=d.vis_code,hovertemplate='%{x|%d %b %H:%M}Z<br>%{y:.0f} m<br>Code %{customdata}<extra></extra>'))
    fig.add_trace(go.Scatter(x=p.valid_utc,y=p.q90,mode='lines',line=dict(width=0),showlegend=False,hoverinfo='skip',connectgaps=False)); fig.add_trace(go.Scatter(x=p.valid_utc,y=p.q10,mode='lines',line=dict(width=0),fill='tonexty',fillcolor='rgba(65,133,202,.17)',name='Empirical P10–P90',connectgaps=False)); fig.add_trace(go.Scatter(x=p.valid_utc,y=p.q50,mode='lines+markers',name='Forecast median / T+0 observation',line=dict(color='#1565c0'),connectgaps=False))
    for (cat,t),color in zip(minima(s).items(),['#d97706','#c2414f','#8448a8','#516b9c']): fig.add_hline(y=t,line_dash='dash',line_color=color,annotation_text=f'{cat} {t} m',annotation_position='top left')
    fig.add_shape(type='line',x0=init,x1=init,y0=0,y1=1,yref='paper',line=dict(color='#555',dash='dot')); fig.update_layout(height=440,xaxis_title='Valid time (UTC)',yaxis_title='Prevailing visibility (m, capped at 10 km)',hovermode='x unified',legend=dict(orientation='h',y=1.12),margin=dict(t=40)); st.plotly_chart(fig,use_container_width=True,key=f'{s}_vis')
    st.markdown('#### Forecast summary')
    if lo is None: st.info('No supported forecast leads are available.')
    else:
        st.write(f'Lowest median visibility: **{vis(lo.q50)} at {stamp(lo.valid_utc)}** (among supported forecast times). Empirical P10–P90: {vis(lo.q10)} to {vis(lo.q90)}. Latest observation: {vis(q["current_visibility_m"])} at {stamp(q["latest_utc"])}.')
        later=real[(real.valid_utc>lo.valid_utc)&real.q50.notna()]
        if not later.empty:
            peak=later.loc[later.q50.idxmax()]
            if peak.q50>lo.q50: st.write(f'Following the forecast minimum, the median improves to {vis(peak.q50)} by {stamp(peak.valid_utc)} (highest subsequent supported value).')
        if len(ev): st.dataframe(ev,hide_index=True,use_container_width=True)
        else: st.write('No supported median forecast point falls below the supplied minima. This does not rule out threshold breaches, particularly at unsupported times.')
        st.caption('Crossings are sampled times, not exact onset/recovery times; gaps are not bridged. P10/P90 are empirical marginal quantiles, not a trajectory confidence band.')
    st.markdown('#### Multi-threshold probability forecast')
    ts=thresholds(s)
    selected=st.multiselect('Visibility thresholds for line chart',options=ts,default=[minima(s)['CAT-I']],format_func=lambda t:threshold_label(s,t),key=f'{s}_line_thresholds')
    if selected:
        st.plotly_chart(probability_lines(p,s,selected),use_container_width=True,key=f'{s}_prob_lines')
    else:
        st.info('Select one or more thresholds to display the probability curves.')
    st.caption('Probability of prevailing visibility strictly below each selected threshold. Original calibrated values are plotted without smoothing; unsupported times are gaps.')
    st.markdown('#### Probability of visibility strictly below threshold')
    controls=st.columns([2,1])
    view=controls[0].radio('Heatmap thresholds',['All thresholds','Key thresholds','Line chart selection'],horizontal=True,key=f'{s}_heat_view')
    annotate=controls[1].checkbox('Show cell percentages',value=len(real)<=24,key=f'{s}_heat_numbers')
    heat_ts=ts if view=='All thresholds' else sorted(set([50,1000,1500,2000])|set(minima(s).values())) if view=='Key thresholds' else selected
    if heat_ts:
        st.plotly_chart(probability_heatmap(p,s,heat_ts,annotate),use_container_width=True,key=f'{s}_heat')
    else:
        st.info('Select thresholds in the line chart or choose another heatmap view.')
    st.caption('White = exactly 0%; blue = low probability, amber = intermediate, red = high. Grey = unavailable. Station minima are bold. Cell labels are rounded percentages; hover for one decimal place. 0000 is the below-50-m category, not literal zero visibility; the 50 m row is equivalent. Finite empirical samples can produce 0% or 100%, not certainty. Repeated blocks can reflect grouped calibration, not a plotting error.')
    st.markdown('#### Forecast data'); cols=['valid_utc','lead_minutes','q50','q10','q90','cal_n','cal_pool','test_n','skill_status','supported']; st.dataframe(p[cols],hide_index=True,use_container_width=True); csv_download(p,'Download complete forecast CSV',f'{s}_forecast.csv',f'{s}_download')
    with st.expander('Input METARs and observations'):
        st.dataframe(d[['utc','vis_code','vis','temp','dew','wind','qnh','raw']],hide_index=True,use_container_width=True); csv_download(d,'Download decoded observations',f'{s}_observations.csv',f'{s}_obs_download')

f_tab,v_tab,about=st.tabs(['Forecast','Model verification','Method and limitations'])
with f_tab:
    col1,col2,col3=st.columns([2,1,2]); choice=col1.selectbox('Station',['ALL']+list(STATIONS),index=1,format_func=lambda s:'All 17 stations' if s=='ALL' else f'{s} · {STATIONS[s][0]}'); hours=col2.radio('Horizon (hours)',[12,24,48],horizontal=True); mode=col3.selectbox('Observation source',['Live automatic','Historical replay (test data)','Manual CSV (UTC)'])
    sel=list(STATIONS) if choice=='ALL' else [choice]; backup=False; upload=None
    if mode=='Live automatic': backup=st.checkbox('Allow IEM archive backup for missing/stale AWC observations',value=True)
    if mode=='Manual CSV (UTC)':
        upload=st.file_uploader('CSV with station, utc, metar columns',type='csv'); init_text=st.text_input('Initialization UTC (YYYY-MM-DD HH:MM)',value=pd.Timestamp.now(tz='UTC').floor('30min').strftime('%Y-%m-%d %H:%M'))
    if mode.startswith('Historical'): st.info('Historical replay uses held-out archived observations. It is not current weather. Replay initializations may differ by station.')
    if st.button('Run visibility forecast',type='primary',use_container_width=True):
        results={}; failures={}; init=pd.Timestamp.now(tz='UTC').floor('30min')
        with st.spinner('Retrieving observations and running station models…'):
            data={}; sources={}; errors={}
            try:
                if mode=='Live automatic':
                    if init.month not in WINTER: raise ValueError('Live forecasts are disabled outside November–March UTC; use historical replay.')
                    data,sources,errors=observations(tuple(sel),init,backup)
                elif mode=='Manual CSV (UTC)':
                    if upload is None: raise ValueError('Upload a CSV first.')
                    init=pd.Timestamp(init_text); init=init.tz_localize('UTC') if init.tzinfo is None else init.tz_convert('UTC'); data=manual_csv(upload.getvalue(),sel); sources={s:'Manual historical/current input' for s in sel}
                for s in sel:
                    try:
                        if mode.startswith('Historical'): t,d=get_replay(s); source='Historical replay (not live)'
                        else: t,d,source=init,data[s],sources[s]
                        m,meta=model_for(s); p,q,d=predict(s,d,t,hours,m,meta); results[s]=(p,q,d,source,t)
                    except Exception as e: failures[s]=str(e)+' '+ '; '.join(errors.get(s,[]))
            except Exception as e: failures['Request']=str(e)
        st.session_state['run']={'results':results,'failures':failures,'selection':choice,'hours':hours,'mode':mode}
    run=st.session_state.get('run')
    if run:
        results=run['results']; st.caption(f'Last run: {run["selection"]} · {run["hours"]} hours · {run["mode"]}')
        if run['failures']:
            with st.expander(f'{len(run["failures"])} station/request issue(s)',expanded=True):
                for s,msg in run['failures'].items(): st.write(f'**{s}** — {msg}')
        if results and run['selection']=='ALL':
            rows=[]; frames=[]
            for s,(p,q,d,source,t) in results.items():
                lo,ev=summary(p,s); real=p[p.lead_minutes>0]; m=minima(s)['CAT-I']; below=real[real.q50<m]; above=real[(real.q50>=m)&(real.lead_minutes>(below.lead_minutes.iloc[0] if len(below) else 99999))]; prob=real[f'p_below_{m}'].max(); rows.append({'Station':s,'Initialization UTC':stamp(t),'Latest observation UTC':stamp(q['latest_utc']),'Lowest median':vis(lo.q50) if lo is not None else 'Unavailable','Time of lowest UTC':stamp(lo.valid_utc) if lo is not None else '—','CAT-I (m)':m,'First sampled below UTC':stamp(below.valid_utc.iloc[0]) if len(below) else '—','First sampled CAT-I recovery UTC':stamp(next((b for cat,_,a,b,note in ev if cat=='CAT-I' and b is not None),None)), 'Peak marginal P below CAT-I':f'{prob*100:.1f}%' if pd.notna(prob) else '—','Supported leads':int(real.supported.sum()),'Input bins':q['bins24']}); frames.append(p)
            st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True); combined=pd.concat(frames,ignore_index=True); csv_download(combined,'Download all station forecasts','all_stations_forecast.csv','all_download')
            common=len({str(v[4]) for v in results.values()})==1
            st.markdown('#### All-station visibility forecast')
            st.plotly_chart(all_station_heatmap(combined,results,common),use_container_width=True,key='all_heat')
            st.caption('Contrasting visibility bands (metres); grey = unavailable. Hover for airport, exact UTC timestamp, forecast lead and visibility. T+0 is the latest observation; positive leads are forecast medians. Replay stations may have different initialization dates. Bands are not landing authorization categories.')
            detail=st.selectbox('Inspect individual station',list(results)); station_view(detail,results[detail])
        elif results:
            s=next(iter(results)); station_view(s,results[s])
    else: st.info('Choose an airport and horizon, then run. Historical replay can be used to test the system without external API access.')
with v_tab:
    s=st.selectbox('Verification station',list(STATIONS),format_func=lambda s:f'{s} · {STATIONS[s][0]}',key='verify_station')
    try:
        _,meta=model_for(s); m,t=metrics(s); st.caption(f'Training {meta["train_seasons"]} · Calibration {meta["cal_seasons"]} · Test {meta["test_seasons"]} · UTC'); a,b,c=st.columns(3); a.metric('Train pairs',f'{meta["train_pairs"]:,}'); b.metric('Calibration pairs',f'{meta["cal_pairs"]:,}'); c.metric('Test pairs',f'{meta["test_pairs"]:,}'); fig=go.Figure()
        for name,col in [('Calibrated median','mae_m'),('Persistence','persistence_mae_m'),('UTC climatology','climatology_mae_m'),('Raw LightGBM','raw_model_mae_m')]: fig.add_trace(go.Scatter(x=m.lead_minutes/60,y=m[col],name=name,mode='lines'))
        fig.update_layout(xaxis_title='Lead hours',yaxis_title='MAE (m; capped visibility proxy)',height=400); st.plotly_chart(fig,use_container_width=True); st.dataframe(m,hide_index=True,use_container_width=True); cut=st.selectbox('Threshold (metres; 0 = below 50 m)',thresholds(s)); tt=t[t.threshold_m==cut]; st.dataframe(tt,hide_index=True,use_container_width=True); csv_download(m,'Download lead-time verification',f'{s}_lead_metrics.csv','lead_download'); csv_download(t,'Download all threshold verification',f'{s}_threshold_metrics.csv','threshold_download'); st.caption('Pairs overlap and are not independent events. A lower MAE is not proof of low-visibility event skill. Inspect event counts, CSI, Brier score and calibration support.')
    except Exception as e: st.error(f'Verification unavailable: {e}')
with about:
    st.markdown('''**Method:** One independent LightGBM model per airport. Direct lead-aware regression with historical conditional empirical calibration. Inputs are the previous 24 hours of raw METAR/SPECI, decoded using the same pipeline used in training. UTC half-hour grid; no future interpolation. Minimum four observed half-hour bins and most recent report age ≤180 minutes. Training is restricted to November–March, 2010–March 2026. Targets match observations within ±10 minutes.\n\n**Time resolution:** T+0 observation, +30 minutes to +12 hours every 30 minutes, +13 to +48 hours hourly. T+0 is the latest observation at or before initialization, not a new measurement. Live initialization is the most recent completed UTC half-hour.\n\n**Limitations:** Surface observations cannot anticipate all future synoptic changes; long horizons are experimental. Quantiles/probabilities are empirical, grouped by lead and model prediction; sparse groups fall back to lead-only calibration. Unsupported leads (fewer than 30 test pairs, missing calibration, or outside winter UTC) are withheld. 9999/CAVOK represent ≥10 km, 0000 represents <50 m; numerical proxy 25 m, 10 km cap. No runway RVR model. Station minima are user-supplied, unverified screening values. Source archives can contain delayed/corrected/reconstructed reports. Independent test seasons are held out, but sample pairs overlap and observation availability biases verification. No NWP input.\n\n**Sources:** Iowa Environmental Mesonet historical archive; NOAA Aviation Weather Center live METAR API, IEM backup. No operational certification.''')
