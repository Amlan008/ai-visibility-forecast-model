"""Presentation-only charts for AI Visibility Forecast Model; no model changes."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from config import STATIONS, minima, thresholds

# White at exactly zero; cool low probabilities, warm high probabilities.
PROB_SCALE = [[0, '#ffffff'], [.001, '#e4f0ff'], [.10, '#b4d6fb'],
              [.25, '#78b6e8'], [.50, '#f9dd75'], [.65, '#f2a34a'],
              [.80, '#c73834'], [1, '#790c32']]
LINE_COLORS = {'CAT-I':'#d97706', 'CAT-II':'#c2414f', 'CAT-III':'#8448a8', 'NO ILS':'#516b9c'}
EXTRA_COLORS = ['#0072B2','#009E73','#CC79A7','#56B4E9','#8c564b','#4e5d30','#6b66c9','#e76f51']
# Equal legend swatches for meaningful nonuniform visibility bins, not a linear metre scale.
VIS_BOUNDS = [50, 200, 500, 1000, 2000, 5000, 10000]
VIS_LABELS = ['<50 m','50–<200 m','200–<500 m','500–<1,000 m','1,000–<2,000 m','2,000–<5,000 m','5,000–<10,000 m','≥10,000 m (cap)']
VIS_COLORS = ['#680b35','#b31d42','#df5937','#f3a340','#f7df83','#9cddd2','#418fbc','#164d80']
GAP_COLOR = '#d0d3d8'

def utc_label(t):
    t=pd.Timestamp(t)
    if pd.isna(t): return 'Unavailable'
    return (t.tz_localize('UTC') if t.tzinfo is None else t.tz_convert('UTC')).strftime('%d %b %Y %H:%M UTC')

def lead_label(minutes):
    h,m=divmod(int(minutes),60)
    return f'T+{h:02d}:{m:02d}'

def threshold_label(s,t):
    if t==0: return '0000 / <50 m category'
    cats=', '.join(k for k,v in minima(s).items() if v==t)
    return f'{t} m'+(f' · {cats}' if cats else '')

def visibility_label(v):
    if not np.isfinite(v): return 'Unavailable'
    if v<50: return '<50 m (category/proxy)'
    if v>=10000: return '≥10,000 m (capped)'
    return f'{v:,.0f} m'

def probability_values(real,t):
    values=real[f'p_below_{t}'].to_numpy(dtype=float)*100
    if 'supported' in real: values=np.where(real.supported.to_numpy(dtype=bool),values,np.nan)
    return values

def forecast_rows(p):
    return p[p.lead_minutes>0].sort_values('lead_minutes')

def probability_lines(p,s,selected):
    real=forecast_rows(p)
    fig=go.Figure()
    custom=np.array([[utc_label(t),lead_label(h)] for t,h in zip(real.valid_utc,real.lead_minutes)],dtype=object)
    for i,t in enumerate(dict.fromkeys(selected)):
        if t not in thresholds(s): raise ValueError(f'Unknown threshold {t} for {s}')
        category=next((k for k,v in minima(s).items() if t==v),None)
        color=LINE_COLORS.get(category,EXTRA_COLORS[i%len(EXTRA_COLORS)])
        label=threshold_label(s,t)
        fig.add_trace(go.Scatter(x=real.valid_utc,y=probability_values(real,t),name=label,
            mode='lines+markers',line=dict(color=color,width=2.5 if category else 2),marker=dict(size=4),
            connectgaps=False,customdata=custom,hovertemplate=f'{label}<br>%{{customdata[0]}} · %{{customdata[1]}}<br>Probability: %{{y:.1f}}%<extra></extra>'))
    fig.update_layout(height=385,xaxis_title='Valid time (UTC)',yaxis_title='Probability (%)',
        yaxis=dict(range=[0,100],dtick=10,ticksuffix='%'),hovermode='x unified',
        legend=dict(orientation='h',y=-.24),margin=dict(t=12,b=100))
    fig.update_xaxes(tickformat='%d %b<br>%H:%MZ')
    return fig

def probability_heatmap(p,s,selected=None,annotate=False):
    real=forecast_rows(p)
    ts=sorted(set(thresholds(s) if selected is None else selected))
    if not ts or any(t not in thresholds(s) for t in ts): raise ValueError('Invalid heatmap thresholds')
    lab=[threshold_label(s,t) for t in ts]
    z=np.array([probability_values(real,t) for t in ts])
    custom=np.empty((len(ts),len(real),2),dtype=object)
    custom[:,:,0]=[utc_label(t) for t in real.valid_utc]
    custom[:,:,1]=[lead_label(h) for h in real.lead_minutes]
    heat=go.Figure(go.Heatmap(x=real.valid_utc,y=lab,z=z,zmin=0,zmax=100,
        colorscale=PROB_SCALE,colorbar=dict(title='Probability',tickvals=[0,10,25,50,75,100],ticksuffix='%'),
        customdata=custom,hovertemplate='<b>%{y}</b><br>%{customdata[0]} · %{customdata[1]}<br>Probability below threshold: %{z:.1f}%<extra></extra>',
        hoverongaps=False,xgap=1,ygap=1,zsmooth=False))
    # Two text traces give annotations appropriate contrast against their respective backgrounds.
    if annotate:
        def fmt(v):
            if 0<v<1: return '<1'
            if 99<v<100: return '>99'
            return str(int(round(v)))
        for dark in (False,True):
            ij=[(i,j) for i in range(len(ts)) for j in range(len(real)) if np.isfinite(z[i,j]) and (z[i,j]>=75)==dark]
            if ij:
                heat.add_trace(go.Scatter(x=[real.valid_utc.iloc[j] for i,j in ij],y=[lab[i] for i,j in ij],
                    mode='text',text=[fmt(z[i,j]) for i,j in ij],textfont=dict(size=10,color='white' if dark else '#172536'),
                    hoverinfo='skip',showlegend=False))
    heat.update_layout(height=max(280,125+len(ts)*26),xaxis_title='Valid time (UTC)',
        yaxis=dict(type='category',categoryorder='array',categoryarray=lab,tickmode='array',tickvals=lab,
            ticktext=[f'<b>{l}</b>' if t in minima(s).values() else l for t,l in zip(ts,lab)]),
        plot_bgcolor=GAP_COLOR,margin=dict(t=12,l=12,r=12,b=55))
    heat.update_xaxes(tickformat='%d %b<br>%H:%MZ',showgrid=False)
    heat.update_yaxes(showgrid=False)
    return heat

def discrete_scale(colors):
    n=len(colors)
    return [[edge,color] for i,color in enumerate(colors) for edge in (i/n,(i+1)/n)]

def all_station_heatmap(combined,results,common):
    """Plot actual forecast values as discrete visibility bands, with exact values in hover."""
    data=combined.copy()
    data['valid_utc']=pd.to_datetime(data.valid_utc,utc=True)
    if 'supported' in data: data.loc[~data.supported,'q50']=np.nan
    col='valid_utc' if common else 'lead_minutes'
    matrix=data.pivot(index='station',columns=col,values='q50').reindex(list(results)).sort_index(axis=1)
    raw=matrix.to_numpy(dtype=float)
    bands=np.where(np.isfinite(raw),np.searchsorted(VIS_BOUNDS,raw,side='right'),np.nan)
    custom=np.full((*raw.shape,5),'',dtype=object)
    for i,s in enumerate(matrix.index):
        init=pd.Timestamp(results[s][4]); station_data=data[data.station==s].set_index(col)
        for j,k in enumerate(matrix.columns):
            if k not in station_data.index: continue
            row=station_data.loc[k]
            h=int(row.lead_minutes if common else k)
            kind='Latest observation at initialization' if h==0 else 'Forecast median'
            if h==0 and 'latest_utc' in results[s][1]: kind+=' · observed '+utc_label(results[s][1]['latest_utc'])
            custom[i,j]=[f'{s} — {STATIONS[s][0]}',utc_label(row.valid_utc if not common else k),lead_label(h),visibility_label(raw[i,j]),kind]
    x=matrix.columns if common else matrix.columns.to_numpy(dtype=float)/60
    fig=go.Figure(go.Heatmap(x=x,y=matrix.index,z=bands,zmin=-.5,zmax=len(VIS_COLORS)-.5,
        colorscale=discrete_scale(VIS_COLORS),colorbar=dict(title='Visibility band',tickmode='array',tickvals=list(range(len(VIS_COLORS))),ticktext=VIS_LABELS,len=.92),
        customdata=custom,hovertemplate='<b>%{customdata[0]}</b><br>Valid: %{customdata[1]}<br>Lead: %{customdata[2]}<br>%{customdata[4]}: <b>%{customdata[3]}</b><extra></extra>',
        hoverongaps=False,xgap=1,ygap=1,zsmooth=False))
    fig.update_layout(height=max(480,130+26*len(matrix.index)),xaxis_title='Valid time (UTC)' if common else 'Forecast lead (hours; replay initializations differ)',
        yaxis=dict(title='Station',type='category',categoryorder='array',categoryarray=list(matrix.index),autorange='reversed',showgrid=False),
        plot_bgcolor=GAP_COLOR,margin=dict(t=12,b=55,l=12,r=12))
    fig.update_xaxes(showgrid=False,**({'tickformat':'%d %b<br>%H:%MZ'} if common else {'ticksuffix':' h'}))
    return fig
