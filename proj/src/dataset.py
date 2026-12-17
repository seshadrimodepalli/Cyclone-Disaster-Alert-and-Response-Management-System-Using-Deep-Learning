# Shared dataset builder: model rows + multi-horizon (6..48 h, every 6 h) targets. Used by research and by prep.py.
import math
import numpy as np, pandas as pd
from prep_common import load_all, AMBIENT
HORIZONS=[6,12,18,24,30,36,42,48]
def load_D():
    A=load_all()
    D=A[A.wind.notna()&A.region_ok&~A.tflag].copy()
    D['year']=D.sheet; D['dp_rec']=D.dp.where(D.dp>0)
    est=(D.wind.clip(lower=15)/6.7)**(1/0.644)
    D['de']=D.dp_rec.isna().astype(int); D['dp']=D.dp_rec.fillna(est).clip(upper=120)
    D['pe']=(~D.ecp.between(880,1020)).astype(int); D['p']=D.ecp.where(D.pe==0,AMBIENT-D.dp)
    D=split_merged(D)
    return D.sort_values(['sid','h','xl_row']).reset_index(drop=True)
def split_merged(D):
    # A few serials hold TWO storms reporting at the same timestamps (e.g. 2011-8, 2022-14). Treating them as one track creates fake jumps
    # and duplicate (sid,t) rows. Split by time order + nearest previous position; the extra track gets sid+'b'.
    D=D.copy(); bad=D[D.duplicated(['sid','t'],keep=False)].sid.unique()
    for s in bad:
        g=D[D.sid==s].sort_values('xl_row'); trk=[]; lab={}
        for r in g.itertuples():
            c=[(km(r.lat,r.lon,T[-1].lat,T[-1].lon),i) for i,T in enumerate(trk) if T[-1].t<r.t]
            if c: i=min(c)[1]
            else: trk.append([]); i=len(trk)-1
            trk[i].append(r); lab[r.Index]=i
        for idx,i in lab.items():
            if i>0: D.at[idx,'sid']=s+'b'*i
        for s2 in [s]+[s+'b'*i for i in range(1,len(trk))]:
            m=D.sid==s2; D.loc[m,'h']=(D.loc[m,'t']-D.loc[m,'t'].min()).dt.total_seconds()/3600
        D.loc[D.sid.isin([s+'b'*i for i in range(len(trk))]),'jump']=False
    return D
def km(a,b,c,d): return 111.19*np.hypot(a-c,(b-d)*np.cos(np.radians((a+c)/2)))
def feats(r,p6,p12):
    a=2*math.pi*r.t.month/12
    f=[r.lat,r.lon,r.wind,r.dp,math.sin(a),math.cos(a)]
    f+= [r.lat-p6.lat,r.lon-p6.lon,1] if p6 is not None else [0,0,0]
    f+= [r.wind-p6.wind,r.dp-p6.dp] if p6 is not None else [0,0]
    f+= [r.lat-p12.lat,r.lon-p12.lon,1] if p12 is not None else [0,0,0]
    return f
FEATS=['lat','lon','wind_kt','dP','sin_m','cos_m','dlat6','dlon6','has6','dwind6','ddP6','dlat12','dlon12','has12']
def build(D,horizons=HORIZONS):
    X,Y,meta=[],[],[]
    for sid,g in D.groupby('sid'):
        hs=g.h.values; rows=list(g.itertuples())
        def find(h,tol=1.0,i0=None):
            k=np.abs(hs-h).argmin(); return k if abs(hs[k]-h)<=tol and k!=i0 else None
        for i,r in enumerate(rows):
            k6,k12=find(r.h-6,1,i),find(r.h-12,1,i)
            f=feats(r,rows[k6] if k6 is not None else None,rows[k12] if k12 is not None else None)
            for H in horizons:
                k=find(r.h+H,1,i)
                if k is None: continue
                n=rows[k]
                if r.jump or n.jump: continue
                X.append(f); Y.append([n.lat-r.lat,n.lon-r.lon,n.wind-r.wind,n.p-r.p,n.dp-r.dp]); meta.append((H,r.year,sid,r.h,i,k,r.sid))
    return np.array(X),np.array(Y),pd.DataFrame(meta,columns=['H','year','sid','h','i','k','sid2'])
