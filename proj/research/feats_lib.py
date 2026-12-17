import sys, math, numpy as np, pandas as pd
sys.path.insert(0,'../src')
from dataset import load_D, km, HORIZONS
D=load_D()
LAGS=[6,12,18,24]
def build2():
    rows=[]
    for sid,g in D.groupby('sid'):
        hs=g.h.values; la=g.lat.values; lo=g.lon.values; w=g.wind.values; dp=g.dp.values; mo=g.t.dt.month.values; jp=g.jump.values
        yr=g.year.values
        def find(h,i):
            k=np.abs(hs-h).argmin(); return k if abs(hs[k]-h)<=1 and k!=i else None
        for i in range(len(g)):
            f={'lat':la[i],'lon':lo[i],'wind':w[i],'dp':dp[i],'sm':math.sin(2*math.pi*mo[i]/12),'cm':math.cos(2*math.pi*mo[i]/12),'ni':i}
            for L in LAGS:
                k=find(hs[i]-L,i)
                if k is None: f.update({f'dlat{L}':0,f'dlon{L}':0,f'has{L}':0,f'dw{L}':0,f'dd{L}':0})
                else: f.update({f'dlat{L}':la[i]-la[k],f'dlon{L}':lo[i]-lo[k],f'has{L}':1,f'dw{L}':w[i]-w[k],f'dd{L}':dp[i]-dp[k]})
            f['spd6']=math.hypot(f['dlat6'],f['dlon6']*math.cos(math.radians(la[i])))*111.19/6
            f['hsin']=f['dlon6']/(math.hypot(f['dlat6'],f['dlon6'])+1e-6); f['hcos']=f['dlat6']/(math.hypot(f['dlat6'],f['dlon6'])+1e-6)
            f['ageh']=hs[i]-hs[0]
            for H in HORIZONS:
                k=find(hs[i]+H,i)
                if k is None or jp[i] or jp[k]: continue
                r=dict(f); r.update(H=H,sid=sid,year=yr[i],tlat=la[k]-la[i],tlon=lo[k]-lo[i]); rows.append(r)
    return pd.DataFrame(rows)
