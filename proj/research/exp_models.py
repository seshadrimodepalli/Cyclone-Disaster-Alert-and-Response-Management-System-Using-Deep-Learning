# Model comparison on best-track features only (no ERA5 available offline). Grouped CV by cyclone (no storm in both train and test).
import sys, time, numpy as np, pandas as pd, math
sys.path.insert(0,'../src')
from dataset import load_D, km, HORIZONS
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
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
T=build2(); print(len(T),'samples',T.sid.nunique(),'storms')
F=[c for c in T.columns if c not in('H','sid','year','tlat','tlon','ni')]
def models():
    return {'ridge':make_pipeline(StandardScaler(),Ridge(3.0)),
     'RF':RandomForestRegressor(200,min_samples_leaf=5,max_features=0.5,n_jobs=-1,random_state=0),
     'ExtraTrees':ExtraTreesRegressor(300,min_samples_leaf=3,max_features=0.7,n_jobs=-1,random_state=0),
     'HistGB':'hgb','MLP':make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(64,32),alpha=1e-2,max_iter=400,early_stopping=True,random_state=0))}
out=[]
for H in HORIZONS:
    S=T[T.H==H].reset_index(drop=True); X=S[F].values; Y=S[['tlat','tlon']].values; gr=S.sid.values
    hp=S.has6.values==1
    pers=np.c_[S.dlat6*H/6,S.dlon6*H/6]*hp[:,None]
    res={}
    P={n:np.zeros_like(Y) for n in models()}
    for tr,te in GroupKFold(5).split(X,Y,gr):
        for n,m in models().items():
            # target = displacement minus persistence (residual learning) for trees; direct for ridge/MLP
            base=pers if n in('RF','ExtraTrees','HistGB') else 0*pers
            if m=='hgb':
                for j in range(2):
                    h=HistGradientBoostingRegressor(max_iter=250,learning_rate=0.05,max_leaf_nodes=15,min_samples_leaf=20,l2_regularization=1.0,random_state=0).fit(X[tr],(Y-base)[tr,j])
                    P[n][te,j]=h.predict(X[te])+base[te,j]
            else:
                m.fit(X[tr],(Y-base)[tr]); P[n][te]=m.predict(X[te])+base[te]
    P['ensemble(ET+HGB+ridge)']=(P['ExtraTrees']+P['HistGB']+P['ridge'])/3
    P['persistence']=pers
    for n,p in P.items():
        e=km(0,0,p[:,0]-Y[:,0],p[:,1]-Y[:,1]); out.append((H,n,e[hp].mean(),np.median(e[hp])))
    print(H,{n:round(v,1) for h,n,v,_ in out if h==H},flush=True)
pd.DataFrame(out,columns=['H','model','mean_km','median_km']).to_csv('model_comparison_cv.csv',index=False)
