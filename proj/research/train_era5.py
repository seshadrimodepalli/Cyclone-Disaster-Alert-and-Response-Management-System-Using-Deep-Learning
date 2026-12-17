# STEP 3: train/evaluate with best-track history (+ ERA5 features if era5_features.csv exists). Split by CYCLONE (GroupKFold): no storm in both train and test.
# Output: results_era5/accuracy_report.csv with MAE/RMSE (km, lat, lon), mean/median/max Haversine error per lead, vs persistence and climatology baselines.
# Run:  python train_era5.py            (add --noera5 to run best-track only, for an A/B comparison)
import sys, os, numpy as np, pandas as pd
from feats_lib import build2, D, HORIZONS
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
def hav(la1,lo1,la2,lo2):
    p=np.pi/180; a=np.sin((la2-la1)*p/2)**2+np.cos(la1*p)*np.cos(la2*p)*np.sin((lo2-lo1)*p/2)**2
    return 2*6371.0088*np.arcsin(np.sqrt(a))
T=build2()
# attach the observation time (sid, row index) -> t, used to join ERA5 on timestamp
tmap={(sid,i):t for sid,g in D.groupby('sid') for i,t in enumerate(g.t)}
T['t']=[tmap[(s,i)] for s,i in zip(T.sid,T.ni)]
F=[c for c in T.columns if c not in('H','sid','year','tlat','tlon','ni','t')]
use_era5=os.path.exists('era5_features.csv') and '--noera5' not in sys.argv
if use_era5:
    E=pd.read_csv('era5_features.csv',parse_dates=['t']); n0=len(T)
    T=T.merge(E,on=['sid','t'],how='left'); EF=[c for c in E.columns if c not in('sid','t')]
    T['era5_ok']=T[EF].notna().all(axis=1); print('ERA5 matched on',T.era5_ok.mean().round(3),'of samples; unmatched rows dropped (not imputed)')
    assert len(T)==n0, 'duplicate join -> temporal misalignment'; T=T[T.era5_ok].reset_index(drop=True); F+=EF
    # derived: steering flow in the storm-relative frame
    T['steer_spd']=np.hypot(T.steer_u,T.steer_v); T['steer_dir_sin']=T.steer_u/(T.steer_spd+1e-6); T['steer_dir_cos']=T.steer_v/(T.steer_spd+1e-6); F+=['steer_spd','steer_dir_sin','steer_dir_cos']
assert not T.duplicated(['sid','H','ni']).any(), 'duplicate samples'
# climatology baseline: mean displacement of training storms in the same 5x5 degree cell and month (storm-independent)
def climo(tr,te,H):
    k=lambda d:(np.floor(d.lat/5).astype(int).astype(str)+'_'+np.floor(d.lon/5).astype(int).astype(str)+'_'+((d.t.dt.month%12)//3).astype(str))
    g=tr.assign(k=k(tr)).groupby('k')[['tlat','tlon']].mean(); kk=k(te)
    return g.reindex(kk).fillna(tr[['tlat','tlon']].mean()).values
rows=[]; detail=[]
for H in (HORIZONS if not os.environ.get('HZ') else [int(h) for h in os.environ['HZ'].split(',')]):
    S=T[T.H==H].reset_index(drop=True); X=S[F].values; Y=S[['tlat','tlon']].values; hp=S.has6.values==1
    pers=np.c_[S.dlat6*H/6,S.dlon6*H/6]*hp[:,None]; P={k:np.zeros_like(Y) for k in('ridge','ExtraTrees','HistGB','climatology')}
    for tr,te in GroupKFold(5).split(X,Y,S.sid):
        r=make_pipeline(StandardScaler(),Ridge(3.0)).fit(X[tr],Y[tr]); P['ridge'][te]=r.predict(X[te])
        e=ExtraTreesRegressor(300,min_samples_leaf=3,max_features=0.7,n_jobs=-1,random_state=0).fit(X[tr],(Y-pers)[tr]); P['ExtraTrees'][te]=e.predict(X[te])+pers[te]
        for j in range(2):
            h=HistGradientBoostingRegressor(max_iter=250,learning_rate=0.05,max_leaf_nodes=15,min_samples_leaf=20,l2_regularization=1.0,random_state=0).fit(X[tr],(Y-pers)[tr,j]); P['HistGB'][te,j]=h.predict(X[te])+pers[te,j]
        P['climatology'][te]=climo(S.iloc[tr],S.iloc[te],H)
    P['ensemble']=(P['ridge']+P['ExtraTrees']+P['HistGB'])/3; P['persistence']=pers
    for n,p in P.items():
        m=hp if n!='climatology' else np.ones(len(S),bool)
        km_=hav(S.lat.values+Y[:,0],S.lon.values+Y[:,1],S.lat.values+p[:,0],S.lon.values+p[:,1])
        d=p-Y
        rows.append(dict(lead_h=H,model=n,n=int(m.sum()),mean_km=km_[m].mean(),median_km=np.median(km_[m]),max_km=km_[m].max(),
            rmse_km=np.sqrt((km_[m]**2).mean()),mae_lat_deg=np.abs(d[m,0]).mean(),mae_lon_deg=np.abs(d[m,1]).mean(),rmse_lat_deg=np.sqrt((d[m,0]**2).mean()),rmse_lon_deg=np.sqrt((d[m,1]**2).mean()),era5=use_era5))
R=pd.DataFrame(rows).round(2); os.makedirs('results_era5',exist_ok=True)
R.to_csv('results_era5/accuracy_report_%s.csv'%('era5' if use_era5 else 'besttrack_only'),index=False)
print(R.pivot(index='lead_h',columns='model',values='mean_km').round(1).to_string())
