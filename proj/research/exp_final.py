import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from feats_lib import build2,D,HORIZONS
from sklearn.linear_model import Ridge;from sklearn.preprocessing import StandardScaler;from sklearn.pipeline import make_pipeline
from sklearn.ensemble import ExtraTreesRegressor;from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor
KM=111.19
def hav(a,b,c,d):
    a,b,c,d=map(np.radians,(a,b,c,d));return 2*6371.0088*np.arcsin(np.sqrt(np.sin((c-a)/2)**2+np.cos(a)*np.cos(c)*np.sin((d-b)/2)**2))
T=build2();T=T[T.has6==1].reset_index(drop=True);c=np.cos(np.radians(T.lat))
for L in(6,12,18,24):
    T[f'vy{L}']=T[f'dlat{L}']*KM*6/L;T[f'vx{L}']=T[f'dlon{L}']*KM*c*6/L   # km per 6 h, east/north
T['pvy']=(T.dlat12-T.dlat6)*KM*T.has12;T['pvx']=(T.dlon12-T.dlon6)*KM*c*T.has12   # motion in the previous 6 h
T['ay']=(T.vy6-T.pvy)*T.has12;T['ax']=(T.vx6-T.pvx)*T.has12;T['spd']=np.hypot(T.vx6,T.vy6)
base=[x for x in T.columns if x not in('H','sid','year','tlat','tlon','ni') and not x.startswith(('vy','vx','pv','ay','ax','spd'))]
new=['lat','lon','wind','dp','sm','cm','vy6','vx6','vy12','vx12','vy18','vx18','vy24','vx24','has6','has12','has18','has24','ay','ax','spd','hsin','hcos','dw6','dw12','dw24','dd6','ageh']
Yk=np.c_[T.tlat*KM,T.tlon*KM*c];P0=np.c_[T.vy6,T.vx6]*(T.H.values/6)[:,None];R=Yk-P0
Yd=T[['tlat','tlon']].values;P0d=T[['dlat6','dlon6']].values*(T.H.values/6)[:,None];Rd=Yd-P0d
def err(Rhat,H):  # Rhat: residual in km (north,east) -> haversine error
    la=T.lat.values[H]+(P0[H,0]+Rhat[:,0])/KM;lo=T.lon.values[H]+(P0[H,1]+Rhat[:,1])/(KM*c.values[H])
    return hav(la,lo,T.lat.values[H]+T.tlat.values[H],T.lon.values[H]+T.tlon.values[H])
def mk(n,a=10):
    return {'ridge':make_pipeline(StandardScaler(),Ridge(a)),'ET':ExtraTreesRegressor(150,min_samples_leaf=5,max_features=.7,random_state=0,n_jobs=-1),
    'XGB':XGBRegressor(n_estimators=250,learning_rate=.03,max_depth=3,min_child_weight=8,subsample=.8,colsample_bytree=.8,reg_lambda=5,n_jobs=4)}[n]
tr=(T.year<2022).values;te=~tr;grp=T.sid.values
rows=[];best={}
for H in HORIZONS:
    h=(T.H==H).values;a=np.where(tr&h)[0];b=np.where(te&h)[0]
    r={'H':H,'n_test':len(b),'storms':T.sid[b].nunique()}
    r['persistence']=err(np.zeros((len(b),2)),b).mean()
    m=mk('ridge');m.fit(T[base].values[a],Rd[a]);Rh=m.predict(T[base].values[b])  # existing: degrees residual
    la=T.lat.values[b]+P0d[b,0]+Rh[:,0];lo=T.lon.values[b]+P0d[b,1]+Rh[:,1]
    r['ridge_existing']=hav(la,lo,T.lat.values[b]+T.tlat.values[b],T.lon.values[b]+T.tlon.values[b]).mean()
    cv={}
    for n in('ridge','ET','XGB'):
        oof=np.zeros((len(a),2))
        for f,(i,j) in enumerate(GroupKFold(4).split(a,groups=grp[a])):
            mm=mk(n);mm.fit(T[new].values[a[i]],R[a[i]]);oof[j]=mm.predict(T[new].values[a[j]])
        cv[n]=err(oof,a).mean()
        mm=mk(n);mm.fit(T[new].values[a],R[a]);r[n+'_new']=err(mm.predict(T[new].values[b]),b).mean()
    sel=min(cv,key=cv.get);best[H]=sel;r['selected_by_train_CV']=sel;r['selected_test_km']=r[sel+'_new']
    rows.append(r);print(H,{k:(round(v,1) if isinstance(v,float) else v) for k,v in r.items()},flush=True)
pd.DataFrame(rows).to_csv('exp_final_test.csv',index=False)
# all-storm validation: every storm held out once (5-fold by storm), selected model per horizon
oo=[]
for H in HORIZONS:
    idx=np.where((T.H==H).values)[0];Rh=np.zeros((len(idx),2))
    for i,j in GroupKFold(5).split(idx,groups=grp[idx]):
        mm=mk(best[H]);mm.fit(T[new].values[idx[i]],R[idx[i]]);Rh[j]=mm.predict(T[new].values[idx[j]])
    e=err(Rh,idx);ep=err(np.zeros((len(idx),2)),idx)
    oo.append(pd.DataFrame({'H':H,'sid':T.sid.values[idx],'year':T.year.values[idx],'err_km':e,'persistence_km':ep,'model':best[H]}))
O=pd.concat(oo);O.to_csv('exp_final_allstorm_oof.csv',index=False)
S=O.groupby(['H']).agg(samples=('err_km','size'),storms=('sid','nunique'),mean=('err_km','mean'),median=('err_km','median'),persistence=('persistence_km','mean'),within50=('err_km',lambda x:(x<50).mean()*100))
ps=O.groupby(['H','sid']).err_km.mean().reset_index();S['storms_mean_below_50']=ps.groupby('H').err_km.apply(lambda x:(x<50).mean()*100)
print(S.round(1).to_string())
