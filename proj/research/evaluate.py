"""One fair test: train on storms before 2022, test on 2022-26, identical samples for every model.
Learned models predict the correction to straight-line motion. Hyperparameters are fixed in advance.
Run: python evaluate.py   (uses era5_features.csv too, if present)"""
import os, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, folium
os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
import tensorflow as tf; from tensorflow.keras import layers as L
from feats_lib import build2, D, HORIZONS
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import ExtraTreesRegressor
from xgboost import XGBRegressor
tf.keras.utils.set_random_seed(0); CUT=2022; OUT='results_final'; os.makedirs(OUT,exist_ok=True)
def hav(a,b,c,d):
    a,b,c,d=map(np.radians,(a,b,c,d))
    return 2*6371.0088*np.arcsin(np.sqrt(np.sin((c-a)/2)**2+np.cos(a)*np.cos(c)*np.sin((d-b)/2)**2))
G={s:g.reset_index(drop=True) for s,g in D.groupby('sid')}
T=build2(); T=T[T.has6==1].reset_index(drop=True)
T['t']=[G[s].t[i] for s,i in zip(T.sid,T.ni)]
base=[c for c in T.columns if c not in ('H','sid','year','tlat','tlon','ni','t')]
sets={'':base}
if os.path.exists('era5_features.csv'):
    E=pd.read_csv('era5_features.csv',parse_dates=['t']); ef=[c for c in E.columns if c not in('sid','t')]
    T=T.merge(E.dropna(),on=['sid','t'],how='inner'); sets['+ERA5']=base+ef   # both sets use the same rows
tr=(T.year<CUT).values; te=~tr
Y=T[['tlat','tlon']].values; P0=T[['dlat6','dlon6']].values*(T.H.values/6)[:,None]; R=Y-P0
pred={'persistence':P0.copy()}
# climatology: mean training displacement by lead, month season and 5-degree cell
K=pd.DataFrame(dict(H=T.H,a=T.lat//5,o=T.lon//5,s=(T.t.dt.month%12)//3))
C=K[tr].assign(y=Y[tr,0],x=Y[tr,1]).groupby(['H','a','o','s'])[['y','x']].mean()
F=K.join(C,on=['H','a','o','s'])[['y','x']]
F=F.fillna(pd.DataFrame(Y[tr],columns=['y','x']).groupby(T.H[tr].values).mean().reindex(T.H.values).set_axis(F.index))
pred['climatology']=F.values
for tag,cols in sets.items():
    X=T[cols].values
    for n in ('ridge','ExtraTrees','XGBoost'): pred[n+tag]=P0.copy()
    for H in HORIZONS:
        a=tr&(T.H==H).values; b=te&(T.H==H).values
        M={'ridge':make_pipeline(StandardScaler(),Ridge(10.0)),
           'ExtraTrees':ExtraTreesRegressor(150,min_samples_leaf=5,max_features=0.7,random_state=0),
           'XGBoost':XGBRegressor(n_estimators=250,learning_rate=0.03,max_depth=3,min_child_weight=8,subsample=0.8,colsample_bytree=0.8,reg_lambda=5)}
        for n,m in M.items(): pred[n+tag][b]+=m.fit(X[a],R[a]).predict(X[b])
# LSTM / Transformer: last 4 observations (t-18..t), one network for all leads
def seq(sid,i,ex):
    g=G[sid]; h=g.h.values; out=[]
    for lag in (18,12,6,0):
        k=np.abs(h-(h[i]-lag)).argmin()
        if abs(h[k]-(h[i]-lag))>1: out.append([0]*8); continue
        p=np.where(np.abs(h-(h[k]-6))<=1)[0]
        dl=(g.lat[k]-g.lat[p[0]], g.lon[k]-g.lon[p[0]]) if len(p) else (0,0)
        out.append([g.lat[k]/20,g.lon[k]/80,g.wind[k]/60,g.dp[k]/20,dl[0],dl[1],float(len(p)>0),1])
    return np.hstack([np.array(out,'float32'),np.tile(ex,(4,1))])
key=T[['sid','ni']].drop_duplicates().reset_index(drop=True); key['r']=range(len(key))
r=T[['sid','ni']].merge(key,how='left').r.values; h=(T.H.values//6-1)
first=T.drop_duplicates(['sid','ni'])
for tag,cols in sets.items():
    extra=['sm','cm']+[c for c in cols if c not in base]
    Z=first[extra].values.astype('float32'); ftr=(first.year<CUT).values
    if len(extra)>2: Z=(Z-Z[ftr].mean(0))/(Z[ftr].std(0)+1e-6)
    S=np.stack([seq(s,i,z) for s,i,z in zip(first.sid,first.ni,Z)]).astype('float32')
    scale=np.array([R[tr&(T.H==H).values].std() for H in HORIZONS])
    W=np.zeros((len(key),8,3),'float32'); W[r,h,:2]=R/scale[h][:,None]; W[r,h,2]=1
    def loss(y,p):
        m=y[...,2:]; return tf.reduce_sum(tf.keras.losses.huber(y[...,:2][...,None],p[...,None])*m[...,0:1])/(tf.reduce_sum(m)+1e-6)
    for n in ('LSTM','Transformer'):
        inp=L.Input(S.shape[1:])
        if n=='LSTM': z=L.LSTM(32)(inp)
        else:
            z=L.Dense(32)(inp); z=z+L.Embedding(4,32)(tf.range(4))
            z=L.LayerNormalization()(z+L.MultiHeadAttention(4,8,dropout=0.1)(z,z))
            z=L.LayerNormalization()(z+L.Dense(32)(L.Dense(64,'relu')(z))); z=L.Flatten()(z)
        z=L.Dense(64,'relu')(L.Dropout(0.2)(z)); out=L.Reshape((8,2))(L.Dense(16,kernel_initializer='zeros')(z))
        m=tf.keras.Model(inp,out); m.compile(tf.keras.optimizers.AdamW(2e-3,weight_decay=1e-2),loss)
        m.fit(S[ftr],W[ftr],epochs=30,batch_size=64,verbose=0)
        q=m.predict(S,verbose=0); pred[n+tag]=P0+q[r,h]*scale[h][:,None]
for tag in sets: pred['ensemble'+tag]=(pred['ridge'+tag]+pred['ExtraTrees'+tag]+pred['XGBoost'+tag])/3
# metrics on 2022+ only
S=T[te].reset_index(drop=True); la=S.lat+S.tlat; lo=S.lon+S.tlon; err={}; rows=[]
for n,p in pred.items():
    p=p[te]; err[n]=np.asarray(hav(la,lo,S.lat+p[:,0],S.lon+p[:,1]))
    for H in HORIZONS:
        m=(S.H==H).values; e=err[n][m]; d=(p-Y[te])[m]
        rows.append(dict(lead_h=H,model=n,n=len(e),storms=S.sid[m].nunique(),mean_km=e.mean(),median_km=np.median(e),
          rmse_km=np.sqrt((e**2).mean()),p90_km=np.percentile(e,90),max_km=e.max(),pct_within_50km=(e<=50).mean()*100,
          mae_lat=np.abs(d[:,0]).mean(),mae_lon=np.abs(d[:,1]).mean()))
M=pd.DataFrame(rows).round(2); M.to_csv(OUT+'/metrics.csv',index=False)
tab=M.pivot(index='lead_h',columns='model',values='mean_km').round(1); print(tab.T.to_string())
# 95% interval for ensemble minus persistence, resampling whole storms
rng=np.random.default_rng(0); ci=[]
for H in HORIZONS:
    m=(S.H==H).values; g=pd.DataFrame(dict(s=S.sid[m],d=err['ensemble'][m]-err['persistence'][m])).groupby('s').d.agg(['sum','count']).values
    b=[g[i,0].sum()/g[i,1].sum() for i in rng.integers(0,len(g),(2000,len(g)))]
    ci.append((H,round(g[:,0].sum()/g[:,1].sum(),1),*np.percentile(b,[2.5,97.5]).round(1)))
print(ci)
best='ensemble+ERA5' if 'ensemble+ERA5' in pred else 'ensemble'
A=S[['sid','year','t','H','lat','lon']].rename(columns={'t':'start_time','H':'lead_h','lat':'start_lat','lon':'start_lon'})
A['valid_time']=A.start_time+pd.to_timedelta(A.lead_h,'h'); A['actual_lat']=la; A['actual_lon']=lo
A['pred_lat']=(S.lat+pred[best][te][:,0]).round(2); A['pred_lon']=(S.lon+pred[best][te][:,1]).round(2); A['error_km']=err[best].round(1)
A.to_csv(OUT+'/actual_vs_predicted.csv',index=False)
A.groupby(['sid','lead_h']).error_km.agg(['count','mean','max']).round(1).to_csv(OUT+'/track_errors.csv')
plt.figure(figsize=(9,5))
for n in tab.columns: plt.plot(tab.index,tab[n],marker='o',label=n,lw=2.5 if n==best else 1)
plt.xlabel('Lead time (h)'); plt.ylabel('Mean error (km)'); plt.title('Unseen storms 2022-26'); plt.xticks(HORIZONS); plt.grid(alpha=.3); plt.legend(); plt.tight_layout(); plt.savefig(OUT+'/model_comparison.png',dpi=130)
fm=folium.Map([15,78],zoom_start=5)
for k,(sid,a) in enumerate(A.groupby('sid')):
    fg=folium.FeatureGroup(name=str(sid),show=False); g=G[sid]
    folium.PolyLine(g[['lat','lon']].values.tolist(),color='black',tooltip=f'{sid} actual').add_to(fg)
    one=a[a.start_time==a.groupby('start_time').size().idxmax()]
    s=one.iloc[0]; path=[[s.start_lat,s.start_lon]]+one.sort_values('lead_h')[['pred_lat','pred_lon']].values.tolist()
    folium.PolyLine(path,color='red',dash_array='6',tooltip=f'forecast from {s.start_time}').add_to(fg)
    for x in one.itertuples():
        folium.CircleMarker([x.pred_lat,x.pred_lon],radius=4,color='red',tooltip=f'+{x.lead_h} h: {x.error_km:.0f} km error').add_to(fg)
        folium.PolyLine([[x.pred_lat,x.pred_lon],[x.actual_lat,x.actual_lon]],color='gray',weight=1).add_to(fg)
    fg.add_to(fm)
    if k==0: fg.show=True
folium.LayerControl(collapsed=False).add_to(fm); fm.save(OUT+'/track_map.html')
