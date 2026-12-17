import re
src=open('exp_final.py').read().split("tr=(T.year<2022)")[0]
exec(src)
te=(T.year>=2022).values
print('train window -> test 2022-26 mean km (ridge | ExtraTrees)')
res=[]
for start in(1982,2000,2005,2011):
    row={'train_from':start}
    for H in HORIZONS:
        tr=((T.year<2022)&(T.year>=start)).values;h=(T.H==H).values;a=np.where(tr&h)[0];b=np.where(te&h)[0]
        for n in('ridge','ET'):
            m=mk(n);m.fit(T[new].values[a],R[a]);row[f'{n}{H}']=err(m.predict(T[new].values[b]),b).mean()
    res.append(row)
D2=pd.DataFrame(res).set_index('train_from').round(1)
print(D2[[f'ridge{H}' for H in HORIZONS]].to_string());print(D2[[f'ET{H}' for H in HORIZONS]].to_string())
D2.to_csv('exp_era_training_window.csv')
