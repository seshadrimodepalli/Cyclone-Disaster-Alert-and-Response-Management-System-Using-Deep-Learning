# STEP 2 (your machine; `pip install xarray netcdf4`). For every best-track observation, sample ERA5 AT THE OBSERVATION TIME ONLY
# (no future ERA5 -> no leakage). Time matching: exact 3-hourly stamp, else nearest ERA5 time within 90 min, else row is left NaN (never guessed).
# Space matching: bilinear interpolation at the storm centre; environment = mean over a +-5 degree box.
# Output: era5_features.csv keyed by (sid, t).
import sys, glob, numpy as np, pandas as pd, xarray as xr
sys.path.insert(0,'../src')
from dataset import load_D
D=load_D(); out=[]
def tdim(ds): return 'valid_time' if 'valid_time' in ds.dims else 'time'
def ldim(ds): return 'pressure_level' if 'pressure_level' in ds.dims else 'level'
for (y,m),g in D.groupby([D.t.dt.year,D.t.dt.month]):
    try: pl=xr.open_dataset('era5/pl_%d_%02d.nc'%(y,m)); sl=xr.open_dataset('era5/sl_%d_%02d.nc'%(y,m))
    except Exception as e: print('missing',y,m,e); continue
    tp,tl,lv=tdim(pl),tdim(sl),ldim(pl)
    for r in g.itertuples():
        tt=np.datetime64(r.t)
        dt=np.abs(pl[tp].values-tt); k=dt.argmin()
        if dt[k]>np.timedelta64(90,'m'): continue
        P=pl.isel({tp:k}); S=sl.isel({tl:np.abs(sl[tl].values-tt).argmin()})
        la,lo=r.lat,r.lon; box=dict(latitude=slice(la+5,la-5),longitude=slice(lo-5,lo+5))
        f={'sid':r.sid,'t':r.t}
        for L in (850,700,500,200):
            Q=P.sel({lv:L}); B=Q.sel(**box)
            for v,n in (('u','u'),('v','v'),('z','z'),('t','t'),('r','rh')):
                f['%s%d_box'%(n,L)]=float(B[v].mean())
                if L in(850,500,200): f['%s%d_ctr'%(n,L)]=float(Q[v].interp(latitude=la,longitude=lo))
        # deep-layer-mean steering (850-200 hPa), vertical wind shear, 500 hPa height gradient
        f['steer_u']=np.mean([f['u%d_box'%L] for L in (850,700,500,200)]); f['steer_v']=np.mean([f['v%d_box'%L] for L in (850,700,500,200)])
        f['shear_u']=f['u200_box']-f['u850_box']; f['shear_v']=f['v200_box']-f['v850_box']
        z5=P.sel({lv:500})['z']; f['z500_dx']=float(z5.interp(latitude=la,longitude=lo+3)-z5.interp(latitude=la,longitude=lo-3))
        f['z500_dy']=float(z5.interp(latitude=la+3,longitude=lo)-z5.interp(latitude=la-3,longitude=lo))
        f['msl_ctr']=float(S['msl'].interp(latitude=la,longitude=lo))/100; f['msl_box']=float(S['msl'].sel(**box).mean())/100
        f['u10_box']=float(S['u10'].sel(**box).mean()); f['v10_box']=float(S['v10'].sel(**box).mean()); f['sst_box']=float(S['sst'].sel(**box).mean())-273.15
        out.append(f)
    print(y,m,len(out),flush=True)
pd.DataFrame(out).drop_duplicates(['sid','t']).to_csv('era5_features.csv',index=False); print('wrote era5_features.csv',len(out))
