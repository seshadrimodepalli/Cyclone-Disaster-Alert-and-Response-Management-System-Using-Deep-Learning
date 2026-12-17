# STEP 1 (run on YOUR machine; needs a free CDS account + ~/.cdsapirc, `pip install cdsapi`).
# Downloads ERA5 pressure-level and single-level fields at 3-hourly times for every month that has a cyclone record.
# Region 5S-45N, 35-115E at 1 degree (enough for steering flow in a +-5 deg box around the storm). Output: era5/pl_YYYY_MM.nc, era5/sl_YYYY_MM.nc
import os, sys, cdsapi
sys.path.insert(0,'../src')
from dataset import load_D
D=load_D(); months=sorted({(t.year,t.month) for t in D.t}); print(len(months),'months to fetch')
os.makedirs('era5',exist_ok=True); c=cdsapi.Client()
times=['%02d:00'%h for h in range(0,24,3)]
for y,m in months:
    base=dict(product_type='reanalysis',year=str(y),month='%02d'%m,day=['%02d'%d for d in range(1,32)],time=times,area=[45,35,-5,115],grid=[1,1],data_format='netcdf')
    f1='era5/pl_%d_%02d.nc'%(y,m); f2='era5/sl_%d_%02d.nc'%(y,m)
    if not os.path.exists(f1):
        c.retrieve('reanalysis-era5-pressure-levels',dict(base,variable=['u_component_of_wind','v_component_of_wind','geopotential','temperature','relative_humidity'],pressure_level=['850','700','500','200']),f1)
    if not os.path.exists(f2):
        c.retrieve('reanalysis-era5-single-levels',dict(base,variable=['mean_sea_level_pressure','10m_u_component_of_wind','10m_v_component_of_wind','sea_surface_temperature']),f2)
