# Full historical track data for the Historical Data module: EVERY best-track row that has a latitude and longitude (7,451),
# raw values as in the IMD file (blank stays blank, nothing estimated), in the original Excel order, with the Excel sheet/row number
# and a note for any timestamp repair. Writes ../data/tracks_full.json and ../data/all_observations.csv
import json
import pandas as pd
from prep_common import load_all
A=load_all()
A=A.sort_values(['sheet','xl_row']).reset_index(drop=True)
sids=list(dict.fromkeys(A.sid)); sm={s:i for i,s in enumerate(sids)}
nz=lambda v: None if pd.isna(v) else (int(v) if float(v).is_integer() else round(float(v),2))
sysl=[[s,A[A.sid==s].basin.iloc[0],A[A.sid==s].name.iloc[0]] for s in sids]
gr=lambda v: None if pd.isna(v) or not str(v).strip() else str(v).strip()
obs=[[sm[r.sid],round(r.lat,2),round(r.lon,2),int(r.h),nz(r.wind),nz(r.ecp),nz(r.dp),gr(r.grade),int(r.xl_row),(r.fix or None)] for r in A.itertuples()]
json.dump({'sys':sysl,'obs':obs},open('../data/tracks_full.json','w'),separators=(',',':'))
C=A[['sid','sheet','xl_row','basin','name','t','lat','lon','wind','ecp','dp','grade','fix','tflag','jump']].rename(columns={'sid':'system_id','sheet':'excel_sheet','xl_row':'excel_row','t':'datetime_utc','wind':'max_wind_kt','ecp':'pressure_hpa','dp':'pressure_drop_hpa','tflag':'timestamp_uncertain','jump':'position_jump_gt_100kmh'})
C.to_csv('../data/all_observations.csv',index=False)
print(len(obs),'observations',len(sysl),'systems | repaired:',int(A.fix.str.contains('repaired|rollover|year').sum()),'| timestamp uncertain:',int(A.tflag.sum()),'| jumps:',int(A.jump.sum()))
