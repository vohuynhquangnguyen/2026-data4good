import pandas as pd,numpy as np
from pathlib import Path
src=Path('../../../2026-data-4-good-analytics-competition')
d=pd.read_csv(next(src.glob('Calls*csv')),usecols='PrimaryKey OccurrenceDatetime CharacterArea Latitude Longitude ParkName InitialCaseTypeTrans InitialCaseTypeGroup CallReceivedGroup Priority HowReceived UnitID1 UnitID2 UnitID3'.split(),low_memory=False)
d.PrimaryKey=d.PrimaryKey.str.strip()
assert d.PrimaryKey.is_unique
d['dt']=pd.to_datetime(d.OccurrenceDatetime,utc=True).dt.tz_convert('America/Phoenix').dt.tz_localize(None)
d=d[d.dt.between('2022-01-01','2026-09-01',inclusive='left')].copy()
d['yr']=d.dt.dt.year
d['hour']=d.dt.dt.hour
d['after']=(d.hour>=18)|(d.hour<6)
d['type']=d.InitialCaseTypeTrans.str.strip()
d['park']=d.ParkName.str.strip().str.upper()
d.to_pickle('strategic_tmp.pkl')
print(d.groupby('yr').size(),d.CallReceivedGroup.value_counts(),d.park.value_counts(dropna=False).head(14))
print(pd.crosstab(d.yr,d.park.notna()))
print(d[d.park.notna()].groupby('yr').type.value_counts().groupby(level=0).head(3))
print(d[d.type.str.contains('Crisis|Suic|Mental|Overdose|Welfare|Subject Down',case=False,na=False)].groupby(['type','yr']).size().unstack())

