import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,'../../.verification_dependencies')
from shapely.geometry import shape
import shapely as sh
q=pd.read_pickle('strategic_tmp.pkl')
d=q[q.yr==2025].copy()
d['area']=d.CharacterArea.fillna('Unmapped')
u=d[['UnitID1','UnitID2','UnitID3']].apply(lambda s:s.str.strip().str.upper().replace('',np.nan))
d['backup']=False
for i,j in [(0,1),(1,2),(0,2)]:
 d['backup'] |= u.iloc[:,i].notna() & u.iloc[:,j].notna() & u.iloc[:,i].ne(u.iloc[:,j])
d['parks']=d.park.notna()&d.CallReceivedGroup.eq('Community Generated')&~d.type.str.contains('Test',case=False,na=False)
d['welfare']=d.type=='Check Welfare Call'
d['calls']=1
d['latepark']=d.parks&d.after
c=pd.read_csv('../Tempe_crashes_public.csv',low_memory=False).drop_duplicates('Incidentid')
c['dt']=pd.to_datetime(c.DateTime,utc=True).dt.tz_convert('America/Phoenix')
poly=sh.union_all([shape(f['geometry']) for f in json.load(open('../city_shape.json'))['features']])
c=c[(c.dt.dt.year==2025)&sh.intersects_xy(poly,c.Longitude.to_numpy(),c.Latitude.to_numpy())].copy()
c['severe']=c.Injuryseverity.isin(['Suspected Serious Injury','Fatal'])
c['crashes']=1
h=np.empty((len(c),0),bool);names=[]
for f in json.load(open('areas.geojson'))['features']:
 n=list(f['properties'].values())[2]
 n={'Southwest Tempe':'Mills/Emerald','Downtown Tempe / Rio Salado /ASU/ NW Neighborhoods':'Rio Salado/DT/ASU/NW Neighborhoods'}.get(n,n)
 names.append(n)
 h=np.column_stack((h,sh.intersects_xy(shape(f['geometry']),c.Longitude.to_numpy(),c.Latitude.to_numpy())))
print('crash area match',np.unique(h.sum(1),return_counts=True))
c['area']=np.where(h.sum(1)==1,np.array(names)[h.argmax(1)],'Unmapped')
assert set(names)==set(d.CharacterArea.dropna())
assert [len(d),d.backup.sum(),d.latepark.sum(),d.welfare.sum(),len(c),c.severe.sum()]==[134462,55513,953,11076,3231,79]
for k,x,y in [('year',d,c),('eve',d[d.hour>=16],c[c.dt.dt.hour>=16]),('night',d[d.after],c[(c.dt.dt.hour>=18)|(c.dt.dt.hour<6)])]:
 v=x.groupby('area')[['calls','backup','welfare','parks','latepark']].sum().join(y.groupby('area')[['crashes','severe']].sum()).fillna(0).astype(int).sort_values('backup',ascending=False)
 print(k,v.to_string())
 v.to_csv('mix-'+k+'.csv')
print('hourly')
print(d.groupby(d.hour//8)[['calls','backup','welfare','parks']].sum().join(c.groupby(c.dt.dt.hour//8)[['crashes','severe']].sum()).to_string())
