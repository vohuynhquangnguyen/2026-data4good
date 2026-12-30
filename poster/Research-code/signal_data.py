from pathlib import Path
import os,json,sys
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='2'
import numpy as np,pandas as pd,joblib
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import PoissonRegressor
D={}
src=Path('../../../2026-data-4-good-analytics-competition')
tr=pd.read_csv(src/'train.csv',low_memory=False)
test=pd.read_csv(src/'test.csv',low_memory=False)
labels=pd.read_csv('../../prepared/labels_2025.csv').set_index('PrimaryKey').loc[test.PrimaryKey].Priority.values
original=pd.read_csv('../../final_packages/adjusted_ensemble/submission.csv').set_index('PrimaryKey').loc[test.PrimaryKey].Priority.values
ids=[1,2,3,4,5,6,9]
def keys(t):
 a=t.InitialCaseType.str.strip().fillna('?')
 b=a+'|'+t.HowReceived.fillna('?')
 return [a,b,b+'|'+(t.OccurrenceHour//4).astype(str)]
def fit(t):
 d={'*':t.Priority.value_counts().reindex(ids).tolist()}
 for k in keys(t):
  f=pd.crosstab(k,t.Priority).reindex(columns=ids,fill_value=0)
  d.update(dict(zip(f.index,f.values.tolist())))
 return d
def predict(t,d,power,levels=3):
 base=np.array(d['*'])/sum(d['*'])
 p=base
 for k in keys(t)[:levels]:
  x=np.array([d.get(i,[0]*7) for i in k])
  p=(x+20*p)/(x.sum(axis=1,keepdims=True)+20)
 return np.array(ids)[(p/(base**power)).argmax(1)]
val=tr[tr.OccurrenceYear==2024]
dv=fit(tr[tr.OccurrenceYear<2024])
scores={v:balanced_accuracy_score(val.Priority,predict(val,dv,v)) for v in [0,.25,.5,.75,1]}
power=max(scores,key=scores.get)
dc=fit(tr)
D['prior']=dc
D['power']=power
D['codes']=dict(tr.groupby(tr.InitialCaseType.str.strip()).InitialCaseTypeTrans.first().dropna())
D['preval']=scores
D['priority']=[balanced_accuracy_score(labels,predict(test,dc,power,j)) for j in [1,2,3]]
pred=predict(test,dc,power)
D['recalls']=[float((pred[labels==i]==i).mean()) for i in ids]
print(scores,D['priority'],D['recalls'],balanced_accuracy_score(labels,original),flush=True)
D['examples']={}
for k in keys(test):
 for key,ix in k.groupby(k).indices.items():
  if len(ix)>=20:
   D['examples'][key]=[[int((x[ix]==i).sum()) for i in ids] for x in [original,labels]]
d=pd.read_pickle('strategic_tmp.pkl')
d['area']=d.CharacterArea.fillna('Unmapped')
d['month']=d.dt.dt.strftime('%Y-%m')
d['part']=d.hour//8
areas=sorted(set(d.area)-{'Unmapped'})
D['areas']=areas
e=d[(d.type=='Check Welfare Call')&(d.area!='Unmapped')]
idx=pd.MultiIndex.from_product([sorted(d.month.unique()),areas,range(3)],names=['month','area','part'])
v=e.groupby(['month','area','part']).size().reindex(idx,fill_value=0).rename('actual').reset_index()
by=v.groupby(['area','part']).actual
for n in [3,6,12]:
 v[str(n)]=by.transform(lambda x:x.shift(2).rolling(n).mean())
v['season']=by.shift(12)
v['recent']=by.shift(2)
v=v.dropna()
cols=['3','6','12','season','recent']
train=v.month<'2024-12'
model=make_pipeline(StandardScaler(),PoissonRegressor(alpha=.1,max_iter=500)).fit(np.log1p(v.loc[train,cols]),v.loc[train,'actual'])
v=v[v.month>='2025-01'].copy()
v['estimate']=model.predict(np.log1p(v[cols]))
v.to_csv('care-test.csv',index=False)
for year,g in v.groupby(v.month.str[:4]):
 print('care',year,len(g),g.actual.sum(),[(k,round(abs(g[k]-g.actual).mean(),3)) for k in ['estimate','3','6','12']],flush=True)
joblib.dump(model,'care.joblib')
D['care']=v[['month','area','part','estimate','actual','12','3','recent']].round(3).values.tolist()
s=pd.read_csv('shift_forecasts.csv')
D['shift']=s[s.area!='Unmapped'][['day','area','shift','calls_forecast','multi_forecast','calls','multi','calls_baseline','multi_baseline']].round(2).values.tolist()
print('evening',s[(s.area!='Unmapped')&s.day.str.startswith('2025')].groupby(['area','shift']).multi.mean().unstack())
p=pd.read_csv('clean_park_months.csv')
D['park']=p[['month','park','prediction','actual','even','day','even3']].round(3).values.tolist()
f=pd.read_csv('street_quarters.csv')
D['road']=f[['q','road','combined','target','all','injury','haz','history']].round(4).values.tolist()
for key,file in [('parkFit','clean_park.joblib'),('careFit','care.joblib')]:
 m=joblib.load(file)
 D[key]=[m[0].mean_.tolist(),m[0].scale_.tolist(),m[1].coef_.tolist(),float(m[1].intercept_)]
D['parkX']={r[0]+'|'+r[1]:r[2:] for r in p[['month','park','day','even','day3','even3','even6','days','months','season']].values.tolist()}
D['careX']={r[0]+'|'+r[1]+'|'+str(r[2]):r[3:] for r in v[['month','area','part']+cols].values.tolist()}
sys.path.insert(0,'../../.verification_dependencies')
from shapely.geometry import shape
import shapely as sh
geo=json.load(open('areas.geojson'))
D['paths']={}
for feature in geo['features']:
 n=list(feature['properties'].values())[2]
 n={'Southwest Tempe':'Mills/Emerald','Downtown Tempe / Rio Salado /ASU/ NW Neighborhoods':'Rio Salado/DT/ASU/NW Neighborhoods'}.get(n,n)
 poly=shape(feature['geometry']).simplify(.00022)
 points=d[d.area==n].dropna(subset=['Longitude','Latitude'])
 print(n,len(points),sh.intersects_xy(poly,points.Longitude.values,points.Latitude.values).mean(),flush=True)
 def xy(x,y):return [round((x+112)*1500,1),round((33.49-y)*1800,1)]
 D['paths'][n]=[[xy(*a[:2]) for a in ring.coords] for po in sh.get_parts(poly) for ring in [po.exterior,*po.interiors]]
assert set(D['paths'])==set(areas)
Path('signal.json').write_text(json.dumps(D,allow_nan=False,separators=(',',':')))

