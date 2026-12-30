import os,sys,json
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
import pandas as pd,numpy as np
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import joblib
d=pd.read_pickle('strategic_tmp.pkl')
p=d[d.park.notna()].copy()
p['community']=p.CallReceivedGroup.eq('Community Generated')
p['even']=p.after&p.community
p['day']=~p.after&p.community
p['all']=1
p['date']=p.dt.dt.normalize()
p['month']=p.dt.dt.to_period('M')
print('parks',p.groupby('yr')[['all','community','even','day']].sum(),flush=True)
x=p[p.yr==2025]
print(x.groupby('park')[['all','community','even','day']].sum().nlargest(10,'even'))
print('All park calls top',x.park.value_counts().head(),x[x.even].type.value_counts().head(10))
print('evening priority',x[x.even].Priority.value_counts())
print(x[x.even].groupby('park').type.value_counts().groupby(level=0).head(1).sort_values(ascending=False).head(10))
# Before each month leave one complete month of reporting time.
frames=[]
for date in pd.period_range('2023-02','2026-08',freq='M'):
 past=p[(p.month<date-1)&(p.month>=date-13)]
 future=p[p.month==date]
 b=past.groupby('park')[['all','community','even','day']].sum().sort_index()
 for months in [3,6]:
  a=past[past.month>=date-1-months]
  for k in ['even','day']:b[k+str(months)]=a.groupby('park')[k].sum()
 b['days']=past[past.even].groupby('park').date.nunique()
 b['months']=past[past.even].groupby('park').month.nunique()
 b['season']=past[past.month==date-12].groupby('park').even.sum()
 b['actual']=future.groupby('park').even.sum()
 b['total']=future.even.sum()
 b['month']=str(date)
 frames.append(b.fillna(0).reset_index())
z=pd.concat(frames,ignore_index=True)
def fit(z,cols,target,train):
 return make_pipeline(StandardScaler(),PoissonRegressor(alpha=.1,max_iter=500)).fit(np.log1p(z.loc[train,cols]),z.loc[train,target])
train=z.month<'2024-12'
cols=['day','even','day3','even3','even6','days','months','season']
model=fit(z,cols,'actual',train)
joblib.dump(model,'park_model.joblib')
z['prediction']=model.predict(np.log1p(z[cols]))
z=z[z.month>='2025-01'].copy()
z.to_csv('park_months.csv',index=False)
results=[]
for period,g in z.groupby(z.month.str[:4]):
 for n in [3,5,10]:
  for k in ['all','community','even','prediction']:
   a=g.sort_values([k,'park'],ascending=[False,True]).groupby('month').head(n)
   results.append([period,n,k,int(a.actual.sum()),int(g.groupby('month').total.first().sum())])
 print('mae',period,abs(g.prediction-g.actual).mean(),abs(g.even/12-g.actual).mean())
print(pd.DataFrame(results),flush=True)
pd.DataFrame(results,columns=['year','parks_each_month','method','covered','total']).to_csv('park_test.csv',index=False)
print('CARE',d[(d.yr==2025)&(d.type=='Check Welfare Call')].groupby(['CallReceivedGroup','after']).size())
sys.path.insert(0,'../../.verification_dependencies')
from shapely.geometry import shape
import shapely as sh
poly=sh.union_all([shape(f['geometry']) for f in json.load(open('../city_shape.json'))['features']])
sh.prepare(poly)
def geo(t):
 return t[sh.intersects_xy(poly,t.Longitude.to_numpy(),t.Latitude.to_numpy())].copy()
c=pd.read_csv('../Tempe_crashes_public.csv',low_memory=False).drop_duplicates('Incidentid')
c['dt']=pd.to_datetime(c.DateTime,utc=True).dt.tz_convert('America/Phoenix').dt.tz_localize(None)
c=c[c.dt.dt.year.between(2022,2025)].copy()
c['serious']=c.Injuryseverity.isin(['Suspected Serious Injury','Fatal'])
c['injury']=c.serious|c.Injuryseverity.isin(['Possible Injury','Suspected Minor Injury'])
c['dark']=(c.dt.dt.hour>=18)|(c.dt.dt.hour<6)
c['fatal']=c.Injuryseverity.eq('Fatal')
c['unknown']=c.Injuryseverity.eq('Unknown')|c.Injuryseverity.isna()
c['all']=1
c=geo(c)
print('crashes',c.groupby(c.dt.dt.year)[['all','serious','fatal','unknown']].sum(),c[c.dt.dt.year==2025].groupby('dark')[['all','serious','fatal']].sum())
a=geo(d[d.InitialCaseTypeGroup.isin(['Traffic','Vehicle'])].copy())
a['acc']=a.type.eq('Traffic Accident Call')
a['haz']=a.type.eq('Traffic Hazard Call')
a['nightacc']=a.acc&a.after
a['p1']=a.Priority.eq(1)
a['all']=1
print('road calls',a.groupby(a.yr)[['all','haz','acc']].sum(),flush=True)
road=[]
for size,offset in [(500,0),(500,250),(250,0),(250,125)]:
 for t in [a,c]:
  t['cell']=((t.Longitude+112)*93000+offset).floordiv(size).astype(int)*1000+((33.5-t.Latitude)*111000+offset).floordiv(size).astype(int)
 frames=[]
 for q in pd.period_range('2023Q2','2025Q4',freq='Q'):
  cutoff=q.start_time-pd.Timedelta(days=60)
  lo=cutoff-pd.Timedelta(days=365)
  hist=c[(c.dt>=lo)&(c.dt<cutoff)]
  calls=a[(a.dt>=lo)&(a.dt<cutoff)]
  f=hist.groupby('cell')[['all','injury','serious','dark']].sum().join(calls.groupby('cell')[['acc','haz','nightacc','p1']].sum(),how='outer')
  future=c[c.dt.dt.to_period('Q')==q]
  f['target']=future.groupby('cell').serious.sum()
  f['total']=future.serious.sum()
  f['q']=str(q)
  frames.append(f.fillna(0).reset_index())
 g=pd.concat(frames,ignore_index=True)
 for key,cols in [('crash',['all','injury','serious','dark']),('combined',['all','injury','serious','dark','acc','haz','nightacc','p1'])]:
  model=fit(g,cols,'target',g.q<'2024Q4')
  g[key]=model.predict(np.log1p(g[cols]))
  if size==500 and offset==0:joblib.dump(model,key+'_severe.joblib')
 g=g[g.q>='2025Q1'].copy()
 if size==500 and offset==0:g.to_csv('crash_quarters.csv',index=False)
 for k in ['all','crash','combined']:
  for n in [10,25,50]:
   sub=g.sort_values([k,'cell'],ascending=[False,True]).groupby('q').head(n)
   road.append([size,offset,k,n,int(sub.target.sum()),int(g.groupby('q').total.first().sum()),*sub.groupby('q').target.sum().astype(int).tolist()])
res=pd.DataFrame(road,columns=['metres','shift','rule','spots','covered','total','Q1','Q2','Q3','Q4'])
print(res[res.spots==25].to_string(index=False))
res.to_csv('crash_test.csv',index=False)

