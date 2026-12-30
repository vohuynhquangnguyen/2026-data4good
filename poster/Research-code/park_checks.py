import pandas as pd,numpy as np,joblib,json,os
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
d=pd.read_pickle('strategic_tmp.pkl')
d=d[d.park.notna()].copy()
print(d[d.yr==2025].groupby(['CallReceivedGroup','after']).size())
print(d[d.type.str.contains('Test',na=False)].groupby(['type','yr']).size())
d=d[~d.type.str.contains('Test',case=False,na=False)].copy()
x=d[(d.yr==2025)&d.CallReceivedGroup.eq('Community Generated')].copy()
print(pd.crosstab(x.park,x.after).sort_values(True,ascending=False).head(14))
print('community 2025',x.groupby('after').size(), x.park.nunique(),x[x.after].park.nunique())
print(x[x.after].type.value_counts().head(10))
print('rio',x[x.park.eq('RIO SALADO PARK')&x.after].type.value_counts().head())
y=x[x.after&x.park.eq('RIO SALADO PARK')&x.type.eq('Citizen Assist Call')]
print('dates',y.dt.dt.date.nunique(),len(y),y.hour.isin([22,23]).sum())
print('park count',d[d.yr==2025].park.nunique())
saved=pd.read_csv('../../final_packages/adjusted_ensemble/submission.csv')
b=x.merge(saved,on='PrimaryKey',suffixes=['','_model'])
print('priority labels',pd.crosstab(b[b.after].type,b[b.after].Priority).loc[['Citizen Assist Call','Check Welfare Call','City Code Violation Call']])
print('agreement',len(b[b.after]),sum(b[b.after].Priority==b[b.after].Priority_model))
print('park nights with calls',x[x.after].groupby('park').dt.apply(lambda z:z.dt.date.nunique()).nlargest(6))
x.groupby(['park','after','type']).size().reset_index(name='calls').to_csv('park_profile.csv',index=False)
rows=[]
for scenario in ['standard','withoutRio','late','noAssists']:
 p=d.copy()
 if scenario=='withoutRio':p=p[p.park!='RIO SALADO PARK']
 if scenario=='late':p['after']=(p.hour>=20)|(p.hour<5)
 if scenario=='noAssists':p=p[p.type!='Citizen Assist Call']
 p['community']=p.CallReceivedGroup.eq('Community Generated')
 p['even']=p.after&p.community
 p['day']=~p.after&p.community
 p['all']=1
 p['date']=p.dt.dt.normalize()
 p['month']=p.dt.dt.to_period('M')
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
 if scenario=='standard':joblib.dump(model,'clean_park.joblib')
 z['prediction']=model.predict(np.log1p(z[cols]))
 z=z[z.month>='2025-01'].copy()
 if scenario=='standard':z.to_csv('clean_park_months.csv',index=False)
 results=[]
 for period,g in z.groupby(z.month.str[:4]):
  for n in [3,5,10]:
   for k in ['all','community','even','prediction']:
    a=g.sort_values([k,'park'],ascending=[False,True]).groupby('month').head(n)
    results.append([period,n,k,int(a.actual.sum()),int(g.groupby('month').total.first().sum())])
  print('mae',period,abs(g.prediction-g.actual).mean(),abs(g.even/12-g.actual).mean())
 
 for rec in results:rows.append([scenario]+rec)
res=pd.DataFrame(rows,columns=['setting','year','parks','method','covered','total'])
res.to_csv('park_checks.csv',index=False)
print(res.pivot(index=['setting','year','parks','total'],columns='method',values='covered').to_string())
