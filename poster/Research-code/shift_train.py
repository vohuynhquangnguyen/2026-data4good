import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='3'
import numpy as np,pandas as pd,joblib
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingRegressor
src=Path('../../../2026-data-4-good-analytics-competition')
d=pd.read_csv(next(src.glob('Calls*csv')),usecols='PrimaryKey OccurrenceDatetime CharacterArea UnitID1 UnitID2 UnitID3 ReportFlag ClearedByTrans'.split(),low_memory=False)
d['day']=pd.to_datetime(d.OccurrenceDatetime,utc=True).dt.tz_convert('America/Phoenix').dt.tz_localize(None)
d=d[d.day.between('2022-01-01','2026-09-01',inclusive='left')].copy()
assert d.PrimaryKey.str.strip().is_unique
u=d[['UnitID1','UnitID2','UnitID3']].apply(lambda c:c.str.strip().str.upper().replace('',np.nan))
d['multi']=False
for i,j in [(0,1),(1,2),(0,2)]:d['multi']|=u.iloc[:,i].notna()&u.iloc[:,j].notna()&u.iloc[:,i].ne(u.iloc[:,j])
d['reports']=d.ReportFlag.eq('Y')
assert d.ReportFlag.isin(['Y','N']).all()
print(pd.crosstab(d[d.day.dt.year==2025].ClearedByTrans,d.ReportFlag),flush=True)
d['calls']=1
d['area']=d.CharacterArea.fillna('Unmapped')
d['shift']=d.day.dt.hour//8
d.day=d.day.dt.normalize()
targets=['calls','multi','reports']
idx=pd.MultiIndex.from_product([pd.date_range('2022-01-01','2026-08-31'),range(3),sorted(d.area.unique())],names=['day','shift','area'])
z=d.groupby(['day','shift','area'])[targets].sum().reindex(idx,fill_value=0).reset_index()
print(z.groupby(z.day.dt.year)[targets].sum(),flush=True)
X=pd.DataFrame(dict(area=pd.Categorical(z.area),shift=pd.Categorical(z['shift']),weekday=pd.Categorical(z.day.dt.weekday),month=pd.Categorical(z.day.dt.month),sin=np.sin(z.day.dt.dayofyear*6.283/365.25),cos=np.cos(z.day.dt.dayofyear*6.283/365.25),holiday=z.day.dt.strftime('%m-%d').isin(['01-01','07-04','12-25']).astype(int)))
# Forecast day D at midnight D-7. Complete records used only through D-14.
for k in targets:
 a=z.groupby(['area','shift'])[k]
 for n in (14,21,28,364):X[k+str(n)]=a.shift(n)
 for n in (14,56,180):X[k+'avg'+str(n)]=a.transform(lambda x:x.shift(14).rolling(n,min_periods=7).mean())
 for n in (4,8,16):X[k+'same'+str(n)]=pd.concat([a.shift(14+7*i) for i in range(n)],axis=1).mean(axis=1)
valid=z.day.ge('2022-04-01')
named=z.area.ne('Unmapped')
scores=[]
for k in targets:
 for year in [2024,2025]:
  tr=valid & (z.day<pd.Timestamp(year,1,1)-pd.Timedelta(days=13))
  te=z.day.dt.year.eq(year) if year==2024 else z.day.dt.year.ge(2025)
  preds={f'mean{n}':X[k+'same'+str(n)].to_numpy() for n in (4,8,16)}
  for leaves in [7,23]:
   model=HistGradientBoostingRegressor(loss='poisson',max_iter=140,learning_rate=.06,max_leaf_nodes=leaves,l2_regularization=3,random_state=7,early_stopping=False,categorical_features='from_dtype').fit(X[tr],z.loc[tr,k])
   preds['tree'+str(leaves)]=model.predict(X)
   if year==2025 and choice=='tree'+str(leaves):joblib.dump((model,X.dtypes),k+'_shift.joblib')
  for y in ([2024] if year==2024 else [2025,2026]):
   mask=te&named&z.day.dt.year.eq(y)
   err={name:np.mean(abs(v[mask]-z.loc[mask,k])) for name,v in preds.items()}
   print(k,y,err,flush=True)
   scores.extend([[k,y,n,v] for n,v in err.items()])
  if year==2024:
   choice=min(['tree7','tree23'],key=err.get)
   baseline=min(['mean4','mean8','mean16'],key=err.get)
  else:
   z[k+'_forecast']=preds[choice]
   z[k+'_baseline']=preds[baseline]
   z[k+'_method']=choice+' vs '+baseline
z=z[z.day.dt.year>=2025].copy()
z['issue_date']=z.day-pd.Timedelta(days=7)
z['shift']=z['shift'].map({0:'00–08',1:'08–16',2:'16–24'})
z.to_csv('shift_forecasts.csv',index=False,float_format='%.4f',encoding='utf-8-sig')
pd.DataFrame(scores,columns=['target','year','method','avg_absolute_error']).to_csv('shift_tests.csv',index=False)

