exec(open('strategic_test.py').read().split("p=d[d.park")[0])
exec('sys.path.insert'+open('strategic_test.py').read().split('sys.path.insert')[1].split('print(\'crashes\'')[0])
c['walk']=c.Unittype_One.eq('Pedestrian')|c.Unittype_Two.eq('Pedestrian')
c['bike']=c.Unittype_One.eq('Pedalcyclist')|c.Unittype_Two.eq('Pedalcyclist')
c['both']=c.walk|c.bike
c['yr']=c.dt.dt.year
c['dusk']=c.Lightcondition.str.contains('Dark',na=False)
from scipy.spatial import cKDTree
c['road']=c.StreetName.str.strip().str.upper()
c['veh']=c.serious&c.both
a=geo(d[(d.yr<=2025)&d.type.isin(['Traffic Hazard Call','Traffic Accident Call'])].copy())
a['haz']=a.type=='Traffic Hazard Call'
a['acc']=~a.haz
a['p1']=a.Priority.eq(1)
a['night']=a.after
def xy(t):return t[['Longitude','Latitude']].values*[93000,111000]
frames=[]
for q in pd.period_range('2023Q2','2025Q4',freq='Q'):
 cutoff=q.start_time-pd.Timedelta(days=60)
 lo=cutoff-pd.Timedelta(days=365)
 h=c[(c.dt>=lo)&(c.dt<cutoff)&c.road.notna()]
 ca=a[(a.dt>=lo)&(a.dt<cutoff)].copy()
 # proximity only. choose most frequent primary street at same point, deterministic ties
 points=h.groupby(['Latitude','Longitude','road']).size().reset_index(name='n').sort_values(['n','road'],ascending=[False,True]).drop_duplicates(['Latitude','Longitude'])
 dist,ii=cKDTree(xy(points)).query(xy(ca))
 ca['road']=points.road.to_numpy()[ii]
 ca=ca[dist<=100]
 f=h.groupby('road')[['all','injury','serious','both','dark','veh']].sum().join(ca.groupby('road')[['haz','acc','night','p1']].sum())
 future=c[c.dt.dt.to_period('Q')==q]
 f['target']=future.groupby('road').serious.sum()
 f['pedbike']=future.groupby('road').veh.sum()
 f['total']=future.serious.sum()
 f['q']=str(q)
 frames.append(f.fillna(0).reset_index())
g=pd.concat(frames,ignore_index=True)
train=g.q<'2024Q4'
for key,cols in [('history',['all','injury','serious','both','dark','veh']),('combined',['all','injury','serious','both','dark','veh','haz','acc','night','p1'])]:
 model=make_pipeline(StandardScaler(),PoissonRegressor(alpha=.1,max_iter=500)).fit(np.log1p(g.loc[train,cols]),g.loc[train,'target'])
 g[key]=model.predict(np.log1p(g[cols]))
 joblib.dump(model,key+'_street.joblib')
g=g[g.q>='2025Q1'].copy()
g.to_csv('street_quarters.csv',index=False)
print('roads',g.groupby('q').size())
for n in [3,5,10,15]:
 for k in ['all','serious','history','combined']:
  v=g.sort_values([k,'road'],ascending=[False,True]).groupby('q').head(n)
  print(n,k,v.target.sum(),v.pedbike.sum(),v.groupby('q').target.sum().tolist())
  if n==5:print(v[v.q=='2025Q1'].road.tolist())
print('2025',c[c.yr==2025].groupby('road')[['all','serious','veh']].sum().nlargest(12,'serious'))
rio=d[(d.yr==2026)&(d.park=='RIO SALADO PARK')]
print('rio',rio.dt.max(),rio.groupby(rio.dt.dt.month).size())
print(d[d.yr==2026].groupby(d.dt.dt.month).park.count())
print('2025 types',len(c[c.yr==2025]),c[c.yr==2025].Totalfatalities.sum())

