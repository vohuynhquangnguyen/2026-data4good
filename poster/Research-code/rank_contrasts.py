import numpy as np,pandas as pd,json,re,itertools
from pathlib import Path
c=Path('../../final_packages/adjusted_ensemble/config')
cfg=json.loads((c/'ensemble_config.json').read_text())
ids=cfg['priorities']
v=np.load('contrast.npz')
truth=np.repeat(ids,128)
def group(f):
 for pref,label in [('type_p','Type'),('channel_share_','Type + line'),('shift_share_','Type + line + time'),('place_type_history_p','Type + place'),('zone_share_','Type + zone'),('repeat_share_','Type + line + repeat pattern')]:
  if f.startswith(pref):return label
 return {'HowReceived_code':'Reporting channel itself','behind_frontier_min':'Timestamp out of order','city_n_6h':'City activity in past 6 hours','legacy_n_type_24h':'Same type in past day','city_n_1h':'City activity in past hour','minute_of_day':'Time of day','legacy_doy':'Day of year','place_type_gap_min':'Time since similar call here'}.get(f,f)
counts=pd.read_csv('../../prepared/labels_2025.csv').Priority.value_counts()
rows=[]
for i,j in [(None,None)]+list(itertools.combinations(ids,2)):
 score={}
 for key,name,w in zip('abc',cfg['components'],cfg['weights']):
  cols=json.loads((c/(name+'.json')).read_text())['columns']
  a=v[key]
  if i:
   mat=a[np.isin(truth,[i,j])]
   s=abs(mat[:,ids.index(i)]-mat[:,ids.index(j)]).mean(0)
  else:
   # Mean absolute difference over all 21 score pairs for each sample, weighted to 2025 prevalence.
   s=np.average(np.mean([abs(a[:,k]-a[:,l]) for k,l in itertools.combinations(range(7),2)],axis=0),axis=0,weights=[counts[x] for x in truth])
  for f,x in zip(cols,s):score[f]=score.get(f,0)+100*w*float(x/s.sum())
 for f,x in score.items():rows.append(['All' if not i else f'P{i} vs P{j}',f,group(f),x])
t=pd.DataFrame(rows,columns=['comparison','feature','clue','share'])
t.sort_values(['comparison','share'],ascending=[True,False]).to_csv('pair_features.csv',index=False)
z=t.groupby(['comparison','clue'],sort=False).share.sum().reset_index().sort_values(['comparison','share'],ascending=[True,False])
z.to_csv('pair_clues.csv',index=False)
for name,b in z.groupby('comparison'):
 print(name,' '.join(f'{r.clue} {r.share:.1f}' for r in b.head(5).itertuples()))
print(t[t.comparison=='P2 vs P3'].nlargest(10,'share'))

