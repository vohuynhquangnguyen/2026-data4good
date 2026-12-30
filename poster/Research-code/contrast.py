from pathlib import Path
import sys, gc, json, os
base=Path(__file__).resolve().parents[2]
os.chdir(base)
pkg=base/'final_packages/adjusted_ensemble'
sys.path[:0]=[str(base/'.verification_dependencies'),str(pkg)]
import numpy as np, pandas as pd
out=base/'analysis_11'
old=base/'outputs_11_slurm/run_20261216_011606_835318'
data=base.parent/'2026-data-4-good-analytics-competition'
read=lambda path: json.loads(path.read_text(encoding='utf8'))
dec=read(pkg/'config/ensemble_config.json')
names=dec['components']
cfg=[read(pkg/'config'/f'{n}.json') for n in names]
cols=[m['columns'] for m in cfg]
labels=np.array([1,2,3,4,5,6,9])

import feature_pipeline as fp
# This local copy has the original name for the same public context archive.
class Root:
    def __truediv__(self,k):
        if k=='prepared':return self
        return base/'prepared'/('public_11.npz' if k=='public_context_features.npz' else k)
ids=pd.read_csv(data/'test.csv',usecols=['PrimaryKey']).PrimaryKey
print('matrix started')
F,fit,test,y,days,cats=fp.build_matrix(Root(),data,ids,dict(zip(names,cols)))
print('matrix built',F.shape,len(fit),len(test))
assert F.columns.is_unique
V=F.iloc[test].reset_index(drop=True)
del F
gc.collect()
import xgboost as xgb
from catboost import CatBoostClassifier,Pool

truth=pd.read_csv(base/'prepared/labels_2025.csv').set_index('PrimaryKey').loc[ids,'Priority'].to_numpy()
rng=np.random.default_rng(102)
sample=np.concatenate([rng.choice(np.flatnonzero(truth==k),128,replace=False) for k in labels])
ex=[]
for name,m in zip(names,cfg):
    X=V[m['columns']].iloc[sample]
    contrib=[]
    for seed in m['seeds']:
        suf='ubj' if m['algorithm']=='xgb' else 'cbm'
        path=pkg/'models'/f'{name}_{seed}.{suf}'
        print(path.name)
        if suf=='ubj':
            mod=xgb.Booster();mod.load_model(path);mod.set_param(dict(nthread=4,device='cpu'))
            v=mod.predict(xgb.DMatrix(X,nthread=4),pred_contribs=True,strict_shape=True)
        else:
            mod=CatBoostClassifier();mod.load_model(str(path))
            v=mod.get_feature_importance(Pool(X,cat_features=[c for c in X if c in cats]),type='ShapValues',thread_count=4)
        contrib.append(v[:,:,:-1].astype('float32'))
        del mod
    ex.append(np.mean(contrib,axis=0))
np.savez_compressed(out/'beyond'/'contrast.npz',sample=sample,a=ex[0],b=ex[1],c=ex[2])
