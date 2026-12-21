"""Training functions for historical validation and final prediction."""
import gc, json, os
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
from .feature_pipeline import build_matrix

PRIORITIES = np.array([1,2,3,4,5,6,9])
SEEDS = (7,17,27)

def balanced_accuracy(y, p):
    return float(np.mean([np.mean(p.argmax(1)[y==c]==c) for c in range(7)]))

def fit_predict(algorithm, X, y, days, V, params, cats, seed=7, device="cuda", save=None):
    cfg = dict(params)
    rounds = int(cfg.pop("rounds"))
    balance = cfg.pop("balance", 0.)
    decay = cfg.pop("decay", 0.)
    power = cfg.pop("prior_power", 1.)
    counts = np.bincount(y, minlength=7)
    weight = (counts[y]/len(y))**(-balance)*np.exp2(-decay*(days.max()-days)/365.)
    weight /= weight.mean()
    prior = np.bincount(y, weights=weight, minlength=7)/weight.sum()
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK","8"))
    if algorithm == "xgb":
        import xgboost as xgb
        model = xgb.train(dict(objective="multi:softprob",num_class=7,tree_method="hist",
                              device=device,nthread=threads,seed=seed,**cfg),
                          xgb.DMatrix(X,label=y,weight=weight,nthread=threads),
                          num_boost_round=rounds)
        raw = model.predict(xgb.DMatrix(V,nthread=threads))
        if device=="cuda" and "cuda" not in json.loads(model.save_config())["learner"]["generic_param"]["device"]:
            raise RuntimeError("XGBoost did not use the requested GPU.")
    else:
        from catboost import CatBoostClassifier
        model = CatBoostClassifier(iterations=rounds,loss_function="MultiClass",random_seed=seed,
                  task_type="GPU" if device=="cuda" else "CPU",thread_count=threads,
                  allow_writing_files=False,verbose=False,**cfg)
        model.fit(X,y,sample_weight=weight,cat_features=[c for c in X if c in cats])
        if device=="cuda" and model.get_all_params()["task_type"].upper()!="GPU":
            raise RuntimeError("CatBoost did not use the requested GPU.")
        raw = model.predict_proba(V)
    if save is not None:
        model.save_model(str(save))
    del model
    gc.collect()
    return raw, prior**power

def correct(raw, prior):
    p=raw/prior
    return p/p.sum(1,keepdims=True)

limits=dict(rounds=(100,2200),balance=(0.,1.),decay=(0.,2.),prior_power=(0.,1.65),
    learning_rate=(.004,.16),eta=(.004,.16),num_leaves=(5,127),min_data_in_leaf=(10,900),
    lambda_l1=(0.,60.),lambda_l2=(.001,200.),feature_fraction=(.2,1.),bagging_fraction=(.4,1.),
    cat_smooth=(0.,200.),max_depth=(2,10),min_child_weight=(1,120),reg_lambda=(.01,180.),
    reg_alpha=(0.,25.),colsample_bytree=(.25,1.),subsample=(.4,1.),depth=(3,10),
    l2_leaf_reg=(.02,100.),random_strength=(0.,8.))
def suggest(t,a,search_budget=100):
    wide=t.number>=max(2,int(.75*search_budget))
    def I(key,lo,hi,**kw):
        return t.suggest_int(key,*(limits[key] if wide else (lo,hi)),**kw)
    def D(key,lo,hi,**kw):
        return t.suggest_float(key,*(limits[key] if wide else (lo,hi)),**kw)
    params=dict(rounds=I('rounds',200,1500,step=50),balance=D('balance',0.,.85),
                decay=D('decay',0.,1.2),prior_power=D('prior_power',.55,1.35))
    if a=='lgb':
        params.update(learning_rate=D('learning_rate',.008,.1,log=True),num_leaves=I('num_leaves',7,80),
            min_data_in_leaf=I('min_data_in_leaf',30,600),lambda_l1=D('lambda_l1',0.,30.),
            lambda_l2=D('lambda_l2',.01,100.,log=True),feature_fraction=D('feature_fraction',.3,1.),
            bagging_fraction=D('bagging_fraction',.55,1.),cat_smooth=D('cat_smooth',1.,100.))
    elif a=='xgb':
        params.update(eta=D('eta',.01,.1,log=True),max_depth=I('max_depth',3,9),
          min_child_weight=I('min_child_weight',1,60),reg_lambda=D('reg_lambda',.1,80.,log=True),
          reg_alpha=D('reg_alpha',0.,10.),colsample_bytree=D('colsample_bytree',.4,1.),subsample=D('subsample',.6,1.))
    else:
        params.update(learning_rate=D('learning_rate',.01,.1,log=True),depth=I('depth',4,9),
                      l2_leaf_reg=D('l2_leaf_reg',.2,50.,log=True),random_strength=D('random_strength',0.,4.))
    return params

def tune_component(package, data, ids, name, manifest, trials, device):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    # Every fold recomputes historical target-based inputs using its own fitting rows.
    folds=[build_matrix(package,data,ids,{name:manifest["columns"]},fold=j) for j in (1,2)]
    study=optuna.create_study(direction="maximize",sampler=optuna.samplers.TPESampler(seed=7,n_startup_trials=6))
    baseline=dict(balance=0.,decay=0.,prior_power=1.)
    baseline.update(dict(reg_alpha=0.,subsample=1.) if manifest["algorithm"]=="xgb" else dict(random_strength=1.))
    baseline.update(manifest["params"])
    study.enqueue_trial(baseline)
    def objective(t):
        params=suggest(t,manifest["algorithm"],trials)
        scores=[]
        for F, fit, val, y, day, cats in folds:
            raw, prior=fit_predict(manifest["algorithm"],F.iloc[fit],y[fit],day[fit],
                  F.iloc[val],params,cats,device=device)
            scores.append(balanced_accuracy(y[val],correct(raw,prior)))
        return float(np.mean(scores)-.25*np.std(scores))
    for _ in tqdm(range(trials),desc=f"Tune {name}"):
        study.optimize(objective,n_trials=1)
    folder=package/"training_results"; folder.mkdir(exist_ok=True)
    study.trials_dataframe().to_csv(folder/f"{name}_trials.csv",index=False)
    (folder/f"{name}_best.json").write_text(json.dumps(study.best_params,indent=2))
    del folds
    gc.collect()
    return study.best_params

def train_components(package, data, ids, manifests, parameters, fold, device):
    selected={n:m["columns"] for n,m in manifests.items()}
    frame,fit,val,y,day,cats=build_matrix(package,data,ids,selected,fold=fold)
    folder=package/"trained_models"; folder.mkdir(exist_ok=True)
    probs={}
    for name,m in tqdm(manifests.items(),desc=f"Train models (period {fold})"):
        parts=[]
        for seed in tqdm(SEEDS,desc=name,leave=False):
            suffix=".ubj" if m["algorithm"]=="xgb" else ".cbm"
            save=folder/f"{name}_{seed}{suffix}" if fold==5 else None
            raw,prior=fit_predict(m["algorithm"],frame.loc[fit,m["columns"]],y[fit],day[fit],
               frame.loc[val,m["columns"]],parameters[name],cats,seed,device,save)
            parts.append(raw)
        probs[name]=correct(np.mean(parts,axis=0),prior)
        if fold==5:
            record={**m,"params":parameters[name],"prior":(prior**(1/parameters[name].get("prior_power",1))).tolist()
                    if parameters[name].get("prior_power",1)!=0 else [1.]*7}
            (folder/f"{name}.json").write_text(json.dumps(record,indent=2))
    return frame, val, y[val], probs

def optimize_decision(y, probabilities, trials=100):
    import optuna
    names=list(probabilities)
    study=optuna.create_study(direction="maximize",sampler=optuna.samplers.TPESampler(seed=7))
    study.enqueue_trial({**{f"weight_{n}":1. for n in names},
                         **{f"priority_{int(c)}":1. for c in PRIORITIES}})
    def objective(t):
        w=np.array([t.suggest_float(f"weight_{n}",.01,1.) for n in names]); w/=w.sum()
        scale=np.array([t.suggest_float(f"priority_{int(c)}",.5,2.) for c in PRIORITIES])
        return balanced_accuracy(y,sum(a*probabilities[n] for a,n in zip(w,names))*scale)
    study.optimize(objective,n_trials=trials,show_progress_bar=True)
    w=np.array([study.best_params[f"weight_{n}"] for n in names]); w/=w.sum()
    return {"components":names,"weights":w.tolist(),
            "multipliers":[study.best_params[f"priority_{int(c)}"] for c in PRIORITIES]}

def combine(probabilities, decision):
    return sum(w*probabilities[n] for w,n in zip(decision["weights"],decision["components"]))*np.array(decision["multipliers"])

