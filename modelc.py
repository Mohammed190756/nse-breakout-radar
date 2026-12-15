"""Train Model C (machine-learned) on early years and compare Models A, B and C on unseen later years.

    python modelc.py <folder with shard_*.parquet> <output folder>
"""
import glob, json, os, sys
import numpy as np
import pandas as pd
import lightgbm as lgb

SRC, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
TRAIN_END, VALID_END = 2014, 2018          # train <= 2014, tune 2015-2018, test 2019+ (never seen)

D = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(SRC, "shard_*.parquet")))], ignore_index=True)
D = D[D.result != "open"].copy()             # trades still running at the end of the data
D["trig"] = D.result != "not triggered"
D["win"] = D.R > 0
print("setups", len(D), "triggered", int(D.trig.sum()), "years", D.year.min(), D.year.max())

NONFEAT = {"symbol", "exch", "date", "year", "status", "result", "R", "days", "ret", "trig", "win", "scoreA", "scoreB"}
FEATS = [c for c in D.columns if c not in NONFEAT]
CAT = ["tf", "pattern"]
for c in CAT:
    D[c] = D[c].astype("category")

T = D[D.trig]                                 # the model learns from trades that actually happened
tr, va = T[T.year <= TRAIN_END], T[(T.year > TRAIN_END) & (T.year <= VALID_END)]
y = lambda d: d.R.clip(-2, 5)
params = dict(objective="regression", learning_rate=0.03, num_leaves=31, min_data_in_leaf=400,
              feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1, seed=7)
m = lgb.train(params, lgb.Dataset(tr[FEATS], y(tr), categorical_feature=CAT),
              num_boost_round=2000, valid_sets=[lgb.Dataset(va[FEATS], y(va), categorical_feature=CAT)],
              callbacks=[lgb.early_stopping(100, verbose=False)])
print("trees", m.best_iteration)
# final model: train on everything up to the end of validation, same number of trees
TV = T[T.year <= VALID_END]
mf = lgb.train(params, lgb.Dataset(TV[FEATS], y(TV), categorical_feature=CAT), num_boost_round=max(50, m.best_iteration))
D["predC"] = mf.predict(D[FEATS])
ref = mf.predict(TV[FEATS])                   # scale Model C to 0-100 using the training distribution
D["scoreC"] = (np.searchsorted(np.sort(ref), D.predC) / len(ref) * 100).round(1)
# the live model: same settings, trained on every year (including the test years) after the comparison is done
ml = lgb.train(params, lgb.Dataset(T[FEATS], y(T), categorical_feature=CAT), num_boost_round=max(50, m.best_iteration))
ml.save_model(os.path.join(OUT, "modelC.txt"))
refl = ml.predict(T[FEATS])
json.dump(dict(features=FEATS, categories={c: [str(x) for x in D[c].cat.categories] for c in CAT},
               quantiles=[float(x) for x in np.quantile(refl, np.linspace(0, 1, 1001))],
               trained_on=f"{int(T.year.min())}-{int(T.year.max())}", trades=int(len(T))),
          open(os.path.join(OUT, "meta.json"), "w"))

TEST = D[D.year > VALID_END]


def stats(d):
    t = d[d.trig]
    if not len(t):
        return dict(setups=len(d), trades=0)
    gw, gl = t.R[t.R > 0].sum(), -t.R[t.R < 0].sum()
    return dict(setups=int(len(d)), trades=int(len(t)), trigger_rate=round(100 * len(t) / len(d), 1),
                win_rate=round(100 * t.win.mean(), 1), target_rate=round(100 * (t.result == "target").mean(), 1),
                stop_rate=round(100 * (t.result == "stopped").mean(), 1), avg_R=round(t.R.mean(), 3),
                median_R=round(t.R.median(), 3), profit_factor=round(gw / gl, 2) if gl > 0 else None,
                avg_return_pct=round(100 * t.ret.mean(), 2), avg_days=round(t.days.mean(), 1))


res = {"period": f"{VALID_END + 1}-{int(D.year.max())} (unseen by Model C)", "all_setups": stats(TEST)}
for mdl in ("A", "B", "C"):
    s = f"score{mdl}"
    q = TEST[s].quantile(0.8)                 # same number of trades for each model: its own top 20%
    res[f"model{mdl}"] = dict(top20pct=stats(TEST[TEST[s] >= q]), bottom50pct=stats(TEST[TEST[s] <= TEST[s].median()]),
                             top20_per_week=stats(TEST.sort_values(s, ascending=False).groupby("date").head(20)),
                             by_year={str(k): stats(g[g[s] >= q]) for k, g in TEST.groupby("year")},
                             by_tf={k: stats(g[g[s] >= q]) for k, g in TEST.groupby("tf", observed=True)},
                             by_decile=[stats(g) for _, g in TEST.groupby(pd.qcut(TEST[s].rank(method="first"), 10, labels=False))])
imp = pd.Series(mf.feature_importance("gain"), index=FEATS).sort_values(ascending=False)
res["top_features"] = (imp / imp.sum() * 100).round(1).head(20).to_dict()
# plain-language effects: average R of test trades by quintile of each top feature
eff = {}
for f in imp.index[:12]:
    t = TEST[TEST.trig]
    if str(t[f].dtype) == "category":
        g = t.groupby(f, observed=True).R.agg(["mean", "size"]); g = g[g["size"] >= 200]
        eff[f] = {str(k): round(v, 3) for k, v in g["mean"].items()}
    else:
        qq = pd.qcut(t[f].rank(method="first"), 5, labels=False)
        g = t.groupby(qq).agg(lo=(f, "min"), hi=(f, "max"), R=("R", "mean"))
        eff[f] = [dict(lo=round(float(r.lo), 4), hi=round(float(r.hi), 4), avg_R=round(float(r.R), 3)) for r in g.itertuples()]
res["feature_effects"] = eff
json.dump(res, open(os.path.join(OUT, "comparison.json"), "w"), indent=1, default=str)
D[["symbol", "date", "tf", "pattern", "scoreA", "scoreB", "scoreC", "result", "R", "ret"]].to_parquet(os.path.join(OUT, "scored.parquet"))
print(json.dumps({k: res[f"model{k}"]["top20pct"] for k in "ABC"}, indent=1))
