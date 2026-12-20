"""Train the new Model C from the breakout study (bstudy.py results).

Target: a close at least 0.5% above the ceiling within the next 3 sessions.
Checked on years it never saw (train 2000-2015, tune 2016-2019, test 2020+), then the live model is trained on
every year with the same settings.

    python train_c2.py <folder with rows_*.parquet> <output folder>
"""
import glob, json, os, sys
import numpy as np
import pandas as pd
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bstudy as BS

SRC, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
D = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(SRC, "rows_*.parquet")))], ignore_index=True)
D = D[D.value_cr >= 0.2]
FEATS = [c for c in D.columns if c not in BS.DROP]
X, y = D[FEATS].astype("float32"), D.y3.astype(int)
P = dict(objective="binary", learning_rate=0.03, num_leaves=63, min_data_in_leaf=300, feature_fraction=0.7,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=5, verbose=-1, seed=7)
tr, va, te = D.year <= 2015, (D.year >= 2016) & (D.year <= 2019), D.year >= 2020
m = lgb.train(P, lgb.Dataset(X[tr], y[tr]), 3000, valid_sets=[lgb.Dataset(X[va], y[va])],
              callbacks=[lgb.early_stopping(100, verbose=False)])
rounds = max(60, int(m.best_iteration * 1.15))
p = m.predict(X[te], num_iteration=m.best_iteration)
T = D[te].assign(p=p)
TL = T[T.value_cr >= 1]
check = dict(trees=int(m.best_iteration), test_rows=int(len(TL)), base_rate=round(float(TL.y3.mean()), 3),
             by_band={f"{lo:.1f}-{hi:.1f}": round(float(TL[(TL.p >= lo) & (TL.p < hi)].y3.mean()), 3)
                      for lo, hi in ((0, .1), (.1, .2), (.2, .3), (.3, .4), (.4, .5), (.5, .6), (.6, 1))})
print(check)
mf = lgb.train(P, lgb.Dataset(X, y), rounds)
mf.save_model(os.path.join(OUT, "modelC2.txt"))
json.dump(dict(features=FEATS, target="close >= ceiling x 1.005 within 3 sessions", rounds=rounds,
               confidence={"High": 50.0, "Medium": 35.0}, check=check, rows=int(len(D))),
          open(os.path.join(OUT, "metaC2.json"), "w"), indent=1)
print("saved", rounds, "trees,", len(FEATS), "features")
