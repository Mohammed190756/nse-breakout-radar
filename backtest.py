"""
Lifetime back-test of the breakout scanner over the whole Indian market.

Every stock's full price history is replayed: once a week the scanner looks at the chart exactly as it was
that day, and every setup that would have been a pick (near breakout, reward >= 2x risk, within 3% of the
level, >= Rs 5 crore a day) is traded with the same rules as the app: buy-stop at the entry within 5 days,
then target vs stop for up to 30 trading days.

    python backtest.py --shard 0 --shards 10 --out bt      # one slice of the market (run in parallel)
    python backtest.py --merge bt                           # combine slices -> backtest.json
"""
from __future__ import annotations
import argparse, glob, json, os, sys, datetime as dt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine as E
import run_daily as RD

STEP = 5                     # test once a week
SCORE_BANDS = [(0, 50), (50, 60), (60, 70), (70, 80), (80, 90), (90, 101)]


def group_at(close, ath, atl, hi52, lo52):
    return RD.band_of(close, dict(ath=ath, atl=atl, hi52=hi52, lo52=lo52))


def run_shard(k, n, out):
    os.makedirs(out, exist_ok=True)
    uni = RD.load_universe()
    mine = uni.iloc[k::n]
    exch = dict(zip(uni.symbol, uni.exch))
    full = dict(RD.download_full(mine))
    print("shard", k, "stocks with data:", len(full), flush=True)
    # relative strength: 6-month return percentile across the stocks in this slice (a random sample of the market)
    r6 = pd.DataFrame({s: df.Close / df.Close.shift(126) - 1 for s, df in full.items()})
    rsp = r6.rank(axis=1, pct=True) * 100
    rows = []
    for m, (s, df) in enumerate(full.items()):
        n_bars = len(df)
        if n_bars < 300:
            continue
        ath, atl = df.High.cummax(), df.Low.cummin()
        hi52, lo52 = df.High.rolling(252, min_periods=1).max(), df.Low.rolling(252, min_periods=1).min()
        last_key, last_t = None, -99
        for t in range(260, n_bars - 36, STEP):
            day = df.index[t]
            rs = rsp.at[day, s] if day in rsp.index and pd.notna(rsp.at[day, s]) else 50.0
            try:
                r = E.scan_stock(df.iloc[max(0, t - RD.KEEP_BARS + 1):t + 1], rs_pct=float(rs), min_value_cr=2.0)
            except Exception:
                r = None
            if not r or r["status"] == "Broken out":
                continue
            key = (r["pattern"], round(r["R"], 1))
            if key == last_key and t - last_t < 25:          # same setup seen last week: count it once
                continue
            last_key, last_t = key, t
            res, R = E.simulate(df, r, t)
            c = float(df.Close.iloc[t])
            rows.append(dict(symbol=s, exch=exch.get(s, "NSE"), date=str(day.date()), year=day.year,
                             pattern=r["pattern"], status=r["status"], score=round(r["score"], 1), rr=round(r["rr"], 2),
                             dist=round(r["dist"], 4), value_cr=round(r["value_cr"], 2),
                             pick=bool(r["status"] in ("Near breakout", "Breakout today") and r["rr"] >= 2
                                       and r["dist"] <= 0.03 and r["value_cr"] >= 5),
                             group=group_at(c, ath.iloc[t], atl.iloc[t], hi52.iloc[t], lo52.iloc[t]),
                             result=res, R=round(float(R), 3)))
        if m % 50 == 0:
            print(f"shard {k}: {m}/{len(full)} stocks, {len(rows)} signals", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, f"shard_{k:02d}.csv.gz"), index=False)
    print("shard", k, "done:", len(rows), "signals")


def summarise(d: pd.DataFrame) -> dict:
    trig = d[d.result != "not triggered"]
    closed = trig[trig.result.isin(["target", "stopped"])]
    return dict(n=int(len(d)), triggered=int(len(trig)),
                trigger_rate=round(100 * len(trig) / len(d), 1) if len(d) else None,
                hit_rate=round(100 * (trig.result == "target").mean(), 1) if len(trig) else None,
                stop_rate=round(100 * (trig.result == "stopped").mean(), 1) if len(trig) else None,
                win_of_closed=round(100 * (closed.result == "target").mean(), 1) if len(closed) else None,
                avg_r=round(float(trig.R.mean()), 3) if len(trig) else None)


def merge(folder):
    parts = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(folder, "**", "shard_*.csv.gz"), recursive=True))]
    if not parts:
        sys.exit("no shard files")
    A = pd.concat(parts, ignore_index=True)
    P = A[A["pick"]]                                       # setups that would have been app picks
    out = dict(generated=dt.datetime.now(RD.IST).strftime("%Y-%m-%d"),
               stocks=int(A.symbol.nunique()), stocks_nse=int(A[A.exch == "NSE"].symbol.nunique()),
               stocks_bse=int(A[A.exch == "BSE"].symbol.nunique()),
               years=f"{int(A.year.min())}–{int(A.year.max())}", all_signals=int(len(A)),
               signals=int(len(P)), **{k: v for k, v in summarise(P).items() if k != "n"},
               by_score=[dict(lo=lo, hi=hi, label=f"{lo}–{min(hi, 100)}", **summarise(P[(P.score >= lo) & (P.score < hi)]))
                         for lo, hi in SCORE_BANDS],
               by_pattern={k: summarise(g) for k, g in P.groupby("pattern") if len(g) >= 30},
               by_group={k: summarise(g) for k, g in P.groupby("group")},
               by_exch={k: summarise(g) for k, g in P.groupby("exch")},
               by_year={str(k): summarise(g) for k, g in P.groupby("year")})
    out["hit_rate"] = out.pop("hit_rate", None)
    json.dump(out, open("backtest.json", "w"), indent=1)
    A.to_csv("backtest_signals.csv.gz", index=False)
    print(json.dumps({k: out[k] for k in ("stocks", "years", "signals", "triggered", "hit_rate", "avg_r")}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int)
    ap.add_argument("--shards", type=int, default=10)
    ap.add_argument("--out", default="bt")
    ap.add_argument("--merge")
    a = ap.parse_args()
    if a.merge:
        merge(a.merge)
    else:
        run_shard(a.shard, a.shards, a.out)
