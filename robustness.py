import os, pickle, warnings, itertools
import numpy as np, pandas as pd, yfinance as yf
warnings.filterwarnings("ignore")

BT_START, BT_END, DATA_START = "2024-11-01", "2026-10-31", "2023-08-01"
PRIMARY_BM, SECONDARY_BM, RF_TICKER, TD = "SPY", "OEF", "^IRX", 252
INITIAL_CAP = 1_000_000
CACHE = "output/data_cache%s.pkl" % os.environ.get("OUT_TAG", "")

cons = pd.read_csv(os.environ.get("UNIVERSE_FILE", "sp100_constituents.csv"))
cons["Symbol"] = cons["Symbol"].str.replace(".", "-", regex=False).replace({"BK": "BNY"})
UNIVERSE = cons["Symbol"].tolist()

if os.path.exists(CACHE):
    raw, rf_raw = pickle.load(open(CACHE, "rb"))
else:
    raw = yf.download(UNIVERSE + [PRIMARY_BM, SECONDARY_BM], start=DATA_START,
                      end=pd.Timestamp(BT_END) + pd.Timedelta(days=1), auto_adjust=True, progress=False)["Close"]
    rf_raw = yf.download(RF_TICKER, start=DATA_START, end=pd.Timestamp(BT_END) + pd.Timedelta(days=1),
                         auto_adjust=False, progress=False)["Close"]
    if isinstance(rf_raw, pd.DataFrame): rf_raw = rf_raw.iloc[:, 0]
    pickle.dump((raw, rf_raw), open(CACHE, "wb"))

bad = [b for b in raw.columns[raw.loc[:BT_START].isna().mean() > 0.05] if b not in (PRIMARY_BM, SECONDARY_BM)]
prices = raw.drop(columns=bad).ffill().dropna(how="all")
stocks = [t for t in UNIVERSE if t in prices.columns]
rets = prices.pct_change()
rf_daily = (rf_raw.reindex(prices.index).ffill() / 100 / TD).fillna(0.0)
idx = prices.index
month_ends = idx[idx.to_series().groupby([idx.year, idx.month]).transform("max") == idx]

def run(lookback=252, skip=21, n_hold=20, tc_bps=10, bt_start=BT_START, bt_end=BT_END, exclude_months=()):
    form = month_ends[month_ends < bt_start][-1:].append(month_ends[(month_ends >= bt_start) & (month_ends < bt_end)])
    days = idx[(idx > form[0]) & (idx <= bt_end)]
    rset = set(form)

    def signal(d):
        p = prices[stocks].loc[:d]
        return (p.iloc[-1 - skip] / p.iloc[-1 - lookback] - 1).dropna()

    def rebal(d, w_old, V):
        top = signal(d).sort_values(ascending=False).index[:n_hold]
        w_new = pd.Series(0.0, index=stocks); w_new[top] = 1 / n_hold
        to = (w_new - w_old).abs().sum()
        return w_new, to * tc_bps / 1e4 * V, to

    w, V, turns = pd.Series(0.0, index=stocks), INITIAL_CAP, []
    w, c, to = rebal(form[0], w, V); V -= c; turns.append(to)
    pr = pd.Series(index=days, dtype=float)
    for d in days:
        r = rets.loc[d, stocks].fillna(0.0)
        g = (w * (1 + r)).sum(); Vn = V * g; w = w * (1 + r) / g
        if d in rset:
            w, c, to = rebal(d, w, Vn); Vn -= c; turns.append(to)
        pr[d] = Vn / V - 1; V = Vn

    bm = rets[PRIMARY_BM].reindex(days).fillna(0.0)
    rf = rf_daily.reindex(days).fillna(0.0)
    if exclude_months:
        keep = ~pd.Index([f"{d.year}-{d.month:02d}" for d in days]).isin(exclude_months)
        pr, bm, rf = pr[keep], bm[keep], rf[keep]
    ex, exb = pr - rf, bm - rf
    beta = np.cov(ex, exb)[0, 1] / exb.var()
    alpha = (ex.mean() - beta * exb.mean()) * TD
    cum = (1 + pr).cumprod()
    return pd.Series({
        "lookback": lookback, "skip": skip, "n_hold": n_hold, "tc_bps": tc_bps,
        "ann_return": (1 + pr).prod() ** (TD / len(pr)) - 1,
        "ann_vol": pr.std() * np.sqrt(TD),
        "sharpe": ex.mean() / pr.std() * np.sqrt(TD),
        "beta": beta, "alpha_ann": alpha,
        "treynor": ex.mean() * TD / beta,
        "max_dd": (cum / cum.cummax() - 1).min(),
        "avg_turnover": np.mean(turns[1:]),
        "bm_ann_return": (1 + bm).prod() ** (TD / len(bm)) - 1,
        "bm_sharpe": exb.mean() / bm.std() * np.sqrt(TD),
    })

rows = []
for tc in (0, 10, 25, 50):
    rows.append(run(tc_bps=tc).rename(f"cost_{tc}bp"))
for n in (10, 20, 30):
    rows.append(run(n_hold=n).rename(f"nhold_{n}"))
for lb, sk in ((126, 21), (252, 0), (252, 21), (126, 0)):
    rows.append(run(lookback=lb, skip=sk).rename(f"lb{lb}_skip{sk}"))
rows.append(run(exclude_months=("2026-04",)).rename("ex_2026-04"))
rows.append(run(bt_start="2024-11-01", bt_end="2025-10-31").rename("year1_Nov24-Oct25"))
rows.append(run(bt_start="2025-11-01", bt_end="2026-10-31").rename("year2_Nov25-Oct26"))

R = pd.DataFrame(rows)
OUT = "output/momentum%s/" % os.environ.get("OUT_TAG", ""); os.makedirs(OUT, exist_ok=True)
R.to_excel(OUT + "robustness.xlsx")
pd.set_option("display.width", 220, "display.float_format", "{:,.4f}".format)
print(R.to_string())
